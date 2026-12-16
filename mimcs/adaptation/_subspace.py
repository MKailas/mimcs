"""Streaming low-rank eigen-trackers for a whitened score, shared by the low-rank mass and the shaped
metric's low-rank shape (``A = I + sum_j gamma_j v_j v_j^T``, ``gamma_j = max(0, lambda_j - 1)``).

Two trackers, one interface (``step(x_w, lr, count)``, ``W`` (n, J), ``lam`` (J), ``gamma()``,
``log_clip_w``):

* :class:`_HeldBasisTracker` --- streaming subspace iteration with the basis **held fixed** over
  a block of steps. **The default** (``lowrank_tracker`` / ``shaped_tracker = "held_basis"``).
* :class:`~mimcs.adaptation.lowrank_mass._Sanger` --- Sanger's rule (a deflationary Oja), the
  original tracker, kept selectable (``"sanger"``) for comparison.

Why the second exists (``tests/experiments/writeups/shape_direction.md``,
``shape_estimator_bench.md``). A warmup's scores are autocorrelated, and Sanger reads that
autocorrelation as anisotropy. Its subspace update ``W += lr (x y^T - ...)`` moves along the
current score at an effective gain ``lr ||x||^2 ~ lr d``, which is O(1) through warmup (the
classical Oja stability condition is ``lr ||x||^2 << 1``). So ``W`` is roughly the last score's
direction, and ``lambda = E[(W_{t-1}^T x_t)^2] ~ 1 + (d - 1) rho^2`` for a lag-1 score correlation
``rho``:

* on an exactly isotropic stream it reads ``gamma`` 31 at IACT 10 (d = 100) and 249 at IACT 3
  (d = 1000; the law gives 251);
* on `irt_2pl`'s real warmup scores it reads 21-38 before the collapse, where a time-shuffled
  replay of the same scores reads 2.5.

The target --- the marginal second moment ``E[x x^T]`` --- is unchanged by autocorrelation. Only the
estimator's coupling to its own data is at fault, and that is what holding the basis removes. With
``Q`` fixed for a block, ``x (Q^T x)^T`` is an unbiased estimate of ``E[x x^T] Q`` however
correlated the draws (Mitliagkas, Caramanis & Jain 2013, memory-limited streaming PCA). The
eigenvalues are Rayleigh-Ritz values of ``Q^T x x^T Q`` read only on samples taken ``gap`` steps
after ``Q`` was last chosen --- out of sample --- so they carry neither the chasing bias nor the
in-sample (Marchenko-Pastur) inflation of a basis fitted to the same draws. A spiked-covariance
shrinkage gate was tried on top and *over*-corrected, so it is not here.
"""

from __future__ import annotations

import math

import numpy as np

from ._stochastic import rm_gain

TRACKERS = ("sanger", "held_basis")


class _NormClip:
    """Adaptive clip of a whitened score by its norm, with its own log-quantile threshold.

    The threshold starts at ``log n`` and converges so that a ``clip_frac`` fraction of steps are
    clipped, so one transient huge score cannot blow up the estimates. This is the clip that used to
    live inline in ``_Sanger.step``, shared so both trackers clip identically.
    """

    def __init__(self, n, n0, kappa, clip_frac):
        self._n0, self._kappa, self._clip_frac = n0, kappa, clip_frac
        self.log_clip_w = math.log(n)

    def __call__(self, x_w, count):
        thr = math.exp(self.log_clip_w)
        norm = float(np.sqrt(np.sum(x_w ** 2)))
        scale = min(1.0, thr / (norm + 1e-12))
        self.log_clip_w += rm_gain(count, self._n0, self._kappa) * (
            (1.0 if norm > thr else 0.0) - self._clip_frac)
        return scale * x_w


class _HeldBasisTracker:
    """Top-``J`` eigen-directions and eigenvalues of a whitened score's second moment, by streaming
    subspace iteration with a held basis.

    State: an orthonormal basis ``Q`` (n, m), with ``m = J + oversample`` (default ``2J``, capped at
    ``n``); ``Y``, the RM average of ``x (Q^T x)^T`` (~ ``E[x x^T] Q``); and ``T``, the RM average
    of ``(Q^T x)(Q^T x)^T`` (~ ``Q^T E[x x^T] Q``) with its total weight for bias correction.

    * Per step, O(n m): clip; ``y = Q^T x``; update ``Y``. Update ``T`` only if the step is more
      than ``gap`` steps after the last basis change.
    * Every ``block`` steps, O(n m^2):
      1. Rayleigh-Ritz on ``T``: its eigen-pairs give ``W = Q U[:, :J]`` and ``lam``.
      2. One power step ``Q' = qr(Y)``.
      3. The memory is rotated into the new basis with ``R = Q^T Q'`` (``Y <- Y R``,
         ``T <- R^T T R``), as in History PCA.

    Before the first block ends, ``W`` holds the first ``J`` axes and ``lam = 1`` (so ``gamma = 0``).
    The initial basis is the QR of the first ``m`` scores, which is data-driven and deterministic
    and draws nothing from the sampler's RNG stream. ``lr`` is the caller's Robbins-Monro gain, as
    for ``_Sanger``.
    """

    def __init__(self, n, J, n0, kappa, clip_frac, block=50, oversample=None, gap=5):
        self.n, self.J = int(n), int(J)
        self.m = min(self.n, self.J + (self.J if oversample is None else int(oversample)))
        self.block, self.gap = int(block), int(gap)
        if self.block <= self.gap:
            raise ValueError(f"held-basis block ({block}) must exceed its gap ({gap})")
        self._clip = _NormClip(self.n, n0, kappa, clip_frac)
        self.W = np.eye(self.n)[:, :self.J].copy()
        self.lam = np.ones(self.J)
        # Optional second stream (the geometric target's whitened spread): its second moment
        # along each tracked direction, read like ``lam`` but never choosing the basis.
        self.lam_aux = None
        self._aux_clip = _NormClip(self.n, n0, kappa, clip_frac)
        self.T_aux = np.zeros((self.m, self.m))
        self.Q = None
        self._init_buf = []
        self.Y = np.zeros((self.n, self.m))
        self.T = np.zeros((self.m, self.m))
        self.wT = 0.0                   # total weight of T's RM average (bias correction)
        self.since = 0                  # steps since the basis last changed

    @property
    def log_clip_w(self):
        return self._clip.log_clip_w

    def gamma(self):
        """The rank-``J`` stiffenings (>= 0: PD + representable): ``max(0, lambda_j - 1)``, or
        with an auxiliary stream the geometric mean along each direction (:func:`aux_gamma`)."""
        return aux_gamma(self.lam, self.lam_aux)

    def step(self, x_w, lr, count, aux=None):
        """One step on an already-whitened score ``x_w`` with RM gain ``lr``; ``aux`` is an
        optional second whitened stream whose second moment is read along the same directions."""
        x = self._clip(np.asarray(x_w, dtype=float), count)
        if aux is not None:
            aux = self._aux_clip(np.asarray(aux, dtype=float), count)
            if self.lam_aux is None:
                self.lam_aux = np.ones(self.J)
        if self.Q is None:
            self._init_buf.append(x.copy())
            if len(self._init_buf) >= self.m:
                self.Q, _ = np.linalg.qr(np.stack(self._init_buf, axis=1))
                self._init_buf = None
            return
        y = self.Q.T @ x
        self.Y += lr * (np.outer(x, y) - self.Y)
        self.since += 1
        if self.since > self.gap:
            self.T += lr * (np.outer(y, y) - self.T)
            if aux is not None:
                y_aux = self.Q.T @ aux
                self.T_aux += lr * (np.outer(y_aux, y_aux) - self.T_aux)
            self.wT = (1.0 - lr) * self.wT + lr
        if self.since >= self.block:
            self._block_end()

    def _block_end(self):
        self.since = 0
        if self.wT > 0.0:
            That = self.T / self.wT
            ev, U = np.linalg.eigh(0.5 * (That + That.T))
            ev, U = ev[::-1], U[:, ::-1]
            self.W = self.Q @ U[:, :self.J]
            self.lam = ev[:self.J].copy()
            if self.lam_aux is not None:
                Uj = U[:, :self.J]
                self.lam_aux = np.einsum("ij,ik,kj->j", Uj, self.T_aux / self.wT, Uj)
        Qn, _ = np.linalg.qr(self.Y)
        R = self.Q.T @ Qn
        self.Y = self.Y @ R
        self.T = R.T @ self.T @ R
        self.T_aux = R.T @ self.T_aux @ R
        self.Q = Qn


def aux_gamma(lam, lam_aux):
    """Rank-``J`` stiffenings from the tracked eigenvalues ``lam`` of a whitened score.

    Without an auxiliary stream: ``max(0, lambda_j - 1)``, the score covariance's excess over the
    diagonal. With one (``lam_aux``, the second moment of the whitened spread ``u / sqrt(c)``
    along the same directions): ``max(0, sqrt(lambda_j / lam_aux_j) - 1)``, the one-dimensional
    geometric mean ``sqrt(E[(w^T g)^2] / E[(w^T u)^2 / c])`` along ``w_j``. Exact for directions
    the two second moments share (a Gaussian's), and ~0 where both are inflated alike --- the
    funnel's ``x`` block, whose whitened score is isotropic but large, would otherwise have ``J``
    arbitrary directions stiffened back to the score's scale."""
    if lam_aux is None:
        return np.maximum(0.0, lam - 1.0)
    return np.maximum(0.0, np.sqrt(np.maximum(lam, 0.0) / np.maximum(lam_aux, 1e-12)) - 1.0)


def make_tracker(kind, n, J, n0, kappa, clip_frac, oja_const=1.0, block=50, oversample=None,
                 gap=5):
    """Build the named low-rank tracker (``"sanger"`` or ``"held_basis"``) for an ``n``-dimensional
    whitened score. ``oja_const`` is read only by Sanger; ``block``, ``oversample`` and ``gap`` only
    by the held basis."""
    if kind == "sanger":
        from .lowrank_mass import _Sanger
        return _Sanger(n, J, n0, kappa, clip_frac, oja_const)
    if kind == "held_basis":
        return _HeldBasisTracker(n, J, n0, kappa, clip_frac, block, oversample, gap)
    raise ValueError(f"unknown low-rank tracker {kind!r}; expected one of {TRACKERS}")


def tracker_kwargs(kwargs, prefix):
    """The held basis's knobs from ``algo_kwargs`` under ``prefix`` (``"lowrank"`` / ``"shaped"``):
    ``<prefix>_block`` (50), ``<prefix>_oversample`` (``None`` -> ``J``), ``<prefix>_gap`` (5).
    The tracker kind itself is ``<prefix>_tracker``, validated when the tracker is built."""
    tracker = kwargs.get(f"{prefix}_tracker", "held_basis")
    if tracker not in TRACKERS:
        raise ValueError(f"algo_kwargs {prefix}_tracker={tracker!r}; expected one of {TRACKERS}")
    over = kwargs.get(f"{prefix}_oversample")
    return {"block": int(kwargs.get(f"{prefix}_block", 50)),
            "oversample": None if over is None else int(over),
            "gap": int(kwargs.get(f"{prefix}_gap", 5))}


# --- the trackers in JAX (for the ported adapters) ---------------------------------------------- #
#
# The same arithmetic as _NormClip / _Sanger / _HeldBasisTracker above, operation for operation, as
# pure functions of a state dict, so a tracker can run inside the kernel's compiled program. The
# NumPy classes stay: the frozen legacy mixins (the ports' replay reference) are built on them.

class JaxTracker:
    """A low-rank tracker's static configuration, with ``init`` / ``step`` / ``gamma`` over a state
    dict. ``kind`` is ``"sanger"`` or ``"held_basis"``; ``aux`` says whether an auxiliary stream (the
    geometric target's whitened spread) is tracked."""

    def __init__(self, kind, n, J, n0, kappa, clip_frac, oja_const=1.0, block=50, oversample=None,
                 gap=5, aux=False):
        if kind not in TRACKERS:
            raise ValueError(f"unknown low-rank tracker {kind!r}; expected one of {TRACKERS}")
        self.kind, self.n, self.J = kind, int(n), int(J)
        self.n0, self.kappa, self.clip_frac, self.oja_const = n0, kappa, clip_frac, oja_const
        self.m = min(self.n, self.J + (self.J if oversample is None else int(oversample)))
        self.block, self.gap = int(block), int(gap)
        if kind == "held_basis" and self.block <= self.gap:
            raise ValueError(f"held-basis block ({block}) must exceed its gap ({gap})")
        self.aux = bool(aux)

    def init(self, dtype=None):
        import jax.numpy as jnp
        f = dtype if dtype is not None else float
        n, J, m = self.n, self.J, self.m
        s = {"W": jnp.eye(n, dtype=f)[:, :J], "lam": jnp.ones(J, f),
             "log_clip_w": jnp.asarray(math.log(n), f)}
        if self.aux:
            s["lam_aux"] = jnp.ones(J, f)
            s["log_clip_aux"] = jnp.asarray(math.log(n), f)
        if self.kind == "held_basis":
            s.update(buf=jnp.zeros((m, n), f), fill=jnp.zeros((), jnp.int32),
                     has_q=jnp.zeros((), bool), Q=jnp.zeros((n, m), f), Y=jnp.zeros((n, m), f),
                     T=jnp.zeros((m, m), f), wT=jnp.zeros((), f),
                     since=jnp.zeros((), jnp.int32))
            if self.aux:
                s["T_aux"] = jnp.zeros((m, m), f)
        return s

    def _clip(self, log_clip, x, count):
        """``_NormClip.__call__``: ``(scale * x, new log threshold)``."""
        import jax.numpy as jnp
        from .._numerics import safe_norm
        thr = jnp.exp(log_clip)
        # A scaled norm: a plain one overflowed float32 at |x| ~ 1e19, and thr / inf silently
        # zeroed the input.
        norm = safe_norm(x)
        scale = jnp.minimum(1.0, thr / (norm + 1e-12))
        gain = (count + self.n0) ** (-self.kappa)
        log_clip = log_clip + gain * ((norm > thr).astype(x.dtype) - self.clip_frac)
        return scale * x, log_clip

    def gamma(self, s):
        """:func:`aux_gamma`, elementwise."""
        import jax.numpy as jnp
        lam = s["lam"]
        if not self.aux:
            return jnp.maximum(0.0, lam - 1.0)
        return jnp.maximum(0.0, jnp.sqrt(jnp.maximum(lam, 0.0)
                                         / jnp.maximum(s["lam_aux"], 1e-12)) - 1.0)

    def step(self, s, x_w, lr, count, aux=None):
        s = dict(s)
        x, s["log_clip_w"] = self._clip(s["log_clip_w"], x_w, count)
        if self.kind == "sanger":
            return self._sanger(s, x, lr, count, aux)
        if aux is not None:
            aux, s["log_clip_aux"] = self._clip(s["log_clip_aux"], aux, count)
        return self._held(s, x, lr, aux)

    def _sanger(self, s, x, lr, count, aux):
        import jax.numpy as jnp
        W = s["W"]
        y = W.T @ x                                                  # projections v_j^T x_w
        W = W + (self.oja_const * lr) * (jnp.outer(x, y) - W @ jnp.triu(jnp.outer(y, y)))
        W, _ = jnp.linalg.qr(W)                                      # re-orthonormalize
        s["W"] = W
        s["lam"] = s["lam"] + lr * (y ** 2 - s["lam"])
        if aux is not None:
            a, s["log_clip_aux"] = self._clip(s["log_clip_aux"], aux, count)
            y_aux = W.T @ a
            s["lam_aux"] = s["lam_aux"] + lr * (y_aux ** 2 - s["lam_aux"])
        return s

    def _held(self, s, x, lr, aux):
        import jax
        import jax.numpy as jnp

        def fill_buffer(s):
            s = dict(s)
            s["buf"] = s["buf"].at[s["fill"]].set(x)
            s["fill"] = s["fill"] + 1

            def first_basis(s):
                s = dict(s)
                s["Q"], _ = jnp.linalg.qr(s["buf"].T)          # QR of the first m scores
                s["has_q"] = jnp.ones((), bool)
                return s

            return jax.lax.cond(s["fill"] >= self.m, first_basis, lambda s: s, s)

        def track(s):
            s = dict(s)
            Q = s["Q"]
            y = Q.T @ x
            s["Y"] = s["Y"] + lr * (jnp.outer(x, y) - s["Y"])
            s["since"] = s["since"] + 1
            later = s["since"] > self.gap
            T = s["T"] + lr * (jnp.outer(y, y) - s["T"])
            s["T"] = jnp.where(later, T, s["T"])
            if aux is not None:
                y_aux = Q.T @ aux
                Ta = s["T_aux"] + lr * (jnp.outer(y_aux, y_aux) - s["T_aux"])
                s["T_aux"] = jnp.where(later, Ta, s["T_aux"])
            s["wT"] = jnp.where(later, (1.0 - lr) * s["wT"] + lr, s["wT"])
            return jax.lax.cond(s["since"] >= self.block, self._block_end, lambda s: s, s)

        return jax.lax.cond(s["has_q"], track, fill_buffer, s)

    def _block_end(self, s):
        import jax.numpy as jnp
        s = dict(s)
        s["since"] = jnp.zeros((), jnp.int32)
        has = s["wT"] > 0.0
        wT = jnp.where(has, s["wT"], 1.0)
        That = s["T"] / wT
        ev, U = jnp.linalg.eigh(0.5 * (That + That.T))
        ev, U = ev[::-1], U[:, ::-1]
        s["W"] = jnp.where(has, s["Q"] @ U[:, :self.J], s["W"])
        s["lam"] = jnp.where(has, ev[:self.J], s["lam"])
        if self.aux:
            Uj = U[:, :self.J]
            lam_aux = jnp.einsum("ij,ik,kj->j", Uj, s["T_aux"] / wT, Uj)
            s["lam_aux"] = jnp.where(has, lam_aux, s["lam_aux"])
        Qn, _ = jnp.linalg.qr(s["Y"])
        R = s["Q"].T @ Qn
        s["Y"] = s["Y"] @ R
        s["T"] = R.T @ s["T"] @ R
        if self.aux:
            s["T_aux"] = R.T @ s["T_aux"] @ R
        s["Q"] = Qn
        return s
