"""Diagonal-whitened rank-J mass adaptation for :class:`~mimcs.hmc.LowRankQuadraticKinetic`.

A mixin (``docs/design/02_sampler_classes.md``) that adapts the mass

    M = D^{1/2} (I + sum_{j=1}^J gamma_j v_j v_j^T) D^{1/2}

of a low-rank quadratic kinetic to the block's **score covariance** ``E[g g^T]`` (``g =
grad_q V``, the target precision). Two pieces are learned together, per block, during warmup:

* **Diagonal ``D``** by the same log-mass SGD as :class:`ScoreMassAdaptation`'s diagonal step
  (``theta = log D``, ``grad = 1/2 (1 - g_c^2 / D)`` on the centred score, adaptive
  gradient-norm clip). Its minimiser is ``D = E[g_c^2]`` --- the diagonal of the score
  covariance, which is exactly the whitening that makes the ``D^{-1/2}``-whitened score
  covariance ``C_w = D^{-1/2} E[g g^T] D^{-1/2}`` have unit diagonal. The clip has one threshold
  for the block and starts it at ``log 1``, as the dense score block does. It used to start at
  ``log n``, and the SGD is asymmetric: a score with ``g^2 >> D`` raises ``log D`` by up to the
  clip times the gain in one step, while ``g^2 << D`` lowers it by at most half the gain. So one
  early update dominated by a single coordinate could stiffen it for the rest of warmup (irt_2pl
  from a Pathfinder start: ``log D`` +33 at warmup step 3, still +23 at step 2000; ``theta``
  R-hat 3.8; min ESS per gradient 5x lower).

* **Rank-J part ``{v_j, gamma_j}``** by **Sanger's rule** (the Generalized Hebbian Algorithm,
  a deflationary Oja) on the whitened score ``x_w = D^{-1/2} g_c``. Sanger tracks the *ordered*
  top-J eigenvectors of ``C_w`` in ``W`` (columns), re-orthonormalized each step by a thin QR;
  the whitened eigenvalues ``lambda_j = E[(v_j^T x_w)^2]`` are tracked by a running mean and
  give ``gamma_j = max(0, lambda_j - 1)``. Because ``C_w`` has unit diagonal its top eigenvalues
  are ``>= 1``, so ``gamma_j >= 0`` holds for free --- which is exactly what the
  ``M = diag(D) + V^T V`` (positive rank-one additions) representation in :mod:`mimcs.hmc.lowrank`
  requires. The clamp at 0 means the rank term can only *stiffen* the top directions; whitened
  directions with variance ``< 1`` are left at the diagonal scale ``D`` (an intentional limit
  of a positive low-rank correction). The whitened score feeding the tracker is itself
  adaptively clipped by its norm (its own quantile threshold, ~10% of steps clipped, as for the
  diagonal SGD), so a transient huge score cannot blow up the eigenvector / eigenvalue estimates.
  By default the rank-J part is tracked not by Sanger but by the held-basis subspace iteration of
  :mod:`mimcs.adaptation._subspace` (``lowrank_tracker="held_basis"``), which does not read the
  warmup's autocorrelation as anisotropy; Sanger does (``lambda ~ 1 + (d - 1) rho^2``) and is
  kept as ``lowrank_tracker="sanger"``.

Under ``mass_target="geometric"`` (:mod:`mimcs.adaptation.score_mass`, ``spec.mass_adapt=
"geometric"``) both pieces follow the geometric mean of the score covariance and the moves' spread
``S``. ``D`` takes the spread-barrier step (minimiser ``sqrt(c E[g^2] / E[u^2])``). The tracker
still picks its directions from the whitened score, but each ``gamma_j`` is the one-dimensional
geometric mean along ``w_j`` --- ``sqrt(lambda_j / lambda^u_j) - 1``, with ``lambda^u_j`` the
mass-whitened spread's second moment along ``w_j`` (an auxiliary tracker stream). Keeping
``gamma = lambda - 1`` would be wrong here: with a geometric ``D`` the whitened score no longer
has unit diagonal, and on the funnel's ``x`` block it is isotropic at ``~E[e^{-v}]``, so ``J``
arbitrary directions would be stiffened straight back to the score's scale.

The two run at slightly separated time scales via a short burn-in (``lowrank_min_samples``):
until then only ``D`` adapts (``gamma = 0``, a pure diagonal mass), so the whitening settles
before the eigenvectors start tracking. All stochastic-approximation state is that of an
:class:`~mimcs.samplers.adapters.Adapter` (``_LowRankAdapter``: pure JAX, kept beside the sampler
state, runnable inside the kernel's compiled program, in the run's own precision; the trackers are
:class:`~mimcs.adaptation._subspace.JaxTracker`); only the packed ``(D, V)`` (with
``V[j] = sqrt(gamma_j) * sqrt(D) * v_j``) crosses into the JAX state at ``ham_params[kinetic.id]``.
(``_LowRankBlock`` and ``_Sanger``, the NumPy form of the same step, stay: the frozen legacy mixin,
the port's replay reference, is built on them.) The shared schedule ``(n + n0)^{-kappa}``
(kappa=0.75, n0=5) drives every update. Smoothing is optional and off by default, as for every
mass adaptation except the learned metrics (:mod:`mimcs.adaptation._ema`): ``mass_ema`` keeps an EMA of the *diagonal* ``D``
(log space) and freezes it for sampling, and ``mass_ema_warmup`` also lets it drive warmup --- the
EMA ``D`` is then both what is written and what whitens the score Sanger sees. The eigenvectors
and ``gamma`` are always their final estimate (subspace/sign averaging is ill-posed). Adaptation
runs during warmup only.
"""

from __future__ import annotations

import math

import numpy as np
import jax
import jax.numpy as jnp

from .._logging import get_logger
from ..samplers.adapters import Adapter, adapter_mixin
from ._stochastic import rm_gain, DEFAULT_KAPPA, DEFAULT_N0
from ._ema import LogEMA, ema_options
from ._subspace import JaxTracker, _NormClip, aux_gamma, make_tracker, tracker_kwargs
from ._geometric import (MAX_LOG_STEP, SPREAD_CONSTANT, SpreadTracker, window_init,
                         window_step)
from .._numerics import log_bound, safe_norm, saturate, score_limit

log = get_logger(__name__)


class _Sanger:
    """Deflationary-Oja (Sanger/GHA) tracker of the top-``J`` eigen-directions and eigenvalues of a
    ``D^{-1/2}``-whitened score covariance ``C_w``. Shared by the constant-``D`` low-rank mass and
    the shaped metric's constant shape ``A`` --- both fit ``A = I + sum_j gamma_j v_j v_j^T`` (with
    ``gamma_j = max(0, lambda_j - 1) >= 0``) to a whitened score. The caller supplies the already-
    whitened score and the Robbins--Monro gain / step count; the whitened score is adaptively
    clipped by its own norm (:class:`~mimcs.adaptation._subspace._NormClip`) so a transient huge
    score cannot blow up the estimates.

    **Reads autocorrelation as anisotropy.** Its subspace moves at an effective gain
    ``lr ||x||^2 ~ lr d``, O(1) through warmup, so on autocorrelated scores ``lambda`` approaches
    ``1 + (d - 1) rho^2`` even on an isotropic target. The held-basis tracker
    (``*_tracker="held_basis"``, the default) does not; see :mod:`mimcs.adaptation._subspace`.
    """

    def __init__(self, n, J, n0, kappa, clip_frac, oja_const):
        self._oja_const = oja_const
        self.W = np.eye(n)[:, :J].copy()             # (n, J): top-J whitened eigenvector est.
        self.lam = np.ones(J)                        # whitened eigenvalue est.  lambda_j
        self._clip = _NormClip(n, n0, kappa, clip_frac)   # whitened-score clip, init log n
        self.lam_aux = None                          # optional aux stream's moments along W
        self._aux_clip = _NormClip(n, n0, kappa, clip_frac)

    @property
    def log_clip_w(self):
        return self._clip.log_clip_w

    def step(self, x_w, lr, count, aux=None):
        """One Sanger step on an already-whitened score ``x_w`` (updates ``W``, ``lam`` in place);
        ``aux`` is an optional second whitened stream read along ``W`` (see ``aux_gamma``)."""
        x_w = self._clip(x_w, count)
        y = self.W.T @ x_w                                       # projections v_j^T x_w
        self.W += (self._oja_const * lr) * (
            np.outer(x_w, y) - self.W @ np.triu(np.outer(y, y)))  # Sanger deflation
        self.W, _ = np.linalg.qr(self.W)                        # re-orthonormalize (drift)
        self.lam += lr * (y ** 2 - self.lam)                    # running whitened eigenvalues
        if aux is not None:
            y_aux = self.W.T @ self._aux_clip(np.asarray(aux, dtype=float), count)
            if self.lam_aux is None:
                self.lam_aux = np.ones(len(self.lam))
            self.lam_aux += lr * (y_aux ** 2 - self.lam_aux)

    def gamma(self):
        """The rank-``J`` stiffenings (>= 0: PD + representable); see ``_subspace.aux_gamma``."""
        return aux_gamma(self.lam, self.lam_aux)


class _LowRankBlock:
    """SGD/Oja state and step for one low-rank kinetic block (size ``n``, rank ``J``)."""

    def __init__(self, n, J, n0, kappa, clip_frac, center_grad, mass_lr_const,
                 oja_const, min_samples, ema=False, ema_warmup=False, tracker="held_basis",
                 tracker_kwargs=None, target="score", spread="difference"):
        self._n0, self._kappa, self._clip_frac = n0, kappa, clip_frac
        # Geometric target (score_mass.py): D by the spread-barrier step, gamma by the geometric
        # mean along each tracked direction (the tracker's auxiliary stream, ``aux_gamma``).
        self.target, self._spread = target, spread
        self._c = SPREAD_CONSTANT[spread]
        self.mean_spread = np.zeros(n)
        self.capped: list = []          # iterations where the trust region bound (_geometric)
        self._center_grad = center_grad
        self._mass_lr_const = mass_lr_const
        self._min_samples = min_samples
        self.mean_grad = np.zeros(n)                 # running score mean (centring)
        self.log_D = np.zeros(n)                     # theta = log D  (D = exp theta)
        # The diagonal SGD's gradient-norm clip, one threshold for the block, starting at log 1
        # as the dense score block's does --- NOT the dimension-scaled log n, which let one update
        # move a single coordinate's log D by up to lr * n (~26 at n = 100) when that coordinate
        # dominated the score norm: a +33 kick on one irt_2pl theta coordinate left its inverse
        # mass ~1e-4 of the posterior variance through all of warmup, since log D only decays at
        # the Robbins--Monro rate (see the module docstring).
        self.log_clip = 0.0
        self._tracker = make_tracker(tracker, n, J, n0, kappa, clip_frac, oja_const,
                                     **(tracker_kwargs or {}))   # low-rank eigen-tracker
        self.count = 0
        # EMA of D (log space) under mass_ema; under mass_ema_warmup it also drives warmup.
        self._ema = LogEMA("diagonal") if (ema or ema_warmup) else None
        self._ema_warmup = bool(ema_warmup)

    def _adaptive_clip(self, norm, log_clip):
        """Adaptive-quantile clip (as in ``ScoreMassAdaptation``): returns the scale factor and
        the updated log-threshold, converging so a ``clip_frac`` fraction of steps are clipped."""
        thr = math.exp(log_clip)
        scale = min(1.0, thr / (norm + 1e-12))
        exceeded = 1.0 if norm > thr else 0.0
        log_clip += rm_gain(self.count, self._n0, self._kappa) * (exceeded - self._clip_frac)
        return scale, log_clip

    def update(self, score, spread=None):
        """One warmup step from this block's score (and, for the geometric target, its raw spread
        vector); returns the packed ``(D, V)`` for the kinetic."""
        self.count += 1
        lr = rm_gain(self.count, self._n0, self._kappa)

        # Centre the score (E[g] -> 0 at stationarity, so the mass fits the covariance).
        g_c = score - self.mean_grad if self._center_grad else score
        if self._center_grad:
            self.mean_grad += lr * (score - self.mean_grad)
        u = None
        if self.target == "geometric":
            if spread is None:
                raise ValueError("the geometric mass target needs a spread vector")
            centre = self._center_grad or self._spread == "marginal"
            u = spread - self.mean_spread if centre else spread
            if centre:
                self.mean_spread += lr * (spread - self.mean_spread)

        # Diagonal D: log-mass SGD, minimiser D = E[g_c^2] (reuse of score_mass._step_diagonal),
        # or the geometric mean sqrt(c E[g^2] / E[u^2]) with the spread term as the barrier.
        D = np.exp(self.log_D)
        grad = 0.5 * ((1.0 if u is None else D * u ** 2 / self._c) - g_c ** 2 / D)
        scale, self.log_clip = self._adaptive_clip(float(np.sqrt(np.sum(grad ** 2))), self.log_clip)
        step = (self._mass_lr_const * lr) * scale * grad
        if u is not None:                                         # trust region (_geometric)
            if np.any(np.abs(step) > MAX_LOG_STEP):
                self.capped.append(self.count)
            step = np.clip(step, -MAX_LOG_STEP, MAX_LOG_STEP)
        self.log_D -= step
        D = np.exp(self.log_D)
        if self._ema is not None:
            self._ema.update(D, lr)                                 # EMA of D in log space
            if self._ema_warmup:
                D = np.asarray(self._ema.value(), float)            # the EMA drives warmup

        # Rank-J part: Sanger/GHA on the whitened score, after the diagonal burn-in. The whitened
        # score is adaptively clipped by its own norm (own threshold) so a transient huge score
        # cannot blow up the eigenvector/eigenvalue estimates -- the diagonal-mass analogue for the
        # low-rank part.
        if self.count > self._min_samples:
            # Tracker on the whitened score; the geometric target also hands it the mass-whitened
            # spread sqrt(D) u / sqrt(c), whose moments along each direction set gamma.
            aux = None if u is None else np.sqrt(D / self._c) * u
            self._tracker.step(g_c / np.sqrt(D), lr, self.count, aux)
        return self._pack(D)

    def _pack(self, D):
        """Pack (D, {v_j}, gamma_j) into lowrank's (D, V) with V[j] = sqrt(gamma_j) sqrt(D) v_j."""
        gamma = self._tracker.gamma()                               # >= 0: PD + representable
        V = np.sqrt(gamma)[:, None] * (np.sqrt(D)[None, :] * self._tracker.W.T)   # (J, n)
        return jnp.asarray(D), jnp.asarray(V)

    def finalized(self):
        """The frozen mass for sampling: the EMA of D (under ``mass_ema``) or the raw D, with the
        final W, gamma."""
        D = np.exp(self.log_D)
        if self._ema is not None and self._ema.value() is not None:
            D = np.asarray(self._ema.value(), float)
        return self._pack(D)


class _LowRankAdapter(Adapter):
    """Every low-rank block's step: :class:`_LowRankBlock.update`, operation for operation, as pure
    functions of a state pytree. ``blocks``: ``(kinetic id, d, kinetic, JaxTracker)``."""

    name = "lowrank"

    def __init__(self, blocks, *, n0, kappa, clip_frac, center_grad, mass_lr_const, min_samples,
                 ema, ema_warmup, target, spread, lag):
        self.blocks = blocks
        self.n0, self.kappa, self.clip_frac = n0, kappa, clip_frac
        self.center_grad, self.mass_lr_const, self.min_samples = (center_grad, mass_lr_const,
                                                                  min_samples)
        self.ema, self.ema_warmup = ema or ema_warmup, ema_warmup
        self.geometric, self.spread, self.k = target == "geometric", spread, lag
        self.c = SPREAD_CONSTANT[spread]

    def init(self, state):
        a = {"blocks": {}}
        if self.geometric and self.spread == "difference":
            a["window"] = window_init(state.coordinate.shape[0], self.k, state.coordinate.dtype)
        for kid, d, _, tracker in self.blocks:
            b = {"count": jnp.zeros((), jnp.int32), "mean_grad": jnp.zeros(d, float),
                 "mean_spread": jnp.zeros(d, float), "log_D": jnp.zeros(d, float),
                 "log_clip": jnp.zeros((), float), "tracker": tracker.init(),
                 "bound": jnp.zeros((), jnp.int32)}
            if self.ema:
                b["ema"], b["ema_set"] = jnp.zeros(d, float), jnp.zeros((), bool)
            a["blocks"][kid] = b
        return a

    def _spread(self, a, info):
        """``SpreadTracker.observe``'s ``u`` (the window advanced in ``a``)."""
        src = info.raw
        if self.spread == "marginal":
            return src.coordinate
        start, end = getattr(src, "start", None), getattr(src, "end", None)
        replaced = getattr(src, "replaced", False)
        if start is None or end is None:
            if info.pre is None:
                raise RuntimeError(
                    "geometric low-rank mass: no move to read. A plain sampler hands the adapter "
                    "the kernel's input (StepInfo.pre); a rung host must pass state.start and "
                    "state.end")
            start, end = info.pre.coordinate, src.coordinate
        a["window"], u, _ = window_step(a["window"], start, end, replaced, self.k)
        return u

    def step(self, a, state, info):
        if not self.blocks:
            return a, state, {}
        a = dict(a)
        spread = self._spread(a, info) if self.geometric else None
        total = sum(state.potential_grads.values())               # total potential gradient
        new, blocks, rec = {}, {}, {}
        for kid, d, kin, tracker in self.blocks:
            b = dict(a["blocks"][kid])
            count = b["count"] + 1
            b["count"] = count
            lr = (count + self.n0) ** (-self.kappa)
            score = kin._gather(total)
            # Centre the score (E[g] -> 0 at stationarity, so the mass fits the covariance).
            g_c = score - b["mean_grad"] if self.center_grad else score
            if self.center_grad:
                b["mean_grad"] = b["mean_grad"] + lr * (score - b["mean_grad"])
            u = None
            if self.geometric:
                s_raw = kin._gather(spread)
                centre = self.center_grad or self.spread == "marginal"
                u = s_raw - b["mean_spread"] if centre else s_raw
                if centre:
                    b["mean_spread"] = b["mean_spread"] + lr * (s_raw - b["mean_spread"])
            # Diagonal D: log-mass SGD with one whole-block norm clip. Squares of the D-whitened
            # score / spread, saturated, and a scaled norm (mimcs._numerics): the gradient is a
            # square, so its plain norm is a fourth power of the whitened score.
            log_D = b["log_D"]
            H = score_limit(log_D.dtype)
            h = saturate(g_c * jnp.exp(-0.5 * log_D), H)
            barrier = 1.0 if u is None else saturate(u * jnp.exp(0.5 * log_D), H) ** 2 / self.c
            grad = 0.5 * (barrier - h ** 2)
            gnorm = safe_norm(grad)
            thr = jnp.exp(b["log_clip"])
            scale = jnp.minimum(1.0, thr / (gnorm + 1e-12))
            b["log_clip"] = b["log_clip"] + lr * ((gnorm > thr).astype(thr.dtype)
                                                  - self.clip_frac)
            step = (self.mass_lr_const * lr) * scale * grad
            if u is not None:                                     # trust region (_geometric)
                rec[f"{kid}/capped"] = jnp.any(jnp.abs(step) > MAX_LOG_STEP)
                step = jnp.clip(step, -MAX_LOG_STEP, MAX_LOG_STEP)
            # log D held to +-B (mimcs._numerics.log_bound), each clamping step counted
            lim = log_bound(log_D.dtype)
            new_log_D = log_D - step
            b["log_D"] = jnp.clip(new_log_D, -lim, lim)
            b["bound"] = b["bound"] + jnp.any(b["log_D"] != new_log_D).astype(jnp.int32)
            log_D = b["log_D"]
            if self.ema:                                          # EMA of D in log space
                b["ema"] = jnp.where(b["ema_set"], b["ema"] + lr * (log_D - b["ema"]), log_D)
                b["ema_set"] = jnp.ones((), bool)
                if self.ema_warmup:
                    log_D = b["ema"]                               # the EMA drives warmup
            D = jnp.exp(log_D)
            # Rank-J part, after the diagonal burn-in: the tracker on the whitened score (whitened
            # in log space; D itself is what the kinetic gets).
            aux = None if u is None else saturate(u * jnp.exp(0.5 * log_D) / np.sqrt(self.c), H)
            x_w = saturate(g_c * jnp.exp(-0.5 * log_D), H)
            b["tracker"] = jax.lax.cond(
                count > self.min_samples,
                lambda s: tracker.step(s, x_w, lr, count, aux),
                lambda s: s, b["tracker"])
            new[kid] = self._pack(tracker, b["tracker"], D)
            blocks[kid] = b
        a["blocks"] = blocks
        return a, state._replace(ham_params={**state.ham_params, **new}), rec

    @staticmethod
    def _pack(tracker, s, D):
        """``(D, V)``, ``V[j] = sqrt(gamma_j) sqrt(D) v_j``."""
        gamma = tracker.gamma(s)
        V = jnp.sqrt(gamma)[:, None] * (jnp.sqrt(D)[None, :] * s["W"].T)
        return D, V

    def finalize(self, a, state):
        """``_LowRankBlock.finalized``: repack with the EMA ``D`` (when set) or the raw one."""
        if not self.blocks:
            return state
        hp = dict(state.ham_params)
        for kid, _, _, tracker in self.blocks:
            b = a["blocks"][kid]
            D = jnp.exp(b["log_D"])
            if self.ema:
                D = jnp.where(b["ema_set"], jnp.exp(b["ema"]), D)
            hp[kid] = self._pack(tracker, b["tracker"], D)
        return state._replace(ham_params=hp)


class _TrackerView:
    """A read-only host view of a block's tracker state, under the legacy trackers' names."""

    def __init__(self, kind, s, gamma):
        self.kind = kind
        for k, v in s.items():
            setattr(self, k, np.asarray(v))
        self._gamma = np.asarray(gamma)
        self.log_clip_w = float(s["log_clip_w"])

    def gamma(self):
        return self._gamma


class _LowRankView:
    """A read-only host view of one low-rank block (``log_D``, ``mean_grad``, ``mean_spread``,
    ``log_clip``, ``count``, ``capped``, ``target``, ``_tracker``, ``_ema``)."""

    class _EMA:
        def __init__(self, avg, is_set):
            self._avg, self._set = avg, bool(is_set)

        def value(self):
            return np.exp(self._avg) if self._set else None

    def __init__(self, b, gamma, kind, target, capped):
        for k in ("log_D", "mean_grad", "mean_spread"):
            setattr(self, k, np.asarray(b[k]))
        self.log_clip, self.count, self.target = float(b["log_clip"]), int(b["count"]), target
        self.capped = [] if capped is None else [int(i) + 1 for i in np.flatnonzero(capped)]
        self._tracker = _TrackerView(kind, b["tracker"], gamma)
        self._ema = self._EMA(np.asarray(b["ema"]), b["ema_set"]) if "ema" in b else None


@adapter_mixin(lambda owner: owner._make_lowrank_adapter())
class LowRankAdaptation:
    """Mixin: adapt each :class:`~mimcs.hmc.LowRankQuadraticKinetic` block's diagonal-plus-rank-J
    mass to its score covariance (diagonal by log-mass SGD, low-rank by a held-basis or Sanger
    tracker)."""

    def _init_hooks(self, **kwargs):
        self._lr_n0 = float(kwargs.get("lowrank_n0", DEFAULT_N0))
        self._lr_kappa = float(kwargs.get("lowrank_kappa", DEFAULT_KAPPA))
        self._lr_clip_frac = float(kwargs.get("lowrank_clip_frac", 0.1))
        self._lr_center_grad = bool(kwargs.get("lowrank_center_grad", True))
        self._lr_mass_lr_const = float(kwargs.get("lowrank_mass_lr_const", 1.0))
        self._lr_oja_const = float(kwargs.get("lowrank_oja_const", 1.0))
        self._lr_min_samples = int(kwargs.get("lowrank_min_samples", 50))
        self._lr_ema, self._lr_ema_warmup = ema_options(kwargs)   # both off by default
        # The rank-J tracker (``_subspace.TRACKERS``) and the held basis's knobs.
        self._lr_tracker = str(kwargs.get("lowrank_tracker", "held_basis"))
        self._lr_tracker_kwargs = tracker_kwargs(kwargs, "lowrank")
        # The fitted target, shared with ScoreMassAdaptation (``mass_target``, :mod:`._geometric`);
        # the tracker parses and validates the options, the window is adapter state.
        self._lr_track = SpreadTracker(kwargs)
        self._lr_target, self._lr_spread = self._lr_track.target, self._lr_track.spread
        super()._init_hooks(**kwargs)

    def _lowrank_kinetics(self):
        """The low-rank kinetic blocks this mixin adapts (rank attribute, mass_mode None). A
        low-rank *shaped* metric block also has a ``rank`` but is adapted by
        :class:`~mimcs.adaptation.ShapedMetricAdaptation`, so it is excluded here."""
        return [k for k in self.kinetics
                if getattr(k, "rank", None) is not None and k.mass_mode is None
                and not getattr(k, "is_shaped", False)]

    def _make_lowrank_adapter(self) -> _LowRankAdapter:
        blocks = []
        n = self.model.coord_dim
        for k in self._lowrank_kinetics():
            d = int(k._gather(jnp.zeros(n)).shape[0])
            tracker = JaxTracker(self._lr_tracker, d, k.rank, self._lr_n0, self._lr_kappa,
                                 self._lr_clip_frac, self._lr_oja_const,
                                 aux=self._lr_target == "geometric", **self._lr_tracker_kwargs)
            blocks.append((k.id, d, k, tracker))
            log.debug("low-rank mass adaptation on block %r: %d coordinate(s), rank %d, %s "
                      "tracker, %s target", k.id, d, k.rank, self._lr_tracker, self._lr_target)
        return _LowRankAdapter(
            blocks, n0=self._lr_n0, kappa=self._lr_kappa, clip_frac=self._lr_clip_frac,
            center_grad=self._lr_center_grad, mass_lr_const=self._lr_mass_lr_const,
            min_samples=self._lr_min_samples, ema=self._lr_ema, ema_warmup=self._lr_ema_warmup,
            target=self._lr_target, spread=self._lr_spread, lag=self._lr_track.k)

    @property
    def _lr_blocks(self) -> dict | None:
        """``{kinetic id: block view}`` on the host (``None`` before the first warmup iteration)."""
        a = self.adaptation_state("lowrank")
        if a is None or not a["blocks"]:
            return None
        rec = self.adaptation_records("lowrank")
        ad = self._adapter_of(LowRankAdaptation)
        trackers = {kid: tr for kid, _, _, tr in ad.blocks}
        return {kid: _LowRankView(b, trackers[kid].gamma(b["tracker"]), self._lr_tracker,
                                  self._lr_target, rec.get(f"{kid}/capped"))
                for kid, b in a["blocks"].items()}

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        super()._warmup_end_hooks(completed, stopped)
        a = self.adaptation_state("lowrank")
        bound = {} if a is None else {kid: int(b["bound"]) for kid, b in a["blocks"].items()
                                      if int(b["bound"])}
        if bound:
            log.warning(
                "low-rank mass: log D reached the precision's bound (+-%.1f nats) and was clamped "
                "on %d step(s) (per block: %s). The scores exceeded what the kinetic can "
                "represent; float64 (jax_enable_x64) holds them.",
                log_bound(jnp.zeros((), float).dtype), sum(bound.values()), bound)
        if self._lr_blocks:
            log.debug("low-rank mass of block(s) %s: frozen for sampling with the %s diagonal and "
                      "the final eigenvectors", sorted(self._lr_blocks),
                      "EMA" if self._lr_ema else "raw")
