"""Score-covariance (KL) mass-matrix adaptation --- diagonal or dense, per block --- and its
geometric-mean variant.

A mixin (``docs/design/02_sampler_classes.md``) that adapts the mass ``M`` of an ordinary
quadratic kinetic to the covariance of the score (the potential gradient ``g = grad_q V``) by
SGD on the KL objective. For a **diagonal** mass,

    L(M) = 1/2 sum_d ( log M_d + g_d^2 / M_d ),

whose per-sample minimiser is ``M_d = g_d^2`` and expected-loss minimiser the score second
moment ``M_d = E[g_d^2]``; the kinetic stores ``M^{-1}``, so the mixin maintains ``theta = log
M`` and writes ``exp(-theta)``. For a **dense** mass the analogous objective is
``L(M) = 1/2 (log det M + g^T M^{-1} g)``, minimised at ``M = E[g g^T]`` (the score covariance).
We SGD on the lower Cholesky ``K`` of the **mass itself** (``M = K K^T``) --- the loss is
``sum log K_ii + 1/2 |K^{-1} g|^2``, with (writing ``w = K^{-1} s``, ``a = K^{-T} w = M^{-1} s``)
gradient ``-a w^T`` on the off-diagonal and ``1 - K_ii a_i w_i`` on ``log K_ii``, and optimum
``K K^T = Cov(g)``. Its diagonal is carried in **log** form (log-Cholesky) to stay positive; each
step costs two triangular solves. :class:`~mimcs.hmc.DenseQuadraticKinetic` stores the lower
Cholesky ``L`` of ``M^{-1}``, formed from ``K`` per step as the transposed ``R`` of a QR of
``K^{-1}`` (:func:`_inverse_factor`), which neither forms ``K K^T`` nor needs its inverse to be
numerically PD.

**The geometric target** (``mass_target="geometric"``; ``spec.mass_adapt="geometric"``). The
score covariance targets conditionals, but a region of high curvature dominates it: on Neal's
funnel the neck sets the ``x`` block's mass to ``E[e^{-v}]``, and the wide part barely moves.
Seyboldt (``nutpie``) fits instead the minimiser of the Fisher divergence,
``tr(M^{-1} F) + tr(M C)`` with ``F`` the score covariance and ``C`` the draws' covariance, which
is the geometric mean ``M = C^{-1} # F`` (``M C M = F``) and balances the neck against the mouth.
``C`` is a marginal quantity, though: on a multimodal target it measures the distance between the
modes. Here ``C`` is replaced by a spread ``S = E[u u^T] / c`` of the kernel's own moves
(:mod:`._geometric`): with ``u = x_t - x_{t-k}`` and ``c = 2``, ``S = Sigma - Gamma_k`` (covariance
minus lag-k autocovariance) for a stationary reversible chain --- ``Sigma`` for independent draws,
the within-mode covariance when mode switches are rare (``k = geometric_lag``, default 4). The
per-draw loss is

    L(M) = 1/2 ( g^T M^{-1} g + u^T M u / c ),

whose expected minimiser is ``M = S^{-1} # F`` exactly. It is the score loss with its log-det
barrier replaced by the spread term: on ``theta = log M`` the diagonal gradient is
``1/2 (M u^2 / c - g^2 / M)`` (a multiplicative, RAM-like update, fixed point
``M = sqrt(c E[g^2] / E[u^2])``). The dense step is its matrix form, taken multiplicatively in
the frame the current mass whitens (``S <- S expm(-lr X / 4)``, ``X = v v^T - w w^T`` of rank 2;
:meth:`_ScoreBlock._step_dense_geometric`) rather than by Euclidean SGD on ``K``: the spread
term's ``K``-gradient grows with the target's scale and ran ``K`` non-PD on a Gaussian with
scales 0.1--10. Everything else (clip, centring, schedule, EMA) is shared, plus a trust region:
no geometric step moves the mass by more than ``MAX_LOG_STEP`` (1) nat in any direction, because
the clip threshold climbs through a far-from-mode transient and the geometric gradient, unlike the
score's, has no brake of its own (:mod:`._geometric`).
Draws correlated at lag 1 by ``rho`` leave the inverse mass smaller by ``sqrt(1 - rho^k)``; the
square root makes that feedback a contraction (slope 1/2 on the log scale), where a spread-only
fit would be a neutral ratchet.

Parameterizing the **mass** rather than the **inverse** mass is what makes dense adaptation
robust. SGD on ``chol(M^{-1})`` has a gradient ``s u^T`` with ``u = L^T s``, whose norm *grows*
with ``||L||``; under the adaptive clip this is a positive feedback that drives the iterate to a
singular / catastrophically ill-conditioned mass on stiff targets (the enormous scores typical
early in warmup) and never recovers. The ``K`` gradient instead carries ``K^{-1}/K^{-T}``, so its
norm *shrinks* as ``||K||`` grows: an early overshoot relaxes back rather than running away. (The
diagonal mode has no off-diagonal to run away and needs no such care; it stays on ``log M``.)

Like :class:`MassMatrixAdaptation` the mixin is **list-aware**: it adapts *every* diagonal/dense
kinetic block over that block's own coordinate slice (each block keeps its own SGD state; a
single whole-space kinetic is just the one-block case). SGD uses the shared schedule
``(n + n0)^{-kappa}`` (``kappa = 0.75``, ``n0 = 5``; :mod:`mimcs.adaptation._stochastic`). Two
Kailas--Vihola--Wallin regularizations shape the score before it enters the loss (both applying
to either mode):

* **Gradient clipping.** The KL gradient is clipped to an adaptive threshold so a target
  fraction (default 10%) of steps are clipped --- an online log-scale quantile of the gradient
  norm, ``log_clip += gain * (exceeded - clip_frac)``, updated with the converging gain
  ``(n + n0)^{-kappa}`` so heavy-tailed ``g^2`` cannot bias the mass upward from the first steps.
  For a **dense** block this is one threshold on the whole Cholesky-gradient norm (there is
  genuine cross-coordinate structure to protect: an off-diagonal entry mixes a *pair* of
  coordinates, so it cannot be clipped alone), initialised at ``log 1 = 0``. Not ``log d``, as it
  once was. That threshold passed the first gradient unclipped, and the first gradient's norm is
  ``~ d / sqrt 2`` even on unit scores, so the first steps moved ``K`` by ``~0.2 d`` against its
  own ``|K|_F = sqrt d``. A lower-triangular ``K`` with ``O(0.3)`` off-diagonals is exponentially
  ill-conditioned in ``d``: from ``d ~ 50`` the iterate ran away within ~10 steps (cond 1e14+,
  ``LinAlgError`` on forming ``chol(M^{-1})``) even on iid isotropic scores. The threshold still
  adapts up to the real gradient scale; it only no longer *starts* there. For a
  **diagonal** block it is instead ``d`` **independent** thresholds, one per coordinate, each
  tracking only that coordinate's own gradient component (init ``log 1 = 0``, since a lone
  scalar's "norm" is itself) --- so one coordinate's large gradient no longer scales down every
  other coordinate's update. This makes the diagonal mass adapt as ``d`` separate one-coordinate
  score-mass problems, exactly as if each coordinate were its own tiny dense block, rather than
  one norm-coupled ``d``-vector.
* **Gradient mean estimation** (``score_mass_center_grad``, default on). A running mean
  ``mean_grad`` of the score is maintained (same schedule) and the loss uses the *centred*
  score ``g - mean_grad``, so the mass fits the score *covariance* rather than its second
  moment. At stationarity the score is mean-zero (integration by parts), so ``mean_grad -> 0``
  and the centring is inert; early on it removes the transient downhill offset that would
  otherwise inflate the mass and over-damp motion toward the mode.

Each block's SGD state (mass parameters, mean-gradient, clip threshold, EMA) is the state of an
:class:`~mimcs.samplers.adapters.Adapter` (``_ScoreMassAdapter``: pure JAX, kept beside the sampler
state, runnable inside the kernel's compiled program, in the run's own precision); only the mass
parameters cross into the JAX state. Adaptation runs during warmup only. A block's clip-threshold
trajectory is recorded per iteration as its median, minimum and maximum over the block's
coordinates (see :meth:`warmup_log_clip`); the full per-coordinate history is opt-in
(``score_mass_keep_clip_history``). :class:`_ScoreBlock`, the NumPy form of the same step, stays for
:class:`~mimcs.adaptation.ShapedMetricAdaptation`'s dense shape (the frozen legacy mixin is the
port's replay reference, ``tests/_legacy_adaptation.py``).

Smoothing of the mass estimate is **optional and off by default**, as for every mass adaptation
except the learned metrics (``mass_ema`` / ``mass_ema_warmup``, :mod:`mimcs.adaptation._ema`): the
raw SGD iterate is used directly. ``mass_ema`` keeps an exponential moving average of the iterate (see
:class:`_ScoreBlock`) and freezes it for sampling; ``mass_ema_warmup`` also lets it drive warmup.
It is not needed for the targets in our repertoire and slows the mass's learning.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular as _solve_triangular_j
from scipy.linalg import solve_triangular

from .._logging import get_logger
from ..samplers.adapters import Adapter, adapter_mixin
from ._stochastic import rm_gain, DEFAULT_KAPPA, DEFAULT_N0
from ._ema import LogEMA, ema_options
from ._geometric import MAX_LOG_STEP, SPREAD_CONSTANT, SpreadTracker, window_init, window_step
from .._numerics import log_bound, safe_norm, saturate, saturate_norm, score_limit

log = get_logger(__name__)


def _lower_factor(A):
    """The lower Cholesky factor of ``A A^T``, by a QR of ``A^T`` (``A^T = Q R`` gives
    ``A A^T = R^T R``), without forming the product. Rows of ``R`` are sign-flipped so the
    factor's diagonal is positive."""
    R = np.linalg.qr(A.T, mode="r")
    return (np.sign(np.diag(R))[:, None] * R).T


def _inverse_factor(K):
    """``chol(M^{-1})`` from the lower Cholesky ``K`` of ``M = K K^T``: the lower factor of
    ``M^{-1} = K^{-T} K^{-1}``, the transposed ``R`` of a QR of ``K^{-1}`` (one triangular solve).

    It never forms ``K K^T`` nor inverts it. That route, ``chol(inv(K K^T))``, squares the
    condition number and needs the computed inverse to be numerically PD, which it stops being
    from ``cond(K) ~ 1e5`` in float64 (7/8 random 40-d factors). An early transient of a 40-d
    dense block under PT reaches ``cond(K) ~ 1e5--1e9`` for a few dozen updates, after which it
    usually relaxes back to ~1e2, and the Cholesky raised ``LinAlgError`` in it (10/16 PT runs of a
    48-d Gaussian). The QR needs no positive definiteness and loses only ``cond(K)``, not its square
    (``K^T L`` is orthogonal to 3e-7 at ``cond(K) = 1e9``). It does not cure the transient: the
    hottest rung can stay mis-adapted and diverge (6/16 of the same runs; ``TODO.md``)."""
    return _lower_factor(solve_triangular(K, np.eye(K.shape[0]), lower=True).T)


class _ScoreBlock:
    """The KL-SGD score-mass state and step for one diagonal/dense kinetic block.

    Smoothing (``ema=True``) is an **exponential moving average** of the raw SGD iterate with the
    Robbins--Monro gain ``eta_n`` (the Kailas--Vihola--Wallin smoother), taken in the iterate's own
    space: ``log M`` for a diagonal mass, the log-Cholesky of ``K`` (``M = K K^T``) for a dense one
    (:class:`~mimcs.adaptation._ema.LogEMA`). The clip threshold is initialised at ``log 1 = 0``
    (per coordinate for a diagonal block, one for a dense block) and updated with the plain gain
    ``eta_n``.
    """

    def __init__(self, mode, d, n0, kappa, clip_frac, center_grad, ema,
                 mass_lr_const=1.0, target="score", spread="difference", dense_step="cholesky",
                 keep_clip_history=False):
        self.mode = mode
        # The score target's dense optimizer: Euclidean SGD on chol(M) ("cholesky", the default)
        # or the whitened multiplicative step the geometric target always uses.
        if dense_step not in ("cholesky", "multiplicative"):
            raise ValueError(f"score_mass_dense_step={dense_step!r}; expected 'cholesky' or "
                             f"'multiplicative'")
        self._dense_step = dense_step
        self.capped: list = []          # iterations where the trust region bound (_geometric)
        # The geometric target (module docstring): the spread term u^T M u / c replaces the
        # log-det barrier. ``mean_spread`` centres u --- always for the marginal spread (that IS
        # the covariance), under ``center_grad`` for the difference (inert at stationarity, where
        # a move is mean-zero; early on it keeps the drift toward the mode from reading as width).
        self.target = target
        self._spread = spread
        self._c = SPREAD_CONSTANT[spread]
        self.mean_spread = np.zeros(d)
        self._mass_lr_const = float(mass_lr_const)      # c in the mass SGD lr  c*(n0+n)^-kappa
        self._n0, self._kappa, self._clip_frac = n0, kappa, clip_frac
        self._center_grad = center_grad
        self.mean_grad = np.zeros(d)                    # running mean of the score (centring)
        if mode == "dense":
            self.K = np.eye(d)                          # K = chol(M); K = I => M = K K^T = I at start
            self.S = np.eye(d)                          # geometric target: any factor, M = S S^T
            self.K_logdiag = np.zeros(d)                # log of K's diagonal (keeps K PD)
            # One threshold for the whole block, starting at log 1 --- NOT the dimension-scaled
            # log d, which let the first ~10 steps through unclipped and ran K away at d >= 50
            # (see the module docstring).
            self.log_clip = 0.0
        else:
            self.log_mass = np.zeros(d)                 # theta = log(diagonal mass M)
            # ONE clip threshold PER COORDINATE, not one for the whole block: each coordinate's
            # own KL gradient is already a single scalar (d/dtheta_d), so its own "clip norm" has
            # dimension 1 and the dimension-aware init is log(1) = 0. Tracking d independent
            # thresholds (rather than one threshold on the d-vector's norm) means one coordinate
            # with a large gradient no longer scales down every other coordinate's update --- the
            # diagonal mass adapts as d independent one-coordinate problems (see module docstring).
            self.log_clip = np.zeros(d)
        # The threshold's trajectory, as (median, min, max) over the block's coordinates per update
        # (three floats; a dense block's one threshold is all three). The full per-coordinate
        # history is opt-in (``score_mass_keep_clip_history``): for a diagonal block it is a
        # ``(d,)`` vector per iteration --- 200 MB over a 5000-iteration warmup of a 5000-d block.
        self.log_clip_stats: list = []
        self.log_clip_history: list | None = [] if keep_clip_history else None
        # EMA of the raw iterate (log M, or the log-Cholesky of K), or None when smoothing is off.
        self.ema = LogEMA(mode) if ema else None

    def _clip_scale(self, gnorm, count):
        """Adaptive gradient-norm clip: ~clip_frac clipped, threshold converges. Records it.

        Scalar for a dense block (one threshold for the whole Cholesky gradient). A ``(d,)``
        array for a diagonal block: each coordinate tracks its own threshold from its own
        gradient component, independently of every other coordinate.
        """
        thr = np.exp(self.log_clip)
        scale = np.minimum(1.0, thr / (gnorm + 1e-12))
        exceeded = np.asarray(gnorm > thr, dtype=float)
        self.log_clip = self.log_clip + rm_gain(count, self._n0, self._kappa) * (
            exceeded - self._clip_frac)
        lc = self.log_clip
        if np.ndim(lc):
            self.log_clip_stats.append((float(np.median(lc)), float(np.min(lc)), float(np.max(lc))))
        else:
            self.log_clip_stats.append((float(lc),) * 3)
        if self.log_clip_history is not None:
            self.log_clip_history.append(lc)
        return scale

    def update(self, score, count, spread=None):
        """One SGD step from this block's score (and, for the geometric target, its raw spread
        vector: the kernel's move, or the position for the marginal spread); returns the
        kinetic's mass param (``M^{-1}`` diagonal, or the lower Cholesky ``L`` of ``M^{-1}`` for a
        dense block)."""
        # Centre the score by its running mean (E[score] -> 0 at stationarity): the mass then
        # fits the score covariance rather than its second moment.
        centred = score - self.mean_grad if self._center_grad else score
        lr = rm_gain(count, self._n0, self._kappa)
        u = None
        if self.target == "geometric":
            if spread is None:
                raise ValueError("the geometric mass target needs a spread vector")
            centre = self._center_grad or self._spread == "marginal"
            u = spread - self.mean_spread if centre else spread
            if centre:
                self.mean_spread += lr * (spread - self.mean_spread)
        # Mass-parameter SGD learning rate: c * (n0 + n)^{-kappa}. c defaults to 1; c = 1/d
        # normalizes the per-step change of the mass norm to ~1 rather than ~d (the clipped step
        # norm is lr*thr, and thr can be O(d)). The score-mean/EMA smoothers keep the bare schedule.
        mass_lr = self._mass_lr_const * lr
        mass = (self._step_dense(centred, mass_lr, count, u) if self.mode == "dense"
                else self._step_diagonal(centred, mass_lr, count, u))
        if self._center_grad:
            self.mean_grad += lr * (score - self.mean_grad)      # SA running mean
        if self.ema is not None:                                 # fold the raw iterate in
            self.ema.update(self.K if self.mode == "dense" else np.exp(self.log_mass), lr)
        return mass

    def _step_diagonal(self, centred, lr, count, u=None):
        M = np.exp(self.log_mass)
        # dL/dtheta, theta = log M. The score target's barrier is the log det's "1"; the
        # geometric target's is the spread term M u^2 / c (fixed point M = sqrt(E g^2 c / E u^2)).
        barrier = 1.0 if u is None else M * u ** 2 / self._c
        grad = 0.5 * (barrier - centred ** 2 / M)
        # Coordinate-wise clip: each coordinate's gradient (a single scalar) is clipped against
        # its OWN threshold, not the norm of the whole d-vector -- see _clip_scale / __init__.
        scale = self._clip_scale(np.abs(grad), count)
        step = lr * scale * grad
        if u is not None:                                        # trust region (_geometric)
            if np.any(np.abs(step) > MAX_LOG_STEP):
                self.capped.append(count)
            step = np.clip(step, -MAX_LOG_STEP, MAX_LOG_STEP)
        self.log_mass -= step
        return jnp.asarray(np.exp(-self.log_mass))               # M^{-1} for the kinetic

    def _step_dense_multiplicative(self, centred, u, lr, count):
        """The geometric target's dense step: multiplicative, in the whitened frame (RAM-like).

        Euclidean SGD on ``K`` (the score path, :meth:`_step_dense`) is not scale-invariant, and
        the spread term's gradient ``u (K^T u)^T`` grows with the target's scale: on a 20-d
        Gaussian with scales 0.1--10 it drove ``K`` non-PD within warmup. Here the step is taken
        where the current mass is the identity. With ``M = S S^T``, ``w = S^{-1} g`` and
        ``v = S^T u / sqrt(c)``, the loss's gradient in ``Y`` at ``M = S e^Y S^T`` is
        ``X / 2``, ``X = v v^T - w w^T``, and the step is ``S <- S expm(-lr X / 4)``. It is
        affine-invariant, PD by construction, and on a diagonal ``S`` it is exactly the diagonal
        step. ``X`` has rank <= 2, so the exponential is a 2x2 eigenproblem and the update is
        ``O(d^2)``; the clip is on ``|X|_F / 2``, the gradient's norm.

        With ``u=None`` it is the *score* target's step in the same frame (the log-det barrier's
        whitened gradient is ``I``, so ``X = I - w w^T``): the ``score_mass_dense_step=
        "multiplicative"`` option, which separates the optimizer from the target in a study."""
        S = self.S
        d = S.shape[0]
        w = np.linalg.solve(S, centred)
        alpha = 1.0 if u is None else 0.0                        # X = alpha I + (v v^T - w w^T)
        v = np.zeros(d) if u is None else S.T @ u / np.sqrt(self._c)
        if d <= 2:
            lam, E = np.linalg.eigh(np.outer(v, v) - np.outer(w, w))
        else:
            B, _ = np.linalg.qr(np.column_stack([w, v]) if u is not None else w[:, None])
            bv, bw = B.T @ v, B.T @ w
            lam, U = np.linalg.eigh(np.outer(bv, bv) - np.outer(bw, bw))
            E = B @ U
        # eigenvalues of X: alpha + lam on span(E), alpha on the rest
        norm2 = np.sum((alpha + lam) ** 2) + alpha ** 2 * (d - len(lam))
        scale = self._clip_scale(0.5 * float(np.sqrt(norm2)), count)
        t = 0.25 * lr * scale
        # Trust region: M changes by exp(-2 t mu) along each eigen-direction of X (eigenvalue mu),
        # capped at MAX_LOG_STEP nats (see _geometric).
        mu_max = max(float(np.max(np.abs(alpha + lam))), abs(alpha) if d > len(lam) else 0.0)
        if 2.0 * t * mu_max > MAX_LOG_STEP:
            self.capped.append(count)
            t = MAX_LOG_STEP / (2.0 * mu_max)
        SE = S @ E
        S = np.exp(-t * alpha) * (S + (SE * (np.exp(-t * lam) - 1.0)) @ E.T)
        self.S = S
        # Both Cholesky factors by QR rather than chol(S S^T): forming the product squares the
        # condition number, and kilpisjarvi's transient (scores ~1e9, an alpha/beta correlation
        # ~ -1) reached cond(S) ~ 1e11 --- squared, not PD in float64.
        self.K = _lower_factor(S)                                # chol(M), M = S S^T: the EMA's space
        return jnp.asarray(_inverse_factor(self.K))              # chol(M^{-1}) for the kinetic

    def _step_dense(self, centred, lr, count, u=None):
        if u is not None or self._dense_step == "multiplicative":
            return self._step_dense_multiplicative(centred, u, lr, count)
        # SGD on the log-Cholesky of the MASS itself, M = K K^T (Kailas--Vihola--Wallin). Loss
        # sum log K_ii + 1/2 |K^{-1} s|^2, optimum K K^T = Cov(s). With w = K^{-1} s and
        # a = K^{-T} w = M^{-1} s, the gradient of the quadratic term wrt K is -a w^T and the
        # log-diagonal barrier is 1 - K_ii a_i w_i.
        #
        # This is the mass, not the inverse mass: the alternative of SGD on chol(M^{-1}) has a
        # gradient s u^T with u = L^T s, whose norm GROWS with ||L|| -- a positive feedback that,
        # under the adaptive gradient clip, drives the iterate to a singular/ill-conditioned mass
        # on stiff targets (large early scores) and never recovers. Here the gradient carries
        # K^{-1}/K^{-T}, so its norm SHRINKS as ||K|| grows: an overshoot relaxes instead of
        # running away, which makes adaptation robust to the huge scores typical early in warmup.
        K = self.K
        w = solve_triangular(K, centred, lower=True)             # w = K^{-1} s
        a = solve_triangular(K.T, w, lower=False)                # a = K^{-T} w = M^{-1} s
        outer = np.outer(a, w)                                   # a w^T
        g_off = -np.tril(outer, -1)                              # d(1/2|K^{-1}s|^2)/dK offdiag = -(a w^T)
        g_ell = 1.0 - np.diag(K) * np.diag(outer)               # d/d(log K_ii) = 1 - K_ii a_i w_i
        scale = self._clip_scale(float(np.sqrt(np.sum(g_off ** 2) + np.sum(g_ell ** 2))), count)
        self.K_logdiag -= lr * scale * g_ell
        K = np.tril(K, -1) - lr * scale * g_off
        np.fill_diagonal(K, np.exp(self.K_logdiag))
        self.K = K
        return jnp.asarray(_inverse_factor(K))                   # the kinetic's L = chol(M^{-1})

    def frozen(self):
        """The smoothed mass as the kinetic's parameter (``M^{-1}``, or ``chol(M^{-1})`` for a
        dense block) --- to drive warmup or freeze for sampling --- or ``None`` when smoothing is
        off / not yet started."""
        avg = None if self.ema is None else self.ema.value()
        if avg is None:
            return None
        if self.mode == "dense":
            return jnp.asarray(_inverse_factor(avg))                               # chol of M^{-1}
        return jnp.asarray(1.0 / avg)                                              # M^{-1}


# --- the adapter: the same step as _ScoreBlock, in JAX ------------------------------------------- #

def _lower_factor_j(A):
    """:func:`_lower_factor` in JAX."""
    R = jnp.linalg.qr(A.T, mode="r")
    return (jnp.sign(jnp.diag(R))[:, None] * R).T


def _inverse_factor_j(K):
    """:func:`_inverse_factor` in JAX: ``chol(M^{-1})`` by a QR of ``K^{-1}``."""
    eye = jnp.eye(K.shape[0], dtype=K.dtype)
    return _lower_factor_j(_solve_triangular_j(K, eye, lower=True).T)


def _to_log_j(param, dense: bool):
    """:func:`mimcs.adaptation._ema._to_log` in JAX (log, or log-Cholesky for a dense factor)."""
    if dense:
        return jnp.tril(param, -1) + jnp.diag(jnp.log(jnp.diag(param)))
    return jnp.log(param)


def _from_log_j(logparam, dense: bool):
    if dense:
        return jnp.tril(logparam, -1) + jnp.diag(jnp.exp(jnp.diag(logparam)))
    return jnp.exp(logparam)


class _ScoreMassAdapter(Adapter):
    """Every diagonal/dense block's KL-SGD (or geometric) mass step: :class:`_ScoreBlock`'s
    arithmetic, operation for operation, as pure functions of a state pytree.

    ``blocks``: ``(kinetic id, mode, d, lr constant, kinetic)`` per block; the kinetic is only used
    for its ``_gather`` (a static slicing)."""

    name = "score_mass"

    def __init__(self, blocks, *, n0, kappa, clip_frac, center_grad, ema, ema_warmup, target,
                 spread, lag, dense_step, keep_clip_history):
        self.blocks = blocks
        self.n0, self.kappa, self.clip_frac = n0, kappa, clip_frac
        self.center_grad, self.ema, self.ema_warmup = center_grad, ema, ema_warmup
        self.geometric, self.spread, self.k = target == "geometric", spread, lag
        self.c = SPREAD_CONSTANT[spread]
        self.dense_step, self.keep_clip_history = dense_step, keep_clip_history

    # --- state ---

    def init(self, state):
        a = {"count": jnp.zeros((), jnp.int32), "blocks": {}}
        if self.geometric and self.spread == "difference":
            a["window"] = window_init(state.coordinate.shape[0], self.k, state.coordinate.dtype)
        for kid, mode, d, _, _ in self.blocks:
            a["blocks"][kid] = self.block_init(mode, d)
        return a

    def block_init(self, mode, d):
        """One block's initial state (``_ScoreBlock.__init__``): ``K = I`` or ``log M = 0``, the
        threshold at ``log 1``, and a count of the steps the log-mass bound clamped
        (:func:`mimcs._numerics.log_bound`). Also the shaped metric's dense shape
        ``A``."""
        b = {"mean_grad": jnp.zeros(d, float), "mean_spread": jnp.zeros(d, float),
             "bound": jnp.zeros((), jnp.int32)}
        if mode == "dense":
            b.update(K=jnp.eye(d, dtype=float), K_logdiag=jnp.zeros(d, float),
                     log_clip=jnp.zeros((), float))
        else:
            b.update(log_mass=jnp.zeros(d, float), log_clip=jnp.zeros(d, float))
        if self.ema:
            b["ema"] = jnp.zeros((d, d) if mode == "dense" else (d,), float)
            b["ema_set"] = jnp.zeros((), bool)
        return b

    # --- one iteration ---

    def step(self, a, state, info):
        if not self.blocks:
            return a, state, {}
        a = dict(a)
        spread = None
        if self.geometric:
            spread = self._spread(a, info)
        count = a["count"] + 1
        lr = (count + self.n0) ** (-self.kappa)
        total = sum(state.potential_grads.values())               # total potential gradient
        new, blocks, rec = {}, {}, {}
        for kid, mode, d, c, kin in self.blocks:
            score = kin._gather(total)
            u = None if spread is None else kin._gather(spread)
            b, written, capped, stats, lc = self._block(mode, a["blocks"][kid], score, u, lr, c)
            blocks[kid], new[kid] = b, written
            rec[f"{kid}/clip"] = stats
            if capped is not None:
                rec[f"{kid}/capped"] = capped
            if self.keep_clip_history:
                rec[f"{kid}/clip_history"] = lc
        a.update(count=count, blocks=blocks)
        return a, state._replace(ham_params={**state.ham_params, **new}), rec

    def _spread(self, a, info):
        """This step's spread vector over the whole coordinate (``SpreadTracker.observe``),
        advancing the window held in ``a`` in place."""
        src = info.raw
        if self.spread == "marginal":
            return src.coordinate
        start, end = getattr(src, "start", None), getattr(src, "end", None)
        replaced = getattr(src, "replaced", False)
        if start is None or end is None:
            if info.pre is None:
                raise RuntimeError(
                    "geometric mass target: no move to read. A plain sampler hands the adapter "
                    "the kernel's input (StepInfo.pre); a rung host must pass state.start and "
                    "state.end")
            start, end = info.pre.coordinate, src.coordinate
        a["window"], u, _ = window_step(a["window"], start, end, replaced, self.k)
        return u

    def _clip(self, log_clip, gnorm, lr):
        """``_ScoreBlock._clip_scale``: the scale, the new threshold and its (median, min, max)."""
        thr = jnp.exp(log_clip)
        scale = jnp.minimum(1.0, thr / (gnorm + 1e-12))
        exceeded = (gnorm > thr).astype(thr.dtype)
        log_clip = log_clip + lr * (exceeded - self.clip_frac)
        if jnp.ndim(log_clip):
            stats = jnp.stack([jnp.median(log_clip), jnp.min(log_clip), jnp.max(log_clip)])
        else:
            stats = jnp.stack([log_clip] * 3)
        return scale, log_clip, stats

    def _block(self, mode, b, score, spread, lr, c):
        """``_ScoreBlock.update``: ``(block state, written mass param, capped, clip stats,
        log_clip)``."""
        b = dict(b)
        centred = score - b["mean_grad"] if self.center_grad else score
        u = None
        if self.geometric:
            centre = self.center_grad or self.spread == "marginal"
            u = spread - b["mean_spread"] if centre else spread
            if centre:
                b["mean_spread"] = b["mean_spread"] + lr * (spread - b["mean_spread"])
        mass_lr = c * lr
        if mode == "dense":
            if u is not None or self.dense_step == "multiplicative":
                written, capped, stats = self._dense_multiplicative(b, centred, u, mass_lr, lr)
            else:
                written, stats = self._dense_cholesky(b, centred, mass_lr, lr)
                capped = None
        else:
            written, capped, stats = self._diagonal(b, centred, u, mass_lr, lr)
        if self.center_grad:
            b["mean_grad"] = b["mean_grad"] + lr * (score - b["mean_grad"])
        if self.ema:
            x = _to_log_j(b["K"] if mode == "dense" else jnp.exp(b["log_mass"]), mode == "dense")
            b["ema"] = jnp.where(b["ema_set"], b["ema"] + lr * (x - b["ema"]), x)
            b["ema_set"] = jnp.ones((), bool)
            if self.ema_warmup:
                written = self._frozen(mode, b["ema"])
        return b, written, capped, stats, b["log_clip"]

    def _diagonal(self, b, centred, u, lr, clip_lr):
        log_mass = b["log_mass"]
        H = score_limit(log_mass.dtype)
        # dL/dtheta, theta = log M: the log det's "1", or the geometric spread term M u^2 / c ---
        # each square formed from the mass-whitened score / spread, saturated at H (_numerics):
        # g^2 / M overflows in float32 from |g| ~ 1e19, where the whitened form only binds a
        # step the clip has already cut.
        h = saturate(centred * jnp.exp(-0.5 * log_mass), H)
        barrier = 1.0 if u is None else saturate(u * jnp.exp(0.5 * log_mass), H) ** 2 / self.c
        grad = 0.5 * (barrier - h ** 2)
        scale, b["log_clip"], stats = self._clip(b["log_clip"], jnp.abs(grad), clip_lr)
        step = lr * scale * grad
        capped = None
        if u is not None:                                        # trust region (_geometric)
            capped = jnp.any(jnp.abs(step) > MAX_LOG_STEP)
            step = jnp.clip(step, -MAX_LOG_STEP, MAX_LOG_STEP)
        b["log_mass"] = self._bound(b, log_mass - step, log_bound(log_mass.dtype))
        return jnp.exp(-b["log_mass"]), capped, stats

    @staticmethod
    def _bound(b, log_value, limit):
        """``log_value`` clamped to ``+-limit``, each clamping step counted in ``b["bound"]``."""
        clamped = jnp.clip(log_value, -limit, limit)
        b["bound"] = b["bound"] + jnp.any(clamped != log_value).astype(jnp.int32)
        return clamped

    @staticmethod
    def _whitened_solve(K, centred):
        """``w = K^{-1} s`` for the score ``s`` rescaled, if need be, so that ``|w| <= H``
        (``mimcs._numerics.score_limit``): solved at unit scale and scaled back, so neither the solve
        nor the rescale overflows. The dense steps are homogeneous in ``s`` once the clip binds, so
        the rescale leaves their direction, and the clipped step, unchanged."""
        H = score_limit(K.dtype)
        c = jnp.max(jnp.abs(centred))
        c_safe = jnp.where(c > 0, c, 1.0)
        w1 = _solve_triangular_j(K, centred / c_safe, lower=True)
        n1 = safe_norm(w1)
        r = jnp.minimum(c, H / jnp.where(n1 > 0, n1, 1.0))
        return w1 * r

    def _dense_cholesky(self, b, centred, lr, clip_lr):
        K = b["K"]
        w = self._whitened_solve(K, centred)                     # w = K^{-1} s (saturated)
        a_ = _solve_triangular_j(K.T, w, lower=False)            # a = K^{-T} w = M^{-1} s
        outer = jnp.outer(a_, w)
        g_off = -jnp.tril(outer, -1)
        g_ell = 1.0 - jnp.diag(K) * jnp.diag(outer)
        gnorm = safe_norm(jnp.concatenate([g_off.ravel(), g_ell]))   # entries ~ |w|^2
        scale, b["log_clip"], stats = self._clip(b["log_clip"], gnorm, clip_lr)
        b["K_logdiag"] = self._bound(b, b["K_logdiag"] - lr * scale * g_ell,
                                     0.5 * log_bound(K.dtype))
        K = jnp.tril(K, -1) - lr * scale * g_off
        K = K + jnp.diag(jnp.exp(b["K_logdiag"]))               # its diagonal was 0
        b["K"] = K
        return _inverse_factor_j(K), stats

    def _dense_multiplicative(self, b, centred, u, lr, clip_lr):
        # The step is taken from K = chol(M), not from the factor S it produced: the step is
        # invariant under S -> S Q (Q orthogonal: w, v -> Q^T w, Q^T v and S expm(-t X / 4) ->
        # S expm(-t X / 4) Q), so M is unchanged in exact arithmetic, and K allows triangular
        # solves where S needed a general one (on a factor that reached cond 1e11).
        K = b["K"]
        d = K.shape[0]
        H = score_limit(K.dtype)
        w = self._whitened_solve(K, centred)                     # w = K^{-1} s (saturated)
        alpha = 1.0 if u is None else 0.0
        v = (jnp.zeros(d, K.dtype) if u is None
             else saturate_norm(K.T @ u / np.sqrt(self.c), H))
        if d <= 2:
            lam, E = jnp.linalg.eigh(jnp.outer(v, v) - jnp.outer(w, w))
        else:
            B, _ = jnp.linalg.qr(jnp.stack([w, v], axis=1) if u is not None else w[:, None])
            bv, bw = B.T @ v, B.T @ w
            lam, U = jnp.linalg.eigh(jnp.outer(bv, bv) - jnp.outer(bw, bw))
            E = B @ U
        n_lam = lam.shape[0]
        # |X|_F over X's eigenvalues: alpha + lam on span(E), alpha on the rest. lam ~ |w|^2, so
        # a plain sum of squares is a fourth power of the whitened score.
        mu = jnp.concatenate([alpha + lam, jnp.full((d - n_lam,), alpha, lam.dtype)])
        scale, b["log_clip"], stats = self._clip(b["log_clip"], 0.5 * safe_norm(mu), clip_lr)
        t = 0.25 * lr * scale
        mu_max = jnp.max(jnp.abs(alpha + lam))
        if d > n_lam:
            mu_max = jnp.maximum(mu_max, abs(alpha))
        capped = 2.0 * t * mu_max > MAX_LOG_STEP
        t = jnp.where(capped, MAX_LOG_STEP / (2.0 * mu_max), t)
        KE = K @ E
        S = jnp.exp(-t * alpha) * (K + (KE * (jnp.exp(-t * lam) - 1.0)) @ E.T)
        K = _lower_factor_j(S)
        # The factor's diagonal (positive) held to e^(+-B/2), as the Cholesky step's log diagonal.
        lim = 0.5 * log_bound(K.dtype)
        diag = jnp.diag(K)
        held = jnp.clip(diag, np.exp(-lim), np.exp(lim))
        b["bound"] = b["bound"] + jnp.any(held != diag).astype(jnp.int32)
        b["K"] = K + jnp.diag(held - diag)
        return _inverse_factor_j(b["K"]), capped, stats

    def _frozen(self, mode, avg):
        """``_ScoreBlock.frozen``: the kinetic's parameter from the EMA."""
        if mode == "dense":
            return _inverse_factor_j(_from_log_j(avg, True))
        return 1.0 / _from_log_j(avg, False)

    def finalize(self, a, state):
        if not self.ema or not self.blocks:
            return state
        hp = dict(state.ham_params)
        for kid, mode, _, _, _ in self.blocks:
            b = a["blocks"][kid]
            hp[kid] = jnp.where(b["ema_set"], self._frozen(mode, b["ema"]), hp[kid])
        return state._replace(ham_params=hp)


class _BlockView:
    """A read-only host view of one block's adapter state, under the legacy :class:`_ScoreBlock`'s
    attribute names (``log_mass``, ``K``, ``S``, ``mean_grad``, ``mean_spread``, ``log_clip``,
    ``log_clip_stats``, ``log_clip_history``, ``capped``, ``ema``)."""

    class _EMA:
        def __init__(self, avg, is_set, dense):
            self._avg, self._set, self._dense = avg, bool(is_set), dense

        def value(self):
            if not self._set:
                return None
            if self._dense:
                out = np.tril(self._avg, -1).copy()
                out[np.diag_indices_from(out)] = np.exp(np.diag(self._avg))
                return out
            return np.exp(self._avg)

    def __init__(self, mode, b, rec, kid):
        self.mode = mode
        for k in ("log_mass", "K", "K_logdiag", "mean_grad", "mean_spread", "log_clip"):
            if k in b:
                setattr(self, k, np.asarray(b[k]))
        if "K" in b:                    # the multiplicative step's factor: K itself (M = K K^T)
            self.S = self.K
        self.bound = int(b["bound"])    # steps the log-mass bound clamped (_numerics.log_bound)
        stats = rec.get(f"{kid}/clip")
        self.log_clip_stats = [] if stats is None else [tuple(map(float, r)) for r in stats]
        hist = rec.get(f"{kid}/clip_history")
        self.log_clip_history = None if hist is None else list(hist)
        capped = rec.get(f"{kid}/capped")
        self.capped = [] if capped is None else [int(i) + 1 for i in np.flatnonzero(capped)]
        self.ema = (self._EMA(np.asarray(b["ema"]), b["ema_set"], mode == "dense")
                    if "ema" in b else None)


@adapter_mixin(lambda owner: owner._make_score_mass_adapter())
class ScoreMassAdaptation:
    """Mixin: SGD-adapt each diagonal/dense block's mass to its score covariance (KL), or under
    ``mass_target="geometric"`` to its geometric mean with the moves' spread."""

    def _init_hooks(self, **kwargs):
        self._sm_n0 = float(kwargs.get("score_mass_n0", DEFAULT_N0))
        self._sm_kappa = float(kwargs.get("score_mass_kappa", DEFAULT_KAPPA))
        self._sm_clip_frac = float(kwargs.get("score_mass_clip_frac", 0.1))
        self._sm_center_grad = bool(kwargs.get("score_mass_center_grad", True))
        # Constant multiplier c on the mass SGD learning rate c*(n0+n)^-kappa. Default 1; may be
        # a float or the string "1/d" (resolved per block to 1/dim).
        self._sm_lr_const = kwargs.get("score_mass_lr_const", 1.0)
        # Mass smoothing (an EMA of the raw iterate) is OPTIONAL and OFF BY DEFAULT, as for every
        # (non-learned) mass adaptation (mimcs.adaptation._ema): `mass_ema` freezes the EMA for
        # sampling, and `mass_ema_warmup` also lets it drive warmup (and implies `mass_ema`).
        self._sm_ema, self._sm_ema_warmup = ema_options(kwargs)
        # The fitted target: the score covariance, or its geometric mean with a spread
        # (``mass_target="geometric"``, the module docstring and :mod:`._geometric`). The tracker
        # only parses and validates the options here; the window itself is adapter state.
        self._sm_track = SpreadTracker(kwargs)
        self._sm_target, self._sm_spread = self._sm_track.target, self._sm_track.spread
        self._sm_dense_step = kwargs.get("score_mass_dense_step", "cholesky")
        if self._sm_dense_step not in ("cholesky", "multiplicative"):
            raise ValueError(f"score_mass_dense_step={self._sm_dense_step!r}; expected "
                             f"'cholesky' or 'multiplicative'")
        self._sm_keep_clip = bool(kwargs.get("score_mass_keep_clip_history", False))
        super()._init_hooks(**kwargs)

    def _target_label(self):
        return ("score" if self._sm_target == "score"
                else f"geometric ({self._sm_spread} spread)")

    def _score_kinetics(self):
        """The diagonal- and dense-mass kinetic blocks this mixin adapts (may be empty when
        every block carries a learned metric, adapted by :class:`MetricAdaptation` instead)."""
        return [k for k in self.kinetics if k.mass_mode in ("diagonal", "dense")]

    def _make_score_mass_adapter(self) -> _ScoreMassAdapter:
        blocks = []
        n = self.model.coord_dim
        for k in self._score_kinetics():
            d = int(k._gather(jnp.zeros(n)).shape[0])
            c = self._sm_lr_const
            c = 1.0 / d if isinstance(c, str) and c == "1/d" else float(c)
            blocks.append((k.id, k.mass_mode, d, c, k))
            log.debug("%s-mass adaptation on block %r: %s mass over %d coordinate(s), lr constant "
                      "%.3g, centring %s, smoothing %s", self._target_label(), k.id, k.mass_mode,
                      d, c, "on" if self._sm_center_grad else "off",
                      "on" if self._sm_ema else "off")
        return _ScoreMassAdapter(
            blocks, n0=self._sm_n0, kappa=self._sm_kappa, clip_frac=self._sm_clip_frac,
            center_grad=self._sm_center_grad, ema=self._sm_ema, ema_warmup=self._sm_ema_warmup,
            target=self._sm_target, spread=self._sm_spread, lag=self._sm_track.k,
            dense_step=self._sm_dense_step, keep_clip_history=self._sm_keep_clip)

    @property
    def _sm_count(self) -> int:
        a = self.adaptation_state("score_mass")
        return 0 if a is None else int(a["count"])

    @property
    def _sm_blocks(self) -> dict | None:
        """``{kinetic id: block view}`` on the host (``None`` before the first warmup iteration):
        the adapter state and records under the legacy ``_ScoreBlock``'s attribute names."""
        a = self.adaptation_state("score_mass")
        if a is None or not a["blocks"]:
            return None
        rec = self.adaptation_records("score_mass")
        modes = {k.id: k.mass_mode for k in self._score_kinetics()}
        return {kid: _BlockView(modes[kid], b, rec, kid) for kid, b in a["blocks"].items()}

    def warmup_log_clip(self, block_id=None, stat: str = "median") -> np.ndarray:
        """A block's clip-threshold trajectory (the sole / first block if ``block_id`` is None).

        One scalar per warmup iteration. A diagonal block's threshold is PER COORDINATE (a ``(d,)``
        vector each iteration, see :class:`_ScoreBlock`); ``stat`` picks its cross-coordinate
        ``"median"`` (default), ``"min"`` or ``"max"`` at each iteration, so a caller that just
        wants "is it converging" (the diagnostic plot, the tests) gets a single 1-D trajectory, and
        the spread across coordinates is there too. A dense block's single threshold is all three.
        The raw per-coordinate history is kept only with ``score_mass_keep_clip_history=True``
        (``self._sm_blocks[block_id].log_clip_history``).
        """
        col = {"median": 0, "min": 1, "max": 2}.get(stat)
        if col is None:
            raise ValueError(f"stat={stat!r}; expected 'median', 'min' or 'max'")
        if block_id is None:
            ks = self._score_kinetics()
            block_id = ks[0].id if ks else None
        stats = self.adaptation_records("score_mass").get(f"{block_id}/clip")
        return (np.asarray(stats[:, col], dtype=float) if stats is not None
                else np.asarray([], dtype=float))

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        super()._warmup_end_hooks(completed, stopped)
        a = self.adaptation_state("score_mass")
        bound = {} if a is None else {kid: int(b["bound"]) for kid, b in a["blocks"].items()
                                      if int(b["bound"])}
        if bound:
            log.warning(
                "score mass: the log mass reached the precision's bound (+-%.1f nats) and was "
                "clamped on %s step(s) of %d (per block: %s). The scores exceeded what the "
                "kinetic can represent; float64 (jax_enable_x64) holds them.",
                log_bound(jnp.zeros((), float).dtype),
                sum(bound.values()), self._sm_count, bound)
        if self._sm_count:
            log.debug("score mass after %d update(s); %s", self._sm_count,
                      "its EMA is frozen for sampling" if self._sm_ema
                      else "sampling uses the last raw iterate (smoothing is off)")
