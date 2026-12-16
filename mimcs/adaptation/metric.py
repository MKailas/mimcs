"""Learned-metric adaptation for explicit (block) Riemannian HMC.

A mixin (``docs/design/02_sampler_classes.md``) that adapts a
:class:`~mimcs.hmc.block_riemannian.LearnedDiagonalBlock`'s parameters online during
warmup by stochastic gradient descent on the KL objective

    L_i(phi) = 1/2 sum_d ( log M_i[d](q_{-i}; phi) + g_i[d]^2 / M_i[d](q_{-i}; phi) ),

summed over learned blocks, where ``g_i`` is the current potential gradient (the
"score") restricted to block ``i``. The per-sample minimiser is ``M_i[d] = g_i[d]^2`` and
the expected-loss minimiser is the conditional gradient second moment
``E[g_i[d]^2 | q_{-i}]`` --- the metric that whitens the local geometry. The parametric
log-linear form (sum of exponentials) keeps every ``M_i[d]`` positive automatically.

SGD details (defaults follow what works well in practice, and mirror
:class:`mimcs.adaptation.ScoreMassAdaptation` --- the two implement the same
Kailas--Vihola--Wallin regularizations):

* step size ``(n + n0)^{-kappa}``, ``kappa = 0.75``, ``n0 = 5`` (Robbins--Monro decay);
* gradient clipping at an *adaptive* threshold tracked so that a target fraction (default 10%)
  of steps are clipped --- a stochastic-approximation estimate of the ``(1 - frac)`` quantile of
  the gradient norm, maintained on the log scale (scale-free), updated with the decreasing gain
  ``(n + n0)^{-kappa}`` (the same schedule as :class:`mimcs.adaptation.ScoreMassAdaptation`, which
  worked better than a ``beta``-scaled gain on the hard Poisson random-effects case). The clip is
  **per target coordinate**, not per block: coordinate ``d``'s own gradient (the loss depends on
  ``M_i[d]`` only through that coordinate's own weights/bias, over every additive/multiplicative
  term of the metric expression) is clipped against its OWN threshold, tracked independently of
  every other coordinate's. This decouples the adaptation trajectories -- one coordinate with a
  large gradient no longer scales down every other coordinate's update, exactly mirroring
  :class:`mimcs.adaptation.ScoreMassAdaptation`'s diagonal (non-block-Riemannian) mass, which
  learns as ``d`` independent one-coordinate problems for the same reason. Each coordinate's
  threshold is initialised dimension-aware at ``log p`` (``p`` the number of scalar parameters
  touching that one coordinate -- e.g. 2 for a single ``Exp("v")`` atom's weight+bias -- summed
  over every atom in the expression, the per-coordinate analogue of the old whole-block ``log d``);
* gradient mean estimation (``metric_center_grad``, default **off**): a running mean
  ``mean_grad`` of the score is maintained (same schedule) and the loss uses the *centred*
  score ``g - mean_grad``. This is the same regularization as
  :class:`mimcs.adaptation.ScoreMassAdaptation`, and it is the right one for a *marginal*
  metric (a constant, ``depends_on=[None]`` block): the marginal score is mean-zero at
  stationarity (integration by parts), so ``mean_grad -> 0`` and the centring is inert there
  while removing the transient downhill offset early. It is **off by default** because a
  learned block metric is usually *conditional* (``M_i(q_{-i})``), whose conditional mean
  ``E[g_i | q_{-i}]`` is already zero; subtracting a single marginal mean then injects a
  constant floor ``mean_grad^2`` that distorts the conditional fit (e.g. it flattens the
  funnel metric's ``e^{-v}`` toward a constant). Enable it only for effectively marginal /
  constant blocks.

**The geometric target** (``mass_target="geometric"``, as for the constant masses;
:mod:`mimcs.adaptation.score_mass`, :mod:`._geometric`). The loss becomes

    1/2 sum_d ( g_d^2 / M_d(q) + (u_d^2 / c) * 1/2 (M_d(q_new) + M_d(q_old)) )

(``LearnedDiagonalBlock.geometric_loss``): the score term where the score was computed, and the
spread ``u`` --- the kernel's displacement over the last ``metric_geometric_lag`` steps (default
1), or the centred position for the marginal spread --- evaluated where
``geometric_metric_point`` says: at the newest coordinate (``"new"``, the default, so
``q_old = q_new``) or half at each end of the window (``"split"``). Its fixed point is the
conditional geometric mean ``sqrt(F(q_{-i}) / S(q_{-i}))`` as long as the dependency coordinates
move little within the window; when they decorrelate within it, the spread term blends toward the
marginal one --- hence the lag of 1, against the constant masses' 4. The step goes through the
same per-unit clip and EMA, plus the trust region of the constant masses (``MAX_LOG_STEP``): no
step moves ``log M`` by more than 1 nat at the evaluated points (``_trust_region``), because the
geometric gradient is unbounded on both sides.

The raw iterate, its EMA, the clip thresholds, the mean gradient and the step counter are the state
of an :class:`~mimcs.samplers.adapters.Adapter` (``_MetricAdapter``: pure JAX, kept beside the
sampler state, runnable inside the kernel's compiled program, in the run's own precision); only the
resulting parameters cross into the JAX state. Adaptation runs during warmup only and is frozen for
sampling. The raw SGD iterate drives warmup. (:class:`_PerUnitClip` is the NumPy form of the same
clip, kept for :class:`~mimcs.adaptation.ShapedMetricAdaptation`; the frozen legacy mixin is the
port's replay reference, ``tests/_legacy_adaptation.py``.)

The parameters frozen for sampling are, **by default**, an **exponential moving average** of the
(already log-linear) metric parameters (``mass_ema``, :mod:`mimcs.adaptation._ema`),
``ema_n = ema_{n-1} + eta_n (theta_n - ema_{n-1})`` with the SGD's own Robbins--Monro gain
``eta_n = (n + n0)^{-kappa}``. This is the one mass adaptation where ``mass_ema`` defaults on: the
last raw iterate is measured to be unsafe to sample with (PT on Neal's funnel, 2 of 6 seeds
diverging on every transition). ``mass_ema=False`` samples with the raw iterate instead.
``mass_ema_warmup`` also lets the EMA **drive warmup**: the SGD still advances the raw
iterate, but the chain is simulated with the EMA. :class:`~mimcs.adaptation.ShapedMetricAdaptation`
reads the same keys for its ``D(x)`` and, under ``mass_ema_warmup``, also whitens the shape ``A``
by the EMA, so the shape is fitted under the metric the chain actually runs with. (Until 2026-09
the default froze a *uniform* mean of the parameters from the first update, under ``mass_polyak``.)
"""

from __future__ import annotations

import math

import numpy as np
import jax
import jax.numpy as jnp

from .._logging import get_logger
from ..samplers.adapters import Adapter, adapter_mixin
from ._stochastic import rm_gain, DEFAULT_KAPPA, DEFAULT_N0
from ._ema import ema_options, tree_ema
from ._geometric import MAX_LOG_STEP, SpreadTracker, window_init, window_step
from .._numerics import safe_norm

log = get_logger(__name__)


def _is_shared(leaf, block_dim: int) -> bool:
    """Is this leaf **shared** across the block's coordinates (axis 0 of length 1)?

    Every atom's ``W``/``b`` is shaped ``(rows, ...)`` with ``rows`` either ``block_dim`` (one
    value per coordinate) or ``1`` (one value serving them all --- ``shared_weights`` /
    ``shared_bias`` in ``mimcs/hmc/metric_expr.py``); ``Sum``/``Product`` only nest
    already-atom-shaped params. A block of dimension 1 is read as per-coordinate, since there is
    then nothing to share it with.
    """
    return block_dim != 1 and int(leaf.shape[0]) == 1


def _coords_served(leaf, block_dim: int) -> int:
    """How many of the block's coordinates one row of this leaf serves: 1, or ``block_dim``."""
    return block_dim // int(leaf.shape[0])


def _per_coord_size(params, block_dim: int) -> int:
    """How many scalar parameters apply to ONE coordinate of a learned metric's block.

    Counts the **per-coordinate** leaves only (summed over their trailing axes): a shared leaf
    applies to every coordinate at once and is its own update unit, with its own clip threshold,
    so counting it here would inflate the per-coordinate dimension-aware threshold init."""
    return sum(int(np.prod(leaf.shape[1:])) for leaf in jax.tree_util.tree_leaves(params)
               if not _is_shared(leaf, block_dim))


def _make_kl_step(loss, block_dim: int):
    """A jitted KL-SGD gradient step: ``step(params, *args) -> (g, per_coord_norm, shared_norms)``.

    ``loss(params, *args)`` is the block's metric loss. Shared by the plain learned metric
    (:class:`MetricAdaptation`) and the shaped metric's ``D(x)``
    (:class:`~mimcs.adaptation.shaped_metric.ShapedMetricAdaptation`), so the two cannot drift
    apart again: the shaped adapter used to take a single global-norm step with an undivided
    shared-leaf gradient, and on `irt_2pl` that path, not the plain one, broke stage 2
    (``tests/experiments/writeups/irt_two_stage_v2.md``).

    Two kinds of update unit, and they must not be mixed. A per-coordinate leaf's row ``j``
    belongs to coordinate ``j`` alone, so summing its trailing axes and then across such leaves
    gives that coordinate's own norm --- a ``(block_dim,)`` vector. A **shared** leaf belongs to no
    single coordinate: its gradient is the sum over every coordinate it serves, so it gets its own
    scalar norm. Letting it into the per-coordinate sum is not a shape error, it is a silent one
    --- Python's ``sum`` broadcasts the ``(1,)`` term into the ``(block_dim,)`` accumulator and every
    coordinate's "own" norm is inflated by the whole block's shared gradient, which is exactly the
    coupling the per-coordinate clip exists to remove.

    A shared leaf's gradient is divided by the number of coordinates it serves. ``L(w) =
    sum_d l_d(w)`` scales the gradient *and* the curvature with that count, so a first-order step
    needs ``eta < 2 / (n h_1)`` where a per-coordinate one needs ``eta < 2 / h_1``; the adaptive
    clip cannot absorb it, because its threshold tracks the observed norm and both sides scale
    together. Dividing is a **per-unit learning rate**, not a change of objective --- the online and
    offline losses are the same *data* term --- and a per-coordinate leaf divides by 1, so nothing
    about the unshared path moves. (The offline fit adds a ridge toward its scale-aware init that
    this does not; see :data:`mimcs.factory.regression.RIDGE_SIGMA`. That asymmetry is deliberate:
    this SGD descending the unpenalised loss through warmup is what removes the ridge's bias.)
    """
    bd = block_dim
    def step(params, *args):
        g = jax.grad(lambda p: loss(p, *args))(params)
        g = jax.tree_util.tree_map(
            lambda leaf: leaf / _coords_served(leaf, bd), g)
        leaves = jax.tree_util.tree_leaves(g)
        per_coord = [leaf for leaf in leaves if not _is_shared(leaf, bd)]
        # Scaled norms (mimcs._numerics.safe_norm): a gradient ~ the squared whitened score sums
        # to a fourth power, which overflowed float32 into an inf that the non-finite guard then
        # *skipped*, where float64 clipped it.
        rows = (safe_norm(jnp.concatenate([leaf.reshape(leaf.shape[0], -1) for leaf in per_coord],
                                          axis=1), axis=1)
                if per_coord else jnp.zeros(bd))
        shared = [safe_norm(leaf) for leaf in leaves if _is_shared(leaf, bd)]
        return g, rows, shared
    return jax.jit(step)


def _make_geometric_step(loss, block_dim: int):
    """:func:`_make_kl_step` for the geometric target's loss --- the same per-unit gradient norms,
    so the same clip and descent apply. ``loss(params, q, q_new, q_old, labels, score, u)``."""
    return _make_kl_step(loss, block_dim)


def _make_log_change(log_metric):
    """A jitted ``max |log M(params_new) - log M(params_old)|`` over the given points, the quantity
    the geometric target's trust region bounds. ``log_metric(params, q, labels) -> (size,)``."""
    def change(p_old, p_new, labels, *points):
        return jnp.max(jnp.stack([jnp.abs(log_metric(p_new, x, labels) - log_metric(p_old, x, labels))
                                  for x in points]))
    return jax.jit(change)


def _trust_region(p_old, p_new, change: float):
    """Shrink the step ``p_new - p_old`` so that ``log M`` moves by at most ``MAX_LOG_STEP`` nats at
    the points it was measured at (:mod:`._geometric`): ``(params, bound)``. ``log M`` is linear in
    the parameters for a single log-linear atom, so the shrink is exact there and first-order
    otherwise. A non-finite change leaves the step alone (the per-unit guard already skipped the
    non-finite units)."""
    change = float(change)
    if not np.isfinite(change) or change <= MAX_LOG_STEP:
        return p_new, False
    s = MAX_LOG_STEP / change
    return jax.tree_util.tree_map(lambda a, b: a + s * (b - a), p_old, p_new), True


class _PerUnitClip:
    """The per-unit adaptive clip, the non-finite guard and the descent for one learned block.

    One threshold **per target coordinate** plus one **per shared leaf**, each a running
    log-quantile of its own gradient norm (see the module docstring), initialised dimension-aware at
    the log of the unit's parameter count. Kept on the Python side, like the rest of the adaptation
    state. Used by :class:`MetricAdaptation` and by the shaped metric's ``D(x)``.
    """

    def __init__(self, params, block_dim: int):
        self.block_dim = block_dim
        # ONE clip threshold PER TARGET COORDINATE, not one for the whole block: each coordinate's
        # own KL-loss gradient touches only its own `p` parameters (the weight(s)/bias of every
        # atom at that coordinate's row), independent of every other coordinate's. Tracking `d`
        # independent thresholds (dimension-aware init log(p), the per-coordinate analogue of the
        # old log(block_dim)) means one coordinate's large gradient no longer scales down every
        # other coordinate's update -- see the module docstring.
        self.p = _per_coord_size(params, block_dim)
        self.log_clip = math.log(max(self.p, 1)) * np.ones(block_dim)
        # A shared leaf is its own update unit, so it gets its own threshold, initialised
        # dimension-aware on ITS parameter count for the same reason.
        self.shared_sizes = [int(leaf.size) for leaf in jax.tree_util.tree_leaves(params)
                             if _is_shared(leaf, block_dim)]
        self.shared_clip = np.array([math.log(max(n, 1)) for n in self.shared_sizes], dtype=float)

    def update(self, params, g, gnorm, shared_norms, lr: float, gain: float, clip_frac: float):
        """One clipped descent step; returns ``(params, n_bad, applied)``.

        ``n_bad`` counts the non-finite units skipped; ``applied`` is False when nothing at all
        was finite, in which case ``params`` is returned untouched and the thresholds do not move.
        """
        gn = np.asarray(gnorm, dtype=float)                       # (block_dim,)
        thr = np.exp(self.log_clip)                               # (block_dim,)
        s_gn = np.asarray([float(v) for v in shared_norms], dtype=float)
        s_thr = np.exp(self.shared_clip)

        # Guard: a non-finite loss gradient AT COORDINATE j means M_j itself went inf/nan (an
        # overflowing exp, typically from a pathological init). Descending on it would poison that
        # coordinate's parameters permanently, so skip only THAT coordinate -- every other
        # coordinate keeps adapting normally, which is the point of decoupling the clip: one
        # pathological coordinate should not also stall the rest of the block.
        finite = np.isfinite(gn)
        s_finite = np.isfinite(s_gn)
        # A shared leaf's skip counts as one unit, not as `block_dim` coordinate-skips: it is one
        # update that did not happen.
        n_bad = int((~finite).sum()) + int((~s_finite).sum())
        # Only bail out when there is nothing at all left to update. A bad *shared* gradient must
        # not freeze the block's per-coordinate leaves (nor the reverse) -- that is the decoupling
        # the per-unit clip exists for.
        if not finite.any() and not s_finite.any():
            return params, n_bad, False

        # Clip each unit's KL-loss gradient at its OWN adaptive threshold, then descend -- a
        # non-finite unit's update is discarded via `jnp.where`, not by zeroing its scale
        # (0 * nan/inf is nan/inf, not 0).
        clip_factor = np.where(finite, np.minimum(1.0, thr / (gn + 1e-12)), 0.0)
        scale_j = jnp.asarray(lr * clip_factor, float)             # (block_dim,)
        finite_j = jnp.asarray(finite)
        s_scale = jnp.asarray(
            lr * np.where(s_finite, np.minimum(1.0, s_thr / (s_gn + 1e-12)), 0.0), float)
        s_finite_j = jnp.asarray(s_finite)

        def _apply(w, gw, s_i):
            """Descend one leaf. The scale is keyed off the LEAF's own row count, never off the
            per-coordinate vector's: reshaping `(block_dim,)` against a `(1, feat)` leaf broadcasts
            the result up to `(block_dim, feat)` and silently un-shares it on the first warmup step
            -- no exception, the declared sharing simply evaporates."""
            if s_i is not None:                       # a shared leaf: one scalar step
                return jnp.where(s_finite_j[s_i], w - s_scale[s_i] * gw, w)
            shape = (gw.shape[0],) + (1,) * (gw.ndim - 1)
            return jnp.where(finite_j.reshape(shape), w - scale_j.reshape(shape) * gw, w)

        # Paired explicitly rather than through a stateful counter inside `tree_map`: the shared
        # norms were collected in `tree_leaves` order, and this is the same order, stated once
        # instead of relied on implicitly.
        p_leaves, treedef = jax.tree_util.tree_flatten(params)
        g_leaves = jax.tree_util.tree_leaves(g)
        slots, nxt = [], 0
        for leaf in p_leaves:
            if _is_shared(leaf, self.block_dim):
                slots.append(nxt)
                nxt += 1
            else:
                slots.append(None)
        params = jax.tree_util.tree_unflatten(
            treedef, [_apply(w, gw, i) for w, gw, i in zip(p_leaves, g_leaves, slots)])

        # Move each unit's running log-quantile of its (raw) gradient norm toward `1 - frac`; a
        # skipped (non-finite) unit counts as "not exceeded" -- its threshold is diagnostic
        # bookkeeping only once skipped, since its scale is zero regardless of the threshold.
        exceeded = np.where(finite, np.asarray(gn > thr, dtype=float), 0.0)
        self.log_clip = self.log_clip + gain * (exceeded - clip_frac)
        if s_gn.size:
            s_exceeded = np.where(s_finite, np.asarray(s_gn > s_thr, dtype=float), 0.0)
            self.shared_clip = self.shared_clip + gain * (s_exceeded - clip_frac)
        return params, n_bad, True


def _per_unit_clip_step(params, g, gnorm, shared_norms, log_clip, shared_clip, lr, gain,
                        clip_frac, block_dim):
    """:meth:`_PerUnitClip.update` as a pure function: ``(params, log_clip, shared_clip, n_bad,
    applied)``. Nothing moves when no unit at all was finite."""
    gn = gnorm
    thr = jnp.exp(log_clip)
    s_gn = (jnp.stack(shared_norms) if shared_norms else jnp.zeros((0,), gn.dtype))
    s_thr = jnp.exp(shared_clip)
    finite, s_finite = jnp.isfinite(gn), jnp.isfinite(s_gn)
    n_bad = jnp.sum(~finite) + jnp.sum(~s_finite)
    applied = jnp.any(finite) | jnp.any(s_finite)
    scale_j = lr * jnp.where(finite, jnp.minimum(1.0, thr / (gn + 1e-12)), 0.0)
    s_scale = lr * jnp.where(s_finite, jnp.minimum(1.0, s_thr / (s_gn + 1e-12)), 0.0)
    p_leaves, treedef = jax.tree_util.tree_flatten(params)
    g_leaves = jax.tree_util.tree_leaves(g)
    out, slot = [], 0
    for w, gw in zip(p_leaves, g_leaves):
        if _is_shared(w, block_dim):                     # a shared leaf: one scalar step
            out.append(jnp.where(s_finite[slot], w - s_scale[slot] * gw, w))
            slot += 1
        else:
            shape = (gw.shape[0],) + (1,) * (gw.ndim - 1)
            out.append(jnp.where(finite.reshape(shape), w - scale_j.reshape(shape) * gw, w))
    stepped = jax.tree_util.tree_unflatten(treedef, out)
    exceeded = jnp.where(finite, (gn > thr).astype(thr.dtype), 0.0)
    new_clip = log_clip + gain * (exceeded - clip_frac)
    s_exceeded = jnp.where(s_finite, (s_gn > s_thr).astype(thr.dtype), 0.0)
    new_shared = shared_clip + gain * (s_exceeded - clip_frac)
    keep = lambda new, old: jax.tree_util.tree_map(lambda x, y: jnp.where(applied, x, y), new, old)
    return (keep(stepped, params), keep(new_clip, log_clip), keep(new_shared, shared_clip),
            n_bad.astype(jnp.int32), applied)


def _metric_unit_update(b, old, g, gnorm, shared, lr, clip_frac, size, change=None,
                        ema=False, ema_warmup=False):
    """One learned block's update after its KL (or geometric) gradient: the per-unit clip, the
    trust region (``change(params) -> max |log M change|``, geometric target only), the counters,
    the raw iterate and the EMA. ``b`` is the block's state dict (updated copy returned) and
    ``old`` its raw iterate; returns ``(b, written)``, ``written`` being what the chain runs with.
    Shared by :class:`_MetricAdapter` and the shaped metric's ``D(x)``."""
    b = dict(b)
    params, b["log_clip"], b["shared_clip"], n_bad, applied = _per_unit_clip_step(
        old, g, gnorm, shared, b["log_clip"], b["shared_clip"], lr, lr, clip_frac, size)
    if change is not None:
        # Trust region (_geometric.MAX_LOG_STEP), on applied steps only.
        c = change(params)
        bound = applied & jnp.isfinite(c) & (c > MAX_LOG_STEP)
        s = jnp.where(bound, MAX_LOG_STEP / jnp.where(bound, c, 1.0), 1.0)
        shrunk = jax.tree_util.tree_map(lambda x, y: x + s * (y - x), old, params)
        params = jax.tree_util.tree_map(lambda x, y: jnp.where(bound, x, y), shrunk, params)
        b["capped"] = b["capped"] + bound.astype(jnp.int32)
    b["nonfinite"] = b["nonfinite"] + n_bad
    b["params"] = params                      # == old where nothing was applied
    written = params
    if ema:
        updated = jax.tree_util.tree_map(
            lambda e, x: jnp.where(b["ema_set"], e + lr * (x - e), x), b["ema"], params)
        b["ema"] = jax.tree_util.tree_map(lambda x, y: jnp.where(applied, x, y),
                                          updated, b["ema"])
        b["ema_set"] = b["ema_set"] | applied
        if ema_warmup:
            written = jax.tree_util.tree_map(
                lambda e, x: jnp.where(b["ema_set"], e, x), b["ema"], params)
    return b, written


def _metric_unit_init(p, size, ema):
    """A learned block's initial update-unit state (see :class:`_PerUnitClip`) from its params."""
    shared = [int(leaf.size) for leaf in jax.tree_util.tree_leaves(p) if _is_shared(leaf, size)]
    b = {"params": p,
         "log_clip": jnp.full(size, math.log(max(_per_coord_size(p, size), 1)), float),
         "shared_clip": jnp.asarray([math.log(max(m, 1)) for m in shared], float
                                    ).reshape(len(shared)),
         "nonfinite": jnp.zeros((), jnp.int32), "capped": jnp.zeros((), jnp.int32)}
    if ema:
        b["ema"], b["ema_set"] = p, jnp.zeros((), bool)
    return b


class _MetricAdapter(Adapter):
    """Every learned block's KL-SGD (or geometric) step: ``MetricAdaptation``'s legacy hook,
    operation for operation, over a state pytree. ``blocks``: ``(kinetic, step fn, change fn)``."""

    name = "metric"

    def __init__(self, blocks, *, n0, kappa, clip_frac, center_grad, ema, ema_warmup, track):
        self.blocks = blocks
        self.n0, self.kappa, self.clip_frac = n0, kappa, clip_frac
        self.center_grad, self.ema, self.ema_warmup = center_grad, ema, ema_warmup
        self.geometric, self.spread, self.k = track.active, track.spread, track.k
        self.point = track.point

    def init(self, state):
        n = state.coordinate.shape[0]
        a = {"count": jnp.zeros((), jnp.int32), "blocks": {}}
        if self.center_grad:
            a["mean_grad"] = jnp.zeros(n, float)
        if self.geometric:
            a["spread_mean"] = jnp.zeros(n, float)
            if self.spread == "difference":
                a["window"] = window_init(n, self.k, state.coordinate.dtype)
        for k, _, _ in self.blocks:
            a["blocks"][k.id] = _metric_unit_init(state.ham_params[k.id], k.size, self.ema)
        return a

    def _spread(self, a, info):
        """``SpreadTracker.observe`` and ``MetricAdaptation._spread_u``: ``(u, q_new, q_old)``."""
        src = info.raw
        if self.spread == "marginal":
            x = src.coordinate
            u, q_new, q_old = x, x, x
        else:
            start, end = getattr(src, "start", None), getattr(src, "end", None)
            replaced = getattr(src, "replaced", False)
            if start is None or end is None:
                if info.pre is None:
                    raise RuntimeError(
                        "geometric metric target: no move to read. A plain sampler hands the "
                        "adapter the kernel's input (StepInfo.pre); a rung host must pass "
                        "state.start and state.end")
                start, end = info.pre.coordinate, src.coordinate
            a["window"], u, old = window_step(a["window"], start, end, replaced, self.k)
            q_new, q_old = end, (end if self.point == "new" else old)
        return u, q_new, q_old

    def step(self, a, state, info):
        if not self.blocks:
            return a, state, {}
        a = dict(a)
        geo = None
        if self.geometric:
            u, q_new, q_old = self._spread(a, info)
        count = a["count"] + 1
        lr = (count + self.n0) ** (-self.kappa)
        score = sum(state.potential_grads.values())             # total potential gradient at q
        if self.center_grad:
            # Centre by the score's running mean (E[score] -> 0 at stationarity).
            delta = score - a["mean_grad"]
            a["mean_grad"] = a["mean_grad"] + lr * delta
            score = delta
        if self.geometric:
            if self.spread == "marginal" or self.center_grad:
                centred = u - a["spread_mean"]
                a["spread_mean"] = a["spread_mean"] + lr * centred
                u = centred
            geo = (q_new, q_old, u)
        q = state.coordinate
        labels = getattr(state, "discrete", None)
        new_ham, blocks = dict(state.ham_params), {}
        for k, step_fn, change_fn in self.blocks:
            b = a["blocks"][k.id]
            old = b["params"]
            if geo is None:
                g, gnorm, shared = step_fn(old, q, labels, score, lr)
                change = None
            else:
                g, gnorm, shared = step_fn(old, q, geo[0], geo[1], labels, score, geo[2])
                change = (lambda new, old=old, change_fn=change_fn:
                          change_fn(old, new, labels, q, geo[0], geo[1]))
            b, written = _metric_unit_update(b, old, g, gnorm, shared, lr, self.clip_frac, k.size,
                                             change, self.ema, self.ema_warmup)
            new_ham[k.id] = written
            blocks[k.id] = b
        a.update(count=count, blocks=blocks)
        return a, state._replace(ham_params=new_ham), {}

    def finalize(self, a, state):
        if not self.ema or not self.blocks:
            return state
        hp = dict(state.ham_params)
        for k, _, _ in self.blocks:
            b = a["blocks"][k.id]
            hp[k.id] = jax.tree_util.tree_map(lambda e, x: jnp.where(b["ema_set"], e, x),
                                              b["ema"], hp[k.id])
        return state._replace(ham_params=hp)


@adapter_mixin(lambda owner: owner._make_metric_adapter())
class MetricAdaptation:
    """Mixin: SGD-adapt the kinetic's learned diagonal-metric parameters during warmup."""

    def _init_hooks(self, **kwargs):
        self._metric_kappa = float(kwargs.get("metric_adapt_kappa", DEFAULT_KAPPA))
        self._metric_n0 = float(kwargs.get("metric_adapt_n0", DEFAULT_N0))
        self._metric_clip_frac = float(kwargs.get("metric_clip_frac", 0.1))
        self._metric_center_grad = bool(kwargs.get("metric_center_grad", False))
        # An EMA of the params frozen for sampling (ON by default here, unlike the other masses:
        # the raw last iterate is unsafe to sample with) / also driving warmup (off).
        # ShapedMetricAdaptation reads the same keys with the same defaults.
        self._metric_ema_on, self._metric_ema_warmup = ema_options(kwargs, sample_default=True)
        # The fitted target (``mass_target``, as for the constant masses): the score's KL, or the
        # geometric mean with the spread of the kernel's moves (:mod:`._geometric`). The tracker
        # only parses and validates the options; the window is adapter state.
        self._metric_track = SpreadTracker(kwargs, learned=True)
        super()._init_hooks(**kwargs)

    def _learned_blocks(self):
        return [k for k in self.kinetics if getattr(k, "is_learned", False)]

    def _make_step(self, block):
        """The KL-loss gradient step for one learned block: the gradient, the per-coordinate
        gradient norm, and one norm per **shared** leaf (see :func:`_make_kl_step`). Under the
        geometric target the loss is
        :meth:`~mimcs.hmc.block_riemannian.LearnedDiagonalBlock.geometric_loss` with the same
        gradient bookkeeping."""
        if self._metric_track.active:
            c = self._metric_track.c
            return _make_geometric_step(
                lambda p, q, qn, qo, labels, score, u: block.geometric_loss(
                    p, q, qn, qo, labels, score, u, c), block.size)
        return _make_kl_step(
            lambda p, q, labels, score, lr: block.metric_loss(p, q, labels, score), block.size)

    def _make_metric_adapter(self) -> _MetricAdapter:
        blocks = []
        for k in self._learned_blocks():
            change = (_make_log_change(lambda p, x, lab, k=k: k._log_mass(x, lab, p))
                      if self._metric_track.active else None)
            blocks.append((k, self._make_step(k), change))
            log.debug("learned-metric adaptation on block %r (%d coordinate(s))", k.id, k.size)
        return _MetricAdapter(
            blocks, n0=self._metric_n0, kappa=self._metric_kappa,
            clip_frac=self._metric_clip_frac, center_grad=self._metric_center_grad,
            ema=self._metric_ema_on, ema_warmup=self._metric_ema_warmup, track=self._metric_track)

    # --- accessors over the adapter state (host copies) ---

    def _metric_blocks_state(self) -> dict:
        a = self.adaptation_state("metric")
        return {} if a is None else a["blocks"]

    @property
    def _metric_count(self) -> int:
        a = self.adaptation_state("metric")
        return 0 if a is None else int(a["count"])

    @property
    def _metric_params(self) -> dict:
        """The raw SGD iterate per block."""
        return {kid: b["params"] for kid, b in self._metric_blocks_state().items()}

    @property
    def _metric_ema(self) -> dict:
        """The EMA per block, for the blocks that have one (``mass_ema``)."""
        return {kid: b["ema"] for kid, b in self._metric_blocks_state().items()
                if "ema" in b and bool(b["ema_set"])}

    @property
    def _metric_capped(self) -> dict:
        """Trust-region binds per block (geometric target)."""
        return {kid: int(b["capped"]) for kid, b in self._metric_blocks_state().items()
                if int(b["capped"])}

    @property
    def _metric_mean_grad(self):
        a = self.adaptation_state("metric")
        return None if a is None else a.get("mean_grad")

    def metric_nonfinite_count(self, block_id: str | None = None) -> int:
        """How many (iteration, coordinate) pairs were skipped because that coordinate's KL-loss
        gradient was not finite --- the clip is per coordinate (see the module docstring), so this
        counts individual coordinate-skips, not whole-block-step skips: one warmup iteration with
        5 pathological coordinates out of 2000 adds 5, not 1 (a shared leaf's skip counts once).

        Non-zero means some coordinate's metric evaluated to ``inf``/``nan`` --- almost always a
        pathological *initial* metric (e.g. a regression fit whose ``exp`` overflows), since the
        guard keeps every coordinate's parameters finite thereafter. A persistently rising count
        says (some of) the metric never became usable, not that the guard is working."""
        blocks = self._metric_blocks_state()
        if block_id is not None:
            b = blocks.get(block_id)
            return 0 if b is None else int(b["nonfinite"])
        return int(sum(int(b["nonfinite"]) for b in blocks.values()))

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        super()._warmup_end_hooks(completed, stopped)
        skipped = self.metric_nonfinite_count()
        if skipped:
            per_block = {kid: int(b["nonfinite"]) for kid, b in self._metric_blocks_state().items()}
            log.warning(
                "learned metric: %d adaptation step(s) over %d warmup iteration(s) were skipped "
                "for a non-finite KL gradient (per block: %s). The metric evaluated to inf/nan "
                "there --- usually a pathological initial fit; a count that kept rising means it "
                "never became usable.", skipped, self._metric_count, per_block)
        if self._metric_ema_on and self._metric_ema:
            log.debug("the EMA metric of block(s) %s, after %d update(s), is frozen for sampling",
                      sorted(self._metric_ema), self._metric_count)
