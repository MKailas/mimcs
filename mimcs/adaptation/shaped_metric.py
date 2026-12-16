"""Adaptation for the shaped (nondiagonal) learned metric ``M(x) = D(x)^{1/2} A D(x)^{1/2}``.

Adapts each :class:`~mimcs.hmc.block_riemannian.ShapedLearnedBlock` during warmup, **decoupled** and
reusing the existing adapters (``docs/design/07_riemannian_hmc.md``):

* **``D(x)``** by *exactly* the diagonal metric KL-SGD of :class:`~mimcs.adaptation.MetricAdaptation`
  --- the same jitted step (:func:`~mimcs.adaptation.metric._make_kl_step`) and the same per-unit
  clip (:class:`~mimcs.adaptation.metric._PerUnitClip`): one adaptive threshold per target coordinate
  and one per shared leaf, a shared leaf's gradient divided by the coordinates it serves, a
  non-finite unit skipped rather than descended on, and the same optional EMA. Its minimiser is the
  conditional gradient second moment
  ``diag E[g g^T | q_{-i}]``.

  This used to be a separate, cruder step --- one global gradient-norm clip, an undivided
  shared-leaf gradient, no guard, the raw iterate frozen --- and that difference, not the shape, is
  what the `irt_2pl` theta-shape ablation could not rule out (``tests/experiments/writeups/
  irt_two_stage_v2.md``, ``irt_shape_spectra.md``). Sharing the code is what keeps the two from
  drifting apart again.
* **``A``** by feeding the ``D(x)^{-1/2}``-whitened block score to the existing shape adapter --- a
  dense :class:`~mimcs.adaptation.score_mass._ScoreBlock` (``A = K K^T``) or a low-rank tracker
  (``A = I + sum_j gamma_j v_j v_j^T``): the held-basis subspace iteration by default
  (:mod:`mimcs.adaptation._subspace`, which also says why the original Sanger tracker, still
  selectable as ``shaped_tracker="sanger"``, over-reads autocorrelated scores). Because
  ``D`` fits the diagonal, the whitened score has ~unit-variance coordinates, so ``A`` is a
  **correlation** matrix --- well conditioned, which is what keeps the shape adapter stable.

Under ``mass_target="geometric"`` (:mod:`mimcs.adaptation.metric`) ``D(x)`` takes the geometric loss,
and the shape is fitted on the whitened score *and* the whitened spread
``u_w = u * sqrt(1/2 (D(q_new) + D(q_old)))`` --- the matrix counterpart of the diagonal loss's
endpoint average, and the same pre-whitening as the constant low-rank block's ``sqrt(D) u``: a dense
``A`` by the geometric ``_ScoreBlock`` (its multiplicative step), a low-rank one by the tracker's
auxiliary stream (``gamma`` from the geometric mean along each direction).

A short burn-in (``shaped_min_samples``) lets ``D(x)`` settle before ``A`` starts, mirroring
:class:`~mimcs.adaptation.LowRankAdaptation`. As in ``MetricAdaptation`` the block metric is
*conditional* (its conditional score mean is ~zero), so by default the score is used uncentred ---
both ``D`` and ``A`` fit second moments, and the transient large scores are handled by the adapters'
own adaptive clips. ``metric_center_grad`` (the same flag ``MetricAdaptation`` reads, **off** by
default and for the same reason) subtracts a running score mean instead, so they fit covariances;
one centred score feeds *both* ``D(x)`` and ``A``'s whitening, as ``_LowRankBlock`` centres once for
its diagonal and its Sanger step. By default the raw ``D(x)`` iterate drives warmup and whitens
``A``, and an EMA of it is frozen for sampling. The shared EMA keys (:mod:`mimcs.adaptation._ema`)
act on ``D(x)`` as in ``MetricAdaptation``, with the same defaults: ``mass_ema`` (on) freezes an EMA
of the ``D(x)`` parameters for sampling, and ``mass_ema_warmup`` (off) also lets it drive the
simulation and whiten ``A``, so the shape is fitted under the metric the chain actually runs
with. ``A`` itself is always the tracker's final estimate. The
parameters live in ``ham_params[id]`` as
``{"diag": ..., "shape": ...}``; this mixin owns that whole entry (the diagonal ``MetricAdaptation``
skips shaped blocks, which are not ``is_learned``). Adaptation runs during warmup only.

Everything above is the state of an :class:`~mimcs.samplers.adapters.Adapter` (``_ShapedAdapter``:
pure JAX, kept beside the sampler state, runnable inside the kernel's compiled program): ``D(x)``
through the learned metric's own update (:func:`~mimcs.adaptation.metric._metric_unit_update`), the
dense shape through the score mass's block step, the low-rank shape through
:class:`~mimcs.adaptation._subspace.JaxTracker`. The frozen legacy mixin (``tests/_legacy_adaptation.py``)
is the port's replay reference.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from .._logging import get_logger
from ..samplers.adapters import Adapter, adapter_mixin
from ._stochastic import DEFAULT_KAPPA, DEFAULT_N0
from .metric import (_make_kl_step, _make_geometric_step, _make_log_change, _metric_unit_init,
                     _metric_unit_update)
from ._geometric import SpreadTracker, window_init, window_step
from ._ema import ema_options
from .score_mass import _ScoreMassAdapter
from ._subspace import JaxTracker, tracker_kwargs
from .._numerics import saturate, score_limit

log = get_logger(__name__)


class _ShapedAdapter(Adapter):
    """Every shaped block's ``D(x)`` step and, past the burn-in, its shape step on the
    ``D(x)^{-1/2}``-whitened score: the legacy ``ShapedMetricAdaptation`` hook, operation for
    operation. ``blocks``: ``(kinetic, D step fn, D change fn, shape)``, the shape a configured
    :class:`~mimcs.adaptation.score_mass._ScoreMassAdapter` (dense ``A``) or a
    :class:`~mimcs.adaptation._subspace.JaxTracker` (low-rank ``A``)."""

    name = "shaped"

    def __init__(self, blocks, *, n0, kappa, clip_frac, min_samples, center_grad, ema,
                 ema_warmup, track):
        self.blocks = blocks
        self.n0, self.kappa, self.clip_frac, self.min_samples = n0, kappa, clip_frac, min_samples
        self.center_grad, self.ema, self.ema_warmup = center_grad, ema, ema_warmup
        self.geometric, self.spread, self.k, self.point = (track.active, track.spread, track.k,
                                                           track.point)
        self.c = track.c

    def init(self, state):
        n = state.coordinate.shape[0]
        a = {"count": jnp.zeros((), jnp.int32), "blocks": {}}
        if self.center_grad:
            a["mean_grad"] = jnp.zeros(n, float)
        if self.geometric:
            a["spread_mean"] = jnp.zeros(n, float)
            if self.spread == "difference":
                a["window"] = window_init(n, self.k, state.coordinate.dtype)
        for k, _, _, shape in self.blocks:
            b = _metric_unit_init(state.ham_params[k.id]["diag"], k.size, self.ema)
            b["shape"] = (shape.block_init("dense", k.size) if k.shape_kind == "dense"
                          else shape.init())
            a["blocks"][k.id] = b
        return a

    def _spread(self, a, info):
        src = info.raw
        if self.spread == "marginal":
            x = src.coordinate
            return x, x, x
        start, end = getattr(src, "start", None), getattr(src, "end", None)
        replaced = getattr(src, "replaced", False)
        if start is None or end is None:
            if info.pre is None:
                raise RuntimeError(
                    "geometric shaped metric: no move to read. A plain sampler hands the adapter "
                    "the kernel's input (StepInfo.pre); a rung host must pass state.start and "
                    "state.end")
            start, end = info.pre.coordinate, src.coordinate
        a["window"], u, old = window_step(a["window"], start, end, replaced, self.k)
        return u, end, (end if self.point == "new" else old)

    def step(self, a, state, info):
        if not self.blocks:
            return a, state, {}
        a = dict(a)
        geo = self._spread(a, info) if self.geometric else None
        count = a["count"] + 1
        lr = (count + self.n0) ** (-self.kappa)
        q = state.coordinate
        labels = getattr(state, "discrete", None)
        total = sum(state.potential_grads.values())                 # total potential gradient
        if self.center_grad:
            delta = total - a["mean_grad"]
            a["mean_grad"] = a["mean_grad"] + lr * delta
            total = delta
        if geo is not None:
            u, q_new, q_old = geo
            if self.spread == "marginal" or self.center_grad:
                centred = u - a["spread_mean"]
                a["spread_mean"] = a["spread_mean"] + lr * centred
                u = centred
            geo = (q_new, q_old, u)
        new_ham, blocks = dict(state.ham_params), {}
        for k, step_fn, change_fn, shape in self.blocks:
            b = a["blocks"][k.id]
            shape_params = state.ham_params[k.id]["shape"]
            old = b["params"]
            # 1) D(x): MetricAdaptation's per-unit clipped KL-SGD step on the raw D-expr iterate.
            if geo is None:
                g, gnorm, shared = step_fn(old, shape_params, q, labels, total, lr)
                change = None
            else:
                g, gnorm, shared = step_fn(old, shape_params, q, geo[0], geo[1], labels, total,
                                           geo[2])
                change = (lambda new, old=old, change_fn=change_fn:
                          change_fn(old, new, labels, q, geo[0], geo[1]))
            shape_state = b["shape"]
            b, drive = _metric_unit_update(dict(b, shape=None), old, g, gnorm, shared, lr,
                                           self.clip_frac, k.size, change, self.ema,
                                           self.ema_warmup)

            # 2) whiten the block score by the driving D(x); 3) adapt A after the D burn-in.
            def adapt_shape(ss, k=k, shape=shape, drive=drive):
                # Whitened in log space: D(x) itself overflows float32 at log D > 88.
                log_D = k._log_D(q, labels, drive)
                H = score_limit(log_D.dtype)
                h = saturate(total[k.s:k.e] * jnp.exp(-0.5 * log_D), H)   # D^{-1/2}-whitened
                u_w = None
                if geo is not None:
                    # sqrt((D_new + D_old) / 2), as a log-sum-exp
                    log_mid = jnp.logaddexp(k._log_D(geo[0], labels, drive),
                                            k._log_D(geo[1], labels, drive)) - np.log(2.0)
                    u_w = saturate(geo[2][k.s:k.e] * jnp.exp(0.5 * log_mid), H)
                if k.shape_kind == "dense":
                    ss, _, _, _, _ = shape._block("dense", ss, h, u_w, lr, 1.0)
                    return ss, ss["K"]
                ss = shape.step(ss, h, lr, count,
                                None if u_w is None else u_w / jnp.sqrt(self.c))
                return ss, (ss["W"], shape.gamma(ss))

            shape_state, shape_out = jax.lax.cond(
                count > self.min_samples, adapt_shape,
                lambda ss: (ss, jax.tree.map(lambda x: jnp.asarray(x), shape_params)),
                shape_state)
            b["shape"] = shape_state
            new_ham[k.id] = {"diag": drive, "shape": shape_out}
            blocks[k.id] = b
        a.update(count=count, blocks=blocks)
        return a, state._replace(ham_params=new_ham), {}

    def finalize(self, a, state):
        """Freeze each block's EMA ``D(x)`` (``mass_ema``), keeping its shape."""
        if not self.ema or not self.blocks:
            return state
        hp = dict(state.ham_params)
        for k, _, _, _ in self.blocks:
            b = a["blocks"][k.id]
            diag = jax.tree.map(lambda e, x: jnp.where(b["ema_set"], e, x), b["ema"],
                                hp[k.id]["diag"])
            hp[k.id] = {"diag": diag, "shape": hp[k.id]["shape"]}
        return state._replace(ham_params=hp)


class _ShapeView:
    """A read-only host view of a block's shape adapter: the dense block's ``K``/``S``/... or the
    tracker's ``W``/``lam``/``lam_aux``/... (``gamma()`` for a tracker)."""

    def __init__(self, s, gamma=None):
        for k, v in s.items():
            setattr(self, k, np.asarray(v))
        self._gamma = gamma
        if "lam_aux" not in s:
            self.lam_aux = None

    def gamma(self):
        return None if self._gamma is None else np.asarray(self._gamma)


@adapter_mixin(lambda owner: owner._make_shaped_adapter())
class ShapedMetricAdaptation:
    """Mixin: adapt each shaped-metric block's ``D(x)`` (diagonal KL) and constant shape ``A``."""

    def _init_hooks(self, **kwargs):
        self._shp_kappa = float(kwargs.get("shaped_kappa", DEFAULT_KAPPA))
        self._shp_n0 = float(kwargs.get("shaped_n0", DEFAULT_N0))
        self._shp_clip_frac = float(kwargs.get("shaped_clip_frac", 0.1))
        self._shp_oja_const = float(kwargs.get("shaped_oja_const", 1.0))
        # The low-rank shape's tracker (``_subspace.TRACKERS``) and the held basis's knobs.
        self._shp_tracker = str(kwargs.get("shaped_tracker", "held_basis"))
        self._shp_tracker_kwargs = tracker_kwargs(kwargs, "shaped")
        self._shp_min_samples = int(kwargs.get("shaped_min_samples", 50))
        # Likewise `metric_center_grad` (off by default): fit covariances rather than second moments.
        self._shp_center_grad = bool(kwargs.get("metric_center_grad", False))
        # And the shared EMA keys, with MetricAdaptation's defaults: an EMA of D(x) frozen for
        # sampling (on) / also driving warmup and whitening A (off).
        self._shp_ema_on, self._shp_ema_warmup = ema_options(kwargs, sample_default=True)
        # The fitted target (``mass_target``): under "geometric", D(x) takes the geometric loss and
        # the shape A is fitted on the D-whitened score *and* the D-whitened spread (_geometric).
        self._shp_track = SpreadTracker(kwargs, learned=True)
        super()._init_hooks(**kwargs)

    def _shaped_blocks(self):
        return [k for k in self.kinetics if getattr(k, "is_shaped", False)]

    def _make_diag_step(self, block):
        """The shared KL step on the ``D(x)`` params, with the current shape as an argument (the
        geometric loss under ``mass_target="geometric"``)."""
        if self._shp_track.active:
            c = self._shp_track.c
            return _make_geometric_step(
                lambda dp, shape, q, qn, qo, labels, score, u: block.geometric_loss(
                    {"diag": dp, "shape": shape}, q, qn, qo, labels, score, u, c),
                block.size)
        return _make_kl_step(
            lambda dp, shape, q, labels, score, lr: block.metric_loss(
                {"diag": dp, "shape": shape}, q, labels, score),
            block.size)

    def _new_shape_adapter(self, block):
        """The shape's adapter: the score mass's dense block step (``A = K K^T``; centring off ---
        the score is whitened here --- and the geometric step under that target), or a tracker."""
        if block.shape_kind == "dense":
            return _ScoreMassAdapter(
                [], n0=self._shp_n0, kappa=self._shp_kappa, clip_frac=self._shp_clip_frac,
                center_grad=False, ema=False, ema_warmup=False,
                target="geometric" if self._shp_track.active else "score",
                spread=self._shp_track.spread, lag=self._shp_track.k, dense_step="cholesky",
                keep_clip_history=False)
        return JaxTracker(self._shp_tracker, block.size, block.rank, self._shp_n0,
                          self._shp_kappa, self._shp_clip_frac, self._shp_oja_const,
                          aux=self._shp_track.active, **self._shp_tracker_kwargs)

    def _make_shaped_adapter(self) -> _ShapedAdapter:
        blocks = []
        for k in self._shaped_blocks():
            change = (_make_log_change(lambda dp, x, lab, k=k: k._log_D(x, lab, dp))
                      if self._shp_track.active else None)
            blocks.append((k, self._make_diag_step(k), change, self._new_shape_adapter(k)))
            log.debug("shaped-metric adaptation on block %r: %d coordinate(s), %s shape, which "
                      "starts after a %d-iteration D(x) burn-in", k.id, k.size, k.shape_kind,
                      self._shp_min_samples)
        return _ShapedAdapter(
            blocks, n0=self._shp_n0, kappa=self._shp_kappa, clip_frac=self._shp_clip_frac,
            min_samples=self._shp_min_samples, center_grad=self._shp_center_grad,
            ema=self._shp_ema_on, ema_warmup=self._shp_ema_warmup, track=self._shp_track)

    # --- accessors over the adapter state (host copies) ---

    def _shp_blocks_state(self) -> dict:
        a = self.adaptation_state("shaped")
        return {} if a is None else a["blocks"]

    @property
    def _shp_count(self) -> int:
        a = self.adaptation_state("shaped")
        return 0 if a is None else int(a["count"])

    @property
    def _shp_diag(self) -> dict:
        """The raw ``D(x)`` iterate per block."""
        return {kid: b["params"] for kid, b in self._shp_blocks_state().items()}

    @property
    def _shp_ema(self) -> dict:
        """The EMA of ``D(x)`` per block, for blocks that have one."""
        return {kid: b["ema"] for kid, b in self._shp_blocks_state().items()
                if "ema" in b and bool(b["ema_set"])}

    @property
    def _shp_mean_grad(self):
        a = self.adaptation_state("shaped")
        return None if a is None else a.get("mean_grad")

    @property
    def _shp_capped(self) -> dict:
        return {kid: int(b["capped"]) for kid, b in self._shp_blocks_state().items()
                if int(b["capped"])}

    @property
    def _shp_shape(self) -> dict:
        """A host view of each block's shape adapter state (dense block or tracker)."""
        out = {}
        blocks = self._shp_blocks_state()
        if not blocks:
            return out
        ad = self._adapter_of(ShapedMetricAdaptation)
        for k, _, _, shape in ad.blocks:
            s = blocks[k.id]["shape"]
            out[k.id] = _ShapeView(s, shape.gamma(s) if isinstance(shape, JaxTracker) else None)
        return out

    def shaped_nonfinite_count(self, block_id: str | None = None) -> int:
        """Non-finite ``D(x)`` gradient units skipped (as :meth:`MetricAdaptation.metric_nonfinite_count`)."""
        blocks = self._shp_blocks_state()
        if block_id is not None:
            b = blocks.get(block_id)
            return 0 if b is None else int(b["nonfinite"])
        return int(sum(int(b["nonfinite"]) for b in blocks.values()))

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        super()._warmup_end_hooks(completed, stopped)
        skipped = self.shaped_nonfinite_count()
        if skipped:
            per_block = {kid: int(b["nonfinite"]) for kid, b in self._shp_blocks_state().items()}
            log.warning(
                "shaped metric: %d D(x) adaptation unit(s) over %d warmup iteration(s) were "
                "skipped for a non-finite KL gradient (per block: %s) --- usually a pathological "
                "initial fit.", skipped, self._shp_count, per_block)
        bound = {kid: int(b["shape"]["bound"]) for kid, b in self._shp_blocks_state().items()
                 if "bound" in b["shape"] and int(b["shape"]["bound"])}
        if bound:
            log.warning(
                "shaped metric: the dense shape's factor diagonal reached the precision's bound and "
                "was clamped on %d step(s) (per block: %s).", sum(bound.values()), bound)
        if self._shp_ema_on and self._shp_ema:
            log.debug("the EMA D(x) of shaped block(s) %s, after %d update(s), is frozen for "
                      "sampling", sorted(self._shp_ema), self._shp_count)
