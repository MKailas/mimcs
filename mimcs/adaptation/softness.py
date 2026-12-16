"""Adapt the softness of a Hessian-metric block (:class:`~mimcs.hmc.riemannian.HessianMetric`).

The metric clamps the block Hessian's eigenvalues as ``f(lambda) = phi(b lambda) / b``. ``1/b`` is a
*curvature scale*: eigenvalues well above it pass through essentially unchanged, those around it or
below (negative ones included) are reshaped into a positive mass. So ``1/b`` should sit **below the
real positive curvatures** --- not distorting them --- but not so far below that a negative
curvature of comparable size gets no mass at all.

This mixin sets it from the spectrum the chain actually visits. Each warmup iteration it reads the
block Hessian's eigenvalues at the current draw and tracks, by stochastic approximation on the log
scale, the ``softness_quantile`` (default 0.1) quantile ``q`` of the **positive** ones:

    log q  +=  gain_n * (mean_j 1[lambda_j > q] - (1 - quantile))    over the positive lambda_j,

the same running log-quantile the learned-metric clip threshold uses (``_PerUnitClip``), and then
sets ``1/b = q / softness_ratio`` (default 3). With softplus, ``phi(3) / 3 = 1.016``: 90% of the
positive curvatures seen are distorted by under 2%, while a negative curvature of the size of that
10% quantile keeps about 5% of it as mass.

The first update initializes ``log q`` at that draw's own quantile rather than walking there from
the default ``1/b``; a draw with no positive eigenvalue leaves everything unchanged. The gain is
the shared Robbins--Monro ``(n + n0)^{-kappa}`` (``softness_adapt_kappa`` / ``softness_adapt_n0``
in ``algo_kwargs``). ``1/b`` lives in ``ham_params[id]["log_softness"]`` and is frozen, like every
adapted quantity, when warmup ends --- the last iterate *is* the running quantile estimate, so there
is no separate average to freeze.

The running quantile per block is the state of an :class:`~mimcs.samplers.adapters.Adapter` (pure
JAX: the spectrum is computed in-graph, so the update can run inside the kernel's compiled
program, and the quantile of the positive eigenvalues is a ``nanquantile`` over the masked
spectrum, numpy's linear interpolation).
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from .._logging import get_logger
from ..samplers.adapters import Adapter, adapter_mixin
from ._stochastic import DEFAULT_KAPPA, DEFAULT_N0

log = get_logger(__name__)


class _SoftnessAdapter(Adapter):
    """Per Hessian-metric block: the block spectrum at the draw, then the running log-quantile of
    its positive eigenvalues (initialised at the first draw that has any), written as
    ``log_softness = log q - log softness_ratio``. A draw with no positive eigenvalue leaves the
    block unchanged."""

    name = "softness"

    def __init__(self, owner, blocks, *, n0, kappa):
        self.owner, self.blocks = owner, blocks
        self.n0, self.kappa = n0, kappa

    def init(self, state):
        z = jnp.zeros((), float)
        return {"count": jnp.zeros((), jnp.int32),
                "blocks": {k.id: {"log_q": z, "first_log_q": z, "has_q": jnp.zeros((), bool)}
                           for k in self.blocks}}

    def step(self, a, state, info):
        if not self.blocks:
            return a, state, {}
        count = a["count"] + 1
        gain = (count + self.n0) ** (-self.kappa)
        # The context the kernel integrated with --- charts, labels and all --- but no kinetic
        # cache (the spectrum reads the potentials only).
        ctx = self.owner.context(state, kinetic_cache=False)
        blocks, hp = {}, dict(state.ham_params)
        for k in self.blocks:
            metric, b = k.metric, a["blocks"][k.id]
            lam = k.spectrum(state.coordinate, ctx)
            # "Positive" above the eigensolver's resolution, n eps max|lam| (the standard
            # numerical-rank tolerance): in float32 an eigenvalue below ~1e-7 |H| is rounding
            # noise of either sign, and on a spectrum spanning more than that it used to enter the
            # positive set and could become the quantile.
            finite = jnp.isfinite(lam)
            tol = (lam.shape[0] * jnp.finfo(lam.dtype).eps
                   * jnp.max(jnp.where(finite, jnp.abs(lam), 0.0)))
            pos = finite & (lam > tol)
            n_pos = jnp.sum(pos)
            first = jnp.log(jnp.nanquantile(jnp.where(pos, lam, jnp.nan),
                                            metric.softness_quantile))
            frac = jnp.sum(pos & (lam > jnp.exp(b["log_q"]))) / jnp.maximum(n_pos, 1)
            stepped = b["log_q"] + gain * (frac - (1.0 - metric.softness_quantile))
            live = n_pos > 0
            log_q = jnp.where(live, jnp.where(b["has_q"], stepped, first), b["log_q"])
            blocks[k.id] = {"log_q": log_q, "has_q": b["has_q"] | live,
                            "first_log_q": jnp.where(live & ~b["has_q"], first,
                                                     b["first_log_q"])}
            params = dict(hp[k.id])
            old = params["log_softness"]
            new = jnp.asarray(log_q - math.log(metric.softness_ratio), jnp.result_type(old))
            params["log_softness"] = jnp.where(live, new, old)
            hp[k.id] = params
        return {"count": count, "blocks": blocks}, state._replace(ham_params=hp), {}


@adapter_mixin(lambda owner: owner._make_softness_adapter())
class HessianSoftnessAdaptation:
    """Mixin: adapt each Hessian-metric block's softness ``1/b`` during warmup."""

    def _init_hooks(self, **kwargs):
        self._softness_kappa = float(kwargs.get("softness_adapt_kappa", DEFAULT_KAPPA))
        self._softness_n0 = float(kwargs.get("softness_adapt_n0", DEFAULT_N0))
        super()._init_hooks(**kwargs)

    def _softness_blocks(self):
        return [k for k in self.kinetics if getattr(k, "adapts_softness", False)]

    def _make_softness_adapter(self) -> _SoftnessAdapter:
        return _SoftnessAdapter(self, self._softness_blocks(), n0=self._softness_n0,
                                kappa=self._softness_kappa)

    def _softness_where(self) -> str:
        """`` at rung k`` on a parallel-tempering adaptation host, empty otherwise."""
        rung = getattr(self, "_rung", None)
        return "" if rung is None else f" at rung {rung}"

    def softness(self, block_id: str):
        """The block's current ``1/b`` --- a float, or one value per rung on a parallel-tempering
        sampler (whose block parameters carry a leading temperature axis)."""
        v = np.exp(np.asarray(self.state.ham_params[block_id]["log_softness"]))
        return float(v) if v.ndim == 0 else v

    # --- host views, under the legacy attribute names ---

    @property
    def _softness_count(self) -> int:
        a = self.adaptation_state("softness")
        return 0 if a is None else int(a["count"])

    @property
    def _softness_log_q(self) -> dict:
        """``{block id: running log-quantile}`` for every block that has started adapting."""
        a = self.adaptation_state("softness")
        if a is None:
            return {}
        return {kid: float(b["log_q"]) for kid, b in a["blocks"].items() if bool(b["has_q"])}

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        super()._warmup_end_hooks(completed, stopped)
        a = self.adaptation_state("softness")
        if a is None:
            return
        for k in self._softness_blocks():
            b = a["blocks"][k.id]
            if bool(b["has_q"]):
                ratio = math.log(k.metric.softness_ratio)
                log.info("Hessian metric %r%s: softness 1/b frozen at %.4g after %d warmup "
                         "update(s) (it started at %.4g)", k.id, self._softness_where(),
                         math.exp(float(b["log_q"]) - ratio), self._softness_count,
                         math.exp(float(b["first_log_q"]) - ratio))
            else:
                log.warning("Hessian metric %r%s: no warmup draw had a positive curvature in "
                            "this block, so its softness 1/b was never adapted and stays at its "
                            "initial value", k.id, self._softness_where())
