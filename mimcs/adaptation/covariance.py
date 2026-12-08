"""Diagonal proposal-covariance adaptation.

A mixin (``docs/design/02_sampler_classes.md``) that learns the running mean and
diagonal variance of the chain in coordinate space and sets the per-coordinate
``proposal_scale`` to the running standard deviation. Combined with
:class:`RobbinsMonroStepSize`, which supplies the global scale, this is a diagonal
adaptive-Metropolis scheme: ``proposal_scale`` captures the relative scales of the
coordinates while ``step_size`` finds the overall magnitude.

The variance is a *stochastic-approximation* running estimate with the shared
Robbins--Monro gain ``(n + n0)^{-kappa}`` (``kappa = 0.75``, ``n0 = 5``; see
:mod:`mimcs.adaptation._stochastic`): ``var <- var + gain * (delta^2 - var)``, weighting
recent draws more than an equal-weight average and staying consistent with the mass-matrix
and metric adaptations.

The running moments and the count are the state of an :class:`~mimcs.samplers.adapters.Adapter`
(pure JAX, runnable inside the kernel's compiled program). Only the resulting ``proposal_scale``
is written into the sampler state. Adaptation is applied during warmup only, and the scale is
updated lazily once enough samples have accumulated to give a non-degenerate estimate.
"""

from __future__ import annotations

import jax.numpy as jnp

from .._logging import get_logger
from ..samplers.adapters import Adapter, adapter_mixin
from ._stochastic import DEFAULT_KAPPA, DEFAULT_N0

log = get_logger(__name__)


class _ProposalCovAdapter(Adapter):
    """The running mean and variance of the coordinate; past ``min_samples`` the proposal scale is
    the running standard deviation (floored)."""

    name = "proposal_cov"

    def __init__(self, *, min_samples, n0, kappa, floor):
        self.min_samples, self.n0, self.kappa, self.floor = min_samples, n0, kappa, floor

    def init(self, state):
        z = jnp.zeros(state.coordinate.shape, float)
        return {"count": jnp.zeros((), jnp.int32), "mean": z, "var": jnp.zeros_like(z)}

    def step(self, a, state, info):
        # Stochastic-approximation running mean / variance (decreasing gain).
        count = a["count"] + 1
        gain = (count + self.n0) ** (-self.kappa)
        delta = state.coordinate - a["mean"]
        mean = a["mean"] + gain * delta
        var = a["var"] + gain * (delta * delta - a["var"])
        old = state.proposal_scale
        scale = jnp.asarray(jnp.sqrt(var + self.floor), jnp.result_type(old))
        state = state._replace(proposal_scale=jnp.where(count > self.min_samples, scale, old))
        return {"count": count, "mean": mean, "var": var}, state, {}


@adapter_mixin(lambda owner: owner._make_proposal_cov_adapter())
class DiagonalCovarianceAdaptation:
    """Mixin: adapt ``state.proposal_scale`` from the running diagonal covariance."""

    def _init_hooks(self, **kwargs):
        self._cov_floor = float(kwargs.get("cov_floor", 1e-8))
        self._cov_min_samples = int(kwargs.get("cov_min_samples", 10))
        self._cov_n0 = float(kwargs.get("cov_adapt_n0", DEFAULT_N0))
        self._cov_kappa = float(kwargs.get("cov_adapt_kappa", DEFAULT_KAPPA))
        super()._init_hooks(**kwargs)
        log.debug("diagonal covariance adaptation over %d coordinate(s); the proposal scale is "
                  "written from iteration %d on", self.model.coord_dim, self._cov_min_samples + 1)

    def _make_proposal_cov_adapter(self) -> _ProposalCovAdapter:
        return _ProposalCovAdapter(min_samples=self._cov_min_samples, n0=self._cov_n0,
                                   kappa=self._cov_kappa, floor=self._cov_floor)

    # --- host views, under the legacy attribute names ---

    @property
    def _cov_count(self) -> int:
        a = self.adaptation_state("proposal_cov")
        return 0 if a is None else int(a["count"])

    @property
    def _cov_mean(self):
        a = self.adaptation_state("proposal_cov")
        return None if a is None else a["mean"]

    @property
    def _cov_var(self):
        a = self.adaptation_state("proposal_cov")
        return None if a is None else a["var"]
