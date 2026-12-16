"""Centering (standardizing) reparametrization adaptation.

A mixin (``docs/design/02_sampler_classes.md``) that adapts the ``(mu, sigma)``
hyperparameters of every parameter created with ``centered=True`` (an
:class:`~mimcs.model.EuclideanParameter` or :class:`~mimcs.model.BoundedParameter`).
A centered parameter's coordinate is the *standardized link value* ``q = (z - mu) / sigma``,
where ``z = link(x)`` is the unconstrained value the chart produces before standardizing
(identity for Euclidean, ``log(x - L)`` / logit for bounded). Fitting ``mu`` to the location of
``z`` and ``sigma`` to its scale makes the coordinate target centred and unit-scaled. The link
value ``z`` is chart-invariant (a function of the sample alone), computed as the coordinate
under the identity standardization ``(mu, sigma) = (0, 1)``.

Two estimators of ``(location, scale)`` share the machinery here (:class:`_CenteringBase`),
both on the shared Robbins--Monro schedule ``(n + n0)^{-kappa}`` (``kappa = 0.75``, ``n0 = 5``;
:mod:`mimcs.adaptation._stochastic`):

* :class:`CenteringAdaptation` --- the diagonal running **mean / standard deviation** (the same
  estimator as the mass-matrix adaptation): ``mean <- mean + gain (z - mean)``,
  ``var <- (1 - gain) var + gain (z - mean)^2``, then ``mu = mean``, ``sigma = sqrt(var)``.
* :class:`RobustCenteringAdaptation` --- a **quantile** estimator robust to heavy tails: the
  **median** for location and the **median absolute deviation** (MAD) for scale. Empirical
  variance is very sensitive to how far into the tails the chain happens to reach; the median
  and MAD are not. See that class for the parametrization.

The two objectives are distinct: centering fits the location/scale of the *sample*, while
the score-covariance mass adaptation (:class:`ScoreMassAdaptation`) fits the *gradient*
covariance in the resulting coordinates --- so they are meant to be used together. (With
the empirical-covariance mass adaptation the two would target the same scale and centering
adds little.)

Changing a chart relabels the coordinate of a fixed physical point, so on each update the
mixin recomputes the coordinate from the (unchanged) sample and refreshes the cached
potential values/gradients at the new coordinate. Adaptation runs during warmup only.

The estimators and the count are the state of an :class:`~mimcs.samplers.adapters.Adapter` (pure
JAX, runnable inside the kernel's compiled program): the recharting and the potential reseed run
in-graph, under a ``lax.cond`` that skips them until ``center_min_samples`` draws are in, as the
unit-vector chart adaptation does.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .._logging import get_logger
from ..samplers.adapters import Adapter, adapter_mixin
from ._stochastic import DEFAULT_KAPPA, DEFAULT_N0

log = get_logger(__name__)

# median(|z - median|) = MAD_INV_STD^{-1} * sigma for a Gaussian (Phi^{-1}(0.75) = 0.6744898),
# so sigma = MAD * 1.4826022 recovers the standard deviation from the MAD.
MAD_TO_STD = 1.0 / 0.6744897501960817


class _CenteringAdapter(Adapter):
    """The link value ``z`` (the coordinate under the identity standardization), folded into the
    owner's location/scale estimator; past ``min_samples``, the centered slices recharted to
    ``(z - mu) / sigma`` and the potentials reseeded there, the sample held fixed."""

    name = "centering"

    def __init__(self, owner, params, identity, *, min_samples, n0, kappa, floor):
        self.owner, self.params, self.identity = owner, params, identity
        self.min_samples, self.n0, self.kappa, self.floor = min_samples, n0, kappa, floor

    def init(self, state):
        z = jnp.zeros(state.coordinate.shape, float)
        return {"count": jnp.zeros((), jnp.int32), "est": self.owner._center_init(z)}

    def step(self, a, state, info):
        if not self.params:
            return a, state, {}
        owner = self.owner
        # The link value z = link(x): the coordinate under identity standardization.
        z = owner.model.sample_to_coordinate(state.sample, self.identity, state.chart_indices)
        count = a["count"] + 1
        gain = (count + self.n0) ** (-self.kappa)
        est = owner._center_update(a["est"], z, gain)

        def rechart(state):
            mu, sigma = owner._center_location_scale(est, self.floor)
            hyper = list(state.chart_hyperparams)
            # Rebuild from the live coordinate and touch only the centered slices. Starting from
            # ``z`` instead would be equivalent for a fixed chart, but ``z`` is computed under the
            # *initial* hyperparameters, so for any other adaptive chart (a unit vector's pole,
            # say) it is a stale coordinate --- writing it back would silently move the chain.
            coord = state.coordinate
            for i, lo, hi in self.params:
                mu_i, sigma_i = mu[lo:hi], sigma[lo:hi]
                hyper[i] = (mu_i, sigma_i)
                coord = coord.at[lo:hi].set((z[lo:hi] - mu_i) / sigma_i)
            new = owner.state_at_coordinate(state, coord, sample=state.sample,
                                            hyperparams=tuple(hyper))
            return jax.tree.map(lambda n, o: jnp.asarray(n, jnp.result_type(o)), new, state)

        state = jax.lax.cond(count > self.min_samples, rechart, lambda s: s, state)
        return {"count": count, "est": est}, state, {}


@adapter_mixin(lambda owner: owner._make_centering_adapter())
class _CenteringBase:
    """Shared machinery: locate the centered parameters, run the estimator, rechart.

    Subclasses supply the location/scale estimator as pure functions of its state: ``_center_init``
    (the state, shaped like the link value ``z``), ``_center_update`` (fold ``z`` in with the
    current gain) and ``_center_location_scale`` (the ``(mu, sigma)`` vectors to standardize with).
    """

    #: which location/scale estimator the subclass uses, for the log message.
    _estimator_name = "location/scale"

    def _init_hooks(self, **kwargs):
        self._center_min_samples = int(kwargs.get("center_min_samples", 50))
        self._center_n0 = float(kwargs.get("center_adapt_n0", DEFAULT_N0))
        self._center_kappa = float(kwargs.get("center_adapt_kappa", DEFAULT_KAPPA))
        self._center_floor = float(kwargs.get("center_floor", 1e-8))
        # (param index, coordinate slice) for each centered parameter, and the identity
        # standardization (mu, sigma) = (0, 1) used to read off the link value z.
        offs = self.model._coord_offsets
        self._center_params = [
            (i, int(offs[i]), int(offs[i + 1]))
            for i, p in enumerate(self.model.parameters)
            if getattr(p, "centered", False)]
        self._identity_hyperparams = self.model.init_chart_hyperparams()
        super()._init_hooks(**kwargs)
        if self._center_params:
            log.debug("centering adaptation (%s): standardizing %d parameter(s) %s from "
                      "iteration %d on", self._estimator_name, len(self._center_params),
                      [self.model.parameters[i].name for i, _, _ in self._center_params],
                      self._center_min_samples + 1)
        else:
            log.debug("centering adaptation (%s): inert --- the model declares no "
                      "centered=True parameter", self._estimator_name)

    def _make_centering_adapter(self) -> _CenteringAdapter:
        return _CenteringAdapter(self, self._center_params, self._identity_hyperparams,
                                 min_samples=self._center_min_samples, n0=self._center_n0,
                                 kappa=self._center_kappa, floor=self._center_floor)

    # --- host views ---

    @property
    def _center_count(self) -> int:
        a = self.adaptation_state("centering")
        return 0 if a is None else int(a["count"])

    @property
    def _center_ready(self) -> bool:
        return self.adaptation_state("centering") is not None

    def _center_estimate(self, key):
        a = self.adaptation_state("centering")
        return None if a is None else a["est"][key]

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        super()._warmup_end_hooks(completed, stopped)
        a = self.adaptation_state("centering")
        if a is None or not self._center_params:
            return
        # A runaway estimate is not clamped: it is reported. An overflowed scale (exp(log MAD)
        # past e^88 in float32) standardizes every coordinate to (z - mu) / inf = 0, a chart that
        # collapses silently.
        mu, sigma = (np.asarray(x) for x in self._center_location_scale(a["est"],
                                                                         self._center_floor))
        bad = [self.model.parameters[i].name for i, lo, hi in self._center_params
               if not (np.all(np.isfinite(mu[lo:hi])) and np.all(np.isfinite(sigma[lo:hi]))
                       and np.all(sigma[lo:hi] > 0))]
        if bad:
            log.warning("centering (%s): the location/scale estimate of %s is not finite and "
                        "positive after %d update(s); the adaptation ran away and the chart is "
                        "degenerate.", self._estimator_name, bad, self._center_count)


class CenteringAdaptation(_CenteringBase):
    """Mixin: adapt centered charts to the sample **mean / standard deviation**."""

    _estimator_name = "mean/sd"

    @staticmethod
    def _center_init(z):
        return {"mean": jnp.zeros_like(z), "var": jnp.ones_like(z)}

    @staticmethod
    def _center_update(est, z, gain):
        delta = z - est["mean"]
        return {"mean": est["mean"] + gain * delta,
                "var": est["var"] + gain * (delta ** 2 - est["var"])}

    @staticmethod
    def _center_location_scale(est, floor):
        return est["mean"], jnp.sqrt(est["var"] + floor)

    @property
    def _center_mean(self):
        return self._center_estimate("mean")

    @property
    def _center_var(self):
        return self._center_estimate("var")


class RobustCenteringAdaptation(_CenteringBase):
    """Mixin: adapt centered charts to the **median** and **MAD** (heavy-tail robust).

    Empirical mean/variance are sensitive to how far into the tails the chain reaches --- a
    single deep excursion inflates the variance for a long time --- so on heavy-tailed targets
    ``CenteringAdaptation`` standardizes to a scale that drifts with the sampled extremes. This
    estimator instead tracks two order statistics of each 1-D marginal by Robbins--Monro
    stochastic-quantile updates, both robust to the tails:

    * **location** --- the median ``m``. A quantile step ``m <- m + gain * s * (1[z > m] - 1/2)``
      converges to ``median(z)`` (its expected drift is ``P(z > m) - 1/2``, zero at the median).
      The step is scaled by the current MAD ``s`` so convergence is scale-invariant --- otherwise
      a large-magnitude coordinate's median crawls, since (unlike a log-scale) the location step
      is in absolute units.
    * **scale** --- the MAD ``s = median(|z - m|)``, adapted on the **log scale** (as the
      gradient-clip threshold is): ``log s <- log s + gain * (1[|z - m| > s] - 1/2)``, whose
      fixed point is ``P(|z - m| > s) = 1/2``. The log scale keeps ``s`` strictly positive, so
      --- unlike adapting the 25th/75th percentiles and taking their difference --- the scale can
      never overshoot to zero-or-negative (e.g. when the sampler barely moves); a floor guards
      the residual collapse toward zero.

    ``sigma = MAD * 1.4826`` rescales the MAD to a standard deviation (matching the Gaussian, so
    a Gaussian target is standardized identically to :class:`CenteringAdaptation` in the mean);
    ``mu = m``. This trades some efficiency on light-tailed targets (the MAD is a noisier scale
    estimate there) for insensitivity to heavy tails.
    """

    _estimator_name = "median/MAD"

    @staticmethod
    def _center_init(z):
        return {"median": jnp.zeros_like(z), "log_mad": jnp.zeros_like(z)}   # s = 1 at start

    @staticmethod
    def _center_update(est, z, gain):
        m, log_mad = est["median"], est["log_mad"]
        s = jnp.exp(log_mad)
        above = (z > m).astype(z.dtype)                                      # 1[z > m]
        exceeds = (jnp.abs(z - m) > s).astype(z.dtype)                       # 1[|z - m| > s]
        return {"median": m + gain * s * (above - 0.5),                      # median step (scaled)
                "log_mad": log_mad + gain * (exceeds - 0.5)}                 # log-MAD step

    @staticmethod
    def _center_location_scale(est, floor):
        sigma = MAD_TO_STD * jnp.exp(est["log_mad"])
        return est["median"], jnp.maximum(sigma, floor)

    @property
    def _rc_median(self):
        return self._center_estimate("median")

    @property
    def _rc_log_mad(self):
        return self._center_estimate("log_mad")
