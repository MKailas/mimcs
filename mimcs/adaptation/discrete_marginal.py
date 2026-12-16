"""Learned-marginal proposals for discrete parameters.

A mixin (``docs/design/02_sampler_classes.md``) that learns each discrete coordinate's **marginal
pmf** during warmup and hands it to
:class:`~mimcs.samplers.SystematicScanMetropolisWithinGibbs`, which then proposes proportional to it
instead of uniformly over the values the coordinate is not currently at.

The motivation is waste. In a ``k``-component mixture an ambiguous observation has posterior mass
on perhaps two labels, so a uniform proposal spends ``(k-2)/(k-1)`` of its attempts on labels of
essentially zero density --- each costing a full log-density evaluation and each certain to be
rejected. Proposing from the learned marginal spends them where the density is. The waste, and so
the gain, grows with ``k``; at ``k = 2`` there is nothing to gain --- the only candidate is the
flip, whatever the table --- so this mixin does not adapt a two-valued parameter at all (below).

**The proposal becomes asymmetric, and the sweep carries the Hastings term for it.** With
``q(a -> b) = p_b / (1 - p_a)``, the correction is ``g(cur) - g(prop)`` for
``g(v) = log p_v + log1p(-p_v)``. Two consequences fall out of that algebra rather than being
arranged: it is identically **zero for a binary coordinate** (where ``p_b = 1 - p_a``, so
``g(a) = g(b)``), and identically zero for a **uniform** table. The second holds in floating point
too --- the same expression on the same input --- but the first does not: a learned table's two
entries need not sum to exactly 1, and ``log p`` and ``log1p(-p)`` round differently, so the term
comes out ulp-sized rather than zero (up to ~1e-5 in float32) and can flip a rare acceptance. A
two-valued parameter is therefore **not owned** by this mixin: its table stays uniform, its
Hastings term exactly zero, and its proposal the flip it would be anyway.

**Adaptation runs during warmup only**, and the estimate uses the library's shared Robbins--Monro
gain (:mod:`mimcs.adaptation._stochastic`), which suits a pmf unusually well: the update

    p_hat <- p_hat + gain * (onehot(z) - p_hat)

is a convex combination of two points on the simplex, so it **stays on the simplex** with no
renormalization and no clipping, and it starts at uniform --- which is the unadapted proposal
exactly.

The running estimate is the state of an :class:`~mimcs.samplers.adapters.Adapter` (pure JAX, kept
beside the sampler state, runnable inside the kernel's compiled program); only the regularized
table is written into the JAX state, keyed per parameter (``state.discrete_proposal_params``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .._logging import get_logger
from ..samplers.adapters import Adapter, adapter_mixin
from ._stochastic import DEFAULT_KAPPA, DEFAULT_N0

log = get_logger(__name__)

#: Above this support width the learned table stops being a good idea --- the counts spread thin
#: over many values --- so the mixin says so once and carries on. Per parameter, because one wide
#: parameter says nothing about a narrow one in the same model.
WIDE_SUPPORT = 64


class _MarginalAdapter(Adapter):
    """``p_hat <- p_hat + gain_n (onehot(z) - p_hat)`` per owned parameter, and from iteration
    ``min_samples + 1`` the regularized table ``(1 - lambda) p_hat + lambda / n_i`` merged into
    ``discrete_proposal_params``. ``blocks`` is empty when the mixin owns nothing (then a no-op)."""

    name = "discrete_marginal"

    def __init__(self, blocks, lanes: int, lane_dim: int, lam: float, min_samples: int,
                 n0: float, kappa: float):
        self.blocks, self.lanes, self.lane_dim = blocks, lanes, lane_dim
        self.lam, self.min_samples, self.n0, self.kappa = lam, min_samples, n0, kappa

    def init(self, state):
        return {"count": jnp.zeros((), jnp.int32),
                "hat": {name: jnp.full((self.lanes, stop - start, ni), 1.0 / ni, float)
                        for name, start, stop, lo, ni in self.blocks}}

    def step(self, a, state, info):
        if not self.blocks:
            return a, state, {}
        count = a["count"] + 1
        gain = (count + self.n0) ** (-self.kappa)
        # `(L, n)`: one lane untempered, one per rung under tempering. `discrete_block` gives the
        # slice within a *lane*, so the column slice is the same at every temperature.
        z = state.discrete.reshape(self.lanes, self.lane_dim)
        hat, tables = {}, {}
        for name, start, stop, lo, ni in self.blocks:
            onehot = jax.nn.one_hot(z[:, start:stop] - lo, ni, dtype=float)     # (L, size, ni)
            h = a["hat"][name] + gain * (onehot - a["hat"][name])
            hat[name] = h
            tables[name] = (1.0 - self.lam) * h + self.lam / ni
        params = state.discrete_proposal_params
        write = count > self.min_samples
        # Merged, not replaced: dict-valued state fields are shared by convention, so another
        # mixin adapting a different parameter's proposal must not be clobbered.
        merged = {**params, **{name: jnp.where(write, tables[name], params[name])
                               for name in tables}}
        return {"count": count, "hat": hat}, state._replace(discrete_proposal_params=merged), {}


@adapter_mixin(lambda owner: owner._make_marginal_adapter())
class DiscreteMarginalAdaptation:
    """Mixin: adapt the discrete proposal to each coordinate's learned marginal pmf.

    Compose it **left of** :class:`~mimcs.samplers.SystematicScanMetropolisWithinGibbs`, which is the
    sweep that reads what this writes::

        cls = make_sampler_class(RobbinsMonroStepSize, DiscreteMarginalAdaptation,
                                 SystematicScanMetropolisWithinGibbs, NUTS)

    Inert on a model with no discrete parameters, and it adds **no RNG draw components** --- the
    sweep already draws the uniform an inverse-CDF search consumes --- so composing it is
    stream-neutral.

    Args:
        discrete_lambda: how much uniform to mix into the learned marginal,
            ``p = (1 - lambda) * p_hat + lambda / n_i`` (default 0.05). This is not cosmetic: a
            zero entry would make a value **unproposable**, which does not break detailed balance
            but does break *irreducibility* --- the chain would then target the posterior
            restricted to whatever it happened to visit during warmup, and no diagnostic in this
            library would flag it. Mixing bounds ``p`` away from both 0 and 1 (the upper bound
            matters too: the Hastings term contains ``log1p(-p)``). ``lambda = 1`` recovers the
            uniform proposal exactly, so the knob spans the whole design; ``lambda = 0`` is
            refused.
        discrete_min_samples: iterations to accumulate before writing a table (default 10).
        discrete_adapt_n0, discrete_adapt_kappa: the shared Robbins--Monro gain schedule.
    """

    def _init_hooks(self, **kwargs):
        self._dm_lambda = float(kwargs.get("discrete_lambda", 0.05))
        if not 0.0 < self._dm_lambda <= 1.0:
            raise ValueError(
                f"discrete_lambda must be in (0, 1], got {self._dm_lambda!r}. It may not be 0: a "
                f"value the chain never visited during warmup would get proposal probability 0 "
                f"and become unreachable, which silently restricts the target rather than "
                f"raising. Use a small positive value (default 0.05); 1.0 is the uniform "
                f"proposal.")
        self._dm_min_samples = int(kwargs.get("discrete_min_samples", 10))
        self._dm_n0 = float(kwargs.get("discrete_adapt_n0", DEFAULT_N0))
        self._dm_kappa = float(kwargs.get("discrete_adapt_kappa", DEFAULT_KAPPA))
        #: the per-parameter update methods, read from the same kwarg the sweep reads. Ownership
        #: is a pure function of ``(model, methods)``, so this mixin derives it itself rather than
        #: asking the sweep --- which is composed to its *right* and has not been initialised yet.
        self._dm_methods = kwargs.get("discrete_update")
        super()._init_hooks(**kwargs)

    # --- which parameters this mixin owns ---

    @property
    def _dm_owned(self) -> list:
        """The discrete parameters whose update method actually reads a proposal table.

        The discrete peer of ``[k for k in self.kinetics if k.mass_mode in (...)]``: every
        per-block adaptation in this library selects its own units by a tag on them, and an
        exact-conditional-Gibbs parameter has no proposal to adapt. Before this filter existed the
        mixin was all-or-nothing, which is why ``discrete_proposal_rule`` used to let the **widest**
        parameter decide for the whole model.
        """
        from ..samplers.discrete_updates import build_discrete_updaters
        owned = {u.name for u in build_discrete_updaters(self.model, self._dm_methods)
                 if u.uses_proposal_table}
        # Two values (or one): the proposal is the flip whatever the table, so there is nothing
        # to learn, and a learned table only adds float noise to the Hastings term (module doc).
        return [p for p in self.model.discrete_parameters
                if p.name in owned and int(p.upper_value - p.lower_value + 1) > 2]

    # --- the lane axis (1 ordinarily, one per rung under tempering) ---

    @property
    def _dm_lanes(self) -> int:
        return int(getattr(self.model, "n_temperatures", 1))

    @property
    def _dm_lane_dim(self) -> int:
        return self.model.discrete_dim // self._dm_lanes

    # --- the adapter ---

    def _make_marginal_adapter(self) -> _MarginalAdapter:
        """Ownership, the warnings about it, and the adapter (built once, at the first warmup
        iteration that reaches the mixin)."""
        owned = self._dm_owned if self.model.discrete_dim else []
        if self.model.discrete_dim and not owned:
            # Every discrete parameter uses a method with no proposal to adapt. Say so once: the
            # mixin is then pure overhead, and the factory would normally not compose it.
            log.info("discrete marginal adaptation: no parameter uses a proposal table worth "
                     "learning (each is on an exact conditional update, or has two values, "
                     "where the proposal is the flip anyway); nothing to adapt.")
        for p in owned:
            ni = int(p.upper_value - p.lower_value + 1)
            if ni > WIDE_SUPPORT:
                log.warning(
                    "discrete marginal adaptation: '%s' has %d values, so its table is %d x %d "
                    "(%.3g MB) and each value will collect only ~1/%d of the draws. The learned "
                    "marginal is unlikely to be worth much this wide --- consider leaving this "
                    "mixin off, or raising the warmup length.",
                    p.name, ni, p.size, ni, p.size * ni * 4 / 1e6, ni)
        if owned:
            log.debug("discrete marginal adaptation over %d parameter(s) %s; tables written from "
                      "iteration %d on, lambda %.3g", len(owned), [p.name for p in owned],
                      self._dm_min_samples + 1, self._dm_lambda)
        blocks = [(p.name, *self.model.discrete_block(p.name), int(p.lower_value),
                   int(p.upper_value - p.lower_value + 1)) for p in owned]
        lanes = self._dm_lanes if self.model.discrete_dim else 1
        lane_dim = self._dm_lane_dim if self.model.discrete_dim else 0
        return _MarginalAdapter(blocks, lanes, lane_dim, self._dm_lambda, self._dm_min_samples,
                                self._dm_n0, self._dm_kappa)

    @property
    def _dm_hat(self) -> dict | None:
        """The running marginal estimates ``{name: (L, size, n_i)}`` on the host (``None`` before
        the first warmup iteration)."""
        a = self.adaptation_state("discrete_marginal")
        return None if a is None else a["hat"]

    @property
    def _dm_count(self) -> int:
        a = self.adaptation_state("discrete_marginal")
        return 0 if a is None else int(a["count"])

    # --- reporting ---

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        """Report how far the learned marginals actually moved off uniform.

        The number that matters is the **normalized entropy**: 1 means the marginals came out
        uniform, i.e. the adaptation found nothing and this mixin bought nothing. That is the
        expected and correct outcome on a well-separated problem, and it is what distinguishes
        "no gain because there was none to get" from "no gain because the estimator is broken" ---
        a distinction a timing comparison alone cannot make.
        """
        super()._warmup_end_hooks(completed, stopped)
        if not self._dm_hat:
            return
        for name, h in self._dm_hat.items():
            p = np.asarray(h, dtype=float)                     # (L, size, ni)
            ni = p.shape[-1]
            if ni < 2:
                continue
            ent = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0.0), axis=-1)
            per_lane = np.mean(ent, axis=-1) / np.log(ni)      # (L,)
            norm = float(per_lane[0])                          # the cold chain, or the only one
            if len(per_lane) > 1:
                log.info("discrete marginal '%s' after %d update(s): mean normalized entropy "
                         "per rung %s (1.0 = uniform; a hotter rung should be flatter)",
                         name, self._dm_count, np.array2string(per_lane, precision=3))
            else:
                log.info("discrete marginal '%s' after %d update(s): mean normalized entropy "
                         "%.3f (1.0 = uniform, i.e. nothing learned)",
                         name, self._dm_count, norm)
            if norm > 0.999:
                log.warning(
                    "discrete marginal '%s' is still uniform to within rounding: the learned "
                    "proposal is doing nothing, so this mixin is pure overhead on this model.",
                    name)
