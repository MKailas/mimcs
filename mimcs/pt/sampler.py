"""``parallel_tempering(model, ...)``: the assembled sampler.

Implements the architecture of ``docs/design/13_parallel_tempering.md``. A PT sampler is an
ordinary sampler (NUTS by default) pointed at product-space components, plus a swap move. The
class is composed the same way every other sampler here is --- mixins over a base algorithm
(doc 02) --- so the adaptation mixins stack on top unchanged.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._logging import get_logger
from ..rng import DrawComponent
from ..samplers.base import make_sampler_class
from ..samplers.gibbs import (RandomScanMetropolisWithinGibbs,
                              SystematicScanMetropolisWithinGibbs)

#: the discrete scans ``parallel_tempering(discrete_scan=...)`` can inject, by name
DISCRETE_SCANS = {"systematic": SystematicScanMetropolisWithinGibbs,
                  "random": RandomScanMetropolisWithinGibbs}
from ..hmc.nuts import BaseNUTS, NUTS, DEFAULT_DIVERGENCE_THRESHOLD
from ..hmc.simple_nuts import SimpleNUTS
from ..hmc.line_search import LineSearchIntegrator, MarkovianLineSearchIntegrator
from ..hmc.samplers import make_kinetic
from ..hmc.state import HamiltonianContext
from ..hmc.integrators import init_integrator_state
from .adaptation import PerTemperatureAdaptation, PerTemperatureHostLoop, _is_adapter_only
from .hmc import IndependentAcceptanceMixin
from .nuts import PerTemperatureNUTSMixin, PerTemperatureSimpleNUTSMixin
from .kinetics import build_product_kinetics
from .ladder import LadderAdaptation, BETAS_KEY
from .product import ProductSpaceMixin
from .lanes import per_temperature_potential
from .swaps import swap_step, all_pair_log_ratios
from .tempering import ProductModel, build_tempered_potentials, geometric_ladder

log = get_logger(__name__)


class ReplicaExchangeMixin:
    """Adds an adjacent-pair replica-exchange sweep after each product-space transition.

    The sweep's parity (even or odd pairs) is drawn at random each step rather than alternated
    from a counter: which disjoint set of pairs to attempt is a choice made independently of the
    state, so randomizing it is valid and saves carrying a parity through the state.
    """

    def _init_hooks(self, **kwargs):
        self.betas = jnp.asarray(kwargs["betas"], float)
        self.n_temperatures = int(self.betas.shape[0])
        #: the potentials beta actually scales --- what the swap ratio is built from.
        self._tempered_potentials = [p for p in self.potentials if p.tempered]
        super()._init_hooks(**kwargs)
        log.info("parallel tempering: %d temperature(s), betas %s; tempered component(s) %s",
                 self.n_temperatures,
                 np.array2string(np.asarray(self.betas), precision=4),
                 [p.id for p in self._tempered_potentials] or "(none)")

    @property
    def betas(self) -> Array:
        """The ladder: the state's (adapted, traced) one once the sampler has a state, before that
        the one it was built with."""
        state = self.__dict__.get("state")
        if state is not None and BETAS_KEY in getattr(state, "ham_params", {}):
            return state.ham_params[BETAS_KEY]
        return self._betas_init

    @betas.setter
    def betas(self, value) -> None:
        self._betas_init = jnp.asarray(value, float)

    def make_draw_components(self, model, **kwargs):
        comps = super().make_draw_components(model, **kwargs)
        K = model.n_temperatures
        comps.append(DrawComponent("swap_uniform", (K,), jax.random.uniform))
        comps.append(DrawComponent("swap_parity", (), jax.random.uniform))
        return comps

    def init_diagnostics(self) -> dict:
        K = self.model.n_temperatures
        return {**super().init_diagnostics(),
                "swap_accepted": jnp.zeros((K,), bool),
                "swap_attempted": jnp.zeros((K,), bool),
                "swap_accept_prob": jnp.zeros((K,))}

    def make_initial_state(self, init_position):
        """Seed the ladder into ``ham_params``, so it is traced rather than closed over."""
        state = super().make_initial_state(init_position)
        return state._replace(ham_params={**state.ham_params, BETAS_KEY: self._betas_init})

    def context(self, state, **kwargs):
        """The usual context, plus the (traced) ladder the tempered potentials scale by."""
        ctx = super().context(state, **kwargs)
        return ctx._replace(betas=state.ham_params[BETAS_KEY])

    def state_betas(self, state) -> Array:
        return state.ham_params[BETAS_KEY]

    # --- the swap move ---

    def _untempered_log_density(self, coordinate: Array, ctx) -> Array:
        """``L(x_k)`` per temperature: the log-density of the components beta scales, unscaled."""
        total = jnp.zeros((self.n_temperatures,))
        for p in self._tempered_potentials:
            total = total + p.untempered_values(coordinate, ctx)
        return -total                                   # V = -log pi

    def _discrete_log_prob(self, state, discrete):
        """The **per-rung** tempered log-density at the current position and the given labels.

        The tempered override of the Gibbs sweep's density hook. It cannot go through
        ``model.log_prob_at_coordinate``, because a :class:`~mimcs.pt.ProductModel` deliberately
        has none: over the product space the sampled target is the beta-weighted sum the tempered
        potentials evaluate, and the ladder they weight by is *adapted*, so it travels in the
        Hamiltonian context rather than on the model.

        Returns ``(K,)`` --- one log-density per rung, each at that rung's own labels and its own
        beta. That is what makes the sweep's per-lane acceptance a proper Metropolis test against
        each rung's own target.
        """
        ctx = self.context(state, kinetic_cache=False)._replace(discrete=discrete)
        return -per_temperature_potential(
            self.potentials, state.coordinate, ctx, self.n_temperatures)

    def _sweep_context(self, state):
        """Per-rung continuous values, unpacked once per sweep --- ``(K,)`` dicts as a list.

        The base sampler unpacks one coordinate; over the product space each rung has its own, and
        none of them depends on the labels (a discrete parameter may not be a chart's parent), so
        all ``K`` are loop constants exactly as the single one is.
        """
        base, K = self.model.base, self.n_temperatures
        per = state.coordinate.reshape(K, base.coord_dim)
        # Stacked on a leading K axis, not a list: the consumer is inside a `vmap` over lanes,
        # which cannot index a Python list by the traced lane.
        return jax.vmap(lambda q: base.unpack_coordinate(
            q, state.chart_hyperparams, state.chart_indices, None))(per)

    def _discrete_delta(self, state, sweep_ctx, z, pname, index, cur, prop, plan):
        """The **per-rung** restricted density difference --- ``(K,)``.

        The tempered override of the sweep's delta hook, and it must keep **each component's own
        weight**: ``tempered=`` may name a subset, so a restricted sum scaled by one global beta
        would be right only when every component happens to be tempered. Routing through each
        potential's ``per_temperature_*`` is what makes that structural rather than remembered.

        Components the plan skips are never evaluated; their contribution to every rung's
        acceptance ratio cancels exactly, whatever that rung's beta, because the same weight
        multiplies both sides of the difference.
        """
        fast, slow = plan
        K = self.n_temperatures
        base = self.model.base
        ctx = self.context(state, kinetic_cache=False)._replace(discrete=z.reshape(-1))
        by_component = {getattr(getattr(pt, "inner", pt), "component", None): pt
                        for pt in self.potentials}

        def values_fn(cont_k, zk):
            """One rung's value dict: its own continuous half (a sweep constant) and its labels."""
            return {**cont_k, **base.unpack_discrete(zk)}

        total = jnp.zeros((K,))
        for comp in fast:
            total = total + by_component[comp].per_temperature_element_delta(
                state.coordinate, ctx, values_fn, sweep_ctx, pname, index, cur, prop)
        if slow:
            subset = [by_component[c] for c in slow]
            start = base.discrete_block(pname)[0]
            i = start + index
            zc = z.at[:, i].set(cur).reshape(-1)
            zp = z.at[:, i].set(prop).reshape(-1)
            total = total + (
                per_temperature_potential(subset, state.coordinate,
                                          ctx._replace(discrete=zp), K)
                - per_temperature_potential(subset, state.coordinate,
                                            ctx._replace(discrete=zc), K))
        return -total                       # potentials are -log pi

    def _jump_delta(self, state, x, x_prop, z, z_prop, pname, c, cur, prop, plan, jac_outputs):
        """The **per-rung** restricted density difference for a jump --- ``(K,)``.

        The tempered override of the sweep's jump hook, built like :meth:`_discrete_delta`: each
        component keeps **its own weight** (``tempered=`` may name a subset), slow components are
        differenced through ``per_temperature_potential`` at the carried and proposed states, and
        fast ones through ``per_temperature_element_delta`` with each lane's own continuous values.

        The outputs' chart-Jacobian difference enters each rung **unscaled by beta**, exactly as
        :class:`~mimcs.hmc.JacobianPotential` is never tempered: a change of variables, not part of
        the target. It is computed per lane over the *base* layout.
        """
        from ..samplers.gibbs import output_jacobian_delta
        fast, slow = plan
        K = self.n_temperatures
        base = self.model.base
        h, ci = state.chart_hyperparams, state.chart_indices
        by_component = {getattr(getattr(pt, "inner", pt), "component", None): pt
                        for pt in self.potentials}
        st_cur = state._replace(coordinate=x.reshape(-1))
        ctx_cur = self.context(st_cur, kinetic_cache=False)._replace(discrete=z.reshape(-1))

        total = jnp.zeros((K,))                            # in potential units: -log pi
        if fast:
            cont = jax.vmap(lambda q: base.unpack_coordinate(q, h, ci, None))(x)

            def values_fn(cont_k, zk):
                return {**cont_k, **base.unpack_discrete(zk)}

            for comp in fast:
                total = total + by_component[comp].per_temperature_element_delta(
                    x.reshape(-1), ctx_cur, values_fn, cont, pname, c, cur, prop)
        if slow:
            subset = [by_component[cc] for cc in slow]
            st_prop = state._replace(coordinate=x_prop.reshape(-1))
            ctx_prop = self.context(st_prop, kinetic_cache=False)._replace(
                discrete=z_prop.reshape(-1))
            total = total + (per_temperature_potential(subset, x_prop.reshape(-1), ctx_prop, K)
                             - per_temperature_potential(subset, x.reshape(-1), ctx_cur, K))
        out = -total
        if jac_outputs:
            def one(xk, xpk, zk, zpk):
                v1 = base.unpack_coordinate(xk, h, ci, zk)
                v2 = base.unpack_coordinate(xpk, h, ci, zpk)
                return output_jacobian_delta(xk, xpk, v1, v2, h, ci, jac_outputs)

            out = out + jax.vmap(one)(x, x_prop, z, z_prop)
        return out

    def _swap(self, state):
        ctx = self.context(state, kinetic_cache=False)   # tempered potentials only
        betas = self.state_betas(state)
        # Computed *before* the permutation, which is what the ratio wants: the density of each
        # rung's current state, its labels included.
        untempered = self._untempered_log_density(state.coordinate, ctx)
        offset = (state.rng_draw.swap_parity < 0.5).astype(jnp.int32)
        new_coord, new_discrete, accepted, attempted = swap_step(
            state.coordinate, untempered, betas, state.rng_draw.swap_uniform, offset,
            self.n_temperatures, self.model.base.coord_dim,
            discrete=state.discrete, discrete_dim=self.model.base.discrete_dim)
        # Every pair's acceptance probability, including the half this sweep does not attempt:
        # the ladder adaptation wants a signal for each gap on each iteration (see `ladder`).
        all_alpha = jnp.exp(jnp.minimum(0.0, all_pair_log_ratios(untempered, betas)))

        # A swapped replica's cached values/gradients were computed at the other temperature's
        # beta, so they no longer describe it: re-seed them. One vmapped evaluation, negligible
        # beside the trajectory that precedes it (doc 13).
        #
        # Against the **post-swap** labels: `ctx` was built from the pre-swap state, so re-seeding
        # with it would leave every rung's cached gradient describing labels it no longer holds --
        # right shapes, plausible numbers, wrong density on the very next trajectory.
        seed_ctx = ctx if new_discrete is state.discrete else ctx._replace(discrete=new_discrete)
        seed = init_integrator_state(
            self.potentials, new_coord, jnp.zeros_like(new_coord), seed_ctx)
        new_sample = self.model.coordinate_to_sample(
            new_coord, state.chart_hyperparams, state.chart_indices)
        # `discrete_proposal_params` is deliberately NOT permuted: a proposal table describes a
        # *temperature*, not a state. After a swap rung k holds a different replica but still
        # targets pi^beta_k, so its table still approximates the right marginal. Swapping them
        # would be quiet and wrong.
        return state._replace(
            coordinate=new_coord,
            sample=new_sample,
            discrete=new_discrete,
            log_prob=-sum(seed.potential_values.values()),
            potential_values=seed.potential_values,
            potential_grads=seed.potential_grads,
            diagnostics={**state.diagnostics, "swap_accepted": accepted,
                         "swap_attempted": attempted, "swap_accept_prob": all_alpha})

    def kernel(self, state):
        return self._swap(super().kernel(state))

    # --- diagnostics ---

    def swap_rates(self, *, include_warmup: bool = False,
                   include_sampling: bool = True) -> np.ndarray:
        """Acceptance rate of each adjacent pair, ``(K-1,)`` indexed by the lower rung.

        The quantity any ladder tuning is built on: a ladder whose adjacent rates are near zero is
        a PT run doing nothing, and one whose rates are near one has rungs to spare.
        """
        acc = self._diag_values("swap_accepted", warmup=include_warmup,
                                sampling=include_sampling)
        att = self._diag_values("swap_attempted", warmup=include_warmup,
                                sampling=include_sampling)
        if len(acc) == 0:
            return np.full((self.n_temperatures - 1,), np.nan)
        acc, att = np.asarray(acc), np.asarray(att)
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = acc.sum(axis=0) / np.maximum(att.sum(axis=0), 1)
        return rate[:self.n_temperatures - 1]

    def _sample_end_hooks(self, state):
        state = super()._sample_end_hooks(state)
        rates = self.swap_rates()
        if rates.size == 0:                     # a single rung has no pairs to exchange
            return state
        log.info("parallel tempering: adjacent swap acceptance %s",
                 np.array2string(rates, precision=3))
        if np.nanmin(rates) < 0.01:
            log.warning(
                "parallel tempering: adjacent swap rate %s is near zero --- the ladder is "
                "effectively disconnected there, so the hot chains are not helping the cold one; "
                "add temperatures or raise beta_min", np.array2string(rates, precision=3))
        return state


#: Integrators whose refinement level is chosen from the **summed** product Hamiltonian, so a
#: lane's realized step size depends on the other lanes' positions. That coupling is exactly what
#: ``selection="independent"`` exists to remove (see :mod:`mimcs.pt.nuts`), and it would silently
#: invalidate the construction rather than fail loudly, so it is refused rather than warned about.
_COUPLED_INTEGRATORS = (LineSearchIntegrator, MarkovianLineSearchIntegrator)


def _selection_mixins(base, selection: str, integrator):
    """The acceptance/selection mixin(s) for this base, ``selection`` setting and integrator.

    ``"auto"`` prefers per-temperature selection for NUTS -- it is a clean win on every target
    measured (doc 13) -- but falls back to joint whenever a **coupled** integrator is in use, since
    the two are incompatible and joint is the one that works with a line search. An *explicit*
    ``"independent"`` with such an integrator raises instead of silently downgrading.
    """
    if selection not in ("auto", "joint", "independent"):
        raise ValueError(
            f"selection must be 'auto', 'joint' or 'independent'; got {selection!r}")
    if selection == "joint":
        return ()
    if not issubclass(base, BaseNUTS):
        # a fixed-trajectory base accepts independently at every temperature, always
        return (IndependentAcceptanceMixin,)
    coupled = isinstance(integrator, _COUPLED_INTEGRATORS)
    if coupled:
        if selection == "independent":
            _reject_coupled_integrator(integrator)
        log.info("parallel tempering: selection='auto' falls back to joint selection because "
                 "%s couples the temperatures (see mimcs.pt.nuts)", type(integrator).__name__)
        return ()
    return (PerTemperatureSimpleNUTSMixin if issubclass(base, SimpleNUTS)
            else PerTemperatureNUTSMixin,)


def _reject_coupled_integrator(integrator) -> None:
    """Refuse an integrator whose step couples the lanes (checked on the built instance)."""
    raise ValueError(
        f"selection='independent' cannot use {type(integrator).__name__}: a line search picks "
        f"one refinement level from the summed product Hamiltonian, so each lane's realized "
        f"step size depends on the other lanes' positions and its trajectory is no longer an "
        f"ordinary NUTS orbit for pi^beta_k --- which is the whole basis of per-lane "
        f"selection (see mimcs.pt.nuts). Use the default leapfrog, or selection='joint'.")


def parallel_tempering(model, init_position=None, *, n_temperatures: int = 4, betas=None,
                       beta_min: float = 0.01, tempered=None, base=NUTS, kinetics=None,
                       metric: str = "diagonal", step_size=0.5, seed: int = 0,
                       adapt_ladder: bool = True, selection: str = "auto",
                       per_temperature_step_size: bool = False,
                       adapt_mixins=(), extra_mixins=(),
                       integrator=None, discrete_scan: str = "systematic", **kwargs):
    """Build a parallel tempering sampler over ``model``.

    Args:
        init_position: one temperature's start, tiled across the ladder: a flat ambient array, or
            a ``{name: value}`` dict that may be partial and may name discrete parameters (see
            :class:`~mimcs.samplers.BaseSampler`). ``None`` is the model's default sample.
        n_temperatures / betas / beta_min: the ladder. Give ``betas`` explicitly, or a count and a
            minimum for a geometric ladder. ``beta_1`` is always 1 --- that chain is the target.
        tempered: names of the model's log-density components that ``beta`` scales; ``None``
            (default) means all of them. Naming a subset gives a power posterior.
        base: the base sampler class the product-space chain runs (default :class:`~mimcs.hmc.NUTS`).
        kinetics: the model's *own* block structure, one entry per coordinate block, with slices
            relative to a single temperature. Each is applied at every temperature with its own
            adapted parameters. Defaults to one whole-space block of ``metric``.
        selection: how the temperatures pick their next point --- ``"independent"`` (each rung
            builds its own trajectory and selects from it; doc 13), ``"joint"`` (one trajectory in
            the product space, one shared leaf index), or ``"auto"`` (the default): independent
            for a NUTS base, falling back to joint when the integrator couples the temperatures,
            which a line search does. An explicit ``"independent"`` with such an integrator raises
            rather than silently downgrading. A fixed-trajectory base (HMC, RWMH) always accepts
            independently, whatever this says.
        per_temperature_step_size: adapt one step size per rung instead of one global. Needs a
            per-rung acceptance signal, so it requires independent selection/acceptance.
            **Off by default and worth leaving off**: it is 1.5-2x on uniform geometry but
            inflates the step until a funnel's neck cannot be integrated, which shows up as
            divergences and an under-dispersed marginal rather than as a worse ESS (doc 13).
        discrete_scan: for a model with integer parameters, ``"systematic"`` (default) or
            ``"random"`` --- which Metropolis-within-Gibbs scan each rung runs over its labels.
        adapt_mixins: adaptation mixins run **per temperature** on that temperature's own
            slice --- the mass adaptations belong here (see :mod:`mimcs.pt.adaptation`).
        extra_mixins: mixins composed onto the product chain itself, for quantities that are
            genuinely global. The step size is one --- per-temperature *width* is absorbed by the
            per-temperature mass, so one step suits them all (see ``per_temperature_step_size``
            for the opt-out and why it is an opt-out).
        integrator: builder ``(potentials, kinetics, K) -> integrator`` over the *product*
            components, which is why it is a callable rather than an instance --- those components
            are built here. Defaults to product leapfrog;
            :func:`~mimcs.pt.integrators.product_line_search` gives WALNUTS over the product space.

    Returns a sampler whose ``get_samples()`` gives the **cold chain's** draws, so it plugs into
    ``summary()`` and the evaluation harness like any other run; ``get_samples_all()`` gives every
    temperature's.
    """
    betas = geometric_ladder(n_temperatures, beta_min) if betas is None else jnp.asarray(
        betas, float)
    K = int(betas.shape[0])
    if float(betas[0]) != 1.0:
        raise ValueError(
            f"the first rung of the ladder must be beta = 1 (the target); got {float(betas[0])}")
    if K > 1 and not bool(jnp.all(jnp.diff(betas) < 0)):
        raise ValueError(f"betas must be strictly decreasing, got {np.asarray(betas)}")

    pmodel = ProductModel(model, K)
    potentials = build_tempered_potentials(model, betas, tempered=tempered)
    inner = list(kinetics) if kinetics is not None else [make_kinetic(metric)]
    # A metric that is itself a function of the target (the Hessian metric of a riemannian block)
    # must follow each rung's *tempered* target, which means knowing which components beta scales
    # --- a power posterior leaves its prior at full strength, and the chart Jacobian is never
    # tempered. The rung's beta itself arrives per lane through ``ProductKinetic``'s context.
    flags = {p.inner.id: p.tempered for p in potentials}
    for k in inner:
        bind = getattr(getattr(k, "metric", None), "bind_tempering", None)
        if bind is not None:
            bind(flags)
    pkinetics = build_product_kinetics(inner, K, model.coord_dim)

    if init_position is None:
        init = np.tile(np.asarray(model.default_sample(), float), K)
    elif isinstance(init_position, dict):
        # One rung's ``{name: value}`` --- possibly partial, possibly naming labels --- is handed
        # through as it is: ``ProductModel.complete_sample`` / ``complete_discrete`` complete it
        # against the base model and tile *both* halves across the ladder, so every rung starts
        # from the same point, labels included. ``init_fixed`` defaults to its keys, as anywhere.
        init = init_position
    else:
        init = np.tile(np.asarray(init_position, float).reshape(-1), K)

    if integrator is not None:
        kwargs["integrator"] = integrator(potentials, pkinetics, K)
    independent = _selection_mixins(base, selection, kwargs.get("integrator"))
    per_lane_nuts = any(issubclass(m, PerTemperatureNUTSMixin) for m in independent)
    if per_temperature_step_size and not (independent or per_lane_nuts):
        raise ValueError(
            "per_temperature_step_size needs a per-rung acceptance signal, which only "
            "independent acceptance (HMC/RWMH) or selection='independent' (NUTS) provides; "
            "joint selection has one acceptance for the whole product chain (doc 13)")
    if per_lane_nuts:
        kwargs["per_temperature_step_size"] = per_temperature_step_size
    vector_step = bool(independent) and (not per_lane_nuts or per_temperature_step_size)
    if vector_step and jnp.ndim(step_size) == 0:
        # A per-rung acceptance signal drives a per-rung step, so the state must carry the vector
        # from the start (its shape is fixed once the kernel is traced).
        step_size = jnp.full((K,), float(step_size))
    # A model with integer parameters gets the Gibbs sweep. Two things fix where it goes.
    # It must sit **inside** the replica exchange, so each rung sweeps its own labels at its own
    # temperature and the swap then moves whole replicas, labels included. And it must sit
    # **before** the selection mixins, because `PerTemperatureNUTSMixin.make_draw_components`
    # deliberately terminates the cooperative chain rather than calling `super()` -- anything to
    # its right never gets asked for its draws, and the sweep would find no uniforms to consume.
    if discrete_scan not in DISCRETE_SCANS:
        raise ValueError(f"unknown discrete_scan {discrete_scan!r} "
                         f"(use one of {sorted(DISCRETE_SCANS)})")
    gibbs = (DISCRETE_SCANS[discrete_scan],) if getattr(model, "discrete_dim", 0) else ()
    # The per-temperature mixins run under one vmap over the rungs when each adapts through
    # adapters only (every in-tree one does); a mixin with a legacy hook gets the K-host loop.
    legacy = [m.__name__ for m in adapt_mixins if not _is_adapter_only(m)]
    if legacy:
        log.info("parallel tempering: per-temperature mixin(s) %s still use legacy hooks; the "
                 "rungs adapt in a per-host loop instead of one vmap", legacy)
    rungs = PerTemperatureHostLoop if legacy else PerTemperatureAdaptation
    Cls = make_sampler_class(*extra_mixins, LadderAdaptation, ReplicaExchangeMixin, rungs,
                             *gibbs, *independent, ProductSpaceMixin, base,
                             name=f"ParallelTempering{base.__name__}")
    # A *randomized* integrator needs a host that hands it per-step coins. Refused rather than
    # delivered quietly: it would still build and still run, but as its deterministic variant ---
    # ``MarkovianLineSearchIntegrator.integrate`` falls back to all-ones coins, so no unforced
    # refinement ever fires and the user gets WALNUTS-D with no indication. The factory guards its
    # own path (``mimcs.factory.build``), but reads ``supplies_integrator_rng`` off the
    # *untempered* base class, which cannot see what the selection mixins did. The real
    # question is about the composed class, so it has to be asked here, after composition.
    integ = kwargs.get("integrator")
    if getattr(integ, "n_rng_per_step", 0) and not getattr(Cls, "supplies_integrator_rng", False):
        raise ValueError(
            f"{type(integ).__name__} needs per-step randomness, which this parallel tempering "
            f"sampler does not supply: base {base.__name__} with selection={selection!r} has "
            f"nowhere to put the per-leaf coins, so the integrator would silently run as its "
            f"deterministic variant. Use a NUTS base with selection='auto' or 'joint' (the coins "
            f"are one per level, shared across the lanes), or pass the deterministic "
            f"product_line_search() by choice.")
    if issubclass(base, BaseNUTS):
        # The joint test is ``max(H) - min(H)`` over the product Hamiltonian, a sum of K terms, so
        # a threshold calibrated for one chain flags K-fold ranges that are perfectly ordinary
        # (measured on the funnel: scaling by K cut median divergences 488 -> 304 with the neck
        # depth unchanged, i.e. those were false positives). Per-lane selection instead tests
        # ``max_k (h_max_k - h_min_k)``, one Hamiltonian's range, so the scaling must come off.
        kwargs.setdefault("divergence_threshold",
                          DEFAULT_DIVERGENCE_THRESHOLD * (1 if per_lane_nuts else K))
    return Cls(pmodel, init, potentials=potentials, kinetics=pkinetics, betas=betas,
               adapt_ladder=adapt_ladder, adapt_mixins=tuple(adapt_mixins),
               step_size=step_size, seed=seed, **kwargs)
