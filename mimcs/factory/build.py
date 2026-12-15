"""Lower a :class:`~mimcs.factory.spec.SamplerSpec` onto the sampler-assembly machinery.

Each ``BlockSpec`` becomes one kinetic component (``DiagonalQuadraticKinetic`` /
``DenseQuadraticKinetic`` over the block's coordinate slice); ``BaseHMC`` holds the list of
them (doc 06), so a block-diagonal mass is just several kinetics with no composite. The
adaptation mixins are composed with the base algorithm via
:func:`~mimcs.samplers.base.make_sampler_class`; the (list-aware) ``ScoreMassAdaptation`` adapts
each block's mass to its score covariance over that block's own coordinate slice. Centering
(``RobustCenteringAdaptation``, standardizing centered parameters by median/MAD) is **opt-in**
via ``spec.centering`` and off by default (see :func:`~mimcs.factory.spec.default_spec`).
"""

from __future__ import annotations

from functools import partial

import numpy as np

from .._logging import get_logger
from ..samplers import (make_sampler_class, RandomScanMetropolisWithinGibbs,
                        SystematicScanMetropolisWithinGibbs, StaticContinuous)

#: ``spec.discrete_scan`` -> the scan class composed over the base
_DISCRETE_SCAN = {"systematic": SystematicScanMetropolisWithinGibbs,
                  "random": RandomScanMetropolisWithinGibbs}
from ..adaptation.discrete_random_walk import DiscreteRandomWalkAdaptation

log = get_logger(__name__)
from ..adaptation import (
    RobbinsMonroStepSize, LineSearchStepSizeAdaptation, ScoreMassAdaptation, MassMatrixAdaptation,
    RobustCenteringAdaptation, MetricAdaptation, ShapedMetricAdaptation, LowRankAdaptation,
    UnitVectorCenteringAdaptation, HessianSoftnessAdaptation,
    UniformInit, StepSizeLineSearch, PathfinderInit, ADVIInit, DADVIInit, ClassifierTermination,
    GelmanRubinTermination,
    DiscreteMarginalAdaptation)
from ..model.unit_vector import UnitVectorParameter
from ..vi.deterministic import DADVI_DEFAULTS
from ..vi.meanfield import ADVI_DEFAULTS
from ..vi.pathfinder import MULTIPATH_DEFAULTS

_TERMINATION = {"classifier": ClassifierTermination, "rhat": GelmanRubinTermination}
from ..hmc import (
    HMC, RandomizedHMC, NUTS, DiagonalQuadraticKinetic, DenseQuadraticKinetic,
    LowRankQuadraticKinetic, LineSearchIntegrator, MarkovianLineSearchIntegrator, HessianMetric,
    build_block, default_potentials, split_potentials, leapfrog, multirate_leapfrog)
from ..pt.integrators import BUDGETED_INTEGRATORS, product_error_thresholds

#: ``"static"`` is the base for a model with **no continuous parameters**: it leaves the (empty)
#: continuous block alone so the Gibbs sweep has something to compose over. It has no kinetics, no
#: potentials, no integrator and no step size, so ``build_sampler`` takes a narrower path for it
#: --- selected by ``discrete_only_base_rule``, and refused for anything with a coordinate.
_BASE = {"nuts": NUTS, "hmc": HMC, "randomized_hmc": RandomizedHMC,
         "static": StaticContinuous}

#: Bases with no Hamiltonian machinery: no kinetics, potentials, integrator or step size.
_STATIC_BASES = frozenset({"static"})

#: The discrete proposal families selectable by a ``DiscreteSpec``'s ``params["proposal"]``,
#: keyed by its value. ``None`` (not in the table) leaves the sweep's own uniform-over-the-others
#: proposal, the placeholder an ordinal or count-valued proposal will replace (doc 14). Neither
#: the sweep nor the *update method* is in here: the sweep is not optional for a model that has
#: labels to move, and the methods are built by ``samplers.discrete_updates``.
_DISCRETE_PROPOSAL = {"marginal": DiscreteMarginalAdaptation}

#: Every base has a parallel-tempered counterpart (doc 13): the same algorithm run over the K-fold
#: product space, keeping the cold chain. Built by delegating to ``parallel_tempering`` rather than
#: by reassembling the mixin stack here --- the product model, tempered potentials, product
#: kinetics, ladder adaptation and swap move are all its job, and duplicating that split would let
#: the two paths drift.
_TEMPERED_PREFIX = "pt_"

#: ``tempering_params`` keys, validated like ``integrator_params`` so a typo cannot pass silently.
_TEMPERING_PARAMS = frozenset({
    "n_temperatures", "betas", "beta_min", "tempered", "adapt_ladder", "adapt_beta_min",
    "swap_target_accept", "ladder_adapt_n0", "ladder_adapt_kappa", "selection",
    "per_temperature_step_size"})

#: The mass adaptations selectable by ``SamplerSpec.mass_adapt``, keyed by its value. All fit the
#: *quadratic* blocks (``mass_mode in ("diagonal", "dense")``) and so are mutually exclusive: one
#: is chosen, never both. The other adaptations below filter on ``mass_mode is None`` and are
#: orthogonal to this choice --- except that ``"geometric"`` is ``ScoreMassAdaptation`` under
#: ``mass_target="geometric"``, which ``LowRankAdaptation`` and the learned metrics read too
#: (``_MASS_TARGET``).
_MASS = {"score": ScoreMassAdaptation, "covariance": MassMatrixAdaptation,
         "geometric": ScoreMassAdaptation}

#: The ``mass_target`` algo kwarg each ``mass_adapt`` implies (absent: the mixins' default).
_MASS_TARGET = {"geometric": "geometric"}

#: Adaptations that must run **per temperature** rather than on the product chain: each fits one
#: rung's own width, and a hot rung is wider. Everything else (step size, termination, the
#: initialization mixins) is global. See :mod:`mimcs.pt.adaptation`.
#:
#: Derived from ``_MASS`` rather than listing the mass adaptations by name: omitting one here does
#: not fail loudly. A ``ProductKinetic`` copies ``mass_mode`` and ``slices`` from the block it
#: wraps, so a mass adaptation left out of this tuple still *passes* its own block filter on the
#: product chain and then gathers ``x[0:n]`` --- rung 0's coordinates. For a diagonal block that
#: broadcasts silently against the ``(K, n)`` parameters and every rung quietly gets the cold
#: rung's mass; for a dense block it raises somewhere inside ``chol_update``, naming nothing about
#: tempering.
_PER_TEMPERATURE_ADAPTATIONS = (
    *_MASS.values(), LowRankAdaptation, MetricAdaptation, ShapedMetricAdaptation,
    HessianSoftnessAdaptation)


#: Pathfinder's options, shared by its two slot values: ``{spec option: mixin kwarg}``.
_PATHFINDER_OPTIONS = {
    "radius": "init_radius", "max_tries": "init_max_tries", "components": "init_components",
    **{k: f"init_pathfinder_{k}" for k in ("history", "max_iters", "rel_tol", "elbo_draws",
                                           "draws", "c1", "c2", "max_halvings", "patience")}}

#: Mean-field ADVI's options (``"advi"``).
_ADVI_OPTIONS = {"radius": "init_radius", "max_tries": "init_max_tries",
                 "components": "init_components",
                 **{k: f"init_advi_{k}" for k in ADVI_DEFAULTS}}

#: Fixed-draw mean-field VI's options (``"dadvi"``).
_DADVI_OPTIONS = {"radius": "init_radius", "max_tries": "init_max_tries",
                  "components": "init_components", "restarts": "init_dadvi_restarts",
                  **{k: f"init_dadvi_{k}" for k in DADVI_DEFAULTS}}

#: The position initializers selectable by ``SamplerSpec.position_init``, keyed by its value:
#: ``(mixin, {spec option: mixin kwarg}, {mixin kwarg: value it is set to})``. One slot, so at most
#: one composes: Pathfinder can never be stacked on the uniform draw. ``"pathfinder"`` and
#: ``"multipath"`` are one mixin, single- and multi-path, each with the paper's defaults.
_POSITION_INIT = {
    "uniform": (UniformInit, {"radius": "init_radius", "max_tries": "init_max_tries"}, {}),
    "pathfinder": (PathfinderInit, _PATHFINDER_OPTIONS, {"init_pathfinder_paths": 1}),
    "multipath": (PathfinderInit, {**_PATHFINDER_OPTIONS, "num_paths": "init_pathfinder_paths",
                                   "resample": "init_pathfinder_resample"},
                  {"init_pathfinder_paths": MULTIPATH_DEFAULTS["num_paths"],
                   "init_pathfinder_resample": MULTIPATH_DEFAULTS["resample"]}),
    "advi": (ADVIInit, _ADVI_OPTIONS, {}),
    "dadvi": (DADVIInit, _DADVI_OPTIONS, {}),
}

#: The step-size initializers selectable by ``SamplerSpec.step_size_init`` (same layout). Its own
#: slot, because it is independent of the position: a fully supplied start still wants a step.
_STEP_SIZE_INIT = {
    "line_search": (StepSizeLineSearch, {"target_accept": "init_target_accept",
                                         "step_size_min": "init_step_size_min",
                                         "max_halvings": "init_step_size_max_halvings"}, {}),
}

#: Sampler kwargs the factory derives itself, so an ``algo_kwargs`` entry would be overwritten
#: (or would contradict the spec): each maps to what to set instead.
_FACTORY_OWNED_KWARGS = {
    "init_radius": "spec.position_init_params['radius']",
    "init_max_tries": "spec.position_init_params['max_tries']",
    "init_components": "spec.position_init_params['components'] (pathfinder / multipath / advi / "
                       "dadvi)",
    "init_dadvi_restarts": "spec.position_init_params['restarts'] (dadvi)",
    "init_target_accept": "spec.step_size_init_params['target_accept']",
    "init_step_size_min": "spec.step_size_init_params['step_size_min']",
    "init_step_size_max_halvings": "spec.step_size_init_params['max_halvings']",
    "init_pathfinder_paths": "spec.position_init = 'multipath' and its params['num_paths']",
    "init_pathfinder_resample": "spec.position_init_params['resample'] (multipath)",
    **{f"init_pathfinder_{k}": f"spec.position_init_params['{k}'] (pathfinder / multipath)"
       for k in ("history", "max_iters", "rel_tol", "elbo_draws", "draws", "c1", "c2",
                 "max_halvings", "patience")},
    **{f"init_advi_{k}": f"spec.position_init_params['{k}'] (advi)" for k in ADVI_DEFAULTS},
    **{f"init_dadvi_{k}": f"spec.position_init_params['{k}'] (dadvi)" for k in DADVI_DEFAULTS},
    "init_fixed": "build(init=...): the parameters it names are the fixed set",
    "init_labels": "spec.position_init (None leaves the labels where build() put them)",
}


def _check_init(spec, static: bool) -> tuple[dict, dict]:
    """Validate the two initialization slots: ``({slot: mixin}, mixin kwargs)``.

    Refused rather than ignored, the policy of ``integrator_params`` and ``tempering_params``: an
    unknown initializer, an unknown option, an option for a ``None`` slot, and an old
    ``algo_kwargs`` key all raise, so a typo cannot silently leave the default in force.
    """
    owned = sorted(set(spec.algo_kwargs) & set(_FACTORY_OWNED_KWARGS))
    if owned:
        raise ValueError(
            "algo_kwargs sets " + ", ".join(owned) + ", which the factory sets itself; use "
            + "; ".join(f"{k} -> {_FACTORY_OWNED_KWARGS[k]}" for k in owned))
    mixins, kwargs = {}, {}
    for slot, table in (("position_init", _POSITION_INIT), ("step_size_init", _STEP_SIZE_INIT)):
        kind, params = getattr(spec, slot), dict(getattr(spec, slot + "_params"))
        if kind is None:
            if params:
                raise ValueError(f"spec.{slot}_params is {params} but spec.{slot} is None, so "
                                 f"nothing would read it")
            continue
        if kind not in table:
            raise ValueError(f"unknown {slot} {kind!r} (use one of {sorted(table)} or None)")
        mixin, options, preset = table[kind]
        unknown = sorted(set(params) - set(options))
        if unknown:
            raise ValueError(f"unknown {slot}_params {unknown} for {kind!r} "
                             f"(it takes {sorted(options)})")
        kwargs.update(preset)
        kwargs.update({options[k]: v for k, v in params.items()})
        mixins[slot] = mixin
    if static and spec.position_init in ("pathfinder", "multipath", "advi", "dadvi"):
        raise ValueError(
            f"base 'static' has no continuous coordinate for position_init="
            f"{spec.position_init!r} to fit. Use position_init = 'uniform' (it draws the labels) "
            f"or None.")
    if static and spec.step_size_init is not None:
        raise ValueError(
            f"base 'static' takes no step: there is no step size for step_size_init="
            f"{spec.step_size_init!r} to search. Set spec.step_size_init = None.")
    return mixins, kwargs


def _base_name(spec) -> tuple[str, bool]:
    """``spec.base`` split into the underlying algorithm and whether it is tempered."""
    if spec.base.startswith(_TEMPERED_PREFIX):
        return spec.base[len(_TEMPERED_PREFIX):], True
    return spec.base, False

#: Default cheap sub-steps per expensive gradient when ``spec.integrator == "multirate"``.
MULTIRATE_DEFAULT_N = 4


def _build_leapfrog(model, potentials, kinetics, params):
    return leapfrog(potentials, kinetics)


def _build_multirate(model, potentials, kinetics, params):
    """The multi-rate (RESPA) splitting over the model's declared cheap/expensive components."""
    cheap, expensive = split_potentials(model, potentials)
    n = int(params.get("n", MULTIRATE_DEFAULT_N))
    log.debug("multi-rate integrator: n=%d, cheap %s, expensive %s", n,
              [p.id for p in cheap], [p.id for p in expensive])
    return multirate_leapfrog(cheap, expensive, kinetics, n=n)   # raises on a degenerate split


def _build_line_search(model, potentials, kinetics, params, *, markovian=False):
    """A WALNUTS line-search integrator over a *base* integrator, itself built from this table.

    ``params["base"]`` picks the base (``"leapfrog"`` or ``"multirate"``) and
    ``params["base_params"]`` configures it, so a line search can refine either a plain leapfrog
    step or a whole multi-rate step. The base's options are nested rather than flat so each
    level is validated on its own and neither can steal the other's keys.
    """
    base_name = params.get("base", "leapfrog")
    if base_name not in _LINE_SEARCH_BASES:
        raise ValueError(f"unknown line-search base integrator {base_name!r} "
                         f"(use one of {sorted(_LINE_SEARCH_BASES)})")
    base_params = dict(params.get("base_params", {}))
    _check_integrator_params(base_name, base_params)
    base = _INTEGRATOR[base_name](model, potentials, kinetics, base_params)
    kwargs = {k: params[k] for k in ("schedule", "error_thresholds") if k in params}
    if markovian:
        if "p" in params:
            kwargs["p"] = params["p"]
        return MarkovianLineSearchIntegrator(base, potentials, kinetics, **kwargs)
    return LineSearchIntegrator(base, potentials, kinetics, **kwargs)


#: Integrator builders keyed by ``SamplerSpec.integrator``; each takes
#: ``(model, potentials, kinetics, params)``.
_INTEGRATOR = {
    "leapfrog": _build_leapfrog,
    "multirate": _build_multirate,
    "line_search": _build_line_search,
    "markovian_line_search": partial(_build_line_search, markovian=True),
}

#: The ``integrator_params`` keys each builder accepts. A typo would otherwise be silently
#: ignored --- the same failure mode the duplicate-potential-id guard exists to prevent.
_INTEGRATOR_PARAMS = {
    "leapfrog": frozenset(),
    "multirate": frozenset({"n"}),
    "line_search": frozenset({"base", "base_params", "schedule", "error_thresholds"}),
    "markovian_line_search": frozenset({"base", "base_params", "schedule",
                                        "error_thresholds", "p"}),
}

#: Integrators usable as a line-search *base*: deterministic, and their ``step`` preserves the
#: ``integrator_data`` structure (the line search drives a base inside a ``fori_loop``).
_LINE_SEARCH_BASES = ("leapfrog", "multirate")


def _check_integrator_params(name: str, params: dict) -> None:
    unknown = sorted(set(params) - _INTEGRATOR_PARAMS[name])
    if unknown:
        raise ValueError(
            f"unknown integrator_params {unknown} for integrator {name!r} "
            f"(it takes {sorted(_INTEGRATOR_PARAMS[name]) or 'no options'})")


def _build_integrator(spec, model, potentials, kinetics):
    if spec.integrator not in _INTEGRATOR:
        raise ValueError(
            f"unknown integrator {spec.integrator!r} (use one of {sorted(_INTEGRATOR)})")
    params = dict(spec.integrator_params)
    _check_integrator_params(spec.integrator, params)
    return _INTEGRATOR[spec.integrator](model, potentials, kinetics, params)


def _has_adaptive_unit_vector(model) -> bool:
    """Does this model have a unit vector whose chart asks to be fitted?

    Unlike ``centered`` --- which defaults to ``False``, making ``spec.centering`` a free opt-in
    --- ``UnitVectorParameter.adaptive`` defaults to **True**: the parameter itself asks for the
    adaptation, and its docstring promises it. So the gate is a property of the model rather than
    a spec field, and a user who does not want it writes ``adaptive=False`` on the parameter.
    Gating this on ``spec.centering`` instead would silently override that opt-in and couple two
    unrelated knobs (see ``docs/design/09``).
    """
    return any(isinstance(p, UnitVectorParameter) and p.adaptive for p in model.parameters)


#: ``BlockSpec.params`` keys a ``"riemannian"`` block accepts; the Hessian-only ones are refused
#: next to a callable metric, where they would be silently ignored.
_RIEMANNIAN_PARAMS = frozenset({"metric", "clamp", "softness", "adapt_softness",
                                "softness_quantile", "softness_ratio", "solver", "solver_params"})
_HESSIAN_ONLY_PARAMS = frozenset({"clamp", "softness", "adapt_softness", "softness_quantile",
                                  "softness_ratio"})


def _check_callable_metric(metric, model, size: int, name: str) -> None:
    """Evaluate a user metric once at the model's default coordinate: the right shape, finite, and
    symmetric positive definite. Caught here it names the block; caught inside the first
    trajectory it would be a NaN divergence on every transition."""
    import jax.numpy as jnp
    q = model.sample_to_coordinate(jnp.asarray(model.default_sample(), float),
                                   model.init_chart_hyperparams(), model.init_chart_indices())
    labels = (jnp.asarray(model.default_discrete()) if getattr(model, "discrete_dim", 0)
              else None)
    from ..hmc.state import HamiltonianContext
    ctx = HamiltonianContext(model.init_chart_hyperparams(), model.init_chart_indices(), {},
                             discrete=labels)
    G = np.asarray(metric.pre(q, ctx, None), dtype=float)
    ok_shape = G.shape in ((size,), (size, size))
    if not ok_shape:
        raise ValueError(
            f"riemannian block {name!r}: params['metric'] returned shape {G.shape}; it must be "
            f"({size}, {size}) (a dense SPD metric) or ({size},) (a positive diagonal) over the "
            f"block's {size} coordinate(s)")
    if not np.all(np.isfinite(G)):
        raise ValueError(f"riemannian block {name!r}: params['metric'] is not finite at the "
                         f"model's default coordinate")
    if G.ndim == 1:
        if np.any(G <= 0):
            raise ValueError(f"riemannian block {name!r}: the diagonal metric must be positive, "
                             f"got {G} at the model's default coordinate")
        return
    if not np.allclose(G, G.T, rtol=1e-5, atol=1e-8 * max(1.0, float(np.abs(G).max()))):
        raise ValueError(f"riemannian block {name!r}: params['metric'] is not symmetric at the "
                         f"model's default coordinate")
    if np.any(np.linalg.eigvalsh(0.5 * (G + G.T)) <= 0):
        raise ValueError(f"riemannian block {name!r}: params['metric'] is not positive definite "
                         f"at the model's default coordinate")


def _riemannian_kinetic(block, model, potentials, kid, slices):
    """Lower a ``"riemannian"`` block: a callable metric if ``params["metric"]`` is given, the
    clamped block Hessian of the target otherwise; solved by the configured fixed-point solver."""
    from ..hmc import RiemannianKinetic, CallableMetric, HessianMetric
    from ..hmc.solvers import resolve_solver
    params = dict(block.params)
    unknown = sorted(set(params) - _RIEMANNIAN_PARAMS)
    if unknown:
        raise ValueError(f"unknown params {unknown} for riemannian block {kid!r} "
                         f"(it takes {sorted(_RIEMANNIAN_PARAMS)})")
    size = sum(e - s for s, e in slices)
    solver = resolve_solver(params.get("solver"), **dict(params.get("solver_params") or {}))
    fn = params.get("metric")
    if fn is not None:
        misplaced = sorted(set(params) & _HESSIAN_ONLY_PARAMS)
        if misplaced:
            raise ValueError(
                f"riemannian block {kid!r}: {misplaced} configure the Hessian metric, but "
                f"params['metric'] supplies one --- they would be ignored")
        if not callable(fn):
            raise TypeError(f"riemannian block {kid!r}: params['metric'] must be callable "
                            f"(coords -> G), got {type(fn).__name__}")
        metric = CallableMetric(fn, model, size)
        _check_callable_metric(metric, model, size, kid)
    else:
        metric = HessianMetric(
            potentials, clamp=params.get("clamp", "softabs"),
            softness=float(params.get("softness", 1.0)),
            adapt_softness=bool(params.get("adapt_softness", True)),
            softness_quantile=float(params.get("softness_quantile", 0.1)),
            softness_ratio=float(params.get("softness_ratio", 3.0)))
    return RiemannianKinetic(metric, solver=solver, id=kid, slices=slices)


def _block_kinetic(block, model, potentials=None):
    """A kinetic for one block (its id joins the parameter names; the id becomes a
    draw-component field name, so it must be a valid identifier). The block's coordinates are a
    list of slices, possibly non-contiguous.

    ``"learned_metric"`` lowers to a position-dependent :class:`LearnedDiagonalBlock` built from
    ``block.params["metric"]`` (a :class:`~mimcs.hmc.metric_expr.MetricExpr`) and an optional
    fitted ``block.params["metric_init"]``; it must be a single (contiguous) parameter.
    ``"riemannian"`` lowers to an implicit :class:`~mimcs.hmc.RiemannianKinetic` (any slices);
    its Hessian metric differentiates ``potentials``."""
    slices = list(block.coord_slices)
    kid = "__".join(block.names) if block.names else "blk_" + "_".join(
        f"{s}_{e}" for s, e in slices)
    if block.kind == "riemannian":
        return _riemannian_kinetic(block, model, potentials, kid, slices)
    if block.kind == "dense":
        return DenseQuadraticKinetic(id=kid, slices=slices)
    if block.kind == "diagonal":
        return DiagonalQuadraticKinetic(id=kid, slices=slices)
    if block.kind == "lowrank":
        return LowRankQuadraticKinetic(id=kid, slices=slices,
                                       rank=int(block.params.get("rank", 4)))
    if block.kind == "learned_metric":
        if len(block.names) != 1 or len(slices) != 1:
            raise NotImplementedError(
                "learned_metric requires a single (contiguous) parameter block")
        return build_block(model, block.names[0], block.params["metric"],
                           init=block.params.get("metric_init"),
                           shape=block.params.get("shape"))    # None: diagonal; "dense"/("lowrank",J)
    raise NotImplementedError(
        f"block kind {block.kind!r} is not implemented yet (relativistic is stage 2+)")


#: Whether each integrator emits a step-size proxy, read off the classes so the values cannot
#: drift. The untempered path gates on the *instance* attribute (see ``build_sampler``); the
#: tempered path cannot, because its integrator is built over product components that only exist
#: inside ``parallel_tempering``, so it consults this table by name instead.
#: Integrators that consume per-step randomness, keyed by ``SamplerSpec.integrator``. They are
#: only *randomized* under a base that declares the draws for them
#: (``BaseHMC.supplies_integrator_rng``); under any other base they degrade to their deterministic
#: variant without complaining, which is what ``build_sampler`` refuses rather than deliver
#: quietly. A name table for the same reason as ``_EMITS_PROXY``: the tempered path has no
#: integrator instance to ask, and ``n_rng_per_step`` is set per *instance* from the schedule
#: length rather than on the class, so it cannot be read off one.
_NEEDS_PER_STEP_RNG = frozenset({"markovian_line_search"})

_EMITS_PROXY = {
    "leapfrog": False,
    "multirate": False,
    "line_search": LineSearchIntegrator.emits_step_size_proxy,
    "markovian_line_search": MarkovianLineSearchIntegrator.emits_step_size_proxy,
}


def _tempered_integrator_builder(spec):
    """``(potentials, kinetics, K) -> integrator`` over the product components.

    A callable rather than an instance because the product potentials and kinetics are built
    inside ``parallel_tempering``. The *base* model is passed to the integrator builders, not the
    ``ProductModel``: the only builder that reads it is multi-rate, whose cheap/expensive split is
    a statement about the model's components (``split_potentials`` unwraps the tempered wrappers).
    """
    name, params = spec.integrator, dict(spec.integrator_params)
    _check_integrator_params(name, params)

    def build(potentials, kinetics, n_temperatures: int):
        p = dict(params)
        if name in BUDGETED_INTEGRATORS:
            # The budget is stated per temperature; ``mimcs.pt`` owns what that means over the
            # product space, so ask it rather than restate the rule (or the default) here.
            p["error_thresholds"] = product_error_thresholds(
                p.get("error_thresholds"), n_temperatures)
        return _INTEGRATOR[name](spec.model, potentials, kinetics, p)

    return build


def _build_tempered(spec, algo, kinetics, mixins, kwargs, *, seed, position):
    """Build a parallel-tempered sampler by delegating to :func:`~mimcs.pt.parallel_tempering`.

    The mixin list assembled for an ordinary sampler is *split* rather than reused wholesale: the
    mass and metric adaptations belong to each temperature (they fit that rung's own width, and a
    hot rung is wider), while the step size, warmup termination and the initialization mixins are
    global. That split is the whole reason PT keeps K adaptation hosts (doc 13).
    """
    from ..pt import parallel_tempering

    params = dict(spec.tempering_params)
    unknown = sorted(set(params) - _TEMPERING_PARAMS)
    if unknown:
        raise ValueError(f"unknown tempering_params {unknown} for base {spec.base!r} "
                         f"(it takes {sorted(_TEMPERING_PARAMS)})")
    if spec.centering:
        raise NotImplementedError(
            "centering is not supported with a tempered base: a chart's (mu, sigma) is shared by "
            "every temperature, so it is neither a per-rung quantity nor well defined from the "
            "product coordinate. Set spec.centering = False.")
    if _has_adaptive_unit_vector(spec.model):
        # The same argument as centering, and the failure would be quieter: a ProductModel's
        # `parameters` *is* the base model's list, so the mixin would find the adaptive unit
        # vectors and then rechart using base-model offsets against a (K * n) product
        # coordinate --- wrong, with nothing raising.
        raise NotImplementedError(
            "an adaptive unit vector is not supported with a tempered base: the chart's pole is "
            "shared by every temperature, so it is neither a per-rung quantity nor well defined "
            "from the product coordinate. Set adaptive=False on the unit-vector parameter(s).")
    per_temperature = [m for m in mixins if m in _PER_TEMPERATURE_ADAPTATIONS]
    global_mixins = [m for m in mixins if m not in _PER_TEMPERATURE_ADAPTATIONS]
    log.info("parallel tempering: global mixins %s, per-temperature %s",
             [m.__name__ for m in global_mixins], [m.__name__ for m in per_temperature])
    return parallel_tempering(
        spec.model, position, base=algo, kinetics=kinetics,
        integrator=_tempered_integrator_builder(spec), step_size=spec.step_size, seed=seed,
        extra_mixins=tuple(global_mixins), adapt_mixins=tuple(per_temperature),
        discrete_scan=spec.discrete_scan, **params, **kwargs)


def _check_discrete(spec, model) -> None:
    """Guard ``spec.discrete``: one entry per discrete parameter, positionally, with a known kind.

    The **positional** check is the one that matters. Refinement rules address a slot by index
    (``discrete[1].kind``), so a list whose order drifted from ``model.discrete_parameters`` would
    apply a method to the wrong parameter and sample a perfectly plausible wrong posterior. It is a
    ``ValueError`` rather than an assert because a hand-edited spec can reach it.

    Checked on every model, not only one with integer parameters, so a typo raises everywhere
    rather than only where the field bites.
    """
    from ..samplers.discrete_updates import DISCRETE_METHODS
    if spec.discrete_scan not in _DISCRETE_SCAN:
        raise ValueError(f"unknown discrete_scan {spec.discrete_scan!r} "
                         f"(use one of {sorted(_DISCRETE_SCAN)})")
    names = [p.name for p in getattr(model, "discrete_parameters", ())]
    got = [d.name for d in spec.discrete]
    if got != names:
        raise ValueError(
            f"spec.discrete names {got}, but the model's discrete parameters are {names}. It must "
            f"carry exactly one entry per discrete parameter, in the model's own order: rules "
            f"address these slots by index, so a permutation would silently give a parameter "
            f"another one's update method")
    by_name = {p.name: p for p in getattr(model, "discrete_parameters", ())}
    for d in spec.discrete:
        if d.kind not in DISCRETE_METHODS:
            raise ValueError(
                f"unknown discrete update kind {d.kind!r} for parameter {d.name!r} "
                f"(use one of {list(DISCRETE_METHODS)})")
        p = by_name[d.name]
        if d.kind != "random_walk" and (p.lower_value is None or p.upper_value is None):
            raise ValueError(
                f"discrete parameter {d.name!r} has an open bound, so it has no enumerable "
                f"support and the {d.kind!r} update, which enumerates it, cannot move it. Use "
                f"kind 'random_walk'.")
        if d.kind == "metropolis":
            proposal = d.params.get("proposal")
            if proposal is not None and proposal not in _DISCRETE_PROPOSAL:
                raise ValueError(
                    f"unknown discrete proposal {proposal!r} for parameter {d.name!r} "
                    f"(use {sorted(_DISCRETE_PROPOSAL)} or None for the uniform proposal)")


def _check_static(spec, model, tempered: bool) -> None:
    """Guard the ``"static"`` base: it moves nothing continuous, so several spec fields are moot.

    Refused rather than silently ignored, the same policy the rest of ``build`` follows: a user who
    asked for an adapted step size and got a sampler with no step size at all has been handed a
    different algorithm from the one they asked for. ``discrete_only_base_rule`` sets all three
    consistently, so these fire only for a hand-edited spec.
    """
    if not model.discrete_dim:
        raise ValueError(
            "base 'static' moves nothing at all on a model with no discrete parameters: every "
            "coordinate would stay exactly where it started. It exists for a model that is *only* "
            "discrete, where the Gibbs sweep composed over it does all the moving.")
    if tempered:
        raise ValueError(
            "base 'pt_static' is not supported: parallel tempering builds product kinetics and "
            "tempered potentials over a continuous coordinate, and a static base has neither. "
            "Temper a discrete-only model by giving it a NUTS base over its (empty) continuous "
            "block, or sample it untempered.")
    if spec.blocks:
        raise ValueError(
            f"base 'static' has no kinetics, but the spec carries {len(spec.blocks)} block(s) "
            f"({', '.join('+'.join(b.names) for b in spec.blocks)}). A block *is* a kinetic over "
            f"a coordinate slice; set spec.blocks = [].")
    if spec.adapt_step_size:
        raise ValueError(
            "base 'static' takes no step: there is no step size to adapt. Set "
            "spec.adapt_step_size = False.")
    if spec.mass_adapt is not None:
        raise ValueError(
            f"base 'static' has no kinetics for mass_adapt={spec.mass_adapt!r} to fit. Set "
            f"spec.mass_adapt = None.")


def _init_position(spec, init) -> tuple:
    """``(position, fixed)``: the starting position ``build`` hands the sampler, and the names of
    the parameters ``build(init=...)`` supplied, which ``initialize()`` must keep.

    ``init`` may be a (possibly partial) ``{name: value}`` dict --- its names are the fixed set ---
    or a flat ambient array, which fixes every continuous parameter. Everything it does not name
    starts from the **evidence warm start** (its last draw) if there is one, else from the model's
    default point; :meth:`~mimcs.model.Model.complete_sample` re-charts an unnamed child under a
    named parent, so it stays in support, and refuses a named value outside its support *here*,
    rather than as a non-finite density at the first step.

    For a model with integer parameters the position is a **dict**, because that is the only
    channel that carries both halves of a state (``_as_sample_flat`` / ``_as_discrete_flat`` in
    ``mimcs/samplers/metropolis.py``). Warm-starting the continuous block to a fitted
    configuration while resetting the labels to their lower bound would pair a position with the
    wrong assignment --- for a mixture, every observation's coordinates fitted under one
    clustering and every label saying "cluster 0". The tempered path takes the same dict:
    ``parallel_tempering`` tiles both halves across the ladder.

    What ``initialize()`` then does with the unfixed rest is ``spec.position_init``'s business:
    ``"uniform"`` redraws it (labels included), ``None`` keeps this position.
    """
    model = spec.model
    ev = spec.evidence
    base_sample, base_labels = None, None
    source = "the model's default point"
    if ev is not None and ev.samples is not None and len(ev.samples):
        base_sample = np.asarray(ev.samples[-1], dtype=float)
        source = f"the last of {len(ev.samples)} evidence draw(s) (warm start)"
        z = getattr(ev, "discrete", None)
        if model.discrete_dim and z is not None and len(z) == len(ev.samples):
            base_labels = np.asarray(z[-1], dtype=np.int32)
            source += ", labels included"
        elif model.discrete_dim:
            source += "; labels from the model's default (not carried by this evidence)"
    if init is None:
        values = {}
    elif isinstance(init, dict):
        values = dict(init)
    else:
        arr = np.asarray(init, dtype=float).reshape(-1)
        if arr.size != model.ambient_dim:
            raise ValueError(
                f"init has {arr.size} element(s), but the model's flat sample has "
                f"{model.ambient_dim} (ambient_dim); pass a flat ambient sample, or a "
                f"{{name: value}} dict naming only the parameters you want to fix")
        values = model.unpack_sample(arr)
    sample = model.complete_sample(values, base_sample)   # raises on unknown names / support
    fixed = tuple([p.name for p in model.parameters if p.name in values]
                  + [p.name for p in model.discrete_parameters if p.name in values])
    if values:
        log.debug("initial position: %s supplied by build(init=...) and fixed; the rest from %s",
                  list(fixed), source)
    else:
        log.debug("initial position: %s; nothing fixed", source)
    if model.discrete_dim:
        labels = model.complete_discrete(values, base_labels)
        return {**model.unpack_sample(sample), **model.unpack_discrete(labels)}, fixed
    return np.asarray(sample, dtype=float), fixed


def build_sampler(spec, *, seed: int = 0, init=None, buffer_size=None, window_size=None):
    """Construct the sampler described by ``spec``.

    ``buffer_size`` sizes the RNG buffer. ``None`` (the default) means "unspecified", leaving
    ``spec.algo_kwargs["buffer_size"]`` --- which has always reached the constructor --- or the
    1024 default in force; anything else overrides both. It is a **memory** knob, and the reason
    to reach for it is that the buffer is ``B * sum(prod(shape))`` floats per component: for NUTS
    that is dominated by ``leaf_select`` and so is ~21 MB at the defaults almost regardless of the
    model's dimension (doc 03). It is not stream-neutral --- two runs at the same seed and
    different ``buffer_size`` agree only up to the first refill.

    ``window_size`` is the iterations ``warmup``/``sample`` run per compiled call (doc 02,
    "Windows"); ``None`` leaves ``spec.algo_kwargs["window_size"]`` or the default (100) in force,
    anything else overrides both. Unlike ``buffer_size`` it *is* stream-neutral: a window never
    crosses a refill or a termination boundary. 1 is the per-iteration loop.
    """
    model = spec.model
    algo_name, tempered = _base_name(spec)
    if algo_name not in _BASE:
        # ``pt_static`` is left out of the suggestions: a static base has no continuous
        # coordinate for tempered potentials or product kinetics to act on, so offering it here
        # would point at an option ``_check_static`` immediately refuses.
        raise ValueError(
            f"unknown base {spec.base!r} (use one of "
            f"{sorted(list(_BASE) + [_TEMPERED_PREFIX + b for b in _BASE if b not in _STATIC_BASES])})")
    if not tempered and spec.tempering_params:
        raise ValueError(
            f"tempering_params were given but base {spec.base!r} is not tempered; use "
            f"{_TEMPERED_PREFIX + algo_name!r}")
    # Validated whether or not the model has discrete parameters, so a typo raises on every model
    # rather than only on the ones where the field bites --- the same reason ``mass_adapt`` is
    # checked before the append that uses it.
    _check_discrete(spec, model)
    static = algo_name in _STATIC_BASES
    if static:
        _check_static(spec, model, tempered)
    # The potentials exist before the kinetics because a Hessian-metric block differentiates them ---
    # on the tempered path too, where they are the *untempered* components: each rung's metric
    # weights them by its own beta (``HessianMetric.bind_tempering``, bound by
    # ``parallel_tempering``), and ``parallel_tempering`` builds its own tempered wrappers to kick.
    potentials = None if static else default_potentials(model)
    # Block kinetics are the model's *own* block structure either way; under tempering
    # ``parallel_tempering`` wraps each one to apply at every temperature (doc 13).
    kinetics = [_block_kinetic(b, model, potentials) for b in spec.blocks]
    if spec.integrator == "multirate" and any(
            isinstance(getattr(k, "metric", None), HessianMetric) for k in kinetics):
        log.warning(
            "a Hessian-metric riemannian block under the multirate integrator: the kinetic runs in "
            "RESPA's inner loop, and its metric is the Hessian of the *whole* target, expensive "
            "components included --- so that Hessian is paid %s times per step, which defeats the "
            "point of sub-stepping the cheap components.",
            spec.integrator_params.get("n", MULTIRATE_DEFAULT_N))
    if spec.integrator not in _INTEGRATOR:
        raise ValueError(
            f"unknown integrator {spec.integrator!r} (use one of {sorted(_INTEGRATOR)})")
    if (not static and spec.integrator in _NEEDS_PER_STEP_RNG
            and not _BASE[algo_name].supplies_integrator_rng):
        # Refused rather than delivered quietly: the integrator would still *build*, and still
        # run, but as its deterministic variant --- `integrate` has no per-step coins to give it,
        # so no unforced refinement ever fires. A user who asked for the randomized one would get
        # WALNUTS-D and no indication of it.
        raise ValueError(
            f"integrator {spec.integrator!r} needs per-step randomness, which base "
            f"{spec.base!r} does not supply: it integrates a whole trajectory in one call, so "
            f"the integrator would silently run as its deterministic variant. Use a NUTS base "
            f"(it draws per-leaf coins), or integrator='line_search' for the deterministic "
            f"variant by choice.")
    # The integrator is built before the mixins because the step-size mixin depends on it. Under
    # tempering it cannot be built yet (its components are the product ones), so the choice is
    # made from the integrator's name instead --- the same fact, read off the class.
    if static or tempered:
        # A static base has no Hamiltonian at all; a tempered one cannot build its integrator yet
        # (its components are the product ones), so the proxy question is answered from the
        # integrator's *name* instead --- the same fact, read off the class.
        integrator, emits_proxy = None, False if static else _EMITS_PROXY[spec.integrator]
    else:
        integrator = _build_integrator(spec, model, potentials, kinetics)
        emits_proxy = integrator.emits_step_size_proxy
    if tempered:
        potentials = None       # the tempered sampler kicks its own product potentials

    mixins = []
    # Warmup termination goes first (outermost): it only observes the drawn sample --- after every
    # adaptation has had its say --- and decides via should_stop() whether to end warmup.
    term = getattr(spec, "terminate", None)
    if term:
        if term not in _TERMINATION:
            raise ValueError(
                f"unknown terminate {term!r} (use {sorted(_TERMINATION)} or None)")
        mixins.append(_TERMINATION[term])
    if spec.adapt_step_size and not static:
        # A line-search integrator refines until the energy error is within budget, so its *real*
        # acceptance is ~1 whatever the macro step size and acceptance-driven adaptation runs the
        # step away upward; it must be driven by the integrator's proxy instead. This is a
        # **swap**, not an addition: LineSearchStepSizeAdaptation subclasses RobbinsMonroStepSize,
        # so listing both would raise "Cannot create a consistent MRO". Gated on the integrator
        # attribute the samplers themselves read, so any future proxy-emitting integrator is
        # handled without touching this.
        mixins.append(LineSearchStepSizeAdaptation if emits_proxy else RobbinsMonroStepSize)
    # Validated on `is not None` rather than truthiness, and before the append, so that a typo
    # raises even for a model whose blocks are all lowrank/learned_metric (where the mixin would
    # be inert). The two are list-aware and share a block filter, so this is a swap, not a stack.
    if spec.mass_adapt is not None:
        if spec.mass_adapt not in _MASS:
            raise ValueError(f"unknown mass_adapt {spec.mass_adapt!r} "
                             f"(use {sorted(_MASS)} or None)")
        if not static:
            mixins.append(_MASS[spec.mass_adapt])  # fits each diagonal/dense block over its slice
    if any(b.kind == "lowrank" for b in spec.blocks):
        mixins.append(LowRankAdaptation)         # adapts the low-rank blocks (partitions with the
                                                 # mass adaptation, which skips them: mass_mode
                                                 # is None) --- so `mass_adapt` does not reach them
    learned = [b for b in spec.blocks if b.kind == "learned_metric"]
    if any(b.params.get("shape") is None for b in learned):
        mixins.append(MetricAdaptation)          # SGD-adapts the diagonal learned blocks (also
                                                 # skipped by the mass adaptation: mass_mode None)
    if any(b.params.get("shape") is not None for b in learned):
        mixins.append(ShapedMetricAdaptation)    # adapts the shaped (D(x)^1/2 A D(x)^1/2) blocks
    if any(getattr(k, "adapts_softness", False) for k in kinetics):
        mixins.append(HessianSoftnessAdaptation)  # the Hessian-metric blocks' softness 1/b
    if spec.centering:
        mixins.append(RobustCenteringAdaptation)
    if _has_adaptive_unit_vector(model):
        # Lowest adaptation priority, so the chart is refitted *before* the mass adaptation reads
        # the score --- the same order the hand-built path uses (``mimcs.testing.runner``).
        mixins.append(UnitVectorCenteringAdaptation)
    # Initialization mixins (inert until sampler.initialize() is called), one per set slot. The
    # step-size one is appended first, so the position one sits deeper and runs first: the step is
    # searched at the position actually chosen. Both are Hamiltonian-only --- ``UniformInit``
    # redraws through ``state_at_coordinate``, which lives on ``BaseHMC`` --- and a static base
    # has no coordinate to draw. ``position_init`` still reaches it, as ``init_labels``: the
    # labels are the only position it has.
    init_mixins, init_kwargs = _check_init(spec, static)
    if not static:
        mixins += [init_mixins[slot] for slot in ("step_size_init", "position_init")
                   if slot in init_mixins]
    # The discrete pair goes last, so the sweep sits immediately left of the base algorithm --- the
    # invariant every hand-built site holds (``mimcs/testing/runner.py`` and the tests), and the one
    # the module docstring of ``samplers/gibbs.py`` states. Two consequences
    # worth naming, because both are load-bearing:
    #
    # * ``DiscreteMarginalAdaptation`` must be **left of** the sweep --- it writes the proposal
    #   tables the sweep reads.
    # * Being deeper than ``UniformInit`` means the sweep's ``_initialize_hooks`` randomizes the
    #   labels *before* the position is drawn, so ``UniformInit``'s finite-density retry tests the
    #   coordinate against the labels the chain will actually start from. ``state_at_coordinate``
    #   carries ``discrete`` through untouched, so nothing is lost the other way either.
    #
    # Under tempering only the adaptation is added: ``parallel_tempering`` injects the sweep itself
    # (between ``ReplicaExchangeMixin`` and the selection mixins, a position that cannot be
    # expressed from out here), so adding it as well would both misplace it and duplicate it into
    # an MRO error.
    if model.discrete_dim:
        # Appended if *any* parameter wants it, and the mixin then filters at run time to the
        # parameters it owns --- the idiom `if any(b.kind == "lowrank" ...)` already uses for the
        # block adaptations. A model whose every parameter is on an exact conditional update gets
        # no proposal adaptation at all, because there is no proposal to adapt.
        if any(d.kind == "metropolis" and d.params.get("proposal") == "marginal"
               for d in spec.discrete):
            mixins.append(DiscreteMarginalAdaptation)
        # Same idiom for the random walk's scale: appended if any parameter wants it, and the mixin
        # then owns only the random-walk parameters.
        if any(d.kind == "random_walk" and d.params.get("adapt", True) for d in spec.discrete):
            mixins.append(DiscreteRandomWalkAdaptation)
        if not tempered:
            mixins.append(_DISCRETE_SCAN[spec.discrete_scan])

    kwargs = dict(spec.algo_kwargs)
    kwargs.setdefault("target_accept", 0.8)
    # The initializers' options, the supplied start and what initialize() must keep of it.
    kwargs.update(init_kwargs)
    position, fixed = _init_position(spec, init)
    kwargs["init_fixed"] = fixed
    kwargs["init_labels"] = spec.position_init is not None
    if spec.mass_adapt in _MASS_TARGET:
        # One kwarg read by ScoreMassAdaptation, LowRankAdaptation and the learned metrics, so
        # every block follows the same target. An explicit `algo_kwargs` value wins.
        kwargs.setdefault("mass_target", _MASS_TARGET[spec.mass_adapt])
    kwargs.setdefault("mass_min_samples", 50)
    if model.discrete_dim:
        # One plain dict, read by both the sweep and the proposal adaptation. Each derives what it
        # needs from it independently, so neither depends on which the MRO initialises first --- and
        # it reaches the tempered path too, where `parallel_tempering` injects the sweep itself.
        kwargs["discrete_update"] = {d.name: d.kind for d in spec.discrete}
        # Per-parameter starting scales (the evidence rule's, or hand-set) win for their own
        # parameter; a plain float in ``algo_kwargs`` still sets every other walk.
        scales = {d.name: d.params["init_log_scale"] for d in spec.discrete
                  if d.kind == "random_walk" and "init_log_scale" in d.params}
        if scales:
            base = kwargs.get("discrete_rw_init_log_scale", 0.0)
            if isinstance(base, dict):
                kwargs["discrete_rw_init_log_scale"] = {**base, **scales}
            else:
                kwargs["discrete_rw_init_log_scale"] = {
                    **{d.name: float(base) for d in spec.discrete if d.kind == "random_walk"},
                    **scales}
    if buffer_size is not None:
        kwargs["buffer_size"] = buffer_size      # an explicit argument beats the spec's own
    if window_size is not None:
        kwargs["window_size"] = window_size
    if model.discrete_dim:
        log.info("discrete: %s", ", ".join(str(d) for d in spec.discrete))
    log.info("building %s over %d kinetic block(s) [%s], %s, adaptations %s, "
             "seed %d, rng buffer %s, window %s", spec.base, len(kinetics),
             ", ".join(f"{k.id}[{b.kind}]" for k, b in zip(kinetics, spec.blocks)),
             "no integrator (static base)" if static else
             (spec.integrator + (f" {spec.integrator_params}" if spec.integrator_params else "")
              + " integrator"),
             [m.__name__ for m in mixins], seed, kwargs.get("buffer_size", "default"),
             kwargs.get("window_size", "default"))
    if tempered:
        return _build_tempered(spec, _BASE[algo_name], kinetics, mixins, kwargs,
                               seed=seed, position=position)

    Cls = make_sampler_class(*mixins, _BASE[algo_name])
    log.debug("composed class %s; integrator %s; potentials %s; algo kwargs %s",
              Cls.__name__, type(integrator).__name__,
              [type(p).__name__ for p in potentials or ()], kwargs)
    if static:
        # No kinetics, potentials, integrator or step size to hand it: ``StaticState`` has no
        # field for any of them, and passing them would only park them in ``self._kwargs``.
        return Cls(model, init_position=position, seed=seed, **kwargs)
    return Cls(model, init_position=position, seed=seed,
               kinetics=kinetics, potentials=potentials, integrator=integrator,
               step_size=spec.step_size, **kwargs)
