"""Factory wiring for discrete parameters --- ``analyze`` / ``make_sampler`` on an ``int`` model.

The factory used to **refuse** such a model, and the reason it refused is the reason these tests
are shaped the way they are: discrete parameters are kept out of ``model.parameters`` entirely, so
every rule would partition the continuous half perfectly well and hand back a sampler that never
moves a label --- and a frozen coordinate has zero variance, so it reports ESS = n and split R-hat
1.000. Nothing the factory or the summary prints would show it. The checks therefore lean on
statements that *can* fail:

* the built stack is compared **bit-for-bit** against a hand-composed one, with a sampler missing
  the marginal adaptation as the control that must differ (at ``k = 3``; at ``k = 2`` the two are
  bit-identical by the Hastings identity of doc 14, so a binary model cannot discriminate);
* the discrete-only path is checked against an **exactly enumerated** pmf, not against another
  sampler;
* the support-width gate is asserted on the composed MRO, not on the log line alone.

One finding worth stating because it makes an obvious test vacuous: the relative MRO order of
``DiscreteMarginalAdaptation`` and ``SystematicScanMetropolisWithinGibbs`` **cannot** change the draws.
They touch disjoint hooks --- the sweep composes on ``kernel``, the adaptation writes tables in
``_postprocess_hooks`` --- so a test that "verifies" the documented ordering passes whichever way
round they go. The ordering is a readability convention; what actually constrains the draws is the
sweep being left of the *base algorithm*, and (under tempering) inside the replica exchange.
"""

import itertools

import numpy as np
import jax.numpy as jnp
import pytest

from mimcs.adaptation import (ClassifierTermination, DiscreteMarginalAdaptation,
                              RobbinsMonroStepSize, ScoreMassAdaptation, StepSizeLineSearch,
                              UniformInit)
from mimcs.adaptation.discrete_marginal import WIDE_SUPPORT
from mimcs.samplers.discrete_updates import (EXACT_MAX_VALUES,
                                             EXACT_MAX_VALUES_ELEMENTWISE,
                                             EXACT_MIN_VALUES)
import mimcs
from mimcs.factory import analyze, make_sampler
from mimcs.factory.evidence import normalize
from mimcs.hmc import NUTS, DenseQuadraticKinetic, default_potentials, leapfrog
from mimcs.model import EuclideanParameter, IntegerParameter, Model
from mimcs.samplers import (SystematicScanMetropolisWithinGibbs, StaticContinuous, make_sampler_class)


def _mro(sampler_or_cls) -> list[str]:
    cls = sampler_or_cls if isinstance(sampler_or_cls, type) else type(sampler_or_cls)
    return [c.__name__ for c in cls.__mro__]


def _mixture(k=3, per=8, seed=0):
    """A `k`-component mixture: `k` means and one label per observation."""
    rng = np.random.default_rng(seed)
    y = np.concatenate([rng.normal(3.0 * (j - (k - 1) / 2), 1.0, per) for j in range(k)])

    def lp(v):
        return -0.5 * jnp.sum((y - v["mu"][v["z"]]) ** 2) - 0.5 * jnp.sum(v["mu"] ** 2)

    return Model([EuclideanParameter("mu", (k,))], {"p": lp},
                 discrete_parameters=[IntegerParameter("z", (k * per,), lower=0, upper=k - 1)]), y


def _binary_only(n=3, w=(1.3, -0.7, 2.1)):
    """A discrete-only Ising-ish target: no continuous parameters, exactly enumerable."""
    wv = jnp.asarray(w[:n], float)
    J = jnp.asarray([[0.0, 1.5, -0.9], [1.5, 0.0, 0.6], [-0.9, 0.6, 0.0]])[:n, :n]

    def lp(v):
        z = v["z"].astype(float)
        return jnp.dot(wv, z) + 0.5 * z @ J @ z

    return Model([], {"p": lp},
                 discrete_parameters=[IntegerParameter("z", (n,), lower=0, upper=1)]), lp


def _exact_pmf(lp, n):
    states = np.array(list(itertools.product((0, 1), repeat=n)))
    logp = np.array([float(lp({"z": jnp.asarray(s)})) for s in states])
    w = np.exp(logp - logp.max())
    return states, w / w.sum()


def _wide(ni, extra_narrow=False):
    """A model with one wide discrete parameter, optionally alongside a narrow (three-valued) one.
    Three, not two: a binary parameter learns no marginal at all (the proposal is the flip)."""
    disc = [IntegerParameter("w", (3,), lower=0, upper=ni - 1)]
    if extra_narrow:
        disc.append(IntegerParameter("z", (2,), lower=0, upper=2))

    def lp(v):
        return -0.5 * jnp.sum(v["mu"] ** 2) + 0.0 * jnp.sum(v["w"])

    return Model([EuclideanParameter("mu", (2,))], {"p": lp}, discrete_parameters=disc)


#: The same mixture written so the likelihood is a **scan component** over the labels, which is
#: what makes every candidate of an exact conditional draw cost O(1) element work. It is the only
#: difference from ``_wide``/``_mixture`` that the exact-Gibbs branch turns on.
_SCAN_SRC = """
data { int n; int k; array[n] real y; array[k] real w; }
parameters { ordered[k] mu; array[n] int<lower=1, upper=k> z; real<lower=0> sigma; }
model prior { mu ~ normal(0, 10); sigma ~ lognormal(0, 1); }
model lik scan(z, y) { z ~ categorical(w); y ~ normal(mu[z], sigma); }
"""


def _scan_mixture(k, n=12, seed=0):
    rng = np.random.default_rng(seed)
    return mimcs.compile_model(_SCAN_SRC, data={
        "n": n, "k": k, "y": rng.normal(size=n), "w": np.full(k, 1.0 / k)})


# --------------------------------------------------------------------------- #
# 1. the sweep is built at all                                                 #
# --------------------------------------------------------------------------- #

def test_the_factory_builds_a_sampler_that_moves_the_labels():
    """The refusal is gone, and what replaced it actually sweeps.

    ``handles_discrete`` is asserted alongside the MRO because it is the flag
    ``BaseSampler.__init__`` checks: a stack that failed to compose the sweep would have raised
    there rather than reaching this line, so the two together say the guard was satisfied for the
    right reason and not merely bypassed.
    """
    m, _ = _mixture()
    s = make_sampler(m, seed=0)
    assert "SystematicScanMetropolisWithinGibbs" in _mro(s)
    assert type(s).handles_discrete
    s.warmup(50)
    s.sample(50)
    z = np.asarray(s.get_discrete_flat())
    assert z.shape == (50, m.discrete_dim)
    assert len(np.unique(z, axis=0)) > 1              # the labels actually moved


_EMPTY_SRC = """
data { int n0; }
parameters {
  real m;
  array[3] int<lower=1, upper=5> k;               // exact Gibbs
  array[2] int<lower=0, upper=1> g;               // Metropolis
  array[2] ordinal int<lower=0, upper=14> a;      // random walk
%s}
model { m ~ normal(sum(k) + sum(g) + 0.1 * sum(a), 1); }
"""

#: one empty array of every update method, and a continuous one, between the non-empty ones
_EMPTY_DECLS = """
  array[n0] ordinal int<lower=0, upper=14> a0;
  array[n0] int<lower=1, upper=5> k0;
  array[n0] int<lower=0, upper=1> g0;
  array[n0] real<lower=0> y0;
"""


@pytest.mark.parametrize("scan", ["systematic", "random"])
def test_an_empty_parameter_array_changes_nothing(scan):
    """A model that fills missing data declares one parameter per missing value, and a dataset
    with none missing makes that an array of size 0. An empty discrete array used to crash the
    sweep --- every updater is traced, and indexing a size-0 axis fails at trace time --- so the
    model had to be edited per dataset. It is now skipped: the draws match, bit for bit, those of
    the same model without the empty declarations, and the empty ones come back with size 0.
    """
    draws = []
    for decls in ("", _EMPTY_DECLS):
        model = mimcs.compile_model(_EMPTY_SRC % decls, data={"n0": 0})
        spec = analyze(model)
        spec.discrete_scan = scan
        s = spec.build(seed=0).initialize()
        s.warmup(60)
        draws.append(s.sample(40))
    plain, padded = draws
    for name in ("m", "k", "g", "a"):
        assert np.array_equal(np.asarray(plain[name]), np.asarray(padded[name])), name
    assert len(np.unique(np.asarray(plain["k"]), axis=0)) > 1          # the labels moved
    for name in ("a0", "k0", "g0", "y0"):
        assert np.asarray(padded[name]).shape == (40, 0), name


def test_the_sweep_is_composed_whatever_the_update_method_is():
    """The *method* is a choice; the sweep is not. Holding the labels frozen is the quiet wrong
    answer the whole guard exists to prevent, so no spec setting may produce it."""
    m, _ = _mixture()
    for kind, params in (("metropolis", {"proposal": "marginal"}),
                         ("metropolis", {"proposal": None}),
                         ("exact", {})):
        spec = analyze(m)
        spec.discrete[0].kind, spec.discrete[0].params = kind, params
        mro = _mro(spec.build(seed=0))
        assert "SystematicScanMetropolisWithinGibbs" in mro
        wants_table = kind == "metropolis" and params.get("proposal") == "marginal"
        assert ("DiscreteMarginalAdaptation" in mro) is wants_table


def test_an_unknown_discrete_method_or_proposal_raises():
    m, _ = _mixture()
    spec = analyze(m)
    spec.discrete[0].kind = "gibbs"                   # a plausible typo for "exact"
    with pytest.raises(ValueError, match="unknown discrete update kind"):
        spec.build(seed=0)
    spec = analyze(m)
    spec.discrete[0].kind, spec.discrete[0].params = "metropolis", {"proposal": "marginals"}
    with pytest.raises(ValueError, match="unknown discrete proposal"):
        spec.build(seed=0)


def test_the_discrete_slots_are_validated_on_a_continuous_model_too():
    """Validated on every model, not only the ones where the field bites --- otherwise a stray
    entry sits silently in a spec until someone adds an integer parameter."""
    from mimcs.factory import DiscreteSpec
    m = Model([EuclideanParameter("x")], {"p": lambda v: -0.5 * v["x"] ** 2})
    spec = analyze(m)
    spec.discrete = [DiscreteSpec(name="z", n_values=3)]
    with pytest.raises(ValueError, match="but the model's discrete parameters are"):
        spec.build(seed=0)


def test_a_permuted_discrete_list_is_refused():
    """Rules address these slots by index, so an order that drifted from the model's own would
    hand a parameter another one's update method --- and sample a perfectly plausible wrong
    posterior. Refused rather than trusted."""
    m = _wide(8, extra_narrow=True)
    spec = analyze(m)
    spec.discrete = list(reversed(spec.discrete))
    with pytest.raises(ValueError, match="in the model's own order"):
        spec.build(seed=0)


# --------------------------------------------------------------------------- #
# 2. the built stack, bit-for-bit                                              #
# --------------------------------------------------------------------------- #

def test_the_built_stack_matches_a_hand_composed_one_bit_for_bit():
    """The sharpest single check on the wiring: any divergence in mixin set, mixin order relative
    to the base, or constructor kwargs moves the draws.

    Two controls, because one of them could pass vacuously. It is run at ``k = 3`` on purpose: at
    ``k = 2`` the Hastings term is identically zero and the adapted and unadapted samplers are
    bit-identical (doc 14), so a binary model would make the first control vacuous.
    """
    m, _ = _mixture(k=3)
    kin = [DenseQuadraticKinetic(id="mu", slices=[(0, 3)])]
    pot = default_potentials(m)
    head = (ClassifierTermination, RobbinsMonroStepSize, ScoreMassAdaptation,
            StepSizeLineSearch, UniformInit)

    def hand(*tail, **extra):
        cls = make_sampler_class(*head, *tail, NUTS)
        return cls(m, np.asarray(m.default_sample(), float), seed=0, kinetics=kin, potentials=pot,
                   integrator=leapfrog(pot, kin), step_size=0.5,
                   target_accept=0.8, mass_min_samples=50, **extra)

    def run(s):
        s.warmup(80)
        s.sample(80)
        return np.asarray(s.get_samples_flat()), np.asarray(s.get_discrete_flat())

    # `k = 3` is below EXACT_MIN_VALUES, so the factory leaves this on the Metropolis sweep with a
    # learned marginal. Asserted rather than assumed: if the rule changed, the hand arm below would
    # quietly become a different algorithm and the comparison would stop meaning anything.
    assert (analyze(m).discrete[0].kind, analyze(m).discrete[0].params) == (
        "metropolis", {"proposal": "marginal"})
    built = run(make_sampler(m, seed=0))
    matched = run(hand(DiscreteMarginalAdaptation, SystematicScanMetropolisWithinGibbs))
    no_marginal = run(hand(SystematicScanMetropolisWithinGibbs))      # control: no learned proposal
    exact = run(hand(DiscreteMarginalAdaptation, SystematicScanMetropolisWithinGibbs,
                     discrete_update={"z": "exact"}))           # control: the other method

    assert np.array_equal(built[0], matched[0])
    assert np.array_equal(built[1], matched[1])
    assert not np.array_equal(built[1], no_marginal[1])         # both controls must differ
    assert not np.array_equal(built[1], exact[1])


def test_the_factory_sampler_recovers_the_marginal_label_probability():
    """End to end, against a **quadrature** oracle rather than another sampler.

    The bit-for-bit test above pins the factory's stack to a hand-composed one, but that only
    transfers correctness if the hand-composed one is itself covered --- and this exact stack
    (with the termination and initialization mixins) is not the one `tests/test_discrete.py`
    exercises. So the composed sampler is checked directly: `P(z = 1)` by integrating the joint
    over `mu` on a grid, against the empirical label mean.
    """
    def lp(v):
        z = v["z"].astype(float)
        return -0.5 * (1.0 - 2.0 * z) ** 2 - 0.5 * v["mu"] ** 2 + 0.4 * z + 0.3 * v["mu"] * z

    m = Model([EuclideanParameter("mu")], {"p": lp},
              discrete_parameters=[IntegerParameter("z", (), lower=0, upper=1)])
    s = make_sampler(m, seed=0)
    s.initialize()
    s.warmup(1000)
    s.sample(12000)

    grid = np.linspace(-8, 8, 4001)
    mass = {z: np.trapezoid(
        np.exp([float(lp({"mu": jnp.asarray(g), "z": jnp.asarray(z)})) for g in grid]), grid)
        for z in (0, 1)}
    exact = mass[1] / (mass[0] + mass[1])

    z = np.asarray(s.get_samples()["z"]).ravel()
    assert len(np.unique(z)) == 2                          # it moved at all
    assert abs(z.mean() - exact) < 0.03
    # ... and the oracle is not trivially satisfied: the label is far from a coin flip
    assert abs(exact - 0.5) > 0.05


# --------------------------------------------------------------------------- #
# 3. the support-width gate                                                    #
# --------------------------------------------------------------------------- #

def test_a_middling_support_gets_the_learned_marginal():
    """Between the exact-Gibbs cap and ``WIDE_SUPPORT`` the Metropolis sweep stands, with a learned
    marginal. Inside the exact-Gibbs range it takes over instead, which is the branch
    ``test_the_exact_gibbs_branches`` covers."""
    m = _wide(EXACT_MAX_VALUES + 4)                # > EXACT_MAX_VALUES, <= WIDE_SUPPORT
    spec = analyze(m)
    assert (spec.discrete[0].kind, spec.discrete[0].params) == ("metropolis",
                                                               {"proposal": "marginal"})
    assert "DiscreteMarginalAdaptation" in _mro(spec.build(seed=0))


@pytest.mark.parametrize("ni, elementwise, kind", [
    (2, False, "metropolis"),          # Peskun: the always-flip proposal dominates Gibbs
    (2, True, "metropolis"),           # ... and being elementwise does not change that
    (3, False, "metropolis"),          # measured: 0.91x label ESS for exact at k=3
    (3, True, "metropolis"),           # ... also independent of the restriction
    (EXACT_MIN_VALUES, False, "exact"),            # the crossover, measured 1.30x at k=4
    (EXACT_MIN_VALUES, True, "exact"),
    (EXACT_MAX_VALUES, False, "exact"),
    (EXACT_MAX_VALUES + 1, False, "metropolis"),
    (EXACT_MAX_VALUES + 1, True, "exact"),         # affordable only because each candidate is O(1)
    (EXACT_MAX_VALUES_ELEMENTWISE, True, "exact"),
    (EXACT_MAX_VALUES_ELEMENTWISE + 1, True, "metropolis"),
])
def test_the_exact_gibbs_branches(ni, elementwise, kind):
    """The whole decision table. Two pairs make it non-vacuous rather than one: the ``elementwise``
    pairs show the same support going two ways on the restriction alone, and the narrow pairs show
    the floor holding *regardless* of the restriction --- below it the Metropolis sweep wins on
    mixing, not on cost, so making a candidate cheaper cannot change the answer."""
    m = _scan_mixture(ni) if elementwise else _wide(ni)
    assert analyze(m).discrete[0].kind == kind


def test_the_exact_gibbs_range_is_a_floor_and_a_cap():
    """Pinned as an ordering rather than as three numbers: the floor exists because narrow supports
    mix *better* under Metropolis, the caps because wide ones cost more --- so a future retune that
    collapsed them would be a different rule, not a tighter one."""
    assert 2 < EXACT_MIN_VALUES <= EXACT_MAX_VALUES <= EXACT_MAX_VALUES_ELEMENTWISE


def test_a_wide_support_keeps_the_uniform_placeholder_and_says_so(caplog):
    """Above ``WIDE_SUPPORT`` each value would collect only ~1/n_i of the draws, so the table is
    mostly memory. The uniform proposal that stands instead is itself poor on a wide support ---
    which is why the omission warns rather than passing silently."""
    m = _wide(WIDE_SUPPORT + 1)
    with caplog.at_level("WARNING", logger="mimcs.factory.rules"):
        spec = analyze(m)
    assert (spec.discrete[0].kind, spec.discrete[0].params) == ("metropolis", {"proposal": None})
    assert "DiscreteMarginalAdaptation" not in _mro(spec.build(seed=0))
    # `getMessage()`, not `record.message % record.args`: the latter is only populated after a
    # handler formats the record, so it reads empty under caplog.
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "'w'" in text and str(WIDE_SUPPORT + 1) in text and "uniform" in text


def test_exactly_at_the_threshold_is_still_narrow(caplog):
    """The comparison is ``> WIDE_SUPPORT``, so 64 values adapt and 65 do not. Pinned because an
    off-by-one here is invisible: both arms produce a working sampler."""
    with caplog.at_level("WARNING", logger="mimcs.factory.rules"):
        assert analyze(_wide(WIDE_SUPPORT)).discrete[0].params == {"proposal": "marginal"}
        assert not caplog.records
        assert analyze(_wide(WIDE_SUPPORT + 1)).discrete[0].params == {"proposal": None}
        assert caplog.records


def test_a_narrow_parameter_keeps_its_marginal_beside_a_wide_one(caplog):
    """This used to assert the opposite, and the change is the point of the per-parameter refactor.

    The adaptation allocated and updated **every** parameter's table in one hook, so it could not
    adapt the narrow parameter and skip the wide one; given the choice, the factory declined for
    both and the *widest* parameter decided for the whole model. It now owns only the parameters
    whose method reads a table, so the two decisions are independent.
    """
    m = _wide(200, extra_narrow=True)                  # 'w' 200 values, 'z' three
    with caplog.at_level("WARNING", logger="mimcs.factory.rules"):
        spec = analyze(m)
    by_name = {d.name: d for d in spec.discrete}
    assert by_name["w"].params == {"proposal": None}             # too wide to learn
    assert by_name["z"].params == {"proposal": "marginal"}       # ... and still unaffected
    assert "DiscreteMarginalAdaptation" in _mro(spec.build(seed=0))
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "'w'" in text and "'z'" not in text                   # the warning names only the wide


def test_the_user_can_override_the_gate():
    """The thresholds are heuristics, and the spec is the override seam --- so asking for the
    learned marginal on a wide support must actually get it."""
    m = _wide(200)
    spec = analyze(m)
    spec.discrete[0].params = {"proposal": "marginal"}
    assert "DiscreteMarginalAdaptation" in _mro(spec.build(seed=0))


# --------------------------------------------------------------------------- #
# 4. the discrete-only (static) base                                           #
# --------------------------------------------------------------------------- #

def test_a_discrete_only_model_gets_the_static_base_and_samples_exactly():
    """No continuous coordinate means nothing for NUTS to integrate, so the base is
    ``StaticContinuous`` and the sweep does all the moving. Checked against the **enumerated**
    posterior rather than another sampler."""
    m, lp = _binary_only()
    spec = analyze(m)
    assert spec.base == "static"
    assert spec.blocks == [] and spec.mass_adapt is None and not spec.adapt_step_size
    # DADVI (the default) has no continuous coordinate to fit here: the labels are drawn uniformly
    cont = Model([EuclideanParameter("x")], {"p": lambda v: -0.5 * v["x"] ** 2})
    assert spec.position_init == "uniform" and analyze(cont).position_init == "dadvi"

    s = spec.build(seed=0)
    assert "StaticContinuous" in _mro(s) and "NUTS" not in _mro(s)
    s.initialize()
    s.warmup(400)
    s.sample(40000)

    draws = np.asarray(s.get_discrete_flat())
    emp = np.bincount(draws @ np.array([4, 2, 1]), minlength=8) / len(draws)
    _, exact = _exact_pmf(lp, 3)
    assert exact.max() / exact.min() > 20                   # the target is far from uniform
    assert np.max(np.abs(emp - exact)) < 0.012, (emp, exact)
    # ... and the oracle is not vacuous: a mis-scaled one must fail the same threshold
    assert np.max(np.abs(emp - np.roll(exact, 1))) > 0.012
    # with evidence draws the warm start still wins
    assert analyze(m, s).position_init is None


def test_the_static_base_refuses_what_it_cannot_do():
    """Refused, not silently ignored: a user who asked for an adapted step size and got a sampler
    with no step size at all has been handed a different algorithm from the one they asked for."""
    m, _ = _binary_only()
    cont = Model([EuclideanParameter("x")], {"p": lambda v: -0.5 * v["x"] ** 2})

    spec = analyze(cont)
    spec.base = "static"
    with pytest.raises(ValueError, match="no discrete parameters"):
        spec.build(seed=0)

    for field, value, message in (("adapt_step_size", True, "no step to adapt|takes no step"),
                                  ("step_size_init", "line_search", "takes no step"),
                                  ("mass_adapt", "score", "no kinetics")):
        spec = analyze(m)
        setattr(spec, field, value)
        with pytest.raises(ValueError, match=message):
            spec.build(seed=0)

    spec = analyze(m)
    spec.base = "pt_static"
    spec.tempering_params = {"n_temperatures": 2}
    with pytest.raises(ValueError, match="pt_static"):
        spec.build(seed=0)


def test_the_static_base_refuses_a_leftover_block():
    """A block *is* a kinetic over a coordinate slice, and the static base has no kinetics."""
    from mimcs.factory import BlockSpec
    m, _ = _binary_only()
    spec = analyze(m)
    spec.blocks = [BlockSpec(names=["ghost"], coord_slices=[(0, 1)], kind="diagonal")]
    with pytest.raises(ValueError, match="no kinetics"):
        spec.build(seed=0)


# --------------------------------------------------------------------------- #
# 5. the tempered path                                                         #
# --------------------------------------------------------------------------- #

def test_the_tempered_path_composes_the_sweep_exactly_once():
    """``parallel_tempering`` injects the sweep itself, at a position ``build`` cannot express
    (inside the replica exchange, left of the selection mixins). So ``build`` must add only the
    *adaptation* --- adding the sweep too would both misplace it and duplicate it. (k = 3: a binary
    label learns no marginal, so there would be no adaptation to place.)"""
    m, _ = _mixture(k=3, per=4)
    spec = analyze(m)
    spec.base = "pt_nuts"
    spec.tempering_params = {"n_temperatures": 3}
    s = spec.build(seed=0)

    mro = _mro(s)
    assert mro.count("SystematicScanMetropolisWithinGibbs") == 1
    assert mro.index("ReplicaExchangeMixin") < mro.index("SystematicScanMetropolisWithinGibbs")
    assert mro.index("DiscreteMarginalAdaptation") < mro.index("ReplicaExchangeMixin")
    # one proposal table per rung: a hot rung learns its own, flatter marginal
    assert s.state.discrete_proposal_params["z"].shape[0] == 3


def test_the_tempered_path_matches_parallel_tempering_directly():
    """The factory is a way of *deciding* the blanks, not a second implementation of them."""
    from mimcs.pt import parallel_tempering
    m, _ = _mixture(k=3, per=4)
    kin = [DenseQuadraticKinetic(id="mu", slices=[(0, 3)])]

    spec = analyze(m)
    spec.base = "pt_nuts"
    spec.tempering_params = {"n_temperatures": 3}
    spec.terminate = None
    spec.mass_adapt = None
    built = spec.build(seed=0)

    direct = parallel_tempering(
        m, np.asarray(m.default_sample(), float), n_temperatures=3, seed=0, kinetics=kin,
        step_size=0.5, extra_mixins=(RobbinsMonroStepSize, StepSizeLineSearch, UniformInit,
                                     DiscreteMarginalAdaptation),
        target_accept=0.8, mass_min_samples=50)

    for s in (built, direct):
        s.warmup(40)
        s.sample(40)
    assert np.array_equal(np.asarray(built.get_samples_flat()),
                          np.asarray(direct.get_samples_flat()))
    assert np.array_equal(np.asarray(built.get_discrete_flat()),
                          np.asarray(direct.get_discrete_flat()))


# --------------------------------------------------------------------------- #
# 6. evidence                                                                  #
# --------------------------------------------------------------------------- #

def test_evidence_carries_the_labels():
    m, _ = _mixture(k=2, per=8)
    s = make_sampler(m, seed=0)
    s.warmup(40)
    s.sample(60)
    ev = normalize(m, s)
    assert ev.discrete is not None
    assert ev.discrete.shape == (60, m.discrete_dim)
    assert ev.discrete.dtype == np.int32              # labels, not floats round-tripped


def test_a_recomputed_score_uses_each_row_s_own_labels():
    """A discrete model's coordinate-space density is *conditional* on the labels, so there is no
    score to take without them. Omitting them used to raise inside ``Model._require_discrete``,
    which the caller swallowed --- leaving ``gradients=None`` and silently disabling the mass-mode
    and metric-regression rules.

    The control is the omission itself: the same call without labels must still raise, so this is
    not passing because the density stopped needing them.
    """
    m, _ = _mixture(k=2, per=8)
    s = make_sampler(m, seed=0)
    s._save_gradients = False                          # force the recompute path
    s.warmup(40)
    s.sample(60)
    assert s.get_gradients() is None

    ev = normalize(m, s)
    assert ev.gradients is not None and ev.gradients.shape == (60, m.coord_dim)

    from mimcs.factory.evidence import _recomputed_scores
    with pytest.raises(ValueError, match="discrete parameter"):
        _recomputed_scores(m, s, ev.coordinates)       # the control: no labels, no score


def test_the_warm_start_carries_the_labels():
    """Warm-starting the position to a fitted configuration while resetting the labels would pair
    a position with the wrong assignment --- for a mixture, coordinates fitted under one clustering
    and every label saying 'cluster 0'."""
    m, _ = _mixture(k=2, per=8)
    pilot = make_sampler(m, seed=0)
    pilot.warmup(40)
    pilot.sample(60)

    warm = analyze(m, pilot).build(seed=1)
    assert np.array_equal(np.asarray(warm.state.discrete),
                          np.asarray(pilot.get_discrete_flat()[-1]))
    assert np.allclose(np.asarray(warm.state.sample), np.asarray(pilot.get_samples_flat()[-1]))

    cold = analyze(m).build(seed=1)                    # the control: no evidence, no warm start
    assert np.array_equal(np.asarray(cold.state.discrete), np.asarray(m.default_discrete()))


def test_a_tempered_build_warm_starts_both_halves_in_every_rung():
    """The tempered path takes the same dict start as the untempered one: ``parallel_tempering``
    tiles *both* halves across the ladder. It used to take one rung's position as a flat array (a
    dict could not survive ``np.asarray(init, float)``, which once raised a bare ``TypeError``), so
    a tempered warm start silently dropped its labels to the default. Pinned because the
    combination (tempering + discrete + evidence) is exercised nowhere else.
    """
    m, _ = _mixture(k=2, per=4)
    pilot = make_sampler(m, seed=0)
    pilot.warmup(20)
    pilot.sample(20)

    spec = analyze(m, pilot)
    spec.base = "pt_nuts"
    spec.tempering_params = {"n_temperatures": 2}
    s = spec.build(seed=1)                                  # must not raise

    last_z = np.asarray(pilot.get_discrete_flat()[-1])
    assert not np.array_equal(last_z, np.asarray(m.default_discrete()))   # not vacuous
    assert np.array_equal(np.asarray(s.state.discrete), np.tile(last_z, 2))
    assert np.allclose(np.asarray(s.state.sample),
                       np.tile(np.asarray(pilot.get_samples_flat()[-1]), 2))


def test_the_dimension_guard_notices_a_different_discrete_width():
    """Two models can agree on every continuous dimension and still be different targets."""
    m8, _ = _mixture(k=2, per=4)
    m12, _ = _mixture(k=2, per=6)
    assert m8.coord_dim == m12.coord_dim and m8.discrete_dim != m12.discrete_dim
    s = make_sampler(m8, seed=0)
    s.warmup(10)
    s.sample(10)
    with pytest.raises(ValueError, match="different"):
        normalize(m12, s)


def test_a_bundle_may_carry_the_labels():
    m, _ = _mixture(k=2, per=4)
    z = np.zeros((5, m.discrete_dim), dtype=np.int32)
    x = np.zeros((5, m.ambient_dim))
    assert normalize(m, {"samples": x, "discrete": z}).discrete.shape == z.shape
    assert normalize(m, (x, None, None, z)).discrete.shape == z.shape
    assert normalize(m, (x, None, None)).discrete is None      # a 3-tuple still means what it did


# --------------------------------------------------------------------------- #
# 7. a discrete name is not a block                                            #
# --------------------------------------------------------------------------- #

def test_blocks_naming_a_discrete_parameter_says_which_mistake_it_is():
    """The name *is* a parameter of the model, so the generic "not a parameter" message would read
    as a typo when it is a category error."""
    m, _ = _mixture(k=2, per=4)
    with pytest.raises(ValueError, match="discrete parameter 'z'"):
        analyze(m, blocks=["z"])


# --------------------------------------------------------------------------- #
# 8. a continuous model is untouched                                           #
# --------------------------------------------------------------------------- #

def test_a_continuous_model_is_unchanged():
    """Both new rules are inert, the new spec field carries its default, and no discrete mixin is
    composed --- so nothing about an existing factory call moves."""
    m = Model([EuclideanParameter("x", (3,))], {"p": lambda v: -0.5 * jnp.sum(v["x"] ** 2)})
    spec = analyze(m)
    assert spec.base == "nuts"
    assert spec.discrete == []                         # inert: the model has no labels
    assert spec.evidence.discrete is None
    mro = _mro(spec.build(seed=0))
    assert "SystematicScanMetropolisWithinGibbs" not in mro
    assert "DiscreteMarginalAdaptation" not in mro
    assert "discrete" not in str(spec)                 # nor does the summary mention it
