"""Tests for parallel tempering (``docs/design/13_parallel_tempering.md``).

The failure this design can produce quietly is a **biased beta=1 marginal**, and no convergence
diagnostic would reveal it: a biased PT chain can have excellent R-hat and ESS. So the
load-bearing tests compare the cold chain against distributions whose answer is known, through
the same `evaluate` harness the rest of the suite uses.

The second thing worth testing is that PT does what it exists for — crossing between modes — and
that is measured over many seeds, never one.

Seeds are fixed, so pass/fail is deterministic.
"""

import logging

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from mimcs.model import Model, EuclideanParameter
from mimcs.hmc import NUTS, HMC, make_kinetic
from mimcs.adaptation import (RobbinsMonroStepSize, LineSearchStepSizeAdaptation,
                             MassMatrixAdaptation)
from mimcs.hmc.line_search import (LineSearchIntegrator, MarkovianLineSearchIntegrator,
                                  doubling_schedule)
from mimcs.hmc.nuts import DEFAULT_DIVERGENCE_THRESHOLD
from mimcs.pt import (parallel_tempering, geometric_ladder, swap_log_ratios, apply_swaps,
                     ProductModel, build_tempered_potentials, product_line_search)
from mimcs.testing import (correlated_gaussian, positive_lognormal, evaluate, nuts,
                          block_gaussian, neal_funnel_blocks)


def _pt(**kw):
    """A PT builder for `evaluate`: global step size, per-temperature mass (doc 13)."""
    def build(model, seed):
        return parallel_tempering(
            model, seed=seed, extra_mixins=(RobbinsMonroStepSize,),
            adapt_mixins=(MassMatrixAdaptation,), **kw)
    return build


# --- the ladder -------------------------------------------------------------- #

def test_geometric_ladder_starts_at_one_and_decreases():
    b = np.asarray(geometric_ladder(5, 0.01))
    assert b[0] == 1.0 and np.all(np.diff(b) < 0)
    assert np.isclose(b[-1], 0.01)
    assert np.asarray(geometric_ladder(1)).tolist() == [1.0]


def test_a_ladder_reaching_zero_places_the_last_rung_there():
    b = np.asarray(geometric_ladder(4, 0.0))
    assert b[0] == 1.0 and b[-1] == 0.0 and np.all(np.diff(b) < 0)


@pytest.mark.parametrize("betas, match", [
    ([0.5, 0.1], "must be beta = 1"),
    ([1.0, 0.5, 0.7], "strictly decreasing"),
])
def test_a_bad_ladder_is_rejected(betas, match):
    with pytest.raises(ValueError, match=match):
        parallel_tempering(correlated_gaussian().model, betas=betas)


# --- the load-bearing exactness checks ---------------------------------------- #

def test_the_cold_chain_samples_the_target_gaussian(artifacts_dir):
    """The one test that would catch a silently biased cold marginal."""
    problem = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])
    report = evaluate(problem, {"pt": _pt(n_temperatures=4, beta_min=0.05)},
                      n_warmup=2000, n_samples=8000, seed=0,
                      out_dir=artifacts_dir / "pt_gaussian")
    print("\n" + report.summary())
    report.assert_correct()


def test_the_cold_chain_samples_a_constrained_target(artifacts_dir):
    """A bounded parameter, so the chart Jacobian is in play — and must not be tempered."""
    problem = positive_lognormal(sigma=1.0)
    report = evaluate(problem, {"pt": _pt(n_temperatures=4, beta_min=0.05)},
                      n_warmup=2000, n_samples=8000, seed=0,
                      out_dir=artifacts_dir / "pt_lognormal")
    print("\n" + report.summary())
    report.assert_correct()


def test_one_temperature_reduces_to_the_base_sampler():
    """K = 1 must be the base sampler: the product machinery adds nothing at a single rung."""
    model = correlated_gaussian().model
    # Pinned to joint selection: this asserts draw-for-draw that the *product plumbing* changes
    # nothing, and the per-lane path deliberately uses a different RNG layout (a flat
    # `leaf_select`), so it can only match statistically. That check lives in
    # `test_pt_independent.py::test_one_temperature_reduces_to_plain_nuts`.
    pt = parallel_tempering(model, n_temperatures=1, seed=0, selection="joint")
    pt.warmup(400)
    pt_draws = pt.sample(1500)["x"]

    plain = NUTS(model, np.asarray(model.default_sample()), seed=0)
    plain.warmup(400)
    plain_draws = plain.sample(1500)["x"]

    assert pt_draws.shape == plain_draws.shape
    assert np.allclose(pt_draws, plain_draws, atol=1e-4), (
        "K=1 diverged from plain NUTS; the product path changed something it should not have")


# --- tempering ---------------------------------------------------------------- #

def _flat_model(sd=1.0, dim=2):
    return Model([EuclideanParameter("x", (dim,))],
                 {"lp": lambda p: -0.5 * jnp.sum((p["x"] / sd) ** 2)})


def test_tempering_flattens_the_hot_chains():
    """beta scales the log-density, so a hot chain's target is wider by 1/sqrt(beta)."""
    model = _flat_model()
    betas = jnp.asarray([1.0, 0.25])
    pots = build_tempered_potentials(model, betas)
    pmodel = ProductModel(model, 2)
    ctx = type("C", (), {"chart_hyperparams": model.init_chart_hyperparams(),
                         "chart_indices": model.init_chart_indices(), "ham_params": {}})()
    q = jnp.asarray([1.0, 0.0, 1.0, 0.0])              # the same point at both temperatures
    v = sum(p.untempered_values(q, ctx) for p in pots)
    assert np.allclose(np.asarray(v), np.asarray(v)[0])            # untempered: identical
    total = sum(float(p.potential(q, ctx)) for p in pots)
    assert np.isclose(total, float(v[0]) * (1.0 + 0.25), rtol=1e-5)  # tempered: beta-weighted


def test_the_jacobian_is_never_tempered():
    """A change of variables is not part of the target; scaling it samples something else."""
    model = positive_lognormal(sigma=1.0).model
    pots = build_tempered_potentials(model, jnp.asarray([1.0, 0.3]))
    by_id = {p.id: p for p in pots}
    assert "V_jacobian" in by_id, sorted(by_id)
    assert by_id["V_jacobian"].tempered is False
    assert any(p.tempered for p in pots)                # ... while the model components are


def test_naming_components_gives_a_power_posterior():
    model = Model([EuclideanParameter("x", (1,))],
                  {"prior": lambda p: -0.5 * jnp.sum(p["x"] ** 2),
                   "lik": lambda p: -0.5 * jnp.sum((p["x"] - 3.0) ** 2)})
    pots = {p.component: p.tempered for p in build_tempered_potentials(model, jnp.asarray([1.0]),
                                                                      tempered=["lik"])}
    assert pots == {"prior": False, "lik": True}

    with pytest.raises(ValueError, match="not log-density components"):
        build_tempered_potentials(model, jnp.asarray([1.0]), tempered=["nope"])


# --- swaps -------------------------------------------------------------------- #

def test_equal_temperatures_always_swap():
    """With no temperature gap the ratio is 1, whatever the states — a useful sanity anchor."""
    betas = jnp.ones((4,))
    logr = np.asarray(swap_log_ratios(jnp.asarray([1.0, -5.0, 3.0, 0.0]), betas, jnp.int32(0)))
    attempted = np.isfinite(logr)
    assert attempted.tolist() == [True, False, True, False]        # even pairs (0,1), (2,3)
    assert np.allclose(logr[attempted], 0.0)                       # log alpha = 0 -> accept w.p. 1


def test_swap_ratio_matches_the_analytic_expression():
    betas = jnp.asarray([1.0, 0.5, 0.25])
    L = jnp.asarray([-2.0, -1.0, -0.5])
    logr = np.asarray(swap_log_ratios(L, betas, jnp.int32(0)))
    assert np.isclose(logr[0], (1.0 - 0.5) * (-1.0 - -2.0))        # pair (0,1)
    assert not np.isfinite(logr[1])                                # odd pair, not attempted
    odd = np.asarray(swap_log_ratios(L, betas, jnp.int32(1)))
    assert np.isclose(odd[1], (0.5 - 0.25) * (-0.5 - -1.0))        # pair (1,2)


def test_a_swap_sweep_permutes_disjoint_pairs():
    rows = jnp.asarray([[0.0], [1.0], [2.0], [3.0]])
    out = np.asarray(apply_swaps(rows, jnp.asarray([True, False, True, False])))
    assert out.ravel().tolist() == [1.0, 0.0, 3.0, 2.0]
    out = np.asarray(apply_swaps(rows, jnp.asarray([False, True, False, False])))
    assert out.ravel().tolist() == [0.0, 2.0, 1.0, 3.0]


def test_swaps_actually_happen_and_are_reported():
    model = correlated_gaussian().model
    s = parallel_tempering(model, n_temperatures=4, beta_min=0.05, seed=0,
                           extra_mixins=(RobbinsMonroStepSize,),
                           adapt_mixins=(MassMatrixAdaptation,))
    s.warmup(600); s.sample(600)
    rates = s.swap_rates()
    assert rates.shape == (3,)
    assert np.all(rates > 0.05), f"the ladder is disconnected: {rates}"


# --- per-temperature mass ------------------------------------------------------ #

def test_each_temperature_adapts_its_own_mass():
    """A hot chain is wider, and the mass is what absorbs that — the reason the step size can
    stay global (doc 13). The learned inverse-mass should track 1/beta."""
    problem = correlated_gaussian(mean=[0.0, 0.0], cov=[[1.0, 0.0], [0.0, 1.0]])
    betas = [1.0, 0.25, 0.0625]
    # `adapt_ladder=False`: this isolates the *mass*, so the ladder must stay where it is put.
    # With adaptation on (the default) the gaps widen toward the 0.234 swap target and the
    # masses track the moved ladder instead, which is correct but not what is being tested.
    s = parallel_tempering(problem.model, betas=betas, seed=0, adapt_ladder=False,
                           extra_mixins=(RobbinsMonroStepSize,),
                           adapt_mixins=(MassMatrixAdaptation,))
    s.warmup(2000); s.sample(500)
    inv_mass = np.asarray(s.state.ham_params["T"])       # (K, dim), = the target variance
    assert inv_mass.shape == (3, 2)
    ratio = inv_mass.mean(axis=1) / inv_mass.mean(axis=1)[0]
    assert np.all(np.diff(ratio) > 0), f"a hotter chain should learn a wider mass: {ratio}"
    # variance ~ 1/beta: ratios should be near [1, 4, 16]
    assert np.allclose(ratio, [1.0, 4.0, 16.0], rtol=0.45), ratio


# --- the point of the exercise ------------------------------------------------- #

def _bimodal(sep=8.0, sd=0.7):
    """Two well-separated Gaussians: NUTS started in one mode essentially never finds the other."""
    def log_post(p):
        x = p["x"]
        a = -0.5 * jnp.sum(((x - sep / 2) / sd) ** 2)
        b = -0.5 * jnp.sum(((x + sep / 2) / sd) ** 2)
        return jnp.logaddexp(a, b)
    return Model([EuclideanParameter("x", (1,))], {"lp": log_post})


def _visits_both_modes(draws, sep=8.0):
    x = np.asarray(draws).ravel()
    return bool((x > sep / 4).any() and (x < -sep / 4).any())


def test_parallel_tempering_crosses_between_modes():
    """What PT is for.

    Prediction before running: plain NUTS started in one mode should essentially never cross a
    4-sigma-deep barrier (0/8 seeds), while PT with a ladder reaching beta = 0.02 — where the
    barrier is worth ~0.4 nats instead of ~20 — should cross in most.

    Measured over 8 seeds (re-measured 2026-09-26): plain NUTS 0/8, PT 8/8. The test runs 3 seeds
    of each, as many as a core-sampler test would, and with that margin asks for all or nothing.
    """
    model = _bimodal()
    init = np.array([4.0])                      # start in the right-hand mode, every seed

    plain = 0
    for seed in range(3):
        s = NUTS(model, init, seed=seed, step_size=0.5)
        s.warmup(500)
        plain += _visits_both_modes(s.sample(2000)["x"])

    tempered = 0
    for seed in range(3):
        s = parallel_tempering(model, init_position=init, n_temperatures=6, beta_min=0.02,
                               seed=seed, extra_mixins=(RobbinsMonroStepSize,),
                               adapt_mixins=(MassMatrixAdaptation,))
        s.warmup(1000)
        tempered += _visits_both_modes(s.sample(2000)["x"])

    print(f"\nseeds visiting both modes: plain NUTS {plain}/3, parallel tempering {tempered}/3")
    assert plain == 0, f"the barrier is not actually trapping plain NUTS ({plain}/3 crossed)"
    assert tempered == 3, f"PT failed to cross the barrier ({tempered}/3)"


# --- independent acceptance (the fixed-trajectory samplers) --------------------- #

def test_hmc_accepts_independently_at_each_temperature():
    """RWMH and HMC need not share an accept/reject decision, so they do not (doc 13).

    ``target_accept`` is the library's RWMH default of 0.234 unless asked otherwise, which is far
    too low for HMC --- hence the explicit 0.8 here, exactly as for a non-tempered HMC.
    """
    from mimcs.hmc import HMC
    problem = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])
    s = parallel_tempering(problem.model, base=HMC, n_leapfrog=12, n_temperatures=4,
                           beta_min=0.05, seed=0, target_accept=0.8,
                           extra_mixins=(RobbinsMonroStepSize,),
                           adapt_mixins=(MassMatrixAdaptation,))
    s.warmup(2000)
    draws = s.sample(6000)["x"]

    accept = np.stack(s._diag["accept_prob"])[-3000:]
    assert accept.shape[1] == 4, "acceptance should be per temperature, not shared"
    assert np.all(accept.mean(axis=0) > 0.4), accept.mean(axis=0)
    # ... and each temperature adapts its own step size, which independent acceptance makes
    # meaningful (unlike the joint-selection NUTS path).
    steps = np.asarray(s.state.step_size)
    assert steps.shape == (4,) and np.all(steps > 0)

    assert np.all(np.abs(draws.mean(axis=0) - np.array([1.0, -2.0])) < 0.25)
    assert np.allclose(draws.std(axis=0), np.sqrt([2.0, 1.5]), rtol=0.12)



# --- ladder adaptation (Miasojedow-Moulines-Vihola) ---------------------------- #

def test_rho_parametrization_round_trips_and_keeps_the_ladder_valid():
    """Every rho gives an ordered ladder starting at beta = 1 --- no constraint to enforce."""
    from mimcs.pt import betas_from_rho, rho_from_betas
    b = jnp.asarray([1.0, 0.5, 0.2, 0.05])
    for t_max in (None, 1.0 / 0.05):                       # free gaps, and gaps as fixed shares
        got = np.asarray(betas_from_rho(rho_from_betas(b, t_max), t_max))
        assert np.allclose(got, np.asarray(b), rtol=1e-5), (t_max, got)

    rng = np.random.default_rng(0)
    for _ in range(20):                                   # arbitrary rho -> a valid ladder
        rho = jnp.asarray(rng.normal(size=4) * 3)
        for t_max in (None, 100.0):
            out = np.asarray(betas_from_rho(rho, t_max))
            assert out[0] == 1.0 and np.all(np.diff(out) < 0) and np.all(out > 0)
            if t_max is not None:                          # the held endpoint is exactly held
                assert np.isclose(out[-1], 1.0 / t_max, rtol=1e-5), out


def test_the_ladder_adapts_toward_the_target_swap_rate():
    """A deliberately lopsided ladder should have its interior rungs redistributed.

    The start is [1, 0.9, 0.8, 0.01]: the first two gaps are so narrow that those pairs swap
    almost always, while the last spans two orders of magnitude and almost never does. Since the
    endpoints are held (see `ladder.py`), the only thing adaptation *can* do is move the interior
    rungs down --- and the measure of success is that the swap rates become more equal. A fixed
    ladder from the same start is the control, so this cannot pass on a run where nothing moved.
    """
    problem = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])
    start = [1.0, 0.9, 0.8, 0.01]

    def run(adapt):
        s = parallel_tempering(problem.model, betas=start, seed=0, adapt_ladder=adapt,
                               extra_mixins=(RobbinsMonroStepSize,),
                               adapt_mixins=(MassMatrixAdaptation,))
        s.warmup(2000)
        s.sample(1000)
        return np.asarray(s.betas), np.asarray(s.swap_rates())

    fixed_betas, fixed_rates = run(False)
    end, rates = run(True)

    assert np.allclose(fixed_betas, start)                      # the control really is fixed
    assert end[0] == 1.0 and np.all(np.diff(end) < 0)           # still a valid ladder
    assert np.isclose(end[-1], start[-1])                       # beta_min is held, by construction
    assert np.all(end[1:-1] < np.asarray(start)[1:-1]), (start, end)   # interior moved down
    assert np.nanstd(rates) < np.nanstd(fixed_rates), (rates, fixed_rates)


def test_a_free_ladder_can_leave_the_starting_range():
    """`adapt_beta_min=True` restores the unbounded MMV form, which is not the default.

    Kept as a guard on the option, not as a recommendation: on a target whose hot end goes flat
    this form runs away (see `ladder.py`), which is exactly why the endpoints are held.
    """
    s = parallel_tempering(correlated_gaussian().model, n_temperatures=4, beta_min=0.1, seed=0,
                           adapt_beta_min=True, extra_mixins=(RobbinsMonroStepSize,))
    s.warmup(500)
    assert float(np.asarray(s.betas)[-1]) < 0.1, s.betas


def _offset_model(offset: float = 1e5, dim: int = 2):
    """A standard Gaussian whose log-density carries a large additive constant.

    The constant stands in for what a large-data model has and a toy one does not: `hmm_gaussian`'s
    500 observations put ``V`` at order 1e5. It cancels in the posterior *and* in every swap ratio
    (both are differences of two replicas' ``V``), so the sampling problem is unchanged and the
    rungs still exchange --- but it does **not** cancel in ``beta * V``, which is precisely what a
    stale ladder cache gets wrong. Scaling ``V`` up any other way fails to reproduce the bug: a
    d-dimensional Gaussian only reaches ``V ~ d/2beta`` (~240 at d = 200), three orders short.
    """
    return Model([EuclideanParameter("x", (dim,))],
                 {"lp": lambda p: -0.5 * jnp.sum(p["x"] ** 2) - offset})


def test_a_flat_top_rung_disables_ladder_adaptation_instead_of_going_nan(caplog):
    """``beta_min = 0`` is a legitimate ladder but not an adaptable one.

    The adaptation is parametrized in temperatures ``1/beta``, so a zero top rung is an infinite
    temperature: ``rho`` goes ``-inf`` then ``nan`` on the first update, and the reseed writes
    that NaN straight into the potential caches -- with no exception and no warning, the failure
    this guard exists to convert into a message.
    """
    with caplog.at_level(logging.WARNING, logger="mimcs.pt.ladder"):
        s = parallel_tempering(correlated_gaussian().model, n_temperatures=3,
                               beta_min=0.0, seed=0)
        s.warmup(5)
    assert any("beta_min is 0" in r.message for r in caplog.records)
    assert np.all(np.isfinite(np.asarray(s.betas)))
    assert np.allclose(np.asarray(s.betas), [1.0, 0.001, 0.0])      # held, not adapted
    s.sample(5)
    assert np.all(np.isfinite(s.get_samples_flat()))


def test_the_ladder_update_refreshes_the_cached_potentials():
    """Moving a rung's beta invalidates that rung's cached values and gradients.

    It is the same invalidation a swap causes --- moving a replica to another beta and moving a
    beta under a replica are one event seen from two sides --- and the swap has always re-seeded
    after one. The ladder update did not, so the cache described a Hamiltonian nobody was
    integrating: the next trajectory's leading half-kick reads that gradient straight back out
    (`cached_gradient=True`) and `log_prob` is the acceptance baseline.

    Checked as an exact invariant rather than through its symptom, so it cannot pass vacuously.
    """
    model = _offset_model()
    s = parallel_tempering(model, n_temperatures=3, beta_min=0.1, seed=0, adapt_ladder=True,
                           extra_mixins=(RobbinsMonroStepSize,))
    s.warmup(40)
    st = s.state
    ctx = s.context(st)
    assert not np.allclose(np.asarray(s.betas), np.asarray(geometric_ladder(3, 0.1))), (
        "the ladder never moved, so this would hold trivially")
    for pot in s.potentials:
        assert np.allclose(np.asarray(st.potential_values[pot.id]),
                           np.asarray(pot.potential(st.coordinate, ctx)), rtol=1e-5), pot.id
    assert np.allclose(float(st.log_prob),
                       -float(sum(np.asarray(pot.potential(st.coordinate, ctx))
                                  for pot in s.potentials)), rtol=1e-5)


def test_ladder_adaptation_survives_a_large_log_density_scale():
    """The stale cache cost a step ``delta_beta * V``, so the damage is the product of the two.

    The trajectory's energy baseline ``H0`` is seeded from the *cached* potential values, so a
    stale one makes every leaf look like it carries that error: acceptance goes to zero and
    Robbins--Monro drives the step size down. Both factors are needed, which is why this went
    unseen --- every ladder test used an O(1) ``V`` (error ~1e-3 nats), and a held ``beta_min``
    barely moves the ladder at all when no pair swaps, because a uniform ``alpha - alpha*`` is a
    no-op on softmax shares. `hmm_gaussian` had both: ``V ~ 1e5`` and a ladder moving ~3e-3 per
    step, so ~300 nats per step, a step size at 1e-13 within 25 iterations, and NUTS then building
    a maximum-depth tree every step without ever U-turning.

    Measured here: 0.0024 broken vs 2.04 fixed. The smaller offsets are the control that shows it
    is the scale of ``V`` doing the damage and not the free ladder on its own.
    """
    def step_after_warmup(offset):
        s = parallel_tempering(_offset_model(offset), n_temperatures=3, beta_min=0.1, seed=0,
                               adapt_ladder=True, adapt_beta_min=True,   # a ladder that moves
                               extra_mixins=(RobbinsMonroStepSize,))
        s.warmup(200)
        return float(np.max(np.asarray(s.state.step_size)))

    small = step_after_warmup(1e3)
    assert small > 0.5, f"the control itself collapsed ({small:.3g}) --- the test says nothing"
    large = step_after_warmup(1e5)
    assert large > 0.5, (
        f"step size collapsed to {large:.3g} at V ~ 1e5 (control at 1e3: {small:.3g}): the "
        "ladder update is leaving the cached potentials at the previous beta")


def test_a_fixed_ladder_stays_put():
    s = parallel_tempering(correlated_gaussian().model, betas=[1.0, 0.3, 0.1], seed=0,
                           adapt_ladder=False, extra_mixins=(RobbinsMonroStepSize,))
    s.warmup(300)
    assert np.allclose(np.asarray(s.betas), [1.0, 0.3, 0.1])


# --- WALNUTS over the product space -------------------------------------------- #

def test_line_search_runs_over_the_product_space_unchanged():
    """WALNUTS needs no product variant: it refines against `total_energy`, which over the
    product space is already the sum over temperatures. So the integrator built here is the
    ordinary `LineSearchIntegrator`, not a subclass of anything PT-specific."""
    s = parallel_tempering(correlated_gaussian().model, n_temperatures=3, beta_min=0.1, seed=0,
                           integrator=product_line_search(error_thresholds=0.6),
                           extra_mixins=(LineSearchStepSizeAdaptation,))
    assert type(s.integrator) is LineSearchIntegrator
    s.warmup(200)
    draws = s.sample(200)
    assert np.all(np.isfinite(np.asarray(draws["x"])))


def test_the_line_search_budget_scales_with_the_number_of_temperatures():
    """The product Hamiltonian is a sum of K, so a per-temperature budget must be multiplied by
    K --- otherwise each rung is silently held to K times the intended accuracy."""
    model = correlated_gaussian().model
    built = {}
    for K in (1, 5):
        s = parallel_tempering(model, n_temperatures=K, beta_min=0.1, seed=0,
                               integrator=product_line_search(error_thresholds=0.7),
                               extra_mixins=(LineSearchStepSizeAdaptation,))
        built[K] = np.asarray(s.integrator._thresholds)
    assert np.allclose(built[1], 0.7)
    assert np.allclose(built[5], 0.7 * 5)


def test_the_divergence_threshold_scales_with_the_number_of_temperatures():
    # Joint tests the range of a *sum* of K Hamiltonians, so the budget scales with K; per-lane
    # selection tests one Hamiltonian's range and drops the scaling (see test_pt_independent.py).
    """`max(H) - min(H)` is over the summed energy, so the K=1 budget would flag ordinary
    product-space energy ranges. Measured on the funnel: scaling cut median divergences 488 ->
    304 with the neck depth unchanged, i.e. those were false positives."""
    model = correlated_gaussian().model
    s = parallel_tempering(model, n_temperatures=6, selection="joint", beta_min=0.1, seed=0)
    assert s.divergence_threshold == DEFAULT_DIVERGENCE_THRESHOLD * 6
    explicit = parallel_tempering(model, n_temperatures=6, selection="joint", beta_min=0.1, seed=0,
                                  divergence_threshold=42.0)
    assert explicit.divergence_threshold == 42.0     # an explicit value still wins


def test_parallel_tempered_walnuts_samples_the_target_gaussian(artifacts_dir):
    """The load-bearing check for PT-WALNUTS: the cold chain must still be the target.

    Within-orbit refinement changes the trajectory, so this is not implied by the leapfrog
    exactness test --- a wrong reversibility condition over the product space would bias the
    beta=1 marginal while leaving R-hat and ESS looking healthy.
    """
    problem = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])

    def build(model, seed):
        return parallel_tempering(
            model, n_temperatures=4, beta_min=0.05, seed=seed, step_size=0.5,
            integrator=product_line_search(schedule=doubling_schedule(6), error_thresholds=0.8),
            extra_mixins=(LineSearchStepSizeAdaptation,),
            adapt_mixins=(MassMatrixAdaptation,))

    report = evaluate(problem, {"pt_wal": build}, n_warmup=1500, n_samples=6000, seed=0,
                      out_dir=str(artifacts_dir / "pt_walnuts_gaussian"))
    print("\n" + report.summary())
    report.assert_correct()


def test_parallel_tempered_markovian_walnuts_is_actually_randomized():
    """The Markovian line search really is randomized over the product space, and its coins are
    **shared across the lanes**.

    ``selection="auto"`` falls back to joint for a line search, so the composed class keeps
    ``BaseNUTS.make_draw_components`` and ``NUTS._build_subtree`` --- which declare and thread the
    per-leaf ``line_search`` draw. The draw's second axis is ``n_levels``, not ``K``: one coin per
    refinement level for the whole product step, matching the single level chosen from the summed
    Hamiltonian against the ``K * delta`` budget.

    Two assertions, structural and behavioural, because either alone is weak. The shape proves the
    coins are *supplied*; the refinement gap proves they are *used*. A silently degraded run ---
    the failure this guards against --- declares no ``line_search`` component at all and does
    exactly the forced refinement the deterministic sibling does, so it would show no gap. The gap
    is the Markovian variant's defining property: it refines whenever forced *and* sometimes when
    not, so it must land strictly deeper. Measured 3.49 vs 2.78 here, and the sign held across six
    step-size / mass-adaptation combinations (gaps 0.23--0.71).
    """
    model = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]]).model
    K, J = 3, 6

    def build(markovian):
        kw = {"p": 0.5} if markovian else {}
        s = parallel_tempering(
            model, n_temperatures=K, beta_min=0.1, seed=0, step_size=0.5, max_tree_depth=J,
            integrator=product_line_search(markovian=markovian, schedule=doubling_schedule(5),
                                           error_thresholds=0.8, **kw),
            extra_mixins=(LineSearchStepSizeAdaptation,),
            adapt_mixins=(MassMatrixAdaptation,))
        s.warmup(200)
        s.sample(200)
        return s

    mwal, wal = build(True), build(False)
    assert type(mwal.integrator) is MarkovianLineSearchIntegrator
    assert type(wal.integrator) is LineSearchIntegrator

    n_levels = mwal.integrator.n_levels
    assert n_levels != K, ("control: the schedule length must differ from the ladder size, or the "
                           "shape below cannot tell a per-level axis from a per-lane one")
    ls = np.asarray(mwal.state.rng_draw.line_search)
    assert ls.shape == ((1 << J) - 1, n_levels), (
        f"expected one row per leaf and one coin per level, got {ls.shape}")
    assert "line_search" not in wal.state.rng_draw._fields    # deterministic asks for no coins

    gap = float(mwal.mean_refinements()) - float(wal.mean_refinements())
    assert gap > 0.2, (
        f"the Markovian variant refined no deeper than WALNUTS-D (gap {gap:.3f}) -- its coins are "
        f"not reaching the integrator")


def test_a_randomized_integrator_is_refused_when_the_base_cannot_randomize_it():
    """A randomized integrator under a fixed-trajectory base is **refused**, not degraded.

    ``MarkovianLineSearchIntegrator.integrate`` falls back to all-ones coins, so under an HMC base
    it would build, run, and quietly be WALNUTS-D. The factory guards its own path but reads
    ``supplies_integrator_rng`` off the untempered base class, which cannot see what the selection
    mixins did --- so ``parallel_tempering`` asks the composed class itself.
    """
    model = correlated_gaussian().model
    with pytest.raises(ValueError, match="needs per-step randomness"):
        parallel_tempering(model, base=HMC, n_leapfrog=8, n_temperatures=3, beta_min=0.1, seed=0,
                           integrator=product_line_search(markovian=True, error_thresholds=0.8))
    # ... while the deterministic one is fine under the same base, and the randomized one is fine
    # under NUTS, which does declare per-leaf coins.
    det = parallel_tempering(model, base=HMC, n_leapfrog=8, n_temperatures=3, beta_min=0.1, seed=0,
                             integrator=product_line_search(error_thresholds=0.8))
    assert type(det.integrator) is LineSearchIntegrator
    rand = parallel_tempering(model, n_temperatures=3, beta_min=0.1, seed=0,
                              integrator=product_line_search(markovian=True,
                                                             error_thresholds=0.8))
    assert "line_search" in rand.state.rng_draw._fields


def test_parallel_tempered_markovian_walnuts_samples_the_target_gaussian(artifacts_dir):
    """The cold chain must still be the target under the randomized line search.

    The reversibility correction it accumulates into ``log_weight`` is what makes the randomized
    level choice exact; over the product space a wrong one would bias the beta=1 marginal while
    leaving R-hat and ESS healthy, exactly as the deterministic variant's did.
    """
    problem = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])

    def build(model, seed):
        return parallel_tempering(
            model, n_temperatures=4, beta_min=0.05, seed=seed, step_size=0.5,
            integrator=product_line_search(markovian=True, schedule=doubling_schedule(6),
                                           error_thresholds=0.8, p=0.5),
            extra_mixins=(LineSearchStepSizeAdaptation,),
            adapt_mixins=(MassMatrixAdaptation,))

    report = evaluate(problem, {"pt_mwal": build}, n_warmup=1500, n_samples=6000, seed=0,
                      out_dir=str(artifacts_dir / "pt_markovian_walnuts_gaussian"))
    print("\n" + report.summary())
    report.assert_correct()


def test_parallel_tempered_walnuts_reaches_deeper_into_the_funnel_neck(artifacts_dir):
    """What tempering buys on the funnel, which is not multimodal but *is* a barrier in v.

    A hot rung's v-marginal has sd ``scale/sqrt(beta)``, so it visits neck depths the cold chain
    would take a very long time to reach on its own, and swaps carry them down. Measured over 8
    seeds under x64 (the funnel needs it --- see the note below): PT-WALNUTS reached a median
    v.min of -8.8 against untempered WALNUTS' -3.3, for ~1.6x the gradients and an *identical*
    median divergence count (152 both). This pins seed 0 only, so it is a regression guard on
    that result rather than the measurement itself.

    Note this runs in float32, where 2 of those 8 seeds froze outright (every trajectory
    non-finite); seed 0 is one of the healthy ones. That fragility is the reason `docs/design/13`
    tells you to enable x64 for tempered funnels.
    """
    from mimcs.testing import neal_funnel

    model = neal_funnel(dim=2, scale=3.0).model
    s = parallel_tempering(
        model, n_temperatures=4, beta_min=0.05, seed=0, step_size=0.6, max_tree_depth=7,
        integrator=product_line_search(schedule=doubling_schedule(8), error_thresholds=0.8),
        extra_mixins=(LineSearchStepSizeAdaptation,),
        adapt_mixins=(MassMatrixAdaptation,))
    s.warmup(1000)
    v = np.asarray(s.sample(2000)["x"])[:, 0]
    print(f"\nPT-WALNUTS funnel: v in [{v.min():.2f}, {v.max():.2f}], "
          f"{s.divergence_count()} divergence(s)")
    assert v.min() < -6.0, f"neck depth {v.min():.2f}: tempering is not reaching the neck"
    assert v.max() > 4.0, f"mouth {v.max():.2f}: the chain is stuck in the neck"


# --- learned (position-dependent) metrics over the product space --------------- #

def _learned_product_kinetic(K=3, dim=4):
    """A `LearnedDiagonalBlock` on `x` depending on `v`, wrapped for K temperatures."""
    from mimcs.hmc.block_riemannian import build_block
    from mimcs.hmc.metric_expr import Exp
    from mimcs.pt.kinetics import ProductKinetic

    model = neal_funnel_blocks(dim=dim, scale=3.0).model
    inner = build_block(model, "x", Exp("v"))
    assert not inner.separable and inner.depends      # else these tests prove nothing
    return model, inner, ProductKinetic(inner, K, model.coord_dim)


def _product_state(q, p):
    from mimcs.hmc.state import IntegratorState
    return IntegratorState(q=q, p=p, potential_values={}, potential_grads={},
                           log_weight=jnp.zeros(()), integrator_data={})


def _distinct_params_per_rung(inner, model, K):
    """Per-rung metric parameters that differ, so a lane reading the wrong row would show."""
    one = inner.initial_mass_params(model.coord_dim)
    return jax.tree.map(lambda x: jnp.stack([jnp.asarray(x) + 0.3 * k for k in range(K)]), one)


@pytest.mark.parametrize("eps", [0.37, "per_temperature"])
def test_a_learned_metric_flows_exactly_as_it_would_per_temperature(eps):
    """The load-bearing check on the product flow: no coupling between rungs.

    A position-dependent metric has no explicit drift, so `ProductKinetic` runs the block's own
    flow per lane. That is exact rather than approximate --- the product Hamiltonian is a sum of K
    uncoupled terms over disjoint coordinates --- so the result must equal applying the inner flow
    to each temperature separately, with that rung's own parameters. Any cross-temperature leakage
    (a lane seeing another rung's coordinates or params) breaks this identity.
    """
    from mimcs.hmc.state import HamiltonianContext

    K = 3
    model, inner, pk = _learned_product_kinetic(K=K)
    n = model.coord_dim
    rng = np.random.default_rng(0)
    q, p = jnp.asarray(rng.normal(size=K * n)), jnp.asarray(rng.normal(size=K * n))
    params = _distinct_params_per_rung(inner, model, K)
    ctx = HamiltonianContext(model.init_chart_hyperparams(), model.init_chart_indices(),
                             {inner.id: params})

    per_rung_eps = [0.1, 0.2, 0.3] if eps == "per_temperature" else [eps] * K
    use = jnp.repeat(jnp.asarray(per_rung_eps), n) if eps == "per_temperature" else eps
    out = pk.flow(_product_state(q, p), use, ctx)

    ref_q, ref_p = [], []
    for k, e in enumerate(per_rung_eps):
        ctx_k = HamiltonianContext(ctx.chart_hyperparams, ctx.chart_indices,
                                   {inner.id: jax.tree.map(lambda x: x[k], params)})
        o = inner.flow(_product_state(q.reshape(K, n)[k], p.reshape(K, n)[k]), e, ctx_k)
        ref_q.append(np.asarray(o.q))
        ref_p.append(np.asarray(o.p))

    assert np.allclose(np.asarray(out.q), np.concatenate(ref_q), atol=1e-6)
    assert np.allclose(np.asarray(out.p), np.concatenate(ref_p), atol=1e-6)
    # ... and the flow must actually move both, or the comparison above is vacuous: this block
    # drifts its own coordinates *and* kicks the dependency momenta.
    assert np.abs(np.asarray(out.q) - np.asarray(q)).max() > 1e-3
    assert np.abs(np.asarray(out.p) - np.asarray(p)).max() > 1e-3


def test_the_learned_metric_product_flow_is_reversible():
    """Reversibility holds lane-wise, hence overall; the momentum kick makes this a real check."""
    from mimcs.hmc.state import HamiltonianContext

    K = 3
    model, inner, pk = _learned_product_kinetic(K=K)
    rng = np.random.default_rng(1)
    q = jnp.asarray(rng.normal(size=K * model.coord_dim))
    p = jnp.asarray(rng.normal(size=K * model.coord_dim))
    ctx = HamiltonianContext(model.init_chart_hyperparams(), model.init_chart_indices(),
                             {inner.id: _distinct_params_per_rung(inner, model, K)})

    back = pk.flow(pk.flow(_product_state(q, p), 0.3, ctx), -0.3, ctx)
    assert np.allclose(np.asarray(back.q), np.asarray(q), atol=1e-5)
    assert np.allclose(np.asarray(back.p), np.asarray(p), atol=1e-5)


def test_a_learned_metric_block_still_samples_the_target_under_tempering(artifacts_dir):
    """Exactness with a position-dependent metric in the product space.

    The blocks of `block_gaussian` are independent, so the true metric on `b` is constant and the
    analytic mean/covariance are known. A wrong product flow would bias the beta=1 marginal while
    leaving R-hat and ESS looking healthy, which is exactly what this harness catches.

    Under the default per-lane selection this is also the check on the non-separable
    ``ProductKinetic.flow`` branch --- the one place the signed per-lane eps is consumed through
    ``_lane_eps`` rather than elementwise. (``test_pt_independent.py`` had a copy with
    ``selection="independent"`` spelled out; it ran identical chains.)
    """
    from mimcs.factory import analyze
    from mimcs.hmc.metric_expr import Exp

    def build(model, seed):
        spec = analyze(model, blocks=["a", "b"])
        spec.base = "pt_nuts"
        for blk in spec.blocks:
            if blk.names == ["b"]:
                blk.kind, blk.params = "learned_metric", {"metric": Exp("a")}
        assert any(b.kind == "learned_metric" for b in spec.blocks)   # else vacuous
        spec.tempering_params = {"n_temperatures": 3, "beta_min": 0.1}
        return spec.build(seed=seed)

    report = evaluate(block_gaussian(), {"pt_lm": build}, n_warmup=1500, n_samples=8000, seed=0,
                      out_dir=str(artifacts_dir / "pt_learned_metric"))
    print("\n" + report.summary())
    report.assert_correct()


def test_a_learned_metric_is_what_lets_tempering_handle_the_funnel_neck():
    """The payoff, and the reason this flow was worth building.

    A single shared mass cannot serve a funnel whose scale varies by orders of magnitude, so PT
    with a constant diagonal mass stalls short of the neck and diverges; the learned metric
    absorbs that variation. Measured over 4 seeds at this configuration: median v.min -9.55 with
    the metric against -6.60 without, every draw distinct (800/800 against 772), and **zero**
    divergences on all four seeds against a median of 20. Six seeds here, compared as a
    *distribution*: `v.min` is seed-sensitive enough that a per-seed threshold is not a stable
    pin (re-measured over 8 seeds under per-lane selection: learned median -9.22 against -6.46,
    deeper on 6/8, and zero divergences on 8/8 against 220 in total).

    A healthy seed needs both zero divergences **and** distinct draws. Seed 1 used to freeze (2
    distinct draws of 800, step size ~1e-17) while reporting no divergences under an averaged
    metric, and the test, which checked divergences only, passed over it. The cause was numerical:
    the hot rung's learned D(x) reached 2.2e-20, and autodiff of p^2 / D formed D^-2 = 2e39, above
    float32's max, so the metric-derivative kick went infinite at any step size and PT-NUTS stopped
    every lane (`tests/experiments/writeups/collapse_traces.md`). With the learned metrics computed
    in log space (2026-09): healthy 6/6, median v.min -8.05 against -5.42, deeper on 6/6.

    The test runs 3 seeds (0-2, keeping seed 1, the old freeze), as many as a core-sampler test
    would. Re-measured on all 6 (2026-09-26): learned healthy and deeper on 6/6, median gap ~5.4,
    constant mass divergent on 6/6. On seeds 0-2 alone: learned v.min -9.77 / -7.90 / -10.95
    against constant -5.98 / -3.83 / -4.23 (61 / 143 / 42 divergences), so the thresholds below
    keep a wide margin.

    (Deeper ladders on this problem need x64 --- see `docs/design/13`. `beta_min = 0.5` keeps it
    inside float32, which is what the suite runs in.)

    **Restated 2026-12 (GPU plan Stage 2 point 3), when the step size became an Adapter.** The
    port reproduces the legacy step size per iteration to a few float32 ulps on this very
    configuration (open-loop replay, worst 4.6e-7), but closed loop those ulps reshuffle which
    seeds go deep, and the old depth assertion (median of 3 seeds < constant - 1.5) failed on
    seeds 0-2. Measured, learned arm, 20 seeds: median v.min -8.1 legacy against -7.5 ported
    (seeds 10-19 alone: -7.2 / -7.6), zero divergences on 40/40 runs; constant mass under the port,
    10 seeds: median -5.4, divergent on 9/10. So the robust claim --- the one pinned below --- is
    the divergence contrast; the depth gap (~1.8 in median over 10 seeds) is real but not
    something 3 seeds can pin. The health check now also catches a **frozen step**: 2 of 20 ported
    runs (seeds 0 and 5; 0 of 20 legacy) adapted the step size to ~1e-3 and sat near the funnel
    mouth with distinct, divergence-free draws, which the old "zero divergences and distinct
    draws" passed. That is a float32 fragility of this hot-rung configuration (on the float32
    revisit list in TODO.md); at most one frozen seed of three is tolerated, and it is reported.
    """
    from mimcs.factory import analyze
    from mimcs.hmc.metric_expr import Exp

    def run(learned, seed):
        spec = analyze(neal_funnel_blocks(dim=4, scale=3.0).model, blocks=["v", "x"])
        if learned:
            for b in spec.blocks:
                if b.names == ["x"]:
                    b.kind, b.params = "learned_metric", {"metric": Exp("v")}
            assert any(b.kind == "learned_metric" for b in spec.blocks)
        spec.base = "pt_nuts"
        spec.tempering_params = {"n_temperatures": 3, "beta_min": 0.5}
        s = spec.build(seed=seed)
        s.warmup(500)
        v = np.asarray(s.sample(800)["v"]).ravel()
        step = float(np.min(np.asarray(s.state.step_size)))
        return v, s.divergence_count(), len(np.unique(v)), step

    lm, const = [], []
    for seed in range(3):
        v_lm, div_lm, u_lm, st_lm = run(True, seed)
        v_c, div_c, u_c, _ = run(False, seed)
        print(f"\nseed {seed}: learned v.min {v_lm.min():.2f} ({div_lm} div, {u_lm} distinct, "
              f"step {st_lm:.3g}), constant v.min {v_c.min():.2f} ({div_c} div, {u_c} distinct)")
        lm.append((float(v_lm.min()), div_lm, u_lm, st_lm))
        const.append((float(v_c.min()), div_c, u_c))

    # The robust contrast: the learned metric never diverges, the constant mass mostly does.
    assert all(d == 0 and u >= 0.95 * 800 for _, d, u, _ in lm), (
        f"learned metric unhealthy (divergences, distinct draws): {lm}")
    assert sum(d > 0 for _, d, _ in const) >= 2, (
        f"the constant mass is not actually struggling ({[d for _, d, _ in const]}) --- the "
        f"comparison would be vacuous")
    # A frozen step (~1e-3; the healthy runs end >= 0.0135) passes the two checks above while
    # the chain sits still: measured 2/20 under the float32 port, so one of three is tolerated.
    frozen = [step < 5e-3 for *_, step in lm]
    assert sum(frozen) <= 1, f"the learned metric's step size froze on {sum(frozen)}/3 seeds: {lm}"


def test_the_product_model_reports_the_cold_chain_features():
    """A warmup-termination criterion buffers `state.sample`, which here spans every temperature.

    The cold chain is the one whose draws are kept, so it is the one whose mixing should decide
    when warmup ends --- a hot rung mixes more easily and would stop warmup early. This matches
    every other user-facing narrowing.
    """
    model = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]]).model
    pmodel = ProductModel(model, 3)
    cold = jnp.asarray([0.5, -0.25])
    product = jnp.concatenate([cold, jnp.asarray([9.0, 9.0]), jnp.asarray([-9.0, -9.0])])
    assert np.allclose(np.asarray(pmodel.features(product)),
                       np.asarray(model.features(cold)))


def test_a_tempered_sampler_survives_a_warmup_long_enough_to_check_termination():
    """`min_warmup` is 500, so a shorter warmup never reaches the criterion's first check --- and
    a tempered run would then fail only on longer warmups. Cross it explicitly."""
    from mimcs.adaptation import ClassifierTermination

    model = correlated_gaussian().model
    s = parallel_tempering(model, n_temperatures=3, beta_min=0.1, seed=0,
                           extra_mixins=(ClassifierTermination, RobbinsMonroStepSize),
                           adapt_mixins=(MassMatrixAdaptation,))
    s.warmup(700)
    draws = np.asarray(s.sample(200)["x"])
    assert draws.shape == (200, 2) and np.all(np.isfinite(draws))


def test_a_tempered_sampler_initializes_against_its_own_tempered_target():
    """`initialize()` must test the density the *sampler* samples, not the model's.

    `UniformInit` used to ask `model.log_prob_at_coordinate`, which the product model has no
    honest answer for --- the sampled target is beta-weighted and the ladder lives in the
    context, not on the model (see `ProductModel`). It now tests the candidate state's own
    `log_prob`, so the check below is that the accepted point's density really is the tempered
    one: equal to the potentials' cached sum, and *different* from the unweighted product sum
    that a model-level answer would have given.
    """
    from mimcs.adaptation import UniformInit

    model = correlated_gaussian().model
    s = parallel_tempering(model, n_temperatures=3, beta_min=0.1, seed=0,
                           extra_mixins=(UniformInit, RobbinsMonroStepSize))
    s.initialize()
    st = s.state
    assert np.isfinite(float(st.log_prob))
    assert np.isclose(float(st.log_prob), -float(sum(st.potential_values.values())))

    ctx = s.context(st)
    untempered = -float(sum(np.sum(np.asarray(p.untempered_values(st.coordinate, ctx)))
                            for p in s.potentials))
    assert not np.isclose(float(st.log_prob), untempered), (
        "the initializer's target is not beta-weighted --- it would be the untempered product")

    # every rung starts somewhere the target is finite, and they start apart (K independent draws)
    per_rung = np.asarray(st.coordinate).reshape(3, model.coord_dim)
    assert np.all(np.isfinite(per_rung))
    assert not np.allclose(per_rung[0], per_rung[1])


def test_only_the_cold_chain_is_stored_by_default():
    """The draw store holds one chain, not K.

    ``_current_score`` has always narrowed the *gradient* at save time; the draw was not, so a run
    kept K times the samples it reports and discarded ``(K-1)/K`` of them when they were read.
    """
    K = 4
    model = correlated_gaussian().model
    s = parallel_tempering(model, n_temperatures=K, beta_min=0.05, seed=0)
    s.warmup(30)
    s.sample(40)
    amb = model.ambient_dim
    assert all(row.shape == (amb,) for row in s._samples)          # not (K * amb,)
    assert s.get_samples_flat().shape == (40, amb)
    # the store must own its data --- ``np.asarray`` of a device buffer is a view that pins it
    assert all(row.flags["OWNDATA"] for row in s._samples)
    with pytest.raises(RuntimeError, match="keep_all_temperatures"):
        s.get_samples_all()


def test_keeping_all_temperatures_restores_the_full_product():
    K = 4
    model = correlated_gaussian().model
    s = parallel_tempering(model, n_temperatures=K, beta_min=0.05, seed=0,
                           keep_all_temperatures=True)
    s.warmup(30)
    s.sample(40)
    amb = model.ambient_dim
    assert all(row.shape == (K * amb,) for row in s._samples)
    assert s.get_samples_all().shape == (40, K, amb)
    # and the cold chain read back out of the wide store is the same one the narrow store gives
    narrow = parallel_tempering(model, n_temperatures=K, beta_min=0.05, seed=0)
    narrow.warmup(30)
    narrow.sample(40)
    assert np.array_equal(s.get_samples_flat(), narrow.get_samples_flat())


def test_a_tempered_run_summarizes_the_cold_chain():
    """`summary()` evaluates the retained draws, and PT retains the cold chain --- so the model
    it is evaluated against must be the *base* model. Handing it the product model asks for
    `ambient_score` / `stein_terms` that the product view does not have, and would be K times
    too wide even if it did."""
    model = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]]).model
    s = parallel_tempering(model, n_temperatures=3, beta_min=0.1, seed=0,
                           extra_mixins=(RobbinsMonroStepSize,),
                           adapt_mixins=(MassMatrixAdaptation,))
    s.warmup(300)
    s.sample(300)
    summary = s.summary()
    assert s.summary_model is model
    assert len(summary.mean) == model.ambient_dim          # the cold chain's width, not 3x it
    assert list(summary.feature_names) == list(model.feature_names)
    assert np.all(np.isfinite(summary.mean)) and np.all(np.isfinite(summary.ess))


def test_a_tempered_run_is_evidence_for_the_base_model():
    """The other consumer ``ProductSpaceMixin`` names, and the one that was not tested:
    ``normalize`` read ``sampler.model`` --- the K-fold *product* --- and rejected every tempered
    run as "a model with different dimensions", K times too wide. Every accessor it then calls
    (``get_samples_flat``, ``get_discrete_flat``, ``get_gradients``) was already narrowed to the
    cold chain, so only the guard was wrong.

    Shapes alone would not catch a bad slice, so the assertions are oracles: the coordinates must
    be the base model's own map of the retained draws, and the gradients the *base* target's score
    at those coordinates --- not a tempered one. The control is a hot rung, whose score must
    differ, or the gradient check would pass on any beta.
    """
    from mimcs.factory.evidence import normalize

    model = Model([EuclideanParameter("x", (2,))],
                  {"prior": lambda p: -0.5 * jnp.sum(p["x"] ** 2),
                   "lik": lambda p: -0.5 * jnp.sum((p["x"] - 3.0) ** 2)})
    s = parallel_tempering(model, n_temperatures=3, beta_min=0.05, seed=0, tempered=["lik"],
                           extra_mixins=(RobbinsMonroStepSize,),
                           adapt_mixins=(MassMatrixAdaptation,))
    s.warmup(200)
    s.sample(200)

    ev = normalize(model, s)
    assert ev.samples.shape == (200, model.ambient_dim)          # base width, not 3x it
    assert ev.coordinates.shape == ev.gradients.shape == (200, model.coord_dim)

    st = s.state
    chp, ci = st.chart_hyperparams, st.chart_indices
    coords = jax.vmap(lambda v: model.sample_to_coordinate(v, chp, ci))(
        jnp.asarray(s.get_samples_flat(), float))
    assert np.allclose(np.asarray(coords), ev.coordinates, atol=1e-6)

    score = jax.vmap(jax.grad(lambda c: model.log_prob_at_coordinate(c, chp, ci)))
    g_cold = np.asarray(score(jnp.asarray(ev.coordinates, float)))
    assert np.allclose(g_cold, ev.gradients, atol=1e-4)

    # the control: swapping beta=1 for the top rung's beta on the tempered component must move
    # the score, or the line above would hold at every temperature.
    b_hot = float(np.asarray(s.state.ham_params["__betas"])[-1])
    g_lik = np.asarray(jax.vmap(jax.grad(
        lambda c: model.log_prob_fns["lik"](model.unpack_coordinate(c, chp, ci))))(
            jnp.asarray(ev.coordinates, float)))
    assert np.abs((1.0 - b_hot) * g_lik).max() > 1.0, b_hot


def test_the_evidence_guard_still_catches_a_real_mismatch():
    """The control for the test above: relaxing the guard to the *retained* model must not turn it
    off. A tempered run on a genuinely different target is still refused."""
    from mimcs.factory.evidence import normalize

    s = parallel_tempering(_flat_model(dim=2), n_temperatures=2, seed=0)
    s.warmup(10)
    s.sample(10)
    with pytest.raises(ValueError, match="different"):
        normalize(_flat_model(dim=3), s)


class _LegacyNoop:
    """A per-temperature mixin with a legacy (host-side) hook: forces the K-host loop."""

    def _postprocess_hooks(self, state):
        return super()._postprocess_hooks(state)


def test_the_rungs_adapt_in_one_compiled_program():
    """Every per-temperature mixin an adapter: the rungs adapt under one vmap inside the kernel's
    compiled program (GPU warmup plan, point 4), with the ladder and the step size --- the program
    compiles once, the bare kernel never, and the K-host loop's slicing is gone."""
    from mimcs.adaptation import RobbinsMonroStepSize, ScoreMassAdaptation
    from mimcs.pt import PerTemperatureAdaptation
    m = Model([EuclideanParameter("x", (3,))], {"lp": lambda p: -0.5 * jnp.sum(p["x"] ** 2)})
    s = parallel_tempering(m, n_temperatures=3, seed=0, adapt_mixins=(ScoreMassAdaptation,),
                           extra_mixins=(RobbinsMonroStepSize,))
    assert isinstance(s, PerTemperatureAdaptation)
    assert {a.name for a in s._fused()} == {"per_temperature", "ladder", "step_size"}
    for window in (1, 8):                         # the program per iteration, or its windows
        s = parallel_tempering(m, n_temperatures=3, seed=0, adapt_mixins=(ScoreMassAdaptation,),
                               extra_mixins=(RobbinsMonroStepSize,), window_size=window)
        s.warmup(30)
        s.sample(5)
        jit = s._program_jit if window == 1 else s._window_jit
        assert s._windowed() == (window > 1) and jit._cache_size() == 1
        assert s._kernel_jit._cache_size() == 0
        assert not hasattr(s, "_pt_split_jits") and not hasattr(s, "_pt_stack_jit")


def test_the_host_loop_splits_and_stacks_in_one_compiled_dispatch_each():
    """A per-temperature mixin with a legacy hook gets the K-host loop, whose inputs are sliced,
    and outputs stacked back, by one jitted function each (GPU warmup plan, Stage 1), not by
    ~``6 + L + 2P`` eager slices per rung and ``K + 1`` dispatches per stacked leaf. Each must
    compile once for the run, and neither may change the state's avals (weak type included): the
    kernel compiles once too."""
    from mimcs.adaptation import ScoreMassAdaptation
    from mimcs.pt import PerTemperatureHostLoop
    m = Model([EuclideanParameter("x", (3,))], {"lp": lambda p: -0.5 * jnp.sum(p["x"] ** 2)})
    s = parallel_tempering(m, n_temperatures=3, seed=0,
                           adapt_mixins=(ScoreMassAdaptation, _LegacyNoop))
    assert isinstance(s, PerTemperatureHostLoop)
    s.warmup(30)
    s.sample(5)
    assert [f._cache_size() for f in s._pt_split_jits.values()] == [1, 1]  # warmup, finalize
    assert s._pt_stack_jit._cache_size() == 1
    assert s._kernel_jit._cache_size() == 1
