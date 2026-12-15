"""The Adapter protocol and its shim (mimcs.samplers.adapters; docs/design/02).

No in-tree mixin is ported yet, so these run toy adapters: a Robbins--Monro step size written as
an Adapter, a recorder, and a per-rung recorder under parallel tempering. What is pinned is the
machinery --- state beside the sampler state, records, finalize, the one-time signature check, the
order of work against legacy hooks --- not any adaptation's statistics.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mimcs.adaptation import Adapter, StepInfo, adapter_mixin
from mimcs.hmc import NUTS
from mimcs.model import EuclideanParameter, Model
from mimcs.samplers import make_sampler_class
from mimcs.testing import nuts


def _gauss(d=3):
    return Model([EuclideanParameter("x", (d,))], {"lp": lambda p: -0.5 * jnp.sum(p["x"] ** 2)})


# --- toy adapters ------------------------------------------------------------------------------ #

class _RM(Adapter):
    """Robbins--Monro on the acceptance probability, with a running mean of log step that
    finalize freezes in --- every part of the protocol in a dozen lines."""

    name = "toy_rm"

    def __init__(self, target=0.8):
        self.target = target

    def init(self, state):
        return {"n": jnp.zeros((), jnp.int32), "mean_log": jnp.zeros_like(state.step_size)}

    def step(self, a, state, info):
        n = a["n"] + 1
        accept = info.raw.diagnostics["accept_prob"]
        gain = (n + 5.0) ** -0.6
        log_step = jnp.log(state.step_size) + gain * (accept - self.target)
        mean_log = a["mean_log"] + (log_step - a["mean_log"]) / n
        state = state._replace(step_size=jnp.exp(log_step))
        return {"n": n, "mean_log": mean_log}, state, {"accept": accept, "step": state.step_size}

    def finalize(self, a, state):
        return state._replace(step_size=jnp.exp(a["mean_log"]))


@adapter_mixin(lambda owner: _RM())
class ToyStepSize:
    pass


class _Recorder(Adapter):
    """Adapts nothing; records the kernel's input and raw output coordinates."""

    name = "recorder"

    def init(self, state):
        return {}

    def step(self, a, state, info):
        pre = info.pre.coordinate if info.pre is not None else jnp.full_like(state.coordinate,
                                                                              jnp.nan)
        return a, state, {"pre": pre, "raw": info.raw.coordinate}


@adapter_mixin(lambda owner: _Recorder())
class Recorder:
    pass


def _toy_sampler(*mixins, seed=0, **kw):
    cls = make_sampler_class(*mixins, NUTS)
    m = _gauss()
    return cls(m, init_position=m.default_sample(), seed=seed, step_size=0.3, **kw)


# --- state, records, finalize -------------------------------------------------------------------- #

def test_adapter_state_lives_beside_the_state_and_records_cover_warmup_only():
    s = _toy_sampler(ToyStepSize)
    assert [a.name for a in s._adapters()] == ["toy_rm"]
    assert s.adaptation_state("toy_rm") is None            # created at the first warmup iteration
    s.warmup(30)
    a = s.adaptation_state("toy_rm")
    assert int(a["n"]) == 30
    rec = s.adaptation_records("toy_rm")
    assert rec["accept"].shape == (30,) and rec["step"].shape == (30,)
    d = s.diagnostics("warmup")
    assert np.array_equal(rec["accept"], d["accept_prob"])     # read off the raw output
    assert np.array_equal(rec["step"], s.warmup_step_sizes())   # = the post-adaptation step
    s.sample(10)
    assert s.adaptation_records("toy_rm")["step"].shape == (30,)   # nothing in sampling


def test_finalize_runs_at_every_warmup_to_sampling_transition():
    s = _toy_sampler(ToyStepSize)
    s.warmup(40)
    raw_last = float(s.state.step_size)
    s.sample(5)
    frozen = float(np.exp(s.adaptation_state("toy_rm")["mean_log"]))
    assert float(s.state.step_size) == pytest.approx(frozen, rel=1e-6)
    assert frozen != pytest.approx(raw_last, rel=1e-6)          # control: finalize did something
    s.warmup(20)                                                 # adapts again from the frozen step
    assert int(s.adaptation_state("toy_rm")["n"]) == 60
    s.sample(5)
    frozen2 = float(np.exp(s.adaptation_state("toy_rm")["mean_log"]))
    assert float(s.state.step_size) == pytest.approx(frozen2, rel=1e-6) and frozen2 != frozen


def test_step_info_is_the_kernels_input_and_raw_output():
    s = _toy_sampler(Recorder, ToyStepSize)
    s.warmup(15)
    r = s.adaptation_records("recorder")
    assert r["pre"].shape == (15, 3)
    assert np.array_equal(r["pre"][1:], r["raw"][:-1])     # each kernel starts where the last ended
    assert not np.array_equal(r["pre"], r["raw"])


# --- the guards ----------------------------------------------------------------------------------- #

class _Drifts(_RM):
    name = "drifts"

    def init(self, state):
        return {"n": jnp.zeros((), jnp.int32), "mean_log": jnp.zeros(())}

    def step(self, a, state, info):
        a, state, rec = super().step(a, state, info)
        return {"n": a["n"].astype(jnp.float32), "mean_log": a["mean_log"]}, state, rec


@adapter_mixin(lambda owner: _Drifts())
class DriftingAdapter:
    pass


def test_an_adapter_state_that_changes_signature_is_refused():
    s = _toy_sampler(DriftingAdapter)
    with pytest.raises(ValueError, match="adaptation state"):
        s.warmup(3)


def test_adapter_names_must_be_unique():
    @adapter_mixin(lambda owner: _RM())
    class Again:
        pass
    s = _toy_sampler(Again, ToyStepSize)
    with pytest.raises(ValueError, match="toy_rm"):
        s._adapters()


def test_the_decorator_refuses_a_mixin_that_writes_its_own_postprocess_hook():
    with pytest.raises(TypeError, match="_postprocess_hooks"):
        @adapter_mixin(lambda owner: _RM())
        class Both:
            def _postprocess_hooks(self, state):
                return super()._postprocess_hooks(state)


def test_factory_samplers_run_the_ported_mixins_as_adapters():
    """The running record of Stage 2 point 3: which in-tree mixins are ported, and how the
    factory's default sampler runs them. Each port updates this test. With the step size and the
    score mass ported and nothing legacy below them (termination sits above), both are fused into
    the kernel's program."""
    from mimcs.adaptation import RobbinsMonroStepSize, ScoreMassAdaptation
    from mimcs.factory import analyze
    from mimcs.testing import correlated_gaussian
    s = analyze(correlated_gaussian().model).build(seed=0)
    assert [a.name for a in s._adapters()] == ["score_mass", "step_size"]
    assert s._adapter_mode(ScoreMassAdaptation) == "fused"
    assert s._adapter_mode(RobbinsMonroStepSize) == "fused"


def test_a_round_two_learned_metric_sampler_fuses_its_whole_adaptation():
    """bci r2's shape: a learned metric, a diagonal score-mass block, the line-search step size
    and the classifier termination. With metric, score mass and step size ported, all three run
    inside the kernel's program; termination (legacy, outermost) stays on the host above them."""
    from mimcs.adaptation import (ClassifierTermination, LineSearchStepSizeAdaptation,
                                  MetricAdaptation, ScoreMassAdaptation)
    from mimcs.factory import analyze
    from mimcs.hmc.metric_expr import Exp
    from mimcs.testing import neal_funnel_blocks
    spec = analyze(neal_funnel_blocks(dim=4, scale=3.0).model, blocks=[["v"], ["x"]])
    for b in spec.blocks:
        if b.names == ["x"]:
            b.kind, b.params = "learned_metric", {"metric": Exp("v")}
    spec.integrator = "line_search"
    s = spec.build(seed=0)
    assert isinstance(s, ClassifierTermination) and isinstance(s, LineSearchStepSizeAdaptation)
    assert sorted(a.name for a in s._fused()) == ["metric", "score_mass", "step_size"]
    for cls in (MetricAdaptation, ScoreMassAdaptation, LineSearchStepSizeAdaptation):
        assert s._adapter_mode(cls) == "fused"
    s.warmup(30)
    assert s._windowed() and s._window_jit._cache_size() == 1         # windows of the program
    assert s._program_jit is None and s._kernel_jit._cache_size() == 0


# --- parallel tempering: adapters run in-chain on every rung host ------------------------------- #

class _RungRecorder(Adapter):
    name = "rung"

    def init(self, state):
        return {"n": jnp.zeros((), jnp.int32)}

    def step(self, a, state, info):
        return {"n": a["n"] + 1}, state, {"beta": info.raw.beta}


@adapter_mixin(lambda owner: _RungRecorder())
class RungRecorder:
    pass


def test_a_per_rung_adapter_runs_on_every_pt_host():
    from mimcs.adaptation import RobbinsMonroStepSize
    from mimcs.pt import parallel_tempering
    s = parallel_tempering(_gauss(), n_temperatures=3, seed=1, adapt_ladder=False,
                           adapt_mixins=(RungRecorder,), extra_mixins=(RobbinsMonroStepSize,))
    s.warmup(12)
    s.sample(4)
    betas = np.asarray(s.betas)
    for k, host in enumerate(s._adapt_hosts):
        assert int(host.adaptation_state("rung")["n"]) == 12
        assert np.allclose(host.adaptation_records("rung")["beta"], betas[k])


# --- fused adapters: one program with the kernel -------------------------------------------------- #

def _run(s, w=40, n=20):
    s.warmup(w)
    s.sample(n)
    return s


def _same_run(a, b, names=()):
    assert np.array_equal(a.get_samples_flat(), b.get_samples_flat())
    da, db = a.diagnostics("all"), b.diagnostics("all")
    assert sorted(da) == sorted(db)
    for k in da:
        assert np.array_equal(da[k], db[k]), k
    for name in names:
        ra, rb = a.adaptation_records(name), b.adaptation_records(name)
        assert sorted(ra) == sorted(rb)
        for k in ra:
            assert np.array_equal(ra[k], rb[k]), (name, k)
    assert jax.tree.all(jax.tree.map(np.array_equal, jax.device_get(a.state.ham_params),
                                     jax.device_get(b.state.ham_params)))


def test_an_adapter_with_no_legacy_hook_below_it_is_fused_and_matches_in_chain_bitwise():
    fused = _toy_sampler(Recorder, ToyStepSize)
    chain = _toy_sampler(Recorder, ToyStepSize, fuse_adapters=False)
    assert fused._adapter_mode(ToyStepSize) == "fused" and len(fused._fused()) == 2
    assert chain._adapter_mode(ToyStepSize) == "in_chain" and chain._fused() == []
    _same_run(_run(fused), _run(chain), names=("toy_rm", "recorder"))


class _NoOp(Adapter):
    name = "noop"

    def init(self, state):
        return {}

    def step(self, a, state, info):
        return a, state, {}


@adapter_mixin(lambda owner: _NoOp())
class NoOp:
    pass


def _mixture(k=3, per=6):
    """The loop golden's 3-valued mixture (tests/_golden_stage1_capture.py): a live marginal table."""
    from mimcs.model import IntegerParameter
    rng = np.random.default_rng(0)
    y = np.concatenate([rng.normal(3.0 * (j - (k - 1) / 2), 1.0, per) for j in range(k)])

    def lp(v):
        return -0.5 * jnp.sum((y - v["mu"][v["z"]]) ** 2) - 0.5 * jnp.sum(v["mu"] ** 2)

    return Model([EuclideanParameter("mu", (k,))], {"p": lp},
                 discrete_parameters=[IntegerParameter("z", (k * per,), lower=0, upper=k - 1)])


@pytest.mark.parametrize("case", ["nuts", "score_dense", "gibbs_marginal"])
def test_the_kernel_inside_the_fused_program_is_bit_identical(case):
    """A no-op adapter, fused below the legacy mixins, puts the kernel inside the program. The
    kernel's arithmetic must not move (on CPU; the GPU's FMA contraction is Stage 3's question)."""
    from mimcs.adaptation import DiscreteMarginalAdaptation
    from mimcs.samplers import SystematicScanMetropolisWithinGibbs as Gibbs
    from mimcs.testing import correlated_gaussian
    if case == "nuts":
        m, kw, below = _gauss(), {}, ()
    elif case == "score_dense":
        m, kw, below = correlated_gaussian().model, dict(mass_adapt="score", metric="dense"), ()
    else:
        m, kw, below = _mixture(), dict(discrete_sweeps=1), (Gibbs,)
    above = (DiscreteMarginalAdaptation,) if case == "gibbs_marginal" else ()
    plain = nuts(extra_mixins=above + below, **kw)(m, 3)
    with_noop = nuts(extra_mixins=above + (NoOp,) + below, **kw)(m, 3)
    assert with_noop._fused() and with_noop._adapter_mode(NoOp) == "fused"
    _same_run(_run(plain, 60, 30), _run(with_noop, 60, 30))
    if case == "gibbs_marginal":
        assert np.array_equal(plain.get_discrete_flat(), with_noop.get_discrete_flat())


class _Bump:
    """A legacy hook that rewrites what the toy step size reads (as centering rewrites the score
    a ported mass reads): it must run before the adapter whenever it sits below it."""

    def _postprocess_hooks(self, state):
        state = super()._postprocess_hooks(state)
        if self.is_adapting:
            state = state._replace(step_size=state.step_size + 0.01)
        return state


def _rm_replay(steps, accept, bump_first):
    """The toy step size's recursion, replayed in float64 from the recorded acceptances."""
    out, s = [], None
    for t, (prev, a) in enumerate(zip(steps[:-1], accept[1:]), start=2):
        g = (t + 5.0) ** -0.6
        if bump_first:
            s = np.exp(np.log(prev + 0.01) + g * (a - 0.8))
        else:
            s = np.exp(np.log(prev) + g * (a - 0.8)) + 0.01
        out.append(s)
    return np.asarray(out)


def test_a_legacy_hook_below_an_adapter_keeps_it_in_chain_and_in_order(monkeypatch):
    from mimcs.samplers import base
    s = _toy_sampler(ToyStepSize, _Bump)
    assert s._adapter_mode(ToyStepSize) == "in_chain" and s._fused() == []
    s.warmup(30)
    steps = s.warmup_step_sizes()
    acc = s.adaptation_records("toy_rm")["accept"].astype(float)
    assert np.allclose(steps[1:], _rm_replay(steps, acc, bump_first=True), rtol=1e-5)

    # control: forcing it fused runs the adapter before the bump, and the replay must say so
    monkeypatch.setattr(base, "_adapter_modes", lambda cls, fuse: {ToyStepSize: "fused"})
    f = _toy_sampler(ToyStepSize, _Bump)
    assert f._fused()
    f.warmup(30)
    steps = f.warmup_step_sizes()
    acc = f.adaptation_records("toy_rm")["accept"].astype(float)
    assert np.allclose(steps[1:], _rm_replay(steps, acc, bump_first=False), rtol=1e-5)
    assert not np.allclose(steps[1:], _rm_replay(steps, acc, bump_first=True), rtol=1e-5)


class _Peek:
    """A legacy hook above a fused adapter: reads the state before super() (the raw kernel
    output, as SpreadTracker.observe does) and after (the adapted one)."""

    def _postprocess_hooks(self, state):
        if self.is_adapting:
            self.peek_pre.append(state)
        state = super()._postprocess_hooks(state)
        if self.is_adapting:
            self.peek_post.append(state)
        return state


def test_legacy_hooks_above_a_fused_adapter_see_the_raw_output_then_the_adapted_state():
    s = _toy_sampler(_Peek, ToyStepSize)
    s.peek_pre, s.peek_post = [], []
    assert s._adapter_mode(ToyStepSize) == "fused"
    s.warmup(10)
    final = s.warmup_step_sizes()
    pre = np.asarray([float(x.step_size) for x in s.peek_pre])
    post = np.asarray([float(x.step_size) for x in s.peek_post])
    assert np.array_equal(post, final)                 # the program's adapted step, substituted
    assert np.array_equal(pre[1:], final[:-1])         # raw output: the kernel keeps the step
    assert pre[0] == pytest.approx(0.3)


class _Meddle:
    def _postprocess_hooks(self, state):
        if self.is_adapting:
            state = state._replace(step_size=state.step_size * 1.0 + 0.0)
        return super()._postprocess_hooks(state)


def test_a_hook_that_changes_the_state_before_super_cannot_silently_drop_fused_work():
    s = _toy_sampler(_Meddle, ToyStepSize)
    with pytest.raises(RuntimeError, match="before calling super"):
        s.warmup(2)


@pytest.mark.parametrize("window", [1, 8])
def test_compile_compiles_the_one_program_both_phases_run(window):
    """Per iteration the program, under windows the window: compiled once, by compile()."""
    s = _toy_sampler(ToyStepSize, window_size=window)
    s.compile()
    jit = s._program_jit if window == 1 else s._window_jit
    n = jit._cache_size()
    _run(s, 20, 10)
    assert n == 1 and jit._cache_size() == 1
    assert s._kernel_jit._cache_size() == 0
    assert (s._program_jit is None) == (window > 1)
    plain = _run(_toy_sampler(ToyStepSize), 20, 10)
    _same_run(s, plain, names=("toy_rm",))             # and compile() moved nothing


def test_unit_vector_centering_runs_fused_as_the_deepest_adaptation():
    """The unit-vector chart fit sits deepest in the testing builder (below the covariance mass),
    and fuses: its relabel and potential reseed run inside the kernel's program."""
    from mimcs.adaptation import UnitVectorCenteringAdaptation
    from mimcs.testing import nuts, von_mises_fisher
    s = nuts(unit_vector_center=True, unit_vector_min_samples=10)(von_mises_fisher().model, 0)
    assert s._adapter_mode(UnitVectorCenteringAdaptation) == "fused"
    s.warmup(30)
    pole, _ = s.unit_vector_chart("x")
    assert np.all(np.isfinite(np.asarray(pole))) and s._uv_count == 30


def test_factory_low_rank_and_shaped_blocks_fuse_with_the_rest():
    """Round 2 of the ports: the golden's factory configurations --- a learned metric, a dense and
    a low-rank block (`factory_blocks`); a shaped dense metric under the geometric target
    (`geometric_shaped`) --- run every adaptation below the (legacy) termination fused."""
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from _golden_stage1_capture import golden_cases
    cases = golden_cases()
    s = cases["factory_blocks"][0]()
    assert sorted(a.name for a in s._fused()) == ["lowrank", "metric", "score_mass", "step_size"]
    s = cases["geometric_shaped"][0]()
    assert sorted(a.name for a in s._fused()) == ["score_mass", "shaped", "step_size"]


def test_every_library_adaptation_is_an_adapter():
    """Round 3 ported the last legacy adaptations: nothing exported from ``mimcs.adaptation``
    defines a legacy ``_postprocess_hooks`` except the termination mixins (which only observe)."""
    import mimcs.adaptation as A
    from mimcs.samplers.adapters import is_adapter_hook
    legacy = []
    for name in A.__all__:
        cls = getattr(A, name)
        if not isinstance(cls, type) or name in ("GelmanRubinTermination", "ClassifierTermination"):
            continue
        hook = getattr(cls, "_postprocess_hooks", None)
        if hook is not None and not is_adapter_hook(hook):
            legacy.append(name)
    assert legacy == []


def test_round_three_samplers_fuse_their_whole_adaptation():
    """The covariance mass, the centering (with the score mass above it), the Hessian softness,
    the relativistic mass and adaptive random-walk Metropolis: every adapter runs inside the
    kernel's program, and a short warmup runs."""
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from _golden_stage1_capture import golden_cases
    from mimcs.factory import default_spec
    from mimcs.testing import adaptive_mh, correlated_gaussian, relativistic_hmc
    cases = golden_cases()
    s = cases["centering"][0]()
    assert {a.name for a in s._fused()} >= {"centering", "score_mass", "step_size"}
    assert {a.name for a in s._fused()} == {a.name for a in s._adapters()}
    model = correlated_gaussian().model
    spec = default_spec(model)
    spec.mass_adapt, spec.terminate = "covariance", None
    from mimcs.adaptation import HessianSoftnessAdaptation, RobbinsMonroStepSize
    from mimcs.hmc import HessianMetric, NUTS, RiemannianKinetic, default_potentials
    soft = make_sampler_class(RobbinsMonroStepSize, HessianSoftnessAdaptation, NUTS)(
        model, init_position=model.default_sample(), seed=0, step_size=0.3, target_accept=0.8,
        kinetics=[RiemannianKinetic(HessianMetric(default_potentials(model)), id="T")])
    samplers = [spec.build(seed=0), soft,
                relativistic_hmc(mass_adapt=True, n_leapfrog=5)(model, 0),
                adaptive_mh()(model, 0)]
    for s in samplers:
        names = {a.name for a in s._adapters()}
        assert names and {a.name for a in s._fused()} == names, (type(s).__name__, names)
        s.warmup(60)
    assert {"covariance_mass", "softness", "relativistic_mass", "proposal_cov"} <= set().union(
        *({a.name for a in s._adapters()} for s in samplers))


def test_a_factory_parallel_tempering_sampler_fuses_its_whole_adaptation():
    """Point 4: a factory `pt_nuts` sampler's per-rung masses (one vmap over the rungs), its ladder
    and its step size all run inside the kernel's program; only termination stays on the host,
    and the bare kernel is never compiled."""
    from mimcs.factory import default_spec
    from mimcs.testing import correlated_gaussian
    spec = default_spec(correlated_gaussian().model)
    spec.base = "pt_nuts"
    spec.tempering_params = {"n_temperatures": 3}
    s = spec.build(seed=0)
    names = {a.name for a in s._adapters()}
    assert {"per_temperature", "ladder", "step_size"} <= names
    assert {a.name for a in s._fused()} == names
    s.warmup(40)
    assert s._windowed() and s._window_jit._cache_size() == 1 and s._program_jit is None
    assert s._kernel_jit._cache_size() == 0
    assert all(int(h.adaptation_state("score_mass")["count"]) == 40 for h in s._adapt_hosts)
