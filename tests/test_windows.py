"""Windows (``docs/design/02``, "Windows"): ``warmup``/``sample`` run ``window_size`` iterations per
compiled call, and the loop around them is the per-iteration loop's --- the same RNG draws, the same
records in the same order, termination checks at the same iterations, warmup ending at the same
iteration, ``warmup(n)`` twice continuing.

Pinned bit for bit on the CPU, on every golden configuration. (The window's first form, a
``lax.scan`` with each slot masked by ``lax.cond``, compiled the low-rank, shaped and learned-metric
updates and a nested-scan DSL kernel an ulp differently; the ``while_loop`` compiles them as the
per-iteration program does.)
"""
import sys
import pathlib

import jax
import numpy as np
import pytest

from mimcs.adaptation import ClassifierTermination, RobbinsMonroStepSize, ScoreMassAdaptation
from mimcs.hmc import NUTS
from mimcs.samplers import make_sampler_class
from mimcs.testing.problems import correlated_gaussian

sys.path.insert(0, str(pathlib.Path(__file__).parent))


def _adaptive(W, *, buffer_size=1024, termination=True, seed=3):
    m = correlated_gaussian().model
    mixins = ((ClassifierTermination,) if termination else ()) + (RobbinsMonroStepSize,
                                                                  ScoreMassAdaptation)
    cls = make_sampler_class(*mixins, NUTS)
    return cls(m, init_position=m.default_sample(), seed=seed, step_size=0.3, target_accept=0.8,
               window_size=W, buffer_size=buffer_size, min_warmup=120, check_every=40,
               max_warmup=2000)


def _same(a, b):
    """Every stored value equal, bit for bit."""
    assert a._iteration == b._iteration and a._warmup_seen == b._warmup_seen
    np.testing.assert_array_equal(a.get_samples_flat(), b.get_samples_flat())
    ga, gb = a.get_gradients(), b.get_gradients()
    assert (ga is None) == (gb is None)
    if ga is not None:
        np.testing.assert_array_equal(ga, gb)
    da, db = a.diagnostics("all"), b.diagnostics("all")
    assert list(da) == list(db)
    for k in da:
        np.testing.assert_array_equal(da[k], db[k], err_msg=k)
    assert a._diag_phase == b._diag_phase
    for name in a._astate:
        for x, y in zip(jax.tree.leaves(a.adaptation_state(name)),
                        jax.tree.leaves(b.adaptation_state(name))):
            np.testing.assert_array_equal(x, y, err_msg=name)
        ra, rb = a.adaptation_records(name), b.adaptation_records(name)
        assert ra.keys() == rb.keys()
        for k in ra:
            np.testing.assert_array_equal(ra[k], rb[k], err_msg=f"{name}/{k}")


def test_the_windowed_loop_is_the_per_iteration_loop_bit_for_bit():
    """Windows cut by termination boundaries (every 40 from 120), by RNG refills (a 37-draw
    buffer) and by a window size dividing neither: warmup to the criterion, then sampling."""
    a, b = _adaptive(1, buffer_size=37), _adaptive(16, buffer_size=37)
    assert not a._windowed() and b._windowed()
    for s in (a, b):
        s.warmup()
        s.sample(150)
    assert a._term_history == b._term_history and len(a._term_history) >= 2
    assert a.warmup_terminated_early() == b.warmup_terminated_early()
    _same(a, b)


def test_warmup_twice_continues_through_windows():
    """``warmup(130)`` then ``warmup(70)`` windowed is one per-iteration ``warmup(200)``: the
    second call's windows pick up the cursor, the adaptation state and the termination history."""
    a, b = _adaptive(1), _adaptive(100)
    a.warmup(200)
    b.warmup(130)
    b.warmup(70)
    for s in (a, b):
        s.sample(60)
    _same(a, b)


def test_fixed_mass_sampling_is_bitwise_in_windows():
    m = correlated_gaussian().model
    out = []
    for W in (1, 64):
        s = NUTS(m, init_position=m.default_sample(), seed=5, step_size=0.3, window_size=W)
        s.sample(200)
        out.append(s)
    assert out[1]._windowed()
    _same(*out)


@pytest.mark.parametrize("case", ["factory_blocks", "geometric_shaped", "gibbs3", "generated",
                                  "centering", "pt_blocks", "pt_geo_labels"])
def test_golden_configurations_window_bit_for_bit(case):
    """Every golden configuration: the factory's mixed blocks (dense, low rank, learned metric,
    softness), the geometric target on a shaped block, Gibbs labels and their marginal table,
    derived quantities (mapped over each window), centering, PT with mixed blocks, and PT with
    per-rung labels and the ladder."""
    from _golden_stage1_capture import golden_cases
    build, warm, draws = golden_cases()[case]
    runs = []
    for W in (1, 100):
        s = build()
        s._window_size = W
        s.initialize()
        s.warmup(warm // 3)
        s.sample(draws // 2)
        runs.append(s)
    assert runs[1]._windowed()
    _same(*runs)
    if runs[0]._save_generated:
        for x, y in zip(runs[0].get_generated_flat(), runs[1].get_generated_flat()):
            np.testing.assert_array_equal(x, y)


def test_one_executable_for_every_window_length_and_both_phases():
    """A traced live-slot count masks the tail, so windows cut short by boundaries and refills
    and the sampling phase all run one compiled window; the per-iteration program and the bare
    kernel are never compiled."""
    s = _adaptive(16, buffer_size=37)
    s.compile()
    s.warmup(250)
    s.sample(45)
    assert s._window_jit._cache_size() == 1
    assert s._program_jit is None
    assert s._kernel_jit._cache_size() == 0


def test_compile_moves_nothing():
    a, b = _adaptive(16), _adaptive(16)
    b.compile()
    for s in (a, b):
        s.warmup(150)
        s.sample(40)
    _same(a, b)


def test_what_keeps_the_per_iteration_loop():
    from mimcs.samplers import BaseSampler  # noqa: F401  (the class the legacy hook extends)

    class LegacyObserver:
        """A third-party hook with no window form: it must see every iteration."""

        def _postprocess_hooks(self, state):
            self.seen = getattr(self, "seen", 0) + 1
            return super()._postprocess_hooks(state)

    m = correlated_gaussian().model
    s = make_sampler_class(LegacyObserver, RobbinsMonroStepSize, NUTS)(
        m, init_position=m.default_sample(), seed=1, step_size=0.3)
    assert not s._windowed()
    s.warmup(30)
    assert s.seen == 30

    assert not _adaptive(1)._windowed()                       # window_size=1
    s = _adaptive(100)
    s.postprocess = s.postprocess                             # a patched loop (a capture)
    assert not s._windowed()
    s = _adaptive(100)
    s._kernel_jit = jax.jit(s.kernel)                         # a patched kernel
    assert not s._windowed()
    s = _adaptive(100)
    hook, seen = s._postprocess_hooks, []

    def recording(state):                                     # a recording hook (a test harness)
        seen.append(1)
        return hook(state)
    s._postprocess_hooks = recording
    assert not s._windowed()
    s.warmup(25)
    assert len(seen) == 25
    m = correlated_gaussian().model
    s = make_sampler_class(RobbinsMonroStepSize, NUTS)(
        m, init_position=m.default_sample(), seed=1, step_size=0.3, fuse_adapters=False)
    assert not s._windowed()                                  # adapters in-chain
    with pytest.raises(ValueError, match="window_size"):
        _adaptive(0)


def test_window_size_reaches_the_sampler_from_every_build_path():
    from mimcs.factory import analyze, make_sampler
    m = correlated_gaussian().model
    assert _adaptive(100)._window_size == 100
    assert NUTS(m, init_position=m.default_sample())._window_size == 100     # the default
    assert analyze(m).build(window_size=50)._window_size == 50
    assert make_sampler(m, window_size=7)._window_size == 7
    spec = analyze(m)
    spec.algo_kwargs["window_size"] = 9
    assert spec.build()._window_size == 9
    assert spec.build(window_size=3)._window_size == 3                      # explicit wins
    spec.base, spec.tempering_params = "pt_nuts", {"n_temperatures": 2}
    assert spec.build(window_size=5)._window_size == 5


def test_rng_take_is_next_and_never_crosses_a_refill():
    from mimcs.rng import RNGBuffer
    m = correlated_gaussian().model
    comps = NUTS(m, init_position=m.default_sample())._draw_components
    a, b = RNGBuffer(4, comps, 7), RNGBuffer(4, comps, 7)
    seq = [a.next() for _ in range(12)]
    assert b.available() == 7
    w1 = b.take(5, 8)
    with pytest.raises(ValueError, match="refill"):
        b.take(3, 8)                                          # 2 left before the refill
    w2 = b.take(2, 8)
    w3 = b.take(5, 8)                                         # refilled
    got = [{k: v[i] for k, v in w.items()}
           for w, n in ((w1, 5), (w2, 2), (w3, 5)) for i in range(n)]
    for x, y in zip(seq, got):
        for k in x:
            np.testing.assert_array_equal(x[k], y[k])
