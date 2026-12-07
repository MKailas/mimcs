"""Replay oracles for the ported adaptations (GPU warmup plan, Stage 2 point 3).

Each ported mixin's Adapter is held, open loop, against its legacy NumPy mixin
(``tests/_legacy_adaptation.py``) on one recorded stream (``tests/_replay.py``): at x64 every
adapted quantity agrees to <= 1e-10, and a perturbed adapter must not (the control). At float32 the
drift against the float64 reference is checked loosely on benign configurations --- the precision
change the port makes for a float32 user --- and the stiff cases are left to
``experiments/port_replay``.
"""

import sys
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import _legacy_adaptation as legacy                                   # noqa: E402
from _replay import Stream, capture, replay, rel, worst              # noqa: E402

from mimcs import config
from mimcs.hmc import NUTS
from mimcs.model import EuclideanParameter, Model
from mimcs.samplers import Adapter, adapter_mixin, make_sampler_class


@pytest.fixture
def x64():
    was = config.x64_enabled()
    config.enable_x64(True)
    try:
        yield
    finally:
        config.enable_x64(was)


def _gauss(d=3):
    return Model([EuclideanParameter("x", (d,))], {"lp": lambda p: -0.5 * jnp.sum(p["x"] ** 2)})


# --- the harness itself ---------------------------------------------------------------------- #

class _ToyRM(Adapter):
    name = "toy_rm"

    def init(self, state):
        return {"n": jnp.zeros((), jnp.int32)}

    def step(self, a, state, info):
        n = a["n"] + 1
        log_step = jnp.log(state.step_size) + (n + 5.0) ** -0.6 * (
            info.raw.diagnostics["accept_prob"] - 0.8)
        return {"n": n}, state._replace(step_size=jnp.exp(log_step)), {}


@adapter_mixin(lambda owner: _ToyRM())
class ToyRM:
    pass


def test_capture_is_deterministic_and_replay_reproduces_a_closed_loop_run(x64):
    """The harness: the same reference run captures the same stream twice, and replaying a
    toy adapter over the stream of its own (in-chain) run reproduces that run's step sizes
    exactly --- the open loop sees what the closed loop saw."""
    cls = make_sampler_class(ToyRM, NUTS)
    m = _gauss()

    def build():
        return cls(m, init_position=m.default_sample(), seed=2, step_size=0.3,
                   fuse_adapters=False)

    ext = lambda s, st: {"step": st.step_size}
    a, b = capture(build(), 60, ext), capture(build(), 60, ext)
    assert len(a) == 60
    assert all(np.array_equal(x["step"], y["step"]) for x, y in zip(a.out, b.out))
    assert all(np.array_equal(x.coordinate, y.coordinate) for x, y in zip(a.raw, b.raw))
    out = replay(_ToyRM(), a)
    assert worst({"step": (st.step_size, o["step"])} for (st, _, _), o in zip(out, a.out)) \
        == {"step": 0.0}


def test_rel_is_normwise_and_strict_about_non_finite_entries():
    assert rel([1.0, 2.0], [1.0, 2.0]) == 0.0
    assert rel([1.0, 1e-30], [1.0, 0.0]) < 1e-29             # a near-zero entry does not blow up
    assert rel([1.0, np.inf], [1.0, np.inf]) == 0.0
    assert rel([1.0, np.nan], [1.0, 2.0]) == np.inf


# --- step size ---------------------------------------------------------------------------------- #

def _step_size_reference(kind, seed=1):
    from mimcs.testing import correlated_gaussian, neal_funnel
    from mimcs.testing.runner import DEFAULT_ERROR_THRESHOLDS, _walnuts_build
    if kind == "line_search":
        m = neal_funnel(dim=3).model
        cls = make_sampler_class(legacy.LineSearchStepSizeAdaptation, NUTS)
        return _walnuts_build(cls, m, seed, metric="diagonal", schedule=None,
                              error_thresholds=DEFAULT_ERROR_THRESHOLDS, init=None,
                              step_size=0.5, target_accept=0.8)
    if kind == "pt_vector":
        from mimcs.pt import parallel_tempering
        return parallel_tempering(correlated_gaussian().model, n_temperatures=3, seed=seed,
                                  adapt_ladder=False, selection="independent",
                                  per_temperature_step_size=True, target_accept=0.8,
                                  extra_mixins=(legacy.RobbinsMonroStepSize,))
    m = correlated_gaussian().model
    cls = make_sampler_class(legacy.RobbinsMonroStepSize, NUTS)
    return cls(m, init_position=m.default_sample(), seed=seed, step_size=0.5, target_accept=0.8,
               accelerated=(kind == "kesten"))


def _step_size_adapter(ref, **override):
    from mimcs.adaptation.step_size import _StepSizeAdapter
    opts = dict(signal=ref._step_size_signal_key if hasattr(ref, "_step_size_signal_key") else
                ("proxy_accept_prob" if isinstance(ref, legacy.LineSearchStepSizeAdaptation)
                 else "accept_prob"),
                target=ref._target_accept, rate=ref._ss_rate, kappa=ref._ss_kappa, n0=ref._ss_n0,
                accelerated=ref._ss_accelerated)
    opts.update(override)
    return _StepSizeAdapter(**opts)


def _step_pairs(out, stream):
    return [{"step_size": (st.step_size, o["step"])} for (st, _, _), o in zip(out, stream.out)]


@pytest.mark.parametrize("kind", ["rm", "kesten", "line_search", "pt_vector"])
def test_step_size_port_replays_the_legacy_adaptation(kind, x64):
    ref = _step_size_reference(kind)
    stream = capture(ref, 300, lambda s, st: {"step": st.step_size})
    ad = _step_size_adapter(ref)
    got = worst(_step_pairs(replay(ad, stream), stream))
    assert got["step_size"] <= 1e-10, got
    control = worst(_step_pairs(replay(_step_size_adapter(ref, kappa=ref._ss_kappa + 0.01),
                                       stream), stream))
    assert control["step_size"] > 1e-6, control                # the comparison is not vacuous


def test_step_size_port_at_float32_tracks_the_float64_reference(x64):
    """Open loop the step size is recomputed from the reference's own previous value every
    iteration, so float32 costs only its own rounding: no accumulation."""
    from _replay import to_f32
    ref = _step_size_reference("rm")
    stream = capture(ref, 300, lambda s, st: {"step": st.step_size})
    config.enable_x64(False)
    got = worst(_step_pairs(replay(_step_size_adapter(ref), stream, cast=to_f32), stream))
    assert got["step_size"] <= 1e-5, got


def test_kesten_counts_per_rung_for_a_per_rung_step_size():
    """New with the port: Kesten under a per-rung step size (the legacy mixin's float() of a
    (K,) error raised). Each rung's counter advances on its own sign flips."""
    from mimcs.adaptation.step_size import _StepSizeAdapter
    from collections import namedtuple
    S = namedtuple("S", ["diagnostics", "step_size"])
    ad = _StepSizeAdapter("accept_prob", 0.5, 1.0, 0.6, 5.0, accelerated=True)
    st = S({"accept_prob": jnp.zeros(3)}, jnp.ones(3))
    a = ad.init(st)
    for acc in ([0.9, 0.1, 0.9], [0.1, 0.1, 0.9], [0.9, 0.9, 0.1]):
        a, st, _ = ad.step(a, S({"accept_prob": jnp.asarray(acc)}, st.step_size), None)
    assert a["count"].tolist() == [2, 1, 1]
