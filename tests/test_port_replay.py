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
