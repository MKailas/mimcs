"""Float32 adaptation under extreme scores (the float32 hardening round, ``TODO.md`` items 1--37).

Since the GPU port a float32 run adapts in float32. Each adapter's step is driven here, open loop,
by scores far beyond what squaring survives in float32 (a far-from-mode transient's scores reach
1e9 on kilpisjarvi, and more on stiffer targets), and by a stuck coordinate. Every adapted
quantity must stay finite, and the mass must *move*, in the direction the score says: an
overflowing clip norm used to zero the step silently (a stall), or turn it into ``0 * inf = nan``.
``_numerics`` holds the conventions that make this hold (whitened forms, saturation at
``score_limit``, scaled norms, the ``log_bound`` clamp and the covariance floor).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mimcs import config
from mimcs.adaptation import (DiagonalCovarianceAdaptation, LowRankAdaptation,
                              MassMatrixAdaptation, MetricAdaptation, ScoreMassAdaptation,
                              ShapedMetricAdaptation)
from mimcs._numerics import (log_bound, safe_norm, saturate, saturate_norm,
                                        score_limit)
from mimcs.hmc import (NUTS, DenseQuadraticKinetic, DiagonalQuadraticKinetic,
                       LowRankQuadraticKinetic, build_block)
from mimcs.hmc.metric_expr import Exp as ExprExp
from mimcs.model import EuclideanParameter, Model
from mimcs.samplers import make_sampler_class
from mimcs.samplers.adapters import StepInfo

SCALES = [1e10, 1e20, 1e30]


@pytest.fixture
def x64():
    was = config.x64_enabled()
    config.enable_x64(True)
    try:
        yield
    finally:
        config.enable_x64(was)


# --- the helpers ----------------------------------------------------------------------------- #

def test_safe_norm_is_the_two_norm_and_finite_where_the_square_overflows(x64):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 7))
    assert np.allclose(safe_norm(jnp.asarray(x)), np.linalg.norm(x), rtol=1e-14)
    assert np.allclose(safe_norm(jnp.asarray(x), axis=1), np.linalg.norm(x, axis=1), rtol=1e-14)
    assert float(safe_norm(jnp.zeros(4))) == 0.0
    big = jnp.asarray([3e30, 4e30], jnp.float32)
    assert float(jnp.sqrt(jnp.sum(big ** 2))) == np.inf             # the control: it overflows
    assert np.isclose(float(safe_norm(big)), 5e30, rtol=1e-6)


def test_limits_and_saturation():
    assert math.isclose(log_bound(np.float32), 80.72, abs_tol=0.01)
    assert math.isclose(log_bound(np.float64), 701.78, abs_tol=0.01)
    # the kinetic can hold it: p^2 = z^2 M stays finite at |z| = 50, and M^-1 is a normal float
    B = np.float32(log_bound(np.float32))
    assert np.isfinite(np.float32(50.0) ** 2 * np.exp(B))
    assert np.exp(-B) >= np.finfo(np.float32).tiny
    H = score_limit(np.float32)
    assert np.isfinite(np.float32(H) ** 4)
    assert np.all(np.asarray(saturate(jnp.asarray([-1e30, 2.0, 1e30]), H))
                  == np.asarray([-H, 2.0, H], np.float32))
    v = saturate_norm(jnp.asarray([3e30, 4e30], jnp.float32), 5.0)
    assert np.allclose(np.asarray(v), [3.0, 4.0], rtol=1e-6)
    assert np.all(np.asarray(saturate_norm(jnp.asarray([3.0, 4.0]), 10.0)) == [3.0, 4.0])


# --- the adapters, driven by extreme scores ------------------------------------------------------ #

def _model():
    return Model([EuclideanParameter("x", (4,)), EuclideanParameter("v", (2,))],
                 {"lp": lambda p: -0.5 * jnp.sum(p["x"] ** 2) - 0.5 * jnp.sum(p["v"] ** 2)})


def _sampler(kind):
    """``(sampler, mixin, block id, log-mass reader)`` for one adapter over block ``x`` (coords
    0:4); ``v`` (4:6) keeps a constant diagonal mass. The reader maps the adapter state to the
    block's log mass along each coordinate (the diagonal of log M), so the tests can check that it
    moved and in which direction."""
    m = _model()
    v_kin = DiagonalQuadraticKinetic(id="Tv", slices=[(4, 6)])
    kw = {}
    if kind in ("diag", "geo_diag"):
        kin, mixin = DiagonalQuadraticKinetic(id="Tx", slices=[(0, 4)]), ScoreMassAdaptation
        if kind == "geo_diag":
            kw = dict(mass_target="geometric")
        read = lambda a, s: a["blocks"]["Tx"]["log_mass"]
    elif kind in ("dense_chol", "dense_mult", "geo_dense"):
        kin, mixin = DenseQuadraticKinetic(id="Tx", slices=[(0, 4)]), ScoreMassAdaptation
        kw = {"dense_chol": {}, "dense_mult": dict(score_mass_dense_step="multiplicative"),
              "geo_dense": dict(mass_target="geometric")}[kind]
        read = lambda a, s: 2.0 * jnp.log(jnp.abs(jnp.diag(a["blocks"]["Tx"]["K"])))
    elif kind == "lowrank":
        kin, mixin = LowRankQuadraticKinetic(id="Tx", slices=[(0, 4)], rank=1), LowRankAdaptation
        kw = dict(lowrank_min_samples=0)
        read = lambda a, s: a["blocks"]["Tx"]["log_D"]
    elif kind in ("metric", "geo_metric"):
        kin, mixin = build_block(m, "x", ExprExp("v") + ExprExp()), MetricAdaptation
        v_kin = build_block(m, "v", None)
        if kind == "geo_metric":
            kw = dict(mass_target="geometric")
        read = lambda a, s: kin._log_mass(s.state.coordinate, None, a["blocks"]["x"]["params"])
    elif kind == "shaped":
        kin, mixin = (build_block(m, "x", ExprExp("v") + ExprExp(), shape="dense"),
                      ShapedMetricAdaptation)
        v_kin = build_block(m, "v", None)
        kw = dict(shaped_min_samples=0)
        read = lambda a, s: kin._log_D(s.state.coordinate, None, a["blocks"]["x"]["params"])
    else:
        raise ValueError(kind)
    cls = make_sampler_class(mixin, NUTS)
    s = cls(m, init_position=m.default_sample(), seed=0, kinetics=[kin, v_kin], step_size=0.1,
            fuse_adapters=False, **kw)
    return s, mixin, read


def _drive(s, mixin, score, n, spread=1e-3):
    """``n`` adapter steps with this score (and, for a geometric target, a move of ``spread``)."""
    ad = s._adapter_of(mixin)
    st = s.state
    a = ad.init(st)
    names = list(st.potential_grads)
    grads = {k: jnp.zeros_like(st.potential_grads[k]) for k in names}
    grads[names[0]] = jnp.asarray(score, st.coordinate.dtype)
    raw = st._replace(potential_grads=grads,
                      coordinate=st.coordinate + jnp.asarray(spread, st.coordinate.dtype))
    step = jax.jit(lambda a, st: ad.step(a, st, StepInfo(pre=s.state, raw=st))[:2])
    for _ in range(n):
        a, out = step(a, raw)
        raw = raw._replace(ham_params=out.ham_params)
    return a, out


KINDS = ["diag", "geo_diag", "dense_chol", "dense_mult", "geo_dense", "lowrank", "metric",
         "geo_metric", "shaped"]


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("kind", KINDS)
def test_an_extreme_score_raises_the_mass_and_keeps_every_quantity_finite(kind, scale):
    """A score of ``scale`` along every coordinate of block ``x`` (at a unit mass, its whitened
    size is ``scale``): after a few steps the adapter state and the kinetic's parameters are
    finite, and the block's log mass has risen on every coordinate. A stalled step (an overflowing
    norm zeroing it) or a ``0 * inf`` turns this red."""
    s, mixin, read = _sampler(kind)
    score = np.zeros(6)
    score[:4] = scale * np.array([1.0, -1.0, 0.5, -2.0])
    before = np.asarray(read(s._adapter_of(mixin).init(s.state), s))
    a, out = _drive(s, mixin, score, 5)
    bad = [jax.tree_util.keystr(p) for p, x in jax.tree_util.tree_leaves_with_path((a, out.ham_params))
           if jnp.issubdtype(jnp.asarray(x).dtype, jnp.inexact) and not np.all(np.isfinite(x))]
    assert not bad, f"non-finite after a {scale:g} score: {bad}"
    after = np.asarray(read(a, s))
    assert np.all(after > before + 1e-3), f"log mass did not rise: {before} -> {after}"


@pytest.mark.parametrize("kind", KINDS)
def test_a_moderate_score_steps_the_same_in_float32_and_float64(kind):
    """Where nothing overflows, the float32 step is the float64 step to float32 accuracy (the
    rewrites are exact up to rounding)."""
    score = np.zeros(6)
    score[:4] = 30.0 * np.array([1.0, -1.0, 0.5, -2.0])
    s, mixin, read = _sampler(kind)
    a32, _ = _drive(s, mixin, score, 10)
    got = np.asarray(read(a32, s), float)
    config.enable_x64(True)
    try:
        s, mixin, read = _sampler(kind)
        a64, _ = _drive(s, mixin, score, 10)
        want = np.asarray(read(a64, s))
    finally:
        config.enable_x64(False)
    assert np.max(np.abs(got - want)) <= 1e-4 * max(1.0, np.max(np.abs(want))), (got, want)


# --- relativistic mass ---------------------------------------------------------------------------- #

@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("inner", [(), (0,)])
def test_the_relativistic_mass_survives_an_extreme_score(inner, scale):
    from mimcs.adaptation import RelativisticMassAdaptation
    from mimcs.hmc import HMC, RelativisticKinetic
    m = Model([EuclideanParameter("x", (4,))], {"lp": lambda p: -0.5 * jnp.sum(p["x"] ** 2)})
    cls = make_sampler_class(RelativisticMassAdaptation, HMC)
    s = cls(m, init_position=m.default_sample(), seed=0, step_size=0.1, n_leapfrog=5,
            kinetics=[RelativisticKinetic((4,), inner_axes=inner)], fuse_adapters=False)
    before = np.asarray(s._adapter_of(RelativisticMassAdaptation).init(s.state)["log_mass"])
    a, out = _drive(s, RelativisticMassAdaptation, scale * np.array([1.0, -1.0, 0.5, -2.0]), 5)
    assert all(np.all(np.isfinite(x)) for x in jax.tree_util.tree_leaves((a, out.ham_params)))
    assert np.all(np.asarray(a["log_mass"]) > before + 1e-3)


# --- covariance mass: a stuck coordinate ------------------------------------------------------- #

@pytest.mark.parametrize("mode", ["diagonal", "dense"])
def test_a_stuck_coordinate_floors_the_covariance_and_a_move_stays_finite(mode):
    """A coordinate that stops moving decays its variance toward 0 (an infinite mass); the floor
    holds it at e^-B, and a later unit move --- divided by the factor's diagonal in the rank-one
    update --- stays finite. On the unfloored code a factor at 1e-25 turns that move into nan."""
    m = _model()
    kin = (DiagonalQuadraticKinetic if mode == "diagonal" else DenseQuadraticKinetic)(id="T")
    cls = make_sampler_class(MassMatrixAdaptation, NUTS)
    s = cls(m, init_position=m.default_sample(), seed=0, kinetics=[kin], step_size=0.1,
            fuse_adapters=False)
    ad = s._adapter_of(MassMatrixAdaptation)
    a = ad.init(s.state)
    b = dict(a["blocks"]["T"])
    tiny = 1e-25
    b["stat"] = (jnp.full(6, tiny * tiny, b["stat"].dtype) if mode == "diagonal"
                 else tiny * jnp.eye(6, dtype=b["stat"].dtype))
    a = {**a, "blocks": {"T": b}}
    step = jax.jit(lambda a, st: ad.step(a, st, StepInfo(pre=st, raw=st))[:2])
    st = s.state
    floor = math.exp(-log_bound(np.float32))

    def check(a):
        stat = np.asarray(a["blocks"]["T"]["stat"])
        assert np.all(np.isfinite(stat)), stat
        low = stat if mode == "diagonal" else np.diag(stat) ** 2
        assert np.all(low >= floor * (1 - 1e-5)), low

    for _ in range(20):                                      # stuck: delta = 0
        a, st = step(a, st)
    check(a)
    st = st._replace(coordinate=st.coordinate + 1.0)         # then a unit move
    a, st = step(a, st)
    check(a)
