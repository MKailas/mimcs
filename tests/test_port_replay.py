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
        with _legacy_pt():                  # the whole reference legacy: its loop runs the kernel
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


# --- discrete ----------------------------------------------------------------------------------- #

def _mixture(k=3, per=6):
    """The loop golden's 3-valued mixture: a live marginal table."""
    from mimcs.model import IntegerParameter
    rng = np.random.default_rng(0)
    y = np.concatenate([rng.normal(3.0 * (j - (k - 1) / 2), 1.0, per) for j in range(k)])

    def lp(v):
        return -0.5 * jnp.sum((y - v["mu"][v["z"]]) ** 2) - 0.5 * jnp.sum(v["mu"] ** 2)

    return Model([EuclideanParameter("mu", (k,))], {"p": lp},
                 discrete_parameters=[IntegerParameter("z", (k * per,), lower=0, upper=k - 1)])


def _marginal_case(kind, mixin, seed=1, **kw):
    from mimcs.samplers import SystematicScanMetropolisWithinGibbs as Gibbs
    m = _mixture()
    if kind == "pt":
        from mimcs.pt import parallel_tempering
        with _legacy_pt():                  # the whole reference legacy: its loop runs the kernel
            return parallel_tempering(m, n_temperatures=3, seed=seed, adapt_ladder=False,
                                      extra_mixins=(mixin,), discrete_min_samples=10, **kw)
    cls = make_sampler_class(mixin, Gibbs, NUTS)
    return cls(m, init_position=m.default_sample(), seed=seed, step_size=0.2,
               discrete_min_samples=10, **kw)


def _ported_adapter(sampler, cls):
    return sampler._adapter_of(cls)


@pytest.mark.parametrize("kind", ["plain", "pt"])
def test_discrete_marginal_port_replays_the_legacy_adaptation(kind, x64):
    from mimcs.adaptation import DiscreteMarginalAdaptation as Ported
    ref = _marginal_case(kind, legacy.DiscreteMarginalAdaptation)
    ext = lambda s, st: {"table": st.discrete_proposal_params["z"], "hat": s._dm_hat["z"]}
    stream = capture(ref, 250, ext)

    def pairs(ad):
        return [{"table": (st.discrete_proposal_params["z"], o["table"]),
                 "hat": (a["hat"]["z"], o["hat"])}
                for (st, a, _), o in zip(replay(ad, stream), stream.out)]

    ad = _ported_adapter(_marginal_case(kind, Ported), Ported)
    got = worst(pairs(ad))
    assert max(got.values()) <= 1e-10, got
    ad.kappa += 0.01
    control = worst(pairs(ad))
    assert control["hat"] > 1e-6 and control["table"] > 1e-6, control


def _walk_case(mixin, seed=1):
    from mimcs.model import IntegerParameter
    from mimcs.samplers import SystematicScanMetropolisWithinGibbs as Gibbs, StaticContinuous
    a, b = IntegerParameter("a", (3,)), IntegerParameter("b", (2,), lower=0)
    m = Model([], {"lp": lambda v: jnp.sum(-jnp.abs(v["a"] - 3.0) / 15.0)
                   + jnp.sum(v["b"] * jnp.log(0.5) - jax.scipy.special.gammaln(v["b"] + 1.0))},
              discrete_parameters=[a, b])
    cls = make_sampler_class(mixin, Gibbs, StaticContinuous)
    return cls(m, {}, seed=seed, discrete_update={"a": "random_walk", "b": "random_walk"})


def test_discrete_random_walk_port_replays_the_legacy_adaptation(x64):
    from mimcs.adaptation import DiscreteRandomWalkAdaptation as Ported
    ref = _walk_case(legacy.DiscreteRandomWalkAdaptation)
    ext = lambda s, st: {n: st.discrete_proposal_params[n]["log_scale"] for n in ("a", "b")} | {
        f"pooled_{n}": s._rw_pooled[n] for n in ("a", "b")}
    stream = capture(ref, 300, ext)

    def pairs(ad):
        return [{**{n: (st.discrete_proposal_params[n]["log_scale"], o[n]) for n in ("a", "b")},
                 **{f"pooled_{n}": (a["pooled"][n], o[f"pooled_{n}"]) for n in ("a", "b")}}
                for (st, a, _), o in zip(replay(ad, stream), stream.out)]

    ad = _ported_adapter(_walk_case(Ported), Ported)
    got = worst(pairs(ad))
    assert max(got.values()) <= 1e-10, got
    ad.kappa += 0.01
    control = worst(pairs(ad))
    assert control["a"] > 1e-6, control


# --- score mass --------------------------------------------------------------------------------- #

def _gauss4():
    """A 4-d Gaussian with scales 0.5-3 and correlations up to 0.6 (d > 2, so the dense
    multiplicative step takes its QR path)."""
    sd = np.array([0.5, 1.0, 2.0, 3.0])
    R = np.array([[1, .6, .2, 0], [.6, 1, .3, .1], [.2, .3, 1, -.4], [0, .1, -.4, 1]])
    P = jnp.asarray(np.linalg.inv(sd[:, None] * R * sd[None, :]))
    return Model([EuclideanParameter("x", (4,))], {"lp": lambda p: -0.5 * p["x"] @ P @ p["x"]})


SCORE_CASES = {
    "diagonal": dict(),
    "dense_cholesky": dict(metric="dense"),
    "dense_multiplicative": dict(metric="dense", score_mass_dense_step="multiplicative"),
    "geometric_diagonal": dict(mass_target="geometric"),
    "geometric_dense": dict(metric="dense", mass_target="geometric"),
    "geometric_marginal": dict(mass_target="geometric", geometric_spread="marginal"),
    "ema_diagonal": dict(mass_ema=True),
    "ema_warmup_dense": dict(metric="dense", mass_ema_warmup=True),
    "lr_1_over_d_uncentred": dict(score_mass_lr_const="1/d", score_mass_center_grad=False),
}

_BLOCK_FIELDS = ("log_mass", "K", "S", "K_logdiag", "mean_grad", "mean_spread", "log_clip")


def _score_case(mixin, opts, seed=1):
    m = _gauss4()
    cls = make_sampler_class(mixin, NUTS)
    return cls(m, init_position=m.default_sample(), seed=seed, step_size=0.4, **opts)


def _score_extract(s, st):
    b = s._sm_blocks["T"]
    out = {"written": st.ham_params["T"]}
    for f in _BLOCK_FIELDS:
        if hasattr(b, f):
            out[f] = np.asarray(getattr(b, f))
    if b.ema is not None:
        out["ema"] = b.ema.value()
    return out


def _score_pairs(stream, out):
    from mimcs.adaptation.score_mass import _from_log_j
    pairs = []
    for (st, a, _), o in zip(out, stream.out):
        b = a["blocks"]["T"]
        p = {"written": (st.ham_params["T"], o["written"])}
        for f in _BLOCK_FIELDS:
            if f in o and f in b:
                p[f] = (b[f], o[f])
        if "ema" in o:
            dense = np.ndim(b["ema"]) == 2
            p["ema"] = (np.asarray(_from_log_j(b["ema"], dense)), o["ema"])
        pairs.append(p)
    return pairs


@pytest.mark.parametrize("case", list(SCORE_CASES))
def test_score_mass_port_replays_the_legacy_adaptation(case, x64):
    from mimcs.adaptation import ScoreMassAdaptation as Ported
    opts = SCORE_CASES[case]
    stream = capture(_score_case(legacy.ScoreMassAdaptation, opts), 400, _score_extract)
    ad = _ported_adapter(_score_case(Ported, opts), Ported)
    got = worst(_score_pairs(stream, replay(ad, stream)))
    assert max(got.values()) <= 1e-10, got
    ad.clip_frac += 0.01
    control = worst(_score_pairs(stream, replay(ad, stream)))
    assert control["written"] > 1e-6, control


def test_score_mass_port_records_the_clip_and_trust_region(x64):
    """The clip statistics (median, min, max per iteration) and the trust region's capped flags
    are records; the legacy kept them as lists on the block."""
    from mimcs.adaptation import ScoreMassAdaptation as Ported
    opts = SCORE_CASES["geometric_diagonal"]
    ref = _score_case(legacy.ScoreMassAdaptation, opts)
    stream = capture(ref, 400, _score_extract)
    ad = _ported_adapter(_score_case(Ported, opts), Ported)
    out = replay(ad, stream)
    stats = np.stack([rec["T/clip"] for _, _, rec in out])
    assert rel(stats, np.asarray(ref._sm_blocks["T"].log_clip_stats)) <= 1e-10
    capped = [i + 1 for i, (_, _, rec) in enumerate(out) if rec["T/capped"]]
    assert capped == ref._sm_blocks["T"].capped


def test_score_mass_port_on_pt_hosts_replays_the_window_and_its_restarts(x64):
    """Under PT a rung host hands the adapter its own start/end and `replaced`; the window
    restarts on a swap. Every host's stream replays against the legacy per-rung mixin."""
    from _replay import capture_hosts
    from mimcs.adaptation import ScoreMassAdaptation as Ported
    from mimcs.pt import parallel_tempering
    from mimcs.testing import correlated_gaussian

    def pt(mixin):
        return parallel_tempering(correlated_gaussian().model, n_temperatures=3, seed=4,
                                  beta_min=0.3, adapt_mixins=(mixin,), mass_target="geometric",
                                  geometric_lag=3)

    ref = pt(legacy.ScoreMassAdaptation)
    streams = capture_hosts(ref, 120, _score_extract)
    assert sum(bool(r.replaced) for st in streams for r in st.raw) >= 3, "no swaps: vacuous"
    ported = pt(Ported)
    for k, stream in enumerate(streams):
        ad = ported._adapt_hosts[k]._adapter_of(Ported)
        got = worst(_score_pairs(stream, replay(ad, stream)))
        assert max(got.values()) <= 1e-10, (k, got)


# --- learned metric ----------------------------------------------------------------------------- #

def _metric_case(mixin, expr, algo=None, seed=1, pt=False, model=None, learned=("x",)):
    """A factory-built learned-metric sampler with ``mixin`` as its MetricAdaptation (the legacy
    reference or the port). ``fuse_adapters=False`` keeps the reference's other (ported) adapters
    in-chain, so the loop still calls ``_kernel_jit`` and the stream can be captured."""
    import mimcs.factory.build as B
    from mimcs.factory import analyze
    from mimcs.testing import neal_funnel_blocks
    saved = B.MetricAdaptation, B._PER_TEMPERATURE_ADAPTATIONS
    B.MetricAdaptation, B._PER_TEMPERATURE_ADAPTATIONS = mixin, saved[1] + (mixin,)
    try:
        m = model or neal_funnel_blocks(dim=4, scale=3.0).model
        spec = analyze(m, blocks=[["v"], ["x"]] if model is None else None)
        for b in spec.blocks:
            if tuple(b.names) == tuple(learned):
                b.kind, b.params = "learned_metric", {"metric": expr}
        spec.terminate = None
        spec.algo_kwargs = {**spec.algo_kwargs, "fuse_adapters": False, **(algo or {})}
        if pt:
            spec.base = "pt_nuts"
            spec.tempering_params = {"n_temperatures": 3, "beta_min": 0.5}
        return spec.build(seed=seed)
    finally:
        B.MetricAdaptation, B._PER_TEMPERATURE_ADAPTATIONS = saved


def _metric_extract(kid):
    def ext(s, st):
        out = {"written": jax.tree.leaves(st.ham_params[kid]),
               "params": jax.tree.leaves(s._metric_params[kid]),
               "log_clip": np.asarray(s._metric_log_clip[kid]),
               "shared_clip": np.asarray(s._metric_shared_clip[kid]),
               "nonfinite": s._metric_nonfinite.get(kid, 0),
               "capped": s._metric_capped.get(kid, 0)}
        if kid in s._metric_ema:
            out["ema"] = jax.tree.leaves(s._metric_ema[kid])
        if s._metric_mean_grad is not None:
            out["mean_grad"] = np.asarray(s._metric_mean_grad)
        return out
    return ext


def _metric_pairs(stream, out, kid):
    pairs = []
    for (st, a, _), o in zip(out, stream.out):
        b = a["blocks"][kid]
        p = {"written": (np.concatenate([np.ravel(x) for x in jax.tree.leaves(st.ham_params[kid])]),
                         np.concatenate([np.ravel(x) for x in o["written"]])),
             "params": (np.concatenate([np.ravel(x) for x in jax.tree.leaves(b["params"])]),
                        np.concatenate([np.ravel(x) for x in o["params"]])),
             "log_clip": (b["log_clip"], o["log_clip"]),
             "shared_clip": (b["shared_clip"], o["shared_clip"]),
             "counts": (np.asarray([b["nonfinite"], b["capped"]], float),
                        np.asarray([o["nonfinite"], o["capped"]], float))}
        if "ema" in o:
            p["ema"] = (np.concatenate([np.ravel(x) for x in jax.tree.leaves(b["ema"])]),
                        np.concatenate([np.ravel(x) for x in o["ema"]]))
        if "mean_grad" in o:
            p["mean_grad"] = (a["mean_grad"], o["mean_grad"])
        pairs.append(p)
    return pairs


def _exprs():
    from mimcs.hmc.metric_expr import Exp
    return {
        "funnel": Exp("v"),
        "shared": Exp("v", shared_weights=(0,)) + Exp(shared_bias=(0,)),
    }


METRIC_CASES = {
    "kl": ("funnel", {}),
    "kl_shared_leaves": ("shared", {}),
    "ema_warmup": ("funnel", {"mass_ema_warmup": True}),
    "centred": ("funnel", {"metric_center_grad": True}),
    "geometric": ("funnel", {"mass_target": "geometric"}),
    "geometric_split_lag2": ("funnel", {"mass_target": "geometric", "metric_geometric_lag": 2,
                                        "geometric_metric_point": "split"}),
    "geometric_marginal_shared": ("shared", {"mass_target": "geometric",
                                             "geometric_spread": "marginal"}),
}


@pytest.mark.parametrize("case", list(METRIC_CASES))
def test_metric_port_replays_the_legacy_adaptation(case, x64):
    from mimcs.adaptation import MetricAdaptation as Ported
    expr_key, algo = METRIC_CASES[case]
    expr = _exprs()[expr_key]
    stream = capture(_metric_case(legacy.MetricAdaptation, expr, algo), 300, _metric_extract("x"))
    ad = _ported_adapter(_metric_case(Ported, expr, algo), Ported)
    got = worst(_metric_pairs(stream, replay(ad, stream), "x"))
    assert max(got.values()) <= 1e-10, got
    ad.clip_frac += 0.01
    control = worst(_metric_pairs(stream, replay(ad, stream), "x"))
    assert control["params"] > 1e-6, control


def test_metric_port_trust_region_binds_and_replays(x64):
    """A geometric metric started far from its fixed point (a large initial bias): the trust
    region binds through the transient, and the port's capped count matches the legacy's."""
    from mimcs.adaptation import MetricAdaptation as Ported
    from mimcs.hmc.metric_expr import Exp
    expr, algo = Exp("v"), {"mass_target": "geometric"}

    def build(mixin):
        s = _metric_case(mixin, expr, algo, seed=2)
        hp = dict(s.state.ham_params)
        hp["x"] = jax.tree.map(lambda w: w + 6.0 if w.ndim == 1 else w, hp["x"])   # bias: M ~ e^6
        s.state = s.state._replace(ham_params=hp)
        return s

    ref = build(legacy.MetricAdaptation)
    stream = capture(ref, 200, _metric_extract("x"))
    assert stream.out[-1]["capped"] >= 3, "the trust region never bound: vacuous"
    ad = _ported_adapter(build(Ported), Ported)
    got = worst(_metric_pairs(stream, replay(ad, stream), "x"))
    assert max(got.values()) <= 1e-10, got


def test_metric_port_on_pt_hosts_replays_every_rung(x64):
    from _replay import capture_hosts
    from mimcs.adaptation import MetricAdaptation as Ported
    from mimcs.hmc.metric_expr import Exp
    ref = _metric_case(legacy.MetricAdaptation, Exp("v"), {"mass_target": "geometric"}, pt=True)
    streams = capture_hosts(ref, 100, _metric_extract("x"))
    ported = _metric_case(Ported, Exp("v"), {"mass_target": "geometric"}, pt=True)
    for k, stream in enumerate(streams):
        ad = ported._adapt_hosts[k]._adapter_of(Ported)
        got = worst(_metric_pairs(stream, replay(ad, stream), "x"))
        assert max(got.values()) <= 1e-10, (k, got)


# --- float32: what the port changes for a float32 user ------------------------------------------ #

@pytest.mark.parametrize("case", ["score:diagonal", "score:dense_cholesky",
                                  "score:dense_multiplicative", "metric:kl_shared_leaves"])
def test_float32_adaptation_tracks_the_float64_reference(case, x64):
    """The adapter traced in float32 on the stream cast to float32, against the float64 legacy
    reference. On these benign targets the SGD is contractive, so rounding does not accumulate:
    measured over 1000 iterations the written mass / metric stays within 1.3e-6 everywhere
    (predicted <= 1e-4). The stiff targets are experiments/port_replay's."""
    from _replay import to_f32
    from mimcs.adaptation import MetricAdaptation, ScoreMassAdaptation
    kind, name = case.split(":")
    if kind == "score":
        opts = SCORE_CASES[name]
        stream = capture(_score_case(legacy.ScoreMassAdaptation, opts), 300, _score_extract)
        ad = _ported_adapter(_score_case(ScoreMassAdaptation, opts), ScoreMassAdaptation)
        pairs = lambda out: _score_pairs(stream, out)
    else:
        ek, algo = METRIC_CASES[name]
        stream = capture(_metric_case(legacy.MetricAdaptation, _exprs()[ek], algo), 300,
                         _metric_extract("x"))
        ad = _ported_adapter(_metric_case(MetricAdaptation, _exprs()[ek], algo), MetricAdaptation)
        pairs = lambda out: _metric_pairs(stream, out, "x")
    config.enable_x64(False)
    got = worst(pairs(replay(ad, stream, cast=to_f32)))
    assert got["written"] <= 1e-5, got


# --- round 2: the low-rank trackers ------------------------------------------------------------- #

@pytest.mark.parametrize("kind", ["sanger", "held_basis"])
@pytest.mark.parametrize("aux", [False, True])
def test_jax_trackers_reproduce_the_numpy_trackers(kind, aux, x64):
    """The JAX trackers (`_subspace.JaxTracker`) against the NumPy ones the legacy mixins use, on
    one correlated stream (400 steps; held basis: block 20, so the init QR and many block ends
    fall inside). The directions ``W`` are compared with each column's sign fixed: on a GPU the
    eigensolver (cuSOLVER) returns some columns with the opposite sign to LAPACK's, with the
    eigenvalues and the mass unchanged. Control: a perturbed clip fraction must differ."""
    from mimcs.adaptation._stochastic import rm_gain
    from mimcs.adaptation._subspace import JaxTracker, make_tracker
    rng = np.random.default_rng(0)
    n, J = 8, 2
    A = rng.standard_normal((n, n))
    v1, v2 = rng.standard_normal(n), rng.standard_normal(n)
    L = np.linalg.cholesky(A @ A.T / n + 3 * np.outer(v1, v1) + 2 * np.outer(v2, v2)
                           + 0.1 * np.eye(n))
    xs = [L @ rng.standard_normal(n) for _ in range(400)]
    us = [rng.standard_normal(n) for _ in range(400)]

    def run(frac):
        ref = make_tracker(kind, n, J, 5.0, 0.75, 0.1, 1.0, block=20, gap=5)
        jt = JaxTracker(kind, n, J, 5.0, 0.75, frac, 1.0, block=20, gap=5, aux=aux)
        step = jax.jit(lambda s, x, lr, c, a: jt.step(s, x, lr, c, a))
        s, pairs = jt.init(), []
        for t, (x, u) in enumerate(zip(xs, us), start=1):
            lr = rm_gain(t, 5.0, 0.75)
            ref.step(x, lr, t, u if aux else None)
            s = step(s, x, lr, t, u if aux else None)
            # copies: the NumPy trackers update their arrays in place (`self.lam += ...`)
            p = {"lam": (s["lam"], np.array(ref.lam)),
                 "W": (_sign_fixed(s["W"]), _sign_fixed(np.array(ref.W))),
                 "gamma": (jt.gamma(s), np.array(ref.gamma()))}
            if aux:
                p["lam_aux"] = (s["lam_aux"], np.array(ref.lam_aux))
            pairs.append(p)
        return worst(pairs)

    got = run(0.1)
    assert max(got.values()) <= 1e-10, got
    assert run(0.11)["lam"] > 1e-6


# --- round 2: unit-vector centering ------------------------------------------------------------- #

def _uv_case(mixin, problem, seed=1, **kw):
    """`nuts(unit_vector_center=True)` with `mixin` as the centering (the testing builder imports
    it from mimcs.adaptation at call time). fuse_adapters=False keeps the loop on _kernel_jit."""
    import mimcs.adaptation as A
    from mimcs.testing import nuts
    saved = A.UnitVectorCenteringAdaptation
    A.UnitVectorCenteringAdaptation = mixin
    try:
        return nuts(unit_vector_center=True, fuse_adapters=False,
                    unit_vector_min_samples=20, **kw)(problem.model, seed)
    finally:
        A.UnitVectorCenteringAdaptation = saved


def _uv_extract(s, st):
    out = {"coordinate": st.coordinate, "log_prob": st.log_prob,
           "grads": np.concatenate([np.ravel(g) for g in st.potential_grads.values()]),
           "hyper": [np.asarray(x) for x in jax.tree.leaves(st.chart_hyperparams)]}
    for i, _, _, _ in s._uv_params:
        out[f"pole{i}"] = s._uv_pole[i]
        out[f"scale{i}"] = s._uv_log_scale[i]
    return out


def _uv_pairs(stream, out, idx):
    pairs = []
    for (st, a, _), o in zip(out, stream.out):
        p = {"coordinate": (st.coordinate, o["coordinate"]), "log_prob": (st.log_prob, o["log_prob"]),
             "grads": (np.concatenate([np.ravel(g) for g in st.potential_grads.values()]), o["grads"]),
             "hyper": (np.concatenate([np.ravel(x) for x in jax.tree.leaves(st.chart_hyperparams)]),
                       np.concatenate([np.ravel(x) for x in o["hyper"]]))}
        for i in idx:
            p[f"pole{i}"] = (a["pole"][str(i)], o[f"pole{i}"])
            p[f"scale{i}"] = (a["log_scale"][str(i)], o[f"scale{i}"])
        pairs.append(p)
    return pairs


@pytest.mark.parametrize("which", ["vmf", "array"])
def test_unit_vector_port_replays_the_legacy_adaptation(which, x64):
    from mimcs.adaptation import UnitVectorCenteringAdaptation as Ported
    from mimcs.testing import unit_vector_array, von_mises_fisher
    problem = von_mises_fisher(kappa=5.0) if which == "vmf" else unit_vector_array()
    ref = _uv_case(legacy.UnitVectorCenteringAdaptation, problem)
    idx = [i for i, _, _, _ in ref._uv_params]
    stream = capture(ref, 200, _uv_extract)
    ad = _ported_adapter(_uv_case(Ported, problem), Ported)
    got = worst(_uv_pairs(stream, replay(ad, stream), idx))
    assert max(got.values()) <= 1e-10, got
    ad.target_frac += 0.05
    control = worst(_uv_pairs(stream, replay(ad, stream), idx))
    assert control["hyper"] > 1e-6 and control["coordinate"] > 1e-6, control


# --- round 2: low-rank mass --------------------------------------------------------------------- #

def _gauss8():
    """An 8-d Gaussian with two strong directions (rank-2 structure for the tracker to find)."""
    rng = np.random.default_rng(5)
    v1, v2 = rng.standard_normal(8), rng.standard_normal(8)
    C = np.diag(np.linspace(0.5, 2.0, 8)) + 4 * np.outer(v1, v1) / 8 + 2 * np.outer(v2, v2) / 8
    P = jnp.asarray(np.linalg.inv(C))
    return Model([EuclideanParameter("x", (8,))], {"lp": lambda p: -0.5 * p["x"] @ P @ p["x"]})


LOWRANK_CASES = {
    "held_basis": dict(),
    "sanger": dict(lowrank_tracker="sanger"),
    "geometric": dict(mass_target="geometric"),
    "geometric_marginal": dict(mass_target="geometric", geometric_spread="marginal"),
    "ema": dict(mass_ema=True),
    "ema_warmup": dict(mass_ema_warmup=True),
}


def _lowrank_case(mixin, opts, seed=1):
    from mimcs.hmc import LowRankQuadraticKinetic
    m = _gauss8()
    cls = make_sampler_class(mixin, NUTS)
    return cls(m, init_position=np.zeros(8), seed=seed, step_size=0.3,
               kinetics=[LowRankQuadraticKinetic(id="T", rank=2)], lowrank_min_samples=30,
               lowrank_block=20, **opts)


def _lowrank_extract(s, st):
    b = s._lr_blocks["T"]
    D, V = st.ham_params["T"]
    out = {"D": D, "VtV": np.asarray(V).T @ np.asarray(V), "log_D": np.array(b.log_D),
           "log_clip": float(b.log_clip), "lam": np.array(b._tracker.lam),
           "WWt": np.asarray(b._tracker.W) @ np.asarray(b._tracker.W).T}
    if getattr(b._tracker, "lam_aux", None) is not None:
        out["lam_aux"] = np.array(b._tracker.lam_aux)
    if b._ema is not None and b._ema.value() is not None:
        out["ema"] = np.array(b._ema.value())
    return out


def _lowrank_pairs(stream, out, ad):
    (kid, _, _, tracker), = ad.blocks
    pairs = []
    for (st, a, _), o in zip(out, stream.out):
        b = a["blocks"][kid]
        D, V = st.ham_params[kid]
        W = np.asarray(b["tracker"]["W"])
        p = {"D": (D, o["D"]), "VtV": (np.asarray(V).T @ np.asarray(V), o["VtV"]),
             "log_D": (b["log_D"], o["log_D"]), "log_clip": (b["log_clip"], o["log_clip"]),
             "lam": (b["tracker"]["lam"], o["lam"]), "WWt": (W @ W.T, o["WWt"])}
        if "lam_aux" in o:
            p["lam_aux"] = (b["tracker"]["lam_aux"], o["lam_aux"])
        if "ema" in o:
            p["ema"] = (np.exp(b["ema"]), o["ema"])
        pairs.append(p)
    return pairs


@pytest.mark.parametrize("case", list(LOWRANK_CASES))
def test_lowrank_port_replays_the_legacy_adaptation(case, x64):
    """Sign-free comparisons for the directions (``V^T V``, ``W W^T``): a QR may flip a column's
    sign without changing the mass. 300 iterations: burn-in 30, then the held basis's init QR
    (4 scores) and ~13 block ends."""
    from mimcs.adaptation import LowRankAdaptation as Ported
    opts = LOWRANK_CASES[case]
    stream = capture(_lowrank_case(legacy.LowRankAdaptation, opts), 300, _lowrank_extract)
    ad = _ported_adapter(_lowrank_case(Ported, opts), Ported)
    got = worst(_lowrank_pairs(stream, replay(ad, stream), ad))
    assert max(got.values()) <= 1e-10, got
    ad.clip_frac += 0.01
    control = worst(_lowrank_pairs(stream, replay(ad, stream), ad))
    assert control["D"] > 1e-6, control


def test_lowrank_port_on_pt_hosts_replays_every_rung(x64):
    from _replay import capture_hosts
    from mimcs.adaptation import LowRankAdaptation as Ported
    from mimcs.hmc import LowRankQuadraticKinetic
    from mimcs.pt import parallel_tempering

    def pt(mixin):
        return parallel_tempering(_gauss8(), n_temperatures=3, seed=4, beta_min=0.3,
                                  kinetics=[LowRankQuadraticKinetic(id="T", rank=2)],
                                  adapt_mixins=(mixin,), mass_target="geometric",
                                  lowrank_min_samples=20, lowrank_block=15)

    ref = pt(legacy.LowRankAdaptation)
    streams = capture_hosts(ref, 120, _lowrank_extract)
    assert sum(bool(r.replaced) for st in streams for r in st.raw) >= 3, "no swaps: vacuous"
    ported = pt(Ported)
    for k, stream in enumerate(streams):
        ad = ported._adapt_hosts[k]._adapter_of(Ported)
        got = worst(_lowrank_pairs(stream, replay(ad, stream), ad))
        assert max(got.values()) <= 1e-10, (k, got)


# --- round 2: shaped metric --------------------------------------------------------------------- #

def _shaped_case(mixin, expr, shape, algo=None, seed=1, pt=False):
    import mimcs.factory.build as B
    from mimcs.factory import analyze
    from mimcs.testing import neal_funnel_blocks
    saved = B.ShapedMetricAdaptation, B._PER_TEMPERATURE_ADAPTATIONS
    B.ShapedMetricAdaptation, B._PER_TEMPERATURE_ADAPTATIONS = mixin, saved[1] + (mixin,)
    try:
        spec = analyze(neal_funnel_blocks(dim=5, scale=3.0).model, blocks=[["v"], ["x"]])
        for b in spec.blocks:
            if b.names == ["x"]:
                b.kind, b.params = "learned_metric", {"metric": expr, "shape": shape}
        spec.terminate = None
        spec.algo_kwargs = {**spec.algo_kwargs, "fuse_adapters": False,
                            "shaped_min_samples": 20, "shaped_block": 15, **(algo or {})}
        if pt:
            spec.base = "pt_nuts"
            spec.tempering_params = {"n_temperatures": 3, "beta_min": 0.5}
        return spec.build(seed=seed)
    finally:
        B.ShapedMetricAdaptation, B._PER_TEMPERATURE_ADAPTATIONS = saved


def _shape_matrix(shape):
    """The shape A, sign-free: K K^T (dense) or W diag(gamma) W^T (low-rank)."""
    if isinstance(shape, (tuple, list)):
        W, g = (np.asarray(x, np.float64) for x in shape)
        return W @ np.diag(g) @ W.T
    K = np.asarray(shape, np.float64)
    return K @ K.T


def _flat(tree):
    return np.concatenate([np.ravel(np.asarray(x, np.float64)) for x in jax.tree.leaves(tree)])


def _sign_fixed(W):
    """Eigenvector columns (the last axis; the second-to-last runs over the coordinates) with each
    column's largest-magnitude entry made positive. An eigensolver may return any column with
    either sign --- cuSOLVER's and LAPACK's differ --- while ``V V^T`` (the mass) does not care."""
    W = np.asarray(W, np.float64)
    if W.ndim < 2 or W.size == 0:
        return W
    idx = np.argmax(np.abs(W), axis=-2)[..., None, :]
    return W * np.sign(np.take_along_axis(W, idx, axis=-2))


def _sign_fixed_params(ham_params):
    """``ham_params`` with the eigenvector-built leaves made sign-free: a low-rank block's
    ``(D, V)`` as the mass it builds, ``(D, V^T V)`` --- ``V`` is ``(rank, size)``, basis vectors
    in its *rows*, so the column fix below would normalise along the rank axis --- and a shaped
    metric's ``shape = (W, gamma)``, whose ``W`` holds them in its columns."""
    out = {}
    for kid, v in ham_params.items():
        if isinstance(v, (tuple, list)) and len(v) == 2 and np.ndim(v[1]) >= 2:
            V = np.asarray(v[1], np.float64)
            v = type(v)((v[0], np.einsum("...ri,...rj->...ij", V, V)))
        elif isinstance(v, dict) and isinstance(v.get("shape"), (tuple, list)):
            W, g = v["shape"]
            v = {**v, "shape": type(v["shape"])((_sign_fixed(W), g))}
        out[kid] = v
    return out


def _shaped_extract(s, st):
    kid = "x"
    out = {"diag": _flat(st.ham_params[kid]["diag"]), "A": _shape_matrix(st.ham_params[kid]["shape"]),
           "raw": _flat(s._shp_diag[kid]), "log_clip": np.array(s._shp_clips[kid].log_clip),
           "shared_clip": np.array(s._shp_clips[kid].shared_clip),
           "counts": np.array([s._shp_nonfinite.get(kid, 0), s._shp_capped.get(kid, 0)], float)}
    if kid in s._shp_ema:
        out["ema"] = _flat(s._shp_ema[kid])
    return out


def _shaped_pairs(stream, out):
    pairs = []
    for (st, a, _), o in zip(out, stream.out):
        b = a["blocks"]["x"]
        p = {"diag": (_flat(st.ham_params["x"]["diag"]), o["diag"]),
             "A": (_shape_matrix(st.ham_params["x"]["shape"]), o["A"]),
             "raw": (_flat(b["params"]), o["raw"]), "log_clip": (b["log_clip"], o["log_clip"]),
             "shared_clip": (b["shared_clip"], o["shared_clip"]),
             "counts": (np.array([b["nonfinite"], b["capped"]], float), o["counts"])}
        if "ema" in o:
            p["ema"] = (_flat(b["ema"]), o["ema"])
        pairs.append(p)
    return pairs


def _shaped_exprs():
    from mimcs.hmc.metric_expr import Exp
    return {"funnel": Exp("v"), "shared": Exp("v", shared_weights=(0,)) + Exp(shared_bias=(0,))}


SHAPED_CASES = {
    "dense": ("funnel", "dense", {}),
    "dense_geometric": ("funnel", "dense", {"mass_target": "geometric"}),
    "lowrank_held_basis": ("funnel", ("lowrank", 2), {}),
    "lowrank_sanger": ("funnel", ("lowrank", 2), {"shaped_tracker": "sanger"}),
    "lowrank_geometric": ("funnel", ("lowrank", 2), {"mass_target": "geometric"}),
    "dense_shared_leaves": ("shared", "dense", {}),
    "centred": ("funnel", ("lowrank", 2), {"metric_center_grad": True}),
    "ema_warmup": ("funnel", "dense", {"mass_ema_warmup": True}),
}


@pytest.mark.parametrize("case", list(SHAPED_CASES))
def test_shaped_port_replays_the_legacy_adaptation(case, x64):
    from mimcs.adaptation import ShapedMetricAdaptation as Ported
    ek, shape, algo = SHAPED_CASES[case]
    expr = _shaped_exprs()[ek]
    stream = capture(_shaped_case(legacy.ShapedMetricAdaptation, expr, shape, algo), 250,
                     _shaped_extract)
    assert not np.allclose(stream.out[-1]["A"], np.eye(4)) or shape != "dense", "A never moved"
    ad = _ported_adapter(_shaped_case(Ported, expr, shape, algo), Ported)
    got = worst(_shaped_pairs(stream, replay(ad, stream)))
    # The shared-leaves dense shape passes through an expansive transient (iterations ~125-175)
    # that amplifies rounding ~1e4x: scores perturbed by 1e-15 (relative) move A by 4e-11, by
    # 1e-13 move it by 1e-9 (measured on the ported adapter against itself). The float32
    # hardening's log-space whitening changes rounding at the 1e-16 level and lands at 1.5e-10
    # there (dev: 2.6e-13), so A gets the reference's own conditioning as its tolerance.
    tol = {"A": 1e-9} if case == "dense_shared_leaves" else {}
    assert all(v <= tol.get(k, 1e-10) for k, v in got.items()), got
    ad.clip_frac += 0.01
    control = worst(_shaped_pairs(stream, replay(ad, stream)))
    assert control["raw"] > 1e-6, control


def test_shaped_port_on_pt_hosts_replays_every_rung(x64):
    from _replay import capture_hosts
    from mimcs.adaptation import ShapedMetricAdaptation as Ported
    expr = _shaped_exprs()["funnel"]
    ref = _shaped_case(legacy.ShapedMetricAdaptation, expr, ("lowrank", 2),
                       {"mass_target": "geometric"}, pt=True)
    streams = capture_hosts(ref, 100, _shaped_extract)
    ported = _shaped_case(Ported, expr, ("lowrank", 2), {"mass_target": "geometric"}, pt=True)
    for k, stream in enumerate(streams):
        ad = ported._adapt_hosts[k]._adapter_of(Ported)
        got = worst(_shaped_pairs(stream, replay(ad, stream)))
        assert max(got.values()) <= 1e-10, (k, got)


@pytest.mark.parametrize("case", ["lowrank:held_basis", "lowrank:geometric", "shaped:dense",
                                  "shaped:lowrank_held_basis", "unit_vector:vmf"])
def test_round_two_float32_adaptation_tracks_the_float64_reference(case, x64):
    """Round 2 at float32 against the float64 legacy reference (300 iterations). Measured over
    600: D / diag / chart / pole <= 3e-6; the tracker-built low-rank parts (V^T V, the shaped
    A) <= 1.1e-5 --- an eigen-tracker's directions are the f32-softest quantity here."""
    from _replay import to_f32
    from mimcs.adaptation import (LowRankAdaptation, ShapedMetricAdaptation,
                                  UnitVectorCenteringAdaptation)
    from mimcs.testing import von_mises_fisher
    kind, name = case.split(":")
    if kind == "lowrank":
        opts = LOWRANK_CASES[name]
        stream = capture(_lowrank_case(legacy.LowRankAdaptation, opts), 300, _lowrank_extract)
        ad = _ported_adapter(_lowrank_case(LowRankAdaptation, opts), LowRankAdaptation)
        pairs = lambda out: _lowrank_pairs(stream, out, ad)
        bounds = {"D": 1e-5, "VtV": 1e-4}
    elif kind == "shaped":
        ek, shape, algo = SHAPED_CASES[name]
        expr = _shaped_exprs()[ek]
        stream = capture(_shaped_case(legacy.ShapedMetricAdaptation, expr, shape, algo), 300,
                         _shaped_extract)
        ad = _ported_adapter(_shaped_case(ShapedMetricAdaptation, expr, shape, algo),
                             ShapedMetricAdaptation)
        pairs = lambda out: _shaped_pairs(stream, out)
        bounds = {"diag": 1e-5, "A": 1e-4}
    else:
        prob = von_mises_fisher(kappa=5.0)
        ref = _uv_case(legacy.UnitVectorCenteringAdaptation, prob)
        idx = [i for i, _, _, _ in ref._uv_params]
        stream = capture(ref, 300, _uv_extract)
        ad = _ported_adapter(_uv_case(UnitVectorCenteringAdaptation, prob),
                             UnitVectorCenteringAdaptation)
        pairs = lambda out: _uv_pairs(stream, out, idx)
        bounds = {"hyper": 1e-5, "coordinate": 1e-5, f"pole{idx[0]}": 1e-5}
    config.enable_x64(False)
    got = worst(pairs(replay(ad, stream, cast=to_f32)))
    assert all(got[k] <= b for k, b in bounds.items()), got


# --- round 3: the covariance mass --------------------------------------------------------------- #

COV_CASES = {
    "diagonal": dict(),
    "dense": dict(metric="dense"),
    "ema_diagonal": dict(mass_ema=True),
    "ema_dense": dict(metric="dense", mass_ema=True),
    "ema_warmup_diagonal": dict(mass_ema_warmup=True),
    "ema_warmup_dense": dict(metric="dense", mass_ema_warmup=True),
}


def _cov_case(mixin, opts, seed=1):
    m = _gauss4()
    cls = make_sampler_class(mixin, NUTS)
    return cls(m, init_position=m.default_sample(), seed=seed, step_size=0.4,
               mass_min_samples=20, **opts)


def _cov_extract(s, st):
    out = {"written": st.ham_params["T"], "stat": s._mm_stat["T"], "mean": s._mm_mean["T"]}
    if s._mm_ema_avg:
        out["ema"] = s._mm_ema_avg["T"].value()
    return out


def _cov_pairs(stream, out):
    from mimcs.adaptation.score_mass import _from_log_j
    pairs = []
    for (st, a, _), o in zip(out, stream.out):
        b = a["blocks"]["T"]
        p = {"written": (st.ham_params["T"], o["written"]), "stat": (b["stat"], o["stat"]),
             "mean": (b["mean"], o["mean"])}
        if "ema" in o:
            assert bool(b["ema_set"])
            p["ema"] = (np.asarray(_from_log_j(b["ema"], np.ndim(b["ema"]) == 2)), o["ema"])
        elif "ema" in b:
            assert not bool(b["ema_set"])
        pairs.append(p)
    return pairs


@pytest.mark.parametrize("case", list(COV_CASES))
def test_covariance_mass_port_replays_the_legacy_adaptation(case, x64):
    from mimcs.adaptation import MassMatrixAdaptation as Ported
    opts = COV_CASES[case]
    stream = capture(_cov_case(legacy.MassMatrixAdaptation, opts), 300, _cov_extract)
    assert sum("ema" in o for o in stream.out) == (280 if "ema" in case else 0)
    ad = _ported_adapter(_cov_case(Ported, opts), Ported)
    got = worst(_cov_pairs(stream, replay(ad, stream)))
    assert max(got.values()) <= 1e-10, got
    ad.kappa += 0.01
    control = worst(_cov_pairs(stream, replay(ad, stream)))
    assert control["written"] > 1e-6, control


def test_covariance_mass_port_freezes_the_ema_like_the_legacy(x64):
    """``finalize`` writes the EMA (``mass_ema``): the same frozen mass as the legacy's."""
    from mimcs.adaptation import MassMatrixAdaptation as Ported
    opts = COV_CASES["ema_dense"]
    ref = _cov_case(legacy.MassMatrixAdaptation, opts)
    stream = capture(ref, 120, _cov_extract)
    frozen = np.asarray(ref._finalize_hooks(ref.state).ham_params["T"])
    ad = _ported_adapter(_cov_case(Ported, opts), Ported)
    st, a, _ = replay(ad, stream)[-1]
    got = np.asarray(jax.jit(ad.finalize)(a, ref.state).ham_params["T"])
    assert rel(got, frozen) <= 1e-10


def test_covariance_mass_port_on_pt_hosts_replays_every_rung(x64):
    from _replay import capture_hosts
    from mimcs.adaptation import MassMatrixAdaptation as Ported
    from mimcs.pt import parallel_tempering
    from mimcs.testing import correlated_gaussian

    def pt(mixin, metric):
        return parallel_tempering(correlated_gaussian().model, n_temperatures=3, seed=4,
                                  beta_min=0.3, adapt_mixins=(mixin,), mass_min_samples=20,
                                  metric=metric)

    for metric in ("diagonal", "dense"):
        streams = capture_hosts(pt(legacy.MassMatrixAdaptation, metric), 120, _cov_extract)
        ported = pt(Ported, metric)
        for k, stream in enumerate(streams):
            ad = ported._adapt_hosts[k]._adapter_of(Ported)
            got = worst(_cov_pairs(stream, replay(ad, stream)))
            assert max(got.values()) <= 1e-10, (metric, k, got)


# --- round 3: the relativistic mass ------------------------------------------------------------- #

def _rel_model():
    """Three 2-d particles at scales 0.3, 1 and 4 (the masses must separate)."""
    sd = jnp.repeat(jnp.asarray([0.3, 1.0, 4.0]), 2)
    return Model([EuclideanParameter("x", (6,))],
                 {"lp": lambda p: -0.5 * jnp.sum((p["x"] / sd) ** 2)})


REL_CASES = {"plain": dict(), "ema": dict(mass_ema=True), "ema_warmup": dict(mass_ema_warmup=True),
             "far_start": dict(init=np.full(6, 6.0))}


def _rel_case(mixin, opts, seed=1):
    from mimcs.adaptation import RobbinsMonroStepSize
    from mimcs.hmc import HMC
    from mimcs.testing.runner import _relativistic_build
    opts = dict(opts)
    init = opts.pop("init", None)
    cls = make_sampler_class(RobbinsMonroStepSize, mixin, HMC)
    return _relativistic_build(cls, _rel_model(), seed, shape=(3, 2), inner_axes=(1,), mass=1.0,
                               light_speed=1.0, init=init, n_leapfrog=10, step_size=0.3,
                               target_accept=0.8, **opts)


def _rel_extract(s, st):
    out = {"written": st.ham_params["T"], "log_mass": s._rm_log_mass,
           "log_clip": np.asarray(s._rm_log_clip)}
    if s._rm_ema is not None:
        out["ema"] = s._rm_ema.value()
    return out


def _rel_pairs(stream, out):
    pairs = []
    for (st, a, _), o in zip(out, stream.out):
        p = {"written": (st.ham_params["T"], o["written"]), "log_mass": (a["log_mass"],
             o["log_mass"]), "log_clip": (a["log_clip"], o["log_clip"])}
        if "ema" in o:
            p["ema"] = (np.exp(a["ema"]), o["ema"])
        pairs.append(p)
    return pairs


@pytest.mark.parametrize("case", list(REL_CASES))
def test_relativistic_mass_port_replays_the_legacy_adaptation(case, x64):
    from mimcs.adaptation import RelativisticMassAdaptation as Ported
    opts = REL_CASES[case]
    ref = _rel_case(legacy.RelativisticMassAdaptation, opts)
    stream = capture(ref, 300, _rel_extract)
    if case == "far_start":        # the clip must bind somewhere, or the case tests nothing new
        clip = np.asarray([o["log_clip"] for o in stream.out])
        assert np.any(np.diff(clip) > 0), "the clip never bound"
    ad = _ported_adapter(_rel_case(Ported, opts), Ported)
    got = worst(_rel_pairs(stream, replay(ad, stream)))
    assert max(got.values()) <= 1e-10, got
    ad.clip_frac += 0.01
    control = worst(_rel_pairs(stream, replay(ad, stream)))
    assert control["written"] > 1e-6, control


# --- round 3: the Hessian softness -------------------------------------------------------------- #

def _double_well():
    """Two coupled double wells: the Hessian of ``sum (x^2 - 1)^2`` is ``12 x^2 - 4`` per
    coordinate, so near the origin (the start) every eigenvalue is negative --- the adapter must
    skip those draws and initialise late."""
    return Model([EuclideanParameter("x", (2,))],
                 {"lp": lambda p: -jnp.sum((p["x"] ** 2 - 1.0) ** 2) - 0.3 * p["x"][0] * p["x"][1]})


def _softness_case(mixin, which, seed=1, pt=False):
    from mimcs.adaptation import RobbinsMonroStepSize
    from mimcs.hmc import DiagonalBlock, HessianMetric, RiemannianKinetic, default_potentials
    from mimcs.testing import neal_funnel_blocks
    if which == "funnel":
        m = neal_funnel_blocks(dim=4).model
        pots = default_potentials(m)
        kins = [RiemannianKinetic(HessianMetric(pots), id="v", slices=[m.coord_block("v")]),
                DiagonalBlock("x", m.coord_block("x"), [("v", m.coord_block("v"))],
                              lambda d: jnp.exp(-d["v"]))]
        kid = "v"
    else:
        m = _double_well()
        kins = [RiemannianKinetic(HessianMetric(default_potentials(m)), id="T")]
        kid = "T"
    if pt:
        from mimcs.pt import parallel_tempering
        return parallel_tempering(m, betas=[1.0, 0.45, 0.2], adapt_ladder=False, kinetics=kins,
                                  adapt_mixins=(mixin,), step_size=0.2, seed=seed), kid
    cls = make_sampler_class(RobbinsMonroStepSize, mixin, NUTS)
    return cls(m, init_position=m.default_sample(), kinetics=kins, step_size=0.3, seed=seed,
               target_accept=0.8), kid


def _softness_extract(kid):
    def ext(s, st):
        lq = s._softness_log_q
        return {"written": st.ham_params[kid]["log_softness"],
                "has_q": np.asarray(kid in lq), "log_q": np.asarray(lq.get(kid, np.nan))}
    return ext


def _softness_pairs(stream, out, kid):
    pairs = []
    for (st, a, _), o in zip(out, stream.out):
        b = a["blocks"][kid]
        assert bool(b["has_q"]) == bool(o["has_q"])
        p = {"written": (st.ham_params[kid]["log_softness"], o["written"])}
        if bool(o["has_q"]):
            p["log_q"] = (b["log_q"], o["log_q"])
        pairs.append(p)
    return pairs


@pytest.mark.parametrize("which", ["funnel", "double_well"])
def test_softness_port_replays_the_legacy_adaptation(which, x64):
    from mimcs.adaptation import HessianSoftnessAdaptation as Ported
    ref, kid = _softness_case(legacy.HessianSoftnessAdaptation, which)
    stream = capture(ref, 200, _softness_extract(kid))
    if which == "double_well":     # the skip branch and a late initialisation are exercised
        assert not stream.out[0]["has_q"] and stream.out[-1]["has_q"], "no late init: vacuous"
    ad = _ported_adapter(_softness_case(Ported, which)[0], Ported)
    got = worst(_softness_pairs(stream, replay(ad, stream), kid))
    assert max(got.values()) <= 1e-10, got
    ad.kappa += 0.01
    control = worst(_softness_pairs(stream, replay(ad, stream), kid))
    assert control["written"] > 1e-6, control


def test_softness_port_on_pt_hosts_replays_every_rung(x64):
    """Each rung's spectrum is that of its own tempered target (beta in the host's context)."""
    from _replay import capture_hosts
    from mimcs.adaptation import HessianSoftnessAdaptation as Ported
    ref, kid = _softness_case(legacy.HessianSoftnessAdaptation, "double_well", pt=True)
    streams = capture_hosts(ref, 100, _softness_extract(kid))
    ported, _ = _softness_case(Ported, "double_well", pt=True)
    for k, stream in enumerate(streams):
        ad = ported._adapt_hosts[k]._adapter_of(Ported)
        got = worst(_softness_pairs(stream, replay(ad, stream), kid))
        assert max(got.values()) <= 1e-10, (k, got)


# --- round 3: centering ------------------------------------------------------------------------- #

def _centered_model(which):
    from mimcs.model import BoundedParameter, UnitVectorParameter
    mean = jnp.asarray([5.0, -3.0, 10.0])
    prec = jnp.asarray(np.linalg.inv([[2.0, 0.8, 0.1], [0.8, 1.0, 0.0], [0.1, 0.0, 0.5]]))

    def gauss(p):
        d = p["x"] - mean
        return -0.5 * d @ prec @ d

    if which == "gauss":
        return Model([EuclideanParameter("x", (3,), centered=True)], {"lp": gauss})
    if which == "bounded":       # a logit link: a Beta(20, 5)-like mass near 0.8, centered
        return Model([EuclideanParameter("x", (3,), centered=True),
                      BoundedParameter("r", (2,), lower=0.0, upper=1.0, centered=True)],
                     {"lp": gauss, "r": lambda p: jnp.sum(19.0 * jnp.log(p["r"])
                                                          + 4.0 * jnp.log1p(-p["r"]))})
    mu = jnp.asarray([0.0, 0.6, 0.8])  # "unit_vector": a centered Gaussian and an adaptive vMF
    return Model([EuclideanParameter("x", (3,), centered=True), UnitVectorParameter("u", 3)],
                 {"lp": gauss, "u": lambda p: 5.0 * p["u"] @ mu})


CENTER_CASES = {"mean": ("mean", "gauss"), "robust": ("robust", "gauss"),
                "bounded": ("robust", "bounded"), "unit_vector": ("mean", "unit_vector")}


def _center_case(mixins, case, seed=1):
    est, which = CENTER_CASES[case]
    m = _centered_model(which)
    cls = make_sampler_class(*mixins, NUTS)
    return cls(m, init_position=m.default_sample(), seed=seed, step_size=0.2, target_accept=0.8,
               center_min_samples=20, unit_vector_min_samples=20)


def _center_mixins(case, mod):
    est, which = CENTER_CASES[case]
    c = mod.CenteringAdaptation if est == "mean" else mod.RobustCenteringAdaptation
    return (c, mod.UnitVectorCenteringAdaptation) if which == "unit_vector" else (c,)


def _center_extract(s, st):
    return {"coordinate": st.coordinate, "log_prob": st.log_prob,
            "grads": np.concatenate([np.ravel(g) for g in st.potential_grads.values()]),
            "hyper": np.concatenate([np.ravel(x) for x in jax.tree.leaves(st.chart_hyperparams)])}


def _replay_chain(adapters, stream, force=None):
    """``replay`` for several adapters run in order each iteration (base-first, as the chain
    runs them): ``[(state, [a, ...]), ...]``. ``force`` (``{j: [state before iteration i, or
    None]}``) teacher-forces adapter ``j``: its state is reset to the given one before each step,
    so the replay checks one step at a time instead of carrying its own iterate forward."""
    from mimcs.samplers.adapters import StepInfo
    steps = [jax.jit(ad.step) for ad in adapters]
    a = [ad.init(stream.raw[0]) for ad in adapters]
    out = []
    for i, (p, r) in enumerate(zip(stream.pre, stream.raw)):
        for j, states in (force or {}).items():
            if states[i] is not None:
                a[j] = jax.tree.map(jnp.asarray, states[i])
        st = r
        for j, step in enumerate(steps):
            a[j], st, _ = step(a[j], st, StepInfo(pre=p, raw=r))
        out.append(jax.device_get((st, list(a))))
    return out


def _center_pairs(stream, out):
    return [{"coordinate": (st.coordinate, o["coordinate"]), "log_prob": (st.log_prob, o["log_prob"]),
             "grads": (np.concatenate([np.ravel(g) for g in st.potential_grads.values()]), o["grads"]),
             "hyper": (np.concatenate([np.ravel(x) for x in jax.tree.leaves(st.chart_hyperparams)]),
                       o["hyper"])}
            for (st, _), o in zip(out, stream.out)]


@pytest.mark.parametrize("case", list(CENTER_CASES))
def test_centering_port_replays_the_legacy_adaptation(case, x64):
    import mimcs.adaptation as A
    ref = _center_case(_center_mixins(case, legacy), case)
    stream = capture(ref, 200, _center_extract)
    ported = _center_case(_center_mixins(case, A), case)
    ads = ported._adapters()                                       # base-first: the chain order
    assert [ad.name for ad in ads][-1] == "centering"
    got = worst(_center_pairs(stream, _replay_chain(ads, stream)))
    assert max(got.values()) <= 1e-10, got
    ads[-1].kappa += 0.01
    control = worst(_center_pairs(stream, _replay_chain(ads, stream)))
    assert control["hyper"] > 1e-6 and control["coordinate"] > 1e-6, control


# --- round 3: the random-walk proposal covariance ----------------------------------------------- #

def _rwmh_case(mixin, seed=1):
    from mimcs.adaptation import RobbinsMonroStepSize
    from mimcs.samplers import RandomWalkMH
    m = _gauss4()
    cls = make_sampler_class(RobbinsMonroStepSize, mixin, RandomWalkMH)
    return cls(m, init_position=m.default_sample(), seed=seed, step_size=0.5, target_accept=0.3,
               cov_min_samples=20)


def test_proposal_covariance_port_replays_the_legacy_adaptation(x64):
    from mimcs.adaptation import DiagonalCovarianceAdaptation as Ported
    ext = lambda s, st: {"scale": st.proposal_scale, "mean": s._cov_mean, "var": s._cov_var}
    stream = capture(_rwmh_case(legacy.DiagonalCovarianceAdaptation), 400, ext)

    def pairs(ad):
        return [{"scale": (st.proposal_scale, o["scale"]), "mean": (a["mean"], o["mean"]),
                 "var": (a["var"], o["var"])}
                for (st, a, _), o in zip(replay(ad, stream), stream.out)]

    ad = _ported_adapter(_rwmh_case(Ported), Ported)
    got = worst(pairs(ad))
    assert max(got.values()) <= 1e-10, got
    ad.kappa += 0.01
    control = worst(pairs(ad))
    assert control["scale"] > 1e-6, control


# --- round 3 at float32 ------------------------------------------------------------------------- #

@pytest.mark.parametrize("case", ["covariance:diagonal", "covariance:ema_dense", "relativistic:ema",
                                  "softness:funnel", "centering:robust", "centering:unit_vector",
                                  "proposal_cov"])
def test_round_three_float32_adaptation_tracks_the_float64_reference(case, x64):
    """Round 3 at float32 against the float64 legacy reference (300 iterations): the written
    parameters within 1e-5 on these benign targets. For centering that is the chart's (mu, sigma);
    its *coordinate* ``(z - mu) / sigma`` cancels in float32 when |mu| >> sigma (here |mu| = 10,
    TODO item 30), so it is held in absolute terms --- measured <= 8.6e-6 standard deviations, a
    few ulps of z, while its normwise relative error reaches 3e-5 on iterations where the whole
    coordinate is near 0."""
    from _replay import to_f32
    import mimcs.adaptation as A
    kind, _, name = case.partition(":")
    chain = None
    if kind == "covariance":
        stream = capture(_cov_case(legacy.MassMatrixAdaptation, COV_CASES[name]), 300,
                         _cov_extract)
        ad = _ported_adapter(_cov_case(A.MassMatrixAdaptation, COV_CASES[name]),
                             A.MassMatrixAdaptation)
        pairs, keys = (lambda out: _cov_pairs(stream, out)), ("written",)
    elif kind == "relativistic":
        stream = capture(_rel_case(legacy.RelativisticMassAdaptation, REL_CASES[name]), 300,
                         _rel_extract)
        ad = _ported_adapter(_rel_case(A.RelativisticMassAdaptation, REL_CASES[name]),
                             A.RelativisticMassAdaptation)
        pairs, keys = (lambda out: _rel_pairs(stream, out)), ("written",)
    elif kind == "softness":
        ref, kid = _softness_case(legacy.HessianSoftnessAdaptation, name)
        stream = capture(ref, 300, _softness_extract(kid))
        ad = _ported_adapter(_softness_case(A.HessianSoftnessAdaptation, name)[0],
                             A.HessianSoftnessAdaptation)
        pairs, keys = (lambda out: _softness_pairs(stream, out, kid)), ("written",)
    elif kind == "centering":
        stream = capture(_center_case(_center_mixins(name, legacy), name), 300, _center_extract)
        chain = _center_case(_center_mixins(name, A), name)._adapters()
        pairs, keys = (lambda out: _center_pairs(stream, out)), ("hyper",)
    else:
        ext = lambda s, st: {"scale": st.proposal_scale}
        stream = capture(_rwmh_case(legacy.DiagonalCovarianceAdaptation), 300, ext)
        ad = _ported_adapter(_rwmh_case(A.DiagonalCovarianceAdaptation),
                             A.DiagonalCovarianceAdaptation)
        pairs = lambda out: [{"written": (st.proposal_scale, o["scale"])}
                             for (st, _, _), o in zip(out, stream.out)]
        keys = ("written",)
    config.enable_x64(False)
    if chain is not None:
        out = _replay_chain(chain, Stream([to_f32(q) for q in stream.pre], [to_f32(r) for r in stream.raw],
                                          stream.out))
    else:
        out = replay(ad, stream, cast=to_f32)
    got = worst(pairs(out))
    assert all(got[k] <= 1e-5 for k in keys), got
    if kind == "centering":
        err = max(np.max(np.abs(np.asarray(st.coordinate, np.float64) - o["coordinate"]))
                  for (st, _), o in zip(out, stream.out))
        assert err <= 2e-5, err


# --- point 4: parallel tempering (the per-rung vmap and the ladder) ------------------------------ #

import contextlib                                                    # noqa: E402


@contextlib.contextmanager
def _legacy_pt():
    """Build with the frozen PT machinery (the K-host loop, the host-side ladder) patched in."""
    import mimcs.pt.sampler as S
    saved = (S.PerTemperatureAdaptation, S.PerTemperatureHostLoop, S.LadderAdaptation)
    S.PerTemperatureAdaptation = S.PerTemperatureHostLoop = legacy.PerTemperatureAdaptation
    S.LadderAdaptation = legacy.LadderAdaptation
    try:
        yield
    finally:
        S.PerTemperatureAdaptation, S.PerTemperatureHostLoop, S.LadderAdaptation = saved


def _pt_plain(adapt, *, model="gauss", extra=("step",), **kw):
    from mimcs.adaptation import RobbinsMonroStepSize
    from mimcs.pt import parallel_tempering
    from mimcs.testing import correlated_gaussian
    m = correlated_gaussian().model if model == "gauss" else _gauss4()
    extra = (RobbinsMonroStepSize,) if extra == ("step",) else extra
    return lambda: parallel_tempering(m, n_temperatures=kw.pop("K", 3), seed=4,
                                      adapt_mixins=adapt, extra_mixins=extra, **kw)


def _pt_cases():
    import sys as _sys
    _sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from _golden_stage1_capture import golden_cases
    from mimcs.adaptation import (HessianSoftnessAdaptation, LowRankAdaptation,
                                  MassMatrixAdaptation, ScoreMassAdaptation)
    from mimcs.hmc import LowRankQuadraticKinetic
    golden = golden_cases()
    return {
        "score": _pt_plain((ScoreMassAdaptation,), beta_min=0.3),
        "score_dense": _pt_plain((ScoreMassAdaptation,), metric="dense", beta_min=0.3),
        "geometric_lag": _pt_plain((ScoreMassAdaptation,), beta_min=0.3, mass_target="geometric",
                                   geometric_lag=3),
        "lowrank": _pt_plain((LowRankAdaptation,), model="gauss4", beta_min=0.3,
                             kinetics=[LowRankQuadraticKinetic(id="T", rank=1)],
                             lowrank_min_samples=20),
        "covariance": _pt_plain((MassMatrixAdaptation,), metric="dense", beta_min=0.3,
                                mass_min_samples=20),
        "beta_min_free": _pt_plain((ScoreMassAdaptation,), beta_min=0.3, adapt_beta_min=True),
        "fixed_ladder": _pt_plain((ScoreMassAdaptation,), beta_min=0.3, adapt_ladder=False),
        "joint": _pt_plain((ScoreMassAdaptation,), beta_min=0.3, selection="joint"),
        "per_rung_step": _pt_plain((ScoreMassAdaptation,), beta_min=0.3,
                                   per_temperature_step_size=True),
        "pt_blocks": golden["pt_blocks"][0],          # dense, low rank, learned metric, softness
        "pt_geo_labels": golden["pt_geo_labels"][0],  # labels per rung, geometric score mass
    }


def _pt_extract(s, st):
    # eigenvector-built leaves sign-free: GPU and CPU eigensolvers pick vector signs differently
    hosts = [getattr(h, "_astate", {}) for h in s._adapt_hosts]
    return {"params": _flat(_sign_fixed_params(st.ham_params)), "log_prob": np.ravel(st.log_prob),
            "grads": _flat(st.potential_grads), "step": np.ravel(st.step_size),
            # the rung hosts' adapter states, stacked over rungs: the vmapped adapter's layout
            "astate": {name: jax.tree.map(lambda *x: np.stack(x), *(h[name] for h in hosts))
                       for name in hosts[0]}}


def _pt_forced(stream, chain):
    """Teacher forcing for the per-temperature adapter: before iteration i, the reference's own
    per-rung adapter state after iteration i - 1 (none before the first step: both init alike)."""
    j = [a.name for a in chain].index("per_temperature")
    names = [ad.name for ad in chain[j].adapters]
    states = [None] + [{n: o["astate"][n] for n in names} for o in stream.out[:-1]]
    return {j: states}


def _pt_pairs(stream, out):
    return [{"params": (_flat(_sign_fixed_params(st.ham_params)), o["params"]),
             "log_prob": (np.ravel(st.log_prob), o["log_prob"]),
             "grads": (_flat(st.potential_grads), o["grads"]),
             "step": (np.ravel(st.step_size), o["step"])}
            for (st, _), o in zip(out, stream.out)]


def _pt_params_breakdown(stream, out, tol=1e-10) -> str:
    """Where a ``params`` mismatch sits: per ``ham_params`` leaf, the worst normwise rel over the
    run, and the first iteration past ``tol`` with each rung's rel and both values there (the
    reference is split back into leaves along the port's own tree)."""
    worst_of, first = {}, {}
    for i, ((st, _), o) in enumerate(zip(out, stream.out)):
        leaves, _ = jax.tree_util.tree_flatten_with_path(_sign_fixed_params(st.ham_params))
        ref, at = np.asarray(o["params"], np.float64), 0
        for path, x in leaves:
            name = jax.tree_util.keystr(path)
            x = np.asarray(x, np.float64)
            y = ref[at:at + x.size].reshape(x.shape)
            at += x.size
            r = rel(x, y)
            worst_of[name] = max(worst_of.get(name, 0.0), r)
            if r > tol and name not in first:
                rungs = [rel(x[k], y[k]) for k in range(x.shape[0])] if x.ndim else []
                first[name] = (i, rungs, x, y)
    lines = [f"{n}: worst {w:.3g}" for n, w in worst_of.items() if w > tol]
    for n, (i, rungs, x, y) in first.items():
        lines.append(f"{n}: first past tol at iteration {i}, per-rung rel "
                     f"{[f'{r:.3g}' for r in rungs]}\n  port {np.array2string(x, precision=5)}"
                     f"\n  ref  {np.array2string(y, precision=5)}")
    return "\n".join(lines)


def _pt_stream(case, n=150):
    build = _pt_cases()[case]
    with _legacy_pt():
        ref = build()
    assert any(c is legacy.PerTemperatureAdaptation for c in type(ref).__mro__)
    stream = capture(ref, n, _pt_extract)
    ported = build()
    assert any(a.name == "per_temperature" for a in ported._fused()), "not the vmapped path"
    # the adapters below termination, base-first: the order the legacy chain ran their work in
    return stream, [a for a in ported._adapters()]


@pytest.mark.parametrize("case", ["score", "score_dense", "geometric_lag", "lowrank",
                                  "covariance", "beta_min_free", "fixed_ladder", "joint",
                                  "per_rung_step", "pt_blocks", "pt_geo_labels"])
def test_pt_port_replays_the_host_loop_and_the_legacy_ladder(case, x64):
    """The per-rung vmap and the ladder adapter over the frozen PT machinery's stream: every rung's
    mass parameters (all blocks), the ladder, the reseeded caches and the step size.

    One step at a time on every backend: the per-temperature adapter is teacher-forced to the
    reference hosts' own state before each step. Open loop (the replay carrying its own iterate)
    only on the CPU, where the vmap is the per-rung loop bit for bit: elsewhere the batched kernels
    round differently, and an expansive iterate amplifies that --- `pt_blocks`'s hot-rung dense
    block under the Cholesky step takes 1e-12 to O(1) in ~120 iterations (GH200: past 1e-10 at
    iteration 40, 0.89 by 150; `writeups/adapter_ports_replay.md`)."""
    stream, chain = _pt_stream(case)
    force = _pt_forced(stream, chain)
    out = _replay_chain(chain, stream, force=force)
    got = worst(_pt_pairs(stream, out))
    assert max(got.values()) <= 1e-10, f"one step: {got}\n{_pt_params_breakdown(stream, out)}"
    if jax.default_backend() == "cpu":
        out = _replay_chain(chain, stream)
        got = worst(_pt_pairs(stream, out))
        assert max(got.values()) <= 1e-10, f"open loop: {got}\n{_pt_params_breakdown(stream, out)}"
        # the captured reference states are the replay's own: the forcing maps names and rungs
        # right (so it cannot pass by feeding the port something it ignores)
        j = next(iter(force))
        for i, ((_, a), o) in enumerate(zip(out, stream.out)):
            ref = {n: o["astate"][n] for n in a[j]}
            assert rel(_flat(a[j]), _flat(ref)) <= 1e-10, f"astate differs at iteration {i}"
    if case == "geometric_lag":
        acc = [np.asarray(r.diagnostics["swap_accepted"]) for r in stream.raw]
        assert sum(int(a.any()) for a in acc) >= 3, "no swaps: the replaced path is untested"
    # controls: a host adapter's constant, and (where it adapts) the ladder's
    pt = next(a for a in chain if a.name == "per_temperature")
    host = pt.adapters[0]
    attr = "kappa" if hasattr(host, "kappa") else "n0"
    setattr(host, attr, getattr(host, attr) + 0.01)
    control = worst(_pt_pairs(stream, _replay_chain(chain, stream, force=force)))
    setattr(host, attr, getattr(host, attr) - 0.01)
    assert control["params"] > 1e-6, control
    ladder = next(a for a in chain if a.name == "ladder")
    if ladder.active:
        ladder.kappa += 0.01
        control = worst(_pt_pairs(stream, _replay_chain(chain, stream, force=force)))
        ladder.kappa -= 0.01
        assert control["params"] > 1e-6 and control["log_prob"] > 1e-8, control


@pytest.mark.parametrize("prec", ["x64", "f32"])
def test_the_rung_vmap_is_the_per_rung_loop_bit_for_bit(prec, x64):
    """The vmapped per-rung adapter against the same adapters run one rung at a time (the host
    loop's arithmetic), on the golden's `pt_blocks` stream (a dense, a low-rank, a learned-metric
    and a Hessian-softness block): bitwise equal at x64 and at float32 alike --- the vmap changes
    nothing, so any float32 drift against the float64 reference is the adapters' own (TODO 37).

    **On the CPU backend only.** On a GPU, batched linear algebra is not the unbatched kernels run
    K times (and the eigensolver picks its own column signs), so the claim there is the replay's
    instead: the vmapped port against the frozen K-host loop to <= 1e-10 at x64, sign-fixed
    (`test_pt_port_replays_the_host_loop_and_the_legacy_ladder`)."""
    if jax.default_backend() != "cpu":
        pytest.skip("bitwise equality of batched and unbatched linear algebra holds on CPU only")
    from _replay import to_f32
    from mimcs.samplers.adapters import StepInfo
    build = _pt_cases()["pt_blocks"]
    with _legacy_pt():
        stream = capture(build(), 60, lambda s, st: {})
    config.enable_x64(prec == "x64")
    conv = (lambda x: x) if prec == "x64" else to_f32
    comp = next(a for a in build()._adapters() if a.name == "per_temperature")
    vstep, steps = jax.jit(comp.step), [jax.jit(ad.step) for ad in comp.adapters]
    r0 = conv(stream.raw[0])
    a_v = comp.init(r0)
    per0, sh0 = comp._rungs(r0)
    a_l = [[ad.init(comp._sub(jax.tree.map(lambda x: x[k], per0), sh0)) for ad in comp.adapters]
           for k in range(comp.K)]
    for p, r in zip(stream.pre, stream.raw):
        p, r = conv(p), conv(r)
        a_v, st_v, _ = vstep(a_v, r, StepInfo(pre=p, raw=r))
        per, sh = comp._rungs(r, p)
        for k in range(comp.K):
            sub = comp._sub(jax.tree.map(lambda x: x[k], per), sh)
            for j, step in enumerate(steps):
                a_l[k][j], sub, _ = step(a_l[k][j], sub, StepInfo(pre=None, raw=sub))
            want = jax.tree.leaves(sub.ham_params)
            got = jax.tree.leaves({kid: jax.tree.map(lambda x: x[k], v)
                                   for kid, v in st_v.ham_params.items() if kid != "__betas"})
            assert all(np.array_equal(np.asarray(g), np.asarray(w)) for g, w in zip(got, want))


@pytest.mark.parametrize("case", ["score", "geometric_lag", "lowrank", "covariance",
                                  "pt_geo_labels"])
def test_pt_port_at_float32_tracks_the_float64_reference(case, x64):
    """The PT chain at float32 against the float64 frozen machinery (300 iterations): the mass
    parameters, the ladder and the caches within 1e-5 (measured <= 1.5e-6). `pt_blocks` is not
    here: its hot rungs' dense score mass and learned metric amplify float32 rounding through their
    transient (TODO 37; not the port's --- the vmap is bitwise the per-rung loop)."""
    from _replay import to_f32
    stream, chain = _pt_stream(case, n=300)
    config.enable_x64(False)
    out = _replay_chain(chain, Stream([to_f32(q) for q in stream.pre],
                                      [to_f32(r) for r in stream.raw], stream.out))
    got = worst(_pt_pairs(stream, out))
    assert max(got.values()) <= 1e-5, got
