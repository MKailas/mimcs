"""Capture golden end-to-end runs from the CURRENT code, the loop's bit-identity guard.

First run on ``dev`` *before* the Stage 1 loop changes of the GPU warmup plan (host snapshot,
pipelined sampling store, preallocated termination history, PT stacked transfers, ``compile()``):
the resulting ``tests/data/golden_stage1.npz`` is what lets ``tests/test_loop_golden.py`` assert that
a change left the chain --- draws, labels, scores, derived quantities, every per-transition
diagnostic, the adapted parameters along the way and at the end, the termination checks ---
exactly as it was. Rerun only where the chain changes *legitimately*, saying so in the commit:
each adapter port of Stage 2 point 3 (its arithmetic moves from NumPy float64 to XLA in the run's
own precision) regenerated it, its correctness being the replay oracle's job
(``tests/test_port_replay.py``).

    python tests/_golden_stage1_capture.py

The cases are small but cover the loop's consumers: the factory default (classifier termination
with three checks, step size, diagonal and dense score mass), a learned metric, a low-rank block,
the geometric (spread-tracker) mass target with a shaped metric, Gibbs labels (three-valued, so the
marginal adaptation is live), generated quantities with saved gradients, a centred chart, and
parallel tempering with per-rung hosts (score, dense, low-rank, learned-metric and Hessian-softness
blocks; geometric mass with labels). float32, the default.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

OUT = pathlib.Path(__file__).resolve().parent / "data" / "golden_stage1.npz"
EVERY = 25          # warmup/sampling iterations between snapshots of the adapted parameters


def _models():
    import jax.numpy as jnp
    from mimcs.model import EuclideanParameter, IntegerParameter, Model, PositiveParameter
    from mimcs.model import GeneratedQuantities

    def multi():
        """A funnel block (x | v), a correlated pair block (a) and a badly scaled one (b)."""
        rng = np.random.default_rng(0)
        q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        prec = jnp.asarray(q @ np.diag([0.3, 1.0, 4.0, 12.0]) @ q.T, float)
        scales = jnp.asarray([0.2, 0.5, 1.0, 3.0, 8.0], float)

        def lp(p):
            v, x, a, b = p["v"], p["x"], p["a"], p["b"]
            return (-0.5 * v ** 2 / 1.5 ** 2
                    - 0.5 * jnp.sum(x ** 2) * jnp.exp(-v) - 0.5 * x.shape[0] * v
                    - 0.5 * a @ prec @ a
                    - 0.5 * jnp.sum((b / scales) ** 2))
        return Model([EuclideanParameter("v"), EuclideanParameter("x", (6,)),
                      EuclideanParameter("a", (4,)), EuclideanParameter("b", (5,))], {"lp": lp})

    def mixture(k=3, per=6):
        rng = np.random.default_rng(0)
        y = np.concatenate([rng.normal(3.0 * (j - (k - 1) / 2), 1.0, per) for j in range(k)])

        def lp(v):
            return -0.5 * jnp.sum((y - v["mu"][v["z"]]) ** 2) - 0.5 * jnp.sum(v["mu"] ** 2)

        return Model([EuclideanParameter("mu", (k,))], {"p": lp},
                     discrete_parameters=[IntegerParameter("z", (k * per,), lower=0,
                                                           upper=k - 1)])

    def generated():
        import jax

        def fn(v, key):
            return {"x_sum": jnp.sum(v["x"]), "x_sq": v["x"] ** 2,
                    "big": (v["s"] > 1.0).astype(jnp.int32),
                    "noise": jax.random.normal(key, (3,)), "count": jax.random.poisson(key, 4.0)}
        gq = GeneratedQuantities(fn, {"x_sum": "transformed", "x_sq": "transformed",
                                      "big": "generated", "noise": "generated",
                                      "count": "generated"}, rng=True)
        return Model([EuclideanParameter("x", (2,)), PositiveParameter("s")],
                     {"lp": lambda d: -0.5 * jnp.sum(d["x"] ** 2) - d["s"]}, generated=gq)

    def centered():
        mean = jnp.asarray([5.0, -3.0, 10.0])
        prec = jnp.asarray(np.linalg.inv([[2.0, 0.8, 0.1], [0.8, 1.0, 0.0], [0.1, 0.0, 0.5]]))

        def lp(p):
            d = p["x"] - mean
            return -0.5 * d @ prec @ d
        return Model([EuclideanParameter("x", (3,), centered=True)], {"lp": lp})

    return dict(multi=multi, mixture=mixture, generated=generated, centered=centered)


def golden_cases():
    """``{name: (build, warmup, draws)}`` --- shared with the test, so both run the same."""
    from mimcs.factory import analyze
    from mimcs.hmc import Exp

    M = _models()

    def spec_for(model, blocks=None, **fields):
        spec = analyze(model, blocks=blocks) if blocks else analyze(model)
        spec.position_init = "uniform"          # cheap and pinned (DADVI is the default now)
        for k, v in fields.items():
            setattr(spec, k, v)
        return spec

    def kinds(spec, table):
        for b in spec.blocks:
            if tuple(b.names) in table:
                b.kind, b.params = table[tuple(b.names)]
        return spec

    MULTI = {("x",): ("learned_metric", {"metric": Exp("v")}), ("a",): ("dense", {}),
             ("b",): ("lowrank", {"rank": 2})}
    SHAPED = {("x",): ("learned_metric", {"metric": Exp("v"), "shape": "dense"}),
              ("a",): ("dense", {})}
    PT_MULTI = {("v",): ("riemannian", {}), **MULTI}

    def factory_blocks():
        return kinds(spec_for(M["multi"](), ["v", "x", "a", "b"]), MULTI).build(seed=3)

    def geometric_shaped():
        return kinds(spec_for(M["multi"](), ["v", "x", "a", "b"], mass_adapt="geometric"),
                     SHAPED).build(seed=4)

    def gibbs3():
        return spec_for(M["mixture"]()).build(seed=1)

    def generated():
        return spec_for(M["generated"]()).build(seed=2)

    def centering():
        return spec_for(M["centered"](), centering=True).build(seed=5)

    def pt_blocks():
        spec = kinds(spec_for(M["multi"](), ["v", "x", "a", "b"]), PT_MULTI)
        spec.base, spec.tempering_params = "pt_nuts", {"n_temperatures": 3}
        return spec.build(seed=6)

    def pt_geo_labels():
        spec = spec_for(M["mixture"](), mass_adapt="geometric")
        spec.base, spec.tempering_params = "pt_nuts", {"n_temperatures": 3}
        return spec.build(seed=7)

    return {
        "factory_blocks": (factory_blocks, 700, 100),
        "geometric_shaped": (geometric_shaped, 400, 100),
        "gibbs3": (gibbs3, 400, 100),
        "generated": (generated, 300, 150),
        "centering": (centering, 300, 100),
        "pt_blocks": (pt_blocks, 120, 30),
        "pt_geo_labels": (pt_geo_labels, 300, 60),
    }


def _flat(tree):
    import jax
    leaves = [np.asarray(x) for x in jax.tree.leaves(tree)]
    return np.concatenate([x.ravel().astype(np.float64) for x in leaves]) if leaves else np.zeros(0)


def run_case(build, warmup, draws) -> dict:
    """Build, initialize, warm up and sample, snapshotting the adapted parameters every EVERY
    iterations (through an instance wrapper of ``postprocess``, which changes nothing)."""
    import jax
    s = build()
    s.initialize()
    traj = []
    post = s.postprocess

    def recording(state):
        out = post(state)
        if s._iteration % EVERY == 0:
            traj.append(np.concatenate([_flat(getattr(out, "ham_params", {})),
                                        _flat(getattr(out, "step_size", None))]))
        return out
    s.postprocess = recording
    s.warmup(warmup)
    s.sample(draws)

    out = {f"diag_{k}": np.asarray(v) for k, v in s.diagnostics("all").items()}
    out["diag_phase"] = np.asarray(s._diag_phase)
    out["samples"] = np.asarray(s.get_samples_flat())
    if s.model.discrete_dim:
        out["discrete"] = np.asarray(s.get_discrete_flat())
    g = s.get_gradients()
    if g is not None and np.size(g):
        out["gradients"] = np.asarray(g)
    if getattr(s, "_save_generated", False):
        fl, it = s.get_generated_flat()
        out["gen_float"], out["gen_int"] = np.asarray(fl), np.asarray(it)
    out["traj"] = np.stack(traj)
    st = s.state
    for name in ("sample", "discrete", "coordinate", "step_size", "log_prob"):
        if getattr(st, name, None) is not None:
            out[f"state_{name}"] = np.asarray(getattr(st, name))
    leaves = jax.tree.leaves(getattr(st, "ham_params", {}))
    for i, x in enumerate(leaves):
        out[f"ham_{i:03d}"] = np.asarray(x)
    out["ham_weak"] = np.asarray([bool(getattr(x, "weak_type", False)) for x in leaves])
    if hasattr(s, "warmup_mixing_stats"):
        out["mixing_stats"] = np.asarray(s.warmup_mixing_stats(), float)
    return out


def main():
    import time
    out = {}
    for name, (build, w, n) in golden_cases().items():
        t = time.perf_counter()
        for k, v in run_case(build, w, n).items():
            out[f"{name}__{k}"] = v
        print(f"  {name:18s} {time.perf_counter() - t:6.1f} s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    print(f"wrote {OUT} ({len(out)} arrays, {OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
