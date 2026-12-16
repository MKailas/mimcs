"""The sampler loop, end to end, against golden runs.

``tests/_golden_stage1_capture.py`` first wrote ``tests/data/golden_stage1.npz`` on the unmodified
code (dev at v0.1.23), before the loop-level changes of the GPU warmup plan's Stage 1: the host
snapshot, the pipelined sampling store, the preallocated termination history, the PT stacked
transfers. All of those move data, not arithmetic, so every array must come back *bitwise* equal:
the draws,
labels, scores, derived quantities, every per-transition diagnostic, the adapted parameters every
25 iterations and at the end (dtype and weak type included), and the termination checks.

A legitimate change to the chain (a new default, a different update rule, an adapter port of
Stage 2 point 3) breaks this test by design; regenerate the golden on the new code, and say so in
the commit.
"""
import pathlib

import numpy as np
import pytest

from _golden_stage1_capture import golden_cases, run_case

GOLDEN = pathlib.Path(__file__).resolve().parent / "data" / "golden_stage1.npz"


@pytest.mark.parametrize("name", list(golden_cases()))
def test_the_loop_reproduces_the_golden_run_bit_for_bit(name):
    golden = np.load(GOLDEN)
    build, warmup, draws = golden_cases()[name]
    got = run_case(build, warmup, draws)
    want = {k.split("__", 1)[1]: golden[k] for k in golden.files if k.startswith(name + "__")}
    assert want, f"no golden arrays for {name}"
    assert sorted(got) == sorted(want), (sorted(set(got) ^ set(want)))
    for k, ref in want.items():
        v = got[k]
        assert v.dtype == ref.dtype and v.shape == ref.shape, (k, v.dtype, ref.dtype, v.shape,
                                                                ref.shape)
        assert np.array_equal(v, ref, equal_nan=True), (
            k, np.flatnonzero(~((v == ref) | (np.isnan(v) & np.isnan(ref))).ravel())[:5]
            if v.dtype.kind == "f" else "differs")
