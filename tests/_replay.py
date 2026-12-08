"""The open-loop replay oracle for ported adaptations (GPU warmup plan, Stage 2 point 3).

A ported mixin's :class:`~mimcs.samplers.adapters.Adapter` must compute what its legacy NumPy
mixin computed (``tests/_legacy_adaptation.py``) from the same kernel outputs. Closed loop the two
chains part company at the first rounding difference --- NUTS amplifies an ulp into a different
trajectory within tens of iterations --- so the comparison is made **open loop**:

1. :func:`capture` runs a *reference* sampler (built from the legacy mixin) and records, per warmup
   iteration, the kernel's input and raw output and whatever the test extracts from the adapted
   state (and from the reference's own iterates).
2. :func:`replay` feeds the very same recorded stream to the adapter's ``step``, jitted, without
   feedback: each step sees the recorded raw output, so a quantity the kernel passes through (the
   step size) arrives exactly as the reference saw it, and an adapter's own iterate (a mass, a
   metric's parameters) advances on its own.
3. :func:`worst` reports the largest **normwise** relative difference per quantity over the run.

The contract: at x64 every compared quantity agrees to <= 1e-10; a deliberately perturbed adapter
(one constant changed) must not, so the comparison cannot pass vacuously. At float32 the adapter
runs on the stream cast to float32 against the float64 reference and the drift is *reported*
(:func:`to_f32`): that is the precision change the port makes for a float32 user.
"""

from __future__ import annotations

import dataclasses

import jax
import numpy as np

from mimcs.samplers.adapters import StepInfo


@dataclasses.dataclass
class Stream:
    """One captured run: per warmup iteration the kernel's input (``None`` on a rung host), its
    raw output, and what ``extract`` read after the reference's hooks ran."""

    pre: list
    raw: list
    out: list

    def __len__(self):
        return len(self.raw)


def _host(tree):
    return jax.tree.map(np.array, jax.device_get(tree))


def capture(sampler, n: int, extract) -> Stream:
    """Run ``n`` warmup iterations of ``sampler``, recording the stream. ``extract(sampler, state)``
    returns a dict of what to compare, read after the postprocess chain."""
    pre, raw, out = [], [], []
    kern, post = sampler._kernel_jit, sampler.postprocess

    def kernel(state):
        pre.append(_host(state))
        r = kern(state)
        raw.append(_host(r))
        return r

    def postprocess(state):
        s = post(state)
        out.append(_host(extract(sampler, s)))
        return s

    sampler._kernel_jit, sampler.postprocess = kernel, postprocess
    try:
        sampler.warmup(n)
    finally:
        sampler._kernel_jit = kern
        del sampler.postprocess
    if not raw or len(raw) != len(out):
        # A reference whose adapters run fused never calls `_kernel_jit` (the program runs
        # instead), and the stream would silently come back empty.
        raise RuntimeError(f"capture recorded {len(raw)} kernel call(s) over {len(out)} "
                           f"postprocess call(s): is the reference running a fused program?")
    return Stream(pre, raw, out)


def capture_hosts(sampler, n: int, extract) -> list[Stream]:
    """The same for every PT rung host: what each host's postprocess chain was handed (its
    ``AdaptState``: the rung's slice plus ``start``/``end``/``replaced``) and what it returned."""
    streams = []
    for host in sampler._adapt_hosts:
        st = Stream([], [], [])
        orig = host._postprocess_hooks

        def wrapped(sub, orig=orig, st=st, host=host):
            st.pre.append(None)
            st.raw.append(_host(sub))
            r = orig(sub)
            st.out.append(_host(extract(host, r)))
            return r

        host._postprocess_hooks = wrapped
        streams.append(st)
    try:
        sampler.warmup(n)
    finally:
        for host in sampler._adapt_hosts:
            del host._postprocess_hooks
    return streams


def to_f32(tree):
    """The stream as a float32 run sees it: float64 -> float32, int64 -> int32."""
    def cast(x):
        x = np.asarray(x)
        if x.dtype == np.float64:
            return x.astype(np.float32)
        if x.dtype == np.int64:
            return x.astype(np.int32)
        return x
    return jax.tree.map(cast, tree)


def replay(adapter, stream: Stream, cast=None) -> list:
    """Run ``adapter`` open loop over ``stream``: ``[(state, a, records), ...]`` per iteration, on
    the host. The adaptation state is initialised from the first raw output (where a legacy mixin
    allocated on its first call)."""
    conv = cast or (lambda t: t)
    step = jax.jit(adapter.step)
    a = adapter.init(conv(stream.raw[0]))
    out = []
    for p, r in zip(stream.pre, stream.raw):
        p, r = conv(p), conv(r)
        a, st, rec = step(a, r, StepInfo(pre=p, raw=r))
        out.append(_host((st, a, rec)))
    return out


def rel(x, y) -> float:
    """Normwise relative difference ``max|x - y| / max|y|`` (elementwise ratios blow up where an
    entry is near zero and only rounding differs). Non-finite entries must match exactly."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.shape != y.shape:
        raise ValueError(f"shapes differ: {x.shape} vs {y.shape}")
    if not x.size:
        return 0.0
    fx, fy = np.isfinite(x), np.isfinite(y)
    if not np.array_equal(fx, fy) or not np.array_equal(x[~fx], y[~fy]):
        return np.inf
    if not fx.any():
        return 0.0
    d = np.max(np.abs(x[fx] - y[fy]))
    return float(d / max(np.max(np.abs(y[fy])), 1e-300))


def worst(pairs_per_iteration) -> dict:
    """``{quantity: worst rel over the run}`` from an iterable of ``{quantity: (port, ref)}``."""
    out: dict = {}
    for pairs in pairs_per_iteration:
        for k, (x, y) in pairs.items():
            out[k] = max(out.get(k, 0.0), rel(x, y))
    return out


def trajectory(pairs_per_iteration, key) -> np.ndarray:
    """One quantity's rel per iteration (a drift trajectory, e.g. at float32)."""
    return np.asarray([rel(*pairs[key]) for pairs in pairs_per_iteration])
