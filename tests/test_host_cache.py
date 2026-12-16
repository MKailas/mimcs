"""`mimcs._host`: the per-iteration host snapshot the sampler loop reads through.

What must hold: a copy is *owned* (never a view pinning a device buffer) and read-only; it is
memoized by array identity, so a hook that writes a new array (a re-charting, an adapted step
size) misses and gets its own copy rather than a stale one; the total gradient is summed once per
set of gradient arrays, in the order the readers summed it; and code with no sampler loop (a bare
mixin harness, a PT rung host) still gets a plain copy. The loop end to end is pinned bit for bit
by `tests/test_loop_golden.py`.
"""
import jax.numpy as jnp
import numpy as np
import pytest

from mimcs._host import HostCache, gather_host, host_array, total_score


def test_a_copy_is_owned_read_only_and_memoized_by_identity():
    c = HostCache()
    x = jnp.arange(5.0)
    h = c.get(x)
    assert h.flags.owndata and not h.flags.writeable
    assert np.array_equal(h, np.asarray(x)) and h.dtype == np.asarray(x).dtype
    assert c.get(x) is h                                   # memoized
    y = x + 0.0                                            # equal values, a different array
    assert c.get(y) is not h                               # ... so its own copy
    with pytest.raises(ValueError):
        h[0] = 1.0                                         # shared by every reader: read-only
    c.clear()
    assert c.get(x) is not h                               # a new iteration starts empty


def test_prefetch_fills_the_cache_and_skips_what_is_not_a_device_array():
    c = HostCache()
    a, b = jnp.ones(3), jnp.zeros((2, 2))
    c.prefetch([a, b, None, np.ones(2), 3.0])
    assert c._copies.keys() == {id(a), id(b)}
    ha = c.get(a)
    c.prefetch([a])                                        # already there: untouched
    assert c.get(a) is ha


def test_a_host_value_is_copied_not_cached():
    c = HostCache()
    v = np.ones(3)
    h = c.get(v)
    assert h is not v and np.array_equal(h, v) and not c._copies


def test_the_total_is_summed_once_per_set_of_gradients_in_dict_order():
    c = HostCache()
    g = {"a": jnp.asarray([1.0, 2.0]), "b": jnp.asarray([0.5, -1.0]), "c": jnp.asarray([3.0, 0.0])}
    t = c.total(g)
    assert c.total(g) is t                                 # the same device array again
    assert np.array_equal(np.asarray(t), np.asarray(sum(g.values())))
    g2 = dict(g, b=jnp.asarray([0.5, -1.0]))               # one array replaced: a miss
    assert c.total(g2) is not t


def test_without_a_loop_the_helpers_fall_back_to_plain_copies():
    class Bare:                                            # a mixin harness or a rung host
        pass

    class State:
        potential_grads = {"a": jnp.ones(2), "b": jnp.ones(2)}

    x = jnp.arange(3.0)
    h = host_array(Bare(), x)
    assert h.flags.owndata and h.flags.writeable and np.array_equal(h, np.asarray(x))
    assert np.array_equal(np.asarray(total_score(Bare(), State())), [2.0, 2.0])


def test_the_host_gather_matches_the_kinetics_own():
    class K:
        slices = [(0, 2), (5, 7)]

        def _gather(self, x):
            return jnp.concatenate([x[s:e] for s, e in self.slices])

    x = np.arange(8.0, dtype=np.float32)
    k = K()
    assert np.array_equal(gather_host(k, x), np.asarray(k._gather(jnp.asarray(x))))
    assert gather_host(type("W", (), {"slices": None})(), x) is x
    k.slices = [(3, 6)]
    assert np.shares_memory(gather_host(k, x), x)          # one slice: a view, no copy


# --- the pipelined sampling store ------------------------------------------------------------- #

def _gauss_sampler(seed=0, **kw):
    from mimcs.model import EuclideanParameter, Model
    from mimcs.testing import nuts
    m = Model([EuclideanParameter("x", (3,))], {"lp": lambda p: -0.5 * jnp.sum(p["x"] ** 2)})
    return nuts(**kw)(m, seed)


#: the loop paths: windows of the fused program (``_window_jit``, the default), the per-iteration
#: loop with every adaptation fused into one compiled program (``_program_jit``), and the plain
#: kernel with the adapters in-chain (``fuse_adapters=False``; ``_kernel_jit``)
PATHS = {"window": dict(window_size=4), "fused": dict(window_size=1),
         "kernel": dict(fuse_adapters=False)}


def _transition_jit(s, path):
    return {"window": s._window, "fused": s._program}.get(path, lambda: s._kernel_jit)()


#: where each path's compiled call lives on the sampler
_ATTR = {"window": "_window_jit", "fused": "_program_jit", "kernel": "_kernel_jit"}


def test_sampling_commits_each_record_one_step_late_and_completes_the_store():
    """Inside `sample()` a transition's record is committed only after the next kernel has been
    dispatched, so the host copies overlap device work; the store must be complete (and in order)
    when `sample()` returns, and nothing may be left pending. (The per-iteration loop's mechanism:
    a window commits its records together, after it returns.)"""
    s = _gauss_sampler(window_size=1)
    s.warmup(50)
    seen = []
    commit = s._commit_record

    def spy(record):
        seen.append((len(s._samples), s._pipeline))
        commit(record)
    s._commit_record = spy
    s.sample(20)
    assert len(s._samples) == 20 and s._pending is None and not s._pipeline
    assert [n for n, _ in seen] == list(range(20))
    assert all(p for _, p in seen[:-1]) and not seen[-1][1]   # the last one in the finally
    assert len(s._diag_phase) == 70 and all(len(v) == 70 for v in s._diag.values())


@pytest.mark.parametrize("path", list(PATHS))
def test_an_error_inside_sample_still_leaves_a_consistent_store(path):
    """The failing call is the 6th iteration's, or (windows of 4) the 2nd window's: everything
    before it is stored, nothing of it."""
    s = _gauss_sampler(**PATHS[path])
    s.warmup(20)
    attr = _ATTR[path]
    kernel, calls = getattr(s, attr), []
    assert kernel is not None
    fail_at, kept = (2, 4) if path == "window" else (6, 5)

    def failing(*args):
        calls.append(1)
        if len(calls) == fail_at:
            raise RuntimeError("boom")
        return kernel(*args)
    setattr(s, attr, failing)
    with pytest.raises(RuntimeError, match="boom"):
        s.sample(10)
    assert len(s._samples) == kept and s._pending is None and not s._pipeline
    assert len(s._diag_phase) == 20 + kept
    assert all(len(v) == 20 + kept for v in s._diag.values())
    setattr(s, attr, kernel)
    s.sample(5)                                               # and it carries on normally
    assert len(s._samples) == kept + 5


# --- compile() --------------------------------------------------------------------------------- #

@pytest.mark.parametrize("path", list(PATHS))
def test_compile_warms_the_kernel_and_changes_nothing(path):
    """`compile()` runs the kernel (or, fused, the program) once and throws the result away:
    afterwards the loop must not compile it again, and the chain must be bit-identical to one
    without the call."""
    a, b = _gauss_sampler(seed=3, **PATHS[path]), _gauss_sampler(seed=3, **PATHS[path])
    assert bool(a._fused()) == (path != "kernel") and a._windowed() == (path == "window")
    state = a.state
    assert a.compile() is a
    assert a.state is state                                   # nothing moved
    n = _transition_jit(a, path)._cache_size()
    assert n >= 1
    for s in (a, b):
        s.warmup(30)
        s.sample(20)
    assert _transition_jit(a, path)._cache_size() == n        # no compile inside the loop
    assert np.array_equal(a.get_samples_flat(), b.get_samples_flat())
    assert all(np.array_equal(a.diagnostics("all")[k], b.diagnostics("all")[k])
               for k in b.diagnostics("all"))


def test_compile_covers_a_kernel_whose_first_transition_changes_the_state_signature():
    """A kernel whose first transition changes the state's signature makes the loop call it with
    two; `compile()` compiles both. No library kernel does this any more (a Gibbs-only sampler's
    ``log_prob`` went ``()`` -> ``(1,)`` until the sweep's value was stored in the state's shape),
    so the case is rebuilt here with that old store."""
    from mimcs.model import IntegerParameter, Model
    from mimcs.samplers import StaticContinuous, SystematicScanMetropolisWithinGibbs, \
        make_sampler_class

    class Reshaping(StaticContinuous):
        def _after_discrete(self, state, log_prob):
            return state._replace(log_prob=log_prob)         # (1,) over the scalar

    w = jnp.asarray([1.3, -0.7, 2.1])
    m = Model([], {"p": lambda v: jnp.dot(w, v["z"].astype(float))},
              discrete_parameters=[IntegerParameter("z", (3,), lower=0, upper=1)])
    s = make_sampler_class(SystematicScanMetropolisWithinGibbs, Reshaping)(
        m, m.default_sample(), seed=0)
    s.compile()
    n = s._kernel_jit._cache_size()
    assert n == 2                                            # both signatures, ahead of the loop
    s.warmup(10)
    s.sample(10)
    assert s._kernel_jit._cache_size() == n


def test_a_fused_warmup_iteration_reads_the_host_in_one_wait(monkeypatch):
    """With the adapters fused, the hooks above them (termination) and the record read the
    *adapted* state, whose buffers the program returns separately from the raw ones. The one
    prefetch must therefore be of the adapted state's reads: then each warmup iteration copies to
    the host in exactly one batch, and nothing blocks on a copy of its own afterwards. (Prefetching
    the raw state instead cost three waits an iteration: the wasted raw batch, termination's sample
    on its own, and the record's diagnostics, step size and adapter records as a second batch.)"""
    import mimcs._host as H
    from mimcs.factory import default_spec
    from mimcs.testing import correlated_gaussian
    spec = default_spec(correlated_gaussian().model)        # classifier termination on top
    s = spec.build(seed=0, window_size=1)                   # the per-iteration loop's reads
    assert s._fused() and spec.terminate == "classifier"
    s.warmup(3)                                             # compile outside the count
    counts = {"batches": 0, "lone": 0}
    inside = [False]
    owned, prefetch = H._owned, H.HostCache.prefetch

    def counting_owned(x):
        if not inside[0]:
            counts["lone"] += 1
        return owned(x)

    def counting_prefetch(self, arrays):
        before = len(self._copies)
        inside[0] = True
        try:
            prefetch(self, arrays)
        finally:
            inside[0] = False
        counts["batches"] += len(self._copies) > before

    monkeypatch.setattr(H, "_owned", counting_owned)
    monkeypatch.setattr(H.HostCache, "prefetch", counting_prefetch)
    s.warmup(20)
    assert counts == {"batches": 20, "lone": 0}, counts
