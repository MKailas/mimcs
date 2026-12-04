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
