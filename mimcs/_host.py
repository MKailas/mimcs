"""Host copies of the kernel's output: one fetch per array per iteration, started together.

The sampler loop and its adaptation hooks read the kernel's output on the host every warmup
iteration --- every diagnostic, the sample and labels (the store, the termination history), the
total score (the score-mass blocks) --- and used to do it one ``np.array``/``np.asarray`` at a time.
On a GPU each of those is a separate blocking device->host copy, and every one of them runs while
the device sits idle (``tests/experiments/writeups/gpu_warmup_adaptation_proposal.md`` §2).

:class:`HostCache` is the snapshot that replaces them. A :class:`~mimcs.samplers.BaseSampler` holds
one and clears it at the start of every ``postprocess``; it then **prefetches** what the loop and
its mixins will read (``_host_prefetch``): ``copy_to_host_async`` on every array first, so all the
copies are in flight together, then one wait. Readers go through :func:`host_array`, which returns
the cached copy.

**Memoized by array identity, not by "this iteration's state".** A hook that re-expresses the
state (a chart re-centring writes a new ``coordinate`` and new ``potential_grads``) produces new
array objects, which simply miss and are fetched on demand; an array that is still the kernel's own
output hits. A cache entry keeps a reference to its array, so its ``id`` cannot be reused while the
entry lives.

**Values are bit-identical** to the per-array reads they replace: the copy is ``np.array(x)``, the
same call the store always made. It is an *owned* copy (``OWNDATA``) even on the CPU backend, where
``np.asarray`` of a JAX array is a zero-copy view that pins the device buffer (see
``BaseSampler.postprocess``), and it is marked **read-only**, because one copy is shared by every
reader of the iteration --- the store and the termination history hold the same sample row. (A
reader that wrote into the old ``np.asarray`` view would have failed on CPU too.)

Code that may run without a sampler loop --- a unit-test harness over a bare mixin, a PT rung host
--- gets the old behaviour from :func:`host_array` and :func:`total_score`: no cache, a plain copy.
"""

from __future__ import annotations

import jax
import numpy as np

__all__ = ["HostCache", "host_array", "total_score", "gather_host"]


def _owned(x) -> np.ndarray:
    h = np.array(x)
    h.flags.writeable = False
    return h


class HostCache:
    """Per-iteration host copies of device arrays, memoized by array identity."""

    __slots__ = ("_copies", "_sums")

    def __init__(self):
        self._copies: dict = {}      # id(array) -> (array, host copy)
        self._sums: dict = {}        # ids of a potential_grads dict's values -> (values, sum)

    def clear(self) -> None:
        self._copies.clear()
        self._sums.clear()

    def get(self, x) -> np.ndarray:
        """The host copy of ``x`` (cached for a JAX array; a plain copy of anything else)."""
        if not isinstance(x, jax.Array):
            return np.array(x)
        hit = self._copies.get(id(x))
        if hit is not None and hit[0] is x:
            return hit[1]
        h = _owned(x)
        self._copies[id(x)] = (x, h)
        return h

    def prefetch(self, arrays) -> None:
        """Start the device->host copy of every uncached JAX array in ``arrays``, then collect
        them: one wait for the lot instead of one per array."""
        todo = []
        for x in arrays:
            if isinstance(x, jax.Array):
                hit = self._copies.get(id(x))
                if hit is None or hit[0] is not x:
                    todo.append(x)
        for x in todo:
            try:
                x.copy_to_host_async()
            except Exception:                    # e.g. a deleted buffer: the get() below says so
                pass
        for x in todo:
            self.get(x)

    def total(self, grads: dict):
        """``sum(grads.values())`` --- the total potential gradient, in dict order, exactly as the
        readers computed it --- dispatched once per set of gradient arrays."""
        vals = tuple(grads.values())
        key = tuple(id(v) for v in vals)
        hit = self._sums.get(key)
        if hit is not None and all(a is b for a, b in zip(hit[0], vals)):
            return hit[1]
        s = sum(vals)
        self._sums[key] = (vals, s)
        return s


def _cache(owner):
    return getattr(owner, "_host_cache", None)


def host_array(owner, x) -> np.ndarray:
    """A host copy of ``x``: from ``owner``'s :class:`HostCache` if it has one, else a plain
    ``np.array`` copy (a harness or rung host with no sampler loop)."""
    cache = _cache(owner)
    return cache.get(x) if cache is not None else np.array(x)


def total_score(owner, state):
    """``sum(state.potential_grads.values())`` (the total *potential* gradient; the score is its
    negative), shared through ``owner``'s cache so every reader of an iteration gets the same
    device array --- and so the same host copy."""
    cache = _cache(owner)
    return cache.total(state.potential_grads) if cache is not None else sum(
        state.potential_grads.values())


def gather_host(kinetic, x: np.ndarray) -> np.ndarray:
    """A kinetic's block of the host array ``x``, in slice order: ``kinetic._gather`` on the host.
    (``_gather`` itself concatenates several slices with ``jnp.concatenate``, which would send a
    host array back to the device.)"""
    slices = kinetic.slices
    if slices is None:
        return x
    if len(slices) == 1:
        s, e = slices[0]
        return x[s:e]
    return np.concatenate([x[s:e] for s, e in slices])
