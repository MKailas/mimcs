"""Adaptation as pure JAX: the :class:`Adapter` protocol and the shim that runs it beside legacy
mixins (``docs/design/02``, "Adapters and the legacy shim").

A *legacy* adaptation mixin works on the host: its ``_postprocess_hooks`` reads the kernel's output,
keeps its estimates on ``self`` and writes the adapted parameters back into the state. On a GPU
every such read idles the device (``tests/experiments/writeups/gpu_warmup_adaptation_proposal.md``).
A *ported* mixin instead supplies an :class:`Adapter`: pure functions over an adaptation-state
pytree kept **beside** the sampler state (``owner._astate[name]``), which the loop can run inside
the kernel's own compiled program. Every mixin can be ported on its own; until then the two kinds
coexist, and this module keeps their work in exactly the order the cooperative chain gives today.

**Declaring an adapter.** Decorate the mixin with :func:`adapter_mixin`, passing
``make(owner) -> Adapter``. The decorator writes the mixin's three cooperative hooks
(``_adapters``, ``_postprocess_hooks``, ``_finalize_hooks``); the mixin keeps every other hook
(``_init_hooks``, ``should_stop``, ``_warmup_end_hooks`` reporting, accessors) as ordinary Python.

**Two ways an adapter runs, both exact in order.** Postprocess work runs deepest-first: every hook
calls ``super()`` first. An adapter whose class has no legacy postprocess hook *below* it in the
MRO does its work before every legacy hook, so it can run inside the compiled program (*fused*;
:class:`~mimcs.samplers.BaseSampler` substitutes its result at the bottom of the chain). Any other
adapter runs *in-chain*: one cached jit of its ``step``, called at its own class's position in the
chain, after whatever legacy work lies below it --- which is what keeps a legacy re-charting hook
(centering) ahead of a ported mass that reads the re-charted score. ``fuse_adapters=False`` runs
every adapter in-chain (a debugging and oracle switch). A PT rung host
(:mod:`mimcs.pt.adaptation`) runs adapters in-chain only.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import numpy as np

from ._phase import Phase

__all__ = ["Adapter", "StepInfo", "adapter_mixin", "AdapterRunner"]


class StepInfo(NamedTuple):
    """What an adapter's ``step`` may read besides the current state.

    ``pre`` is the state handed to the kernel (``None`` where there is none: a rung host, or a
    ``postprocess`` called by hand); ``raw`` is the kernel's own output, before any adaptation
    changed it --- what a legacy hook reads before calling ``super()``."""

    pre: Any
    raw: Any


class Adapter:
    """One mixin's adaptation as pure functions. Static configuration is captured when the mixin's
    ``make(owner)`` builds it; everything that changes lives in the adaptation state ``a``.

    * ``init(state) -> a``: the adaptation state, from the state of the first warmup iteration
      (where a legacy mixin allocated on its first call). Its pytree structure, shapes and dtypes
      must not change afterwards: the loop checks once, with ``jax.eval_shape``.
    * ``step(a, state, info) -> (a, state, records)``: one warmup iteration, pure and jit-able.
      ``records`` is a dict of per-iteration arrays the loop keeps
      (:meth:`AdapterRunner.adaptation_records`); its structure must not change either.
    * ``finalize(a, state) -> state``: the warmup -> sampling transition (e.g. freeze an EMA).
    """

    name: str = ""

    def init(self, state):
        raise NotImplementedError

    def step(self, a, state, info: StepInfo):
        raise NotImplementedError

    def finalize(self, a, state):
        return state


#: adapter-mixin class -> ``make(owner) -> Adapter``
_FACTORIES: dict = {}
_OWN_HOOKS = ("_adapters", "_postprocess_hooks", "_finalize_hooks")


def adapter_mixin(make):
    """Class decorator: the mixin's adaptation is the :class:`Adapter` ``make(owner)`` returns.

    Writes the mixin's ``_adapters``, ``_postprocess_hooks`` and ``_finalize_hooks``, each calling
    ``super()`` first like every other hook, and marks them so the loop can tell them from a legacy
    hook. A class that defines one of the three itself is refused: its work would be invisible to
    the loop's ordering rule."""

    def deco(cls):
        clash = [h for h in _OWN_HOOKS if h in vars(cls)]
        if clash:
            raise TypeError(f"{cls.__name__} is an adapter mixin and defines {clash} itself; the "
                            f"decorator writes those hooks (put Python-side work in other hooks)")
        _FACTORIES[cls] = make

        def _adapters(self):
            return super(cls, self)._adapters() + [self._adapter_of(cls)]

        def _postprocess_hooks(self, state):
            return self._adapter_in_chain(cls, super(cls, self)._postprocess_hooks(state))

        def _finalize_hooks(self, state):
            return self._adapter_finalize(cls, super(cls, self)._finalize_hooks(state))

        for f in (_adapters, _postprocess_hooks, _finalize_hooks):
            f._mimcs_adapter = True
            f.__qualname__ = f"{cls.__qualname__}.{f.__name__}"
            setattr(cls, f.__name__, f)
        return cls

    return deco


def is_adapter_hook(fn) -> bool:
    return bool(getattr(fn, "_mimcs_adapter", False))


def _avals(tree):
    """Structure, shapes, dtypes and weak types, as ``jax.jit`` sees them."""
    return jax.tree.map(lambda x: (x.shape, x.dtype, x.weak_type),
                        jax.eval_shape(lambda t: t, tree)), jax.tree.structure(tree)


class _Rows:
    """Rows of one record: a preallocated ``(capacity, *row_shape)`` buffer that doubles when full
    (:class:`~mimcs.adaptation.termination._RowStore`'s scheme, for rows of any shape). Takes a
    batch of rows at a time, so a window's records append in one copy."""

    __slots__ = ("_buf", "_n")

    def __init__(self):
        self._buf, self._n = None, 0

    def __len__(self) -> int:
        return self._n

    def append(self, rows) -> None:
        rows = np.asarray(rows)
        m = rows.shape[0]
        if self._buf is None:
            self._buf = np.empty((max(m, 64),) + rows.shape[1:], rows.dtype)
        if self._n + m > len(self._buf):
            buf = np.empty((max(self._n + m, 2 * len(self._buf)),) + self._buf.shape[1:],
                           self._buf.dtype)
            buf[:self._n] = self._buf[:self._n]
            self._buf = buf
        self._buf[self._n:self._n + m] = rows
        self._n += m

    def view(self) -> np.ndarray:
        return self._buf[:self._n] if self._buf is not None else np.empty((0,))


class AdapterRunner:
    """What runs :class:`Adapter` s: the adaptation-state dict, the in-chain runner, the adapter
    finalize and the records. Mixed into :class:`~mimcs.samplers.BaseSampler` and the PT rung host;
    everything here is created lazily, so a host built without ``BaseSampler.__init__`` works too."""

    # --- the cooperative chain's terminal ---

    def _adapters(self) -> list:
        """Every adapter, base-first --- the order their work runs in. Terminal: none."""
        return []

    # --- bookkeeping ---

    def _adapter_of(self, cls) -> Adapter:
        objs = self.__dict__.setdefault("_adapter_objs", {})
        ad = objs.get(cls)
        if ad is None:
            ad = _FACTORIES[cls](self)
            if not ad.name:
                raise ValueError(f"{cls.__name__}'s adapter has no name")
            if any(o.name == ad.name for o in objs.values()):
                raise ValueError(f"two adapters are named {ad.name!r}; names key the adaptation "
                                 f"state and must be unique")
            objs[cls] = ad
        return ad

    def _adapter_astate(self) -> dict:
        return self.__dict__.setdefault("_astate", {})

    def _adapter_jit(self, ad: Adapter, kind: str):
        jits = self.__dict__.setdefault("_adapter_jits", {})
        key = (ad.name, kind)
        fn = jits.get(key)
        if fn is None:
            fn = jits[key] = jax.jit(getattr(ad, kind))
        return fn

    def _adapter_mode(self, cls) -> str:
        """``"fused"`` or ``"in_chain"`` for ``cls``'s adapter. Here: always in-chain (a host, or a
        sampler with no compiled program for adapters)."""
        return "in_chain"

    def _adapter_state_for(self, ad: Adapter, state):
        """The adapter's state, created on first use from ``state``, with the one-time check that
        ``step`` keeps every signature (a changing one would recompile every iteration)."""
        astate = self._adapter_astate()
        a = astate.get(ad.name)
        if a is None:
            a = ad.init(state)
            out_a, out_s, rec = jax.eval_shape(ad.step, a, state, StepInfo(pre=state, raw=state))
            if _avals(out_a) != _avals(a):
                raise ValueError(f"adapter {ad.name!r}: step() changes its adaptation state's "
                                 f"structure, shapes or dtypes (init {_avals(a)}, step {_avals(out_a)})")
            if _avals(out_s) != _avals(state):
                raise ValueError(f"adapter {ad.name!r}: step() changes the sampler state's "
                                 f"structure, shapes or dtypes, which would recompile the kernel")
            astate[ad.name] = a
        return a

    def _step_info(self, state) -> StepInfo:
        """The driver's view of this iteration: the kernel's input and raw output, when the chain
        was entered by the loop with that output; otherwise (a rung host, a hand-called hook) no
        ``pre`` and the state as it reaches the adapter."""
        entry = self.__dict__.get("_chain_entry")
        ctx = self.__dict__.get("_step_ctx")
        if entry is None:
            return StepInfo(pre=None, raw=state)
        pre = ctx.pre if ctx is not None and ctx.raw is entry else None
        return StepInfo(pre=pre, raw=entry)

    # --- running ---

    def _adapter_in_chain(self, cls, state):
        """``cls``'s adapter at ``cls``'s own place in the postprocess chain (warmup only; a no-op
        for a fused adapter, whose work the program already did)."""
        if self._phase is not Phase.WARMUP or self._adapter_mode(cls) == "fused":
            return state
        ad = self._adapter_of(cls)
        a = self._adapter_state_for(ad, state)
        a, state, rec = self._adapter_jit(ad, "step")(a, state, self._step_info(state))
        self._adapter_astate()[ad.name] = a
        self._stash_adapter_records(ad.name, rec)
        return state

    def _adapter_finalize(self, cls, state):
        """``cls``'s adapter's ``finalize`` (one jitted call), if it has adapted at all."""
        ad = self._adapter_of(cls)
        a = self._adapter_astate().get(ad.name)
        if a is None:
            return state
        return self._adapter_jit(ad, "finalize")(a, state)

    # --- records ---

    def _stash_adapter_records(self, name: str, rec: dict, rows: int = 1) -> None:
        """Keep one iteration's (or ``rows`` iterations') records. Here: stored at once, a plain
        host copy; :class:`~mimcs.samplers.BaseSampler` defers them to its record commit."""
        self._store_adapter_records(name, jax.device_get(rec), rows)

    def _store_adapter_records(self, name: str, rec: dict, rows: int = 1) -> None:
        store = self.__dict__.setdefault("_adapter_rows", {}).setdefault(name, {})
        for k, v in rec.items():
            v = np.asarray(v)
            store.setdefault(k, _Rows()).append(v[None] if rows == 1 else v)

    def adaptation_records(self, name: str) -> dict:
        """The per-iteration records adapter ``name`` returned over warmup, as
        ``{key: (n_iterations, ...)}`` arrays (owned views of the store)."""
        store = self.__dict__.get("_adapter_rows", {}).get(name)
        if store is None:
            return {}
        return {k: r.view() for k, r in store.items()}

    def adaptation_state(self, name: str):
        """Adapter ``name``'s current adaptation state, copied to the host (``None`` before its
        first warmup iteration)."""
        a = self._adapter_astate().get(name)
        return None if a is None else jax.device_get(a)
