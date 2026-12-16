"""Per-temperature adaptation: the K adaptation-only samplers.

Implements the adaptation section of ``docs/design/13_parallel_tempering.md``. The existing
adaptation mixins cannot run on the product state directly --- ``MassMatrixAdaptation`` gathers
``state.coordinate`` through each kinetic's slices and writes a mass of that shape, but a product
kinetic's parameters carry a leading temperature axis, so the shapes disagree. Rather than
reimplement adaptation over the product layout, PT keeps **one host per temperature**: each holds
that temperature's own coordinate and its own mass, runs the ordinary mixins on it, and PT stacks
the results back into the product state.

**Only the mass is adapted per temperature; the step size stays global by default.** Under joint
selection that is forced --- the product chain accepts as one, so there is a single acceptance
signal and nothing to drive K different steps. Under per-temperature selection each rung *does*
have its own signal, and ``parallel_tempering(..., per_temperature_step_size=True)`` will use it;
it is off by default because it is measured to inflate the step until a funnel's neck cannot be
integrated (doc 13). Either way the split is a reasonable one: a hot chain's target is wider, and
*width is exactly what a mass matrix absorbs* --- temperature ``k``'s adapted mass captures its own
scale, after which one shared step size suits them all.

The host is deliberately not a full sampler: the mixins are only ever asked for their adapters
(and, on the fallback loop, their ``_postprocess_hooks`` / ``_finalize_hooks``), never for a kernel,
RNG or draws.

**One vmap over the rungs** (GPU warmup plan, point 4). When every per-temperature mixin is an
:class:`~mimcs.samplers.adapters.Adapter` --- every in-tree one is --- :class:`PerTemperatureAdaptation`
is itself an adapter: it builds each rung's view of the product state in-graph (its coordinate,
gradients, mass parameters, labels, beta and its own pre-swap move) and runs host 0's adapters
under one ``jax.vmap`` over the rungs, inside the kernel's compiled program. The hosts stay, as
read-only views of their rung's slice (accessors, end-of-warmup reports). A mixin that still has a
legacy hook falls back to :class:`PerTemperatureHostLoop`, the K-host loop.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._host import host_array
from .._logging import get_logger
from ..hmc.state import HamiltonianContext
from ..samplers.adapters import Adapter, AdapterRunner, StepInfo, adapter_mixin, is_adapter_hook
from ..samplers.base import Phase
from .ladder import BETAS_KEY
from .swaps import apply_swaps

log = get_logger(__name__)


class AdaptState(NamedTuple):
    """The slice of state one temperature's adaptation sees.

    ``potential_grads`` is what lets the *score*-based adaptations run per temperature ---
    ``ScoreMassAdaptation`` (the factory's default), ``LowRankAdaptation`` and the metric
    adaptations all read it. Row ``k`` of a tempered potential's gradient is
    ``beta_k * grad(V_k)``, i.e. the score of that rung's own target ``pi^beta_k``, which is
    exactly what its mass should be fitted to.
    """

    coordinate: Array
    ham_params: dict
    step_size: Array
    potential_grads: dict = {}
    diagnostics: dict = {}
    #: this rung's own labels, ``(n_discrete,)``, or ``None`` for a continuous model. A learned
    #: metric may condition on the discrete parameters (doc 14), and without this the tempered
    #: adaptation would fit against no labels at all --- producing a perfectly plausible metric
    #: that is not the one the sampler evaluates. The *integration* path already slices labels per
    #: lane (``ProductKinetic._lanes``); this is the adaptation half of the same story.
    discrete: Array | None = None
    #: the charts (shared by every rung) and this rung's inverse temperature --- what an adaptation
    #: that *evaluates the target* needs to build the rung's context. The Hessian metric's softness
    #: adaptation reads the block spectrum of ``pi^beta_k`` at the rung's coordinate; without these
    #: it would have no charts to unpack the coordinate with and would measure the cold target.
    chart_hyperparams: tuple = ()
    chart_indices: tuple = ()
    beta: Array | None = None
    #: this rung's own move this iteration, ``(n,)`` each: the coordinate its trajectory started
    #: from, and where it ended *before* the swap. The geometric mass target
    #: (:mod:`mimcs.adaptation._geometric`) fits the spread of the kernel's moves (and evaluates a
    #: learned metric at both ends); a host never runs ``_preprocess_hooks``, so it cannot capture
    #: the start itself, and the post-swap coordinate would hand it a replica jump between modes ---
    #: the very spread the conditional target exists to leave to the swaps.
    start: Array | None = None
    end: Array | None = None
    #: whether this iteration's swap handed the rung a *different replica*. A lag-k spread
    #: (``geometric_lag``) is a displacement only while the same replica stays: across a replacement
    #: the moves on either side are independent rather than anticorrelated, so each break would add
    #: a full ``2 Sigma`` (measured: a lag-16 window widened even non-switching coordinates ~1.6x
    #: past the marginal covariance). The adaptation restarts its window when this is set.
    replaced: bool = False


class _AdaptationHost(AdapterRunner):
    """Terminal of the mixin chain: just enough surface for the adaptation mixins to run.

    A ported mixin's :class:`~mimcs.samplers.adapters.Adapter` runs here in-chain (one jitted call
    per rung; its state and records are the host's own), until point 4 of the GPU plan vmaps the
    rungs."""

    def __init__(self, model, kinetics, owner, rung: int = 0, **kwargs):
        self.model = model
        self.kinetics = kinetics
        self._owner = owner            # the PT sampler, for the current phase
        self._rung = int(rung)         # which temperature this host adapts (for messages)
        self._kwargs = dict(kwargs)
        self._iteration = 0
        self._init_hooks(**kwargs)

    def context(self, state, *, kinetic_cache: bool = False) -> HamiltonianContext:
        """This rung's Hamiltonian context: the shared charts, the rung's own mass parameters,
        labels and **scalar** ``beta`` --- the same lane context ``ProductKinetic`` integrates with.
        ``kinetic_cache`` is accepted for signature parity with ``BaseHMC.context`` and ignored:
        nothing adapted per rung reads a kinetic cache."""
        return HamiltonianContext(state.chart_hyperparams, state.chart_indices, state.ham_params,
                                  betas=state.beta, discrete=state.discrete)

    @property
    def _phase(self):
        """Adaptation runs during warmup only, and the phase is the PT sampler's."""
        return self._owner._phase

    def _init_hooks(self, **kwargs):
        return None

    def _postprocess_hooks(self, state):
        return state

    def _finalize_hooks(self, state):
        return state

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        """Terminal of the end-of-warmup report: a ported mixin logs what its adapter learned
        here (its ``finalize`` is jitted and cannot), so the host forwards it per rung."""
        return None

    # --- a read-only view of the rung's slice, when the owner runs the rungs under one vmap ---

    def adaptation_state(self, name: str):
        view = self.__dict__.get("_rung_view")
        if view is None:
            return super().adaptation_state(name)
        owner, k = view
        a = owner.adaptation_state(_PerTemperatureAdapter.name)
        if a is None or name not in a:
            return None
        return jax.tree.map(lambda x: x[k], a[name])

    def adaptation_records(self, name: str) -> dict:
        view = self.__dict__.get("_rung_view")
        if view is None:
            return super().adaptation_records(name)
        owner, k = view
        prefix = name + "/"
        return {key[len(prefix):]: v[:, k]
                for key, v in owner.adaptation_records(_PerTemperatureAdapter.name).items()
                if key.startswith(prefix)}


def rung_endpoints(pre: Array, coordinate: Array, accepted, n_temperatures: int, n: int):
    """Each rung's own move this iteration as ``(starts, ends)``, each ``(K, n)``: where its
    trajectory began, and where it ended *before* the swap --- the sweep undone (it is a product
    of disjoint transpositions, so applying it again inverts it). Pure; ``accepted`` may be
    ``None`` (no swap diagnostics: the ends are the coordinate)."""
    coords = coordinate.reshape(n_temperatures, n)
    ends = coords if accepted is None else apply_swaps(coords, accepted)
    return pre.reshape(n_temperatures, n), ends


def rung_replaced(accepted: Array) -> Array:
    """``(K,)`` bool: which rungs this iteration's swap sweep handed a different replica --- both
    rungs of every accepted pair. Pure."""
    accepted = jnp.asarray(accepted, bool)
    return accepted | jnp.concatenate([jnp.zeros((1,), bool), accepted[:-1]])


def _is_adapter_only(mixin) -> bool:
    """Whether ``mixin`` does all its adaptation through adapters (no legacy hook in its MRO)."""
    return all(is_adapter_hook(vars(c)[h]) for c in mixin.__mro__
               for h in ("_postprocess_hooks", "_finalize_hooks") if h in vars(c))


class _RungHosts:
    """The K adaptation hosts, one per temperature, and their end-of-warmup reports."""

    def _init_hooks(self, **kwargs):
        super()._init_hooks(**kwargs)
        mixins = tuple(kwargs.get("adapt_mixins", ()) or ())
        self._adapt_hosts = []
        if not mixins:
            log.debug("parallel tempering: no per-temperature adaptation requested")
            return
        base_model = self.model.base
        inner = [k.inner for k in self.kinetics]
        host_cls = type("PTAdaptationHost", (*mixins, _AdaptationHost), {})
        for k in range(self.n_temperatures):
            self._adapt_hosts.append(host_cls(base_model, inner, self, rung=k, **kwargs))
        log.info("parallel tempering: per-temperature adaptation %s on %d temperature(s)",
                 [m.__name__ for m in mixins], self.n_temperatures)

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        """Each rung's mixins report too --- a ported mixin's warnings (a learned metric's skipped
        non-finite steps, a softness never adapted) live in this hook, not in a jitted finalize."""
        super()._warmup_end_hooks(completed, stopped)
        for host in self._adapt_hosts:
            host._warmup_end_hooks(completed, stopped)


class _PerTemperatureAdapter(Adapter):
    """Every rung's adapters under one ``jax.vmap``: the K hosts' work as one pure function.

    The adapters are host 0's (they must not depend on the rung; in-tree the hosts differ only in
    their ``_rung``, which is for messages). Each sees, as on a host, ``StepInfo(pre=None,
    raw=<its rung's state as it reaches it>)``; their states and records carry a leading rung
    axis."""

    name = "per_temperature"

    def __init__(self, owner):
        hosts = owner._adapt_hosts
        self.adapters = hosts[0]._adapters() if hosts else []
        self.K, self.n = owner.n_temperatures, owner.model.base.coord_dim

    # --- the rungs' view of the product state ---

    def _rungs(self, state, pre=None, finalize=False):
        """``(per, shared)``: the per-rung fields with a leading K axis, and the fields every rung
        reads whole --- what ``PerTemperatureHostLoop._split_rungs`` slices one rung at a time."""
        K, n = self.K, self.n
        discrete = getattr(state, "discrete", None)
        if discrete is not None and discrete.shape[0] == 0:
            discrete = None
        diagnostics = state.diagnostics or {}
        per = {"coordinate": (jnp.zeros((K, n)) if finalize
                              else state.coordinate.reshape(K, n)),
               "ham_params": {kid: v for kid, v in state.ham_params.items() if kid != BETAS_KEY},
               "potential_grads": {pid: g.reshape(K, n)
                                   for pid, g in state.potential_grads.items()},
               "discrete": None if discrete is None else discrete.reshape(K, -1),
               "beta": state.ham_params.get(BETAS_KEY)}
        accepted = diagnostics.get("swap_accepted")
        if pre is not None and not finalize:
            per["start"], per["end"] = rung_endpoints(pre.coordinate, state.coordinate, accepted,
                                                      K, n)
            per["replaced"] = (jnp.zeros((K,), bool) if accepted is None
                               else rung_replaced(accepted))
        shared = {"step_size": state.step_size, "diagnostics": diagnostics,
                  "chart_hyperparams": state.chart_hyperparams,
                  "chart_indices": state.chart_indices}
        return per, shared

    @staticmethod
    def _sub(p, shared) -> "AdaptState":
        return AdaptState(coordinate=p["coordinate"], ham_params=p["ham_params"],
                          step_size=shared["step_size"], potential_grads=p["potential_grads"],
                          diagnostics=shared["diagnostics"], discrete=p["discrete"],
                          chart_hyperparams=shared["chart_hyperparams"],
                          chart_indices=shared["chart_indices"], beta=p["beta"],
                          start=p.get("start"), end=p.get("end"),
                          replaced=p.get("replaced", False))

    # --- the adapter ---

    def init(self, state):
        per, shared = self._rungs(state)
        return jax.vmap(lambda p: {ad.name: ad.init(self._sub(p, shared))
                                   for ad in self.adapters})(per)

    def step(self, a, state, info):
        if not self.adapters:
            return a, state, {}
        per, shared = self._rungs(state, info.pre)

        def one(a_k, p):
            sub, out, recs = self._sub(p, shared), {}, {}
            for ad in self.adapters:
                out[ad.name], sub, rec = ad.step(a_k[ad.name], sub, StepInfo(pre=None, raw=sub))
                recs.update({f"{ad.name}/{key}": v for key, v in rec.items()})
            return out, sub.ham_params, recs

        a, params, recs = jax.vmap(one)(a, per)
        return a, state._replace(ham_params={**state.ham_params, **params}), recs

    def finalize(self, a, state):
        if not self.adapters:
            return state
        per, shared = self._rungs(state, finalize=True)

        def one(a_k, p):
            sub = self._sub(p, shared)
            for ad in self.adapters:
                sub = ad.finalize(a_k[ad.name], sub)
            return sub.ham_params

        params = jax.vmap(one)(a, per)
        return state._replace(ham_params={**state.ham_params, **params})


@adapter_mixin(lambda owner: _PerTemperatureAdapter(owner))
class PerTemperatureAdaptation(_RungHosts):
    """Mixin: run ``adapt_mixins`` once per temperature, under one ``vmap`` over the rungs.

    Composed *below* the replica-exchange mixin, so it sees the state after a step and a swap.
    Every ``adapt_mixin`` must be adapter-only (:func:`parallel_tempering` otherwise composes
    :class:`PerTemperatureHostLoop`). The hosts become read-only views of their rung's slice.
    """

    def _init_hooks(self, **kwargs):
        super()._init_hooks(**kwargs)
        for k, host in enumerate(self._adapt_hosts):
            host._rung_view = (self, k)


class PerTemperatureHostLoop(_RungHosts):
    """Mixin: the K-host loop --- each rung's mixin chain run on its own sliced state, the results
    stacked back. The fallback for a per-temperature mixin that still has a legacy hook (adapters
    on its hosts run in-chain, one jitted call per rung).

    Composed *below* the replica-exchange mixin, so it sees the state after a step and a swap.
    """

    # --- state <-> per-temperature slices ---

    def _stack_params(self, per_temperature: list) -> dict:
        """The hosts' ``ham_params`` stacked back along the temperature axis: one jitted dispatch
        for every leaf of every block, where an eager ``jnp.stack`` per leaf was ``K + 1``."""
        fn = getattr(self, "_pt_stack_jit", None)
        if fn is None:
            def stack(per):
                return {kid: jax.tree.map(lambda *xs: jnp.stack(xs), *[p[kid] for p in per])
                        for kid in per[0]}
            fn = self._pt_stack_jit = jax.jit(stack)
        return fn(list(per_temperature))

    def _split_rungs(self, state, n: int, *, coordinate=True, ends=False) -> list:
        """Every rung's inputs, ``K`` dicts, sliced in **one** jitted dispatch: its coordinate
        row, its row of every potential's gradient and of every non-beta ``ham_params`` leaf, its
        labels and its beta, and (``ends``) its start and pre-swap end. The same slices the eager
        helpers above take one op at a time --- ~``6 + L + 2P`` dispatches per rung --- and, being
        pure data movement (reshape, index, the swap permutation's gather), the same values bit
        for bit."""
        from .ladder import BETAS_KEY
        K = self.n_temperatures
        params = {kid: v for kid, v in state.ham_params.items() if kid != BETAS_KEY}
        discrete = getattr(state, "discrete", None)
        if discrete is not None and discrete.shape[0] == 0:
            discrete = None
        pre = getattr(self, "_pt_pre", None) if ends else None
        accepted = (state.diagnostics or {}).get("swap_accepted") if ends else None
        key = (n, coordinate, pre is not None, accepted is not None)
        cache = getattr(self, "_pt_split_jits", None)
        if cache is None:
            cache = self._pt_split_jits = {}
        fn = cache.get(key)
        if fn is None:
            def split(coord, pre, accepted, grads, params, discrete, betas):
                rows = []
                coords = coord.reshape(K, n) if coord is not None else None
                if pre is not None:
                    starts = pre.reshape(K, n)
                    before = coords if accepted is None else apply_swaps(coords, accepted)
                for k in range(K):
                    r = {"potential_grads": {pid: g.reshape(K, n)[k] for pid, g in grads.items()},
                         "ham_params": {kid: jax.tree.map(lambda x: x[k], v)
                                        for kid, v in params.items()},
                         "discrete": None if discrete is None else discrete.reshape(K, -1)[k],
                         "beta": None if betas is None else betas[k]}
                    if coords is not None:
                        r["coordinate"] = coords[k]
                    if pre is not None:
                        r["start"], r["end"] = starts[k], before[k]
                    rows.append(r)
                return rows
            fn = cache[key] = jax.jit(split)
        return fn(state.coordinate if coordinate else None, pre, accepted,
                  dict(state.potential_grads), params, discrete,
                  state.ham_params.get(BETAS_KEY))

    def _preprocess_hooks(self, state):
        state = super()._preprocess_hooks(state)
        self._pt_pre = state.coordinate        # each rung's start, for the hosts' moves
        return state

    def _rung_endpoints(self, state, n: int):
        """Each rung's own HMC move as ``(starts, ends)``, each ``(K, n)``: where its trajectory
        began, and where it ended *before* the swap --- the sweep undone (it is a product of
        disjoint transpositions, so applying it again inverts it). ``None`` before any capture."""
        pre = getattr(self, "_pt_pre", None)
        if pre is None:
            return None
        coords = state.coordinate.reshape(self.n_temperatures, n)
        accepted = (state.diagnostics or {}).get("swap_accepted")
        before_swap = coords if accepted is None else apply_swaps(coords, accepted)
        return pre.reshape(self.n_temperatures, n), before_swap

    def _rung_moves(self, state, n: int):
        """Each rung's own HMC move, ``(K, n)``: its pre-swap end minus its start."""
        ends = self._rung_endpoints(state, n)
        return None if ends is None else ends[1] - ends[0]

    def _rung_replaced(self, state):
        """``(K,)`` bool: which rungs this iteration's swap sweep handed a different replica (both
        rungs of every accepted pair), or ``None`` without swap diagnostics."""
        accepted = (state.diagnostics or {}).get("swap_accepted")
        if accepted is None:
            return None
        up = np.asarray(host_array(self, accepted), bool)
        down = np.concatenate([[False], up[:-1]])
        return up | down

    def _postprocess_hooks(self, state):
        n = self.model.base.coord_dim
        adapting = bool(self._adapt_hosts) and self._phase is Phase.WARMUP
        before = state
        moves = adapting and getattr(self, "_pt_pre", None) is not None
        replaced = self._rung_replaced(state) if moves else None
        state = super()._postprocess_hooks(state)
        if not adapting:
            return state

        # The moves are read off the kernel's output (before the hooks below this one). Nothing
        # composed below rewrites the coordinate or the swap flags today, so the split takes them
        # with everything else; if something ever does, they come from ``before`` as they did.
        same = (state.coordinate is before.coordinate
                and state.diagnostics is before.diagnostics)
        rows = self._split_rungs(state, n, ends=same)
        if not same:
            ends = self._rung_endpoints(before, n)
            for k, r in enumerate(rows):
                r["start"], r["end"] = (None, None) if ends is None else (ends[0][k], ends[1][k])
        out = []
        for k, (host, r) in enumerate(zip(self._adapt_hosts, rows)):
            sub = AdaptState(coordinate=r["coordinate"], ham_params=r["ham_params"],
                             step_size=state.step_size, potential_grads=r["potential_grads"],
                             discrete=r["discrete"], diagnostics=state.diagnostics,
                             start=r.get("start"), end=r.get("end"),
                             replaced=False if replaced is None else bool(replaced[k]),
                             chart_hyperparams=state.chart_hyperparams,
                             chart_indices=state.chart_indices, beta=r["beta"])
            out.append(host._postprocess_hooks(sub).ham_params)
        return state._replace(
            ham_params={**state.ham_params, **self._stack_params(out)})

    def _finalize_hooks(self, state):
        """Let each temperature's mixins freeze whatever they average (e.g. an EMA mass)."""
        state = super()._finalize_hooks(state)
        if not self._adapt_hosts:
            return state
        n = self.model.base.coord_dim
        out = []
        rows = self._split_rungs(state, n, coordinate=False)
        for k, (host, r) in enumerate(zip(self._adapt_hosts, rows)):
            sub = AdaptState(coordinate=jnp.zeros((n,)), ham_params=r["ham_params"],
                             step_size=state.step_size, potential_grads=r["potential_grads"],
                             discrete=r["discrete"], diagnostics=state.diagnostics,
                             chart_hyperparams=state.chart_hyperparams,
                             chart_indices=state.chart_indices, beta=r["beta"])
            out.append(host._finalize_hooks(sub).ham_params)
        return state._replace(
            ham_params={**state.ham_params, **self._stack_params(out)})
