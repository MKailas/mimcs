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

The host is deliberately not a full sampler: the mixins are only ever asked for their
``_postprocess_hooks`` / ``_finalize_hooks``, never for a kernel, RNG or draws.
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
from ..samplers.base import Phase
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


class _AdaptationHost:
    """Terminal of the mixin chain: just enough surface for the adaptation mixins to run."""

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


class PerTemperatureAdaptation:
    """Mixin: run ``adapt_mixins`` once per temperature and stack the results back.

    Composed *below* the replica-exchange mixin, so it sees the state after a step and a swap.
    """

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

    # --- state <-> per-temperature slices ---

    def _temperature_params(self, ham_params: dict, k: int) -> dict:
        """Temperature ``k``'s row of every block's parameters."""
        from .ladder import BETAS_KEY
        return {kid: jax.tree.map(lambda x: x[k], v) for kid, v in ham_params.items()
                if kid != BETAS_KEY}

    def _temperature_discrete(self, discrete, k: int):
        """Temperature ``k``'s labels, ``(K*m,) -> (m,)`` --- the same convention
        :func:`~mimcs.pt.lanes.lane_discrete` reshapes the integration path with."""
        if discrete is None or discrete.shape[0] == 0:
            return None
        return discrete.reshape(self.n_temperatures, -1)[k]

    def _temperature_grads(self, potential_grads: dict, k: int, n: int) -> dict:
        """Temperature ``k``'s block of every potential's gradient, ``(K*n,) -> (n,)``."""
        return {pid: g.reshape(self.n_temperatures, n)[k] for pid, g in potential_grads.items()}

    def _temperature_frame(self, state, k: int) -> dict:
        """Temperature ``k``'s charts and inverse temperature, for :class:`AdaptState`."""
        from .ladder import BETAS_KEY
        betas = state.ham_params.get(BETAS_KEY)
        return {"chart_hyperparams": state.chart_hyperparams,
                "chart_indices": state.chart_indices,
                "beta": None if betas is None else betas[k]}

    def _stack_params(self, per_temperature: list) -> dict:
        return {kid: jax.tree.map(lambda *xs: jnp.stack(xs), *[p[kid] for p in per_temperature])
                for kid in per_temperature[0]}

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
        ends = (self._rung_endpoints(state, n)
                if self._adapt_hosts and self._phase is Phase.WARMUP else None)
        replaced = self._rung_replaced(state) if ends is not None else None
        state = super()._postprocess_hooks(state)
        if not self._adapt_hosts or self._phase is not Phase.WARMUP:
            return state

        coords = state.coordinate.reshape(self.n_temperatures, n)
        out = []
        for k, host in enumerate(self._adapt_hosts):
            sub = AdaptState(coordinate=coords[k],
                             ham_params=self._temperature_params(state.ham_params, k),
                             step_size=state.step_size,
                             potential_grads=self._temperature_grads(state.potential_grads, k, n),
                             discrete=self._temperature_discrete(
                                 getattr(state, "discrete", None), k),
                             diagnostics=state.diagnostics,
                             start=None if ends is None else ends[0][k],
                             end=None if ends is None else ends[1][k],
                             replaced=False if replaced is None else bool(replaced[k]),
                             **self._temperature_frame(state, k))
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
        for k, host in enumerate(self._adapt_hosts):
            sub = AdaptState(coordinate=jnp.zeros((n,)),
                             ham_params=self._temperature_params(state.ham_params, k),
                             step_size=state.step_size,
                             potential_grads=self._temperature_grads(state.potential_grads, k, n),
                             discrete=self._temperature_discrete(
                                 getattr(state, "discrete", None), k),
                             diagnostics=state.diagnostics,
                             **self._temperature_frame(state, k))
            out.append(host._finalize_hooks(sub).ham_params)
        return state._replace(
            ham_params={**state.ham_params, **self._stack_params(out)})
