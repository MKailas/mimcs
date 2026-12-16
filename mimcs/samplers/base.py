"""Core sampling loop: ``BaseSampler`` and dynamic class construction.

Implements the preprocess / kernel / postprocess protocol from
``docs/design/01_state_and_kernel.md`` and the base-class + mixin composition from
``docs/design/02_sampler_classes.md``.

Iteration is::

    state = sampler.preprocess(state)   # Python: inject RNG draw, chart admin, pre-hooks
    state = sampler._kernel_jit(state)  # JAX JIT: pure Markov kernel
    state = sampler.postprocess(state)  # Python: adapt, save samples, diagnostics

``preprocess`` and ``postprocess`` are Python so they can make dynamic decisions
(buffer replenishment, adaptation schedules, when to start saving) that need not, or
must not, be JIT-compiled. The kernel is the only JIT-compiled, pure part.

**Windows.** When nothing in the sampler needs the host between iterations --- every adapter
fused, no legacy pre/postprocess hook but window-aware observers (termination) --- ``warmup`` and
``sample`` run ``window_size`` iterations per compiled call instead: a ``lax.while_loop`` over the
same program (draw, kernel, fused adaptation, the per-iteration record rows), with the host back
only at window ends, where the records are committed and termination observes and checks.
Windows end at termination's boundaries and never cross an RNG refill, so the stream, the adapted
values and the stopping iteration are the per-iteration loop's (``docs/design/02``, "Windows").

Adaptation strategies are mixins cooperating through ``super()`` chains. Six of them:
``_init_hooks`` (read options), ``_init_state_hooks``, ``_preprocess_hooks``,
``_postprocess_hooks`` (where adaptation runs, warmup only), ``_finalize_hooks`` (once, at the
warmup->sampling transition --- e.g. freezing an averaged mass), and ``_initialize_hooks`` (once,
on :meth:`BaseSampler.initialize`, before warmup). A termination mixin additionally votes through
``should_stop()``, which makes ``warmup(n)``'s ``n`` an upper bound rather than a count. A
concrete sampler class is assembled from a base algorithm class and zero or more mixins via
:func:`make_sampler_class`.
"""

from __future__ import annotations

import time
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .._host import HostCache
from .._logging import fmt, get_logger
from ..rng import RNGBuffer, make_rng_draw_class, zero_draw
from ._phase import Phase
from .adapters import AdapterRunner, StepInfo, _avals, is_adapter_hook

log = get_logger(__name__)


class _StepCtx(NamedTuple):
    """One iteration, as the loop saw it: the kernel's input and raw output (what an adapter's
    :class:`~mimcs.samplers.adapters.StepInfo` reports), and --- when fused adapters ran in the
    program --- the state they adapted, which the bottom of the postprocess chain substitutes."""

    pre: Any
    raw: Any
    adapted: Any = None


#: Format a logged quantity for a message. Re-exported under the old private name because these
#: call sites predate the shared helper; :func:`mimcs._logging.fmt` is the one to import in new
#: code. It handles a vector as well as a scalar, which is what a parallel-tempered ``step_size``
#: or ``log_prob`` actually is.
_fmt = fmt


def _resolve_init_fixed(model, init_position, init_fixed) -> frozenset:
    """The ``init_fixed`` set, defaulted from a dict ``init_position`` and checked against the
    model's parameter names (continuous and discrete) --- a typo would otherwise fix nothing."""
    if init_fixed is None:
        names = set(init_position) if isinstance(init_position, dict) else set()
    else:
        names = {init_fixed} if isinstance(init_fixed, str) else set(init_fixed)
    known = ({p.name for p in model.parameters}
             | {p.name for p in getattr(model, "discrete_parameters", ())})
    unknown = sorted(names - known)
    if unknown:
        raise ValueError(f"init_fixed names {unknown}, which are not parameters of this model "
                         f"(its parameters are {sorted(known)})")
    return frozenset(names)


class BaseSampler(AdapterRunner):
    """Base class for all samplers: owns the loop, RNG buffer, and phase.

    Concrete algorithm classes (e.g. :class:`RandomWalkMH`) implement
    ``make_draw_components``, ``make_initial_state``, and ``kernel``. Adaptation
    mixins implement the ``_*_hooks`` cooperative methods.

    Constructor args beyond the ones named here are forwarded to the adaptation
    mixins' ``_init_hooks`` and retained for ``make_initial_state``.

    ``init_position`` is a flat ambient array or a ``{name: value}`` dict, which may be partial
    (unnamed parameters start at their chart origin) and may name discrete parameters. The
    ``init_fixed`` kwarg names the parameters whose start the caller *supplied*, which
    :meth:`initialize` must keep: ``None`` (the default) means the dict's keys, or nothing for an
    array --- an array is required here even when the caller has no opinion (it is often just
    ``model.default_sample()``), so it cannot signal one. The factory passes ``init_fixed``
    explicitly, since it knows what ``build(init=...)`` was given.
    """

    #: Can this sampler class move a model's discrete parameters? Set by
    #: :class:`~mimcs.samplers.DiscreteMetropolisWithinGibbs`; a class without it refuses a model
    #: that has any, rather than sampling with the labels frozen.
    handles_discrete = False

    def __init__(self, model, init_position, *, seed: int = 0, buffer_size: int = 1024,
                 window_size: int = 100, **kwargs):
        self.model = model
        self._kwargs = dict(kwargs)
        self._seed = int(seed)          # for initialization draws (a dedicated PRNG stream)

        # RNG: components are declared by the concrete algorithm class. Called as an
        # instance method so samplers whose draws depend on composed components (e.g.
        # HMC's kinetic) can read them; subclasses that set such attributes must do so
        # before calling super().__init__().
        self._draw_components = self.make_draw_components(model, **kwargs)
        # Derived quantities (transformed parameters / generated quantities) are the *retained*
        # model's --- the cold chain's under parallel tempering, which is why this reads
        # `summary_model`. Their key, if they need one, is appended **last**: the buffer's subkeys
        # come from `split(key, n)`, whose first n keys do not depend on n, so the kernel's own
        # draws are bit-identical with or without it.
        gen_model = self.summary_model
        self._save_generated = (bool(kwargs.get("save_generated", True))
                                and getattr(gen_model, "has_generated", False))
        if self._save_generated:
            gen_model._generated_layout      # trace once now: a GQ error fails here, not after warmup
            self._draw_components = (list(self._draw_components)
                                     + gen_model.generated_draw_components)
            self._generated_jit = jax.jit(gen_model.generated_flat)
        self._rng_draw_class = make_rng_draw_class(
            type(self).__name__ + "RngDraw", self._draw_components)
        self._rng_buffer = RNGBuffer(seed, self._draw_components, buffer_size)
        # Iterations per compiled call of the windowed loop (1: the per-iteration loop). A speed
        # knob only: the stream and every stored value are the same at any size, since a window
        # never crosses a refill or a termination boundary (``docs/design/02``, "Windows").
        self._window_size = int(window_size)
        if self._window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size!r}")
        self._window_jit = None
        self._generated_window_jit = None

        # Run bookkeeping (Python side; never inside JIT).
        self._phase = Phase.WARMUP
        self._iteration = 0
        self._warmup_seen = 0               # warmup iterations, over every warmup() call
        self._samples: list = []
        self._discrete_samples: list = []    # per-sample discrete block (only if the model has one)
        self._gradients: list = []           # per-sample total score (if save_gradients)
        self._generated_float: list = []     # per-sample derived quantities (float / int blocks)
        self._generated_int: list = []
        # Uniform per-transition diagnostics: every entry of ``state.diagnostics`` (kernel-produced)
        # plus the post-adaptation ``step_size``, one list per name, phase-tagged in parallel.
        self._diag: dict = {}
        self._host_cache = HostCache()      # the iteration's host copies (mimcs._host)
        self._pipeline = False              # inside sample(): commit records one step late
        self._pending = None                # the record awaiting its commit (sample() only)
        self._diag_phase: list = []          # True where the transition was in the SAMPLING phase
        # Adapters (mimcs.samplers.adapters): their state beside the sampler state, this
        # iteration's view for them, and their records awaiting the record commit.
        self._astate: dict = {}
        self._step_ctx = None
        self._chain_entry = None
        self._adapter_pending: dict = {}
        # Fuse eligible adapters into one compiled program with the kernel (False: run every
        # adapter in-chain, one jit each --- a debugging and oracle switch).
        self._fuse_adapters = bool(kwargs.get("fuse_adapters", True))
        self._program_jit = None
        # Save the (already-computed) total score of each retained sample, so a later factory
        # call need not recompute it. On by default: the memory is usually cheaper than the
        # recompute, and gradient-free algorithms simply have nothing to save.
        self._save_gradients = bool(kwargs.get("save_gradients", True))

        if model.discrete_dim and not self.handles_discrete:
            raise TypeError(
                f"{type(self).__name__} cannot move this model's discrete parameter(s) "
                f"{[p.name for p in model.discrete_parameters]}, and would sample it with them "
                f"held frozen. Compose a sampler that can: "
                f"make_sampler_class(..., SystematicScanMetropolisWithinGibbs, NUTS). "
                f"(Frozen coordinates are not a visible failure --- zero variance reports a "
                f"perfect ESS and R-hat 1.000 --- which is why this raises rather than warns.)")

        # Which parameters' starting values the caller supplied --- the set an initializer must
        # keep (``UniformInit`` draws only the rest). Read by the initialization mixins; the values
        # themselves are simply the ones ``make_initial_state`` builds the state from.
        self._init_fixed = _resolve_init_fixed(model, init_position, kwargs.get("init_fixed"))

        # Cooperative initialization of mixin adaptation state.
        self._init_hooks(**kwargs)

        # Build the initial state, then let mixins inject any initial hyperparameters.
        self.state = self.make_initial_state(init_position)
        self.state = self._init_state_hooks(self.state)

        self._kernel_jit = jax.jit(self.kernel)
        self._built_kernel_jit = self._kernel_jit     # a patched one (a capture) forces W = 1

        log.debug("%s: %d parameter(s), coord_dim %d, ambient_dim %d, seed %d, "
                  "rng buffer %d, window %d; mixins %s", type(self).__name__,
                  len(model.parameters), model.coord_dim, model.ambient_dim, self._seed,
                  buffer_size, self._window_size, [c.__name__ for c in type(self).__mro__[1:-1]])

    @property
    def init_fixed(self) -> frozenset:
        """Names of the parameters (continuous or discrete) whose start was supplied, and which
        :meth:`initialize` therefore leaves where they are. See the ``init_fixed`` constructor
        kwarg."""
        return self._init_fixed

    # ------------------------------------------------------------------ #
    # Concrete-class responsibilities                                    #
    # ------------------------------------------------------------------ #

    def make_draw_components(self, model, **kwargs):
        raise NotImplementedError

    def make_initial_state(self, init_position):
        raise NotImplementedError

    def init_diagnostics(self) -> dict:
        """The sampler's per-transition ``state.diagnostics`` schema (a dict of zero-filled scalars),
        seeded in ``make_initial_state`` so the initial-state pytree matches the kernel's output.
        Concrete samplers override cooperatively (via ``super().init_diagnostics()``)."""
        return {}

    def kernel(self, state):
        raise NotImplementedError

    def _current_score(self, state):
        """The total score --- the gradient of the log-density in coordinate space --- at the
        current state, or ``None`` if the algorithm exposes none (e.g. gradient-free Metropolis).
        Gradient-based samplers override this to return their cached gradient; it is used to
        optionally save the score of each retained sample (see :meth:`get_gradients`)."""
        return None

    # ------------------------------------------------------------------ #
    # Cooperative hook terminals (mixins override and call super())       #
    # ------------------------------------------------------------------ #

    def _init_hooks(self, **kwargs):
        return None

    def _init_state_hooks(self, state):
        return state

    def _preprocess_hooks(self, state):
        return state

    def _postprocess_hooks(self, state):
        """Terminal: the deepest place in the chain's work order, which is where the fused
        adapters' work belongs (``mimcs.samplers.adapters``). The chain is entered with the kernel's
        raw output, so every legacy hook's pre-``super()`` read sees it; here the state the program
        adapted takes its place, before any legacy hook's own work."""
        ctx = self._step_ctx
        if ctx is None or ctx.adapted is None:
            return state
        if state is not ctx.raw:
            raise RuntimeError(
                "a postprocess hook changed the state before calling super(); the fused "
                "adapters' work would be lost (hooks must call super() first, as documented in "
                "docs/design/02)")
        return ctx.adapted

    def _host_prefetch(self, state) -> list:
        """Cooperative: the device arrays this iteration's ``postprocess`` will read on the host,
        whose copies :meth:`postprocess` starts together before the hooks run (``mimcs._host``).
        Terminal: every per-transition diagnostic. A mixin that reads more extends the list
        (``out = super()._host_prefetch(state); out.append(...)``); listing an array that is then
        not read costs one wasted copy, and leaving one out costs only a separate wait."""
        return list((getattr(state, "diagnostics", None) or {}).values())

    def _window_rows(self, state) -> dict:
        """Cooperative, **traced**: the per-iteration arrays a window-aware host hook reads, by
        name, computed inside the window from the iteration's post-adaptation state and stacked
        over the window (``docs/design/02``, "Windows"). Terminal: none. Prefix the names with
        the mixin's own (``term_sample``); a mixin that adds rows also implements
        :meth:`_window_hooks`, which is what lets the loop run windows past its legacy hook."""
        return {}

    def _window_hooks(self, rows: dict, n: int) -> None:
        """Cooperative, on the host, after each window: ``rows`` are :meth:`_window_rows`'s arrays
        for the window's ``n`` iterations (host copies, ``(>= n, ...)``; rows past ``n`` are
        padding). Runs where the per-iteration loop would have run this mixin's
        ``_postprocess_hooks`` ``n`` times; a window ends at every :meth:`_next_boundary`, so a
        termination check falls on the window's last row. Terminal: nothing."""
        return None

    def _finalize_hooks(self, state):
        """Cooperative hook run once when warmup ends and sampling begins. Adaptation mixins
        use it to freeze into the state the value they want held fixed for sampling (e.g. the
        Polyak--Ruppert average of an adapted mass, rather than the last raw iterate)."""
        return state

    def _initialize_hooks(self, state):
        """Cooperative hook run by :meth:`initialize` (before warmup). Initialization mixins use
        it to set a reasonable starting point --- a starting position and an initial step size ---
        into the state before any adaptation runs."""
        return state

    # --- end-of-phase reporting (no state change; mixins log what they know) ---

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        """Cooperative hook run once when :meth:`warmup` returns, with the number of iterations
        actually run and whether ``should_stop()`` ended it. Purely for reporting: a termination
        mixin uses it to say whether its criterion fired or its budget simply ran out."""
        return None

    def _sample_end_hooks(self, state):
        """Cooperative hook run once when :meth:`sample` returns. Purely for reporting --- e.g.
        NUTS warns here about post-warmup divergences, which are a property of the whole sampling
        phase rather than of any one transition."""
        return state

    # --- warmup termination ---

    def should_stop(self) -> bool:
        """Should warmup end now? Cooperative; terminal answer is no.

        A termination mixin overrides this to report that the chain looks to be mixing well
        (``super().should_stop() or ...``), which :meth:`warmup` honours. Consulted once per
        warmup iteration, after ``postprocess``.
        """
        return False

    def _next_boundary(self, seen: int) -> int | None:
        """The smallest warmup-iteration count above ``seen`` at which :meth:`should_stop` may
        change its answer, or ``None`` if it never will. Cooperative; terminal: never.

        A mixin that overrides :meth:`should_stop` declares here where its answer can flip (a
        termination mixin: its check iterations), combining with ``super()`` by ``min``. The loop
        holds it to that (:meth:`warmup` raises on a flip anywhere else), so a driver may run the
        iterations between two boundaries without asking (``docs/design/02``). A class that
        overrides ``should_stop`` without this hook is taken to flip at any iteration.
        ``seen`` counts warmup iterations over every :meth:`warmup` call (``_warmup_seen``).
        """
        return None

    def _boundary_after(self, seen: int) -> int | None:
        """:meth:`_next_boundary`, or ``seen + 1`` when some class overrides ``should_stop``
        without declaring its boundaries."""
        if _undeclared_stop(type(self)):
            return seen + 1
        return self._next_boundary(seen)

    def _warmup_budget(self) -> int:
        """The iteration cap for a ``warmup()`` called without ``n``. Terminal: there is none."""
        raise RuntimeError(
            "warmup() without n needs a termination mixin to bound it (e.g. "
            "mimcs.adaptation.ClassifierTermination, whose max_warmup is the cap); "
            "otherwise pass n explicitly")

    # ------------------------------------------------------------------ #
    # The loop                                                           #
    # ------------------------------------------------------------------ #

    def preprocess(self, state):
        """Inject the next RNG draw and run pre-step hooks (Python)."""
        raw = self._rng_buffer.next()
        rng_draw = self._rng_draw_class(**raw)
        state = state._replace(rng_draw=rng_draw)
        return self._preprocess_hooks(state)

    def postprocess(self, state):
        """Run adaptation hooks, then record diagnostics uniformly / save the sample.

        Every entry of the kernel-produced ``state.diagnostics`` dict is appended to the uniform
        per-transition store, phase-tagged, along with the post-adaptation ``step_size`` (the most
        crucial adapted quantity, whose warmup trajectory is a useful convergence proxy). Samples
        and saved scores are retained only during SAMPLING.
        """
        self._iteration += 1
        if self._phase is Phase.WARMUP:
            self._warmup_seen += 1
        cache = self._host_cache
        cache.clear()
        # One host snapshot of what the loop and its hooks read (mimcs._host): every copy started
        # together, one wait, where each read used to be its own blocking transfer. Not inside
        # sample(): no hook reads the host there, and the wait would block on the kernel just
        # dispatched instead of leaving it to overlap the previous record's commit.
        if not self._pipeline:
            cache.prefetch(self._host_reads(state))
        self._chain_entry = state            # the chain's raw input (StepInfo.raw)
        try:
            state = self._postprocess_hooks(state)
        finally:
            self._chain_entry = self._step_ctx = None
        record = self._collect_record(state)
        if self._pipeline:
            # Committed by the next step(), once the next kernel is on the device (see sample()).
            self._pending = record
        else:
            self._commit_record(record)
        return state

    def _host_reads(self, state) -> list:
        """What this iteration's host reads will be, for the one prefetch in :meth:`postprocess`.

        On the legacy path the hooks and the record read ``state`` (or arrays a hook makes, which
        no prefetch can know). With fused adapters warming up, every hook above the bottom of the
        chain --- termination --- and the record read the **adapted** state, whose leaves are the
        program's own output buffers, distinct from the raw ones; prefetching the raw state would
        copy buffers nobody reads and leave each real read to block on its own. So prefetch the
        adapted state's reads, its step size and the adapter records, all known before the hooks
        run: one wait for the iteration (the record's commit then hits the cache)."""
        ctx = self._step_ctx
        if ctx is None or ctx.adapted is None or ctx.raw is not state:
            return self._host_prefetch(state)
        adapted = ctx.adapted
        reads = self._host_prefetch(adapted)
        step = getattr(adapted, "step_size", None)
        if step is not None:
            reads.append(step)
        for rec, _ in self._adapter_pending.values():
            reads.extend(jax.tree.leaves(rec))
        return reads

    def _collect_record(self, state):
        """What :meth:`postprocess` records for this transition, as device references: every
        diagnostic plus the post-adaptation step size, and in SAMPLING the retained draw, labels,
        score and derived quantities (whose computation is dispatched here, asynchronously)."""
        rec = dict(getattr(state, "diagnostics", None) or {})
        step = getattr(state, "step_size", None)
        if step is not None:
            rec["step_size"] = step
        # ``np.array``, not ``np.asarray``: on the CPU backend ``np.asarray`` of a JAX array is
        # **zero-copy** --- it returns a non-owning view over a memoryview of the live device
        # buffer, which pins the whole ``jax.Array`` (Python object, PJRT buffer, page-granular
        # allocation) for as long as the store lives. Kept once per diagnostic per iteration for
        # the whole run, that dominates a sampler's memory: measured on a 2-d model, resident
        # growth of 29.6 KiB/iteration against 3.5 KiB/iteration when these are real copies
        # (404 -> 110 MiB over a 12 000-iteration warmup). Copying a handful of scalars costs no
        # measurable time, and the stored values are byte-identical either way. The copies come
        # from the iteration's HostCache, which makes exactly these owned copies (read-only, since
        # e.g. the termination history shares the sample row).
        out = {}
        if self._phase is Phase.SAMPLING:
            out["sample"] = self._retained_sample(state)
            if self.model.discrete_dim:
                out["discrete"] = self._retained_discrete(state)
            if self._save_gradients:
                score = self._current_score(state)
                if score is not None:
                    out["score"] = score
            if self._save_generated:
                out["generated"] = self._generated_jit(*self._generated_inputs(state))
        adapt, self._adapter_pending = self._adapter_pending, {}
        return rec, out, self._phase is Phase.SAMPLING, adapt

    def _commit_record(self, record) -> None:
        """Append one transition's record to the store: one prefetch, then the owned copies."""
        rec, out, sampling, adapt = record
        cache = self._host_cache
        cache.prefetch([*rec.values(), *jax.tree.leaves(out), *jax.tree.leaves(adapt)])
        for name, (r, rows) in adapt.items():
            self._store_adapter_records(name, {k: cache.get(v) for k, v in r.items()}, rows)
        for k, v in rec.items():
            self._diag.setdefault(k, []).append(cache.get(v))
        self._diag_phase.append(sampling)
        if out:
            self._samples.append(cache.get(out["sample"]))
            if "discrete" in out:
                self._discrete_samples.append(cache.get(out["discrete"]))
            if "score" in out:
                self._gradients.append(cache.get(out["score"]))
            if "generated" in out:
                fl, it = out["generated"]
                self._generated_float.append(cache.get(fl))
                self._generated_int.append(cache.get(it))

    def _flush_pending(self) -> None:
        """Commit the record :meth:`postprocess` deferred, if any."""
        record, self._pending = self._pending, None
        if record is not None:
            self._commit_record(record)

    def _generated_inputs(self, state):
        """``(sample, discrete, key)`` for the derived quantities of the current draw.

        The retained model's own point: :class:`~mimcs.pt.ProductSpaceMixin` narrows it to the
        cold chain, even when ``keep_all_temperatures`` keeps every rung's draw.
        """
        key = getattr(state.rng_draw, "generated_key", None)
        discrete = state.discrete if self.summary_model.discrete_dim else None
        return state.sample, discrete, key

    # --- fused adapters (mimcs.samplers.adapters) ---

    def _adapter_mode(self, cls) -> str:
        """Fused if no legacy postprocess hook lies below ``cls`` in the MRO (its work then
        precedes every legacy hook's anyway), else in-chain. Decided once per class."""
        modes = _adapter_modes(type(self), self._fuse_adapters)
        for c in cls.__mro__:            # a subclass inherits the decorated class's hooks
            if c in modes:
                return modes[c]
        return "in_chain"

    def _fused(self) -> list:
        """The fused adapters, in work order (base-first)."""
        fused = self.__dict__.get("_fused_list")
        if fused is None:
            modes = _adapter_modes(type(self), self._fuse_adapters)
            fused = [self._adapter_of(c) for c in reversed(type(self).__mro__)
                     if modes.get(c) == "fused"]
            self._fused_list = fused
        return fused

    def _program_body(self):
        """The program, unjitted: the kernel, then (if ``adapting``) every fused adapter in work
        order. Returns the raw output, the adapted state (the raw one when not adapting), the
        adaptation state and the adapters' records (zeros when not adapting)."""
        fused = self._fused()

        def program(state, astate, adapting):
            raw = self.kernel(state)

            def adapt(args):
                astate, st = args
                recs = {}
                for ad in fused:
                    a, st, rec = ad.step(astate[ad.name], st, StepInfo(pre=state, raw=raw))
                    astate = {**astate, ad.name: a}
                    recs[ad.name] = rec
                return astate, st, recs

            def skip(args):
                shapes = jax.eval_shape(adapt, args)[2]
                return args[0], args[1], jax.tree.map(
                    lambda s: jnp.zeros(s.shape, s.dtype), shapes)

            astate, adapted, recs = jax.lax.cond(adapting, adapt, skip, (astate, raw))
            return raw, adapted, astate, recs

        return program

    def _program(self):
        """One compiled program for both phases (:meth:`_program_body`, jitted)."""
        if self._program_jit is None:
            self._program_jit = jax.jit(self._program_body())
        return self._program_jit

    def _program_astate(self, state, adapting: bool) -> dict:
        """The fused adapters' state for this call: created (and kept) at the first warmup
        iteration; outside warmup, a throwaway of the right shape if there is none yet."""
        out = {}
        for ad in self._fused():
            a = self._astate.get(ad.name)
            if a is None:
                a = self._adapter_state_for(ad, state) if adapting else ad.init(state)
            out[ad.name] = a
        return out

    def _stash_adapter_records(self, name: str, rec: dict, rows: int = 1) -> None:
        """Adapter records ride with the iteration's record: copied in its one prefetch."""
        self._adapter_pending[name] = (rec, rows)

    # --- windows (docs/design/02, "Windows") ---

    def _windowed(self) -> bool:
        """Do ``warmup``/``sample`` run windows? Only with ``window_size > 1``, a class whose
        per-iteration host work all has a window form (:func:`_window_capable`), and a loop
        nobody has patched on this instance (a capture wrapping ``postprocess``, a recording
        ``_postprocess_hooks`` or ``_kernel_jit`` must see every iteration)."""
        if self._window_size <= 1:
            return False
        d = self.__dict__
        if any(k in d for k in ("step", "preprocess", "postprocess", "_preprocess_hooks",
                                "_postprocess_hooks")):
            return False
        if d.get("_kernel_jit") is not d.get("_built_kernel_jit"):
            return False
        return _window_capable(type(self), self._fuse_adapters)

    def _window_ready(self) -> bool:
        """Can the current state be carried through a window? Its loop carries one signature, so a
        kernel whose transition changes the state's (none in the library; a Gibbs-only sampler's
        ``log_prob`` once went ``()`` -> ``(1,)``) takes single steps until it stops changing.
        Checked by one trace, until it first holds."""
        if self.__dict__.get("_window_signature_ok"):
            return True
        ok = _avals(jax.eval_shape(self.kernel, self.state)) == _avals(self.state)
        self._window_signature_ok = ok
        return ok

    def _window(self):
        """The compiled window: a ``lax.while_loop`` over the program body with a traced trip
        count ``n``, iteration ``i`` taking its RNG draw from ``draws[i]`` and writing its record
        row (:meth:`_window_row`) into row ``i`` of buffers ``window_size`` deep. Every window
        length --- warmup or sampling, cut short by a boundary or a refill --- is one executable;
        rows past ``n`` stay zero (padding the commit ignores).

        Not a ``lax.scan`` with each slot masked by ``lax.cond(i < n, ...)``: that puts the kernel
        --- its trajectory loops included --- inside a conditional, which on the GPU cost 24% per
        gradient on parallel-tempered bci (an 8 MB state copied inside the loops) and nothing on
        a single chain. The loop has no conditional around the kernel and runs at the plain
        scan's speed (gpu_windows/PREDICTIONS.md, "Diagnostic read")."""
        if self._window_jit is None:
            body = self._program_body()
            width = self._window_size

            def window(state, astate, draws, n, adapting):
                def live(st, a, d):
                    raw, adapted, a2, recs = body(st._replace(rng_draw=d), a, adapting)
                    return adapted, a2, self._window_row(adapted, recs)

                first = jax.tree.map(lambda x: x[0], draws)
                shapes = jax.eval_shape(live, state, astate, first)[2]
                rows = jax.tree.map(lambda x: jnp.zeros((width,) + x.shape, x.dtype), shapes)

                def more(c):
                    return c[0] < n

                def step(c):
                    i, st, a, rows = c
                    d = jax.tree.map(lambda x: jax.lax.dynamic_index_in_dim(x, i, keepdims=False),
                                     draws)
                    st, a, row = live(st, a, d)
                    rows = jax.tree.map(
                        lambda buf, r: jax.lax.dynamic_update_index_in_dim(buf, r, i, 0), rows, row)
                    return i + 1, st, a, rows

                _, st, a, rows = jax.lax.while_loop(
                    more, step, (jnp.zeros((), jnp.int32), state, astate, rows))
                return st, a, rows

            self._window_jit = jax.jit(window)
        return self._window_jit

    def _window_row(self, state, recs) -> dict:
        """One iteration's record, traced (what :meth:`_collect_record` and the window-aware
        hooks read): every diagnostic, the step size, the fused adapters' records, the retained
        draw, labels and score, the derived quantities' inputs, and :meth:`_window_rows`."""
        row = {"diag": dict(getattr(state, "diagnostics", None) or {}), "recs": recs,
               "sample": self._retained_sample(state), "hooks": self._window_rows(state)}
        step = getattr(state, "step_size", None)
        if step is not None:
            row["step_size"] = step
        if self.model.discrete_dim:
            row["discrete"] = self._retained_discrete(state)
        if self._save_gradients:
            score = self._current_score(state)
            if score is not None:
                row["score"] = score
        if self._save_generated:
            row["generated"] = self._generated_inputs(state)
        return row

    def _window_advance(self, k: int) -> int:
        """Run one window of at most ``k`` iterations in the current phase (fewer if the RNG
        buffer refills sooner or ``k`` exceeds ``window_size``), commit its records, and return
        how many ran."""
        buf = self._rng_buffer
        k = min(int(k), self._window_size, buf.available())
        adapting = self._phase is Phase.WARMUP
        draws = self._rng_draw_class(**buf.take(k, self._window_size))
        state = self.state
        if any(self._astate.get(ad.name) is None for ad in self._fused()):
            # an adapter's state is created from the first iteration's input, as in step()
            state = state._replace(rng_draw=jax.tree.map(lambda x: x[0], draws))
        astate = self._program_astate(state, adapting)
        st, astate, rows = self._window()(self.state, astate, draws, k, adapting)
        if adapting:
            self._astate.update(astate)
        self.state = st
        self._commit_window(jax.device_get(rows), k)
        return k

    def _commit_window(self, rows: dict, n: int) -> None:
        """The window's ``n`` records, appended as ``n`` per-iteration commits would have (the
        same values in the same order), then the window-aware hooks."""
        sampling = self._phase is Phase.SAMPLING
        self._iteration += n
        if not sampling:
            self._warmup_seen += n
        diag = dict(rows["diag"])
        if "step_size" in rows:
            diag["step_size"] = rows["step_size"]
        for k, v in diag.items():
            # an owned block: its rows must not pin the window's (on CPU, device) buffer
            self._diag.setdefault(k, []).extend(np.array(v[:n]))
        self._diag_phase.extend([sampling] * n)
        if sampling:
            # Owned copies, one per row: a view would pin the window's whole array (on the CPU
            # backend, the device buffer itself; see _collect_record).
            def rows_of(x):
                return [np.array(r) for r in x[:n]]
            self._samples.extend(rows_of(rows["sample"]))
            if "discrete" in rows:
                self._discrete_samples.extend(rows_of(rows["discrete"]))
            if "score" in rows:
                self._gradients.extend(rows_of(rows["score"]))
            if "generated" in rows:
                fl, it = jax.device_get(self._generated_window()(*rows["generated"]))
                self._generated_float.extend(rows_of(fl))
                self._generated_int.extend(rows_of(it))
        else:
            for name, rec in rows["recs"].items():
                if n == 1:
                    self._store_adapter_records(name, {k: v[0] for k, v in rec.items()})
                else:
                    self._store_adapter_records(name, {k: v[:n] for k, v in rec.items()}, n)
        self._window_hooks(rows["hooks"], n)

    def _generated_window(self):
        """The derived quantities of a window's draws: the per-draw function mapped over the
        window's rows (padding rows included, and discarded)."""
        if self._generated_window_jit is None:
            gen = self.summary_model.generated_flat
            self._generated_window_jit = jax.jit(
                lambda s, d, key: jax.lax.map(lambda x: gen(*x), (s, d, key)))
        return self._generated_window_jit

    def step(self):
        """Advance the chain by one iteration."""
        pre = self.state = self.preprocess(self.state)
        if self._fused():
            adapting = self._phase is Phase.WARMUP
            raw, adapted, astate, recs = self._program()(
                pre, self._program_astate(pre, adapting), adapting)
            if adapting:
                self._astate.update(astate)
                for name, rec in recs.items():
                    self._stash_adapter_records(name, rec)
            self.state = raw
            self._step_ctx = _StepCtx(pre, raw, adapted if adapting else None)
        else:
            self.state = self._kernel_jit(self.state)
            self._step_ctx = _StepCtx(pre, self.state)
        # Inside sample(), the previous transition's record is copied to the host only now, while
        # this kernel runs on the device (nothing the kernel reads depends on it).
        self._flush_pending()
        self.state = self.postprocess(self.state)
        return self.state

    # ------------------------------------------------------------------ #
    # Drivers                                                            #
    # ------------------------------------------------------------------ #

    def initialize(self):
        """Set a reasonable starting point (position, step size) before warmup.

        Runs the ``_initialize_hooks`` chain of any initialization mixins (e.g. a ``U(-2, 2)``
        coordinate draw and a step-size line search). A no-op with no such mixins. Call it once,
        before ``warmup``; it does not step the chain or run adaptation."""
        if self._iteration != 0:
            raise RuntimeError("initialize() must be called before warmup()/sample()")
        self.state = self._initialize_hooks(self.state)
        log.debug("initialized: log_prob %s, step size %s",
                  _fmt(getattr(self.state, "log_prob", None), ".6g"),
                  _fmt(getattr(self.state, "step_size", None)))
        return self

    def compile(self):
        """Compile the transition kernel now, instead of inside the first warmup iteration.

        Runs the jitted kernel once on the current state and **discards the result**. The kernel
        is a pure function of the state, so nothing changes: no RNG is consumed (the per-step draw
        is already part of the state), the chain does not move, and every later draw is
        bit-identical to a run without this call. What it buys is attribution: a large model's
        kernel can take tens of seconds to compile, and otherwise that lands in the first warmup
        iteration and reads as per-iteration cost (on the bci LGCP, 4-8 ms of the measured warmup
        overhead per iteration). With a persistent compilation cache configured
        (``jax_compilation_cache_dir``), a repeat run loads it here instead.

        A kernel whose output has different shapes or dtypes from its input (none in the library
        does: every kernel keeps the state's signature, ``tests/test_discrete.py``) is run once
        more on its own output, so the signature the loop will actually call is compiled too. The
        other jitted pieces (the RNG buffer, adaptation updates, derived quantities) still compile
        on first use; they are small. Under windows the executable compiled is the window, run
        with no live slot (``k = 0``: nothing moves, no draw is consumed). Call it after
        :meth:`initialize` (which may compile its own line search) and before :meth:`warmup`.
        Returns ``self``.
        """
        t = time.perf_counter()

        def avals(tree):
            leaves, treedef = jax.tree.flatten(tree)
            return str(treedef), [(np.shape(x), np.result_type(x),
                                   bool(getattr(x, "weak_type", False))) for x in leaves]

        if self._windowed() and self._window_ready():
            # The one executable both phases run, every window length: no live slot here.
            draws = self._rng_draw_class(**self._rng_buffer.take(0, self._window_size))
            out = self._window()(self.state, self._program_astate(self.state, False), draws, 0,
                                 False)
            what = (f"window of {self._window_size} iteration(s) with {len(self._fused())} "
                    f"fused adapter(s)")
        elif self._fused():
            # The one program both phases run (warmup and sampling share it via a traced flag).
            out = self._program()(self.state, self._program_astate(self.state, False), False)
            what = f"kernel with {len(self._fused())} fused adapter(s)"
        else:
            out = self._kernel_jit(self.state)
            if avals(out) != avals(self.state):
                out = self._kernel_jit(out)
            what = "kernel"
        jax.block_until_ready(out)
        log.info("%s compiled in %.1f s", what, time.perf_counter() - t)
        return self

    def warmup(self, n: int | None = None):
        """Run adapting iterations whose samples are discarded.

        ``n`` is an *upper bound*: a termination mixin (see
        :mod:`mimcs.adaptation.termination`) can end warmup earlier, once the chain looks to be
        mixing well. With no such mixin ``should_stop()`` is always false and this runs exactly
        ``n`` iterations, as it always has. ``n=None`` means "run until the criterion fires or the
        mixin's own budget is exhausted", and needs a termination mixin to say what that budget is.
        """
        self._phase = Phase.WARMUP
        n = self._warmup_budget() if n is None else int(n)
        log.debug("warmup starting, up to %d iteration(s)", n)
        completed, stopped = 0, False
        before = self.should_stop() if n > 0 else False
        windowed = self._windowed()
        while completed < n:
            boundary = self._boundary_after(self._warmup_seen)
            if windowed and self._window_ready():
                # A window never runs past the next boundary: should_stop() is asked exactly where
                # the per-iteration loop could have seen it flip.
                left = n - completed
                if boundary is not None:
                    left = min(left, boundary - self._warmup_seen)
                completed += self._window_advance(left)
            else:
                self.step()
                completed += 1
            now = self.should_stop()
            if now != before and boundary != self._warmup_seen:
                raise RuntimeError(
                    f"should_stop() changed its answer at warmup iteration {self._warmup_seen}, "
                    f"which no mixin declared as a boundary (the next declared one was "
                    f"{boundary}): a mixin overriding should_stop() must say where it can flip, "
                    f"through _next_boundary()")
            before = now
            if now:
                stopped = True
                break
        self._warmup_end_hooks(completed, stopped)
        log.info("warmup finished after %d/%d iteration(s)%s; step size %s",
                 completed, n, " (stopped early)" if stopped else "",
                 _fmt(getattr(self.state, "step_size", None)))
        return self

    def sample(self, n: int):
        """Run ``n`` iterations with adaptation frozen, retaining the samples.

        Returns what :meth:`get_samples` returns --- the draws keyed by parameter name.
        """
        if self._phase is not Phase.SAMPLING:
            self.state = self._finalize_hooks(self.state)   # freeze adapted quantities
            log.debug("adaptation frozen; sampling phase begins")
        self._phase = Phase.SAMPLING
        # Pipelined store: in sampling no adaptation reads the host, so each transition's record
        # is committed one step late, after the next kernel has been dispatched --- the host copies
        # then overlap the device work instead of idling it. Bit-identical: the same values are
        # stored in the same order, and the store is complete again before anything reads it.
        self._pipeline = True
        try:
            if self._windowed():
                left = int(n)
                while left > 0:
                    if self._window_ready():
                        left -= self._window_advance(left)
                    else:
                        self.step()
                        left -= 1
            else:
                for _ in range(int(n)):
                    self.step()
        finally:
            self._pipeline = False
            self._flush_pending()
        self.state = self._sample_end_hooks(self.state)
        log.info("sampled %d iteration(s): %d draw(s) retained, acceptance rate %.3f",
                 int(n), len(self._samples), self.acceptance_rate())
        return self.get_samples()

    @property
    def is_adapting(self) -> bool:
        return self._phase is Phase.WARMUP

    def get_samples(self, *, transformed: bool = True, generated: bool = True) -> dict:
        """The retained draws, keyed by parameter name --- ``{name: (n_draws, *ambient_shape)}``.

        A model's derived quantities join the same dict, under their own names: its
        ``transformed parameters`` unless ``transformed=False``, its ``generated quantities``
        unless ``generated=False`` (``docs/design/08``). An ``int`` quantity stays integer.

        Discrete parameters appear in the same dict, keyed the same way, with an **integer**
        dtype. A scalar parameter comes out ``(n,)``, a vector one ``(n, d)``. This is the shape worth
        working in: the values are in *sample* space, so they are the model's own quantities, and
        naming them removes the need to know where each parameter sits in the flat layout.

        :meth:`get_samples_flat` returns the same draws as one ``(n_draws, ambient_dim)`` array,
        which is what the test harness and anything doing linear algebra across parameters wants.
        """
        draws = self.model.unpack_draws(self.get_samples_flat())
        if self.model.discrete_dim:
            draws.update(self.model.unpack_discrete_draws(self.get_discrete_flat()))
        kinds = (("transformed",) if transformed else ()) + (("generated",) if generated else ())
        if kinds and self._save_generated:
            draws.update(self.summary_model.unpack_generated_draws(
                *self.get_generated_flat(), kinds=kinds))
        return draws

    def get_generated_flat(self) -> tuple:
        """The derived quantities of the retained draws as ``(float_block, int_block)``,
        ``(n_draws, generated_float_dim)`` and ``(n_draws, generated_int_dim)`` --- the flat layout
        :meth:`~mimcs.model.Model.unpack_generated_draws` reads. Width-0 blocks when the model has
        none, or ``save_generated=False``."""
        m = self.summary_model
        if not self._generated_float:
            return (np.empty((0, getattr(m, "generated_float_dim", 0))),
                    np.empty((0, getattr(m, "generated_int_dim", 0)), dtype=np.int32))
        return np.stack(self._generated_float), np.stack(self._generated_int)

    def _after_discrete(self, state, log_prob):
        """Restore whatever the *continuous* kernel caches, after a Gibbs sweep moved the labels.

        Cooperative, and terminal here: a sampler that caches nothing beyond ``log_prob`` just
        records the sweep's own value. :class:`~mimcs.hmc.BaseHMC` overrides it, because it caches
        each potential's value **and gradient** at the current coordinate, and those are gradients
        of ``pi(. | old labels)``. Left stale, the next trajectory integrates the wrong density ---
        with the right shapes, a plausible acceptance rate and nothing raising.

        Only ever called by :class:`~mimcs.samplers.DiscreteMetropolisWithinGibbs`; a model with
        no discrete parameters never reaches it.

        The sweep's value is per lane, ``(L,)``; it is stored in the state's own ``log_prob``
        shape, a scalar for an untempered chain. Stored as ``(1,)``, it changed the kernel's
        signature after the first transition, so the kernel compiled twice under a Gibbs-only
        sampler and three times under Gibbs + :class:`~mimcs.samplers.RandomWalkMH` (whose
        acceptance diagnostics then broadcast to ``(1,)`` as well).
        """
        return state._replace(log_prob=jnp.reshape(log_prob, jnp.shape(state.log_prob)))

    def _retained_discrete(self, state):
        """The part of the discrete draw worth storing --- the whole block, ordinarily.

        The discrete counterpart of :meth:`_retained_sample`, and the hook a sampler whose target
        is wider than what it reports would override.
        """
        return state.discrete

    def _retained_sample(self, state):
        """The part of the draw worth storing --- the whole thing, for an ordinary sampler.

        The hook exists for a sampler whose target is wider than what it reports: parallel
        tempering runs on the K-fold product but keeps only the cold chain, and narrowing **here**
        rather than when the draws are read means the other ``K-1`` rungs are never stored at all.
        :meth:`_current_score` has always done this for the gradient; this is its counterpart for
        the sample.
        """
        return state.sample

    def get_samples_flat(self) -> np.ndarray:
        """The retained draws as one ``(n_draws, ambient_dim)`` array, in the model's layout."""
        if not self._samples:
            return np.empty((0, self.model.ambient_dim))
        return np.stack(self._samples)

    def get_discrete_flat(self) -> np.ndarray:
        """The retained discrete draws as one ``(n_draws, discrete_dim)`` **integer** array.

        The counterpart of :meth:`get_samples_flat` for the discrete block, kept separate for the
        same reason the state keeps two arrays: these are labels, and folding them into the float
        matrix would lose the one property that makes them labels. Empty (width 0) for a model
        with no discrete parameters.
        """
        if not self._discrete_samples:
            return np.empty((0, self.model.discrete_dim), dtype=np.int32)
        return np.stack(self._discrete_samples)

    def get_gradients(self):
        """The saved per-sample total scores (gradient of the log-density in coordinate space),
        shape ``(n_samples, coord_dim)`` --- or ``None`` if gradient saving was disabled
        (``save_gradients=False``) or the algorithm has no gradient (e.g. random-walk MH)."""
        if not self._gradients:
            return None
        return np.stack(self._gradients)

    # ------------------------------------------------------------------ #
    # Uniform diagnostics store                                          #
    # ------------------------------------------------------------------ #

    def _diag_values(self, key: str, *, warmup: bool = False,
                     sampling: bool = True) -> np.ndarray:
        """Per-transition values recorded for ``key``, filtered to the selected phase(s)."""
        vals = self._diag.get(key)
        if not vals:
            return np.empty((0,))
        keep = [(sampling and s) or (warmup and not s) for s in self._diag_phase]
        return np.asarray([v for v, k in zip(vals, keep) if k])

    def diagnostics(self, phase: str = "sampling") -> dict:
        """All per-transition diagnostics as a dict of arrays. ``phase`` is ``"sampling"`` (default),
        ``"warmup"``, or ``"all"``. Keys depend on the sampler (e.g. ``accepted``, ``accept_prob``,
        ``step_size``; NUTS adds ``diverging``, ``tree_depth``, ``n_leaves``, ``grad_evals`` ...)."""
        warmup, sampling = phase in ("warmup", "all"), phase in ("sampling", "all")
        return {k: self._diag_values(k, warmup=warmup, sampling=sampling) for k in self._diag}

    def acceptance_rate(self) -> float:
        a = self._diag_values("accepted")
        return float(np.mean(a)) if a.size else float("nan")

    def warmup_step_sizes(self) -> np.ndarray:
        """The step-size value after each warmup iteration (empty if none recorded)."""
        return self._diag_values("step_size", warmup=True, sampling=False).astype(float)

    def mean_n_leaves(self) -> float:
        """Mean trajectory size (leapfrog steps / leaves) over sampling (nan if untracked)."""
        v = self._diag_values("n_leaves")
        return float(np.mean(v)) if v.size else float("nan")

    def total_grad_evals(self, *, include_warmup: bool = False,
                         include_sampling: bool = True) -> float:
        """Total gradient evaluations over the selected phase(s) --- the HMC cost proxy for
        efficiency (ESS per gradient evaluation)."""
        v = self._diag_values("grad_evals", warmup=include_warmup, sampling=include_sampling)
        return float(np.sum(v))

    @property
    def summary_model(self):
        """The model the **retained** draws belong to --- what :meth:`summary` evaluates against.

        Its own model for an ordinary sampler. A sampler that narrows what it keeps overrides
        this to match: parallel tempering runs on the K-fold product but retains the cold chain
        (:class:`~mimcs.pt.ProductSpaceMixin`), so the draws, the scores *and* the model handed to
        ``summarize`` must all be that chain's.
        """
        return self.model

    def summary(self, collapse: int | None = 20):
        """Evaluate the drawn samples: a posterior summary plus per-feature diagnostics.

        Derived quantities (``transformed parameters``, ``generated quantities``) get posterior
        rows and no diagnostics. ``collapse``: a quantity with more than this many coordinates is
        reported on one line per table (``None``: never collapse) --- see
        :class:`mimcs.summary.Summary`.

        Returns a :class:`mimcs.summary.Summary` (also cached on ``self._summary``) that renders as
        two tables --- per-coordinate means / credible intervals, and per-feature ESS, split-R-hat
        and a target-aware **Stein z**. The saved coordinate-space gradients are reused when
        available (pulled back to the ambient score through the frozen chart); a gradient-free
        sampler recomputes the score from the model. Call after :meth:`sample`.
        """
        from ..summary import summarize
        draws = self.get_samples_flat()
        if len(draws) == 0:
            raise RuntimeError("summary() needs draws: call sample() first")
        st = self.state
        self._summary = summarize(
            self.summary_model, draws, self.acceptance_rate(),
            coord_score=self.get_gradients(),
            chart_hyperparams=st.chart_hyperparams, chart_indices=st.chart_indices,
            discrete_draws=(self.get_discrete_flat()
                            if self.summary_model.discrete_dim else None),
            derived=(self.summary_model.unpack_generated_draws(*self.get_generated_flat())
                     if self._save_generated else None),
            collapse=collapse)
        return self._summary


def _adapter_modes(cls, fuse: bool) -> dict:
    """``{adapter-mixin class: "fused" | "in_chain"}`` for a sampler class. Walks the MRO from
    the base upward --- postprocess work order --- and fuses the adapters met before the first
    legacy ``_postprocess_hooks``; every later one runs in-chain, after the legacy work below it."""
    key = (cls, fuse)
    modes = _MODES.get(key)
    if modes is None:
        modes, legacy = {}, not fuse
        for c in reversed(cls.__mro__):
            hook = vars(c).get("_postprocess_hooks")
            if hook is None or c is BaseSampler:
                continue
            if is_adapter_hook(hook):
                modes[c] = "in_chain" if legacy else "fused"
            else:
                legacy = True
        _MODES[key] = modes
    return modes


_MODES: dict = {}


def _undeclared_stop(cls) -> bool:
    """Does some class in ``cls``'s MRO override ``should_stop`` without also declaring
    ``_next_boundary``? (Then every iteration counts as a boundary.)"""
    hit = _UNDECLARED.get(cls)
    if hit is None:
        hit = any("should_stop" in vars(c) and "_next_boundary" not in vars(c)
                  for c in cls.__mro__ if c is not BaseSampler)
        _UNDECLARED[cls] = hit
    return hit


_UNDECLARED: dict = {}


def _window_capable(cls, fuse: bool) -> bool:
    """Can ``cls`` run windows? Every adapter fused, no class but the base with a
    ``_preprocess_hooks`` (it would have to run between iterations), every legacy
    ``_postprocess_hooks`` paired with its own window form (``_window_hooks``: an observer, like
    termination, that can take a window's rows afterwards), and declared stopping boundaries."""
    key = (cls, fuse)
    ok = _WINDOWABLE.get(key)
    if ok is None:
        modes = _adapter_modes(cls, fuse)
        ok = fuse and not _undeclared_stop(cls) and all(m == "fused" for m in modes.values())
        for c in cls.__mro__:
            if not ok:
                break
            if c is BaseSampler:
                continue
            own = vars(c)
            hook = own.get("_postprocess_hooks")
            if "_preprocess_hooks" in own or (
                    hook is not None and not is_adapter_hook(hook) and "_window_hooks" not in own):
                ok = False
        _WINDOWABLE[key] = ok
    return ok


_WINDOWABLE: dict = {}


def make_sampler_class(*bases, name: str | None = None) -> type:
    """Assemble a concrete sampler class from mixins and a base algorithm class.

    List adaptation mixins first (highest MRO priority) and the base algorithm class
    last, e.g. ``make_sampler_class(RobbinsMonroStepSize, DiagonalCovariance, RandomWalkMH)``.
    """
    if name is None:
        name = "".join(b.__name__ for b in bases)
    return type(name, tuple(bases), {})
