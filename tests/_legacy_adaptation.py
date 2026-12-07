"""The legacy (host-side NumPy) adaptation mixins, frozen as the replay oracle's reference.

Verbatim copies of the classes as they stood at dev ``1a59beb`` (round 1) and ``03dd8d7`` (round 2:
low-rank, shaped metric, unit vector), before GPU-plan Stage 2 point 3 ported them to :class:`~mimcs.samplers.adapters.Adapter` s (``tests/_replay.py``). Only the imports
are new: those below, and two relative imports inside methods made absolute. Do not edit the class bodies: their value is that they are the old code. The
building blocks they call (``_ScoreBlock``, ``_PerUnitClip``, ``_make_kl_step``, ``SpreadTracker``,
...) stay in the library, where the still-legacy shaped metric and low-rank mass use them.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from mimcs._host import gather_host, host_array, total_score
from mimcs._logging import get_logger
from mimcs.samplers.base import Phase
from mimcs.adaptation._stochastic import rm_gain, DEFAULT_KAPPA, DEFAULT_N0
from mimcs.adaptation._ema import ema_options, tree_ema
from mimcs.adaptation._geometric import MAX_LOG_STEP, SpreadTracker
from mimcs.adaptation.discrete_marginal import WIDE_SUPPORT
from mimcs.adaptation.discrete_random_walk import DEFAULT_TARGET_ACCEPT, _REPORT_EMA
from mimcs.adaptation.metric import (_PerUnitClip, _make_geometric_step, _make_kl_step,
                                     _make_log_change, _trust_region)
from mimcs.adaptation.score_mass import _ScoreBlock
# round 2 (dev 03dd8d7): the low-rank mass, the shaped metric, the unit-vector centering
from mimcs.adaptation.lowrank_mass import _LowRankBlock
from mimcs.adaptation._subspace import make_tracker, tracker_kwargs
from mimcs.adaptation.unit_vector import _geodesic_step, _householder_for
from mimcs.model import SphereChart, UnitVectorParameter

log = get_logger("tests.legacy_adaptation")


# --- mimcs/adaptation/step_size.py @ 1a59beb -----------------------------------

class RobbinsMonroStepSize:
    """Mixin: adapt ``state.step_size`` to hit a target acceptance probability."""

    def _init_hooks(self, **kwargs):
        self._target_accept = float(kwargs.get("target_accept", 0.234))
        # Default rate normalizes a Bernoulli(alpha0) accept-prob "gradient".
        a0 = self._target_accept
        default_rate = 1.0 / math.sqrt(a0 * (1.0 - a0))
        self._ss_rate = float(kwargs.get("step_size_adapt_rate", default_rate))
        self._ss_kappa = float(kwargs.get("step_size_adapt_kappa", 0.6))
        self._ss_n0 = float(kwargs.get("step_size_adapt_n0", 5.0))
        self._ss_accelerated = bool(kwargs.get("accelerated", False))
        self._ss_count = 0
        self._ss_prev_sign = 0          # last nonzero sign of the error (Kesten trick)
        super()._init_hooks(**kwargs)
        log.debug("step-size adaptation: target acceptance %.3f, gain %.3g (n + %.1f)^-%.2f%s",
                  self._target_accept, self._ss_rate, self._ss_n0, self._ss_kappa,
                  ", Kesten-accelerated" if self._ss_accelerated else "")

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        super()._warmup_end_hooks(completed, stopped)
        # Usually a scalar, but a parallel-tempering chain that accepts independently at each
        # temperature adapts one step size per rung (doc 13); report the worst of them, which is
        # the one that would stall the chain.
        steps = np.atleast_1d(np.asarray(self.state.step_size, float))
        step = float(steps.min())
        gain = self._ss_rate * (self._ss_count + self._ss_n0) ** (-self._ss_kappa)
        if not math.isfinite(step) or step <= 0.0:
            log.warning("step-size adaptation ended at a non-positive or non-finite step size "
                        "(%g) after %d update(s); the chain cannot move from here", step,
                        self._ss_count)
        else:
            log.debug("step-size adaptation ended at %.4g after %d update(s) (final gain %.3g)",
                      step, self._ss_count, gain)

    def _step_size_signal(self, state):
        """The acceptance signal step-size adaptation is driven toward ``target_accept``. The base
        mixin uses the real trajectory acceptance; a line-search variant overrides this to use a
        coarse-level proxy (see :class:`LineSearchStepSizeAdaptation`)."""
        return state.diagnostics["accept_prob"]

    def _postprocess_hooks(self, state):
        state = super()._postprocess_hooks(state)
        if self._phase is not Phase.WARMUP:
            return state

        error = self._step_size_signal(state) - self._target_accept
        if self._ss_accelerated:
            # Advance the counter only when the error changes sign (Kesten). One ``float`` here,
            # not two: each is a blocking device-to-host sync.
            err = float(error)
            sign = int(math.copysign(1.0, err)) if err != 0.0 else 0
            if self._ss_prev_sign != 0 and sign != 0 and sign != self._ss_prev_sign:
                self._ss_count += 1
            if sign != 0:
                self._ss_prev_sign = sign
        else:
            self._ss_count += 1

        gain = self._ss_rate * (self._ss_count + self._ss_n0) ** (-self._ss_kappa)
        # Deliberately *not* under ``jax.jit``. Isolated, the compiled form of these five
        # dispatches is ~5x faster; end to end it was measured **20% slower** on a 200-d model
        # (warmup 7.34s -> 8.79s, reproduced across runs and isolated by reverting this line
        # alone). At three flops the per-call dispatch of a jitted function costs more than the
        # eager ops it replaces, and eager dispatch is asynchronous where the jit call is not.
        new_log = jnp.log(state.step_size) + gain * error
        return state._replace(step_size=jnp.exp(new_log))


# --- mimcs/adaptation/step_size.py @ 1a59beb -----------------------------------

class LineSearchStepSizeAdaptation(RobbinsMonroStepSize):
    """Step-size adaptation for the WALNUTS line-search integrators.

    Ordinary acceptance-driven adaptation fails for :class:`~mimcs.hmc.LineSearchIntegrator`: the
    integrator refines until the energy error is within budget, so the real acceptance is ~1
    regardless of the macro step size, and ``step_size`` runs away upward (forcing the finest
    scales every step). Instead this mixin drives ``step_size`` toward ``target_accept`` using the
    integrator's *proxy* acceptance (``state.proxy_accept_prob``) --- the acceptance the coarsest
    level would give if adaptive integration were not needed (``docs/design/06``). The real
    acceptance still governs the actual Metropolis / multinomial accept; only adaptation changes.
    """

    def _step_size_signal(self, state):
        return state.diagnostics["proxy_accept_prob"]


# --- mimcs/adaptation/discrete_marginal.py @ 1a59beb ---------------------------

class DiscreteMarginalAdaptation:
    """Mixin: adapt the discrete proposal to each coordinate's learned marginal pmf.

    Compose it **left of** :class:`~mimcs.samplers.SystematicScanMetropolisWithinGibbs`, which is the
    sweep that reads what this writes::

        cls = make_sampler_class(RobbinsMonroStepSize, DiscreteMarginalAdaptation,
                                 SystematicScanMetropolisWithinGibbs, NUTS)

    Inert on a model with no discrete parameters, and it adds **no RNG draw components** --- the
    sweep already draws the uniform an inverse-CDF search consumes --- so composing it is
    stream-neutral.

    Args:
        discrete_lambda: how much uniform to mix into the learned marginal,
            ``p = (1 - lambda) * p_hat + lambda / n_i`` (default 0.05). This is not cosmetic: a
            zero entry would make a value **unproposable**, which does not break detailed balance
            but does break *irreducibility* --- the chain would then target the posterior
            restricted to whatever it happened to visit during warmup, and no diagnostic in this
            library would flag it. Mixing bounds ``p`` away from both 0 and 1 (the upper bound
            matters too: the Hastings term contains ``log1p(-p)``). ``lambda = 1`` recovers the
            uniform proposal exactly, so the knob spans the whole design; ``lambda = 0`` is
            refused.
        discrete_min_samples: iterations to accumulate before writing a table (default 10).
        discrete_adapt_n0, discrete_adapt_kappa: the shared Robbins--Monro gain schedule.
    """

    def _init_hooks(self, **kwargs):
        self._dm_lambda = float(kwargs.get("discrete_lambda", 0.05))
        if not 0.0 < self._dm_lambda <= 1.0:
            raise ValueError(
                f"discrete_lambda must be in (0, 1], got {self._dm_lambda!r}. It may not be 0: a "
                f"value the chain never visited during warmup would get proposal probability 0 "
                f"and become unreachable, which silently restricts the target rather than "
                f"raising. Use a small positive value (default 0.05); 1.0 is the uniform "
                f"proposal.")
        self._dm_min_samples = int(kwargs.get("discrete_min_samples", 10))
        self._dm_n0 = float(kwargs.get("discrete_adapt_n0", DEFAULT_N0))
        self._dm_kappa = float(kwargs.get("discrete_adapt_kappa", DEFAULT_KAPPA))
        self._dm_count = 0
        self._dm_hat: dict | None = None      # lazily allocated once the supports are known
        self._dm_update = None                # cached jit; see _dm_make_update
        #: the per-parameter update methods, read from the same kwarg the sweep reads. Ownership
        #: is a pure function of ``(model, methods)``, so this mixin derives it itself rather than
        #: asking the sweep --- which is composed to its *right* and has not been initialised yet.
        self._dm_methods = kwargs.get("discrete_update")
        super()._init_hooks(**kwargs)

    # --- which parameters this mixin owns ---

    @property
    def _dm_owned(self) -> list:
        """The discrete parameters whose update method actually reads a proposal table.

        The discrete peer of ``[k for k in self.kinetics if k.mass_mode in (...)]``: every
        per-block adaptation in this library selects its own units by a tag on them, and an
        exact-conditional-Gibbs parameter has no proposal to adapt. Before this filter existed the
        mixin was all-or-nothing, which is why ``discrete_proposal_rule`` used to let the **widest**
        parameter decide for the whole model.
        """
        from mimcs.samplers.discrete_updates import build_discrete_updaters
        owned = {u.name for u in build_discrete_updaters(self.model, self._dm_methods)
                 if u.uses_proposal_table}
        # Two values (or one): the proposal is the flip whatever the table, so there is nothing
        # to learn, and a learned table only adds float noise to the Hastings term (module doc).
        return [p for p in self.model.discrete_parameters
                if p.name in owned and int(p.upper_value - p.lower_value + 1) > 2]

    # --- the lane axis (1 ordinarily, one per rung under tempering) ---

    @property
    def _dm_lanes(self) -> int:
        return int(getattr(self.model, "n_temperatures", 1))

    @property
    def _dm_lane_dim(self) -> int:
        return self.model.discrete_dim // self._dm_lanes

    # --- the update, compiled once ---

    def _dm_make_update(self):
        """One jitted step for the whole model: fold in the draw, then regularize.

        Compiled once and reused, rather than dispatched primitive by primitive per parameter per
        iteration. Eager JAX dispatch is the tax this codebase has paid before (the tempered
        ladder reseed, the classifier's logistic fit), and it is entirely avoidable here: the dict
        structure is fixed for the run, so one ``jax.jit`` covers every parameter.
        """
        blocks = [(p.name, *self.model.discrete_block(p.name), int(p.lower_value),
                   int(p.upper_value - p.lower_value + 1))
                  for p in self._dm_owned]
        lam = self._dm_lambda
        L, n = self._dm_lanes, self._dm_lane_dim

        def update(hat, discrete, gain):
            # `(L, n)`: one lane untempered, one per rung under tempering. `discrete_block` gives
            # the slice within a *lane*, so the column slice is the same at every temperature.
            z = discrete.reshape(L, n)
            new_hat, tables = {}, {}
            for name, start, stop, lo, ni in blocks:
                onehot = jax.nn.one_hot(z[:, start:stop] - lo, ni, dtype=float)   # (L, size, ni)
                h = hat[name] + gain * (onehot - hat[name])
                new_hat[name] = h
                tables[name] = (1.0 - lam) * h + lam / ni
            return new_hat, tables

        return jax.jit(update)

    # --- adaptation ---

    def _postprocess_hooks(self, state):
        state = super()._postprocess_hooks(state)
        model = self.model
        if not model.discrete_dim or self._phase is not Phase.WARMUP:
            return state

        if self._dm_hat is None:
            owned = self._dm_owned
            if not owned:
                # Every discrete parameter uses a method with no proposal to adapt. Say so once:
                # the mixin is then pure overhead, and the factory would normally not compose it.
                log.info("discrete marginal adaptation: no parameter uses a proposal table worth "
                         "learning (each is on an exact conditional update, or has two values, "
                         "where the proposal is the flip anyway); nothing to adapt.")
            self._dm_hat = {
                p.name: jnp.full((self._dm_lanes, p.size,
                                  int(p.upper_value - p.lower_value + 1)),
                                 1.0 / int(p.upper_value - p.lower_value + 1), float)
                for p in owned}
            self._dm_update = self._dm_make_update() if owned else None
            wide = [(p.name, int(p.upper_value - p.lower_value + 1))
                    for p in owned
                    if int(p.upper_value - p.lower_value + 1) > WIDE_SUPPORT]
            for name, ni in wide:
                size = next(p.size for p in owned if p.name == name)
                log.warning(
                    "discrete marginal adaptation: '%s' has %d values, so its table is %d x %d "
                    "(%.3g MB) and each value will collect only ~1/%d of the draws. The learned "
                    "marginal is unlikely to be worth much this wide --- consider leaving this "
                    "mixin off, or raising the warmup length.",
                    name, ni, size, ni, size * ni * 4 / 1e6, ni)
            log.debug("discrete marginal adaptation over %d parameter(s) %s; tables written from "
                      "iteration %d on, lambda %.3g", len(owned),
                      [p.name for p in owned], self._dm_min_samples + 1,
                      self._dm_lambda)

        # Placed after the allocation block, not inside it: `_dm_hat` is `{}` rather than `None`
        # once that block has run, so an early return from inside it would be taken on the first
        # iteration only and every later one would reach a `None` update function.
        if not self._dm_hat:
            return state

        self._dm_count += 1
        gain = rm_gain(self._dm_count, self._dm_n0, self._dm_kappa)
        self._dm_hat, tables = self._dm_update(self._dm_hat, state.discrete, gain)

        if self._dm_count > self._dm_min_samples:
            # Merged, not replaced: dict-valued state fields are shared by convention, so another
            # mixin adapting a different parameter's proposal must not be clobbered.
            state = state._replace(
                discrete_proposal_params={**state.discrete_proposal_params, **tables})
        return state

    # --- reporting ---

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        """Report how far the learned marginals actually moved off uniform.

        The number that matters is the **normalized entropy**: 1 means the marginals came out
        uniform, i.e. the adaptation found nothing and this mixin bought nothing. That is the
        expected and correct outcome on a well-separated problem, and it is what distinguishes
        "no gain because there was none to get" from "no gain because the estimator is broken" ---
        a distinction a timing comparison alone cannot make.
        """
        super()._warmup_end_hooks(completed, stopped)
        if not self._dm_hat:
            return
        for name, h in self._dm_hat.items():
            p = np.asarray(h, dtype=float)                     # (L, size, ni)
            ni = p.shape[-1]
            if ni < 2:
                continue
            ent = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0.0), axis=-1)
            per_lane = np.mean(ent, axis=-1) / np.log(ni)      # (L,)
            norm = float(per_lane[0])                          # the cold chain, or the only one
            if len(per_lane) > 1:
                log.info("discrete marginal '%s' after %d update(s): mean normalized entropy "
                         "per rung %s (1.0 = uniform; a hotter rung should be flatter)",
                         name, self._dm_count, np.array2string(per_lane, precision=3))
            else:
                log.info("discrete marginal '%s' after %d update(s): mean normalized entropy "
                         "%.3f (1.0 = uniform, i.e. nothing learned)",
                         name, self._dm_count, norm)
            if norm > 0.999:
                log.warning(
                    "discrete marginal '%s' is still uniform to within rounding: the learned "
                    "proposal is doing nothing, so this mixin is pure overhead on this model.",
                    name)


# --- mimcs/adaptation/discrete_random_walk.py @ 1a59beb ------------------------

class DiscreteRandomWalkAdaptation:
    """Mixin: adapt each random-walk coordinate's proposal scale toward a target acceptance.

    Compose it **left of** :class:`~mimcs.samplers.SystematicScanMetropolisWithinGibbs`::

        cls = make_sampler_class(DiscreteRandomWalkAdaptation, SystematicScanMetropolisWithinGibbs, NUTS)

    It owns only the parameters whose update method is ``"random_walk"``, read from the same
    ``discrete_update`` kwarg the sweep reads, and is inert on every other model. It adds no RNG draw
    components, so composing it is stream-neutral.

    Args:
        discrete_rw_target_accept: target acceptance probability of a genuine proposal (1/3).
        discrete_rw_adapt_rate: gain multiplier (default ``1/sqrt(target (1 - target))``).
        discrete_rw_adapt_kappa: gain decay exponent (0.6, the step-size mixin's).
        discrete_rw_adapt_n0: gain offset (5.0).
    """

    def _init_hooks(self, **kwargs):
        t = float(kwargs.get("discrete_rw_target_accept", DEFAULT_TARGET_ACCEPT))
        if not 0.0 < t < 1.0:
            raise ValueError(f"discrete_rw_target_accept must be in (0, 1), got {t!r}")
        self._rw_target = t
        self._rw_rate = float(kwargs.get("discrete_rw_adapt_rate", 1.0 / math.sqrt(t * (1.0 - t))))
        self._rw_kappa = float(kwargs.get("discrete_rw_adapt_kappa", 0.6))
        self._rw_n0 = float(kwargs.get("discrete_rw_adapt_n0", 5.0))
        self._rw_methods = kwargs.get("discrete_update")
        self._rw_count = 0
        self._rw_walks = None           # lazily: the model's random-walk updaters
        self._rw_update = None          # cached jit
        self._rw_pooled = {}            # {name: EMA of pooled acceptance, a JAX scalar}
        super()._init_hooks(**kwargs)

    def _rw_owned(self) -> list:
        """The random-walk updaters, derived from ``(model, methods)`` exactly as the sweep does."""
        if self._rw_walks is None:
            from mimcs.samplers.discrete_updates import build_discrete_updaters
            self._rw_walks = [u for u in build_discrete_updaters(self.model, self._rw_methods)
                              if u.records_accept]
        return self._rw_walks

    def _rw_make_update(self, walks):
        """One jitted step for every random-walk parameter; the dict structure is fixed for the run."""
        bounds = [(u.name, *u.log_scale_bounds) for u in walks]
        target, ema = self._rw_target, _REPORT_EMA

        def update(entries, pooled, gain):
            new, new_pooled = {}, {}
            for name, lo, hi in bounds:
                e = entries[name]
                n = e["n_proposed"]
                alpha_bar = e["accept_sum"] / jnp.maximum(n, 1.0)
                # A coordinate with no genuine proposal this iteration (every step clamped onto
                # itself) carries no information about its scale, so it is left where it is.
                step = jnp.where(n > 0, gain * (alpha_bar - target), 0.0)
                new[name] = {**e, "log_scale": jnp.clip(e["log_scale"] + step, lo, hi)}
                tot = jnp.sum(n)
                pooled_now = jnp.where(tot > 0, jnp.sum(e["accept_sum"]) / jnp.maximum(tot, 1.0),
                                       pooled[name])
                new_pooled[name] = (1.0 - ema) * pooled[name] + ema * pooled_now
            return new, new_pooled

        return jax.jit(update)

    def _postprocess_hooks(self, state):
        state = super()._postprocess_hooks(state)
        if not self.model.discrete_dim or self._phase is not Phase.WARMUP:
            return state
        walks = self._rw_owned()
        if not walks:
            return state
        if self._rw_update is None:
            self._rw_update = self._rw_make_update(walks)
            self._rw_pooled = {u.name: jnp.asarray(self._rw_target, float) for u in walks}
            log.debug("discrete random-walk adaptation over %s: target acceptance %.3f, gain "
                      "%.3g (n + %.1f)^-%.2f", [u.name for u in walks], self._rw_target,
                      self._rw_rate, self._rw_n0, self._rw_kappa)
        self._rw_count += 1
        gain = self._rw_rate * (self._rw_count + self._rw_n0) ** (-self._rw_kappa)
        params = state.discrete_proposal_params
        entries, self._rw_pooled = self._rw_update(
            {u.name: params[u.name] for u in walks}, self._rw_pooled, gain)
        # Merged, not replaced: another method's proposal entry must not be clobbered.
        return state._replace(discrete_proposal_params={**params, **entries})

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        """Report where each random walk's scale settled, and say plainly when it hit a clip."""
        super()._warmup_end_hooks(completed, stopped)
        if not self._rw_count:
            return
        params = self.state.discrete_proposal_params
        for u in self._rw_owned():
            rho = np.asarray(params[u.name]["log_scale"], dtype=float)      # (L, size)
            lo, hi = u.log_scale_bounds
            step = 1.0 + np.exp(rho)
            per_rung = np.median(step, axis=-1)
            pooled = float(self._rw_pooled[u.name])
            log.info("discrete random walk '%s' after %d update(s): median mean step %s "
                     "(range %.3g..%.3g), acceptance %.2f against target %.2f",
                     u.name, self._rw_count,
                     f"{per_rung[0]:.3g}" if len(per_rung) == 1
                     else np.array2string(per_rung, precision=3),
                     float(step.min()), float(step.max()), pooled, self._rw_target)
            floor = float(np.mean(rho <= lo + 1e-6))
            if floor > 0:
                log.info("discrete random walk '%s': %.0f%% of coordinate(s) sit at the +-1 walk. "
                         "That is the expected outcome next to a bound holding most of the mass, "
                         "where no step size reaches the target acceptance; it is the intended "
                         "fallback, not a failure.", u.name, 100 * floor)
            cap = float(np.mean(rho >= hi - 1e-6))
            if cap > 0 and not u.bounded:
                log.warning("discrete random walk '%s': %.0f%% of coordinate(s) reached the "
                            "largest mean step (%.3g) and still accept above target. A scale that "
                            "wants to be larger suggests an improper or extraordinarily wide "
                            "posterior for this integer.", u.name, 100 * cap, 1.0 + math.exp(hi))


# --- mimcs/adaptation/score_mass.py @ 1a59beb ----------------------------------

class ScoreMassAdaptation:
    """Mixin: SGD-adapt each diagonal/dense block's mass to its score covariance (KL), or under
    ``mass_target="geometric"`` to its geometric mean with the moves' spread."""

    def _init_hooks(self, **kwargs):
        self._sm_n0 = float(kwargs.get("score_mass_n0", DEFAULT_N0))
        self._sm_kappa = float(kwargs.get("score_mass_kappa", DEFAULT_KAPPA))
        self._sm_clip_frac = float(kwargs.get("score_mass_clip_frac", 0.1))
        self._sm_center_grad = bool(kwargs.get("score_mass_center_grad", True))
        # Constant multiplier c on the mass SGD learning rate c*(n0+n)^-kappa. Default 1; may be
        # a float or the string "1/d" (resolved per block to 1/dim).
        self._sm_lr_const = kwargs.get("score_mass_lr_const", 1.0)
        # Mass smoothing (an EMA of the raw iterate) is OPTIONAL and OFF BY DEFAULT, as for every (non-learned)
        # mass adaptation (mimcs.adaptation._ema): `mass_ema` freezes the EMA for sampling, and
        # `mass_ema_warmup` also lets it drive warmup (and implies `mass_ema`).
        self._sm_ema, self._sm_ema_warmup = ema_options(kwargs)
        # The fitted target: the score covariance, or its geometric mean with a spread
        # (``mass_target="geometric"``, the module docstring and :mod:`._geometric`).
        # The spread's options and window (the kernel's start coordinates; :mod:`._geometric`).
        self._sm_track = SpreadTracker(kwargs)
        self._sm_target, self._sm_spread = self._sm_track.target, self._sm_track.spread
        self._sm_dense_step = kwargs.get("score_mass_dense_step", "cholesky")
        self._sm_keep_clip = bool(kwargs.get("score_mass_keep_clip_history", False))
        self._sm_count = 0
        self._sm_blocks: dict | None = None    # {kinetic id: _ScoreBlock}
        super()._init_hooks(**kwargs)

    def _target_label(self):
        return ("score" if self._sm_target == "score"
                else f"geometric ({self._sm_spread} spread)")

    def _score_kinetics(self):
        """The diagonal- and dense-mass kinetic blocks this mixin adapts (may be empty when
        every block carries a learned metric, adapted by :class:`MetricAdaptation` instead)."""
        return [k for k in self.kinetics if k.mass_mode in ("diagonal", "dense")]

    def warmup_log_clip(self, block_id=None, stat: str = "median") -> np.ndarray:
        """A block's clip-threshold trajectory (the sole / first block if ``block_id`` is None).

        One scalar per warmup iteration. A diagonal block's threshold is PER COORDINATE (a ``(d,)``
        vector each iteration, see :class:`_ScoreBlock`); ``stat`` picks its cross-coordinate
        ``"median"`` (default), ``"min"`` or ``"max"`` at each iteration, so a caller that just
        wants "is it converging" (the diagnostic plot, the tests) gets a single 1-D trajectory, and
        the spread across coordinates is there too. A dense block's single threshold is all three.
        The raw per-coordinate history is kept only with ``score_mass_keep_clip_history=True``, on
        the block object (``self._sm_blocks[block_id].log_clip_history``).
        """
        col = {"median": 0, "min": 1, "max": 2}.get(stat)
        if col is None:
            raise ValueError(f"stat={stat!r}; expected 'median', 'min' or 'max'")
        blocks = self._sm_blocks or {}
        if block_id is None:
            block_id = next(iter(blocks), None)
        stats = blocks[block_id].log_clip_stats if block_id in blocks else []
        return np.asarray([row[col] for row in stats], dtype=float)

    def _preprocess_hooks(self, state):
        state = super()._preprocess_hooks(state)
        self._sm_track.capture(state)
        return state

    def _host_prefetch(self, state) -> list:
        """What this hook will read on the host this iteration (``mimcs._host``)."""
        out = super()._host_prefetch(state)
        if self._phase is Phase.WARMUP and self._score_kinetics():
            out.append(total_score(self, state))
            if self._sm_track.active:
                out += [state.coordinate, self._sm_track.pre]
        return out

    def _postprocess_hooks(self, state):
        # The spread is read off the kernel's own output, before any other mixin's hook can
        # re-express the coordinate (e.g. a chart re-centring).
        spread = None
        if self._sm_track.active and self._phase is Phase.WARMUP:
            spread = self._sm_track.observe(state, host=lambda x: host_array(self, x)).u
        state = super()._postprocess_hooks(state)
        if self._phase is not Phase.WARMUP:
            return state

        kinetics = self._score_kinetics()
        if not kinetics:            # every block is a learned metric -> nothing for this mixin
            return state
        if self._sm_blocks is None:
            self._sm_blocks = {}
        self._sm_count += 1
        total_grad = host_array(self, total_score(self, state))     # one copy for every block
        new = {}
        for k in kinetics:
            score = np.asarray(gather_host(k, total_grad), dtype=float)
            if k.id not in self._sm_blocks:
                c = self._sm_lr_const
                c = 1.0 / score.shape[0] if isinstance(c, str) and c == "1/d" else float(c)
                self._sm_blocks[k.id] = _ScoreBlock(
                    k.mass_mode, score.shape[0], self._sm_n0, self._sm_kappa,
                    self._sm_clip_frac, self._sm_center_grad, self._sm_ema,
                    mass_lr_const=c, target=self._sm_target, spread=self._sm_spread,
                    dense_step=self._sm_dense_step, keep_clip_history=self._sm_keep_clip)
                log.debug("%s-mass adaptation started on block %r: %s mass over %d "
                          "coordinate(s), lr constant %.3g, centring %s, smoothing %s",
                          self._target_label(), k.id, k.mass_mode, score.shape[0], c,
                          "on" if self._sm_center_grad else "off",
                          "on" if self._sm_ema else "off")
            b = self._sm_blocks[k.id]
            u = None if spread is None else np.asarray(k._gather(spread), dtype=float)
            raw = b.update(score, self._sm_count, u)                  # advance the raw iterate
            # warmup uses the raw iterate, unless mass_ema_warmup: then the EMA drives it.
            new[k.id] = jnp.asarray(b.frozen()) if self._sm_ema_warmup else raw
        return state._replace(ham_params={**state.ham_params, **new})

    def _finalize_hooks(self, state):
        """Freeze each block's EMA mass for sampling, under ``mass_ema`` (see :mod:`._ema`)."""
        state = super()._finalize_hooks(state)
        if self._sm_blocks:
            frozen = {kid: jnp.asarray(b.frozen())
                      for kid, b in self._sm_blocks.items() if b.frozen() is not None}
            if frozen:
                state = state._replace(ham_params={**state.ham_params, **frozen})
                log.debug("froze the smoothed score mass of block(s) %s after %d update(s)",
                          sorted(frozen), self._sm_count)
            else:
                log.debug("score mass frozen at its last raw iterate (%d update(s); smoothing "
                          "is off)", self._sm_count)
        return state


# --- mimcs/adaptation/metric.py @ 1a59beb --------------------------------------

class MetricAdaptation:
    """Mixin: SGD-adapt the kinetic's learned diagonal-metric parameters during warmup."""

    def _init_hooks(self, **kwargs):
        self._metric_kappa = float(kwargs.get("metric_adapt_kappa", DEFAULT_KAPPA))
        self._metric_n0 = float(kwargs.get("metric_adapt_n0", DEFAULT_N0))
        self._metric_clip_frac = float(kwargs.get("metric_clip_frac", 0.1))
        self._metric_center_grad = bool(kwargs.get("metric_center_grad", False))
        # An EMA of the params frozen for sampling (ON by default here, unlike the other masses:
        # the raw last iterate is unsafe to sample with) / also driving warmup (off).
        # ShapedMetricAdaptation reads the same keys with the same defaults.
        self._metric_ema_on, self._metric_ema_warmup = ema_options(kwargs, sample_default=True)
        self._metric_count = 0
        self._metric_clips: dict = {}                  # _PerUnitClip per block id
        self._metric_log_clip: dict[str, float] = {}   # running log-quantile per block id (view)
        self._metric_shared_clip: dict = {}            # ditto, one per shared leaf, per block id
        self._metric_mean_grad = None                  # running mean of the score (centring)
        self._metric_step_fns: dict = {}               # jitted grad step per block id
        self._metric_params: dict = {}                 # raw SGD iterate per block id (Python-side)
        self._metric_ema: dict = {}                    # EMA of the params per block id (mass_ema)
        self._metric_nonfinite: dict = {}              # skipped (non-finite) updates per block id
        # The fitted target (``mass_target``, as for the constant masses): the score's KL, or the
        # geometric mean with the spread of the kernel's moves (:mod:`._geometric`). The spread's
        # window keeps start coordinates, so the spread term is evaluated at both endpoints.
        self._metric_track = SpreadTracker(kwargs, learned=True)
        self._metric_spread_mean = None                # running mean of u (centring)
        self._metric_change_fns: dict = {}             # jitted log-M change per block id
        self._metric_capped: dict = {}                 # trust-region binds per block id
        super()._init_hooks(**kwargs)

    def metric_nonfinite_count(self, block_id: str | None = None) -> int:
        """How many (iteration, coordinate) pairs were skipped because that coordinate's KL-loss
        gradient was not finite --- the clip is now per coordinate (see the module docstring), so
        this counts individual coordinate-skips, not whole-block-step skips: one warmup iteration
        with 5 pathological coordinates out of 2000 adds 5, not 1.

        Non-zero means some coordinate's metric evaluated to ``inf``/``nan`` --- almost always a
        pathological *initial* metric (e.g. a regression fit whose ``exp`` overflows), since the
        guard keeps every coordinate's parameters finite thereafter. A persistently rising count
        says (some of) the metric never became usable, not that the guard is working."""
        if block_id is not None:
            return int(self._metric_nonfinite.get(block_id, 0))
        return int(sum(self._metric_nonfinite.values()))

    def _learned_blocks(self):
        return [k for k in self.kinetics if getattr(k, "is_learned", False)]

    def _make_step(self, block):
        """A jitted step for one learned block: the KL-loss gradient, the per-coordinate gradient
        norm, and one norm per **shared** leaf (see :func:`_make_kl_step`). Under the geometric
        target the loss is :meth:`~mimcs.hmc.block_riemannian.LearnedDiagonalBlock.geometric_loss`
        with the same gradient bookkeeping."""
        if self._metric_track.active:
            c = self._metric_track.c
            return _make_geometric_step(
                lambda p, q, qn, qo, labels, score, u: block.geometric_loss(
                    p, q, qn, qo, labels, score, u, c), block.size)
        return _make_kl_step(
            lambda p, q, labels, score, lr: block.metric_loss(p, q, labels, score), block.size)

    def _preprocess_hooks(self, state):
        state = super()._preprocess_hooks(state)
        self._metric_track.capture(state)
        return state

    def _spread_u(self, spread, lr):
        """The spread vector the loss sees: centred by its running mean for the marginal spread
        (that *is* the covariance) or under ``metric_center_grad`` (as the score is)."""
        u = spread.u
        if self._metric_track.spread == "marginal" or self._metric_center_grad:
            if self._metric_spread_mean is None:
                self._metric_spread_mean = np.zeros_like(u)
            centred = u - self._metric_spread_mean
            self._metric_spread_mean += lr * centred
            u = centred
        return jnp.asarray(u)

    def _postprocess_hooks(self, state):
        # The spread is read off the kernel's own output, before any other hook can change it.
        spread = (self._metric_track.observe(state)
                  if self._metric_track.active and self._phase is Phase.WARMUP else None)
        state = super()._postprocess_hooks(state)
        if self._phase is not Phase.WARMUP:
            return state
        blocks = self._learned_blocks()
        if not blocks:
            return state

        self._metric_count += 1
        lr = rm_gain(self._metric_count, self._metric_n0, self._metric_kappa)
        score = total_score(self, state)               # total potential gradient at q

        # Centre the score by its running mean (E[score] -> 0 at stationarity) so the metric
        # fits the gradient covariance rather than its second moment.
        if self._metric_center_grad:
            score_np = np.asarray(score, dtype=float)
            if self._metric_mean_grad is None:
                self._metric_mean_grad = np.zeros_like(score_np)
            delta = score_np - self._metric_mean_grad
            score = jnp.asarray(delta)
            self._metric_mean_grad += lr * delta          # SA running mean

        q = state.coordinate
        # The labels are the *current* draw's and consistent with the score: the Gibbs sweep runs
        # inside `kernel`, and `BaseHMC._after_discrete` re-seeds `potential_grads` under the new
        # labels before this hook sees them --- so (q, labels, score) is a coherent triple.
        labels = getattr(state, "discrete", None)
        lr_j = jnp.asarray(lr, float)
        geo = None
        if spread is not None:
            geo = (jnp.asarray(spread.q_new), jnp.asarray(spread.q_old), self._spread_u(spread, lr))
        new_ham = dict(state.ham_params)
        for k in blocks:
            if k.id not in self._metric_clips:
                clip = _PerUnitClip(state.ham_params[k.id], k.size)
                self._metric_clips[k.id] = clip
                self._metric_log_clip[k.id] = clip.log_clip
                self._metric_shared_clip[k.id] = clip.shared_clip
                self._metric_step_fns[k.id] = self._make_step(k)
                self._metric_params[k.id] = state.ham_params[k.id]   # seed the raw iterate
                log.debug("learned-metric adaptation started on block %r (%d coordinate(s), "
                          "%d parameter(s)/coordinate, per-coordinate clip threshold init "
                          "log %d%s)", k.id, k.size, clip.p, max(clip.p, 1),
                          f", plus {len(clip.shared_sizes)} shared leaf/leaves "
                          f"{clip.shared_sizes}" if clip.shared_sizes else "")
            clip = self._metric_clips[k.id]

            # SGD advances the raw iterate (kept Python-side so Polyak averaging of the *written*
            # params does not feed back into the descent).
            params = self._metric_params[k.id]
            if geo is None:
                g, gnorm, shared_norms = self._metric_step_fns[k.id](params, q, labels, score, lr_j)
            else:
                g, gnorm, shared_norms = self._metric_step_fns[k.id](params, q, geo[0], geo[1],
                                                                    labels, score, geo[2])
            gain = rm_gain(self._metric_count, self._metric_n0, self._metric_kappa)
            old = params
            params, n_bad, applied = clip.update(params, g, gnorm, shared_norms, lr, gain,
                                                 self._metric_clip_frac)
            if geo is not None and applied:
                # Trust region (_geometric.MAX_LOG_STEP): the geometric gradient is unbounded on
                # both sides, and through a far-from-mode transient the clip threshold climbs.
                if k.id not in self._metric_change_fns:
                    self._metric_change_fns[k.id] = _make_log_change(
                        lambda p, x, lab, k=k: k._log_mass(x, lab, p))
                change = self._metric_change_fns[k.id](old, params, labels, q, geo[0], geo[1])
                params, bound = _trust_region(old, params, change)
                if bound:
                    self._metric_capped[k.id] = self._metric_capped.get(k.id, 0) + 1
            self._metric_log_clip[k.id] = clip.log_clip
            self._metric_shared_clip[k.id] = clip.shared_clip
            # `metric_nonfinite_count`'s "(iteration, coordinate)" contract is about the
            # per-coordinate units; a shared leaf's skip counts as one (see `_PerUnitClip`).
            if n_bad:
                self._metric_nonfinite[k.id] = self._metric_nonfinite.get(k.id, 0) + n_bad
                log.debug("learned metric %r: skipped %d non-finite KL-gradient unit(s) "
                          "at warmup iteration %d (%d skipped so far); those units' "
                          "metric evaluated to inf/nan", k.id, n_bad, self._metric_count,
                          self._metric_nonfinite[k.id])
            if not applied:
                new_ham[k.id] = (self._metric_ema.get(k.id, params) if self._metric_ema_warmup
                                 else params)
                continue
            self._metric_params[k.id] = params
            if self._metric_ema_on:
                self._metric_ema[k.id] = (params if k.id not in self._metric_ema else
                                          tree_ema(self._metric_ema[k.id], params, lr))
            # warmup uses the raw iterate, unless mass_ema_warmup: then the EMA drives it.
            new_ham[k.id] = self._metric_ema[k.id] if self._metric_ema_warmup else params

        return state._replace(ham_params=new_ham)

    def _finalize_hooks(self, state):
        """Freeze the EMA of the metric parameters for sampling, under ``mass_ema``."""
        state = super()._finalize_hooks(state)
        if self._metric_ema_on and self._metric_ema:
            state = state._replace(ham_params={**state.ham_params, **self._metric_ema})
            log.debug("froze the EMA metric of block(s) %s after %d update(s)",
                      sorted(self._metric_ema), self._metric_count)
        skipped = self.metric_nonfinite_count()
        if skipped:
            log.warning(
                "learned metric: %d adaptation step(s) over %d warmup iteration(s) were skipped "
                "for a non-finite KL gradient (per block: %s). The metric evaluated to inf/nan "
                "there --- usually a pathological initial fit; a count that kept rising means it "
                "never became usable.", skipped, self._metric_count,
                dict(self._metric_nonfinite))
        return state


# --- mimcs/adaptation/lowrank_mass.py @ 03dd8d7 --------------------------------

class LowRankAdaptation:
    """Mixin: adapt each :class:`~mimcs.hmc.LowRankQuadraticKinetic` block's diagonal-plus-rank-J
    mass to its score covariance (diagonal by log-mass SGD, low-rank by Sanger/Oja)."""

    def _init_hooks(self, **kwargs):
        self._lr_n0 = float(kwargs.get("lowrank_n0", DEFAULT_N0))
        self._lr_kappa = float(kwargs.get("lowrank_kappa", DEFAULT_KAPPA))
        self._lr_clip_frac = float(kwargs.get("lowrank_clip_frac", 0.1))
        self._lr_center_grad = bool(kwargs.get("lowrank_center_grad", True))
        self._lr_mass_lr_const = float(kwargs.get("lowrank_mass_lr_const", 1.0))
        self._lr_oja_const = float(kwargs.get("lowrank_oja_const", 1.0))
        self._lr_min_samples = int(kwargs.get("lowrank_min_samples", 50))
        self._lr_ema, self._lr_ema_warmup = ema_options(kwargs)   # both off by default
        # The rank-J tracker (``_subspace.TRACKERS``) and the held basis's knobs.
        self._lr_tracker = str(kwargs.get("lowrank_tracker", "held_basis"))
        self._lr_tracker_kwargs = tracker_kwargs(kwargs, "lowrank")
        self._lr_blocks: dict | None = None    # {kinetic id: _LowRankBlock}
        # The fitted target, shared with ScoreMassAdaptation (``mass_target``, :mod:`._geometric`).
        # The spread's options and window (the kernel's start coordinates; :mod:`._geometric`).
        self._lr_track = SpreadTracker(kwargs)
        self._lr_target, self._lr_spread = self._lr_track.target, self._lr_track.spread
        super()._init_hooks(**kwargs)

    def _lowrank_kinetics(self):
        """The low-rank kinetic blocks this mixin adapts (rank attribute, mass_mode None). A
        low-rank *shaped* metric block also has a ``rank`` but is adapted by
        :class:`~mimcs.adaptation.ShapedMetricAdaptation`, so it is excluded here."""
        return [k for k in self.kinetics
                if getattr(k, "rank", None) is not None and k.mass_mode is None
                and not getattr(k, "is_shaped", False)]

    def _preprocess_hooks(self, state):
        state = super()._preprocess_hooks(state)
        self._lr_track.capture(state)
        return state

    def _host_prefetch(self, state) -> list:
        """What this hook will read on the host this iteration (``mimcs._host``)."""
        out = super()._host_prefetch(state)
        if self._phase is Phase.WARMUP and self._lowrank_kinetics():
            out.append(total_score(self, state))
            if self._lr_track.active:
                out += [state.coordinate, self._lr_track.pre]
        return out

    def _postprocess_hooks(self, state):
        spread = None               # read off the kernel's output, before other hooks run
        if self._lr_track.active and self._phase is Phase.WARMUP:
            spread = self._lr_track.observe(state, host=lambda x: host_array(self, x)).u
        state = super()._postprocess_hooks(state)
        if self._phase is not Phase.WARMUP:
            return state
        kinetics = self._lowrank_kinetics()
        if not kinetics:
            return state
        if self._lr_blocks is None:
            self._lr_blocks = {}
        total_grad = host_array(self, total_score(self, state))     # one copy for every block
        new = {}
        for k in kinetics:
            score = np.asarray(gather_host(k, total_grad), dtype=float)
            if k.id not in self._lr_blocks:
                self._lr_blocks[k.id] = _LowRankBlock(
                    score.shape[0], k.rank, self._lr_n0, self._lr_kappa, self._lr_clip_frac,
                    self._lr_center_grad, self._lr_mass_lr_const, self._lr_oja_const,
                    self._lr_min_samples, self._lr_ema, self._lr_ema_warmup,
                    self._lr_tracker, self._lr_tracker_kwargs,
                    target=self._lr_target, spread=self._lr_spread)
                log.debug("low-rank mass adaptation started on block %r: %d coordinate(s), "
                          "rank %d, %s tracker, %s target", k.id, score.shape[0], k.rank,
                          self._lr_tracker, self._lr_target)
            u = None if spread is None else np.asarray(k._gather(spread), dtype=float)
            new[k.id] = self._lr_blocks[k.id].update(score, u)
        return state._replace(ham_params={**state.ham_params, **new})

    def _finalize_hooks(self, state):
        """Freeze each block's mass (the EMA of D under ``mass_ema``, final eigenvectors)."""
        state = super()._finalize_hooks(state)
        if self._lr_blocks:
            frozen = {kid: b.finalized() for kid, b in self._lr_blocks.items()}
            state = state._replace(ham_params={**state.ham_params, **frozen})
            log.debug("froze the low-rank mass of block(s) %s (%s diagonal, final "
                      "eigenvectors)", sorted(frozen), "EMA" if self._lr_ema else "raw")
        return state


# --- mimcs/adaptation/shaped_metric.py @ 03dd8d7 -------------------------------

class ShapedMetricAdaptation:
    """Mixin: adapt each shaped-metric block's ``D(x)`` (diagonal KL) and constant shape ``A``."""

    def _init_hooks(self, **kwargs):
        self._shp_kappa = float(kwargs.get("shaped_kappa", DEFAULT_KAPPA))
        self._shp_n0 = float(kwargs.get("shaped_n0", DEFAULT_N0))
        self._shp_clip_frac = float(kwargs.get("shaped_clip_frac", 0.1))
        self._shp_oja_const = float(kwargs.get("shaped_oja_const", 1.0))
        # The low-rank shape's tracker (``_subspace.TRACKERS``) and the held basis's knobs.
        self._shp_tracker = str(kwargs.get("shaped_tracker", "held_basis"))
        self._shp_tracker_kwargs = tracker_kwargs(kwargs, "shaped")
        self._shp_min_samples = int(kwargs.get("shaped_min_samples", 50))
        # Likewise `metric_center_grad` (off by default): fit covariances rather than second moments.
        self._shp_center_grad = bool(kwargs.get("metric_center_grad", False))
        self._shp_mean_grad = None        # running mean of the score (centring)
        # And the shared EMA keys, with MetricAdaptation's defaults: an EMA of D(x) frozen for
        # sampling (on) / also driving warmup and whitening A (off).
        self._shp_ema_on, self._shp_ema_warmup = ema_options(kwargs, sample_default=True)
        self._shp_ema: dict = {}          # EMA of the D-expr params per block id
        self._shp_count = 0
        self._shp_diag: dict = {}         # raw D-expr params per block id (Python-side SGD iterate)
        self._shp_clips: dict = {}        # _PerUnitClip per block id
        self._shp_step_fns: dict = {}     # jitted D-KL grad step per block id
        self._shp_shape: dict = {}        # shape adapter per block id (_ScoreBlock or a tracker)
        self._shp_nonfinite: dict = {}    # skipped (non-finite) D(x) units per block id
        # The fitted target (``mass_target``): under "geometric", D(x) takes the geometric loss and
        # the shape A is fitted on the D-whitened score *and* the D-whitened spread (_geometric).
        self._shp_track = SpreadTracker(kwargs, learned=True)
        self._shp_spread_mean = None      # running mean of u (centring)
        self._shp_change_fns: dict = {}   # jitted log-D change per block id
        self._shp_capped: dict = {}       # trust-region binds per block id
        super()._init_hooks(**kwargs)

    def shaped_nonfinite_count(self, block_id: str | None = None) -> int:
        """Non-finite ``D(x)`` gradient units skipped (as :meth:`MetricAdaptation.metric_nonfinite_count`)."""
        if block_id is not None:
            return int(self._shp_nonfinite.get(block_id, 0))
        return int(sum(self._shp_nonfinite.values()))

    def _shaped_blocks(self):
        return [k for k in self.kinetics if getattr(k, "is_shaped", False)]

    def _make_diag_step(self, block):
        """The shared KL step on the ``D(x)`` params, with the current shape as an argument (the
        geometric loss under ``mass_target="geometric"``)."""
        if self._shp_track.active:
            c = self._shp_track.c
            return _make_geometric_step(
                lambda dp, shape, q, qn, qo, labels, score, u: block.geometric_loss(
                    {"diag": dp, "shape": shape}, q, qn, qo, labels, score, u, c),
                block.size)
        return _make_kl_step(
            lambda dp, shape, q, labels, score, lr: block.metric_loss(
                {"diag": dp, "shape": shape}, q, labels, score),
            block.size)

    def _new_shape_adapter(self, block):
        if block.shape_kind == "dense":
            if self._shp_track.active:          # the geometric step on the whitened score/spread
                return _ScoreBlock("dense", block.size, self._shp_n0, self._shp_kappa,
                                   self._shp_clip_frac, False, False, target="geometric",
                                   spread=self._shp_track.spread)
            return _ScoreBlock("dense", block.size, self._shp_n0, self._shp_kappa,
                               self._shp_clip_frac, False, False)     # center off: we whiten here
        return make_tracker(self._shp_tracker, block.size, block.rank, self._shp_n0,
                            self._shp_kappa, self._shp_clip_frac, self._shp_oja_const,
                            **self._shp_tracker_kwargs)

    def _preprocess_hooks(self, state):
        state = super()._preprocess_hooks(state)
        self._shp_track.capture(state)
        return state

    def _postprocess_hooks(self, state):
        # The spread is read off the kernel's own output, before any other hook can change it.
        spread = (self._shp_track.observe(state)
                  if self._shp_track.active and self._phase is Phase.WARMUP else None)
        state = super()._postprocess_hooks(state)
        if self._phase is not Phase.WARMUP:
            return state
        blocks = self._shaped_blocks()
        if not blocks:
            return state

        self._shp_count += 1
        lr = rm_gain(self._shp_count, self._shp_n0, self._shp_kappa)
        q = state.coordinate
        labels = getattr(state, "discrete", None)
        total = total_score(self, state)                   # total potential gradient (the score)
        score_np = np.asarray(host_array(self, total), dtype=float)

        # Centre the score by its running mean (E[score] -> 0 at stationarity), exactly as
        # `MetricAdaptation` does under the same flag. The *same* centred score then feeds D(x)'s KL
        # step and A's whitening, so the shape sees the covariance its `lambda_j` is meant to track.
        if self._shp_center_grad:
            if self._shp_mean_grad is None:
                self._shp_mean_grad = np.zeros_like(score_np)
            delta = score_np - self._shp_mean_grad
            self._shp_mean_grad += lr * delta              # SA running mean
            score_np = delta
            total = jnp.asarray(delta)

        lr_j = jnp.asarray(lr, float)
        geo = None
        if spread is not None:
            u = spread.u
            # centred for the marginal spread (that *is* the covariance) or under
            # metric_center_grad, as the score is --- MetricAdaptation's rule
            if self._shp_track.spread == "marginal" or self._shp_center_grad:
                if self._shp_spread_mean is None:
                    self._shp_spread_mean = np.zeros_like(u)
                centred = u - self._shp_spread_mean
                self._shp_spread_mean += lr * centred
                u = centred
            geo = (jnp.asarray(spread.q_new), jnp.asarray(spread.q_old), u)
        new_ham = dict(state.ham_params)

        for k in blocks:
            if k.id not in self._shp_diag:
                self._shp_diag[k.id] = state.ham_params[k.id]["diag"]
                self._shp_clips[k.id] = _PerUnitClip(self._shp_diag[k.id], k.size)
                self._shp_step_fns[k.id] = self._make_diag_step(k)
                self._shp_shape[k.id] = self._new_shape_adapter(k)
                log.debug("shaped-metric adaptation started on block %r: %d coordinate(s), "
                          "%s shape, which starts after a %d-iteration D(x) burn-in",
                          k.id, k.size, k.shape_kind, self._shp_min_samples)
            shape_params = state.ham_params[k.id]["shape"]

            # 1) D(x): one per-unit clipped KL-SGD step on the raw D-expr iterate (MetricAdaptation's).
            diag = self._shp_diag[k.id]
            if geo is None:
                g, gnorm, shared_norms = self._shp_step_fns[k.id](diag, shape_params, q, labels,
                                                                 total, lr_j)
            else:
                g, gnorm, shared_norms = self._shp_step_fns[k.id](
                    diag, shape_params, q, geo[0], geo[1], labels, total, jnp.asarray(geo[2]))
            gain = rm_gain(self._shp_count, self._shp_n0, self._shp_kappa)
            old = diag
            diag, n_bad, applied = self._shp_clips[k.id].update(
                diag, g, gnorm, shared_norms, lr, gain, self._shp_clip_frac)
            if geo is not None and applied:          # trust region, as MetricAdaptation's
                if k.id not in self._shp_change_fns:
                    self._shp_change_fns[k.id] = _make_log_change(
                        lambda dp, x, lab, k=k: k._log_D(x, lab, dp))
                change = self._shp_change_fns[k.id](old, diag, labels, q, geo[0], geo[1])
                diag, bound = _trust_region(old, diag, change)
                if bound:
                    self._shp_capped[k.id] = self._shp_capped.get(k.id, 0) + 1
            if n_bad:
                self._shp_nonfinite[k.id] = self._shp_nonfinite.get(k.id, 0) + n_bad
                log.debug("shaped metric %r: skipped %d non-finite D(x) KL-gradient unit(s) at "
                          "warmup iteration %d (%d skipped so far)", k.id, n_bad,
                          self._shp_count, self._shp_nonfinite[k.id])
            if applied:
                self._shp_diag[k.id] = diag
                if self._shp_ema_on:
                    self._shp_ema[k.id] = (diag if k.id not in self._shp_ema else
                                           tree_ema(self._shp_ema[k.id], diag, lr))
            # The D(x) the chain is simulated with and that whitens A: the EMA under
            # `mass_ema_warmup` (A is then fitted under the metric the chain actually runs
            # with), else the raw iterate.
            drive = self._shp_ema.get(k.id, diag) if self._shp_ema_warmup else diag

            # 2) whiten the block score by that D(x); 3) adapt A after the D burn-in.
            adapter = self._shp_shape[k.id]
            if self._shp_count > self._shp_min_samples:
                # The second, **eager** metric evaluation --- outside the jitted step --- so it
                # needs the labels too, or `D` here would silently be evaluated under different
                # labels from the step's.
                D = np.asarray(k._D(q, labels, drive), dtype=float)
                h = score_np[k.s:k.e] / np.sqrt(D)          # D(x)^{-1/2}-whitened block score
                u_w = None
                if geo is not None:
                    # The spread whitened by the mean of D at its two endpoints --- the matrix
                    # counterpart of the diagonal loss's 1/2 (M(q_new) + M(q_old)), and the same
                    # pre-whitening as the constant low-rank block's sqrt(D) u.
                    D_new = np.asarray(k._D(geo[0], labels, drive), dtype=float)
                    D_old = np.asarray(k._D(geo[1], labels, drive), dtype=float)
                    u_w = np.asarray(geo[2], float)[k.s:k.e] * np.sqrt(0.5 * (D_new + D_old))
                if k.shape_kind == "dense":
                    adapter.update(h, self._shp_count, u_w)  # _ScoreBlock: A = Cov(h) or its GM
                    shape_out = jnp.asarray(adapter.K)
                else:
                    if u_w is None:                          # tracker: A = I + sum gamma vv^T
                        adapter.step(h, lr, self._shp_count)
                    else:                                    # gamma from the GM along each w_j
                        adapter.step(h, lr, self._shp_count, u_w / np.sqrt(self._shp_track.c))
                    shape_out = (jnp.asarray(adapter.W), jnp.asarray(adapter.gamma()))
            else:
                shape_out = shape_params                     # A = I while D(x) settles

            new_ham[k.id] = {"diag": drive, "shape": shape_out}

        return state._replace(ham_params=new_ham)

    def _finalize_hooks(self, state):
        """Freeze each shaped block's EMA ``D(x)`` for sampling under ``mass_ema``, keeping its
        shape."""
        state = super()._finalize_hooks(state)
        if self._shp_ema_on and self._shp_ema:
            ham = dict(state.ham_params)
            for bid, avg in self._shp_ema.items():
                ham[bid] = {"diag": avg, "shape": ham[bid]["shape"]}
            state = state._replace(ham_params=ham)
            log.debug("froze the EMA D(x) of shaped block(s) %s after %d update(s)",
                      sorted(self._shp_ema), self._shp_count)
        skipped = self.shaped_nonfinite_count()
        if skipped:
            log.warning(
                "shaped metric: %d D(x) adaptation unit(s) over %d warmup iteration(s) were "
                "skipped for a non-finite KL gradient (per block: %s) --- usually a pathological "
                "initial fit.", skipped, self._shp_count, dict(self._shp_nonfinite))
        return state


# --- mimcs/adaptation/unit_vector.py @ 03dd8d7 ---------------------------------

class UnitVectorCenteringAdaptation:
    """Mixin: fit each adaptive unit vector's stereographic chart (pole + scale) to the chain."""

    def _init_hooks(self, **kwargs):
        self._uv_target_frac = float(kwargs.get("unit_vector_target_frac", 0.5))
        self._uv_min_samples = int(kwargs.get("unit_vector_min_samples", 50))
        self._uv_n0 = float(kwargs.get("unit_vector_adapt_n0", DEFAULT_N0))
        self._uv_kappa = float(kwargs.get("unit_vector_adapt_kappa", DEFAULT_KAPPA))
        # (param index, param, ambient slice, coordinate slice) per adaptive unit vector. Both
        # slices are needed, and they are different lengths: the draw is read from the *sample*
        # (d components; the pole is a direction in ambient space) and the relabelled coordinate
        # is written back to the *coordinate* (d-1 of them).
        aoffs, coffs = self.model._ambient_offsets, self.model._coord_offsets
        self._uv_params = [
            (i, p, (int(aoffs[i]), int(aoffs[i + 1])), (int(coffs[i]), int(coffs[i + 1])))
            for i, p in enumerate(self.model.parameters)
            if isinstance(p, UnitVectorParameter) and p.adaptive]
        # Estimator state, on the Python object (as every other mixin keeps it): the pole and the
        # log-scale. Both are *published* into state.chart_hyperparams only once there are enough
        # draws to be worth recharting.
        self._uv_pole = {i: p.pole(p.init_hyperparams()) for i, p, _, _ in self._uv_params}
        self._uv_log_scale = {i: jnp.zeros(p.batch_shape, float)
                              for i, p, _, _ in self._uv_params}
        self._uv_count = 0
        super()._init_hooks(**kwargs)
        log.debug("UnitVectorCenteringAdaptation: fitting the chart of %d adaptive unit "
                  "vector(s) %s (target inside-fraction %.2f, recharting from iteration %d)",
                  len(self._uv_params), [p.name for _, p, _, _ in self._uv_params],
                  self._uv_target_frac, self._uv_min_samples + 1)

    def _postprocess_hooks(self, state):
        state = super()._postprocess_hooks(state)
        if self._phase is not Phase.WARMUP or not self._uv_params:
            return state

        self._uv_count += 1
        gain = rm_gain(self._uv_count, self._uv_n0, self._uv_kappa)
        new_hyperparams = list(state.chart_hyperparams)

        for i, p, (a_lo, a_hi), _ in self._uv_params:
            x = jnp.reshape(state.sample[a_lo:a_hi], p.ambient_shape)

            # The quantile is read under the chart the estimator currently believes in, which
            # is what keeps the two estimators consistent before the first chart is published.
            # (Once published this is exactly `state.coordinate`'s slice.)
            chart = SphereChart(householder=_householder_for(self._uv_pole_step(i, gain, x)),
                                log_scale=self._uv_log_scale[i])
            u = jnp.reshape(p.to_coordinate(x, chart), p.batch_shape + (p.d - 1,))
            inside = (jnp.sum(u * u, axis=-1) < 1.0).astype(float)
            self._uv_log_scale[i] = (
                self._uv_log_scale[i] + gain * (inside - self._uv_target_frac))
            new_hyperparams[i] = SphereChart(householder=chart.householder,
                                             log_scale=self._uv_log_scale[i])

        if self._uv_count <= self._uv_min_samples:
            return state

        # Relabel: hold the sample fixed and re-derive its coordinate under the new charts.
        new_coordinate = state.coordinate
        for i, p, (a_lo, a_hi), (c_lo, c_hi) in self._uv_params:
            new_coordinate = new_coordinate.at[c_lo:c_hi].set(
                p.to_coordinate(state.sample[a_lo:a_hi], new_hyperparams[i]))
        return self.state_at_coordinate(
            state, new_coordinate, sample=state.sample,
            hyperparams=tuple(new_hyperparams))

    def _uv_pole_step(self, i, gain, x):
        """One Robbins--Monro step of the pole along the geodesic toward ``-x``; returns the pole.

        Riemannian SGD on ``F(p) = 0.5 E[d(p, -x)^2]``, whose gradient is ``-Log_p(-x)``: the
        step is ``Exp_p(gain * Log_p(-x))``. Vectorized over an array of unit vectors, each with
        its own pole and its own draw.
        """
        self._uv_pole[i] = _geodesic_step(self._uv_pole[i], -x, gain)
        return self._uv_pole[i]

    def unit_vector_chart(self, name: str):
        """The fitted ``(pole, plane_offset)`` of parameter ``name`` --- for diagnostics/tests."""
        for i, p, _, _ in self._uv_params:
            if p.name == name:
                hyper = self.state.chart_hyperparams[i]
                return p.pole(hyper), p.plane_offset(hyper)
        raise KeyError(f"no adaptive unit-vector parameter named {name!r}")
