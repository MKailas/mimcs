"""The legacy (host-side NumPy) adaptation mixins, frozen as the replay oracle's reference.

Verbatim copies of the classes as they stood at dev ``1a59beb`` (round 1), ``03dd8d7`` (round 2:
low-rank, shaped metric, unit vector) and ``cee7354`` (round 3: covariance mass, relativistic mass,
Hessian softness, centering, the RWMH proposal covariance), and the parallel tempering machinery
(per-rung host loop, ladder) from ``ae19201``, before GPU-plan Stage 2 point 3 ported them to :class:`~mimcs.samplers.adapters.Adapter` s (``tests/_replay.py``). Only the imports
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
# round 3 (dev cee7354)
from mimcs.adaptation._cholesky import chol_update
from mimcs.adaptation._ema import LogEMA
# point 4 (dev ae19201)
from typing import Any, NamedTuple
from jax import Array
from mimcs.hmc.state import HamiltonianContext
from mimcs.samplers.adapters import AdapterRunner
from mimcs.pt.swaps import apply_swaps
from mimcs.pt.ladder import BETAS_KEY, betas_from_rho, rho_from_betas, OPTIMAL_SWAP_ACCEPT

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


# ======== round 3 (dev cee7354): covariance mass, relativistic mass, softness, centering,
# ======== the RWMH proposal covariance


# --- mimcs/adaptation/mass.py @ cee7354 -----------------------------------

@jax.jit
def _dense_update(chol, delta, gain):
    """Rank-one update of ``L`` for ``Cov <- (1 - gain) Cov + gain * delta delta^T``."""
    w = jnp.sqrt(gain / (1.0 - gain)) * delta
    return jnp.sqrt(1.0 - gain) * chol_update(chol, w)


class MassMatrixAdaptation:
    """Mixin: adapt ``state.ham_params[kinetic.id]`` to the target covariance."""

    def _init_hooks(self, **kwargs):
        self._mass_min_samples = int(kwargs.get("mass_min_samples", 50))
        self._mass_n0 = float(kwargs.get("mass_adapt_n0", DEFAULT_N0))
        self._mass_kappa = float(kwargs.get("mass_adapt_kappa", DEFAULT_KAPPA))
        self._mm_ema, self._mm_ema_warmup = ema_options(kwargs)   # both off by default
        self._mm_count = 0
        self._mm_mean = None    # {kinetic.id: running mean vector over its block}
        self._mm_stat = None    # {kinetic.id: variance vector or Cholesky factor}
        self._mm_ema_avg = {}     # {kinetic.id: LogEMA} of the written mass (mass_ema only)
        super()._init_hooks(**kwargs)

    def _postprocess_hooks(self, state):
        state = super()._postprocess_hooks(state)
        if self._phase is not Phase.WARMUP:
            return state

        # Adapt every quadratic (diagonal/dense) kinetic block over its own coordinate slice.
        adapted = [k for k in self.kinetics if k.mass_mode in ("diagonal", "dense")]
        if not adapted:
            return state

        x = state.coordinate
        if self._mm_mean is None:
            dim = x.shape[0]
            log.debug("covariance mass adaptation started on block(s) %s; the mass is written "
                      "from iteration %d on", [f"{k.id}[{k.mass_mode}]" for k in adapted],
                      self._mass_min_samples + 1)
            self._mm_mean = {k.id: jnp.zeros((k._size(dim),)) for k in adapted}
            # Each statistic starts at the kinetic's identity mass (var = 1 / L = I), which
            # the decreasing gain washes out -- and keeps a dense factor non-singular.
            self._mm_stat = {k.id: k.initial_mass_params(dim) for k in adapted}

        self._mm_count += 1
        gain = rm_gain(self._mm_count, self._mass_n0, self._mass_kappa)
        for k in adapted:
            delta = k._gather(x) - self._mm_mean[k.id]
            self._mm_mean[k.id] = self._mm_mean[k.id] + gain * delta
            if k.mass_mode == "dense":
                self._mm_stat[k.id] = _dense_update(self._mm_stat[k.id], delta, gain)
            else:  # "diagonal"
                stat = self._mm_stat[k.id]
                self._mm_stat[k.id] = stat + gain * (delta ** 2 - stat)

        if self._mm_count > self._mass_min_samples:
            if self._mm_ema:                        # fold each written iterate into its EMA
                for k in adapted:
                    self._mm_ema_avg.setdefault(k.id, LogEMA(k.mass_mode)).update(
                        self._mm_stat[k.id], gain)
            # warmup uses the raw statistic, unless mass_ema_warmup: then the EMA drives it.
            written = ({k.id: jnp.asarray(self._mm_ema_avg[k.id].value()) for k in adapted}
                       if self._mm_ema_warmup else {k.id: self._mm_stat[k.id] for k in adapted})
            state = state._replace(ham_params={**state.ham_params, **written})
        return state

    def _finalize_hooks(self, state):
        """Freeze the EMA of the mass for sampling, under ``mass_ema`` (see :mod:`._ema`)."""
        state = super()._finalize_hooks(state)
        if self._mm_ema and self._mm_ema_avg:
            avg = {kid: jnp.asarray(p.value()) for kid, p in self._mm_ema_avg.items()
                   if p.value() is not None}
            state = state._replace(ham_params={**state.ham_params, **avg})
            log.debug("froze the EMA mass of block(s) %s after %d update(s)",
                      sorted(avg), self._mm_count)
        return state



# --- mimcs/adaptation/relativistic_mass.py @ cee7354 -----------------------------------

class RelativisticMassAdaptation:
    """Mixin: SGD-adapt the relativistic per-particle mass to the score covariance.

    **[experimental]** --- see the module docstring."""

    def _init_hooks(self, **kwargs):
        self._rm_n0 = float(kwargs.get("rel_mass_n0", DEFAULT_N0))
        self._rm_kappa = float(kwargs.get("rel_mass_kappa", DEFAULT_KAPPA))
        self._rm_clip_frac = float(kwargs.get("rel_mass_clip_frac", 0.1))
        self._rm_ema_on, self._rm_ema_warmup = ema_options(kwargs)   # both off by default
        self._rm_ema = LogEMA("diagonal") if self._rm_ema_on else None   # per-particle vector
        self._rm_count = 0
        self._rm_log_mass = None        # theta = log m (per particle)
        self._rm_log_clip = None
        super()._init_hooks(**kwargs)

    def _rel_kinetic(self):
        """The relativistic kinetic block this mixin adapts."""
        for k in self.kinetics:
            if hasattr(k, "particle_grad_sq"):
                return k
        raise ValueError("RelativisticMassAdaptation requires a relativistic kinetic")

    def _postprocess_hooks(self, state):
        state = super()._postprocess_hooks(state)
        if self._phase is not Phase.WARMUP:
            return state
        kinetic = self._rel_kinetic()
        nu = kinetic.particle_dim
        score = kinetic._gather(total_score(self, state))
        s = np.asarray(kinetic.particle_grad_sq(score), float)      # |g_i|^2 per particle

        if self._rm_log_mass is None:
            self._rm_log_mass = np.log(np.asarray(state.ham_params[kinetic.id], float))
            self._rm_log_clip = math.log(s.shape[0])            # clip threshold init: log d

        self._rm_count += 1
        m = np.exp(self._rm_log_mass)
        grad = 0.5 * (nu - s / m)                                   # dL/dtheta per particle
        gnorm = float(np.sqrt(np.sum(grad ** 2)))

        thr = math.exp(self._rm_log_clip)
        scale = min(1.0, thr / (gnorm + 1e-12))
        exceeded = 1.0 if gnorm > thr else 0.0
        self._rm_log_clip += (rm_gain(self._rm_count, self._rm_n0, self._rm_kappa)
                              * (exceeded - self._rm_clip_frac))

        lr = rm_gain(self._rm_count, self._rm_n0, self._rm_kappa)
        self._rm_log_mass -= lr * scale * grad

        m = np.exp(self._rm_log_mass)
        if self._rm_ema is not None:        # fold the raw iterate into the EMA
            self._rm_ema.update(m, lr)
            if self._rm_ema_warmup:
                m = self._rm_ema.value()    # the EMA drives warmup
        return state._replace(ham_params={**state.ham_params, kinetic.id: jnp.asarray(m)})

    def _finalize_hooks(self, state):
        """Freeze the EMA of the mass for sampling, under ``mass_ema`` (see :mod:`._ema`)."""
        state = super()._finalize_hooks(state)
        if self._rm_ema is not None and self._rm_ema.value() is not None:
            kinetic = self._rel_kinetic()
            state = state._replace(ham_params={
                **state.ham_params, kinetic.id: jnp.asarray(self._rm_ema.value())})
            log.debug("froze the EMA relativistic mass of block %r after %d update(s)",
                      kinetic.id, self._rm_count)
        return state



# --- mimcs/adaptation/softness.py @ cee7354 -----------------------------------

class HessianSoftnessAdaptation:
    """Mixin: adapt each Hessian-metric block's softness ``1/b`` during warmup."""

    def _init_hooks(self, **kwargs):
        self._softness_kappa = float(kwargs.get("softness_adapt_kappa", DEFAULT_KAPPA))
        self._softness_n0 = float(kwargs.get("softness_adapt_n0", DEFAULT_N0))
        self._softness_count = 0
        self._softness_log_q: dict = {}         # running log-quantile per block id
        super()._init_hooks(**kwargs)

    def _softness_blocks(self):
        return [k for k in self.kinetics if getattr(k, "adapts_softness", False)]

    @staticmethod
    def _spectrum_fn(block):
        """The block's jitted spectrum, cached **on the kinetic**: under parallel tempering K
        adaptation hosts share one inner kinetic, and a per-host cache would compile it K times."""
        fn = getattr(block, "_softness_spectrum_jit", None)
        if fn is None:
            fn = jax.jit(lambda q, ctx: block.spectrum(q, ctx))
            block._softness_spectrum_jit = fn
        return fn

    def _softness_where(self) -> str:
        """`` at rung k`` on a parallel-tempering adaptation host, empty otherwise."""
        rung = getattr(self, "_rung", None)
        return "" if rung is None else f" at rung {rung}"

    def softness(self, block_id: str):
        """The block's current ``1/b`` --- a float, or one value per rung on a parallel-tempering
        sampler (whose block parameters carry a leading temperature axis)."""
        v = np.exp(np.asarray(self.state.ham_params[block_id]["log_softness"]))
        return float(v) if v.ndim == 0 else v

    def _postprocess_hooks(self, state):
        state = super()._postprocess_hooks(state)
        if self._phase is not Phase.WARMUP:
            return state
        blocks = self._softness_blocks()
        if not blocks:
            return state
        self._softness_count += 1
        gain = rm_gain(self._softness_count, self._softness_n0, self._softness_kappa)
        # The context the kernel integrated with --- charts, labels and all --- but no kinetic cache
        # (the spectrum reads the potentials only).
        ctx = self.context(state, kinetic_cache=False)
        new_ham = dict(state.ham_params)
        for k in blocks:
            metric = k.metric
            lam = np.asarray(self._spectrum_fn(k)(state.coordinate, ctx), dtype=float)
            pos = lam[np.isfinite(lam) & (lam > 0)]
            if pos.size == 0:
                continue
            target = 1.0 - metric.softness_quantile
            log_q = self._softness_log_q.get(k.id)
            if log_q is None:
                log_q = math.log(float(np.quantile(pos, metric.softness_quantile)))
                log.debug("softness adaptation started on block %r%s: first spectrum %s, 1/b "
                          "starts at %.4g", k.id, self._softness_where(),
                          np.array2string(lam, precision=3),
                          math.exp(log_q) / metric.softness_ratio)
            else:
                log_q += gain * (float(np.mean(pos > math.exp(log_q))) - target)
            self._softness_log_q[k.id] = log_q
            params = dict(new_ham[k.id])
            params["log_softness"] = jnp.asarray(log_q - math.log(metric.softness_ratio), float)
            new_ham[k.id] = params
        return state._replace(ham_params=new_ham)

    def _finalize_hooks(self, state):
        state = super()._finalize_hooks(state)
        for k in self._softness_blocks():
            if k.id in self._softness_log_q:
                log.info("Hessian metric %r%s: softness 1/b frozen at %.4g after %d warmup "
                         "update(s)", k.id, self._softness_where(),
                         float(np.exp(np.asarray(state.ham_params[k.id]["log_softness"]))),
                         self._softness_count)
            else:
                log.warning("Hessian metric %r%s: no warmup draw had a positive curvature in "
                            "this block, so its softness 1/b was never adapted and stays at its "
                            "initial value", k.id, self._softness_where())
        return state



# --- mimcs/adaptation/centering.py @ cee7354 -----------------------------------

# median(|z - median|) = MAD_INV_STD^{-1} * sigma for a Gaussian (Phi^{-1}(0.75) = 0.6744898),
# so sigma = MAD * 1.4826022 recovers the standard deviation from the MAD.
MAD_TO_STD = 1.0 / 0.6744897501960817


class _CenteringBase:
    """Shared machinery: locate the centered parameters, run the estimator, rechart.

    Subclasses supply the location/scale estimator via ``_center_init`` (allocate state from the
    first link value ``z``), ``_center_update`` (fold ``z`` in with the current gain) and
    ``_center_location_scale`` (return the ``(mu, sigma)`` vectors to standardize with).
    """

    #: which location/scale estimator the subclass uses, for the log message.
    _estimator_name = "location/scale"

    def _init_hooks(self, **kwargs):
        self._center_min_samples = int(kwargs.get("center_min_samples", 50))
        self._center_n0 = float(kwargs.get("center_adapt_n0", DEFAULT_N0))
        self._center_kappa = float(kwargs.get("center_adapt_kappa", DEFAULT_KAPPA))
        self._center_floor = float(kwargs.get("center_floor", 1e-8))
        # (param index, coordinate slice) for each centered parameter, and the identity
        # standardization (mu, sigma) = (0, 1) used to read off the link value z.
        offs = self.model._coord_offsets
        self._center_params = [
            (i, int(offs[i]), int(offs[i + 1]))
            for i, p in enumerate(self.model.parameters)
            if getattr(p, "centered", False)]
        self._identity_hyperparams = self.model.init_chart_hyperparams()
        self._center_count = 0
        self._center_ready = False
        super()._init_hooks(**kwargs)
        if self._center_params:
            log.debug("centering adaptation (%s): standardizing %d parameter(s) %s from "
                      "iteration %d on", self._estimator_name, len(self._center_params),
                      [self.model.parameters[i].name for i, _, _ in self._center_params],
                      self._center_min_samples + 1)
        else:
            log.debug("centering adaptation (%s): inert --- the model declares no "
                      "centered=True parameter", self._estimator_name)

    def _postprocess_hooks(self, state):
        state = super()._postprocess_hooks(state)
        if self._phase is not Phase.WARMUP or not self._center_params:
            return state

        # The link value z = link(x): the coordinate under identity standardization.
        z = self.model.sample_to_coordinate(
            state.sample, self._identity_hyperparams, state.chart_indices)
        if not self._center_ready:
            self._center_init(z)
            self._center_ready = True

        self._center_count += 1
        gain = rm_gain(self._center_count, self._center_n0, self._center_kappa)
        self._center_update(z, gain)

        if self._center_count <= self._center_min_samples:
            return state

        mu, sigma = self._center_location_scale()
        new_hyperparams = list(state.chart_hyperparams)
        # Rebuild from the live coordinate and touch only the centered slices. Starting from
        # ``z`` instead would be equivalent for a fixed chart, but ``z`` is computed under the
        # *initial* hyperparameters, so for any other adaptive chart (a unit vector's pole, say)
        # it is a stale coordinate --- writing it back would silently move the chain.
        new_coordinate = state.coordinate
        for i, lo, hi in self._center_params:
            mu_i, sigma_i = mu[lo:hi], sigma[lo:hi]
            new_hyperparams[i] = (mu_i, sigma_i)
            new_coordinate = new_coordinate.at[lo:hi].set((z[lo:hi] - mu_i) / sigma_i)
        return self._recharted_state(state, tuple(new_hyperparams), new_coordinate)

    def _recharted_state(self, state, new_hyperparams, new_coordinate):
        """Refresh the cached densities at the new chart (keeps the sample fixed)."""
        return self.state_at_coordinate(
            state, new_coordinate, sample=state.sample, hyperparams=new_hyperparams)


class CenteringAdaptation(_CenteringBase):
    """Mixin: adapt centered charts to the sample **mean / standard deviation**."""

    _estimator_name = "mean/sd"

    def _center_init(self, z):
        self._center_mean = jnp.zeros_like(z)
        self._center_var = jnp.ones_like(z)

    def _center_update(self, z, gain):
        delta = z - self._center_mean
        self._center_mean = self._center_mean + gain * delta
        self._center_var = self._center_var + gain * (delta ** 2 - self._center_var)

    def _center_location_scale(self):
        return self._center_mean, jnp.sqrt(self._center_var + self._center_floor)


class RobustCenteringAdaptation(_CenteringBase):
    """Mixin: adapt centered charts to the **median** and **MAD** (heavy-tail robust).

    Empirical mean/variance are sensitive to how far into the tails the chain reaches --- a
    single deep excursion inflates the variance for a long time --- so on heavy-tailed targets
    ``CenteringAdaptation`` standardizes to a scale that drifts with the sampled extremes. This
    estimator instead tracks two order statistics of each 1-D marginal by Robbins--Monro
    stochastic-quantile updates, both robust to the tails:

    * **location** --- the median ``m``. A quantile step ``m <- m + gain * s * (1[z > m] - 1/2)``
      converges to ``median(z)`` (its expected drift is ``P(z > m) - 1/2``, zero at the median).
      The step is scaled by the current MAD ``s`` so convergence is scale-invariant --- otherwise
      a large-magnitude coordinate's median crawls, since (unlike a log-scale) the location step
      is in absolute units.
    * **scale** --- the MAD ``s = median(|z - m|)``, adapted on the **log scale** (as the
      gradient-clip threshold is): ``log s <- log s + gain * (1[|z - m| > s] - 1/2)``, whose
      fixed point is ``P(|z - m| > s) = 1/2``. The log scale keeps ``s`` strictly positive, so
      --- unlike adapting the 25th/75th percentiles and taking their difference --- the scale can
      never overshoot to zero-or-negative (e.g. when the sampler barely moves); a floor guards
      the residual collapse toward zero.

    ``sigma = MAD * 1.4826`` rescales the MAD to a standard deviation (matching the Gaussian, so
    a Gaussian target is standardized identically to :class:`CenteringAdaptation` in the mean);
    ``mu = m``. This trades some efficiency on light-tailed targets (the MAD is a noisier scale
    estimate there) for insensitivity to heavy tails.
    """

    _estimator_name = "median/MAD"

    def _center_init(self, z):
        self._rc_median = jnp.zeros_like(z)
        self._rc_log_mad = jnp.zeros_like(z)          # log MAD; s = 1 at start

    def _center_update(self, z, gain):
        m = self._rc_median
        s = jnp.exp(self._rc_log_mad)
        above = (z > m).astype(z.dtype)               # 1[z > m]
        self._rc_median = m + gain * s * (above - 0.5)                       # median step (scaled)
        exceeds = (jnp.abs(z - m) > s).astype(z.dtype)                       # 1[|z - m| > s]
        self._rc_log_mad = self._rc_log_mad + gain * (exceeds - 0.5)         # log-MAD step

    def _center_location_scale(self):
        sigma = MAD_TO_STD * jnp.exp(self._rc_log_mad)
        return self._rc_median, jnp.maximum(sigma, self._center_floor)



# --- mimcs/adaptation/covariance.py @ cee7354 -----------------------------------

class DiagonalCovarianceAdaptation:
    """Mixin: adapt ``state.proposal_scale`` from the running diagonal covariance."""

    def _init_hooks(self, **kwargs):
        self._cov_floor = float(kwargs.get("cov_floor", 1e-8))
        self._cov_min_samples = int(kwargs.get("cov_min_samples", 10))
        self._cov_n0 = float(kwargs.get("cov_adapt_n0", DEFAULT_N0))
        self._cov_kappa = float(kwargs.get("cov_adapt_kappa", DEFAULT_KAPPA))
        self._cov_count = 0
        self._cov_mean = None   # initialized lazily once the dimension is known
        self._cov_var = None
        super()._init_hooks(**kwargs)

    def _postprocess_hooks(self, state):
        state = super()._postprocess_hooks(state)
        if self._phase is not Phase.WARMUP:
            return state

        x = state.coordinate
        if self._cov_mean is None:
            log.debug("diagonal covariance adaptation started over %d coordinate(s); the "
                      "proposal scale is written from iteration %d on", x.shape[0],
                      self._cov_min_samples + 1)
            self._cov_mean = jnp.zeros_like(x)
            self._cov_var = jnp.zeros_like(x)

        # Stochastic-approximation running mean / variance (decreasing gain).
        self._cov_count += 1
        gain = rm_gain(self._cov_count, self._cov_n0, self._cov_kappa)
        delta = x - self._cov_mean
        self._cov_mean = self._cov_mean + gain * delta
        self._cov_var = self._cov_var + gain * (delta * delta - self._cov_var)

        if self._cov_count > self._cov_min_samples:
            scale = jnp.sqrt(self._cov_var + self._cov_floor)
            state = state._replace(proposal_scale=scale)
        return state



# ======== point 4 (dev ae19201): the parallel tempering machinery (per-rung host loop, ladder)


# --- mimcs/pt/adaptation.py @ ae19201 -----------------------------------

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
        from mimcs.pt.ladder import BETAS_KEY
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

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        """Each rung's mixins report too --- a ported mixin's warnings (a learned metric's skipped
        non-finite steps, a softness never adapted) live in this hook, not in a jitted finalize."""
        super()._warmup_end_hooks(completed, stopped)
        for host in self._adapt_hosts:
            host._warmup_end_hooks(completed, stopped)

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



# --- mimcs/pt/ladder.py @ ae19201 -----------------------------------

class LadderAdaptation:
    """Mixin: adapt the temperature ladder toward a target swap acceptance.

    Composed onto a parallel tempering sampler; inert outside warmup. ``beta = 0`` is not
    reachable by this parametrization (it would need an infinite temperature), so a ladder that
    wants a genuinely flat top rung should keep it fixed instead.
    """

    def _init_hooks(self, **kwargs):
        super()._init_hooks(**kwargs)
        self._ladder_adapt = bool(kwargs.get("adapt_ladder", True)) and self.n_temperatures > 1
        # A flat top rung is a legitimate ladder but not an adaptable one: the parametrization is
        # in *temperatures* ``1/beta``, so ``beta_min = 0`` makes ``t_max`` infinite and the very
        # first ``rho`` update produces ``-inf`` and then ``nan``, silently, on every interior gap.
        # The class docstring already says such a ladder "should keep it fixed instead"; this is
        # that advice enforced, because nothing downstream would report the NaN --- it would just
        # be written into the potential caches by the reseed below.
        if self._ladder_adapt and not kwargs.get("adapt_beta_min", False):
            if float(jnp.asarray(self.betas)[-1]) <= 0.0:
                log.warning(
                    "ladder adaptation disabled: beta_min is 0, which this parametrization "
                    "cannot represent (it is an infinite temperature), and adapting from it "
                    "yields a NaN ladder. The ladder is held fixed; pass a small positive "
                    "beta_min to adapt it, or adapt_ladder=False to silence this.")
                self._ladder_adapt = False
        self._swap_target = float(kwargs.get("swap_target_accept", OPTIMAL_SWAP_ACCEPT))
        self._ladder_n0 = float(kwargs.get("ladder_adapt_n0", DEFAULT_N0))
        self._ladder_kappa = float(kwargs.get("ladder_adapt_kappa", DEFAULT_KAPPA))
        self._ladder_count = 0
        # Endpoints held by default: `beta_min` is a modelling statement (how deep is the barrier),
        # while the spacing is the tuning problem. Freeing them lets `rho` run away -- see above.
        self._ladder_t_max = (None if kwargs.get("adapt_beta_min", False)
                              else float(1.0 / jnp.asarray(self.betas)[-1]))
        self._rho = (rho_from_betas(self.betas, self._ladder_t_max)
                     if self._ladder_adapt else None)
        if self._ladder_adapt:
            log.info("ladder adaptation: %d interior gap(s) toward swap acceptance %.3f "
                     "(Miasojedow-Moulines-Vihola), beta_min %s",
                     self.n_temperatures - 1, self._swap_target,
                     "free" if self._ladder_t_max is None else f"held at {1/self._ladder_t_max:.4g}")

    def _postprocess_hooks(self, state):
        state = super()._postprocess_hooks(state)
        if not self._ladder_adapt or self._phase is not Phase.WARMUP:
            return state

        alpha = jnp.asarray(state.diagnostics["swap_accept_prob"])[:self.n_temperatures - 1]
        self._ladder_count += 1
        gain = rm_gain(self._ladder_count, self._ladder_n0, self._ladder_kappa)
        self._rho = self._rho + gain * (alpha - self._swap_target)
        betas = betas_from_rho(self._rho, self._ladder_t_max)
        self.betas = betas                       # keep the Python-side copy in step, for reporting
        state = state._replace(ham_params={**state.ham_params, BETAS_KEY: betas})
        return self._reseed_at_new_betas(state)

    def _reseed_at_new_betas(self, state):
        """Recompute the cached potential values and gradients at the ladder just written.

        **This is not an optimization; without it the ladder adaptation destroys the chain.** The
        cache holds ``w_k V_k`` and ``w_k grad V_k`` evaluated at the *previous* beta, and the
        next trajectory's leading half-kick reads the gradient straight back out of it
        (``cached_gradient=True``), while ``log_prob`` is the acceptance baseline. Move beta and
        those numbers describe a Hamiltonian nobody is integrating: the step is charged a
        spurious energy error of order ``delta_beta * V``, every step.

        It is the same invalidation a swap causes, for the same reason, and
        :meth:`~mimcs.pt.ReplicaExchangeMixin._swap` has always re-seeded after one --- moving a
        replica to another rung's beta and moving a rung's beta under a replica are the same
        event seen from two sides.

        What hid it is the *scale* of ``V``. On a 2-d Gaussian ``delta_beta * V`` is ~1e-3 nats
        and invisible, which is what every ladder test used. On `hmm_gaussian` (T = 500,
        ``V ~ 1e5``) it is ~300 nats per step: acceptance collapses to zero, Robbins--Monro drives
        the step size to ~1e-13 within 25 iterations, and NUTS then builds a maximum-depth tree
        every step without ever U-turning. The ladder drifting afterwards is a *consequence* of
        that frozen chain, not the cause.

        Costs one vmapped value-and-gradient per warmup iteration, beside the swap's own.
        """
        # Carries the ladder just written, and no kinetic cache: this runs **eagerly**, once per
        # warmup iteration, and reseeds the potentials only. Building the cache here dispatches
        # the low-rank Woodbury recursion op by op and costs more than the hoist ever saves.
        ctx = self.context(state, kinetic_cache=False)
        values, grads = self._reseed(state.coordinate, ctx)
        return state._replace(
            log_prob=-sum(values.values()),
            potential_values=values,
            potential_grads=grads)

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        super()._warmup_end_hooks(completed, stopped)
        if self._ladder_adapt:
            log.info("ladder adaptation ended after %d update(s): betas %s",
                     self._ladder_count,
                     np.array2string(np.asarray(self.betas), precision=4))

