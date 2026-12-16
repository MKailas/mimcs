"""Mass-matrix (metric) adaptation for HMC.

A mixin (``docs/design/02_sampler_classes.md``) that adapts the kinetic Hamiltonian's
mass matrix to the target's covariance. In HMC the well-conditioned choice is
``M^{-1} = Cov(target)`` (so the momentum's marginal covariance ``M`` is the target
precision); the mixin tracks the target covariance from the warmup chain and writes the
result into ``state.ham_params[kinetic.id]``.

The covariance is a *stochastic-approximation* running estimate with the shared
Robbins--Monro gain ``(n + n0)^{-kappa}`` (``kappa = 0.75``, ``n0 = 5``; see
:mod:`mimcs.adaptation._stochastic`), ``Cov <- (1 - gain) Cov + gain * delta delta^T`` with
``delta = x - mean``, weighting recent (closer-to-stationary) draws more than an
equal-weight average.

The mixin is **mode-aware** so it never materialises the full ``d x d`` covariance: it
maintains exactly the running statistic the kinetic stores, queried via
``kinetic.mass_mode``:

* ``"diagonal"`` --- the per-coordinate variance vector ``M^{-1}`` (``O(d)`` memory):
  ``var <- (1 - gain) var + gain * delta^2``;
* ``"dense"`` --- the lower Cholesky factor ``L`` of ``M^{-1}``, kept current by a rank-one
  Cholesky update each step (``O(d^2)``) instead of refactorising:
  ``L <- sqrt(1 - gain) * cholupdate(L, sqrt(gain / (1 - gain)) * delta)``.

The running mean, the statistic and the count are the state of an
:class:`~mimcs.samplers.adapters.Adapter` (pure JAX, kept beside the sampler state, runnable inside
the kernel's compiled program); only the resulting mass parameters cross into the sampler state,
and only once enough samples have accumulated.

Smoothing is **optional and off by default**, as for every mass adaptation except the learned metrics (``mass_ema`` /
``mass_ema_warmup``, :mod:`mimcs.adaptation._ema`): ``mass_ema`` keeps an exponential moving
average of the *written* statistic (the variance vector in log space, ``L`` in log-Cholesky space,
from the first write after ``mass_min_samples``) and freezes it for sampling; ``mass_ema_warmup``
also lets it drive warmup. Note that this Robbins--Monro covariance is itself already a
gain-weighted average of the draws, so the EMA smooths it a second time.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .._logging import get_logger
from ..samplers.adapters import Adapter, adapter_mixin
from ._stochastic import DEFAULT_KAPPA, DEFAULT_N0
from ._cholesky import chol_update
from ._ema import ema_options
from .._numerics import log_bound
from .score_mass import _BlockView, _from_log_j, _to_log_j

log = get_logger(__name__)


def _dense_update_j(chol, delta, gain):
    """Rank-one update of ``L`` for ``Cov <- (1 - gain) Cov + gain * delta delta^T``."""
    w = jnp.sqrt(gain / (1.0 - gain)) * delta
    return jnp.sqrt(1.0 - gain) * chol_update(chol, w)


class _CovMassAdapter(Adapter):
    """Every diagonal/dense block's Robbins--Monro covariance: the running mean, then the variance
    vector or (rank-one updated) Cholesky factor of ``M^{-1}``; written past ``min_samples``, and
    folded into a log / log-Cholesky EMA under ``mass_ema``.

    ``blocks``: ``(kinetic id, mode, kinetic)`` per block; the kinetic gives the slice and the
    initial (identity) statistic."""

    name = "covariance_mass"

    def __init__(self, blocks, *, min_samples, n0, kappa, ema, ema_warmup):
        self.blocks = blocks
        self.min_samples, self.n0, self.kappa = min_samples, n0, kappa
        self.ema, self.ema_warmup = ema, ema_warmup

    def init(self, state):
        dim = state.coordinate.shape[0]
        a = {"count": jnp.zeros((), jnp.int32), "blocks": {}}
        for kid, mode, k in self.blocks:
            # The statistic starts at the kinetic's identity mass (var = 1 / L = I), which the
            # decreasing gain washes out -- and keeps a dense factor non-singular.
            stat = jnp.asarray(k.initial_mass_params(dim), float)
            b = {"mean": jnp.zeros((k._size(dim),), float), "stat": stat,
                 "floored": jnp.zeros((), jnp.int32)}
            if self.ema:
                b["ema"] = jnp.zeros_like(stat)
                b["ema_set"] = jnp.zeros((), bool)
            a["blocks"][kid] = b
        return a

    def step(self, a, state, info):
        if not self.blocks:
            return a, state, {}
        count = a["count"] + 1
        gain = (count + self.n0) ** (-self.kappa)
        write = count > self.min_samples
        x = state.coordinate
        blocks, hp = {}, dict(state.ham_params)
        for kid, mode, k in self.blocks:
            b = dict(a["blocks"][kid])
            delta = k._gather(x) - b["mean"]
            b["mean"] = b["mean"] + gain * delta
            # Floored (mimcs._numerics.log_bound): a coordinate that stops moving decays its
            # variance geometrically toward 0, an infinite mass. The floor e^-B (the Cholesky
            # diagonal at e^(-B/2)) keeps it inside what the kinetic can hold, and keeps the
            # rank-one update's division by that diagonal finite. A refactorisation is not needed:
            # a factor drifted by rounding is still a valid positive-definite one.
            B = log_bound(b["stat"].dtype)
            if mode == "dense":
                L = _dense_update_j(b["stat"], delta, gain)
                diag = jnp.diag(L)
                held = jnp.maximum(diag, np.exp(-0.5 * B))
                stat = L + jnp.diag(held - diag)
                floored = jnp.any(held != diag)
            else:
                var = b["stat"] + gain * (delta ** 2 - b["stat"])
                stat = jnp.maximum(var, np.exp(-B))
                floored = jnp.any(stat != var)
            b["stat"] = stat
            b["floored"] = b["floored"] + floored.astype(jnp.int32)
            written = b["stat"]
            if self.ema:                       # fold each written iterate into its EMA
                xl = _to_log_j(b["stat"], mode == "dense")
                fold = jnp.where(b["ema_set"], b["ema"] + gain * (xl - b["ema"]), xl)
                b["ema"] = jnp.where(write, fold, b["ema"])
                b["ema_set"] = b["ema_set"] | write
                if self.ema_warmup:            # the EMA drives warmup
                    written = _from_log_j(b["ema"], mode == "dense")
            old = hp[kid]
            hp[kid] = jnp.where(write, jnp.asarray(written, jnp.result_type(old)), old)
            blocks[kid] = b
        return {"count": count, "blocks": blocks}, state._replace(ham_params=hp), {}

    def finalize(self, a, state):
        """Freeze the EMA of the mass for sampling, under ``mass_ema``."""
        if not self.ema or not self.blocks:
            return state
        hp = dict(state.ham_params)
        for kid, mode, _ in self.blocks:
            b = a["blocks"][kid]
            avg = jnp.asarray(_from_log_j(b["ema"], mode == "dense"), jnp.result_type(hp[kid]))
            hp[kid] = jnp.where(b["ema_set"], avg, hp[kid])
        return state._replace(ham_params=hp)


@adapter_mixin(lambda owner: owner._make_covariance_mass_adapter())
class MassMatrixAdaptation:
    """Mixin: adapt ``state.ham_params[kinetic.id]`` to the target covariance."""

    def _init_hooks(self, **kwargs):
        self._mass_min_samples = int(kwargs.get("mass_min_samples", 50))
        self._mass_n0 = float(kwargs.get("mass_adapt_n0", DEFAULT_N0))
        self._mass_kappa = float(kwargs.get("mass_adapt_kappa", DEFAULT_KAPPA))
        self._mm_ema, self._mm_ema_warmup = ema_options(kwargs)   # both off by default
        super()._init_hooks(**kwargs)

    def _cov_mass_kinetics(self):
        """Every quadratic (diagonal/dense) kinetic block, each adapted over its own slice."""
        return [k for k in self.kinetics if k.mass_mode in ("diagonal", "dense")]

    def _make_covariance_mass_adapter(self) -> _CovMassAdapter:
        adapted = self._cov_mass_kinetics()
        if adapted:
            log.debug("covariance mass adaptation on block(s) %s; the mass is written from "
                      "iteration %d on", [f"{k.id}[{k.mass_mode}]" for k in adapted],
                      self._mass_min_samples + 1)
        return _CovMassAdapter([(k.id, k.mass_mode, k) for k in adapted],
                               min_samples=self._mass_min_samples, n0=self._mass_n0,
                               kappa=self._mass_kappa, ema=self._mm_ema,
                               ema_warmup=self._mm_ema_warmup)

    # --- host views, under the legacy attribute names ---

    @property
    def _mm_count(self) -> int:
        a = self.adaptation_state("covariance_mass")
        return 0 if a is None else int(a["count"])

    @property
    def _mm_mean(self) -> dict | None:
        """``{kinetic id: running mean}`` on the host (``None`` before the first iteration)."""
        a = self.adaptation_state("covariance_mass")
        return None if a is None else {kid: b["mean"] for kid, b in a["blocks"].items()}

    @property
    def _mm_stat(self) -> dict | None:
        """``{kinetic id: variance vector or Cholesky factor}`` on the host."""
        a = self.adaptation_state("covariance_mass")
        return None if a is None else {kid: b["stat"] for kid, b in a["blocks"].items()}

    @property
    def _mm_ema_avg(self) -> dict:
        """``{kinetic id: EMA}`` (``.value()`` in output space), empty until the first write."""
        a = self.adaptation_state("covariance_mass")
        if a is None or not self._mm_ema:
            return {}
        modes = {k.id: k.mass_mode for k in self._cov_mass_kinetics()}
        return {kid: _BlockView._EMA(np.asarray(b["ema"]), b["ema_set"], modes[kid] == "dense")
                for kid, b in a["blocks"].items() if bool(b["ema_set"])}

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        super()._warmup_end_hooks(completed, stopped)
        a = self.adaptation_state("covariance_mass")
        floored = {} if a is None else {kid: int(b["floored"]) for kid, b in a["blocks"].items()
                                        if int(b["floored"])}
        if floored:
            log.warning("covariance mass: a variance reached the floor e^-%.1f on %d step(s) (per "
                        "block: %s) --- a coordinate that stopped moving.",
                        log_bound(jnp.zeros((), float).dtype), sum(floored.values()), floored)
        if self._mm_ema and self._mm_ema_avg:
            log.debug("froze the EMA mass of block(s) %s after %d update(s)",
                      sorted(self._mm_ema_avg), self._mm_count)
