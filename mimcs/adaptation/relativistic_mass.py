"""Score-covariance adaptation of the relativistic per-particle mass.

**[experimental]**, with :mod:`mimcs.hmc.relativistic`: this adapts the rest mass ``m_i`` but not
the light speed ``c``, and the argument that a fixed ``c`` suffices assumes centered coordinates
--- which is no longer a default. See that module's docstring.

A mixin (``docs/design/02_sampler_classes.md``) that adapts each particle's rest mass
``m_i`` of a :class:`~mimcs.hmc.RelativisticKinetic` by SGD on the KL objective

    L(m_i) = 1/2 ( nu_i log m_i + |g_i|^2 / m_i ),

the per-particle generalization of :class:`ScoreMassAdaptation`: ``g_i`` is the score
(potential gradient) restricted to particle ``i`` and ``|g_i|^2`` its squared norm summed
over the particle's ``nu_i = d_i`` inner components. The minimiser is
``m_i = E[|g_i|^2] / d_i``, i.e. the adaptation drives ``|g_i|^2 / m_i`` to a ``chi^2`` with
``d_i`` degrees of freedom (mean ``d_i``). For a 1-D particle this is exactly
``ScoreMassAdaptation`` (``m = E[g^2]``); pair it with a centering reparametrization (which
standardizes the coordinates) and a fixed light speed ``c``. Nothing enforces that pairing, and
centering is opt-in and off by default --- which is why this is experimental.

(The "d-1" that arises in relativistic dynamics is the *mode* of the radial momentum density,
``|p|^2 = (d-1) T`` at the mode --- a different quantity. The score-covariance / Gaussian-
limit degrees of freedom is ``d``, which also keeps the 1-D case non-degenerate.)

SGD uses the shared schedule ``(n + n0)^{-kappa}`` (kappa=0.75, n0=5) and the same adaptive
gradient clipping as ``ScoreMassAdaptation`` (dimension-aware init, converging gain). The
log-masses, the clip threshold and the count are the state of an
:class:`~mimcs.samplers.adapters.Adapter` (pure JAX, runnable inside the kernel's compiled
program); only ``m`` (in ``ham_params[kinetic.id]``) crosses into the sampler state. Adaptation runs during warmup only. Smoothing is optional and off by default,
as for every mass adaptation except the learned metrics (:mod:`mimcs.adaptation._ema`): ``mass_ema`` keeps an EMA of the mass
in log space and freezes it for sampling, and ``mass_ema_warmup`` also lets it drive warmup.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from .._logging import get_logger
from ..samplers.adapters import Adapter, adapter_mixin
from .._numerics import log_bound, safe_norm, saturate, score_limit
from ._stochastic import DEFAULT_KAPPA, DEFAULT_N0
from ._ema import ema_options
from .score_mass import _BlockView

log = get_logger(__name__)


class _RelativisticMassAdapter(Adapter):
    """Per-particle KL-SGD on ``theta = log m``: ``grad = 1/2 (nu - |g_i|^2 / m_i)``, scaled by the
    norm clip (threshold ``exp(log_clip)``, a stochastic quantile started at ``log n_particles``),
    then an optional log-space EMA. The mass is written every warmup iteration."""

    name = "relativistic_mass"

    def __init__(self, kinetic, *, n0, kappa, clip_frac, ema, ema_warmup):
        self.kinetic = kinetic
        self.n0, self.kappa, self.clip_frac = n0, kappa, clip_frac
        self.ema, self.ema_warmup = ema, ema_warmup

    def init(self, state):
        k = self.kinetic
        log_mass = jnp.log(jnp.asarray(state.ham_params[k.id], float))
        a = {"count": jnp.zeros((), jnp.int32), "log_mass": log_mass,
             "log_clip": jnp.asarray(math.log(log_mass.shape[0]), float),   # init: log d
             "bound": jnp.zeros((), jnp.int32)}
        if self.ema:
            a["ema"] = jnp.zeros_like(log_mass)
            a["ema_set"] = jnp.zeros((), bool)
        return a

    def step(self, a, state, info):
        k = self.kinetic
        nu = k.particle_dim
        score = k._gather(sum(state.potential_grads.values()))
        count = a["count"] + 1
        lr = (count + self.n0) ** (-self.kappa)
        # |g_i|^2 / m_i as the square of the mass-whitened particle norm, saturated, and a scaled
        # clip norm (mimcs._numerics): the gradient is a square, its plain norm a fourth power.
        g_norm = safe_norm(score.reshape(k.shape), axis=k.inner_axes).reshape(-1)
        h = saturate(g_norm * jnp.exp(-0.5 * a["log_mass"]), score_limit(score.dtype))
        grad = 0.5 * (nu - h ** 2)                                     # dL/dtheta per particle
        gnorm = safe_norm(grad)
        thr = jnp.exp(a["log_clip"])
        scale = jnp.minimum(1.0, thr / (gnorm + 1e-12))
        exceeded = (gnorm > thr).astype(thr.dtype)
        # log m held to +-B/2 (the kinetic squares m itself), each clamping step counted
        lim = 0.5 * log_bound(score.dtype)
        stepped = a["log_mass"] - lr * scale * grad
        log_mass = jnp.clip(stepped, -lim, lim)
        a = dict(a, count=count, log_clip=a["log_clip"] + lr * (exceeded - self.clip_frac),
                 log_mass=log_mass,
                 bound=a["bound"] + jnp.any(log_mass != stepped).astype(jnp.int32))
        m = jnp.exp(a["log_mass"])
        if self.ema:                           # fold the raw iterate into the EMA (log space)
            lm = jnp.log(m)
            a["ema"] = jnp.where(a["ema_set"], a["ema"] + lr * (lm - a["ema"]), lm)
            a["ema_set"] = jnp.ones((), bool)
            if self.ema_warmup:                # the EMA drives warmup
                m = jnp.exp(a["ema"])
        old = state.ham_params[k.id]
        hp = {**state.ham_params, k.id: jnp.asarray(m, jnp.result_type(old))}
        return a, state._replace(ham_params=hp), {}

    def finalize(self, a, state):
        """Freeze the EMA of the mass for sampling, under ``mass_ema``."""
        if not self.ema:
            return state
        kid = self.kinetic.id
        old = state.ham_params[kid]
        avg = jnp.asarray(jnp.exp(a["ema"]), jnp.result_type(old))
        return state._replace(ham_params={**state.ham_params,
                                          kid: jnp.where(a["ema_set"], avg, old)})


@adapter_mixin(lambda owner: owner._make_relativistic_mass_adapter())
class RelativisticMassAdaptation:
    """Mixin: SGD-adapt the relativistic per-particle mass to the score covariance.

    **[experimental]** --- see the module docstring."""

    def _init_hooks(self, **kwargs):
        self._rm_n0 = float(kwargs.get("rel_mass_n0", DEFAULT_N0))
        self._rm_kappa = float(kwargs.get("rel_mass_kappa", DEFAULT_KAPPA))
        self._rm_clip_frac = float(kwargs.get("rel_mass_clip_frac", 0.1))
        self._rm_ema_on, self._rm_ema_warmup = ema_options(kwargs)   # both off by default
        super()._init_hooks(**kwargs)

    def _rel_kinetic(self):
        """The relativistic kinetic block this mixin adapts."""
        for k in self.kinetics:
            if hasattr(k, "particle_grad_sq"):
                return k
        raise ValueError("RelativisticMassAdaptation requires a relativistic kinetic")

    def _make_relativistic_mass_adapter(self) -> _RelativisticMassAdapter:
        return _RelativisticMassAdapter(self._rel_kinetic(), n0=self._rm_n0, kappa=self._rm_kappa,
                                        clip_frac=self._rm_clip_frac, ema=self._rm_ema_on,
                                        ema_warmup=self._rm_ema_warmup)

    # --- host views, under the legacy attribute names ---

    @property
    def _rm_count(self) -> int:
        a = self.adaptation_state("relativistic_mass")
        return 0 if a is None else int(a["count"])

    @property
    def _rm_log_mass(self):
        a = self.adaptation_state("relativistic_mass")
        return None if a is None else np.asarray(a["log_mass"])

    @property
    def _rm_log_clip(self):
        a = self.adaptation_state("relativistic_mass")
        return None if a is None else float(a["log_clip"])

    @property
    def _rm_ema(self):
        """The EMA of the mass (``.value()`` in mass space; ``None`` before the first update), or
        ``None`` with smoothing off."""
        if not self._rm_ema_on:
            return None
        a = self.adaptation_state("relativistic_mass")
        if a is None:
            return _BlockView._EMA(None, False, False)
        return _BlockView._EMA(np.asarray(a["ema"]), a["ema_set"], False)

    def _warmup_end_hooks(self, completed: int, stopped: bool) -> None:
        super()._warmup_end_hooks(completed, stopped)
        a = self.adaptation_state("relativistic_mass")
        if a is not None and int(a["bound"]):
            log.warning("relativistic mass: log m reached the precision's bound (+-%.1f nats) and "
                        "was clamped on %d of %d step(s); the scores exceeded what the kinetic "
                        "can represent.", 0.5 * log_bound(jnp.zeros((), float).dtype),
                        int(a["bound"]), self._rm_count)
        if self._rm_ema_on and self._rm_count:
            log.debug("froze the EMA relativistic mass of block %r after %d update(s)",
                      self._rel_kinetic().id, self._rm_count)
