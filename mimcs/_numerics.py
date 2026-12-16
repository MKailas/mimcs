"""Floating-point conventions shared by the adapters, so that a float32 run adapts safely.

Since the GPU port an adapter runs in the run's own precision. A float32 run used to adapt in
float64 NumPy and now adapts in float32. The adaptations square scores (and some take the square
of a square), so an early far-from-mode transient, whose scores can genuinely reach 1e10--1e30,
overflowed where float64 did not. Three conventions keep score-driven quantities finite, each
taken from the dtype so that a float64 run is untouched wherever nothing binds:

* **Whitened forms.** A score enters squared only after it is whitened by the current mass, in
  log space (``g * exp(-log M / 2)``), never as ``g**2 / M``, which overflows in the numerator and
  in ``M = exp(log M)`` separately.
* **Saturation at** :func:`score_limit` (``H = finfo.max^(1/4) / 2``, 2.1e9 in float32 and 6e76
  in float64). A whitened score or spread beyond ``H`` is set to ``+-H``, keeping its sign. Every
  adaptive clip in the library binds long before: its thresholds stay below ``e^10``, while a
  gradient that is the square of ``H`` is 4.6e18. So the clipped step is unchanged and only the
  ``inf`` / ``nan`` is removed. ``H^4 = finfo.max / 16`` is still finite, so even a fourth
  power of a saturated score fits.
* **Scaled norms** (:func:`safe_norm`, ``max|x| * sqrt(sum (x / max|x|)^2)``) for every clip
  norm, so a norm is finite whenever its entries are.

A runaway is different. A parameter driven past ``e^88`` by its own adaptation (a PT ladder, a
robust centering scale) has failed already, and is left to overflow and be reported loudly rather
than clamped. The one bound on a *parameter* is :func:`log_bound`, ``B = log(finfo.max) - 8``
(80.7 nats in float32, 702 in float64). An adapted log mass is clamped to ``+-B`` and every bind is
counted and reported at warmup end. That is the range a quadratic kinetic can hold: its momentum is
``p = z sqrt(M)`` and its energy squares it, so ``p^2 = z^2 M`` overflows from ``log M ~
log(finfo.max) - 2 log|z|`` (the margin of 8 covers ``|z|`` to ~50) and underflows symmetrically.
A factor that enters squared (a dense ``chol(M)``'s diagonal, a relativistic rest mass) is held to
``+-B / 2``. On the stiff kilpisjarvi transient float64's log mass peaks at 46--49 nats, so a
bound of ``log(finfo.max) / 2`` (44) would bind where float32 can represent the mass. A covariance is floored at ``e^-B`` for the same reason
(a stuck coordinate otherwise decays it toward an infinite mass).
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np


def _finfo(dtype):
    return np.finfo(np.dtype(dtype))


def log_bound(dtype) -> float:
    """``B = log(finfo.max) - 8``: the bound on an adapted log mass (80.7 in float32, 701.8 in
    float64)."""
    return math.log(float(_finfo(dtype).max)) - 8.0


def score_limit(dtype) -> float:
    """``H = finfo.max^(1/4) / 2``: the saturation level of a whitened score or spread (2.1e9 in
    float32, 5.8e76 in float64), whose fourth power ``finfo.max / 16`` is still finite."""
    return 0.5 * float(_finfo(dtype).max) ** 0.25


def safe_norm(x, axis=None, keepdims=False):
    """The 2-norm, scaled by ``max|x|`` so that it is finite whenever every entry is (0 for a zero
    vector)."""
    a = jnp.abs(x)
    m = jnp.max(a, axis=axis, keepdims=True)
    safe = jnp.where(m > 0, m, 1.0)
    n = safe * jnp.sqrt(jnp.sum((a / safe) ** 2, axis=axis, keepdims=True))
    n = jnp.where(m > 0, n, 0.0)
    if not keepdims:
        n = jnp.squeeze(n, axis=axis) if axis is not None else n.reshape(())
    return n


def saturate(x, limit):
    """``x`` with every entry clipped to ``+-limit`` (the sign kept)."""
    return jnp.clip(x, -limit, limit)


def saturate_norm(x, limit):
    """``x`` rescaled so that its 2-norm is at most ``limit`` (unchanged when it already is)."""
    n = safe_norm(x)
    return x * jnp.where(n > limit, limit / jnp.where(n > 0, n, 1.0), 1.0)


def saturated_square(x, log_scale):
    """``(x * exp(log_scale))^2`` with the scaled value saturated at ``+-H`` (:func:`score_limit`),
    for a loss that autodiff differentiates in ``log_scale``. Where ``|x exp(log_scale)| > H``,
    ``x`` is replaced by the constant ``sign(x) H exp(-log_scale)`` (under ``stop_gradient``), so
    the term is ``H^2`` there and its gradient bounded with the right sign. Elsewhere the
    expression, and so its value and gradient, is exactly the unsaturated one."""
    import jax
    f = jnp.exp(log_scale)
    fs = jax.lax.stop_gradient(f)
    H = score_limit(jnp.result_type(x, f))
    over = jnp.abs(x * fs) > H
    x_eff = jnp.where(over, jax.lax.stop_gradient(jnp.sign(x) * H / fs), x)
    return (x_eff * f) ** 2
