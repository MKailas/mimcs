"""Fixed-draw (deterministic) mean-field variational inference, by trust-region Newton-CG.

The sample-average approximation of the mean-field ELBO: draw ``K`` (``elbo_draws``) standard
normal vectors ``g_k`` once, and maximise the then deterministic objective

    F(mu, omega) = mean_k [log p(x_k) - log q(x_k)],   x_k = mu + exp(omega) * g_k,
                 = mean_k log p(x_k) + sum(omega) + mean_k |g_k|^2 / 2 + n/2 log(2 pi),

over the mean ``mu`` and log scale ``omega`` of ``q = N(mu, diag(exp(2 omega)))``, by SciPy's
trust-region Newton-CG (``trust-ncg``, the paper's optimiser and defaults) or, with
``optimizer="lbfgs"``, the same L-BFGS (and Wolfe backtracking) as Pathfinder. This is DADVI
(Giordano, Ingram & Broderick 2024, "Black box variational inference with a deterministic
objective", JMLR 25(18)), here with ``K = 5`` draws (theirs: 30). Unlike Pathfinder the
optimised objective is the one the approximation is judged by, and unlike ADVI it needs no
learning rate.

What the objective is (``docs/design/02``): since ``log sd_k(x_ki) = omega_i + log sd_k(g_ki)``,
``F`` is the mean log density of ``K`` points, constrained to be a coordinatewise-affine image of
the fixed pattern, plus the log of each coordinate's spread. ``K >= 2`` is needed (at ``K = 1`` a
point can sit at the mode while ``sigma -> inf``). The spread term cancels a hierarchical scale's
normaliser, so ``F`` is bounded down a funnel's neck, where ``log p`` (and so Pathfinder's path)
is not. On a Gaussian target the realised centroid ``mu + sigma * gbar`` is the exact mean, but
``sigma`` itself is the cloud's spread divided by the pattern's sample sd: a noisy, inflated
standard deviation (``E[sigma^2] / sd^2 = K / (K - 3)``). ``standardize=True`` centres and scales
the pattern per coordinate, which removes that noise (a departure from i.i.d. draws).

**Read-out** (``covariance``):

* ``"diag"``: ``N(mu, diag(exp(2 omega)))``, the fitted ``q``.
* ``"lr"`` (default): the linear-response covariance of the fit's own mean estimate ``xbar = mu +
  sigma * gbar``, ``J^T (-hess F)^-1 J`` with ``J = d xbar / d eta = [I; diag(sigma * gbar)]``,
  around ``xbar``. It is exact (full covariance, any draws) on a Gaussian target. The Hessian is
  formed exactly, from ``2n`` Hessian-vector products of ``F`` (about ``4 n K`` gradient
  evaluations), and the ``n x n`` covariance is Cholesky-factored.
* ``"lr_lbfgs"``: the same sandwich with a secant estimate of ``(-hess F)^-1`` from the last
  ``history`` steps (either optimiser's), Pathfinder's diagonal-plus-low-rank ``alpha``-recovered
  factors over the ``2n`` coordinates. The sandwich
  keeps that form (``diag(alpha_mu + v^2 alpha_omega) + beta' gamma beta'^T``, ``beta' = beta_mu
  + v * beta_omega``, ``v = sigma * gbar``) and is drawn with Pathfinder's Algorithm 4. It costs
  nothing extra, but underestimates the variances 3-7x (writeups/dadvi_init).

* ``"lr"`` by CG (``lr_solver="krylov"``, or ``"auto"`` above ``lr_max_gb``; read-out
  ``"lr_krylov"``): the same covariance, drawn without forming the Hessian. For ``eps ~ N(0,
  I_2n)``, ``J^T H^-1/2 eps`` has covariance ``J^T H^-1 J``; ``H^-1/2 eps`` comes from CG on
  ``H x = eps``, which is Lanczos started at ``eps`` (``|eps| V_k T_k^-1/2 e_1``), run twice so
  the basis is never stored (:func:`_inv_sqrt_cg`), on ``H`` scaled by the fit's own curvature
  guess. Memory is a few ``2n`` vectors per draw; each draw costs ``2k`` Hessian-vector products.
  Its draws have no density (``log_q`` NaN), which would need ``log det H``.

A covariance that is not positive definite falls back, ``"lr"`` to ``"lr_lbfgs"`` and that to
``"diag"`` (``readout``, ``lr_failed``). The exact Hessian is formed only for a fit that converged
(stopped on ``rel_tol``); an unconverged fit falls back without forming it (``lr_skipped``), and
one whose Hessian would exceed ``lr_max_gb`` (:func:`lr_memory_gb`) uses ``"lr_lbfgs"`` as
configured (``lr_capped``).

**Run.** The start is ``(x0, omega = init_log_sd)``, 0 by default. If ``F`` is not finite there,
``omega`` is lowered by ``log 4`` up to 10 times (the points then collapse onto ``x0``). A
non-finite log density or gradient at any point makes ``F`` non-finite.

``optimizer="trust_ncg"`` (default; :func:`_tr_step`): each step minimises the exact local
quadratic model of ``-F`` (Hessian-vector products by ``jax.linearize``) over a ball of radius
``initial_trust_radius`` (1) to ``max_trust_radius`` (1000) by Steihaug's CG
(:func:`mimcs.optim.trust_ncg.steihaug_cg`, at most ``cg_max_iters``, default ``2n``, products);
it is accepted if the actual over the predicted gain exceeds ``trust_eta`` (0.15), and the radius
adapts as in SciPy. A non-finite proposal is rejected and the radius quartered. It stops on
``"tolerance"`` (``|grad F| < gtol``, SciPy's 1e-4, or an interior Newton step predicting a gain
below ``rel_tol max(|F|, 1)``), on ``"trust region"`` (no predicted gain from a boundary step, or
a collapsed radius),
or at ``max_iters`` iterations, rejected ones included. Why not L-BFGS: on bci from the uniform
start its secant pairs, all taken while the field's scale fell and its length scale rose, turned
the field's gradient into a length-scale step against that coordinate's own gradient, and the
Armijo test, on the total ``F``, accepted it (``docs/design/02``); the trust region's model is the
exact Hessian, and its steps are checked against it.

``optimizer="lbfgs"``: a non-finite ``F`` is backtracked from by the line search. A step taken
with no curvature pair in the history (the first, or after every pair so far was rejected) is
scaled to unit length when the gradient is longer (L-BFGS-B's rule; Pathfinder's ``lambda = 1``
cannot reach a finite trial in 30 halvings from a gradient of 1e14). It stops on L-BFGS-B's
relative-decrease test (``rel_tol``), on a failed line search, or at ``max_iters`` steps. Either
way ascent is monotone, so the last iterate is the best. A fit that never took a step has
**failed**: the result repeats its centre with ``log q = +inf`` (Pathfinder's convention).

**Restarts.** ``x0`` may be several starts, ``(R, n)``: each is fitted, one after another (one
compilation, ``lax.map``), against the *same* fixed draws, so every fit maximises the same ``F``
and their objectives compare directly. The fit with the highest finite ``F`` that took a step is
read out (the Hessian is formed once); the costs are those of all ``R`` fits. A mode-seeking start
inherits whichever local optimum its fit reaches (hmm_gaussian: 3 of 8 fits in a basin ~100 nats
below the main one, cluster study 2026-11-29); restarts trade ``R`` fits for a better chance at the
global one.
"""

from __future__ import annotations

import math
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..optim.lbfgs import _two_loop
from ..optim.trust_ncg import steihaug_cg
from .pathfinder import _Hist, _factors, _lbfgs_push, _line_search, _normal, _recover

__all__ = ["DADVIResult", "dadvi", "DADVI_DEFAULTS", "dadvi_options", "STOP_REASONS",
           "READOUTS", "OPTIMIZERS", "LR_SOLVERS", "lr_memory_gb"]

#: Defaults: ``K = 5`` draws (as Pathfinder's ELBO), Pathfinder's L-BFGS settings (history 6,
#: Wolfe constants, line-search cap), ``M = 100`` draws from the result. ``max_iters`` None: 1000
#: under trust_ncg, 5000 under L-BFGS. L-BFGS needs the 5000 (cluster study, 2026-11-24): at 1000
#: every L-BFGS fit on cscm and reg_horseshoe stopped at the cap, and the exact read-out needs a
#: converged fit; at 5000 cscm_observed converges 4/4 (Pareto k 0.63, 3.2 at 1000) and diamonds
#: 8/8 (1/8 at 1000). The trust region needs far fewer iterations, each costing up to ``2n``
#: Hessian-vector products: across the cluster study's x64 fits (rounds 2-3, every target, 4-8
#: seeds, the 160 run-phase starts) none took more than 735 iterations, rejected ones included,
#: except reg_horseshoe, which reached 5000 on every seed at 0.54x a uniform start's whole warmup
#: in gradients; 1000 bounds that cost (2026-11-30).
#: ``rel_tol`` 1e-9 (about L-BFGS-B's factr 1e7) from the traces (2026-11-22, writeups/dadvi_init):
#: 1e-6 stops 8-116 nats short on kilpisjarvi, irt and hmm; 1e-13 costs 1.5x the iterations for
#: <= 17 nats, and diamonds never reaches 1e-9 within 1000. ``covariance="lr"`` (the exact
#: Hessian): L-BFGS's estimate underestimates the variances (start lp percentile 0.97-1.00 in high
#: d); the exact sandwich's draws are posterior-like (0.13-0.71), Pareto k drops (bci 4.3 -> 0.6),
#: downstream is unchanged, for 2.3-3.3x the fit's gradient count (+16-38% wall time).
#: The exact read-out is formed only for a fit that converged (stopped on ``rel_tol``): elsewhere
#: its Hessian is not negative definite as a rule (cluster study: the read-out fell back in 125
#: of the 132 unconverged large-target fits, after 1-5 min and 3-6 GB each), so ``"lr_lbfgs"``
#: is drawn from without forming it (``lr_skipped``). ``lr_max_gb``: the memory budget of the
#: exact read-out, in GiB, estimated by :func:`lr_memory_gb`; above it ``"lr"`` uses
#: ``"lr_lbfgs"`` without forming the Hessian (``lr_capped``). 1 GiB is n = 2364 in float64 and
#: 3344 in float32; time does not bind (about a minute at n = 5019 on 32 CPUs). ``None``: no
#: cap. ``init_log_sd``: the start's log scale ``omega0`` (lowered further if ``F`` is not finite
#: there). ``optimizer``
#: "trust_ncg" (:data:`OPTIMIZERS`) with SciPy's ``trust-ncg`` defaults, as the paper's code runs
#: it: ``initial_trust_radius`` 1, ``max_trust_radius`` 1000, ``trust_eta`` 0.15 (SciPy's ``eta``),
#: ``gtol`` 1e-4; ``cg_max_iters`` None (``2n``: SciPy's CG has no cap). ``rel_tol`` is then the
#: Newton-decrement test; ``c1``, ``c2``, ``max_halvings`` are L-BFGS's only. ``secant``: the pairs
#: of the ``"lr_lbfgs"`` read-out, ``"steps"`` (the fit's) or ``"cg"`` (``cg_pairs`` exact pairs
#: from CG at the fit, all kept, :func:`_cg_secant`); ``None``: ``"cg"`` under trust_ncg,
#: ``"steps"`` under L-BFGS. The trust region's few long steps make a poor secant read-out (draws'
#: ELBO on bci 10 m -1e6 .. -1.6e10, cscm_imputed -40k); 200 CG pairs give -6.8k .. -9.7k and
#: -31k .. -33k for 1-3 s (2026-11-26, 2 seeds; the exact read-out: bci -3.2k, Pareto k 7.4).
#: Under L-BFGS its own pairs are as good (cscm_imputed -32.6k against CG's -33.3k .. -34.5k).
#: ``lr_solver`` (:data:`LR_SOLVERS`) "dense": "lr" forms the Hessian, over ``lr_max_gb`` falling
#: back to "lr_lbfgs"; "krylov" / "auto" (above the budget only) draw "lr" exactly in bounded
#: memory instead (:func:`_lr_krylov`, read-out "lr_krylov"): CG to a relative residual
#: ``krylov_tol`` 1e-3 (tighter changed nothing measurable: bci variances along random directions
#: equal at 1e-3 .. 1e-7), at most ``krylov_max_iters`` 1000 per draw (bci 10 m 125-300, cscm
#: 40-135 with the scaling; 2026-12-02), and ``krylov_draws`` 8 draws (None: ``draws``), since each
#: costs about 2k Hessian-vector products (bci: 250-560, 3-9 s) where the dense draws are free.
#: The secant read-out's draws on bci and cscm_imputed all sit above the posterior's 95% lp
#: quantile; the exact ones at or below its median.
DADVI_DEFAULTS = dict(elbo_draws=5, standardize=False, covariance="lr", history=6,
                      max_iters=None, rel_tol=1e-9, c1=1e-4, c2=0.9, max_halvings=30, draws=100,
                      lr_max_gb=1.0, init_log_sd=0.0, optimizer="trust_ncg",
                      initial_trust_radius=1.0, max_trust_radius=1000.0, trust_eta=0.15,
                      gtol=1e-4, cg_max_iters=None, secant=None, cg_pairs=200,
                      lr_solver="dense", krylov_tol=1e-3, krylov_max_iters=1000,
                      krylov_draws=8)

#: ``optimizer`` values: the trust-region Newton-CG (SciPy's ``trust-ncg``, the paper's) and L-BFGS.
OPTIMIZERS = ("trust_ncg", "lbfgs")

#: ``lr_solver`` values: how ``covariance="lr"`` is drawn --- the dense Hessian (``"dense"``, over
#: ``lr_max_gb`` replaced by ``"lr_lbfgs"``), CG in bounded memory (``"krylov"``,
#: :func:`_lr_krylov`), or dense within ``lr_max_gb`` and CG above it (``"auto"``).
LR_SOLVERS = ("dense", "krylov", "auto")

#: ``max_iters=None``'s value per optimizer (see :data:`DADVI_DEFAULTS`).
_MAX_ITERS = {"trust_ncg": 1000, "lbfgs": 5000}

#: The exact read-out's extra peak memory, in units of its ``2n x 2n`` Hessian: measured 4.6-6.2
#: at n = 5019-8000 (bci and correlated-Gaussian targets, float32 and float64, 8 and 32 CPUs;
#: 7.0 at n = 9819 on 384 CPUs), against 1 for the matrix alone: the Hessian, its symmetrised
#: and negated copies, the Cholesky factor and the sandwich's ``2n x n`` solves are live together.
_LR_MEMORY_FACTOR = 6.0


def lr_memory_gb(n: int, dtype=float) -> float:
    """Estimated extra peak memory (GiB) of the exact ``"lr"`` read-out over ``n`` coordinates:
    :data:`_LR_MEMORY_FACTOR` dense ``2n x 2n`` matrices of ``dtype`` (``float``: the precision
    in force; an explicit dtype is taken as given, whatever the x64 setting)."""
    itemsize = (jnp.asarray(0.0).dtype if dtype is float else jnp.dtype(dtype)).itemsize
    return _LR_MEMORY_FACTOR * (2.0 * n) ** 2 * itemsize / 2.0 ** 30


#: ``DADVIResult.stop`` codes.
STOP_REASONS = ("running", "tolerance", "line search", "max_iters", "no finite start",
                "trust region")

_SHRINKS = 10                     # start-scale reductions tried for a non-finite F
_SHRINK = math.log(4.0)


class DADVIResult(NamedTuple):
    """One fixed-draw fit.

    ``draws`` (M, n) are from the read-out normal, with their ``log_p`` and ``log_q``. ``mean`` and
    ``log_sd`` are the fitted ``q``; ``center`` is the realised centroid ``mean + sd * gbar``.
    ``elbo`` is the objective ``F`` at the fit (in-sample, so optimistic). ``stop`` indexes
    :data:`STOP_REASONS`. ``n_grad`` counts log-density gradients (``K`` per evaluation of
    ``F``, plus two per Hessian-vector product of ``F``: ``trust_ncg``'s CG, ``n_hvp``, and the
    exact ``"lr"`` read-out's ``2n``),
    ``n_value`` value-only evaluations; ``omega0`` is the start's log scale, ``readout`` indexes
    :data:`READOUTS` with the read-out drawn from, and ``lr_failed`` whether that is a fallback.
    ``lr_capped`` is whether ``"lr"`` was replaced by ``"lr_lbfgs"`` because the Hessian's
    memory would exceed ``lr_max_gb`` (a configured choice, not a failure); ``lr_skipped`` whether
    the Hessian was not formed because the fit did not converge (a fallback, so ``lr_failed`` is
    set too). ``n_iter`` counts accepted steps, ``n_hvp`` the CG's Hessian-vector products and
    ``n_cg_capped`` the CG solves cut off by ``cg_max_iters`` (both 0 under ``"lbfgs"``). A failed
    fit (no step taken) repeats its centre with ``log_q = +inf``. With several starts, ``restart``
    is the index of the fit read out and ``elbo_starts`` (R,) each fit's objective (``-inf`` for
    one that took no step); every field but ``n_grad``, ``n_hvp`` and ``n_cg_capped`` (the totals
    over all fits) is the chosen fit's. One start: ``restart`` 0, ``elbo_starts`` ``(elbo,)``.
    ``krylov_iters`` is the ``"lr_krylov"`` read-out's CG iterations, the slowest draw's (0 if it
    was not run): its draws advance together, so its products, ``2 draws krylov_iters``, are in
    ``n_hvp``; its draws' ``log_q`` is NaN.
    """
    draws: Array
    log_p: Array
    log_q: Array
    mean: Array
    log_sd: Array
    center: Array
    elbo: Array
    n_iter: Array
    stop: Array
    n_grad: Array
    n_value: Array
    omega0: Array
    readout: Array
    lr_failed: Array
    failed: Array
    lr_capped: Array
    lr_skipped: Array
    n_hvp: Array
    n_cg_capped: Array
    restart: Array
    elbo_starts: Array
    krylov_iters: Array


class _Carry(NamedTuple):
    eta: Array            # (2n,): [mu, omega]
    f: Array
    g: Array
    hist: _Hist
    alpha: Array          # Algorithm 3's diagonal over the 2n coordinates
    PS: Array
    PZ: Array
    pmask: Array
    k: Array              # iterations (steps) taken
    n_eval: Array         # evaluations of F
    stop: Array           # 0 while running, else an index into STOP_REASONS
    shrinks: Array        # start-scale reductions made
    radius: Array         # trust_ncg: the trust radius (over the 2n coordinates)
    it: Array             # iterations, accepted or not (trust_ncg's max_iters counts these)
    n_hvp: Array          # Hessian-vector products of F (trust_ncg's CG)
    n_cg_capped: Array    # CG solves stopped by cg_max_iters


def _pattern(key: Array, count: int, n: int, dtype, standardize: bool) -> Array:
    """The fixed draws ``(K, n)``; standardised per coordinate (mean 0, sd 1) on request."""
    g = jax.random.normal(key, (count, n), dtype)
    if standardize:
        g = g - jnp.mean(g, axis=0)
        g = g / jnp.sqrt(jnp.mean(g * g, axis=0))
    return g


def _objective(logp: Callable, g: Array) -> Callable:
    """``F(eta)``: the fixed-draw ELBO (non-finite wherever any point is)."""
    K, n = g.shape
    const = 0.5 * jnp.mean(jnp.sum(g * g, axis=1)) + 0.5 * n * math.log(2.0 * math.pi)
    logp_many = jax.vmap(logp)

    def F(eta):
        mu, omega = eta[:n], eta[n:]
        return jnp.mean(logp_many(mu + jnp.exp(omega) * g)) + jnp.sum(omega) + const
    return F


def _init(vg: Callable, x0: Array, history: int, init_log_sd: float = 0.0,
          radius: float = 1.0) -> _Carry:
    """The start ``(x0, omega0)``, ``omega0 = init_log_sd`` lowered until ``F`` is finite there."""
    dtype, n = x0.dtype, x0.shape[0]

    def finite(f, g):
        return jnp.isfinite(f) & jnp.all(jnp.isfinite(g))

    def cond(s):
        i, _, f, g = s
        return ~finite(f, g) & (i < _SHRINKS)

    def body(s):
        i, omega, _, _ = s
        omega = omega - _SHRINK
        f, g = vg(jnp.concatenate([x0, omega]))
        return i + 1, omega, f, g

    omega = jnp.full((n,), init_log_sd, dtype)
    f, g = vg(jnp.concatenate([x0, omega]))
    i, omega, f, g = jax.lax.while_loop(cond, body, (jnp.asarray(0), omega, f, g))
    zeros = jnp.zeros((history, 2 * n), dtype)
    return _Carry(eta=jnp.concatenate([x0, omega]), f=f, g=g,
                  hist=_Hist(zeros, zeros, jnp.zeros((history,), dtype), jnp.asarray(1.0, dtype)),
                  alpha=jnp.ones((2 * n,), dtype), PS=zeros, PZ=zeros,
                  pmask=jnp.zeros((history,), dtype), k=jnp.asarray(0), n_eval=1 + i,
                  stop=jnp.where(finite(f, g), 0, 4), shrinks=i,
                  radius=jnp.asarray(radius, dtype), it=jnp.asarray(0), n_hvp=jnp.asarray(0),
                  n_cg_capped=jnp.asarray(0))


def _step(vg: Callable, c: _Carry, *, history: int, max_iters: int, rel_tol: float, c1: float,
          c2: float, max_halvings: int) -> _Carry:
    """One L-BFGS iteration on ``F`` (a no-op once stopped)."""
    d = _two_loop(-c.g, c.hist, history)
    d = jnp.where(jnp.dot(c.g, d) > 0, d, c.g)
    # With no curvature pair held (the first step, or every pair so far rejected) d is the raw
    # gradient, whose scale can be anything: L-BFGS-B's unit-length step. (bci: |grad F| ~ 1e11
    # after the first pair was rejected, and 30 halvings of lambda = 1 never reached a finite F.)
    norm = jnp.sqrt(jnp.dot(d, d))
    empty = jnp.all(c.hist.rho == 0)
    d = jnp.where(empty & (norm > 1.0), d / jnp.where(norm > 0, norm, 1.0), d)
    ok, eta, f, g, trials = _line_search(vg, c.eta, c.f, c.g, d, c1=c1, c2=c2,
                                         max_halvings=max_halvings)
    s, z = eta - c.eta, c.g - g
    hist = _lbfgs_push(c.hist, s, z, ok)
    alpha, PS, PZ, pmask = _recover(c.alpha, c.PS, c.PZ, c.pmask, s, z, ok)
    k = c.k + ok
    rel = jnp.abs(f - c.f) / jnp.maximum(jnp.maximum(jnp.abs(c.f), jnp.abs(f)), 1.0)
    stop = jnp.where(~ok, 2, jnp.where(rel < rel_tol, 1, jnp.where(k >= max_iters, 3, 0)))
    new = c._replace(eta=jnp.where(ok, eta, c.eta), f=jnp.where(ok, f, c.f),
                     g=jnp.where(ok, g, c.g), hist=hist, alpha=alpha, PS=PS, PZ=PZ, pmask=pmask,
                     k=k, n_eval=c.n_eval + trials, stop=stop, it=c.it + 1)
    return jax.tree_util.tree_map(lambda a, b: jnp.where(c.stop == 0, a, b), new, c)


def _norm(v):
    return jnp.sqrt(jnp.dot(v, v))


#: rho's rounding guard, in units of eps max(1, |F|). Conn, Gould & Toint use 10; F's own
#: evaluation noise is larger (hmm f32: spikes ~20 eps |F|), and the guard of Sun & Nocedal's
#: noise-tolerant trust region is twice the noise bound. Ablated on the f32 small targets
#: (8 seeds): 0 / 10 / 100 left 21 / 7 / 0 "trust region" stops at the optimum
_RHO_GUARD = 100.0


def _tr_step(vg: Callable, grad: Callable, c: _Carry, *, max_iters: int, rel_tol: float,
             gtol: float, trust_eta: float, max_trust_radius: float, cg_max_iters: int) -> _Carry:
    """One trust-region Newton-CG iteration (SciPy's ``trust-ncg``) on ``phi = -F``; a no-op once
    stopped.

    The step solves the exact local quadratic model (Hessian-vector products of ``F`` through one
    ``jax.linearize`` of its gradient) over the ball ``|p| <= radius`` by Steihaug's CG; it is
    accepted if ``rho``, the actual over the predicted decrease of ``phi``, exceeds ``trust_eta``,
    and the radius is quartered for ``rho < 1/4`` and doubled (to ``max_trust_radius``) for a
    boundary step with ``rho > 3/4``. Departures from SciPy: a proposal with a non-finite ``F`` or
    gradient has ``rho = -inf`` (rejected, radius quartered; SciPy's NaN ``rho`` would retry the
    same step forever); ``rho`` carries a rounding guard (both gains shifted by
    ``_RHO_GUARD eps max(1, |F|)``), so steps at ``F``'s noise level do not collapse the radius;
    besides SciPy's ``|grad| < gtol``, the Newton decrement stops on ``"tolerance"``: an interior
    step predicting a gain below ``max(rel_tol, eps) max(|F|, 1)`` (or none), confirmed by a
    re-solve to ``rtol sqrt(eps)`` and by the Cauchy point's gain, both below that threshold
    (``rel_tol = 0`` turns the test off). It is scale-free, and reachable in float32 where
    ``|grad| < 1e-4`` often is not. SciPy's ``pred <= 0`` on a boundary step, or a radius below
    ``eps max(1, |eta|)``, stops on ``"trust region"``."""
    dtype = c.eta.dtype
    eps = float(jnp.finfo(dtype).eps)
    _, lin = jax.linearize(grad, c.eta)

    def hvp(v):
        return -lin(v)

    def gain(sub):                                       # phi - m(p): the predicted decrease
        return jnp.dot(c.g, sub.p) - 0.5 * jnp.dot(sub.p, sub.Hp)

    sub = steihaug_cg(-c.g, hvp, c.radius, cg_max_iters)
    pred = gain(sub)
    n_hvp = sub.n_hvp
    # The Newton decrement: a full (interior) Newton-CG step predicting a gain below rel_tol |F|,
    # or below F's own resolution (eps |F|: a gain no evaluation of F can confirm), including
    # none at all (an interior pred <= 0 is rounding). Two checks guard it, both paid only by a
    # candidate. (1) The forcing tolerance only asks CG to halve the residual, which along a stiff
    # direction it can do in one product with a gain far below the Newton step's (reg_horseshoe:
    # curvature 9e8 along g, |g| 26, a "converged" step predicting 4e-7 where a full solve finds
    # 3920 nats), so a candidate is re-solved to rtol sqrt(eps), and that step is taken. (2) The
    # Cauchy point's gain (steepest descent within the radius, one product) bounds a sound CG
    # step's from below; a CG run at the cap on rounding can predict <= 0 far from any optimum
    # (bci_small f32: the first step, F ~ -6e14), so it must be below the threshold too. A solve
    # cut short by a cg_max_iters below n does not count; one at 2n (rounding at the optimum)
    # does. rel_tol = 0 turns the test off (SciPy's stops only).
    resolution = max(rel_tol, eps) if rel_tol > 0 else 0.0
    threshold = resolution * jnp.maximum(jnp.abs(c.f), 1.0)
    n2 = c.eta.shape[0]

    def candidate(sub, pred):
        truncated = sub.capped & (cg_max_iters < n2)
        return ~sub.hits_boundary & ~truncated & (pred < threshold)

    def verify():
        gn = _norm(c.g)
        u = c.g / jnp.where(gn > 0, gn, 1.0)
        kappa = -jnp.dot(u, lin(u))                 # phi's curvature along its (unit) gradient
        t = jnp.where(kappa > 0, jnp.minimum(gn / jnp.where(kappa > 0, kappa, 1.0), c.radius),
                      c.radius)                     # the Cauchy step's length
        cauchy = t * gn - 0.5 * t * t * kappa
        tight = steihaug_cg(-c.g, hvp, c.radius, cg_max_iters, rtol=math.sqrt(eps),
                            gain_exit=threshold)
        return tight, cauchy, tight.n_hvp + 1

    newton = jnp.asarray(False)
    if rel_tol > 0:
        check = candidate(sub, pred)
        sub, cauchy, extra = jax.lax.cond(
            check, verify, lambda: (sub, jnp.asarray(jnp.inf, dtype), jnp.asarray(0, n_hvp.dtype)))
        pred = gain(sub)
        n_hvp = n_hvp + extra
        newton = check & (cauchy < threshold) & candidate(sub, pred)
    p = sub.p
    f, g = vg(c.eta + p)
    finite = jnp.isfinite(f) & jnp.all(jnp.isfinite(g))
    good = finite & (pred > 0)
    # rho with a rounding guard (Conn, Gould & Toint 2000, sec. 17.4.2; Sun & Nocedal's noise-
    # tolerant trust region): both gains shifted by delta = _RHO_GUARD eps max(1, |F|), so a step
    # whose gains are at F's noise level has rho ~ 1 rather than a ratio of rounding errors
    # (f32: an accepted rounding spike made every neighbour look worse; the radius collapsed)
    delta = _RHO_GUARD * eps * jnp.maximum(1.0, jnp.abs(c.f))
    rho = jnp.where(good, (f - c.f + delta) / jnp.where(good, pred + delta, 1.0), -jnp.inf)
    radius = jnp.where(rho < 0.25, 0.25 * c.radius,
                       jnp.where((rho > 0.75) & sub.hits_boundary,
                                 jnp.minimum(2.0 * c.radius, max_trust_radius), c.radius))
    ok = rho > trust_eta
    s = jnp.where(ok, p, 0.0)
    z = jnp.where(ok, c.g - g, 0.0)
    hist = _lbfgs_push(c.hist, s, z, ok)
    alpha, PS, PZ, pmask = _recover(c.alpha, c.PS, c.PZ, c.pmask, s, z, ok)
    eta = jnp.where(ok, c.eta + p, c.eta)
    f_new, g_new = jnp.where(ok, f, c.f), jnp.where(ok, g, c.g)
    it = c.it + 1
    small = ok & (_norm(g_new) < gtol)
    floor = radius < jnp.finfo(dtype).eps * jnp.maximum(1.0, _norm(eta))
    stop = jnp.where(small | newton, 1, jnp.where((pred <= 0) | floor, 5,
                                                  jnp.where(it >= max_iters, 3, 0)))
    new = c._replace(eta=eta, f=f_new, g=g_new, hist=hist, alpha=alpha, PS=PS, PZ=PZ,
                     pmask=pmask, k=c.k + ok, n_eval=c.n_eval + 2, stop=stop, radius=radius,
                     it=it, n_hvp=c.n_hvp + n_hvp, n_cg_capped=c.n_cg_capped + sub.capped)
    # SciPy does not step from a point whose gradient is already below gtol
    new = jax.tree_util.tree_map(lambda a, b: jnp.where(_norm(c.g) < gtol, b, a), new,
                                 c._replace(stop=jnp.asarray(1, c.stop.dtype)))
    return jax.tree_util.tree_map(lambda a, b: jnp.where(c.stop == 0, a, b), new, c)


#: The read-outs, as ``DADVIResult.readout`` codes (the one actually drawn from).
READOUTS = ("diag", "lr_lbfgs", "lr", "lr_krylov")
_HVP_BATCH = 32                   # Hessian-vector products per vmapped batch (memory bound)


def _hessian(F: Callable, eta: Array) -> Array:
    """The dense Hessian of ``F`` at ``eta``: ``2n`` Hessian-vector products (forward over
    reverse), ``_HVP_BATCH`` at a time, symmetrised."""
    grad = jax.grad(F)
    basis = jnp.eye(eta.shape[0], dtype=eta.dtype)
    H = jax.lax.map(lambda e: jax.jvp(grad, (eta,), (e,))[1], basis, batch_size=_HVP_BATCH)
    return 0.5 * (H + H.T)


def _lr_exact(F: Callable, eta: Array, v: Array):
    """Cholesky factor and log-determinant of ``J^T (-hess F)^-1 J``, ``J = [I; diag(v)]`` (NaN
    if ``-hess F`` or the sandwich is not positive definite)."""
    n = v.shape[0]
    L = jnp.linalg.cholesky(-_hessian(F, eta))
    J = jnp.concatenate([jnp.eye(n, dtype=eta.dtype), jnp.diag(v)])
    X = jax.scipy.linalg.cho_solve((L, True), J)
    sigma = J.T @ X
    Ls = jnp.linalg.cholesky(0.5 * (sigma + sigma.T))
    return Ls, 2.0 * jnp.sum(jnp.log(jnp.diagonal(Ls)))


def _tridiag_inv_sqrt_e1(al: Array, be: Array, k: Array, size: int) -> Array:
    """``T^-1/2 e_1`` for the leading ``size x size`` block of the CG tridiagonal (``k <= size``
    rows in it, the identity beyond), ``NaN`` if ``T`` is not positive definite."""
    al, be = al[:size], be[:size]
    idx = jnp.arange(size)
    inside = idx < k
    al_safe = jnp.where(inside, al, 1.0)
    prev = jnp.where((idx > 0) & inside, jnp.roll(be, 1) / jnp.roll(al_safe, 1), 0.0)
    d = jnp.where(inside, 1.0 / al_safe + prev, 1.0)
    e = jnp.where(idx[:-1] < k - 1, jnp.sqrt(jnp.abs(be[:-1])) / al_safe[:-1], 0.0)
    lam, Q = jnp.linalg.eigh(jnp.diag(d) + jnp.diag(e, 1) + jnp.diag(e, -1))
    y = Q @ (Q[0] / jnp.sqrt(jnp.where(lam > 0, lam, 1.0)))
    return jnp.where(jnp.all(lam > 0), y, jnp.nan)


def _inv_sqrt_cg(hvp: Callable, B: Array, max_iters: int, tol: float):
    """``A^-1/2 b`` for each row ``b`` of ``B`` (M, m), ``A`` symmetric positive definite and
    given by ``hvp`` (one vector), in bounded memory: ``(Z, k, ok)``, each per row.

    CG on ``A x = b`` from ``x = 0`` is the Lanczos process started at ``b``: its coefficients
    give the tridiagonal ``T_k`` (``1/alpha_j + beta_{j-1}/alpha_{j-1}`` on the diagonal,
    ``sqrt(beta_j)/alpha_j`` off it) and its residuals the Lanczos vectors ``v_j = (-1)^j r_j /
    |r_j|``, and ``A^-1/2 b ~ |b| V_k T_k^-1/2 e_1``. Pass 1 runs CG until the residual is below
    ``tol |b|`` (or ``max_iters``), keeping only the coefficients. ``T_k^-1/2 e_1`` comes from an
    eigendecomposition at the smallest power of two (from 32) that holds ``k``, row by row. Pass 2
    reruns the recurrence with the stored coefficients and accumulates ``z`` from the residuals,
    so the basis is never stored: memory is a few ``m``-vectors per row and one ``O(k^2)`` matrix
    at a time; ``2k`` products per row (the rows advance together: the batch costs ``2 max k``
    vectorised products). ``ok`` is false at non-positive curvature (CG's ``p.Ap <= 0``) or a
    non-positive Ritz value; ``k`` is ``max_iters`` if it did not converge.

    **Both passes are one loop.** Pass 2 must reproduce pass 1's residuals bit for bit: without
    reorthogonalisation the iterates lose orthogonality on a wide spectrum (which delays
    convergence but not its limit, Greenbaum 1989), and from there any rounding difference makes
    the rebuilt basis inconsistent with ``T_k``. A vectorised product rounds by a row's position
    in the batch, and two loops compiled apart need not round alike: as two loops, batched rows of
    a 60-d matrix of condition 1e4 came out 6-19% wrong where single rows are within 2e-5. So one
    ``while_loop`` runs pass 1, then (once every row has converged) forms the coefficients and
    restarts in pass 2, through the same product op and the same recurrence expression, only the
    step's coefficient read from the record rather than computed. Accuracy floors at about 1e-5
    relative (``tol`` below about 1e-6 buys nothing)."""
    dtype = B.dtype
    M = B.shape[0]
    sizes = sorted({min(32 * 2 ** i, max_iters) for i in range(max(1, math.ceil(math.log2(
        max(max_iters, 32) / 32)) + 1))})
    hvps = jax.vmap(hvp)
    bn2 = jnp.sum(B * B, axis=1)
    bn = jnp.sqrt(bn2)
    rows = jnp.arange(M)

    def coeffs(al, be, k):
        def one(args):
            al_, be_, k_ = args
            branches = [lambda a, e, kk, n=n: jnp.zeros((max_iters,), dtype).at[:n].set(
                _tridiag_inv_sqrt_e1(a, e, kk, n)) for n in sizes]
            which = jnp.minimum(jnp.searchsorted(jnp.asarray(sizes), k_), len(sizes) - 1)
            return jax.lax.switch(which, branches, al_, be_, k_)
        return jax.lax.map(one, (al, be, k)) * bn[:, None]   # one O(k^2) matrix at a time

    def body(st):
        phase, r, p, rr, j, al, be, k, ok, y, z = st
        Ap = hvps(p)                                             # the one product op
        pAp = jnp.sum(p * Ap, axis=1)
        good = jnp.isfinite(pAp) & (pAp > 0)
        a_new = rr / jnp.where(good, pAp, 1.0)
        jj = jnp.minimum(j, max_iters - 1)
        live = jnp.where(phase == 0, ~(k >= 0), j < k)           # pass 1: k < 0 while running
        a = jnp.where(phase == 0, a_new, al[rows, jj])
        z = jnp.where((phase == 1) & live[:, None],
                      z + (y[rows, jj] * jnp.where(j % 2 == 0, 1.0, -1.0)
                           / jnp.sqrt(rr))[:, None] * r, z)
        r2 = r - a[:, None] * Ap                                 # the one recurrence
        rr2 = jnp.sum(r2 * r2, axis=1)
        b_new = rr2 / jnp.where(rr > 0, rr, 1.0)
        bt = jnp.where(phase == 0, b_new, be[rows, jj])
        p2 = r2 + bt[:, None] * p
        rec = (phase == 0) & live
        al = jnp.where(rec[:, None] & (jnp.arange(max_iters) == jj[:, None]), a_new[:, None], al)
        be = jnp.where(rec[:, None] & (jnp.arange(max_iters) == jj[:, None]), b_new[:, None], be)
        ok = jnp.where(rec, ok & good, ok)
        j2 = jnp.where(live, j + 1, j)
        finished = rec & (~good | (jnp.sqrt(rr2) <= tol * bn) | (j2 >= max_iters))
        k = jnp.where(finished, j2, k)
        r, p, rr = (jnp.where(live[:, None], r2, r), jnp.where(live[:, None], p2, p),
                    jnp.where(live, rr2, rr))

        def to_pass2(_):                                         # once, when every row is done
            yy = coeffs(al, be, k)
            okk = ok & jnp.all(jnp.isfinite(yy), axis=1)
            return (jnp.asarray(1), B, B, bn2, jnp.zeros_like(j), okk,
                    jnp.where(jnp.isfinite(yy), yy, 0.0))

        def stay(_):
            return phase, r, p, rr, j2, ok, y
        switch = (phase == 0) & jnp.all(k >= 0)
        phase, r, p, rr, j2, ok, y = jax.lax.cond(switch, to_pass2, stay, None)
        phase = jnp.where((phase == 1) & ~switch & jnp.all(j2 >= k), 2, phase)
        return phase, r, p, rr, j2, al, be, k, ok, y, z

    zeros = jnp.zeros((M, max_iters), dtype)
    k0 = jnp.where(bn == 0, 0, -1)
    st = (jnp.asarray(0), B, B, bn2, jnp.zeros_like(k0), zeros, zeros, k0, bn > 0,
          zeros, jnp.zeros_like(B))
    # a batch of zero rows has nothing to do
    st = jax.lax.cond(jnp.all(k0 >= 0), lambda s: (jnp.asarray(2),) + s[1:], lambda s: s, st)
    *_, k, ok, _, z = jax.lax.while_loop(lambda st: st[0] < 2, body, st)
    return z, jnp.maximum(k, 0), ok


def _cg_secant(F: Callable, eta: Array, key: Array, n_pairs: int, history: int):
    """Algorithm 3's factors ``(alpha, PS, PZ, pmask)`` from exact curvature pairs at ``eta``, and
    the Hessian-vector products spent.

    Plain CG on ``(-hess F) x = b`` from ``x = 0``, ``b ~ N(0, I)`` (``key``), for at most
    ``n_pairs`` iterations: each direction ``d`` with its product, ``(d, -hess F d)``, is a pair
    ``(s, z)`` exactly as a step's (``z = grad F(eta) - grad F(eta + s)`` for a quadratic), fed
    through Algorithm 3 from ``alpha = 1`` and an empty ``history``-pair buffer. CG stops at
    non-positive curvature (the pair is then rejected) or a residual below ``1e-10 |b|``."""
    dtype, m = eta.dtype, eta.shape[0]
    _, lin = jax.linearize(jax.grad(F), eta)
    b = jax.random.normal(key, (m,), dtype)
    tol = 1e-10 * _norm(b)
    zeros = jnp.zeros((history, m), dtype)

    def body(st):
        alpha, PS, PZ, pmask, r, d, j, _ = st
        Ad = -lin(d)
        dAd = jnp.dot(d, Ad)
        ok = dAd > 0
        alpha, PS, PZ, pmask = _recover(alpha, PS, PZ, pmask, d, Ad, ok)
        rr = jnp.dot(r, r)
        r_new = r - (rr / jnp.where(ok, dAd, 1.0)) * Ad
        rr_new = jnp.dot(r_new, r_new)
        d_new = r_new + (rr_new / jnp.where(rr > 0, rr, 1.0)) * d
        return alpha, PS, PZ, pmask, r_new, d_new, j + 1, ~ok | (jnp.sqrt(rr_new) <= tol)

    init = (jnp.ones((m,), dtype), zeros, zeros, jnp.zeros((history,), dtype), b, b,
            jnp.asarray(0), jnp.asarray(False))
    alpha, PS, PZ, pmask, *_, j, _ = jax.lax.while_loop(
        lambda st: ~st[-1] & (st[-2] < n_pairs), body, init)
    return (alpha, PS, PZ, pmask), j


def _lr_krylov(F: Callable, eta: Array, v: Array, key: Array, draws: int, max_iters: int,
               tol: float):
    """``draws`` exact draws' offsets from the linear-response normal, ``J^T H^-1/2 eps`` (``H =
    -hess F``, ``J = [I; diag(v)]``, ``eps ~ N(0, I_2n)``), without forming ``H``:
    ``(offsets (draws, n), ok, k)`` (``k``: the slowest draw's CG iterations).

    ``Cov(J^T z) = J^T H^-1 J`` for any ``z`` with covariance ``H^-1``, so ``z = C Hs^-1/2 eps``
    with the scaled ``Hs = C H C`` serves as well; ``C = diag(exp(omega), 1/sqrt(2))`` is the
    mean-field fit's own curvature guess (``-d2F/dmu2 ~ exp(-2 omega)``, ``-d2F/domega2 ~ 2``),
    which cuts the CG iterations (:func:`_inv_sqrt_cg`). ``ok``: every draw converged within
    ``max_iters`` with positive curvature throughout."""
    n = v.shape[0]
    _, lin = jax.linearize(jax.grad(F), eta)
    c = jnp.concatenate([jnp.exp(eta[n:]), jnp.full((n,), math.sqrt(0.5), eta.dtype)])
    eps = jax.random.normal(key, (draws, 2 * n), eta.dtype)
    Z, k, ok = _inv_sqrt_cg(lambda w: -c * lin(c * w), eps, max_iters, tol)
    Z = Z * c
    ok = jnp.all(ok & (k < max_iters)) & jnp.all(jnp.isfinite(Z))
    return Z[:, :n] + v * Z[:, n:], ok, jnp.max(k)


def _readout(logp: Callable, c: _Carry, g: Array, key: Array, *, covariance: str, draws: int,
             F: Callable | None = None, secant_factors=None, krylov=None):
    """``draws`` from the read-out normal: ``(phi, log_p, log_q, center, readout, k_krylov)``.

    ``covariance="lr"`` (needs the objective ``F``) falls back to ``"lr_lbfgs"``, and that to
    ``"diag"``, when its covariance is not positive definite; ``readout`` indexes
    :data:`READOUTS` with the one used. The exact Hessian is formed only if the fit converged
    (``c.stop`` is ``"tolerance"``), under a ``lax.cond``, so an unconverged fit never pays for
    it; it then falls back to ``"lr_lbfgs"`` as for a non-positive-definite one.
    ``secant_factors`` replaces the fit's own ``(alpha, PS, PZ, pmask)`` in the ``"lr_lbfgs"``
    read-out (``secant="cg"``: :func:`_cg_secant`). ``krylov`` (``{"max_iters", "tol"}``) draws
    ``"lr"`` by :func:`_lr_krylov` instead of the dense Hessian (``"lr_krylov"``, ``log_q`` NaN:
    its density needs the Hessian's log-determinant); ``k_krylov`` is the slowest draw's CG
    iterations (0 otherwise)."""
    dtype, n = c.eta.dtype, g.shape[1]
    mu, omega = c.eta[:n], c.eta[n:]
    sd = jnp.exp(omega)
    v = sd * jnp.mean(g, axis=0)
    center = mu + v
    u = jax.random.normal(key, (draws, n), dtype)
    const = 0.5 * n * math.log(2.0 * math.pi)
    phi = mu + sd * u
    log_q = -0.5 * jnp.sum(u * u, axis=1) - jnp.sum(omega) - const
    readout = jnp.asarray(0)

    def take(ok, code, phi_new, log_q_new):
        return (jnp.where(ok, phi_new, phi), jnp.where(ok, log_q_new, log_q),
                jnp.where(ok, code, readout))

    if covariance in ("lr_lbfgs", "lr"):
        fa, fPS, fPZ, fmask = (secant_factors if secant_factors is not None
                               else (c.alpha, c.PS, c.PZ, c.pmask))
        beta, gamma = _factors(fa, fPS, fPZ, fmask)
        alpha = fa[:n] + v * v * fa[n:]
        beta = beta[:n] + v[:, None] * beta[n:]
        draw, logdet = _normal(center, alpha, beta, gamma)
        phi_lr = draw(u)
        ok = jnp.isfinite(logdet) & jnp.all(jnp.isfinite(phi_lr))
        phi, log_q, readout = take(ok, 1, phi_lr,
                                   -0.5 * (logdet + jnp.sum(u * u, axis=1)) - const)
    k_krylov = jnp.asarray(0)
    if covariance == "lr" and krylov is not None:
        eps_key = jax.random.fold_in(key, 2)
        off, ok, k_krylov = jax.lax.cond(
            c.stop == STOP_REASONS.index("tolerance"),
            lambda e: _lr_krylov(F, e, v, eps_key, draws, krylov["max_iters"], krylov["tol"]),
            lambda e: (jnp.zeros((draws, n), dtype), jnp.asarray(False), jnp.asarray(0)), c.eta)
        phi, log_q, readout = take(ok, READOUTS.index("lr_krylov"), center + off,
                                   jnp.full((draws,), jnp.nan, dtype))
    elif covariance == "lr":
        Ls, logdet = jax.lax.cond(
            c.stop == STOP_REASONS.index("tolerance"), lambda e: _lr_exact(F, e, v),
            lambda e: (jnp.zeros((n, n), dtype), jnp.asarray(jnp.nan, dtype)), c.eta)
        phi_x = center + u @ Ls.T
        ok = jnp.isfinite(logdet) & jnp.all(jnp.isfinite(phi_x))
        phi, log_q, readout = take(ok, 2, phi_x, -0.5 * (logdet + jnp.sum(u * u, axis=1)) - const)
    log_p = jax.vmap(logp)(phi)
    log_p = jnp.where(jnp.isfinite(log_p), log_p, -jnp.inf)
    return phi, log_p, log_q, center, readout, k_krylov


def _fit(logp: Callable, x0: Array, key: Array, *, elbo_draws: int, standardize: bool,
         covariance: str, history: int, max_iters: int, rel_tol: float, c1: float, c2: float,
         max_halvings: int, draws: int, lr_max_gb: float | None = None,
         init_log_sd: float = 0.0, optimizer: str = "trust_ncg", initial_trust_radius: float = 1.0,
         max_trust_radius: float = 1000.0, trust_eta: float = 0.15, gtol: float = 1e-4,
         cg_max_iters: int | None = None, secant: str | None = None,
         cg_pairs: int = 200, lr_solver: str = "dense", krylov_tol: float = 1e-3,
         krylov_max_iters: int = 1000, krylov_draws: int | None = 8) -> DADVIResult:
    """One fit (``x0`` (n,)) or the best of several (``x0`` (R, n)), traceable."""
    n = x0.shape[-1]
    capped = (covariance == "lr" and lr_max_gb is not None
              and lr_memory_gb(n, x0.dtype) > lr_max_gb)
    # static: "lr" by the dense Hessian, or by CG (bounded memory) when asked or, under "auto",
    # where the dense one is over the budget; otherwise a capped "lr" is "lr_lbfgs"
    krylov = None
    if covariance == "lr" and (lr_solver == "krylov" or (lr_solver == "auto" and capped)):
        krylov = dict(max_iters=krylov_max_iters, tol=krylov_tol)
        if krylov_draws is not None:
            draws = krylov_draws
    elif capped:                          # the Hessian is never traced
        covariance = "lr_lbfgs"
    g_key, draw_key = jax.random.split(key)
    g = _pattern(g_key, elbo_draws, n, x0.dtype, standardize)
    F = _objective(logp, g)
    vg = jax.value_and_grad(F)
    if optimizer == "trust_ncg":
        grad = jax.grad(F)
        opts = dict(max_iters=max_iters, rel_tol=rel_tol, gtol=gtol, trust_eta=trust_eta,
                    max_trust_radius=max_trust_radius,
                    cg_max_iters=2 * n if cg_max_iters is None else cg_max_iters)

        def body(c):
            return _tr_step(vg, grad, c, **opts)
    else:
        opts = dict(history=history, max_iters=max_iters, rel_tol=rel_tol, c1=c1, c2=c2,
                    max_halvings=max_halvings)

        def body(c):
            return _step(vg, c, **opts)
    def run(x):
        return jax.lax.while_loop(lambda c: c.stop == 0, body,
                                  _init(vg, x, history, init_log_sd, initial_trust_radius))

    if x0.ndim == 1:
        c = run(x0)
        best, f_starts = jnp.asarray(0), c.f[None]
        n_eval, n_hvp, n_cg_capped = c.n_eval, c.n_hvp, c.n_cg_capped
    else:
        # one after another (memory: one fit's carry at a time), against the same fixed draws
        cs = jax.lax.map(run, x0)
        f_starts = jnp.where((cs.k > 0) & jnp.isfinite(cs.f), cs.f, -jnp.inf)
        best = jnp.argmax(f_starts)
        c = jax.tree_util.tree_map(lambda a: a[best], cs)
        n_eval, n_hvp, n_cg_capped = (jnp.sum(cs.n_eval), jnp.sum(cs.n_hvp),
                                      jnp.sum(cs.n_cg_capped))
    factors, n_pair_hvp = None, 0
    if secant is None:
        secant = "cg" if optimizer == "trust_ncg" else "steps"
    if secant == "cg" and covariance in ("lr_lbfgs", "lr"):
        # every pair is kept (history cg_pairs, not the fit's): the low-rank part is then CG's
        # exact inverse on its Krylov space (exact on a Gaussian at cg_pairs >= 2n)
        factors, n_pair_hvp = _cg_secant(F, c.eta, jax.random.fold_in(draw_key, 1), cg_pairs,
                                         cg_pairs)
    phi, log_p, log_q, center, readout, k_krylov = _readout(
        logp, c, g, draw_key, covariance=covariance, draws=draws, F=F, secant_factors=factors,
        krylov=krylov)
    # the Krylov read-out's two CG passes, every draw run to the slowest one's count
    n_krylov_hvp = 2 * draws * k_krylov
    # a Hessian-vector product counts as two gradients of F (trust_ncg's CG; the exact Hessian is
    # 2n of them, formed only for a converged fit)
    converged = c.stop == STOP_REASONS.index("tolerance")
    skipped = jnp.asarray(covariance == "lr") & ~converged
    n_hess = (jnp.where(converged, 2 * (2 * n) * elbo_draws, 0)
              if covariance == "lr" and krylov is None else 0)
    failed = c.k == 0
    phi = jnp.where(failed, jnp.broadcast_to(center, phi.shape), phi)
    log_q = jnp.where(failed, jnp.inf, log_q)
    log_p = jnp.where(failed, logp(center), log_p)
    return DADVIResult(draws=phi, log_p=log_p, log_q=log_q, mean=c.eta[:n], log_sd=c.eta[n:],
                       center=center, elbo=c.f, n_iter=c.k, stop=c.stop,
                       n_grad=(n_eval * elbo_draws
                               + 2 * elbo_draws * (n_hvp + n_pair_hvp + n_krylov_hvp) + n_hess),
                       n_value=jnp.asarray(draws + 1),
                       omega0=init_log_sd - _SHRINK * c.shrinks, readout=readout,
                       lr_failed=readout < READOUTS.index(covariance), failed=failed,
                       lr_capped=jnp.asarray(capped), lr_skipped=skipped,
                       n_hvp=n_hvp + n_pair_hvp + n_krylov_hvp,
                       n_cg_capped=n_cg_capped, restart=best, elbo_starts=f_starts,
                       krylov_iters=k_krylov)


def dadvi_options(kwargs: dict) -> dict:
    """:data:`DADVI_DEFAULTS` updated with ``kwargs``, validated (unknown keys raise)."""
    opts = dict(DADVI_DEFAULTS)
    unknown = sorted(set(kwargs) - set(opts))
    if unknown:
        raise TypeError(f"unknown DADVI option(s) {unknown} (it takes {sorted(opts)})")
    opts.update(kwargs)
    if opts["optimizer"] not in OPTIMIZERS:
        raise ValueError(f"DADVI option optimizer must be one of {list(OPTIMIZERS)}, got "
                         f"{opts['optimizer']!r}")
    if opts["max_iters"] is None:
        opts["max_iters"] = _MAX_ITERS[opts["optimizer"]]
    for name, low in (("elbo_draws", 2), ("history", 1), ("max_iters", 1),
                      ("max_halvings", 1), ("draws", 1)):
        v = opts[name]
        if not (isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= low):
            extra = (" (one draw makes the objective unbounded: a point at the mode with an "
                     "infinite scale)") if name == "elbo_draws" else ""
            raise ValueError(f"DADVI option {name} must be an integer >= {low}, got {v!r}{extra}")
        opts[name] = int(v)
    if not isinstance(opts["standardize"], (bool, np.bool_)):
        raise ValueError(f"DADVI option standardize must be a bool, got {opts['standardize']!r}")
    opts["standardize"] = bool(opts["standardize"])
    if opts["covariance"] not in READOUTS:
        raise ValueError(f"DADVI option covariance must be one of {list(READOUTS)}, got "
                         f"{opts['covariance']!r}")
    cap = opts["lr_max_gb"]
    if cap is not None:
        if not (isinstance(cap, (int, float, np.integer, np.floating))
                and not isinstance(cap, bool) and math.isfinite(cap) and cap > 0):
            raise ValueError(f"DADVI option lr_max_gb must be a positive number (GiB) or None, "
                             f"got {cap!r}")
        opts["lr_max_gb"] = float(cap)
    w0 = opts["init_log_sd"]
    if not (isinstance(w0, (int, float, np.integer, np.floating)) and not isinstance(w0, bool)
            and math.isfinite(w0)):
        raise ValueError(f"DADVI option init_log_sd must be a finite number, got {w0!r}")
    opts["init_log_sd"] = float(w0)
    for name in ("initial_trust_radius", "max_trust_radius", "trust_eta", "gtol"):
        v = opts[name]
        if not (isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
                and math.isfinite(v)):
            raise ValueError(f"DADVI option {name} must be a finite number, got {v!r}")
        opts[name] = float(v)
    if not 0 < opts["initial_trust_radius"] < opts["max_trust_radius"]:
        raise ValueError("DADVI trust radii need 0 < initial_trust_radius < max_trust_radius, got "
                         f"{opts['initial_trust_radius']!r} and {opts['max_trust_radius']!r}")
    if not 0 <= opts["trust_eta"] < 0.25:
        raise ValueError(f"DADVI option trust_eta must be in [0, 0.25), got {opts['trust_eta']!r}")
    if opts["gtol"] < 0:
        raise ValueError(f"DADVI option gtol must be >= 0, got {opts['gtol']!r}")
    if opts["secant"] not in (None, "steps", "cg"):
        raise ValueError(f"DADVI option secant must be None, 'steps' or 'cg', got "
                         f"{opts['secant']!r}")
    v = opts["cg_pairs"]
    if not (isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= 1):
        raise ValueError(f"DADVI option cg_pairs must be an integer >= 1, got {v!r}")
    opts["cg_pairs"] = int(v)
    cap = opts["cg_max_iters"]
    if cap is not None:
        if not (isinstance(cap, (int, np.integer)) and not isinstance(cap, bool) and cap >= 1):
            raise ValueError(f"DADVI option cg_max_iters must be an integer >= 1 or None, got "
                             f"{cap!r}")
        opts["cg_max_iters"] = int(cap)
    if opts["lr_solver"] not in LR_SOLVERS:
        raise ValueError(f"DADVI option lr_solver must be one of {list(LR_SOLVERS)}, got "
                         f"{opts['lr_solver']!r}")
    for name in ("krylov_max_iters", "krylov_draws"):
        v = opts[name]
        if v is None and name == "krylov_draws":
            continue
        if not (isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= 1):
            raise ValueError(f"DADVI option {name} must be an integer >= 1"
                             f"{' or None' if name == 'krylov_draws' else ''}, got {v!r}")
        opts[name] = int(v)
    kt = opts["krylov_tol"]
    if not (isinstance(kt, (int, float, np.integer, np.floating)) and not isinstance(kt, bool)
            and math.isfinite(kt) and 0 < kt < 1):
        raise ValueError(f"DADVI option krylov_tol must be in (0, 1), got {kt!r}")
    opts["krylov_tol"] = float(kt)
    rt = opts["rel_tol"]
    if not (isinstance(rt, (int, float, np.integer, np.floating)) and not isinstance(rt, bool)
            and math.isfinite(rt) and rt >= 0):
        raise ValueError(f"DADVI option rel_tol must be finite and >= 0, got {rt!r}")
    opts["rel_tol"] = float(rt)
    if not 0 < opts["c1"] < opts["c2"] < 1:
        raise ValueError(f"DADVI Wolfe constants need 0 < c1 < c2 < 1, got c1={opts['c1']!r}, "
                         f"c2={opts['c2']!r}")
    return opts


def dadvi(logp: Callable[[Array], Array], x0, key, **options) -> DADVIResult:
    """Fixed-draw mean-field VI (DADVI) on a flat target ``logp: (n,) -> ()`` from ``x0``.

    ``x0`` is one start ``(n,)`` or several ``(R, n)``, of which the best fit is read out (see
    *Restarts* in the module docstring). ``options`` are those of :data:`DADVI_DEFAULTS`.
    ``logp`` may return ``-inf``/NaN off its support. Compiled once per call (``logp`` is closed
    over), so call it once per fit rather than in a loop.
    """
    opts = dadvi_options(options)
    x0 = jnp.asarray(x0, float)
    if x0.ndim not in (1, 2) or x0.shape[0] == 0:
        raise ValueError(f"DADVI's x0 must be one start (n,) or several (R, n), got shape "
                         f"{x0.shape}")
    return jax.jit(lambda x, k: _fit(logp, x, k, **opts))(x0, key)
