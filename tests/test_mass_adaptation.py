"""Tests for constant mass-matrix adaptation.

Two diagonal mass adaptations:

* ``mass_adapt="covariance"`` (default) --- the empirical target covariance via a
  stochastic-approximation running estimate (shared ``(n+n0)^{-kappa}`` schedule, k=0.75,
  n0=5). On a Gaussian ``M^{-1} -> diag(Cov)``.
* ``mass_adapt="score"`` --- the diagonal mass fit to the *score* (gradient) covariance by
  SGD on the KL objective, i.e. exactly the constant (``depends_on=[None]``) learned block
  metric of explicit RMHMC. Its minimiser is ``M_d = E[g_d^2]`` (the precision on a
  Gaussian). The KL-SGD has a mild upward bias (shared with ``MetricAdaptation``) from the
  heavy-tailed ``g^2``, so it is checked loosely / against the block metric, not exactly.

Seeds are fixed, so pass/fail is deterministic.
"""

import numpy as np

import pytest

from mimcs.testing import correlated_gaussian, hmc, nuts, evaluate, explicit_rmhmc
from mimcs.hmc import Exp


def test_covariance_mass_converges_to_target_covariance():
    """The (SA) empirical-covariance mass: ``M^{-1} -> diag(Cov)`` on a Gaussian."""
    cov = np.array([[2.0, 1.4], [1.4, 1.5]])
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=cov)
    s = hmc(n_leapfrog=20, step_size=0.5, mass_adapt="covariance")(prob.model, seed=0)
    s.warmup(4000)
    inv_mass = np.asarray(s.state.ham_params["T"])
    ratio = inv_mass / np.diag(cov)
    assert np.all((ratio > 0.8) & (ratio < 1.25)), \
        f"inv_mass {inv_mass} not near diag(cov) {np.diag(cov)}"


def test_dense_rank_one_update_matches_full_sa_covariance():
    """The dense mass keeps only the Cholesky factor, updated rank-one each step; it must
    reproduce the full-matrix stochastic-approximation covariance to the float32 floor."""
    import jax.numpy as jnp
    from mimcs.adaptation._cholesky import chol_update
    from mimcs.adaptation._stochastic import rm_gain

    rng = np.random.default_rng(0)
    d = 4
    true = np.array([[2.0, 1.4, 0.3, 0.1], [1.4, 1.5, 0.2, 0.0],
                     [0.3, 0.2, 1.0, 0.4], [0.1, 0.0, 0.4, 1.2]])
    xs = rng.standard_normal((1500, d)) @ np.linalg.cholesky(true).T + np.array([1, -2, 0, 3])

    mean = np.zeros(d)
    cov = np.eye(d)                 # full-matrix reference
    lmean = np.zeros(d)
    chol = jnp.eye(d)               # rank-one Cholesky
    for n, x in enumerate(xs, 1):
        g = rm_gain(n)
        dc = x - mean
        mean = mean + g * dc
        cov = (1 - g) * cov + g * np.outer(dc, dc)
        dl = x - lmean
        lmean = lmean + g * dl
        chol = jnp.sqrt(1 - g) * chol_update(chol, jnp.sqrt(g / (1 - g)) * jnp.asarray(dl))

    LLt = np.asarray(chol @ chol.T)
    assert np.abs(LLt - cov).max() < 1e-4


def test_dense_mass_samples_gaussian(artifacts_dir):
    """End-to-end: HMC with the dense (rank-one updated) mass samples a Gaussian."""
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])
    report = evaluate(
        prob, {"dense": hmc(n_leapfrog=5, step_size=0.5, metric="dense")},
        n_warmup=2000, n_samples=8000, seed=0,
        out_dir=str(artifacts_dir / "dense_mass_gaussian"))
    print("\n" + report.summary())
    report.assert_correct()


def test_score_mass_matches_constant_block_metric():
    """The score-covariance KL mass is exactly the constant (depends_on=[None]) learned
    block metric: the two learned diagonal masses must agree."""
    cov = np.array([[2.0, 1.4], [1.4, 1.5]])
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=cov)
    n = 8000

    s = hmc(n_leapfrog=20, step_size=0.5, target_accept=0.8,
            mass_adapt="score")(prob.model, seed=0)
    s.warmup(n)
    mass_score = np.exp(s._sm_blocks["T"].log_mass)

    b = explicit_rmhmc(metrics={"x": Exp()},
                       n_leapfrog=20, step_size=0.5, target_accept=0.8)(prob.model, seed=0)
    b.warmup(n)
    mass_block = np.exp(np.asarray(b.state.ham_params["x"]["b"]))

    rel = np.abs(mass_score / mass_block - 1.0)
    assert np.all(rel < 0.25), \
        f"score mass {mass_score} disagrees with block metric mass {mass_block}"


def test_score_mass_in_ballpark_of_score_covariance():
    """The score mass targets ``E[g^2] = diag(precision)`` on a Gaussian (loose bounds: the
    KL-SGD has a mild documented upward bias)."""
    cov = np.array([[2.0, 1.4], [1.4, 1.5]])
    precision = np.linalg.inv(cov)
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=cov)
    s = hmc(n_leapfrog=20, step_size=0.5, mass_adapt="score")(prob.model, seed=0)
    s.warmup(4000)
    ratio = np.exp(s._sm_blocks["T"].log_mass) / np.diag(precision)
    assert np.all((ratio > 0.5) & (ratio < 2.5)), \
        f"score mass ratio to diag(precision) {ratio} out of range"


def test_score_mass_mean_grad_vanishes_at_stationarity():
    """Gradient mean estimation: the score is mean-zero at stationarity (integration by
    parts), so the running ``mean_grad`` decays to ~0 and the centring becomes inert."""
    prob = correlated_gaussian(mean=[10.0, 10.0], cov=[[1.0, 0.0], [0.0, 1.0]])
    s = hmc(n_leapfrog=20, step_size=0.5, mass_adapt="score")(prob.model, seed=0)
    s.warmup(4000)
    mean_grad = s._sm_blocks["T"].mean_grad
    assert np.abs(mean_grad).max() < 0.15, mean_grad


def test_score_mass_centering_captures_the_transient():
    """Early on, a chain far from a distant mode has a systematic downhill score. Mean estimation
    (on by default) captures it in a running ``mean_grad``, so the mass fits the score *covariance*
    rather than its transient-inflated second moment. Here we check the transient is captured and
    the centred mass stays near the true unit precision (the mass matrix on cov = I).

    Over 8 seeds (medians): after 60 iterations each statistic is a single short chain's, and per
    seed the two hold on only ~2/3 of seeds (64 seeds: 64% float32 hardening, 70% before it, Mann-
    Whitney p >= 0.28 on every statistic), so one pinned seed flipped with the rounding."""
    prob = correlated_gaussian(mean=[10.0, 10.0], cov=[[1.0, 0.0], [0.0, 1.0]])
    grads, masses = [], []
    for seed in range(8):
        on = hmc(n_leapfrog=20, step_size=0.5, mass_adapt="score")(prob.model, seed=seed)
        on.warmup(60)
        blk = on._sm_blocks["T"]
        grads.append(np.abs(blk.mean_grad).max())
        masses.append(np.abs(np.exp(blk.log_mass) - 1.0).max())
    off = hmc(n_leapfrog=20, step_size=0.5, mass_adapt="score",
              score_mass_center_grad=False)(prob.model, seed=0)
    off.warmup(60)

    assert np.median(grads) > 0.1, grads                # centring captures the transient offset
    assert np.all(off._sm_blocks["T"].mean_grad == 0.0)  # toggled off -> never updated
    assert np.median(masses) < 0.5, masses              # centred mass ~ true unit precision


def test_score_mass_samples_gaussian(artifacts_dir):
    """HMC with the score-covariance mass adaptation samples a Gaussian correctly, and the
    harness records & plots the clip-threshold trajectory (``_sm_log_clip``)."""
    import os
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])
    out_dir = str(artifacts_dir / "score_mass_gaussian")
    report = evaluate(
        prob, {"score_mass": hmc(n_leapfrog=20, step_size=0.5, mass_adapt="score")},
        n_warmup=3000, n_samples=8000, seed=0, out_dir=out_dir)
    print("\n" + report.summary())
    report.assert_correct()
    log_clip = report.outputs["score_mass"].warmup_log_clip
    assert log_clip is not None and log_clip.shape == (3000,)
    assert os.path.exists(os.path.join(out_dir, "clip_threshold_score_mass.png"))


def test_score_mass_clip_threshold_recorded():
    """The clip threshold is recorded once per warmup step (``warmup_log_clip()`` reports the
    cross-coordinate median of each iteration's per-coordinate thresholds; its update uses the
    plain gain ``eta_n``). A diagonal block's threshold is now PER COORDINATE, initialised at
    ``log 1 = 0`` (each coordinate's own gradient is a single scalar, so its clip "dimension" is
    1 -- see ``mimcs/adaptation/score_mass.py``), not the old whole-block ``log d``."""
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])
    s = hmc(n_leapfrog=20, step_size=0.5, mass_adapt="score")(prob.model, seed=0)
    s.warmup(500)
    traj = s.warmup_log_clip()
    assert traj.shape == (500,)
    assert abs(traj[0]) < 0.3                                # threshold initialised at log 1 = 0
    s.sample(200)
    assert s.warmup_log_clip().shape == (500,)              # sampling does not extend it


def test_the_clip_trajectory_keeps_median_min_and_max_and_the_full_history_is_opt_in():
    """Per update a block keeps three floats --- the median, minimum and maximum of its
    per-coordinate thresholds --- instead of the whole ``(d,)`` vector, which on the bci LGCP's
    5000-d field was 200 MB over warmup for a reading nobody took. The vector history is
    ``score_mass_keep_clip_history=True``; both views must agree with each other."""
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])
    s = hmc(n_leapfrog=20, step_size=0.5, mass_adapt="score")(prob.model, seed=0)
    s.warmup(300)
    (blk,) = s._sm_blocks.values()
    assert blk.log_clip_history is None                       # off by default
    med, lo, hi = (s.warmup_log_clip(stat=k) for k in ("median", "min", "max"))
    assert med.shape == lo.shape == hi.shape == (300,)
    assert np.all(lo <= med) and np.all(med <= hi) and np.any(lo < hi)
    assert np.array_equal(s.warmup_log_clip(), med)           # median is the default
    with pytest.raises(ValueError, match="stat"):
        s.warmup_log_clip(stat="mean")

    kept = hmc(n_leapfrog=20, step_size=0.5, mass_adapt="score",
               score_mass_keep_clip_history=True)(prob.model, seed=0)
    kept.warmup(300)
    (kb,) = kept._sm_blocks.values()
    full = np.asarray(kb.log_clip_history)
    assert full.shape == (300, 2)
    assert np.array_equal(np.median(full, axis=1), kept.warmup_log_clip())
    assert np.array_equal(full.max(axis=1), kept.warmup_log_clip(stat="max"))
    assert np.array_equal(kept.warmup_log_clip(), med), "keeping the history changed the chain"

    dense = hmc(n_leapfrog=20, step_size=0.5, metric="dense", mass_adapt="score")(prob.model,
                                                                                   seed=0)
    dense.warmup(50)
    d_med, d_lo, d_hi = (dense.warmup_log_clip(stat=k) for k in ("median", "min", "max"))
    assert np.array_equal(d_med, d_lo) and np.array_equal(d_med, d_hi)   # one threshold


def test_dense_score_mass_recovers_score_covariance():
    """Dense score-covariance mass: the mass ``M`` fits ``Cov(score) = precision`` (on a
    Gaussian), so the stored Cholesky ``L`` of ``M^{-1}`` gives ``L L^T -> cov`` (loose bounds:
    the KL-SGD has the same mild upward bias on the mass as the diagonal version)."""
    cov = np.array([[2.0, 1.4], [1.4, 1.5]])
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=cov)
    s = hmc(n_leapfrog=20, step_size=0.5, metric="dense", mass_adapt="score")(prob.model, seed=0)
    s.warmup(4000)
    L = np.asarray(s.state.ham_params["T"])         # lower Cholesky of M^{-1}
    assert L.shape == (2, 2) and np.allclose(np.triu(L, 1), 0.0)    # lower-triangular
    assert np.abs(L @ L.T - cov).max() < 0.6, f"L L^T {L @ L.T} not near cov {cov}"


def test_inverse_factor_needs_no_positive_definite_inverse():
    """``chol(M^{-1})`` from ``K = chol(M)`` by a QR of ``K^{-1}``: lower-triangular with a positive
    diagonal and equal to ``chol(inv(K K^T))`` where that route works, and still exact
    (``K^T L`` orthogonal, i.e. ``L L^T = M^{-1}``) at ``cond(K) = 1e8``, where that route raises."""
    from mimcs.adaptation.score_mass import _inverse_factor, _lower_factor
    d = 40
    U, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((d, d)))
    for c in (10.0, 1e8):
        K = _lower_factor(U * np.geomspace(1 / c, 1, d))      # cond(K) = c
        L = _inverse_factor(K)
        assert np.allclose(np.triu(L, 1), 0.0) and np.all(np.diag(L) > 0)
        Q = K.T @ L
        assert np.abs(Q @ Q.T - np.eye(d)).max() < 1e-12 * c
        if c < 1e3:
            assert np.allclose(L, np.linalg.cholesky(np.linalg.inv(K @ K.T)), rtol=1e-9, atol=0)
        else:
            with pytest.raises(np.linalg.LinAlgError):           # the control: the old route
                np.linalg.cholesky(np.linalg.inv(K @ K.T))


def test_dense_clip_threshold_starts_at_log_one():
    from mimcs.adaptation.score_mass import _ScoreBlock
    assert _ScoreBlock("dense", 50, 5.0, 0.75, 0.1, True, False).log_clip == 0.0


def test_a_large_dense_block_stays_conditioned_on_isotropic_scores():
    """A dense block at d = 100 fed iid N(0, I) scores --- the easiest stream there is, whose
    target is K = I. With the clip started at ``log d`` the first gradient (norm ~d / sqrt 2)
    passed unclipped, a unit-triangular K with O(0.3) off-diagonals came out exponentially
    ill-conditioned (cond 1e17+ within ~10 steps; forming chol(M^{-1}) as chol(inv(K K^T)), as it
    then was, raised LinAlgError on 8/8 seeds, 1-6/8 already at d = 50). The control reproduces
    that with the old start."""
    import math
    from mimcs.adaptation.score_mass import _ScoreBlock
    d = 100
    scores = np.random.default_rng(0).standard_normal((300, d))

    old = _ScoreBlock("dense", d, 5.0, 0.75, 0.1, True, False)
    old.log_clip = math.log(d)
    old_peak = 1.0
    with np.errstate(all="ignore"):
        for t, s in enumerate(scores[:30]):
            old.update(s, t)
            old_peak = max(old_peak, np.linalg.cond(old.K))
    assert old_peak > 1e12, f"control: the log d start only reached cond {old_peak:.2e}"

    new = _ScoreBlock("dense", d, 5.0, 0.75, 0.1, True, False)
    peak = 1.0
    for t, s in enumerate(scores):
        new.update(s, t)
        peak = max(peak, np.linalg.cond(new.K))
    assert peak < 1e3, f"K reached cond {peak:.2e} on an isotropic stream"


def test_dense_score_mass_samples_gaussian(artifacts_dir):
    """NUTS with the dense score-covariance mass adaptation samples a Gaussian correctly.
    (NUTS, not fixed-length HMC: a well-whitened dense mass makes the target near-isotropic,
    where fixed-trajectory HMC is resonance-prone -- see test_randomized_hmc.)"""
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])
    report = evaluate(
        prob, {"dense_score": nuts(metric="dense", mass_adapt="score")},
        n_warmup=3000, n_samples=8000, seed=0, out_dir=str(artifacts_dir / "dense_score_mass"))
    print("\n" + report.summary())
    report.assert_correct()


def test_mass_ema_defaults_off_and_toggleable():
    """Mass smoothing (the EMA) is off by default -- not needed for our targets and it slows the
    mass's learning -- but is available via mass_ema for both mass schemes."""
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])
    assert hmc(mass_adapt="score")(prob.model, 0)._sm_ema is False                # default off
    assert hmc(mass_adapt="score", mass_ema=True)(prob.model, 0)._sm_ema is True
    assert hmc(mass_adapt="covariance")(prob.model, 0)._mm_ema is False           # default off
    assert hmc(mass_adapt="covariance", mass_ema=True)(prob.model, 0)._mm_ema is True


def test_mass_ema_is_frozen_in_only_at_sampling():
    """During warmup the state holds the raw SGD iterate (so warmup dynamics are unperturbed);
    the EMA is frozen in only when sampling begins."""
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])
    s = nuts(metric="dense", mass_adapt="score", mass_ema=True)(prob.model, seed=0)
    s.warmup(2000)
    raw = np.asarray(s.state.ham_params["T"]).copy()   # raw iterate during warmup
    s.sample(1)                                         # _finalize_hooks freezes the average
    avg = np.asarray(s.state.ham_params["T"]).copy()
    assert np.abs(raw - avg).max() > 1e-3              # the frozen mass is the (different) average


def test_mass_ema_stabilises_the_frozen_mass_estimate():
    """The EMA's payoff: the mass frozen for sampling barely moves under
    further warmup, where the raw SGD iterate keeps jittering. Shown on the dense score mass
    (noisiest case); sampling finalises the average (or, off, the raw iterate)."""
    prob = correlated_gaussian(mean=[1.0, -2.0], cov=[[2.0, 1.4], [1.4, 1.5]])

    def drift(ema):
        s = nuts(metric="dense", mass_adapt="score", mass_ema=ema)(prob.model, seed=0)
        s.warmup(2000); s.sample(1)
        L1 = np.asarray(s.state.ham_params["T"]).copy()
        s.warmup(400); s.sample(1)                     # 400 more warmup steps, re-finalise
        L2 = np.asarray(s.state.ham_params["T"]).copy()
        return np.abs(L2 - L1).max()

    on, off = drift(True), drift(False)
    assert on < 0.8 * off, f"EMA drift {on:.4f} not < raw-iterate drift {off:.4f}"
