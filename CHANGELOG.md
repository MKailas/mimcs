# Changelog

## Unreleased

- **Adapter protocol** (`mimcs.samplers.adapters`; GPU warmup plan, Stage 2 point 2). A mixin can
  now adapt through an `Adapter` (`init` / `step` / `finalize`, pure JAX over a state pytree kept
  beside the sampler state, declared with `@adapter_mixin`). One with no legacy postprocess hook
  below it runs inside one compiled program with the kernel; any other runs in-chain at its own
  place, so the order of work against legacy hooks is unchanged. Per-iteration records go to
  `adaptation_records()`. No in-tree mixin is ported yet: every chain is bit-identical (loop
  golden); on CPU, fused and in-chain runs agree bitwise, as does the kernel inside the program.
- **Warmup boundaries.** A mixin overriding `should_stop()` declares where its answer can change
  (`_next_boundary`; termination: its checks), and `warmup()` raises on a flip anywhere else.
- **Step size, score mass, learned metric and discrete adaptations ported to Adapters** (GPU warmup
  plan, Stage 2 point 3). Their adaptation now runs in JAX, fused into the kernel's compiled
  program whenever no legacy hook sits below them: the factory default and a bci-r2-shaped sampler
  (learned metric + score mass + line-search step size) fuse all of theirs. Under float32 the
  adaptation now runs in float32 (it was float64 NumPy). Replayed open loop against the frozen
  legacy mixins: x64 agreement 1e-16..1e-14 per iteration on every option, float32 within 1.3e-6 of
  the float64 reference on benign targets. Chains move by those ulps: goldens regenerated; two
  seeds re-pinned; the PT learned-metric funnel test restated on its divergence contrast with a
  frozen-step health check, and the Anderson-vs-Picard test on 8 seeds (each measured over 8-24
  seeds in both arms). Kesten acceleration now works with a per-rung step size.
  `fuse_adapters=False` runs every adapter in-chain.
- **Low-rank mass, shaped metric and unit-vector centering ported to Adapters** (second round).
  The low-rank trackers (held basis, Sanger) are pure JAX (`_subspace.JaxTracker`); the shaped
  metric reuses the learned metric's update and the score mass's dense step; the unit-vector chart
  fit relabels and reseeds in-graph. Replayed against the frozen legacy mixins: x64 1e-15..3e-13
  per iteration on every option, PT hosts included. Goldens regenerated.
- **The remaining adaptations ported to Adapters** (third round): the covariance mass, the
  relativistic mass, the Hessian softness (block spectrum in-graph), mean/sd and median/MAD
  centering (recharting and reseeding in-graph), and the random-walk proposal covariance. Every
  adaptation in `mimcs.adaptation` is now an adapter, so a sampler with centering, a riemannian
  block or adaptive RWMH fuses its whole adaptation. Replayed against the frozen legacy mixins: x64
  1e-16..1e-14 per iteration, PT hosts included; float32 within 1.6e-6 of the float64 reference
  (centering's coordinate within 9e-6 sd, the f32 cancellation of `z - mu`). A PT sampler now
  forwards `_warmup_end_hooks` to its rung hosts, whose end-of-warmup warnings were dropped. The
  relativistic kinetic's initial mass is strongly typed (the first adapted write recompiled the
  kernel). Golden `pt_blocks` regenerated.
- **Parallel tempering adapts in one compiled program** (GPU warmup plan, point 4). The K rung
  hosts' adapters now run under one `jax.vmap` over the rungs (`PerTemperatureAdaptation`, an
  adapter), and the ladder's update and potential reseed are a global adapter; with the step size
  above them, a PT warmup iteration is one program. The vmap is bitwise equal to running the rungs
  one at a time (x64 and float32); replayed against the frozen K-host loop and host-side ladder:
  x64 <= 6.3e-16 on 11 configurations (labels, swaps with a lag window, low rank, softness,
  joint selection, per-rung step size). The hosts remain as read-only views; a per-temperature
  mixin with a legacy hook gets the old loop (`PerTemperatureHostLoop`). The ladder's in-graph
  gain differs from the host's by an ulp, so PT chains move: goldens `pt_blocks`, `pt_geo_labels`
  regenerated.
- **Fused warmup reads the host in one wait.** With the adapters fused, termination and the
  per-iteration record read the *adapted* state, but `postprocess` prefetched the raw one: three
  device->host waits an iteration instead of Stage 1's one. It now prefetches the adapted state's
  reads, step size and adapter records together. Values unchanged.
- **Windows** (GPU warmup plan, Stage 3). `warmup()` and `sample()` run `window_size` iterations
  per compiled call (default 100; `window_size=` on the constructor, `spec.build` and
  `make_sampler`, like `buffer_size`; 1 is the per-iteration loop): a `lax.while_loop` over the
  fused program with a traced trip count (one executable for every window length and both
  phases), the records committed and termination's observation and check run at window ends.
  Windows never cross an RNG refill or a termination boundary, so draws, stopping iteration and
  stores are the per-iteration loop's (bitwise on CPU on every golden configuration). GPU (GH200,
  x64, 8-16 seeds; warmup / sampling time against `window_size=1`): small models 0.15-0.54x,
  bci 0.87 / 0.85 (round 1) and 0.93 / 0.93 (round 2), PT bci 0.91 / 0.89 (round 1) and
  0.95 / 0.89 wall (round 2); the per-gradient cost unchanged, the 2-5 ms/iteration of host work
  removed, sampling statistics indistinguishable from a rounding control. A first form, a
  `lax.scan` with each slot masked by `lax.cond`, cost parallel tempering 24% per gradient (state
  copies inside the trajectory loops) and is replaced. A legacy hook, an in-chain adapter or a
  patched loop keeps the per-iteration loop. Termination gained a window
  form (`_window_rows`, `_window_hooks`).
- **Float32 adaptation hardened** (`mimcs/_numerics.py`; doc 02, "Float32 numerics"). Adapting in
  float32 since the port, a whitened score of 1e10 stalled every dense, low-rank, learned and
  relativistic step (an overflowing clip norm zeroed it, or the non-finite guard skipped it), and
  1e20 made the diagonal and dense steps `nan` (33 of 35 stress cases, `test_f32_hardening.py`).
  Scores now enter squared only whitened in log space, saturated at `finfo.max^(1/4) / 2`, with
  scaled clip norms; score-driven log masses are clamped at `log(finfo.max) - 8` (80.7 nats in
  float32) and covariance masses floored at its negative, each bind counted and warned at warmup
  end; a runaway ladder or centering scale is reported, not clamped. The dense multiplicative step
  works from `chol(M)` (triangular solves); the softness quantile ignores eigenvalues below the
  eigensolver's resolution; the unit-vector geodesic uses `atan2`. Exact up to rounding in float64
  (the x64 port oracles hold, one shaped case at its own measured conditioning); the loop goldens
  are regenerated.

## v0.1.24

- **One host snapshot per iteration** (`mimcs/_host.py`). The loop and its hooks read the kernel's
  output on the host one blocking transfer at a time. `postprocess` now prefetches what they will
  read (a cooperative `_host_prefetch`; one wait for all copies) and readers go through
  `host_array`, memoized by array identity. Bit-identical (new `tests/test_loop_golden.py`).
- **Pipelined sampling store.** Inside `sample()` a transition's record is committed after the
  next kernel has been dispatched, so its host copies overlap the kernel where dispatch is
  asynchronous (CPU: sampling 2.32 -> 1.96 ms/iter; not a GPU kernel whose loops the host drives).
  The store is complete before anything reads it, even after an error. Bit-identical.
- **`sampler.compile()`** compiles the kernel before warmup (it runs it once and discards the
  result: nothing moves, no RNG is consumed), so a large model's compile no longer lands in the
  first warmup iteration and reads as per-iteration cost.
- **Termination keeps its feature history in a preallocated, doubling buffer**, which a check
  reads as a view; it used to restack a list of rows at every check (~400 MB per check on the bci
  LGCP). Bit-identical.
- **PT rung hosts: inputs split and outputs stacked in one jitted call each**, instead of ~`6 + L
  + 2P` eager slices per rung and `K + 1` dispatches per stacked leaf. Bit-identical;
  `tests/test_pt.py` runs 240 -> 174 s on CPU.
- **Score mass keeps the clip threshold's median, min and max per iteration**
  (`warmup_log_clip(stat=)`, median by default; was the mean) instead of a diagonal block's whole
  `(d,)` threshold vector (200 MB over a 5000-iteration warmup at d = 5000); the full history is
  `score_mass_keep_clip_history=True`. The chain is unchanged.
- **Binary labels learn no marginal.** At two values the proposal is the flip whatever the table,
  but a learned table's Hastings term `g(cur) - g(prop)` came out ulp-sized instead of zero (up to
  ~1e-5 in float32) and could flip a rare acceptance. `DiscreteMarginalAdaptation` no longer owns
  two-valued parameters, and the factory gives them `proposal=None`. Not bit-identical for binary
  labels (rare acceptances); the target is unchanged.
- **Dense score mass: `chol(M⁻¹)` by a QR of `K⁻¹`** (one triangular solve) instead of
  `chol(inv(K Kᵀ))`, which squares the condition number and is not numerically PD from
  `cond(K) ~ 1e5`, reached in a dense block's early transient under PT. On a 48-d Gaussian
  (`pt_nuts`, 16 runs) crashes `LinAlgError` 10 → 0, healthy runs 5 → 10; the other 6 diverge, the
  hottest rung's mass left mis-adapted (open, `TODO.md`). Bit-identical in float32 on the goldens.
- **A Gibbs sweep keeps the state's signature.** The sweep's per-lane `log_prob`, `(1,)`, was
  stored over the base's scalar, so the kernel compiled twice under `StaticContinuous` and three
  times under `RandomWalkMH`, whose diagnostics went ragged (`diagnostics()` raised). It is now
  stored in the state's shape; bit-identical.

## v0.1.23

- **DADVI is the factory's default position initializer** (`spec.position_init = "dadvi"`, was
  `"uniform"`; a model with only discrete parameters keeps `"uniform"`, which draws its labels).
  From the initializer cluster study (17 targets, 8 seeds, x64 and float32): in float32 the
  uniform start left frozen chains on bci_small (5/8), kilpisjarvi (4/8), bci (4/8 per species),
  reg_horseshoe (3/8) and bci under PT, where DADVI left none, at parity elsewhere. Caveats: a
  multimodal target can inherit a local optimum (hmm_gaussian 3-6/8; `restarts` helps), and above
  `lr_max_gb` the `"lr_lbfgs"` read-out's starts are too central (`lr_solver="auto"` fixes that at
  extra cost). The Krylov read-out and the L-BFGS optimizer stay options.
- **DADVI: the exact LR read-out in bounded memory (`lr_solver`).** Above `lr_max_gb` the
  `"lr"` read-out fell back to the secant `"lr_lbfgs"`, whose draws on bci and cscm_imputed all
  sit above the posterior's 95% log-density quantile. `lr_solver="krylov"` (or `"auto"`, above the
  budget only; default `"dense"`, unchanged) draws `"lr"` exactly without forming the Hessian:
  `J^T H^-1/2 eps` by two-pass CG/Lanczos on the fit's diagonally scaled Hessian (read-out
  `"lr_krylov"`, `krylov_draws` 8, no `log_q`). On bci 10 m (n = 5019): 126-260 CG iterations per
  draw, 8 draws in 36-78 s against a 130-225 s fit, about 1-1.75 GB in all against 4-6 GB more for
  the dense Hessian; variances along random directions 0.85-1.29 of exact; the draws sit at or
  below the posterior median.
- **DADVI: 1000 trust-region iterations; restarts; initializers can fit some components.**
  `max_iters` defaults to `None`: 1000 under trust_ncg, 5000 under L-BFGS. No x64 trust-region fit
  in the cluster study took more than 735 iterations except reg_horseshoe's, which ran to 5000 at
  0.54x a uniform start's warmup; at 1000 its cost falls 6-24x (F -548/-470 against -503/-347). A
  new `restarts` option (default 1) fits DADVI from several starts against the same fixed draws
  and reads out the best objective (`dadvi` takes `x0` of shape `(R, n)`). On hmm_gaussian (8
  seeds) 5 restarts left 0/8 chains in a local mode against 3/8, for 4.2x the init gradients; end
  to end, gradients per unit of min ESS fell from 5.0k to 0.3k (mean). A new `components` option
  for Pathfinder, ADVI and DADVI fits only the named log-density components (e.g. the prior), as
  parallel tempering's `tempered`; the start must still be finite under the full target.
- **DADVI trust-ncg: sounder stops.** The Newton-decrement stop could fire on a loose CG step
  along a stiff direction (reg_horseshoe stopped at F -538 to -721, |grad| 26); a candidate is now
  re-solved tightly and checked against the Cauchy point's gain. `rho` has a rounding guard
  (100 eps |F|), and CG solves on the normalised gradient (float32 overflow). Locally, 8 seeds:
  f32 "trust region" stops at the optimum 9 -> 0, f32 bci_small from the uniform start converges
  8/8 (was 6/8), reg_horseshoe reaches F -347 to -502; +4-90% Hessian-vector products.
- **DADVI: trust-region Newton-CG by default (`optimizer="trust_ncg"`).** SciPy's `trust-ncg`,
  the paper's optimizer, with SciPy's defaults, ported to JAX and checked iterate for iterate
  against SciPy. Steihaug's CG over Hessian-vector products (new `mimcs.optim.trust_ncg`, counted
  as `n_hvp`), so each step's model is the exact Hessian. On bci from the uniform start, L-BFGS's
  stale secant pairs turned the field's gradient into a length-scale step against that
  coordinate's own gradient, and the line search accepted it. Now 4/4 bci seeds converge (F
  -1816 to -1868, about 55 s), where L-BFGS failed 4/4. On cscm_observed, Pareto k is 0.4-0.5
  (L-BFGS 1.0-4.1). Departures: non-finite proposals are rejected; a scale-free Newton-decrement
  stop that is reachable in float32; optional `cg_max_iters`. `optimizer="lbfgs"` keeps the old
  fit. Above the memory cap, the `"lr_lbfgs"` read-out of a trust-region fit now uses 200 exact
  CG pairs at the optimum (`secant="cg"`, `cg_pairs`), because the trust region's few steps made a
  poor one. On bci the draws' ELBO improves from -1e6 or worse to -7k to -10k; the exact read-out
  gives -3.2k.

- **DADVI: the exact Hessian only for a converged fit, under a memory budget; 5000 iterations;
  Pathfinder's first step; a PSIS fix.** From the initializer cluster study (2026-11-24). In 125
  of the 132 unconverged large-target fits, the exact `"lr"` read-out formed its Hessian (1-5 min,
  3-6 GB) and then fell back. It is now formed only after a `rel_tol` stop (`lr_skipped`
  otherwise), and only within `lr_max_gb` (default 1 GiB, about n = 2364 in float64, estimated by
  `lr_memory_gb` at 6 dense `2n x 2n` matrices, as measured; `lr_capped` above it). `max_iters`
  goes from 1000 to 5000: at 1000 every cscm and reg_horseshoe L-BFGS fit hit the cap, and at 5000
  cscm_observed converges (now L-BFGS's only; the trust region's is 1000, above). A new
  `init_log_sd` sets DADVI's starting log scale (default 0). Pathfinder takes L-BFGS-B's
  unit-length step when it holds no curvature pair (a departure from Algorithm 7): every cscm path
  failed at iteration 0 (start gradient 2.9e20) and now runs. `psis` returns `k = inf` instead of
  dividing by zero when the weights span hundreds of nats.

- **ADVI learning-rate schedule and start scale.** Options for the cluster study's sweeps; the
  defaults are unchanged (bit-identical). `lr_schedule` (`"power"`: `(1 + t/lr_tau)^-lr_power`;
  `"cosine"` to `lr_final` over `max_iters`) and `init_log_sd`, the starting log scale (bci's
  unit-scale start has an ELBO of about -1e14).

- **Fixed-draw mean-field VI initializer (`position_init = "dadvi"`).** DADVI (Giordano, Ingram
  & Broderick 2024): the mean-field ELBO with its K = 5 reparameterisation draws fixed once,
  maximised by L-BFGS (Pathfinder's settings, stop at relative change 1e-9) from Pathfinder's
  start. The fixed-draw objective is bounded down a funnel's neck: the log-spread term cancels the
  scale normaliser. The default read-out `covariance="lr"` draws from the linear-response
  covariance of the fit's centroid, built from the exact Hessian of the objective (2n
  Hessian-vector products) and exact on Gaussian targets. `"lr_lbfgs"` (L-BFGS's estimate: free,
  but it underestimates the variances 3-7x, so starts sit at the mode in high d) and `"diag"` are
  options, and `standardize` centres the fixed draws. New `mimcs.vi.dadvi`, `DADVIInit`.
  Pathfinder's line search, history and Algorithm 3/4 steps are now shared helpers
  (bit-identical). Study (9 targets, 480 runs): cheaper than single-path Pathfinder on 6/9 targets
  (17x on eight schools; the exact Hessian adds up to 3x on irt/bci, still 1/3 of Pathfinder's
  there) and 7-100x cheaper than ADVI, with no neck start, healthy on kilpisjarvi (warmup
  divergences 2/16 vs ADVI 16/16) and bci (ls off 0/8 vs ADVI 4/8), and ESS per gradient at
  Pathfinder's level. (The trust region, the default read-out above the memory cap and the
  default-initializer switch came later in this release, above.)

- **Mean-field ADVI initializer (`position_init = "advi"`).** Plain variational inference, as an
  alternative and a control for Pathfinder: a diagonal normal over the free coordinates, fitted by
  Adam (standard constants, lr 1e-3) on a reparameterised 5-draw ELBO from Pathfinder's own start,
  stopped by patience on the `mean(log p - log q)` estimate (provisional: 2000 iterations, cap
  10000). Non-finite draws are dropped from the gradient, and an iteration with one has an ELBO
  estimate of `-inf`. New `mimcs.vi.advi`, `ADVIInit`; Pathfinder's free-coordinate target and
  start selection are now shared helpers, with no behaviour change. Study (9 targets, 488 runs):
  it costs 2–200x Pathfinder's init, more than the warmup on most small targets. It is still
  climbing at the cap on kilpisjarvi, diamonds and hmm, and never moves on bci (ls wrong on 4/8
  seeds vs uniform's 2/8). Not a default.

- **Pathfinder `patience` option** (default `None`: the paper's run, unchanged). It stops a path
  once that many iterations pass without an ELBO improvement; `position_init_params["patience"]`
  on the factory. Funnel paths run all 1000 iterations long after their pick, and patience 100
  cuts them 13x with the same pick. But slow climbs (hmm, diamonds) need 100–200 to lose under
  1 nat, so no default is set yet (ELBO traces, 9 targets x 16 paths).

- **Low-rank mass: the diagonal's clip threshold starts at log 1.** It used to start at the block
  size `n`, as the dense block's did before its own fix. One early score dominated by a single
  coordinate could then multiply that coordinate's mass by ~e^26 (n = 100). The log-mass SGD only
  lowers the mass at half the gain per step, so it stayed stiff through warmup. This affected the
  factory's default block for 50 < d ≤ 1000. On correlated Gaussians (8 seeds), min ESS per gradient
  rose from 0.80 to 22.6 (d = 100) and from 0.062 to 25.6 (d = 200, where every old run was
  unconverged, R-hat 1.77), with warmups 5–8× shorter. It also caused irt_2pl's 5× loss from a
  Pathfinder start: 0.44 → 1.10, with stiff runs 5/8 → 0/8.

- **Pathfinder initialization.** `spec.position_init = "pathfinder"` starts the chain at a draw
  from single-path Pathfinder's normal approximation (Zhang, Carpenter, Gelman & Vehtari 2022);
  `"multipath"` runs 20 paths and Pareto-smoothed-importance-resamples their draws. The defaults
  are the paper's. Pathfinder fits only the parameters `init=` left free, taking the conditional
  density given the fixed ones in sample space, and gives each tempering rung its own draw. It
  works on any flat log density too, as `mimcs.vi.single_path` / `multi_path`, with `mimcs.vi.psis`;
  PSIS matches `arviz_stats` to 1e-14. The covariance factors were checked against dense BFGS
  (1e-16) and `log q` against a dense normal density (1e-14) before the module was written. Two
  misprints in the paper (a reversed curvature filter, the Hessian's initial scale in place of the
  inverse's) are not copied, and convergence is tested as in its L-BFGS-B implementation. Not the
  default (the cluster study chose DADVI, above).

- **Configurable initialization, and partially supplied starts.** `initialize()` keeps whatever
  `build(init=...)` supplied (`sampler.init_fixed`) and initializes only the rest. A dict `init`
  may name only some parameters, including some of the discrete ones, and fixes those; an array
  fixes every continuous one. Fixed values are kept in sample space through `Model.pin_fixed`,
  which re-charts a fixed child under its drawn parent; a coordinate mask was 2.8 off there.
  Supplied values outside their support now raise at `build`. Two independent spec slots replace
  the always-on pair: `position_init` (`"uniform"` | `None`; the future Pathfinder's slot) and
  `step_size_init` (`"line_search"` | `None`), each with a validated `…_params` dict. The old
  `init_*` `algo_kwargs` keys raise in the factory. With evidence, `warm_start_init_rule` sets
  `position_init=None`, so `initialize()` keeps the warm start. A tempered build now takes a dict
  start and warm-starts the labels in every rung; before, a dict crashed and the labels were
  dropped. With nothing supplied and no evidence, `initialize()` is bit-identical to before
  (`tests/data/golden_init.npz`). Motivated by bci_lgcp_ss, where all 12 failing runs became
  healthy from a prior-centred start, which until now took a monkeypatched `UniformInit`. An
  older pickled `SamplerSpec` now unpickles with its newer fields at their defaults.

## v0.1.22

- **Learned-metric regression offers a shared floor.** Each floored candidate `f + Exp()` is also
  fitted as `f + Exp(shared_bias=(0,))`, a one-parameter floor, on every per-coordinate rung of the
  sharing ladder. A per-coordinate floor costs `block_dim` parameters, so AIC chose bare forms whose
  floored fit was as good: on `bci_lgcp_ss` under parallel tempering two such bare `f_tilde`
  metrics collapsed (every transition divergent), and the same round 2 with the floor added had
  0 / 8 divergences. The new rungs are warm-started but never seed the ladder, so existing
  candidates fit bit for bit as before. `INCLUDE_SHARED_FLOOR = False` restores the old pool.

- **The metric regression's parameter budget gains an additive constant, and `analyze` can set
  the candidate pool.** A candidate may now carry `PARAM_BUDGET_MULT * block_dim +
  PARAM_BUDGET_ADD` parameters, with `PARAM_BUDGET_ADD = 1`, so a form that spends the
  multiplicative budget exactly still gets its shared floor. On `bci_lgcp_ss`, `f_tilde`'s joint
  `Exp('beta', 'ls__sigma__beta_0')` has exactly 20 parameters per coordinate, and its floored
  forms were never fitted. `analyze` and `make_sampler` take `param_budget_mult`,
  `param_budget_add` and `include_bare` (offer bare forms, default `True`). The values set are
  recorded in the new `SamplerSpec.metric_regression`.

- **`poisson_log(alpha)`**: the Poisson parameterized by its log-rate, as in Stan, written as
  `k*alpha - exp(alpha) - lgamma(k+1)`. It is the log-link counterpart of `bernoulli_logit`. The
  older spelling `poisson(exp(alpha))` underflows once `alpha <~ -87` in float32, where it gives
  density `-inf` and gradient `NaN`. On `bci_lgcp_ss` at `beta_0 = -150` the old form's gradient
  is `NaN` and the new one's is finite; at random points the two agree to 1e-7. The reference
  manual's distribution tables now also list `bernoulli_logit` and `inv_gamma`, which were
  registered but undocumented, and drop the stale claim that no precision-parameterized
  distribution exists (`multi_normal_prec` does). A test keeps the tables and the registry in
  step.

- **`transformed parameters` are saved with the draws, and `generated quantities` is
  implemented.** Both blocks are evaluated once per retained draw in `postprocess`, never during
  warmup, and returned by `get_samples()` beside the parameters (`transformed=False` /
  `generated=False` drop them; `save_generated=False` skips them). `generated quantities` sees
  data, parameters and transformed parameters but no `model` block, unlike Stan, and may draw with
  `<name>_rng(...)` (every `jax.random` sampler, minus the key). Its randomness is one PRNG key per
  step appended to the draw components, which is stream-neutral: parameter draws are bit-identical
  with and without the block. Hand-written models use `Model(generated=GeneratedQuantities(...))`.

- **`summary(collapse=20)`**: a quantity with more than `collapse` coordinates renders as one line
  per table. In the posterior table its rows are omitted. In the diagnostics the line gives
  minimum ESS, maximum R-hat, maximum |z| and Stein-flag counts at 95/99/99.9%. Transformed
  parameters and generated quantities get posterior rows only, with no diagnostics.
  `collapse=None` restores one row per coordinate, and `Summary.render(collapse=)` re-renders.

- **Gaussian-process covariance functions in the model DSL**: Stan's six kernels, with Stan's
  names and overloads (`gp_exp_quad_cov`, `gp_exponential_cov`, `gp_matern32_cov`,
  `gp_matern52_cov`, `gp_periodic_cov`, `gp_dot_prod_cov`; one-input and cross-covariance forms,
  ARD length scales where Stan has them), plus `add_diag` for the jitter. JAX has no GP kernels, so
  these take Stan's names rather than JAX's (`mimcs/dsl/gp.py`). Distances are built from
  differences, so the one-input matrix is exactly symmetric with a diagonal of exactly `sigma^2`.
  Their square root is guarded at zero: an unguarded `sqrt` makes every kernel that reads the
  distance return a `NaN` gradient in `length_scale` on the diagonal. One departure from Stan:
  `gp_periodic_cov` refuses points of dimension `D > 1`, where Stan's formula is not positive
  definite (indefinite in 200/200 random draws); a product of 1-d periodic kernels is the valid form.

- **`multi_normal_cholesky` and `multi_normal_prec`**, Stan's Cholesky-factor and precision
  parametrisations of the multivariate normal. Neither forms the covariance or an inverse, and both
  batch over vectors and broadcast the mean. Also fixed: `multi_normal(0.0, K)` read a scalar mean
  as a batch of 1-d normals and returned a NaN-laden matrix; the mean is now broadcast to the value.

- **The jump operator balance check no longer refuses an exact map whose jump dwarfs the
  parameter it moves.** A round trip `x + d - d` loses about half an ulp of `d`, but the involution
  and cocycle errors were divided by the starting state alone. On a log-Gaussian Cox process with a
  spike-and-slab jump, a probe point moved the whitened field by 6e6 from a start of size ~7, and an
  exact shift was refused under float64 (5e-11 > 1e-11). The error is now scaled by the largest
  state the composition passes through (8e-17 there), and a 1e-9 relative defect is still caught.

## v0.1.21

- **Metric fits with many shared weights use L-BFGS on the shared block** (`mimcs.optim.lbfgs_newton`,
  routed above `regression.SHARED_SOLVER_MIN = 64` shared slots; `regression.SHARED_SOLVER = None`
  restores Newton). Newton's shared step costs one probe per shared slot and an `s × s` `eigh` per
  iteration. The new solver takes L-BFGS steps on the shared block, with a 300-pair memory and a
  diagonal start from the features' second moments, and a Newton step on the lanes per trial; a
  decrease below the summed objective's float32 resolution is measured from the gradients, so the
  plateau rule no longer stops it early. Over 16 paired seeds per problem `analyze` took 0.045× on
  reg_horseshoe (54,237 → 2,413 s), 0.75× on cscm imputed and 1.13× on irt_2pl (compile-bound),
  and no sampling column differed beyond the sampler's own run-to-run spread. Smaller fits stay on
  Newton, whose program compiles ~1.5× faster. `separable_newton` gains `min_iter` and an optional
  per-iteration `trace`.

- **Dense metric weights are fitted on the span of the evidence rows** (`regression.SPAN_REDUCE`,
  on by default). A dense atom reads a dependency only through `W · v_n`, so where the `N` pilot
  rows span less than the dependency's width the orthogonal part of `W` changes no row's metric
  and the ridge pins it at zero. Fitting `W = α Uᵀ` on a row-span basis `U` therefore reaches the
  same penalised optimum, with rank-many weights and without the ridge-only directions the
  float32 Newton could not resolve. Parameters, AIC counts and specs are unchanged. On
  reg_horseshoe (2000-d `lambda`, rank ~994 of 1000 rows) `analyze` takes 0.45× the time (8 paired
  seeds), with the selected spec identical on 8/8. cscm and irt_2pl never reduce, and their runs
  are bit-identical.

- **The metric regression has a kick guard, on by default** (`regression.KICK_GUARD = 2.0`;
  `None` turns it off). A learned block's kinetic energy pushes each coordinate its metric depends
  on with a zero-mean force of sd `sqrt(½ Σ_lanes (∂ log M)²)`. AIC, which scores only the fit to
  the block's scores, cannot see that cost. The guard ranks last any AIC leader whose force on a
  dependency coordinate exceeds 2× that coordinate's own score sd. A matched funnel metric kicks
  ~1 at any lane count. The harmful dependences seen (thousands of lanes on a few
  hyperparameters, single-country spikes) sat at 2.3–470. On cscm imputed the guard removes the
  `Y_extra` ← hyperparameter metric that `"stein"` standardisation chose on every seed. That takes
  stein from 0.55× raw's min ESS per gradient (8 paired seeds) to 1.08× (16). On 8 fresh seeds each it left raw's
  selection unchanged on cscm and irt_2pl and acted on reg_horseshoe 3/8. Raw coordinates stay the
  default standardisation; `"stein"` remains an option.

- **The metric regression's compiled-fit cache is bounded by the memory mappings it holds**
  (`regression.FIT_CACHE_MAP_FRACTION = 0.5` of `vm.max_map_count`, read from `/proc`; inert
  elsewhere), evicting the oldest programs after a fit that compiled. A compiled fit holds
  ~330--430 mappings and each program one compilation per shape, so a cscm `analyze` passed 49k in
  seven minutes at 2.5 GB resident: on a cluster node with Linux's default limit of 65530 every
  cscm run died in `analyze` with LLVM's "Cannot allocate memory", as did a whole-suite process.
  Evicted programs recompile to the same code, so no result changes.

- **The suite passes under JAX 0.11 / pytest 9.0, and runs on Slurm in chunks**
  (`tools/slurm/run_suite.sh`: an array job, ≤150 tests per task, each `test_pt*` file alone; one
  whole-suite process aborted inside an XLA compile on the cluster). The 18 failures there were
  version effects, not library bugs: a `conftest` override restores `caplog` on pytest < 9.1
  (`mimcs` does not propagate), `map_rows` is pinned to a few ulps of `vmap` (XLA:CPU 0.11 reorders
  large row sums), the golden NUTS draws are skipped off the JAX that made them, two float32
  tolerances moved to √eps, and four statistical tests that hung on one seed's margin now use
  several seeds or Monte Carlo standard errors.

- **Opt-in covariate standardisation for the metric regression** (`regression.STANDARDIZE`:
  `None` default, `"empirical"`, `"stein"`, or a callable). The fit runs on `(x − centre)/scale`
  and its parameters are mapped back to raw coordinates exactly, so only the ridge — otherwise a
  prior per *unit* of each covariate — and the optimiser's path change. `"stein"` reads the
  target's scale from the scores (the per-column regression `var x / −cov(g, x)` where its slope is
  resolved, else `max(sd x, 1/sd g)`), halving the empirical scale error and surviving coordinates
  frozen in the pilot. Off by default: on cscm imputed it speeds `analyze` 0.85× but samples worse
  (min ESS per gradient 0.63×, 0/8 seeds better), since the freed ridge lets AIC choose a
  `Y_extra` metric that depends on the hyperparameters.

- **Sigmoid gates enter the metric-regression pool only floored** (`regression.INCLUDE_BARE_GATES
  = False`). `Exp()*Sigmoid(d)`, its sparse and discrete forms, and a gate factor on the pass-2
  winner are offered as `… + Exp()` only; bare `Exp`/`SpExp` stay, for the pure funnel. A gate is
  bounded only above (`log σ` falls without limit), so bare it extrapolates like a bare `Exp`: on
  cscm the bare `Exp()*Sigmoid('z_country')` selected for `b` spread its log metric 1.8 nats over
  the target against 0.6 over the pilot, while every floored winner held to ~0.1 — and it is the
  form the cscm m0 study found causing divergences.

- **Adaptive damping of the Newton solver's lane blocks** (`separable_newton(lane_damping=1e-3,
  damping_factor=4)`), on the shared-parameter path only. Each lane block's floored eigenvalues
  gain `mu · max|lam|` (Levenberg–Marquardt), `mu` falling ×4 on a full step and rising ×4 on a
  cut one: nearly singular lanes amplified their response to the shared step and throttled the
  one global step length, and a fixed floor that cured that under-solved soft directions. Steps
  under escalated damping do not count towards `ftol`'s patience. On the cscm round-2 `analyze`:
  4591 → 2357 s (imputed), 514 → 278 s (covariates-only), same selected spec, no early stop.

- **A plateau stop for the Newton solver** (`separable_newton(ftol=, ftol_patience=)`), and its
  `max_iter` raised 100 → 200. A lane (with shared parameters, the whole solve) also stops after 30
  consecutive accepted steps that leave its objective unchanged at the dtype's resolution
  (`ftol = eps / 2`) — the float32 end state where the gradient stalls just above `gtol` and the
  fit used to run out the cap. One-step tests (realised decrease, full steps only, predicted
  decrease) all stopped slow shared-parameter fits early, which crawl at ~1 ulp per step for
  20–40 iterations before falling; patience is what makes it safe. On the cscm imputed round-2
  `analyze`: metric fits at the cap 52 → 1, 21 candidates up to 21 loss units better, no
  candidate stopped short, wall unchanged (4540 → 4591 s).

- **`cumsum` in the model DSL** (`jnp.cumsum`, Stan's `cumulative_sum`, with an optional positional
  axis). It is what brms's monotonic effect `mo(x)` needs: `D * cumsum(simo)` over a `simplex`
  gives the cumulative effect of each level of an ordinal predictor.

- **`dirichlet(alpha)` in the model DSL**, the natural prior for a `simplex`. It reads the last axis
  (an `array[n] simplex[d]` gives `n` densities; `jax.scipy.stats.dirichlet` puts `K` first), and
  a scalar `alpha` broadcasts to the symmetric Dirichlet, standing in for Stan's `rep_vector`.

- **`UniformInit` rejects a start with a non-finite gradient**, not only a non-finite density (as
  Stan does). A finite density does not imply a finite gradient --- `where` over a branch that is
  `NaN` where unselected, or a density that is merely enormous in float32 --- and HMC's first
  leapfrog reads it: on the cscm Gamma GLM such a start crashed the first warmup step.

- **Indexed assignment into a local copied from data works.** `Xf = X; Xf[rows, cols] = v;`
  failed with `AttributeError` because data constants stay numpy, which has no `.at` update; the
  assignment now goes through `jnp.asarray`. It is how a model fills missing data with parameters.

- **An empty discrete parameter array no longer crashes the sweep.** A missing-data model declares
  one parameter per missing value, so a dataset with none missing gives an `array[0] int`; every
  updater is traced, and indexing its size-0 axis failed at trace time. `build_discrete_updaters`
  now skips it, and the draws are bit-identical to those of the model without it.

## v0.1.20

- **A conditional geometric-mean mass target, `mass_adapt="geometric"` (opt-in).** It fits
  `M = S⁻¹ # F`, the geometric mean of the score covariance and the inverse spread of the kernel's
  own moves, `S = E[uuᵀ]/2 = Σ − Γ_k` with `u = x_t − x_{t−k}`: Seyboldt's Fisher-divergence target
  with the marginal covariance replaced by a conditional one, so modes far apart are left to
  parallel tempering (under PT each rung's move is read with the swaps undone). It covers diagonal,
  dense and `lowrank` blocks; dense blocks take a multiplicative step in the whitened frame
  (`score_mass_dense_step="multiplicative"` offers it to the score target), with a 1-nat trust
  region. `geometric_lag` (default 4) trades the `√(1−ρᵏ)` stiffening of slow coordinates against
  drift toward the marginal spread (`geometric_spread="marginal"`, nutpie's). Measured over 8–16
  seeds: kilpisjarvi 177 vs 0.24 ESS/kgrad and hmm_gaussian under PT 3.2×, both because the score
  loss never forgets a far-from-mode start; a bimodal regression under PT 3× the marginal spread;
  Gaussians level; funnel v ESS 0.55×. It stays opt-in because the factory's selection rules still
  read the score covariance, and a block chosen that way can fit this target badly (hmm_gaussian's
  stage-2 low-rank block: 0.35× ESS/kgrad).

- **The geometric target reaches learned and shaped metrics.** `MetricAdaptation` and
  `ShapedMetricAdaptation` read `mass_target`; the spread term is evaluated at the newest
  coordinate (`geometric_metric_point="split"`: half at each end of the window, the same expected
  loss on a reversible chain) with its own lag, `metric_geometric_lag` (default 1), since a longer
  window flattens the fitted dependence. A shaped metric's `A` is fitted on the `D`-whitened score
  and spread. The loss's exponents are bounded, so a huge warm-start metric no longer overflows and
  stalls. Over 16 seeds: irt_2pl stage 2 1.7× the score's min ESS/kgrad, the funnel under PT 14×,
  the funnel under NUTS level.

## v0.1.19

- **A Newton solver for implicit RMHMC blocks, `solver="newton"` (opt-in).** It runs Anderson down
  to a residual of 1e-2, then takes full Newton steps with a dense forward-mode Jacobian; `max_iter`
  counts `d` evaluations per Jacobian. Newton from the explicit guess was measured worse than
  Anderson, because the drift folds between the guess and the root; a line search was worse still.
  On centered eight schools it moved failed transitions only from 29.1% to 27.7% (8 seeds), at 1.3×
  the gradients. The rest are kicks with no solution, so Anderson stays the default.

- **Riemannian blocks work under parallel tempering, keeping independent selection.** Unlike a line
  search, an implicit block does not couple the lanes. Its vmapped fixed-point solves run to the
  slowest lane, but each lane's result is bitwise its own, so per-lane selection stays valid; a
  test perturbs one lane and checks the others are unchanged. Each rung's Hessian metric is the
  Hessian of its own tempered target, power posteriors included, and its softness adapts per rung.
  A given metric opts in by taking `fn(coords, beta)`. The counters report the batched work, plus
  `fp_lane_iters` for the load imbalance, measured at a median of 1.2×. On the 2-d funnel and
  centered eight schools (8 seeds) the blocks cost 4–60× in ESS/s under PT and add no accuracy.
  The swaps already cure the funnel's divergences, and on eight schools per-lane failures
  compound to about half of all transitions.

- **Implicit RMHMC is a factory block kind, `BlockSpec(kind="riemannian")`.** It was experimental:
  whole-space only, with a hand-written metric and a fixed number of solver iterations. The
  slice-aware `RiemannianKinetic` now puts a metric on a small fused block (e.g. hyperparameters)
  that may depend on every coordinate, next to any other kinetics. `params["metric"]` takes a
  callable `coords -> G`. Without one, the metric is the block Hessian with SoftAbs-clamped
  eigenvalues (softplus starved negative curvature: 47–69% failed steps on Rosenbrock), its
  softness adapted during warmup and its eigen-derivative a Daleckii–Krein `custom_jvp`. Solvers
  iterate to `sqrt(eps)`, and an unconverged step is a counted divergence (`fp_failures`).
  Symplectic to 6e-15 in x64. On centered eight schools (8 seeds) a `(μ, τ)` Hessian block removes
  the factory default's `log τ` bias (z 6.45 → −0.1), at ~10× less ESS/s than a learned `θ` metric.

## v0.1.18

- **The test suite runs in ~43 min, down from ~49, with no coverage dropped.** Parallel-tempering
  tests are held to the core-sampler budget (one pinned seed, 2000 + 8000 draws; 3 seeds where a
  claim needs several), and cost 320 s instead of 574 s. Two PT oracles stepped the eager kernel
  op by op and now use the jitted one (102 s → 2 s). Three `test_pt_independent` tests that ran the
  same chains as `test_pt.py` were removed after their draws were shown identical. Every reduced
  test was re-measured first, and its margin is recorded in its docstring. Two tests were
  measured and kept as they were: the six-seed centering mean (three seeds fail it) and the
  label-only metric rule (its cost is candidate compilation, not evidence size).

- **Dense score-mass blocks start their gradient clip at `log 1`, not `log d`.** The dimension-scaled
  start let the first steps through unclipped. From d ≈ 50, even on iid scores, the mass's Cholesky
  factor ran away within ~10 steps: a `LinAlgError` (8/8 synthetic seeds at d = 100), or a garbage
  mass that survived warmup. d = 50 is the factory's default dense bound. On `poissonrandom` (dense
  50-dim `eta`, x64, 8 seeds) the old start crashed 2/8 and left 5 more frozen (min ESS 3–5,
  R-hat up to 3.3). The new start is healthy on 8/8 (R-hat ≤ 1.002, posterior within 0.07 sd of
  the Laplace reference). A dense 30-dim Gaussian gains 5.7× min ESS per gradient (1 crash → 0);
  a 10-dim one is neutral.

- **Warmup termination no longer reads an overflowing feature as a mixed chain.** The classifier's
  feature history was stored as a hardcoded float32, so under x64 any `|x| > 1.8e19` gave an
  infinite `x^2` feature. The resulting NaN scores then reported held-out accuracy of exactly 0.5,
  which reads as chance. On `irt_2pl` seed 2 (x64), where a perfectly answered item lets `a[8]`
  wander to `e^100` early in warmup, this ended warmup at 700 of 2000 with the chain still out on
  that ridge: sampling was 91% divergent, max R-hat 1.74. The store now keeps the features' own
  dtype, and a check that cannot be scored counts as not mixed, with a WARNING. `accuracy`,
  `split_rhat` (whose constant-column guard mapped NaN to R-hat 1) and the classifier's
  standardization now return NaN instead of passing. Seed 2 now warms up fully and samples with 0
  divergences, R-hat 1.025. Runs whose features stay finite are unchanged: float32 bit for bit,
  and x64 too: the other 7 `irt_2pl` seeds reproduce their check history exactly.

## v0.1.17

- **NUTS checks the U-turn across every merge's boundary, as Stan has since 2019.** Merging subtrees
  `[a..m]` and `[m+1..b]` now also tests `[a..m+1]` and `[m..b]`, inside subtrees and at the top
  level, in `NUTS`, `SimpleNUTS` and both PT per-temperature builders. Without these checks, a
  U-turn that straddles two subtrees went unseen. On a near-isotropic target with a well-matched
  mass, trajectories then looped around the mode: a unit-mass Gaussian at d = 20 took 6.7–729
  gradients per draw across 8 seeds, and 6.3–6.8 with the checks. On `irt_2pl` stage 2 (8 seeds),
  trajectories halve (0.52×) and ESS per gradient rises 1.53× on the slowest feature and 1.64× on
  the median feature. `kilpisjarvi` and a 50-d Toeplitz Gaussian are neutral to mildly better. The
  RNG stream is unchanged, but seed-pinned chains move. `extra_uturn_checks=False` restores the
  original rule bit for bit.

## v0.1.16

- **Mass-mode and shape selection now counts a pilot's rows by their effective sample size,
  requires a minimum stiffness, and requires structure to replicate across the pilot's halves.**
  The Marchenko–Pastur test assumed independent rows: on isotropic scores at IACT 10 it chose a
  non-diagonal mode on 100% of seeds, and on `irt_2pl` it gave `theta` a spurious shape on 9 of 15
  seeds. `mode_select` now puts a pooled second-moment ESS in place of `n` (`MODE_SELECT_ESS`),
  keeps only directions whose de-biased stiffness reaches `MIN_STIFFNESS = 2`, and drops
  directions that do not replicate between the pilot's halves (`REPLICATE`); each is also a
  keyword of `select_mass_mode`. `irt_2pl` now gives `theta` no shape: on the 9 seeds that changed,
  stage 2 gains a median 1.42× ESS per gradient (range 0.40–1.92, no seed unhealthy), while a
  correlated horseshoe regression keeps its real `beta` structure (0.97–1.00× of before).
- **The low-rank mass and the low-rank shaped metric now track their rank-`J` part with a held
  basis, not Sanger's rule.** Sanger moves its subspace at an effective gain `lr·‖x‖² ≈ lr·d`, so
  on autocorrelated scores it reports `λ ≈ 1 + (d−1)ρ²` even on an isotropic target (γ = 31 at
  IACT 10, d = 100) — the spurious stiffening that closed `irt_2pl`'s collapse loop. The new
  default (`lowrank_tracker` / `shaped_tracker = "held_basis"`; `"sanger"` stays selectable) is
  streaming subspace iteration, which holds the basis fixed for 50 steps and reads its eigenvalues
  out of sample, at 1.3–2× lower cost per step at d = 1000–5000. With `theta` forced onto a
  low-rank shape, `irt_2pl` stage 2 collapses on 8/8 seeds under Sanger and 0/8 under the held
  basis; on a Gaussian with a planted stiff subspace, the low-rank mass goes from 0.09× (d = 200)
  and 0.005× (d = 2000) of the diagonal mass's ESS per gradient to 4.2× and 1.8×.

## v0.1.15

- **The learned metrics compute in log space.** A learned `D(x)` far below 1 made autodiff of
  `p²/D` (the metric-derivative kick) and `g²/M` (the metric SGD's loss) form `D⁻²`, which overflows
  float32 below ~5e-20. On PT over Neal's funnel a hot rung reached `D` = 2.2e-20 at `v` ≈ 25, the
  kick went infinite at any step size, and since PT-NUTS stops every lane when one diverges, the
  cold chain froze (2 distinct draws of 800). `MetricExpr.log_evaluate` now gives `log M` stably,
  and the energy, velocity, momentum refresh and loss use it through the whitened `p·exp(−log M/2)`
  and `g·exp(−log M/2)`; the shaped block's kinetic is whitened the same way, so `D` enters only as
  `exp(±log D/2)` and the dense or low-rank algebra runs on the shape `A` alone. The PT funnel test
  goes from a frozen seed to 6/6 healthy. The score, low-rank and relativistic masses already
  differentiate by hand in log space and are unchanged.
- **Every mass adaptation averages its estimate the same way, under the same two keys.** The score,
  covariance, low-rank, learned, shaped and relativistic masses used to average in four different
  ways under one `mass_polyak` key with two defaults. Now each reads `mass_ema` (keep an EMA with
  its own Robbins–Monro gain, in log / log-Cholesky / parameter space, and freeze it for sampling)
  and `mass_ema_warmup` (let it drive warmup too). Both are off by default except `mass_ema` for the
  learned and shaped metrics: sampling with their raw last iterate is measured unsafe (PT on Neal's
  funnel: 2 of 6 seeds diverge on every transition; none with the EMA). The old keys (`mass_polyak`,
  `score_mass_polyak_warmup`) are removed and raise if passed. With averaging off every mass is
  bit-identical to the old code. On 8 `irt_2pl` seeds the EMA default is neutral against the old
  uniform mean (stage-2 min ESS per gradient, median ratio 1.07), while the raw iterate varies
  0.28×–1.9× per seed.
- **A shaped learned metric's `D(x)` now runs `MetricAdaptation`'s exact step,** and
  `metric_center_grad` reaches it. The shaped adapter used to fit `D(x)` with one global clip, an
  undivided shared-leaf gradient and no non-finite guard; it now shares the per-coordinate /
  per-shared-leaf clip and the guard (plain learned metrics are bit-identical). This healed one of
  two `irt_2pl` stage-2 collapses. `metric_center_grad` had been read only by `MetricAdaptation`, so
  it was silently inert on shaped blocks; it now centres one score feeding both `D(x)` and the
  shape's whitening (still off by default: on 8 `irt_2pl` seeds it moves the collapse to another
  seed rather than removing it). Dense-shape recovery gets noisier (median max|A−R| 0.080 → 0.162),
  so its test tolerance goes 0.15 → 0.25.
- **The metric regression compiles once per candidate structure.** Each fit used to re-trace its
  Newton program, costing ~0.5 s and ~13 MB per candidate; on `irt_2pl`'s 306-candidate pool that
  OOM-killed a 6.4 GB box. Candidates are now canonicalised — dependencies renamed to slots, so
  `Exp('a') + Exp()` and `Exp('b') + Exp()` are one program — and fitted by a cached `jax.jit` that
  takes the evidence, init, anchor and ridge strength as arguments. `irt_2pl`'s pool becomes 128
  programs and `select_metric` takes 197–227 s with no cache clearing, where the old code could only
  finish by clearing JAX's caches every 25 fits, at 412–418 s; peak RSS ~1.8 GB. Winners are
  identical on 9/9 blocks over 3 seeds.

## v0.1.14

- **Unbounded and ordinal integer parameters, moved by an adaptive random walk.** An `int` no longer
  needs both bounds (`int<lower=0> n;`, `int k;`), and a new DSL modifier declares a bounded one
  ordered (`ordinal int<lower=1, upper=T> tau;`). Both get kind `"random_walk"`: a fair coin for the
  direction and a `Geometric(p)` step with mean `1 + e^ρ`, clamped at a bound, with each
  coordinate's `ρ` adapted during warmup toward 1/3 acceptance, after Vihola's RAM. Clamping makes
  the proposal asymmetric, and its closed-form Hastings term was checked on an enumerated kernel
  first (1.2e-14; detailed balance 7e-18, 2.4e-2 without it). The adaptation averages only
  *genuine* proposals: a step clamped onto the current value accepts with probability 1 and says
  nothing about the scale, and counting it runs the scale to its cap next to a bound holding the
  mass (exact-kernel IACT 3.2e5 against 3.40 on Poisson(0.1)). On binomial-`N` estimation the
  adapted `ρ` lands within 0.25 of the exact kernel's root on 8/8 seeds, at a median 11% over the
  best IACT — the price of 1/3 on a Gaussian-shaped posterior, where the optimum is ≈0.44; 1/3 is
  optimal for a Laplace one. On a change point over 200 positions with a posterior ~10 wide,
  declaring it `ordinal` gives a median **6.5×** tau ESS/second over the uniform proposal (8/8
  paired seeds; acceptance 2.7% → 34%) — but where the posterior spans half the support the uniform
  proposal wins (0.78×, 3/8), so `ordinal` is a statement about locality, not a free upgrade. The
  factory gives the walk to every open-sided parameter and every `ordinal` one with at least 3
  values (at 2 the ordering is vacuous and the flip is Peskun-optimal). A jump operator composes
  with it, and no RNG draw component was added, so every seeded stream is unchanged.
- **The random walk's starting scale from evidence.** Given labels in the evidence, the factory sets
  each random-walk coordinate's starting `ρ` so the proposal's width `2/p` equals the coordinate's
  interquartile range (`params["init_log_scale"]`, floored at the ±1 walk) — quantiles rather than
  moments, since a pilot need not have mixed. `discrete_rw_init_log_scale` now also takes a
  per-parameter dict. On exact kernels the rule lands a mean jump 4–6× short of the IACT optimum
  on Gaussian and Laplace targets — the right order of magnitude, which the warmup then adapts.
  End to end it is a head start, not a mixing gain: 2.4× ESS on an sd-3000 coordinate after a
  30-sweep warmup (8/8 paired seeds), neutral by 100 sweeps.
- **Random-scan Metropolis-within-Gibbs, and the scan class split.** **Breaking:**
  `DiscreteMetropolisWithinGibbs` is now the non-composable superclass of two sibling scans, and
  hand-built stacks compose `SystematicScanMetropolisWithinGibbs` (the old behaviour, bit-identical)
  or the new `RandomScanMetropolisWithinGibbs`, whose `discrete_jumps` jumps (default one per
  coordinate) each move a uniformly chosen coordinate with that parameter's existing update and
  adaptation. Every jump is reversible, so the kernel is, and it is the base for future blocked
  updates. Reachable via `spec.discrete_scan = "random"` and `parallel_tempering(discrete_scan=)`;
  no rule selects it, since at equal budget it gets 0.50× the label ESS on weakly coupled labels
  (8/8 paired seeds) — the `1 − e⁻¹` revisit rate. Updaters now receive their RNG row from the scan.
- **Jump operators may rewrite other `int` parameters, and a jump now recomputes only what it
  moves.** A discrete output adds no Jacobian; a returned label that is non-integral or out of support
  rejects the proposal, and the balance checks compare labels exactly. A jump's density difference
  now evaluates only the components reading a moved name plus the moved outputs' own chart Jacobian,
  which does not cancel for a jump (checked against full differences to 1.1e-13 before implementing).
  A model with nothing to skip keeps the full path bit-identically. In float32 this is a correctness
  fix as well as a speedup: with a large untouched component the full-path log-ratio lost the whole
  signal (N = 1e4), the restricted one errs ~1e-8; the sweep is 1.8–3.3× cheaper on eight independent
  jump groups. Also fixed: a jump model with a second `int` parameter crashed in that parameter's
  label update, which now reads the coordinate a jump may have moved.

## v0.1.13

- **Conditional values and control flow in the model DSL.** New builtins `where`, `norm`, `any`,
  `all`, the `logical_*` family, `clip`, `maximum` / `minimum`, `isfinite` / `isnan`, the literal
  `inf`, and `cond` from `jax.lax` as a third higher-order form beside `scan` and `fori_loop` —
  written for custom jump operators, where a spike-and-slab jump needs a conditional value and a
  projection needs a norm. Names and signatures follow JAX, so `norm(A, None, 1)` gives per-row
  norms through the `None` the language already has. The comparison operators turned out to be
  **already complete** — the docs understated them as "used in `if` conditions"; they are ordinary
  expressions, now tested as such. `cond` is not merely a more expressive `where`: `where` evaluates
  both branches, so `where(x > 0, sqrt(x), 0.0)` at `x = -1` returns the right value and a **NaN
  gradient**, and that survives batching, which matters because this library vmaps densities over
  draws and over discrete candidates. Two deviations from `lax.cond`, both toward an error over a
  wrong answer: a float predicate is refused (JAX branches on `pred != 0`, making `cond(x, ...)` a
  silent slip for `cond(x > 0, ...)`), and its three relevant complaints are translated. **An `if`
  on a parameter is now a compile-time error** — it silently branched eagerly and under `grad`,
  failing only under `jit`. Also fixed: `max(x, 0)` silently returned the array maximum rather than
  clamping (`max` is a reduction whose second argument is an axis — use `maximum`), and a comparison
  in a parameter's array size raised a bare `KeyError` where the same expression in a local size
  worked.

- **Custom jump operators: a discrete move can now carry continuous parameters with it.** A new DSL
  `proposal` block declares, per integer parameter, a deterministic map on named continuous
  parameters — `gamma at j to g -> (eta) { ... }`, with `j` the (shaped, 1-based) coordinate index
  and `g` the proposed value. The operator lives on the `Model`, so the factory is untouched but for
  one cost guard. It is a *modifier* rather than a new kind: both Metropolis and exact Gibbs accept
  one. On a spike-and-slab GP regression the bare sweep accepts a label flip 1% of the time and the
  compensated jump 8.7%, taking the label move rate from 0.062 to 0.520 per sweep — a median 8.07×
  on 8 of 8 paired seeds, for 12% more wall clock. Two balance conditions are checked numerically at
  construction and raise: the involution (Metropolis) and the strictly stronger cocycle (exact Gibbs
  over the orbit, Liu–Sabatti). The gap between them is real — a map negating a coordinate on a
  label change satisfies the first and not the second, and measures correct under Metropolis and
  wrong under exact Gibbs — so the cocycle is demanded only where it is needed. A declared volume
  preservation is verified too; getting it wrong biased the label marginal by ~5 standard errors
  over 6 seeds with every diagnostic looking ordinary. Jump outputs are restricted to `real` and
  bounded parameters, because a projecting chart would pull an off-manifold proposal back and break
  detailed balance silently. A model with no operator is bit-for-bit unchanged.

- **Each discrete parameter is updated by its own method, and exact conditional Gibbs is the second
  one.** The sweep applied a single rule to every integer parameter; each now carries a
  `DiscreteUpdate`, the discrete peer of `BaseHMC.kinetics`, and `spec.discrete` carries one
  `DiscreteSpec` per parameter exactly as `spec.blocks` carries one per coordinate block. An object
  rather than a string dispatch because the next method — a custom jump operator — moves continuous
  parameters alongside the label and carries `|det dT/dx|` in the ratio, which a string cannot hold.
  `ExactGibbsUpdate` draws from the exact conditional over all `n_i` values, built entirely out of
  differences against the current value: a softmax is shift-invariant, so the tempered path needs no
  new override and the component/scan restriction applies for free. The factory picks it per
  parameter, and the threshold measured out as a **floor rather than the cap it shipped as**: exact
  Gibbs *loses* below 4 values and wins by a margin that grows with the support — 0.91× label ESS at
  `k = 3`, then 1.30× / 1.98× / 2.91× at `k = 4 / 8 / 16` over 8 paired seeds, at equal wall clock
  when the likelihood is a `scan` component. The reason is that the Metropolis arm's learned table
  estimates a coordinate's *marginal* while the draw needs its *conditional*; they coincide when the
  support is narrow and drift apart as it widens. At 2 values the domination is provable rather than
  measured (the proposal is forced, so Metropolis moves with probability `min(1, π_b/π_a)` against
  Gibbs's `π_b` — asymptotic-variance ratios 5.0 at `π_a = 0.6`, unbounded at 0.5, at half the
  evaluations), which keeps spike-and-slab indicators on the better kernel. This also retires the
  widest-parameter-decides behaviour, which was a consequence of the marginal adaptation allocating
  every table in one pass rather than a judgement; it now owns only the parameters whose method
  reads a table. Two properties were checked rather than assumed: the candidate axis is vmapped, so
  compile size is flat (19 jaxpr equations at both `n_i = 3` and `n_i = 64`), and vmap leaves the
  unbatched current-value term unbatched, so a coordinate costs `n_i − 1` evaluations plus one
  rather than `2(n_i − 1)`. A Metropolis-only model is unchanged bit-for-bit, pinned against draws
  captured before the old path was deleted.

- **Fixed a latent indexing bug in the restricted discrete density.** `_discrete_delta`'s `index`
  is the coordinate's position within its own parameter's block, but every caller passed the
  model's flat index. The two coincide for the first discrete parameter, which is every model that
  had a restriction plan, so it never showed; a second parameter indexed past the end of its own
  array, where `.at[i].set` clamps rather than raising — the wrong element moved and nothing
  reported it. Exposed by exact Gibbs forcing multi-parameter models onto the delta path.

## v0.1.12

- **Two metric-regression defaults flipped, on measurement.** The sharing ladder now warm-starts
  each rung from its more-pooled parent (`WARM_START_LADDER`) — the blocker was the
  unidentified-direction drift and the ridge pins it (565 → 11.7), though end to end the win is
  *not* there (0.98×–1.04×, identical winners on 6/6 seeds), so it is on because it is free and no
  longer dangerous rather than because it helps. And `RIDGE_SIGMA` drops 5 → 1: over 6 paired seeds
  that makes `select_metric` **1.47× faster** on `reg_horseshoe`'s dim-2000 blocks and roughly
  halves the residual runaway coefficients, with the well-identified `beta` block's selection
  unchanged 6/6 and the fitted bias on known-answer targets still in the third decimal, well clear
  of the σ ≈ 0.2 damage threshold.

- **The metric regression is regularised toward its scale-aware init.** The fit is anchored at
  `expr.init_params(…, target=scale)` and penalised for leaving it,
  `mean_loss + Σ‖θ − θ_init‖²/(2σ²N)`, with `RIDGE_SIGMA = 5`; the anchor's zero weights make
  "weights toward 0" and "biases toward their own scale" one rule, and the `1/N` is what makes σ a
  prior standard deviation rather than a constant whose meaning shifts with the dataset size. This
  makes explicit the implicit regularisation that L-BFGS's under-convergence used to supply. It is
  deliberately weak — 0.02% of `reg_horseshoe`'s loss against 42.6% on an unidentified sigmoid
  gate — and does that one job: the warm-started flat-target fit that drifted to `max|θ| = 565`
  comes back at 11.7, and on the real problems fits that had reached **|θ| ~ 22,000**
  (`reg_horseshoe`) and ~26,000 (`irt_2pl`) are bounded to tens, while `beta`'s selection is
  untouched 6/6 and the funnel's `W` moves by 1e-5. AIC keeps ranking the **data** loss, since
  folding the penalty in would double-charge complexity, and the ridge is offline only:
  `MetricAdaptation` still descends the unpenalised loss through warmup, which is what removes the
  bias. Writeup: `tests/experiments/writeups/metric_ridge.md`.

- **Metric weights can be shared across a block's coordinates.** A weight of shape
  `(block_dim, feat)` has a broadcastable sibling of shape `(1, feat)` — one value serving every
  coordinate — declared as `Exp(d, shared_weights=(0,))` / `shared_bias=(0,)` and offered by the
  regression as a per-form ladder (everything pooled, weights only, nothing), cheapest first; a
  shared unit's gradient is divided by the coordinates it serves, which is a per-unit learning rate
  rather than a change of objective. It is the right model whenever the geometry has one cause: the
  regression recovers a funnel's `e^{-v}` with **2 parameters instead of 60**, and still prefers the
  unshared form where the per-coordinate slopes genuinely differ, so AIC is discriminating rather
  than merely cheap. Four things had to be fixed for it to be anything but a silent wrong answer,
  none of which raised — the learned block did not `broadcast_to` its mass (a fully-shared
  expression's `(1,)` gave a wrong log-determinant and, through `flow`, wrong *dynamics*),
  `MetricAdaptation` un-shared a leaf on the first warmup step, the scale-aware init un-shared a
  shared bias, and the constant baseline was left out of the ladder, so on the discrete control a
  candidate with a strictly *worse* loss won 2 parameters to 6 and cleared the adoption margin.
  Measured on the case it was built for the answer is **negative**: on a badly mixing
  `reg_horseshoe` pilot AIC declines to pool by a ~651,000 margin, 3/3 seeds, at ~25× the `analyze`
  cost — so sharing is not the fix for that problem's regression. `MAX_REGRESSIONS` now caps *forms*
  rather than fitted candidates, since counting rungs against it let the ladder starve the pool it
  accompanies. Writeup: `tests/experiments/writeups/metric_sharing.md`.

- **The metric regression fits each coordinate on its own, by Newton.** The block KL loss is a sum
  over the block's coordinates of *independent* per-coordinate losses of at most ~21 parameters
  each, so one L-BFGS over the whole `block_dim·p` vector forced independent problems to share a
  step length and a correction history and the fit ran at the pace of its worst coordinate — which
  is why a production fit so routinely reached `max_iter=1000` unconverged.
  `mimcs.optim.separable_newton` gives each coordinate its own modified-Newton step, Armijo step
  length and convergence test, and takes the per-coordinate Hessians out of the *unchanged*
  whole-array objective: an HVP with a probe that is 1 in one slot for every coordinate returns that
  column of every coordinate's Hessian, so `p` HVPs give them all, while a leaf whose lane axis has
  length 1 makes the reduced Hessian arrow-structured, solved by a Schur complement. It is the new
  default, with `regression.METRIC_OPTIMIZER` / `optimizer=` keeping L-BFGS as the control arm.
  The fit is strictly better or bit-for-bit identical, and the gain is confined to candidates with a
  term whose optimum is at infinity (`… + Exp()`): on a floored candidate whose truth has no floor
  L-BFGS finishes **3.15 AIC units worse** than converged Newton, more than the margin the
  bare-vs-floored choice turns on, so the *optimiser* had been biasing selection. Fits are 2.1×
  faster on `reg_horseshoe` and 1.21× on `irt_2pl`, and selection stabilises. **Downstream sampling
  is not uniformly better**: over 8 paired seeds `irt_2pl` improves (median ESS/gradient 0.275 vs
  0.144, divergences 150 vs 382) while `reg_horseshoe` regresses ~5×. Also here: `OptimizeResult`
  and the termination reporting move to a shared `optim/_common.py`, and `_chunked.sum_rows` accepts
  an array-valued per-row function. Writeup: `tests/experiments/writeups/metric_newton.md`.

## v0.1.11

- **Parallel tempering refuses a randomized integrator it cannot feed, instead of quietly
  delivering the deterministic one.** `MarkovianLineSearchIntegrator.integrate` falls back to
  all-ones coins when it has no per-step randomness, so under a fixed-trajectory base
  `parallel_tempering(base=HMC, integrator=product_line_search(markovian=True))` built, ran, and was
  silently WALNUTS-D — mean refinement exactly 0, no unforced refinement ever firing, and no
  indication to the user. The factory already refuses this on its own path but read
  `supplies_integrator_rng` off the *untempered* base class, which cannot see what the selection
  mixins did; `parallel_tempering` now asks the composed class, after composition, and
  `PerTemperatureNUTSMixin` sets the attribute `False` for the same reason. The combination that
  *does* work, `pt_nuts` + `markovian_line_search` under joint selection, was covered only up to
  construction and is now executed, with the randomized variant refining strictly deeper than the
  deterministic one (3.49 vs 2.78). No seed stream changes.

- **WALNUTS was not reversible, in two ways, and biased the posterior with no divergence to show
  for it.** Both faults trace to one thing: the energy-error criterion was measured relative to the
  macro step's *starting* energy, which is not direction-symmetric; it is now the **range**
  `max_k H(s_k) − min_k H(s_k)` over the closed segment, the same form the NUTS divergence test
  already uses, and no threshold recalibration was needed (measured `range / deviation` is 1.000 at
  the median). `LineSearchIntegrator` (WALNUTS-D) additionally *reconciled* a forward/backward
  refinement-level disagreement by integrating at `max(L_f, L_b)` instead of rejecting it, which on
  a 21-d Neal funnel left the `v` marginal at mean **+2.60** and sd 2.10 against the true 0 and 3,
  on 8/8 seeds; `step` now keeps the forward endpoint and invalidates, checking only the coarser
  levels. Invalidation does **not** go away under a symmetric measure — the tempting inference —
  because minimality is a claim about the *other* levels, whose backward arcs differ: the
  disagreement rate falls 13.5% → 11.0%, not to zero. `MarkovianLineSearchIntegrator` needed only
  the measure, which makes its no-invalidation argument exact; its end-to-end effect is ~10× smaller
  and only just visible (pooled `v` mean **−0.254 ± 0.076** before, **−0.063 ± 0.074** after).
  Writeup: `tests/experiments/writeups/walnuts_reversibility.md`.

## v0.1.10

- **Row-chunked evidence, metric-fit and summary passes.** A second-round `analyze` was the memory
  high-water mark of a session: on a 2000-predictor spike-and-slab with 6000 draws (x64) the
  pipeline peaked at **2858 MB** against 229.8 MB of actual draws, and the next sampler's
  `initialize()` --- itself 70 MB --- was where a 6 GB box ran out. Three passes each mapped a
  function over every row in one `jax.vmap`, so every row's intermediates existed at once; all three
  now work a chunk of rows at a time (`mimcs/_chunked.py`), sized by a byte budget rather than a row
  count so one constant suits a 2-dimensional model and a 2000-dimensional one. The **pipeline peak
  falls 2858 -> 2537 MB** and `analyze`'s own transient halves (+1119 -> +528 MB). The metric fit
  accumulates its loss over rematerialised chunks (`lax.scan` under `jax.checkpoint`) above
  `regression.CHUNK_LOSS_BYTES`: one candidate goes **924 -> 551 MB and 14.6 -> 2.7 s**, the
  speed-up free because memory traffic dominated the arithmetic. The evidence pass peaks
  1700 -> 1467 MB, and `Evidence.coordinates` stops being a zero-copy view pinning a JAX device
  buffer. `summarize` fuses the score and Stein passes and blocks `np.quantile` by column, but gains
  least (+1327 -> +1206 MB): `feats`, `stein` and `post` must exist whole for ESS and split-R-hat to
  be over the entire chain at all. Every reported number is **bit-identical** --- pinned with
  `np.array_equal` in `tests/test_chunked.py` across chunk sizes, widths and both precisions ---
  except the fitted metric loss above the gate, where reordered accumulation moves it by ~1e-13
  (parameters ~1e-16), far below the `1/N`-nats margin that decides a candidate. The gate sits 160x
  above the largest fit any test performs (measured: 0.4 MB), so the suite keeps the whole-array
  path.

- **Vector-aware log formatting, so a log call cannot fail a run.** `HMC.__init__` formatted the
  initial step size with `%.4g`, which parallel tempering makes one value *per rung*: `%` calls
  `float()` on a length-K array and raises inside the handler. The standard library swallows that,
  pytest's capture handler re-raises it, and four `test_factory.py` tests therefore failed at DEBUG
  while passing at the default level. `mimcs._logging.fmt` now formats a scalar or a vector under
  one spec without raising (`samplers/base.py`'s scalar-only `_fmt` is an alias for it), and
  `SafeFormatting` --- a *logger* filter, attached by `get_logger`, so it runs before any handler
  sees the record --- re-renders a record whose arguments do not fit its format string instead of
  letting it raise. Because that net would hide the next such defect, `MIMCS_STRICT_LOGGING=1`
  makes it re-raise, and `MIMCS_LOG_LEVEL=DEBUG MIMCS_STRICT_LOGGING=1 pytest tests/` is now the
  audit that walks every DEBUG line; it found no other site.

- **`mimcs.config`: the settings that depend on the machine, not the model.** `CHUNK_BYTES` was
  tuned on a 6.4 GB CPU-only box and had no way to be anything else. It now lives in a new public
  `mimcs.config` (`set_chunk_bytes("64MiB")`, `MIMCS_CHUNK_BYTES`), resolved at call time so an
  override cannot be silently inert, with `None` meaning **never chunk** --- the accelerator escape
  hatch, since `map_rows` copies each chunk back to the host and that is a device transfer on a GPU.
  x64 joins it (`mimcs.config.enable_x64()`, `MIMCS_ENABLE_X64`), verified to work after
  `import mimcs` because no module of this library captures a dtype at import. `CHUNK_LOSS_BYTES`
  and the RNG `buffer_size` are deliberately excluded: one is a correctness gate, the other is not
  stream-neutral. `docs/design/15_configuration.md` carries the first list of the library's
  environment variables.

- **A `ClassifierTermination` check costs 23% less memory and 20% less time.** Its feature history
  is float32, and was being promoted to float64, gathered in float64, standardized in float64 and
  then rounded straight back to float32 for the device --- two full-width copies (288 MB and 259 MB
  on a 6000-draw, 6000-feature history) that existed only to be discarded. `fit_logistic` now takes
  `standardize=(mu, sd)` and folds the standardization into the buffering pass, one block of rows at
  a time, keeping the float64 arithmetic and the **single** rounding. Bit-identical, pinned with a
  control that the obvious float32 implementation (which rounds twice) really does differ. Measured
  at 2000 draws x 6000 features: peak 344 -> 266 MB, one check 529 -> 422 ms, accuracy unchanged to
  the last digit. Two things were tried and **rejected on measurement**: chunking the loss (it is a
  single GEMV, so the gradient's working set is 0.03 MB against a 250 MB design matrix, and
  `sum_rows` costs +15% memory and +72% time to save 170 KB) and finer `row_buffer` bucketing
  (powers of root-2 cut padding 42% -> 19% and are still 15-20% slower end to end). Both are written
  up in `tests/experiments/writeups/classifier_check_cost.md`.

## v0.1.9

- **A rank guard for mass-mode selection, and a bulk-relative spread statistic.** A 2000-coordinate
  block with a 500-draw pilot was given a `("lowrank", 55)` mass whose step size collapsed to
  **1.1e-24 at 100% divergences**; dropping only that shape restored 0 divergences. The selection
  was not a false positive --- the block's top eigenvalues were 20-36 against a bulk edge of 9.45,
  with no outlying rows, because a rank-62 likelihood really does put ~52 directions above the bulk.
  Detection was never the constraint: `n` rows reveal far more directions than they can *aim*, and
  on synthetic rank-20 structure at `d = 400` the sine of the largest principal angle between the
  fitted and true subspace is 0.60 at `n = 0.75d` and still 0.57 at `n = 2d`. So `select_mass_mode`
  now refuses every non-diagonal mode below `n_eff >= 0.75 * d`, counting *effective* rows
  (`min(n, numerical_rank + 1)`) because a heavily rejecting chain repeats rows --- 500 draws from
  120 distinct states look like `n/d = 2.5` and are really 0.6. The old `cond(R) = max/min` over a
  hard-coded `1e-12` floor is replaced by `max(eig) / bulk_scale`, the bulk scale being the median
  of the *computable* eigenvalues de-biased by the Marchenko-Pastur median (the raw median is 0.65
  of the bulk at `gamma = 1`, so without that correction the gate stops firing on pure noise for
  every `0.9d <= n <= 3d`), compared against the MP edge instead of a fixed 10. The diagonal gate
  carries a wider margin than spike detection, since the pure-noise 95th percentile sits only 3-7%
  below the BBP edge. Honest scope: on pure noise the *verdict* was already diagonal at every `n/d`
  --- the AIC penalty, not the gate, was doing that work --- so the statistic changes are
  calibration, and the rank guard is what fixes the reported failure. The `J_max` shrink to the
  count above the bulk edge is correct by definition but measured **inert**.

- **Fixed: a parallel-tempered run could not be used as evidence.** `analyze(model, pt_sampler)`
  refused every tempered run with "the provided sampler was run on a model with different
  dimensions (coord 8008 vs 2002 ...)": `normalize`'s dimension guard read `sampler.model`, the
  K-fold **product** model, and compared it against the base model the evidence is for. Everything
  else in that path was already correct --- `ProductSpaceMixin` narrows the draws, the labels and
  the saved scores to the cold chain, and its docstring names the factory's evidence reader as one
  of the consumers that should therefore see an ordinary run. The guard now reads `summary_model`,
  which is defined as the model the *retained* draws belong to and so is exactly the right
  question; it still rejects a genuinely different target. Checked against oracles rather than
  shapes: the evidence coordinates match the base model's own map of the retained draws exactly,
  and the gradients match the base target's score to 3.3e-7 relative, with a hot rung (beta =
  0.0012) differing by 7.8 as the control that the check is not vacuous at every temperature.

- **Fixed: a second `analyze` round crashed on a model with both discrete parameters and a
  learned metric.** `learned_metric_rule` calls `whitened_scores` itself, to pick the metric's
  constant shape, and passed it the *kind-free* `(cols, lo, hi)` label map where everything below
  `_dep_data` reads the typed `(cols, kind, lo, hi)` one --- `ValueError: not enough values to
  unpack (expected 4, got 3)`, raised only after the whole candidate pool had been fitted. Found
  on a spike-and-slab logistic regression, where a second round is the intended workflow. The same
  line carried a quieter defect: both "is this candidate constant?" tests were spelled with
  `deps()`, the **continuous-only** accessor, so a label-dependent candidate read as constant ---
  and since the ranking is AIC-sorted, the baseline could then *be* the winner, silently declining
  every metric on a model whose ideal metric is a function of the labels alone. That is doc 14's
  motivating case exactly: on closed-form spike-and-slab evidence the rule now proposes
  `SpExp(ordinal=['z'])` recovering `W = -1.587` against a truth of `-1.609`, where before it
  proposed nothing. Continuous models are unaffected --- with no labels the two spellings agree.

## v0.1.8

- **Learned metrics can condition on discrete parameters.** A metric is fitted to the conditional
  score covariance; with integer parameters in the model the right conditioning includes them, so
  the fitted quantity is `E[g g' | q, z]` rather than its average over `z`. That matters because
  labels change a mode's *scale* --- under a spike-and-slab indicator `beta_j` has scale `tau` or
  near zero, and one mass is wrong under both. A dependency is **declared**, not inferred:
  `Exp("sigma", categorical=["z"], ordinal=["k"])`. An ordinal label is standardized by its
  **declared support** rather than by the observed draws, because the transform must be defined
  with no evidence at all (`MetricAdaptation` starts cold, and a hand-written metric never sees a
  pilot); a categorical one is **reference-coded** into `k - 1` indicators, since full one-hot
  duplicates the additive `+ Exp()` and leaves a direction the optimizer cannot resolve but AIC
  still charges for. At `k = 2` the two coincide, so only one is offered. Selection is two-pass:
  the existing pool plus discrete-only forms, then the best *continuous* candidate multiplied by
  each discrete factor. Against a target whose ideal metric is known in closed form, the offline
  fit recovers `W = -2.312` against `-2.3026`, the online SGD `-1.617` against `-1.609`, and the
  sampler reproduces both conditional scales (0.992, 0.206 against 1.0, 0.2) at zero divergences;
  a target where the labels do **not** affect the scale keeps the constant baseline, the control
  that decides whether the second pass adopts noise. Under tempering each rung learns the metric
  at its own labels, checked structurally rather than by tolerance --- tempering `N(0, s^2)` gives
  `M = beta/s^2`, so the contrast is temperature-invariant while the level shifts by `log beta`,
  measured flat at [1.461, 1.508, 1.614] over three rungs against a cold-rung truth of 1.609.
  Continuous models are bit-identical. The product-of-sums target form already worked and needed
  no change to the algebra; the gap that did need one was `AdaptState`, which had no `discrete`
  field, so a tempered learned metric would have adapted against no labels at all.

- **Scan components, and a discrete sweep that no longer re-evaluates the whole density.** A
  `model <name> scan(a, b) { ... }` component is evaluated once per element of the named arrays,
  with each scanned name bound to *that element*; the component is their sum, so every continuous
  sampler sees exactly what it saw. What the declaration buys is that moving one label perturbs
  **one** term, which is the structure a single-site Gibbs sweep needs and which nothing in an
  opaque JAX closure can express --- the plain "recompute only the components that read this
  label" rule buys *nothing* on the motivating mixture, whose single component reads `z`. The
  sweep now forms the acceptance **difference** directly rather than carrying a running total
  (a restricted `lp_prop` cannot be compared against a full `lp`), skips every component that
  cannot depend on the label, drops the chart Jacobian unconditionally, and under tempering keeps
  each component's own beta weight so a power posterior stays correct. Measured on the mixture at
  n = 150: **sampling 10.2x faster** (6822 -> 671 us/draw) with the cost now **flat in n** (600
  labels cost 5% more than 150, not 4x), and warmup + compilation 28.6 s -> 3.1 s;
  `examples/05_mixture.py` runs in 9.8 s where it took 74.5 s, printing identical numbers. A model
  with no scan component takes the original code path **verbatim** and its draws are bit-identical,
  checked against `dev` across a hand-written Ising target, the mixture, a factory-built sampler
  and a tempered spike-and-slab. Two measurement notes worth keeping: the aggregate is a `vmap`
  and not a `lax.scan`, because a first benchmark with an almost-empty body put `scan` ahead while
  a realistic one put it **33x behind** at n=150; and the `O(n^2)` array write that would have
  become the next bottleneck did not materialize, which was checked rather than assumed.

- **`examples/05_mixture.py` goes through the factory.** It hand-composed
  `make_sampler_class(RobbinsMonroStepSize, MassMatrixAdaptation, DiscreteMetropolisWithinGibbs,
  NUTS)` because the factory refused a model with `int` parameters until v0.1.7; that is no longer
  true, and this example is the library's documentation for discrete parameters --- exactly where
  unnecessary assembly is most discouraging. It now calls `analyze(model)` and overrides
  `target_accept` on the spec, which demonstrates the prototype seam at the same time, and the
  docstring says plainly that `make_sampler(model)` alone would sample the model correctly.
  Everything the example claims is unchanged except that label moves per iteration go 4.9 -> 9.4,
  since the factory adds the learned-marginal proposal the hand-composed stack lacked.

## v0.1.7

- **The sampler factory builds discrete parameters.** `analyze` / `make_sampler` refused a model
  with `int` parameters; they no longer do. The refusal guarded against a *quiet* wrong answer:
  discrete parameters are kept out of `model.parameters`, so every rule would have partitioned the
  continuous half perfectly well and returned a sampler that never moves a label --- and a frozen
  coordinate has zero variance, so it reports a perfect ESS and split R-hat 1.000. The sweep is
  therefore not a spec field and has no off switch; it is always composed immediately left of the
  base algorithm. Only the *proposal* is a decision, through the new `spec.discrete_proposal`:
  `"marginal"` (the default) adds `DiscreteMarginalAdaptation`, `None` leaves the sweep's
  uniform-over-the-others placeholder, and `discrete_proposal_rule` chooses between them on the
  **widest** support against `WIDE_SUPPORT` (64, imported from the mixin rather than restated),
  warning when it declines because the uniform proposal left standing is itself poor there. A model
  with no continuous parameters gets the new `"static"` base (`StaticContinuous`) with the step size
  and mass switched off, and under tempering `build` adds only the adaptation, since
  `parallel_tempering` injects the sweep itself at a position the flat mixin list cannot express.

- **`Evidence` carries the labels** (`Evidence.discrete`, `(n, discrete_dim)` integer). A discrete
  model's coordinate-space density is *conditional* on the labels, so a recomputed score has no
  meaning without the row's own `z`: `_recomputed_scores` called `log_prob_at_coordinate` without
  them, which raised inside `Model._require_discrete` and was swallowed by the caller, leaving
  `gradients=None` and silently disabling the mass-mode and metric-regression rules --- though only
  off the default path, since a live sampler saves its gradients and the recompute never runs. The
  dimension guard now also compares `discrete_dim`, and a warm start carries the labels alongside
  the position, a fitted configuration paired with reset labels being a state the chain was never
  in.

- **Parallel tempering supports discrete parameters.** PT refused such a model; it no longer does,
  and this is the pairing that matters most for the feature, since a single-site Gibbs sweep moves
  one coordinate at a time and two configurations separated by a low-density intermediate are
  unreachable from each other however long the chain runs --- the barrier is *structural*, and
  tempering flattens exactly that. Four things had to be fixed, of which only the first two were
  known: `pt/kinetics.py` rebuilt each lane's `HamiltonianContext` positionally and dropped
  `discrete`; `ProductModel` tiled one flat *float* vector and hardcoded `discrete_dim = 0`;
  `_swap` permuted only `coordinate`, so replicas exchanged positions while leaving their labels
  behind, which is a state drawn from no rung's target at all; and `TemperedProductPotential`
  vmapped over lanes with the *shared* context, so every rung would have evaluated its density at
  the same labels. The sweep gained a **lane axis** rather than a tempered variant --- `z` is
  `(L, n)`, lanes accept independently, and each rung learns its own proposal table, which a swap
  deliberately does **not** exchange (a table describes a temperature, not a state). Measured on a
  new `spike_and_slab` benchmark, plain Gibbs is trapped on all 8 seeds while split R-hat on the
  labels reports 1.0000 on every one, and PT is unbiased to 0.09 SE.

- **Learned-marginal proposals for discrete parameters** (`DiscreteMarginalAdaptation`). The
  Metropolis-within-Gibbs sweep proposed uniformly over the values a coordinate is not currently
  at, which in a `k`-component mixture spends `(k-2)/(k-1)` of its attempts on labels of
  essentially zero density --- each a full log-density evaluation, each certain to be rejected ---
  so this learns each coordinate's marginal pmf during warmup and proposes from it instead. That
  proposal is **asymmetric**, so the sweep carries a Hastings term, `g(cur) - g(prop)` with
  `g(v) = log p_v + log1p(-p_v)`, which falls out identically **zero for a binary coordinate** and
  for a **uniform** table --- so binary parameters and unadapted runs are untouched exactly. The
  estimate is the library's shared Robbins--Monro gain, a convex combination that stays on the
  simplex with no renormalization, mixed with the uniform (`discrete_lambda`, default 0.05) because
  a zero entry would make a value unproposable and break **irreducibility** without breaking
  detailed balance, which no diagnostic here would flag. Measured over 8 seeds on a Gaussian
  mixture, moves per iteration go 1.00x at `k=2`, 1.93x at `k=3` and 5.94x at `k=8`, at unchanged
  cost per iteration.

- **The discrete proposal's parameters live in a dict keyed by parameter**
  (`state.discrete_proposal_params`), not one padded `(discrete_dim, n_max)` array. A single array
  would bake in the assumption that every discrete parameter has a finite enumerable support ---
  exactly what a count-valued `int<lower=0>` breaks, since its proposal is a random-walk scale
  rather than a pmf over an enumeration --- whereas keyed per parameter the entry's shape *and
  meaning* are the parameter type's business, as `ham_params` already lets each kinetic decide what
  its entry means. It pays off at once: every coordinate of one `IntegerParameter` shares its
  support, so that parameter's table is exactly `(size_i, n_i)` with `n_i` a Python int at trace
  time, and the sweep becomes a static loop over parameters with a statically sized candidate axis,
  no padding and no masking anywhere. The restructured `_discrete_sweep` is **bit-identical** to
  the previous flat one.

- **Documentation caught up with the discrete-parameter work.** Several places were not merely
  silent but *stale*: `docs/index.md` omitted design doc 14 from its table of contents, doc 01's
  `SamplerState` snippets were missing both new fields, doc 06's `HamiltonianContext` was missing
  `discrete`, and doc 04's atlas section still said Metropolis-within-Gibbs was machinery the
  library had none of --- the atlas blocker has since narrowed to the no-discrete-parent rule,
  since a chart index is by definition a chart's parent. Also added: `Model`'s second parameter
  list (doc 05), why a discrete feature gets no Stein z (doc 11), discrete features in warmup
  termination and the stuck-label caveat (doc 10), the kernel-composing mixin category (doc 02),
  and that `int` means something different in a `parameters` block than in `data` (doc 08).

- **Discrete (integer) parameters, and a Metropolis-within-Gibbs sampler for them.** A parameter
  may now be integer-valued --- `int<lower=L, upper=U>`, declarable as an array --- which puts
  mixture models, latent classes, spike-and-slab selection and change points in reach for the first
  time, with the labels **sampled** rather than marginalized out with `log_sum_exp` as a
  gradient-only library must. The state gains a second flat array, of dtype `int`, beside the
  existing float one, and `Model` keeps discrete parameters in a list of their own contributing to
  neither `coord_dim` nor `ambient_dim`; that separation is what kept the change small, since the
  block partitioner, every mass adaptation, the chart machinery and the score pullback all iterate
  `model.parameters` and never see a discrete one. A discrete parameter has **no chart** --- sample
  space is coordinate space, and there is nothing to reparameterize or differentiate.
  `DiscreteMetropolisWithinGibbs` is a new kind of mixin, composing with `kernel` rather than the
  `_*_hooks` chain, so `make_sampler_class(RobbinsMonroStepSize, DiscreteMetropolisWithinGibbs,
  NUTS)` is NUTS that also moves labels with no base algorithm edited; it scans the discrete
  coordinates in order and proposes uniformly among the `n-1` values each is not currently at,
  which is symmetric and so needs no Hastings term. The subtle part is the **gradient cache**:
  `BaseHMC` caches each potential's value and gradient at the current coordinate and the next
  trajectory's leading half-kick reads them back verbatim, so after a sweep those are the
  *previous* labels' gradients and `_after_discrete` must refresh them --- without it nothing
  raises, the acceptance rate stays plausible, and the chain targets the wrong density.

  New: `mimcs.model.IntegerParameter` / `BaseDiscreteParameter`,
  `mimcs.samplers.DiscreteMetropolisWithinGibbs` / `StaticContinuous`,
  `sampler.get_discrete_flat()`, `Model.discrete_parameters` / `discrete_dim`, `categorical` and
  `categorical_logit` in the DSL, the `gaussian_mixture` and `spike_and_slab` test problems and the
  `nuts_gibbs` builder, `examples/05_mixture.py`, and `docs/design/14_discrete_parameters.md`.

- **`int` in a `parameters` block changes meaning.** It was a registry alias for `real`, so
  `parameters { int<lower=0,upper=1> z; }` compiled to a continuous `BoundedParameter` sampled by
  NUTS on a logit link --- it parsed, it ran, and it was not what anyone writing it meant. It now
  builds an `IntegerParameter`, and both bounds are required and must be constant integers. No test
  or example declared one, so nothing in the repo changed behaviour. `int` in a `data` block or a
  function signature is **untouched**: neither reaches a parameter builder.

## v0.1.6

- **Parallel tempering hoists the low-rank Woodbury factors out of its trajectory loop too.**
  v0.1.3 gave `LowRankQuadraticKinetic` a `precompute` whose `O(J^2 d)` Sherman--Morrison recursion
  `BaseHMC.context` lifts to a per-kernel-call constant, but left tempering out: `ProductKinetic`
  defined no `precompute`, *and* rebuilt each lane's context from three positional fields, so the
  cache was neither filled nor forwarded across the `vmap`. It now delegates to the inner block and
  maps the cache along the same temperature axis as `ham_params`, so a lane reads the factors built
  from its own mass, while a block with nothing to precompute returns `None` and contributes no
  entry. The win is real but rank-dependent (rank 32, d=400, K=4: sampling 20.6 -> 15.8 s; rank 4,
  d=400: 6.29 -> 6.19 s) and smaller than the untempered 1.38x, since the removed term is
  `O(J^2 d)` against `O(J d)` for everything that survives. Diagonal and dense tempered runs are
  untouched and **bit-identical**; so, measured, are untempered and tempered low-rank runs.

- **`BaseHMC.context` gains `kinetic_cache=False`, and the reseeding callers use it.** Building the
  cache is free inside the jitted `kernel` but **eager** in `state_at_coordinate` and in the
  tempered ladder reseed, which dispatches the recursion primitive by primitive: 43.8 ms per call
  against 0.10 ms traced, at rank 8, d=200, K=4. Since the ladder reseeds once per warmup
  iteration, hoisting the factors without this opt-out made tempered warmup **3.6x slower**
  (5.4 -> 19.3 s) --- a regression three times larger than the speedup it was buying --- so those
  callers, which read only the potentials, now skip it. The switch is performance-only: every
  consumer keeps its inline fallback, so no number depends on it.

## v0.1.5

- **The NUTS leaf-selection draws are stored flat, saving 16 MiB per sampler.** `leaf_select` was a
  rectangular `(max_tree_depth, 2^(max_tree_depth-1))` table with a row per doubling, but only
  `2^j` entries of row `j` are ever read --- a factor `J*2^(J-1)/(2^J-1) ~ 5` of waste in the
  largest array a NUTS sampler holds. It is now flat, one entry per leaf, indexed at
  `2^depth - 1`: the layout `mimcs.pt` has used since it was written. **20.0 -> 4.0 MiB** in
  float32 and **40.0 -> 8.0 MiB** under x64, taking the whole RNG buffer from 20.9 to 4.9 MiB.
  The saving is permanent for the life of a sampler and independent of the model's dimension, so
  on small models it was most of the buffer. The `line_search` draws a randomized integrator asks
  for get the same treatment.

  > **This changes the random number stream.** Every seeded NUTS run now draws different numbers,
  > so results move --- not by rounding, but to a different chain. Anything pinned to a specific
  > seed will need re-baselining. The sampler itself is unchanged in distribution: verified at
  > 180 000 draws on a 57-dimensional model (mean relative variance error 1e-5) and at 600 000 on
  > a 2-d one, with the `NUTS`/`SimpleNUTS` bit-identity oracle passing throughout.

## v0.1.4

- **A tempered run stores only the cold chain.** It samples the `K`-fold product but reports one
  chain, so `(K-1)/K` of the draw store was discarded at read time — 87.5% at `K = 8`. The
  gradients were already narrowed when saved; the draws now are too (measured 1.83 -> 0.23 MiB at
  `K = 8`). `keep_all_temperatures=True` restores the old behaviour, which `get_samples_all()`
  needs.
- **`summary()` and the termination check allocate less.** `summary()`'s host peak falls 45 -> 35
  MiB at 4000 draws x 200 dimensions, and one termination check at 20 000 history rows falls
  262 -> 165 MiB: the saved gradients no longer take a float64 round trip, `ess` converts column by
  column instead of copying the whole feature matrix, `split_rhat` drops a stacked third copy of
  its segments, the train/validation split gathers into one preallocated array, standardization is
  done in place, and the logistic fit's row buffer is built at the dtype the device will hold.
  Every reported number is **bit-identical** — verified across eight models plus parallel
  tempering, on draws, gradients, all diagnostics and every `Summary` field.

## v0.1.3

- **Chart and ladder adaptation are several times faster.** Recharting a chart, or moving the
  temperature ladder, must refresh the cached potential values and gradients or the next step
  integrates a Hamiltonian nobody is simulating. That reseed ran eagerly, once per warmup
  iteration --- one full `value_and_grad` of every potential dispatched primitive by primitive.
  It is now one shared, compiled helper: an adaptive unit-vector chart takes warmup(500) from
  8.4s to 2.8s, and parallel tempering at K=6 from 4.2s to 2.3s. Compiling the unit-vector chart
  helpers takes vMF a further 2.9s -> 2.1s. Neutral on models that do not recharter. The test
  suite's centering-heavy chunk goes 768s -> 184s on the same idle machine, and the whole suite
  51 -> 31 minutes.
- **The low-rank mass hoists its Woodbury factors out of the trajectory.** `energy` and
  `velocity_into` each rebuilt the `O(q^2 d)` Sherman-Morrison recursion, several times per leaf,
  although it depends only on the mass and so is constant for a whole trajectory --- XLA
  eliminates the repeats *within* one loop iteration but will not hoist them *out* of the
  trajectory `while_loop`. They are now computed once per kernel call, in
  `HamiltonianContext.kinetic_cache`. On a blocked funnel with a rank-8 mass: warmup 1.66s ->
  1.02s at 200 dimensions, sampling 1.19s -> 0.86s at 400.
- **Fixed: `beta_min=0` drove the temperature ladder to NaN.** The adaptation is parametrized in
  temperatures, so a zero top rung is an infinite one and the first update produced NaN betas
  silently, on defaults. Such a ladder is now held fixed with a warning.
- Two further candidate optimizations were implemented, measured and rejected: compiling the
  Robbins-Monro step-size update was a 20% end-to-end regression on a 200-d model, and compiling
  the centering estimators made no measurable difference. Both are recorded in comments.

## v0.1.2

- **Sampling is ~2x faster and a run holds far less memory, with bit-identical output.** Four
  independent fixes, verified byte-for-byte against the previous release on six models plus
  parallel tempering (draws, gradients, every diagnostic and both step sizes unchanged):
  - The per-iteration stores kept `np.asarray` of each JAX array. On the CPU backend that is
    **zero-copy** --- a non-owning view over the live device buffer, which pins the whole
    `jax.Array` for the life of the store. Real copies instead: resident growth falls from
    29.6 KiB/iteration to 3.5 KiB/iteration, at no measurable time cost.
  - The per-step RNG draw sliced each component separately in Python, one eager dispatch each.
    One compiled gather instead: 0.44 ms -> 0.019 ms per step.
  - `initialize()`'s MALA line search probed an eagerly-bound `lax.while_loop` up to 60 times,
    recompiling on every probe. Now one cached `jax.jit` with the step size traced.
  - `PolyakLog.update` computed a tail average that all three of its callers discarded.

  End to end on a 6000-iteration warmup plus 2000 draws: Neal's funnel warmup 6.8s -> 4.8s,
  sampling 1.06s -> 0.45s, resident 309 -> 74 MiB; a 31-d blocked funnel sampling 2.07s -> 1.09s,
  resident 394 -> 159 MiB.

- **Warmup termination no longer spends most of its time compiling.** The classifier check refits
  on a history that grows every check, so each check handed XLA a new array shape. Rows are now
  buffered to a power of two with the padding at zero weight, and the fit runs under a cached
  `jax.jit` --- both are needed, since `minimize` is a bare `lax.while_loop` that recompiles on
  every call outside `jit` regardless of shape. On Neal's funnel through the factory default:
  compilation events 489 -> 98, XLA compilation 10.5s -> 2.5s, warmup wall 16.1s -> 5.5s, peak RSS
  981 -> 559 MiB, with warmup stopping at the same iteration.
- **`summary()` row labels now index from 1**, matching the DSL, so a model written in the DSL and
  the tables reporting on it no longer disagree: `x[1]` not `x[0]`, `S[2][1,1]` not `S[1][0,0]`, a
  scalar still bare. Labels only --- the arrays behind them are unchanged.
- **The warmup feature buffer is freed once warmup is over.** It is one `model.features` row per
  retained draw, grows for the whole of warmup, and is dead weight for the whole of sampling; the
  dynamic burn-in search's standardized copy of it goes too. Released when the criterion fires
  *or* `max_warmup` runs out — but not when a `warmup(n)` call merely returns, since the caller
  may continue with another one. `keep_features=True` holds on to it; the criterion's own
  reported history is unaffected either way.
- `fit_logistic` names the optimiser hyperparameters explicitly instead of forwarding `**opt`, so
  they can be static to the cached fit and a mistyped one raises instead of silently defaulting.

## v0.1.1

- **Parallel tempering: NUTS now selects independently at each temperature.** Each rung builds its
  own trajectory (its own direction, subtree and leaf draws) and picks its own next point; the
  rungs still stop together, on the *combined per-lane verdict* — any lane's U-turn or divergence
  ends the doubling for all — so the vectorized step is unchanged. Measured against the previous
  shared-trajectory scheme, cold-chain ESS per gradient evaluation improves 1.9-3.9x on a bimodal
  target, 4.6-7.4x on a funnel and 1.25x on a large-data HMM, with the margin growing in the number
  of temperatures. This is now what `parallel_tempering` does by default; it falls back to the old
  scheme when the integrator couples the temperatures (a WALNUTS line search), and
  `selection="joint"` restores it explicitly.
- Added `per_temperature_step_size` for a per-rung step size, which independent selection makes
  possible. Off by default: it is faster on uniform geometry but inflates the step until a funnel's
  neck cannot be integrated.
- **The factory's learned-metric regression now offers bare position-dependent forms.** Every
  candidate used to carry an additive constant floor (`SpExp(d) + Exp()`), so the simpler
  `SpExp(d)` could not be selected even when it was the right answer; both are now enumerated and
  AIC chooses between them. On a target whose metric genuinely has no floor (a Neal funnel) the
  bare form is now selected, as it should be. On `reg_horseshoe` and `irt_2pl` the selection is
  unchanged or quality-neutral, at the cost of ~1.6-1.9x longer `analyze` from the larger candidate
  pool — so this closes a structural blind spot rather than improving those models.

## v0.1.0

- Initial release.
