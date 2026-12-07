# `algo_kwargs` reference

Every key `SamplerSpec.algo_kwargs` accepts, and every keyword a hand-built sampler takes. There
are 86 of them across 18 modules, and they are invisible to introspection: adaptation mixins read
their options by name out of `**kwargs`, so no signature, type hint or autodoc page lists them.
Hence this table.

```python
spec = analyze(model)
spec.algo_kwargs = {"target_accept": 0.9, "max_tree_depth": 12}
sampler = spec.build()
```

Unknown keys are **silently ignored** — they flow through `**kwargs` to a terminal hook that
discards them. A typo costs you the setting with no error, which is the one thing to watch. (The
spec's own fields *are* validated: `base`, `integrator`, `mass_adapt`, `terminate`,
`integrator_params` and `tempering_params` all raise on an unknown value. So do the three removed
averaging keys, see [Mass averaging](#mass-averaging).)

**Only the mixins the factory actually composed read anything.** Which those are depends on
`spec.base`, `spec.mass_adapt`, `spec.terminate`, `spec.integrator` and each block's `kind`, so a
setting for a mixin that was not composed is inert. `spec.build()` logs the composed list at INFO.

---

## Two traps

These are the reason this page is hand-written rather than generated: no tool could infer either
of them from the source.

**1. `target_accept`'s effective default is 0.8, not the 0.234 in the source.** `RobbinsMonroStepSize`
defaults to 0.234 (the random-walk optimum), but `build_sampler` does
`kwargs.setdefault("target_accept", 0.8)`, so every factory-built sampler gets 0.8. A hand-built
one does not. `step_size_adapt_rate` is derived from whichever value applies.

**2. `step_size` has three defaults by algorithm**: `1.0` for `RandomWalkMH`, `0.5` for the HMC
family, and `0.5` again as `StepSizeLineSearch`'s starting point for its backtracking search.
`SamplerSpec.step_size` (a field, not an `algo_kwargs` key) is what the factory passes.

---

## Mass averaging

Every mass adaptation reads the same two keys, with the same meaning:

| Key | Default | Meaning |
|---|---|---|
| `mass_ema` | `False`; **`True` for the learned metrics** | keep an exponential moving average of the adapted estimate during warmup and freeze it for sampling; warmup is still driven by the raw iterate |
| `mass_ema_warmup` | `False` | the EMA also **drives warmup** (it is what the chain is simulated with, and for a shaped or low-rank mass what whitens the score the shape is fitted to); implies `mass_ema` |

This holds for `ScoreMassAdaptation`, `MassMatrixAdaptation`, `LowRankAdaptation`,
`MetricAdaptation`, `ShapedMetricAdaptation` and `RelativisticMassAdaptation`. With both keys off
no average is computed, and sampling uses the last raw iterate.

**The one exception to "off by default"** is `mass_ema` for `MetricAdaptation` and
`ShapedMetricAdaptation`. A learned metric's last raw SGD iterate is not safe to sample with. On
parallel tempering over Neal's funnel, 2 of 6 seeds diverge on every transition with it and none
with the EMA. So those two freeze the EMA unless you pass `mass_ema=False`. Because the keys are
shared, an explicit `mass_ema=True` in `algo_kwargs` also turns the EMA on for every *other* mass
the spec composed. Leave it unset to get only the learned metrics' default.

The EMA is `e_n = e_{n-1} + η_n (x_n − e_{n-1})`, starting at the first iterate. `η_n` is the
mixin's own Robbins–Monro gain `(n + n0)^-κ`. It is taken in log space for a diagonal mass (and for
the low-rank `D` and the relativistic `m`), and in log-Cholesky space for a dense factor. A learned
metric's parameters are already log-linear, so they are averaged as they are. The low-rank
eigenvectors and a shaped metric's `A` are never averaged; they are the tracker's final estimate.

These replace `mass_polyak`, `score_mass_polyak_warmup` and `metric_ema_warmup`, which used to mean
a different average in each mixin (a mass-space EMA, a suffix average, a uniform mean from the first
step), and defaulted to **on** for the learned metrics and the relativistic mass (the relativistic
mass is now off, like the rest). Passing one of the old keys raises a `ValueError` naming its
replacement, rather than being silently ignored.

---

## Step size

`RobbinsMonroStepSize` — composed when `spec.adapt_step_size` is true.

| Key | Default | Meaning |
|---|---|---|
| `target_accept` | `0.234`, **0.8 via the factory** | acceptance the adaptation drives toward |
| `step_size_adapt_rate` | derived from `target_accept` | RM gain scale, `1/sqrt(a₀(1−a₀))` |
| `step_size_adapt_kappa` | `0.6` | RM decay exponent |
| `step_size_adapt_n0` | `5.0` | RM offset |
| `accelerated` | `False` | Kesten-style acceleration |

`LineSearchStepSizeAdaptation` **replaces** the above (it subclasses it) when the integrator emits
a step-size proxy — i.e. under `line_search` / `markovian_line_search`. Same keys: it differs only
in reading the integrator's proxy acceptance rather than the real one, which is ≈1 under WALNUTS
and would otherwise drive the step size away.

## Mass

`ScoreMassAdaptation` — the default (`spec.mass_adapt="score"`), and also `spec.mass_adapt=
"geometric"`, which is this mixin with `mass_target="geometric"`.

| Key | Default | Meaning |
|---|---|---|
| `mass_target` | `"score"` (`"geometric"` under `mass_adapt="geometric"`) | `"score"`: the score covariance. `"geometric"`: its geometric mean with the spread of the kernel's moves, `M = S⁻¹ # F` (`mimcs/adaptation/score_mass.py`). Read by every mass adaptation: `LowRankAdaptation`, and the learned metrics (`MetricAdaptation`, `ShapedMetricAdaptation`) |
| `geometric_spread` | `"difference"` | the geometric target's spread `S`: `"difference"` = `E[ΔΔᵀ]/2` of the kernel's own moves (conditional; under PT each rung's pre-swap move), `"marginal"` = the draws' covariance (Seyboldt's `nutpie` target, kept as a control) |
| `geometric_lag` | `4` | the constant masses' (`ScoreMassAdaptation`, `LowRankAdaptation`) difference-spread lag `k`: `u` is the sum of the last `k` lag-1 moves (`x_t − x_{t−k}` on one chain; under PT each rung's own pre-swap moves, so swap jumps stay excluded). It stiffens slow coordinates by `√(1−ρᵏ)`. 4 is a compromise: lag 1 stiffens slow coordinates more, long lags drift toward the marginal spread. Ignored by the marginal spread |
| `metric_geometric_lag` | `1` | the same lag for the learned and shaped metrics: over a longer window their dependency coordinates move and the fitted dependence flattens |
| `geometric_metric_point` | `"new"` | where a learned/shaped metric evaluates the spread term: `"new"` (the newest coordinate) or `"split"` (half at each end of the window). The same expected loss on a stationary reversible chain; `"new"` measured 1.1–1.2× better on irt_2pl stage 2 |
| `score_mass_dense_step` | `"cholesky"` | the score target's dense optimizer: Euclidean SGD on `chol(M)`, or `"multiplicative"`, the whitened step the geometric target always uses |
| `score_mass_n0` | `5.0` | SGD offset |
| `score_mass_kappa` | `0.75` | SGD decay exponent |
| `score_mass_clip_frac` | `0.1` | target fraction of steps whose gradient is clipped, per coordinate |
| `score_mass_center_grad` | `True` | fit the score *covariance* rather than the second moment |
| `score_mass_lr_const` | `1.0` | learning-rate constant; also accepts the string `"1/d"` |
| `score_mass_keep_clip_history` | `False` | keep each block's full clip-threshold history (a `(d,)` vector per iteration for a diagonal block: 200 MB over a 5000-iteration warmup at d = 5000). Without it a block keeps the threshold's median, min and max per iteration, which `warmup_log_clip(stat=...)` reports |
| `mass_ema`, `mass_ema_warmup` | `False` | see [Mass averaging](#mass-averaging) |

`MassMatrixAdaptation` — `spec.mass_adapt="covariance"`.

| Key | Default | Meaning |
|---|---|---|
| `mass_min_samples` | `50` (also `setdefault` by the factory) | **nothing is written before this many draws** — a shorter warmup silently leaves the mass at identity |
| `mass_adapt_n0` | `5.0` | RM offset |
| `mass_adapt_kappa` | `0.75` | RM decay exponent |
| `mass_ema`, `mass_ema_warmup` | `False` | see [Mass averaging](#mass-averaging); the RM covariance is itself a gain-weighted average of the draws, so the EMA smooths it a second time |

`LowRankAdaptation` — composed when any block has `kind="lowrank"`. Unaffected by `mass_adapt`,
except `"geometric"`: it reads `mass_target` (and `geometric_spread`), fits `D` to the geometric
mean and sets each `gamma_j` from the geometric mean along its direction.

| Key | Default | | Key | Default |
|---|---|---|---|---|
| `lowrank_n0` | `5.0` | | `lowrank_mass_lr_const` | `1.0` |
| `lowrank_kappa` | `0.75` | | `lowrank_oja_const` | `1.0` (Sanger/Oja rate for the low-rank directions) |
| `lowrank_clip_frac` | `0.1` | | `lowrank_min_samples` | `50` |
| `lowrank_center_grad` | `True` | | `mass_ema`, `mass_ema_warmup` | `False` ([Mass averaging](#mass-averaging): averages `D` only) |
| `lowrank_tracker` | `"held_basis"` | | `lowrank_block`, `lowrank_gap`, `lowrank_oversample` | `50`, `5`, `J` ([Low-rank trackers](#low-rank-trackers)) |

### Low-rank trackers

A low-rank mass (`lowrank_*`) and a low-rank shaped metric (`shaped_*`) fit their rank-`J` part to
the `D^{-1/2}`-whitened score with one of two trackers, chosen by `<prefix>_tracker`:

* `"sanger"` — Sanger's rule, a deflationary Oja, kept for comparison; `<prefix>_oja_const`
  scales its rate.
  **It reads autocorrelation as anisotropy.** Its subspace moves at an effective gain
  `lr·‖x‖² ≈ lr·d`, O(1) during warmup, so on scores with lag-1 correlation ρ it reports
  `λ ≈ 1 + (d−1)ρ²` even on an isotropic target. Examples: γ ≈ 31 at IACT 10 (d = 100) and 249 at
  IACT 3 (d = 1000).
* `"held_basis"` (default) — streaming subspace iteration.
  * It accumulates `E[x xᵀ] Q` with the basis `Q` (`m = J + <prefix>_oversample` columns) held
    fixed for `<prefix>_block` steps, then takes one QR power step.
  * Its eigenvalues are Rayleigh–Ritz values read only on steps more than `<prefix>_gap` after the
    basis changed, so they are out of sample.
  * Autocorrelation costs it effective sample size but adds no bias: it reads γ ≈ 0 on the same
    isotropic streams, and still finds a real spike in the right direction.
  * It is 1.3–2× cheaper per step at d = 1000–5000, because it takes one QR per block instead of
    one per step.
  * The two differ from the first step after the burn-in; neither draws randomness.

## Learned metrics

`MetricAdaptation` — composed when a block has `kind="learned_metric"` with no `shape`.

| Key | Default | Meaning |
|---|---|---|
| `metric_adapt_kappa` | `0.75` | SGD decay exponent |
| `metric_adapt_n0` | `5.0` | SGD offset |
| `metric_clip_frac` | `0.1` | per-coordinate gradient clipping fraction |
| `metric_center_grad` | `False` | **off by default here**, unlike `ScoreMassAdaptation`: a single marginal mean distorts a *conditional* block's fit |
| `mass_ema` | **`True`** | freeze an EMA of the metric parameters, see [Mass averaging](#mass-averaging) |
| `mass_ema_warmup` | `False` | see [Mass averaging](#mass-averaging) |

`ShapedMetricAdaptation` — when a learned-metric block sets `params["shape"]`.

| Key | Default | | Key | Default |
|---|---|---|---|---|
| `shaped_kappa` | `0.75` | | `shaped_oja_const` | `1.0` |
| `shaped_n0` | `5.0` | | `shaped_min_samples` | `50` |
| `shaped_clip_frac` | `0.1` | | `metric_center_grad` | `False` |
| `mass_ema` | **`True`** | | `mass_ema_warmup` | `False` |
| `shaped_tracker` | `"held_basis"` | | `shaped_block`, `shaped_gap`, `shaped_oversample` | `50`, `5`, `J` ([Low-rank trackers](#low-rank-trackers)) |

`metric_center_grad` is the *same* key `MetricAdaptation` reads, with the same default and
meaning: `D(x)` runs its step, so one key sets both. A centred score feeds `D(x)` *and* the
whitening behind the shape `A`. The [Mass averaging](#mass-averaging) keys act on `D(x)`; under
`mass_ema_warmup` the EMA `D(x)` both drives the simulation and whitens `A`.

`HessianSoftnessAdaptation` — composed when a `kind="riemannian"` block has no given metric (the
clamped Hessian) and `params["adapt_softness"]` is not `False`. It tracks the block's positive
curvatures' `softness_quantile` quantile by stochastic approximation and sets `1/b` to it over
`softness_ratio` — both per-block `params`, not keys here.

| Key | Default | Meaning |
|---|---|---|
| `softness_adapt_kappa` | `0.75` | decay exponent of the quantile tracker's gain |
| `softness_adapt_n0` | `5.0` | its offset |

`RelativisticMassAdaptation` — **[experimental]**, not factory-reachable.
`rel_mass_n0` `5.0`, `rel_mass_kappa` `0.75`, `rel_mass_clip_frac` `0.1`, and the
[Mass averaging](#mass-averaging) keys.

## Chart adaptation

`RobustCenteringAdaptation` / `CenteringAdaptation` — composed when `spec.centering` is true. Acts
only on parameters declared `centered=True`.

| Key | Default | Meaning |
|---|---|---|
| `center_min_samples` | `50` | draws before the first recentering |
| `center_adapt_n0` | `5.0` | RM offset |
| `center_adapt_kappa` | `0.75` | RM decay exponent |
| `center_floor` | `1e-8` | lower bound on the fitted scale |

`UnitVectorCenteringAdaptation` — composed automatically when the model has a `UnitVectorParameter`
with `adaptive=True` (the default), so **no spec field turns this on**; `adaptive=False` on the
parameter turns it off.

| Key | Default | Meaning |
|---|---|---|
| `unit_vector_target_frac` | `0.5` | target fraction of draws inside the projection disc, which sets the plane offset |
| `unit_vector_min_samples` | `50` | draws before the first recharting |
| `unit_vector_adapt_n0` | `5.0` | RM offset |
| `unit_vector_adapt_kappa` | `0.75` | RM decay exponent |

## Warmup termination

`_WarmupTermination` — shared by both criteria.

| Key | Default | Meaning |
|---|---|---|
| `min_warmup` | `500` | no check before this. **Note the interaction with `mass_min_samples`** |
| `check_every` | `100` | iterations between checks |
| `max_warmup` | `50_000` | the budget `warmup()` with no `n` runs to |
| `burn_in_frac` | `0.1` | fraction of the buffer discarded before testing |
| `feature_thin` | `1` | thinning applied to the feature buffer |
| `patience` | `3` | consecutive passing checks required to stop |
| `keep_features` | `False` | hold on to the feature buffer after warmup instead of freeing it |

`keep_features` is about memory. The buffer is one `model.features` row per retained draw
(`rows x n_features x 4` bytes in float32, 8 under x64, held in a buffer that doubles when full, so
up to twice that; the dynamic burn-in search keeps a standardized `float64` copy of the same size
again), it grows for the whole of warmup, and it is dead weight for the whole of sampling — usually the longer phase. It is therefore released once warmup is **over**: either the
criterion fired, or `max_warmup` ran out. Saving it is opt-in for *any* circumstance, so a warmup
that gave up without firing releases it too.

A `warmup(n)` call merely *returning* is not the end of warmup — `warmup(500)` twice is a
supported way to continue, and the second call's checks read what the first accumulated — so
nothing is freed there. What the criterion reported (`warmup_mixing_stats()`,
`warmup_burn_in_estimates()`, `warmup_terminated_early()`) survives either way; only the raw
observations go. Set `keep_features=True` to inspect them afterwards.

`GelmanRubinTermination` (`spec.terminate="rhat"`): `rhat_threshold` `1.01`.

`ClassifierTermination` (`spec.terminate="classifier"`, the default) — the largest surface here.

| Key | Default | Meaning |
|---|---|---|
| `accuracy_threshold` | `0.55` | held-out accuracy below which early and late draws are indistinguishable |
| `rule` | `"threshold"` | or `"permutation"` — **validated, raises** |
| `val_every` | `5` | validation split period |
| `l2` | `1e-2` | ridge penalty on the logistic fit |
| `n_perm` | `20` | permutations, under `rule="permutation"` |
| `perm_block_len` | `100` | block length for the permutation null |
| `perm_alpha` | `0.05` | permutation test level |
| `perm_seed` | `0` | permutation RNG seed |
| `burn_in` | `"fixed"` | burn-in mode — **validated**. The dynamic modes were measured and rejected (doc 10) |
| `burn_in_min` | `50` | |
| `burn_in_min_frac` | `0.0` | |
| `burn_in_max_frac` | `0.5` | |
| `burn_in_max_iter` | `4` | |
| `burn_in_tail_tol` | `0.1` | |
| `burn_in_null` | `"scaled"` | **validated** |
| `burn_in_null_slack` | `0.5` | |
| `burn_in_objective` | `_burnin.additive` | a **callable** |
| `burn_in_fit_opts` | `{}` | a nested dict; its sub-keys are not documented |

## Parallel tempering

`LadderAdaptation` — composed with any `pt_` base.

| Key | Default | Meaning |
|---|---|---|
| `adapt_ladder` | `True` | adapt the interior rungs toward the target swap rate |
| `swap_target_accept` | `0.234` | the Atchadé–Roberts–Rosenthal optimum |
| `ladder_adapt_n0` | `5.0` | RM offset |
| `ladder_adapt_kappa` | `0.75` | RM decay exponent |
| `adapt_beta_min` | `False` | free the hot end too. Read `docs/design/13`'s "When to free `beta_min`" first: safe when an untempered component holds the hot end down, unsafe otherwise |
| `keep_all_temperatures` | `False` | store every rung's draws, not just the cold chain |

`keep_all_temperatures` is about memory, and follows `keep_features` above: the extra data is kept
only if you ask. A tempered run samples the `K`-fold product but reports the cold chain, so storing
all of it means `(K-1)/K` of the draw store — 87.5% at `K = 8` — is thrown away when the draws are
read. The gradients were always narrowed at save time; the draws now are too. `get_samples_all()`
needs this flag and raises a message naming it otherwise; `get_samples()`, `get_samples_flat()`,
`summary()` and the evaluation harness are unaffected either way, since they only ever wanted the
cold chain.

The ladder itself (`n_temperatures`, `betas`, `beta_min`, `tempered`) goes in
`spec.tempering_params`, **not** here — and those keys *are* validated.

`PerTemperatureAdaptation` also reads `adapt_mixins` (a tuple of mixin classes), and
`ReplicaExchangeMixin` requires `betas`. Both are set by `parallel_tempering` and the factory;
they are the one pair on this page that is machinery rather than configuration.

## Base samplers

Named constructor parameters rather than `kwargs.get` lookups, so these are visible to
introspection, but they travel through `algo_kwargs` the same way.

| Key | Default | Where |
|---|---|---|
| `n_leapfrog` | `20` | `HMC`, `RandomizedHMC` |
| `max_tree_depth` | `10` | `BaseNUTS`. Costs buffer memory as `2^(J−1)` — see `docs/design/03` |
| `divergence_threshold` | `1000.0` | `BaseNUTS`; a `pt_` base scales it by K |
| `extra_uturn_checks` | `True` | `BaseNUTS`. Stan's 2019 checks across each merge's boundary (`docs/design/06`); `False` is the original rule, for A/B |
| `step_size` | `0.5` / `1.0` | see trap 3 |
| `buffer_size` | `1024` | RNG buffer; prefer the build keyword `build(buffer_size=…)` |
| `seed` | `0` | prefer the build keyword |
| `save_gradients` | `True` | `BaseSampler`; keeps coordinate gradients for `summary()`'s Stein diagnostic |
| `fuse_adapters` | `True` | `BaseSampler`; `False` runs every ported adaptation (`Adapter`) in-chain, one jit each, instead of fused into the kernel's program --- for debugging and as the fused path's oracle (`docs/design/02`, "Adapters") |

## Discrete parameters

These reach a factory-built sampler through `spec.algo_kwargs` like any other algorithm kwarg;
the factory composes both mixins itself for a model with `int` parameters (see
`docs/reference/sampler_factory.md`).

`SystematicScanMetropolisWithinGibbs` / `RandomScanMetropolisWithinGibbs`: `discrete_sweeps` `1` —
sweeps' worth of updates per iteration (full scans for the systematic scan); `discrete_jumps`
`discrete_sweeps * n` — random scan only: jumps per iteration, each at a uniformly chosen
coordinate, so the default is one per coordinate; `discrete_update` `None` — `{parameter name: "metropolis" | "exact" | "random_walk"}`,
the update method per parameter (absent, and any parameter absent from it, means `"metropolis"`,
which a parameter with an open bound refuses). The factory sets it from `spec.discrete`;
`DiscreteMarginalAdaptation` and `DiscreteRandomWalkAdaptation` read the same key to decide which
parameters they own, so passing it by hand keeps them in step. `discrete_rw_init_log_scale` `0.0` —
a random walk's starting log scale `ρ`, mean step `1 + e^ρ`: one float for every walk, or
`{parameter name: float | per-coordinate array}` (a name left out starts at 0). The factory passes the
dict form when evidence set a parameter's `params["init_log_scale"]`.

`DiscreteMarginalAdaptation`: `discrete_lambda` `0.05`, `discrete_min_samples` `10`,
`discrete_adapt_n0` `5.0`, `discrete_adapt_kappa` `0.75`. It adapts only parameters with three or
more values: at two the proposal is the flip whatever the table.

`discrete_lambda` is how much uniform is mixed into the learned marginal,
`p = (1 - λ)·p̂ + λ/n`. It may not be `0`: a value the chain never visited during warmup would get
proposal probability `0` and become unreachable, which restricts the target silently rather than
raising. `λ = 1` is the unadapted uniform proposal exactly.

`DiscreteRandomWalkAdaptation`: `discrete_rw_target_accept` `1/3`, `discrete_rw_adapt_rate`
`1/√(t(1−t))`, `discrete_rw_adapt_kappa` `0.6`, `discrete_rw_adapt_n0` `5.0`. It moves each
coordinate's `ρ` by `gain·(ᾱ − t)` during warmup, where `ᾱ` averages only *genuine* proposals — a
step clamped onto the current value at a bound is excluded, because counting its acceptance of 1
runs the scale away next to a bound that holds most of the mass. `ρ` is clipped to `[−10, log(n−1)]`
on a bounded support and `[−10, log 2²⁰]` on an open one; the floor is the ±1 walk.

## Random-walk MH only

`DiagonalCovarianceAdaptation`: `cov_floor` `1e-8`, `cov_min_samples` `10`, `cov_adapt_n0` `5.0`,
`cov_adapt_kappa` `0.75`.

## Initialization

Inert unless `sampler.initialize()` is called. **On a factory spec these are not
`algo_kwargs`**: set them through `spec.position_init_params` / `spec.step_size_init_params`
(the names in brackets), and the factory refuses the raw keys below. They are the kwargs for a
hand-built sampler.

`UniformInit`: `init_radius` `2.0` (`radius`), `init_max_tries` `100` (`max_tries`).
`PathfinderInit`: `init_radius`, `init_max_tries` (the start box, as above);
`init_pathfinder_paths` `1` (`num_paths`; the factory sets 1 for `"pathfinder"`, 20 for
`"multipath"`), `init_pathfinder_resample` `100` (`resample`), and `init_pathfinder_<option>` for
`history` `6`, `max_iters` `1000`, `rel_tol` `1e-13`, `elbo_draws` `5`, `draws` `100`, `c1`
`1e-4`, `c2` `0.9`, `max_halvings` `30`, `patience` `None` (the same names in brackets).
`ADVIInit`: `init_radius`, `init_max_tries` (the start box, as above), and `init_advi_<option>`
for `elbo_draws` `5`, `learning_rate` `1e-3`, `b1` `0.9`, `b2` `0.999`, `eps` `1e-8`, `max_iters`
`10000`, `patience` `2000`, `draws` `100`, `lr_schedule` `"constant"` (or `"power"`: `lr_tau` `100`,
`lr_power` `0.5`; `"cosine"` over `max_iters`: `lr_final` `1e-2`), `init_log_sd` `0` (the same names
in brackets).
`DADVIInit`: `init_radius`, `init_max_tries` (the start box, as above), and `init_dadvi_<option>`
for `elbo_draws` `5` (at least 2), `standardize` `False`, `covariance` `"lr"` (or `"lr_lbfgs"`, `"diag"`),
`history` `6`, `max_iters` `None` (1000 under trust_ncg, 5000 under L-BFGS), `rel_tol` `1e-9`, `c1` `1e-4`, `c2` `0.9`, `max_halvings` `30`,
`draws` `100`, `lr_max_gb` `1.0` (the exact Hessian's memory budget in GiB, about n = 2364 in
float64; above it `"lr"` uses `"lr_lbfgs"`; `None`, no cap), `init_log_sd` `0` (the start's log
scale), `optimizer` `"trust_ncg"` (SciPy's trust-region Newton-CG, or `"lbfgs"`) with
`initial_trust_radius` `1`, `max_trust_radius` `1000`, `trust_eta` `0.15`, `gtol` `1e-4`,
`cg_max_iters` `None` (`2n`), `secant` `None` (the `"lr_lbfgs"` read-out's pairs: `"cg"`, `cg_pairs`
`200` exact pairs from CG at the fit, under trust_ncg; `"steps"`, the fit's own, under L-BFGS) (`c1`,
`c2`, `max_halvings` are L-BFGS's only) (the same names in
brackets). The exact Hessian is formed only for a converged fit. `lr_solver` `"dense"` (or
`"krylov"`, or `"auto"`: dense within `lr_max_gb`, else `"krylov"`) draws `"lr"` exactly without
forming the Hessian (read-out `"lr_krylov"`, by CG in bounded memory; no `log_q`), with
`krylov_tol` `1e-3`, `krylov_max_iters` `1000` and `krylov_draws` `8` (each draw costs about 2k
Hessian-vector products). `init_dadvi_restarts` `1`
(`restarts`): fit from that many `U(-radius, radius)` starts against the same fixed draws and
start from the best objective's fit (costs all of them).
`PathfinderInit`, `ADVIInit`, `DADVIInit`: `init_components` `None` (`components`): the
log-density components the fit's target sums (e.g. a model's prior alone, if it is split into a
prior and a likelihood); `None`, all. The start must still be finite under the full target. The
counterpart of parallel tempering's `tempered`.
`StepSizeLineSearch`: `step_size` `0.5` (the start; `spec.step_size`), `init_target_accept` `0.9`
(`target_accept`), `init_step_size_min` `1e-6` (`step_size_min`), `init_step_size_max_halvings`
`60` (`max_halvings`).

Every sampler: `init_fixed` `None` --- the parameters (continuous or discrete) whose supplied start
`initialize()` keeps; `None` means the keys of a dict `init_position`, or nothing for an array. The
factory sets it from `build(init=...)`. Gibbs sweep: `init_labels` `True` --- draw the starting
labels in `initialize()`; the factory sets it to `spec.position_init is not None`.

---

Shared constants: `DEFAULT_KAPPA = 0.75` and `DEFAULT_N0 = 5.0`
(`mimcs/adaptation/_stochastic.py`), `DEFAULT_L2 = 1e-2` (`_logistic.py`),
`DEFAULT_DIVERGENCE_THRESHOLD = 1000.0` (`hmc/nuts.py`), `OPTIMAL_SWAP_ACCEPT = 0.234`
(`pt/ladder.py`).
