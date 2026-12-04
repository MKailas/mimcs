# mimcs: Sampler factory

A user-facing front door for *constructing samplers*. Today a sampler is assembled by hand —
pick a base algorithm, a kinetic, an integrator, and a stack of adaptation mixins, then wire
them together (see the builders in `mimcs/testing/runner.py`). The sampler factory turns that
into one call:

```python
sampler = make_sampler(model)                 # a sensible default
sampler = make_sampler(model, earlier_output)  # tailored to that distribution
```

and — crucially — exposes everything in between so an advanced user can inspect and override
individual choices instead of accepting the automatic ones. This document specifies the
interface and the stage-1 implementation. It builds directly on the
[HMC](06_hamiltonian_monte_carlo.md) and [Riemannian HMC](07_riemannian_hmc.md) machinery and
targets the [`Model`](05_model_interface.md) backend.

## Goals and framing

The factory has two jobs, in priority order:

1. **Get the interface right.** It is meant to be *the* primary way users (and we ourselves,
   while building test problems and doing adaptation research) reach for a sampler. The shape
   of the call, and the object a user manipulates to customize a sampler, are the part that is
   expensive to change later — so they are the part to design carefully now.
2. **Choose well, heuristically.** Given earlier sampling results, pick a sampler likely to do
   well on that distribution. The heuristics are a deliberately open-ended *grab-bag* — they
   will grow over time and are individually replaceable. The interface is designed so they can
   be added, reordered, and overridden without disturbing anything else.

Because (2) is open-ended, the design is **staged**: a stage-1 skeleton (this document's main
subject) that nails the interface and ships one real heuristic, built so later stages slot in
without an interface change. Later-stage features are flagged **[stage 2+]** and gathered in
[Staging plan](#staging-plan).

## What the factory produces (the backend contract)

The factory's only job is to produce an instantiated sampler — the same kind of object the
`runner.py` builders produce today. Every existing builder follows one assembly pattern:

```python
Cls       = make_sampler_class(*adaptation_mixins, BaseAlgorithm)  # mimcs/samplers/base.py
kinetic   = ...                          # a KineticHamiltonian (mimcs/hmc/hamiltonians.py)
potentials = default_potentials(model)    # mimcs/hmc/samplers.py
integrator = leapfrog(potentials, kinetic)
sampler    = Cls(model, init_position, seed=seed,
                 kinetic=kinetic, potentials=potentials, integrator=integrator,
                 step_size=..., **algo_kwargs)
```

The factory is, at heart, a structured way to *decide the blanks in that template* and then
fill them in. Two facts about the backend shape the design:

- **The `Model` is required to build anything.** It supplies the coordinate dimension and
  per-parameter coordinate blocks (`model.parameters`, `model.coord_block(name)`,
  `model.coord_dim`, `model.ambient_dim`), the potentials (`default_potentials(model)`), and
  the natural default initial position (`np.zeros(model.ambient_dim)`). So the model is a
  **required first argument**, never inferred.
- **`BaseHMC` holds a single `kinetic`.** Block-wise kinetics (different kinetic per
  coordinate block) are therefore realized **[stage 2+]** by a *composite* kinetic that itself
  implements the `KineticHamiltonian` interface and dispatches to per-block sub-kinetics —
  *not* by rewriting `BaseHMC`. The interface models blocks from the start (below) so this is
  a drop-in, not a redesign.

## The call

```python
make_sampler(model, *results, seed=0, init=None, buffer_size=None, recompute_gradients=True,
             blocks=None, param_budget_mult=None, param_budget_add=None, include_bare=None) -> sampler
```

`*results` is *earlier sampling results*, and flexibility here is a first-class requirement.
It accepts, in any combination:

- nothing — return a reasonable default sampler;
- raw posterior **samples** (an `np.ndarray` of shape `(n, ambient_dim)` — the factory works
  in the flat layout, so it reads `get_samples_flat()`, not the by-name `get_samples()`);
- a **`SamplerOutput`** (`mimcs/testing/runner.py`) — samples plus diagnostics;
- a **live sampler** (a `BaseSampler` instance) — samples and diagnostics, plus the coordinates
  (recomputed) and scores (saved by the sampler, or recomputed) of its draws, so a prior run
  can drive the metric-regression rule;
- an explicit **bundle** — a `(samples, coordinates, gradients)` tuple or a dict of those —
  for callers who computed them outside a `mimcs` run.

`make_sampler` is a thin convenience wrapper over the two-stage pipeline that does the real
work, which is also exposed:

```python
spec    = analyze(model, *results)   # -> SamplerSpec  (a mutable prototype)
sampler = spec.build(seed=0, init=None, buffer_size=None)
```

`make_sampler(model, *results)` is exactly `analyze(model, *results).build(...)`. The point of
splitting them is the middle object.

## The pipeline

```
*results ──▶ Evidence ──▶ analyze ──▶ SamplerSpec ──▶ .build() ──▶ sampler
           (normalize)   (heuristics)  (prototype)    (lower)
```

Three layers, each independently usable and testable.

### 1. `Evidence` — normalize the heterogeneous input

The "flexibility is key" requirement is made concrete by funnelling every accepted input form
into one container by `isinstance`-dispatch:

| Input form | Populates |
|---|---|
| *(none)* | empty `Evidence` |
| `np.ndarray` | `samples` |
| `SamplerOutput` | `samples`; `diagnostics` (`accept_rate`, `ess`, `warmup_step_sizes`) |
| `BaseSampler` (live) | `samples` (`get_samples_flat()`); `coordinates` recomputed from the ambient samples (cheap **per row**; the whole `(n, coord_dim)` map is chunked, see below); `gradients` from the sampler's **saved** scores (`get_gradients()`, on by default), else recomputed (a chunked gradient pass, unless `recompute_gradients=False`) — so a prior run drives the metric-regression rule; `diagnostics` (`acceptance_rate()`, `warmup_step_sizes()`, and for NUTS `divergence_count()` / `divergence_rate()` / `mean_tree_depth()`); **validates `sampler.summary_model` matches `model`** |
| `(samples, coordinates, gradients[, discrete])` tuple / dict | the named fields (a 3-tuple still means what it did) |

```python
@dataclass
class Evidence:
    samples: np.ndarray | None = None       # (n, ambient_dim)
    coordinates: np.ndarray | None = None    # (n, coord_dim)
    gradients: np.ndarray | None = None      # (n, coord_dim) — per-iteration score
    discrete: np.ndarray | None = None       # (n, discrete_dim) — integer labels (doc 14)
    diagnostics: Diagnostics | None = None

@dataclass
class Diagnostics:
    divergence_count: int | None = None
    divergence_rate: float | None = None
    mean_tree_depth: float | None = None
    accept_rate: float | None = None
    ess: np.ndarray | None = None
    warmup_step_sizes: np.ndarray | None = None
```

Any field may be `None`; heuristics check for what they need and otherwise fall through.
Multiple results merge into one `Evidence` (e.g. several chains' samples concatenated).

The guard reads **`summary_model`, not `model`** — the model the *retained* draws belong to. They
are the same object for an ordinary sampler and differ for one that narrows what it keeps:
parallel tempering runs on the `K`-fold product but retains the cold chain (doc 13,
`ProductSpaceMixin`), whose `get_samples_flat` / `get_discrete_flat` / `get_gradients` are all
already narrowed. Reading `model` here compared the *product* dimensions against the base model's
and refused every tempered run as a different target, `K` times too wide — so a PT pilot could not
drive a second round at all. The narrowed accessors mean nothing else in the path changed.

### 2. `SamplerSpec` — the inspectable, mutable prototype

This is the object the user described wanting: it *carries all the information needed to make a
sampler*, and its attributes can be examined and changed before the sampler is instantiated —
**not** a `make_sampler(model, *results, **kwargs)` where keyword soup carries the complexity.

```python
@dataclass
class SamplerSpec:
    base: str = "nuts"                  # "nuts" | "hmc" | "randomized_hmc" | "static" (the
                                        # discrete-only base; doc 14), the first three each with a
                                        # parallel-tempered counterpart "pt_nuts" | "pt_hmc" |
                                        # "pt_randomized_hmc" (doc 13). No rule selects one yet
                                        # -- tempering is an explicit choice.
    tempering_params: dict = ...        # ladder options for a "pt_" base: n_temperatures,
                                        # betas / beta_min, tempered, adapt_ladder, ...
    blocks: list[BlockSpec] = ...       # one or more coordinate blocks (see below)
    integrator: str = "leapfrog"        # "leapfrog" | "multirate" | "line_search"
                                        # | "markovian_line_search"
    integrator_params: dict = ...       # the integrator's own options -- NOT algo_kwargs,
                                        # which is splatted into the sampler constructor
    step_size: float = 0.5
    adapt_step_size: bool = True        # Robbins–Monro
    mass_adapt: str | None = "score"    # which mass adaptation fits the quadratic blocks:
                                        # "score" (default) | "geometric" | "covariance"
                                        # | None (identity)
    centering: bool = False             # RobustCenteringAdaptation (opt-in, off by default)
    position_init: str | None = "uniform"   # initialize()'s position initializer: "uniform"
                                        # (UniformInit) | "pathfinder" | "multipath"
                                        # (PathfinderInit) | "advi" (ADVIInit) | "dadvi"
                                        # (DADVIInit) | None (keep
                                        # the built start); one
                                        # slot, so Pathfinder cannot stack on "uniform"
    position_init_params: dict = ...    # its options: radius, max_tries (+ Pathfinder's)
    step_size_init: str | None = "line_search"  # initialize()'s step-size initializer
                                        # (StepSizeLineSearch) | None; independent of the above
    step_size_init_params: dict = ...   # its options: target_accept, step_size_min, max_halvings
    terminate: str | None = "classifier"  # end warmup on a mixing criterion (doc 10):
                                        # "classifier" (default) | "rhat" | None (off)
    discrete: list[DiscreteSpec] = []        # one per int parameter: its update method (doc 14)
                                             # ... the field below was replaced by that list
                                        # integer parameters: "marginal" (default) | None (the
                                        # uniform placeholder). The *sweep* is not optional.
    algo_kwargs: dict = ...             # n_leapfrog, max_tree_depth, max_warmup, ...
    rationale: list[str] = ...          # human-readable: which heuristic set what, and why

@dataclass
class BlockSpec:
    names: list[str]                    # parameter names in this block
    coord_slices: list                  # list of (start, stop) slices, possibly non-contiguous
    kind: str = "diagonal"             # "diagonal" | "dense" | "lowrank" | "learned_metric"
                                       # | "riemannian" | [stage 2+] "relativistic"
    params: dict = ...                  # kind-specific: init_mass; metric/metric_init; [stage 2+] light_speed
```

The single most important structural decision: **the coordinate space is always modelled as a
list of `BlockSpec`** — even the default is *one* block spanning the whole space. Block-wise
kinetics then become "more than one block" rather than a different code path, and nothing about
the interface changes when they arrive **[stage 2+]**.

A `BlockSpec.kind` maps to a concrete kinetic and its `mass_mode`:

| `kind` | kinetic | `mass_mode` | mass adaptation |
|---|---|---|---|
| `diagonal` | `DiagonalQuadraticKinetic` (over the block's slice) | `"diagonal"` | per `mass_adapt`† |
| `dense` | `DenseQuadraticKinetic` (over the block's slice) | `"dense"` | per `mass_adapt`† |
| `lowrank` | `LowRankQuadraticKinetic` (diagonal-whitened rank-J, `params["rank"]`) | `None` | `LowRankAdaptation` |
| `relativistic` **[stage 2+]** | `RelativisticKinetic` | `None` | `RelativisticMassAdaptation` |
| `learned_metric` | `LearnedDiagonalBlock` (mini-language `params["metric"]`) | `None` | `MetricAdaptation` |
| `riemannian` | `RiemannianKinetic` (implicit; given `params["metric"]`, else the clamped block Hessian) | `None` | `HessianSoftnessAdaptation` (Hessian metric only) |

† Only the two quadratic kinds. `mass_adapt` does **not** choose the adaptation of `lowrank`,
`relativistic`, `learned_metric` or `riemannian` blocks, whose adaptations filter on
`mass_mode is None`; only `"geometric"` reaches them, by setting the `mass_target` the `lowrank`
and `learned_metric` adaptations read.

A `riemannian` block (doc 07, variant 1) may fuse any parameters, contiguous or not --- unlike
`learned_metric`, whose regression works on one contiguous parameter --- and its metric may depend on
the block's own coordinates, at the price of two implicit solves per step and, for the default
Hessian metric, `O(k)` Hessian-vector products per metric evaluation. No rule selects it yet: it is
a hand-set kind for a small block (typically a model's hyperparameters). `build` creates the
potentials before the kinetics so a Hessian metric can differentiate them, validates the block's
`params` (an unknown key, or a Hessian-only key beside a given metric, raises; a given metric is
evaluated once for shape and positive-definiteness), and warns under the
multi-rate integrator (the whole-target Hessian would be paid in every inner sub-step).

Each block is one slice-aware kinetic in `BaseHMC`'s kinetics list (doc 06); the chosen mass
adaptation is list-aware and fits every diagonal/dense block over that block's own coordinate
slice. **`spec.mass_adapt`** selects it: `"score"` (default — `ScoreMassAdaptation`, SGD on a KL
objective against the score covariance, writing from the first warmup step), `"covariance"`
(`MassMatrixAdaptation`, the standard empirical covariance of the positions), or `None` (identity
mass, no adaptation — the kinetic's own `initial_mass_params` still populate `ham_params`, so the
sampler is a fixed-metric one rather than broken), or `"geometric"` (below). They share the block
filter `mass_mode in ("diagonal", "dense")`, so the choice is a swap and never a stack.

`"geometric"` stays **opt-in**. It beat the score on most targets measured (kilpisjarvi pilot
~750×, irt_2pl stage 2 1.9× over 16 seeds), but the factory's *selection* rules — the mass mode,
the low-rank rank, the learned-metric regression — still read the score covariance of the evidence,
and a block chosen that way can fit the geometric target badly: on hmm_gaussian the stage-2
low-rank block diverged (99 median divergences, 0.35× ESS/grad). Making the selection read the
geometric target means interpreting the evidence's autocorrelations, which belong to whatever
sampler produced it; that is factory work of its own.

**The geometric target** (`"geometric"` = `ScoreMassAdaptation` under `mass_target="geometric"`,
which `LowRankAdaptation` reads too). The score covariance `F` targets conditionals, but a region of
high curvature dominates it — a funnel's neck. Seyboldt's `nutpie` minimises the Fisher divergence
`tr(M⁻¹F) + tr(M C)`, whose minimiser is the geometric mean `M = C⁻¹ # F`, balancing neck and
mouth; but the draws' covariance `C` is marginal and on a multimodal target measures the distance
between modes, which is parallel tempering's job. The geometric target replaces `C` by the spread of
the kernel's own moves, `S = E[ΔΔᵀ]/2` with `Δ = x_t − x_{t−1}`. For a stationary reversible chain
`S = Σ − Γ₁` (covariance minus lag-1 autocovariance): `Σ` for independent draws, the within-mode
covariance when mode switches are rare. The SGD is the score mass's with the log-det barrier
replaced by `ΔᵀMΔ/2`; its fixed point is `M = S⁻¹ # F` exactly (checked against `sqrtm` on
non-commuting synthetic streams). Consequences:

* **Lag-1 correlation stiffens slow coordinates** by `1/√(1−ρ₁)`. The feedback this creates is a
  contraction (slope ½ on the log scale, from the geometric mean's square root); a spread-only fit
  would be a neutral ratchet. `geometric_lag = k` sums the last `k` lag-1 moves instead
  (`x_t − x_{t−k}` on one chain, `Σ − Γ_k`), cutting the stiffening to `√(1−ρᵏ)`. The default
  `k = 4` is a compromise between the two failure directions: lag 1 lost 1.15–1.7× to lag 4 on the
  logistic spike-and-slab regression (a slow coordinate stiffened), while the marginal spread
  (`k → ∞`) lost 2–3× under PT on the continuous one (the between-mode distance read as width);
  lag 4 kept 2.1× over the marginal there. No rule picks `k` from evidence: the evidence's
  autocorrelations belong to whatever sampler produced it, not to the one being built. Under parallel
  tempering each rung sums its own *pre-swap* moves, i.e. its displacement with the swap jumps
  subtracted, so the between-mode exclusion holds for any `k`; only a mode switch the kernel itself
  makes within `k` steps enters. The study behind it: `tests/experiments/writeups/geometric_mass.md`.
* **Dense blocks step multiplicatively in the whitened frame** (`S ← S expm(−lr X/4)`,
  `X = vvᵀ − wwᵀ`, rank 2, `O(d²)`). Euclidean SGD on `chol(M)` is not scale-invariant, and the
  spread term's gradient grows with the target's scale: it ran the factor non-PD on a Gaussian with
  scales 0.1–10. `score_mass_dense_step="multiplicative"` gives the score target the same step.
  The kinetic's `chol(M⁻¹)` is taken from `S` by QR, never by forming `S Sᵀ`, which squares the
  condition number (kilpisjarvi's transient reached `cond(S) ~ 1e11`): `K = chol(M)` is the `Rᵀ`
  of a QR of `Sᵀ`, and `chol(M⁻¹)` the `Rᵀ` of a QR of `K⁻¹` (one triangular solve). The score
  path's Cholesky step forms its factor the same way; `chol(inv(K Kᵀ))` stops being PD from
  `cond(K) ~ 1e5` and raised `LinAlgError` in a dense block's early transient under PT (10/16
  runs of a 48-d Gaussian). That transient is a separate, open problem: the hottest rung can stay
  mis-adapted and diverge (6/16; `TODO.md`).
* **A trust region of 1 nat per step** (`_geometric.MAX_LOG_STEP`, per coordinate or per
  eigen-direction) sits on top of the adaptive clip. Through a far-from-mode transient nearly
  every step is clipped, so the clip threshold climbs (to e^8.8 on kilpisjarvi). Unlike the score
  gradient, which is bounded above and shrinks as the dense factor grows, the geometric gradient
  has no brake of its own: single steps of ±30 nats oscillated the factor into singularity. The
  region binds through the transient and its recovery, and not at stationarity.
* **Low-rank**: `D` follows the geometric mean, and each `gamma_j` is the one-dimensional geometric
  mean `√(λ_j/λᐞ_j) − 1` along the tracked direction (an auxiliary tracker stream). `gamma = λ − 1`
  would be wrong: on the funnel's `x` block the geometric-`D`-whitened score is isotropic but
  large, and `J` arbitrary directions would be stiffened back to the score's scale.
* **Learned metrics** follow the same target, with their own lag, `metric_geometric_lag = 1`. The
  window keeps start *coordinates*, so a position-dependent `M(q)` can evaluate the spread term at
  the newest coordinate (`geometric_metric_point="new"`, the default) or half at each end
  (`"split"`): `½ Σ_d (g_d²/M_d(q) + u_d²/c · ½(M_d(q_new) + M_d(q_old)))`. On a stationary
  reversible chain the two have the same expected loss; measured, `"new"` was level on the funnel
  and 1.1–1.2× better on irt_2pl stage 2. The fixed point is the conditional geometric mean while
  the dependency coordinates move little within the window, and it blends toward the marginal
  spread when they decorrelate within it --- the funnel's slope flattened to −0.73 at `k = 16` ---
  which is why a learned metric keeps `k = 1`. A shaped metric's `A` is fitted
  on the `D`-whitened score and the spread whitened by `√(½(D_new + D_old))`. The same 1-nat trust
  region bounds the change in `log M`.
* **The move** is read as the kernel's input against its output (captured in `_preprocess_hooks`,
  read before any other postprocess hook). Under parallel tempering it is each rung's own move with
  the swap undone (doc 13), so a replica exchange is never read as spread.

Three things about `"covariance"` that the field's comment also records: it is a **partial** swap
(a mixed partition runs it beside the score-driven `LowRankAdaptation`/`MetricAdaptation`); it
writes **nothing** for the first `mass_min_samples` (50) draws, so a warmup shorter than that
silently leaves the mass at identity — safe at the default `min_warmup` of 500, a trap below it;
and its Robbins–Monro covariance is itself a gain-weighted average of the draws, so the shared
`mass_ema` smoothing (off by default here; the same keys and meaning for every mass adaptation —
`docs/reference/algo_kwargs.md`, "Mass averaging") averages it a second time.

Note also that the `mass_mode_rule` picks each block's *kind* from the score covariance's
spectrum. Under `"covariance"` the storage is therefore still chosen from scores while the mass
fitted into it comes from positions; for a Gaussian the two agree, but the rule is no longer a
statement about the estimator that will run.

**The default spec** (empty `Evidence`, before rules run) is `base="nuts"`, one whole-space
block, `adapt_step_size=True`, `terminate="classifier"`, and `centering=False`; the block-partition
rule then sets the actual blocks, and `build` composes **`ClassifierTermination` + NUTS + the
per-block kinetics + `ScoreMassAdaptation` + `RobbinsMonroStepSize`**.

**Centering is opt-in** (`centering=False` by default). `RobustCenteringAdaptation` acts only on
`centered=True` parameters (which the DSL emits only when a `ModelSpec` asks for it, doc 08, so
it is a no-op on a compiled model unless one did), and where it *does* act — a model built with
centered charts — it was measured to badly
destabilize a fragile far-from-mode adaptation (the stiff `poissonrandom` mu*=10: split-R̂ ~1.5→2.5,
median ESS/n ~1.0→0.15, Stein-flagged features ~3→62 of 102) while only matching the plain default
on an easy correlated Gaussian. Two sample-driven adaptations (centering's median/MAD standardization
and the score mass) co-adapting on a moving far-from-mode chain fight each other. It is therefore
kept off pending the mass-matrix work; enable per-spec with `centering=True`.

**Warmup termination** (doc 10) is on by default. `terminate` selects the criterion —
`"classifier"` (a logistic regression on the draws' features; the default, still under study),
`"rhat"` (`GelmanRubinTermination`, max split-R̂ < 1.01), or `None` to disable. `build` prepends the
chosen mixin *outermost*, since it only observes the drawn sample after every adaptation has run.
With a criterion, `warmup(n)`'s `n` is an upper bound and `warmup()` (no `n`) runs to the criterion
or the mixin's `max_warmup`; the criterion's knobs (`max_warmup`, `accuracy_threshold`,
`rhat_threshold`, `min_warmup`, `check_every`, ...) pass through `algo_kwargs`. The mixin draws no
RNG, so a `warmup(n)` that does *not* trigger an early stop is bit-identical to `terminate=None`.

### 3. `analyze` and `build`

**`analyze(model, *results) -> SamplerSpec`** starts from the default spec for `model` and lets
the **heuristic rules** revise it. Rules do *not* mutate the spec directly; each one reads what
it needs from `evidence` (falling through if absent) and emits zero or more **weighted
proposals**:

```python
def rule(spec: SamplerSpec, evidence: Evidence, model: Model) -> list[Proposal]: ...

@dataclass
class Proposal:
    slot: str       # the decision being made, e.g. "blocks[0].kind", "base", "step_size"
    value: object   # the proposed value for that slot
    weight: float   # the rule's confidence in this proposal (higher wins)
    reason: str     # human-readable justification
    rule: str = ""  # rule name (filled in by the registry)
```

An **arbiter** then resolves the proposals into the spec (next section). Rules are small,
side-effect-free, and individually unit-testable — this *is* the grab-bag, now expressed as a
set of independent voters rather than an order-sensitive mutation chain. The registry is the
only thing that grows as heuristics accumulate.

#### Conflicting heuristics: weighted arbitration

Different rules will disagree — the dimension rule may want a `diagonal` block while a
covariance or regression rule wants `dense`; a divergence rule may want `relativistic` where
another wants `dense`. Resolution is explicit and does not depend on rule order:

- Proposals are grouped by `slot`. For each slot, the **highest-weight proposal wins** and its
  value is written into the spec. The spec's default value is the baseline (weight 0), so any
  proposal with positive weight overrides it.
- **Weight is per-proposal, not per-rule** — a rule expresses graded confidence per situation
  (e.g. the dimension rule is near-certain about `diagonal` in 10 000-d but only mildly
  confident about `dense` near the threshold; a covariance check emits a high weight for
  `dense` only when off-diagonal mass is large). This is what lets weak, situational signals
  yield to strong ones automatically.
- Ties break **deterministically** by registration order, so `analyze` is reproducible.
- **Every proposal — winners and the losers it beat — is recorded in `spec.rationale`**, so the
  user can see not just what was chosen but what competed and why, and override accordingly.

For the categorical decisions that dominate (`kind`, `base`) arbitration is a choice, not a
blend. Slot-specific **combiners** — e.g. blending a covariance-derived and a regression-derived
`init_mass` rather than picking one — are a deliberate **[stage 2+]** extension point: the
arbiter dispatches per slot, defaulting to argmax-weight, and a numeric slot can later register
a combiner. User customization stays a separate, always-final step: after `analyze` returns, the
user mutates the resulting `SamplerSpec` directly, which by construction overrides any
heuristic outcome.

**`SamplerSpec.build(seed, init, buffer_size) -> sampler`** lowers the spec onto the backend template:

1. assemble the mixin tuple (MRO order: the `terminate` mixin outermost if any, then
   `RobbinsMonroStepSize`, `ScoreMassAdaptation`, `RobustCenteringAdaptation`, subject to
   `terminate`/`adapt_step_size`/`centering`, then the step-size and position initializers named
   by `step_size_init` / `position_init`), and `Cls = make_sampler_class(*mixins, BASE[spec.base])`;
2. build **one kinetic per block** — `DiagonalQuadraticKinetic` / `DenseQuadraticKinetic` over
   the block's coordinate slice, id-keyed by the block's parameter names — giving a
   `kinetics` list (one element for a single whole-space block);
3. `potentials = default_potentials(model)`; the integrator comes from the `_INTEGRATOR` dispatch
   on `spec.integrator` (`"multirate"` splits the potentials by `Model.cheap_components`; the two
   line-search variants wrap a *base* integrator named by `integrator_params["base"]`, which may
   itself be `"multirate"`). It is built **before** the mixin list, because the step-size mixin
   depends on it: a proxy-emitting integrator gets `LineSearchStepSizeAdaptation` *in place of*
   `RobbinsMonroStepSize` (it subclasses it, so listing both is an MRO error). The default
   `"leapfrog"` is the unified leapfrog over the kinetics list (doc 06);
4. instantiate `Cls(model, init_position, seed=seed, kinetics=, potentials=, integrator=,
   step_size=spec.step_size, init_fixed=, init_labels=, **spec.algo_kwargs)`. The start is
   `init` for what it names --- a partial `{name: value}` dict, or a flat array naming every
   continuous parameter --- and the last row of `evidence.samples` (else the model's default
   point) for the rest, completed and support-checked by `Model.complete_sample`. The names `init`
   supplied become `init_fixed`, which `initialize()` keeps (doc 02); `init_labels` is
   `position_init is not None`, so turning the position initializer off leaves the labels too.

**Initialization is two slots, not one switch.** `initialize()` used to be all-or-nothing: it
always redrew the whole position, discarding a supplied or warm-started one, and it was the only
way to get the step-size line search. Both studies that motivated looking at this (cscm, and
bci_lgcp_ss, where 12/12 seed failures became 12/12 healthy runs from a prior-centred start) needed
a start the user chose *and* the line search, and the bci harness had to monkeypatch
`UniformInit` to get it. So the position and the step size are separate slots, each with a params
dict validated like `integrator_params` (unknown keys raise; the old `init_*` `algo_kwargs` keys
raise with a pointer to the new home). Pathfinder is a `position_init` value (`"pathfinder"`,
single-path; `"multipath"`, 20 paths + PSIS resampling; one mixin, `PathfinderInit`): it replaces
the uniform draw rather than stacking on it, keeps the step-size slot, and optimizes over the free
parameters only, around the fixed ones (doc 02). Mean-field ADVI is a third value (`"advi"`, `ADVIInit`), and
fixed-draw mean-field VI by L-BFGS a fourth (`"dadvi"`, `DADVIInit`), on the same target and from
the same start. All are refused on a static base, which has no
continuous coordinate; the default stays `"uniform"` until the local study says otherwise. **`warm_start_init_rule`** (structural, weight 0.8) sets
`position_init = None` whenever the evidence has draws: `build` already starts at the last one,
and redrawing it from `U(-2, 2)` would discard a point a chain reached for a worse one, so
`initialize()` is now the right call in every round.

The override seam falls out for free:

```python
spec = analyze(model, output)
spec.blocks[0].kind = "dense"      # force a dense mass matrix
spec.base = "hmc"; spec.algo_kwargs["n_leapfrog"] = 32
sampler = spec.build()
```

## Heuristic rules

### Block partition from `model.parameters` (the structural rule)

The main structural rule proposes the whole `blocks` slot from the model's parameter list,
now that `BaseHMC` holds a **list of kinetics** (doc 06) — a block-diagonal mass is just
several `Diagonal`/`Dense` kinetics, adapted per-block by the list-aware `ScoreMassAdaptation`.
Each block's coordinates are a **list of slices** (`BlockSpec.coord_slices`), possibly
**non-contiguous**, so a block can fuse parameters that are scattered across the coordinate
vector; a kinetic gathers/scatters its block via those slices (doc 06). With `FUSE_MIN_DIM = 20`,
`DENSE_MAX_DIM = 50`:

- a parameter of dimension in `(50, LOWRANK_MAX_DIM]` (`LOWRANK_MAX_DIM = 1000`) → its own
  **low-rank** block (`lowrank_block_rule`, a refinement rule; a diagonal scale plus `J = 8`
  learned correlation directions — cheaper than dense, better than diagonal); above
  `LOWRANK_MAX_DIM` it stays **diagonal**. *(The threshold and rank are placeholders pending
  evidence.)*
- a parameter of dimension in `(20, 50]` → its own **dense** block (already dense-worthy, no
  fusion);
- the low-dimensional (`≤ 20`) parameters → **fused** — in declaration order but regardless of
  coordinate adjacency — into **dense** blocks, each **capped at `20`**: a parameter joins the
  current block only if it fits within the cap, else the block is flushed and a new one begun
  (adjacent slices coalesce; scattered ones stay a multi-slice block).

The rationale is hierarchical models: the correlations that matter most for a mass matrix are
among the naturally few high-level parameters, which are often declared *separately* (a mean
and a variance parameter, possibly with lower-level parameters between them in the coordinate
vector) and so are individually low-dimensional — fusing them into a dense block captures those
cross-parameter correlations even when the parameters are not adjacent, while high-dimensional
parameters stay diagonal. (Sample-based per-block refinement — e.g. downgrading a dense block to
diagonal when the draws show no correlation — is a natural future addition.)

The fusion is **capped**, not grown just past the threshold, because a fused *multi*-parameter
block is permanently ineligible for a **learned metric** (`learned_metric_rule` fits only
single-parameter blocks). Growing a block past the cap can swallow a whole vector parameter — a
20-dim `a` glued onto two scalars becomes a 22-dim block — which can then never receive the
position-dependent (funnel-whitening) metric it needs. Empirically that metric is decisive: on the
2PL IRT posterior (`tests/problems/irt_2pl`, three hierarchical funnels) giving each vector its own
`Exp("sigma") + Exp()` metric took split-R̂ from ~2.4 to ~1.005, cut Stein-flagged features from
~48/288 to ~17 (≈ the 5% null), and lifted median ESS/n ~40× over the constant-mass default. Capping
trades a little cross-parameter correlation for keeping such parameters eligible — a worthwhile
trade on the funnels where it matters.

#### The caller's override

Size is a proxy, and on some models it groups badly: on the `hmm_gaussian` HMM
(`tests/problems/hmm_gaussian`) all four parameters — `pi1`, `A`, `mu`, `sigma` — are individually
small and fuse into one 14-d dense block, which rules out a learned metric for any of them. So
`analyze(model, blocks=[...])` (forwarded by `make_sampler`) lets the caller state the grouping
directly: each entry is a group of parameter names becoming one block, with a bare string as
shorthand for a one-name group.

Three properties make it an override rather than a replacement:

- **It is partial by default.** Parameters the caller does not name are partitioned by the rule
  above, running on exactly those parameters — naming part of a model is the normal case.
- **It fixes the grouping only.** The refinement rules still run on the result, so each block's
  kind is still chosen from the evidence. That is the point: splitting a fused block is precisely
  what makes a single parameter *eligible* for `learned_metric_rule`, which skips anything that is
  not a single contiguous parameter.
- **It is validated up front**, in `analyze` before any rule runs (`normalize_block_override`),
  so an unknown name, a name in two groups, or an empty group is a `ValueError` pointing at the
  call rather than an obscure failure inside arbitration. Groups are sorted into model
  declaration order, because `block.names` drives the coordinate order and the kinetic id — a
  forced block should be indistinguishable from one the rule could have produced.

The override reaches the rule as `spec.block_override`, an *input* to the partition rather than
one of its decisions; with it unset the rule is exactly as described above.

### Metric regression → learned metric (a refinement rule)

`learned_metric_rule` (in `rules.py`; module `factory/regression.py`) uses `evidence.coordinates`
and `evidence.gradients` to decide, per block, whether a *position-dependent* diagonal metric is
warranted. For each single (contiguous) parameter block it enumerates simple mass-matrix
mini-language candidates over the **other** blocks (constant `Exp()` baseline; per-dependency
log-linear `Exp(d)` and bounded `Exp()*Sigmoid(d)`; pairwise additive and joint) — dimension-
aware: only candidates within `20 · block_dim` parameters, capped at 50 regressions, simplest
first. When a dependency **shares the block's dimension**, *sparse* elementwise candidates
(`SpExp(d)`, `Exp()*SpSigmoid(d)`) are added — the bijective row correspondence
common between equal-dimension arrays (a horseshoe's per-element scale), and often the *only*
viable position-dependent form for equal large dimensions, since the dense `Exp(d)` there
(`block_dim·dep_dim` params) blows the budget while the sparse form (`≈ 2·block_dim`) fits.
(Triggering on the total-dimension match alone needs no shape inference: a coincidental match
with incompatible shapes just fits poorly and is AIC-rejected.)

Every position-dependent form is enumerated **twice**: bare (`SpExp(d)`) and with an additive
constant floor (`SpExp(d) + Exp()`), bare first as the cheaper of the pair. Until 2026-08 the
floor was hard-coded onto every candidate, so the simpler form was not merely disfavoured but
*absent from the pool* — the direct reason `reg_horseshoe` selection always returned
`SpExp('lambda') + Exp()`. The floor is a real term on many targets (a hierarchical scale plus a
data-driven likelihood curvature), but where the truth has none it is a spare parameter with
nowhere to go: zeroing it needs its bias to run to `-∞`, which neither a capped L-BFGS nor a
Robbins–Monro warmup reliably reaches, so it inflates the fit exactly where the true metric is
smallest. The AIC arithmetic is a fair fight either way — the pair differs by one bias **per
coordinate**, and the loss is a sum over coordinates, so the floor pays for itself iff it improves
the *per-coordinate* KL loss by more than `1/N` nats — a margin worth holding on to, because it is
what the chunked accumulation below has to stay well clear of. **Sigmoid gates are the exception**
(`INCLUDE_BARE_GATES = False`, 2026-10): `Exp()*Sigmoid(d)` and its sparse and discrete siblings —
and a gate factor multiplying the pass-2 winner — are offered floored only. The bare forms exist
for the pure funnel (a horseshoe prior sampled where the likelihood says nothing), whose metric is
an `Exp`; the gate was meant as the bounded alternative but is bounded only *above*, `log σ(x)`
falling without limit, so bare it extrapolates exactly like a bare `Exp` once the sampler leaves
the pilot's range. Evaluated on a long reference run of the target, cscm's selected bare
`Exp()*Sigmoid('z_country')` for `b` spread its log metric by 1.8 nats against 0.6 on the pilot,
while every floored winner held its range to ~0.1. Each is fitted by minimising
the **batch KL loss** `mean_n ½ Σ_d (log M_d + g²_d/M_d)`
(the same objective `MetricAdaptation` descends online, minimiser `E[g²|q_{-i}]`) with the
**per-coordinate Newton** in `mimcs.optim` (below), and the fits are ranked by **AIC**
(`2k + 2N·mean_loss`). When the best
candidate is genuinely position-dependent and beats the constant baseline by a margin, the block
becomes `learned_metric`, its chosen expression and fitted parameters stashed in `block.params`
(`{"metric": …, "metric_init": …}`) — inspectable and hand-overridable on the spec. `build`
lowers it to a `LearnedDiagonalBlock` and adds `MetricAdaptation` (which partitions the kinetics
with `ScoreMassAdaptation` — learned blocks by `is_learned`, quadratic ones by `mass_mode`).

This is a **refinement** rule: it must read the *already-partitioned* `spec.blocks`, so `analyze`
runs two arbitration passes — the structural `RULES` (partition) first, then the
`REFINEMENT_RULES` against the final partition. It is inert without gradient evidence, so
evidence-free factory calls are unchanged. (AIC is a pragmatic first criterion — goodness-of-fit
vs. parameter count only. A known gap for later: a mass that departs *exponentially* from a good
value costs sampling efficiency exponentially, so a poorly-fit unbounded `Exp("x")` is far
costlier than a bounded gated form with a few more parameters; a cost-aware criterion should
eventually fold that in.)

#### Pooling a weight across the block's coordinates

Each form is also offered with its weights (and biases) **shared** across the block's coordinates —
see `docs/design/07` for the mini-language half. The regression enumerates a short ladder per form,
cheapest first so the `MAX_REGRESSIONS` truncation keeps the pooled ones: everything pooled, then
the weights only, then nothing (the historical pool). `INCLUDE_SHARED_CANDIDATES` restores the
unshared-only pool as a control arm.

**A floor gets its own shared rung.** The ladder applies one pattern to every atom, so a floored
form `f + Exp()` used to have a shared floor only when `f`'s own bias was shared too. A floored form
is now also offered on each per-coordinate rung with just its floor pooled,
`f + Exp(shared_bias=(0,))` (`INCLUDE_SHARED_FLOOR`; off restores the old pool). The floor bounds a
learned metric from below once the sampler leaves the evidence's range, which is out of sample,
where AIC cannot see it; in sample it is a small gain, so at `block_dim` parameters it loses to the
bare form on the count alone. On `bci_lgcp_ss` under parallel tempering (`f_tilde`, 5000
coordinates) the floored `Exp('beta') + Exp()` fitted the evidence as well or better than the bare
`Exp('beta')` yet scored 9841 / 6661 AIC worse against the 10000 charged for its floor; the bare form
won and both runs collapsed (every transition divergent), and round 2 rerun with only the floor
added gave 0 / 8 divergences. Every collapse in that study (3/3) had an unfloored per-coordinate
metric. A shared floor costs 2. `tests/test_metric_sharing.py` pins three directions: a common floor
picks the shared one, floors spread over three decades keep the per-coordinate one, and no floor
keeps the bare form (the shared floor is cheap, not free). The floors of the pass-2 discrete
products (`best * (f + Exp())`) are not laddered and stay per-coordinate.

The budget has an **additive constant**: a candidate may carry `PARAM_BUDGET_MULT · block_dim +
PARAM_BUDGET_ADD` parameters, `ADD = 1` by default. On bci the joint `Exp('beta',
'ls__sigma__beta_0')` spends exactly `20 · 5000` (16 + 3 weights and a bias per coordinate), so
without it the form's floored siblings, shared floor included, were filtered out before fitting,
and it won bare (cappfr seed 0's collapse). A constant rather than an exemption for the floor, so
no candidate is special. No budget is principled, and some model's ideal metric will always need
a few parameters more than any given one allows, so `analyze(..., param_budget_mult=,
param_budget_add=, include_bare=)` sets the pool per call (recorded in `spec.metric_regression`).

The shared-floor rungs are **warm-started from the ladder but never seed it**. They sit between two
historical rungs, and seeding would hand the next rung a different start; for a sigmoid gate, which
is unidentified outside the data, that moved the fit by thousands of AIC on bci's `f_tilde` and
changed which metric was chosen. Adding a candidate must not change any other candidate's fit:
`test_adding_the_shared_floor_rungs_changes_no_other_candidates_fit` pins every old candidate bit
for bit, with the seeding bug as its control. Under the ridge a floored form starts its main term at
half the scale, so where the truth has no floor even a shared floor fits slightly *worse* than the
bare form (the ridge, not the optimiser: the fit converges); that is the price that keeps the
floor from being free.

**The constant baseline gets the ladder too**, and that is load-bearing rather than tidy. It is the
opponent every other candidate is judged against, so leaving it at `block_dim` parameters while its
rivals can pool biases *every* comparison toward the position-dependent forms. Measured on the
discrete control (labels that carry no information): a label-dependent candidate with a strictly
**worse** loss beat a 6-parameter `Exp()` two parameters to six, and cleared
`LEARNED_METRIC_AIC_MARGIN` — the factory would have adopted a metric fitted to pure noise. With
the pooled `Exp(shared_bias=(0,))` in the pool at `k = 1` the baseline wins again.

AIC discriminates rather than simply preferring the cheapest candidate: on evidence whose
per-coordinate slopes genuinely differ the unshared form still wins at `k = 120` over a pooled
`k = 2`, while on a funnel — where `e^{-v}` really is one relation — the pooled form recovers the
ideal with 2 parameters instead of 60. `tests/test_metric_sharing.py` pins both directions.

Ladder **warm starts** (broadcasting a pooled fit up to seed its per-coordinate sibling) are
implemented and off by default (`WARM_START_LADDER`). Measured 2.4x faster at a bit-identical
optimum on an identified block; but the scale-aware cold init starts every weight at zero, which
pins an *unidentifiable* weight direction there, and a warm start does not — a warm-started
`Exp()*Sigmoid('v') + Exp()` on a flat target drifts to `max|θ| = 565` where the cold fit stops at
10.9, and each rung seeds the next. No guard catches it: the loss is lower, AIC charges the same
count, and `fit_is_usable` sees a bounded sigmoid. The fix is to pin the direction — the explicit
ridge in `TODO.md`, kept a separate change so it and sharing are measured apart.

#### Fitting it coordinate by coordinate (`mimcs/optim/newton.py`)

That loss is a **sum over the block's coordinates of independent per-coordinate losses**: every
atom is `link(W[d,:]·f + b_d)` and `Sum`/`Product` are elementwise, so `M_d` depends on row `d` of
every parameter and nothing else. Each coordinate's problem has `p ≲ 21` parameters (the budget is
`20·block_dim + 1`), so the joint fit is `block_dim` small independent problems — which one L-BFGS over
the whole `block_dim·p` vector forces to share one step length and one correction history. The fit
then runs at the pace of its worst coordinate, which is why a production fit so often reached
`max_iter=1000` unconverged.

`separable_newton` gives each coordinate ("lane") its own Newton step, its own Armijo step length
and its own convergence test, and retires a lane that can no longer improve. The per-lane Hessians
come out of the *unchanged* whole-array objective:

> Write the parameters as `(K, p)`. The Hessian is block diagonal with blocks `H_d`, and an HVP
> with a probe that is **1 in slot `a` for every lane** returns, at lane `d`, column `a` of `H_d`.
> So `p` HVPs give every `H_d` — no per-lane loss function and no re-materialising the shared
> dependency data per coordinate. The caller's only change is to return its loss per coordinate
> instead of summed (`regression.row_vec`).

Globalisation is a **modified Newton**: each `H_d` is eigendecomposed and `|eigenvalue|` floored
relative to that lane's own spectral radius, which is positive definite by construction, so the
direction is a descent direction on an indefinite Hessian too and no damping state machine is
needed. Note the consequence: like any Newton method this converges to a *stationary point*, so on
a multi-modal lane it finds the one it is led to — the scale-aware init above is what decides
which.

The solver is **arrow-ready**. A parameter leaf whose lane axis has length 1 is one value shared by
every coordinate (the planned shared-`W` change), which makes the reduced Hessian arrow-structured
and is solved by a Schur complement on the shared corner. The coupling block must be probed from
the **shared** slots: probing a lane slot returns only `Σ_d C[:,d,:]`, which has lost the per-lane
resolution while looking entirely plausible — `tests/test_optim_newton.py` pins both the correct
reconstruction and that wrong one, so the check cannot pass vacuously. With shared parameters
present a lane can no longer step on its own, so the line search and convergence test become
global; `s = 0` is the fast path. The sharing ladder (`INCLUDE_SHARED_CANDIDATES`) uses the arrow
path for every weights-shared candidate, and it is the slow one: each lane's step carries its
response to the shared step, `-H_d⁻¹ C_dᵀ ds`, which a nearly singular `H_d` amplifies, so the one
global step length is cut to suit the worst lanes (full steps on 16 of 130 iterations of a
4351-lane fit). Raising the eigenvalue floor to 1e-3 there made the steps full but under-solved the
soft directions of small blocks, which then met the absolute `gtol` 0.1–0.7 loss units short;
it was measured and rejected.

**Adaptive lane damping** (`lane_damping`, Levenberg–Marquardt) is what replaced it: each lane
block's floored eigenvalues gain `mu · max|lam|`, and the Schur complement is formed from the
damped blocks, with one `mu` (start 1e-3) divided by 4 after a full step and multiplied by 4 after
a cut one. It is heavy exactly while nearly singular lanes are throttling the global step, and
vanishes in the end game, so it keeps the floor's full steps without its under-solved soft
directions. On the 12 slowest weights-shared fits: 0.41x the execution time on the 4351-lane
block, 0.20x on the small ones, against 0.34x for a *fixed* 1e-3 that ended higher on 5 of 8.
Steps taken under escalated damping (`mu` above its start) do not count towards `ftol`'s
patience: they are short because they were damped. Alternating lane and shared half-steps was
the other candidate and lost (block-coordinate zigzag, 5 of 8 fits at the cap). The gain is not
universal: on a synthetic floored fit the damping cost 1.2x the iterations, since every cut step
escalates `mu`, whether or not nearly singular lanes caused it.

**The plateau stop `ftol`.** A lane stops when its gradient max-norm is below `gtol = sqrt(eps)`
*or* its objective has stopped changing: `ftol_patience = 30` consecutive accepted steps, each
lowering it by at most `ftol · max(|f|, 1)` with `ftol = eps / 2` — below a float's spacing, so
"unchanged at the dtype's resolution". With shared parameters it reads the summed objective, as
the line search does. It ends a fit that has hit its float32 resolution with the gradient just
above `gtol` (common on wide blocks, where a shared gradient sums thousands of lanes), and before
it such a fit ran out the cap. It is deliberately not a stop for *slow* fits: fits with shared
parameters crawl along curved valleys at 0–3 ulp of the total per step for 20–40 iterations and
then fall by 0.1–0.2, which no single-step test can tell from a plateau — a one-step test, a
full-step-only test and a predicted-decrease (`½gᵀM⁻¹g`) test all stopped some of them early.
Scored over 588 traced fits, the realised test was safe at a patience of 30 and not at 20.
Both studies are in `writeups/analyze_profile_cscm.md`. `max_iter` is 200.

`METRIC_OPTIMIZER` (and an `optimizer=` kwarg through `select_metric` / `fit_metric_expr`) keeps
the L-BFGS selectable as the control arm and as a fallback.

#### Dense weights on the span of the evidence rows (`SPAN_REDUCE`, on by default)

A dense identity-feature atom reads a dependency `d` only through `W · v_n`. Let `U` (`n × r`) be an
orthonormal basis of the span of the `N` evidence rows `v_n`. Writing `W = α Uᵀ + W_⊥`, the
component `W_⊥` orthogonal to the rows changes no row's metric, and the ridge — anchored at `W = 0`
— pins it at zero. So the penalised optimum is `W = α Uᵀ` **exactly**. `_fit` therefore fits `α`
against `V U` whenever `r < n`, and maps it back before anything else sees the parameters: the
usability check, the kick guard, the spec and the runtime all see the raw full-width `W`, and AIC
charges the original parameter count. Warm starts go in by `W U`; standardisation, when on, is
applied first.
- The rank is numpy's float64 default (`σ_max · max(N, n) · eps64`), so only directions the evidence
  carries exactly nothing in are dropped: rows beyond the count, and repeated rows.
- A float32 cutoff would drop real directions (a kept singular value of 0.042 against 702), and the
  fit would stop being exact.
- A dependency that a sparse atom or a quadratic feature map also reads keeps its full width.

**Why.** A dense atom with shared weights over reg_horseshoe's 2000-d `lambda`, fitted on 1000 pilot
rows, carried ~1000 shared directions that only the ridge curves:
- the Schur complement had eigenvalues of 1e-3 against a top one of 1.1e4;
- the float32 Hessian assembly erred by ~2e-3, enough to corrupt them;
- every Newton iteration paid 2000 probes and a 2000-square `eigh` for them.

These fits were 87% of that `analyze`.

**Measured** (8 paired seeds, both arms of a seed on one node, `writeups/shared_solver.md`):
- **reg_horseshoe `analyze` 0.45×** (median, 0.27–0.61), with peak memory ~10% lower.
- The selected spec is identical on 8/8 seeds, and every fit not reduced is bit-equal.
- On cscm imputed, cscm observed and irt_2pl (4 seeds each) nothing reduces, and the runs are
  bit-identical.
- The gain is cheaper iterations (2.1×), **not fewer**. The fits that ended unconverged still do
  (71 → 55 of 224): nonconvex floored and gated forms, and pilots with many repeated rows. The
  max-norm `gtol` is also ~3–4× stricter read on `α` than on the raw `W`, because the rotation
  concentrates the gradient.

#### Many shared slots: L-BFGS on the shared block (`SHARED_SOLVER`, on above 64)

A fit with more than `SHARED_SOLVER_MIN = 64` shared slots goes to `mimcs.optim.lbfgs_newton`
instead. Newton pays one probe per shared slot and an `s × s` `eigh` per iteration, and after the
span reduction `s` can be the evidence's row count. The replacement keeps the lanes on Newton and
takes the shared block's step from L-BFGS:
- **Interleaved:** every line-search trial re-solves the lanes with one Newton iteration at the
  trial shared point (`inner_max_iter = 1`). A full profiled inner solve was slower for no gain.
- **Diagonal start:** the first step is scaled by each shared slot's curvature shape, the raw
  second moment of its feature (`shared_curvature`) plus the ridge's `2λ`. Unpreconditioned
  L-BFGS stalled 0.11–0.13 loss short of Newton's optimum on a convex fit.
- **Memory `m = 300`** (capped at `s`). With `m = 10` the history could not hold the spectrum of a
  ~1000-slot block with condition ~1e7, and fits stopped up to 2.4e5 AIC short. 300 and 1000
  selected identical metrics on all 20 seeds of a cluster round.
- **`precise`:** in float32, a sum of thousands of lane losses resolves only ~1e-3, while the L-BFGS
  tail gains ~1e-4 per step. A decrease below `ftol_patience` resolutions is therefore measured
  by the trapezoid rule along the step, `½(g_old + g_new)·Δx` (Hager–Zhang's approximate Wolfe
  condition). The plateau then needs the last 30 accepted steps *together* below one resolution.
- **Floor stop:** a failed line search whose full step promised less than the plateau tolerates
  is convergence. At an x64 optimum every trial can come out higher on rounding noise.

**What it does not do.** A gradient stop below `gtol` can leave objective in directions of ridge-level
curvature that a float32 gradient cannot resolve, which a Newton step finds (up to ~50 AIC on
reg_horseshoe's bare fits). `polish = N` adds up to `N` Newton iterations from the L-BFGS stop,
the first forced (`separable_newton(min_iter=1)`). It is off: in the sampling study it changed no
selection and no sampling column, and it costs a second program's compile (irt_2pl 1.46× Newton
against 1.13×). On nonconvex forms the two solvers often reach different stationary points, in
either direction; no polish changes that.

**Measured** (`writeups/shared_solver.md`, Stage C: 16 paired seeds per problem, each spec sampled
twice, against the null of Newton's own two replicates):
- `analyze` 0.045× on reg_horseshoe, 0.75× on cscm imputed, 1.13× on irt_2pl (x64, compile-bound).
- No sampling column reached p < 0.05 in any problem or class. With the same expression and
  different parameters, the paired spread matched the null's (irt) or was far below it (imputed).
- Different expressions (12 of 16 imputed seeds, near-ties in block `b`) made no detectable
  difference either.
- On reg_horseshoe a weak, non-significant lean against L-BFGS remains (lambda's min ESS lower in
  12 of 18 paired runs). That sampler is unconverged under every solver, so the comparison has
  little power there.

**The threshold.** Below ~64 slots `analyze` is compile-bound, 85–98% compile on blocks of 15–50,
and the L-BFGS program compiles 1.44–1.53× longer at every size. On a synthetic horseshoe, routing
every shared fit cost 1.21–1.35× for such blocks. At the threshold nothing routes there, and blocks
of 100 ran 0.72×.

#### The ridge toward that initialisation

The fit is anchored at `expr.init_params(…, target=scale)` and penalised for leaving it:

```
objective(θ) = mean_loss(θ) + Σ_leaves ‖θ − θ_init‖² / (2 σ² N)
```

One rule covers weights and biases both, because at the anchor the weights *are* zero — "weights
toward 0" and "biases toward their own scale" are the same statement, so there is no per-node code
in the mini-language at all. Anchoring biases at zero instead would pull `M` toward 1, which is the
badly-scaled-target failure the section below exists to prevent.

**The `1/N` makes σ a prior standard deviation.** The fit minimises a *mean* over rows while `aic`
uses `2N·loss`, so a `N(θ_init, σ²)` prior — contributing `‖·‖²/(2σ²)` to the *total* negative log
posterior — enters this objective divided by `N`. Dropping it would make the penalty `N`× too
strong (an effective σ/√N ≈ 0.08 at N = 4000).

At `RIDGE_SIGMA = 5` the prior is deliberately weak, and measurably so: as a share of the fitted
loss it is 0.00% on an identified funnel fit and 0.02% on `reg_horseshoe`, against **42.6%** on an
unidentified sigmoid gate. It pins runaway directions and leaves real fits alone — the funnel's `W`
moves by 1e-5 at σ=5 and only starts to shrink at σ ≈ 0.1. This is the implicit regularisation that
L-BFGS's under-convergence used to supply, made explicit (`docs/design` and
`writeups/metric_newton.md`).

Two consequences worth stating. **AIC ranks the data loss**, not the penalised objective: `2N·loss`
is the data term and `2k` the complexity term, so folding the penalty in would double-charge
complexity and would make the numbers incomparable with an unregularised run. And **selection
becomes partly a statement about σ**, since the fitted parameters differ — unavoidable, and the
reason to keep σ moderate.

For `separable_newton` the penalty is computed **per row of each leaf**: a per-coordinate row
charges its own lane (adding `λI` to that lane's Hessian block, which is what pins an unidentified
direction), while a *shared* row is charged once and spread `/K` across the lanes. Computing one
scalar total and spreading it evenly instead would make every lane depend on every other lane's
parameters — the leaf shapes still validate, `lane_layout` does not raise, and the assembled
Hessian silently loses its cross-lane structure.

The ridge is **offline only**. `MetricAdaptation` goes on descending the unpenalised loss through
warmup, and that is what removes the bias — the reason a biased offline fit is acceptable here.

#### Covariate standardisation (opt-in, off by default)

On raw coordinates the ridge is a prior per *unit* of each covariate: σ = 1 on a weight means "one
e-fold of metric per unit", which all but forbids a dependency on cscm's hyperparameter column of
sd 0.007 and barely constrains one of sd 100. `regression.STANDARDIZE` fits on `z = (x − m)/s` and
maps the parameters back exactly (`reparametrize_params`: every dependency enters an atom as
`W @ feat(x)` with `feat` the identity or `[x, x²]`, so `x = s z + m` gives new weights plus a
constant the bias absorbs). The function class and the unpenalised loss are unchanged; the ridge
and the optimiser's path are not. A sparse atom with a *shared* weight takes one pooled `(m, s)`
per dependency, since one weight cannot absorb per-coordinate scales.

The scale that matters is the target's, not the pilot's: a scale too small loosens the raw prior
(sd `σ/s`) and licenses weights that extrapolate once the sampler reaches the column's real range.
`"stein"` reads it from the scores. The per-column regression of `g` on `x` gives
`s² = var(x)/−cov(g, x)` and `m = x̄ + ḡ s²`, exactly the marginal moments under the target (Stein
identities) and independent of the pilot's spread when that spread has the target's shape. It is
used where the slope is resolved at one standard error, with the effective sample size taken from
`dx · residual` (a frozen coordinate's own ESS is 3–5, yet its slope is resolved); elsewhere
`max(sd x, 1/sd g)`. Measured against long reference runs on cscm, irt_2pl, kilpisjarvi and
reg_horseshoe pilots, it halves the empirical scale error on mixed columns and stays within ~30% on
frozen ones, where the empirical scale is ~10× too small. Rejected on the way: shrinking toward the
empirical scale (it is the biased estimate exactly when the slope is noisy); a per-column
exponential tilt with importance weights back to the target (exact for a pure tilt, no gain on
real pilots); a joint d-dimensional tilt (weight ESS `N exp(−aᵀΣa)`, ~1 at d = 1000). Known
limits: a strongly correlated dependency block wants the joint regression within the block
(kilpisjarvi), and a pilot collapsed into a funnel's neck is locally self-consistent, so no
estimate read from its own scores can see the collapse (reg_horseshoe, where only the divergence
rate shows it).

It is off by default because it samples worse. On cscm imputed (8 paired seeds) the freed ridge
lets AIC choose `Y_extra = Exp(hyper) + Exp()` — a 4351-coordinate metric depending on 17
hyperparameters, −56,700 AIC on the pilot — and min ESS per gradient falls to 0.63×, worse on 8/8
seeds, with divergences on 3. The raw ridge had prevented that dependence only by accident; the
open problem is the criterion, which scores the fit to the pilot's scores and cannot see what a
dependence costs the dynamics (`analyze_profile_cscm.md`). The kick guard below is that
criterion. With it on, stein draws level with raw (1.08×, interval 0.81–1.44, over 16 paired
seeds) but does not beat it, so it stays opt-in.

#### The kick guard (on by default, `KICK_GUARD = 2`)

A learned block's kinetic energy `T = ½ Σ p²/M + ½ Σ log M` pushes every coordinate `h` its metric
depends on with `−½ Σ_lanes ∂_h log M (1 − p²/M)`. With `p ~ N(0, M)` this force has zero mean
and variance `½ Σ_lanes (∂_h log M)²`. The **kick ratio** is its sd, averaged in quadrature over
`KICK_ROWS` evenly spaced evidence rows, divided by the sd of `h`'s own score over every row
(`kick_ratios`, checked against autodiff of `T` at sampled momenta). AIC scores how well the
metric fits the block's scores, so it is blind to this cost. The guard walks the AIC ranking from
the top after each pass, and ranks last each leader whose largest ratio exceeds `KICK_GUARD`,
until one passes.

**Why 2.** Matched dependences and foreign ones fall on either side of 1–2:
- **Matched.** When the lanes are in `h`'s conditional, their contribution to `h`'s score grows
  with the kick. For lanes `x_i | h ~ N(0, e^{2h})` under the exact metric `M = e^{−2h}`, both sds
  are `√(2n)`, so the ratio is ≈ 1 at any lane count (Monte Carlo: 0.97–1.00 for n = 1…4000).
  It falls in proportion to the learned slope: irt_2pl's per-vector funnel metric, at ~0.6× the
  exact slope, kicks 0.5.
- **Foreign.** When the lanes barely enter `h`'s conditional, nothing matches the kick:
  - cscm's 4351-coordinate `Y_extra` metric on the 17 hyperparameters: 3.7–4.1;
  - reg_horseshoe's 2000 `lambda` lanes on `beta0`/`tau`/`caux`: 2.4–470;
  - a `b` ← `z_country` spike on a single country: 2.3–10.3.
- **At τ = 1** the guard cut reg_horseshoe's own `beta` ← `lambda` funnel (median 0.85, max
  1.2–1.7) on 8/8 seeds, and the step collapsed (median 0.0027 against 0.075).

**Why the max over coordinates, not a quantile.** Every harmful `b` ← `z_country` case was a spike
on one country, with the second-largest ratio ≤ 0.85. A 99th percentile over ~120 countries reads
the second or third largest, so it would pass all of them, and rejecting them is what rescued cscm
observed (0.46 → 1.64 min ESS per 1k gradients; raw 2.14). The max's own noise on a 2000-lane
matched funnel crossed 2 once in 15 seeds (2.21).

**Measured** (8 paired seeds per problem and round, `kick_guard.md`):
- At τ = 2 on fresh seeds, raw's selection was unchanged and the runs bit-identical on cscm imputed,
  cscm observed and irt_2pl.
- On reg_horseshoe the guard acted on 3/8 seeds: one step collapse removed (0.00045 → 0.137), one
  not, and one replacement metric that diverged on most transitions. That problem is unconverged
  under every arm.
- The cost is one Jacobian pass over the kick rows per scored leader. Even 25 rejections in a row
  on reg_horseshoe's 2000-lane block took ~3 min of a multi-hour `analyze`.

#### Scale-aware initialisation (load-bearing, not a nicety)

Each fit starts from `expr.init_params(block_dim, dep_dims, target=…)`, and the regression passes
**`target` = the per-coordinate empirical second moment `mean_n g²_{n,d}`** — the exact minimiser
of the constant candidate — rather than the default `target = 1` (`M = I`). This is required for
correctness, not speed. The per-coordinate loss

    f(b) = ½ (b + ḡ² e^{−b}),   minimiser b* = log ḡ²

is **exponentially steep below `b*` and almost exactly linear with slope ½ above it**. Started at
`b = 0` on a target whose scores are ~1e5, the initial gradient is ≈ −½·1e5, so L-BFGS's first
line-search step is enormous — and is *correctly* Armijo-accepted, because the loss genuinely drops
when it lands in the flat region. From there the gradient is ½, and crawling back ~1e4 units is far
beyond `max_iter`.

Measured on `tests/problems/diamonds` (N=5000, `b` 24-d, true `log M ∈ [9.4, 12.7]`), with
`target = 1`:

| candidate | k | AIC (`target=1`) | AIC (scale-aware) | max\|param\| |
|---|---|---|---|---|
| `Exp()` (constant baseline) | 24 | 5.59e7 | **282,797** | 12.74 |
| `Exp(dep)+Exp()` | 96 | 425,933 | 282,917 | 10.25 |
| `Exp()*Sigmoid(dep)+Exp()` | 120 | 423,292 | 282,989 | 12.05 |

The dependency-*free* baseline fitted to `b ∈ [369.6, 10694]` instead of ≈ 11 (its final loss
27943.4 ≈ ½·Σb — the `ḡ²/M` term had wholly underflowed, i.e. the fit was sitting in the linear
regime). Two symptoms followed, and both are cured by the init:

1. **Unusable coefficients.** The selected metric put `log M` at 83.95 against a true 12.74 — `M =
   2.9e36`, with 4.77 log-units of headroom before float32 `exp` overflows at 88.72. Slightly
   different evidence tips it over: `M = inf` → `nan` in the first adaptation step.
2. **A spurious learned metric.** Because *the baseline every candidate is judged against* was the
   worst-fitted of all, any position-dependent form won by ~130×. With the scale-aware init all
   three reach the same loss (141.363–141.375) — the position-dependent terms buy nothing — so AIC
   picks the constant and diamonds correctly gets **no learned metric**.

Note this is a *scaling* failure, not a collinearity one: `Exp()` has no predictor at all. (Ridge
was tried and rejected — it leaves the overshoot untouched and shrinks `b` toward 0 when the truth
is ~11; at λ=1 the fitted `b` still reached 334 and the raw loss was `inf`.)

#### Non-finite guard

Two backstops, since a log-linear metric can carry *finite* parameters that still exponentiate to
`inf`:

* `regression.fit_is_usable` rejects a fitted candidate whose loss or parameters are non-finite, or
  whose **metric `M` is not finite and positive at the evidence**; `select_metric` scores it
  `AIC = inf`, ranking it last rather than dropping it (the constant baseline must stay available).
  "At the evidence" means at *every* row: the check is a conjunction reduced across row chunks, not
  a sample of them, and a test pins a bad row landing in a chunk after the first.
* `MetricAdaptation` skips any online step whose KL-loss gradient is non-finite, keeping the last
  finite parameters and counting the skip in `metric_nonfinite_count()`. A run therefore degrades
  instead of dying, and a persistently rising count says the *initial* metric was never usable.

**Iterating the loop sharpens the metric (bootstrapping).** The rule's selection is only as good as
the evidence, and the evidence is only as good as the sampler that produced it — so a single default
pilot on a hard target can select a *rough* metric, but feeding the improved draws back closes a
convergent loop. Measured on the 2PL IRT posterior (`tests/experiments/irt_metric.py --chain`, x64,
4 pilot seeds): a constant-mass default pilot mixes badly (split-R̂ ~1.9–2.7). Its draws are still
enough for `analyze` to propose a learned metric for every vector — but the *selection* is
seed-unstable where a dependency is weakly identified (the item difficulty `a`, whose dominant
curvature term `aᵢ²(θ−b)²` is not mini-language-representable — `aᵢ` is `a`'s own coordinate, `θ` is
over budget — so only its *subdominant* prior funnel `σ_a` is fittable, and under noisy evidence it
loses to spurious candidates). Sampling with that first metric already jumps R̂ to ~1.01 and cuts
Stein flags ~48→~15; re-`analyze`-ing on **those** cleaner draws then selects an identical, stable
metric across all seeds — `a` lands on its `σ_a` funnel every time — and the third-round sampler
matches or **beats** a hand-tuned metric (R̂ ~1.005, median ESS/n ~0.4–0.7 vs the hand-tuned ~0.34,
Stein flags at the ~5% null). It beats the hand-tuned one because the regression finds a real
dependency a modeller may miss: item `bᵢ`'s curvature scales with `aᵢ²` (the likelihood
`σ(aᵢ(θ−bᵢ))`), which it reliably picks as the *sparse* `SpExp('a')` — a stronger effect than the
prior funnel one would code by hand. The instability was thus **evidence-limited, not
representability-limited**: better draws, not a richer mini-language, are what stabilise it.
(Automating this iteration — pilot → refit → resample until the selection stops changing — is a
natural future rule; today it is driven by hand by passing a run back to `analyze`.)

#### Memory: the fit is accumulated in row chunks

A second-round `analyze` is the memory high-water mark of a whole session, and the metric
regression is most of it. `mean_n ½ Σ_d (…)` was written as one `jnp.mean(jax.vmap(row)(g, dep))`,
so reverse-mode AD kept **every row's residuals live at once** — `O(N · block_dim)` per
intermediate, measured at ~924 MB per candidate on a 2000-predictor block with 6000 draws (x64),
against a pipeline peak of 2858 MB and only 229.8 MB of actual draws.

Above `regression.CHUNK_LOSS_BYTES` the same sum is accumulated over row chunks under
`jax.checkpoint` (`mimcs._chunked.sum_rows`), so each chunk's forward work is recomputed in the
backward pass instead of stored. Measured **924 → 551 MB and 14.6 → 2.7 s**, the speed-up coming
free because the memory traffic dominated the arithmetic; the pipeline peak falls 2858 → 2537 MB.
(In isolation the loss alone goes 740 → 90 MB. The rest of the 551 is `g` and the dependency
design matrix, 96 MB each, which neither path avoids — worth stating, because the isolated figure
is the one that flatters the change.)

The `jax.checkpoint` is the load-bearing half: a `lax.scan` alone stores each iteration's residuals
and buys nothing. So is the `lax.scan` rather than a host loop — `mimcs.optim.minimize` is a bare
`lax.while_loop` called *outside* any `jit`, so a Python-level chunk loop would recompile per chunk
per iteration (`docs/design/10`, `_logistic`).

**Why a gate and not a default.** Chunked accumulation reorders the sum: the two paths agree to
~1e-13 on the loss and ~1e-16 on the fitted parameters, which is negligible against the `1/N`-nats
margin above but is *not* bit-identical. `CHUNK_LOSS_BYTES` is therefore set above the largest fit
the test suite performs, so every seed-pinned metric selection provably keeps the whole-array path.
It is a safety threshold, not a tuning knob, and the chunk *size* is a separate and much smaller
number (`config.chunk_bytes()`) — one has to be large to be safe, the other small to be useful,
which is also why that one is configurable and this one is not (doc 15).

The evidence pass chunks too (`_coordinates`, `_recomputed_scores`), but unconditionally: those are
maps, not reductions, so they give the same rows (bit-identical under JAX 0.7; under JAX 0.11 a row
containing a `sum` can move by a few ulps in a large batch). Chunking them also ends a quieter defect —
`np.asarray` of a JAX array is zero-copy on CPU, so `Evidence.coordinates` used to be a view pinning
the whole device buffer for the evidence's lifetime.

#### Compilation: one program per candidate *structure*

A block's pool is ~100 candidates (`irt_2pl`: 94/106/106), and each fit used to re-trace its whole
Newton program. `fit_metric_expr` built closures over the evidence and handed them to an eagerly
bound `lax.while_loop` — the `minimize` trap `_logistic` documents. Tracing, not XLA compilation, was
the cost. XLA already reused compiled code across dependency names, yet a same-structure fit still
cost ~0.5 s and left ~13 MB behind. On `irt_2pl` the pool OOM-killed a 6.4 GB box even at 250
evidence rows (`tests/experiments/writeups/irt_two_stage_2026_09.md`).

Now each candidate is **canonicalised** — dependencies renamed to slots `_d0, _d1, …` in
first-appearance order (`MetricExpr.canonical`) — and fitted by a cached `jax.jit`
(`regression._fit_program`) keyed on that canonical form. `Exp('a') + Exp()` and `Exp('b') + Exp()`
are one program. Everything data-like is an argument: init, ridge anchor, scores, per-slot
dependency data, and the ridge strength `λ`. Widths, block dimension and row count reach `jax.jit`
as shapes, so its own cache separates them. Static, because each changes the program: the optimiser
and its options, the chunking gate and budget (resolved per call, so a `mimcs.config` change still
reaches it), and whether the ridge is on (off is a zero penalty rather than `0·λ`, which an `inf`
parameter would turn into `nan`). The usability check runs inside the same program, the solver's
termination report is made host-side from the result, and `select_metric` gathers a block's
evidence once for the pool. `FIT_CACHE_SIZE` bounds the live programs.

Measured on `irt_2pl` (x64, 2000-row pilots, 3 seeds, the three learned blocks' 306 fits): the pool
is **128** programs, and `select_metric` takes **197–227 s** with nothing cleared. The old code
could only complete with JAX's caches cleared every 25 fits, and took 412–418 s that way; unbounded
it OOMs. Peak RSS is ~1.8 GB. Block `b` gains most (4–6×) because it reuses block `a`'s programs;
`theta` and `a` pay the compilations (~1.5×). Winners are identical on 9/9 blocks.

**Not bit-identical, and not only in the last bits.** On well-conditioned evidence fits agree to
~1e-11 in loss. On a badly mixed pilot some *shared-rung* fits (global line search, sigmoid gates,
wide pooled slopes) converge to a **different stationary point of the same objective**. The old
objective, evaluated at both codes' parameters, reproduces each reported loss with a zero gradient
at both, and individual AICs move by up to ~1400. That sensitivity predates the change: the old
code alone, restarted with 1e-13 perturbations of its init, lands on 2–4 distinct endpoints for the
same candidates. So the compiled program samples an existing roundoff-chaos in the regression; it
does not introduce one.

The remaining lever is the compile count itself. 128 programs still hold ~10 MB each, and collapsing
the three sharing rungs into one would take the pool to 54 — but not result-neutrally (`TODO.md`).

**Bounded by memory mappings, not only by count.** A compiled fit's code is mapped per kernel, so
each compilation holds ~330–430 memory mappings, and one program holds one compilation per argument
shape. `FIT_CACHE_SIZE` counts programs, so it never saw this. A cscm `analyze` (several blocks of
different shapes, ~50–60 compilations each) passed 49k mappings in seven minutes at only 2.5 GB
resident. Linux caps a process at `vm.max_map_count`, 65530 by default. On a cluster node with that
default, every cscm run died 4–5 minutes into `analyze` with LLVM's "Cannot allocate memory", while
using a sixth of the RAM it had requested; so did a whole-suite single process. The development box
allows 262144, which is why it never showed there. So after any fit that compiled, the cache reads
the process's mapping count and the limit from `/proc`. Above `FIT_CACHE_MAP_FRACTION` (0.5) of
the limit it evicts the older half of its programs, collects garbage and measures again; the newest
program always stays. Where `/proc` does not exist this does nothing. No result changes, because an
evicted program recompiles to the same code; the cost is the recompilation.

#### Discrete dependencies

A metric may depend on the model's **integer** parameters as well as its coordinates, fitting
`E[g_i g_iᵀ | q_{-i}, z]` (doc 07). A discrete parameter is deliberately in no `BlockSpec` — it has
no coordinate and no kinetic — so it cannot arrive through the block loop the continuous
dependencies come from; `learned_metric_rule` enumerates it separately from
`model.discrete_parameters` and slices it from `Evidence.discrete`. Inert when the evidence carries
no labels, which is every continuous model.

Two codings, and the distinction only matters above two values. An **ordinal** label is
standardized by its *declared support* — not by the observed draws, because the transform must be
defined with no evidence at all (`MetricAdaptation` starts cold, and a hand-written metric never
sees a pilot); a metric that meant one thing fitted and another built cold would be a bad kind of
surprise. A **categorical** label is reference-coded into `k−1` indicators: full one-hot sums to
one and so duplicates the additive `+ Exp()`, leaving a direction the optimizer cannot resolve and
AIC still charges for. For `k = 2` the two coincide, so only one is offered.

Selection is **two-pass**. Pass 1 is the existing pool plus discrete-only forms. Pass 2 takes the
AIC-best *continuous* candidate and multiplies each discrete factor onto it —
`best * (Exp(ordinal=["z"]) + Exp())` — which is what "labels modulate the metric
multiplicatively" means operationally, and costs a handful of extra fits rather than a pool
multiplied by the number of labels. The risk in pass 2 is the obvious one, that a spurious factor
rides along on an already-good fit; AIC charges it for its parameters, and the test that decides
this is a target where the labels genuinely do not affect the block's scale, on which the constant
baseline must survive.

The sparse (elementwise) gate reads the **encoded** width, not the label count. A binary indicator
of the block's own length is the case that matters — spike-and-slab's `z_j` for `beta_j` — and
encodes to width `n`; a 3-level categorical over the same coordinates encodes to `2n` and is not an
elementwise correspondence.

### Evidence-informed mass mode (a refinement rule)

`mass_mode_rule` (in `rules.py`; module `factory/mode_select.py`) replaces the dimension-count
placeholder (`lowrank_block_rule`) *when there is gradient evidence*: it reads a block's mass mode —
**diagonal / low-rank(J) / dense** — off the data. The per-iteration score covariance `E[g g^T]` **is**
the target precision (the ideal mass); the decision is a property of its **whitened** spectrum
`R = D^{-1/2} S D^{-1/2}` (`D = diag(S)`), a sample correlation (unit diagonal, mean eigenvalue 1):
`R ~ I` → diagonal; a few eigenvalues isolated above the Marchenko–Pastur bulk edge
`(1+√(d/n))²` → low-rank, J = the spike count (Baik–Ben Arous–Péché: a true spike pops above the edge
only past the detectability threshold); a broadly-structured bulk → dense. It is `(d,n)`-aware through
`γ = d/n` and handles `d > n` (R singular → dense excluded; nonzero eigenvalues via the cheaper `n×n`
Gram). Weight 0.65: above the placeholder, below `learned_metric_rule`, so a learned-metric block
keeps its metric.

`select_mass_mode` provides three backends, **compared on synthetic spiked data with known ground
truth** (`tests/experiments/mode_select_study.py`): (**aic**, default) an AIC-penalised KL over the
low-rank order J — `AIC(J)-AIC(0) = penalty·(params_lr(J)-d) - 2n·Σ_{k≤J} ½(λ_k-1-log λ_k)`, whose
argmin is the number of directions worth a rank-one term (the MP bulk fails the marginal penalty, so
J is not inflated; dense is the fallback when that count exceeds `J_max`, *not* a raw
dense-vs-identity comparison, which would overfit the bulk); (**mp**) the analytic MP/BBP edge; and
(**parallel**) Horn's permutation-null parallel analysis. In the study **aic and mp agree almost
everywhere** — isotropic/wide-*diagonal* → diagonal (the diagonal `D` absorbs a wide scale, so it is
*not* mistaken for dense), k spikes → low-rank(k), a dense AR(1) → low-rank with J growing in n and
capped at `J_max = d/5`; **parallel over-detects near `γ ≈ 1`** (false spikes on truly isotropic
data, a multiple-testing miscalibration) and does not scale, so it is dominated.

**The rank guard: detection is not the binding constraint, estimation is.** No non-diagonal mode is
considered at all unless `n_eff ≥ 0.75·d`. This is the gate that matters, and it was added after a
2000-coordinate block with a 500-draw pilot earned a **correctly detected** `lowrank(52)` — top
eigenvalues 20–36 against a bulk edge of 9.45, with no outlying rows — whose mass drove NUTS's step
size to 1e-24 at 100 % divergences. `n` rows reveal far more directions than they can *aim*: on
synthetic rank-20 structure at `d = 400`, the sine of the largest principal angle between the fitted
and true subspace is 0.60 at `n = 0.75d`, still 0.57 at `n = 2d`, and reaches 0.29 only by `n = 10d`.
A mass built from misaimed directions is wrong precisely in the stiff directions it claims to fix.
`n_eff` is `min(n, numerical_rank + 1, ESS)`, not the row count: a heavily rejecting chain repeats
rows, so 500 draws from 120 distinct states look like `n/d = 2.5` and are really 0.6, and an
autocorrelated one carries fewer independent rows than it has (the ESS gate below).

**Everything is measured against the bulk, never against an absolute number.** The statistic is
`spread = max(eig) / bulk_scale` with `bulk_scale = median(eig) / mp_median(γ)` — the sample median
of the *computable* eigenvalues (`_eigs_desc` zero-pads to `d`, and centring costs one more rank;
over the padded array the median is exactly 0 for `n ≤ d/2`), de-biased by the median of the
Marchenko–Pastur law it is drawn from. That correction is not cosmetic: `mp_median` is 0.65 at
`γ = 1` and 0.93 at `γ = 0.2`, so a raw `max/median` inflates by exactly that factor, and measured
on pure isotropic noise the uncorrected ratio clears the edge in 100 % of seeds for every
`0.9d ≤ n ≤ 3d` — the band pilots actually live in. `spread < (1+√γ)²·(1+DIAGONAL_MARGIN)` → diagonal.
The diagonal gate carries a wider margin (0.25) than spike detection (`BBP_MARGIN`, 0.05) because
the pure-noise 95th percentile sits only 3–7 % below the BBP edge at every `(n, d)`, leaving nothing
for scores whitened in-sample by a fitted metric. `J_max` also shrinks to the number of eigenvalues
above that bulk edge (a fixed `2·median` would count the bulk's own upper half: ~40 of 200 on pure
noise at `n = 0.75d`, the same as with 8 real spikes) — correct by definition, though measured
**inert**, since AIC's ~`2d` per-direction penalty never asks for more directions than are above the
edge. Remaining gates: `d ≤ 10` → dense unless the spectrum is inside its own bulk; dense only when
`n > d`, `d ≤ 1000`, and — in every backend now, not just the spike rules — `d ≤ 200` with `n ≥ 10d`.

One measured caveat worth stating, because it moves where the safety lives: on pure isotropic noise
the *verdict* was already diagonal before this change at every `n/d`. The old `cond(R) < 10` gate is
an early exit, and what actually suppressed the bulk was the AIC penalty downstream. The gate above
now fires as documented rather than by accident; the null-calibration test exists so that a future
change to `_aic_mode` cannot silently reintroduce over-selection.

**The three gates: a chain's rows, a direction's value, a pilot's stationarity.** The MP edge is a
significance test on independent rows. Pilot scores are neither independent nor, in general, worth
a mass matrix just for being significant. Three gates answer the missing questions
(`tests/experiments/writeups/mode_select_gates.md`); all three are module constants, read at call
time, and keywords of `select_mass_mode`.

* **Effective sample size** (`MODE_SELECT_ESS = "second_moment"`). A correlation matrix averages
  the products `h_j h_k`, so its bulk's width is set by *their* autocorrelation. The pooled
  estimator (`diagnostics.second_moment_ess`) sums the lag-`t` autocovariance over all `d²` entries
  in closed form, `C(t) = mean_s (h_s·h_{s+t})² − ‖R‖_F²`, at `O(n d)` per lag, so every mixed
  term is covered at any `d` without a dimension gate. It replaces `n` in the rank guard, the
  bulk scale, the edge, AIC (a quasi-likelihood, keeping AIC equal to the edge) and the dense row
  gate. Measured on isotropic scores at IACT 10 the row count picks a non-diagonal mode on 100% of
  seeds at every size; the ESS arms on 0% wherever `n_eff ≥ 2d`. Two alternatives lost. The
  minimum per-coordinate ESS over `h_j, h_j²` (the summaries' Euclidean convention) is an extreme
  value of hundreds of noisy estimates, reading 0.74 n on *independent* rows at `d = 100`. It then
  misses every planted spike of stiffness 10 at IACT 10 and `d = 500`. Adding the columns' own ESS (`"pooled"`) reads
  the mean's autocorrelation, not the products', and lost the same spikes at `d = 500`.
* **Usefulness floor** (`MIN_STIFFNESS = 2`). Each eigenvalue is mapped back to its population
  stiffness by the inverse BBP map at `c = d/n_eff` (recovers the population correlation spike
  within ~5%), and only directions with stiffness `≥ 2` count. The floor truncates `J` (it never
  lowers `jmax`, which would turn "fewer directions suffice" into a dense verdict), and dense needs
  more useful directions than `jmax`. **Where a single direction starts to pay is `~√d`, not 2.**
  NUTS's step size is set by the bulk's total energy error, `~d ε⁴`, so `ε ∝ d^(−1/4)`, and one
  direction of stiffness `ℓ` adds `~(ε²ℓ)²`: it binds only once `ℓ ≳ √d`. Measured on Gaussians
  with one planted direction, ESS per gradient with it captured against diagonal: at `d = 100`,
  0.9–1.05× up to `ℓ ≈ 4.5`, 1.14× at 8.4 and 2.2× at ~17; at `d = 500`, nothing up to ~19, *even
  with the exact mass*. But `"sqrt_d"` (selectable) is not the default, because broad structure pays
  *collectively*: on a correlated horseshoe regression (`p = 50`, top stiffness ~5) it removed a
  dense shape worth 1.12× over none, measured at 0.89× of today's selection. A lone direction below
  `√d` costs about nothing to capture (0.92–1.05×), so the asymmetry favours the low floor.
* **Split replication** (`REPLICATE = True`). Each half's top directions are scored by their
  Rayleigh quotient in the *other* half's correlation matrix, which carries no MP inflation (the
  null is 1 with sd `√(2/n_half)`), and must clear it at a Bonferroni-corrected 5%. It is the only
  gate that sees a pilot whose structure lives in one part: a strong first-half-only spike passes
  the floor on 100% of seeds and replication on 0%, while every stationary spike the floor keeps
  replicates.

This supersedes the `γ_min` floor once proposed here: that bounded the *edge*, a significance
quantity, where the missing test was one of value.

The same whitened-spectrum machinery also chooses a **shaped learned metric**'s constant shape `A`
(`docs/design/07`): `learned_metric_rule`, having regressed `D(x)`, whitens the evidence scores by
the fitted `D(x)` (`regression.whitened_scores`) and runs `select_mass_mode` on the residual —
whose constant correlation *is* `A`. That residual is genuinely needed whole, since
`select_mass_mode` forms a covariance from it; only the `M` it is divided by is chunked away — adding `shape` (`None` / `("lowrank", J)` / `"dense"`) to the
block's params. **Caveat (measured on IRT):** the MP null behind the AIC≡edge test assumes ~Gaussian
scores, so evidence with many **divergent transitions** (heavy-tailed scores) over-selects — a
7879-divergence IRT pilot spuriously picked `theta`→dense, corrected to `None` on a clean round-2
pilot (831 divergences).

**Divergence gate (the current safeguard).** Both `mass_mode_rule` and the shape branch of
`learned_metric_rule` are switched off when the pilot's `diagnostics.divergence_rate` (NUTS
`divergence_rate()`, carried through `Evidence`) exceeds `MODE_SELECT_MAX_DIVERGENCE_RATE` (0.10).
Above that, the evidence-based mode selection is skipped and the **defaults** stand: dimension-count
mass modes for constant blocks (the `lowrank_block_rule` placeholder is left in place), and a **plain
diagonal** metric for a learned-metric block (the `D(x)` regression is still adopted, only its
nondiagonal shape `A` is declined). NUTS counts warmup and sampling divergences separately
(`divergence_count` / `divergence_rate` take `include_warmup=False`, `include_sampling=True`), so the
rate the gate reads is over the **sampling phase** only — early-warmup divergences are common and
harmless, and it is the sampling draws that become the evidence. It is a coarse valve, not a fix — a
smoother scheme (a robust / divergence-trimmed score-covariance that also shrinks toward the
dimension-count prior) waits until we have more test cases; select shapes from a well-mixed pilot /
iterate meanwhile.

### Declared component costs → the multi-rate integrator (a structural rule)

`multirate_integrator_rule` (weight 0.6, evidence-free) proposes `integrator = "multirate"` with
`n = MULTIRATE_DEFAULT_N` (4, a placeholder with no evidence behind it) when the model declares
**both** a cheap and an expensive log-density component — that is, when
`Model.cheap_components` and `Model.expensive_components` are both non-empty. A DSL program gets
those labels from its `ModelSpec` (doc 08); a hand-written model declares them itself.

The gate is deliberately over *model components only*. The chart `JacobianPotential` is cheap by
construction and joins the cheap inner loop whenever a split is taken, but it can never *trigger*
one: it is not a model component, so it can never appear in `cheap_components`. Sub-stepping a
lone Jacobian would change the dynamics of **every constrained model** in exchange for a
stiffness gain nobody has measured, while costing `n` extra Jacobian gradients and drifts per
step. An undeclared model therefore keeps plain leapfrog, exactly as before this rule existed.

The two line-search integrators are **selectable but unruled**: `spec.integrator =
"line_search"` (or `"markovian_line_search"`) with `integrator_params` for the schedule,
thresholds, `p`, and the `base` — which may itself be `"multirate"`, so a line search can refine
a whole multi-rate step. A rule that reaches for them on a divergent pilot is still deferred
(see below).

### Deferred rules **[stage 2+]** — the rest of the grab-bag

Specified here so the interface and `Evidence` fields are shaped to receive them, but not yet
implemented:

- **Divergence count → relativistic / WALNUTS.** A high `diagnostics.divergence_count` suggests
  swapping quadratic kinetics for `relativistic` ones (bounded velocity), or — as an expensive
  last resort — WALNUTS. (Relativistic RMHMC, explicit variant, and a usable momentum
  partition-function approximation are prerequisites tracked elsewhere.)

## Discrete parameters

`analyze` refused a model with integer parameters until the release that wired them in. The
refusal was a guard against a *quiet* wrong answer rather than a repair of a broken partition:
discrete parameters are kept out of `model.parameters` entirely, so every rule above partitions
the continuous half perfectly well and would have handed back a sampler that simply never moves a
label — and a frozen coordinate has zero variance, so it reports a *perfect* ESS and R̂ 1.000.
Nothing the factory or the summary prints would have shown it.

Three things follow from that, and they shape the design.

**The sweep is not optional.** A model with integer parameters always gets a
Metropolis-within-Gibbs scan, whatever else the spec says: `SystematicScanMetropolisWithinGibbs`,
or `RandomScanMetropolisWithinGibbs` when `spec.discrete_scan = "random"` — a field no rule sets
yet, since the random scan is the base for blocked updates that do not exist. There is no field to turn it off,
because the only alternative is the frozen-label sampler the refusal existed to prevent. `build`
appends it **last**, so it sits immediately left of the base algorithm — the invariant every
hand-composed site holds (`mimcs/testing/runner.py` and the tests; `examples/05_mixture.py` now
goes through the factory instead) and the
one `samplers/gibbs.py` states. `BaseSampler`'s `handles_discrete` check is the backstop: a stack
that failed to compose it raises rather than sampling with the labels held still.

**Only the *update method* is a decision, and it is made per parameter.** `spec.discrete` is a
list of `DiscreteSpec`, one per integer parameter, each carrying `kind` (`"metropolis"` |
`"exact"` | `"random_walk"`) and `params` — the same shape `BlockSpec` uses for a kinetic, so a method that needs
configuration has somewhere to put it. For `"metropolis"`, `params["proposal"]` is `"marginal"` or
`None` (the uniform placeholder).

`discrete_update_rule` (structural, evidence-free, weight 0.8) decides each slot:

| condition | method |
|---|---|
| an open bound, or declared `ordinal` with `n_i ≥ RW_MIN_VALUES` (3) | random walk, adapted |
| `n_i = 2` | metropolis + uniform: the proposal is the flip whatever the table, so nothing is learned |
| `n_i = 3` (`< EXACT_MIN_VALUES`, 4) | metropolis + marginal |
| `4 ≤ n_i ≤ EXACT_MAX_VALUES` (8) | exact |
| `4 ≤ n_i ≤ EXACT_MAX_VALUES_ELEMENTWISE` (64) **and** elementwise | exact |
| `n_i ≤ WIDE_SUPPORT` (64) | metropolis + marginal |
| otherwise | metropolis + uniform, **warning** |

**The ordinal branch is tested first**, because it rests on information the width cannot supply:
the model's statement that neighbouring values are similar. An open side leaves no enumerating
method able to run at all. The floor of 3 is the one place the declaration is overridden: on two
values an ordering is vacuous, the walk proposes the flip half the time and a clamped no-op the
other half, and the Metropolis flip it would replace is Peskun-optimal — so the rationale records
that the declaration was read and set aside. `build` refuses an enumerating kind on an open-sided
parameter, and composes `DiscreteRandomWalkAdaptation` when any slot is an adapted random walk.

The rule is otherwise evidence-free, with one evidence-fed option: when the evidence carries labels, a
random-walk slot also gets `params["init_log_scale"]`, a per-coordinate starting `ρ` that sets the
proposal's width `2/p` (mean jump left to mean jump right) to the coordinate's interquartile range —
`ρ = log(IQR/2 − 1)`, floored at the ±1 walk. Quantiles, not moments, because a pilot need not have
mixed and the scale only has to be the right order of magnitude before the warmup adapts it (doc 14).

*Elementwise* means every component reading the parameter is a scan component scanned over it
(`samplers.gibbs.only_in_scan_components`), so each candidate of an exact draw costs `O(1)` element
work rather than a whole density — which is what makes a support 16× wider affordable, and is
exactly the case where the uniform proposal is at its worst. The predicate is answered by
`Model.component_reads` and `Model.scan_components`, which the restricted-recomputation work
already put there; no new dependency analysis.

**The narrow end is a floor, and it runs opposite to the cost argument.** Exact Gibbs was expected
to pay off on narrow supports, where evaluating every candidate is cheap; it measures the other way.
At `n_i = 2` the proposal is forced and *is* the restricted conditional, so Metropolis moves with
probability `min(1, π_b/π_a)` against Gibbs's `π_b` — Peskun domination at asymptotic-variance
ratios of 5.0 at `π_a = 0.6` and unbounded at 0.5, for half the evaluations. At `n_i = 3` the same
shows end to end (0.91× label ESS, 8 paired seeds). From 4 up the gap reverses and **grows** with
the support: 1.30× / 1.28× / 1.98× / 2.91× label ESS at `k = 4 / 5 / 8 / 16`.

The mechanism is that the table learns a coordinate's *marginal* while the draw needs its
*conditional*; those coincide on a narrow support and drift apart as it widens. So the proposal
degrades with `k` and an exact draw does not. Spike-and-slab indicators sit at `n_i = 2` and stay on
the better kernel. See `tests/experiments/writeups/discrete_exact.md`; the two caps are still
placeholders, measured only to 8 (full density) and 16 (elementwise).

**The widest parameter no longer decides for the whole model.** That behaviour was a consequence of
`DiscreteMarginalAdaptation` allocating every table in one pass rather than a judgement about
statistics; the mixin now owns only the parameters whose method reads a table
(`[u for u in updaters if u.uses_proposal_table]`, the filter idiom every per-block adaptation
uses), so a narrow parameter beside a wide one keeps its learned marginal. `build` composes the
adaptation if *any* parameter wants it and lets it filter at run time — the same
`if any(b.kind == "lowrank" ...)` shape the block adaptations use.

`spec.discrete` is validated on every model, including **positionally**: rules address these slots
by index, so a list whose order drifted from `model.discrete_parameters` would hand a parameter
another one's update method and sample a plausible wrong posterior.

**A discrete-only model needs a different base.** With `coord_dim == 0` there is no trajectory to
integrate, so `discrete_only_base_rule` (structural, weight 0.9) proposes
`base = "static"` (`StaticContinuous`) together with `adapt_step_size = False` and
`step_size_init = None` and `mass_adapt = None` — one rule setting the slots that a
zero-dimensional continuous space makes moot, rather than several places each having to remember
the case. `build` then takes a narrower path: no potentials, no integrator, no kinetics, and
neither initialization mixin (`UniformInit` redraws through `state_at_coordinate`, which lives on
`BaseHMC`). `position_init` stays meaningful: the labels are this model's whole position, and it
governs the sweep's label draw through `init_labels`. Warmup
termination is deliberately kept: a discrete parameter's features are real features, and a chain
still reassigning labels is not mixed. Each skipped field is **refused** rather than ignored if a
hand-edited spec sets it, on the same policy as the rest of `build` — a user who asked for an
adapted step size and got a sampler with no step size has been handed a different algorithm.

**Under tempering `build` adds only the adaptation.** `parallel_tempering` injects the sweep
itself, between `ReplicaExchangeMixin` and the selection mixins (doc 13) — a position that cannot
be expressed from the flat mixin list, since the sweep must be inside the replica exchange and the
per-lane NUTS selection mixin terminates the draw-component chain. Adding it here as well would
both misplace it and duplicate it into an MRO error. `DiscreteMarginalAdaptation` stays out of
`_PER_TEMPERATURE_ADAPTATIONS`: it reshapes `state.discrete` to `(K, n)` itself and learns every
rung's table in one jitted update, so it belongs on the product chain.

### Evidence carries the labels

`Evidence` gained a `discrete` field — `(n, discrete_dim)`, integer, row-aligned with
`coordinates`. This is not bookkeeping. A discrete model's coordinate-space density is
*conditional* on the labels, so a recomputed score has no meaning without the row's own `z`;
`_recomputed_scores` used to call `log_prob_at_coordinate` without them, which raised inside
`Model._require_discrete` and was swallowed by the caller's `try/except`, leaving `gradients=None`
and silently disabling `mass_mode_rule` and `learned_metric_rule`. Worth recording precisely,
because the prediction going in was that this bit on the *default* path and it does not: a live
sampler saves its gradients, so the failure only appeared with `save_gradients=False` or a bare
`(samples, coordinates)` bundle.

The labels also make the warm start a whole state. `_init_position` returns a **dict** for a
discrete model — the only channel that carries both halves — because warm-starting the continuous
block to a fitted configuration while resetting the labels to their lower bound would pair a
position with the wrong assignment: for a mixture, coordinates fitted under one clustering and
every label saying "cluster 0". With evidence, `warm_start_init_rule` turns the position
initializer off, so `sampler.initialize()` keeps both halves; setting `position_init = "uniform"`
back redraws both. The tempered path takes the same dict (`parallel_tempering` tiles both halves),
which retired an older limitation that a tempered warm start dropped its labels.

### What is still missing

Genuinely, not ceremonially:

- **No rule reaches for parallel tempering.** This is the one that matters, and it is not an
  oversight. A chain stuck in one mode reads as converged — that is the whole finding behind the
  spike-and-slab benchmark (doc 13): plain Gibbs was trapped on all 8 seeds while split-R̂ reported
  1.0000 on every one. So no *single* run's diagnostics can suggest tempering. The proposal on the
  table is to look for evidence **conflicted across rounds** — several chains started at different
  locations getting stuck in different places — which needs `Evidence` to record which round each
  row came from. Today every result is collapsed into one table, so the provenance column has to
  come first. Tracked in `TODO.md`.
- **No cost heuristic for a discrete block.** The sweep is one full log-density evaluation per
  discrete coordinate per sweep (measured 1.09× overhead at 10 labels, 2.47× at 300; doc 14), and
  nothing weighs that against a trajectory. Component-restricted recomputation is the fix and is
  the larger prize.
- **No ordinal or count-valued proposal**, which is what the wide-support warning is holding the
  seam for. Exact conditional Gibbs has narrowed the gap --- a wide support that is elementwise
  now gets an exact draw rather than the placeholder --- but a wide support that is *not*
  elementwise still falls through to the uniform proposal.

## Public API

Exported from `mimcs/__init__.py`:

- `make_sampler(model, *results, seed=0, init=None, buffer_size=None, recompute_gradients=True) -> sampler` — the one-liner.
- `analyze(model, *results, blocks=None, recompute_gradients=True, param_budget_mult=None, param_budget_add=None, include_bare=None) -> SamplerSpec` — produce the prototype for inspection/override; the last three set the learned-metric regression's candidate pool (`spec.metric_regression`).
- `SamplerSpec`, `BlockSpec`, `Evidence`, `Diagnostics` — the dataclasses, for advanced use.

## Forward-compatibility seams

| Seam | Why |
|---|---|
| Coordinate space is **always a list of `BlockSpec`** | block-wise kinetics become "n > 1 blocks", not a new path |
| Block kinetics are **one slice-aware `KineticHamiltonian` per block** in `BaseHMC`'s kinetics list (doc 06) | no composite object; a whole-space kinetic is a one-element list |
| Heuristics are **rule functions emitting weighted `Proposal`s**, resolved by an arbiter | conflicts resolve by weight, not list order; the grab-bag grows without rules having to know about each other |
| Arbiter dispatches **per slot**, defaulting to argmax-weight | numeric slots can later register **combiners** (blend rather than choose) without changing rules |
| `Evidence` already carries `coordinates`/`gradients`/`diagnostics` | the regression and divergence rules have their inputs the day they land |
| `spec.rationale` | explainability: the user can see *why* each choice was made, and which to override |

## Staging plan

- **Stage 1 (this round's implementation):** the full interface — `Evidence` normalization,
  `SamplerSpec`/`BlockSpec`, the `Proposal` + argmax-weight **arbiter**, `analyze`/`build`,
  `make_sampler` — the default sampler, and the dimension-count rule (single whole-space block;
  diagonal vs dense). The arbiter scaffold ships even though only one rule votes, so stage-2
  rules slot in without interface change.
- **Landed since:** the `model.parameters` block-partition rule (list-aware per-block mass); and
  the **metric-regression `learned_metric` rule** — a second (refinement) arbitration pass that
  fits mass-matrix mini-language candidates to each block's conditional score covariance (L-BFGS
  in `mimcs.optim`, AIC-ranked) and adopts the best position-dependent form.
- **Landed since (discrete):** `discrete_update_rule` and `discrete_only_base_rule`, the
  `"static"` base, and `Evidence.discrete` — see [Discrete parameters](#discrete-parameters).
- **[stage 2+]:** the divergence-count `relativistic` / WALNUTS rule; a cost-aware metric
  criterion (beyond AIC) — plus per-slot **combiners** for numeric slots; and a rule that reaches
  for parallel tempering, which needs per-round provenance in `Evidence` first.

  Two items previously listed here have shipped: **diagonal-plus-low-rank mass**
  (`LowRankQuadraticKinetic` + `LowRankAdaptation`, selected by both `lowrank_block_rule` and
  `mass_mode_rule`) and the **sample-based dense→diagonal downgrade**, which is what
  `mass_mode_rule` does — it picks diagonal / lowrank(J) / dense per block from the whitened
  score-covariance spectrum, overriding the dimension-count placeholder whenever evidence exists.

## Verification

- **Unit.** `Evidence` normalization for each input form (`ndarray` / `SamplerOutput` / live
  sampler / bundle), including the live-sampler model-mismatch guard; the default spec equals
  the stated default sampler; the dimension rule emits the expected `kind` proposal and weight
  across the threshold and under the covariance signal; the **arbiter** picks the highest-weight
  proposal per slot, breaks ties by registration order, records winners and losers in
  `rationale`, and lets a post-`analyze` `spec.blocks[0].kind` mutation override the outcome;
  `build` produces the expected mixin MRO and kinetic `mass_mode` for each spec.
- **End-to-end.** `make_sampler(model)` with no results returns a working NUTS + diagonal
  sampler that passes `mimcs.testing.evaluate(...)` / `report.assert_correct()` on
  `correlated_gaussian` (low-dim → dense path when fed prior samples) and a higher-dimensional
  Gaussian (diagonal path); the `analyze → mutate spec → build` flow yields the intended
  sampler.
