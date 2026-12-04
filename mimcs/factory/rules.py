"""Heuristic rules and the weighted arbiter (the "grab-bag", made principled).

A rule reads what it needs from the :class:`~mimcs.factory.evidence.Evidence` and emits zero
or more :class:`Proposal` objects, each targeting a named *slot* of the spec with a *weight*
(the rule's confidence). The :func:`arbitrate` step groups proposals by slot and lets the
highest-weight proposal win (the spec's current value is the weight-0 baseline); ties break
by registration order, so analysis is reproducible. Both winners and the losers they beat
are recorded in ``spec.rationale``. Conflicts thus resolve by weight, not by rule order, and
new rules can be added without any rule knowing about the others.

The main structural rule is :func:`block_partition_rule`. See
``docs/design/09_sampler_factory.md``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .._logging import get_logger

log = get_logger(__name__)

#: block size at/below which a dense (within-block) mass is feasible to adapt; above -> low-rank.
DENSE_MAX_DIM = 50
#: block size (above DENSE_MAX_DIM) up to which a low-rank mass is preferred over diagonal; above
#: -> diagonal. PLACEHOLDER --- a rough guess with no evidence yet, pending closer investigation.
LOWRANK_MAX_DIM = 1000
#: default number of low-rank directions J for a lowrank block. PLACEHOLDER --- pending evidence.
LOWRANK_DEFAULT_RANK = 8
#: low-dimensional parameters (dim <= this) are fused, and a fused block is *capped* at this size
#: (never grown past it). The cap keeps every fused block small enough that a single-parameter block
#: stays eligible for a learned metric (the learned-metric rule fuses nothing past the cap).
FUSE_MIN_DIM = 20
#: minimum evidence rows before the metric-regression rule will run.
LEARNED_METRIC_MIN_ROWS = 200
#: minimum evidence rows before the evidence-based mass-mode rule will run.
MODE_SELECT_MIN_ROWS = 50
#: if more than this fraction of the pilot's transitions diverged, its scores are too pathological
#: (heavy-tailed) to trust for evidence-based mass-mode / metric-shape selection: skip it and keep
#: the dimension-count defaults (constant blocks) / a plain diagonal metric (learned blocks). A
#: coarse safety valve pending a robust/trimmed score-covariance estimator (see docs/design/09).
MODE_SELECT_MAX_DIVERGENCE_RATE = 0.10
#: how much lower a candidate's AIC must be than the constant baseline's to adopt it.
LEARNED_METRIC_AIC_MARGIN = 2.0
#: cheap sub-steps per expensive gradient for the multi-rate (RESPA) integrator. PLACEHOLDER ---
#: doc 06's example value, with no evidence yet; the modest rule weight lets a measured rule win.
MULTIRATE_DEFAULT_N = 4


@dataclass
class Proposal:
    """A weighted vote that a spec slot should take ``value``."""

    slot: str
    value: object
    weight: float
    reason: str
    rule: str = ""


# --- slot addressing -------------------------------------------------------- #

#: ``blocks[2].kind``, ``discrete[0].kind`` --- any list-valued spec field addressed by index.
#: One pattern rather than one per field, so a new per-unit list costs no indexing code.
_SLOT_RE = re.compile(r"(\w+)\[(\d+)\]\.(\w+)")


def get_slot(spec, slot: str):
    m = _SLOT_RE.fullmatch(slot)
    if m:
        return getattr(getattr(spec, m.group(1))[int(m.group(2))], m.group(3))
    return getattr(spec, slot)


def set_slot(spec, slot: str, value) -> None:
    m = _SLOT_RE.fullmatch(slot)
    if m:
        setattr(getattr(spec, m.group(1))[int(m.group(2))], m.group(3), value)
    else:
        setattr(spec, slot, value)


# --- arbitration ------------------------------------------------------------ #

#: longest value repr a log line will carry (fitted metric parameters are whole arrays).
_MAX_VALUE_REPR = 160


def _fmt_value(value) -> str:
    """A compact one-line repr of a proposal's value for a log message.

    A block list is rendered as its ``names[dim,kind]`` summary rather than a page of
    dataclasses, and anything else is truncated --- a fitted ``metric_init`` is an array pytree.
    """
    if isinstance(value, list) and value and hasattr(value[0], "coord_slices"):
        return "[" + ", ".join(str(b) for b in value) + "]"    # BlockSpec.__str__
    text = " ".join(repr(value).split())
    return text if len(text) <= _MAX_VALUE_REPR else text[:_MAX_VALUE_REPR - 3] + "..."


def arbitrate(spec, proposals: list[Proposal]):
    """Resolve ``proposals`` into ``spec``, recording the reasoning in ``spec.rationale``.

    Each adopted proposal is logged at INFO (what the factory chose, and why) and each proposal
    it beat at DEBUG (what was rejected, and by how much weight) --- the same content as
    ``spec.rationale``, available without holding on to the spec.
    """
    by_slot: dict[str, list[Proposal]] = {}
    for p in proposals:
        by_slot.setdefault(p.slot, []).append(p)

    for slot, props in by_slot.items():
        winner = max(props, key=lambda p: p.weight)   # first max wins -> order tie-break
        if winner.weight <= 0:
            log.debug("rejected %s = %s [weight %.2f, %s: %s]: no proposal beats the spec's "
                      "current value", slot, _fmt_value(winner.value), winner.weight,
                      winner.rule, winner.reason)
            continue
        set_slot(spec, slot, winner.value)
        log.info("chose %s = %s [weight %.2f, %s: %s]",
                 slot, _fmt_value(winner.value), winner.weight, winner.rule, winner.reason)
        for p in props:
            if p is not winner:
                log.debug("rejected %s = %s [weight %.2f, %s: %s]: beaten by %s (weight %.2f)",
                          slot, _fmt_value(p.value), p.weight, p.rule, p.reason,
                          winner.rule, winner.weight)
        # Through ``_fmt_value``, like the log line above: a raw ``!r`` here put whole fitted
        # metric arrays into ``spec.rationale``, which the reference doc tells users to print.
        line = (f"{slot} = {_fmt_value(winner.value)} [weight {winner.weight:.2f}, "
                f"{winner.rule}: {winner.reason}]")
        losers = [p for p in props if p is not winner]
        if losers:
            line += " | over " + ", ".join(
                f"{_fmt_value(p.value)} [weight {p.weight:.2f}, {p.rule}: {p.reason}]"
                for p in losers)
        spec.rationale.append(line)
    return spec


# --- the rules -------------------------------------------------------------- #

def _merge_slices(slices):
    """Coalesce adjacent ``(s, e)`` slices, so a contiguous fusion is a single slice while a
    genuinely scattered one keeps several."""
    out: list = []
    for s, e in sorted(slices):
        if out and s == out[-1][1]:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def _kind_for(dim: int) -> str:
    """The mass kind a block of this many coordinates gets, before any refinement rule.

    One coordinate has no correlations to model, and a dense mass above ``DENSE_MAX_DIM`` is not
    worth adapting (``lowrank_block_rule`` upgrades those); everything between is dense.
    """
    if dim > DENSE_MAX_DIM or dim <= 1:
        return "diagonal"
    return "dense"


def normalize_block_override(groups, model) -> list[tuple]:
    """Validate a user-supplied block partition and put each group in declaration order.

    ``groups`` is a list whose entries are parameter names or iterables of them --- ``"mu"`` is
    shorthand for ``("mu",)``. Each entry becomes one block; parameters left unnamed are
    partitioned by the usual rule, so a partial specification is the normal case.

    Groups are sorted into **model declaration order** because ``block.names`` is not just a
    label: :func:`_block_columns` and the ``__``-joined kinetic id in
    :func:`mimcs.factory.build._block_kinetic` both follow it, and the default rule builds fused
    blocks in declaration order. A forced block should be indistinguishable from one the rule
    could have produced.

    Raises:
        ValueError: on an unknown parameter name, a name in two groups, or an empty group.
    """
    known = {p.name: i for i, p in enumerate(model.parameters)}
    discrete = {p.name for p in getattr(model, "discrete_parameters", ())}
    seen: dict[str, int] = {}
    out: list[tuple] = []
    for position, group in enumerate(groups):
        names = [group] if isinstance(group, str) else list(group)
        if not names:
            raise ValueError(
                f"blocks[{position}] is empty; every block needs at least one parameter")
        for name in names:
            if name in discrete:
                # Worth its own message: the name *is* a parameter of the model, so the generic
                # "not a parameter" text would read as a typo when it is a category error.
                raise ValueError(
                    f"blocks[{position}] names the discrete parameter {name!r}. `blocks` groups "
                    f"*continuous* coordinates into mass-matrix blocks; a discrete parameter has "
                    f"no coordinate and no kinetic, so it cannot be in one. Its sampling is "
                    f"controlled by `spec.discrete` instead --- one entry per discrete "
                    f"parameter, carrying its update method (doc 14)")
            if name not in known:
                raise ValueError(
                    f"blocks[{position}] names {name!r}, which is not a parameter of this model "
                    f"(it has {sorted(known)})")
            if name in seen:
                raise ValueError(
                    f"blocks[{position}] names {name!r}, which is already in blocks[{seen[name]}]; "
                    f"a parameter belongs to exactly one block")
            seen[name] = position
        out.append(tuple(sorted(names, key=known.__getitem__)))
    return out


def block_partition_rule(spec, evidence, model) -> list[Proposal]:
    """Partition the parameters into coordinate blocks and pick each block's mass kind.

    * a parameter of dimension ``> DENSE_MAX_DIM`` (50) is its own **diagonal** block (a dense
      mass that large is not worth adapting) --- which :func:`lowrank_block_rule` then upgrades to
      a low-rank mass up to ``LOWRANK_MAX_DIM``;
    * a parameter of dimension in ``(FUSE_MIN_DIM, DENSE_MAX_DIM]`` (21..50) is its own
      **dense** block (already dense-worthy);
    * the low-dimensional (``<= 20``) parameters are **fused** --- in declaration order but
      regardless of coordinate adjacency (each fused block carries a *list of slices*) --- into
      **dense** blocks, each **capped** at ``FUSE_MIN_DIM``: a parameter joins the current block
      only if it fits within the cap, else the block is flushed and a new one started.

    The point (hierarchical models): the correlations that matter most for a mass matrix are
    among the naturally few, high-level parameters --- which are often declared *separately*
    (e.g. a mean and a variance parameter, possibly with lower-level parameters between them in
    the coordinate vector) and so are individually low-dimensional. Fusing them into dense
    blocks captures those cross-parameter correlations even when the parameters are not adjacent
    in the coordinate vector, while high-dimensional parameters stay diagonal.

    Why *cap* the fusion rather than fuse until just over the threshold: a fused multi-parameter
    block can never carry a learned (position-dependent) metric --- that rule works only on a
    single-parameter block. Letting fusion grow a block past the cap can swallow a whole vector
    parameter (e.g. a 20-dim ``a`` glued onto two scalars -> 22 dim), which then can never be given
    the funnel-whitening metric it needs. Capping trades a little cross-parameter correlation for
    keeping such parameters eligible; on hierarchical funnels the eligibility is worth far more.

    ``spec.block_override`` overrides all of that for the parameters it names: each group becomes
    one block, and the rule above runs on whatever is left --- so a partial specification is the
    normal case. The size heuristic is only a heuristic, and the override is how a user states the
    grouping their model actually needs, most often to *un*-fuse parameters so that a
    single-parameter block becomes eligible for a learned metric. Only the grouping is fixed: the
    refinement rules still choose each block's kind from the evidence.
    """
    from .spec import BlockSpec
    blocks: list = []
    low: list = []          # (name, (s, e)) low-dimensional params to fuse (maybe scattered)

    forced = list(getattr(spec, "block_override", None) or ())
    for group in forced:
        slices = [model.coord_block(name) for name in group]
        blocks.append(BlockSpec(list(group), _merge_slices(slices),
                                _kind_for(sum(e - s for s, e in slices))))
    claimed = {name for group in forced for name in group}

    for p in model.parameters:
        if p.name in claimed:
            continue
        s, e = model.coord_block(p.name)
        d = e - s
        if d > DENSE_MAX_DIM:
            blocks.append(BlockSpec([p.name], [(s, e)], "diagonal"))
        elif d > FUSE_MIN_DIM:
            blocks.append(BlockSpec([p.name], [(s, e)], "dense"))
        else:
            low.append((p.name, (s, e)))

    # Fuse the low-dimensional parameters into dense blocks, each capped at FUSE_MIN_DIM: a
    # parameter joins the current block only if it fits within the cap, else the current block is
    # flushed and a new one begun. (Every param here has dim <= FUSE_MIN_DIM, so it always fits a
    # fresh block.) A lone scalar block stays diagonal.
    names, slices, size = [], [], 0
    for name, sl in low:
        d = sl[1] - sl[0]
        if names and size + d > FUSE_MIN_DIM:        # would exceed the cap: flush, then start anew
            blocks.append(BlockSpec(list(names), _merge_slices(slices), _kind_for(size)))
            names, slices, size = [], [], 0
        names.append(name); slices.append(sl); size += d
    if names:               # leftover low-dim params (a lone scalar stays diagonal)
        blocks.append(BlockSpec(list(names), _merge_slices(slices), _kind_for(size)))

    blocks.sort(key=lambda b: b.coord_slices[0][0])   # coordinate order (deterministic)
    summary = ", ".join(str(b) for b in blocks)          # BlockSpec.__str__
    forced_note = ""
    if forced:
        forced_note = (f"; {len(forced)} block(s) fixed by the caller "
                       f"({', '.join('+'.join(g) for g in forced)})"
                       + (f", {len(model.parameters) - len(claimed)} param(s) left to the rule"
                          if len(claimed) < len(model.parameters) else ""))
    return [Proposal("blocks", blocks, 0.8,
                     f"{len(model.parameters)} params -> {len(blocks)} block(s): {summary}"
                     f"{forced_note}",
                     "block_partition")]


def _diverged_too_much(evidence) -> bool:
    """True when the evidence's run diverged on more than ``MODE_SELECT_MAX_DIVERGENCE_RATE`` of its
    transitions --- a signal its scores are too heavy-tailed for the Gaussian/Marchenko-Pastur null
    behind :func:`mimcs.factory.mode_select.select_mass_mode` to hold. Evidence without a divergence
    rate (raw samples, an explicit bundle) does not trip the gate."""
    diag = getattr(evidence, "diagnostics", None)
    rate = getattr(diag, "divergence_rate", None) if diag is not None else None
    return rate is not None and rate > MODE_SELECT_MAX_DIVERGENCE_RATE


def _discrete_dep_cols(model, evidence) -> dict:
    """``{name: (columns, kind, lower, upper)}`` --- the model's discrete parameters as candidate
    metric dependencies, sliced from ``Evidence.discrete``.

    A discrete parameter is deliberately not in any ``BlockSpec`` (it has no coordinate and no
    kinetic), so it can never arrive through the block loop the continuous dependencies come from;
    it needs its own enumeration against ``model.discrete_parameters``. Empty --- and therefore
    inert --- when the evidence carries no labels, which is every continuous model.

    The map is **kind-free**: which coding a candidate uses is the *expression's* declaration
    (``categorical=`` / ``ordinal=``), not a property of the data, so one entry per parameter
    serves every candidate and the widths are recomputed per candidate from it.
    """
    z = getattr(evidence, "discrete", None)
    params = list(getattr(model, "discrete_parameters", ()))
    if z is None or not params or len(z) == 0:
        return {}
    out = {}
    for p in params:
        # An open side has no support to standardize against or to reference-code, so neither
        # encoding exists for it (deferred: an evidence-moment standardization would need its own
        # design, since the fitted metric would then depend on the evidence's moments).
        if p.lower_value is None or p.upper_value is None:
            continue
        start, stop = model.discrete_block(p.name)
        out[p.name] = (list(range(start, stop)), int(p.lower_value), int(p.upper_value))
    return out


def _rw_evidence_log_scale(model, evidence, p):
    """A random-walk parameter's per-coordinate starting log scale from the evidence, or ``None``.

    The mean step is set so that the proposal's width ``2/p`` --- from the mean jump left to the mean
    jump right --- equals the coordinate's **interquartile range** in the evidence: ``1/p = IQR/2``,
    so ``rho = log(IQR/2 - 1)``. Quantiles rather than a standard deviation because the evidence
    comes from a pilot that may not have mixed and may be heavy-tailed, and the scale only has to be
    the right order of magnitude --- the warmup adapts it from there.

    A coordinate whose IQR is 2 or less asks for a mean step of at most 1, which the walk cannot go
    below; it starts at the floor ``RW_LOG_SCALE_MIN``, the +-1 walk. The upper clip is left to the
    sampler, which knows the support's cap.

    Measured on exactly enumerated kernels (``tests/experiments/writeups/discrete_random_walk.md``):
    the rule lands 1.3-1.8 below the IACT-optimal ``rho`` on Gaussian and Laplace targets, i.e. a
    mean jump 4-6x short, and far closer than the no-evidence default 0 on a wide posterior (IACT
    10.8 against 2471 at sd 60).
    """
    from ..samplers.discrete_updates import RW_LOG_SCALE_MIN
    z = getattr(evidence, "discrete", None)
    if z is None or len(z) == 0:
        return None
    start, stop = model.discrete_block(p.name)
    q25, q75 = np.quantile(np.asarray(z)[:, start:stop].astype(float), [0.25, 0.75], axis=0)
    excess = (q75 - q25) / 2.0 - 1.0                 # e^rho = 1/p - 1
    with np.errstate(divide="ignore"):
        rho = np.log(np.maximum(excess, 0.0))
    return np.maximum(rho, RW_LOG_SCALE_MIN)


def _block_columns(model, block) -> list[int]:
    """The block's coordinate columns, in parameter-declaration order (matching how a learned
    block gathers a dependency via ``_resolve_dep`` on the ``__``-joined name)."""
    cols: list[int] = []
    for name in block.names:
        s, e = model.coord_block(name)
        cols.extend(range(s, e))
    return cols


def learned_metric_rule(spec, evidence, model) -> list[Proposal]:
    """Regress candidate position-dependent metrics on the evidence and adopt the best fit.

    For each single-parameter block, fit the mini-language candidates (see
    :func:`mimcs.factory.regression.select_metric`) to that block's conditional score covariance
    over the *other* blocks' coordinates, and --- when the AIC-best candidate is genuinely
    position-dependent and beats the constant baseline by ``LEARNED_METRIC_AIC_MARGIN`` --- turn
    the block into a ``"learned_metric"`` kinetic, stashing the chosen expression and its fitted
    parameters in ``block.params`` (so it is inspectable and manually overridable on the spec).

    A refinement rule: it reads the *already-partitioned* ``spec.blocks``. Inert without
    row-aligned coordinate + gradient evidence, so evidence-free factory calls are unchanged.
    """
    ev = evidence
    if ev is None or ev.coordinates is None or ev.gradients is None:
        log.debug("learned_metric rule inert: no row-aligned coordinate + gradient evidence")
        return []
    if len(ev.coordinates) < LEARNED_METRIC_MIN_ROWS:
        log.debug("learned_metric rule inert: %d evidence row(s) < the %d it needs",
                  len(ev.coordinates), LEARNED_METRIC_MIN_ROWS)
        return []
    from .regression import select_metric, typed_discrete, whitened_scores
    from .mode_select import select_mass_mode

    blocks = spec.blocks
    proposals: list[Proposal] = []
    for i, block in enumerate(blocks):
        # scope: only a single (contiguous) parameter can be a learned block for now
        if len(block.names) != 1 or len(block.coord_slices) != 1:
            log.debug("learned_metric: block %d ('%s') skipped --- a learned metric needs a "
                      "single contiguous parameter", i, "+".join(block.names))
            continue
        dep_cols = {"__".join(b.names): _block_columns(model, b)
                    for j, b in enumerate(blocks) if j != i}
        if not dep_cols:
            log.debug("learned_metric: block %d ('%s') skipped --- nothing for the metric to "
                      "depend on (it is the only block)", i, "+".join(block.names))
            continue
        ranked = select_metric(_block_columns(model, block), dep_cols,
                               ev.coordinates, ev.gradients,
                               **(getattr(spec, "metric_regression", None) or {}),
                               discrete_cols=_discrete_dep_cols(model, ev),
                               discrete=getattr(ev, "discrete", None))
        best = ranked[0]
        # Both predicates read *either* namespace. `deps()` is the continuous-only accessor
        # (`discrete_deps()` is its discrete half), so spelling these with `deps()` alone would
        # make a label-dependent candidate count as "constant" --- and since `ranked` is
        # AIC-sorted, the baseline could then *be* the winner, silently declining every metric on
        # a model whose ideal metric is exactly a function of the labels (doc 14's motivating
        # spike-and-slab, where `M_j = z_j/tau^2 + (1-z_j)/eps^2` has no continuous dependency).
        def _constant(e) -> bool:
            return not e.deps() and not e.discrete_deps()

        baseline = next(r for r in ranked if _constant(r.expr))
        if not _constant(best.expr) and best.aic < baseline.aic - LEARNED_METRIC_AIC_MARGIN:
            reason = (f"regressed {best.expr!r} on block '{block.names[0]}' score covariance "
                      f"(AIC {best.aic:.1f} < baseline {baseline.aic:.1f})")
            params = {"metric": best.expr, "metric_init": best.params}
            # Shape selection: choose the constant shape A -- diagonal (none) / low-rank(J) / dense --
            # from the D(x)^{-1/2}-whitened *conditional* scores' correlation (the same selector as
            # the plain mass mode). Only added when a shape beats a bare diagonal metric, and skipped
            # entirely on a too-divergent pilot (heavy-tailed scores over-select a spurious shape ---
            # the learned metric then stays a plain diagonal D(x)).
            if not _diverged_too_much(ev):
                used = {d: dep_cols[d] for d in best.expr.deps()}
                # `typed_discrete`, not a plain subset: `_discrete_dep_cols` is the *kind-free*
                # `(cols, lo, hi)` map, and everything downstream of `_dep_data` reads the typed
                # `(cols, kind, lo, hi)` one. It also does the subsetting, keeping exactly the
                # names the expression declared a coding for.
                used_z = typed_discrete(_discrete_dep_cols(model, ev), best.expr)
                h = whitened_scores(best.expr, best.params, _block_columns(model, block), used,
                                    ev.coordinates, ev.gradients, used_z,
                                    getattr(ev, "discrete", None))
                skind, J = select_mass_mode(h)
                if skind != "diagonal":
                    shape = ("lowrank", J) if skind == "lowrank" else "dense"
                    params["shape"] = shape
                    reason += f"; shape {skind}" + (f" J={J}" if skind == "lowrank" else "")
            proposals.append(Proposal(f"blocks[{i}].kind", "learned_metric", 0.7, reason,
                                      "learned_metric"))
            proposals.append(Proposal(f"blocks[{i}].params", params, 0.7, reason, "learned_metric"))
        else:
            log.debug("learned_metric: block %d ('%s') keeps a constant mass --- best candidate "
                      "%r (AIC %.1f) does not beat the constant baseline (AIC %.1f) by the "
                      "%.1f margin", i, "+".join(block.names), best.expr, best.aic,
                      baseline.aic, LEARNED_METRIC_AIC_MARGIN)
    return proposals


def lowrank_block_rule(spec, evidence, model) -> list[Proposal]:
    """Default a mid-sized diagonal block to a low-rank mass (placeholder, dimension-count only).

    A parameter block too large for a dense mass (``> DENSE_MAX_DIM``) but still moderate
    (``<= LOWRANK_MAX_DIM``) becomes a :class:`~mimcs.hmc.LowRankQuadraticKinetic` with
    ``LOWRANK_DEFAULT_RANK`` directions --- a diagonal scale plus a few learned correlation
    directions, cheaper than a dense mass and better than a pure diagonal. Above
    ``LOWRANK_MAX_DIM`` a block stays diagonal.

    A refinement rule (reads the already-partitioned ``spec.blocks``) and evidence-free. The
    thresholds and the rank are rough placeholders with no evidence yet; the modest weight lets an
    evidence-based refinement (e.g. :func:`learned_metric_rule`) override it.
    """
    proposals: list[Proposal] = []
    for i, block in enumerate(spec.blocks):
        if block.kind != "diagonal":
            continue
        d = sum(e - s for s, e in block.coord_slices)
        if DENSE_MAX_DIM < d <= LOWRANK_MAX_DIM:
            reason = (f"block '{'+'.join(block.names)}' dim {d} in ({DENSE_MAX_DIM}, "
                      f"{LOWRANK_MAX_DIM}] -> low-rank mass (rank {LOWRANK_DEFAULT_RANK})")
            proposals.append(Proposal(f"blocks[{i}].kind", "lowrank", 0.6, reason, "lowrank_block"))
            proposals.append(Proposal(f"blocks[{i}].params", {"rank": LOWRANK_DEFAULT_RANK},
                                      0.6, reason, "lowrank_block"))
    return proposals


def mass_mode_rule(spec, evidence, model) -> list[Proposal]:
    """Choose each block's mass mode --- diagonal / low-rank(J) / dense --- from the **evidence**
    score covariance rather than dimension counting. The score covariance is the target precision
    (the ideal mass); its *whitened* spectrum says whether a diagonal is enough, a few directions
    are isolated above the Marchenko-Pastur bulk (low-rank, J of them), or the structure is dense
    (see :func:`mimcs.factory.mode_select.select_mass_mode`, default rule ``"aic"``).

    A refinement rule: reads the already-partitioned ``spec.blocks`` and needs row-aligned gradient
    evidence. Inert without it, so evidence-free calls keep the dimension-count placeholders
    (:func:`lowrank_block_rule`). Weight 0.65 --- above that placeholder, below
    :func:`learned_metric_rule` (0.7), so a block chosen for a learned metric keeps it.
    """
    ev = evidence
    if ev is None or ev.gradients is None or len(ev.gradients) < MODE_SELECT_MIN_ROWS:
        log.debug("mass_mode rule inert: %s",
                  "no gradient evidence" if ev is None or ev.gradients is None
                  else f"{len(ev.gradients)} evidence row(s) < the {MODE_SELECT_MIN_ROWS} it needs")
        return []
    if _diverged_too_much(ev):        # pathological pilot: keep the dimension-count defaults
        log.debug("mass_mode rule inert: the pilot diverged on %.1f%% of its transitions "
                  "(> %.1f%%), so its scores are too heavy-tailed to select a mass mode from",
                  100.0 * ev.diagnostics.divergence_rate, 100.0 * MODE_SELECT_MAX_DIVERGENCE_RATE)
        return []
    from .mode_select import select_mass_mode
    grads = np.asarray(ev.gradients, dtype=float)
    proposals: list[Proposal] = []
    for i, block in enumerate(spec.blocks):
        cols = _block_columns(model, block)
        kind, J = select_mass_mode(grads[:, cols])
        reason = (f"evidence spectrum of '{'+'.join(block.names)}' (d={len(cols)}, n={len(grads)}) "
                  f"-> {kind}" + (f" J={J}" if kind == "lowrank" else ""))
        proposals.append(Proposal(f"blocks[{i}].kind", kind, 0.65, reason, "mass_mode"))
        params = {"rank": J} if kind == "lowrank" else {}
        proposals.append(Proposal(f"blocks[{i}].params", params, 0.65, reason, "mass_mode"))
    return proposals


def multirate_integrator_rule(spec, evidence, model) -> list[Proposal]:
    """Use the multi-rate (RESPA) integrator when the model declares a real cheap/expensive split.

    The gate is **both** sides of the split, over *model components only*:

    * nothing cheap --- an undeclared model (the default for every hand-written one) has nothing
      to sub-step, so plain leapfrog stands. In particular the chart ``JacobianPotential`` is
      cheap by construction but is *not* a model component and can never be named in
      ``cheap_components``, so it can never trigger the multi-rate path on its own. That is the
      intent, not an accident: sub-stepping a lone Jacobian would change the dynamics of **every
      constrained model** for a stiffness gain we have not measured, while costing ``n`` extra
      Jacobian gradients and drifts per step. The Jacobian rides *along* with a split that a
      model component already justified (:func:`mimcs.hmc.split_potentials` puts it in the cheap
      group there).
    * nothing expensive --- a DSL program with no large data comes out all-cheap
      (:mod:`mimcs.dsl.cost`); there is nothing to sub-step *against*, so leapfrog stands.

    Structural and evidence-free: it reads the model's declared costs only.
    """
    cheap = sorted(model.cheap_components)
    expensive = sorted(model.expensive_components)
    if not cheap or not expensive:
        log.debug("multirate rule inert: the model declares %s cheap and %s expensive "
                  "component(s) --- a multi-rate split needs both",
                  cheap or "no", expensive or "no")
        return []
    reason = (f"components {cheap} are cheap, {expensive} expensive -> multi-rate leapfrog with "
              f"n={MULTIRATE_DEFAULT_N} cheap sub-steps per expensive gradient (the chart "
              f"Jacobian, if any, joins the cheap inner loop)")
    return [Proposal("integrator", "multirate", 0.6, reason, "multirate_integrator"),
            Proposal("integrator_params", {"n": MULTIRATE_DEFAULT_N}, 0.6, reason,
                     "multirate_integrator")]


def discrete_update_rule(spec, evidence, model) -> list[Proposal]:
    """Choose each discrete parameter's update method --- **per parameter**, from its support.

    Three branches, in the order they are tested.

    **A narrow support keeps the Metropolis sweep**, ``n_i < EXACT_MIN_VALUES``. This is the branch
    that surprised the measurement, and it runs the opposite way to the cost arithmetic. At
    ``n_i = 2`` the proposal is forced (there is one other value), so the sweep always proposes the
    flip and moves with probability ``min(1, pi_b/pi_a)`` where exact Gibbs moves with probability
    ``pi_b`` --- Peskun domination, at asymptotic-variance ratios of 5.0 at ``pi_a = 0.6`` and
    unbounded at 0.5, for *half* the evaluations. At ``n_i = 3`` the same thing shows end to end
    (0.91x label ESS, 0.88x ESS/second, 8 paired seeds), because the learned table is still a good
    enough stand-in for the conditional. Spike-and-slab indicators are the common case here.

    **Exact conditional Gibbs from there up**, to ``EXACT_MAX_VALUES`` in general and to
    ``EXACT_MAX_VALUES_ELEMENTWISE`` when every component reading the parameter is a scan component
    scanned over it (:func:`~mimcs.samplers.gibbs.only_in_scan_components`), where each candidate
    costs ``O(1)`` element work rather than a whole density. The advantage grows monotonically with
    the support --- 1.30x / 1.28x / 1.98x / 2.91x label ESS at ``k = 4 / 5 / 8 / 16``, 8/8 seeds at
    both ends --- because the table learns a coordinate's *marginal* while the draw needs its
    *conditional*, and the two drift apart as the support widens.

    **Otherwise the previous rule stands**, now applied per parameter rather than to the model:
    the learned marginal below ``WIDE_SUPPORT``, and above it the uniform proposal with a warning.
    That per-parameter application is itself a change. The old rule had to let the **widest**
    parameter decide for every other one, because the adaptation allocated every table together;
    it now owns only the parameters whose method reads a table, so a narrow parameter beside a wide
    one keeps its learned marginal.

    The thresholds are imported from the module that implements the method, not restated here ---
    the discipline ``WIDE_SUPPORT`` already follows, so the number the rule tests and the number
    the code is built around cannot drift apart. They come from
    ``tests/experiments/writeups/discrete_exact.md``; the upper two are still placeholders, since
    the measurement stops at 16 and the non-elementwise cost grows as ``O(n_i)``.
    """
    if not getattr(model, "discrete_dim", 0):
        return []
    from ..adaptation.discrete_marginal import WIDE_SUPPORT
    from ..samplers.discrete_updates import (EXACT_MAX_VALUES, EXACT_MAX_VALUES_ELEMENTWISE,
                                             EXACT_MIN_VALUES, RW_MIN_VALUES)
    from ..samplers.gibbs import only_in_scan_components

    proposals, wide = [], []
    for i, p in enumerate(model.discrete_parameters):
        bounded = p.lower_value is not None and p.upper_value is not None
        ordinal = bool(getattr(p, "ordinal", not bounded))
        # **Ordinal first**, ahead of every width-based branch: the declaration is information the
        # support width cannot supply, and an open side leaves no other method that can run.
        if not bounded or (ordinal and p.upper_value - p.lower_value + 1 >= RW_MIN_VALUES):
            kind, params = "random_walk", {"adapt": True}
            why = ((f"'{p.name}' has an open bound (lower={p.lower_value}, "
                    f"upper={p.upper_value}) -> random walk: no enumerable support, so no other "
                    f"method can move it") if not bounded else
                   (f"'{p.name}' is declared ordinal over {p.upper_value - p.lower_value + 1} "
                    f"values -> random walk")) + (
                "; two-sided geometric steps, clamped at a bound, the scale adapted toward 1/3 "
                "acceptance of genuine proposals")
            rho0 = _rw_evidence_log_scale(model, evidence, p)
            if rho0 is not None:
                params["init_log_scale"] = rho0
                why += (f"; starting scale from the evidence's interquartile ranges (2/p = IQR), "
                        f"median mean step {1.0 + float(np.exp(np.median(rho0))):.3g}")
            proposals += [Proposal(f"discrete[{i}].kind", kind, 0.8, why, "discrete_update"),
                          Proposal(f"discrete[{i}].params", params, 0.8, why, "discrete_update")]
            continue
        ni = int(p.upper_value - p.lower_value + 1)
        vacuous = (f" (declared ordinal, which is vacuous at {ni} value(s): the flip is "
                   f"Peskun-optimal and a random walk would halve the move rate)"
                   if ordinal else "")
        # `only_in_scan_components` already answers False for a parameter carrying a jump
        # operator: the map rewrites whole continuous arrays, so a candidate costs a full density
        # however the components are written. Naming it here as well keeps the `why` string honest
        # about which cap applied and why.
        jumps = getattr(model, "jump_operators", {})
        elementwise = only_in_scan_components(model, p.name)
        cap = EXACT_MAX_VALUES_ELEMENTWISE if elementwise else EXACT_MAX_VALUES
        if ni <= 2:
            kind, params = "metropolis", {"proposal": None}
            why = (f"'{p.name}' has {ni} value(s) -> Metropolis with the uniform proposal: the only "
                   f"candidate is the flip, which is Peskun-optimal, and it is the flip whatever a "
                   f"learned marginal says, so there is no marginal to adapt" + vacuous)
        elif ni < EXACT_MIN_VALUES:
            kind, params = "metropolis", {"proposal": "marginal"}
            why = (f"'{p.name}' has {ni} values (< {EXACT_MIN_VALUES}) -> Metropolis: on a support "
                   f"this narrow the learned marginal is a good enough stand-in for the "
                   f"conditional that proposing from it and accepting beats drawing exactly "
                   f"(measured 0.91x label ESS for exact Gibbs at n=3)" + vacuous)
        elif ni <= cap:
            kind, params = "exact", {}
            why = (f"'{p.name}' has {ni} values ({EXACT_MIN_VALUES}..{cap}"
                   + (", every component reading it is elementwise in it" if elementwise else "")
                   + (", and it carries a jump operator, so the wider elementwise cap does not "
                      "apply --- each candidate costs a full density" if p.name in jumps else "")
                   + f") -> exact conditional Gibbs: draw from the conditional over all {ni} "
                   f"values, at {ni - 1} "
                   + ("O(1) element evaluations" if elementwise else "conditional evaluations")
                   + " against the proposal's one. Measured 1.3x-2.9x label ESS over this range, "
                     "growing with the support")
        elif ni <= WIDE_SUPPORT:
            kind, params = "metropolis", {"proposal": "marginal"}
            why = (f"'{p.name}' has {ni} values (> {cap}, <= {WIDE_SUPPORT}"
                   + (f"; the cap is {EXACT_MAX_VALUES} rather than "
                      f"{EXACT_MAX_VALUES_ELEMENTWISE} because its jump operator makes every "
                      f"candidate a full density" if p.name in jumps else "")
                   + ") -> Metropolis, learning its marginal pmf and proposing proportional to it")
        else:
            kind, params = "metropolis", {"proposal": None}
            wide.append((p.name, ni))
            why = (f"'{p.name}' has {ni} values (> {WIDE_SUPPORT}) -> Metropolis with the uniform "
                   f"proposal (placeholder; a learned marginal would be estimated from ~1/n_i of "
                   f"the draws per value)")
        proposals += [Proposal(f"discrete[{i}].kind", kind, 0.8, why, "discrete_update"),
                      Proposal(f"discrete[{i}].params", params, 0.8, why, "discrete_update")]

    if wide:
        log.warning(
            "discrete parameter(s) %s have supports wider than %d and are not elementwise in "
            "every component that reads them, so the factory is leaving both the learned-marginal "
            "adaptation and exact conditional Gibbs off for them and the sweep keeps its "
            "**uniform** proposal. That proposal is a placeholder: on a wide support it spends "
            "nearly all of its attempts on values of essentially zero density, so label mixing is "
            "likely poor. If the values are ordered (a count, a change point), declare the "
            "parameter `ordinal` and it gets an adaptive random walk instead. Otherwise, writing "
            "the model's likelihood as a `scan` component over the labels would make exact "
            "conditional Gibbs affordable here.",
            ", ".join(f"'{name}' ({ni} values)" for name, ni in wide), WIDE_SUPPORT)
    return proposals


def discrete_only_base_rule(spec, evidence, model) -> list[Proposal]:
    """A model with **only** discrete parameters gets the static base.

    There is no continuous coordinate for a trajectory to move, so NUTS has nothing to integrate:
    :class:`~mimcs.samplers.StaticContinuous` is the base that leaves the (empty) continuous block
    alone and lets the Gibbs sweep compose over it. The step size and the mass have nothing to act
    on either, so they are turned off in the same breath --- one rule, five slots (the step-size
    initializer is the fifth), rather than five places that each have to remember the
    zero-dimensional case. ``position_init`` stays: ``default_spec`` already gives such a model
    ``"uniform"`` (DADVI has no continuous coordinate to fit), and the labels are this model's whole
    position, which the uniform initializer draws.

    Warmup termination is deliberately **left on**: a discrete parameter's features are real
    features, and a chain still reassigning labels is not mixed, whatever the (absent) continuous
    block is doing.
    """
    if model.coord_dim != 0 or not getattr(model, "discrete_dim", 0):
        return []
    reason = (f"{len(model.discrete_parameters)} discrete parameter(s) and no continuous ones "
              f"-> StaticContinuous base; step size and mass have nothing to act on")
    w = 0.9
    return [Proposal("base", "static", w, reason, "discrete_only_base"),
            Proposal("adapt_step_size", False, w, reason, "discrete_only_base"),
            Proposal("step_size_init", None, w, reason, "discrete_only_base"),
            Proposal("mass_adapt", None, w, reason, "discrete_only_base")]


def warm_start_init_rule(spec, evidence, model) -> list[Proposal]:
    """Evidence with draws -> keep the warm start through ``initialize()`` (``position_init=None``).

    ``build`` already starts the chain at the last evidence draw --- a point a previous chain
    reached, labels included where the evidence carries them. Redrawing it from ``U(-2, 2)`` would
    throw that away for a start that is, on any model the factory is being re-run on, worse: on
    bci_lgcp_ss the uniform start was what failed. The step-size line search is independent of
    this and stays on, so ``initialize()`` remains the right call in every round.
    """
    if evidence is None or evidence.samples is None or not len(evidence.samples):
        return []
    reason = (f"evidence carries {len(evidence.samples)} draw(s) -> keep the warm start from the "
              f"last one through initialize() (the step-size search still runs)")
    return [Proposal("position_init", None, 0.8, reason, "warm_start_init")]


#: Structural rules (run first, then arbitrated so refinement rules see the final partition).
#: ``multirate_integrator_rule`` writes slots disjoint from the partition's, so order is moot ---
#: as are the two discrete rules, which write the ``discrete[i]`` slots and the
#: base/step/mass ones, and ``warm_start_init_rule`` (``position_init`` only).
RULES = [block_partition_rule, multirate_integrator_rule,
         discrete_update_rule, discrete_only_base_rule, warm_start_init_rule]
#: Refinement rules, run against the already-partitioned spec (a second arbitration pass).
REFINEMENT_RULES = [lowrank_block_rule, mass_mode_rule, learned_metric_rule]


def analyze_proposals(spec, evidence, model, rules=None) -> list[Proposal]:
    proposals: list[Proposal] = []
    for rule in (RULES if rules is None else rules):
        emitted = rule(spec, evidence, model) or []
        log.debug("rule %s emitted %d proposal(s)", rule.__name__, len(emitted))
        proposals.extend(emitted)
    return proposals
