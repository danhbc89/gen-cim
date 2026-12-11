"""
evaluation.py — Evaluation metrics for G_IM (Generative Influence Maximization).

Maps to ``src/utils/evaluation.py`` in the deployment plan.
Responsibilities: F(S), σ_c, σ_total, fairness, marginal gain, and
method-comparison utilities.

Architecture
────────────
This module is a **pure metric layer** that sits above the simulation engine
(``ic_model.py``).  It never runs its own Monte Carlo — instead it calls
``ic_model.simulate_ic`` / ``ic_model._run_single_ic_mask`` and post-processes
the activated-node masks into the metrics that every other G_IM phase needs.

    ┌────────────────────────────────────────────────────────────┐
    │  scripts/evaluate.py        (CLI comparison driver)        │
    │  phases/phase2_trajectory   (trajectory scoring)           │
    │  phases/phase4_rl           (reward = F(S))                │
    ├────────────────────────────────────────────────────────────┤
    │  >>> evaluation.py <<<      THIS MODULE                    │
    │      compute_F, compute_sigma_total, compute_sigma_per_c,  │
    │      marginal_gain_F, community_fairness, compare_methods  │
    ├────────────────────────────────────────────────────────────┤
    │  ic_model.py                (vectorised MC engine)         │
    │  core_structures.py         (GraphData, SeedSet, …)       │
    └────────────────────────────────────────────────────────────┘

Objective (v2 — Maximum Number of Influenced Communities):

    F(S) = Σ_c  P(σ_c(S) / |c| ≥ 0.5)       s.t.  |S| ≤ k

    = E[ # communities where ≥ 50% of members are activated under IC ]

This replaces the earlier weighted-log formulation Σ_c ln(1+σ_c),
which was size-biased toward large communities and did not directly
match the "maximize coverage" problem statement.  The log value is
retained as an auxiliary metric (F_log) for backward comparison.

Semantics: community c is "influenced" if the IC cascade activates
at least 50% of its members.  P(σ_c/|c| ≥ 0.5) is estimated unbiasedly
by the fraction of MC runs in which ≥ ⌈|c|/2⌉ members of c were activated.

Threshold constant: COMMUNITY_COVERAGE_THRESHOLD = 0.50 (module-level).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
from torch import Tensor

# ─────────────────────────────────────────────────────────────────────────────
#  Sibling imports (flexible path resolution)
# ─────────────────────────────────────────────────────────────────────────────

# FIX #4: Correct import path
try:
    from core.types import CommunityData, GraphData, SeedSet
except ImportError:
    try:
        from src.core.types import CommunityData, GraphData, SeedSet
    except ImportError:
        pass  # Will use string-literal type hints

try:
    from diffusion.ic_model import simulate_ic, simulate_ic_batch
    from diffusion.ic_model import _build_csr, _run_single_ic_mask, _CSRAdjacency
except ImportError:
    try:
        from ic_model import simulate_ic, simulate_ic_batch
        from ic_model import _build_csr, _run_single_ic_mask, _CSRAdjacency
    except ImportError:
        try:
            from src.diffusion.ic_model import simulate_ic, simulate_ic_batch
            from src.diffusion.ic_model import _build_csr, _run_single_ic_mask, _CSRAdjacency
        except ImportError:
            pass

# Run-budget counters (M1: "keeping the candidate number, Monte Carlo budget …
# comparable").  Degrades to a no-op if the module cannot be located, so the
# instrumentation can never be the reason an evaluation fails.
try:
    from utils.run_counters import bump as _ctr_bump
except Exception:
    try:
        from run_counters import bump as _ctr_bump
    except Exception:
        def _ctr_bump(*_a, **_k) -> None:  # type: ignore[misc]
            return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Configuration defaults
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_NUM_SIMULATIONS: int = 1000
DEFAULT_PROB: float = 0.1
DEFAULT_SEED: int = 42

# Community activation threshold:
# A community c is "influenced" when ≥ COMMUNITY_COVERAGE_THRESHOLD × |c| nodes
# are activated by the IC cascade.  0.50 = majority (≥50%).
COMMUNITY_COVERAGE_THRESHOLD: float = 0.50


# ── Active alpha for the current run ─────────────────────────────────────────
# WHY THIS EXISTS (and why it is NOT just a module constant).
#
# alpha changes WHAT IS OPTIMISED: F(S) = Σ_c P(σ_c(S)/|c| ≥ alpha).  The
# pipeline evaluates F at ~24 call sites spread over scripts/train_gim.py,
# models/rl_policy.py, inference.py and phases/*.  Every one of those sites
# takes an ``alpha`` parameter, and the caller is expected to pass it.
#
# The failure mode we are defending against is a SILENT one: if a single call
# site forgets to forward alpha, that site keeps computing at the hardcoded
# 0.50 while the rest of the run uses, say, 0.75.  Nothing crashes, nothing
# warns, and the run produces a file tagged "_alpha0p75" holding numbers that
# are partly 0.50 — a lying artefact.  (This is exactly the bug class we just
# fixed in baselines/, where every ``evaluate`` silently dropped alpha.)
#
# So we invert the default.  Instead of ``alpha: float = 0.5`` (a miss is
# WRONG), every alpha-bearing signature becomes ``alpha: Optional[float] =
# None`` resolving to ``get_active_alpha()`` in the body (a miss is still
# RIGHT).  alpha is still passed by parameter everywhere; this is the backstop,
# not the mechanism.
#
# COST: a constant becomes process-global state.  Mitigations:
#   * set-once — ``set_active_alpha`` raises if called twice with a different
#     value, so a run cannot silently change objective midway (which would
#     make numbers inside one run mutually incomparable);
#   * must be set BEFORE the first evaluation.  models/rl_policy.py caches
#     alpha in ``self._cover_cache`` on the first decode, so a late set would
#     be ignored there.  scripts/train_gim.py calls it immediately after cfg
#     is built, before the graph is loaded.
_ACTIVE_ALPHA: float = COMMUNITY_COVERAGE_THRESHOLD
_ACTIVE_SET: bool = False


def set_active_alpha(a: float) -> None:
    """Set the run-wide alpha ONCE, before any evaluation happens.

    Raises
    ------
    RuntimeError
        If alpha was already set to a *different* value.  Re-setting mid-run
        would mean the numbers produced before and after the switch optimise
        different objectives while landing in the same result file.
    """
    global _ACTIVE_ALPHA, _ACTIVE_SET
    a = float(a)
    if not (0.0 < a <= 1.0):
        raise ValueError(f"alpha phai thuoc (0, 1], nhan duoc {a}")
    if _ACTIVE_SET and abs(_ACTIVE_ALPHA - a) > 1e-12:
        raise RuntimeError(
            f"alpha da duoc dat = {_ACTIVE_ALPHA}; doi sang {a} giua run lam "
            f"cac so trong cung mot run khong con so sanh duoc. "
            f"Chay lai voi mot gia tri --alpha duy nhat."
        )
    _ACTIVE_ALPHA, _ACTIVE_SET = a, True


def get_active_alpha() -> float:
    """Alpha for the current run (``COMMUNITY_COVERAGE_THRESHOLD`` if unset)."""
    return _ACTIVE_ALPHA


def resolve_alpha(alpha: Optional[float]) -> float:
    """``None`` -> the run-wide active alpha; otherwise the explicit value.

    Used by every alpha-bearing signature so that an explicit argument always
    wins (alpha IS passed by parameter) while an omission falls back to the
    active alpha instead of a hardcoded 0.50.
    """
    return _ACTIVE_ALPHA if alpha is None else float(alpha)


# ═══════════════════════════════════════════════════════════════════════════════
#  Result container
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(slots=True)
class EvalResult:
    """Immutable result bundle returned by ``full_evaluate``.

    Carries every metric a downstream consumer (Phase 2 trajectory scoring,
    Phase 4 RL reward, scripts/evaluate.py comparison tables) might need,
    computed from a *single* batch of MC simulations so that σ_c, σ_total,
    and F(S) are mutually consistent.
    """

    # ── PRIMARY objective (v2) ────────────────────────────────────────────
    F_score: float              # Σ_c P(σ_c/|c| ≥ 0.5)  = E[# influenced communities]
    coverage_per_community: List[float]   # [P(σ_c/|c| ≥ 0.5) for each community c]

    # ── Auxiliary / backward-compat metrics ──────────────────────────────
    F_log: float                # Σ_c ln(1 + σ_c)  (old objective, for ablation)
    sigma_total: float          # total expected activated nodes
    sigma_per_community: List[float]      # [E[σ_c] for each community c]

    # ── Metadata ─────────────────────────────────────────────────────────
    seed_set_size: int          # |S| = k
    num_communities: int        # |C|
    num_simulations: int        # T  (MC rounds used)
    elapsed_seconds: float      # wall-clock time

    # ── SHAPED surrogate (search only — never a reported number) ─────────
    # fill_per_community[c] = E[ min(1, σ_c / (α|c|)) ]
    #
    # Why this exists.  F_score is a 0/1 payout at the threshold α|c|, so on
    # datasets whose cheapest community costs ≫ 1 seed every candidate the
    # search can reach pays 0 and the objective is *flat*: on lastfm (k=50)
    # four different Phase-2 initialisers scored 0.0240 / 0.0255 / 0.0250 /
    # 0.0240 against an MC standard error of 0.047 at T=2000 — i.e. the
    # ranking was pure noise, and CEM/greedy had no gradient to climb.
    # Replacing the indicator by the ramp min(1, σ_c/(α|c|)) separates
    # "3 of 29 members activated" (0.103) from "15 of 29" (0.517), a gap of
    # 0.414 that is 8.8× the noise.
    #
    # Relation to the true objective, per MC run and per community:
    #       min(1, counts/(α|c|))  ≥  1[counts ≥ α|c|]
    # ⇒ F_soft ≥ F_score ALWAYS, with equality exactly when every community
    # is either at/above threshold or at zero.  F_soft is therefore an upper
    # bound that *becomes* F as the solution saturates — safe as a search
    # surrogate, and it still comes from the IC cascade's own σ_c, so it
    # rewards propagation rather than seed placement alone.
    #
    # Empty communities (|c| = 0) are credited 1.0 here, mirroring the
    # existing `counts >= alpha * comm_sizes` behaviour in `_run_mc_full`,
    # so that the inequality above holds unconditionally.  Default empty for
    # backward compatibility with any caller that builds EvalResult by hand.
    fill_per_community: List[float] = field(default_factory=list)

    # ── derived fairness metrics (computed lazily on first access) ────────
    _fairness_cache: Optional[Dict[str, float]] = field(
        default=None, repr=False, compare=False,
    )

    @property
    def fairness(self) -> Dict[str, float]:
        """Fairness metrics across communities (cached)."""
        if self._fairness_cache is None:
            self._fairness_cache = _compute_fairness_dict(self.sigma_per_community)
        return self._fairness_cache

    @property
    def F_soft(self) -> float:
        """Σ_c E[min(1, σ_c/(α|c|))]  — shaped surrogate, SEARCH ONLY.

        Falls back to ``F_score`` when ``fill_per_community`` was not filled
        in (hand-built EvalResult), so a caller that opts into F_soft never
        silently reads a 0.0 and concludes the candidate is worthless.
        """
        if not self.fill_per_community:
            return self.F_score
        return float(sum(self.fill_per_community))

    @property
    def coverage_pct(self) -> float:
        """Percentage of communities reached (F_score / |C| × 100)."""
        if self.num_communities == 0:
            return 0.0
        return self.F_score / self.num_communities * 100.0

    def __repr__(self) -> str:
        return (
            f"EvalResult(F={self.F_score:.4f} [{self.coverage_pct:.1f}% comms], "
            f"F_log={self.F_log:.4f}, σ_total={self.sigma_total:.2f}, "
            f"k={self.seed_set_size}, |C|={self.num_communities}, "
            f"T={self.num_simulations}, t={self.elapsed_seconds:.3f}s)"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  1.  compute_F  — THE multi-community objective
# ═══════════════════════════════════════════════════════════════════════════════

def compute_F(
    graph: "GraphData",
    communities: "CommunityData",
    seed_set: "SeedSet",
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    default_prob: float = DEFAULT_PROB,
    seed: int = DEFAULT_SEED,
    device: Optional[Union[str, torch.device]] = None,
    alpha: Optional[float] = None,
) -> float:
    """Multi-community influence objective (v2 — Maximum Influenced Communities).

        F(S)  =  Σ_c  P(σ_c(S) / |c|  ≥  alpha)
              =  E[ # communities whose activated fraction reaches alpha ]

    A community c is "influenced" in an MC run iff at least ``alpha × |c|`` of
    its members are activated by the IC cascade; the probability is estimated
    as the fraction of runs in which that happened.

    Parameters
    ----------
    graph : GraphData
    communities : CommunityData
        Accepts either a ``CommunityData`` object (preferred) or a raw
        ``List[List[int]]`` for convenience.
    seed_set : SeedSet
    num_simulations : int
        MC rounds (T).  Recommended: T≥500 for training, T≥5000 for final eval.
    default_prob : float
        Uniform activation probability when ``graph.edge_weight`` is None.
    seed : int
    device : str | torch.device | None
    alpha : float, optional
        Community activation threshold.  ``None`` (default) resolves to the
        run-wide active alpha (0.50 unless ``set_active_alpha`` was called).
        This parameter did not exist before: callers who wanted a non-0.50
        threshold had to use ``full_evaluate``, and ``compute_F`` silently
        reported at 0.50 — which is how models/rl_policy.py's CEM scoring
        ended up unable to follow alpha at all.

    Returns
    -------
    float
        F(S) ∈ [0, |C|]  — expected number of communities influenced.
    """
    comms_list = _resolve_communities(communities)
    _, _, coverage_per_c, _ = _run_mc_full(
        graph, comms_list, seed_set,
        num_simulations, default_prob, seed, device,
        alpha=alpha,
    )
    return sum(coverage_per_c)


# ═══════════════════════════════════════════════════════════════════════════════
#  2.  compute_sigma_total  — plain influence spread σ(S)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_sigma_total(
    graph: "GraphData",
    seed_set: "SeedSet",
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    default_prob: float = DEFAULT_PROB,
    seed: int = DEFAULT_SEED,
    device: Optional[Union[str, torch.device]] = None,
) -> float:
    """Expected number of total activated nodes (classic influence spread).

    Delegates to ``ic_model.simulate_ic`` — thin wrapper for API symmetry
    with ``compute_F``.
    """
    return simulate_ic(
        graph, seed_set,
        num_simulations=num_simulations,
        default_prob=default_prob,
        seed=seed,
        device=device,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  3.  compute_sigma_per_community  — per-community breakdown
# ═══════════════════════════════════════════════════════════════════════════════

def compute_sigma_per_community(
    graph: "GraphData",
    communities: "CommunityData",
    seed_set: "SeedSet",
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    default_prob: float = DEFAULT_PROB,
    seed: int = DEFAULT_SEED,
    device: Optional[Union[str, torch.device]] = None,
) -> List[float]:
    """Per-community expected activated counts [σ_0, σ_1, …, σ_{|C|-1}]."""
    return _run_mc_per_community(
        graph, communities, seed_set,
        num_simulations, default_prob, seed, device,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  4.  full_evaluate  — one-shot consistent evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def full_evaluate(
    graph: "GraphData",
    communities: "CommunityData",
    seed_set: "SeedSet",
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    default_prob: float = DEFAULT_PROB,
    seed: int = DEFAULT_SEED,
    device: Optional[Union[str, torch.device]] = None,
    alpha: Optional[float] = None,
) -> EvalResult:
    """Run MC once and extract ALL metrics from the same set of simulations.

    This avoids the statistical inconsistency that would arise from calling
    ``compute_F`` and ``compute_sigma_total`` separately (different random
    draws → different activated sets → F and σ_total may not agree).

    Parameters
    ----------
    alpha : float, optional
        Community activation threshold.  Community c is "influenced" iff
        σ_c(S) / |c| ≥ alpha.  ``None`` (default) resolves to the run-wide
        active alpha — ``COMMUNITY_COVERAGE_THRESHOLD`` = 0.50 unless
        ``set_active_alpha`` was called.  The default used to be the bare
        constant, which froze 0.50 into the signature at import time and made
        every caller that forgot to forward alpha silently wrong; see the
        comment next to ``set_active_alpha``.

    Returns an ``EvalResult`` bundle.
    """
    alpha = resolve_alpha(alpha)
    t0 = time.perf_counter()

    comms_list = _resolve_communities(communities)
    sigma_per_c, sigma_total, coverage_per_c, fill_per_c = _run_mc_full(
        graph, comms_list, seed_set,
        num_simulations, default_prob, seed, device,
        alpha=alpha,
    )

    # PRIMARY objective (v2): E[# influenced communities]
    F = sum(coverage_per_c)
    # Auxiliary log objective (v1) kept for ablation / backward comparison
    F_log = sum(math.log(1.0 + sc) for sc in sigma_per_c)
    elapsed = time.perf_counter() - t0

    return EvalResult(
        F_score=F,
        coverage_per_community=coverage_per_c,
        F_log=F_log,
        sigma_total=sigma_total,
        sigma_per_community=sigma_per_c,
        seed_set_size=seed_set.k,
        num_communities=len(comms_list),
        num_simulations=num_simulations,
        elapsed_seconds=elapsed,
        fill_per_community=fill_per_c,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  5.  marginal_gain_F  — ΔF when adding / swapping a node
# ═══════════════════════════════════════════════════════════════════════════════

def marginal_gain_F(
    graph: "GraphData",
    communities: "CommunityData",
    base_seed_set: "SeedSet",
    candidate_node: int,
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    default_prob: float = DEFAULT_PROB,
    seed: int = DEFAULT_SEED,
    device: Optional[Union[str, torch.device]] = None,
) -> float:
    """Marginal gain in F(S) from adding ``candidate_node`` to the seed set.

    Returns F(S ∪ {v}) − F(S).  Used by greedy baselines and Phase 2
    trajectory neighbour evaluation.
    """
    F_base = compute_F(
        graph, communities, base_seed_set,
        num_simulations, default_prob, seed, device,
    )
    augmented = SeedSet(nodes=base_seed_set.nodes | {candidate_node})
    F_aug = compute_F(
        graph, communities, augmented,
        num_simulations, default_prob, seed + num_simulations, device,
    )
    return F_aug - F_base


# ═══════════════════════════════════════════════════════════════════════════════
#  6.  Community fairness metrics
# ═══════════════════════════════════════════════════════════════════════════════

def community_fairness(
    sigma_per_community: List[float],
) -> Dict[str, float]:
    """Compute fairness metrics from per-community influence spread.

    Returns
    -------
    dict with keys:
        min_sigma        — worst-off community spread
        max_sigma        — best-off community spread
        mean_sigma       — average community spread
        std_sigma        — standard deviation
        gini             — Gini coefficient (0 = perfect equality, 1 = max inequality)
        jain_index       — Jain's fairness index (1/|C| = worst, 1 = perfect)
        entropy          — normalised Shannon entropy of spread distribution
        coverage_ratio   — fraction of communities with σ_c > 0
        min_max_ratio    — min(σ_c) / max(σ_c)  (1 = equal, 0 = some community ignored)
    """
    return _compute_fairness_dict(sigma_per_community)


# ═══════════════════════════════════════════════════════════════════════════════
#  7.  compare_methods  — tabular comparison across methods
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(slots=True)
class MethodResult:
    """Single row in a comparison table."""
    name: str
    eval_result: EvalResult

    def __repr__(self) -> str:
        return (
            f"{self.name:20s}  F={self.eval_result.F_score:.4f}  "
            f"σ={self.eval_result.sigma_total:.2f}  "
            f"k={self.eval_result.seed_set_size}  "
            f"t={self.eval_result.elapsed_seconds:.3f}s"
        )


def compare_methods(
    graph: "GraphData",
    communities: "CommunityData",
    methods: Dict[str, "SeedSet"],
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    default_prob: float = DEFAULT_PROB,
    seed: int = DEFAULT_SEED,
    device: Optional[Union[str, torch.device]] = None,
) -> List[MethodResult]:
    """Evaluate multiple methods on the same graph and return ranked results.

    Parameters
    ----------
    methods : dict[str, SeedSet]
        Mapping from method name → its selected seed set.

    Returns
    -------
    list[MethodResult]
        Sorted descending by F(S) (best first).
    """
    results: List[MethodResult] = []
    for name, ss in methods.items():
        ev = full_evaluate(
            graph, communities, ss,
            num_simulations, default_prob, seed, device,
        )
        results.append(MethodResult(name=name, eval_result=ev))

    results.sort(key=lambda r: r.eval_result.F_score, reverse=True)
    return results


def print_comparison_table(results: List[MethodResult]) -> None:
    """Pretty-print a comparison table to stdout.

    Columns
    -------
    F(S)      — PRIMARY: E[# influenced communities]  ∈ [0, |C|]
    Cov%      — F(S) / |C| × 100  (% communities reached)
    F_log     — AUXILIARY: Σ_c ln(1+σ_c)  (old objective, for reference)
    σ_total   — expected total activated nodes
    """
    header = (
        f"{'Method':<22s}  {'F(S)':>7s}  {'Cov%':>6s}  "
        f"{'F_log':>7s}  {'σ_total':>8s}  {'k':>4s}  {'Gini':>6s}  {'Time':>7s}"
    )
    sep = "─" * len(header)
    print(sep)
    print(header)
    print(sep)
    for r in results:
        ev   = r.eval_result
        fair = ev.fairness
        print(
            f"{r.name:<22s}  {ev.F_score:7.4f}  {ev.coverage_pct:5.1f}%  "
            f"{ev.F_log:7.4f}  {ev.sigma_total:8.2f}  "
            f"{ev.seed_set_size:4d}  {fair['gini']:6.4f}  "
            f"{ev.elapsed_seconds:7.3f}s"
        )
    print(sep)


# ═══════════════════════════════════════════════════════════════════════════════
#  INTERNAL HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_communities(
    communities: Any,
) -> List[List[int]]:
    """Accept CommunityData, List[List[int]], or Dict[int, List[int]]."""
    if hasattr(communities, "communities"):
        return communities.communities  # CommunityData object
    if isinstance(communities, dict):
        return [communities[k] for k in sorted(communities)]
    return communities  # already a list of lists


def _run_mc_per_community(
    graph: "GraphData",
    communities: Any,
    seed_set: "SeedSet",
    num_simulations: int,
    default_prob: float,
    seed_val: int,
    device: Optional[Union[str, torch.device]],
) -> List[float]:
    """Run MC simulations and return per-community σ_c list (expected counts).

    Used by compute_sigma_per_community.  For the primary F objective
    (coverage), callers should use compute_F or full_evaluate instead.
    """
    comms_list = _resolve_communities(communities)
    sigma_per_c, _, _, _ = _run_mc_full(
        graph, comms_list, seed_set,
        num_simulations, default_prob, seed_val, device,
    )
    return sigma_per_c


def _run_mc_full(
    graph: "GraphData",
    comms_list: List[List[int]],
    seed_set: "SeedSet",
    num_simulations: int,
    default_prob: float,
    seed_val: int,
    device: Optional[Union[str, torch.device]],
    alpha: Optional[float] = None,
) -> Tuple[List[float], float, List[float], List[float]]:
    """Run MC → (sigma_per_community, sigma_total, coverage_per_c, fill_per_c).

    Runs the simulations ONCE, then slices the activated masks by
    community membership — guaranteeing consistency between all metrics.

    Community activation threshold: COMMUNITY_COVERAGE_THRESHOLD (default 0.50).
    Community c is "influenced" in a run if:
        activated_nodes_in_c  ≥  COMMUNITY_COVERAGE_THRESHOLD × |c|
    i.e. at least 50% of the community's members are activated.

    Returns
    -------
    sigma_per_c   : List[float]  — E[# activated nodes in community c]
    sigma_total   : float        — E[total activated nodes]
    coverage_per_c: List[float]  — P(σ_c/|c| ≥ 0.5) for each community c
                                   Primary objective: F = Σ_c coverage_per_c
    fill_per_c    : List[float]  — E[min(1, σ_c/(α|c|))], the SHAPED
                                   surrogate.  Search-only; see the long note
                                   on ``EvalResult.fill_per_community``.
                                   Computed from the same masks, so it costs
                                   two extra tensor ops per run and ZERO
                                   extra simulations.

    Uses the vectorised CSR + wavefront engine from ic_model.py.
    """
    # alpha=None -> run-wide active alpha.  This is the SINGLE funnel into the
    # MC engine (compute_F / compute_sigma_total / compute_sigma_per_community
    # / full_evaluate all delegate here), so resolving once here guarantees no
    # path can compute at 0.50 while the run is at another alpha.
    alpha = resolve_alpha(alpha)
    N = graph.num_nodes
    num_comms = len(comms_list)

    # ── T >= 1 ───────────────────────────────────────────────────────────
    # num_simulations == 0 is not a "dry run": it walks the whole path, skips the
    # MC loop, then divides by zero at `sigma_total = total_activated /
    # num_simulations` below -> ZeroDivisionError after the graph has been loaded
    # and the CSR built.  Reject it at the entry point so the message names the
    # real cause.  Behaviour for ANY T >= 1 is unchanged, so no reported number
    if int(num_simulations) < 1:
        raise ValueError(
            f"_run_mc_full: num_simulations={num_simulations} phai >= 1. "
            f"Neu muon chay khong ton MC thi dung co che dry-run cua script "
            f"goi (vi du alloc_sweep.py --dry_run), khong truyen T=0."
        )

    # ── run-budget accounting (M1) ───────────────────────────────────────
    # Every path into the MC engine from this module funnels through here:
    # compute_F, compute_sigma_total, compute_sigma_per_community and
    # full_evaluate all delegate to _run_mc_full.  One call == one candidate
    # seed set scored against the ground-truth objective.
    _ctr_bump("F_evals", 1)

    # ── edge cases ───────────────────────────────────────────────────────
    if seed_set.k == 0:
        return [0.0] * num_comms, 0.0, [0.0] * num_comms, [0.0] * num_comms
    if seed_set.k >= N:
        per_c = [float(len(c)) for c in comms_list]
        # All nodes active → all non-empty communities have 100% activation (≥ 50%)
        cov_c = [1.0 if len(c) > 0 else 0.0 for c in comms_list]
        # min(1, |c|/(α|c|)) = 1 for every non-empty c since α ≤ 1
        return per_c, float(N), cov_c, list(cov_c)

    # ── resolve device ───────────────────────────────────────────────────
    target_device = (
        torch.device(device) if device is not None else graph.edge_index.device
    )
    edge_index = graph.edge_index.to(target_device)
    edge_weight = (
        graph.edge_weight.to(target_device) if graph.edge_weight is not None else None
    )

    # ── build CSR once ───────────────────────────────────────────────────
    csr = _build_csr(edge_index, N, edge_weight, default_prob)
    seed_nodes = torch.tensor(
        sorted(seed_set.nodes), dtype=torch.long, device=target_device,
    )

    # ── pre-build community membership tensor ────────────────────────────
    # node_to_comm[v] = community index, or -1 if unassigned
    node_to_comm = torch.full((N,), -1, dtype=torch.long, device=target_device)
    for c_idx, members in enumerate(comms_list):
        for v in members:
            node_to_comm[v] = c_idx

    # ── community sizes for threshold: need counts*2 >= comm_sizes (≥50%) ─
    comm_sizes = torch.tensor(
        [len(c) for c in comms_list], dtype=torch.float64, device=target_device,
    )

    # ── shaped-surrogate denominator, hoisted out of the MC loop ─────────
    # α|c|, floored at 1 so that |c| = 0 cannot divide by zero.  Empty
    # communities are then overridden to 1.0 below, mirroring the indicator.
    fill_denom = (alpha * comm_sizes).clamp_min(1.0)
    nonempty   = comm_sizes > 0

    # ── Monte Carlo loop ─────────────────────────────────────────────────
    comm_totals   = torch.zeros(num_comms, dtype=torch.float64, device=target_device)
    # coverage accumulator: counts runs where community had ≥50% nodes activated
    comm_coverage = torch.zeros(num_comms, dtype=torch.float64, device=target_device)
    # fill accumulator: SHAPED surrogate min(1, σ_c/(α|c|)), search only
    comm_fill     = torch.zeros(num_comms, dtype=torch.float64, device=target_device)
    total_activated: int = 0
    gen = torch.Generator(device=target_device)

    # Counted here, after the edge-case fast paths, so that trivial calls are
    # recorded as evaluations costing zero simulations (which is what they are).
    _ctr_bump("mc_sims", int(num_simulations))

    for i in range(num_simulations):
        gen.manual_seed(seed_val + i)
        active_mask = _run_single_ic_mask(csr, seed_nodes, gen)  # [N] bool

        count_this_round = int(active_mask.sum().item())
        total_activated += count_this_round

        # Per-community counting via vectorised bincount
        active_comms = node_to_comm[active_mask]  # comm ids of active nodes
        valid = active_comms >= 0
        if valid.any():
            counts = torch.bincount(
                active_comms[valid], minlength=num_comms,
            ).to(torch.float64)
            comm_totals += counts
            # Threshold: community c is influenced iff counts[c]/|c| >= alpha
            comm_coverage += (counts >= alpha * comm_sizes).to(torch.float64)
            # Ramp version of the SAME indicator, from the SAME masks.
            # torch.where keeps empty communities at 1.0 exactly as the line
            # above credits them (0 >= 0), so Σ fill ≥ Σ coverage always.
            comm_fill += torch.where(
                nonempty, (counts / fill_denom).clamp(max=1.0),
                torch.ones_like(counts),
            )

    sigma_per_c    = (comm_totals   / num_simulations).tolist()
    coverage_per_c = (comm_coverage / num_simulations).tolist()  # P(σ_c/|c| ≥ 0.5)
    fill_per_c     = (comm_fill     / num_simulations).tolist()  # E[min(1,σ_c/α|c|)]
    sigma_total    = total_activated / num_simulations

    return sigma_per_c, sigma_total, coverage_per_c, fill_per_c


# ─────────────────────────────────────────────────────────────────────────────
#  Fairness metrics implementation
# ─────────────────────────────────────────────────────────────────────────────

def _compute_fairness_dict(sigma_per_c: List[float]) -> Dict[str, float]:
    """Compute all fairness metrics from per-community spread values."""
    n = len(sigma_per_c)
    if n == 0:
        return {
            "min_sigma": 0.0, "max_sigma": 0.0, "mean_sigma": 0.0,
            "std_sigma": 0.0, "gini": 0.0, "jain_index": 1.0,
            "entropy": 0.0, "coverage_ratio": 0.0, "min_max_ratio": 0.0,
        }

    vals = sorted(sigma_per_c)
    total = sum(vals)
    mean = total / n

    # ── basic stats ──────────────────────────────────────────────────────
    min_s = vals[0]
    max_s = vals[-1]
    variance = sum((v - mean) ** 2 for v in vals) / n
    std_s = math.sqrt(variance)

    # ── Gini coefficient ─────────────────────────────────────────────────
    # G = (Σ_i Σ_j |σ_i - σ_j|) / (2 * n * Σ_i σ_i)
    if total > 0:
        abs_sum = sum(abs(vals[i] - vals[j]) for i in range(n) for j in range(n))
        gini = abs_sum / (2.0 * n * total)
    else:
        gini = 0.0

    # ── Jain's fairness index ────────────────────────────────────────────
    # J = (Σ σ_c)² / (n * Σ σ_c²)
    sum_sq = sum(v * v for v in vals)
    if sum_sq > 0:
        jain = (total * total) / (n * sum_sq)
    else:
        jain = 1.0  # all zero → trivially "fair"

    # ── Normalised Shannon entropy ───────────────────────────────────────
    # H = -Σ p_c * ln(p_c) / ln(n)     where p_c = σ_c / Σ σ_c
    if total > 0 and n > 1:
        entropy_raw = 0.0
        for v in vals:
            if v > 0:
                p = v / total
                entropy_raw -= p * math.log(p)
        entropy = entropy_raw / math.log(n)
    else:
        entropy = 0.0 if n <= 1 else 0.0

    # ── coverage & min/max ratio ─────────────────────────────────────────
    covered = sum(1 for v in vals if v > 0)
    coverage_ratio = covered / n if n > 0 else 0.0
    min_max_ratio = min_s / max_s if max_s > 0 else 0.0

    return {
        "min_sigma": min_s,
        "max_sigma": max_s,
        "mean_sigma": mean,
        "std_sigma": std_s,
        "gini": gini,
        "jain_index": jain,
        "entropy": entropy,
        "coverage_ratio": coverage_ratio,
        "min_max_ratio": min_max_ratio,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    """Verify all public functions on small hand-crafted graphs."""

    # ── inline stubs (no-torch-network fallback) ─────────────────────────
    try:
        from core.types import CommunityData, GraphData, SeedSet
    except ImportError:
        @dataclass
        class GraphData:  # type: ignore[no-redef]
            edge_index: Tensor
            num_nodes: int
            edge_weight: Optional[Tensor] = None
        @dataclass
        class SeedSet:  # type: ignore[no-redef]
            nodes: Set[int]
            @property
            def k(self) -> int:
                return len(self.nodes)
        @dataclass
        class CommunityData:  # type: ignore[no-redef]
            communities: List[List[int]]
            node_to_community: Dict[int, int]

    print("=" * 64)
    print("  evaluation.py — Smoke Tests")
    print("=" * 64)

    # ── Build a small test graph ─────────────────────────────────────────
    #
    #  Community 0: {0, 1, 2}     Community 1: {3, 4, 5}
    #
    #  0 ──→ 1 ──→ 2
    #              ↓
    #  3 ──→ 4 ──→ 5
    #
    #  Edge 2→3 bridges the two communities.
    #
    ei = torch.tensor(
        [[0, 1, 2, 3, 4, 2],
         [1, 2, 3, 4, 5, 5]],
        dtype=torch.long,
    )
    w = torch.full((6,), 0.5)
    g = GraphData(edge_index=ei, num_nodes=6, edge_weight=w)
    comms = CommunityData(
        communities=[[0, 1, 2], [3, 4, 5]],
        node_to_community={0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1},
    )
    s = SeedSet(nodes={0})

    T = 2000  # enough MC rounds for stable estimates

    # ── Test 1: compute_F returns positive float ─────────────────────────
    F_val = compute_F(g, comms, s, num_simulations=T, seed=42)
    assert isinstance(F_val, float)
    assert F_val > 0.0
    print(f"✓ Test 1  compute_F:               F(S)={F_val:.4f}")

    # ── Test 2: compute_sigma_total ──────────────────────────────────────
    sigma = compute_sigma_total(g, s, num_simulations=T, seed=42)
    assert sigma >= 1.0  # at least the seed
    print(f"✓ Test 2  compute_sigma_total:      σ(S)={sigma:.4f}")

    # ── Test 3: compute_sigma_per_community ──────────────────────────────
    sigmas = compute_sigma_per_community(g, comms, s, num_simulations=T, seed=42)
    assert len(sigmas) == 2
    assert sigmas[0] >= 1.0  # seed 0 is in community 0
    print(f"✓ Test 3  compute_sigma_per_c:      σ_c={[f'{x:.2f}' for x in sigmas]}")

    # ── Test 4: consistency check — F_score = Σ coverage_per_c ──────────
    # full_evaluate runs MC once → F_score, F_log, σ_total are all consistent
    ev = full_evaluate(g, comms, s, num_simulations=T, seed=42)
    # Primary objective: F_score = Σ P(σ_c ≥ 1)  ∈ [0, |C|]
    F_from_cov = sum(ev.coverage_per_community)
    assert abs(ev.F_score - F_from_cov) < 1e-12, (
        f"Consistency failed: F_score={ev.F_score}, Σcoverage={F_from_cov}"
    )
    # Auxiliary: F_log = Σ ln(1 + σ_c)
    F_log_recomputed = sum(math.log(1.0 + sc) for sc in ev.sigma_per_community)
    assert abs(ev.F_log - F_log_recomputed) < 1e-12, (
        f"F_log consistency failed: F_log={ev.F_log}, recomputed={F_log_recomputed}"
    )
    assert abs(ev.sigma_total - sum(ev.sigma_per_community)) < 0.5, (
        "σ_total should ≈ Σ σ_c (small gap from unassigned nodes)"
    )
    print(f"✓ Test 4  full_evaluate consistency: F={ev.F_score:.4f} "
          f"({ev.coverage_pct:.1f}% comms), F_log={ev.F_log:.4f}, σ_total={ev.sigma_total:.2f}")

    # ── Test 5: empty seed set → all zeros ───────────────────────────────
    ev_empty = full_evaluate(g, comms, SeedSet(nodes=set()), num_simulations=10, seed=0)
    assert ev_empty.F_score == 0.0
    assert ev_empty.sigma_total == 0.0
    assert all(c == 0.0 for c in ev_empty.coverage_per_community)
    print("✓ Test 5  empty seed set:           F=0.0, σ=0.0, coverage=0.0")

    # ── Test 6: full activation p=1.0 ────────────────────────────────────
    # With p=1.0, all nodes activated → both communities have 3/3 = 100% ≥ 50%
    # F_score = 2.0  (2 communities, both P=1.0)
    # F_log   = 2 * ln(1+3) = 2*ln(4) ≈ 2.773  (3 nodes per community)
    g_full = GraphData(edge_index=ei, num_nodes=6, edge_weight=torch.ones(6))
    ev_full = full_evaluate(g_full, comms, SeedSet(nodes={0, 3}), num_simulations=100, seed=0)
    assert ev_full.sigma_total == 6.0
    assert ev_full.sigma_per_community == [3.0, 3.0]
    assert abs(ev_full.F_score - 2.0) < 1e-12, (
        f"Full activation: expected F=2.0 (2 communities), got {ev_full.F_score}"
    )
    assert abs(ev_full.F_log - 2.0 * math.log(4.0)) < 1e-12
    assert all(abs(c - 1.0) < 1e-12 for c in ev_full.coverage_per_community)
    print(f"✓ Test 6  full activation p=1.0:    F={ev_full.F_score:.4f}=2.0 "
          f"(both comms covered), F_log={ev_full.F_log:.4f}=2·ln(4) ✓")

    # ── Test 7: fairness metrics ─────────────────────────────────────────
    fair = ev.fairness
    assert 0.0 <= fair["gini"] <= 1.0
    assert 0.0 <= fair["jain_index"] <= 1.0
    assert 0.0 <= fair["entropy"] <= 1.0
    assert 0.0 <= fair["coverage_ratio"] <= 1.0
    print(f"✓ Test 7  fairness metrics:         Gini={fair['gini']:.4f}, Jain={fair['jain_index']:.4f}")

    # ── Test 8: perfect equality → Gini=0, Jain=1 ────────────────────────
    fair_eq = community_fairness([10.0, 10.0, 10.0])
    assert fair_eq["gini"] == 0.0
    assert fair_eq["jain_index"] == 1.0
    assert abs(fair_eq["entropy"] - 1.0) < 1e-12
    print("✓ Test 8  perfect equality:         Gini=0, Jain=1, H=1")

    # ── Test 9: maximum inequality → Gini high ──────────────────────────
    fair_ineq = community_fairness([0.0, 0.0, 100.0])
    assert fair_ineq["gini"] > 0.6
    assert fair_ineq["coverage_ratio"] < 0.5
    print(f"✓ Test 9  max inequality:           Gini={fair_ineq['gini']:.4f}, coverage={fair_ineq['coverage_ratio']:.2f}")

    # ── Test 10: marginal gain ───────────────────────────────────────────
    gain = marginal_gain_F(g, comms, SeedSet(nodes={0}), 3, num_simulations=T, seed=42)
    assert isinstance(gain, float)
    # Adding node 3 (other community seed) should improve F
    assert gain > 0.0
    print(f"✓ Test 10 marginal_gain_F(add 3):   ΔF={gain:.4f}")

    # ── Test 11: compare_methods ─────────────────────────────────────────
    methods = {
        "Seed {0}":      SeedSet(nodes={0}),
        "Seed {0,3}":    SeedSet(nodes={0, 3}),
        "Seed {0,1,3}":  SeedSet(nodes={0, 1, 3}),
    }
    ranked = compare_methods(g, comms, methods, num_simulations=T, seed=42)
    assert ranked[0].eval_result.F_score >= ranked[-1].eval_result.F_score
    print("✓ Test 11 compare_methods (ranked):")
    for r in ranked:
        print(f"          {r}")

    # ── Test 12: accepts raw List[List[int]] for communities ─────────────
    F_raw = compute_F(g, [[0,1,2],[3,4,5]], s, num_simulations=T, seed=42)  # type: ignore[arg-type]
    assert abs(F_raw - F_val) < 1e-12, (
        f"Raw list vs CommunityData mismatch: {F_raw:.6f} vs {F_val:.6f}"
    )
    print("✓ Test 12 raw community list:       matches CommunityData result")

    print("\n" + "=" * 64)
    print("  All 12 smoke tests passed ✓")
    print("=" * 64)


if __name__ == "__main__":
    _smoke_test()
