r"""
dataset_builder.py  —  D_traj Construction for G_IM Phase 2 Stages C & D.

Maps to ``src/phases/dataset_builder.py`` in the deployment plan.

Pipeline position
─────────────────
                      Phase 2
    ┌────────────────────────────────────────────────────────┐
    │ Stage A  4 initial seed sets  (MC T=500 on endpoints)  │
    │ Stage B  4 trajectories built with V_phi  (zero MC)    │
    │ Stage C  MC T=200 on trajectory endpoints  ←── HERE    │
    │ Stage D  assemble D_traj  +  retrain V_phi  ←── HERE   │
    └────────────────────────────────────────────────────────┘
                             ↓
                Phase 3: CVAE training on D_traj

What this module does
─────────────────────
1. For every trajectory, MC-evaluate only its FIRST and LAST steps
   (Tier 3 ground-truth).  Intermediate steps keep V_phi proxy scores
   as "soft labels" (nhãn mềm in the deployment plan).
2. Assign sample weights per the deployment plan:
      endpoint (first / last)  →  w = 1.0
      intermediate             →  w = 0.3
3. Cache every (SeedSet → F_score) MC result so repeated evaluation of
   the same seed set (e.g. the endpoint appears in two trajectories)
   costs zero additional MC calls.
4. Return a flat ``List[DataSample]`` — the D_traj dataset — suitable
   for direct use in CVAE training and V_phi retraining (Stage 2D).

Data flow:
  ``build_dataset(graph, trajectories, ...)``
      → evaluates endpoints with MC
      → fills midpoints with V_phi proxy or cached value
      → returns List[DataSample]

  ``build_dataset_from_trajectory_dataset(...)``
      → convenience wrapper for the ``TrajectoryDataset`` type from
        phase2_trajectory.py

Cache design
────────────
The cache key is ``frozenset(S.nodes)`` — a collision-free hash that
identifies a seed set regardless of insertion order.  This means:
  - Stage A endpoints shared with Stage C are evaluated only once.
  - The same seed set appearing in multiple trajectories (rare but
    possible with small graphs) is evaluated only once.
  - The cache is passed in / returned out so the caller can persist it
    across dataset-rebuild calls (e.g. during iterative CVAE training).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import (
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Set,
    Tuple,
    Union,
)

import torch
from torch import Tensor

# ─────────────────────────────────────────────────────────────────────────────
#  Sibling imports
# ─────────────────────────────────────────────────────────────────────────────

# FIX #4: Correct import path
try:
    from core.types import (
        CommunityData,
        GraphData,
        SeedSet,
        Trajectory,
        TrajectoryStep,
    )
except ImportError:
    try:
        from src.core.types import (
            CommunityData,
            GraphData,
            SeedSet,
            Trajectory,
            TrajectoryStep,
        )
    except ImportError:
        pass

try:
    from diffusion.ic_model import simulate_ic
except ImportError:
    try:
        from ic_model import simulate_ic
    except ImportError:
        try:
            from src.diffusion.ic_model import simulate_ic
        except ImportError:
            pass

try:
    from utils.evaluation import compute_F
except ImportError:
    try:
        from evaluation import compute_F
    except ImportError:
        try:
            from src.utils.evaluation import compute_F
        except ImportError:
            pass

try:
    from phases.phase2_trajectory import TrajectoryDataset
except ImportError:
    try:
        from phase2_trajectory import TrajectoryDataset
    except ImportError:
        try:
            from src.phases.phase2_trajectory import TrajectoryDataset
        except ImportError:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
#  Core data model
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class DataSample:
    """One labelled seed-set sample in D_traj.

    Attributes
    ----------
    seed_set : SeedSet
        The seed set S.
    score : float
        Ground-truth F(S) if from an endpoint (MC-evaluated), or
        V_phi proxy score if from a midpoint (soft label).
    weight : float
        Sample importance weight for V_phi retraining:
          1.0  →  endpoint (MC-verified)
          0.3  →  midpoint (soft-labelled by V_phi)
    is_mc_verified : bool
        True if score is a real MC estimate; False for V_phi proxy.
    trajectory_idx : int
        0-based index of the source trajectory.
    step_idx : int
        0-based position within that trajectory (0 = initial step).
    strategy : str
        Initialisation strategy label ("degree", "random", etc.).
    """

    seed_set: SeedSet
    score: float
    weight: float
    is_mc_verified: bool
    trajectory_idx: int
    step_idx: int
    strategy: str = ""

    def __repr__(self) -> str:
        tag = "MC" if self.is_mc_verified else "proxy"
        return (
            f"DataSample(traj={self.trajectory_idx}, step={self.step_idx}, "
            f"score={self.score:.4f}, w={self.weight}, [{tag}], "
            f"{self.seed_set})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  MC Evaluator — with frozenset-keyed cache
# ═══════════════════════════════════════════════════════════════════════════════

# Type alias: the cache maps frozenset(seed_nodes) → F(S)
MCCache = Dict[FrozenSet[int], float]


def _mc_score(
    seed_set: "SeedSet",
    graph: "GraphData",
    communities: Optional["CommunityData"],
    num_simulations: int,
    default_prob: float,
    mc_seed: int,
    device: Optional[Union[str, torch.device]],
    cache: MCCache,
) -> Tuple[float, bool]:
    """Evaluate F(S) or sigma(S) with MC, consulting the cache first.

    Returns
    -------
    (score, was_cached): the score and whether it came from cache.
    """
    key: FrozenSet[int] = frozenset(seed_set.nodes)

    if key in cache:
        return cache[key], True

    # Cache miss — run MC
    if communities is not None:
        score = compute_F(
            graph,
            communities,
            seed_set,
            num_simulations=num_simulations,
            default_prob=default_prob,
            seed=mc_seed,
            device=device,
        )
    else:
        score = simulate_ic(
            graph,
            seed_set,
            num_simulations=num_simulations,
            default_prob=default_prob,
            seed=mc_seed,
            device=device,
        )

    cache[key] = score
    return score, False


# ═══════════════════════════════════════════════════════════════════════════════
#  Core public function
# ═══════════════════════════════════════════════════════════════════════════════

def build_dataset(
    graph: "GraphData",
    trajectories: List["Trajectory"],
    communities: Optional["CommunityData"] = None,
    strategy_names: Optional[List[str]] = None,
    *,
    num_simulations: int = 200,
    default_prob: float = 0.1,
    mc_seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
    endpoint_weight: float = 1.0,
    midpoint_weight: float = 0.3,
    cache: Optional[MCCache] = None,
    use_proxy_for_midpoints: bool = True,
) -> Tuple[List[DataSample], MCCache]:
    """Build D_traj from a list of trajectories (Stage C + D).

    For each trajectory this function:
      1. Runs MC on the FIRST step (initial seed set).
      2. Runs MC on the LAST step (terminal seed set).
      3. Uses V_phi proxy scores (already stored in TrajectoryStep.score)
         for all intermediate steps — zero additional MC cost.
      4. Assigns weights: endpoints → 1.0, midpoints → 0.3.
      5. Deduplicates via the shared cache; repeated seed sets cost zero.

    Parameters
    ----------
    graph : GraphData
    trajectories : list[Trajectory]
        Raw trajectories from ``build_trajectory`` / ``build_all_trajectories``.
        Each step's ``.score`` field already holds the V_phi proxy value.
    communities : CommunityData | None
        If supplied, MC evaluates F(S) = Σ_c ln(1+σ_c).
        If None, MC evaluates plain sigma(S) via ``simulate_ic``.
    strategy_names : list[str] | None
        Optional label per trajectory.
    num_simulations : int
        MC rounds for endpoint verification.  Stage C default: T=200.
    default_prob : float
        IC edge activation probability.
    mc_seed : int
        Base RNG seed for MC (each call gets ``mc_seed + traj_idx``).
    device : str | torch.device | None
    endpoint_weight : float
        Sample weight for start/end steps (default 1.0).
    midpoint_weight : float
        Sample weight for intermediate steps (default 0.3).
    cache : MCCache | None
        Existing cache to reuse.  A new one is created if None.
        Always returned (potentially updated).
    use_proxy_for_midpoints : bool
        If True (default), midpoints keep V_phi proxy scores as soft labels.
        If False, midpoints are also MC-verified (expensive; for ablation).

    Returns
    -------
    (samples, cache) : (list[DataSample], MCCache)
        ``samples``  — the flat D_traj list for CVAE / V_phi training.
        ``cache``    — the updated MC cache (pass back in on next call).
    """
    if cache is None:
        cache = {}

    names = strategy_names or [""] * len(trajectories)
    if len(names) < len(trajectories):
        names = names + [""] * (len(trajectories) - len(names))

    samples: List[DataSample] = []

    for traj_idx, (traj, strategy) in enumerate(zip(trajectories, names)):
        if traj.length == 0:
            continue

        n_steps = traj.length
        seed_for_traj = mc_seed + traj_idx  # unique seed per trajectory

        for step_idx, step in enumerate(traj):
            is_endpoint = (step_idx == 0) or (step_idx == n_steps - 1)
            is_single   = (n_steps == 1)   # first == last

            # ── determine MC need ─────────────────────────────────────────
            need_mc = is_endpoint or (not use_proxy_for_midpoints)

            if need_mc:
                score, was_cached = _mc_score(
                    step.S,
                    graph,
                    communities,
                    num_simulations,
                    default_prob,
                    seed_for_traj,
                    device,
                    cache,
                )
                is_verified = True
            else:
                # Midpoint: use V_phi proxy stored in step.score
                score = step.score
                is_verified = False

            # ── weight assignment ─────────────────────────────────────────
            if is_single or is_endpoint:
                weight = endpoint_weight
            else:
                weight = midpoint_weight

            samples.append(
                DataSample(
                    seed_set=step.S,
                    score=score,
                    weight=weight,
                    is_mc_verified=is_verified,
                    trajectory_idx=traj_idx,
                    step_idx=step_idx,
                    strategy=strategy,
                )
            )

    return samples, cache


# ═══════════════════════════════════════════════════════════════════════════════
#  Convenience wrapper for TrajectoryDataset
# ═══════════════════════════════════════════════════════════════════════════════

def build_dataset_from_trajectory_dataset(
    graph: "GraphData",
    traj_dataset: "TrajectoryDataset",
    communities: Optional["CommunityData"] = None,
    *,
    num_simulations: int = 200,
    default_prob: float = 0.1,
    mc_seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
    cache: Optional[MCCache] = None,
    use_proxy_for_midpoints: bool = True,
) -> Tuple[List[DataSample], MCCache]:
    """Convenience wrapper that accepts a ``TrajectoryDataset`` directly.

    Inherits endpoint/midpoint weights from the dataset object itself.
    """
    return build_dataset(
        graph=graph,
        trajectories=traj_dataset.trajectories,
        communities=communities,
        strategy_names=traj_dataset.strategy_names,
        num_simulations=num_simulations,
        default_prob=default_prob,
        mc_seed=mc_seed,
        device=device,
        endpoint_weight=traj_dataset.endpoint_weight,
        midpoint_weight=traj_dataset.midpoint_weight,
        cache=cache,
        use_proxy_for_midpoints=use_proxy_for_midpoints,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Dataset statistics and conversion utilities
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class DatasetStats:
    """Summary statistics for a built D_traj dataset."""

    total_samples: int
    mc_verified: int
    proxy_labeled: int
    unique_seed_sets: int
    cache_hits: int
    cache_misses: int
    mc_calls_saved: int
    endpoint_weight: float
    midpoint_weight: float
    score_min: float
    score_max: float
    score_mean: float
    elapsed_seconds: float

    def __repr__(self) -> str:
        saved_pct = (
            100.0 * self.cache_hits / max(self.mc_verified, 1)
        )
        return (
            f"DatasetStats(\n"
            f"  total={self.total_samples}  "
            f"MC-verified={self.mc_verified}  "
            f"proxy={self.proxy_labeled}\n"
            f"  unique_seed_sets={self.unique_seed_sets}  "
            f"cache_hits={self.cache_hits} ({saved_pct:.1f}% saved)\n"
            f"  score=[{self.score_min:.3f}, {self.score_max:.3f}]  "
            f"mean={self.score_mean:.3f}\n"
            f"  elapsed={self.elapsed_seconds:.2f}s\n"
            f")"
        )


def build_dataset_with_stats(
    graph: "GraphData",
    trajectories: List["Trajectory"],
    communities: Optional["CommunityData"] = None,
    strategy_names: Optional[List[str]] = None,
    *,
    num_simulations: int = 200,
    default_prob: float = 0.1,
    mc_seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
    endpoint_weight: float = 1.0,
    midpoint_weight: float = 0.3,
    cache: Optional[MCCache] = None,
    use_proxy_for_midpoints: bool = True,
) -> Tuple[List[DataSample], MCCache, DatasetStats]:
    """Like ``build_dataset`` but also returns rich statistics.

    Useful for monitoring MC budget usage across dataset-rebuild iterations.
    """
    t0 = time.perf_counter()
    cache_before = len(cache) if cache else 0

    samples, cache = build_dataset(
        graph=graph,
        trajectories=trajectories,
        communities=communities,
        strategy_names=strategy_names,
        num_simulations=num_simulations,
        default_prob=default_prob,
        mc_seed=mc_seed,
        device=device,
        endpoint_weight=endpoint_weight,
        midpoint_weight=midpoint_weight,
        cache=cache,
        use_proxy_for_midpoints=use_proxy_for_midpoints,
    )

    elapsed = time.perf_counter() - t0
    cache_after = len(cache)

    mc_verified  = sum(1 for s in samples if s.is_mc_verified)
    proxy_labeled = sum(1 for s in samples if not s.is_mc_verified)
    unique_ss    = len({frozenset(s.seed_set.nodes) for s in samples})
    cache_misses = cache_after - cache_before
    cache_hits   = mc_verified - cache_misses

    scores = [s.score for s in samples]
    stats = DatasetStats(
        total_samples=len(samples),
        mc_verified=mc_verified,
        proxy_labeled=proxy_labeled,
        unique_seed_sets=unique_ss,
        cache_hits=max(cache_hits, 0),
        cache_misses=cache_misses,
        mc_calls_saved=max(cache_hits, 0),
        endpoint_weight=endpoint_weight,
        midpoint_weight=midpoint_weight,
        score_min=min(scores) if scores else 0.0,
        score_max=max(scores) if scores else 0.0,
        score_mean=sum(scores) / len(scores) if scores else 0.0,
        elapsed_seconds=elapsed,
    )
    return samples, cache, stats


def samples_to_tensors(
    samples: List[DataSample],
    h_v: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Convert D_traj to (h_S_batch, scores, weights) tensors for training.

    Parameters
    ----------
    samples : list[DataSample]
    h_v : Tensor [N, d]
        Node embeddings from Phase 1.

    Returns
    -------
    h_S_batch : Tensor [B, d]   mean-pooled seed embeddings
    scores    : Tensor [B]      F(S) or proxy scores
    weights   : Tensor [B]      sample importance weights
    """
    device = h_v.device
    B = len(samples)
    d = h_v.size(1)

    if B == 0:
        return (
            torch.empty(0, d, device=device),
            torch.empty(0, device=device),
            torch.empty(0, device=device),
        )

    # Build mean-pooled embeddings for each sample's seed set
    h_S_list: List[Tensor] = []
    for sample in samples:
        nodes = sorted(sample.seed_set.nodes)
        if nodes:
            idx = torch.tensor(nodes, dtype=torch.long, device=device)
            h_S_list.append(h_v[idx].mean(dim=0))
        else:
            h_S_list.append(torch.zeros(d, device=device))

    h_S_batch = torch.stack(h_S_list, dim=0)  # [B, d]
    scores    = torch.tensor([s.score  for s in samples], dtype=torch.float32, device=device)
    weights   = torch.tensor([s.weight for s in samples], dtype=torch.float32, device=device)

    return h_S_batch, scores, weights


def filter_by_mc_verified(samples: List[DataSample]) -> List[DataSample]:
    """Return only MC-verified samples (endpoints).  Useful for V_phi retraining."""
    return [s for s in samples if s.is_mc_verified]


def best_sample(samples: List[DataSample]) -> Optional[DataSample]:
    """Return the sample with the highest score (preferring MC-verified)."""
    if not samples:
        return None
    return max(samples, key=lambda s: (s.is_mc_verified, s.score))


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    import math
    from dataclasses import dataclass as _dc, field as _fld

    print("=" * 64)
    print("  dataset_builder.py — Smoke Tests")
    print("=" * 64)

    # ── Stubs ─────────────────────────────────────────────────────────────
    try:
        from core.types import (
            CommunityData, GraphData, SeedSet, Trajectory, TrajectoryStep
        )
    except ImportError:
        @_dc
        class SeedSet:            # type: ignore[no-redef]
            nodes: set
            @property
            def k(self): return len(self.nodes)
            def __hash__(self): return hash(frozenset(self.nodes))
            def __eq__(self, o): return isinstance(o, SeedSet) and self.nodes == o.nodes
            def __repr__(self): return f"SeedSet({sorted(self.nodes)})"

        @_dc
        class TrajectoryStep:     # type: ignore[no-redef]
            S: object
            score: float

        @_dc
        class Trajectory:         # type: ignore[no-redef]
            steps: list = _fld(default_factory=list)
            def append(self, s): self.steps.append(s)
            @property
            def length(self): return len(self.steps)
            def __iter__(self): return iter(self.steps)
            def __len__(self): return len(self.steps)

        @_dc
        class GraphData:          # type: ignore[no-redef]
            edge_index: object
            num_nodes: int
            edge_weight = None
            @property
            def num_edges(self): return 0

        @_dc
        class CommunityData:      # type: ignore[no-redef]
            communities: list
            node_to_community: dict

    # ── Fake MC scorer (no torch required) ───────────────────────────────
    _fake_mc_calls = {"count": 0}

    def _fake_compute_F(graph, communities, seed_set, **kw):
        _fake_mc_calls["count"] += 1
        # Deterministic score: sum of node ids  (larger = better)
        return float(sum(seed_set.nodes)) * 0.1

    def _fake_simulate_ic(graph, seed_set, **kw):
        _fake_mc_calls["count"] += 1
        return float(sum(seed_set.nodes))

    # Monkey-patch the module-level functions for testing
    import dataset_builder as _mod
    _real_compute_F   = _mod.compute_F if hasattr(_mod, "compute_F") else None
    _real_simulate_ic = _mod.simulate_ic if hasattr(_mod, "simulate_ic") else None
    _mod.compute_F   = _fake_compute_F
    _mod.simulate_ic = _fake_simulate_ic

    try:
        # Re-import the module-level functions after patching
        from dataset_builder import (
            build_dataset, build_dataset_with_stats,
            samples_to_tensors, filter_by_mc_verified, best_sample,
        )

        # ── Build a small set of trajectories ─────────────────────────────
        # Trajectory 0 (degree): steps [0,1] → [2,1] → [2,3]
        t0 = Trajectory()
        t0.append(TrajectoryStep(S=SeedSet(nodes={0, 1}), score=0.1))
        t0.append(TrajectoryStep(S=SeedSet(nodes={2, 1}), score=0.3))
        t0.append(TrajectoryStep(S=SeedSet(nodes={2, 3}), score=0.6))

        # Trajectory 1 (random): single step
        t1 = Trajectory()
        t1.append(TrajectoryStep(S=SeedSet(nodes={4, 5}), score=0.9))

        # Trajectory 2 (community): two steps
        t2 = Trajectory()
        t2.append(TrajectoryStep(S=SeedSet(nodes={0, 6}), score=0.2))
        t2.append(TrajectoryStep(S=SeedSet(nodes={7, 6}), score=0.5))

        trajectories = [t0, t1, t2]
        strategies   = ["degree", "random", "community"]

        # Fake graph/communities (not used by fake MC)
        class FakeGraph:
            num_nodes = 10
            num_edges = 0
            edge_weight = None
            edge_index = None
        graph = FakeGraph()
        comms = None  # triggers simulate_ic path

        # ── Test 1: basic build_dataset ───────────────────────────────────
        samples, cache = build_dataset(
            graph, trajectories, comms,
            strategy_names=strategies,
            num_simulations=50,
        )
        assert len(samples) > 0, "No samples produced"
        print(f"✓ Test 1  build_dataset:           {len(samples)} samples")

        # ── Test 2: total sample count matches all steps ───────────────────
        total_steps = sum(t.length for t in trajectories)
        assert len(samples) == total_steps, \
            f"Expected {total_steps} samples, got {len(samples)}"
        print(f"✓ Test 2  sample count == total steps ({total_steps})")

        # ── Test 3: endpoint weights = 1.0, midpoint weights = 0.3 ────────
        for s in samples:
            traj = trajectories[s.trajectory_idx]
            is_ep = (s.step_idx == 0) or (s.step_idx == traj.length - 1)
            if traj.length == 1:
                assert s.weight == 1.0
            elif is_ep:
                assert s.weight == 1.0, f"Endpoint weight should be 1.0, got {s.weight}"
            else:
                assert s.weight == 0.3, f"Midpoint weight should be 0.3, got {s.weight}"
        print("✓ Test 3  weights: endpoints=1.0, midpoints=0.3")

        # ── Test 4: endpoints are MC-verified, midpoints are proxy ─────────
        for s in samples:
            traj = trajectories[s.trajectory_idx]
            is_ep = (s.step_idx == 0) or (s.step_idx == traj.length - 1)
            if traj.length == 1 or is_ep:
                assert s.is_mc_verified, \
                    f"Endpoint step {s.step_idx} should be MC-verified"
            else:
                assert not s.is_mc_verified, \
                    f"Midpoint step {s.step_idx} should be proxy-labelled"
        print("✓ Test 4  MC-verified = endpoints only")

        # ── Test 5: strategy labels correctly propagated ───────────────────
        for s in samples:
            assert s.strategy == strategies[s.trajectory_idx], \
                f"Strategy mismatch: {s.strategy} vs {strategies[s.trajectory_idx]}"
        print("✓ Test 5  strategy labels propagated")

        # ── Test 6: cache avoids duplicate MC calls ────────────────────────
        _fake_mc_calls["count"] = 0
        cache2: MCCache = {}
        samples2, cache2 = build_dataset(
            graph, trajectories, comms, num_simulations=50, cache=cache2
        )
        first_build_calls = _fake_mc_calls["count"]

        # Build again with same cache — all endpoints already in cache
        _fake_mc_calls["count"] = 0
        samples3, cache2 = build_dataset(
            graph, trajectories, comms, num_simulations=50, cache=cache2
        )
        second_build_calls = _fake_mc_calls["count"]
        assert second_build_calls == 0, \
            f"Expected 0 MC calls on second build, got {second_build_calls}"
        print(f"✓ Test 6  cache: 1st build={first_build_calls} calls, "
              f"2nd build={second_build_calls} calls (0 = fully cached)")

        # ── Test 7: shared endpoint between two trajectories ──────────────
        # Both t0 and t2 have SeedSet({0,1}) and SeedSet({0,6}) as endpoints
        # but they're different sets so both should be evaluated.
        # Build a pair with IDENTICAL first steps
        t_a = Trajectory()
        t_a.append(TrajectoryStep(S=SeedSet(nodes={10, 11}), score=0.1))
        t_a.append(TrajectoryStep(S=SeedSet(nodes={10, 12}), score=0.4))

        t_b = Trajectory()
        t_b.append(TrajectoryStep(S=SeedSet(nodes={10, 11}), score=0.1))  # same!
        t_b.append(TrajectoryStep(S=SeedSet(nodes={13, 11}), score=0.6))

        _fake_mc_calls["count"] = 0
        cache3: MCCache = {}
        samples_ab, cache3 = build_dataset(
            graph, [t_a, t_b], comms, num_simulations=50, cache=cache3
        )
        shared_calls = _fake_mc_calls["count"]
        # {10,11} endpoint appears twice; should only be evaluated ONCE
        unique_eps = len(set(
            frozenset(s.seed_set.nodes)
            for s in samples_ab
            if s.is_mc_verified
        ))
        assert shared_calls == unique_eps, \
            f"Expected {unique_eps} MC calls for {unique_eps} unique endpoints, got {shared_calls}"
        print(f"✓ Test 7  shared endpoint: {shared_calls} MC calls for "
              f"{unique_eps} unique endpoints (dedup works)")

        # ── Test 8: empty trajectory is skipped ───────────────────────────
        t_empty = Trajectory()
        samples_e, _ = build_dataset(graph, [t_empty], comms, num_simulations=10)
        assert len(samples_e) == 0, "Empty trajectory should produce 0 samples"
        print("✓ Test 8  empty trajectory → 0 samples")

        # ── Test 9: build_dataset_with_stats returns DatasetStats ─────────
        samples4, cache4, stats = build_dataset_with_stats(
            graph, trajectories, comms,
            strategy_names=strategies,
            num_simulations=50,
        )
        assert stats.total_samples == len(samples4)
        assert stats.mc_verified + stats.proxy_labeled == stats.total_samples
        assert stats.score_min <= stats.score_mean <= stats.score_max
        print(f"✓ Test 9  stats: {stats.total_samples} total, "
              f"{stats.mc_verified} MC, {stats.proxy_labeled} proxy")

        # ── Test 10: samples_to_tensors produces correct shapes ───────────
        import torch as _torch
        N_nodes, d_emb = 20, 16
        h_v = _torch.randn(N_nodes, d_emb)

        # Build samples from trajectories with node ids in [0, N_nodes)
        t_small = Trajectory()
        t_small.append(TrajectoryStep(S=SeedSet(nodes={0, 1}), score=1.0))
        t_small.append(TrajectoryStep(S=SeedSet(nodes={0, 2}), score=1.5))

        sm_small, _ = build_dataset(graph, [t_small], comms, num_simulations=10)
        h_S, sc, w = samples_to_tensors(sm_small, h_v)
        assert h_S.shape == (_torch.Size([len(sm_small), d_emb]))
        assert sc.shape  == (_torch.Size([len(sm_small)]))
        assert w.shape   == (_torch.Size([len(sm_small)]))
        print(f"✓ Test 10 samples_to_tensors: h_S={tuple(h_S.shape)}, "
              f"scores={tuple(sc.shape)}, weights={tuple(w.shape)}")

        # ── Test 11: samples_to_tensors with empty list ───────────────────
        h_empty, sc_empty, w_empty = samples_to_tensors([], h_v)
        assert h_empty.shape[0] == 0
        print("✓ Test 11 empty samples_to_tensors → zero-row tensors")

        # ── Test 12: filter_by_mc_verified ────────────────────────────────
        verified = filter_by_mc_verified(samples)
        assert all(s.is_mc_verified for s in verified)
        proxy = [s for s in samples if not s.is_mc_verified]
        assert len(verified) + len(proxy) == len(samples)
        print(f"✓ Test 12 filter_by_mc_verified: {len(verified)} verified, "
              f"{len(proxy)} proxy")

        # ── Test 13: best_sample returns highest-score MC sample ──────────
        best = best_sample(samples)
        assert best is not None
        assert isinstance(best.score, float)
        # Check no MC-verified sample has higher score than best
        for s in samples:
            if s.is_mc_verified:
                assert s.score <= best.score + 1e-9
        print(f"✓ Test 13 best_sample: score={best.score:.4f}, "
              f"MC={best.is_mc_verified}")

        # ── Test 14: use_proxy_for_midpoints=False → all MC-verified ──────
        _fake_mc_calls["count"] = 0
        cache5: MCCache = {}
        samples_all_mc, _ = build_dataset(
            graph, [t0], comms,
            num_simulations=10,
            cache=cache5,
            use_proxy_for_midpoints=False,
        )
        assert all(s.is_mc_verified for s in samples_all_mc), \
            "With use_proxy_for_midpoints=False all steps should be MC-verified"
        print(f"✓ Test 14 use_proxy_for_midpoints=False: "
              f"{_fake_mc_calls['count']} MC calls for {len(samples_all_mc)} steps")

        # ── Test 15: midpoints keep V_phi proxy scores as soft labels ──────
        midpoints = [s for s in samples if not s.is_mc_verified]
        for s in midpoints:
            traj = trajectories[s.trajectory_idx]
            step = list(traj)[s.step_idx]
            assert abs(s.score - step.score) < 1e-9, \
                f"Midpoint score {s.score} should equal V_phi proxy {step.score}"
        print(f"✓ Test 15 midpoint soft labels: "
              f"{len(midpoints)} samples keep V_phi proxy scores")

        # ── Test 16: single-step trajectory → endpoint, weight=1.0 ───────
        t_single = Trajectory()
        t_single.append(TrajectoryStep(S=SeedSet(nodes={3, 4}), score=0.5))
        samples_s, _ = build_dataset(graph, [t_single], comms, num_simulations=10)
        assert len(samples_s) == 1
        assert samples_s[0].weight == 1.0
        assert samples_s[0].is_mc_verified
        print("✓ Test 16 single-step trajectory: weight=1.0, MC-verified")

        # ── Test 17: cache is passed by reference and mutated ─────────────
        cache_ref: MCCache = {}
        build_dataset(graph, [t0], comms, num_simulations=10, cache=cache_ref)
        size_after_first = len(cache_ref)
        build_dataset(graph, [t0], comms, num_simulations=10, cache=cache_ref)
        size_after_second = len(cache_ref)
        assert size_after_first == size_after_second, \
            "Cache should not grow on second identical build"
        print(f"✓ Test 17 cache persistence: {size_after_first} entries, "
              f"stable across rebuilds")

        # ── Test 18: trajectory_idx and step_idx are correct ─────────────
        for s in samples:
            assert 0 <= s.trajectory_idx < len(trajectories)
            assert 0 <= s.step_idx < trajectories[s.trajectory_idx].length
        print("✓ Test 18 trajectory_idx and step_idx bounds verified")

        print()
        print("=" * 64)
        print("  All 18 smoke tests passed ✓")
        print("=" * 64)

    finally:
        # Restore original functions
        if _real_compute_F is not None:
            _mod.compute_F = _real_compute_F
        if _real_simulate_ic is not None:
            _mod.simulate_ic = _real_simulate_ic


if __name__ == "__main__":
    _smoke_test()
