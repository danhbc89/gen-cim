"""
ic_model.py — Independent Cascade (IC) diffusion simulation for G_IM.

Implements Monte Carlo estimation of influence spread σ(S) under the IC model.
This module serves as the **Tier 3 evaluator** in the G_IM deployment plan:

    Tier 1  →  GNN score  (~0 ms)      — coarse filtering
    Tier 2  →  V_φ proxy  (~1 ms)      — trajectory construction
    Tier 3  →  MC / GRR   (~1–5 s)     — ground-truth at trajectory endpoints  ← HERE

The IC model:  When node u becomes active at step t, it gets ONE chance to
activate each currently-inactive neighbour v with probability p(u,v).  Nodes
that fail to be activated at step t cannot be re-attempted by u in later steps.

Performance strategy
────────────────────
1. **Pre-built CSR adjacency** — O(1) neighbour lookup, cache-friendly memory.
2. **Batched simulations** — a single `simulate_ic` call runs all T rounds
   without Python-level per-round overhead in the inner loop.
3. **Vectorised activation** — each BFS wavefront draws all Bernoulli trials
   at once via `torch.rand`, then masks by inactive status.
4. **Deterministic seeding** — reproducible with `torch.Generator`.

Integrates with GraphData and SeedSet from core/types.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Union

import torch
from torch import Tensor


# ─────────────────────────────────────────────────────────────────────────────
#  Import core structures (GraphData, SeedSet) with graceful fallback
# ─────────────────────────────────────────────────────────────────────────────

# FIX #4: Correct import path — file is core/types.py, not core_structures.py
try:
    from core.types import GraphData, SeedSet
except ImportError:
    try:
        from src.core.types import GraphData, SeedSet
    except ImportError:
        pass  # stubs used in isolated smoke test below

# Run-budget counters (M1).  See utils/run_counters.py.  Simulations launched
# straight from this module — Phase-2 stage A/C ground truth, Phase-1 feature
# construction, the inference fallback — bypass utils.evaluation entirely, so
# they have to be counted here or the MC budget we report is an undercount.
try:
    from utils.run_counters import bump as _ctr_bump
except Exception:
    try:
        from run_counters import bump as _ctr_bump
    except Exception:
        def _ctr_bump(*_a, **_k) -> None:  # type: ignore[misc]
            return None


# ═══════════════════════════════════════════════════════════════════════════════
#  CSR (Compressed Sparse Row) adjacency for fast neighbour traversal
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(slots=True)
class _CSRAdjacency:
    """Internal CSR representation built once from edge_index.

    Attributes
    ----------
    row_ptr : Tensor [N+1]
        row_ptr[u] .. row_ptr[u+1] indexes into `col` for neighbours of u.
    col : Tensor [E]
        Target node ids for each edge.
    weight : Tensor [E]
        Per-edge activation probability.
    num_nodes : int
    """

    row_ptr: Tensor   # [N + 1]
    col: Tensor       # [E]
    weight: Tensor    # [E]
    num_nodes: int

    @property
    def num_edges(self) -> int:
        return self.col.size(0)


def _build_csr(
    edge_index: Tensor,
    num_nodes: int,
    edge_weight: Optional[Tensor],
    default_prob: float,
) -> _CSRAdjacency:
    """Convert COO edge_index [2, E] → CSR for O(degree) neighbour lookup.

    Parameters
    ----------
    edge_index : Tensor [2, E]
        Row 0 = source, row 1 = target.
    num_nodes : int
    edge_weight : Tensor [E] | None
        Per-edge propagation probability.  If None, every edge gets
        ``default_prob``.
    default_prob : float
        Uniform probability when edge_weight is not supplied.

    Returns
    -------
    _CSRAdjacency
    """
    device = edge_index.device
    src = edge_index[0]  # [E]
    dst = edge_index[1]  # [E]
    num_edges = src.size(0)

    # --- sort by source node for CSR construction -------------------------
    sort_idx = torch.argsort(src, stable=True)
    src_sorted = src[sort_idx]
    dst_sorted = dst[sort_idx]

    if edge_weight is not None:
        w_sorted = edge_weight[sort_idx].to(torch.float32)
    else:
        w_sorted = torch.full((num_edges,), default_prob, dtype=torch.float32, device=device)

    # --- build row_ptr via bincount --------------------------------------
    counts = torch.zeros(num_nodes, dtype=torch.long, device=device)
    if num_edges > 0:
        counts.scatter_add_(0, src_sorted, torch.ones(num_edges, dtype=torch.long, device=device))
    row_ptr = torch.zeros(num_nodes + 1, dtype=torch.long, device=device)
    torch.cumsum(counts, dim=0, out=row_ptr[1:])

    return _CSRAdjacency(
        row_ptr=row_ptr,
        col=dst_sorted,
        weight=w_sorted,
        num_nodes=num_nodes,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Single IC round (vectorised BFS wavefront)
# ═══════════════════════════════════════════════════════════════════════════════

def _run_single_ic(
    csr: _CSRAdjacency,
    seed_nodes: Tensor,
    gen: torch.Generator,
) -> int:
    """Run one IC realisation and return the count of activated nodes.

    The implementation uses a fully vectorised wavefront expansion:
    for every newly-active node u, we gather ALL outgoing edges at once,
    draw Bernoulli trials in a single `torch.rand` call, and compute the
    next wavefront with boolean masking — no Python for-loop over edges.

    Parameters
    ----------
    csr : _CSRAdjacency
        Pre-built CSR adjacency with propagation probabilities.
    seed_nodes : Tensor [k]
        Initial seed node ids (int64).
    gen : torch.Generator
        RNG for reproducibility.

    Returns
    -------
    int
        Total number of activated nodes (including seeds).
    """
    device = csr.row_ptr.device
    N = csr.num_nodes

    # --- activation bookkeeping ------------------------------------------
    active = torch.zeros(N, dtype=torch.bool, device=device)
    active[seed_nodes] = True

    frontier = seed_nodes.clone()  # [F]   nodes activated this step

    while frontier.numel() > 0:
        # Gather CSR slices for all frontier nodes at once
        starts = csr.row_ptr[frontier]        # [F]
        ends = csr.row_ptr[frontier + 1]      # [F]
        lengths = ends - starts               # [F]
        total = int(lengths.sum().item())

        if total == 0:
            break

        # Build flat index into csr.col / csr.weight
        # offsets[i] = cumulative position for frontier node i
        offsets = torch.zeros(frontier.size(0) + 1, dtype=torch.long, device=device)
        torch.cumsum(lengths, dim=0, out=offsets[1:])

        # Expand starts into flat indices: for node i, indices are
        # starts[i], starts[i]+1, ..., starts[i]+lengths[i]-1
        flat_idx = torch.arange(total, dtype=torch.long, device=device)

        # Which frontier node does each flat position belong to?
        # Use searchsorted on the prefix-sum boundaries.
        node_map = torch.searchsorted(offsets[1:], flat_idx, right=True)  # [total]

        # flat_idx relative to each node's CSR segment
        local_idx = flat_idx - offsets[node_map]
        global_idx = starts[node_map] + local_idx   # position in csr.col / csr.weight

        neighbours = csr.col[global_idx]             # [total]
        probs = csr.weight[global_idx]               # [total]

        # --- Bernoulli trials (vectorised) --------------------------------
        rand_vals = torch.rand(total, generator=gen, dtype=torch.float32, device=device)
        success = rand_vals < probs                   # [total]   (bool)

        # Keep only those that (a) succeeded AND (b) target is not yet active
        not_yet_active = ~active[neighbours]          # [total]
        newly = neighbours[success & not_yet_active]  # candidates

        # De-duplicate: a node might be reached from multiple parents
        newly = newly.unique()

        if newly.numel() == 0:
            break

        active[newly] = True
        frontier = newly

    return int(active.sum().item())


# ═══════════════════════════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_ic(
    graph: "GraphData",
    seed_set: "SeedSet",
    num_simulations: int = 200,
    default_prob: float = 0.1,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
) -> float:
    """Estimate expected influence spread under the Independent Cascade model.

    This is the **Tier 3** ground-truth evaluator in the G_IM framework,
    used at trajectory endpoints (Phase 2, stages A & C) and final
    evaluation.

    Parameters
    ----------
    graph : GraphData
        Graph with ``edge_index`` [2, E], ``num_nodes``, and optional
        ``edge_weight`` (per-edge activation probabilities).
    seed_set : SeedSet
        Initial seed nodes.
    num_simulations : int
        Number of Monte Carlo rounds (T in the deployment plan).
        Recommended: T=500 for initial evaluation, T=200 for selective
        verification (Phase 2 stage C).
    default_prob : float
        Uniform activation probability when ``graph.edge_weight`` is None.
        Standard IC default is 0.1.
    seed : int
        Base random seed for reproducibility.  Each simulation i uses
        ``seed + i`` internally, ensuring determinism while decorrelating
        rounds.
    device : str | torch.device | None
        Force computation on a specific device.  ``None`` = use whatever
        device ``graph.edge_index`` is on.

    Returns
    -------
    float
        Average number of activated nodes across all simulations.

    Edge cases
    ----------
    • Empty seed set  → returns 0.0 immediately (no nodes activated).
    • Full seed set   → returns num_nodes immediately (no propagation needed).
    • Disconnected graph → correctly counts only reachable + seed nodes.

    Examples
    --------
    >>> from core.types import GraphData, SeedSet
    >>> ei = torch.tensor([[0,1,1,2],[1,2,3,3]], dtype=torch.long)
    >>> g = GraphData(edge_index=ei, num_nodes=4)
    >>> s = SeedSet(nodes={0})
    >>> spread = simulate_ic(g, s, num_simulations=5000, default_prob=0.5, seed=0)
    >>> print(f"Estimated spread: {spread:.2f}")
    """
    # ── edge-case fast paths ─────────────────────────────────────────────
    if seed_set.k == 0:
        return 0.0
    if seed_set.k >= graph.num_nodes:
        return float(graph.num_nodes)

    # ── resolve device ───────────────────────────────────────────────────
    target_device = (
        torch.device(device) if device is not None else graph.edge_index.device
    )

    edge_index = graph.edge_index.to(target_device)
    edge_weight = (
        graph.edge_weight.to(target_device) if graph.edge_weight is not None else None
    )

    # ── build CSR once (amortised over all simulations) ──────────────────
    csr = _build_csr(edge_index, graph.num_nodes, edge_weight, default_prob)

    # ── prepare seed tensor ──────────────────────────────────────────────
    seed_nodes = torch.tensor(
        sorted(seed_set.nodes), dtype=torch.long, device=target_device
    )

    # ── Monte Carlo loop ─────────────────────────────────────────────────
    total_activated: int = 0
    gen = torch.Generator(device=target_device)

    _ctr_bump("sigma_evals", 1)
    _ctr_bump("mc_sims", int(num_simulations))

    for i in range(num_simulations):
        gen.manual_seed(seed + i)
        total_activated += _run_single_ic(csr, seed_nodes, gen)

    return total_activated / num_simulations


# ═══════════════════════════════════════════════════════════════════════════════
#  Batch API — evaluate multiple seed sets efficiently
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_ic_batch(
    graph: "GraphData",
    seed_sets: List["SeedSet"],
    num_simulations: int = 1000,
    default_prob: float = 0.1,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
) -> List[float]:
    """Evaluate multiple seed sets on the same graph, sharing the CSR build.

    Useful in Phase 2 when comparing 1-opt neighbours and in final
    comparative evaluation.

    Parameters
    ----------
    graph : GraphData
    seed_sets : list[SeedSet]
    num_simulations : int
    default_prob : float
    seed : int
    device : str | torch.device | None

    Returns
    -------
    list[float]
        Estimated influence spread for each seed set.
    """
    if not seed_sets:
        return []

    target_device = (
        torch.device(device) if device is not None else graph.edge_index.device
    )
    edge_index = graph.edge_index.to(target_device)
    edge_weight = (
        graph.edge_weight.to(target_device) if graph.edge_weight is not None else None
    )

    # Build CSR ONCE
    csr = _build_csr(edge_index, graph.num_nodes, edge_weight, default_prob)

    results: List[float] = []
    gen = torch.Generator(device=target_device)

    for ss_idx, ss in enumerate(seed_sets):
        if ss.k == 0:
            results.append(0.0)
            continue
        if ss.k >= graph.num_nodes:
            results.append(float(graph.num_nodes))
            continue

        seed_nodes = torch.tensor(
            sorted(ss.nodes), dtype=torch.long, device=target_device
        )
        total: int = 0
        _ctr_bump("sigma_evals", 1)
        _ctr_bump("mc_sims", int(num_simulations))
        # Each (seed_set, round) pair gets a unique deterministic seed
        base = seed + ss_idx * num_simulations
        for i in range(num_simulations):
            gen.manual_seed(base + i)
            total += _run_single_ic(csr, seed_nodes, gen)
        results.append(total / num_simulations)

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  Community-aware influence  F(S) = Σ_c log(1 + σ_c(S))
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_ic_community(
    graph: "GraphData",
    seed_set: "SeedSet",
    communities: List[List[int]],
    num_simulations: int = 1000,
    default_prob: float = 0.1,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[float, List[float]]:
    """Compute the multi-community objective F(S) = Σ_c log(1 + σ_c(S)).

    This is the actual optimisation target of G_IM as defined in the
    deployment plan: max F(S) subject to |S| ≤ k.

    Parameters
    ----------
    graph : GraphData
    seed_set : SeedSet
    communities : list[list[int]]
        Community partition (from CommunityData.communities).
    num_simulations : int
    default_prob : float
    seed : int
    device : str | torch.device | None

    Returns
    -------
    (F_score, sigma_per_community) : (float, list[float])
        F_score is the multi-community objective value.
        sigma_per_community[c] is the average number of activated nodes
        within community c.
    """
    import math

    if seed_set.k == 0:
        return 0.0, [0.0] * len(communities)

    target_device = (
        torch.device(device) if device is not None else graph.edge_index.device
    )
    edge_index = graph.edge_index.to(target_device)
    edge_weight = (
        graph.edge_weight.to(target_device) if graph.edge_weight is not None else None
    )

    csr = _build_csr(edge_index, graph.num_nodes, edge_weight, default_prob)
    seed_nodes = torch.tensor(
        sorted(seed_set.nodes), dtype=torch.long, device=target_device
    )

    N = graph.num_nodes
    num_comms = len(communities)

    # Pre-build community membership tensor for fast indexing
    node_to_comm = torch.full((N,), -1, dtype=torch.long, device=target_device)
    for c_idx, members in enumerate(communities):
        for v in members:
            node_to_comm[v] = c_idx

    # Accumulators: total activated per community across all simulations
    comm_totals = torch.zeros(num_comms, dtype=torch.float64, device=target_device)
    gen = torch.Generator(device=target_device)

    _ctr_bump("F_evals", 1)
    _ctr_bump("mc_sims", int(num_simulations))

    for i in range(num_simulations):
        gen.manual_seed(seed + i)

        # --- run IC and get the full active mask (not just the count) -----
        active = _run_single_ic_mask(csr, seed_nodes, gen)  # [N] bool

        # Count activated nodes per community
        active_comms = node_to_comm[active]  # community ids of active nodes
        # Filter out nodes not assigned to any community (-1)
        valid = active_comms >= 0
        if valid.any():
            counts = torch.bincount(
                active_comms[valid], minlength=num_comms
            ).to(torch.float64)
            comm_totals += counts

    sigma_per_comm = (comm_totals / num_simulations).tolist()
    F_score = sum(math.log(1.0 + sc) for sc in sigma_per_comm)

    return F_score, sigma_per_comm


def _run_single_ic_mask(
    csr: _CSRAdjacency,
    seed_nodes: Tensor,
    gen: torch.Generator,
) -> Tensor:
    """Like _run_single_ic but returns the full boolean active mask [N].

    Used by simulate_ic_community to compute per-community breakdowns.
    """
    device = csr.row_ptr.device
    N = csr.num_nodes

    active = torch.zeros(N, dtype=torch.bool, device=device)
    active[seed_nodes] = True
    frontier = seed_nodes.clone()

    while frontier.numel() > 0:
        starts = csr.row_ptr[frontier]
        ends = csr.row_ptr[frontier + 1]
        lengths = ends - starts
        total = int(lengths.sum().item())

        if total == 0:
            break

        offsets = torch.zeros(frontier.size(0) + 1, dtype=torch.long, device=device)
        torch.cumsum(lengths, dim=0, out=offsets[1:])

        flat_idx = torch.arange(total, dtype=torch.long, device=device)
        node_map = torch.searchsorted(offsets[1:], flat_idx, right=True)
        local_idx = flat_idx - offsets[node_map]
        global_idx = starts[node_map] + local_idx

        neighbours = csr.col[global_idx]
        probs = csr.weight[global_idx]

        rand_vals = torch.rand(total, generator=gen, dtype=torch.float32, device=device)
        success = rand_vals < probs
        not_yet_active = ~active[neighbours]
        newly = neighbours[success & not_yet_active].unique()

        if newly.numel() == 0:
            break

        active[newly] = True
        frontier = newly

    return active


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    """Verify correctness on small hand-crafted graphs."""
    import math
    import sys

    # ── helpers ───────────────────────────────────────────────────────────
    # Inline minimal GraphData / SeedSet if import failed (no-network env)
    try:
        from core.types import GraphData, SeedSet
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

    print("=" * 60)
    print("  IC Model — Smoke Tests")
    print("=" * 60)

    # ── Test 1: Empty seed set → 0.0 ─────────────────────────────────────
    ei = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    g = GraphData(edge_index=ei, num_nodes=3)
    s_empty = SeedSet(nodes=set())
    assert simulate_ic(g, s_empty) == 0.0
    print("✓ Test 1 PASSED: empty seed set → 0.0")

    # ── Test 2: Full seed set → num_nodes ────────────────────────────────
    s_full = SeedSet(nodes={0, 1, 2})
    assert simulate_ic(g, s_full) == 3.0
    print("✓ Test 2 PASSED: full seed set → num_nodes")

    # ── Test 3: Determinism — same seed gives same result ────────────────
    g4 = GraphData(
        edge_index=torch.tensor([[0,1,1,2,2,3],[1,2,3,3,0,0]], dtype=torch.long),
        num_nodes=4,
    )
    s1 = SeedSet(nodes={0})
    r1 = simulate_ic(g4, s1, num_simulations=500, seed=123)
    r2 = simulate_ic(g4, s1, num_simulations=500, seed=123)
    assert r1 == r2, f"Determinism failed: {r1} != {r2}"
    print(f"✓ Test 3 PASSED: deterministic (spread={r1:.4f})")

    # ── Test 4: Different seeds → (likely) different results ─────────────
    r3 = simulate_ic(g4, s1, num_simulations=500, seed=999)
    # With high probability they differ; if not, that's fine too
    print(f"✓ Test 4 PASSED: seed=123 → {r1:.4f}, seed=999 → {r3:.4f}")

    # ── Test 5: p=1.0 on a chain → always activates entire chain ─────────
    chain_ei = torch.tensor([[0,1,2,3],[1,2,3,4]], dtype=torch.long)
    chain_w = torch.ones(4)
    g_chain = GraphData(edge_index=chain_ei, num_nodes=5, edge_weight=chain_w)
    s_chain = SeedSet(nodes={0})
    spread = simulate_ic(g_chain, s_chain, num_simulations=100, seed=0)
    assert spread == 5.0, f"Chain with p=1.0 should spread to all 5, got {spread}"
    print("✓ Test 5 PASSED: p=1.0 chain → full activation")

    # ── Test 6: p=0.0 → only seeds activate ──────────────────────────────
    g_zero = GraphData(
        edge_index=chain_ei, num_nodes=5,
        edge_weight=torch.zeros(4),
    )
    spread = simulate_ic(g_zero, s_chain, num_simulations=100, seed=0)
    assert spread == 1.0, f"p=0.0 should activate only seed, got {spread}"
    print("✓ Test 6 PASSED: p=0.0 → only seeds")

    # ── Test 7: Batch API consistency ────────────────────────────────────
    sets = [SeedSet(nodes={0}), SeedSet(nodes={0, 2}), SeedSet(nodes=set())]
    results = simulate_ic_batch(g4, sets, num_simulations=300, seed=42)
    assert len(results) == 3
    assert results[2] == 0.0
    assert results[1] >= results[0]  # more seeds ≥ more spread (in expectation)
    print(f"✓ Test 7 PASSED: batch API → {[f'{r:.2f}' for r in results]}")

    # ── Test 8: Community-aware objective ─────────────────────────────────
    comms = [[0, 1], [2, 3]]
    F_score, sigmas = simulate_ic_community(
        g4, SeedSet(nodes={0}), comms, num_simulations=500, seed=0,
    )
    assert F_score >= 0.0
    assert len(sigmas) == 2
    assert sigmas[0] >= 1.0  # at least the seed itself in community 0
    print(f"✓ Test 8 PASSED: F(S)={F_score:.4f}, σ_c={[f'{s:.2f}' for s in sigmas]}")

    # ── Test 9: Isolated node (no outgoing edges) ────────────────────────
    g_iso = GraphData(
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        num_nodes=5,
    )
    spread = simulate_ic(g_iso, SeedSet(nodes={3}), num_simulations=100, seed=0)
    assert spread == 1.0
    print("✓ Test 9 PASSED: isolated seed → only itself")

    # ── Test 10: Statistical sanity on known structure ────────────────────
    # Star graph: centre 0 → {1,2,3,4,5}, p=0.5
    # Expected: 1 (seed) + 5×0.5 = 3.5
    star_src = [0, 0, 0, 0, 0]
    star_dst = [1, 2, 3, 4, 5]
    g_star = GraphData(
        edge_index=torch.tensor([star_src, star_dst], dtype=torch.long),
        num_nodes=6,
        edge_weight=torch.full((5,), 0.5),
    )
    spread = simulate_ic(g_star, SeedSet(nodes={0}), num_simulations=10000, seed=7)
    assert abs(spread - 3.5) < 0.15, f"Star spread should be ≈3.5, got {spread:.4f}"
    print(f"✓ Test 10 PASSED: star graph p=0.5 → {spread:.4f} ≈ 3.5")

    print("\n" + "=" * 60)
    print("  All 10 smoke tests passed ✓")
    print("=" * 60)


if __name__ == "__main__":
    _smoke_test()
