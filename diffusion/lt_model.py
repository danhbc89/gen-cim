"""
lt_model.py — Linear Threshold (LT) diffusion model for G_IM.

Maps to ``src/diffusion/lt_model.py`` in the deployment plan.

NEW FILE — absent from the original codebase.
Required for experiments comparing IC vs LT models (Section 5.2).

The LT model:
    Each node v has a random threshold θ_v ~ Uniform(0, 1).
    Node v becomes active at step t if:
        Σ_{u ∈ N(v), u active} w(u,v) / Σ_{u ∈ N(v)} w(u,v)  ≥  θ_v
    where w(u,v) is the edge weight (default: 1/in-degree).

Unlike IC, in LT a node can be activated by the cumulative effect
of all its active neighbours — not just a single one-chance trial.

Shares _build_csr from ic_model.py to avoid code duplication.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

import torch
from torch import Tensor

try:
    from core.types import GraphData, SeedSet
except ImportError:
    try:
        from src.core.types import GraphData, SeedSet
    except ImportError:
        pass

# Share CSR builder from ic_model
try:
    from diffusion.ic_model import _build_csr, _CSRAdjacency
except ImportError:
    try:
        from ic_model import _build_csr, _CSRAdjacency
    except ImportError:
        try:
            from src.diffusion.ic_model import _build_csr, _CSRAdjacency
        except ImportError:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
#  Internal single-run LT simulation
# ═══════════════════════════════════════════════════════════════════════════════

def _run_single_lt(
    csr: "_CSRAdjacency",
    seed_nodes: Tensor,
    in_weight_sum: Tensor,   # [N] total incoming weight per node
    thresholds: Tensor,      # [N] pre-drawn random thresholds for this sim
    device: torch.device,
) -> int:
    """Single LT simulation; returns count of activated nodes."""
    N = csr.num_nodes

    active = torch.zeros(N, dtype=torch.bool, device=device)
    active[seed_nodes] = True

    # Accumulated normalised influence weight reaching each node
    influence = torch.zeros(N, dtype=torch.float32, device=device)

    frontier = seed_nodes.clone()

    while frontier.numel() > 0:
        starts = csr.row_ptr[frontier]
        ends   = csr.row_ptr[frontier + 1]
        lengths = ends - starts
        total_edges = int(lengths.sum().item())

        if total_edges == 0:
            break

        offsets = torch.zeros(frontier.size(0) + 1, dtype=torch.long, device=device)
        torch.cumsum(lengths, dim=0, out=offsets[1:])

        flat_idx  = torch.arange(total_edges, dtype=torch.long, device=device)
        node_map  = torch.searchsorted(offsets[1:], flat_idx, right=True)
        local_idx = flat_idx - offsets[node_map]
        global_idx = starts[node_map] + local_idx

        neighbours = csr.col[global_idx]     # [total_edges]
        weights    = csr.weight[global_idx]  # [total_edges]

        # Only propagate to non-active neighbours
        not_active = ~active[neighbours]
        if not_active.any():
            valid_nb = neighbours[not_active]
            valid_w  = weights[not_active]
            # Normalise: w(u,v) / total_in_weight(v)
            norm_w = valid_w / in_weight_sum[valid_nb].clamp(min=1e-8)
            influence.scatter_add_(0, valid_nb, norm_w)

        # Nodes whose accumulated influence ≥ threshold become active
        newly_active_mask = (~active) & (influence >= thresholds)
        newly = newly_active_mask.nonzero(as_tuple=False).squeeze(1)

        if newly.numel() == 0:
            break

        active[newly] = True
        frontier = newly

    return int(active.sum().item())


# ═══════════════════════════════════════════════════════════════════════════════
#  Public API  — simulate_lt
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_lt(
    graph: "GraphData",
    seed_set: "SeedSet",
    num_simulations: int = 200,
    default_weight: float = 0.1,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
) -> float:
    """Estimate expected influence spread under the Linear Threshold model.

    Parameters
    ----------
    graph : GraphData
    seed_set : SeedSet
    num_simulations : int
        MC rounds T.  Default 200 (plan Stage C).
    default_weight : float
        Edge weight when ``graph.edge_weight`` is None.  Default 0.1.
        (Each node's threshold is uniform in [0,1]; with equal weights
        of 0.1, a node needs ≥10 active neighbours to activate.)
    seed : int
        Base RNG seed.
    device : str | torch.device | None

    Returns
    -------
    float
        Average activated node count across all simulations.
    """
    if seed_set.k == 0:
        return 0.0
    if seed_set.k >= graph.num_nodes:
        return float(graph.num_nodes)

    target_device = (
        torch.device(device) if device is not None else graph.edge_index.device
    )

    edge_index = graph.edge_index.to(target_device)
    edge_weight = (
        graph.edge_weight.to(target_device)
        if graph.edge_weight is not None
        else None
    )

    csr = _build_csr(edge_index, graph.num_nodes, edge_weight, default_weight)
    N = graph.num_nodes

    # Compute total incoming weight per node for threshold normalisation
    # in_weight_sum[v] = Σ w(u,v) over all u → v
    in_weight_sum = torch.zeros(N, dtype=torch.float32, device=target_device)
    in_weight_sum.scatter_add_(0, edge_index[1], csr.weight)   # [N]
    in_weight_sum = in_weight_sum.clamp(min=1.0)               # avoid div/0

    seed_nodes = torch.tensor(
        sorted(seed_set.nodes), dtype=torch.long, device=target_device
    )

    gen = torch.Generator(device=target_device)
    total = 0

    for i in range(num_simulations):
        gen.manual_seed(seed + i)
        # Each sim draws fresh per-node thresholds
        thresholds = torch.rand(N, generator=gen, dtype=torch.float32, device=target_device)
        total += _run_single_lt(csr, seed_nodes, in_weight_sum, thresholds, target_device)

    return total / num_simulations


# ═══════════════════════════════════════════════════════════════════════════════
#  Batch API — multiple seed sets share CSR build
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_lt_batch(
    graph: "GraphData",
    seed_sets: List["SeedSet"],
    num_simulations: int = 200,
    default_weight: float = 0.1,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
) -> List[float]:
    """Evaluate multiple seed sets sharing one CSR build."""
    if not seed_sets:
        return []

    target_device = (
        torch.device(device) if device is not None else graph.edge_index.device
    )
    edge_index = graph.edge_index.to(target_device)
    edge_weight = (
        graph.edge_weight.to(target_device)
        if graph.edge_weight is not None
        else None
    )

    csr = _build_csr(edge_index, graph.num_nodes, edge_weight, default_weight)
    N = graph.num_nodes

    in_weight_sum = torch.zeros(N, dtype=torch.float32, device=target_device)
    in_weight_sum.scatter_add_(0, edge_index[1], csr.weight)
    in_weight_sum = in_weight_sum.clamp(min=1.0)

    gen = torch.Generator(device=target_device)
    results: List[float] = []

    for ss_idx, ss in enumerate(seed_sets):
        if ss.k == 0:
            results.append(0.0)
            continue
        if ss.k >= N:
            results.append(float(N))
            continue

        seed_nodes = torch.tensor(
            sorted(ss.nodes), dtype=torch.long, device=target_device
        )
        base = seed + ss_idx * num_simulations
        total = 0
        for i in range(num_simulations):
            gen.manual_seed(base + i)
            thresholds = torch.rand(N, generator=gen, dtype=torch.float32,
                                    device=target_device)
            total += _run_single_lt(csr, seed_nodes, in_weight_sum, thresholds,
                                    target_device)
        results.append(total / num_simulations)

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    print("=" * 64)
    print("  lt_model.py — Smoke Tests")
    print("=" * 64)

    try:
        from core.types import GraphData, SeedSet
    except ImportError:
        from dataclasses import dataclass
        @dataclass
        class GraphData:
            edge_index: Tensor
            num_nodes: int
            edge_weight = None
            @property
            def num_edges(self): return self.edge_index.size(1)
        @dataclass
        class SeedSet:
            nodes: set
            @property
            def k(self): return len(self.nodes)

    # Test 1: empty seed set
    ei = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    g = GraphData(edge_index=ei, num_nodes=3)
    s_empty = SeedSet(nodes=set())
    assert simulate_lt(g, s_empty) == 0.0
    print("✓ Test 1  empty seed set → 0.0")

    # Test 2: full seed set
    s_full = SeedSet(nodes={0, 1, 2})
    assert simulate_lt(g, s_full) == 3.0
    print("✓ Test 2  full seed set → num_nodes")

    # Test 3: determinism
    g4 = GraphData(
        edge_index=torch.tensor([[0,1,1,2,2,3],[1,0,2,1,3,2]], dtype=torch.long),
        num_nodes=4
    )
    s1 = SeedSet(nodes={0})
    r1 = simulate_lt(g4, s1, num_simulations=500, seed=7)
    r2 = simulate_lt(g4, s1, num_simulations=500, seed=7)
    assert r1 == r2
    print(f"✓ Test 3  deterministic: spread={r1:.4f}")

    # Test 4: p=1.0 chain → full activation
    chain_ei = torch.tensor([[0,1,2,3],[1,2,3,4]], dtype=torch.long)
    chain_w  = torch.ones(4)
    g_chain  = GraphData(edge_index=chain_ei, num_nodes=5, edge_weight=chain_w)
    spread = simulate_lt(g_chain, SeedSet(nodes={0}), num_simulations=100, seed=0)
    assert spread == 5.0, f"Expected 5.0, got {spread}"
    print("✓ Test 4  p=1.0 chain → full activation")

    # Test 5: batch API
    sets = [SeedSet(nodes={0}), SeedSet(nodes={0,2}), SeedSet(nodes=set())]
    results = simulate_lt_batch(g4, sets, num_simulations=200, seed=42)
    assert len(results) == 3
    assert results[2] == 0.0
    print(f"✓ Test 5  batch: {[f'{r:.2f}' for r in results]}")

    print()
    print("=" * 64)
    print("  All 5 smoke tests passed ✓")
    print("=" * 64)


if __name__ == "__main__":
    _smoke_test()
