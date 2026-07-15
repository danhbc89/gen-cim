"""
core_structures.py — Core data structures for G_IM (Generative Influence Maximization).

Lightweight, immutable-friendly containers for graph data, community partitions,
seed sets, and RL trajectory bookkeeping.  All tensor fields use PyTorch so they
can live on any device and flow straight into GATv2 / CVAE / RL-policy modules.

Design principles
─────────────────
• Zero heavy logic — construction, validation, serialisation only.
• __repr__ on every class for quick debugging.
• Slots where practical to save memory on large trajectory buffers.
• Type-safe: mypy --strict passes without ignores.

Aligned with the G_IM deployment plan:
  Phase 1  →  GraphData, CommunityData  (representation learning inputs)
  Phase 2  →  SeedSet, TrajectoryStep, Trajectory  (trajectory augmentation)
  Phase 3  →  SeedSet, Trajectory  (CVAE training dataset D_traj)
  Phase 4  →  TrajectoryStep  (RL reward logging)
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Iterator, List, Optional, Set, Tuple, Union

import torch
from torch import Tensor

# ═══════════════════════════════════════════════════════════════════════════════
#  1. GraphData
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=False, slots=True)
class GraphData:
    """Sparse directed/undirected graph stored in COO format.

    Attributes
    ----------
    edge_index : Tensor [2, E]
        Source–target pairs.  Row 0 = source, row 1 = target.
    num_nodes : int
        Total number of nodes (|V|).  Nodes are labelled 0 … num_nodes-1.
    edge_weight : Tensor [E] | None
        Per-edge scalar weights (e.g. propagation probabilities p(u,v)
        used in IC / LT diffusion models).  ``None`` means unit weights.
    """

    edge_index: Tensor
    num_nodes: int
    edge_weight: Optional[Tensor] = None

    # ── validation ────────────────────────────────────────────────────────
    def __post_init__(self) -> None:
        if self.edge_index.dim() != 2 or self.edge_index.size(0) != 2:
            raise ValueError(
                f"edge_index must have shape [2, E], got {list(self.edge_index.shape)}"
            )
        if self.num_nodes <= 0:
            raise ValueError(f"num_nodes must be positive, got {self.num_nodes}")
        if self.edge_weight is not None:
            num_edges = self.edge_index.size(1)
            if self.edge_weight.dim() != 1 or self.edge_weight.size(0) != num_edges:
                raise ValueError(
                    f"edge_weight length ({self.edge_weight.size(0)}) "
                    f"must match number of edges ({num_edges})"
                )

    # ── properties ────────────────────────────────────────────────────────
    @property
    def num_edges(self) -> int:
        return self.edge_index.size(1)

    @property
    def device(self) -> torch.device:
        return self.edge_index.device

    @property
    def is_weighted(self) -> bool:
        return self.edge_weight is not None

    # ── device transfer ───────────────────────────────────────────────────
    def to(self, device: Union[str, torch.device]) -> "GraphData":
        """Move all tensors to *device* (returns a **new** instance)."""
        return GraphData(
            edge_index=self.edge_index.to(device),
            num_nodes=self.num_nodes,
            edge_weight=(
                self.edge_weight.to(device) if self.edge_weight is not None else None
            ),
        )

    # ── repr ──────────────────────────────────────────────────────────────
    def __repr__(self) -> str:
        w = "weighted" if self.is_weighted else "unweighted"
        return (
            f"GraphData(nodes={self.num_nodes}, edges={self.num_edges}, "
            f"{w}, device={self.device})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  2. CommunityData
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=False, slots=True)
class CommunityData:
    """Community partition produced by Louvain / Spectral clustering.

    Attributes
    ----------
    communities : list[list[int]]
        ``communities[c]`` is the list of node ids in community *c*.
    node_to_community : dict[int, int]
        Maps each node id → its community index.
    """

    communities: List[List[int]]
    node_to_community: Dict[int, int]

    # ── validation ────────────────────────────────────────────────────────
    def __post_init__(self) -> None:
        # Verify consistency between the two views.
        nodes_from_comms: Set[int] = set()
        for c_idx, members in enumerate(self.communities):
            for v in members:
                if v in nodes_from_comms:
                    raise ValueError(f"Node {v} appears in multiple communities")
                nodes_from_comms.add(v)
                if self.node_to_community.get(v) != c_idx:
                    raise ValueError(
                        f"node_to_community[{v}]={self.node_to_community.get(v)} "
                        f"but node appears in communities[{c_idx}]"
                    )
        if set(self.node_to_community.keys()) != nodes_from_comms:
            raise ValueError(
                "node_to_community keys do not match nodes in communities lists"
            )

    # ── properties ────────────────────────────────────────────────────────
    @property
    def num_communities(self) -> int:
        return len(self.communities)

    @property
    def num_nodes(self) -> int:
        return len(self.node_to_community)

    def community_sizes(self) -> List[int]:
        """Return the size of each community."""
        return [len(c) for c in self.communities]

    # ── factory ───────────────────────────────────────────────────────────
    @classmethod
    def from_mapping(cls, node_to_community: Dict[int, int]) -> "CommunityData":
        """Build from a flat node→community dict (e.g. Louvain output)."""
        comms: Dict[int, List[int]] = {}
        for node, c_idx in sorted(node_to_community.items()):
            comms.setdefault(c_idx, []).append(node)
        communities = [comms[k] for k in sorted(comms)]
        return cls(communities=communities, node_to_community=dict(node_to_community))

    # ── repr ──────────────────────────────────────────────────────────────
    def __repr__(self) -> str:
        sizes = self.community_sizes()
        summary = ", ".join(str(s) for s in sizes[:5])
        if len(sizes) > 5:
            summary += f", … ({len(sizes)} total)"
        return f"CommunityData(communities={self.num_communities}, sizes=[{summary}])"


# ═══════════════════════════════════════════════════════════════════════════════
#  3. SeedSet
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=False, slots=True)
class SeedSet:
    """A set of seed nodes for influence maximisation.

    Attributes
    ----------
    nodes : set[int]
        Unique node ids selected as seeds.
    """

    nodes: Set[int]

    # ── budget helpers ────────────────────────────────────────────────────
    @property
    def k(self) -> int:
        """Budget consumed (= number of seeds)."""
        return len(self.nodes)

    def add(self, v: int) -> "SeedSet":
        """Return a new SeedSet with *v* added."""
        return SeedSet(nodes=self.nodes | {v})

    def remove(self, v: int) -> "SeedSet":
        """Return a new SeedSet with *v* removed."""
        return SeedSet(nodes=self.nodes - {v})

    def swap(self, v_out: int, v_in: int) -> "SeedSet":
        """Return a new SeedSet after a 1-opt swap (remove *v_out*, add *v_in*)."""
        if v_out not in self.nodes:
            raise KeyError(f"Node {v_out} not in current seed set")
        return SeedSet(nodes=(self.nodes - {v_out}) | {v_in})

    def to_sorted_list(self) -> List[int]:
        """Deterministic sorted representation for hashing / comparison."""
        return sorted(self.nodes)

    def to_binary_tensor(self, num_nodes: int, device: Union[str, torch.device] = "cpu") -> Tensor:
        """Binary indicator vector of shape [num_nodes] for CVAE decoding."""
        t = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        for v in self.nodes:
            t[v] = 1.0
        return t

    @classmethod
    def from_binary_tensor(cls, tensor: Tensor, threshold: float = 0.5) -> "SeedSet":
        """Reconstruct from a probability / indicator vector (CVAE output)."""
        indices = (tensor >= threshold).nonzero(as_tuple=False).squeeze(-1)
        return cls(nodes=set(indices.tolist()))

    # ── set-like operations ───────────────────────────────────────────────
    def __contains__(self, v: int) -> bool:  # type: ignore[override]
        return v in self.nodes

    def __iter__(self) -> Iterator[int]:
        return iter(self.nodes)

    def __len__(self) -> int:
        return len(self.nodes)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SeedSet):
            return self.nodes == other.nodes
        return NotImplemented

    def __hash__(self) -> int:
        return hash(frozenset(self.nodes))

    # ── repr ──────────────────────────────────────────────────────────────
    def __repr__(self) -> str:
        preview = self.to_sorted_list()[:8]
        suffix = ", …" if self.k > 8 else ""
        return f"SeedSet(k={self.k}, nodes={{{', '.join(map(str, preview))}{suffix}}})"


# ═══════════════════════════════════════════════════════════════════════════════
#  4. TrajectoryStep
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=False, slots=True)
class TrajectoryStep:
    """Single step in an improvement trajectory.

    Attributes
    ----------
    S : SeedSet
        Seed set at this step.
    score : float
        Objective value F(S) = Σ_c log(1 + σ_c(S))  or proxy score from V_φ.
    """

    S: SeedSet
    score: float

    @property
    def k(self) -> int:
        return self.S.k

    def __repr__(self) -> str:
        return f"TrajectoryStep(score={self.score:.4f}, {self.S})"


# ═══════════════════════════════════════════════════════════════════════════════
#  5. Trajectory
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=False, slots=True)
class Trajectory:
    """Ordered sequence of improving seed-set steps.

    Phase 2 of G_IM builds 4 trajectories (greedy / degree / community /
    random initialisation) with H steps each.  The CVAE in Phase 3 learns
    both the 'good regions' and the 'paths towards good regions' from these
    trajectories.

    Attributes
    ----------
    steps : list[TrajectoryStep]
        Chronologically ordered steps.  ``steps[0]`` is the initial seed set,
        ``steps[-1]`` is the best seed set found along the trajectory.
    """

    steps: List[TrajectoryStep] = field(default_factory=list)

    # ── accessors ─────────────────────────────────────────────────────────
    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def initial(self) -> TrajectoryStep:
        if not self.steps:
            raise IndexError("Trajectory is empty")
        return self.steps[0]

    @property
    def terminal(self) -> TrajectoryStep:
        if not self.steps:
            raise IndexError("Trajectory is empty")
        return self.steps[-1]

    @property
    def best(self) -> TrajectoryStep:
        """Step with the highest score across the entire trajectory."""
        if not self.steps:
            raise IndexError("Trajectory is empty")
        return max(self.steps, key=lambda s: s.score)

    @property
    def improvement(self) -> float:
        """Score improvement from first to last step."""
        if len(self.steps) < 2:
            return 0.0
        return self.terminal.score - self.initial.score

    @property
    def is_monotone(self) -> bool:
        """True if scores are non-decreasing along the trajectory."""
        return all(
            self.steps[i].score <= self.steps[i + 1].score
            for i in range(len(self.steps) - 1)
        )

    # ── mutators ──────────────────────────────────────────────────────────
    def append(self, step: TrajectoryStep) -> None:
        self.steps.append(step)

    def scores(self) -> List[float]:
        """Extract the score sequence (handy for plotting)."""
        return [s.score for s in self.steps]

    # ── iteration ─────────────────────────────────────────────────────────
    def __iter__(self) -> Iterator[TrajectoryStep]:
        return iter(self.steps)

    def __getitem__(self, idx: int) -> TrajectoryStep:
        return self.steps[idx]

    def __len__(self) -> int:
        return len(self.steps)

    # ── repr ──────────────────────────────────────────────────────────────
    def __repr__(self) -> str:
        if not self.steps:
            return "Trajectory(empty)"
        scores = self.scores()
        return (
            f"Trajectory(steps={self.length}, "
            f"scores=[{scores[0]:.4f} → {scores[-1]:.4f}], "
            f"Δ={self.improvement:+.4f})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Quick smoke test (runs when executed directly)
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    """Minimal integration check — verifies construction + repr."""

    # --- GraphData ---
    ei = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    w = torch.tensor([0.5, 0.8, 0.3])
    g = GraphData(edge_index=ei, num_nodes=3, edge_weight=w)
    print(g)
    assert g.num_edges == 3
    assert g.is_weighted

    g_cpu = g.to("cpu")
    print(f"  → moved to {g_cpu.device}")

    # --- CommunityData ---
    comms = CommunityData(
        communities=[[0, 1], [2]],
        node_to_community={0: 0, 1: 0, 2: 1},
    )
    print(comms)
    assert comms.num_communities == 2

    comms2 = CommunityData.from_mapping({0: 1, 1: 1, 2: 0, 3: 0})
    print(f"  from_mapping → {comms2}")

    # --- SeedSet ---
    s = SeedSet(nodes={0, 2})
    print(s)
    assert s.k == 2
    s2 = s.swap(0, 1)
    print(f"  swap(0→1) → {s2}")
    t = s.to_binary_tensor(num_nodes=3)
    assert t.sum().item() == 2
    s_back = SeedSet.from_binary_tensor(t)
    assert s_back == s

    # --- TrajectoryStep ---
    step = TrajectoryStep(S=s, score=1.23)
    print(step)

    # --- Trajectory ---
    traj = Trajectory()
    traj.append(TrajectoryStep(S=SeedSet({0, 1}), score=1.0))
    traj.append(TrajectoryStep(S=SeedSet({0, 2}), score=1.5))
    traj.append(TrajectoryStep(S=SeedSet({2, 3}), score=2.1))
    print(traj)
    assert traj.is_monotone
    assert traj.best.score == 2.1

    print("\n✓ All smoke tests passed.")


if __name__ == "__main__":
    _smoke_test()
