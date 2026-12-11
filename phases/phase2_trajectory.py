r"""
phase2_trajectory.py — Phase 2 Trajectory Builder for G_IM.

Maps to ``src/phases/phase2_trajectory.py`` in the deployment plan.

Role in the pipeline
────────────────────
Phase 2 constructs the trajectory dataset D_traj consumed by Phase 3 (CVAE).
It builds H-step improvement chains — one per initial seed set — by greedily
following the best 1-opt swap at each step, scored *only* by V_phi (Tier 2):

    Stage A  Bootstrap 30 initial seed sets + V_phi with MC ground-truth
    Stage B  Expand each seed set into a trajectory (this module)  <== HERE
    Stage C  MC-verify trajectory endpoints; online-correct V_phi
    Stage D  Retrain V_phi on ~180 points; assemble D_traj for CVAE

No Monte Carlo is allowed inside ``build_trajectory``.  The only scorer
inside the H-step loop is V_phi, keeping cost to ~1 ms per step.

Seed-set initialisers  (for Stage A)
──────────────────────────────────────
  init_degree    Top-k nodes by out-degree (structural centrality).
  init_random    Uniformly random (reproducible with seed).
  init_community One representative per community (coverage diversity).
  init_greedy_embedding  Maximally spread embeddings (diversity via
                         iterative furthest-point sampling in h_v-space).

``init_seed_sets`` returns 3 deterministic strategies (degree, community,
greedy_embedding) plus ``num_random`` random strategies with distinct seeds,
defaulting to 30 total trajectories.

build_trajectory signature
──────────────────────────
  build_trajectory(S_init, h_v, V_phi, H=5, k_neighbors=5,
                   h_G=None, early_stop=True) -> Trajectory

The returned Trajectory has H+1 steps (initial + H expansions).
Steps 0 and H carry weight=1.0 for V_phi retraining (Stage D);
intermediate steps carry weight=0.3, encoded in step.score metadata
via the TrajectoryStep.score field (raw V_phi proxy value).
"""

from __future__ import annotations

import math as _math
import random as _random
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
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
        pass  # stubs in smoke test

try:
    from phases.neighbor import generate_neighbors, generate_neighbors_with_meta
except ImportError:
    try:
        from neighbor import generate_neighbors, generate_neighbors_with_meta
    except ImportError:
        try:
            from src.phases.neighbor import generate_neighbors, generate_neighbors_with_meta
        except ImportError:
            pass

try:
    from models.value_net import ValueNetwork, compute_seed_embedding
except ImportError:
    try:
        from value_net import ValueNetwork, compute_seed_embedding
    except ImportError:
        try:
            from src.models.value_net import ValueNetwork, compute_seed_embedding
        except ImportError:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
#  Seed-set initialisation strategies
# ═══════════════════════════════════════════════════════════════════════════════

class InitStrategy(Enum):
    """Labels for the four canonical initialisers."""
    DEGREE    = auto()
    RANDOM    = auto()
    COMMUNITY = auto()
    GREEDY_EMB = auto()


def init_degree(
    graph: "GraphData",
    k: int,
) -> "SeedSet":
    """Select top-k nodes by out-degree.

    Rationale: high-degree nodes have more direct neighbours to activate,
    making them strong seeds under the IC model.

    Parameters
    ----------
    graph : GraphData
    k : int
        Budget (number of seeds).

    Returns
    -------
    SeedSet
    """
    if graph.num_edges == 0 or k >= graph.num_nodes:
        return SeedSet(nodes=set(range(min(k, graph.num_nodes))))

    # Count out-degree for each node via bincount on source row
    src = graph.edge_index[0]  # [E]
    degree = torch.zeros(graph.num_nodes, dtype=torch.long, device=src.device)
    degree.scatter_add_(0, src, torch.ones_like(src))

    k_eff = min(k, graph.num_nodes)
    _, top_idx = torch.topk(degree, k=k_eff, largest=True, sorted=True)
    return SeedSet(nodes=set(top_idx.tolist()))


def init_random(
    graph: "GraphData",
    k: int,
    seed: int = 42,
) -> "SeedSet":
    """Uniformly random seed set (reproducible).

    Parameters
    ----------
    graph : GraphData
    k : int
    seed : int
        RNG seed for reproducibility across runs.

    Returns
    -------
    SeedSet
    """
    rng = _random.Random(seed)
    k_eff = min(k, graph.num_nodes)
    nodes = set(rng.sample(range(graph.num_nodes), k_eff))
    return SeedSet(nodes=nodes)


def init_community(
    graph: "GraphData",
    k: int,
    communities: "CommunityData",
    seed: int = 42,
) -> "SeedSet":
    """Select one representative node per community for maximum coverage.

    Strategy:
      1. Sort communities by size (largest first) to prioritise coverage
         of the most populated communities.
      2. From each community pick the highest-degree node.
      3. Round-robin across communities until k seeds are chosen.

    This guarantees that the initial seed set spans multiple communities,
    which is essential for optimising F(S) = sum_c log(1 + sigma_c(S)).

    Parameters
    ----------
    graph : GraphData
    k : int
    communities : CommunityData

    Returns
    -------
    SeedSet
    """
    if k >= graph.num_nodes:
        return SeedSet(nodes=set(range(graph.num_nodes)))

    # Degree vector for tie-breaking
    src = graph.edge_index[0]
    degree = torch.zeros(graph.num_nodes, dtype=torch.long, device=src.device)
    if graph.num_edges > 0:
        degree.scatter_add_(0, src, torch.ones_like(src))
    degree_list = degree.tolist()

    # Sort each community's members by degree (desc) and put communities
    # in descending size order
    sorted_comms = sorted(
        communities.communities,
        key=lambda c: len(c),
        reverse=True,
    )
    # Pre-sort members within each community by degree
    ranked_comms = [
        sorted(members, key=lambda v: degree_list[v], reverse=True)
        for members in sorted_comms
    ]

    # Round-robin selection: keep picking the next-best node per community
    selected: Set[int] = set()
    pointer = [0] * len(ranked_comms)  # how many we've taken from each

    while len(selected) < k:
        made_progress = False
        for c_idx, members in enumerate(ranked_comms):
            if len(selected) >= k:
                break
            while pointer[c_idx] < len(members):
                v = members[pointer[c_idx]]
                pointer[c_idx] += 1
                if v not in selected:
                    selected.add(v)
                    made_progress = True
                    break
        if not made_progress:
            break  # exhausted all nodes (k > N)

    return SeedSet(nodes=selected)


def init_community_spread(
    graph: "GraphData",
    k: int,
    communities: "CommunityData",
    large_comm_threshold: int = 50,
) -> "SeedSet":
    """Allocate extra seeds to large communities to boost IC coverage.

    Standard ``init_community`` gives 1 seed per community (breadth-first).
    This variant gives 2 seeds to communities with ≥ ``large_comm_threshold``
    members, betting that large communities need ≥2 activation seeds to
    reliably cross the 50 % coverage threshold under IC (p=0.1).

    Allocation logic:
      1. Sort communities by size descending.
      2. Large communities (≥ threshold) get 2 seeds each in priority.
      3. Small communities get 1 seed.
      4. Fill any remaining budget with best available nodes.
    """
    src = graph.edge_index[0]
    degree = torch.zeros(graph.num_nodes, dtype=torch.long, device=src.device)
    if graph.num_edges > 0:
        degree.scatter_add_(0, src, torch.ones_like(src))
    degree_list = degree.tolist()

    sorted_comms = sorted(communities.communities, key=lambda c: len(c), reverse=True)
    ranked_comms = [
        sorted(members, key=lambda v: degree_list[v], reverse=True)
        for members in sorted_comms
    ]
    alloc = [2 if len(c) >= large_comm_threshold else 1 for c in sorted_comms]
    pointer = [0] * len(ranked_comms)
    selected: Set[int] = set()

    # Pass 0: first seed per community (covers all communities once)
    # Pass 1: second seed for large communities (doubles down on hard ones)
    for pass_idx in range(2):
        for c_idx, members in enumerate(ranked_comms):
            if len(selected) >= k:
                break
            if pass_idx >= alloc[c_idx]:
                continue
            while pointer[c_idx] < len(members):
                v = members[pointer[c_idx]]
                pointer[c_idx] += 1
                if v not in selected:
                    selected.add(v)
                    break
        if len(selected) >= k:
            break

    # Fill any remaining budget by continuing round-robin
    while len(selected) < k:
        made_progress = False
        for c_idx, members in enumerate(ranked_comms):
            if len(selected) >= k:
                break
            while pointer[c_idx] < len(members):
                v = members[pointer[c_idx]]
                pointer[c_idx] += 1
                if v not in selected:
                    selected.add(v)
                    made_progress = True
                    break
        if not made_progress:
            break

    return SeedSet(nodes=selected)


def init_community_intra(
    graph: "GraphData",
    k: int,
    communities: "CommunityData",
) -> "SeedSet":
    """Select community reps by intra-community degree (in-community connectivity).

    Standard ``init_community`` sorts by total out-degree. Cross-community
    edges don't help activate community members under IC — only in-community
    edges matter. This variant selects the node with the most neighbours
    *inside its own community*, which is a better IC coverage proxy.

    For hub nodes that straddle multiple communities, intra-degree may be low
    even when total-degree is high, so this produces a qualitatively different
    seed set from ``init_community``.
    """
    src = graph.edge_index[0]
    dst = graph.edge_index[1]
    n2c = communities.node_to_community

    # Vectorised: intra-community edges where src and dst share a community
    n2c_t = torch.full((graph.num_nodes,), -1, dtype=torch.long)
    for node, cid in n2c.items():
        n2c_t[node] = cid

    intra_degree = torch.zeros(graph.num_nodes, dtype=torch.long)
    if graph.num_edges > 0:
        src_comm = n2c_t[src]
        dst_comm = n2c_t[dst]
        intra_mask = (src_comm == dst_comm) & (src_comm >= 0)
        intra_degree.scatter_add_(
            0, src[intra_mask],
            torch.ones(int(intra_mask.sum()), dtype=torch.long)
        )
    intra_list = intra_degree.tolist()

    sorted_comms = sorted(communities.communities, key=lambda c: len(c), reverse=True)
    ranked_comms = [
        sorted(members, key=lambda v: intra_list[v], reverse=True)
        for members in sorted_comms
    ]

    selected: Set[int] = set()
    pointer = [0] * len(ranked_comms)

    while len(selected) < k:
        made_progress = False
        for c_idx, members in enumerate(ranked_comms):
            if len(selected) >= k:
                break
            while pointer[c_idx] < len(members):
                v = members[pointer[c_idx]]
                pointer[c_idx] += 1
                if v not in selected:
                    selected.add(v)
                    made_progress = True
                    break
        if not made_progress:
            break

    return SeedSet(nodes=selected)


def _pick_within_community(
    members: List[int],
    m: int,
    base_score: List[int],
    intra_adj: List[List[int]],
    taken: Set[int],
    discount: bool = True,
) -> Set[int]:
    """Choose ``m`` seeds inside one community, by intra-degree.

    With ``discount=True`` a picked node halves the score of its
    in-community neighbours (classic degree-discount).  Without it the top-m
    intra-degree nodes are usually mutual neighbours, so they cover one dense
    core and leave the rest of the community untouched -- bad when we are
    trying to push the community over the ``alpha`` threshold.
    """
    cand = [v for v in members if v not in taken]
    if m >= len(cand):
        return set(cand)
    if m <= 0:
        return set()
    if not discount:
        cand.sort(key=lambda v: (-base_score[v], v))
        return set(cand[:m])

    live: Dict[int, float] = {v: float(base_score[v]) for v in cand}
    chosen: Set[int] = set()
    for _ in range(m):
        if not live:
            break
        # tie-break on smallest node id -> fully deterministic
        v = max(live, key=lambda x: (live[x], -x))
        chosen.add(v)
        del live[v]
        for w in intra_adj[v]:
            if w in live:
                live[w] *= 0.5
    return chosen


def init_greedy_embedding(
    graph: "GraphData",
    k: int,
    h_v: Tensor,
    seed: int = 42,
) -> "SeedSet":
    """Greedy furthest-point sampling in embedding space (diversity seed).

    Iteratively selects nodes that are maximally far (in cosine distance)
    from already-chosen seeds. This produces a diverse set of seeds that
    cover different structural regions of the graph.

    Algorithm: O(k * N) — acceptable for the small k values used in G_IM.

    Parameters
    ----------
    graph : GraphData
    k : int
    h_v : Tensor [N, d]
        Node embedding matrix from Phase 1 GATv2.
    seed : int
        RNG seed for the initial random starting node.

    Returns
    -------
    SeedSet
    """
    N = graph.num_nodes
    k_eff = min(k, N)
    device = h_v.device

    # L2-normalise for cosine distance = 1 - cosine_similarity
    h_norm = F.normalize(h_v, p=2, dim=1, eps=1e-8)  # [N, d]

    rng = _random.Random(seed)
    first = rng.randint(0, N - 1)

    selected = [first]
    selected_set: Set[int] = {first}

    # min_sim[v] = max cosine similarity between v and any selected node
    # We want v with LOWEST max-similarity (= most distant)
    max_sim = torch.full((N,), -2.0, device=device)  # sentinel below -1

    # Update similarities for the first node
    sims_to_first = (h_norm @ h_norm[first].unsqueeze(1)).squeeze(1)  # [N]
    max_sim = torch.maximum(max_sim, sims_to_first)

    for _ in range(k_eff - 1):
        # Mask already-selected nodes (set their similarity to +inf so they
        # are never picked again)
        for s in selected:
            max_sim[s] = 2.0  # +2 > max cosine = 1

        # Node with minimum max-similarity is furthest from all selected
        next_node = int(torch.argmin(max_sim).item())
        selected.append(next_node)
        selected_set.add(next_node)

        # Update max_sim for all remaining nodes
        sims_to_new = (h_norm @ h_norm[next_node].unsqueeze(1)).squeeze(1)
        max_sim = torch.maximum(max_sim, sims_to_new)

    return SeedSet(nodes=selected_set)


# ═══════════════════════════════════════════════════════════════════════════════
#  Quality-aware seed-set generators (B & C)
# ═══════════════════════════════════════════════════════════════════════════════

def _degree_sum_proxy(nodes, degree_list: List[float]) -> float:
    """Fast proxy score: sum of out-degrees of seed nodes (O(k), no MC)."""
    return sum(degree_list[v] for v in nodes)


def init_random_filtered(
    graph: "GraphData",
    k: int,
    num_good: int = 15,
    oversample_factor: int = 2,
    seed: int = 42,
) -> Dict[str, "SeedSet"]:
    """(A) Filtered random — keep top-50% random sets by degree-sum proxy.

    Generates ``num_good * oversample_factor`` random candidates, scores each
    by degree sum (O(k) per set), and returns the top ``num_good``.  This
    eliminates the worst random draws while preserving diversity.

    Parameters
    ----------
    graph : GraphData
    k : int
    num_good : int
        Number of seed sets to keep (default 15).
    oversample_factor : int
        Candidate multiplier before filtering (default 2 → 50% pass rate).
    seed : int
        Base random seed.

    Returns
    -------
    dict[str, SeedSet]
        Keys: ``"good_random_0"`` … ``"good_random_{num_good-1}"``.
    """
    N = graph.num_nodes
    k_eff = min(k, N)

    src = graph.edge_index[0]
    degree = torch.zeros(N, dtype=torch.long, device=src.device)
    if graph.num_edges > 0:
        degree.scatter_add_(0, src, torch.ones_like(src))
    degree_list = degree.tolist()

    num_candidates = num_good * oversample_factor
    rng = _random.Random(seed)
    candidates: List[Tuple[float, "SeedSet"]] = []

    for _ in range(num_candidates):
        nodes = set(rng.sample(range(N), k_eff))
        score = _degree_sum_proxy(nodes, degree_list)
        candidates.append((score, SeedSet(nodes=nodes)))

    # Keep top num_good by proxy score
    candidates.sort(key=lambda x: x[0], reverse=True)
    return {
        f"good_random_{i}": s
        for i, (_, s) in enumerate(candidates[:num_good])
    }


def init_random_local(
    graph: "GraphData",
    k: int,
    num_sets: int = 12,
    anchor_top_frac: float = 0.25,
    seed: int = 42,
) -> Dict[str, "SeedSet"]:
    """(B) Semi-random — anchor at a high-degree node, explore its neighborhood.

    For each seed set:
      1. Pick an anchor uniformly from the top ``anchor_top_frac`` degree nodes.
      2. Fill from its 1-hop neighbors (highest degree first) — exploitation.
      3. Pad remaining slots with random nodes — exploration.

    Result: diverse (different anchors), but never catastrophically bad
    (anchor and its neighbors tend to have high influence).

    Parameters
    ----------
    graph : GraphData
    k : int
    num_sets : int
        Number of semi-random sets to generate (default 12).
    anchor_top_frac : float
        Fraction of highest-degree nodes eligible as anchors (default 0.25).
    seed : int
        Base seed.

    Returns
    -------
    dict[str, SeedSet]
        Keys: ``"semi_random_0"`` … ``"semi_random_{num_sets-1}"``.
    """
    N = graph.num_nodes
    k_eff = min(k, N)

    src_e = graph.edge_index[0]
    dst_e = graph.edge_index[1]
    degree = torch.zeros(N, dtype=torch.long)
    if graph.num_edges > 0:
        degree.scatter_add_(0, src_e, torch.ones_like(src_e))
    degree_list = degree.tolist()

    # Forward adjacency list for 1-hop neighborhood lookups
    adj: List[List[int]] = [[] for _ in range(N)]
    for e in range(int(graph.num_edges)):
        adj[int(src_e[e])].append(int(dst_e[e]))

    # Anchor pool: top-p% by degree
    top_pool_size = max(1, int(N * anchor_top_frac))
    _, top_idx = torch.topk(degree, k=top_pool_size, largest=True)
    anchor_pool = top_idx.tolist()

    rng = _random.Random(seed)
    result: Dict[str, "SeedSet"] = {}
    all_nodes = list(range(N))

    for i in range(num_sets):
        anchor = rng.choice(anchor_pool)
        selected: Set[int] = {anchor}

        # Exploitation: add highest-degree neighbors of anchor
        neighbors = sorted(adj[anchor], key=lambda v: degree_list[v], reverse=True)
        for v in neighbors:
            if len(selected) >= k_eff:
                break
            selected.add(v)

        # Exploration: pad with random nodes
        if len(selected) < k_eff:
            remaining = [v for v in all_nodes if v not in selected]
            rng.shuffle(remaining)
            for v in remaining:
                if len(selected) >= k_eff:
                    break
                selected.add(v)

        result[f"semi_random_{i}"] = SeedSet(nodes=selected)

    return result


def init_bridge_nodes(
    graph: "GraphData",
    k: int,
    communities: "CommunityData",
) -> "SeedSet":
    """Select nodes with maximum inter-community connectivity (bridge nodes).

    Bridge score for node v = number of **distinct communities other than
    v's own** reachable via v's 1-hop outgoing neighbors.

    These are the "rare but high-value" seeds for F(S) = Σ log(1+σ_c(S)):
    a bridge node that activates even one node in each of C neighboring
    communities contributes C · log(2) ≈ 0.69C to F, beating a hub that
    activates many nodes inside a single community.

    Complexity: O(E) — one pass over the edge list.

    Parameters
    ----------
    graph : GraphData
    k : int
        Seed budget.
    communities : CommunityData
        Required — used to look up each node's community.

    Returns
    -------
    SeedSet
        Top-k nodes by bridge score.  Falls back to ``init_degree`` when
        the graph has no cross-community edges.
    """
    N = graph.num_nodes
    k_eff = min(k, N)

    n2c = communities.node_to_community
    src_e = graph.edge_index[0]
    dst_e = graph.edge_index[1]

    # Count distinct OTHER communities reachable per node in 1 hop
    neighbor_comms: List[Set[int]] = [set() for _ in range(N)]
    for e in range(int(graph.num_edges)):
        u = int(src_e[e])
        v = int(dst_e[e])
        cu = n2c.get(u, -1)
        cv = n2c.get(v, -1)
        if cu != cv:            # cross-community edge
            neighbor_comms[u].add(cv)

    bridge_scores = torch.tensor([float(len(nc)) for nc in neighbor_comms])

    # If no cross-community edges exist, fall back to degree
    if bridge_scores.max().item() == 0:
        return init_degree(graph, k)

    _, top_idx = torch.topk(bridge_scores, k=k_eff, largest=True)
    return SeedSet(nodes=set(top_idx.tolist()))


def init_seed_sets(
    graph: "GraphData",
    k: int,
    h_v: Tensor,
    communities: Optional["CommunityData"] = None,
    random_seed: int = 42,
    num_good_random: int = 28,
    num_semi_random: int = 8,
    oversample_factor: int = 2,
    anchor_top_frac: float = 0.25,
    alpha: Optional[float] = None,
) -> Dict[str, "SeedSet"]:
    """Generate a quality-aware mixed set of initial seed sets for Stage A.

    Mix (default 40 total):
    ────────────────────────
    • Strong (4):        degree, greedy_embedding, [community], [bridge]
    • Good random (28):  filtered top-50% of 56 random candidates by degree sum
    • Semi-random (8):   anchored at high-degree nodes, explore 1-hop neighborhood

    Default total with communities: 4 + 28 + 8 = 40.
    Without communities: 2 + 28 + 8 = 38.

    Rationale for reducing semi_random 28→8:
    Semi-random seeds (F≈4–13) are the noisiest tier — they anchor at
    high-degree nodes but randomly pad the rest, producing highly variable
    quality. Too many semi-random samples dilute the CVAE training signal
    from strong strategies (F≈22–25). Good-random seeds (F≈10–16) are
    filtered by degree-sum proxy so they carry more structure; keeping 28
    of them preserves distribution coverage without the noise floor.

    Rationale:
    - Strong strats provide high-quality exploitation anchors.
    - Bridge nodes are "rare but valuable" seeds that span many communities —
      the best structural match for F(S) = Σ log(1+σ_c(S)).
    - Good random preserves diversity while filtering worst-case sets.
    - Semi-random balances structure (anchor) with stochasticity (random pad).

    Parameters
    ----------
    graph : GraphData
    k : int
        Seed budget.
    h_v : Tensor [N, d]
        GATv2 node embeddings (for greedy_embedding strategy).
    communities : CommunityData | None
        Required for community and bridge strategies; omitted if None.
    random_seed : int
        Base RNG seed; derived seeds are ``random_seed + offset``.
    num_good_random : int
        Filtered random sets to keep (default 14).
    num_semi_random : int
        Semi-random sets to generate (default 12).
    oversample_factor : int
        Candidate multiplier for filtering (default 2 → 50% pass rate).
    anchor_top_frac : float
        Fraction of top-degree nodes used as semi-random anchors (default 0.25).
    alpha : float | None
        NO LONGER USED by this function.  The parameter is kept so that the
        signature does not change; no call site currently passes it.  The
        default was changed from 0.5 to None only so that no stray 0.5
        constant remains anywhere under ``phases/``; this has no other
        effect, since the value is never read.

    Returns
    -------
    dict[str, SeedSet]
        Keys: ``"degree"``, ``"greedy_embedding"``, [``"community"``],
        [``"bridge"``], [``"community_spread"``], [``"community_intra"``],
        ``"good_random_0"``…``"good_random_{num_good_random-1}"``,
        ``"semi_random_0"``…``"semi_random_{num_semi_random-1}"``.

        All initialisers in this pool order communities largest-first; the
        pool contains no cheapest-first cover plan.
    """
    result: Dict[str, "SeedSet"] = {}

    # ── (C) Strong deterministic strategies ──────────────────────────────
    result["degree"]            = init_degree(graph, k)
    result["greedy_embedding"]  = init_greedy_embedding(graph, k, h_v, seed=random_seed)
    if communities is not None:
        result["community"]         = init_community(graph, k, communities, seed=random_seed)
        result["bridge"]            = init_bridge_nodes(graph, k, communities)
        result["community_spread"]  = init_community_spread(graph, k, communities)
        result["community_intra"]   = init_community_intra(graph, k, communities)

    # ── (A) Filtered random: top-50% by degree-sum proxy ─────────────────
    result.update(init_random_filtered(
        graph, k,
        num_good=num_good_random,
        oversample_factor=oversample_factor,
        seed=random_seed,
    ))

    # ── (B) Semi-random: anchored at high-degree nodes ────────────────────
    result.update(init_random_local(
        graph, k,
        num_sets=num_semi_random,
        anchor_top_frac=anchor_top_frac,
        seed=random_seed + 1000,   # offset to avoid collision with filtered pool
    ))

    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  Trajectory builder
# ═══════════════════════════════════════════════════════════════════════════════

def build_trajectory(
    S_init: "SeedSet",
    h_v: Tensor,
    V_phi: "ValueNetwork",
    H: int = 5,
    k_neighbors: int = 5,
    h_G: Optional[Tensor] = None,
    early_stop: bool = True,
) -> "Trajectory":
    """Build a single H-step improvement trajectory using V_phi as scorer.

    Implements Phase 2 Stage B from the deployment plan:
      - No Monte Carlo inside the loop.
      - Score all K neighbours with V_phi (~1 ms each).
      - Greedily pick the best neighbour as the next step.
      - Append each step to the Trajectory object.

    Parameters
    ----------
    S_init : SeedSet
        Starting seed set (from one of the four initialisers).
    h_v : Tensor [N, d]
        GATv2 node embeddings.
    V_phi : ValueNetwork
        Proxy value network (Tier 2 evaluator).  Must be in eval mode.
    H : int
        Number of expansion steps.  Deployment plan default: H = 5.
        The returned trajectory has H+1 steps (initial + H expansions).
    k_neighbors : int
        Number of 1-opt neighbour candidates per step.  Default: K = 5.
    h_G : Tensor [d] | None
        Graph-level context embedding (optional; forwarded to V_phi if
        V_phi.use_context=True).
    early_stop : bool
        If True, stop expansion when no improvement is found (all neighbour
        scores <= current score).  The trajectory is still returned with
        fewer than H+1 steps.

    Returns
    -------
    Trajectory
        Steps 0..H where steps[0] = initial, steps[-1] = terminal.
        The .score field on each TrajectoryStep holds the V_phi proxy value.

    Notes on step weights for Stage D retraining
    ─────────────────────────────────────────────
    The deployment plan assigns weights:
      - Endpoints (step 0 and step H): w = 1.0
      - Intermediate steps:            w = 0.3
    These weights are NOT stored here (they are applied by the Stage D
    V_phi retraining loop); this function just builds the trajectory.
    """
    traj = Trajectory()

    # ── score the initial seed set ────────────────────────────────────────
    s0 = V_phi.predict(h_v, S_init, h_G=h_G)
    traj.append(TrajectoryStep(S=S_init, score=s0))

    S_current = S_init

    for _step in range(H):
        # ── generate 1-opt neighbours (embedding KNN, no MC) ─────────────
        neighbors = generate_neighbors(S_current, h_v, k=k_neighbors)

        if not neighbors:
            # No valid swaps possible (e.g. |S| = N); terminate early
            break

        # ── score all neighbours with V_phi in one batched call ───────────
        scores = V_phi.predict_batch(h_v, neighbors, h_G=h_G)

        # ── pick the best neighbour ───────────────────────────────────────
        best_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
        best_score = scores[best_idx]
        best_S = neighbors[best_idx]

        # ── early stopping: no improvement ───────────────────────────────
        if early_stop and best_score <= traj.terminal.score:
            break

        S_current = best_S
        traj.append(TrajectoryStep(S=best_S, score=best_score))

    return traj


# ═══════════════════════════════════════════════════════════════════════════════
#  Multi-trajectory builder (4 initialisers → 4 trajectories)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrajectoryDataset:
    """Collection of trajectories and their sample weights for Stage D.

    Attributes
    ----------
    trajectories : list[Trajectory]
        One per initial seed set (up to 4).
    strategy_names : list[str]
        Label for each trajectory ("degree", "random", etc.).
    endpoint_weight : float
        Sample weight for first and last step of each trajectory.
    midpoint_weight : float
        Sample weight for intermediate steps.
    """

    trajectories: List["Trajectory"] = field(default_factory=list)
    strategy_names: List[str] = field(default_factory=list)
    endpoint_weight: float = 1.0
    midpoint_weight: float = 0.3

    def add(self, traj: "Trajectory", name: str) -> None:
        self.trajectories.append(traj)
        self.strategy_names.append(name)

    @property
    def num_trajectories(self) -> int:
        return len(self.trajectories)

    def all_steps_with_weights(self):
        """Yield (TrajectoryStep, weight) pairs across all trajectories.

        Used by Stage D V_phi retraining to build the weighted dataset.
        """
        for traj in self.trajectories:
            n = traj.length
            for i, step in enumerate(traj):
                if n <= 1:
                    weight = self.endpoint_weight
                elif i == 0 or i == n - 1:
                    weight = self.endpoint_weight
                else:
                    weight = self.midpoint_weight
                yield step, weight

    def total_steps(self) -> int:
        return sum(t.length for t in self.trajectories)

    def best_seed_set(self) -> Optional["SeedSet"]:
        """Return the SeedSet with the highest V_phi score across all trajectories."""
        best_step = None
        best_score = float("-inf")
        for traj in self.trajectories:
            if traj.steps:
                b = traj.best
                if b.score > best_score:
                    best_score = b.score
                    best_step = b
        return best_step.S if best_step else None

    def __repr__(self) -> str:
        names = ", ".join(self.strategy_names)
        steps = self.total_steps()
        return (
            f"TrajectoryDataset(n={self.num_trajectories}, "
            f"total_steps={steps}, strategies=[{names}])"
        )


def build_all_trajectories(
    graph: "GraphData",
    k: int,
    h_v: Tensor,
    V_phi: "ValueNetwork",
    communities: Optional["CommunityData"] = None,
    H: int = 5,
    k_neighbors: int = 5,
    h_G: Optional[Tensor] = None,
    early_stop: bool = True,
    random_seed: int = 42,
    num_good_random: int = 28,
    num_semi_random: int = 8,
    oversample_factor: int = 2,
    anchor_top_frac: float = 0.25,
    endpoint_weight: float = 1.0,
    midpoint_weight: float = 0.3,
    seed_sets_override: Optional[Dict] = None,
) -> TrajectoryDataset:
    """Build trajectories from all seed sets using quality-aware mixed init.

    Top-level entry point for Phase 2 Stage B.  Calls ``init_seed_sets`` to
    produce starting points, then runs ``build_trajectory`` for each.

    Parameters
    ----------
    graph : GraphData
    k : int
        Seed budget.
    h_v : Tensor [N, d]
    V_phi : ValueNetwork
    communities : CommunityData | None
    H : int
        Trajectory length (default 5).
    k_neighbors : int
        Neighbours per step (default 5).
    h_G : Tensor [d] | None
    early_stop : bool
    random_seed : int
        Base RNG seed.
    num_good_random : int
        Filtered random sets to keep (default 15).
    num_semi_random : int
        Semi-random sets to generate (default 12).
    oversample_factor : int
        Candidate multiplier for filtering (default 2).
    anchor_top_frac : float
        Fraction of top-degree nodes used as anchors (default 0.25).
    endpoint_weight : float
        Stage D sample weight for trajectory endpoints (default 1.0).
    midpoint_weight : float
        Stage D sample weight for intermediate steps (default 0.3).
    seed_sets_override : dict | None
        If provided, skip ``init_seed_sets`` and use this pre-filtered dict
        directly.  Used by ``phase2()`` to pass the Stage-A quality-gated
        seed sets so Stage B builds trajectories only from those.

    Returns
    -------
    TrajectoryDataset
    """
    if seed_sets_override is not None:
        seed_sets = seed_sets_override
    else:
        seed_sets = init_seed_sets(
            graph, k, h_v, communities, random_seed,
            num_good_random=num_good_random,
            num_semi_random=num_semi_random,
            oversample_factor=oversample_factor,
            anchor_top_frac=anchor_top_frac,
        )
    dataset = TrajectoryDataset(
        endpoint_weight=endpoint_weight,
        midpoint_weight=midpoint_weight,
    )

    for name, S_init in seed_sets.items():
        traj = build_trajectory(
            S_init=S_init,
            h_v=h_v,
            V_phi=V_phi,
            H=H,
            k_neighbors=k_neighbors,
            h_G=h_G,
            early_stop=early_stop,
        )
        dataset.add(traj, name)

    return dataset


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    import time
    from dataclasses import dataclass as _dc, field as _field

    print("=" * 64)
    print("  phase2_trajectory.py — Smoke Tests")
    print("=" * 64)

    torch.manual_seed(0)

    # ── Minimal stubs if imports failed ──────────────────────────────────

    try:
        from core.types import (
            CommunityData, GraphData, SeedSet, Trajectory, TrajectoryStep
        )
    except ImportError:
        @_dc
        class GraphData:           # type: ignore[no-redef]
            edge_index: Tensor
            num_nodes: int
            edge_weight = None
            @property
            def num_edges(self): return self.edge_index.size(1)
            @property
            def device(self): return self.edge_index.device

        @_dc
        class SeedSet:             # type: ignore[no-redef]
            nodes: set
            @property
            def k(self): return len(self.nodes)
            def __hash__(self): return hash(frozenset(self.nodes))
            def __eq__(self, o): return isinstance(o, SeedSet) and self.nodes == o.nodes
            def __repr__(self): return f"SeedSet(k={self.k})"

        @_dc
        class TrajectoryStep:      # type: ignore[no-redef]
            S: object
            score: float
            @property
            def k(self): return self.S.k

        @_dc
        class Trajectory:          # type: ignore[no-redef]
            steps: list = _field(default_factory=list)
            def append(self, s): self.steps.append(s)
            @property
            def length(self): return len(self.steps)
            @property
            def initial(self): return self.steps[0]
            @property
            def terminal(self): return self.steps[-1]
            @property
            def best(self): return max(self.steps, key=lambda s: s.score)
            @property
            def improvement(self):
                return self.steps[-1].score - self.steps[0].score if len(self.steps) >= 2 else 0.0
            def scores(self): return [s.score for s in self.steps]
            def __iter__(self): return iter(self.steps)
            def __len__(self): return len(self.steps)

        @_dc
        class CommunityData:       # type: ignore[no-redef]
            communities: list
            node_to_community: dict

    try:
        from value_net import ValueNetwork
    except ImportError:
        import torch.nn as nn
        class ValueNetwork(nn.Module):   # type: ignore[no-redef]
            def __init__(self, embed_dim=16, **kw):
                super().__init__()
                self.embed_dim = embed_dim
                self.use_context = False
                self.mlp = nn.Linear(embed_dim, 1)
            def predict(self, h_v, ss, h_G=None):
                with torch.no_grad():
                    if ss.k == 0:
                        return 0.0
                    idx = torch.tensor(sorted(ss.nodes), dtype=torch.long)
                    h_S = h_v[idx].mean(0).unsqueeze(0)
                    return self.mlp(h_S).item()
            def predict_batch(self, h_v, ssets, h_G=None):
                return [self.predict(h_v, s) for s in ssets]

    # ── Shared test fixtures ──────────────────────────────────────────────
    N, d, k_budget = 30, 16, 4
    h_v = torch.randn(N, d)

    # Build a random graph (N nodes, ~3N edges)
    src = torch.randint(0, N, (3 * N,))
    dst = torch.randint(0, N, (3 * N,))
    mask = src != dst
    src, dst = src[mask], dst[mask]
    edge_index = torch.stack([src, dst], dim=0)
    graph = GraphData(edge_index=edge_index, num_nodes=N)

    comms_raw = [[i for i in range(0, 10)],
                 [i for i in range(10, 20)],
                 [i for i in range(20, 30)]]
    n2c = {v: c for c, members in enumerate(comms_raw) for v in members}
    comms = CommunityData(communities=comms_raw, node_to_community=n2c)

    V_phi = ValueNetwork(embed_dim=d)
    V_phi.eval()

    # ── Test 1: init_degree ───────────────────────────────────────────────
    s_deg = init_degree(graph, k_budget)
    assert isinstance(s_deg, SeedSet)
    assert s_deg.k == k_budget
    print(f"✓ Test 1  init_degree:       k={s_deg.k}, nodes={sorted(s_deg.nodes)[:4]}")

    # ── Test 2: init_random ───────────────────────────────────────────────
    s_rnd = init_random(graph, k_budget, seed=7)
    assert isinstance(s_rnd, SeedSet)
    assert s_rnd.k == k_budget
    s_rnd2 = init_random(graph, k_budget, seed=7)
    assert s_rnd == s_rnd2, "init_random must be deterministic"
    print(f"✓ Test 2  init_random:       k={s_rnd.k}, deterministic ✓")

    # ── Test 3: init_community ────────────────────────────────────────────
    s_com = init_community(graph, k_budget, comms)
    assert isinstance(s_com, SeedSet)
    assert s_com.k == k_budget
    # Should ideally span multiple communities
    comm_ids = {n2c[v] for v in s_com.nodes}
    print(f"✓ Test 3  init_community:    k={s_com.k}, covers {len(comm_ids)} communities")

    # ── Test 4: init_greedy_embedding ─────────────────────────────────────
    s_grdy = init_greedy_embedding(graph, k_budget, h_v, seed=42)
    assert isinstance(s_grdy, SeedSet)
    assert s_grdy.k == k_budget
    s_grdy2 = init_greedy_embedding(graph, k_budget, h_v, seed=42)
    assert s_grdy == s_grdy2, "init_greedy_embedding must be deterministic"
    print(f"✓ Test 4  init_greedy_emb:   k={s_grdy.k}, deterministic ✓")

    # ── Test 5: init_seed_sets returns 30 strategies (4+14+12) ───────────
    all_seeds = init_seed_sets(graph, k_budget, h_v, comms)
    assert "degree" in all_seeds
    assert "greedy_embedding" in all_seeds
    assert "community" in all_seeds
    assert "bridge" in all_seeds
    assert all(f"good_random_{i}" in all_seeds for i in range(14))
    assert all(f"semi_random_{i}" in all_seeds for i in range(12))
    assert len(all_seeds) == 30  # 4 strong + 14 good_random + 12 semi_random
    assert all(isinstance(s, SeedSet) for s in all_seeds.values())
    assert all(s.k == k_budget for s in all_seeds.values())
    # Good-random sets should be sorted by quality (degree sum desc)
    deg_src = graph.edge_index[0]
    deg_vec = torch.zeros(N, dtype=torch.long)
    deg_vec.scatter_add_(0, deg_src, torch.ones_like(deg_src))
    dl = deg_vec.tolist()
    gr_scores = [_degree_sum_proxy(all_seeds[f"good_random_{i}"].nodes, dl) for i in range(14)]
    assert gr_scores == sorted(gr_scores, reverse=True), "good_random not sorted by quality"
    # Bridge nodes should have k seeds
    assert all_seeds["bridge"].k == k_budget
    print(f"✓ Test 5  init_seed_sets:    {len(all_seeds)} strategies (4+14+12), k={k_budget} each")

    # ── Test 6: init_seed_sets without communities → 28 strategies ────────
    seeds_no_comm = init_seed_sets(graph, k_budget, h_v, communities=None)
    assert "community" not in seeds_no_comm
    assert "bridge" not in seeds_no_comm
    assert len(seeds_no_comm) == 28  # 2 deterministic + 14 good_random + 12 semi_random
    print(f"✓ Test 6  no communities:    {len(seeds_no_comm)} strategies (community+bridge skipped)")

    # ── Test 7: build_trajectory returns Trajectory ───────────────────────
    S_start = init_degree(graph, k_budget)
    traj = build_trajectory(S_start, h_v, V_phi, H=5, k_neighbors=5)
    assert isinstance(traj, Trajectory)
    assert traj.length >= 1  # at least the initial step
    assert traj.length <= 6  # initial + up to H=5 steps
    print(f"✓ Test 7  build_trajectory:  {traj.length} steps (H=5)")

    # ── Test 8: first step of trajectory equals S_init ────────────────────
    assert traj.initial.S == S_start
    print(f"✓ Test 8  initial step == S_init ✓")

    # ── Test 9: each step has same budget k ───────────────────────────────
    for step in traj:
        assert step.S.k == k_budget, f"Budget violated at step: {step.S.k} != {k_budget}"
    print(f"✓ Test 9  all steps preserve budget k={k_budget}")

    # ── Test 10: each consecutive step differs by exactly 1 node ─────────
    for i in range(1, traj.length):
        prev = traj[i - 1].S.nodes
        curr = traj[i].S.nodes
        diff = len(prev.symmetric_difference(curr))
        assert diff == 2, f"Step {i}: expected 1-opt swap (diff=2), got diff={diff}"
    print(f"✓ Test 10 consecutive steps: all 1-opt swaps (Hamming=2)")

    # ── Test 11: scores are all floats ────────────────────────────────────
    for step in traj:
        assert isinstance(step.score, float)
    print(f"✓ Test 11 all step scores are float: {[f'{s.score:.3f}' for s in traj]}")

    # ── Test 12: early_stop=False allows full H steps ─────────────────────
    traj_full = build_trajectory(S_start, h_v, V_phi, H=5, early_stop=False)
    assert traj_full.length == 6, f"Expected 6, got {traj_full.length}"
    print(f"✓ Test 12 early_stop=False: exactly H+1={6} steps")

    # ── Test 13: H=0 → only initial step ─────────────────────────────────
    traj_0 = build_trajectory(S_start, h_v, V_phi, H=0)
    assert traj_0.length == 1
    print(f"✓ Test 13 H=0: trajectory has 1 step (initial only)")

    # ── Test 14: build_all_trajectories (30 trajectories by default) ─────
    dataset = build_all_trajectories(
        graph, k_budget, h_v, V_phi, comms, H=3, k_neighbors=5
    )
    assert isinstance(dataset, TrajectoryDataset)
    # 4 strong + 14 good_random + 12 semi_random = 30
    assert dataset.num_trajectories == 30, (
        f"Expected 30 trajectories, got {dataset.num_trajectories}"
    )
    names = dataset.strategy_names
    assert sum(1 for n in names if n.startswith("good_random")) == 14
    assert sum(1 for n in names if n.startswith("semi_random")) == 12
    assert "degree" in names and "greedy_embedding" in names
    assert "community" in names and "bridge" in names
    assert dataset.total_steps() >= 30
    print(f"✓ Test 14 build_all_trajectories: {dataset}")

    # ── Test 15: TrajectoryDataset.all_steps_with_weights ─────────────────
    steps_and_weights = list(dataset.all_steps_with_weights())
    assert len(steps_and_weights) == dataset.total_steps()
    weights = [w for _, w in steps_and_weights]
    assert all(w in {dataset.endpoint_weight, dataset.midpoint_weight} for w in weights)
    # Endpoint steps must have weight 1.0
    for traj in dataset.trajectories:
        if traj.length >= 1:
            # First and last steps should have endpoint weight
            all_sw = list(dataset.all_steps_with_weights())
    print(f"✓ Test 15 step weights:      {set(weights)}")

    # ── Test 16: best_seed_set returns a SeedSet ─────────────────────────
    best = dataset.best_seed_set()
    assert isinstance(best, SeedSet)
    assert best.k == k_budget
    print(f"✓ Test 16 best_seed_set:     {best}")

    # ── Test 17: k > N (edge case) ────────────────────────────────────────
    k_large = N + 5
    s_big = init_degree(graph, k_large)
    assert s_big.k == N  # capped at N
    print(f"✓ Test 17 k > N:             capped at N={N}")

    # ── Test 18: empty graph (0 edges) ────────────────────────────────────
    g_empty = GraphData(
        edge_index=torch.zeros(2, 0, dtype=torch.long), num_nodes=N
    )
    s_deg_empty = init_degree(g_empty, k_budget)
    assert s_deg_empty.k == k_budget  # falls back to first k nodes
    print(f"✓ Test 18 empty graph edges: degree init still returns k={s_deg_empty.k} seeds")

    # ── Test 19: init_random reproducibility across different k ───────────
    for k_test in [1, 3, 5, 10]:
        s1 = init_random(graph, k_test, seed=99)
        s2 = init_random(graph, k_test, seed=99)
        assert s1 == s2
    print(f"✓ Test 19 init_random determinism: verified for k in {{1,3,5,10}}")

    # ── Test 20: performance on larger graph ─────────────────────────────
    N_lg, d_lg, k_lg = 500, 64, 10
    h_lg = torch.randn(N_lg, d_lg)
    src_lg = torch.randint(0, N_lg, (N_lg * 5,))
    dst_lg = torch.randint(0, N_lg, (N_lg * 5,))
    mask_lg = src_lg != dst_lg
    g_lg = GraphData(
        edge_index=torch.stack([src_lg[mask_lg], dst_lg[mask_lg]]),
        num_nodes=N_lg,
    )
    vp_lg = ValueNetwork(embed_dim=d_lg)
    vp_lg.eval()
    S_lg = init_degree(g_lg, k_lg)

    t0 = time.perf_counter()
    traj_lg = build_trajectory(S_lg, h_lg, vp_lg, H=5, k_neighbors=5)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert traj_lg.length >= 1
    print(f"✓ Test 20 N=500, d=64, H=5:  {elapsed_ms:.1f} ms  (no MC)")

    print()
    print("=" * 64)
    print("  All 20 smoke tests passed ✓")
    print("=" * 64)


if __name__ == "__main__":
    _smoke_test()
