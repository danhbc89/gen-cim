"""
imc.py — MAF, UBG, KS, HBC, BT, MB Baselines for Multi-Community IM
======================================================================
Reference paper:
    "Influence Maximization at Community Level: A New Challenge with
    Non-submodularity", ICDCS 2019.
    DOI: https://doi.org/10.1109/ICDCS.2019.00040

Problem (same as G_IM):
    max_{|S| ≤ k}  F(S) = Σ_{c∈C} log(1 + σ_c(S))

where σ_c(S) = E[|activated nodes in community c when seeding S|] under IC.

Six algorithms from the paper
──────────────────────────────
  MAF  — Most Appearance First
         Scores nodes by activation frequency in random IC cascades, with a
         diversity bonus for nodes belonging to under-represented communities.

  UBG  — Upper Bound Greedy  (Sandwich Approximation)
         Runs CELF-greedy on both F(S) and the submodular upper bound
         h(S) = Σ_c σ_c(S), then returns whichever seed set achieves
         higher F(S).

  KS   — Knapsack-based Selection  (structural heuristic, no diffusion)
         Models each node as a "knapsack item" whose value is its
         1-hop structural community reach.  Greedy selection by marginal
         structural gain avoids all Monte Carlo.

  HBC  — High Beneficial Connection  (weighted degree heuristic)
         Scores v by its weighted out-degree to community members,
         normalised by √|C_c| so connections to smaller (harder-to-cover)
         communities receive higher weight.

  BT   — Bounded Threshold  (Algorithm 4 in paper)
         For each candidate anchor node u: pre-credits u's contribution to
         each RIC sample, then greedily selects k−1 more nodes for remaining
         un-covered samples.  Approximation ratio (1/k)(1−1/e) for h_c ≤ 2.

  MB   — MAF + BT combined  (best of both, Theorem 5 in paper)
         Runs both MAF and BT, returns the seed set with higher MC-estimated
         F(S).  Approximation guarantee Θ(√r) — tight to inapproximability.

Adaptation notes (paper → this file)
───────────────────────────────────────
  • σ_c(S)  : paper may use a different community-interaction model;
              here we use G_IM's vectorised IC engine (simulate_ic_community).
  • F(S)    : uses natural log throughout, matching G_IM convention.
  • MC      : delegated to baselines._shared.run_mc (same engine as G_IM).
  • Interface: matches greedy_kempe.py — accepts torch_geometric Data or G_IM
              GraphData, plus Dict[int, List[int]] or CommunityData.

Usage
─────
    from baselines.imc import MAF, UBG, KS, HBC, BT, MB

    # torch_geometric Data (matches other baselines)
    model = MAF(pyg_data, communities_dict, k=10, num_ric_samples=2000)
    seeds = model.infer()
    result = model.evaluate(seeds, mc_runs=10_000)

    # G_IM native types
    model = UBG.from_graph_data(graph_data, comm_data, k=10, mc_runs=500)
    seeds = model.infer()

    # MB — best of MAF and BT (paper's strongest algorithm)
    result = MB(graph_data, comm_data, k=10).run()
"""

from __future__ import annotations

import heapq
import math
import random as _random
from typing import Callable, Dict, List, Optional, Set, Tuple, Union

import torch

try:
    from torch_geometric.data import Data as PyGData
    _HAS_PYG = True
except ImportError:
    PyGData = None  # type: ignore[assignment, misc]
    _HAS_PYG = False

from baselines._shared import (
    evaluate_seed_set,
    run_mc,
    to_communities_list,
    to_graph_data,
)
from core.types import CommunityData, GraphData


# ═══════════════════════════════════════════════════════════════════════════════
#  Internal helpers (not part of the public API)
# ═══════════════════════════════════════════════════════════════════════════════

def _adj_prob(
    graph_data: GraphData,
    default_prob: float,
) -> List[List[Tuple[int, float]]]:
    """Source-indexed adjacency list of (target, activation_probability) pairs."""
    N = graph_data.num_nodes
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(N)]
    src = graph_data.edge_index[0].tolist()
    dst = graph_data.edge_index[1].tolist()
    E   = graph_data.num_edges
    w   = (graph_data.edge_weight.cpu().tolist()
           if graph_data.edge_weight is not None
           else [default_prob] * E)
    for i in range(E):
        adj[src[i]].append((dst[i], w[i]))
    return adj


def _forward_ic(
    adj: List[List[Tuple[int, float]]],
    seed: int,
    rng: _random.Random,
) -> Set[int]:
    """Single forward IC simulation from one seed node.

    Returns the set of all activated nodes (including the seed itself).
    """
    activated: Set[int] = {seed}
    frontier = [seed]
    while frontier:
        nxt: List[int] = []
        for u in frontier:
            for v, p in adj[u]:
                if v not in activated and rng.random() < p:
                    activated.add(v)
                    nxt.append(v)
        frontier = nxt
    return activated


def _celf(
    N: int,
    k: int,
    obj_fn: Callable[[List[int], int], float],
    base_seed: int = 0,
    verbose: bool = True,
    tag: str = "CELF",
) -> Tuple[List[int], float]:
    """Generic CELF-accelerated greedy for a monotone (sub)modular objective.

    At each of k steps, pops the highest-marginal-gain candidate from a
    lazy priority queue.  Marginal gains are only recomputed when the cached
    value was computed against an older version of S (flag < len(S)).

    Parameters
    ----------
    N        : number of candidate nodes (0 .. N-1)
    k        : seed budget
    obj_fn   : (seeds: List[int], mc_seed: int) -> float
    base_seed: base integer for deterministic MC seed passing
    verbose  : print per-step progress
    tag      : label shown in progress output

    Returns
    -------
    (seeds, F_value) : best seed set and its objective value
    """
    S: List[int] = []
    S_set: Set[int] = set()
    F_S: float = 0.0

    # Heap entries: (−marginal_gain, len_S_when_computed, node_id)
    heap: List[Tuple[float, int, int]] = []
    for v in range(N):
        g = obj_fn([v], base_seed + v)
        heapq.heappush(heap, (-g, 0, v))

    for step in range(k):
        while True:
            neg_g, flag, v = heapq.heappop(heap)

            if v in S_set:
                continue  # already selected

            if flag == len(S):
                # Marginal gain was computed against the current S → accept
                break

            # Recompute marginal gain against current S
            fresh = obj_fn(S + [v], base_seed + len(S) * N + v) - F_S
            heapq.heappush(heap, (-fresh, len(S), v))

        S.append(v)
        S_set.add(v)
        F_S += -neg_g

        if verbose:
            print(f"  [{tag}] step {step + 1:2d}/{k}  "
                  f"v={v:5d}  ΔF={-neg_g:.4f}  F={F_S:.4f}")

    return S, F_S


# ═══════════════════════════════════════════════════════════════════════════════
#  Helpers for BT: reverse adjacency + RIC sample with touch counts
# ═══════════════════════════════════════════════════════════════════════════════

def _adj_prob_rev(
    graph_data: GraphData,
    default_prob: float,
) -> List[List[Tuple[int, float]]]:
    """Destination-indexed reverse adjacency list of (source, prob) pairs.

    adj_rev[u] = [(v, p), ...] means original directed edge v→u with prob p.
    Used for backward BFS in RIC sample generation.
    """
    N = graph_data.num_nodes
    adj_rev: List[List[Tuple[int, float]]] = [[] for _ in range(N)]
    src = graph_data.edge_index[0].tolist()
    dst = graph_data.edge_index[1].tolist()
    E   = graph_data.num_edges
    w   = (graph_data.edge_weight.cpu().tolist()
           if graph_data.edge_weight is not None
           else [default_prob] * E)
    for i in range(E):
        adj_rev[dst[i]].append((src[i], w[i]))
    return adj_rev


def _ric_sample_with_touch(
    adj_rev: List[List[Tuple[int, float]]],
    communities_list: List[List[int]],
    rng: _random.Random,
    threshold_frac: float = 0.5,
) -> Tuple[int, int, Dict[int, int]]:
    """Generate one RIC sample (Algorithm 1, Nguyen et al. 2019) and compute
    per-node touch counts needed by BT.

    Steps
    ─────
    1. Pick a random source community C_g.
    2. Backward BFS from C_g: stochastically include incoming edges to build
       sample graph G_g (each edge (v→u) included with probability p_{vu}).
    3. For every node u that appears in G_g, count how many community members
       of C_g are reachable from u (forward DFS in G_g).

    Returns
    -------
    c_idx   : int              — source community index
    h_g     : int              — activation threshold (≥ 1)
    touched : Dict[int, int]   — node u → # community members u can reach in G_g
    """
    C     = len(communities_list)
    c_idx = rng.randint(0, C - 1)
    comm  = communities_list[c_idx]
    h_g   = max(1, int(threshold_frac * len(comm)))
    comm_set = set(comm)

    # ── Backward BFS: build G_g ────────────────────────────────────────────
    # Gg_fwd[v] = list of nodes reachable from v in the sample graph
    Gg_fwd: Dict[int, List[int]] = {}
    visited: Set[int] = set(comm)
    queue   = list(comm)
    head    = 0
    while head < len(queue):
        u = queue[head]; head += 1
        for v, p in adj_rev[u]:        # original directed edge v → u
            if rng.random() < p:
                Gg_fwd.setdefault(v, []).append(u)   # v can reach u in G_g
                if v not in visited:
                    visited.add(v)
                    queue.append(v)

    # ── Forward DFS: count community members reachable from each node ──────
    touched: Dict[int, int] = {}
    for u in visited:
        cnt  = 0
        stk  = [u]
        seen: Set[int] = {u}
        while stk:
            x = stk.pop()
            if x in comm_set:
                cnt += 1
            for y in Gg_fwd.get(x, []):
                if y not in seen:
                    seen.add(y)
                    stk.append(y)
        if cnt > 0:
            touched[u] = cnt

    return c_idx, h_g, touched


# ═══════════════════════════════════════════════════════════════════════════════
#  Shared base class
# ═══════════════════════════════════════════════════════════════════════════════

class _IMCBase:
    """Constructor + evaluate/run boilerplate shared by all four algorithms."""

    def __init__(
        self,
        graph: Union["PyGData", GraphData],
        communities: Union[CommunityData, Dict[int, List[int]]],
        k: int,
        default_prob: float = 0.1,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        # ── graph ─────────────────────────────────────────────────────────
        if isinstance(graph, GraphData):
            self.graph_data = graph
        else:
            self.graph_data = to_graph_data(graph)

        # ── communities in both list and dict forms ───────────────────────
        if isinstance(communities, CommunityData):
            self.communities_list: List[List[int]] = communities.communities
            self._comm_dict: Dict[int, List[int]] = {
                i: c for i, c in enumerate(communities.communities)
            }
        else:
            self.communities_list = to_communities_list(communities)
            self._comm_dict = dict(communities)

        # Node → community index  (for structural algorithms)
        self.node_to_comm: Dict[int, int] = {}
        for c_idx, members in enumerate(self.communities_list):
            for v in members:
                self.node_to_comm[v] = c_idx

        self.k                = k
        self.default_prob     = default_prob
        self.seed             = seed
        self.device           = device
        self.num_nodes        = self.graph_data.num_nodes
        self.num_communities  = len(self.communities_list)

    # ── factory ───────────────────────────────────────────────────────────
    @classmethod
    def from_graph_data(
        cls,
        graph_data: GraphData,
        communities: CommunityData,
        k: int,
        **kwargs,
    ) -> "_IMCBase":
        """Construct directly from G_IM native types."""
        return cls(graph_data, communities, k, **kwargs)

    # ── evaluation (identical for all four algorithms) ────────────────────
    def evaluate(
        self,
        seeds: List[int],
        mc_runs: int = 10_000,
        alpha: float = 0.5,
    ) -> Dict[str, object]:
        """Official F(S) evaluation via G_IM's vectorised MC engine.

        alpha : community activation threshold (sigma_c/|c| >= alpha).  Default
        0.5 = the paper's F(S).  MUST be forwarded by any caller running the
        alpha-sensitivity study, otherwise the number is silently computed at
        0.5 and an alpha table becomes internally inconsistent.
        """
        result = evaluate_seed_set(
            self.graph_data,
            self._comm_dict,
            seeds,
            num_simulations=mc_runs,
            default_prob=self.default_prob,
            seed=self.seed,
            device=self.device,
            alpha=alpha,
        )
        return {
            "F":           result.F_score,          # PRIMARY: E[# influenced communities]
            "F_log":       result.F_log,             # auxiliary: Σ_c ln(1+σ_c)
            "coverage_pct": result.coverage_pct,     # F / |C| × 100
            "sigma_total": result.sigma_total,
            "seeds":       seeds,
            "sigma_per_community": {
                c: result.sigma_per_community[i]
                for i, c in enumerate(sorted(self._comm_dict.keys()))
            },
        }

    def run(
        self,
        mc_runs_eval: int = 10_000,
        verbose: bool = True,
        alpha: float = 0.5,
    ) -> Dict[str, object]:
        """Convenience wrapper: infer() then evaluate()."""
        seeds = self.infer(verbose=verbose)
        return self.evaluate(seeds, mc_runs=mc_runs_eval, alpha=alpha)

    def infer(self, verbose: bool = True) -> List[int]:
        raise NotImplementedError


# ═══════════════════════════════════════════════════════════════════════════════
#  1.  MAF — Most Appearance First
# ═══════════════════════════════════════════════════════════════════════════════

class MAF(_IMCBase):
    """Most Appearance First (MAF).

    Algorithm
    ─────────
    1. Generate T Random IC (RIC) cascades, each starting from a uniformly
       random single seed node.
    2. For each node v, count how many cascades it appears in as an
       activated node: node_freq[v].
    3. For each community c, compute community saturation sat_c = fraction
       of cascades in which community c had at least one activation.
    4. Final score:  score(v) = node_freq[v]/T  ×  1/(1 + sat_{com(v)})
       The diversity factor 1/(1+sat_c) gives higher weight to nodes in
       communities that are rarely covered by random cascades — these
       communities need explicit seeds to achieve non-zero σ_c(S).
    5. Return the k nodes with the highest score.

    Complexity
    ──────────
    O(T × (N + E))  —  T forward IC simulations over the full graph.

    Parameters
    ----------
    graph           : torch_geometric Data or GraphData
    communities     : Dict[int, List[int]] or CommunityData
    k               : seed budget
    num_ric_samples : T  number of RIC cascades (default 1000)
    default_prob    : edge activation probability when no edge weights
    seed            : RNG seed for reproducibility
    device          : unused (simulations in pure Python for portability)
    """

    def __init__(
        self,
        graph: Union["PyGData", GraphData],
        communities: Union[CommunityData, Dict[int, List[int]]],
        k: int,
        num_ric_samples: int = 1_000,
        default_prob: float = 0.1,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        super().__init__(graph, communities, k, default_prob, seed, device)
        self.num_ric_samples = num_ric_samples

    def _compute_scores(self, verbose: bool) -> List[float]:
        N   = self.num_nodes
        C   = self.num_communities
        adj = _adj_prob(self.graph_data, self.default_prob)
        rng = _random.Random(self.seed)

        node_freq  = [0] * N   # activation count per node
        comm_cover = [0] * C   # cascade count where community c is covered

        if verbose:
            print(f"[MAF] Generating {self.num_ric_samples} RIC samples  "
                  f"(N={N}, E={self.graph_data.num_edges})")

        total_activated = 0
        for _ in range(self.num_ric_samples):
            u = rng.randint(0, N - 1)
            activated = _forward_ic(adj, u, rng)
            total_activated += len(activated)

            covered: Set[int] = set()
            for v in activated:
                node_freq[v] += 1
                c = self.node_to_comm.get(v, -1)
                if c >= 0:
                    covered.add(c)
            for c in covered:
                comm_cover[c] += 1

        T = self.num_ric_samples
        if verbose:
            print(f"  avg cascade size: {total_activated / T:.1f} nodes")

        # Community saturation: fraction of samples where c was covered
        sat = [comm_cover[c] / T for c in range(C)]

        # score(v) = node_frequency × community_diversity_bonus
        scores: List[float] = []
        for v in range(N):
            freq = node_freq[v] / T
            c    = self.node_to_comm.get(v, -1)
            div  = 1.0 / (1.0 + sat[c]) if c >= 0 else 1.0
            scores.append(freq * div)

        return scores

    def infer(self, verbose: bool = True) -> List[int]:
        """Rank nodes by MAF score and return the top-k as seeds."""
        if verbose:
            print(f"\n[MAF] k={self.k}  N={self.num_nodes}  "
                  f"C={self.num_communities}  T={self.num_ric_samples}")

        scores = self._compute_scores(verbose=verbose)
        ranked = sorted(range(self.num_nodes),
                        key=lambda v: scores[v], reverse=True)
        seeds  = ranked[: self.k]

        if verbose:
            top = [f"v{v}={scores[v]:.4f}" for v in seeds[:5]]
            print(f"[MAF] Top-5: {', '.join(top)}")
            print(f"[MAF] Seeds: {seeds}")

        return seeds


# ═══════════════════════════════════════════════════════════════════════════════
#  2.  UBG — Upper Bound Greedy  (Sandwich Approximation)
# ═══════════════════════════════════════════════════════════════════════════════

class UBG(_IMCBase):
    """Upper Bound Greedy — Sandwich Approximation (strongest in the paper).

    Algorithm
    ─────────
    The Sandwich Approximation (Wilder et al. / Lu et al.) for a target
    function F that may be non-submodular:

        1. Identify a submodular upper bound h(S) ≥ F(S) for all S.
        2. Run CELF-greedy on h  → S_upper.
        3. Run CELF-greedy on F  → S_direct.
        4. Return  argmax_{S ∈ {S_upper, S_direct}}  F(S).

    For our objective F(S) = Σ_c log(1 + σ_c(S)):
        • log(1 + x) ≤ x  for all x ≥ 0.
        • Hence  h(S) = Σ_c σ_c(S) = σ_total(S)  is a submodular upper bound.

    Greedy on h optimises total influence spread (classic IM), which may
    select a different—and sometimes better—seed set than direct F-greedy.
    The sandwich guarantee is: F(returned) ≥ (1-1/e) × OPT  if F is
    submodular; for non-submodular F the guarantee weakens, but empirical
    performance is strong.

    Complexity
    ──────────
    O(2 × k × N/lazy_factor × mc_runs × (N+E))
    CELF typically reduces evaluations by 100–700× vs. plain greedy.

    Parameters
    ----------
    graph       : torch_geometric Data or GraphData
    communities : Dict[int, List[int]] or CommunityData
    k           : seed budget
    mc_runs     : MC simulations per candidate evaluation (default 1000)
    default_prob, seed, device: as above
    """

    def __init__(
        self,
        graph: Union["PyGData", GraphData],
        communities: Union[CommunityData, Dict[int, List[int]]],
        k: int,
        mc_runs: int = 1_000,
        default_prob: float = 0.1,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        super().__init__(graph, communities, k, default_prob, seed, device)
        self.mc_runs = mc_runs

    # ── Objective wrappers for CELF ────────────────────────────────────────

    def _obj_F(self, seeds: List[int], mc_seed: int) -> float:
        """F(S) = Σ_c log(1 + σ_c(S)) — actual objective."""
        if not seeds:
            return 0.0
        F_val, _ = run_mc(
            self.graph_data, self.communities_list, seeds,
            num_simulations=self.mc_runs,
            default_prob=self.default_prob,
            seed=mc_seed,
            device=self.device,
        )
        return F_val

    def _obj_upper(self, seeds: List[int], mc_seed: int) -> float:
        """h(S) = Σ_c σ_c(S)  — submodular upper bound of F(S)."""
        if not seeds:
            return 0.0
        _, sigma_c = run_mc(
            self.graph_data, self.communities_list, seeds,
            num_simulations=self.mc_runs,
            default_prob=self.default_prob,
            seed=mc_seed,
            device=self.device,
        )
        return float(sum(sigma_c))

    def infer(self, verbose: bool = True) -> List[int]:
        """Run Sandwich Approximation and return the better seed set."""
        N = self.num_nodes
        if verbose:
            print(f"\n[UBG] Sandwich Approximation  "
                  f"k={self.k}  N={N}  mc_runs={self.mc_runs}")

        # Arm 1: CELF greedy on F(S) directly
        if verbose:
            print("[UBG] Arm 1 — CELF on F(S) = Σ_c log(1+σ_c(S))")
        S_direct, _ = _celf(
            N, self.k, self._obj_F,
            base_seed=self.seed,
            verbose=verbose, tag="UBG-F",
        )

        # Arm 2: CELF greedy on σ_total(S) (submodular upper bound)
        if verbose:
            print("[UBG] Arm 2 — CELF on h(S) = Σ_c σ_c(S)  (upper bound)")
        S_upper, _ = _celf(
            N, self.k, self._obj_upper,
            base_seed=self.seed + 100_000,
            verbose=verbose, tag="UBG-UB",
        )

        # Re-evaluate both under F with fresh MC seeds to pick the winner
        eval_seed_a = self.seed + 200_000
        eval_seed_b = self.seed + 200_001
        F_direct = self._obj_F(S_direct, eval_seed_a)
        F_upper  = self._obj_F(S_upper,  eval_seed_b)

        if verbose:
            print(f"[UBG] F(S_direct)={F_direct:.4f}  "
                  f"F(S_upper)={F_upper:.4f}")

        winner = S_direct if F_direct >= F_upper else S_upper
        if verbose:
            arm = "S_direct (F-greedy)" if F_direct >= F_upper else "S_upper (UB-greedy)"
            print(f"[UBG] Winner: {arm}  →  seeds={winner}")

        return winner


# ═══════════════════════════════════════════════════════════════════════════════
#  3.  KS — Knapsack-based Selection
# ═══════════════════════════════════════════════════════════════════════════════

class KS(_IMCBase):
    """Knapsack-based Selection (KS).

    Algorithm
    ─────────
    Treats each node v as a knapsack item with:
        • Cost    = 1 (unit budget)
        • Value_c = reach_c(v) = Σ_{u∈N_out(v): com(u)=c} p(v, u)
          (expected number of direct activations of community c from v)

    Objective without simulation:
        F_struct(S) = Σ_c log(1 + Σ_{v∈S} reach_c(v))

    The additive assumption (reaches add independently) ignores diffusion
    overlap across selected nodes but is exact for disjoint-community graphs.

    Greedy selection at each step picks the node with the highest marginal
    structural gain:
        Δ_struct(v | S) = Σ_c [log(1 + cum_c + reach_c(v))
                               − log(1 + cum_c)]
    where cum_c = Σ_{u∈S} reach_c(u) is the current cumulative reach.

    No Monte Carlo is used at any point.

    Complexity
    ──────────
    O(E) precompute  +  O(k × N × C) greedy selection.

    Parameters
    ----------
    graph       : torch_geometric Data or GraphData
    communities : Dict[int, List[int]] or CommunityData
    k           : seed budget
    default_prob: edge activation probability when no edge weights
    seed, device: for evaluate() consistency; not used in infer()
    """

    def __init__(
        self,
        graph: Union["PyGData", GraphData],
        communities: Union[CommunityData, Dict[int, List[int]]],
        k: int,
        default_prob: float = 0.1,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        super().__init__(graph, communities, k, default_prob, seed, device)
        # Precomputed: reach[v][c] = direct reach of v into community c
        self._reach: Optional[List[List[float]]] = None

    def _precompute_reach(self) -> None:
        """Compute reach_c(v) = Σ_{u∈N(v): com(u)=c} p(v,u) for all v, c."""
        N   = self.num_nodes
        C   = self.num_communities
        adj = _adj_prob(self.graph_data, self.default_prob)

        reach: List[List[float]] = [[0.0] * C for _ in range(N)]
        for v in range(N):
            for u, p in adj[v]:
                c = self.node_to_comm.get(u, -1)
                if c >= 0:
                    reach[v][c] += p
        self._reach = reach

    def infer(self, verbose: bool = True) -> List[int]:
        """Greedy KS selection by structural marginal gain.  No Monte Carlo."""
        if self._reach is None:
            self._precompute_reach()

        N   = self.num_nodes
        C   = self.num_communities
        assert self._reach is not None  # mypy

        if verbose:
            print(f"\n[KS] Knapsack-based Selection  "
                  f"k={self.k}  N={N}  C={C}  (no MC)")

        cum   = [0.0] * C   # current cumulative reach per community
        S: List[int] = []
        S_set: Set[int] = set()
        F_struct = 0.0

        for step in range(self.k):
            best_v, best_gain = -1, float("-inf")

            for v in range(N):
                if v in S_set:
                    continue
                # Marginal structural gain of adding v
                gain = sum(
                    math.log1p(cum[c] + self._reach[v][c])
                    - math.log1p(cum[c])
                    for c in range(C)
                )
                if gain > best_gain:
                    best_gain, best_v = gain, v

            S.append(best_v)
            S_set.add(best_v)
            for c in range(C):
                cum[c] += self._reach[best_v][c]
            F_struct += best_gain

            if verbose:
                print(f"  [KS] step {step + 1:2d}/{self.k}  "
                      f"v={best_v:5d}  Δ_struct={best_gain:.4f}  "
                      f"F_struct={F_struct:.4f}")

        return S


# ═══════════════════════════════════════════════════════════════════════════════
#  4.  HBC — High Beneficial Connection
# ═══════════════════════════════════════════════════════════════════════════════

class HBC(_IMCBase):
    """High Beneficial Connection (HBC).

    Algorithm
    ─────────
    Score each node v by its weighted out-degree, where the weight of an
    edge (v → u) depends on the community of u:

        HBC(v) = Σ_{u ∈ N_out(v)}  p(v, u) × w_c(com(u))

    Community weight:
        w_c = 1 / sqrt(|C_c|)

    Rationale: the log(1+·) in F(S) gives diminishing returns as σ_c grows.
    Smaller communities (large log-derivative at σ_c=0) are harder to cover
    and more valuable to target; hence connections to them receive higher
    weight.  A node with high HBC bridges multiple communities effectively.

    Return the k nodes with the highest HBC score.

    Complexity
    ──────────
    O(N + E)  —  single pass over all edges.  No Monte Carlo.

    Parameters
    ----------
    graph       : torch_geometric Data or GraphData
    communities : Dict[int, List[int]] or CommunityData
    k           : seed budget
    default_prob: edge activation probability when no edge weights
    seed, device: for evaluate() consistency; not used in infer()
    """

    def __init__(
        self,
        graph: Union["PyGData", GraphData],
        communities: Union[CommunityData, Dict[int, List[int]]],
        k: int,
        default_prob: float = 0.1,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        super().__init__(graph, communities, k, default_prob, seed, device)

    def _compute_hbc(self) -> List[float]:
        """Compute HBC(v) = Σ_{u∈N(v)} p(v,u) / sqrt(|C_{com(u)}|)."""
        N   = self.num_nodes
        adj = _adj_prob(self.graph_data, self.default_prob)

        # Community size weights: w_c = 1 / sqrt(|C_c|)
        comm_w = [
            1.0 / math.sqrt(max(len(self.communities_list[c]), 1))
            for c in range(self.num_communities)
        ]

        scores = [0.0] * N
        for v in range(N):
            for u, p in adj[v]:
                c = self.node_to_comm.get(u, -1)
                if c >= 0:
                    scores[v] += p * comm_w[c]

        return scores

    def infer(self, verbose: bool = True) -> List[int]:
        """Return top-k nodes by HBC score."""
        if verbose:
            print(f"\n[HBC] High Beneficial Connection  "
                  f"k={self.k}  N={self.num_nodes}  "
                  f"C={self.num_communities}  (no MC)")

        scores = self._compute_hbc()
        ranked = sorted(range(self.num_nodes),
                        key=lambda v: scores[v], reverse=True)
        seeds  = ranked[: self.k]

        if verbose:
            top = [f"v{v}={scores[v]:.4f}" for v in seeds[:5]]
            print(f"[HBC] Top-5: {', '.join(top)}")
            print(f"[HBC] Seeds: {seeds}")

        return seeds


# ═══════════════════════════════════════════════════════════════════════════════
#  5.  BT — Bounded Threshold
# ═══════════════════════════════════════════════════════════════════════════════

class BT(_IMCBase):
    """Bounded Threshold (BT) — Nguyen et al. ICDCS 2019, Algorithm 4.

    Algorithm
    ─────────
    Designed for communities with activation threshold h_c ≤ 2 (though the
    implementation handles any threshold via the general BT(d) extension).

    For each candidate "anchor" node u ∈ V (or top-M candidates):
      1. Identify GR(u): RIC samples where u can touch ≥ 1 community member.
      2. Pre-credit u: for each g ∈ GR(u), reduce h_g by the number of
         community members u can reach.  Samples with remaining h ≤ 0 are
         already covered by u alone.
      3. For remaining samples (h_rem ≥ 1), greedily select k−1 additional
         nodes T by frequency — pick the node that covers the most remaining
         samples at each step.
      4. K(u) = {u} ∪ T.   Score = |RIC samples K(u) covers|.

    Return K(u*) with the highest score.

    Approximation ratio: (1/k)(1−1/e) for h_c ≤ 2.
    Via BT(d) induction: (1−1/e)/k^{d−1} for h_c ≤ d.

    Complexity
    ──────────
    O(M × k × |R| × avg_sample_size)
    where M = min(N, max_candidates).

    Note: MB (MAF+BT) is preferred over standalone BT because it offers
    stronger guarantees and usually better empirical results.

    Parameters
    ----------
    graph           : torch_geometric Data or GraphData
    communities     : Dict[int, List[int]] or CommunityData
    k               : seed budget
    num_ric_samples : |R| number of RIC samples (default 500)
    max_candidates  : M limit on anchor nodes evaluated (default 200;
                      None = all nodes, slow for N > 1000)
    threshold_frac  : activation threshold = frac × |C_c| (default 0.5)
    default_prob    : edge activation probability when no edge weights
    seed, device    : as other baselines
    """

    def __init__(
        self,
        graph: Union["PyGData", GraphData],
        communities: Union[CommunityData, Dict[int, List[int]]],
        k: int,
        num_ric_samples: int = 500,
        max_candidates: int = 200,
        threshold_frac: float = 0.5,
        default_prob: float = 0.1,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        super().__init__(graph, communities, k, default_prob, seed, device)
        self.num_ric_samples = num_ric_samples
        self.max_candidates  = max_candidates
        self.threshold_frac  = threshold_frac

    def infer(self, verbose: bool = True) -> List[int]:
        N   = self.num_nodes
        rng = _random.Random(self.seed)

        if verbose:
            print(f"\n[BT] Bounded Threshold  k={self.k}  N={N}  "
                  f"C={self.num_communities}  "
                  f"|R|={self.num_ric_samples}  "
                  f"max_cands={self.max_candidates}")

        # ── Step 1: generate RIC samples ──────────────────────────────────
        adj_rev = _adj_prob_rev(self.graph_data, self.default_prob)
        # Each sample: (c_idx, h_g, touched: Dict[node→count])
        samples: List[Tuple[int, int, Dict[int, int]]] = [
            _ric_sample_with_touch(
                adj_rev, self.communities_list, rng, self.threshold_frac)
            for _ in range(self.num_ric_samples)
        ]

        if verbose:
            avg_h  = sum(h for _, h, _ in samples) / max(len(samples), 1)
            avg_sz = sum(len(t) for _, _, t in samples) / max(len(samples), 1)
            print(f"  Generated {len(samples)} RIC samples  "
                  f"avg_h={avg_h:.2f}  avg_nodes/sample={avg_sz:.1f}")

        # ── Step 2: index samples by node ─────────────────────────────────
        # node_samples[u] = {g_idx: touch_count}  — fast lookup for BT inner loop
        node_samples: List[Dict[int, int]] = [{} for _ in range(N)]
        for g_idx, (_, _, touched) in enumerate(samples):
            for u, cnt in touched.items():
                node_samples[u][g_idx] = cnt

        # ── Step 3: select candidate anchor nodes ─────────────────────────
        # Rank by total touch count (proxy for influence potential).
        total_touch = [sum(d.values()) for d in node_samples]

        if self.max_candidates is not None and N > self.max_candidates:
            candidates = sorted(
                range(N), key=lambda u: total_touch[u], reverse=True
            )[: self.max_candidates]
        else:
            candidates = list(range(N))

        if verbose:
            print(f"  Evaluating {len(candidates)} anchor candidates …")

        # ── Step 4: BT per-anchor evaluation ──────────────────────────────
        best_score: int       = -1
        best_K:     List[int] = []

        for u in candidates:
            u_g = node_samples[u]
            if not u_g:
                continue              # u touches no samples → skip

            # Pre-credit u's contribution
            covered: Set[int]         = set()
            remaining: Dict[int, int] = {}    # g_idx → h_remaining

            for g_idx, cnt in u_g.items():
                h_rem = samples[g_idx][1] - cnt
                if h_rem <= 0:
                    covered.add(g_idx)
                else:
                    remaining[g_idx] = h_rem

            # Greedy: select k−1 more nodes ─────────────────────────────
            S:     List[int] = [u]
            S_set: Set[int]  = {u}

            for _step in range(self.k - 1):
                if not remaining:
                    break

                # Frequency count: node w → # remaining samples w can cover
                # w covers g if node_samples[w][g] >= remaining[g]
                freq: Dict[int, int] = {}
                for g_idx, h_rem in remaining.items():
                    for w, cnt in samples[g_idx][2].items():
                        if cnt >= h_rem and w not in S_set:
                            freq[w] = freq.get(w, 0) + 1

                if not freq:
                    break

                best_w = max(freq, key=lambda w: freq[w])
                S.append(best_w)
                S_set.add(best_w)

                # Update remaining after adding best_w
                new_remaining: Dict[int, int] = {}
                for g_idx, h_rem in remaining.items():
                    contrib = node_samples[best_w].get(g_idx, 0)
                    if h_rem - contrib <= 0:
                        covered.add(g_idx)
                    else:
                        new_remaining[g_idx] = h_rem - contrib
                remaining = new_remaining

            score = len(covered)
            if score > best_score:
                best_score = score
                best_K     = S[: self.k]

        # Pad if needed (edge case: anchor has no RIC coverage)
        if len(best_K) < self.k:
            extra = [v for v in range(N) if v not in set(best_K)]
            best_K += extra[: self.k - len(best_K)]

        if verbose:
            print(f"[BT] Best score={best_score}/{self.num_ric_samples}  "
                  f"seeds={best_K}")

        return best_K[: self.k]


# ═══════════════════════════════════════════════════════════════════════════════
#  6.  MB — MAF + BT combined  (best of both)
# ═══════════════════════════════════════════════════════════════════════════════

class MB(_IMCBase):
    """MB — Most Appearance First + Bounded Threshold (Nguyen et al. 2019).

    Algorithm
    ─────────
    Run both MAF and BT independently, then return the seed set that achieves
    higher F(S) under quick MC evaluation.

        S_MAF ← MAF(R, k)
        S_BT  ← BT(R, k)
        return argmax_{S ∈ {S_MAF, S_BT}}  cˆ_R(S)

    This is the strongest algorithm in the 2019 paper with approximation
    guarantee Θ(√r) to the MAXR problem (Theorem 5), which is tight to the
    inapproximability bound of IMC (Theorem 1).

    Note: MB is expensive on large graphs (BT component is O(M×k×|R|×sz)).
    For Pokec-scale graphs the paper reports MB exceeds runtime limits.
    Use max_candidates to control BT budget.

    Parameters
    ----------
    graph            : torch_geometric Data or GraphData
    communities      : Dict[int, List[int]] or CommunityData
    k                : seed budget
    num_ric_samples  : |R| passed to both MAF and BT (default 500)
    max_candidates   : BT anchor node limit (default 200)
    threshold_frac   : community activation threshold fraction (default 0.5)
    mc_runs_compare  : MC runs to compare MAF vs BT result (default 500)
    default_prob, seed, device: as other baselines
    """

    def __init__(
        self,
        graph: Union["PyGData", GraphData],
        communities: Union[CommunityData, Dict[int, List[int]]],
        k: int,
        num_ric_samples: int  = 500,
        max_candidates: int   = 200,
        threshold_frac: float = 0.5,
        mc_runs_compare: int  = 500,
        default_prob: float   = 0.1,
        seed: int             = 42,
        device: str           = "cpu",
    ) -> None:
        super().__init__(graph, communities, k, default_prob, seed, device)
        self.num_ric_samples = num_ric_samples
        self.max_candidates  = max_candidates
        self.threshold_frac  = threshold_frac
        self.mc_runs_compare = mc_runs_compare

    def infer(self, verbose: bool = True) -> List[int]:
        if verbose:
            print(f"\n[MB] MAF+BT  k={self.k}  N={self.num_nodes}  "
                  f"C={self.num_communities}  |R|={self.num_ric_samples}  "
                  f"max_cands={self.max_candidates}")

        # ── Arm 1: MAF ────────────────────────────────────────────────────
        if verbose:
            print("[MB] ── Arm 1: MAF ──")
        maf   = MAF(
            self.graph_data, self._comm_dict, self.k,
            num_ric_samples=self.num_ric_samples,
            default_prob=self.default_prob,
            seed=self.seed,
            device=self.device,
        )
        S_maf = maf.infer(verbose=verbose)

        # ── Arm 2: BT ─────────────────────────────────────────────────────
        if verbose:
            print("[MB] ── Arm 2: BT ──")
        bt   = BT(
            self.graph_data, self._comm_dict, self.k,
            num_ric_samples=self.num_ric_samples,
            max_candidates=self.max_candidates,
            threshold_frac=self.threshold_frac,
            default_prob=self.default_prob,
            seed=self.seed + 1,
            device=self.device,
        )
        S_bt = bt.infer(verbose=verbose)

        # ── Pick the better result via quick MC ───────────────────────────
        F_maf, _ = run_mc(
            self.graph_data, self.communities_list, S_maf,
            num_simulations=self.mc_runs_compare,
            default_prob=self.default_prob,
            seed=self.seed + 10_000,
            device=self.device,
        )
        F_bt, _ = run_mc(
            self.graph_data, self.communities_list, S_bt,
            num_simulations=self.mc_runs_compare,
            default_prob=self.default_prob,
            seed=self.seed + 10_001,
            device=self.device,
        )

        if verbose:
            print(f"[MB] F(MAF)={F_maf:.4f}  F(BT)={F_bt:.4f}")

        if F_maf >= F_bt:
            if verbose:
                print(f"[MB] Winner: MAF  →  seeds={S_maf}")
            return S_maf
        else:
            if verbose:
                print(f"[MB] Winner: BT   →  seeds={S_bt}")
            return S_bt


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    """Quick correctness check on a tiny synthetic graph."""
    import time

    print("=" * 64)
    print("  imc.py — Smoke Tests  (MAF / UBG / KS / HBC / BT / MB)")
    print("=" * 64)

    import torch
    from core.types import CommunityData, GraphData

    torch.manual_seed(0)
    N, k = 30, 3

    # Random directed graph
    src = torch.randint(0, N, (120,))
    dst = torch.randint(0, N, (120,))
    mask = src != dst
    ei  = torch.stack([src[mask], dst[mask]])
    ew  = torch.rand(ei.size(1)) * 0.3 + 0.05   # probs in [0.05, 0.35]
    graph = GraphData(edge_index=ei, num_nodes=N, edge_weight=ew)

    # 3 communities
    comms_raw = [list(range(0, 10)), list(range(10, 20)), list(range(20, 30))]
    n2c = {v: c for c, ms in enumerate(comms_raw) for v in ms}
    communities = CommunityData(communities=comms_raw, node_to_community=n2c)

    # ── Test 1: MAF smoke ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    maf = MAF(graph, communities, k=k, num_ric_samples=200, seed=1)
    seeds_maf = maf.infer(verbose=True)
    print(f"  → MAF seeds: {seeds_maf}  ({(time.perf_counter()-t0)*1e3:.0f} ms)")
    assert len(seeds_maf) == k
    assert all(0 <= v < N for v in seeds_maf)
    assert len(set(seeds_maf)) == k, "duplicate seeds"
    print("✓ Test 1  MAF.infer() — correct shape, no duplicates")

    # ── Test 2: KS smoke (fast, no MC) ───────────────────────────────────
    t0 = time.perf_counter()
    ks = KS(graph, communities, k=k, seed=1)
    seeds_ks = ks.infer(verbose=True)
    print(f"  → KS seeds: {seeds_ks}  ({(time.perf_counter()-t0)*1e3:.0f} ms)")
    assert len(seeds_ks) == k
    assert len(set(seeds_ks)) == k
    print("✓ Test 2  KS.infer() — correct shape, no duplicates")

    # ── Test 3: HBC smoke (fast, no MC) ──────────────────────────────────
    t0 = time.perf_counter()
    hbc = HBC(graph, communities, k=k, seed=1)
    seeds_hbc = hbc.infer(verbose=True)
    print(f"  → HBC seeds: {seeds_hbc}  ({(time.perf_counter()-t0)*1e3:.0f} ms)")
    assert len(seeds_hbc) == k
    assert len(set(seeds_hbc)) == k
    print("✓ Test 3  HBC.infer() — correct shape, no duplicates")

    # ── Test 4: UBG smoke (small mc_runs for speed) ───────────────────────
    t0 = time.perf_counter()
    ubg = UBG(graph, communities, k=k, mc_runs=50, seed=1)
    seeds_ubg = ubg.infer(verbose=True)
    print(f"  → UBG seeds: {seeds_ubg}  ({(time.perf_counter()-t0)*1e3:.0f} ms)")
    assert len(seeds_ubg) == k
    assert len(set(seeds_ubg)) == k
    print("✓ Test 4  UBG.infer() — correct shape, no duplicates")

    # ── Test 5: evaluate() returns valid F score ──────────────────────────
    result = ks.evaluate(seeds_ks, mc_runs=200)
    assert "F" in result and result["F"] >= 0.0
    assert "sigma_per_community" in result
    print(f"✓ Test 5  KS.evaluate() → F={result['F']:.4f}")

    # ── Test 6: from_graph_data constructor ───────────────────────────────
    hbc2 = HBC.from_graph_data(graph, communities, k=k)
    seeds2 = hbc2.infer(verbose=False)
    assert seeds2 == seeds_hbc, "from_graph_data should give same result"
    print("✓ Test 6  from_graph_data() constructor — consistent with __init__")

    # ── Test 7: MAF determinism ───────────────────────────────────────────
    maf_a = MAF(graph, communities, k=k, num_ric_samples=100, seed=7)
    maf_b = MAF(graph, communities, k=k, num_ric_samples=100, seed=7)
    assert maf_a.infer(verbose=False) == maf_b.infer(verbose=False)
    print("✓ Test 7  MAF determinism — same seed → same result")

    # ── Test 8: KS structural monotonicity ────────────────────────────────
    # Adding budget k=1 can only help
    ks1 = KS(graph, communities, k=1).infer(verbose=False)
    ks3 = KS(graph, communities, k=3).infer(verbose=False)
    assert ks1[0] in ks3, "greedy KS: k=1 winner should appear in k=3"
    print("✓ Test 8  KS greedy monotonicity — k=1 ⊆ k=3")

    # ── Test 9: edge case k > #nodes_in_community ─────────────────────────
    k_big = 25
    maf_big = MAF(graph, communities, k=k_big, num_ric_samples=50)
    s_big = maf_big.infer(verbose=False)
    assert len(s_big) == k_big
    print(f"✓ Test 9  k={k_big} large budget — {len(s_big)} seeds returned")

    # ── Test 10: graph without explicit edge weights (use default_prob) ────
    graph_uw = GraphData(edge_index=ei, num_nodes=N)  # no edge_weight
    ks_uw    = KS(graph_uw, communities, k=k, default_prob=0.1)
    s_uw     = ks_uw.infer(verbose=False)
    assert len(s_uw) == k
    print(f"✓ Test 10 unweighted graph  — KS still returns k={k} seeds")

    # ── Test 11: BT smoke ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    bt = BT(graph, communities, k=k, num_ric_samples=100,
            max_candidates=20, seed=1)
    seeds_bt = bt.infer(verbose=True)
    print(f"  → BT seeds: {seeds_bt}  ({(time.perf_counter()-t0)*1e3:.0f} ms)")
    assert len(seeds_bt) == k
    assert len(set(seeds_bt)) == k, "BT: duplicate seeds"
    print("✓ Test 11 BT.infer() — correct shape, no duplicates")

    # ── Test 12: MB smoke ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    mb = MB(graph, communities, k=k, num_ric_samples=100,
            max_candidates=20, mc_runs_compare=50, seed=1)
    seeds_mb = mb.infer(verbose=True)
    print(f"  → MB seeds: {seeds_mb}  ({(time.perf_counter()-t0)*1e3:.0f} ms)")
    assert len(seeds_mb) == k
    assert len(set(seeds_mb)) == k, "MB: duplicate seeds"
    print("✓ Test 12 MB.infer() — correct shape, no duplicates")

    # ── Test 13: BT determinism ───────────────────────────────────────────
    bt_a = BT(graph, communities, k=k, num_ric_samples=80,
              max_candidates=15, seed=99)
    bt_b = BT(graph, communities, k=k, num_ric_samples=80,
              max_candidates=15, seed=99)
    assert bt_a.infer(verbose=False) == bt_b.infer(verbose=False)
    print("✓ Test 13 BT determinism — same seed → same result")

    print()
    print("=" * 64)
    print("  All 13 smoke tests passed ✓")
    print("=" * 64)


if __name__ == "__main__":
    _smoke_test()
