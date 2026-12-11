"""
Greedy Baseline — Adapted for Multi-Community Influence Maximization
====================================================================
Original paper:
    Kempe, Kleinberg & Tardos, "Maximizing the Spread of Influence through
    a Social Network", KDD 2003, pp. 137-146. ACM Digital Library.
    https://doi.org/10.1145/956750.956769

Adaptation notes (original → this file):
    • Objective  : σ(S) = E[#activated nodes]     →  F(S) = Σ_c log(1+σ_c(S))
    • Marginal   : Δσ(v|S) = σ(S∪{v}) − σ(S)     →  ΔF(v|S) = F(S∪{v}) − F(S)
    • Guarantee  : (1−1/e) for submodular σ        →  same guarantee holds because
                   F is submodular (σ_c submodular + log(1+·) concave ⟹ F submodular)
    • Algorithm  : plain greedy (Algorithm 1 of paper)  →  same + CELF lazy
                   evaluation (Leskovec et al. 2007) for efficiency
    • σ_c / F    : (not in original)               →  imported from baselines._shared

Theoretical note on submodularity of F:
    σ_c(S) is submodular (standard result, Kempe et al. Thm 2.2).
    g(x) = log(1+x) is concave and non-decreasing on x ≥ 0.
    By Theorem 2.1 of Bach (2019): g ∘ σ_c is submodular.
    F(S) = Σ_c (g ∘ σ_c)(S) is a non-negative sum of submodular functions
    → F is submodular.  Hence greedy achieves (1−1/e) approximation.

Two variants provided:
    GreedyIM      — plain greedy (Algorithm 1, exact Kempe et al.)
    GreedyCELF    — CELF optimisation (Leskovec et al. 2007);
                    exploits submodularity to skip re-evaluations.
                    Typically 700× faster than plain greedy.

Usage example:
    from baselines.greedy_kempe import GreedyCELF
    model = GreedyCELF(graph, communities, k=10, mc_runs=1000)
    seed_set = model.infer()
    result   = model.evaluate(seed_set, mc_runs=10_000)
"""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

import torch
from torch_geometric.data import Data

# ── G_IM shared layer ─────────────────────────────────────────────────────────
from baselines._shared import (
    evaluate_seed_set,
    run_mc,
    to_communities_list,
    to_graph_data,
)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  PLAIN GREEDY  (Algorithm 1, Kempe et al. 2003 — adapted for F)
# ══════════════════════════════════════════════════════════════════════════════

class GreedyIM:
    """Plain greedy hill-climbing for multi-community IM.

    At each of k steps, evaluates every candidate node v ∉ S with
    T Monte Carlo simulations and selects the one with the highest
    marginal gain ΔF(v|S) = F(S∪{v}) − F(S).

    Time complexity: O(k · N · T · MC_per_run)
    For large graphs, prefer GreedyCELF which is ~700× faster.

    Parameters
    ----------
    graph       : torch_geometric.data.Data
    communities : dict[int, list[int]]
    k           : int   — seed budget
    mc_runs     : int   — MC simulations per candidate evaluation
    seed        : int   — random seed for reproducibility
    device      : str
    """

    def __init__(
        self,
        graph: Data,
        communities: Dict[int, List[int]],
        k: int = 10,
        mc_runs: int = 1_000,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.graph = graph
        self.communities = communities
        self.k = k
        self.mc_runs = mc_runs
        self.seed = seed
        self.device = device

        self.graph_data = to_graph_data(graph)
        self.communities_list = to_communities_list(communities)

    def _F(self, seeds: List[int], mc_seed: int) -> float:
        """Compute F(S) via Monte Carlo."""
        if not seeds:
            return 0.0
        F_val, _ = run_mc(
            self.graph_data, self.communities_list, seeds,
            num_simulations=self.mc_runs, seed=mc_seed, device=self.device,
        )
        return F_val

    def infer(self, verbose: bool = True) -> List[int]:
        """Run plain greedy: k rounds of full candidate evaluation.

        Returns the greedily selected seed set S* of size k.
        """
        num_nodes = self.graph.num_nodes
        S: List[int] = []
        F_S: float = 0.0

        if verbose:
            print(f"[GreedyIM] Running plain greedy  k={self.k}  "
                  f"N={num_nodes}  mc_runs={self.mc_runs}")

        for step in range(self.k):
            best_v, best_gain = -1, float("-inf")
            for v in range(num_nodes):
                if v in S:
                    continue
                # ΔF(v|S) = F(S ∪ {v}) − F(S)
                gain = self._F(S + [v], self.seed + step * num_nodes + v) - F_S
                if gain > best_gain:
                    best_gain, best_v = gain, v

            S.append(best_v)
            F_S += best_gain
            if verbose:
                print(f"  step {step+1:2d}/{self.k}  added v={best_v:5d}  "
                      f"ΔF={best_gain:.4f}  F(S)={F_S:.4f}")

        return S

    def evaluate(self, seeds: List[int], mc_runs: int = 10_000,
                 alpha: float = 0.5) -> Dict[str, float]:
        """Official evaluation via G_IM full_evaluate.

        alpha : community activation threshold; default 0.5 = paper's F(S).
        """
        result = evaluate_seed_set(
            self.graph_data, self.communities, seeds,
            num_simulations=mc_runs, device=self.device, alpha=alpha,
        )
        return {
            "F": result.F_score,
            "sigma_total": result.sigma_total,
            "sigma_per_community": {
                c: result.sigma_per_community[i]
                for i, c in enumerate(sorted(self.communities.keys()))
            },
        }

    def run(self, mc_runs_eval: int = 10_000, verbose: bool = True) -> Dict[str, float]:
        seeds = self.infer(verbose=verbose)
        return self.evaluate(seeds, mc_runs=mc_runs_eval)


# ══════════════════════════════════════════════════════════════════════════════
# 2.  GREEDY + CELF  (Cost-Effective Lazy Forward selection)
# ══════════════════════════════════════════════════════════════════════════════

class GreedyCELF:
    """Greedy with CELF optimisation for multi-community IM.

    CELF (Leskovec, Krause, Guestrin, Faloutsos, VanBriesen & Glance, 2007)
    exploits the submodularity of F to avoid re-evaluating most nodes.

    Key idea (submodularity gives decreasing marginal gains):
        If the stored gain of node v was computed when |S| = t, and since then
        S has grown, the *true* gain ΔF(v|S_current) ≤ stored gain.
        So: if the top of the heap still beats all un-evaluated candidates,
        we can select it without re-computing anyone else.

    Algorithm:
        1. Initialise heap with ΔF(v|∅) for all v ∈ V.
        2. For step t = 1 … k:
           a. Pop top entry (−gain, v, last_step).
           b. If last_step == t−1: select v (gain still valid for current S).
           c. Else: re-evaluate ΔF(v|S_t), push back, retry.

    Time complexity: O(k · q · T · MC) where q ≪ N is the average number of
    re-evaluations per step (empirically q ≈ 1–2 for power-law graphs).

    Parameters
    ----------
    graph       : torch_geometric.data.Data
    communities : dict[int, list[int]]
    k           : int   — seed budget
    mc_runs     : int   — MC simulations per marginal gain evaluation
    mc_runs_init: int   — MC runs for initial heap population (can be lower)
    seed        : int
    device      : str
    """

    def __init__(
        self,
        graph: Data,
        communities: Dict[int, List[int]],
        k: int = 10,
        mc_runs: int = 1_000,
        mc_runs_init: int = 500,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.graph = graph
        self.communities = communities
        self.k = k
        self.mc_runs = mc_runs
        self.mc_runs_init = mc_runs_init
        self.seed = seed
        self.device = device

        self.graph_data = to_graph_data(graph)
        self.communities_list = to_communities_list(communities)

    def _marginal_F(
        self,
        v: int,
        S: List[int],
        F_S: float,
        mc_runs: int,
        mc_seed: int,
    ) -> float:
        """ΔF(v|S) = F(S ∪ {v}) − F(S)."""
        F_new, _ = run_mc(
            self.graph_data, self.communities_list, S + [v],
            num_simulations=mc_runs, seed=mc_seed, device=self.device,
        )
        return F_new - F_S

    def infer(self, verbose: bool = True) -> List[int]:
        """Run CELF greedy and return seed set of size k.

        Returns
        -------
        List[int]
            The greedily selected k seed nodes.
        """
        num_nodes = self.graph.num_nodes
        S: List[int] = []
        S_set: set = set()
        F_S: float = 0.0
        total_evals: int = 0

        if verbose:
            print(f"[GreedyCELF] Initialising heap  N={num_nodes}  "
                  f"mc_runs_init={self.mc_runs_init}  mc_runs={self.mc_runs}")

        # ── Step 1: Initialise heap with ΔF(v|∅) for all v ─────────────
        # Heap entries: (−gain, node_id, step_last_evaluated)
        # Negated because Python heapq is a min-heap.
        heap: List[Tuple[float, int, int]] = []
        for v in range(num_nodes):
            gain = self._marginal_F(
                v, [], 0.0,
                self.mc_runs_init,
                mc_seed=self.seed + v,
            )
            heapq.heappush(heap, (-gain, v, 0))
            total_evals += 1

        if verbose:
            print(f"  Heap initialised ({total_evals} evals).  "
                  f"Top gain ≈ {-heap[0][0]:.4f}")

        # ── Step 2: CELF selection loop ──────────────────────────────────
        for step in range(self.k):
            selected = False
            while not selected:
                neg_gain, v, last_step = heapq.heappop(heap)

                if v in S_set:
                    # Already selected (shouldn't happen, but guard)
                    continue

                if last_step == step:
                    # Gain was computed in this step's context → still valid
                    S_set.add(v)
                    S.append(v)
                    F_S += -neg_gain
                    selected = True
                    if verbose:
                        print(f"  step {step+1:2d}/{self.k}  "
                              f"added v={v:5d}  ΔF={-neg_gain:.4f}  "
                              f"F(S)={F_S:.4f}  total_evals={total_evals}")
                else:
                    # Gain may be stale — re-evaluate with current S
                    fresh_gain = self._marginal_F(
                        v, S, F_S,
                        self.mc_runs,
                        mc_seed=self.seed + step * num_nodes + v,
                    )
                    total_evals += 1
                    heapq.heappush(heap, (-fresh_gain, v, step))

        if verbose:
            print(f"[GreedyCELF] Done.  F(S)={F_S:.4f}  "
                  f"total MC evals={total_evals}  "
                  f"savings vs plain={(self.k * num_nodes - total_evals) / max(1, self.k * num_nodes) * 100:.1f}%")

        return S

    def evaluate(self, seeds: List[int], mc_runs: int = 10_000,
                 alpha: float = 0.5) -> Dict[str, float]:
        """Official evaluation via G_IM full_evaluate.

        alpha : community activation threshold; default 0.5 = paper's F(S).
        """
        result = evaluate_seed_set(
            self.graph_data, self.communities, seeds,
            num_simulations=mc_runs, device=self.device, alpha=alpha,
        )
        return {
            "F": result.F_score,
            "sigma_total": result.sigma_total,
            "sigma_per_community": {
                c: result.sigma_per_community[i]
                for i, c in enumerate(sorted(self.communities.keys()))
            },
        }

    def run(self, mc_runs_eval: int = 10_000, verbose: bool = True) -> Dict[str, float]:
        """Infer then evaluate. Returns evaluation metrics dict."""
        seeds = self.infer(verbose=verbose)
        return self.evaluate(seeds, mc_runs=mc_runs_eval)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  SCRIPT ENTRY POINT  (smoke test)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import random
    import numpy as np
    torch.manual_seed(0); random.seed(0); np.random.seed(0)

    N = 30
    rows, cols = [], []
    for i in range(N):
        for j in range(i + 1, N):
            if random.random() < 0.15:
                rows += [i, j]; cols += [j, i]
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_prob  = torch.full((len(rows),), 0.15)
    x = torch.ones(N, 4)

    communities = {0: list(range(0, 15)), 1: list(range(15, 30))}
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_prob)

    print("=== GreedyCELF (Multi-Community) ===")
    model = GreedyCELF(
        graph=data, communities=communities, k=4,
        mc_runs=200, mc_runs_init=100, device="cpu",
    )
    results = model.run(mc_runs_eval=500, verbose=True)
    print(f"\n  F(S)       = {results['F']:.4f}")
    print(f"  σ(S) total = {results['sigma_total']:.2f}")
    for c, sc in sorted(results["sigma_per_community"].items()):
        print(f"  σ_c={c}(S)  = {sc:.2f}")

    print("\n=== GreedyIM (plain, small graph) ===")
    model2 = GreedyIM(
        graph=data, communities=communities, k=4,
        mc_runs=100, device="cpu",
    )
    results2 = model2.run(mc_runs_eval=500, verbose=True)
    print(f"\n  F(S)       = {results2['F']:.4f}")
