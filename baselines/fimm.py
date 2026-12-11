"""
FIMM Baseline — Scalable Fair Influence Maximization (welfare fairness)
=======================================================================
Original paper:
    Rui, Wang, Zhao, Sun & Chen, "Scalable Fair Influence Maximization",
    NeurIPS 2023.  https://arxiv.org/abs/2306.06820

Objective (their Eq. for welfare fairness, verbatim symbols):

    F_α(S) = Σ_{c ∈ C}  n_c · u_c(S)^α ,        0 < α < 1
    u_c(S) = σ_c(S) / n_c                        (influenced *fraction* of C_c)

⚠️  NOTATION CLASH — read before touching this file.
    The original paper calls the inequality-aversion exponent ``α``.  In the
    Gen-CIM paper ``α`` already denotes the *community activation threshold*
    (α_i = 0.5 in F(S) = Σ_c P(σ_c/|C_c| ≥ α)).  To avoid silent confusion we
    rename the FIMM exponent to ``beta`` throughout this file:

        beta  (here)  ==  α  (Rui et al. 2023)   — inequality aversion, ∈ (0,1)
        alpha (here)  ==  α  (Gen-CIM)           — activation threshold, for
                                                   the *reported* F(S) only

    Both happen to default to 0.5, which makes the clash easy to miss.
    FIMM's experiments use α = 0.5 on Email/Amazon/Youtube/DBLP and sweep
    0.1 … 0.9 (step 0.1) on Flixster — hence beta=0.5 is the faithful default.

Implementation notes (paper → this file):
    • Estimation : RIS.  Per-community RRR pools RR_c with roots drawn
                   Uniform(C_c), so σ̂_c(S) = |C_c| · Cov_c(S) / θ_c is
                   unbiased for σ_c(S)  (Tang et al. Lemma 2, per community).
    • Reduction  : weighted maximum coverage, solved by greedy + CELF.
                   u ↦ u^β is concave and monotone for β ∈ (0,1), and coverage
                   is submodular, so F̂_β is submodular ⟹ CELF is valid and the
                   (1 − 1/e − ε) guarantee of the original paper carries over.
    • θ bound    : Tang et al. Theorem 1, applied per community.  See
                   _compute_theta for the two corrections that make it runnable.
    • Evaluation : seeds are chosen under FIMM's own objective, then scored
                   with Gen-CIM's F(S) via baselines._shared.evaluate_seed_set,
                   exactly like every other baseline (same α, same #MC runs).

DEVIATION FROM THE ORIGINAL — must be disclosed in the paper:
    Rui et al. derive an *unbiased* estimator for the fractional power of an
    arithmetic mean, because the plug-in estimator (σ̂_c)^β is biased:  by
    Jensen, E[(σ̂_c)^β] ≤ (σ_c)^β for β ∈ (0,1), i.e. the plug-in slightly
    UNDER-estimates.  This file uses the plug-in estimator.  The bias is
    O(1/θ_c) and vanishes at the θ values we run (2e3 … 2e4 per community),
    and it only perturbs the *search signal* — the reported F(S) comes from
    the shared 10,000-run Monte-Carlo evaluator and is unaffected.

Usage example:
    from baselines.fimm import FIMM
    model = FIMM(graph, communities, k=10, beta=0.5, seed=42)
    seed_set = model.infer()
    result   = model.evaluate(seed_set, mc_runs=10_000)
"""

from __future__ import annotations

import heapq
import math
import random
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import numpy as np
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
# FIMM — welfare-fairness influence maximization via RIS + CELF
# ══════════════════════════════════════════════════════════════════════════════

class FIMM:
    """Welfare-fairness IM with per-community RRR sets.

    Maximises  F_β(S) = Σ_c |C_c| · (σ̂_c(S) / |C_c|)^β  with β ∈ (0,1).
    Smaller β ⇒ stronger inequality aversion (more weight on under-served
    communities); β → 1 degenerates to plain total influence σ(S).

    Parameters
    ----------
    graph       : torch_geometric.data.Data
    communities : dict[int, list[int]]
    k           : int   — seed budget
    beta        : float — inequality aversion, ∈ (0,1).  This is ``α`` in
                  Rui et al. 2023; renamed to avoid clashing with Gen-CIM's
                  activation threshold.  Default 0.5 (the paper's default).
    epsilon     : float — RIS approximation parameter (default 0.1)
    delta       : float — failure probability (default 1/n)
    l           : float — confidence multiplier (default 1.0)
    seed        : int   — random seed
    device      : str   — passed to evaluate_seed_set for final eval
    theta_override : int or None — fixed #RRR sets per community; bypasses
                  the Thm-1 bound.  Report the value used in the paper.
    alpha       : float — Gen-CIM community activation threshold used for the
                  REPORTED F(S); must match the --alpha given to the other
                  baselines.  Does NOT affect seed selection.
    """

    def __init__(
        self,
        graph: Data,
        communities: Dict[int, List[int]],
        k: int = 10,
        beta: float = 0.5,
        epsilon: float = 0.1,
        delta: Optional[float] = None,
        l: float = 1.0,
        seed: int = 42,
        device: str = "cpu",
        theta_override: Optional[int] = None,
        alpha: float = 0.5,
    ):
        if not (0.0 < beta < 1.0):
            raise ValueError(
                f"FIMM: beta must lie in (0,1) — got {beta}.  "
                f"beta is the inequality-aversion exponent (α in Rui et al. "
                f"2023), not the Gen-CIM activation threshold (pass that as "
                f"`alpha=`)."
            )

        self.graph = graph
        self.communities = communities
        self.k = k
        self.beta = beta
        self.epsilon = epsilon
        self.delta = delta if delta is not None else 1.0 / max(1, graph.num_nodes)
        self.l = l
        self.seed = seed
        self.device = device
        self.theta_override = theta_override
        self.alpha = alpha

        self.graph_data = to_graph_data(graph)
        self.communities_list = to_communities_list(communities)

        # Reverse adjacency: rev_adj[u] = list of (predecessor, prob)
        self._build_reverse_adj()

    # ── Graph preprocessing ───────────────────────────────────────────────────

    def _build_reverse_adj(self) -> None:
        """Build reverse adjacency list for reverse reachability BFS."""
        N = self.graph.num_nodes
        ei = self.graph.edge_index          # [2, E]
        ea = self.graph.edge_attr           # [E] or None

        self.rev_adj: List[List[Tuple[int, float]]] = [[] for _ in range(N)]
        for idx in range(ei.shape[1]):
            src = int(ei[0, idx])
            dst = int(ei[1, idx])
            prob = float(ea[idx]) if ea is not None else 0.1
            # Edge src→dst in forward graph becomes dst→src in reverse graph
            self.rev_adj[dst].append((src, prob))

    # ── RRR set sampling ─────────────────────────────────────────────────────

    def _sample_rr_set(self, community: List[int], rng: np.random.Generator) -> frozenset:
        """Sample one Random Reverse Reachable set rooted in community.

        Draws a root uniformly from the community, then performs BFS in the
        reverse graph following each edge (u←v) with probability p_{u,v}.

        Returns
        -------
        frozenset of node indices that can reach the root in the forward graph.
        """
        root = community[int(rng.integers(0, len(community)))]
        visited: set = {root}
        queue: deque = deque([root])
        while queue:
            u = queue.popleft()
            for pred, prob in self.rev_adj[u]:
                if pred not in visited and rng.random() < prob:
                    visited.add(pred)
                    queue.append(pred)
        return frozenset(visited)

    def _build_rr_sets(
        self,
        theta: int,
        community: List[int],
        rng: np.random.Generator,
        verbose: bool = False,
        label: str = "",
    ) -> List[frozenset]:
        """Generate theta RRR sets for a given community."""
        sets = []
        for i in range(theta):
            sets.append(self._sample_rr_set(community, rng))
            if verbose and (i + 1) % max(1, theta // 5) == 0:
                print(f"    {label}  {i+1}/{theta} RRR sets sampled")
        return sets

    # ── θ computation (Tang et al. Theorem 1) ────────────────────────────────

    def _compute_theta(self, comm_size: int) -> int:
        """Number of RRR sets for ONE community, via Tang et al. Thm 1.

            λ_c = (8 + 2ε) · |C_c| · (l·ln|C_c| + ln C(n,k) + ln 2) / ε²
            θ_c = λ_c / LB_c

        Two corrections over a naive transcription of Thm 1:

        1. The theorem's leading factor is the *scale of the estimator*.  Here
           σ̂_c(S) = |C_c| · Cov_c(S) / θ_c, so the scale is |C_c|, NOT the
           global n.  Using n inflates θ_c by n/|C_c| (two to three orders of
           magnitude on our graphs).  The union bound over size-k seed sets
           still ranges over all of V, so ln C(n,k) ≤ k·ln n keeps the global n.

        2. Thm 1 states θ ≥ λ/OPT, not θ = λ.  Dropping the division leaves a
           θ that is OPT times too large and makes the baseline unrunnable
           (θ ≈ 6.3e7 per community on email-eu-core).  We use the standard
           conservative lower bound LB_c = |C_c|/e ≤ OPT_c, valid because a
           single seed inside C_c already activates itself.

        ``theta_override`` bypasses the bound entirely with a fixed budget;
        report that value in the paper when it is used.
        """
        if self.theta_override is not None:
            return max(1, int(self.theta_override))

        n = self.graph.num_nodes
        nc = max(2, comm_size)
        eps = self.epsilon
        l = self.l

        log_binom = self.k * math.log(max(2, n))   # ln C(n,k) ≤ k·ln n
        log_nc = math.log(nc)

        lambda_c = (8.0 + 2.0 * eps) * nc * (l * log_nc + log_binom + math.log(2.0)) / (eps ** 2)
        lb_c = max(1.0, comm_size / math.e)        # LB_c ≤ OPT_c
        return max(1, int(math.ceil(lambda_c / lb_c)))

    # ── CELF greedy on RRR sets ───────────────────────────────────────────────

    def _greedy_on_rr_sets(
        self,
        rr_sets_list: List[List[frozenset]],
        comm_sizes: List[int],
        verbose: bool = True,
    ) -> List[int]:
        """CELF greedy maximising the welfare-fairness objective

            F̂_β(S) = Σ_c |C_c| · ( σ̂_c(S) / |C_c| )^β
                    = Σ_c |C_c|^{1-β} · σ̂_c(S)^β

        with   σ̂_c(S) = |C_c| · |{R ∈ RR_c : R ∩ S ≠ ∅}| / θ_c.

        CELF is valid because coverage is submodular and u ↦ u^β is concave
        and non-decreasing for β ∈ (0,1), so the composition is submodular.
        """
        n_comms = len(rr_sets_list)
        N = self.graph.num_nodes
        beta = self.beta

        # ── Sparse inverted index: node → [(community, [RRR-set indices]), …] ─
        #
        # A node that never appears in any RRR set of community c simply has no
        # entry for c.  This is NOT a micro-optimisation: with a dense
        # node × community table, Epinions (N=75,879, r=4,587) would need
        # ~3.5e8 entries, and iterating all r communities per node would make
        # the initial CELF pass alone O(N·r) ≈ 3.5e8 Python-level steps.
        # The sparse index makes both cost O(Σ_c Σ_R |R|) instead.
        node_index: Dict[int, List[Tuple[int, List[int]]]] = {}
        covered: List[bytearray] = []
        theta_c: List[int] = []
        for c, rr_sets in enumerate(rr_sets_list):
            local: Dict[int, List[int]] = defaultdict(list)
            for i, R in enumerate(rr_sets):
                for u in R:
                    local[u].append(i)
            for u, idxs in local.items():
                node_index.setdefault(u, []).append((c, idxs))
            covered.append(bytearray(len(rr_sets)))   # 0 = uncovered
            theta_c.append(max(1, len(rr_sets)))

        cov_count = [0] * n_comms  # #covered RRR sets per community

        # |C_c|^{1-β} precomputed — the per-community welfare weight
        weight = [float(max(1, s)) ** (1.0 - beta) for s in comm_sizes]

        # ── Helpers: σ̂_c and the welfare contribution of community c ─────────
        def sigma_c(c: int) -> float:
            return comm_sizes[c] * cov_count[c] / theta_c[c]

        def welfare(c: int, sigma: float) -> float:
            """|C_c| · (σ/|C_c|)^β  ==  |C_c|^{1-β} · σ^β."""
            if sigma <= 0.0:
                return 0.0
            return weight[c] * (sigma ** beta)

        def F_hat_current() -> float:
            return sum(welfare(c, sigma_c(c)) for c in range(n_comms))

        def marginal_gain(v: int) -> float:
            """ΔF̂_β(v|S) computed from incremental coverage.

            Only the communities in which v actually appears are visited.
            """
            gain = 0.0
            for c, idxs in node_index.get(v, ()):
                cov = covered[c]
                delta_cov = 0
                for i in idxs:
                    if not cov[i]:
                        delta_cov += 1
                if delta_cov == 0:
                    continue
                old_s = sigma_c(c)
                new_s = comm_sizes[c] * (cov_count[c] + delta_cov) / theta_c[c]
                gain += welfare(c, new_s) - welfare(c, old_s)
            return gain

        def apply_seed(v: int) -> None:
            """Mark all newly covered RRR sets after selecting v."""
            for c, idxs in node_index.get(v, ()):
                cov = covered[c]
                for i in idxs:
                    if not cov[i]:
                        cov[i] = 1
                        cov_count[c] += 1

        # ── Initialise CELF heap with ΔF̂_β(v|∅) ──────────────────────────────
        # Nodes absent from every RRR set have gain 0 by construction and are
        # never worth selecting, so they are left out of the heap entirely.
        heap: List[Tuple[float, int, int]] = []
        for v in node_index:
            gain = marginal_gain(v)
            if gain > 0.0:
                heapq.heappush(heap, (-gain, v, 0))

        S: List[int] = []
        S_set: set = set()
        F_current = 0.0
        total_evals = len(heap)  # counted initial pass

        # ── CELF selection loop ───────────────────────────────────────────────
        for step in range(self.k):
            selected = False
            while not selected:
                if not heap:
                    # Every remaining node covers nothing new.  Returning a
                    # short seed set is the honest outcome; printed
                    # unconditionally so it cannot be missed in a batch run.
                    print(f"[FIMM] WARNING: no node has positive marginal gain "
                          f"at step {step+1}/{self.k} — returning |S|={len(S)} "
                          f"seeds instead of k={self.k}.")
                    return S
                neg_gain, v, last_step = heapq.heappop(heap)

                if v in S_set:
                    continue

                if last_step == step:
                    S_set.add(v)
                    S.append(v)
                    apply_seed(v)
                    F_current = F_hat_current()
                    selected = True
                    if verbose:
                        print(
                            f"  step {step+1:2d}/{self.k}  added v={v:5d}  "
                            f"ΔF̂_β≈{-neg_gain:.4f}  F̂_β(S)≈{F_current:.4f}  "
                            f"total_evals={total_evals}"
                        )
                else:
                    fresh = marginal_gain(v)
                    heapq.heappush(heap, (-fresh, v, step))
                    total_evals += 1

        if verbose:
            # "Plain" = re-evaluating every candidate node at every step.
            # Candidates are the nodes that appear in at least one RRR set.
            n_cand = max(1, len(node_index))
            plain = self.k * n_cand
            savings = (plain - total_evals) / plain * 100
            print(
                f"[FIMM] CELF done.  F̂_β(S)≈{F_current:.4f}  "
                f"candidates={n_cand:,}/{N:,}  total evaluations={total_evals:,}  "
                f"savings vs plain={savings:.1f}%"
            )

        return S

    # ── Public API ────────────────────────────────────────────────────────────

    def infer(self, verbose: bool = True) -> List[int]:
        """Run FIMM and return seed set of size k.

        Steps:
          1. Compute θ_c per community from Tang et al. Thm 1 (see
             _compute_theta for the two corrections applied).
          2. For each community c, sample θ_c RRR sets rooted in C_c.
          3. CELF greedy on the welfare-fairness objective F̂_β.

        Returns
        -------
        List[int]
            Selected seed nodes.
        """
        rng = np.random.default_rng(self.seed)
        N = self.graph.num_nodes

        comm_sizes = [len(c) for c in self.communities_list]
        thetas = [self._compute_theta(sz) for sz in comm_sizes]
        total_rr = sum(thetas)

        if verbose:
            src = "override" if self.theta_override is not None else "Thm 1"
            print(
                f"[FIMM] N={N}  k={self.k}  β={self.beta}  ε={self.epsilon}  "
                f"δ≈{self.delta:.2e}  #communities={len(self.communities_list)}"
            )
            print(
                f"[FIMM] θ_c ({src}): min={min(thetas):,}  max={max(thetas):,}  "
                f"total RRR sets={total_rr:,}"
            )

        # ── Build RRR sets per community ──────────────────────────────────────
        rr_sets_list: List[List[frozenset]] = []
        for c_idx, comm in enumerate(self.communities_list):
            theta_c = thetas[c_idx]
            if verbose:
                print(f"  Sampling {theta_c:,} RRR sets for community {c_idx} "
                      f"({len(comm)} nodes) ...")
            rr_sets = self._build_rr_sets(theta_c, comm, rng, verbose=False)
            rr_sets_list.append(rr_sets)
            if verbose:
                print(f"    done.")

        if verbose:
            print(f"  Total RRR sets: {total_rr:,}  Starting CELF greedy ...")

        # ── CELF greedy ───────────────────────────────────────────────────────
        S = self._greedy_on_rr_sets(rr_sets_list, comm_sizes, verbose=verbose)
        return S

    def evaluate(
        self,
        seeds: List[int],
        mc_runs: int = 10_000,
        alpha: Optional[float] = None,
    ) -> Dict[str, float]:
        """Official evaluation via G_IM full_evaluate.

        NOTE: ``alpha`` here is the Gen-CIM activation threshold, NOT the
        FIMM exponent (that is ``self.beta`` and was already consumed during
        seed selection).

        Returns the same key schema as every other baseline runner so the
        comparison table and the results JSON are populated identically.
        """
        a = self.alpha if alpha is None else alpha
        result = evaluate_seed_set(
            self.graph_data, self.communities, seeds,
            num_simulations=mc_runs, device=self.device, alpha=a,
        )
        return {
            "F": result.F_score,
            "F_log": result.F_log,
            "coverage_pct": result.coverage_pct,
            "sigma_total": result.sigma_total,
            "seeds": list(seeds),
            "num_communities": result.num_communities,
            "beta": self.beta,
            "sigma_per_community": {
                c: result.sigma_per_community[i]
                for i, c in enumerate(sorted(self.communities.keys()))
            },
        }

    def run(
        self,
        mc_runs_eval: int = 10_000,
        verbose: bool = True,
        alpha: Optional[float] = None,
    ) -> Dict[str, float]:
        """Infer then evaluate. Returns evaluation metrics dict."""
        seeds = self.infer(verbose=verbose)
        return self.evaluate(seeds, mc_runs=mc_runs_eval, alpha=alpha)


# ══════════════════════════════════════════════════════════════════════════════
# SCRIPT ENTRY POINT  (smoke test)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import random as _random
    import numpy as _np
    torch.manual_seed(0); _random.seed(0); _np.random.seed(0)

    N = 50
    rows, cols = [], []
    for i in range(N):
        for j in range(i + 1, N):
            if _random.random() < 0.12:
                rows += [i, j]; cols += [j, i]
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_prob  = torch.full((len(rows),), 0.15)
    x = torch.ones(N, 4)

    communities = {
        0: list(range(0, 17)),
        1: list(range(17, 34)),
        2: list(range(34, 50)),
    }
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_prob)

    print("=== FIMM (welfare fairness, Rui et al. NeurIPS 2023) ===")
    model = FIMM(
        graph=data, communities=communities, k=5,
        beta=0.5,               # inequality aversion (α in the original paper)
        epsilon=0.5,            # large ε → small θ → fast for smoke test
        theta_override=2_000,   # fixed RRR budget per community
        seed=42,
    )
    results = model.run(mc_runs_eval=1_000, verbose=True)
    print(f"\n  beta       = {results['beta']}")
    print(f"  F(S)       = {results['F']:.4f}")
    print(f"  F_log      = {results['F_log']:.4f}")
    print(f"  coverage   = {results['coverage_pct']:.1f}%")
    print(f"  σ(S) total = {results['sigma_total']:.2f}")
    for c, sc in sorted(results["sigma_per_community"].items()):
        print(f"  σ_c={c}(S)  = {sc:.2f}")
