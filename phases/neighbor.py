r"""
neighbor.py — Locality-Biased 1-opt Neighbour Generation for G_IM.

Maps to ``src/phases/neighbor.py`` in the deployment plan.

Role in the pipeline
────────────────────
This is the **trajectory expansion engine** of Phase 2 Stage B.
For each step in a trajectory the neighbour generator produces K candidate
successor seed sets by swapping one seed node for one semantically similar
non-seed node, then V_phi (Tier 2) scores all candidates in ~1 ms each:

    S_current  ──generate_neighbors──►  [S₁, S₂, …, Sₖ]   (1-opt swaps)
                                              ↓
                                   score with V_phi (Tier 2, ~1 ms each)
                                              ↓
                               best(Sᵢ) → next step in trajectory

"Locality bias" = exploit GATv2 embedding space:
  nodes close in h_v-space share structural/influence roles, so replacing
  v_out with its nearest neighbour in embedding space is more likely to
  preserve or improve F(S) than a random swap.

Algorithm (from deployment plan pseudocode, verbatim)
──────────────────────────────────────────────────────
def generate_1opt_neighbors(S_current, h_v, K=5):
    candidates = []
    for v_in in S_current:
        similar = knn_by_embedding(h_v[v_in], V - S_current,
                                   k = K // len(S_current) + 1)
        for v_out in similar:
            candidates.append((S_current - {v_in}) | {v_out})
    return candidates[:K]

Implementation strategy
───────────────────────
1. Cosine similarity via batched matrix multiply → O(N*d), fully vectorised.
2. Per-seed quota  ceil(K / |S|)  so every seed node gets a fair shot
   at contributing candidates, preventing a single well-placed seed from
   monopolising all K slots.
3. Duplicate pruning via frozenset hashing eliminates identical seed sets
   that can arise when two seeds share the same top-similar non-seed nodes.
4. Ranked output: candidates are ordered by cosine similarity of the
   incoming node (best swap first) before the hard cap at K.
5. Graceful degradation: handles |S|=0, |V-S| < K, zero-norm embeddings,
   single-node graphs, and k > all possible distinct swaps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import FrozenSet, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

# ─────────────────────────────────────────────────────────────────────────────
#  Sibling imports (flexible path resolution across project layouts)
# ─────────────────────────────────────────────────────────────────────────────

# FIX #4: Correct import path
try:
    from core.types import SeedSet
except ImportError:
    try:
        from src.core.types import SeedSet
    except ImportError:
        pass  # string-literal type hints used below; stubs in smoke test


# ═══════════════════════════════════════════════════════════════════════════════
#  Result container — carries provenance for downstream analysis
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class NeighborCandidate:
    """A single 1-opt neighbour with full swap provenance.

    Attributes
    ----------
    seed_set : SeedSet
        Candidate S′ = (S \\ {removed}) ∪ {added}.
    removed : int
        The seed node that was swapped out.
    added : int
        The non-seed node that replaced it.
    similarity : float
        Cosine similarity(h_v[removed], h_v[added]).
        Higher = replacement stays in the same structural neighbourhood.
    rank : int
        0-based position in the output list (0 = best candidate).
    """

    seed_set: SeedSet
    removed: int
    added: int
    similarity: float
    rank: int = 0

    def __repr__(self) -> str:
        return (
            f"NeighborCandidate(rank={self.rank}, "
            f"{self.removed}→{self.added}, "
            f"sim={self.similarity:.4f}, {self.seed_set})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Core vectorised KNN primitive
# ═══════════════════════════════════════════════════════════════════════════════

def _cosine_topk(
    query: Tensor,
    pool_embeddings: Tensor,
    pool_ids: Tensor,
    k: int,
) -> Tuple[Tensor, Tensor]:
    """Top-k cosine similarity lookup, fully vectorised.

    Parameters
    ----------
    query : Tensor [d]
        Embedding of the seed node being considered for removal.
    pool_embeddings : Tensor [M, d]
        L2-normalised embeddings of all candidate replacement nodes.
    pool_ids : Tensor [M]  (int64)
        Global node ids corresponding to rows of ``pool_embeddings``.
    k : int
        Number of top similar nodes to return.

    Returns
    -------
    sims : Tensor [k′]
        Cosine similarities, descending.  k′ = min(k, M).
    ids  : Tensor [k′]
        Corresponding global node ids.
    """
    M = pool_embeddings.size(0)
    if M == 0:
        return torch.empty(0, device=query.device), torch.empty(
            0, dtype=torch.long, device=query.device
        )

    k_eff = min(k, M)

    # L2-normalise the query (handles zero-norm gracefully via eps)
    q_norm = F.normalize(query.unsqueeze(0), p=2, dim=1, eps=1e-8)  # [1, d]

    # pool_embeddings are already normalised by the caller
    sims = (q_norm @ pool_embeddings.T).squeeze(0)  # [M]

    # torch.topk is O(M) — faster than full sort for large M
    topk_sims, topk_local_idx = torch.topk(sims, k=k_eff, largest=True, sorted=True)

    return topk_sims, pool_ids[topk_local_idx]


# ═══════════════════════════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════════════════════════

def generate_neighbors(
    S: "SeedSet",
    h_v: Tensor,
    k: int = 5,
) -> List["SeedSet"]:
    """Generate up to *k* 1-opt neighbour seed sets using cosine similarity.

    This is the main entry point called by Phase 2 Stage B at every
    trajectory step.  For each seed node v_out ∈ S, it finds the most
    embedding-similar non-seed nodes and proposes the swap
    S′ = (S \\ {v_out}) ∪ {v_in}.

    Parameters
    ----------
    S : SeedSet
        Current seed set.
    h_v : Tensor [N, d]
        Node embedding matrix from GATv2 (Phase 1 output).
        Must have at least ``max(S.nodes) + 1`` rows.
    k : int
        Maximum number of distinct neighbour seed sets to return.
        Deployment plan default: K = 5.

    Returns
    -------
    list[SeedSet]
        Deduplicated list of candidate seed sets, length ≤ k.
        Ordered by cosine similarity of the incoming node (best first).
        Returns [] if no valid swap exists.

    Notes
    -----
    The returned list only contains *SeedSet* objects, not provenance.
    Use :func:`generate_neighbors_with_meta` when swap metadata
    (removed node, added node, similarity) is needed for logging or
    ablation studies.
    """
    candidates = generate_neighbors_with_meta(S, h_v, k=k)
    return [c.seed_set for c in candidates]


def generate_neighbors_with_meta(
    S: "SeedSet",
    h_v: Tensor,
    k: int = 5,
) -> List[NeighborCandidate]:
    """Like :func:`generate_neighbors` but returns full provenance.

    Parameters
    ----------
    S : SeedSet
    h_v : Tensor [N, d]
    k : int

    Returns
    -------
    list[NeighborCandidate]
        Up to *k* candidates ordered by cosine similarity (best first).
        Each carries .removed, .added, .similarity, .rank, .seed_set.
    """
    # ── edge case: empty seed set ────────────────────────────────────────
    if S.k == 0:
        return []

    N, d = h_v.shape
    device = h_v.device

    # ── edge case: nothing to swap into (all nodes are already seeds) ────
    non_seed_mask = _build_non_seed_mask(S.nodes, N, device)
    n_available = int(non_seed_mask.sum().item())
    if n_available == 0:
        return []

    # ── pre-normalise ALL embeddings once (reused per-seed query) ────────
    h_norm = F.normalize(h_v, p=2, dim=1, eps=1e-8)  # [N, d]

    # ── build pool: embeddings + ids of non-seed nodes ───────────────────
    pool_ids = non_seed_mask.nonzero(as_tuple=False).squeeze(1)  # [M]
    pool_emb = h_norm[pool_ids]                                   # [M, d]

    # ── per-seed quota: each seed contributes ceil(k / |S|) candidates ──
    #   matches the deployment plan:  k = K // len(S_current) + 1
    quota = k // S.k + 1

    # ── collect raw (similarity, removed, added) triples ─────────────────
    raw: List[Tuple[float, int, int]] = []

    for v_out in sorted(S.nodes):  # deterministic iteration order
        sims, top_ids = _cosine_topk(h_norm[v_out], pool_emb, pool_ids, quota)

        for sim_t, v_in_t in zip(sims.tolist(), top_ids.tolist()):
            v_in = int(v_in_t)
            raw.append((float(sim_t), v_out, v_in))

    # ── sort all triples globally by similarity (desc) ────────────────────
    raw.sort(key=lambda t: t[0], reverse=True)

    # ── deduplicate: frozenset(new_nodes) as the identity key ─────────────
    seen: Set[FrozenSet[int]] = set()
    output: List[NeighborCandidate] = []

    for sim, v_out, v_in in raw:
        if len(output) >= k:
            break

        new_nodes: FrozenSet[int] = frozenset((S.nodes - {v_out}) | {v_in})

        if new_nodes in seen:
            continue  # duplicate seed set — skip
        if new_nodes == frozenset(S.nodes):
            continue  # degenerate: swap produced the same set

        seen.add(new_nodes)
        output.append(
            NeighborCandidate(
                seed_set=SeedSet(nodes=set(new_nodes)),
                removed=v_out,
                added=v_in,
                similarity=sim,
                rank=len(output),  # sequential rank after dedup
            )
        )

    return output


# ═══════════════════════════════════════════════════════════════════════════════
#  Utility helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _build_non_seed_mask(
    seed_nodes: Set[int],
    N: int,
    device: torch.device,
) -> Tensor:
    """Boolean mask [N] — True for nodes NOT in seed_nodes."""
    mask = torch.ones(N, dtype=torch.bool, device=device)
    if seed_nodes:
        idx = torch.tensor(sorted(seed_nodes), dtype=torch.long, device=device)
        mask[idx] = False
    return mask


def top_candidate(
    S: "SeedSet",
    h_v: Tensor,
    k: int = 5,
) -> Optional["SeedSet"]:
    """Return the single best 1-opt swap (highest cosine similarity).

    Convenience wrapper for Phase 2 greedy step:
    pick the top-ranked candidate from ``generate_neighbors``.

    Returns ``None`` if no swap is possible.
    """
    candidates = generate_neighbors(S, h_v, k=k)
    return candidates[0] if candidates else None


def generate_neighbors_ranked_by_score(
    S: "SeedSet",
    h_v: Tensor,
    score_fn,
    k: int = 5,
) -> List[Tuple["SeedSet", float]]:
    """Generate candidates, then re-rank by an external score function.

    Intended for Phase 2 Stage B where V_φ is the scoring function:

        neighbors = generate_neighbors_ranked_by_score(
            S, h_v, score_fn=lambda s: v_phi.predict(h_v, s), k=5
        )

    Parameters
    ----------
    S : SeedSet
    h_v : Tensor [N, d]
    score_fn : callable(SeedSet) -> float
        E.g. ``ValueNetwork.predict(h_v, seed_set)``.
    k : int
        Number of candidate neighbours to generate *and* score.

    Returns
    -------
    list[(SeedSet, float)]
        Pairs (seed_set, score), sorted descending by score.
    """
    candidates = generate_neighbors(S, h_v, k=k)
    if not candidates:
        return []
    scored = [(c, score_fn(c)) for c in candidates]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    """Validate correctness, edge cases, and performance on synthetic data."""

    print("=" * 64)
    print("  neighbor.py — Smoke Tests")
    print("=" * 64)

    torch.manual_seed(42)

    # Minimal SeedSet stub if core.types isn't importable
    try:
        from core.types import SeedSet
    except ImportError:
        from dataclasses import dataclass as _dc

        @_dc
        class SeedSet:  # type: ignore[no-redef]
            nodes: set

            @property
            def k(self):
                return len(self.nodes)

            def __hash__(self):
                return hash(frozenset(self.nodes))

            def __eq__(self, other):
                return isinstance(other, SeedSet) and self.nodes == other.nodes

            def __repr__(self):
                return f"SeedSet(k={self.k}, nodes={sorted(self.nodes)})"

    N, d = 20, 16  # small graph, small embedding dim
    h_v = torch.randn(N, d)

    # ── Test 1: basic call — returns list of SeedSet ─────────────────────
    S = SeedSet(nodes={0, 3, 7})
    result = generate_neighbors(S, h_v, k=5)
    assert isinstance(result, list)
    assert all(isinstance(s, SeedSet) for s in result)
    assert len(result) <= 5
    print(f"✓ Test 1  basic call:                 {len(result)} candidates returned")

    # ── Test 2: each candidate differs from S by exactly 1 node ─────────
    for cand in result:
        diff_out = S.nodes - cand.nodes
        diff_in  = cand.nodes - S.nodes
        assert len(diff_out) == 1, f"Expected 1 removed, got {diff_out}"
        assert len(diff_in)  == 1, f"Expected 1 added, got {diff_in}"
        assert len(diff_out & S.nodes) == 1      # removed was in S
        assert len(diff_in  & S.nodes) == 0      # added was not in S
    print("✓ Test 2  each candidate: |S′|=|S|, exactly 1-opt swap")

    # ── Test 3: output size ≤ k ───────────────────────────────────────────
    for k_test in [1, 3, 5, 10, 50]:
        res = generate_neighbors(S, h_v, k=k_test)
        assert len(res) <= k_test, f"k={k_test} but got {len(res)}"
    print("✓ Test 3  |output| ≤ k for all k values")

    # ── Test 4: no duplicates in output ──────────────────────────────────
    seen_sets = [frozenset(s.nodes) for s in result]
    assert len(seen_sets) == len(set(seen_sets)), "Duplicate seed sets in output"
    print("✓ Test 4  no duplicate seed sets")

    # ── Test 5: no candidate equals S itself ─────────────────────────────
    for cand in result:
        assert cand.nodes != S.nodes, "Candidate is identical to S"
    print("✓ Test 5  no candidate equals input S")

    # ── Test 6: returned nodes still respect size budget |S|=k ───────────
    for cand in result:
        assert cand.k == S.k, f"Budget violated: |S|={S.k} but cand.k={cand.k}"
    print(f"✓ Test 6  all candidates have |S′|={S.k} (budget preserved)")

    # ── Test 7: empty seed set → [] ──────────────────────────────────────
    res_empty = generate_neighbors(SeedSet(nodes=set()), h_v, k=5)
    assert res_empty == [], f"Expected [], got {res_empty}"
    print("✓ Test 7  empty seed set → []")

    # ── Test 8: all nodes in seed set → [] (nothing to swap in) ──────────
    S_full = SeedSet(nodes=set(range(N)))
    res_full = generate_neighbors(S_full, h_v, k=5)
    assert res_full == [], f"Expected [], got {res_full}"
    print("✓ Test 8  full seed set (V=S) → []")

    # ── Test 9: k=1 → exactly 1 result ───────────────────────────────────
    res_k1 = generate_neighbors(S, h_v, k=1)
    assert len(res_k1) == 1
    print(f"✓ Test 9  k=1 → {len(res_k1)} candidate")

    # ── Test 10: k > possible distinct swaps returns all possible ─────────
    # 2-node seed set in a 4-node graph: only 2 × 2 = 4 possible swaps
    h_tiny = torch.randn(4, d)
    S_tiny = SeedSet(nodes={0, 1})
    res_many = generate_neighbors(S_tiny, h_tiny, k=100)
    # Max distinct swaps: |S|×|V\S| = 2×2 = 4
    assert len(res_many) <= 4
    print(f"✓ Test 10 k>possible swaps: got {len(res_many)} ≤ 4")

    # ── Test 11: with_meta returns NeighborCandidate objects ─────────────
    meta_results = generate_neighbors_with_meta(S, h_v, k=5)
    assert all(isinstance(c, NeighborCandidate) for c in meta_results)
    for i, c in enumerate(meta_results):
        assert c.rank == i
        assert c.removed in S.nodes
        assert c.added not in S.nodes
        assert -1.0 <= c.similarity <= 1.0 + 1e-6
    print(f"✓ Test 11 with_meta: {len(meta_results)} NeighborCandidates, provenance verified")

    # ── Test 12: similarity ordering (descending) ─────────────────────────
    sims = [c.similarity for c in meta_results]
    assert sims == sorted(sims, reverse=True), f"Not sorted: {sims}"
    print(f"✓ Test 12 similarity ordering: {[f'{s:.3f}' for s in sims]}")

    # ── Test 13: top_candidate returns best single result ─────────────────
    best = top_candidate(S, h_v, k=5)
    assert best is not None
    assert isinstance(best, SeedSet)
    assert best == result[0]
    print(f"✓ Test 13 top_candidate: {best}")

    # ── Test 14: top_candidate on full graph → None ───────────────────────
    assert top_candidate(SeedSet(nodes=set(range(N))), h_v, k=5) is None
    print("✓ Test 14 top_candidate on full S → None")

    # ── Test 15: generate_neighbors_ranked_by_score ───────────────────────
    def fake_score(ss: SeedSet) -> float:
        # proxy: sum of first embedding dim of seed nodes (deterministic)
        return float(h_v[sorted(ss.nodes), 0].sum().item())

    ranked = generate_neighbors_ranked_by_score(S, h_v, fake_score, k=5)
    assert len(ranked) <= 5
    scores_out = [sc for _, sc in ranked]
    assert scores_out == sorted(scores_out, reverse=True), "Not score-sorted"
    print(f"✓ Test 15 ranked_by_score: scores {[f'{s:.2f}' for s in scores_out]}")

    # ── Test 16: single-node seed set ─────────────────────────────────────
    S_single = SeedSet(nodes={5})
    res_single = generate_neighbors(S_single, h_v, k=5)
    assert len(res_single) <= 5
    for cand in res_single:
        assert cand.k == 1
        assert 5 not in cand.nodes
    print(f"✓ Test 16 single-node seed: {len(res_single)} candidates, no node 5 present")

    # ── Test 17: zero-norm embeddings don't crash ─────────────────────────
    h_zero = torch.zeros(N, d)
    res_zero = generate_neighbors(S, h_zero, k=5)
    assert isinstance(res_zero, list)  # may be empty or populated, just no exception
    print(f"✓ Test 17 zero-norm embeddings: {len(res_zero)} candidates (no crash)")

    # ── Test 18: identical embeddings → still returns valid candidates ────
    h_const = torch.ones(N, d)
    res_const = generate_neighbors(S, h_const, k=5)
    assert isinstance(res_const, list)
    for cand in res_const:
        assert cand.k == S.k
    print(f"✓ Test 18 identical embeddings: {len(res_const)} valid candidates")

    # ── Test 19: large graph performance (soft timing check) ─────────────
    import time

    N_large, d_large = 5000, 128
    h_large = torch.randn(N_large, d_large)
    S_large = SeedSet(nodes=set(range(10)))
    t0 = time.perf_counter()
    res_large = generate_neighbors(S_large, h_large, k=5)
    elapsed = (time.perf_counter() - t0) * 1000
    assert len(res_large) <= 5
    print(f"✓ Test 19 N=5000, d=128, k=5:         {elapsed:.1f} ms  (<100 ms expected)")

    # ── Test 20: determinism — same inputs → same outputs ─────────────────
    r1 = generate_neighbors(S, h_v, k=5)
    r2 = generate_neighbors(S, h_v, k=5)
    assert [s.nodes for s in r1] == [s.nodes for s in r2]
    print("✓ Test 20 determinism:                same inputs → same outputs")

    print()
    print("=" * 64)
    print(f"  All 20 smoke tests passed ✓")
    print("=" * 64)


if __name__ == "__main__":
    _smoke_test()
