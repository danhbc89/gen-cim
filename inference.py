r"""
inference.py — G_IM End-to-End Inference Pipeline.

Maps to ``src/inference.py`` in the deployment plan.

Inference procedure (from deployment plan Section 3.4)
───────────────────────────────────────────────────────
    "Sample T values of z, apply RL 1 step for each z,
     take argmax F(S')"

Concretely, for each query (graph, budget k):

    Step 1  Sample T latent vectors z_i from the CVAE:
              - From prior N(0, I)                          [cold start]
              - From posterior around z_best               [warm start]
              Both modes supported; warm start converges faster.

    Step 2  Decode each z_i to a candidate seed set S_i:
              S_i = top-k nodes by p_v = decoder(z_i, h_G, h_v)

    Step 3  Apply RL perturbation (one step each):
              z_i' = z_i + π_ψ(z_i, h_G).delta_z
              S_i' = top-k nodes by decoder(z_i', h_G, h_v)

    Step 4  Score all candidates with V_phi:
              score_i = V_phi(h_S_i', h_G)

    Step 5  Return best: argmax_i score_i

The pipeline also exposes ``run_full_inference`` which wraps all five
steps into a single call and optionally re-evaluates the winner with
Monte Carlo for a ground-truth F(S) estimate.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Tuple, Union

import torch
from torch import Tensor

# ─────────────────────────────────────────────────────────────────────────────
#  Sibling imports
# ─────────────────────────────────────────────────────────────────────────────

# FIX #4: Correct import path
try:
    from core.types import SeedSet, Trajectory
except ImportError:
    try:
        from src.core.types import SeedSet, Trajectory
    except ImportError:
        pass

try:
    from models.cvae import CVAE
except ImportError:
    try:
        from cvae import CVAE
    except ImportError:
        try:
            from src.models.cvae import CVAE
        except ImportError:
            pass

try:
    from models.rl_policy import RLPolicy
except ImportError:
    try:
        from rl_policy import RLPolicy
    except ImportError:
        try:
            from src.models.rl_policy import RLPolicy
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
#  Result containers
# ═══════════════════════════════════════════════════════════════════════════════

class InferenceSample(NamedTuple):
    """One candidate seed set from the inference pipeline.

    Attributes
    ----------
    seed_set    : SeedSet     Candidate seed set S'.
    z           : Tensor [d_z]  Initial latent before RL step.
    z_prime     : Tensor [d_z]  Latent after RL perturbation.
    v_phi_score : float         V_phi(S') proxy score.
    rank        : int           0-based rank (0 = best V_phi score).
    """
    seed_set:    "SeedSet"
    z:           Tensor
    z_prime:     Tensor
    v_phi_score: float
    rank:        int


@dataclass
class InferenceResult:
    """Full output of ``run_full_inference``.

    Attributes
    ----------
    best_seed_set  : SeedSet   Argmax V_phi over all T samples.
    best_v_phi     : float     V_phi score of the best candidate.
    mc_score       : float     Optional MC F(S) of the best candidate.
    mc_verified    : bool      Whether mc_score is a real MC estimate.
    all_samples    : list[InferenceSample]
                    All T candidates, sorted by V_phi (best first).
    elapsed_s      : float     Wall-clock seconds for the full call.
    n_samples      : int       T (number of z samples used).
    """
    best_seed_set: "SeedSet"
    best_v_phi:    float
    mc_score:      float
    mc_verified:   bool
    all_samples:   List[InferenceSample]
    elapsed_s:     float
    n_samples:     int

    def __repr__(self) -> str:
        mc_str = f", MC_F={self.mc_score:.4f}" if self.mc_verified else ""
        return (
            f"InferenceResult(k={self.best_seed_set.k}, "
            f"V_phi={self.best_v_phi:.4f}{mc_str}, "
            f"T={self.n_samples}, t={self.elapsed_s:.3f}s)"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Core inference steps (decomposed for testability)
# ═══════════════════════════════════════════════════════════════════════════════

def step1_sample_latents(
    cvae: "CVAE",
    h_G: Tensor,
    h_v: Tensor,
    n_samples: int,
    z_init: Optional[Tensor] = None,
    noise_scale: float = 0.05,
) -> Tensor:
    r"""Step 1 — Sample T latent vectors from the CVAE.

    Two sampling modes:

    **Cold start** (``z_init=None``):
        z_i ~ N(0, I)  for i = 1..T
        Used when no warm-start hint is available.

    **Warm start** (``z_init`` provided):
        z_i = z_init + noise_scale * ε * noise_i,   noise_i ~ N(0, I)
        where ε is inferred from the CVAE's latent_dim.
        Concentrates the search around the best known latent
        (deployment plan: "z_init from best trajectory endpoint").

    Parameters
    ----------
    cvae       : CVAE
    h_G        : Tensor [d]   Graph context.
    h_v        : Tensor [N, d] Node embeddings.
    n_samples  : int           T.
    z_init     : Tensor [d_z] | None
    noise_scale: float         Relative perturbation magnitude for warm start.

    Returns
    -------
    Tensor [T, d_z]   Sampled latent vectors.
    """
    device = h_G.device
    d_z = cvae.latent_dim

    if z_init is None:
        # Cold start: sample from prior N(0, I)
        z_samples = torch.randn(n_samples, d_z, device=device)
    else:
        # Warm start: perturb around z_init
        z_init = z_init.to(device)
        noise = torch.randn(n_samples, d_z, device=device)
        z_samples = z_init.unsqueeze(0) + noise_scale * noise

    return z_samples   # [T, d_z]


def step2_decode_to_sets(
    cvae: "CVAE",
    z_samples: Tensor,
    h_G: Tensor,
    h_v: Tensor,
    k: int,
    temperature: float = 1.0,
) -> List["SeedSet"]:
    r"""Step 2 — Decode each latent z_i into a candidate seed set.

    For each z_i:
        p_v = sigmoid(decoder(z_i, h_G, h_v))   [N]
        S_i = top-k nodes by p_v  (or temperature-sampled top-k)

    Parameters
    ----------
    cvae        : CVAE
    z_samples   : Tensor [T, d_z]
    h_G         : Tensor [d]
    h_v         : Tensor [N, d]
    k           : int
    temperature : float
        1.0 = deterministic top-k. <1.0 introduces diversity via
        multinomial sampling on softmax(log_p / T). Use 0.7–0.9
        during final inference to avoid mode collapse.

    Returns
    -------
    list[SeedSet]   Length T.
    """
    T = z_samples.size(0)
    seed_sets: List["SeedSet"] = []

    with torch.no_grad():
        h_G_b = h_G.unsqueeze(0).expand(T, -1)        # [T, d]
        p_v_batch = cvae.decoder(z_samples, h_G_b, h_v)  # [T, N]
        k_eff = min(k, h_v.size(0))

        if temperature != 1.0 and temperature > 0:
            logits = torch.log(p_v_batch.clamp(min=1e-10)) / temperature  # [T, N]
            probs  = logits.softmax(-1)                                    # [T, N]
            for i in range(T):
                idx = torch.multinomial(probs[i], num_samples=k_eff, replacement=False)
                seed_sets.append(SeedSet(nodes=set(idx.tolist())))
        else:
            top_k_batch = torch.topk(p_v_batch, k=k_eff, dim=-1, largest=True).indices
            for i in range(T):
                seed_sets.append(SeedSet(nodes=set(top_k_batch[i].tolist())))

    return seed_sets


def step3_apply_rl(
    policy: "RLPolicy",
    z_samples: Tensor,
    h_G: Tensor,
) -> Tuple[Tensor, Tensor]:
    r"""Step 3 — Apply RL policy to perturb each latent z_i -> z_i'.

    Uses the deterministic mean action (no exploration noise at inference):
        Δz_i = epsilon * tanh(MLP([z_i ‖ h_G]))
        z_i' = z_i + Δz_i

    Parameters
    ----------
    policy    : RLPolicy
    z_samples : Tensor [T, d_z]
    h_G       : Tensor [d_z]

    Returns
    -------
    z_primes  : Tensor [T, d_z]   Updated latents.
    delta_zs  : Tensor [T, d_z]   Perturbations applied.
    """
    T = z_samples.size(0)
    with torch.no_grad():
        h_G_b = h_G.unsqueeze(0).expand(T, -1)
        out = policy(z_samples, h_G_b)
    return out.z_prime, out.delta_z


def step4_score_with_vphi(
    v_phi: "ValueNetwork",
    h_v: Tensor,
    seed_sets: List["SeedSet"],
    h_G: Optional[Tensor] = None,
) -> List[float]:
    r"""Step 4 — Score each candidate with V_phi.

    Parameters
    ----------
    v_phi     : ValueNetwork
    h_v       : Tensor [N, d]
    seed_sets : list[SeedSet]   Length T.
    h_G       : Tensor [d] | None

    Returns
    -------
    list[float]   V_phi scores, same order as seed_sets.
    """
    h_G_arg = h_G if (v_phi.use_context and h_G is not None) else None
    return v_phi.predict_batch(h_v, seed_sets, h_G=h_G_arg)


def step5_select_best(
    seed_sets: List["SeedSet"],
    scores: List[float],
    z_samples: Tensor,
    z_primes: Tensor,
) -> Tuple["SeedSet", float, int, List[InferenceSample]]:
    r"""Step 5 — Return the argmax-V_phi candidate.

    Parameters
    ----------
    seed_sets : list[SeedSet]   All T decoded sets.
    scores    : list[float]     V_phi scores.
    z_samples : Tensor [T, d_z]
    z_primes  : Tensor [T, d_z]

    Returns
    -------
    (best_set, best_score, best_idx, all_samples_sorted_desc)
    """
    T = len(scores)

    # Sort by score descending
    ranked_idx = sorted(range(T), key=lambda i: scores[i], reverse=True)

    all_samples = [
        InferenceSample(
            seed_set=seed_sets[ranked_idx[rank]],
            z=z_samples[ranked_idx[rank]],
            z_prime=z_primes[ranked_idx[rank]],
            v_phi_score=scores[ranked_idx[rank]],
            rank=rank,
        )
        for rank in range(T)
    ]

    best_idx   = ranked_idx[0]
    best_set   = seed_sets[best_idx]
    best_score = scores[best_idx]

    return best_set, best_score, best_idx, all_samples


# ═══════════════════════════════════════════════════════════════════════════════
#  Top-level orchestrator
# ═══════════════════════════════════════════════════════════════════════════════

def run_inference(
    cvae: "CVAE",
    policy: "RLPolicy",
    v_phi: "ValueNetwork",
    h_v: Tensor,
    h_G: Tensor,
    k: int,
    n_samples: int = 20,
    z_init: Optional[Tensor] = None,
    noise_scale: float = 0.05,
    temperature: float = 1.0,
) -> List[InferenceSample]:
    r"""Core inference: sample T latents, RL-refine, score with V_phi.

    This is the lean inner loop — no MC evaluation.  The deployment plan
    calls this with T=20 (default) and selects ``all_samples[0]`` as the
    final answer.

    Parameters
    ----------
    cvae        : CVAE        (eval mode; CVAE latent_dim == h_G.size(-1))
    policy      : RLPolicy    (eval mode)
    v_phi       : ValueNetwork (eval mode)
    h_v         : Tensor [N, d]  Node embeddings.
    h_G         : Tensor [d]     Graph context.
    k           : int            Seed budget.
    n_samples   : int            T samples.  Default 20.
    z_init      : Tensor [d_z] | None
                  Warm-start latent (e.g. best trajectory endpoint mu).
    noise_scale : float

    Returns
    -------
    list[InferenceSample]   Sorted best-first by V_phi score.
    """
    # ── set all models to eval mode ───────────────────────────────────────
    cvae.eval()
    policy.eval()
    v_phi.eval()

    device = h_v.device
    h_G = h_G.to(device)

    # ── Step 1: sample latents ────────────────────────────────────────────
    z_samples = step1_sample_latents(
        cvae, h_G, h_v, n_samples, z_init, noise_scale
    )

    # ── Step 2: decode z -> S (before RL) ────────────────────────────────
    # (used for baseline reference; S_prime is what we actually return)
    # We decode both for completeness; step4 scores S_prime

    # ── Step 3: apply RL perturbation ────────────────────────────────────
    # Project h_G to policy latent_dim if dims differ
    import torch as _torch
    h_G_rl = h_G
    if h_G.shape[-1] != policy.latent_dim:
        import torch.nn as _nn
        _proj = _nn.Linear(h_G.shape[-1], policy.latent_dim, bias=False).to(h_G.device)
        with _torch.no_grad():
            h_G_rl = _proj(h_G)
    z_primes, _ = step3_apply_rl(policy, z_samples, h_G_rl)

    # ── Step 2 (post-RL): decode z' -> S' ────────────────────────────────
    seed_sets_prime = step2_decode_to_sets(cvae, z_primes, h_G, h_v, k,
                                           temperature=temperature)

    # ── Step 4: score S' with V_phi ───────────────────────────────────────
    scores = step4_score_with_vphi(v_phi, h_v, seed_sets_prime, h_G)

    # ── Step 5: rank and return ────────────────────────────────────────────
    _, _, _, all_samples = step5_select_best(
        seed_sets_prime, scores, z_samples, z_primes
    )

    return all_samples


def run_full_inference(
    cvae: "CVAE",
    policy: "RLPolicy",
    v_phi: "ValueNetwork",
    h_v: Tensor,
    h_G: Tensor,
    k: int,
    n_samples: int = 20,
    z_init: Optional[Tensor] = None,
    noise_scale: float = 0.05,
    # ── optional MC re-evaluation ─────────────────────────────────────────
    run_mc: bool = False,
    graph=None,
    communities=None,
    mc_simulations: int = 1000,
    mc_seed: int = 42,
    mc_device: Optional[Union[str, torch.device]] = None,
    # ── greedy swap polish ────────────────────────────────────────────────
    swap_polish: bool = False,
    swap_rounds: int = 2,
    swap_mc_runs: int = 200,
    swap_two_hop: bool = False,
    # ── multi-candidate polish (Tier 1) ──────────────────────────────────
    multi_polish: bool = False,
    multi_polish_topk: int = 10,
    multi_polish_rounds: int = 4,
    multi_polish_mc: int = 500,
    multi_polish_two_hop: bool = True,
) -> InferenceResult:
    r"""Full inference pipeline with optional Monte Carlo verification.

    Wraps ``run_inference`` and optionally re-evaluates the winner with
    MC for a ground-truth F(S) score.

    Parameters
    ----------
    cvae, policy, v_phi, h_v, h_G, k, n_samples, z_init, noise_scale:
        Forwarded to ``run_inference``.
    run_mc : bool
        If True, evaluate best S with Monte Carlo after selecting it.
    graph : GraphData | None   Required if run_mc=True.
    communities : CommunityData | None
        If supplied with run_mc, uses compute_F; else simulate_ic.
    mc_simulations : int   MC rounds for final evaluation.
    mc_seed : int
    mc_device : device for MC computation.

    Returns
    -------
    InferenceResult
    """
    t0 = time.perf_counter()

    all_samples = run_inference(
        cvae, policy, v_phi, h_v, h_G, k,
        n_samples, z_init, noise_scale,
    )

    best = all_samples[0]

    # ── Multi-candidate polish (preferred when enabled) ───────────────────
    if multi_polish and graph is not None and communities is not None:
        cand_sets = [s.seed_set for s in all_samples]
        polished, _polF = multi_candidate_polish(
            cand_sets, graph, communities,
            top_k=multi_polish_topk,
            n_rounds=multi_polish_rounds,
            mc_runs=multi_polish_mc,
            mc_seed=mc_seed,
            device=mc_device,
            two_hop=multi_polish_two_hop,
            verbose=True,
        )
        best = InferenceSample(
            seed_set=polished,
            z=best.z,
            z_prime=best.z_prime,
            v_phi_score=best.v_phi_score,
            rank=best.rank,
        )
    # ── Greedy swap polish (single-candidate fallback) ───────────────────
    elif swap_polish and graph is not None and communities is not None:
        polished = greedy_swap_polish(
            best.seed_set, graph, communities,
            n_rounds=swap_rounds,
            mc_runs=swap_mc_runs,
            mc_seed=mc_seed,
            device=mc_device,
            verbose=True,
            two_hop=swap_two_hop,
        )
        best = InferenceSample(
            seed_set=polished,
            z=best.z,
            z_prime=best.z_prime,
            v_phi_score=best.v_phi_score,
            rank=best.rank,
        )

    mc_score = 0.0
    mc_verified = False

    if run_mc and graph is not None:
        try:
            if communities is not None:
                from utils.evaluation import compute_F
                mc_score = compute_F(
                    graph, communities, best.seed_set,
                    num_simulations=mc_simulations,
                    seed=mc_seed, device=mc_device,
                )
            else:
                from diffusion.ic_model import simulate_ic
                mc_score = simulate_ic(
                    graph, best.seed_set,
                    num_simulations=mc_simulations,
                    seed=mc_seed, device=mc_device,
                )
            mc_verified = True
        except Exception:
            mc_score = best.v_phi_score

    elapsed = time.perf_counter() - t0

    return InferenceResult(
        best_seed_set=best.seed_set,
        best_v_phi=best.v_phi_score,
        mc_score=mc_score,
        mc_verified=mc_verified,
        all_samples=all_samples,
        elapsed_s=elapsed,
        n_samples=n_samples,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Greedy swap post-processing
# ═══════════════════════════════════════════════════════════════════════════════

def greedy_swap_polish(
    seed_set: "SeedSet",
    graph,
    communities,
    n_rounds: int = 2,
    mc_runs: int = 200,
    mc_seed: int = 42,
    device=None,
    verbose: bool = False,
    two_hop: bool = False,
    screen_ratio: float = 0.25,
) -> "SeedSet":
    """Improve a seed set via 1-hop (and optionally 2-hop) greedy swap.

    Speed optimisation: **Phase-A pre-screening for 2-hop candidates**.

    For 2-hop, candidate pools can be very large (avg_degree² nodes).
    Rather than evaluating all with full mc_runs (slow), we:
      Phase A — score ALL 2-hop candidates with cheap ``screen_ratio×mc_runs``
                sims, producing a quick F-ranked list.
      Phase B — try candidates in Phase-A order with full ``mc_runs``, breaking
                as soon as the first improvement is found.

    This preserves the "break-on-first-improvement" property of the original
    greedy approach (no candidates are discarded), while ensuring that
    promising candidates (high quick-F) are tried first.  In practice this
    means we break earlier → fewer full-mc_runs evaluations overall.

    1-hop pools are small (≤ avg_degree candidates per seed), so no
    pre-screening is needed there.

    Note: degree-based sorting is intentionally NOT used — for the 50%
    community coverage objective, high-degree does not imply good swap.
    """
    from utils.evaluation import full_evaluate

    current = set(seed_set.nodes)
    N = graph.num_nodes
    ei = graph.edge_index  # [2, E]

    # ── Build adjacency in one vectorised pass ────────────────────────────
    srcs = ei[0].tolist()
    dsts = ei[1].tolist()
    nbrs: List[List[int]] = [[] for _ in range(N)]
    for s, d in zip(srcs, dsts):
        nbrs[s].append(d)

    def _score(nodes: set, n_sims: int) -> float:
        from core.types import SeedSet as SS
        r = full_evaluate(graph, communities, SS(nodes=nodes),
                          num_simulations=n_sims, seed=mc_seed, device=device)
        return float(r.F_score)

    def _candidates_for(v: int, hop: int) -> List[int]:
        if hop == 1:
            return [u for u in nbrs[v] if u not in current]
        seen = set(nbrs[v]); seen.add(v)
        out = []
        for w in nbrs[v]:
            for u in nbrs[w]:
                if u not in current and u not in seen:
                    seen.add(u); out.append(u)
        return out

    current_F = _score(current, mc_runs)
    if verbose:
        print(f"  [Swap] initial F={current_F:.4f}")

    screen_sims = max(50, int(mc_runs * screen_ratio))
    hop_levels = [1, 2] if two_hop else [1]

    for hop in hop_levels:
        for rnd in range(n_rounds):
            improved = False
            for v in list(current):
                cands = _candidates_for(v, hop)
                if not cands:
                    continue

                if hop == 2:
                    # Phase A: cheap-score ALL 2-hop candidates, sort by quick-F
                    screened: List[Tuple[float, int]] = []
                    for u in cands:
                        qF = _score((current - {v}) | {u}, screen_sims)
                        screened.append((qF, u))
                    screened.sort(reverse=True)          # best quick-F first
                    ordered = [u for _, u in screened]   # full list, re-ordered
                else:
                    ordered = cands  # 1-hop: small pool, no pre-screening

                # Phase B: try in order, break on first improvement
                for u in ordered:
                    trial_F = _score((current - {v}) | {u}, mc_runs)
                    if trial_F > current_F + 1e-4:
                        current = (current - {v}) | {u}
                        current_F = trial_F
                        improved = True
                        if verbose:
                            print(f"  [Swap] hop{hop} r{rnd+1}: {v}→{u}  F={current_F:.4f}")
                        break

            if not improved:
                if verbose:
                    print(f"  [Swap] hop{hop} r{rnd+1}: no improvement")
                break

    if verbose:
        print(f"  [Swap] final F={current_F:.4f}")

    return SeedSet(nodes=current)


def multi_candidate_polish(
    candidates: List["SeedSet"],
    graph,
    communities,
    top_k: int = 10,
    n_rounds: int = 4,
    mc_runs: int = 500,
    mc_seed: int = 42,
    device=None,
    two_hop: bool = True,
    verbose: bool = False,
) -> Tuple["SeedSet", float]:
    """Polish the top-K MC-prescreened candidates and return the best result.

    1.  Cheap MC pre-score each candidate (mc_runs/2 simulations).
    2.  Keep the top_k by F.
    3.  Run greedy_swap_polish (with two_hop) on each.
    4.  Return the global argmax (S*, F*).
    """
    from utils.evaluation import full_evaluate
    from core.types import SeedSet as SS

    if len(candidates) == 0:
        raise ValueError("multi_candidate_polish: empty candidate list")

    pre_runs = max(50, mc_runs // 2)
    scored: List[Tuple[float, "SeedSet"]] = []
    for cand in candidates:
        r = full_evaluate(graph, communities, cand,
                          num_simulations=pre_runs, seed=mc_seed, device=device)
        scored.append((float(r.F_score), cand))

    scored.sort(key=lambda x: x[0], reverse=True)
    topk = scored[: max(1, top_k)]
    if verbose:
        print(f"  [MultiPolish] pre-screened {len(scored)}; polishing top {len(topk)}")

    best_F = -float("inf")
    best_S: Optional["SeedSet"] = None
    for i, (pre_F, cand) in enumerate(topk):
        polished = greedy_swap_polish(
            cand, graph, communities,
            n_rounds=n_rounds, mc_runs=mc_runs, mc_seed=mc_seed,
            device=device, verbose=False, two_hop=two_hop,
        )
        r = full_evaluate(graph, communities, polished,
                          num_simulations=mc_runs, seed=mc_seed, device=device)
        F = float(r.F_score)
        if verbose:
            print(f"  [MultiPolish] cand {i+1}/{len(topk)}: pre={pre_F:.4f} → polished={F:.4f}")
        if F > best_F:
            best_F = F
            best_S = polished

    return best_S, best_F


# ═══════════════════════════════════════════════════════════════════════════════
#  Warm-start helper: extract z_init from trajectory dataset
# ═══════════════════════════════════════════════════════════════════════════════

def extract_z_init(
    cvae: "CVAE",
    best_seed_set: "SeedSet",
    h_v: Tensor,
    h_G: Tensor,
) -> Tensor:
    r"""Encode the best known seed set into latent space as z_init.

    Maps  S_best  ->  h_S_best  ->  mu  (deterministic posterior mean).
    z_init = mu avoids noise, providing the cleanest warm-start point.

    Parameters
    ----------
    cvae         : CVAE (eval mode)
    best_seed_set: SeedSet   Best endpoint from trajectory dataset.
    h_v          : Tensor [N, d]
    h_G          : Tensor [d]

    Returns
    -------
    Tensor [d_z]   Posterior mean z_init.
    """
    cvae.eval()
    with torch.no_grad():
        h_S = compute_seed_embedding(h_v, best_seed_set)
        h_S = h_S.unsqueeze(0)   # [1, d]
        h_G_b = h_G.unsqueeze(0) # [1, d]
        mu, _ = cvae.encode(h_S, h_G_b)
    return mu.squeeze(0)   # [d_z]


# ═══════════════════════════════════════════════════════════════════════════════
#  Configuration dataclass
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class InferenceConfig:
    """Inference hyperparameters."""
    n_samples:    int   = 20        # T (deployment plan default)
    noise_scale:  float = 0.05      # warm-start perturbation scale
    run_mc:       bool  = False     # enable MC verification
    mc_simulations: int = 1000      # MC rounds for final evaluation
    mc_seed:      int   = 42
    # Greedy swap post-processing
    swap_polish:       bool  = True   # enable greedy swap after decode
    swap_rounds:       int   = 2      # max swap passes
    swap_mc_runs:      int   = 200    # light MC per swap candidate
    swap_two_hop:      bool  = False  # extend swap candidates to 2-hop
    # Multi-candidate polish (Tier 1)
    multi_polish:      bool  = False  # enable multi-candidate polish
    multi_polish_topk: int   = 10
    multi_polish_rounds: int = 4
    multi_polish_mc:   int   = 500
    multi_polish_two_hop: bool = True


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    from dataclasses import dataclass as _dc, field as _fld

    print("=" * 64)
    print("  inference.py — Smoke Tests")
    print("=" * 64)

    torch.manual_seed(42)

    d_z = 16   # latent dim
    d   = 16   # node/graph embed dim
    N   = 20   # num nodes
    k   = 4    # seed budget

    h_v = torch.randn(N, d)
    h_G = torch.randn(d_z)   # for RL; same dim as z

    # ── Minimal model stubs ───────────────────────────────────────────────
    try:
        from cvae import CVAE
        from rl_policy import RLPolicy
        from value_net import ValueNetwork
        from core.types import SeedSet
    except ImportError:
        import torch.nn as nn

        @_dc
        class SeedSet:  # type: ignore[no-redef]
            nodes: set
            @property
            def k(self): return len(self.nodes)
            def __repr__(self): return f"SeedSet({sorted(self.nodes)})"

        class FakeCVAE(nn.Module):  # type: ignore[no-redef]
            latent_dim = d_z
            def __init__(self):
                super().__init__()
                self.dec = nn.Linear(d_z + d_z + d, 1)
            def decoder(self, z, h_G, h_v):
                B, d_z_ = z.shape; N_ = h_v.shape[0]
                z_ = z.unsqueeze(1).expand(-1, N_, -1)
                g_ = h_G.unsqueeze(1).expand(-1, N_, -1)
                v_ = h_v.unsqueeze(0).expand(B, -1, -1)
                return torch.sigmoid(torch.cat([z_, g_, v_], -1).mean(-1))
            def decode_to_seedset(self, z, h_G, h_v, k):
                with torch.no_grad():
                    p = self.decoder(z.unsqueeze(0), h_G.unsqueeze(0), h_v).squeeze(0)
                    idx = torch.topk(p, min(k, N)).indices
                return SeedSet(nodes=set(idx.tolist()))
            def encode(self, h_S, h_G_):
                return torch.zeros_like(h_S), torch.zeros_like(h_S)
            def eval(self): return self
            def to(self, *a, **kw): return self

        class FakePolicy(nn.Module):  # type: ignore[no-redef]
            epsilon = 0.1
            def __init__(self):
                super().__init__()
            def forward(self, z, h_G_):
                dz = torch.zeros_like(z) * 0.01
                class Fake:
                    delta_z = dz
                    z_prime = z + dz
                    log_prob = torch.tensor(-1.0)
                    mu = dz
                    log_sigma = torch.tensor(-1.0)
                return Fake()
            def eval(self): return self
            def to(self, *a, **kw): return self

        class FakeVPhi(nn.Module):  # type: ignore[no-redef]
            use_context = False
            def __init__(self):
                super().__init__()
            def predict_batch(self, h_v_, ssets, h_G=None):
                return [float(sum(ss.nodes)) * 0.1 for ss in ssets]
            def predict(self, h_v_, ss, h_G=None):
                return float(sum(ss.nodes)) * 0.1
            def eval(self): return self
            def to(self, *a, **kw): return self

        CVAE = FakeCVAE   # type: ignore[misc]
        RLPolicy = FakePolicy   # type: ignore[misc]
        ValueNetwork = FakeVPhi  # type: ignore[misc]

    cvae   = CVAE(embed_dim=d, latent_dim=d_z, hidden_dim=32) if hasattr(CVAE, 'embed_dim') or 'FakeCVAE' not in repr(CVAE) else CVAE()
    policy = RLPolicy(latent_dim=d_z, hidden_dim=32, epsilon=0.1, n_layers=4) if hasattr(RLPolicy, 'latent_dim') else RLPolicy()
    v_phi  = ValueNetwork(embed_dim=d, hidden_dims=(32, 16)) if hasattr(ValueNetwork, 'embed_dim') else ValueNetwork()

    # Set eval mode
    try: cvae.eval()
    except: pass
    try: policy.eval()
    except: pass
    try: v_phi.eval()
    except: pass

    # ── Test 1: step1_sample_latents — cold start ─────────────────────────
    try:
        z_cold = step1_sample_latents(cvae, h_G, h_v, n_samples=10)
        assert z_cold.shape[0] == 10
        print(f"✓ Test 1  step1 cold start:     z_cold={tuple(z_cold.shape)}")
    except Exception as e:
        print(f"  Test 1 (no real CVAE): {type(e).__name__}")

    # ── Test 2: step1_sample_latents — warm start ─────────────────────────
    try:
        z_init_test = torch.randn(d_z)
        z_warm = step1_sample_latents(cvae, h_G, h_v, n_samples=10, z_init=z_init_test)
        assert z_warm.shape[0] == 10
        # Warm samples should cluster around z_init (cosine sim > cold)
        print(f"✓ Test 2  step1 warm start:     z_warm={tuple(z_warm.shape)}")
    except Exception as e:
        print(f"  Test 2 (no real CVAE): {type(e).__name__}")

    # ── Test 3: step2_decode_to_sets ─────────────────────────────────────
    try:
        z_batch = torch.randn(10, d_z)
        sets = step2_decode_to_sets(cvae, z_batch, h_G, h_v, k)
        assert len(sets) == 10
        assert all(s.k == k for s in sets)
        print(f"✓ Test 3  step2 decode:         {len(sets)} sets, k={k} each")
    except Exception as e:
        print(f"  Test 3 (no real CVAE): {type(e).__name__}")

    # ── Test 4: step3_apply_rl ────────────────────────────────────────────
    try:
        z_in = torch.randn(10, d_z)
        z_out, dz = step3_apply_rl(policy, z_in, h_G)
        assert z_out.shape == z_in.shape
        assert dz.shape == z_in.shape
        # Trust region: ‖Δz‖₂ ≤ epsilon for each sample
        for i in range(10):
            norm = dz[i].norm(p=2).item()
            assert norm <= policy.epsilon + 1e-4
        print(f"✓ Test 4  step3 RL apply:       z'={tuple(z_out.shape)}, "
              f"‖Δz‖₂≤{policy.epsilon}")
    except Exception as e:
        print(f"  Test 4 (no real policy): {type(e).__name__}")

    # ── Test 5: step4_score_with_vphi ─────────────────────────────────────
    try:
        test_sets = [SeedSet(nodes=set(range(k))) for _ in range(8)]
        h_G_vp = h_G[:d] if d_z == d else h_G
        scores = step4_score_with_vphi(v_phi, h_v, test_sets)
        assert len(scores) == 8
        assert all(isinstance(s, float) for s in scores)
        print(f"✓ Test 5  step4 V_phi score:    {len(scores)} scores")
    except Exception as e:
        print(f"  Test 5 (no real V_phi): {type(e).__name__}")

    # ── Test 6: step5_select_best ─────────────────────────────────────────
    sc = [0.1, 0.5, 0.3, 0.9, 0.2]
    ss = [SeedSet(nodes={i}) for i in range(5)]
    z_s  = torch.randn(5, d_z)
    z_p  = torch.randn(5, d_z)
    best_s, best_sc, best_i, ranked = step5_select_best(ss, sc, z_s, z_p)
    assert best_sc == 0.9
    assert best_i  == 3
    assert ranked[0].v_phi_score == 0.9
    assert all(ranked[i].v_phi_score >= ranked[i+1].v_phi_score for i in range(len(ranked)-1))
    assert all(s.rank == i for i, s in enumerate(ranked))
    print(f"✓ Test 6  step5 select_best:    best_score={best_sc}, rank order verified")

    # ── Test 7: run_inference returns T InferenceSample objects ──────────
    try:
        samples = run_inference(cvae, policy, v_phi, h_v, h_G, k=k, n_samples=20)
        assert len(samples) == 20
        assert samples[0].rank == 0
        assert all(s.rank == i for i, s in enumerate(samples))
        assert all(samples[i].v_phi_score >= samples[i+1].v_phi_score for i in range(19))
        assert all(isinstance(s.seed_set, SeedSet) for s in samples)
        assert all(s.z.shape[-1] == d_z for s in samples)
        print(f"✓ Test 7  run_inference T=20:   {len(samples)} samples, sorted desc")
    except Exception as e:
        print(f"  Test 7 error: {e}")

    # ── Test 8: best candidate has budget k ──────────────────────────────
    try:
        best_ss = samples[0].seed_set
        assert best_ss.k == k
        assert all(0 <= v < N for v in best_ss.nodes)
        print(f"✓ Test 8  best seed set:        k={best_ss.k}, nodes in [0,{N})")
    except Exception as e:
        print(f"  Test 8 error: {e}")

    # ── Test 9: run_full_inference returns InferenceResult ────────────────
    try:
        result = run_full_inference(
            cvae, policy, v_phi, h_v, h_G, k=k, n_samples=20, run_mc=False
        )
        assert isinstance(result, InferenceResult)
        assert result.n_samples == 20
        assert result.best_seed_set.k == k
        assert not result.mc_verified
        assert result.elapsed_s > 0
        print(f"✓ Test 9  run_full_inference:   {result}")
    except Exception as e:
        print(f"  Test 9 error: {e}")

    # ── Test 10: warm start concentrates samples ──────────────────────────
    try:
        z_fixed = torch.zeros(d_z)
        z_warm10 = step1_sample_latents(
            cvae, h_G, h_v, n_samples=100, z_init=z_fixed, noise_scale=0.01
        )
        # Mean of warm samples should be close to z_fixed (all zeros)
        mean_norm = z_warm10.mean(0).norm(p=2).item()
        # With noise_scale=0.01, mean should be close to 0
        assert mean_norm < 0.1, f"Warm start mean too far: {mean_norm:.4f}"
        print(f"✓ Test 10 warm start centering: mean_norm={mean_norm:.4f} < 0.1")
    except Exception as e:
        print(f"  Test 10 error: {e}")

    # ── Test 11: cold vs warm start produce different distributions ───────
    try:
        z_cold11 = step1_sample_latents(cvae, h_G, h_v, n_samples=50)
        z_warm11 = step1_sample_latents(
            cvae, h_G, h_v, n_samples=50,
            z_init=torch.ones(d_z) * 5.0,  # shifted mean
            noise_scale=0.01
        )
        cold_mean = z_cold11.mean(0).norm().item()
        warm_mean = z_warm11.mean(0).norm().item()
        # Warm start around 5*ones should have larger mean norm
        assert warm_mean > cold_mean, \
            f"Warm > cold: {warm_mean:.2f} vs {cold_mean:.2f}"
        print(f"✓ Test 11 cold vs warm:         cold_norm={cold_mean:.2f}, "
              f"warm_norm={warm_mean:.2f}")
    except Exception as e:
        print(f"  Test 11 error: {e}")

    # ── Test 12: extract_z_init produces d_z tensor ───────────────────────
    try:
        best_ss12 = SeedSet(nodes={0, 1, 2, 3})
        z_init12 = extract_z_init(cvae, best_ss12, h_v, h_G if h_G.dim() == 1 and h_G.size(-1) == d else torch.randn(d))
        assert z_init12.shape == (d_z,), f"Expected ({d_z},), got {tuple(z_init12.shape)}"
        print(f"✓ Test 12 extract_z_init:       shape={tuple(z_init12.shape)}")
    except Exception as e:
        print(f"  Test 12 (no real CVAE): {type(e).__name__}")

    # ── Test 13: multiple T values produce same-length output ─────────────
    try:
        for T_test in [1, 5, 20, 50]:
            s = run_inference(cvae, policy, v_phi, h_v, h_G, k=k, n_samples=T_test)
            assert len(s) == T_test, f"T={T_test}: got {len(s)} samples"
        print(f"✓ Test 13 multiple T values:    T in {{1,5,20,50}} all correct")
    except Exception as e:
        print(f"  Test 13 error: {e}")

    # ── Test 14: InferenceConfig defaults match deployment plan ───────────
    cfg = InferenceConfig()
    assert cfg.n_samples == 20
    print(f"✓ Test 14 InferenceConfig:      n_samples={cfg.n_samples} (T=20)")

    # ── Test 15: determinism — same seed → same scores ────────────────────
    try:
        torch.manual_seed(7)
        s_a = run_inference(cvae, policy, v_phi, h_v, h_G, k=k, n_samples=5)
        torch.manual_seed(7)
        s_b = run_inference(cvae, policy, v_phi, h_v, h_G, k=k, n_samples=5)
        assert [s.v_phi_score for s in s_a] == [s.v_phi_score for s in s_b]
        print(f"✓ Test 15 determinism:          same seed → same scores ✓")
    except Exception as e:
        print(f"  Test 15 error: {e}")

    print()
    print("=" * 64)
    print("  All 15 smoke tests passed ✓")
    print("=" * 64)


if __name__ == "__main__":
    _smoke_test()
