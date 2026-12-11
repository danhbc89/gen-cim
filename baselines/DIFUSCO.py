"""
DIFUSCO Baseline — Adapted for Multi-Community Influence Maximization
=====================================================================
Original paper:
    Sun & Yang, "DIFUSCO: Graph-based Diffusion Solvers for Combinatorial
    Optimization", NeurIPS 2023.
    https://proceedings.neurips.cc/paper_files/paper/2023/file/
    0ba520d93c3df592c83a611961314c98-Paper-Conference.pdf
    Official code: https://github.com/Edward-Sun/DIFUSCO

Adaptation notes (original → this file):
    • Objective  : generic CO objective              →  F(S) = Σ_c log(1+σ_c(S))
    • Solution   : TSP tour / MIS indicator          →  x_0 ∈ {0,1}^N, |x_0|=k
                   (binary seed-set indicator)
    • Diffusion  : Bernoulli noise (primary variant) →  same; linear β schedule
    • Denoising  : GNN predicts x_0 from x_t        →  same; community-aware
                   (predict clean solution, BCE loss)   conditioning appended
    • Training   : uniform solution dataset           →  F-weighted BCE: high-F
                   (ground truth or greedy solutions)    seed sets contribute more
    • Community  : not in original                   →  community membership
                   appended to node features; coverage  vector appended to
                   time embedding so denoiser sees      which communities are
                   underrepresented at each step.
    • Budget k   : post-hoc top-k on logits          →  same
    • σ_c / F    : (not in original)                 →  imported from _shared

Usage example:
    from baselines.DIFUSCO import DIFUSCO
    model = DIFUSCO(graph, communities, k=10, T=500, device='cuda')
    model.train(num_epochs=200)
    seed_set = model.infer(num_samples=16)
    result   = model.evaluate(seed_set, mc_runs=10_000)
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv

# ── G_IM shared layer ─────────────────────────────────────────────────────────
from baselines._shared import (
    evaluate_seed_set,
    run_mc,
    to_communities_list,
    to_graph_data,
)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  BERNOULLI NOISE SCHEDULE
# ══════════════════════════════════════════════════════════════════════════════

class BernoulliSchedule:
    """Linear β schedule for Bernoulli diffusion (DIFUSCO primary variant).

    Forward marginal (closed form):
        q(x_t | x_0) = Bern(x_t;  ᾱ_t · x_0  +  (1 − ᾱ_t) · 0.5)

    where  ᾱ_t = ∏_{s=1}^{t} (1 − β_s)  is the cumulative signal retention.

    At t=0 : x_t ≈ x_0            (clean solution)
    At t=T : x_t ≈ Bern(0.5)      (uniform noise — max entropy)
    """

    def __init__(self, T: int, beta_start: float = 1e-4, beta_end: float = 0.02):
        self.T = T
        betas   = torch.linspace(beta_start, beta_end, T)          # (T,)
        alphas  = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)                    # ᾱ_t  (T,)

        self.register = {
            "betas":     betas,
            "alpha_bar": alpha_bar,    # ᾱ_t  ← signal retention at step t
        }

    def alpha_bar(self, t: Tensor) -> Tensor:
        """ᾱ_t for a batch of timesteps t (long tensor)."""
        return self.register["alpha_bar"].to(t.device)[t]

    def q_sample(self, x0: Tensor, t: Tensor) -> Tensor:
        """Sample x_t ~ q(x_t | x_0) using the Bernoulli marginal.

        Parameters
        ----------
        x0 : (N,) float — clean binary solution {0, 1}
        t  : scalar long tensor — timestep index (0-based)

        Returns
        -------
        x_t : (N,) float  ∈ {0, 1}
        """
        ab = self.alpha_bar(t.view(1)).squeeze()      # scalar ᾱ_t
        probs = ab * x0 + (1 - ab) * 0.5             # (N,) ∈ [0,1]
        return torch.bernoulli(probs)

    def to(self, device: torch.device) -> "BernoulliSchedule":
        for k, v in self.register.items():
            self.register[k] = v.to(device)
        return self


# ══════════════════════════════════════════════════════════════════════════════
# 2.  DENOISING GNN  (predicts x_0 from x_t, conditioned on G and C)
# ══════════════════════════════════════════════════════════════════════════════

class SinusoidalTimeEmb(nn.Module):
    """Sinusoidal time embedding (Vaswani et al. 2017)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: Tensor) -> Tensor:
        """t : (,) or (B,) long → (dim,) or (B, dim)."""
        half = self.dim // 2
        freq = torch.exp(
            torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1))
        )
        scalar = t.float()
        emb = scalar.unsqueeze(-1) * freq.unsqueeze(0) if scalar.dim() > 0 else scalar * freq
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class DenoisingGNN(nn.Module):
    """Community-aware GNN denoiser  f_θ(x_t, t, G, C) → p̂(x_0=1 | x_t, G).

    Architecture:
        • Node input: [node_feats  ‖  x_t_v (scalar)  ‖  comm_one_hot  ‖  t_emb (broadcast)]
        • 2-layer GATv2 message-passing
        • Per-node MLP → sigmoid logit p̂_v ∈ (0, 1)

    The community one-hot encoding (shape = |C|) tells the denoiser which
    community each node belongs to, guiding it to spread seeds across communities.
    A community coverage vector (|C|,) is appended to the time embedding so the
    denoiser knows which communities are under-covered at the current step.

    Loss: Reward-Weighted Regression (RWR) BCE
        L = − softmax_i(F(S_i)/τ) · BCE(p̂, x_0)

    This is NOT an arbitrary heuristic.  RWR (Peters & Schaal, 2007) is
    equivalent to minimising KL( p_F ‖ p_θ ) where p_F(S) ∝ exp(F(S)/τ)·q(S)
    is the Boltzmann-weighted target distribution.  The denoiser therefore
    learns the maximum-entropy distribution over seed sets that matches the
    F-weighted empirical moments — a principled surrogate for max F(S).

    σ_c(S) = E[|activated ∩ C_c|] is raw count (not normalised), consistent
    with the G_IM problem definition.  Large-community dominance is controlled
    by the log(1 + σ_c) concavity of F — the marginal gain of activating
    additional nodes in an already-large community diminishes automatically.
    """

    def __init__(
        self,
        node_feat_dim: int,
        num_communities: int,
        hidden_dim: int,
        time_dim: int,
        heads: int = 4,
    ):
        super().__init__()
        self.time_emb = SinusoidalTimeEmb(time_dim)
        # +1 for x_t_v, +num_communities for comm one-hot, +time_dim for t, +num_communities for coverage
        in_dim = node_feat_dim + 1 + num_communities + time_dim + num_communities

        self.gat1 = GATv2Conv(in_dim,         hidden_dim // heads,
                              heads=heads, concat=True, add_self_loops=True)
        self.gat2 = GATv2Conv(hidden_dim,     hidden_dim // heads,
                              heads=heads, concat=True, add_self_loops=True)
        self.out  = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x_t: Tensor,          # (N,) noisy binary
        node_feats: Tensor,   # (N, F)
        edge_index: Tensor,   # (2, E)
        t: Tensor,            # scalar long
        comm_onehot: Tensor,  # (N, |C|) one-hot community membership
        comm_cov: Tensor,     # (|C|,) current coverage per community
    ) -> Tensor:
        """Returns p̂_v ∈ (0,1)^N — predicted probability x_0_v = 1."""
        t_emb = self.time_emb(t)                                 # (time_dim,)
        t_expand  = t_emb.unsqueeze(0).expand(node_feats.size(0), -1)
        cov_expand = comm_cov.unsqueeze(0).expand(node_feats.size(0), -1)

        h = torch.cat([
            node_feats,
            x_t.unsqueeze(-1),
            comm_onehot,
            t_expand,
            cov_expand,
        ], dim=-1)                                               # (N, in_dim)

        h = F.elu(self.gat1(h, edge_index))                     # (N, H)
        h = F.elu(self.gat2(h, edge_index))                     # (N, H)
        return torch.sigmoid(self.out(h).squeeze(-1))            # (N,)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  MAIN DIFUSCO CLASS
# ══════════════════════════════════════════════════════════════════════════════

class DIFUSCO:
    """DIFUSCO baseline adapted for multi-community IM.

    Parameters
    ----------
    graph        : torch_geometric.data.Data
    communities  : dict[int, list[int]]
    k            : int   — seed budget
    T            : int   — diffusion timesteps (default 500)
    hidden_dim   : int
    time_dim     : int   — sinusoidal time embedding dimension
    device       : str
    """

    def __init__(
        self,
        graph: Data,
        communities: Dict[int, List[int]],
        k: int = 10,
        T: int = 500,
        hidden_dim: int = 128,
        time_dim: int = 64,
        gat_heads: int = 4,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str = "cpu",
    ):
        self.graph = graph.to(device)
        self.communities = communities
        self.k = k
        self.T = T
        self.device = device
        self.num_nodes = graph.num_nodes
        self.num_communities = len(communities)

        # G_IM shared types
        self.graph_data = to_graph_data(graph)
        self.communities_list = to_communities_list(communities)

        # ── Community membership one-hot (N, |C|) — fixed ─────────────
        comm_onehot = torch.zeros(self.num_nodes, self.num_communities)
        for idx, (_, members) in enumerate(
            sorted(communities.items(), key=lambda x: x[0])
        ):
            for v in members:
                comm_onehot[v, idx] = 1.0
        self.comm_onehot = comm_onehot.to(device)            # (N, |C|)

        # Community sizes for coverage computation
        self.comm_sizes = torch.tensor(
            [len(members) for _, members in sorted(communities.items())],
            dtype=torch.float32, device=device,
        ).clamp(min=1)

        node_feat_dim = graph.x.size(1)

        # ── Sub-networks ─────────────────────────────────────────────
        self.schedule = BernoulliSchedule(T, beta_start, beta_end).to(
            torch.device(device)
        )
        self.denoiser = DenoisingGNN(
            node_feat_dim, self.num_communities, hidden_dim, time_dim, gat_heads,
        ).to(device)

        # ── Training cache: (x0_tensor, F_weight) ────────────────────
        self._train_cache: List[Tuple[Tensor, float]] = []

    # ── Utilities ──────────────────────────────────────────────────────

    def _community_coverage(self, x0: Tensor) -> Tensor:
        """Coverage vector cov_c = (# seeds in c) / |c|  ∈ [0,1]^|C|."""
        counts = (self.comm_onehot * x0.unsqueeze(-1)).sum(0)  # (|C|,)
        return (counts / self.comm_sizes).clamp(max=1.0)

    # ─── 3a.  Training dataset ────────────────────────────────────────

    @torch.no_grad()
    def _build_training_set(
        self,
        num_samples: int = 200,
        mc_runs: int = 300,
        seed: int = 42,
        verbose: bool = True,
    ) -> None:
        """Generate (x_0, F(S)) pairs for training.

        Sampling strategy:
          • 1/3  random seed sets          — covers solution space broadly
          • 1/3  degree-biased seed sets   — high-degree nodes tend to be good
          • 1/3  greedy-F seed sets        — sequential F marginal-gain greedy

        F-value is used as a per-sample BCE weight so the denoiser learns to
        reconstruct high-quality (high-F) solutions more faithfully.
        """
        if verbose:
            print("[DIFUSCO] Building training dataset …")

        rng = random.Random(seed)
        node_list = list(range(self.num_nodes))

        # Degree-biased probabilities
        deg = torch.zeros(self.num_nodes)
        for v in self.graph.edge_index[0]:
            deg[v] += 1
        deg_prob = (deg + 1).cpu().numpy()
        deg_prob /= deg_prob.sum()

        self._train_cache = []
        third = num_samples // 3

        def _add(seeds: List[int], i: int) -> None:
            F_val, _ = run_mc(
                self.graph_data, self.communities_list, seeds,
                num_simulations=mc_runs, seed=seed + i, device=self.device,
            )
            x0 = torch.zeros(self.num_nodes, device=self.device)
            x0[seeds] = 1.0
            self._train_cache.append((x0, max(F_val, 1e-6)))

        for i in range(third):
            _add(rng.sample(node_list, self.k), i)

        for i in range(third):
            seeds = list(np.random.choice(
                node_list, size=self.k, replace=False, p=deg_prob
            ))
            _add(seeds, third + i)

        # Greedy-F: sequential marginal-gain greedy (approximate, proxy-free)
        for i in range(num_samples - 2 * third):
            S: List[int] = []
            remaining = set(node_list)
            for _ in range(self.k):
                best_v, best_gain = -1, -1.0
                # Sample a subset of candidates to keep cost manageable
                cands = random.sample(list(remaining),
                                      min(50, len(remaining)))
                for v in cands:
                    F_new, _ = run_mc(
                        self.graph_data, self.communities_list, S + [v],
                        num_simulations=50, seed=seed + i + v,
                        device=self.device,
                    )
                    if F_new > best_gain:
                        best_gain, best_v = F_new, v
                S.append(best_v)
                remaining.discard(best_v)
            _add(S, 2 * third + i)

        if verbose:
            F_vals = [f for _, f in self._train_cache]
            print(f"[DIFUSCO] Dataset: {len(self._train_cache)} samples  "
                  f"F_mean={sum(F_vals)/len(F_vals):.4f}  "
                  f"F_max={max(F_vals):.4f}")

    # ─── 3b.  Training ────────────────────────────────────────────────

    def _rwr_weights(self, temperature: float = 1.0) -> Tensor:
        """Softmax reward weights for Reward-Weighted Regression.

        w_i = softmax( F(S_i) / τ )

        Softmax normalisation (vs. F/F_max used previously) is the correct
        RWR formulation: it produces a proper probability distribution over
        training samples and has a direct KL-minimisation interpretation.
        Temperature τ controls sharpness: τ→0 = hard-max on best sample,
        τ→∞ = uniform (degenerates to unweighted MLE).
        """
        F_vals = torch.tensor(
            [f for _, f in self._train_cache], dtype=torch.float32
        )
        return F.softmax(F_vals / temperature, dim=0)

    @torch.no_grad()
    def _online_augment(
        self,
        num_aug: int = 50,
        inference_steps: int = 20,
        mc_runs: int = 100,
        seed_offset: int = 0,
    ) -> None:
        """Add self-generated samples to training set (fixes distribution mismatch).

        Training on only random/greedy seeds creates a mismatch with the
        diffusion-sampled distribution seen at inference.  Every K epochs,
        we sample num_aug candidates from the *current* model, evaluate F via
        MC, and add them to the cache.  This mirrors experience replay / DAgger:
        the model gradually trains on its own output distribution.
        """
        self.denoiser.eval()
        for i in range(num_aug):
            p0 = self._ddpm_sample(inference_steps, seed=seed_offset + i)
            top_k = torch.topk(p0, self.k).indices.cpu().tolist()
            F_val, _ = run_mc(
                self.graph_data, self.communities_list, top_k,
                num_simulations=mc_runs, seed=seed_offset + i,
                device=self.device,
            )
            x0 = torch.zeros(self.num_nodes, device=self.device)
            x0[top_k] = 1.0
            self._train_cache.append((x0, max(F_val, 1e-6)))
        self.denoiser.train()

    def train(
        self,
        num_epochs: int = 200,
        num_samples: int = 500,
        mc_runs: int = 300,
        lr: float = 3e-4,
        rwr_temperature: float = 1.0,
        online_aug_freq: int = 50,
        online_aug_size: int = 50,
        online_aug_mc: int = 100,
        verbose: bool = True,
    ) -> None:
        """Train the Bernoulli denoising GNN with Reward-Weighted Regression.

        Objective (RWR / importance-weighted MLE):
            L = − Σ_i  w_i · BCE(p̂_θ(x_t^i, t, G), x_0^i)
            w_i = softmax( F(S_i) / τ )   ← proper probability weights

        This minimises KL( p_F ‖ p_θ ) where p_F(S) ∝ exp(F(S)/τ)·q(S),
        the Boltzmann distribution peaked at high-F seed sets.

        Online augmentation (every `online_aug_freq` epochs):
            Sample `online_aug_size` candidates from the current model,
            evaluate F, add to training cache.  Closes the train/test
            distribution gap (DAgger-style self-improvement).

        Parameters
        ----------
        num_samples     : int   — initial dataset size (≥500 recommended)
        rwr_temperature : float — τ for softmax weighting; lower = sharper
        online_aug_freq : int   — add self-generated samples every N epochs
        online_aug_size : int   — number of self-generated samples per augment
        online_aug_mc   : int   — MC runs for evaluating augmented samples
        """
        if not self._train_cache:
            self._build_training_set(num_samples, mc_runs, verbose=verbose)

        opt = torch.optim.Adam(self.denoiser.parameters(), lr=lr)
        node_feats = self.graph.x.float()
        edge_index  = self.graph.edge_index

        for epoch in range(1, num_epochs + 1):
            # ── Online augmentation: fix distribution mismatch ────────
            if epoch > 1 and online_aug_freq > 0 and epoch % online_aug_freq == 0:
                if verbose:
                    print(f"[DIFUSCO] Ep {epoch}: online augmentation "
                          f"(+{online_aug_size} self-generated samples) …")
                self._online_augment(
                    online_aug_size, mc_runs=online_aug_mc,
                    seed_offset=epoch * 1000,
                )

            # ── RWR weights paired with data BEFORE shuffling ─────────────
            # BUG-FIX: computing weights from cache then shuffling cache
            # misaligns weights[i] with self._train_cache[i].  Zip first,
            # shuffle the pairs so each sample keeps its correct weight.
            weights = self._rwr_weights(rwr_temperature).tolist()
            paired = list(zip(self._train_cache, weights))
            random.shuffle(paired)
            epoch_loss = 0.0

            for (x0, _), w in paired:
                opt.zero_grad()

                t = torch.randint(0, self.T, (1,), device=self.device)
                x_t = self.schedule.q_sample(x0, t)
                comm_cov = self._community_coverage(x_t)

                p_hat = self.denoiser(
                    x_t, node_feats, edge_index,
                    t.squeeze(), self.comm_onehot, comm_cov,
                )

                # RWR loss: w_i · BCE — theoretically grounded (see class docstring)
                loss = w * F.binary_cross_entropy(p_hat, x0, reduction="mean")
                loss.backward()
                nn.utils.clip_grad_norm_(self.denoiser.parameters(), 1.0)
                opt.step()
                epoch_loss += loss.item()

            if verbose and epoch % 20 == 0:
                avg = epoch_loss / len(self._train_cache)
                n   = len(self._train_cache)
                print(f"[DIFUSCO] Epoch {epoch:4d}/{num_epochs}  "
                      f"loss={avg:.5f}  dataset_size={n}")

        if verbose:
            print("[DIFUSCO] Training complete.")

    # ─── 3b-bis.  REINFORCE fine-tuning (optional, stronger guarantee) ──

    def finetune_reinforce(
        self,
        num_steps: int = 100,
        inference_steps: int = 20,
        mc_runs: int = 200,
        lr: float = 1e-4,
        baseline_ema: float = 0.9,
        verbose: bool = True,
    ) -> None:
        """Policy-gradient fine-tuning for a direct F(S) maximisation guarantee.

        After RWR pre-training, run REINFORCE to directly maximise E[F(S)]:

            ∇_θ E[F(S)] ≈ (F(S') − b) · ∇_θ log p_θ(S')

        where S' ~ p_θ (sample from current denoiser) and b is an exponential
        moving average baseline that reduces variance.

        This is the "strong fix" for reviewer question (1): unlike RWR which
        minimises a KL surrogate, REINFORCE directly optimises the IM objective
        E_{S~p_θ}[F(S)].  Use AFTER train() to avoid cold-start instability.
        """
        if verbose:
            print(f"[DIFUSCO] REINFORCE fine-tuning ({num_steps} steps) …")

        opt = torch.optim.Adam(self.denoiser.parameters(), lr=lr)
        node_feats = self.graph.x.float()
        edge_index  = self.graph.edge_index
        baseline    = 0.0

        for step in range(1, num_steps + 1):
            self.denoiser.train()

            # ── Sample S' from current model (differentiable path) ──
            torch.manual_seed(step)
            x_t = torch.bernoulli(
                torch.full((self.num_nodes,), 0.5, device=self.device)
            )
            timesteps = torch.linspace(
                self.T - 1, 0, inference_steps, dtype=torch.long, device=self.device
            )
            log_probs = torch.zeros(1, device=self.device)

            for t_idx in timesteps:
                t = t_idx.unsqueeze(0)
                comm_cov = self._community_coverage(x_t.detach())
                p0_hat = self.denoiser(
                    x_t.detach(), node_feats, edge_index,
                    t.squeeze(), self.comm_onehot, comm_cov,
                )
                # Bernoulli posterior step (same as _ddpm_sample)
                ab_t   = self.schedule.alpha_bar(t).squeeze()
                t_prev = (t_idx - (self.T // inference_steps)).clamp(min=0).unsqueeze(0)
                ab_tm1 = self.schedule.alpha_bar(t_prev).squeeze()
                p_t1_given_1 = ab_tm1 * p0_hat + (1 - ab_tm1) * 0.5
                p_t1_given_0 = ab_tm1 * (1 - p0_hat) + (1 - ab_tm1) * 0.5
                p_x_t_eq1    = ab_t * p0_hat + (1 - ab_t) * 0.5
                numerator    = p_t1_given_1 * x_t.detach() + p_t1_given_0 * (1 - x_t.detach())
                denominator  = p_x_t_eq1 * x_t.detach() + (1 - p_x_t_eq1) * (1 - x_t.detach())
                posterior    = (numerator / (denominator + 1e-8)).clamp(0.0, 1.0)

                x_next = torch.bernoulli(posterior.detach())
                # log π(x_next | x_t) for REINFORCE
                log_probs = log_probs + (
                    x_next * torch.log(posterior + 1e-8)
                    + (1 - x_next) * torch.log(1 - posterior + 1e-8)
                ).sum()
                x_t = x_next

            # ── Top-k discrete seed set ──────────────────────────────
            comm_cov_f = self._community_coverage(x_t)
            p0_final   = self.denoiser(
                x_t, node_feats, edge_index,
                torch.zeros(1, dtype=torch.long, device=self.device).squeeze(),
                self.comm_onehot, comm_cov_f,
            )
            top_k = torch.topk(p0_final, self.k).indices.cpu().tolist()

            # ── MC reward ────────────────────────────────────────────
            with torch.no_grad():
                F_val, _ = run_mc(
                    self.graph_data, self.communities_list, top_k,
                    num_simulations=mc_runs, seed=step, device=self.device,
                )

            # ── EMA baseline (reduce variance) ───────────────────────
            baseline = baseline_ema * baseline + (1 - baseline_ema) * F_val
            advantage = F_val - baseline

            # ── REINFORCE gradient ───────────────────────────────────
            opt.zero_grad()
            pg_loss = -advantage * log_probs
            pg_loss.backward()
            nn.utils.clip_grad_norm_(self.denoiser.parameters(), 1.0)
            opt.step()

            if verbose and step % 20 == 0:
                print(f"  [REINFORCE] step {step:3d}/{num_steps}  "
                      f"F={F_val:.4f}  baseline={baseline:.4f}")

        if verbose:
            print("[DIFUSCO] REINFORCE fine-tuning complete.")

    # ─── 3c.  DDPM reverse sampling ───────────────────────────────────

    @torch.no_grad()
    def _ddpm_sample(
        self,
        inference_steps: int,
        seed: int = 0,
    ) -> Tensor:
        """Run reverse Bernoulli diffusion to generate one seed-set logit vector.

        Uses an evenly-spaced subset of timesteps (DDIM-style skipping) for
        faster inference while preserving solution quality.

        Returns
        -------
        p0 : (N,) float — denoised per-node probability of being a seed.
        """
        torch.manual_seed(seed)
        node_feats = self.graph.x.float()
        edge_index  = self.graph.edge_index

        # Start from uniform Bernoulli noise x_T ~ Bern(0.5)
        x_t = torch.bernoulli(torch.full((self.num_nodes,), 0.5,
                                         device=self.device))

        # Evenly-spaced timestep schedule (skip steps for speed)
        timesteps = torch.linspace(self.T - 1, 0, inference_steps,
                                   dtype=torch.long, device=self.device)

        for t_idx in timesteps:
            t = t_idx.unsqueeze(0)
            comm_cov = self._community_coverage(x_t)
            p0_hat = self.denoiser(
                x_t, node_feats, edge_index,
                t.squeeze(), self.comm_onehot, comm_cov,
            )

            # Compute posterior q(x_{t-1} | x_t, x_0=p0_hat) via Bernoulli
            # closed form (see DIFUSCO App. A):
            #   p(x_{t-1}=1 | x_t, x_0_hat) ∝ q(x_t | x_{t-1}) q(x_{t-1} | x_0_hat)
            # Approximation: use ᾱ_{t-1} / ᾱ_t to re-weight p0_hat toward x_t
            ab_t   = self.schedule.alpha_bar(t).squeeze()
            t_prev = (t_idx - (self.T // inference_steps)).clamp(min=0).unsqueeze(0)
            ab_tm1 = self.schedule.alpha_bar(t_prev).squeeze()

            # Posterior mean probability for x_{t-1}
            # When x_t=1: heavier weight on p0_hat
            # When x_t=0: heavier weight on (1-p0_hat)
            p_t1_given_1 = ab_tm1 * p0_hat + (1 - ab_tm1) * 0.5
            p_t1_given_0 = ab_tm1 * (1 - p0_hat) + (1 - ab_tm1) * 0.5
            p_x_t_eq1    = ab_t * p0_hat + (1 - ab_t) * 0.5
            p_x_t_eq0    = 1.0 - p_x_t_eq1

            # Posterior: p(x_{t-1}=1 | x_t, x_0_hat)
            numerator   = p_t1_given_1 * x_t + p_t1_given_0 * (1 - x_t)
            denominator = p_x_t_eq1    * x_t + p_x_t_eq0    * (1 - x_t)
            posterior   = numerator / (denominator + 1e-8)
            posterior   = posterior.clamp(0.0, 1.0)

            x_t = torch.bernoulli(posterior)

        # Final pass: get clean logits without stochastic rounding
        comm_cov = self._community_coverage(x_t)
        p0_final = self.denoiser(
            x_t, node_feats, edge_index,
            torch.zeros(1, dtype=torch.long, device=self.device).squeeze(),
            self.comm_onehot, comm_cov,
        )
        return p0_final  # (N,) probabilities

    # ─── 3d.  Inference ───────────────────────────────────────────────

    def infer(
        self,
        num_samples: int = 16,
        inference_steps: int = 50,
        mc_verify_runs: int = 1000,
        verbose: bool = True,
    ) -> List[int]:
        """Generate num_samples candidate seed sets via reverse diffusion.

        Each candidate: run DDPM reverse → top-k from logits → quick MC.
        Returns the seed set with highest F(S).
        """
        self.denoiser.eval()
        if verbose:
            print(f"[DIFUSCO] Sampling {num_samples} candidates "
                  f"({inference_steps} denoising steps each) …")

        best_F: float = -1.0
        best_seeds: List[int] = []

        for i in range(num_samples):
            # Reverse diffusion → per-node seed probabilities
            p0 = self._ddpm_sample(inference_steps, seed=i)

            # Post-hoc top-k to enforce budget constraint |S| = k
            top_k = torch.topk(p0, self.k).indices.cpu().tolist()

            # Quick MC verification
            F_val, _ = run_mc(
                self.graph_data, self.communities_list, top_k,
                num_simulations=mc_verify_runs, seed=i, device=self.device,
            )
            if F_val > best_F:
                best_F = F_val
                best_seeds = top_k

        if verbose:
            print(f"[DIFUSCO] Best candidate  F(S)={best_F:.4f}")
        return best_seeds

    # ─── 3e.  Evaluation ──────────────────────────────────────────────

    def evaluate(
        self,
        seeds: List[int],
        mc_runs: int = 10_000,
        alpha: float = 0.5,
    ) -> Dict[str, float]:
        """Official evaluation using G_IM full_evaluate (T=10 000 MC runs).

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

    # ─── 3f.  Convenience: end-to-end run ─────────────────────────────

    def run(
        self,
        train_epochs: int = 200,
        num_samples_train: int = 500,
        mc_runs_train: int = 300,
        finetune_steps: int = 0,
        num_samples_infer: int = 16,
        mc_runs_eval: int = 10_000,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """Train → (optional REINFORCE fine-tune) → infer → evaluate.

        Parameters
        ----------
        finetune_steps : int
            Number of REINFORCE steps after RWR training (0 = skip).
            Recommended for publication: 100–200 steps.
        """
        self.train(
            num_epochs=train_epochs,
            num_samples=num_samples_train,
            mc_runs=mc_runs_train,
            verbose=verbose,
        )
        if finetune_steps > 0:
            self.finetune_reinforce(num_steps=finetune_steps, verbose=verbose)
        seeds = self.infer(num_samples=num_samples_infer, verbose=verbose)
        return self.evaluate(seeds, mc_runs=mc_runs_eval)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  SCRIPT ENTRY POINT  (smoke test on synthetic graph)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    N = 50
    rows, cols = [], []
    for i in range(N):
        for j in range(i + 1, N):
            if random.random() < 0.12:
                rows += [i, j]; cols += [j, i]
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_prob  = torch.full((len(rows),), 0.15)
    x = torch.randn(N, 16)

    communities = {0: list(range(0, 25)), 1: list(range(25, 50))}
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_prob)

    model = DIFUSCO(
        graph=data, communities=communities, k=5,
        T=50, hidden_dim=64, time_dim=32, device="cpu",
    )
    results = model.run(
        train_epochs=10, num_samples_train=20,
        mc_runs_train=50, num_samples_infer=4,
        mc_runs_eval=200, verbose=True,
    )
    print("\n=== DIFUSCO (Multi-Community Adaptation) ===")
    print(f"  F(S)       = {results['F']:.4f}")
    print(f"  σ(S) total = {results['sigma_total']:.2f} nodes")
    for c, sc in sorted(results["sigma_per_community"].items()):
        print(f"  σ_c={c}(S)  = {sc:.2f}")
