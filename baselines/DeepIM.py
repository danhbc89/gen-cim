"""
DeepIM Baseline — Adapted for Multi-Community Influence Maximization
=====================================================================
Original paper:
    Ling et al., "Deep Graph Representation Learning and Optimization for
    Influence Maximization", ICML 2023, PMLR 202:21350-21361.
    https://proceedings.mlr.press/v202/ling23b.html
    Official code: https://github.com/triplej0079/DeepIM

Adaptation notes (original → this file):
    • Objective  : σ(S) = E[#activated nodes]  →  F(S) = Σ_c log(1 + σ_c(S))
    • Diffusion  : learnt GNN-based M(x,G;θ)    →  same architecture, but
                   separate readout per community c; final score = Σ log(1+y_c)
    • Inference  : gradient ascent on z to max M(x,G;θ)  →  same, but on F̂(z)
    • KD student : M_s(z;λ) predicts σ(S)       →  M_s_c(z;λ) predicts σ_c(S)
                   for each community c independently (shared backbone)
    • No other architectural changes so the comparison remains fair.

Usage example:
    from baselines.deepim import DeepIM
    model = DeepIM(graph, communities, k=10, diffusion='IC', device='cuda')
    model.train(num_epochs=200, mc_samples=500)
    seed_set = model.infer()          # returns list of node indices
    F_score  = model.evaluate(seed_set, mc_runs=10_000)
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

# ── G_IM shared layer (single source of truth for σ_c and F) ─────────────────
from baselines._shared import (
    evaluate_seed_set,
    run_mc,
    to_communities_list,
    to_graph_data,
)


# ──────────────────────────────────────────────────────────────────────────────
# 2.  MONOTONE GAT ENCODER  (Corollary 2 of Ling et al. 2023 – θ ≥ 0)
# ──────────────────────────────────────────────────────────────────────────────

class MonotoneLinear(nn.Linear):
    """
    Linear layer whose effective weight is always positive: W_eff = softplus(W_raw).
    Gradient flows correctly through softplus — no in-place mutation.
    Enforces θ ≥ 0 from Theorem 1 / Corollary 2 (Ling et al. 2023).
    """

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, F.softplus(self.weight), self.bias)


class MonotoneGATLayer(nn.Module):
    """
    GAT layer whose linear projections are replaced by MonotoneLinear,
    guaranteeing W > 0 at every forward pass without breaking autograd.
    """

    def __init__(self, in_channels: int, out_channels: int, heads: int = 4):
        super().__init__()
        self.gat = GATConv(in_channels, out_channels // heads,
                           heads=heads, concat=True, add_self_loops=False)
        # Swap every nn.Linear inside GATConv for MonotoneLinear
        for attr in ('lin_src', 'lin_dst', 'lin'):
            orig = getattr(self.gat, attr, None)
            if orig is None or not isinstance(orig, nn.Linear):
                continue
            mono = MonotoneLinear(orig.in_features, orig.out_features,
                                  bias=orig.bias is not None)
            with torch.no_grad():
                mono.weight.copy_(orig.weight)
                if orig.bias is not None:
                    mono.bias.copy_(orig.bias)
            setattr(self.gat, attr, mono)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        return F.relu(self.gat(x, edge_index))


class GNNDiffusionModel(nn.Module):
    """
    M(x, G; θ) — monotone GNN that maps seed vector x to per-node
    infection probabilities τ ∈ [0,1]^|V|.

    Adapted for multi-community: separate linear readout heads per
    community; shared backbone preserves parameter efficiency.

    Architecture (unchanged from DeepIM):
        2-layer GAT  →  per-node τ ∈ [0,1]
        community readout: y_c = l1_norm({τ_v : v ∈ c})   (non-decreasing)
    """

    def __init__(
        self,
        num_nodes: int,
        node_feat_dim: int,
        hidden_dim: int,
        communities: Dict[int, List[int]],
        num_gat_heads: int = 4,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.communities = communities
        self.num_communities = len(communities)

        self.gat1 = MonotoneGATLayer(node_feat_dim + 1, hidden_dim, heads=num_gat_heads)
        self.gat2 = MonotoneGATLayer(hidden_dim, hidden_dim, heads=num_gat_heads)
        self.node_out = nn.Linear(hidden_dim, 1)

        # Register community membership mask as buffer (non-learnable)
        # shape: (num_communities, num_nodes)
        mask = torch.zeros(len(communities), num_nodes)
        for idx, (c, members) in enumerate(communities.items()):
            for v in members:
                mask[idx, v] = 1.0
        self.register_buffer("community_mask", mask)

    def forward(
        self, x_seed: Tensor, node_feats: Tensor, edge_index: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        Parameters
        ----------
        x_seed   : (num_nodes,) binary seed indicator
        node_feats: (num_nodes, node_feat_dim)
        edge_index: (2, num_edges)

        Returns
        -------
        tau    : (num_nodes,) infection probability
        y_comm : (num_communities,) σ_c(S) estimates
        """
        # Concatenate seed indicator to node features (key: x drives infection)
        h = torch.cat([node_feats, x_seed.unsqueeze(-1)], dim=-1)
        h = self.gat1(h, edge_index)
        h = self.gat2(h, edge_index)
        tau = torch.sigmoid(self.node_out(h).squeeze(-1))  # (N,)

        # Community-level spread: expected activated count in each community.
        # y_c = Σ_{v ∈ c} τ_v  — matches σ_c = E[|activated ∩ C_c|] (raw count).
        y_comm = (self.community_mask * tau.unsqueeze(0)).sum(dim=1)  # (C,)
        return tau, y_comm


# ──────────────────────────────────────────────────────────────────────────────
# 3.  SEED-SET AUTOENCODER  (VAE over discrete seed sets)
# ──────────────────────────────────────────────────────────────────────────────

class SeedSetEncoder(nn.Module):
    """
    q_φ(z | x, G)  — encodes a seed-set indicator x into latent z.
    Uses graph readout of node embeddings weighted by x.
    """

    def __init__(self, node_feat_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(node_feat_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self, x_seed: Tensor, node_feats: Tensor
    ) -> Tuple[Tensor, Tensor]:
        h = torch.cat([node_feats, x_seed.unsqueeze(-1)], dim=-1)
        h = self.proj(h)
        # Seed-weighted mean pooling: attend more to seed nodes
        weights = x_seed.unsqueeze(-1) + 1e-6
        h_pool = (h * weights).sum(0) / weights.sum(0)
        mu = self.mu_head(h_pool)
        logvar = self.logvar_head(h_pool)
        return mu, logvar


class SeedSetDecoder(nn.Module):
    """
    p_ψ(x | z)  — decodes latent z to per-node selection probability.
    Returns soft probabilities; top-k gives the seed set.
    """

    def __init__(self, node_feat_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim + node_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: Tensor, node_feats: Tensor) -> Tensor:
        """
        Parameters
        ----------
        z          : (latent_dim,) latent vector
        node_feats : (num_nodes, node_feat_dim)

        Returns
        -------
        p_v : (num_nodes,) selection probability per node
        """
        z_expand = z.unsqueeze(0).expand(node_feats.size(0), -1)
        h = torch.cat([z_expand, node_feats], dim=-1)
        return torch.sigmoid(self.mlp(h).squeeze(-1))


# ──────────────────────────────────────────────────────────────────────────────
# 4.  KNOWLEDGE-DISTILLATION STUDENT  (lightweight z → F̂ predictor)
# ──────────────────────────────────────────────────────────────────────────────

class StudentDiffusionModel(nn.Module):
    """
    M_s(z; λ)  — lightweight MLP that predicts community spread vector
    directly from z (student trained on teacher GNN outputs).

    Adaptation from DeepIM: predicts (num_communities,) vector instead
    of a scalar; final F̂ = Σ_c log(1 + ŷ_c).
    """

    def __init__(self, latent_dim: int, hidden_dim: int, num_communities: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_communities),
            nn.Softplus(),  # ensures non-negative spread predictions
        )
        self.num_communities = num_communities

    def forward(self, z: Tensor) -> Tensor:
        """Returns predicted per-community spread: (num_communities,)."""
        return self.mlp(z)

    def predict_F(self, z: Tensor) -> Tensor:
        """Differentiable F̂(z) = Σ_c log(1 + ŷ_c)."""
        y_comm = self.forward(z)
        return torch.log1p(y_comm).sum()


# ──────────────────────────────────────────────────────────────────────────────
# 5.  MAIN DeepIM CLASS  (training + inference + evaluation)
# ──────────────────────────────────────────────────────────────────────────────

class DeepIM:
    """
    DeepIM baseline adapted for multi-community IM.

    Parameters
    ----------
    graph        : torch_geometric.data.Data
        Must have .edge_index, .x (node features), .edge_attr (edge probs).
    communities  : dict[int, list[int]]
        {community_id: [node_idx, ...]}
    k            : int
        Seed budget.
    diffusion    : str
        'IC' (Independent Cascade) or 'LT' (Linear Threshold). Only IC
        is implemented in the MC oracle; LT can be swapped in.
    latent_dim   : int
    hidden_dim   : int
    device       : str
    """

    def __init__(
        self,
        graph: Data,
        communities: Dict[int, List[int]],
        k: int = 10,
        diffusion: str = "IC",
        latent_dim: int = 128,
        hidden_dim: int = 256,
        num_gat_heads: int = 4,
        device: str = "cpu",
    ):
        self.graph = graph.to(device)
        self.communities = communities
        self.k = k
        self.diffusion = diffusion
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.device = device
        self.num_nodes = graph.num_nodes
        self.num_communities = len(communities)

        node_feat_dim = graph.x.size(1)

        # ── Instantiate sub-networks ──────────────────────────────────────
        self.encoder = SeedSetEncoder(node_feat_dim, hidden_dim, latent_dim).to(device)
        self.decoder = SeedSetDecoder(node_feat_dim, hidden_dim, latent_dim).to(device)
        self.teacher = GNNDiffusionModel(
            self.num_nodes, node_feat_dim, hidden_dim,
            communities, num_gat_heads,
        ).to(device)
        self.student = StudentDiffusionModel(
            latent_dim, hidden_dim, self.num_communities,
        ).to(device)

        # ── G_IM shared types (σ_c / F single source of truth) ──────────
        self.graph_data = to_graph_data(graph)          # for run_mc / evaluate_seed_set
        self.communities_list = to_communities_list(communities)  # sorted list of lists

        # ── Cached training data ──────────────────────────────────────────
        self._train_cache: List[Tuple[Tensor, Tensor, Tensor]] = []
        # Each entry: (x_seed_binary, y_comm_teacher, F_true)

    # ─── 5a.  Dataset construction (MC oracle) ────────────────────────────

    @torch.no_grad()
    def _build_training_set(
        self,
        num_samples: int = 100,
        mc_runs: int = 500,
        seed: Optional[int] = 42,
    ) -> None:
        """
        Generate training triples (x_seed, y_comm_teacher, F_true) via
        Monte Carlo simulation.  Uses random + degree-biased seed sets.
        """
        rng = random.Random(seed)
        node_list = list(range(self.num_nodes))
        # Degree-biased sampling weights
        deg = torch.zeros(self.num_nodes)
        src = self.graph.edge_index[0]
        for v in src:
            deg[v] += 1
        deg_np = (deg + 1).cpu().numpy()
        deg_np = deg_np / deg_np.sum()

        self._train_cache = []
        for i in range(num_samples):
            if i < num_samples // 2:
                seeds = rng.sample(node_list, self.k)
            else:
                seeds = list(np.random.choice(
                    node_list, size=self.k, replace=False, p=deg_np
                ))
            x_seed = torch.zeros(self.num_nodes, device=self.device)
            x_seed[seeds] = 1.0

            # Oracle F(S) and σ_c via G_IM's shared MC engine
            F_true, sigma_per_c = run_mc(
                self.graph_data, self.communities_list, seeds,
                num_simulations=mc_runs, seed=(seed or 0) + i,
                device=self.device,
            )
            y_comm = torch.tensor(sigma_per_c, dtype=torch.float32, device=self.device)
            self._train_cache.append((x_seed, y_comm, torch.tensor(F_true, device=self.device)))

    # ─── 5b.  Training ────────────────────────────────────────────────────

    def train(
        self,
        num_epochs: int = 200,
        mc_samples: int = 100,
        mc_runs: int = 500,
        lr_enc_dec: float = 8e-4,
        lr_teacher: float = 8e-4,
        lr_student: float = 8e-4,
        beta_kl: float = 0.1,
        kd_weight: float = 1.0,
        budget_weight: float = 0.1,
        verbose: bool = True,
    ) -> None:
        """
        Three-objective joint training (Eq. 6 in Ling et al.):
            L = L_reconstruct + β·L_KL + L_teacher + λ_kd·L_student
                + λ_budget·L_budget

        Adaptation: L_teacher now regresses per-community σ_c (vector
        regression with MSE loss), not a scalar σ.

        Three additional fixes vs. the naive port:
          (A) Student KD target uses soft seed x_soft=decoder(z) fed through
              teacher, matching the actual inference pipeline z→decode→teacher.
          (B) Teacher is also trained on soft seeds p_v so it is robust to
              the continuous inputs it sees at inference time.
          (C) L_budget = (Σ p_v − k)² penalises the decoder when its output
              probability mass deviates from k, enforcing the budget constraint.
        """
        if not self._train_cache:
            if verbose:
                print("[DeepIM] Building MC training set …")
            self._build_training_set(mc_samples, mc_runs)

        params = (
            list(self.encoder.parameters())
            + list(self.decoder.parameters())
            + list(self.teacher.parameters())
            + list(self.student.parameters())
        )
        opt = torch.optim.Adam(params, lr=lr_enc_dec)

        node_feats = self.graph.x.float()
        edge_index = self.graph.edge_index

        for epoch in range(1, num_epochs + 1):
            # Anneal β_KL (prevent posterior collapse)
            beta = min(1.0, beta_kl * epoch / (num_epochs * 0.3))
            epoch_loss = 0.0

            for x_seed, y_comm_true, _ in self._train_cache:
                opt.zero_grad()

                # ── Encoder: q_φ(z|x,G) ──
                mu, logvar = self.encoder(x_seed, node_feats)
                std = torch.exp(0.5 * logvar)
                eps = torch.randn_like(std)
                z = mu + eps * std

                # ── Decoder: p_ψ(x|z) ──
                p_v = self.decoder(z, node_feats)
                L_recon = F.binary_cross_entropy(p_v, x_seed, reduction="mean")

                # ── KL divergence ──
                L_kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()

                # ── Teacher GNN on hard seed: M(x_seed, G; θ) ──
                # Labels come from x_seed (binary), so teacher must see the same
                # distribution for the supervised regression to be consistent.
                _, y_comm_pred = self.teacher(x_seed, node_feats, edge_index)
                L_teacher = F.mse_loss(y_comm_pred, y_comm_true)

                # ── FIX (B): Teacher robustness on soft seed ──────────────────
                # At inference, decoder produces p_v ∈ (0,1), NOT binary vectors.
                # Training teacher only on binary seeds leaves a distribution gap.
                # Add a soft-seed pass so M(p_v, G; θ) ≈ M(x_seed, G; θ).
                _, y_comm_soft = self.teacher(p_v.detach(), node_feats, edge_index)
                L_teacher = L_teacher + F.mse_loss(y_comm_soft, y_comm_true)

                # ── FIX (A): Student KD via inference pipeline z→decode→teacher ─
                # Inference: z* → decoder → top-k → σ_c.
                # Student must approximate this pipeline, not z→x_binary→teacher.
                # So teacher target for student uses x_soft = decoder(z), matching
                # what happens at test time.
                with torch.no_grad():
                    x_soft = self.decoder(z, node_feats)          # soft seed from z
                    _, y_teacher_soft = self.teacher(x_soft, node_feats, edge_index)
                y_comm_student = self.student(z)   # z carries grad for encoder update
                L_student = F.mse_loss(y_comm_student, y_teacher_soft)

                # ── FIX (C): Budget constraint on decoder ─────────────────────
                # BCE alone does not enforce Σ p_v ≈ k; the decoder can spread
                # probability mass arbitrarily.  This penalty keeps the expected
                # number of selected nodes near k so top-k decoding is calibrated.
                L_budget = (p_v.sum() - self.k) ** 2

                # Monotonicity is enforced structurally via MonotoneLinear.
                loss = (L_recon + beta * L_kl + L_teacher
                        + kd_weight * L_student + budget_weight * L_budget)
                loss.backward()
                opt.step()
                epoch_loss += loss.item()

            if verbose and epoch % 20 == 0:
                avg = epoch_loss / len(self._train_cache)
                print(f"[DeepIM] Epoch {epoch:4d}/{num_epochs}  loss={avg:.4f}  β={beta:.3f}")

        if verbose:
            print("[DeepIM] Training complete.")

    # ─── 5c.  Inference (gradient ascent in latent space) ─────────────────

    @torch.no_grad()
    def _sample_z_init(self, num_samples: int = 32) -> Tensor:
        """
        Sample initial z values from the learnt posterior by encoding
        random / degree-biased seed sets.
        """
        node_list = list(range(self.num_nodes))
        z_list = []
        node_feats = self.graph.x.float()
        for _ in range(num_samples):
            seeds = random.sample(node_list, self.k)
            x_seed = torch.zeros(self.num_nodes, device=self.device)
            x_seed[seeds] = 1.0
            mu, logvar = self.encoder(x_seed, node_feats)
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std
            z_list.append(z)
        return torch.stack(z_list)  # (num_samples, latent_dim)

    def infer(
        self,
        num_z_samples: int = 32,
        grad_steps: int = 50,
        grad_lr: float = 0.05,
        mc_verify_runs: int = 1000,
        verbose: bool = True,
    ) -> List[int]:
        """
        Seed-set inference via gradient ascent in latent space (Sec. 4.2
        of DeepIM), adapted to maximise F̂(z) = Σ_c log(1 + ŷ_c(z)).

        Steps:
        1. Sample z_0 ~ p(z) (from encoder posterior).
        2. Gradient ascent: z ← z + lr · ∇_z F̂(z)  for `grad_steps` steps.
        3. Decode z* → top-k nodes.
        4. Verify with MC and return best seed set.
        """
        node_feats = self.graph.x.float()

        z_batch = self._sample_z_init(num_z_samples)  # (B, d_z)
        z_batch = z_batch.detach().requires_grad_(True)
        opt_z = torch.optim.Adam([z_batch], lr=grad_lr)

        if verbose:
            print(f"[DeepIM] Inference: gradient ascent on {num_z_samples} z-samples …")

        for step in range(grad_steps):
            opt_z.zero_grad()
            # Aggregate F̂ over the batch; maximise → minimise negative
            F_hat = torch.stack([self.student.predict_F(z_batch[i])
                                  for i in range(num_z_samples)])
            loss = -F_hat.mean()
            loss.backward()
            opt_z.step()

        # Decode each z* → seed set candidate
        best_seeds: List[int] = []
        best_F: float = -1.0

        self.encoder.eval(); self.decoder.eval(); self.student.eval()
        with torch.no_grad():
            for i in range(num_z_samples):
                z_star = z_batch[i].detach()
                p_v = self.decoder(z_star, node_feats)
                top_k = torch.topk(p_v, self.k).indices.cpu().tolist()

                # Quick MC verification via G_IM's shared engine
                F_val, _ = run_mc(
                    self.graph_data, self.communities_list, top_k,
                    num_simulations=mc_verify_runs, device=self.device,
                )
                if F_val > best_F:
                    best_F = F_val
                    best_seeds = top_k

        if verbose:
            print(f"[DeepIM] Inferred seed set  F(S)={best_F:.4f}")
        return best_seeds

    # ─── 5d.  Evaluation ──────────────────────────────────────────────────

    def evaluate(
        self,
        seeds: List[int],
        mc_runs: int = 10_000,
        alpha: float = 0.5,
    ) -> Dict[str, float]:
        """Official evaluation using G_IM's full_evaluate (T=10 000 MC runs).

        Returns dict with keys: 'F', 'sigma_total', 'sigma_per_community'.
        Uses the same engine as G_IM so results are directly comparable.

        alpha : community activation threshold; default 0.5 = paper's F(S).
        """
        result = evaluate_seed_set(
            self.graph_data, self.communities, seeds,
            num_simulations=mc_runs, device=self.device, alpha=alpha,
        )
        return {
            "F":            result.F_score,          # PRIMARY: E[# communities ≥50% activated]
            "F_log":        result.F_log,             # auxiliary: Σ_c ln(1+σ_c)
            "coverage_pct": result.coverage_pct,      # F / |C| × 100
            "sigma_total":  result.sigma_total,
            "seeds":        list(seeds),
            "sigma_per_community": {
                c: result.sigma_per_community[i]
                for i, c in enumerate(sorted(self.communities.keys()))
            },
        }

    # ─── 5e.  Convenience: end-to-end run ─────────────────────────────────

    def run(
        self,
        train_epochs: int = 200,
        mc_samples: int = 100,
        mc_runs_train: int = 500,
        mc_runs_eval: int = 10_000,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """Train then infer then evaluate. Returns evaluation metrics dict."""
        self.train(
            num_epochs=train_epochs,
            mc_samples=mc_samples,
            mc_runs=mc_runs_train,
            verbose=verbose,
        )
        seeds = self.infer(verbose=verbose)
        return self.evaluate(seeds, mc_runs=mc_runs_eval)


# ──────────────────────────────────────────────────────────────────────────────
# 6.  DeepIM VOTING  (per-community ensemble → vote aggregation)
# ──────────────────────────────────────────────────────────────────────────────

class DeepIMVoting:
    """
    Per-community DeepIM ensemble with vote aggregation.

    Strategy
    --------
    For each community c:
        1. Train a dedicated DeepIM instance with communities = {0: members(c)}
           so the model focuses entirely on maximising spread inside c.
        2. Infer k seed nodes S_c that best activate community c.

    Aggregation:
        • Each node v receives +1 vote per community S_c that contains v.
        • Final seed set = top-k nodes by vote count.
        • Ties broken by degree (higher degree preferred).

    Rationale:
        Nodes voted by many per-community runs are structurally central and
        can cascade across multiple communities — exactly what F(S) rewards.

    Parameters
    ----------
    graph         : torch_geometric.data.Data  (with .x, .edge_index, .edge_attr)
    communities   : Dict[int, List[int]]
    k             : int  seed budget
    latent_dim    : int  (default 64  — smaller than global since each run is simpler)
    hidden_dim    : int  (default 128)
    per_comm_epochs   : int  training epochs per community (default 40)
    per_comm_samples  : int  MC training samples per community (default 20)
    per_comm_mc_runs  : int  MC runs per training sample (default 200)
    device        : str
    """

    def __init__(
        self,
        graph: Data,
        communities: Dict[int, List[int]],
        k: int = 10,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        per_comm_epochs: int = 40,
        per_comm_samples: int = 20,
        per_comm_mc_runs: int = 200,
        device: str = "cpu",
    ):
        self.graph = graph
        self.communities = communities
        self.k = k
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.per_comm_epochs = per_comm_epochs
        self.per_comm_samples = per_comm_samples
        self.per_comm_mc_runs = per_comm_mc_runs
        self.device = device
        self.num_nodes = int(graph.num_nodes)

        # Degree vector for tie-breaking
        _deg = torch.zeros(self.num_nodes)
        _deg.scatter_add_(0, graph.edge_index[0],
                          torch.ones(graph.edge_index.size(1)))
        self._degree = _deg.cpu()

        # G_IM shared types for final evaluation
        self.graph_data = to_graph_data(graph)
        self.communities_list = to_communities_list(communities)

        # Per-community seed sets filled by run_all()
        self._per_comm_seeds: Dict[int, List[int]] = {}

    # ─────────────────────────────────────────────────────────────────────────
    def _make_comm_model(self, members: List[int], seed: int) -> "DeepIM":
        """Instantiate a fresh DeepIM model targeting a single community."""
        torch.manual_seed(seed)
        random.seed(seed)
        return DeepIM(
            graph=self.graph,
            communities={0: members},
            k=self.k,
            latent_dim=self.latent_dim,
            hidden_dim=self.hidden_dim,
            device=self.device,
        )

    def train_all(self, base_seed: int = 42, verbose: bool = True) -> None:
        """
        Phase A — Train one DeepIM per community.
        Stores trained models in self._comm_models (Dict[comm_id → DeepIM]).
        Records total training time in self.train_time_s.
        """
        import time as _time
        C = len(self.communities)
        if verbose:
            print(f"[DeepIMVoting] Training DeepIM for each of {C} communities "
                  f"(epochs={self.per_comm_epochs}, samples={self.per_comm_samples}, "
                  f"mc_runs={self.per_comm_mc_runs}) …")
        self._comm_models: Dict[int, "DeepIM"] = {}
        t0 = _time.perf_counter()
        for ci, (comm_id, members) in enumerate(sorted(self.communities.items())):
            if verbose:
                print(f"  [train {ci+1}/{C}] Community {comm_id}  "
                      f"({len(members)} nodes) …", flush=True)
            m = self._make_comm_model(members, seed=base_seed + comm_id)
            m.train(
                num_epochs=self.per_comm_epochs,
                mc_samples=self.per_comm_samples,
                mc_runs=self.per_comm_mc_runs,
                verbose=False,
            )
            self._comm_models[comm_id] = m
        self.train_time_s: float = _time.perf_counter() - t0
        if verbose:
            print(f"[DeepIMVoting] Training done  ({self.train_time_s:.1f}s)")

    def infer_all(self, verbose: bool = True) -> List[int]:
        """
        Phase B — Infer per-community seeds → vote → return top-k.
        Requires train_all() to have been called first.
        Records inference time in self.infer_time_s.
        """
        import time as _time
        if not hasattr(self, "_comm_models"):
            raise RuntimeError("Call train_all() before infer_all().")
        C = len(self._comm_models)
        if verbose:
            print(f"[DeepIMVoting] Inference: per-community gradient ascent "
                  f"→ vote aggregation …")
        t0 = _time.perf_counter()
        votes = torch.zeros(self.num_nodes, dtype=torch.float32)
        for ci, (comm_id, m) in enumerate(sorted(self._comm_models.items())):
            seeds_c = m.infer(verbose=False)
            self._per_comm_seeds[comm_id] = seeds_c
            for v in seeds_c:
                votes[v] += 1.0
            if verbose:
                print(f"  [infer {ci+1}/{C}] Community {comm_id}  "
                      f"→ seeds: {seeds_c[:5]}{'…' if self.k > 5 else ''}")

        # Tie-break by normalised degree
        deg_norm = self._degree / (self._degree.max() + 1e-8)
        score = votes + 1e-4 * deg_norm
        top_k_idx = torch.topk(score, self.k).indices.cpu().tolist()
        self.infer_time_s: float = _time.perf_counter() - t0

        if verbose:
            vote_counts = sorted(votes[top_k_idx].tolist(), reverse=True)
            print(f"[DeepIMVoting] Voted seed set  "
                  f"top-k votes: {vote_counts}  ({self.infer_time_s:.1f}s)")
        self.voted_seeds = top_k_idx
        return top_k_idx

    def run_all(self, base_seed: int = 42, verbose: bool = True) -> List[int]:
        """Convenience: train_all() → infer_all(). Returns voted seed set."""
        self.train_all(base_seed=base_seed, verbose=verbose)
        return self.infer_all(verbose=verbose)

    # ─────────────────────────────────────────────────────────────────────────
    def evaluate(
        self,
        seeds: List[int],
        mc_runs: int = 10_000,
        alpha: float = 0.5,
    ) -> Dict[str, float]:
        """Official F(S) evaluation — same engine as DeepIM and all other baselines.

        alpha : community activation threshold; default 0.5 = paper's F(S).
        """
        result = evaluate_seed_set(
            self.graph_data, self.communities, seeds,
            num_simulations=mc_runs, device=self.device, alpha=alpha,
        )
        return {
            "F":            result.F_score,
            "F_log":        result.F_log,
            "coverage_pct": result.coverage_pct,
            "sigma_total":  result.sigma_total,
            "seeds":        list(seeds),
            "per_comm_seeds": {
                c: s for c, s in self._per_comm_seeds.items()
            },
            "sigma_per_community": {
                c: result.sigma_per_community[i]
                for i, c in enumerate(sorted(self.communities.keys()))
            },
        }

    # ─────────────────────────────────────────────────────────────────────────
    def run(
        self,
        mc_runs_eval: int = 10_000,
        base_seed: int = 42,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """Convenience: run_all() then evaluate(). Returns metrics dict."""
        seeds = self.run_all(base_seed=base_seed, verbose=verbose)
        return self.evaluate(seeds, mc_runs=mc_runs_eval)


# ──────────────────────────────────────────────────────────────────────────────
# 7.  SCRIPT ENTRY POINT  (smoke test on synthetic graph)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import torch

    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    # ── Tiny synthetic graph: 50 nodes, 2 communities ──
    N = 50
    # Random Erdős–Rényi edges
    rows, cols = [], []
    for i in range(N):
        for j in range(i + 1, N):
            if random.random() < 0.12:
                rows += [i, j]
                cols += [j, i]
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_prob = torch.full((len(rows),), 0.15)
    x = torch.randn(N, 16)

    communities = {
        0: list(range(0, 25)),
        1: list(range(25, 50)),
    }

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_prob)

    model = DeepIM(
        graph=data,
        communities=communities,
        k=5,
        diffusion="IC",
        latent_dim=32,
        hidden_dim=64,
        device="cpu",
    )
    results = model.run(
        train_epochs=30,
        mc_samples=20,
        mc_runs_train=100,
        mc_runs_eval=1_000,
        verbose=True,
    )
    print("\n=== DeepIM (Multi-Community Adaptation) ===")
    print(f"  F(S)          = {results['F']:.4f}")
    print(f"  σ(S) total    = {results['sigma_total']:.2f} nodes")
    for c, sc in sorted(results["sigma_per_community"].items()):
        print(f"  σ_c={c}(S)     = {sc:.2f}")
