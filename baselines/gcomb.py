"""
GCOMB Baseline — Adapted for Multi-Community Influence Maximization
====================================================================
Original paper:
    Manchanda, Mittal, Dhawan, Medya, Ranu & Bhatt,
    "GCOMB: Learning Budget-constrained Combinatorial Algorithms over
    Billion-sized Graphs", NeurIPS 2020.
    https://proceedings.neurips.cc/paper/2020/hash/1afe0384df53936b...

Adaptation notes (original → this file):
    • Objective  : σ(S) = E[#activated]            →  F(S) = Σ_c log(1+σ_c(S))
    • Q-value    : Q(v, S) ≈ ΔF(v|S)              →  same, marginal gain for F
    • Node feats : degree / local features only     →  + community membership
                   one-hot vector ∈ R^|C|
    • GNN        : GraphSAGE encoder                →  GraphSAGE + community-aware
                   node embeddings
    • Reward     : Δσ(S) (raw count increment)      →  ΔF(v|S) via MC (run_mc)
    • Training   : supervised on σ-labels           →  supervised on F-marginals
    • Probability: p(v|S) ∝ Q(v,S)^{1/τ}           →  same (Boltzmann policy)
    • σ_c / F    : (not in original)               →  imported from baselines._shared

Architecture (adapted):
    GCOMBEncoder  — 2-layer GraphSAGE producing h_v ∈ R^d
    QNetwork      — MLP: [h_v ‖ h_S ‖ comm_cov ‖ comm_onehot_v] → Q(v,S)
                    where h_S = mean(h_u for u ∈ S) (set embedding)
                          comm_cov ∈ R^|C| = σ̂_c(S)/|C_c| (coverage fraction)
                          comm_onehot_v ∈ R^|C| = community membership of v

    The pair (h_v, h_S, comm_cov, comm_onehot_v) captures:
      - v's structural role
      - current seed set context
      - per-community coverage (how much diversity remains)
      - v's community identity

Training:
    Supervised: generate S_0,…,S_{k-1} greedily (or randomly), compute true
    marginal ΔF(v|S) via MC, train QNet to predict it.
    Boltzmann exploration during training (temperature annealing).

Inference:
    Greedy selection: v* = argmax_v Q(v, S_t) for t = 0,…,k-1.

Usage example:
    from baselines.gcomb import GCOMB
    model = GCOMB(graph, communities, k=10, mc_runs=500, seed=42)
    model.train(epochs=50)
    seed_set = model.infer()
    result   = model.evaluate(seed_set, mc_runs=10_000)
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

# ── G_IM shared layer ─────────────────────────────────────────────────────────
from baselines._shared import (
    evaluate_seed_set,
    run_mc,
    to_communities_list,
    to_graph_data,
)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  GNN ENCODER  (GraphSAGE)
# ══════════════════════════════════════════════════════════════════════════════

class GCOMBEncoder(nn.Module):
    """2-layer GraphSAGE producing node embeddings h_v ∈ R^hidden_dim.

    Input node features:
        [x_node ‖ degree_norm ‖ comm_onehot]
    where x_node are original features (or ones if absent), degree_norm is
    the log-normalised degree, and comm_onehot indicates community membership.
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_communities: int):
        super().__init__()
        self.sage1 = SAGEConv(in_dim, hidden_dim)
        self.sage2 = SAGEConv(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = F.elu(self.norm1(self.sage1(x, edge_index)))
        h = self.norm2(self.sage2(h, edge_index))
        return h                      # [N, hidden_dim]


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Q-NETWORK
# ══════════════════════════════════════════════════════════════════════════════

class QNetwork(nn.Module):
    """MLP mapping (h_v, h_S, comm_cov, comm_onehot_v) → Q(v, S).

    Input dimension:
        hidden_dim (h_v) + hidden_dim (h_S) + num_communities (cov) + num_communities (onehot)

    Q(v, S) approximates ΔF(v|S) = F(S∪{v}) − F(S).
    """

    def __init__(self, hidden_dim: int, num_communities: int):
        super().__init__()
        in_dim = 2 * hidden_dim + 2 * num_communities
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        h_v: Tensor,           # [B, hidden_dim]
        h_S: Tensor,           # [B, hidden_dim]  (broadcast if needed)
        comm_cov: Tensor,      # [B, C]  coverage fractions
        comm_onehot: Tensor,   # [B, C]  node community membership
    ) -> Tensor:               # [B]  Q-values
        x = torch.cat([h_v, h_S, comm_cov, comm_onehot], dim=-1)
        return self.mlp(x).squeeze(-1)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  EXPERIENCE REPLAY
# ══════════════════════════════════════════════════════════════════════════════

class ReplayBuffer:
    """Simple ring buffer storing (h_v, h_S, comm_cov, comm_onehot, target_Q)."""

    def __init__(self, maxlen: int = 20_000):
        self.buf: deque = deque(maxlen=maxlen)

    def push(
        self,
        h_v: Tensor,
        h_S: Tensor,
        comm_cov: Tensor,
        comm_onehot: Tensor,
        target_Q: float,
    ) -> None:
        self.buf.append((
            h_v.detach().cpu(),
            h_S.detach().cpu(),
            comm_cov.detach().cpu(),
            comm_onehot.detach().cpu(),
            torch.tensor([target_Q], dtype=torch.float32),
        ))

    def sample(self, batch_size: int) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        idxs = random.sample(range(len(self.buf)), min(batch_size, len(self.buf)))
        batch = [self.buf[i] for i in idxs]
        h_v, h_S, cov, oh, tgt = zip(*batch)
        return (
            torch.stack(h_v),
            torch.stack(h_S),
            torch.stack(cov),
            torch.stack(oh),
            torch.cat(tgt),
        )

    def __len__(self) -> int:
        return len(self.buf)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  GCOMB  (main class)
# ══════════════════════════════════════════════════════════════════════════════

class GCOMB:
    """GCOMB adapted for multi-community F(S) = Σ_c log(1+σ_c(S)).

    Parameters
    ----------
    graph           : torch_geometric.data.Data
    communities     : dict[int, list[int]]
    k               : int   — seed budget
    hidden_dim      : int   — GNN/Q-network hidden dimension
    mc_runs         : int   — MC simulations for label generation
    mc_runs_init    : int   — MC simulations for initial labels (cheaper)
    lr              : float — learning rate
    buffer_size     : int   — replay buffer capacity
    batch_size      : int   — training batch size
    num_train_eps   : int   — number of training episodes per epoch
    temperature     : float — initial Boltzmann temperature for exploration
    temp_decay      : float — temperature decay multiplier per epoch
    seed            : int
    device          : str
    """

    def __init__(
        self,
        graph: Data,
        communities: Dict[int, List[int]],
        k: int = 10,
        hidden_dim: int = 64,
        mc_runs: int = 500,
        mc_runs_init: int = 200,
        lr: float = 1e-3,
        buffer_size: int = 20_000,
        batch_size: int = 256,
        num_train_eps: int = 10,
        temperature: float = 1.0,
        temp_decay: float = 0.98,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.graph = graph
        self.communities = communities
        self.k = k
        self.hidden_dim = hidden_dim
        self.mc_runs = mc_runs
        self.mc_runs_init = mc_runs_init
        self.lr = lr
        self.batch_size = batch_size
        self.num_train_eps = num_train_eps
        self.temperature = temperature
        self.temp_decay = temp_decay
        self.seed = seed
        self.device = torch.device(device)

        self.graph_data = to_graph_data(graph)
        self.communities_list = to_communities_list(communities)
        self.num_communities = len(self.communities_list)

        torch.manual_seed(seed)
        random.seed(seed)

        # ── Community membership matrix [N, C] ────────────────────────────────
        N = graph.num_nodes
        self.comm_membership = torch.zeros(N, self.num_communities, dtype=torch.float32)
        for c_idx, comm in enumerate(self.communities_list):
            for v in comm:
                self.comm_membership[v, c_idx] = 1.0

        # ── Community sizes [C] ───────────────────────────────────────────────
        self.comm_sizes = torch.tensor(
            [len(c) for c in self.communities_list], dtype=torch.float32
        )

        # ── Prepare node features for GNN ─────────────────────────────────────
        self.node_feats = self._build_node_feats()      # [N, in_dim]
        in_dim = self.node_feats.shape[1]

        self.edge_index = graph.edge_index.to(self.device)

        # ── Networks ──────────────────────────────────────────────────────────
        self.encoder = GCOMBEncoder(in_dim, hidden_dim, self.num_communities).to(self.device)
        self.qnet    = QNetwork(hidden_dim, self.num_communities).to(self.device)

        self.lr = lr
        # BUG-FIX: replay buffer stores detached embeddings → encoder never
        # receives gradients if encoder is in self.opt.  Separate the
        # optimizers: self.opt trains Q-net from buffer (no encoder grad
        # needed); encoder is trained via pretrain_encoder() with fresh
        # forward passes on MC-labelled seed sets (GCOMB paper §4.1).
        self.opt     = torch.optim.Adam(self.qnet.parameters(), lr=lr)
        self.opt_enc = torch.optim.Adam(self.encoder.parameters(), lr=lr)

        self.buffer = ReplayBuffer(maxlen=buffer_size)
        self._h_cache: Optional[Tensor] = None   # cached node embeddings

    # ── Feature construction ─────────────────────────────────────────────────

    def _build_node_feats(self) -> Tensor:
        """[original_x ‖ log1p_degree ‖ comm_onehot]  →  [N, in_dim]."""
        N = self.graph.num_nodes
        x = self.graph.x if self.graph.x is not None else torch.ones(N, 1)

        # Degree
        deg = torch.zeros(N)
        for src in self.graph.edge_index[0]:
            deg[int(src)] += 1
        deg_feat = torch.log1p(deg).unsqueeze(1)   # [N, 1]

        feats = torch.cat([x, deg_feat, self.comm_membership], dim=1)  # [N, d]
        return feats.to(self.device)

    # ── Encoder (with optional caching) ─────────────────────────────────────

    def _encode(self, use_cache: bool = True) -> Tensor:
        """Return node embeddings [N, hidden_dim]. Caches if use_cache=True."""
        if use_cache and self._h_cache is not None:
            return self._h_cache
        h = self.encoder(self.node_feats, self.edge_index)
        if use_cache:
            self._h_cache = h.detach()
        return h

    def _invalidate_cache(self) -> None:
        self._h_cache = None

    # ── Community coverage vector ─────────────────────────────────────────────

    def _comm_cov(self, S: List[int]) -> Tensor:
        """σ̂_c(S) / |C_c| — fraction of community c covered by seed set S.

        Uses community membership matrix for an exact (deterministic) fraction.
        (For training labels we use MC; this is just a fast state descriptor.)

        Returns [C] float tensor in [0, 1].
        """
        if not S:
            return torch.zeros(self.num_communities, device=self.device)
        S_mask = torch.zeros(self.graph.num_nodes, device=self.device)
        S_mask[S] = 1.0
        # For each community: fraction of community nodes in S (deterministic proxy)
        cov = (self.comm_membership.to(self.device) * S_mask.unsqueeze(1)).sum(0)
        return cov / self.comm_sizes.to(self.device).clamp(min=1.0)

    # ── Q-value computation ──────────────────────────────────────────────────

    def _q_values(
        self,
        h: Tensor,          # [N, hidden_dim]
        S: List[int],
        comm_cov: Tensor,   # [C]
        mask: Optional[Tensor] = None,  # [N] bool, True = already selected
    ) -> Tensor:
        """Compute Q(v, S) for all v in one forward pass.

        Returns [N] tensor.  Selected nodes get -inf if mask is provided.
        """
        N = h.shape[0]

        # h_S = mean of seed embeddings (zeros if S empty)
        if S:
            h_S = h[S].mean(dim=0, keepdim=True).expand(N, -1)  # [N, hidden]
        else:
            h_S = torch.zeros(N, self.hidden_dim, device=self.device)

        comm_cov_exp = comm_cov.unsqueeze(0).expand(N, -1)   # [N, C]
        comm_oh      = self.comm_membership.to(self.device)   # [N, C]

        q = self.qnet(h, h_S, comm_cov_exp, comm_oh)          # [N]

        if mask is not None:
            q = q.masked_fill(mask, float("-inf"))

        return q

    # ── Training episode (collect experience + update) ────────────────────────

    def _run_episode(
        self,
        mc_runs: int,
        temperature: float,
        ep_seed: int,
        train: bool = True,
    ) -> float:
        """Run one episode of greedy seed selection with Boltzmann exploration.

        For each step t=0,…,k-1:
          1. Compute node embeddings (encoder).
          2. Choose v ~ Boltzmann(Q(·,S_t) / temperature).
          3. Compute true marginal ΔF(v|S_t) via MC (label).
          4. Store experience in replay buffer.
          5. (If train=True) update encoder + Q-net on a replay batch.

        Returns episode F(S_k) via the stored MC values.
        """
        N = self.graph.num_nodes
        S: List[int] = []
        S_set: set = set()
        F_S: float = 0.0
        episode_loss = 0.0

        for step in range(self.k):
            self._invalidate_cache()
            h = self._encode(use_cache=False)   # gradient-enabled during train

            mask = torch.zeros(N, dtype=torch.bool, device=self.device)
            for v in S_set:
                mask[v] = True

            comm_cov = self._comm_cov(S)
            with torch.no_grad():
                q = self._q_values(h.detach(), S, comm_cov, mask)

            # Boltzmann sampling
            q_finite = q.clone()
            q_finite[mask] = float("-inf")
            probs = torch.softmax(q_finite / max(temperature, 1e-6), dim=0)
            v = int(torch.multinomial(probs.clamp(min=0), 1).item())

            # MC label: ΔF(v|S)
            mc_seed_val = ep_seed + step * N + v
            F_new, _ = run_mc(
                self.graph_data, self.communities_list, S + [v],
                num_simulations=mc_runs, seed=mc_seed_val, device=str(self.device),
            )
            delta_F = float(F_new) - F_S

            # Store in replay
            h_v = h.detach()[v]
            h_S_val = h.detach()[S].mean(0) if S else torch.zeros(self.hidden_dim, device=self.device)
            self.buffer.push(h_v, h_S_val, comm_cov, self.comm_membership[v].to(self.device), delta_F)

            # Update networks
            if train and len(self.buffer) >= self.batch_size:
                bh_v, bh_S, bcov, boh, btgt = self.buffer.sample(self.batch_size)
                bh_v = bh_v.to(self.device)
                bh_S = bh_S.to(self.device)
                bcov = bcov.to(self.device)
                boh  = boh.to(self.device)
                btgt = btgt.to(self.device)

                pred = self.qnet(bh_v, bh_S, bcov, boh)
                loss = F.mse_loss(pred, btgt)

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.qnet.parameters(), 1.0)
                self.opt.step()
                episode_loss += loss.item()

            # Advance state
            S.append(v)
            S_set.add(v)
            F_S = float(F_new)

        return F_S, episode_loss

    # ── Encoder pre-training (supervised, before RL) ─────────────────────────

    def pretrain_encoder(
        self,
        num_samples: int = 100,
        mc_runs: int = 200,
        epochs: int = 30,
        verbose: bool = True,
    ) -> None:
        """Supervised pre-training of GNN encoder + Q-net on MC-labelled data.

        Matches GCOMB paper §4.1: before RL, train the GNN on importance
        labels so that node embeddings carry meaningful influence information.

        Label for each seed v in set S:
            target_Q(v, S\\{v}) ≈ F(S) / k   (uniform proxy for marginal gain)

        This gives the encoder real gradients (fresh forward passes, not
        detached buffer embeddings) so it learns a useful representation.
        After pre-training, the encoder is used as a fixed (or slowly updated)
        feature extractor by the Q-learning loop.

        Parameters
        ----------
        num_samples : random seed sets to generate for the training set
        mc_runs     : MC simulations per seed set label
        epochs      : supervised training epochs
        """
        if verbose:
            print(f"[GCOMB] Pre-training encoder  num_samples={num_samples}  "
                  f"mc_runs={mc_runs}  epochs={epochs}")

        N = self.graph.num_nodes
        node_list = list(range(N))
        opt_both = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.qnet.parameters()),
            lr=self.lr,
        )

        # Generate (seed_set, F_val) dataset
        dataset: List[Tuple[List[int], float]] = []
        for i in range(num_samples):
            S = random.sample(node_list, self.k)
            F_val, _ = run_mc(
                self.graph_data, self.communities_list, S,
                num_simulations=mc_runs, seed=i, device=str(self.device),
            )
            dataset.append((S, float(F_val)))

        for epoch in range(1, epochs + 1):
            random.shuffle(dataset)
            epoch_loss = 0.0

            for S, F_val in dataset:
                # Fresh encoder forward — gradient flows through encoder
                h = self.encoder(self.node_feats, self.edge_index)
                target = torch.tensor(F_val / max(self.k, 1), device=self.device)

                batch_loss = torch.tensor(0.0, device=self.device)
                for v in S:
                    S_minus_v = [u for u in S if u != v]
                    h_S = (h[S_minus_v].mean(0) if S_minus_v
                           else torch.zeros(self.hidden_dim, device=self.device))
                    comm_cov = self._comm_cov(S_minus_v)
                    q_pred = self.qnet(
                        h[v].unsqueeze(0),
                        h_S.unsqueeze(0),
                        comm_cov.unsqueeze(0),
                        self.comm_membership[v].unsqueeze(0),
                    )
                    batch_loss = batch_loss + F.mse_loss(q_pred.squeeze(), target)

                opt_both.zero_grad()
                (batch_loss / self.k).backward()
                nn.utils.clip_grad_norm_(
                    list(self.encoder.parameters()) + list(self.qnet.parameters()), 1.0
                )
                opt_both.step()
                epoch_loss += batch_loss.item() / self.k

            if verbose and (epoch % 10 == 0 or epoch == 1):
                print(f"  [Pretrain] epoch {epoch:3d}/{epochs}  "
                      f"loss={epoch_loss/len(dataset):.4f}")

        if verbose:
            print("[GCOMB] Encoder pre-training done.")

    # ── Train ────────────────────────────────────────────────────────────────

    def train(
        self,
        epochs: int = 50,
        pretrain_samples: int = 100,
        pretrain_mc_runs: int = 200,
        pretrain_epochs: int = 30,
        verbose: bool = True,
    ) -> None:
        """Train encoder (supervised pre-train) then Q-network (RL).

        Phase 1 — pretrain_encoder: supervised regression on MC-labelled
          random seed sets gives GNN encoder meaningful gradients before RL.
        Phase 2 — RL: Boltzmann-exploration episodes fill the replay buffer;
          Q-net is updated from the buffer (encoder fixed at pre-trained weights).

        Parameters
        ----------
        epochs          : RL training epochs
        pretrain_samples: seed sets for encoder pre-training
        pretrain_mc_runs: MC runs per pre-training sample
        pretrain_epochs : supervised pre-training epochs
        verbose         : print progress every 10 epochs
        """
        # Phase 1: encoder pre-training
        self.pretrain_encoder(pretrain_samples, pretrain_mc_runs, pretrain_epochs, verbose)

        if verbose:
            print(f"[GCOMB] RL training  epochs={epochs}  "
                  f"k={self.k}  mc_runs={self.mc_runs}  "
                  f"num_train_eps={self.num_train_eps}")

        temperature = self.temperature
        for epoch in range(1, epochs + 1):
            ep_F_vals = []
            ep_losses = []
            for ep in range(self.num_train_eps):
                ep_seed = self.seed + epoch * 1000 + ep
                F_ep, loss_ep = self._run_episode(
                    mc_runs=self.mc_runs_init,
                    temperature=temperature,
                    ep_seed=ep_seed,
                    train=True,
                )
                ep_F_vals.append(F_ep)
                ep_losses.append(loss_ep)

            temperature = max(temperature * self.temp_decay, 0.01)

            if verbose and (epoch % 10 == 0 or epoch == 1):
                avg_F = sum(ep_F_vals) / max(1, len(ep_F_vals))
                avg_L = sum(ep_losses) / max(1, len(ep_losses))
                print(f"  epoch {epoch:4d}/{epochs}  "
                      f"avg F(S)≈{avg_F:.4f}  avg loss={avg_L:.4f}  "
                      f"temp={temperature:.3f}")

        if verbose:
            print("[GCOMB] Training done.")

    # ── Infer ────────────────────────────────────────────────────────────────

    def infer(self, verbose: bool = True) -> List[int]:
        """Greedy inference using trained Q-network (temperature=0).

        Returns
        -------
        List[int]
            Selected seed nodes.
        """
        N = self.graph.num_nodes
        S: List[int] = []
        S_set: set = set()
        F_S: float = 0.0

        if verbose:
            print(f"[GCOMB] Greedy inference  k={self.k}  N={N}")

        self.encoder.eval()
        self.qnet.eval()

        with torch.no_grad():
            h = self._encode(use_cache=False)
            for step in range(self.k):
                mask = torch.zeros(N, dtype=torch.bool, device=self.device)
                for v in S_set:
                    mask[v] = True

                comm_cov = self._comm_cov(S)
                q = self._q_values(h, S, comm_cov, mask)
                v = int(q.argmax().item())

                # MC evaluation for reporting
                F_new, _ = run_mc(
                    self.graph_data, self.communities_list, S + [v],
                    num_simulations=self.mc_runs,
                    seed=self.seed + step,
                    device=str(self.device),
                )
                delta_F = float(F_new) - F_S
                F_S = float(F_new)

                S.append(v)
                S_set.add(v)

                if verbose:
                    print(f"  step {step+1:2d}/{self.k}  added v={v:5d}  "
                          f"ΔF≈{delta_F:.4f}  F(S)≈{F_S:.4f}")

        self.encoder.train()
        self.qnet.train()
        return S

    def evaluate(self, seeds: List[int], mc_runs: int = 10_000,
                 alpha: float = 0.5) -> Dict[str, float]:
        """Official evaluation via G_IM full_evaluate.

        alpha : community activation threshold; default 0.5 = paper's F(S).
        """
        result = evaluate_seed_set(
            self.graph_data, self.communities, seeds,
            num_simulations=mc_runs, device=str(self.device), alpha=alpha,
        )
        return {
            "F": result.F_score,
            "sigma_total": result.sigma_total,
            "sigma_per_community": {
                c: result.sigma_per_community[i]
                for i, c in enumerate(sorted(self.communities.keys()))
            },
        }

    def run(
        self,
        train_epochs: int = 50,
        pretrain_samples: int = 100,
        pretrain_mc_runs: int = 200,
        pretrain_epochs: int = 30,
        mc_runs_eval: int = 10_000,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """Train (pre-train encoder + RL), infer, then evaluate."""
        self.train(
            epochs=train_epochs,
            pretrain_samples=pretrain_samples,
            pretrain_mc_runs=pretrain_mc_runs,
            pretrain_epochs=pretrain_epochs,
            verbose=verbose,
        )
        seeds = self.infer(verbose=verbose)
        return self.evaluate(seeds, mc_runs=mc_runs_eval)


# ══════════════════════════════════════════════════════════════════════════════
# SCRIPT ENTRY POINT  (smoke test)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import random as _random
    import numpy as _np
    torch.manual_seed(0); _random.seed(0); _np.random.seed(0)

    N = 30
    rows, cols = [], []
    for i in range(N):
        for j in range(i + 1, N):
            if _random.random() < 0.15:
                rows += [i, j]; cols += [j, i]
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_prob  = torch.full((len(rows),), 0.15)
    x = torch.ones(N, 4)

    communities = {0: list(range(0, 15)), 1: list(range(15, 30))}
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_prob)

    print("=== GCOMB (Multi-Community) ===")
    model = GCOMB(
        graph=data, communities=communities, k=4,
        hidden_dim=32, mc_runs=100, mc_runs_init=50,
        num_train_eps=3, device="cpu",
    )
    results = model.run(
        train_epochs=5, pretrain_samples=10, pretrain_mc_runs=30,
        pretrain_epochs=3, mc_runs_eval=500, verbose=True,
    )
    print(f"\n  F(S)       = {results['F']:.4f}")
    print(f"  σ(S) total = {results['sigma_total']:.2f}")
    for c, sc in sorted(results["sigma_per_community"].items()):
        print(f"  σ_c={c}(S)  = {sc:.2f}")
