"""
ToupleGDD Baseline — Adapted for Multi-Community Influence Maximization
=======================================================================
Original paper:
    Chen, "ToupleGDD: A Fine-Designed Solution of Influence Maximization
    by Deep Reinforcement Learning", IEEE Transactions on Computational
    Social Systems, 11(2), 2210-2221, 2023.
    https://doi.org/10.1109/TCSS.2023.3272331
    Official code: https://github.com/Dtrycode/ToupleGDD

Adaptation notes (original → this file):
    • Objective  : σ(S) = E[#activated nodes]      →  F(S) = Σ_c log(1+σ_c(S))
    • Reward     : Δσ(S)/|V| per step (MC/RR)      →  ΔF̂(S) = V_φ(S_t) − V_φ(S_{t−1})
                                                       (proxy dense reward, avoids MC
                                                        per step; MC only at episode end)
    • State      : [h_src ‖ h_tgt ‖ x_state]        →  same + comm_cov ∈ R^|C|
                   x_state = binary seed indicator    (community coverage appended)
    • Q-network  : Dueling DQN on touple             →  same, coverage vector in state
    • 3-branch   : source / target / state GNN       →  kept; GATv2 message-passing
    • Evaluation : σ(S) via MC                       →  F(S) via G_IM full_evaluate
    • σ_c / F    : (not in original)                 →  imported from baselines._shared

Usage example:
    from baselines.ToupleGDD import ToupleGDD
    model = ToupleGDD(graph, communities, k=10, device='cuda')
    model.train(num_episodes=500)
    seed_set = model.infer()
    result   = model.evaluate(seed_set, mc_runs=10_000)
"""

from __future__ import annotations

import math
import random
from collections import deque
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
# 1.  THREE-BRANCH GNN ENCODER  (source / target / state)
# ══════════════════════════════════════════════════════════════════════════════

class _Branch(nn.Module):
    """Single GATv2 branch with scatter-mean aggregation.

    ToupleGDD uses three parallel branches that process different aspects of
    node information.  Each branch has its own weight parameters (W_src, W_tgt)
    but shares the same graph topology.
    """

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4):
        super().__init__()
        self.conv = GATv2Conv(in_dim, out_dim // heads, heads=heads,
                              concat=True, add_self_loops=True)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        return self.norm(F.elu(self.conv(x, edge_index)))


class ToupleGNNEncoder(nn.Module):
    """Three-branch GNN encoder following ToupleGDD's architecture.

    Branches:
        source branch  — models outgoing influence capacity (σ-source)
        target branch  — models incoming susceptibility (σ-target)
        state  branch  — models current activation state (seed membership)

    The three branch outputs are concatenated per node to form the "touple"
    embedding that the Q-network uses.

    Parameters
    ----------
    node_feat_dim : int
        Dimension of raw node features x_v.
    hidden_dim    : int
        Output dimension of each branch (total node embed = 3 × hidden_dim).
    num_layers    : int
        Number of GATv2 message-passing rounds per branch.
    heads         : int
        Number of attention heads per GATv2 layer.
    num_communities : int
        Number of communities (community coverage appended to state branch input).
    """

    def __init__(
        self,
        node_feat_dim: int,
        hidden_dim: int,
        num_communities: int,
        num_layers: int = 2,
        heads: int = 4,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_communities = num_communities

        # State branch input: node feats + binary seed indicator + comm coverage
        state_in = node_feat_dim + 1 + num_communities

        self.src_layers = nn.ModuleList(
            [_Branch(node_feat_dim if i == 0 else hidden_dim, hidden_dim, heads)
             for i in range(num_layers)]
        )
        self.tgt_layers = nn.ModuleList(
            [_Branch(node_feat_dim if i == 0 else hidden_dim, hidden_dim, heads)
             for i in range(num_layers)]
        )
        self.state_layers = nn.ModuleList(
            [_Branch(state_in if i == 0 else hidden_dim, hidden_dim, heads)
             for i in range(num_layers)]
        )

    def forward(
        self,
        node_feats: Tensor,       # (N, F)
        edge_index: Tensor,       # (2, E)
        x_seed: Tensor,           # (N,)  binary seed indicator
        comm_cov: Tensor,         # (|C|,) community coverage
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Returns
        -------
        h_src   : (N, H)  source-branch node embeddings
        h_tgt   : (N, H)  target-branch node embeddings
        h_state : (N, H)  state-branch node embeddings
        """
        # State input: node feats + seed indicator + community coverage (broadcast)
        cov_expand = comm_cov.unsqueeze(0).expand(node_feats.size(0), -1)
        state_in = torch.cat([node_feats, x_seed.unsqueeze(-1), cov_expand], dim=-1)

        h_src = node_feats
        h_tgt = node_feats
        h_state = state_in

        for src_l, tgt_l, st_l in zip(
            self.src_layers, self.tgt_layers, self.state_layers
        ):
            h_src   = src_l(h_src, edge_index)
            h_tgt   = tgt_l(h_tgt, edge_index)
            h_state = st_l(h_state, edge_index)

        return h_src, h_tgt, h_state


# ══════════════════════════════════════════════════════════════════════════════
# 2.  DUELING Q-NETWORK  (touple input → Q-value per node)
# ══════════════════════════════════════════════════════════════════════════════

class DuelingQNetwork(nn.Module):
    """Dueling DQN that computes per-node Q-values from touple embeddings.

    Input "touple" for each candidate node v:
        [h_src_v ‖ h_src_seed_agg ‖ h_tgt_v ‖ h_tgt_seed_agg ‖ h_state_v]

    where h_src_seed_agg / h_tgt_seed_agg are mean-pooled embeddings of the
    already-selected seed nodes — encoding the current seed set's influence.

    Dueling streams:
        Value stream    V(s)    — how good the current state is overall
        Advantage stream A(s,v) — how much better selecting v is vs average

    Q(s, v) = V(s) + A(s, v) − mean_v[A(s, v)]   (Wang et al. 2016)
    """

    def __init__(self, branch_dim: int, hidden_dim: int):
        super().__init__()
        # Each node contributes 5 branch embeddings: src_v, src_agg, tgt_v, tgt_agg, state_v
        in_dim = 5 * branch_dim
        self.shared = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        # Value stream: scalar V(s) (same for all v)
        self.value_head = nn.Linear(hidden_dim, 1)
        # Advantage stream: A(s, v) per node
        self.adv_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        h_src: Tensor,       # (N, H)
        h_tgt: Tensor,       # (N, H)
        h_state: Tensor,     # (N, H)
        seed_mask: Tensor,   # (N,)  bool — already selected nodes
    ) -> Tensor:
        """Returns Q-values (N,); selected nodes get -inf so they can't be re-picked."""
        # Aggregate seed embeddings (mean over selected; zeros if none selected)
        if seed_mask.any():
            h_src_agg  = h_src[seed_mask].mean(0, keepdim=True).expand(h_src.size(0), -1)
            h_tgt_agg  = h_tgt[seed_mask].mean(0, keepdim=True).expand(h_tgt.size(0), -1)
        else:
            h_src_agg  = torch.zeros_like(h_src)
            h_tgt_agg  = torch.zeros_like(h_tgt)

        touple = torch.cat([h_src, h_src_agg, h_tgt, h_tgt_agg, h_state], dim=-1)
        shared = self.shared(touple)

        value  = self.value_head(shared)        # (N, 1)
        adv    = self.adv_head(shared)          # (N, 1)
        q = value + adv - adv.mean()            # dueling combination
        q = q.squeeze(-1)                       # (N,)

        # Mask already-selected nodes
        q = q.masked_fill(seed_mask, float("-inf"))
        return q


# ══════════════════════════════════════════════════════════════════════════════
# 3.  PROXY VALUE NETWORK  V_φ(S) ≈ F(S)  (dense reward surrogate)
# ══════════════════════════════════════════════════════════════════════════════

class ProxyValueNet(nn.Module):
    """Lightweight MLP that approximates F(S) from the seed-set embedding.

    Used as a dense reward surrogate during RL training:
        R_t = V_φ(S_t) − V_φ(S_{t−1})

    Avoids MC simulation at every training step (Tier-2 in G_IM's 3-tier scheme).
    Final reported scores always use G_IM's full_evaluate (Tier-3).
    """

    def __init__(self, branch_dim: int, hidden_dim: int, num_communities: int):
        super().__init__()
        # Input: mean-pooled [h_src ‖ h_tgt ‖ h_state] of seed nodes
        # + community coverage vector
        in_dim = 3 * branch_dim + num_communities
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1), nn.Softplus(),
        )

    def forward(
        self,
        h_src: Tensor,    # (N, H)
        h_tgt: Tensor,    # (N, H)
        h_state: Tensor,  # (N, H)
        seed_mask: Tensor,  # (N,) bool
        comm_cov: Tensor,   # (|C|,)
    ) -> Tensor:
        """Returns scalar V̂(S)."""
        if seed_mask.any():
            seed_embed = torch.cat([
                h_src[seed_mask].mean(0),
                h_tgt[seed_mask].mean(0),
                h_state[seed_mask].mean(0),
            ])
        else:
            h = h_src.size(-1)
            seed_embed = torch.zeros(3 * h, device=h_src.device)
        inp = torch.cat([seed_embed, comm_cov])
        return self.mlp(inp).squeeze(-1)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  EXPERIENCE REPLAY BUFFER
# ══════════════════════════════════════════════════════════════════════════════

class ReplayBuffer:
    """Fixed-size FIFO replay buffer storing (s, a, r, s', done) transitions.

    States are stored as index tuples to avoid duplicating the graph tensors.
    """

    def __init__(self, capacity: int = 20_000):
        self.buf: deque = deque(maxlen=capacity)

    def push(
        self,
        seed_mask: Tensor,    # (N,) bool — current state
        action: int,
        reward: float,
        next_mask: Tensor,    # (N,) bool — next state
        done: bool,
    ) -> None:
        self.buf.append((
            seed_mask.cpu().clone(),
            action,
            reward,
            next_mask.cpu().clone(),
            done,
        ))

    def sample(self, batch_size: int) -> List:
        return random.sample(self.buf, min(batch_size, len(self.buf)))

    def __len__(self) -> int:
        return len(self.buf)


# ══════════════════════════════════════════════════════════════════════════════
# 5.  MAIN ToupleGDD CLASS
# ══════════════════════════════════════════════════════════════════════════════

class ToupleGDD:
    """ToupleGDD baseline adapted for multi-community IM.

    Parameters
    ----------
    graph        : torch_geometric.data.Data
        Must have .edge_index, .x (node features), .edge_attr (edge probs).
    communities  : dict[int, list[int]]
        {community_id: [node_idx, ...]}
    k            : int
        Seed budget.
    branch_dim   : int
        Output dimension of each GNN branch (total node embed = 3 × branch_dim).
    hidden_dim   : int
        Hidden dimension of Q-network and proxy net.
    num_gnn_layers : int
        Number of GATv2 message-passing layers per branch.
    gamma        : float
        Discount factor for n-step return.
    device       : str
    """

    def __init__(
        self,
        graph: Data,
        communities: Dict[int, List[int]],
        k: int = 10,
        branch_dim: int = 64,
        hidden_dim: int = 128,
        num_gnn_layers: int = 2,
        gat_heads: int = 4,
        gamma: float = 0.99,
        buffer_capacity: int = 20_000,
        device: str = "cpu",
    ):
        self.graph = graph.to(device)
        self.communities = communities
        self.k = k
        self.gamma = gamma
        self.device = device
        self.num_nodes = graph.num_nodes
        self.num_communities = len(communities)

        # G_IM shared types
        self.graph_data = to_graph_data(graph)
        self.communities_list = to_communities_list(communities)

        # Community membership: node → community index (-1 if unassigned)
        node_to_comm = torch.full((self.num_nodes,), -1, dtype=torch.long)
        for idx, (c, members) in enumerate(
            sorted(communities.items(), key=lambda x: x[0])
        ):
            for v in members:
                node_to_comm[v] = idx
        self.register_buffer_node_to_comm = node_to_comm.to(device)

        node_feat_dim = graph.x.size(1)

        # ── Sub-networks ──────────────────────────────────────────────────
        self.encoder = ToupleGNNEncoder(
            node_feat_dim, branch_dim, self.num_communities,
            num_gnn_layers, gat_heads,
        ).to(device)

        self.q_online = DuelingQNetwork(branch_dim, hidden_dim).to(device)
        self.q_target = DuelingQNetwork(branch_dim, hidden_dim).to(device)
        self._sync_target()

        self.proxy = ProxyValueNet(branch_dim, hidden_dim, self.num_communities).to(device)

        self.buffer = ReplayBuffer(buffer_capacity)
        # Proxy replay buffer: stores (seed_mask_cpu, F_true) for frequent proxy updates
        self.proxy_buffer: deque = deque(maxlen=5_000)

    # ── Utilities ──────────────────────────────────────────────────────────

    def _sync_target(self) -> None:
        self.q_target.load_state_dict(self.q_online.state_dict())

    def _community_coverage(self, seed_mask: Tensor) -> Tensor:
        """Community coverage vector: cov_c = |S ∩ C_c| / |C_c| ∈ [0,1]^|C|."""
        cov = torch.zeros(self.num_communities, device=self.device)
        if not seed_mask.any():
            return cov
        active_comms = self.register_buffer_node_to_comm[seed_mask]
        valid = active_comms >= 0
        if valid.any():
            counts = torch.bincount(active_comms[valid],
                                    minlength=self.num_communities).float()
            comm_sizes = torch.tensor(
                [len(self.communities_list[c]) for c in range(self.num_communities)],
                dtype=torch.float32, device=self.device,
            )
            cov = counts / comm_sizes.clamp(min=1)
        return cov

    @torch.no_grad()
    def _encode(
        self, seed_mask: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Run GNN encoder and return (h_src, h_tgt, h_state, comm_cov)."""
        x_seed = seed_mask.float()
        comm_cov = self._community_coverage(seed_mask)
        h_src, h_tgt, h_state = self.encoder(
            self.graph.x.float(), self.graph.edge_index, x_seed, comm_cov
        )
        return h_src, h_tgt, h_state, comm_cov

    # ─── 5a.  Proxy network pre-training ─────────────────────────────────

    def _pretrain_proxy(
        self,
        num_samples: int = 200,
        mc_runs: int = 300,
        proxy_epochs: int = 100,
        lr: float = 1e-3,
        verbose: bool = True,
    ) -> None:
        """Train V_φ on random (S, F(S)) pairs before RL training starts.

        Provides a reasonable initial reward signal so that early RL episodes
        receive meaningful gradients.
        """
        if verbose:
            print("[ToupleGDD] Pre-training proxy V_φ …")

        node_list = list(range(self.num_nodes))
        samples: List[Tuple[List[int], float]] = []

        # Build (seed_set, F_true) dataset
        for i in range(num_samples):
            seeds = random.sample(node_list, self.k)
            F_true, _ = run_mc(
                self.graph_data, self.communities_list, seeds,
                num_simulations=mc_runs, seed=i, device=self.device,
            )
            samples.append((seeds, F_true))

        opt = torch.optim.Adam(self.proxy.parameters(), lr=lr)

        for epoch in range(1, proxy_epochs + 1):
            random.shuffle(samples)
            epoch_loss = 0.0
            for seeds, F_true in samples:
                opt.zero_grad()
                seed_mask = torch.zeros(self.num_nodes, dtype=torch.bool,
                                        device=self.device)
                seed_mask[seeds] = True
                h_src, h_tgt, h_state, comm_cov = self._encode(seed_mask)
                # Enable grad through proxy only
                h_src = h_src.detach()
                h_tgt = h_tgt.detach()
                h_state = h_state.detach()
                V_hat = self.proxy(h_src, h_tgt, h_state, seed_mask, comm_cov)
                loss = F.mse_loss(V_hat, torch.tensor(F_true, device=self.device))
                loss.backward()
                opt.step()
                epoch_loss += loss.item()

            if verbose and epoch % 20 == 0:
                print(f"  [Proxy] Epoch {epoch:3d}/{proxy_epochs}  "
                      f"loss={epoch_loss/len(samples):.4f}")

    # ─── 5b.  RL training  ───────────────────────────────────────────────

    def _update_proxy_from_buffer(
        self,
        opt_proxy: torch.optim.Optimizer,
        proxy_batch: int = 32,
    ) -> None:
        """Train proxy on a mini-batch from proxy_buffer.

        FIX (2): instead of a single gradient step only at mc_verify_freq,
        sample from the accumulated proxy buffer so V_φ improves steadily
        across all episodes, not just when MC is triggered.
        """
        if len(self.proxy_buffer) < proxy_batch:
            return
        batch = random.sample(self.proxy_buffer, proxy_batch)
        opt_proxy.zero_grad()
        loss_total = torch.tensor(0.0, device=self.device)
        for mask_cpu, F_true in batch:
            mask = mask_cpu.to(self.device)
            h_s, h_t, h_st, cov = self._encode(mask)
            V_hat = self.proxy(h_s.detach(), h_t.detach(), h_st.detach(), mask, cov)
            loss_total = loss_total + F.mse_loss(
                V_hat, torch.tensor(F_true, dtype=torch.float32, device=self.device)
            )
        (loss_total / proxy_batch).backward()
        opt_proxy.step()

    def train(
        self,
        num_episodes: int = 500,
        mc_samples_proxy: int = 200,
        mc_runs_proxy: int = 300,
        proxy_epochs: int = 100,
        lr_q: float = 5e-4,
        lr_proxy: float = 1e-3,
        batch_size: int = 32,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 300,
        target_update_freq: int = 20,
        mc_verify_freq: int = 50,
        mc_verify_runs: int = 500,
        proxy_train_freq: int = 5,
        reward_alpha: float = 0.7,
        verbose: bool = True,
    ) -> None:
        """Double DQN training with blended proxy+MC reward.

        Key fixes vs. original:
          (1) Blended reward — R_t = α·ΔV_φ/k  (dense proxy, scaled);
              at episode end (when MC runs): inject terminal bonus
              (1−α)·F_MC into the last transition so policy sees ground-truth
              signal, not just proxy.  Standard trick in model-based RL.
          (2) Proxy buffer — all MC evaluations stored in proxy_buffer;
              proxy trained every proxy_train_freq episodes from this buffer,
              not only at mc_verify_freq.  Closes the proxy lag.
          (4) Reward scale — divide ΔV_φ by k so per-step reward ∈ O(F/k),
              preventing gradient explosion when k is large.

          (3) σ_c NOT normalised — σ_c = E[|activated ∩ C_c|] (raw count)
              consistent with G_IM definition.  log(1+σ_c) concavity prevents
              large-community dominance without additional normalisation.

        Parameters
        ----------
        reward_alpha  : float  α ∈ [0,1] — proxy weight; 1-α = MC weight
        proxy_train_freq : int — train proxy from buffer every N episodes
        """
        # ── Step 1: Pre-train proxy (also seeds proxy_buffer) ─────────
        self._pretrain_proxy(
            mc_samples_proxy, mc_runs_proxy, proxy_epochs, lr_proxy, verbose,
        )
        # Seed proxy_buffer with pre-training data
        node_list = list(range(self.num_nodes))
        for i in range(mc_samples_proxy):
            seeds = random.sample(node_list, self.k)
            F_val, _ = run_mc(
                self.graph_data, self.communities_list, seeds,
                num_simulations=50, seed=i, device=self.device,
            )
            mask = torch.zeros(self.num_nodes, dtype=torch.bool)
            mask[seeds] = True
            self.proxy_buffer.append((mask.cpu(), F_val))

        opt_q = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.q_online.parameters()),
            lr=lr_q,
        )
        opt_proxy = torch.optim.Adam(self.proxy.parameters(), lr=lr_proxy)

        best_F: float = -1.0
        best_seeds: List[int] = []

        for ep in range(1, num_episodes + 1):
            eps = epsilon_end + (epsilon_start - epsilon_end) * math.exp(
                -ep / epsilon_decay
            )

            # ── Episode rollout ──────────────────────────────────────────
            seed_mask = torch.zeros(self.num_nodes, dtype=torch.bool,
                                    device=self.device)
            V_prev = torch.tensor(0.0, device=self.device)

            self.encoder.train(); self.q_online.train(); self.proxy.eval()

            for step in range(self.k):
                h_src, h_tgt, h_state, comm_cov = self._encode(seed_mask)

                if random.random() < eps:
                    candidates = (~seed_mask).nonzero(as_tuple=True)[0]
                    action = int(candidates[random.randrange(len(candidates))].item())
                else:
                    with torch.no_grad():
                        q_vals = self.q_online(h_src, h_tgt, h_state, seed_mask)
                    action = int(q_vals.argmax().item())

                prev_mask = seed_mask.clone()
                seed_mask = seed_mask.clone()
                seed_mask[action] = True

                with torch.no_grad():
                    h_s2, h_t2, h_st2, cov2 = self._encode(seed_mask)
                    V_curr = self.proxy(h_s2, h_t2, h_st2, seed_mask, cov2)

                # FIX (4): scale proxy reward by /k for stable RL gradient
                proxy_reward = float((V_curr - V_prev).item()) / self.k
                # FIX (1): α-weight proxy reward; MC correction added below
                reward = reward_alpha * proxy_reward
                V_prev = V_curr

                done = step == self.k - 1
                self.buffer.push(prev_mask, action, reward, seed_mask.clone(), done)

            # ── FIX (1): MC terminal correction (periodic) ───────────────
            if ep % mc_verify_freq == 0:
                seeds_ep = seed_mask.nonzero(as_tuple=True)[0].cpu().tolist()
                F_mc, _ = run_mc(
                    self.graph_data, self.communities_list, seeds_ep,
                    num_simulations=mc_verify_runs, seed=ep, device=self.device,
                )
                if F_mc > best_F:
                    best_F = F_mc
                    best_seeds = seeds_ep

                # Inject (1−α)·F_MC as terminal bonus on last transition.
                # This blends proxy signal with MC ground-truth: policy learns
                # that good episodes (high F_MC) should be reinforced.
                mc_bonus = (1.0 - reward_alpha) * F_mc
                if self.buffer.buf:
                    s, a, r, ns, d = self.buffer.buf[-1]
                    self.buffer.buf[-1] = (s, a, r + mc_bonus, ns, d)

                # FIX (2): add MC data point to proxy buffer
                self.proxy_buffer.append((seed_mask.cpu().clone(), F_mc))

                if verbose:
                    print(f"[ToupleGDD] Ep {ep:4d}/{num_episodes}  "
                          f"ε={eps:.3f}  F(MC)={F_mc:.4f}  best={best_F:.4f}  "
                          f"proxy_buf={len(self.proxy_buffer)}")

            # ── FIX (2): frequent proxy training from buffer ──────────────
            if ep % proxy_train_freq == 0:
                self.proxy.train()
                self._update_proxy_from_buffer(opt_proxy)
                self.proxy.eval()

            # ── Double DQN update ────────────────────────────────────────
            if len(self.buffer) >= batch_size:
                batch = self.buffer.sample(batch_size)
                self._update_q(batch, opt_q)

            # ── Target network sync ──────────────────────────────────────
            if ep % target_update_freq == 0:
                self._sync_target()

        if verbose:
            print("[ToupleGDD] Training complete.")

    @torch.no_grad()
    def _encode_mask(self, mask: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Encode a seed mask tensor (already on device)."""
        mask = mask.to(self.device)
        x_seed = mask.float()
        comm_cov = self._community_coverage(mask)
        h_src, h_tgt, h_state = self.encoder(
            self.graph.x.float(), self.graph.edge_index, x_seed, comm_cov
        )
        return h_src, h_tgt, h_state, comm_cov

    def _update_q(self, batch: List, opt: torch.optim.Optimizer) -> None:
        """One Double DQN gradient step on a mini-batch."""
        self.encoder.train()
        self.q_online.train()
        opt.zero_grad()
        loss_total = torch.tensor(0.0, device=self.device)

        for (s_mask, action, reward, ns_mask, done) in batch:
            h_src, h_tgt, h_state, _ = self._encode_mask(s_mask)
            q_vals = self.q_online(h_src, h_tgt, h_state, s_mask.to(self.device))
            q_sa = q_vals[action]

            # Double DQN target
            with torch.no_grad():
                h_src2, h_tgt2, h_state2, _ = self._encode_mask(ns_mask)
                ns_mask_dev = ns_mask.to(self.device)
                # Online net selects best action
                q_next_online = self.q_online(h_src2, h_tgt2, h_state2, ns_mask_dev)
                best_a = int(q_next_online.argmax().item())
                # Target net evaluates it
                q_next_target = self.q_target(h_src2, h_tgt2, h_state2, ns_mask_dev)
                q_next = 0.0 if done else float(q_next_target[best_a].item())

            target = reward + self.gamma * q_next
            loss_total = loss_total + F.smooth_l1_loss(
                q_sa, torch.tensor(target, device=self.device)
            )

        (loss_total / len(batch)).backward()
        nn.utils.clip_grad_norm_(
            list(self.encoder.parameters()) + list(self.q_online.parameters()),
            max_norm=1.0,
        )
        opt.step()

    # ─── 5c.  Inference  ─────────────────────────────────────────────────

    def infer(
        self,
        num_restarts: int = 8,
        mc_verify_runs: int = 1000,
        verbose: bool = True,
    ) -> List[int]:
        """Greedy rollout with multiple random restarts → best by MC verify.

        Steps:
        1. Run num_restarts greedy episodes (deterministic argmax policy).
        2. Evaluate each via quick MC.
        3. Return seed set with highest F(S).
        """
        self.encoder.eval(); self.q_online.eval(); self.proxy.eval()

        best_F: float = -1.0
        best_seeds: List[int] = []

        if verbose:
            print(f"[ToupleGDD] Inference: {num_restarts} greedy restarts …")

        for run in range(num_restarts):
            seed_mask = torch.zeros(self.num_nodes, dtype=torch.bool,
                                    device=self.device)
            with torch.no_grad():
                for _ in range(self.k):
                    h_src, h_tgt, h_state, comm_cov = self._encode(seed_mask)
                    q_vals = self.q_online(h_src, h_tgt, h_state, seed_mask)
                    action = int(q_vals.argmax().item())
                    seed_mask[action] = True

            seeds = seed_mask.nonzero(as_tuple=True)[0].cpu().tolist()
            F_val, _ = run_mc(
                self.graph_data, self.communities_list, seeds,
                num_simulations=mc_verify_runs, seed=run, device=self.device,
            )
            if F_val > best_F:
                best_F = F_val
                best_seeds = seeds

        if verbose:
            print(f"[ToupleGDD] Best inferred  F(S)={best_F:.4f}")
        return best_seeds

    # ─── 5d.  Evaluation  ────────────────────────────────────────────────

    def evaluate(
        self,
        seeds: List[int],
        mc_runs: int = 10_000,
        alpha: float = 0.5,
    ) -> Dict[str, float]:
        """Official evaluation using G_IM full_evaluate (T=10 000 MC runs).

        Returns dict with keys: 'F', 'sigma_total', 'sigma_per_community'.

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

    # ─── 5e.  Convenience: end-to-end run  ───────────────────────────────

    def run(
        self,
        train_episodes: int = 500,
        mc_runs_eval: int = 10_000,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """Train → infer → evaluate. Returns evaluation metrics dict."""
        self.train(num_episodes=train_episodes, verbose=verbose)
        seeds = self.infer(verbose=verbose)
        return self.evaluate(seeds, mc_runs=mc_runs_eval)


# ══════════════════════════════════════════════════════════════════════════════
# 6.  SCRIPT ENTRY POINT  (smoke test on synthetic graph)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    # ── Tiny synthetic graph: 50 nodes, 2 communities ──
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

    model = ToupleGDD(
        graph=data, communities=communities, k=5,
        branch_dim=32, hidden_dim=64, device="cpu",
    )
    results = model.run(train_episodes=20, mc_runs_eval=500, verbose=True)

    print("\n=== ToupleGDD (Multi-Community Adaptation) ===")
    print(f"  F(S)       = {results['F']:.4f}")
    print(f"  σ(S) total = {results['sigma_total']:.2f} nodes")
    for c, sc in sorted(results["sigma_per_community"].items()):
        print(f"  σ_c={c}(S)  = {sc:.2f}")
