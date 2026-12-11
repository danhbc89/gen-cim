"""
PIANO Baseline — Adapted for Multi-Community Influence Maximization
====================================================================
Original paper:
    Li, Xu, Yan, Tong & Fu,
    "PIANO: Influence Maximization Meets Deep Reinforcement Learning",
    IEEE TCSS, 2022.
    https://doi.org/10.1109/TCSS.2022.3164933

Adaptation notes (original → this file):
    • Objective  : σ(S) = E[#activated]             →  F(S) = Σ_c log(1+σ_c(S))
    • State      : (graph embedding, S, step)        →  (graph embedding, S, step,
                   comm_cov ∈ R^|C|) — community coverage appended
    • Action     : v ∈ V \ S                         →  same
    • Reward     : Δσ(v|S) via MC                    →  ΔF(v|S) via run_mc
    • Actor      : GNN → π_θ(v|S) (policy gradient) →  same + community-conditioned
    • Critic     : V_φ(S) (state value)              →  V_φ(S, comm_cov)
    • Algorithm  : Actor-Critic (A2C variant)         →  same (PPO-clip variant)
    • σ_c / F    : (not in original)                →  imported from baselines._shared

Architecture (adapted from PIANO):
    PIANOEncoder   — 2-layer GATv2 producing node embeddings h_v ∈ R^d.
                     Input: [x ‖ comm_onehot ‖ is_seed]
    PIANOActor     — MLP: [h_v ‖ h_S ‖ comm_cov] → logit(v)  (masked softmax)
    PIANOCritic    — MLP: [h_G ‖ comm_cov] → V(S)
                     h_G = mean(h_v) (global graph readout)

Training (PPO-clip):
    For each epoch: collect T rollouts of length k (full seed selection), then
    perform M gradient updates with clipped importance-weight ratio.
    Generalised Advantage Estimation (GAE) is used for variance reduction.

Exploration:
    Actor uses masked softmax; ε-greedy can be toggled for warm-up epochs.

Key design choices for multi-community F:
    • comm_cov ∈ R^|C| (σ_c(S) / |C_c|) in both actor and critic gives the
      policy direct information about per-community diversity.
    • Reward is ΔF(v|S) = F(S∪{v}) − F(S) via MC simulation (run_mc from
      _shared), so the training signal is aligned with the true objective.
    • Final evaluation uses evaluate_seed_set (same as all other baselines).

Usage example:
    from baselines.piano import PIANO
    model = PIANO(graph, communities, k=10, mc_runs=500)
    model.train(epochs=100)
    seed_set = model.infer()
    result   = model.evaluate(seed_set, mc_runs=10_000)
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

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
# 1.  GNN ENCODER  (GATv2)
# ══════════════════════════════════════════════════════════════════════════════

class PIANOEncoder(nn.Module):
    """2-layer GATv2 encoder producing h_v ∈ R^hidden_dim.

    Input features per node:
        [original_x ‖ comm_onehot ‖ is_seed_flag]

    is_seed_flag is 1 for nodes already in S, 0 otherwise.  This lets the GNN
    propagate seed-set context into every node's embedding.
    """

    def __init__(self, in_dim: int, hidden_dim: int, heads: int = 4):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        head_dim = hidden_dim // heads

        self.gat1 = GATv2Conv(in_dim, head_dim, heads=heads, concat=True)
        self.gat2 = GATv2Conv(hidden_dim, hidden_dim, heads=1, concat=False)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = F.elu(self.norm1(self.gat1(x, edge_index)))
        h = self.norm2(self.gat2(h, edge_index))
        return h   # [N, hidden_dim]


# ══════════════════════════════════════════════════════════════════════════════
# 2.  ACTOR
# ══════════════════════════════════════════════════════════════════════════════

class PIANOActor(nn.Module):
    """Policy network π_θ(v | S).

    Input per candidate node v:
        [h_v ‖ h_S ‖ comm_cov]
    Output: unnormalised logit(v).  Softmax over un-selected nodes at inference.
    """

    def __init__(self, hidden_dim: int, num_communities: int):
        super().__init__()
        in_dim = 2 * hidden_dim + num_communities
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        h_v: Tensor,         # [N, hidden_dim]
        h_S: Tensor,         # [N, hidden_dim]  (broadcast)
        comm_cov: Tensor,    # [N, C]           (broadcast)
    ) -> Tensor:             # [N]  logits
        x = torch.cat([h_v, h_S, comm_cov], dim=-1)
        return self.mlp(x).squeeze(-1)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  CRITIC
# ══════════════════════════════════════════════════════════════════════════════

class PIANOCritic(nn.Module):
    """State value function V_φ(S).

    Input: [h_G ‖ comm_cov]
    where h_G = mean(h_v for all v) is a global graph readout.
    """

    def __init__(self, hidden_dim: int, num_communities: int):
        super().__init__()
        in_dim = hidden_dim + num_communities
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, h_G: Tensor, comm_cov: Tensor) -> Tensor:
        # h_G: [hidden_dim], comm_cov: [C]
        x = torch.cat([h_G, comm_cov], dim=-1).unsqueeze(0)  # [1, D]
        return self.mlp(x).squeeze()   # scalar


# ══════════════════════════════════════════════════════════════════════════════
# 4.  PIANO  (main class)
# ══════════════════════════════════════════════════════════════════════════════

class PIANO:
    """PIANO actor-critic (PPO-clip) adapted for multi-community F.

    Parameters
    ----------
    graph           : torch_geometric.data.Data
    communities     : dict[int, list[int]]
    k               : int   — seed budget
    hidden_dim      : int   — GNN / actor / critic hidden size
    heads           : int   — GATv2 attention heads
    mc_runs         : int   — MC simulations per step for reward
    lr_actor        : float
    lr_critic       : float
    clip_eps        : float — PPO clip epsilon
    gae_lambda      : float — GAE lambda
    gamma           : float — discount factor
    ppo_epochs      : int   — PPO inner update epochs per rollout
    rollouts_per_ep : int   — number of rollouts before PPO update
    entropy_coef    : float — entropy bonus coefficient
    seed            : int
    device          : str
    """

    def __init__(
        self,
        graph: Data,
        communities: Dict[int, List[int]],
        k: int = 10,
        hidden_dim: int = 64,
        heads: int = 4,
        mc_runs: int = 300,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        clip_eps: float = 0.2,
        gae_lambda: float = 0.95,
        gamma: float = 1.0,        # undiscounted for IM (finite horizon)
        ppo_epochs: int = 4,
        rollouts_per_ep: int = 5,
        entropy_coef: float = 0.01,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.graph = graph
        self.communities = communities
        self.k = k
        self.hidden_dim = hidden_dim
        self.mc_runs = mc_runs
        self.clip_eps = clip_eps
        self.gae_lambda = gae_lambda
        self.gamma = gamma
        self.ppo_epochs = ppo_epochs
        self.rollouts_per_ep = rollouts_per_ep
        self.entropy_coef = entropy_coef
        self.seed = seed
        self.device = torch.device(device)

        torch.manual_seed(seed)
        random.seed(seed)

        self.graph_data = to_graph_data(graph)
        self.communities_list = to_communities_list(communities)
        self.num_communities = len(self.communities_list)
        self.comm_sizes = torch.tensor(
            [len(c) for c in self.communities_list], dtype=torch.float32,
            device=self.device,
        )

        # Community membership [N, C]
        N = graph.num_nodes
        self.comm_membership = torch.zeros(N, self.num_communities, dtype=torch.float32)
        for c_idx, comm in enumerate(self.communities_list):
            for v in comm:
                self.comm_membership[v, c_idx] = 1.0
        self.comm_membership = self.comm_membership.to(self.device)

        # Node base features (without is_seed flag, added dynamically)
        self.base_feats = self._build_base_feats()    # [N, base_dim]
        base_dim = self.base_feats.shape[1]
        in_dim   = base_dim + 1   # +1 for is_seed flag

        self.edge_index = graph.edge_index.to(self.device)

        # Networks
        self.encoder = PIANOEncoder(in_dim, hidden_dim, heads=heads).to(self.device)
        self.actor   = PIANOActor(hidden_dim, self.num_communities).to(self.device)
        self.critic  = PIANOCritic(hidden_dim, self.num_communities).to(self.device)

        self.opt_actor  = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.actor.parameters()), lr=lr_actor
        )
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

    # ── Feature helpers ──────────────────────────────────────────────────────

    def _build_base_feats(self) -> Tensor:
        """[original_x ‖ log1p_degree ‖ comm_onehot]  →  [N, base_dim]."""
        N = self.graph.num_nodes
        x = self.graph.x if self.graph.x is not None else torch.ones(N, 1)
        deg = torch.zeros(N)
        for src in self.graph.edge_index[0]:
            deg[int(src)] += 1
        deg_feat = torch.log1p(deg).unsqueeze(1)
        feats = torch.cat([x, deg_feat, self.comm_membership.cpu()], dim=1)
        return feats.to(self.device)

    def _make_node_feats(self, S_set: set) -> Tensor:
        """Append is_seed flag to base features for the current seed set."""
        N = self.graph.num_nodes
        is_seed = torch.zeros(N, 1, device=self.device)
        for v in S_set:
            is_seed[v] = 1.0
        return torch.cat([self.base_feats, is_seed], dim=1)   # [N, base_dim+1]

    def _comm_cov(self, S: List[int]) -> Tensor:
        """σ̂_c(S)/|C_c| deterministic fraction. Returns [C] tensor."""
        if not S:
            return torch.zeros(self.num_communities, device=self.device)
        S_mask = torch.zeros(self.graph.num_nodes, device=self.device)
        S_mask[S] = 1.0
        cov = (self.comm_membership * S_mask.unsqueeze(1)).sum(0)
        return cov / self.comm_sizes.clamp(min=1.0)

    # ── Single rollout ────────────────────────────────────────────────────────

    def _rollout(self, ep_seed: int) -> Tuple[List, float]:
        """Run one k-step episode and collect (state, action, reward, logprob, value).

        Returns
        -------
        transitions : list of (h_nodes, S_state, action, reward, log_prob, value)
        F_terminal  : F(S_k) — terminal return
        """
        N = self.graph.num_nodes
        S: List[int] = []
        S_set: set = set()
        F_S: float = 0.0
        transitions = []

        for step in range(self.k):
            # Encode graph with seed-set context
            x = self._make_node_feats(S_set)
            h = self.encoder(x, self.edge_index)          # [N, hidden]
            h_G = h.mean(dim=0)                            # [hidden]
            comm_cov = self._comm_cov(S)                   # [C]

            # Value estimate V(S_t)
            value = self.critic(h_G.detach(), comm_cov.detach())

            # Action: masked softmax over un-selected nodes
            mask = torch.zeros(N, dtype=torch.bool, device=self.device)
            for v in S_set:
                mask[v] = True

            h_S = h[S].mean(0, keepdim=True).expand(N, -1) if S else torch.zeros(N, self.hidden_dim, device=self.device)
            comm_cov_exp = comm_cov.unsqueeze(0).expand(N, -1)

            logits = self.actor(h, h_S, comm_cov_exp)
            logits = logits.masked_fill(mask, float("-inf"))
            log_probs = F.log_softmax(logits, dim=0)
            probs = log_probs.exp()

            v = int(torch.multinomial(probs.clamp(min=0), 1).item())
            log_prob_v = log_probs[v]

            # Reward: ΔF(v|S) via MC
            mc_seed_val = ep_seed + step * N + v
            F_new, _ = run_mc(
                self.graph_data, self.communities_list, S + [v],
                num_simulations=self.mc_runs,
                seed=mc_seed_val,
                device=str(self.device),
            )
            reward = float(F_new) - F_S
            F_S    = float(F_new)

            transitions.append({
                "h": h.detach(),
                "S": list(S),
                "comm_cov": comm_cov.detach(),
                "action": v,
                "reward": reward,
                "log_prob": log_prob_v.detach(),
                "value": value.detach(),
            })

            S.append(v)
            S_set.add(v)

        return transitions, F_S

    # ── GAE advantage computation ─────────────────────────────────────────────

    def _compute_gae(self, transitions: List) -> Tuple[Tensor, Tensor]:
        """Generalised Advantage Estimation.

        Returns
        -------
        advantages : [k] tensor
        returns    : [k] tensor  (advantage + value)
        """
        k = len(transitions)
        values  = torch.stack([t["value"] for t in transitions])
        rewards = torch.tensor([t["reward"] for t in transitions], device=self.device)

        advantages = torch.zeros(k, device=self.device)
        gae = 0.0
        for t in reversed(range(k)):
            next_val = values[t + 1].item() if t + 1 < k else 0.0
            delta = rewards[t] + self.gamma * next_val - values[t].item()
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[t] = gae

        returns = advantages + values
        return advantages, returns

    # ── PPO update ────────────────────────────────────────────────────────────

    def _ppo_update(self, all_transitions: List) -> Tuple[float, float]:
        """PPO-clip update over collected rollouts.

        Returns (mean_actor_loss, mean_critic_loss).
        """
        N = self.graph.num_nodes
        total_actor_loss  = 0.0
        total_critic_loss = 0.0
        n_updates = 0

        # Compute GAE for each rollout and flatten
        flat_transitions = []
        for rollout in all_transitions:
            adv, ret = self._compute_gae(rollout)
            for t_idx, t in enumerate(rollout):
                flat_transitions.append({**t, "adv": adv[t_idx], "ret": ret[t_idx]})

        # Normalise advantages
        advs = torch.stack([t["adv"] for t in flat_transitions])
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        for ppo_ep in range(self.ppo_epochs):
            for t_idx, t in enumerate(flat_transitions):
                h       = t["h"].to(self.device)
                S       = t["S"]
                comm_cov = t["comm_cov"].to(self.device)
                action  = t["action"]
                old_lp  = t["log_prob"].to(self.device)
                ret     = t["ret"].to(self.device)
                adv     = advs[t_idx].to(self.device)

                # Re-encode with gradient
                x = self._make_node_feats(set(S))
                h_new = self.encoder(x, self.edge_index)
                h_G   = h_new.mean(0)

                # ── Actor loss ────────────────────────────────────────────────
                mask = torch.zeros(N, dtype=torch.bool, device=self.device)
                for v in S:
                    mask[v] = True
                mask[action] = False   # selected is valid in old state

                h_S = h_new[S].mean(0, keepdim=True).expand(N, -1) if S else torch.zeros(N, self.hidden_dim, device=self.device)
                cov_exp = comm_cov.unsqueeze(0).expand(N, -1)
                logits  = self.actor(h_new, h_S, cov_exp)
                logits  = logits.masked_fill(mask, float("-inf"))
                log_probs = F.log_softmax(logits, dim=0)
                new_lp    = log_probs[action]

                ratio      = torch.exp(new_lp - old_lp)
                surr1      = ratio * adv
                surr2      = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv
                actor_loss = -torch.min(surr1, surr2)

                # Entropy bonus (over un-selected nodes)
                entropy_loss = -self.entropy_coef * (
                    -(log_probs.exp() * log_probs).masked_fill(mask, 0.0).sum()
                )
                actor_loss_total = actor_loss + entropy_loss

                self.opt_actor.zero_grad()
                actor_loss_total.backward()
                nn.utils.clip_grad_norm_(
                    list(self.encoder.parameters()) + list(self.actor.parameters()), 0.5
                )
                self.opt_actor.step()

                # ── Critic loss ───────────────────────────────────────────────
                value_pred  = self.critic(h_G.detach(), comm_cov)
                critic_loss = F.mse_loss(value_pred, ret)

                self.opt_critic.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.opt_critic.step()

                total_actor_loss  += actor_loss_total.item()
                total_critic_loss += critic_loss.item()
                n_updates += 1

        n = max(1, n_updates)
        return total_actor_loss / n, total_critic_loss / n

    # ── Train ────────────────────────────────────────────────────────────────

    def train(self, epochs: int = 100, verbose: bool = True) -> None:
        """Train actor-critic with PPO.

        Each epoch: collect `rollouts_per_ep` rollouts, then PPO update.
        """
        if verbose:
            print(f"[PIANO] Training  epochs={epochs}  k={self.k}  "
                  f"mc_runs={self.mc_runs}  rollouts_per_ep={self.rollouts_per_ep}")

        for epoch in range(1, epochs + 1):
            all_rollouts = []
            F_vals = []
            for r in range(self.rollouts_per_ep):
                ep_seed = self.seed + epoch * 100 + r
                rollout, F_ep = self._rollout(ep_seed)
                all_rollouts.append(rollout)
                F_vals.append(F_ep)

            actor_loss, critic_loss = self._ppo_update(all_rollouts)

            if verbose and (epoch % 10 == 0 or epoch == 1):
                avg_F = sum(F_vals) / max(1, len(F_vals))
                print(f"  epoch {epoch:4d}/{epochs}  "
                      f"avg F(S)≈{avg_F:.4f}  "
                      f"L_actor={actor_loss:.4f}  L_critic={critic_loss:.4f}")

        if verbose:
            print("[PIANO] Training done.")

    # ── Infer ────────────────────────────────────────────────────────────────

    def infer(self, verbose: bool = True) -> List[int]:
        """Greedy inference (argmax policy, no sampling).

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
            print(f"[PIANO] Greedy inference  k={self.k}  N={N}")

        self.encoder.eval()
        self.actor.eval()

        with torch.no_grad():
            for step in range(self.k):
                x = self._make_node_feats(S_set)
                h = self.encoder(x, self.edge_index)

                mask = torch.zeros(N, dtype=torch.bool, device=self.device)
                for v in S_set:
                    mask[v] = True

                comm_cov = self._comm_cov(S)
                h_S = h[S].mean(0, keepdim=True).expand(N, -1) if S else torch.zeros(N, self.hidden_dim, device=self.device)
                cov_exp = comm_cov.unsqueeze(0).expand(N, -1)

                logits = self.actor(h, h_S, cov_exp)
                logits = logits.masked_fill(mask, float("-inf"))
                v = int(logits.argmax().item())

                F_new, _ = run_mc(
                    self.graph_data, self.communities_list, S + [v],
                    num_simulations=self.mc_runs,
                    seed=self.seed + step,
                    device=str(self.device),
                )
                delta_F = float(F_new) - F_S
                F_S     = float(F_new)

                S.append(v)
                S_set.add(v)

                if verbose:
                    print(f"  step {step+1:2d}/{self.k}  added v={v:5d}  "
                          f"ΔF≈{delta_F:.4f}  F(S)≈{F_S:.4f}")

        self.encoder.train()
        self.actor.train()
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
        train_epochs: int = 100,
        mc_runs_eval: int = 10_000,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """Train, infer, then evaluate. Returns evaluation metrics dict."""
        self.train(epochs=train_epochs, verbose=verbose)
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

    print("=== PIANO (Multi-Community) ===")
    model = PIANO(
        graph=data, communities=communities, k=4,
        hidden_dim=32, heads=2, mc_runs=80,
        rollouts_per_ep=2, ppo_epochs=2, device="cpu",
    )
    results = model.run(train_epochs=5, mc_runs_eval=500, verbose=True)
    print(f"\n  F(S)       = {results['F']:.4f}")
    print(f"  σ(S) total = {results['sigma_total']:.2f}")
    for c, sc in sorted(results["sigma_per_community"].items()):
        print(f"  σ_c={c}(S)  = {sc:.2f}")
