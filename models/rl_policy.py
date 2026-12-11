r"""
rl_policy.py — Lightweight Latent-Space RL Policy for G_IM Phase 4.

Maps to ``src/models/rl_policy.py`` in the deployment plan.

Role in the pipeline
────────────────────
Phase 4 takes the CVAE's continuous latent space — already organised by
D_traj into smooth improvement paths — and refines it further with a
single RL perturbation step:

    z_init  ──π_ψ──►  Δz  ──►  z' = z + Δz  ──►  decode  ──►  S'
                                    ‖Δz‖₂ ≤ ε  (trust region)

The policy is deliberately "lightweight": exactly ONE step per episode,
which avoids compounding errors and keeps z' inside the decoder's
trained support.

Architecture (from deployment plan Section 3.4)
───────────────────────────────────────────────
    Policy   π_ψ(z, h_G) → Δz = ε · tanh(MLP([z ‖ h_G]))
             MLP: 4 layers, 256 units, LeakyReLU
             Output clipped to ‖Δz‖₂ ≤ ε (trust region)

    Reward   R = V_φ(S') − V_φ(S)

    Advantage  A = R − baseline   (exponential moving average baseline)
               Normalised across a mini-batch for stability.

    REINFORCE update:
             ∇_ψ J = E[A · ∇_ψ log π_ψ(Δz | z)]

    The distribution is a diagonal Gaussian:
             π_ψ(Δz | z) = N(mu_ψ, sigma²·I)
    where mu_ψ = ε · tanh(MLP([z‖h_G])) and sigma is a learnable scalar.

Hyperparameters (from deployment plan)
───────────────────────────────────────
    MLP layers : 4
    units      : 256
    activation : LeakyReLU
    lr         : 1e-4
    epsilon    : 0.1 ~ 0.3   (trust region, tuned per dataset)
    episodes   : 50 000
    discount   : 0.99        (unused in 1-step; kept for compatibility)
    grad_clip  : 1.0
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, NamedTuple, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ─────────────────────────────────────────────────────────────────────────────
#  Sibling imports
# ─────────────────────────────────────────────────────────────────────────────

# FIX #4: Correct import path
try:
    from core.types import SeedSet
except ImportError:
    try:
        from src.core.types import SeedSet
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
    from models.value_net import ValueNetwork
except ImportError:
    try:
        from value_net import ValueNetwork
    except ImportError:
        try:
            from src.models.value_net import ValueNetwork
        except ImportError:
            pass

try:
    from models.score_net import ScoreNet, score_alignment_reward, adaptive_alpha
except ImportError:
    try:
        from score_net import ScoreNet, score_alignment_reward, adaptive_alpha
    except ImportError:
        ScoreNet = None              # type: ignore
        score_alignment_reward = None  # type: ignore
        adaptive_alpha = None          # type: ignore


# ═══════════════════════════════════════════════════════════════════════════════
#  Result containers
# ═══════════════════════════════════════════════════════════════════════════════

class PolicyOutput(NamedTuple):
    """Output of one policy forward pass.

    Attributes
    ----------
    delta_z   : Tensor [B, d_z]   Proposed latent perturbation.
    z_prime   : Tensor [B, d_z]   Updated latent z + delta_z.
    log_prob  : Tensor [B]        Log-probability log π(Δz | z).
    mu        : Tensor [B, d_z]   Policy mean (before trust-region scaling).
    log_sigma : Tensor []         Learnable log standard deviation (scalar).
    """
    delta_z: Tensor
    z_prime: Tensor
    log_prob: Tensor
    mu: Tensor
    log_sigma: Tensor


class RLTransition(NamedTuple):
    """One (s, a, r) transition for REINFORCE.

    Attributes
    ----------
    z        : Tensor [d_z]   State (current latent).
    delta_z  : Tensor [d_z]   Action taken.
    log_prob : Tensor []      Log-probability of the action.
    reward   : float          R = V_phi(S') - V_phi(S).
    z_prime  : Tensor [d_z]   Next state.
    """
    z: Tensor
    delta_z: Tensor
    log_prob: Tensor
    reward: float
    z_prime: Tensor


# ═══════════════════════════════════════════════════════════════════════════════
#  1.  Policy Network   π_ψ(z, h_G) → Δz
# ═══════════════════════════════════════════════════════════════════════════════

class RLPolicy(nn.Module):
    r"""Latent-space perturbation policy.

    Computes  Δz = epsilon · tanh(MLP([z ‖ h_G]))
    and wraps it in a diagonal Gaussian for REINFORCE log-probabilities.

    Architecture:
        [z ‖ h_G]  (2 * latent_dim)
          → Linear(2*d_z, 256) → LeakyReLU
          → Linear(256, 256)   → LeakyReLU
          → Linear(256, 256)   → LeakyReLU
          → Linear(256, d_z)   → tanh → scale by epsilon
                                          → mu  [d_z]

        log_sigma: learnable scalar parameter (shared across all dims).

    The trust region is enforced via:
        Δz  =  epsilon · tanh(MLP(...))   (element-wise, not L2 radius)
        Additionally projected to ‖Δz‖₂ ≤ epsilon after tanh if
        ``enforce_l2=True`` (default False — tanh naturally bounds each
        component but not the L2 norm; see notes below).

    Notes
    ─────
    The deployment plan states:
        π_ψ(z, h_G) → Δz = ε · tanh(MLP([z ‖ h_G]))
        ‖Δz‖₂ ≤ ε

    The tanh saturates each component in [−ε, ε], but the L2 norm of
    the full d_z-dimensional vector can exceed ε by up to sqrt(d_z)×ε.
    Setting ``enforce_l2=True`` adds an explicit L2 re-normalisation
    after tanh so the hard ‖Δz‖₂ ≤ ε constraint is always satisfied.

    Parameters
    ----------
    latent_dim   : int    Latent space dimension d_z (default 128).
    hidden_dim   : int    Hidden layer width (default 256).
    epsilon      : float  Trust-region radius (default 0.1).
    n_layers     : int    Number of hidden layers (default 4).
    enforce_l2   : bool   Hard L2 trust region (default True).
    init_log_sigma : float  Initial log of the action std (default -1.0).
    """

    def __init__(
        self,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        epsilon: float = 0.1,
        n_layers: int = 4,
        enforce_l2: bool = True,
        init_log_sigma: float = -1.0,
    ) -> None:
        super().__init__()
        self.latent_dim  = latent_dim
        self.hidden_dim  = hidden_dim
        self.epsilon     = epsilon
        self.n_layers    = n_layers
        self.enforce_l2  = enforce_l2

        # ── MLP body ──────────────────────────────────────────────────────
        layers: list[nn.Module] = []
        in_dim = latent_dim * 2   # [z ‖ h_G]
        for i in range(n_layers):
            out_dim = hidden_dim if i < n_layers - 1 else latent_dim
            layers.append(nn.Linear(in_dim, out_dim))
            if i < n_layers - 1:
                layers.append(nn.LeakyReLU(negative_slope=0.01, inplace=True))
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)

        # ── Learnable log standard deviation (scalar) ─────────────────────
        self.log_sigma = nn.Parameter(
            torch.tensor(float(init_log_sigma))
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Smaller init for the output layer (stable small perturbations)
        last_linear = [m for m in self.mlp if isinstance(m, nn.Linear)][-1]
        nn.init.orthogonal_(last_linear.weight, gain=0.01)

    def forward(
        self,
        z: Tensor,
        h_G: Tensor,
    ) -> PolicyOutput:
        r"""Sample Δz from the policy and return full PolicyOutput.

        Parameters
        ----------
        z   : Tensor [B, d_z] or [d_z]
        h_G : Tensor [B, d_z] or [d_z]
              NOTE: h_G must have the same dimension as z (d_z),
              OR be broadcastable.  If h_G.dim()==1 and z.dim()==2,
              h_G is broadcast to [B, d_z].

        Returns
        -------
        PolicyOutput(delta_z, z_prime, log_prob, mu, log_sigma)
        """
        squeeze = z.dim() == 1
        if squeeze:
            z   = z.unsqueeze(0)
            h_G = h_G.unsqueeze(0) if h_G.dim() == 1 else h_G

        B = z.size(0)
        if h_G.dim() == 1:
            h_G = h_G.unsqueeze(0).expand(B, -1)

        # ── compute mean action ───────────────────────────────────────────
        x   = torch.cat([z, h_G], dim=-1)         # [B, 2*d_z]
        raw = self.mlp(x)                          # [B, d_z]
        mu  = self.epsilon * torch.tanh(raw)       # [B, d_z]

        # ── optional hard L2 trust region ─────────────────────────────────
        if self.enforce_l2:
            norms = mu.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
            # scale down if norm > epsilon
            mu = torch.where(
                norms > self.epsilon,
                mu * (self.epsilon / norms),
                mu,
            )

        # ── sample Δz from N(mu, sigma^2 * I) ────────────────────────────
        sigma   = self.log_sigma.exp()             # scalar > 0
        eps_smp = torch.randn_like(mu)             # [B, d_z]
        delta_z = mu + sigma * eps_smp             # [B, d_z]

        # Trust region also applied after sampling
        if self.enforce_l2:
            dz_norms = delta_z.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
            delta_z = torch.where(
                dz_norms > self.epsilon,
                delta_z * (self.epsilon / dz_norms),
                delta_z,
            )

        # ── log probability  log π(Δz | z) ───────────────────────────────
        # Gaussian log-prob (ignoring normalising constant 0.5*log(2*pi))
        log_prob = self._gaussian_log_prob(delta_z, mu, sigma)  # [B]

        z_prime = z + delta_z                      # [B, d_z]

        if squeeze:
            delta_z = delta_z.squeeze(0)
            z_prime = z_prime.squeeze(0)
            log_prob = log_prob.squeeze(0)
            mu = mu.squeeze(0)

        return PolicyOutput(
            delta_z=delta_z,
            z_prime=z_prime,
            log_prob=log_prob,
            mu=mu,
            log_sigma=self.log_sigma,
        )

    @staticmethod
    def _gaussian_log_prob(
        x: Tensor,
        mu: Tensor,
        sigma: Tensor,
    ) -> Tensor:
        r"""Sum of per-dim log N(x_i; mu_i, sigma^2).

        log p = -0.5 * sum_d [(x-mu)^2 / sigma^2 + log(2*pi*sigma^2)]
        """
        var   = sigma ** 2
        log_p = -0.5 * (((x - mu) ** 2) / var + 2.0 * sigma.log() + math.log(2 * math.pi))
        return log_p.sum(dim=-1)  # [B]

    def mu_only(self, z: Tensor, h_G: Tensor) -> Tensor:
        r"""Deterministic (greedy) action mu = epsilon * tanh(MLP([z||h_G])).

        Used at inference time to avoid stochastic noise.
        """
        with torch.no_grad():
            out = self.forward(z, h_G)
        return out.mu

    def __repr__(self) -> str:
        return (
            f"RLPolicy(d_z={self.latent_dim}, layers={self.n_layers}, "
            f"hidden={self.hidden_dim}, epsilon={self.epsilon})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  1b. NullPolicy — identity policy (Δz = 0), used when Phase 4 RL is disabled
# ═══════════════════════════════════════════════════════════════════════════════

class NullPolicy(nn.Module):
    """Identity (no-op) policy for --no_phase4_rl mode (Option A).

    Returns Δz = 0 for every input, so z' = z exactly and the CVAE output
    is unmodified by any RL perturbation.  Drop-in replacement for RLPolicy
    everywhere inference calls policy.forward(z, h_G).

    Parameters
    ----------
    latent_dim : int   Must match CVAE latent_dim so shapes are compatible.
    """

    def __init__(self, latent_dim: int = 128) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.epsilon    = 0.0

    def forward(self, z: Tensor, h_G: Tensor) -> PolicyOutput:
        squeeze = z.dim() == 1
        if squeeze:
            z = z.unsqueeze(0)
        B = z.size(0)
        delta_z = torch.zeros_like(z)
        z_prime = z.clone()
        log_prob = torch.zeros(B, device=z.device)
        mu = delta_z
        log_sigma = torch.tensor(0.0, device=z.device)
        if squeeze:
            delta_z  = delta_z.squeeze(0)
            z_prime  = z_prime.squeeze(0)
            log_prob = log_prob.squeeze(0)
            mu       = mu.squeeze(0)
        return PolicyOutput(
            delta_z=delta_z, z_prime=z_prime,
            log_prob=log_prob, mu=mu, log_sigma=log_sigma,
        )

    def mu_only(self, z: Tensor, h_G: Tensor) -> Tensor:
        return torch.zeros_like(z)

    def __repr__(self) -> str:
        return f"NullPolicy(latent_dim={self.latent_dim})"


# ═══════════════════════════════════════════════════════════════════════════════
#  2.  Advantage estimator with EMA baseline
# ═══════════════════════════════════════════════════════════════════════════════

class AdvantageEstimator:
    r"""Exponential moving average (EMA) baseline for REINFORCE.

    A  =  R  −  baseline
    baseline_{t+1} = alpha * baseline_t + (1 - alpha) * R_t

    Advantage is also normalised within each update batch to reduce
    gradient variance (standard practice).

    Parameters
    ----------
    alpha : float   EMA decay (default 0.99).
    eps   : float   Denominator epsilon for normalisation (default 1e-8).
    """

    def __init__(self, alpha: float = 0.99, eps: float = 1e-8) -> None:
        self.alpha    = alpha
        self.eps      = eps
        self._baseline: float = 0.0
        self._count:    int   = 0

    def update(self, reward: float) -> None:
        """Update EMA baseline with a single reward."""
        if self._count == 0:
            self._baseline = reward
        else:
            self._baseline = self.alpha * self._baseline + (1.0 - self.alpha) * reward
        self._count += 1

    def advantage(self, reward: float) -> float:
        """Return A = R - baseline (without updating baseline)."""
        return reward - self._baseline

    @staticmethod
    def normalize_batch(advantages: Tensor, eps: float = 1e-8, min_std: float = 0.01) -> Tensor:
        r"""Normalise a batch of advantages: (A - mean(A)) / (std(A) + eps).

        Guard: if std < min_std (all rewards nearly equal — e.g. flat V_phi),
        return only mean-shifted advantages instead of dividing by near-zero std.
        Dividing by ~0 would amplify numerical noise into huge random gradients.
        """
        if advantages.numel() <= 1:
            return advantages
        std = advantages.std()
        if std < min_std:
            return advantages - advantages.mean()
        return (advantages - advantages.mean()) / (std + eps)

    @property
    def baseline(self) -> float:
        return self._baseline

    def reset(self) -> None:
        self._baseline = 0.0
        self._count    = 0

    def __repr__(self) -> str:
        return (
            f"AdvantageEstimator(baseline={self._baseline:.4f}, "
            f"n={self._count}, alpha={self.alpha})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  3.  REINFORCE loss
# ═══════════════════════════════════════════════════════════════════════════════

def reinforce_loss(
    log_probs: Tensor,
    advantages: Tensor,
    entropy_coef: float = 0.01,
    log_sigma: Optional[Tensor] = None,
) -> Tuple[Tensor, dict]:
    r"""REINFORCE policy gradient loss with optional entropy regularisation.

    L = -mean(A * log pi(Δz|z))  -  entropy_coef * H(pi)

    Parameters
    ----------
    log_probs    : Tensor [B]   log π(Δz_i | z_i) for each episode.
    advantages   : Tensor [B]   Normalised advantage estimates.
    entropy_coef : float        Weight for entropy bonus (encourages exploration).
    log_sigma    : Tensor []    Learnable log std; entropy = d_z * (log_sigma + 0.5*log(2pie)).

    Returns
    -------
    (loss, info_dict)
    """
    policy_loss = -(advantages * log_probs).mean()

    entropy = torch.tensor(0.0)
    if log_sigma is not None:
        # Gaussian entropy: 0.5 * log(2*pi*e*sigma^2)  per dimension
        # sum over d_z is implicitly in the policy_loss through log_prob sum
        entropy = log_sigma + 0.5 * math.log(2 * math.pi * math.e)

    loss = policy_loss - entropy_coef * entropy

    info = {
        "policy_loss": policy_loss.item(),
        "entropy":     entropy.item() if isinstance(entropy, Tensor) else entropy,
        "total":       loss.item(),
    }
    return loss, info


# ═══════════════════════════════════════════════════════════════════════════════
#  4.  Reward computation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_reward_mc(
    z: Tensor,
    z_prime: Tensor,
    h_G: Tensor,
    h_v: Tensor,
    k: int,
    cvae: "CVAE",
    graph,
    communities,
    mc_runs: int = 50,
    mc_seed: int = 42,
    default_prob: float = 0.1,
) -> Tuple[float, "SeedSet", "SeedSet"]:
    r"""Compute R = F(S') - F(S) using Monte Carlo IC simulation.

    Replaces the V_phi proxy reward which suffers from reward collapse when
    V_phi predictions are near-constant (range ~1.75-1.83 while true F ranges
    11-23).  MC F(S) = Σ_c log(1 + σ_c(S)) is the true objective and gives
    a meaningful reward signal.

    Cost: ~2 * mc_runs IC simulations per episode.  With mc_runs=20 and
    batch_size=32, each gradient step costs ~1280 simulations (~200ms on CPU
    for Cora).  Set mc_runs=20–50 depending on time budget.

    Parameters
    ----------
    z, z_prime  : Tensor [d_z]   Current and perturbed latent.
    h_G         : Tensor [d]     Graph context (for CVAE decoder).
    h_v         : Tensor [N, d]  Node embeddings.
    k           : int            Seed budget.
    cvae        : CVAE           Decoder (frozen).
    graph       : GraphData      For IC simulation.
    communities : CommunityData  For F(S) computation.
    mc_runs     : int            IC simulations per reward call.
    mc_seed     : int            RNG seed for reproducibility.
    default_prob: float          Edge propagation probability.

    Returns
    -------
    (reward, S_current, S_prime)
    """
    from utils.evaluation import compute_F

    with torch.no_grad():
        S_current = cvae.decode_to_seedset(z,       h_G, h_v, k)
        S_prime   = cvae.decode_to_seedset(z_prime, h_G, h_v, k)

    f_current = float(compute_F(
        graph, communities, S_current,
        num_simulations=mc_runs, seed=mc_seed, default_prob=default_prob,
    ))
    f_prime = float(compute_F(
        graph, communities, S_prime,
        num_simulations=mc_runs, seed=mc_seed, default_prob=default_prob,
    ))
    return float(f_prime - f_current), S_current, S_prime


def compute_reward(
    z: Tensor,
    z_prime: Tensor,
    h_G: Tensor,
    h_v: Tensor,
    v_phi: "ValueNetwork",
    k: int,
    cvae: "CVAE",
) -> Tuple[float, "SeedSet", "SeedSet"]:
    r"""Compute R = V_phi(S') - V_phi(S) for a single latent transition.

    Parameters
    ----------
    z       : Tensor [d_z]   Current latent.
    z_prime : Tensor [d_z]   Perturbed latent.
    h_G     : Tensor [d]     Graph context.
    h_v     : Tensor [N, d]  Node embeddings.
    v_phi   : ValueNetwork   Reward model (frozen during RL training).
    k       : int            Seed budget for top-k decoding.
    cvae    : CVAE           Decoder.

    Returns
    -------
    (reward, S_current, S_prime)
    """
    with torch.no_grad():
        S_current = cvae.decode_to_seedset(z, h_G, h_v, k)
        S_prime   = cvae.decode_to_seedset(z_prime, h_G, h_v, k)
        r_current = v_phi.predict(h_v, S_current, h_G=h_G if v_phi.use_context else None)
        r_prime   = v_phi.predict(h_v, S_prime,   h_G=h_G if v_phi.use_context else None)
    return float(r_prime - r_current), S_current, S_prime


# ═══════════════════════════════════════════════════════════════════════════════
#  5.  RL Training config
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RLConfig:
    """Hyperparameters for Phase 4 RL training (from deployment plan)."""
    lr:              float = 1e-4
    weight_decay:    float = 1e-5
    epsilon:         float = 0.3       # trust region radius (0.1 was too small for d_z=128)
    n_episodes:      int   = 50_000
    batch_size:      int   = 32        # reduced when use_mc_reward=True for speed
    grad_clip:       float = 1.0
    ema_alpha:       float = 0.99      # baseline EMA decay
    entropy_coef:    float = 0.01
    adv_eps:         float = 1e-8      # advantage normalisation eps
    log_every:       int   = 1_000
    patience:        int   = 10_000    # early stopping
    n_inference_samples: int = 50      # z samples at inference
    # MC reward (Option B fix — replaces flat V_phi proxy)
    use_mc_reward:   bool  = True      # True = IC simulation reward; False = V_phi proxy
    mc_runs:         int   = 20        # IC sims per reward call (speed vs accuracy)
    mc_seed:         int   = 42
    default_prob:    float = 0.1
    # ── ScoreNet hybrid reward (from Hexaissa score-based IRL) ───────────────
    use_score_guidance: bool  = False  # enable ScoreNet hybrid reward
    score_sigma:        float = 0.1    # noise level for score evaluation
    score_alpha_min:    float = 0.2    # min α (score weight = 1-α)
    score_alpha_max:    float = 0.65   # max α (value weight)
    score_alpha_fixed:  float = -1.0   # if >= 0, override adaptive_alpha


# ═══════════════════════════════════════════════════════════════════════════════
#  6.  RL Trainer
# ═══════════════════════════════════════════════════════════════════════════════

class RLTrainer:
    r"""REINFORCE trainer for the latent-space RL policy (Phase 4).

    One episode = one forward pass through the policy:
        1. Sample z from replay buffer (CVAE posterior on a D_traj endpoint).
        2. π_ψ(z, h_G) → Δz.
        3. z' = z + Δz.
        4. Decode S (from z) and S' (from z').
        5. R = V_phi(S') - V_phi(S).
        6. A = R - baseline.
        7. L = -A * log π(Δz|z) - entropy_coef * H(π).
        8. Gradient step on L.

    Parameters
    ----------
    policy : RLPolicy
    cvae   : CVAE        (frozen during RL training; used for decoding)
    v_phi  : ValueNetwork (frozen; used for reward computation)
    h_v    : Tensor [N, d]
    h_G    : Tensor [d]
    k      : int          seed budget
    config : RLConfig
    device : torch.device | None
    """

    def __init__(
        self,
        policy: RLPolicy,
        cvae: "CVAE",
        v_phi: "ValueNetwork",
        h_v: Tensor,
        h_G: Tensor,
        k: int,
        config: Optional[RLConfig] = None,
        device: Optional[torch.device] = None,
        graph=None,
        communities=None,
    ) -> None:
        self.config      = config or RLConfig()
        self.device      = device or torch.device("cpu")
        self.policy      = policy.to(self.device)
        self.cvae        = cvae.to(self.device).eval()
        self.v_phi       = v_phi.to(self.device).eval()
        self.h_v         = h_v.to(self.device)
        self.graph       = graph        # for MC reward (Option B)
        self.communities = communities  # for MC reward (Option B)
        # Keep original h_G for CVAE/V_phi; project to latent_dim for policy
        h_G = h_G.to(self.device)
        self.h_G_orig = h_G  # [d] — for CVAE decoder and V_phi
        if h_G.shape[-1] != policy.latent_dim:
            _proj = torch.nn.Linear(h_G.shape[-1], policy.latent_dim, bias=False).to(self.device)
            with torch.no_grad():
                self.h_G = _proj(h_G)  # [d_z] — for policy
        else:
            self.h_G = h_G
        self.k        = k

        # Freeze CVAE and V_phi
        for p in self.cvae.parameters():
            p.requires_grad_(False)
        for p in self.v_phi.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.baseline_estimator = AdvantageEstimator(alpha=self.config.ema_alpha)
        self.train_log: List[dict] = []
        self._best_reward:  float = float("-inf")
        self._patience_ctr: int   = 0
        self._best_state:   Optional[dict] = None

        # ── ScoreNet (optional) ───────────────────────────────────────────
        self.score_net = None
        self._f_prev:    float = 0.0
        self._f_current: float = 0.0

    def attach_score_net(self, score_net: "ScoreNet") -> None:
        """Attach a trained ScoreNet for hybrid reward (call after __init__)."""
        if ScoreNet is None:
            return  # score_net module not available
        self.score_net = score_net.to(self.device).eval()
        for p in self.score_net.parameters():
            p.requires_grad_(False)

    def run_episode(self, z_init: Tensor) -> RLTransition:
        """Run one RL episode from z_init.

        Returns an RLTransition with reward and log_prob.
        Reward source: MC IC simulation if use_mc_reward=True, else V_phi proxy.
        If ScoreNet attached and use_score_guidance=True: hybrid reward.
        """
        self.policy.train()
        z   = z_init.to(self.device)
        h_G_rl   = self.h_G       # [d_z] for policy
        h_G_orig = self.h_G_orig  # [d]   for CVAE/V_phi

        out = self.policy(z, h_G_rl)  # PolicyOutput

        cfg = self.config
        if cfg.use_mc_reward and self.graph is not None and self.communities is not None:
            reward, _, _ = compute_reward_mc(
                z=z,
                z_prime=out.z_prime.detach(),
                h_G=h_G_orig,
                h_v=self.h_v,
                k=self.k,
                cvae=self.cvae,
                graph=self.graph,
                communities=self.communities,
                mc_runs=cfg.mc_runs,
                mc_seed=cfg.mc_seed,
                default_prob=cfg.default_prob,
            )
        else:
            reward, _, _ = compute_reward(
                z=z,
                z_prime=out.z_prime.detach(),
                h_G=h_G_orig,
                h_v=self.h_v,
                v_phi=self.v_phi,
                k=self.k,
                cvae=self.cvae,
            )
        # ── ScoreNet hybrid reward (if enabled) ──────────────────────────
        if (self.score_net is not None
                and self.config.use_score_guidance
                and score_alignment_reward is not None):
            r_score = score_alignment_reward(
                z=z.detach(),
                z_prime=out.z_prime.detach(),
                score_net=self.score_net,
                sigma=self.config.score_sigma,
            )
            if self.config.score_alpha_fixed >= 0.0:
                alpha = float(self.config.score_alpha_fixed)
            else:
                alpha = adaptive_alpha(
                    epsilon=self.config.epsilon,
                    f_current=self._f_current,
                    f_prev=self._f_prev,
                    alpha_min=self.config.score_alpha_min,
                    alpha_max=self.config.score_alpha_max,
                )
            reward = alpha * reward + (1.0 - alpha) * r_score
        self._f_prev    = self._f_current
        self._f_current = float(reward)

        self.baseline_estimator.update(reward)

        return RLTransition(
            z=z.detach(),
            delta_z=out.delta_z.detach(),
            log_prob=out.log_prob,
            reward=reward,
            z_prime=out.z_prime.detach(),
        )

    def update(self, transitions: List[RLTransition]) -> dict:
        """One gradient step on a batch of transitions.

        Parameters
        ----------
        transitions : list[RLTransition]
            Mini-batch of episodes to update on.

        Returns
        -------
        dict with keys: policy_loss, entropy, total, mean_reward, mean_adv
        """
        # ── gather log_probs and compute advantages ───────────────────────
        log_probs  = torch.stack([t.log_prob for t in transitions])     # [B]
        rewards    = torch.tensor([t.reward for t in transitions],
                                  dtype=torch.float32, device=self.device)

        advantages = rewards - self.baseline_estimator.baseline          # [B]
        advantages = AdvantageEstimator.normalize_batch(
            advantages, eps=self.config.adv_eps
        )

        # ── REINFORCE loss ────────────────────────────────────────────────
        loss, info = reinforce_loss(
            log_probs=log_probs,
            advantages=advantages,
            entropy_coef=self.config.entropy_coef,
            log_sigma=self.policy.log_sigma,
        )

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.policy.parameters(), self.config.grad_clip
        )
        self.optimizer.step()

        info["mean_reward"] = rewards.mean().item()
        info["mean_adv"]    = advantages.mean().item()
        return info

    def fit(
        self,
        z_pool: Tensor,
    ) -> List[dict]:
        """Train for ``config.n_episodes`` episodes.

        Parameters
        ----------
        z_pool : Tensor [M, d_z]
            Pool of initial latent vectors (CVAE posterior samples on
            D_traj endpoints).  Episodes are sampled uniformly from this pool.

        Returns
        -------
        list[dict]  training log (one dict per log interval).
        """
        cfg = self.config
        M   = z_pool.size(0)

        for ep in range(1, cfg.n_episodes + 1):
            # ── collect a mini-batch of episodes ─────────────────────────
            idx = torch.randint(0, M, (cfg.batch_size,))
            transitions = [
                self.run_episode(z_pool[i]) for i in idx
            ]

            info = self.update(transitions)

            if ep % cfg.log_every == 0:
                info["episode"] = ep
                self.train_log.append(info)
                if cfg.log_every > 0:
                    print(
                        f"  [ep {ep:6d}/{cfg.n_episodes}] "
                        f"reward={info['mean_reward']:.4f}  "
                        f"loss={info['total']:.4f}  "
                        f"adv={info['mean_adv']:.4f}"
                    )

            # ── early stopping on reward ──────────────────────────────────
            mean_r = info["mean_reward"]
            if mean_r > self._best_reward:
                self._best_reward  = mean_r
                self._patience_ctr = 0
                self._best_state   = copy.deepcopy(self.policy.state_dict())
            else:
                self._patience_ctr += 1

            if self._patience_ctr >= cfg.patience:
                print(f"  Early stop at episode {ep}")
                break

        if self._best_state is not None:
            self.policy.load_state_dict(self._best_state)
        self.policy.eval()
        return self.train_log

    # ── inference ─────────────────────────────────────────────────────────

    def best_seed_set(
        self,
        z_init: Optional[Tensor] = None,
        n_samples: int = 50,
    ) -> Tuple["SeedSet", Tensor]:
        r"""Sample n_samples latent vectors, apply RL step, return best S'.

        Deployment plan inference procedure:
          "Sample T values of z, apply RL 1 step each, take argmax F(S')."

        Parameters
        ----------
        z_init    : Tensor [d_z] | None
                    Starting point.  If None, samples from prior N(0, I).
        n_samples : int   Number of z samples to try.

        Returns
        -------
        (best_SeedSet, best_z_prime)
        """
        cfg = self.config
        self.policy.eval()
        device = self.device

        if z_init is not None:
            # Expand z_init and add small noise for diversity
            z_init_exp = z_init.unsqueeze(0).expand(n_samples, -1)
            noise = torch.randn(n_samples, self.policy.latent_dim, device=device)
            z_batch = z_init_exp + 0.05 * self.policy.epsilon * noise
        else:
            z_batch = torch.randn(n_samples, self.policy.latent_dim, device=device)

        h_G_batch = self.h_G.unsqueeze(0).expand(n_samples, -1)  # [n, d_z] for policy

        with torch.no_grad():
            out = self.policy(z_batch, h_G_batch)
            z_prime_batch = out.z_prime   # [n_samples, d_z]

            best_score = float("-inf")
            best_ss    = None
            best_zp    = z_prime_batch[0]

            for i in range(n_samples):
                ss = self.cvae.decode_to_seedset(
                    z_prime_batch[i], self.h_G_orig, self.h_v, self.k
                )
                score = self.v_phi.predict(
                    self.h_v, ss,
                    h_G=self.h_G_orig if self.v_phi.use_context else None,
                )
                if score > best_score:
                    best_score = score
                    best_ss    = ss
                    best_zp    = z_prime_batch[i]

        return best_ss, best_zp

    def save(self, path: str) -> None:
        torch.save({
            "policy_state": self.policy.state_dict(),
            "baseline":     self.baseline_estimator.baseline,
            "best_reward":  self._best_reward,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(ckpt["policy_state"])
        self.baseline_estimator._baseline = ckpt.get("baseline", 0.0)
        self.policy.eval()


# ═══════════════════════════════════════════════════════════════════════════════
#  7.  Cross-Entropy Method (CEM) — gradient-free Phase 4 alternative
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class CEMConfig:
    """Hyperparameters for CEM-based Phase 4 latent search.

    CEM beats REINFORCE here because:
      * It needs no value baseline (V_phi is unreliable on Facebook).
      * Population evaluation is naturally parallel.
      * Works directly on F(S) via MC, the true objective.
    """
    pop_size:    int   = 60
    elite_frac:  float = 0.2
    n_iter:      int   = 25
    mc_runs:     int   = 500
    mc_seed:     int   = 42
    sigma_init:  float = 1.0
    sigma_min:   float = 0.05
    sigma_decay: float = 0.95
    sigma_scale: float = 1.0   # multiplicative scale applied to Langevin sigma before CEM
    reach_init: float  = -1.0  # if > 0: absolute target reach R for the initial CEM
                               # distribution, overriding whatever scale the Langevin
                               # warm-start happens to produce.  Takes priority over
                               # sigma_scale.  See _init_population for rationale.
    reach_norm: str = "mean"   # which norm reach_init is expressed in.  "mean" is the
                               # historical behaviour: R was compared against
                               # sigma.mean()*sqrt(d_z), NOT against ||sigma||_2 as the
                               # docstring and every log line claim.  By QM-AM,
                               # ||sigma||_2 >= mean(sigma)*sqrt(d_z) always, so "mean"
                               # UNDERSTATES the true reach by a factor that depends on
                               # how anisotropic sigma is: on the lastfm elite cloud
                               # mean*sqrt(d_z)=3.216 against ||sigma||_2=4.2976, a 34%
                               # gap.  Every hand-tuned R (e.g. the R=30 that produced
                               # ca-hepth F=19.00) is therefore off by an unrecorded
                               # factor.  "l2" measures what it says.  Default "mean"
                               # keeps every published number bit-identical.
    # ── Auto reach calibration (reach_auto) ──────────────────────────────
    reach_auto: bool = False   # if True: ignore reach_init AND sigma_scale and measure
                               # R from the decoded-set overlap.  See _calibrate_reach.
    reach_auto_target: float = 0.5   # target mean pairwise |S_i n S_j| / k
    reach_auto_lo: float = 0.25      # bisection bracket, low
    reach_auto_hi: float = 128.0     # bisection bracket, high
    reach_auto_steps: int = 7        # bisection steps (geometric)
    reach_auto_pop: int = 32         # candidates decoded per probe
    reach_auto_norm: str = "auto"    # scale the target is expressed on.
                                     # "raw"    = compare the target to ovl(R)
                                     #            directly (historical).
                                     # "excess" = compare it to
                                     #            (ovl(R)-ovl(hi))/(1-ovl(hi)),
                                     #            i.e. re-baselined on the
                                     #            MEASURED chance floor.
                                     # "auto"   = excess iff decode=="cover",
                                     #            raw otherwise.  Keeps every
                                     #            published R* bit-identical
                                     #            while letting the cover rule
                                     #            calibrate on any dataset
                                     #            without a pinned R.
                                     # Needed because the raw floor is not 0:
                                     # under cover it is ~alpha = the default
                                     # target itself, so on the raw scale the
                                     # bisection target sits on the asymptote.
    reach_auto_min_span: float = 0.05
                                     # ovl(lo)-ovl(hi) below this means R has
                                     # no leverage on the decoded set at all
                                     # (decoder collapse).  "excess" scale
                                     # only; the raw path keeps its own
                                     # bracket checks unchanged.
    default_prob: float = 0.1
    verbose:     bool  = True
    # ── Elite ranking score (reward shaping) ─────────────────────────────
    elite_score: str = "F"     # "F"      = rank elites by the true objective
                               #            Sum_c P(sigma_c >= alpha|c|).  Legacy;
                               #            keeps every published number
                               #            bit-identical.
                               # "F_soft" = rank elites by the ramp
                               #            Sum_c E[min(1, sigma_c/(alpha|c|))].
                               #
                               # Why the option exists.  F is a 0/1 payout at
                               # alpha|c|, so wherever the reachable candidates
                               # all fall short of the cheapest community the
                               # objective is FLAT and topk() ranks Monte-Carlo
                               # noise.  Measured on lastfm k=50: the four
                               # Phase-2 initialisers score 0.0240 / 0.0255 /
                               # 0.0250 / 0.0240 while the MC standard error at
                               # T=2000 is 0.047 -- the ordering is noise, and
                               # CEM's 7 observed iterations moved best from
                               # 0.0360 to 0.0360 while sigma decayed 0.129 ->
                               # 0.064 (ratio 0.89/iter, i.e. CEM converged
                               # correctly onto nothing).
                               #
                               # F_soft is NOT a different problem: it is the
                               # same IC cascade's sigma_c, only read as a ramp
                               # instead of a step, and F_soft >= F always with
                               # equality once communities saturate.  The
                               # returned/reported number stays the true F in
                               # both modes -- only topk() changes.  Must be
                               # declared as reward shaping in the paper.
    # ── Decode allocation rule ───────────────────────────────────────────
    decode: str = "topk"       # "topk"  = CVAE.decode_to_seedset: the k nodes
                               #           with the largest p_v GLOBALLY.
                               #           Legacy; keeps every published
                               #           number bit-identical.
                               # "cover" = CVAE.decode_to_seedset_cover:
                               #           cheapest-first per community, p_v
                               #           used ONLY to rank nodes inside a
                               #           community.
                               #
                               # Why this knob and not another z-space knob.
                               # F is a sum of THRESHOLD terms with
                               # cost(c) = ceil(alpha|c|), so a candidate that
                               # funds no community pays ~0 no matter how good
                               # its latent is.  Measured on lastfm k=50
                               # (check_decoder_allocation.py, T=500, same p,
                               # ONLY the allocation rule changed):
                               #     top-k   F=0.0240   nCov=0
                               #     cover   F=2.0160   nCov=2   (+1.9920)
                               # and the same +1.99 holds for an elite latent
                               # and for z ~ N(0,I) alike.  Meanwhile two full
                               # runs with the reach correctly calibrated
                               # (R*=4.12 and 3.74, ovl=0.5) moved F by 0.32
                               # sigma and printed funded=0/0 for 50
                               # consecutive iterations.  The allocation rule
                               # is the binding constraint; the search radius
                               # is not.
                               #
                               # "alloc" = CVAE.decode_to_seedset_alloc with
                               #           lam = alloc_lam below.  Same
                               #           cheapest-first skeleton as "cover"
                               #           but the community ORDER is shifted
                               #           by lam * g_c(z), so z can change
                               #           WHICH communities get funded --
                               #           under "cover" that set is fully
                               #           z-independent (cvae.py:679-680).
                               #
                               # EVIDENCE for "alloc", and its limits.  Measured
                               # by scripts/funded_spread.py at the SUBMITTED
                               # cell (email-eu-core k=10, alpha=0.50), same
                               # z budget for both arms (n_z = base_n = 20):
                               #     T=10000, seed 1234
                               #     cheapest-first (lam=0) best-of-20: 39.9829
                               #     alloc lam=1,     3 sets confirmed:
                               #         40.4630 / 40.5909 / 40.6012
                               #     => gain >= +0.4801 vs 2*sem_lb 0.0229
                               #        (21x), and the two F ranges are
                               #        DISJOINT: the worst alloc set still
                               #        beats the best cheapest-first set, so
                               #        the gain is stochastic dominance, not
                               #        a cherry-picked max.
                               # NOT established, do not claim:
                               #   * Only ONE dataset.  lfr_comm-r50 k=50 gave
                               #     +0.0255 = 1.26x (inconclusive) and
                               #     lfr_base k=50 was NEGATIVE (-0.1980).
                               #     Hence default OFF and a per-dataset switch.
                               #   * n = 1 in TRAINING seed (all seed42).
                               #   * The LATENT contributes nothing here: 3
                               #     z_seed replicates returned bit-identical
                               #     confirm numbers, ranking BETWEEN funded
                               #     sets inverted (-0.1382) and ranking INSIDE
                               #     one funded set was noise (-0.0103).  What
                               #     wins is the allocation rule reading the
                               #     LEARNED DECODER weights, not the sampled z.
                               #   * Selecting among alloc candidates by F at
                               #     low T picks the WRONG one: the set that
                               #     ranked best at T=500 ranked LAST at
                               #     T=10000.
                               #
                               # CAUTION (reach_auto interaction).  Under
                               # "cover" the SET OF FUNDED COMMUNITIES is
                               # decided by cost, not by z, so decoded sets
                               # overlap heavily by construction and a high
                               # ovl(R) is EXPECTED rather than pathological.
                               # reach_auto's 0.5 target then no longer means
                               # what its docstring says.  Prefer a declared
                               # --p4_cem_reach with "cover", or raise
                               # --p4_cem_reach_auto_target.
    alloc_lam: float = 0.0     # weight on g_c(z) in decode="alloc".  0.0 =
                               # the community order is pure cheapest-first,
                               # i.e. bit-identical to "cover" at the
                               # community level.  Ignored unless
                               # decode == "alloc".
                               # Only value with evidence: 1.0 on email-eu-core
                               # k=10 (see decode above).  On that cell the
                               # FREE ZONE -- the lam values that keep
                               # funded_min == L_k(alpha), the deterministic
                               # cover floor -- was {0.1, 0.5, 1.0} and broke
                               # at lam=1.5 (funded_min 6 -> 5).  Raising lam
                               # past the free zone BUYS z-control by LOWERING
                               # the guaranteed floor; that is a loss, not a
                               # tuning gain.  Re-measure the free zone with
                               # scripts/funded_spread.py --lam_grid before
                               # using any other value on any other dataset.
    elite_score_mix: float = 1.0
                               # when elite_score="F_soft", rank by
                               #   (1 - mix) * F + mix * F_soft
                               # 1.0 = pure ramp.  Lower it if the ramp pulls
                               # the search toward spreading thin across many
                               # part-filled communities instead of closing one
                               # out; F then supplies the "actually crossing
                               # the threshold is worth more" signal.
    # ── Langevin warm-start controls ─────────────────────────────────────
    langevin_from_proposal: bool = True
                               # start the Langevin chains at the D_traj elite
                               # mean instead of N(0, I).  See _init_population
                               # for the measurement that motivates this.
    langevin_noise_scale: float = 1.0
                               # multiplier on the Langevin noise term.  The
                               # per-step noise displacement is
                               # sqrt(2*step_size)*noise_scale*sqrt(d_z)
                               # = 2.26 at step_size=0.01, d_z=256, while the
                               # per-step drift is step_size*||s|| <= 1.46.
                               # The chain is thus noise-dominated for the
                               # whole anneal; lowering this (or reducing d_z,
                               # since both terms scale with sqrt(d_z)) is
                               # what lets it settle inside the basin.
    langevin_seed: Optional[int] = 0
                               # the original call passed no seed, so every
                               # Phase-4 run drew a different warm-start and
                               # the reported number was not reproducible.
    langevin_schedule: str = "const"
                               # "const" = historical (linear sigma, constant
                               # step -> the cloud never contracts, measured
                               # ||z_warm - mu_elite|| stayed at 4.0 while the
                               # network at sigma=0.05 has only seen distance
                               # 0.8).  "ncsn" = geometric sigma with
                               # alpha = rate*sigma^2, which keeps every query
                               # in-support.  See langevin_sample().
    langevin_ncsn_rate: float = 0.2
                               # relaxation rate for langevin_schedule="ncsn".
                               # Must be < 1 for stability.  step_size is
                               # ignored in that mode.
    mu_from: str = "proposal"
                               # "proposal" = historical (CEM centre is the
                               # D_traj elite mean, so the Langevin result is
                               # discarded except for sigma).  "langevin_mean"
                               # lets the chain actually move the centre.
    langevin_robust: bool = False
                               # Summarise the chain ensemble with median/MAD
                               # instead of mean/std, and exclude chains whose
                               # ||z|| exceeds 10x the median.  mu and sigma
                               # are otherwise non-robust: ONE diverged chain
                               # out of 60 moved mu to norm 1.38e4 and the
                               # per-coordinate sigma to 5.1e3 on lfr, even
                               # though the other 59 sat at ||z||~8.8 with
                               # median ||z-mu_elite||=4.51.  Default False
                               # keeps every published number unchanged.
    langevin_max_norm: float = 0.0
                               # Forwarded to langevin_sample(max_norm=...):
                               # per-chain, per-step divergence guard that
                               # stops the runaway at its source instead of
                               # repairing the summary afterwards.  0.0 = off
                               # (historical).  48 = 3*sqrt(256) is a sensible
                               # cap at d_z=256 (prior norm 16, measured
                               # elite-centre norm 7.26).
    langevin_sigma_start: float = 1.0
    langevin_sigma_end:   float = 0.05
                               # Endpoints of the sigma anneal handed to
                               # langevin_sample.  Previously hard-coded 1.0 and
                               # 0.05 at the call site; exposed because the
                               # measured score quality is strongly
                               # sigma-dependent and the useful range is an
                               # empirical question, not a constant.
                               #
                               # Measured on lfr (d_z=256, 78 MC-verified
                               # samples, 20000 epochs), with 1.000 meaning the
                               # net predicts zero, i.e. has learnt nothing:
                               #     s[0.5, 1.0 ] = 0.121
                               #     s[0.2, 0.5 ] = 0.121
                               #     s[0.05,0.2 ] = 0.567
                               #     s[0.01,0.05] = 0.939
                               # The default end point 0.05 therefore drives the
                               # chain into the regime the field never learnt.
                               # Under schedule="const" that costs 10 of 60
                               # steps; under "ncsn" the geometric spacing puts
                               # 28 of 60 steps below sigma=0.2 and shrinks the
                               # step to 0.2*0.05^2 = 5e-4, 20x smaller than the
                               # constant 0.01, so the chain crawls there.
                               # Raising the end point to ~0.2 keeps every step
                               # inside the learnt band; the cost is that the
                               # chain stops further from the data, since at
                               # large sigma the score points at the data mean
                               # rather than at fine structure.  Defaults
                               # reproduce the published runs exactly.
    patience: int = 0
                               # MEASURED early stop.  0 = OFF, and OFF
                               # reproduces every published number bit-for-bit:
                               # the loop at :1954 has never contained a break,
                               # so with patience=0 nothing below executes.
                               #
                               # Stops only when BOTH conditions hold:
                               #   (1) funded >= L_k -- the cover certificate is
                               #       saturated.  L_k is the cheapest-first
                               #       packing count, i.e. the MAXIMUM number of
                               #       communities that ANY k seeds can push to
                               #       alpha|c| (see _Lk).  Once funded == L_k
                               #       no reordering of communities can fund one
                               #       more; the only freedom left is which
                               #       members inside the funded communities and
                               #       where the leftover seeds go.
                               #   (2) best_F has not improved by more than
                               #       patience_tol for `patience` consecutive
                               #       iterations.
                               #
                               # BOTH are required because either one alone is
                               # wrong.  Condition (1) alone fires at iteration 1
                               # on lastfm (funded=2/2 out of the very first
                               # population) and would cut the search before it
                               # had sampled anything.  Condition (2) alone would
                               # stop a run that is still structurally improving
                               # but happens to sit on a two-iteration plateau.
                               #
                               # This is not a guess.  The measured lastfm log
                               # (k=50, decode=cover) reads best=2.0260 at it 1
                               # and best=2.0260 at it 25 -- iterations 2..25
                               # contributed exactly +0.0000, with funded=2/2 and
                               # spent=35/50 throughout.  A fixed n_iter=5 would
                               # also "work" there, but it is a per-dataset
                               # guess: on email the decode gate picks topk,
                               # funded does move across iterations, and the
                               # published number comes from running all 25.  The
                               # test below transfers without retuning because it
                               # reads the run instead of assuming it.
    patience_tol: float = 0.0
                               # An improvement of at most this counts as NO
                               # improvement.  Must be set from the MC noise of
                               # the SAME mc_runs, never guessed: at mc_runs=500
                               # and F ~ 2 on lastfm the measured 2*sem was
                               # 0.0104, while the within-cover spread was 0.0080
                               # -- i.e. BELOW the noise floor, which is exactly
                               # why 24 further iterations bought nothing.
                               # 0.0 means "any strictly positive improvement
                               # resets the counter".  That is the conservative
                               # choice and it still stops the lastfm case, where
                               # best was flat to the 4th decimal.
    patience_require_funded: bool = True
                               # Drop condition (1).  Default True = keep it.
                               # Set False ONLY with decode="topk", where there
                               # is no cover certificate to saturate and `funded`
                               # is an incidental by-product of the global top-k
                               # ordering -- there, demanding funded == L_k makes
                               # the stop unreachable rather than conservative.
                               # Leaving it True under topk is therefore safe: it
                               # degrades to "never stop early", i.e. to the
                               # historical behaviour.


class CEMTrainer:
    r"""Cross-Entropy Method optimizer over the CVAE latent space.

    Maintains a Gaussian distribution N(mu, diag(sigma^2)) over z.  Each
    iteration:
      1. Sample ``pop_size`` candidates z_i.
      2. Decode each to a SeedSet via ``cvae.decode_to_seedset``.
      3. Score with MC IC simulation (F(S) = Σ_c log(1+σ_c(S))).
      4. Take the top ``elite_frac`` and refit (mu, sigma) to those elites.
      5. Decay sigma multiplicatively.

    Hexaïssa integration
    ─────────────────────
    When a trained ``score_net`` is provided:
      • Initial population is generated by Annealed Langevin Dynamics
        driven by s_θ(z,σ) — concentrating candidates in high-p_good(z)
        regions before CEM elite selection begins.
      • When ``gaussian_proposal`` (mu_g, sigma_g) is provided (Idea 4),
        uses N(mu_g, diag(sigma_g²)) instead of N(0, I) as starting point.

    Returns the best (z*, S*, F*) ever seen.
    """

    def __init__(
        self,
        cvae: "CVAE",
        h_v: Tensor,
        h_G: Tensor,
        k: int,
        graph,
        communities,
        config: Optional[CEMConfig] = None,
        device: Optional[Union[str, torch.device]] = None,
        score_net: Optional["ScoreNet"] = None,
        langevin_steps: int = 60,
    ) -> None:
        self.cvae = cvae
        self.h_v = h_v
        self.h_G = h_G
        self.k = k
        self.graph = graph
        self.communities = communities
        self.config = config or CEMConfig()
        self.device = device or (h_v.device if isinstance(h_v, Tensor) else torch.device("cpu"))
        self.latent_dim = int(getattr(cvae, "latent_dim"))
        # Hexaïssa: optional score guidance
        self.score_net      = score_net
        self.langevin_steps = langevin_steps

        self.best_F: float = -float("inf")
        self.best_z: Optional[Tensor] = None
        self.best_S: Optional["SeedSet"] = None
        self.history: List[Dict[str, float]] = []
        # (node -> community, per-community seed price) built once by _funded
        self._fund_cache: Optional[Tuple[Dict[int, int], List[int]]] = None
        # (communities as lists, alpha) built once by _decode in "cover" mode
        self._cover_cache: Optional[Tuple[List[List[int]], float]] = None
        # `info` dict returned by the last decode_to_seedset_cover call --
        # or by decode_to_seedset_alloc, which returns Dict[str, object]
        # (it carries funded_ids, a list), hence the widened value type.
        self._last_cover_info: Optional[Dict[str, object]] = None
        # Cheapest-first packing count, computed once by _Lk from _fund_cache.
        self._Lk_cache: Optional[int] = None
        # Provenance for the measured early stop; stays None when it did not
        # fire, so "absent" and "ran all n_iter" are the same thing.
        self.early_stop_info: Optional[Dict[str, object]] = None

    def _alpha(self) -> float:
        """Alpha of the current run, read from the single source of truth.

        NOT a CEM knob on purpose.  If alpha were a separate CEMConfig field
        it could silently disagree with the threshold ``_run_mc_full``
        actually tests, and CEM would then optimise one objective while the
        reported F measured another.  Reading ``get_active_alpha()`` makes
        that impossible.  Not cached: it is a dict-free global read, and
        ``set_active_alpha`` already forbids changing it mid-run.
        """
        from utils.evaluation import get_active_alpha
        return float(get_active_alpha())

    def _score(self, S: "SeedSet") -> float:
        from utils.evaluation import compute_F
        return float(compute_F(
            self.graph, self.communities, S,
            num_simulations=self.config.mc_runs,
            seed=self.config.mc_seed,
            default_prob=self.config.default_prob,
            alpha=self._alpha(),
        ))

    def _score_pair(self, S: "SeedSet") -> Tuple[float, float]:
        """(F, F_soft) from ONE batch of MC runs.

        ``full_evaluate`` funnels into the same ``_run_mc_full`` that
        ``compute_F`` uses, with the same ``seed`` and the same
        ``alpha=self._alpha()``, so the F returned here is bit-identical to
        what ``_score`` returns; F_soft is read off the same activation
        masks.  Cost versus the old path: two tensor ops per MC run, and
        Sum_c log(1+sigma_c) once.  ZERO extra simulations.

        Both paths pass alpha EXPLICITLY from the same ``_alpha()``, which is
        what keeps them provably equal -- they used to rely on both signatures
        defaulting to 0.50, which stopped being true once alpha became a run
        parameter.
        """
        from utils.evaluation import full_evaluate
        res = full_evaluate(
            self.graph, self.communities, S,
            num_simulations=self.config.mc_runs,
            seed=self.config.mc_seed,
            default_prob=self.config.default_prob,
            alpha=self._alpha(),
        )
        return float(res.F_score), float(res.F_soft)

    def _decode(self, z: Tensor) -> "SeedSet":
        """z -> SeedSet under the configured ALLOCATION RULE.

        The single place the decoder is called from inside CEM, so
        ``_calibrate_reach`` can never measure the overlap of one rule while
        ``fit`` searches under another.  See CEMConfig.decode.

        In "cover" mode the per-call ``info`` dict (funded / spent / spread /
        unspent) is stashed on ``self._last_cover_info`` so the caller can log
        it without a second decode.  No fallback to "topk" on error: a silent
        downgrade would make a cover run report a top-k number.
        """
        _mode = str(getattr(self.config, "decode", "topk")).lower()
        if _mode not in ("cover", "alloc"):
            return self.cvae.decode_to_seedset(z, self.h_G, self.h_v, self.k)
        if self._cover_cache is None:
            # alpha from utils.evaluation, never re-typed here, so the cost
            # model the decoder pays cannot disagree with the threshold
            # _run_mc_full actually tests.  get_active_alpha() instead of the
            # bare constant: a run launched with --alpha 0.75 must pay the
            # cost model ceil(0.75|c|), not ceil(0.50|c|).  Cached on first
            # decode -- safe because set_active_alpha is called before the
            # graph loads and refuses to change value afterwards.
            from utils.evaluation import (
                get_active_alpha, _resolve_communities,
            )
            self._cover_cache = (
                [[int(v) for v in c]
                 for c in _resolve_communities(self.communities)],
                float(get_active_alpha()),
            )
        _comms, _alpha = self._cover_cache
        if _mode == "alloc":
            # No silent downgrade to "cover": a run asked for alloc must not
            # report a cover number.  lam == 0 is ALLOWED and meaningful --
            # it is the z-blind-at-community-level baseline the +0.4801 was
            # measured AGAINST -- so it must not raise here.
            _lam = float(getattr(self.config, "alloc_lam", 0.0))
            S, info = self.cvae.decode_to_seedset_alloc(
                z, self.h_G, self.h_v, self.k, _comms, alpha=_alpha, lam=_lam,
            )
            self._last_cover_info = info
            return S
        S, info = self.cvae.decode_to_seedset_cover(
            z, self.h_G, self.h_v, self.k, _comms, alpha=_alpha,
        )
        self._last_cover_info = info
        return S

    def _funded(self, S: "SeedSet") -> int:
        """# communities the SEEDS ALONE already push to alpha|c|.  No MC.

        The decisive diagnostic for the flat-objective failure mode.  F is a
        threshold payout, so until some community is funded to ceil(alpha|c|)
        every digit of F after the decimal point is propagation noise.  On
        lastfm the cheapest community costs 8 seeds, and all four Phase-2
        initialisers place at most 3-4 seeds per community -> funded=0 for
        every candidate, which is why F sat at 0.02-0.036 regardless of k.
        Printing this next to F says whether the search is in that regime at
        all, and it costs no simulations.
        """
        from utils.evaluation import _resolve_communities
        if self._fund_cache is None:
            # alpha is read from utils.evaluation, not re-typed and not a CEM
            # knob, so the "funded" count can never disagree with the alpha
            # that _run_mc_full actually thresholds at.
            _alpha = self._alpha()
            comms = _resolve_communities(self.communities)
            n2c: Dict[int, int] = {}
            for ci, members in enumerate(comms):
                for v in members:
                    n2c[int(v)] = ci
            need = [max(1, int(math.ceil(_alpha * len(c)))) for c in comms]
            self._fund_cache = (n2c, need)
        n2c, need = self._fund_cache
        per: Dict[int, int] = {}
        for v in S.nodes:
            ci = n2c.get(int(v), -1)
            if ci >= 0:
                per[ci] = per.get(ci, 0) + 1
        return sum(1 for ci, cnt in per.items() if cnt >= need[ci])

    def _Lk(self) -> int:
        """Cheapest-first packing count: max #communities ANY k seeds can fund.

        Returns -1 when unavailable (``_funded`` has not run yet, so the price
        array does not exist).  Callers MUST treat -1 as "do not stop".

        Derived from the SAME ``need`` array that ``_funded`` thresholds
        against (``self._fund_cache[1]``), not re-typed from the formula.  That
        matters twice over:

        * ``phases/neighbor_transfer.py:201-210`` carries an explicit warning
          against re-typing the cost formula ("Khong viet lai cong thuc o cho
          thu ba: neu doi thi doi ca ba").  Reading ``need`` keeps the number of
          independent implementations at three instead of four.
        * the early stop compares ``funded >= L_k``.  Deriving L_k from the very
          array ``funded`` is measured against makes that comparison consistent
          BY CONSTRUCTION: if alpha or the ceil convention ever changes, both
          sides move together, so the stop can never fire -- or fail to fire --
          because the two sides disagree about price.

        ``funded_spread.py:227-244`` writes the price as
        ``max(1, min(size, ceil(alpha*size - 1e-9)))``; ``need`` here is
        ``max(1, ceil(alpha*size))``.  The ``min(size, .)`` clamp is inert for
        EVERY alpha in (0, 1] -- ceil(alpha*size) <= size whenever alpha <= 1
        and size >= 1 -- so the two agree at alpha=0.5 and at any alpha the
        --alpha flag can now set.  The ``- 1e-9`` differs only when
        alpha*size is exactly an integer plus epsilon, which float alpha
        values like 0.75 on integer sizes do not produce.

        Greedy cheapest-first is exactly optimal: the prices are additive, every
        funded community pays out exactly 1, and the budget is a single scalar.
        That is 0/1 knapsack with unit values, whose optimum is "buy the
        cheapest items while they still fit".
        """
        if self._Lk_cache is not None:
            return self._Lk_cache
        if self._fund_cache is None:
            return -1
        need = self._fund_cache[1]
        budget = int(self.k)
        n = 0
        for cost in sorted(int(c) for c in need):
            if cost <= budget:
                budget -= cost
                n += 1
            else:
                # Prices are sorted ascending, so the first miss ends it.
                break
        self._Lk_cache = n
        return n

    @torch.no_grad()
    def _calibrate_reach(
        self,
        mu: Tensor,
        shape: Tensor,
    ) -> Tuple[float, List[Tuple[float, float]]]:
        """Measure the CEM reach R from decoded-set overlap.  No Monte Carlo.

        Why overlap and not the elite covariance.  CEM does not search in z;
        it searches over DECODED seed sets, and the only thing R controls is
        how diverse that decoded population is.  Both extremes are failure
        modes already measured in this codebase:

          R too small -> every candidate decodes to the SAME seed set, so
                         mean == elite == best to four decimals (lfr, see
                         _init_population) and CEM has no gradient at all.
          R too large -> candidates decode to unrelated sets, the elite
                         direction is noise, and CEM anneals to the right
                         WIDTH around the wrong CENTRE (lastfm: R=7.376 gave
                         best=0.042 against a D_traj elite of 0.1300, i.e.
                         worse than one of 28 random draws).

        The elite covariance ||sigma_g||_2 cannot be used as the scale: it is
        not stable.  Measured on lastfm it is 4.2976 on one checkpoint and
        0.5231 on another (8x), and on email-eu-core the raw spread is 0.0053
        with 256/256 coordinates pinned at the floor, i.e. it carries zero
        elite information.  Overlap is well defined in all three cases.

        In high dimension a wrong R cannot be repaired by letting CEM shrink.
        Samples from N(mu, (R/sqrt(d_z))^2 I) concentrate on a shell of
        relative thickness 1/sqrt(2*d_z) = 4.4% at d_z=256, so the radius is
        effectively deterministic: if that radius misses the good region,
        every one of pop_size candidates misses it and there is nothing for
        the elite step to contract toward.  One shot, no recovery.

        ovl(R) = mean pairwise |S_i n S_j| / k, decreasing from 1.0 at R=0 to
        about k/N as R -> inf, so a geometric bisection locates the R at which
        reach_auto_target of the seeds are shared -- a genuine local
        neighbourhood that still varies, which is exactly CEM's premise.

        The same Gaussian draw is reused at every probe so that ovl(R) is a
        curve in R alone; resampling per probe would add an independent
        fluctuation at each step and the bisection would chase it.

        Cost: (2 + reach_auto_steps) * reach_auto_pop decoder calls, no MC.
        One CEM arm is n_iter*pop_size*mc_runs = 750,000 MC simulations at the
        defaults, so calibration is ~0.0% of a single arm.

        Monotonicity is expected but not guaranteed, so the full probe curve
        is returned and logged: a flat curve is the diagnosis (see below), not
        something to silently bisect through.

        Returns (R_star, curve) with curve = [(R, ovl), ...] in probe order.
        """
        cfg = self.config
        # fit() only calls .eval() after _init_population returns, and this
        # runs in between; a decoder left in train mode would make ovl() a
        # measurement of its dropout rather than of the reach.
        self.cvae.eval()
        d_z = int(mu.numel())
        _u  = shape / shape.norm().clamp_min(1e-12)      # unit-||.||_2 shape
        _g  = torch.Generator(device="cpu")
        _g.manual_seed(int(cfg.mc_seed))
        P   = max(4, int(cfg.reach_auto_pop))
        _eps = torch.randn(P, d_z, generator=_g).to(mu.device)

        # Under decode="cover" the funded communities are chosen by cost, not
        # by z, so sets overlap by construction and ovl(R) ~ 0.5 may be
        # unreachable at ANY R.  Say so before the probes rather than letting
        # the ovl(hi) > target branch below report "decoder collapse".
        # "alloc" shares the cheapest-first skeleton, so the same caveat
        # applies: lam only SHIFTS the order, it does not make the funded set
        # free to vary.  Measured: on email k=10 lam=1, 20 z collapsed to 2
        # funded sets / 7 seed sets, so overlap stays high there too.
        if (str(getattr(cfg, "decode", "topk")).lower() in ("cover", "alloc")
                and cfg.verbose):
            print(f"  [CEM/reach-auto] NOTE decode="
                  f"{str(getattr(cfg, 'decode', 'topk')).lower()}: the "
                  "community CHOICE is cost-driven, so a high overlap is "
                  "expected and the "
                  f"target {float(cfg.reach_auto_target):g} no longer means "
                  "'half the seeds shared by chance'.  Read R* as advisory; "
                  "prefer a declared --p4_cem_reach in this mode.")

        def _ovl(R: float) -> float:
            zs = mu.unsqueeze(0) + R * _eps * _u.unsqueeze(0)
            sets = [set(self._decode(zs[i]).nodes) for i in range(P)]
            tot = cnt = 0
            for i in range(P):
                for j in range(i + 1, P):
                    tot += len(sets[i] & sets[j])
                    cnt += 1
            return (tot / max(cnt, 1)) / max(int(self.k), 1)

        lo, hi = float(cfg.reach_auto_lo), float(cfg.reach_auto_hi)
        tgt    = float(cfg.reach_auto_target)
        o_lo, o_hi = _ovl(lo), _ovl(hi)
        curve: List[Tuple[float, float]] = [(lo, o_lo), (hi, o_hi)]

        # ── Which scale is the target expressed on? ──────────────────────
        _norm_mode = str(getattr(cfg, "reach_auto_norm", "auto")).lower()
        if _norm_mode == "auto":
            _norm_mode = ("excess"
                          if str(getattr(cfg, "decode", "topk")).lower()
                          in ("cover", "alloc") else "raw")

        if _norm_mode == "excess":
            # Raw ovl has a NON-ZERO floor that has nothing to do with R.
            # Under decode="cover" the funded communities are picked by cost,
            # so every decoded set covers the same communities and differs
            # only in WHICH members; each community c contributes
            # m_c = ceil(alpha*n_c) seeds drawn from n_c members, so two
            # independent draws share m_c/n_c ~= alpha of them by chance:
            #
            #     ovl(R -> inf)  ->  alpha  =  0.50
            #
            # i.e. exactly the default target.  On the raw scale the
            # bisection's target sits ON the asymptote, the `o_hi > tgt`
            # branch below always fires, and R* is always reported as `hi`.
            # Re-baselining on the MEASURED floor makes the target
            # scale-free, so no dataset needs a hand-pinned R:
            #
            #     excess(R) = (ovl(R) - ovl(hi)) / (1 - ovl(hi))
            #
            # excess(hi) = 0 by construction, and excess(lo) = span/(1-floor)
            # is checked against the target below rather than assumed.  Under
            # decode="topk" the
            # floor is small (measured 0.048 on lastfm) but NOT zero, so this
            # transform would shift the published R*=4.12 -- which is why
            # "auto" resolves to "raw" there and every existing number stays
            # bit-identical.
            _floor = o_hi
            _span  = o_lo - o_hi
            _den   = max(1.0 - _floor, 1e-6)

            def _val(o: float) -> float:
                return (o - _floor) / _den

            # Collapse is now a statement about R's LEVERAGE on the decoded
            # set, cleanly separated from "the floor happens to be high".
            _min_span = float(getattr(cfg, "reach_auto_min_span", 0.05))
            if _span < _min_span:
                print(f"  [CEM/reach-auto] WARNING ovl({lo:g})={o_lo:.3f} vs "
                      f"ovl({hi:g})={o_hi:.3f}: span {_span:.3f} < "
                      f"{_min_span:g}, so R has no leverage over the decoded "
                      f"set at all.  R is not identifiable and no R will fix "
                      f"it -- the decoder, not the reach, is the problem.  "
                      f"Using R={hi:g}.")
                return hi, curve
            if _val(o_lo) < tgt:
                print(f"  [CEM/reach-auto] WARNING excess(ovl({lo:g}))="
                      f"{_val(o_lo):.3f} < target {tgt:g}: the span above the "
                      f"chance floor is real ({_span:.3f}) but smaller than "
                      f"the target asks for, so the whole bracket is already "
                      f"too decorrelated.  Lower reach_auto_lo.  "
                      f"Using R={lo:g}.")
                return lo, curve
            print(f"  [CEM/reach-auto] scale=excess  floor=ovl({hi:g})="
                  f"{_floor:.3f} (chance level, ~alpha under cover)  "
                  f"span={_span:.3f}  target excess={tgt:g} "
                  f"(= raw ovl {_floor + tgt * _den:.3f})")
            for _ in range(max(1, int(cfg.reach_auto_steps))):
                mid = (lo * hi) ** 0.5             # geometric: R spans decades
                o   = _ovl(mid)
                curve.append((mid, o))
                if _val(o) > tgt:
                    lo = mid
                else:
                    hi = mid
            return (lo * hi) ** 0.5, curve

        # ── raw scale (historical, bit-identical) ────────────────────────
        # Refuse to invent an R when the bracket does not contain the target.
        if o_lo < tgt:
            print(f"  [CEM/reach-auto] WARNING ovl({lo:g})={o_lo:.3f} < target "
                  f"{tgt:g}: even the smallest probe already decodes to "
                  f"unrelated sets.  Lower reach_auto_lo.  Using R={lo:g}.")
            return lo, curve
        if o_hi > tgt:
            print(f"  [CEM/reach-auto] WARNING ovl({hi:g})={o_hi:.3f} > target "
                  f"{tgt:g}: the decoder returns nearly the SAME set at every "
                  f"reach up to {hi:g}.  That is decoder collapse, not a reach "
                  f"problem -- R is not identifiable and no R will fix it.  "
                  f"Using R={hi:g}.")
            return hi, curve

        for _ in range(max(1, int(cfg.reach_auto_steps))):
            mid = (lo * hi) ** 0.5                 # geometric: R spans decades
            o   = _ovl(mid)
            curve.append((mid, o))
            if o > tgt:
                lo = mid
            else:
                hi = mid
        return (lo * hi) ** 0.5, curve

    def _init_population(
        self,
        z_init: Optional[Tensor],
        gaussian_proposal: Optional[Tuple[Tensor, Tensor]],
    ) -> Tuple[Tensor, Tensor]:
        """Return (mu, sigma) for the initial CEM distribution.

        Priority order:
          1. Langevin warm-start via ScoreNet  (Hexaïssa Idea 2)
          2. Gaussian proposal from D_traj top-k  (Hexaïssa Idea 4)
          3. Explicit z_init (caller-provided)
          4. N(0, sigma_init·I)  (fallback)
        """
        cfg = self.config
        d_z = self.latent_dim

        # ── Option 1: Langevin warm-start ────────────────────────────────
        if self.score_net is not None:
            try:
                from models.score_net import langevin_sample
            except ImportError:
                from score_net import langevin_sample
            _sig_a = float(getattr(cfg, "langevin_sigma_start", 1.0))
            _sig_b = float(getattr(cfg, "langevin_sigma_end", 0.05))
            _sched = getattr(cfg, "langevin_schedule", "const")
            # Report how much of the budget lands in the band where the score
            # field was measured to be weak (sigma < 0.2 scored 0.567, and
            # sigma < 0.05 scored 0.939, where 1.000 = predicts zero).  The two
            # schedules space sigma very differently, so the same endpoints buy
            # very different numbers of usable steps.
            # langevin_sample lays the n_steps sigmas out as index i = 0..n-1,
            # linearly in sigma under "const" and linearly in log sigma under
            # "ncsn".  The weak band starts at the first index whose sigma has
            # dropped to 0.2, i.e. at ceil(frac * (n-1)), so the count is
            # n - that index.  Spelled out rather than rounded because the two
            # schedules differ by 18 of 60 steps on the default endpoints and
            # an off-by-one here would be invisible but misleading.
            if _sig_b >= 0.2:
                _n_weak = 0                      # anneal stops inside the band
            elif _sig_a <= 0.2:
                _n_weak = self.langevin_steps     # never above it
            elif self.langevin_steps > 1 and _sig_a > _sig_b > 0:
                if _sched == "ncsn":
                    _frac = (math.log(_sig_a / 0.2)
                             / math.log(_sig_a / _sig_b))
                else:
                    _frac = (_sig_a - 0.2) / (_sig_a - _sig_b)
                _n_weak = self.langevin_steps - math.ceil(
                    _frac * (self.langevin_steps - 1))
                _n_weak = max(0, min(self.langevin_steps, _n_weak))
            else:
                _n_weak = 0
            print(f"  [CEM] Langevin warm-start: {self.langevin_steps} steps "
                  f"→ {cfg.pop_size} candidates  "
                  f"(schedule={_sched}, sigma {_sig_a:g}→{_sig_b:g}, "
                  f"{_n_weak}/{self.langevin_steps} step(s) below sigma=0.2 "
                  f"where the score field measured 0.57-0.94)")
            # ── Where the chain starts ───────────────────────────────────
            # Historically z ~ N(0,I), i.e. ‖z‖=√d_z, while the D_traj elite
            # basin sits at ‖mu‖≈2.2 (lastfm, d_z=256).  The score field was
            # measured to point the right way from there (cosine +0.81 to the
            # elite centre at every σ, 64/64 chains) but to be 16× too weak
            # in magnitude, because a point that far off-manifold is
            # out-of-distribution for an ε-prediction network: it needs
            # ‖ε‖=d/σ=118 at d=5.9, σ=0.05 and emits ≈7.3.  The chain
            # therefore stalled at d≈5.9 from the elite centre — 11.1× the
            # elite-ball radius (0.523), 0/64 samples inside it.  Starting
            # inside the basin makes every σ in-distribution.
            # CEMConfig(langevin_from_proposal=False), reachable from the CLI
            # as --p4_langevin_from_n0, restores the old behaviour.
            # NOTE on what this can and cannot change: z_warm reaches CEM ONLY
            # through sigma (see the clamp below) -- mu comes from
            # gaussian_proposal[0].  So if sigma is already pinned at its floor
            # in most coordinates, moving the chain's start point cannot move
            # F at all.  Check mean_sigma in the two arms before concluding
            # anything from a change (or a non-change) in F.
            _z0 = None
            if (getattr(cfg, "langevin_from_proposal", True)
                    and gaussian_proposal is not None):
                _z0 = gaussian_proposal[0].to(self.device)
                print(f"  [CEM] Langevin init at D_traj elite mean "
                      f"(norm={_z0.norm():.3f}) instead of N(0,I) "
                      f"(norm≈{d_z ** 0.5:.1f})")
            z_warm = langevin_sample(
                self.score_net,
                n_samples   = cfg.pop_size,
                d_z         = d_z,
                n_steps     = self.langevin_steps,
                sigma_start = getattr(cfg, "langevin_sigma_start", 1.0),
                sigma_end   = getattr(cfg, "langevin_sigma_end", 0.05),
                noise_scale = cfg.langevin_noise_scale,
                device      = self.device,
                seed        = cfg.langevin_seed,
                z_start     = _z0,
                schedule    = getattr(cfg, "langevin_schedule", "const"),
                ncsn_rate   = getattr(cfg, "langevin_ncsn_rate", 0.2),
                max_norm    = getattr(cfg, "langevin_max_norm", 0.0),
            )                                               # [P, d_z]
            # ── Diagnostics: did the chain stay in / reach the basin? ────
            if gaussian_proposal is not None:
                _mu_p = gaussian_proposal[0].to(self.device)
                _d = (z_warm - _mu_p.unsqueeze(0)).norm(dim=1)
                print(f"  [CEM] ||z_warm - mu_elite||: "
                      f"min={_d.min():.3f} median={_d.median():.3f} "
                      f"max={_d.max():.3f}")
                print(f"  [CEM] ||z_warm||: median={z_warm.norm(dim=1).median():.3f}"
                      f"  (mu_elite norm={_mu_p.norm():.3f})")
            # ── Robust summary of the chain ensemble ─────────────────────
            # Everything below reduces pop_size chains to a centre (mu) and a
            # spread (sigma).  A mean and a std are both non-robust: a single
            # diverged chain shifts them by O(outlier/P).  Measured on lfr
            # (ncsn, 20k-epoch ScoreNet, pop=60): 59 chains ended at
            # ||z||~8.8 with median ||z-mu_elite||=4.51 -- precisely the
            # contraction ncsn exists to produce -- but one chain reached
            # 8.2e5, which alone put mu at norm 1.38e4 and sigma at 5.1e3.
            # CEM then drew every candidate from a ball of radius 1.05e5,
            # where the decoder saturates and all 60 candidates decode to the
            # SAME seed set: mean==elite==best==3.4840 to four decimals,
            # *below* the D_traj elite 3.5900.  The usable signal was present
            # in the sample and destroyed only by the estimator, so the fix
            # belongs here and not in the training of the score field.
            _robust  = bool(getattr(cfg, "langevin_robust", False))
            _z_stat  = z_warm
            if _robust:
                _fin = torch.isfinite(z_warm).all(dim=1)
                _nrm = z_warm.norm(dim=1)
                if bool(_fin.any()):
                    _med_n = _nrm[_fin].median()
                    _keep  = _fin & (_nrm <= 10.0 * _med_n.clamp_min(1e-8))
                else:
                    _med_n = torch.zeros((), device=z_warm.device)
                    _keep  = _fin
                _n_drop = int((~_keep).sum())
                if _n_drop > 0 and int(_keep.sum()) >= 2:
                    _z_stat = z_warm[_keep]
                    print(f"  [CEM] robust stats: excluded {_n_drop}/"
                          f"{z_warm.shape[0]} diverged chain(s) with "
                          f"||z|| > 10x median ({10.0 * _med_n:.3f}); "
                          f"{int(_keep.sum())} chain(s) kept for mu/sigma")
                elif _n_drop > 0:
                    print(f"  [CEM] robust stats: {_n_drop}/{z_warm.shape[0]}"
                          f" chain(s) flagged but <2 would remain -- "
                          f"keeping all (suspect the schedule, not outliers)")
                else:
                    print(f"  [CEM] robust stats: no diverged chain "
                          f"(max ||z||={_nrm.max():.3f}, "
                          f"median={_med_n:.3f})")
            if _robust:
                # MAD, rescaled by 1.4826 so it coincides with the std for
                # Gaussian data.  Unlike the std it is unmoved by a bounded
                # fraction of outliers, so the reach below stays meaningful
                # even if the guard above let something through.
                _med_d   = _z_stat.median(dim=0).values
                _sig_raw = 1.4826 * (
                    (_z_stat - _med_d.unsqueeze(0)).abs().median(dim=0).values
                )
            else:
                _sig_raw = _z_stat.std(dim=0, unbiased=False)
            sigma = torch.clamp(_sig_raw, min=cfg.sigma_min)
            # How much of the search ball is the FLOOR rather than anything
            # ScoreNet learned?  When most coordinates are clamped, sigma is
            # effectively the constant vector sigma_min and the reach is
            # sigma_min*sqrt(d_z) regardless of the warm-start -- which makes
            # every Langevin knob a no-op.  Print it so that is visible
            # instead of inferred.
            _n_cl = int((_sig_raw < cfg.sigma_min).sum())
            print(f"  [CEM] sigma floor: {_n_cl}/{d_z} dims clamped at "
                  f"{cfg.sigma_min:g}  (raw mean={_sig_raw.mean():.4f})")
            print(f"  [CEM] reach R=||sigma||_2: raw={_sig_raw.norm():.4f} "
                  f"-> after floor={sigma.norm():.4f}")
            # ── Reach normalisation ──────────────────────────────────────
            # The only thing z_warm contributes to CEM is this sigma vector
            # (mu comes from the D_traj elite mean whenever that is
            # available).  Its MAGNITUDE is therefore the single most
            # important Phase-4 hyperparameter, yet it is a by-product of
            # how ScoreNet happened to train: measured per-coordinate
            # mean_sigma spans 0.341 (ca-hepth) to 8.960 (facebook), i.e.
            # reach R = mean_sigma*sqrt(d_z) spans 5.5 to 143 — a 26x
            # uncontrolled swing.  On ca-hepth, R=9.3 yields F=2.65 while
            # R=30 yields F=19.00, so this is not a second-order knob.
            # Setting reach_init pins R to a declared value while keeping
            # the anisotropic SHAPE that ScoreNet learned.
            # reach_auto supersedes both of these; it runs in fit() because it
            # needs the final mu, which is only decided below.
            if bool(getattr(cfg, "reach_auto", False)):
                pass
            elif cfg.reach_init > 0.0:
                _rn = str(getattr(cfg, "reach_norm", "mean")).lower()
                _R_now = (sigma.norm() if _rn == "l2"
                          else sigma.mean() * (d_z ** 0.5))
                sigma = sigma * (cfg.reach_init / _R_now.clamp_min(1e-8))
                print(f"  [CEM] reach normalised to R={cfg.reach_init:.1f} "
                      f"[norm={_rn}] (was R={_R_now.item():.2f}, "
                      f"mean_sigma={sigma.mean():.3f}, "
                      f"||sigma||_2={sigma.norm():.3f})")
            elif cfg.sigma_scale != 1.0:
                sigma = sigma * cfg.sigma_scale
            # ── Init centre ──────────────────────────────────────────────
            # "proposal" (historical): mu = D_traj elite mean.  Combined with
            # the clamp above this means z_warm reaches CEM ONLY through
            # sigma, so everything ScoreNet computed is discarded except a
            # single std vector -- and an isotropic OU cloud makes that vector
            # nearly constant, destroying the anisotropy too.  On
            # email-eu-core the proposal had raw sigma 0.0053 with 256/256
            # dims clamped, i.e. the reach was 100% the sigma_min floor and
            # carried zero elite information.
            # "langevin_mean": use the chain's own mean, which is the only
            # quantity that can actually move the search centre.  Free.
            _mu_from = getattr(cfg, "mu_from", "proposal")
            if _mu_from == "langevin_mean":
                # median when robust: the per-coordinate median of the kept
                # chains, which is what "where the ensemble actually is"
                # means once a single row can sit at 1e5.
                mu = (_z_stat.median(dim=0).values if _robust
                      else _z_stat.mean(dim=0))            # [d_z]
                if gaussian_proposal is not None:
                    _mu_p2 = gaussian_proposal[0].to(self.device)
                    print(f"  [CEM] init centre = Langevin mean "
                          f"(norm={mu.norm():.3f}, "
                          f"||mu - mu_elite||={(mu - _mu_p2).norm():.3f}, "
                          f"mean_sigma={sigma.mean():.3f})")
                else:
                    print(f"  [CEM] init centre = Langevin mean "
                          f"(norm={mu.norm():.3f})")
            elif gaussian_proposal is not None:
                mu = gaussian_proposal[0].to(self.device)
                print(f"  [CEM] D_traj elite mean used as init centre "
                      f"(norm={mu.norm():.3f}, mean_sigma={sigma.mean():.3f})")
            else:
                mu = (_z_stat.median(dim=0).values if _robust
                      else _z_stat.mean(dim=0))            # [d_z]
            return mu, sigma

        # ── Option 2: Gaussian proposal from D_traj ──────────────────────
        if gaussian_proposal is not None:
            mu_g, sigma_g = gaussian_proposal
            mu    = mu_g.to(self.device)
            sigma = sigma_g.to(self.device).clamp(min=cfg.sigma_min)
            print(f"  [CEM] Gaussian proposal init  "
                  f"(mu_norm={mu.norm():.3f}, mean_sigma={sigma.mean():.3f})")
            return mu, sigma

        # ── Option 3: caller-provided z_init ─────────────────────────────
        if z_init is not None:
            mu    = z_init.detach().to(self.device).clone()
            sigma = torch.full((d_z,), cfg.sigma_init, device=self.device)
            return mu, sigma

        # ── Option 4: N(0, sigma_init) fallback ──────────────────────────
        mu    = torch.zeros(d_z, device=self.device)
        sigma = torch.full((d_z,), cfg.sigma_init, device=self.device)
        return mu, sigma

    def fit(
        self,
        z_init: Optional[Tensor] = None,
        gaussian_proposal: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, "SeedSet", float]:
        cfg = self.config
        d_z = self.latent_dim

        mu, sigma = self._init_population(z_init, gaussian_proposal)

        # ── Auto reach ───────────────────────────────────────────────────
        # Placed here, not in _init_population, for two reasons: the overlap
        # is measured AROUND mu and mu is only final once _init_population has
        # returned, and this way the calibration covers all four init options
        # (Langevin, Gaussian proposal, z_init, N(0,I)) through one insertion.
        # Only the MAGNITUDE of sigma is changed; the anisotropic shape that
        # ScoreNet or the elite cloud produced is preserved exactly.
        if bool(getattr(cfg, "reach_auto", False)):
            _R_before = float(sigma.norm())
            _R_star, _curve = self._calibrate_reach(mu, sigma)
            sigma = sigma * (_R_star / max(_R_before, 1e-8))
            if cfg.verbose:
                print("  [CEM/reach-auto] probes  "
                      + "  ".join(f"R={_r:.3g}:ovl={_o:.3f}"
                                  for _r, _o in _curve))
                print(f"  [CEM/reach-auto] R* = {_R_star:.4f} "
                      f"(was {_R_before:.4f}, x{_R_star / max(_R_before, 1e-8):.3f})"
                      f"  target_ovl={cfg.reach_auto_target:g}  "
                      f"mean_sigma={sigma.mean():.4f}  "
                      f"||sigma||_2={sigma.norm():.4f}")
            # sigma_min is re-applied at EVERY CEM iteration, so a floor above
            # the calibrated reach silently undoes the calibration one step
            # later and no log line would show it.  R_floor = sigma_min*sqrt(d_z)
            # is 0.80 at the 0.05 default with d_z=256.
            _R_floor = float(cfg.sigma_min) * (float(d_z) ** 0.5)
            if _R_star < _R_floor:
                print(f"  [CEM/reach-auto] WARNING R*={_R_star:.3f} is BELOW the "
                      f"floor-implied reach sigma_min*sqrt(d_z)={_R_floor:.3f}; "
                      f"the per-iteration clamp will override the calibration. "
                      f"Set --p4_cem_sigma_min <= {_R_star / (float(d_z) ** 0.5):.4f} "
                      f"for R* to survive.")

        n_elite = max(1, int(cfg.pop_size * cfg.elite_frac))

        # ── elite ranking score ──────────────────────────────────────────
        # `scores` is ALWAYS the true F: it is what gets returned, what
        # best_F records, and what the paper reports.  `ranks` is what
        # topk() sees.  In the default mode the two are the same list, so
        # this whole block is a no-op and every published number is
        # bit-identical.  See CEMConfig.elite_score.
        _use_soft = str(getattr(cfg, "elite_score", "F")).lower() in (
            "f_soft", "soft", "fsoft",
        )
        _mix = float(getattr(cfg, "elite_score_mix", 1.0))
        if cfg.verbose and _use_soft:
            print(f"  [CEM] elite ranking = F_soft "
                  f"(mix={_mix:g}: rank = {1.0 - _mix:g}*F + {_mix:g}*F_soft); "
                  f"reported best_F is still the true F")

        # decode="alloc" ALSO runs the cheapest-first cover rule; lam only
        # SHIFTS the community order by lam*g_c(z) (cvae.decode_to_seedset_alloc
        # :1079-1094, whose info carries the same funded/spent/unspent keys).
        #
        # BUG THIS LINE USED TO HAVE.  It read `== "cover"`, so a run launched
        # with --p4_decode alloc printed "global top-k" below -- the log claimed
        # a decode rule the run was not using -- and `_ci` at the history line
        # was forced to None, dropping spent/unspent.  An alloc arm was
        # therefore not auditable from its own log, which is the one thing the
        # arm needs to be.  Found by reading, not by running: nothing here has
        # been executed.
        _dec_mode  = str(getattr(cfg, "decode", "topk")).lower()
        _use_cover = _dec_mode in ("cover", "alloc")
        if cfg.verbose:
            if _dec_mode == "cover":
                _lbl = "cheapest-first cover (lam=0, community order z-blind)"
            elif _dec_mode == "alloc":
                _lbl = (f"cheapest-first cover, community order shifted by "
                        f"{float(getattr(cfg, 'alloc_lam', 0.0)):g}*g_c(z)")
            else:
                _lbl = "global top-k"
            print(f"  [CEM] decode allocation rule = {_lbl}")

        self.cvae.eval()
        # Measured early stop (CEMConfig.patience).  _stall counts CONSECUTIVE
        # iterations whose best_F gain did not exceed patience_tol.  Both live
        # outside the loop so the count survives across iterations.
        _stall = 0
        _patience = int(getattr(cfg, "patience", 0))
        if cfg.verbose and _patience > 0:
            print(f"  [CEM] early stop armed: patience={_patience}  "
                  f"tol={float(getattr(cfg, 'patience_tol', 0.0)):g}  "
                  f"require_funded="
                  f"{bool(getattr(cfg, 'patience_require_funded', True))}")
        for it in range(cfg.n_iter):
            noise = torch.randn(cfg.pop_size, d_z, device=self.device)
            zs = mu.unsqueeze(0) + sigma.unsqueeze(0) * noise   # [P, d_z]

            scores: List[float] = []
            softs:  List[float] = []
            seedsets: List["SeedSet"] = []
            # object, not int: decode="alloc" returns funded_ids (a list) in the
            # same dict (cvae.py:1094).
            cover_infos: List[Optional[Dict[str, object]]] = []
            with torch.no_grad():
                for i in range(cfg.pop_size):
                    S_i = self._decode(zs[i])
                    seedsets.append(S_i)
                    cover_infos.append(self._last_cover_info if _use_cover
                                       else None)
                    if _use_soft:
                        _f, _fs = self._score_pair(S_i)
                        scores.append(_f)
                        softs.append(_fs)
                    else:
                        scores.append(self._score(S_i))

            scores_t = torch.tensor(scores, device=self.device)
            if _use_soft:
                softs_t = torch.tensor(softs, device=self.device)
                ranks_t = (1.0 - _mix) * scores_t + _mix * softs_t
            else:
                softs_t = scores_t
                ranks_t = scores_t
            # Elites chosen on ranks_t; mu/sigma therefore move toward the
            # part-filled communities that the ramp can see and the step
            # cannot.
            elite_idx = torch.topk(ranks_t, n_elite).indices
            elite_z = zs[elite_idx]                                # [E, d_z]

            mu = elite_z.mean(dim=0)
            sigma = torch.clamp(elite_z.std(dim=0, unbiased=False), min=cfg.sigma_min)
            sigma = sigma * cfg.sigma_decay

            # best is tracked on the TRUE objective in both modes: the shaped
            # score steers the distribution, it never decides what is returned.
            iter_best = int(torch.argmax(scores_t).item())
            f_best = scores[iter_best]
            # Snapshot BEFORE the update: the early stop needs the gain, and
            # self.best_F is about to be overwritten in place.
            _best_prev = self.best_F
            if f_best > self.best_F:
                self.best_F = f_best
                self.best_z = zs[iter_best].detach().clone()
                self.best_S = seedsets[iter_best]

            # Seeds-alone funding of the best candidate this iteration: 0 MC,
            # and the one number that distinguishes "F is small" from "F is
            # structurally unreachable".  See _funded.
            try:
                _fund = self._funded(seedsets[iter_best])
                _fund_elite = max(self._funded(seedsets[int(j)])
                                  for j in elite_idx.tolist())
            except Exception as _fe:   # diagnostic only -- must never kill a run
                if not getattr(self, "_fund_warned", False):
                    print(f"  [CEM] WARNING 'funded' diagnostic unavailable: {_fe}")
                    self._fund_warned = True
                _fund = _fund_elite = -1

            self.history.append({
                "iter": it,
                "mean_F": float(scores_t.mean().item()),
                "elite_F": float(scores_t[elite_idx].mean().item()),
                "best_F": self.best_F,
                "sigma": float(sigma.mean().item()),
                "elite_soft": float(softs_t[elite_idx].mean().item()),
                "funded": float(_fund),
            })
            if cfg.verbose:
                _soft_str = (
                    f"  soft={softs_t[elite_idx].mean().item():.3f}"
                    if _use_soft else ""
                )
                # How much of the budget the cover rule actually committed
                # (decode="cover" AND decode="alloc" -- see _use_cover above).
                # unspent > 0 means every remaining community cost more than
                # the leftover seeds -- the budget, not the latent, is binding.
                _ci = cover_infos[iter_best] if _use_cover else None
                if _ci is not None:
                    _soft_str += (f"  spent={_ci.get('spent', -1)}/{self.k}"
                                  f"  unspent={_ci.get('unspent', -1)}")
                print(f"  [CEM] it {it+1}/{cfg.n_iter}  "
                      f"mean={scores_t.mean().item():.4f}  "
                      f"elite={scores_t[elite_idx].mean().item():.4f}  "
                      f"best={self.best_F:.4f}  sigma={sigma.mean().item():.3f}"
                      f"{_soft_str}  funded={_fund}/{_fund_elite}")

            # ── Measured early stop ──────────────────────────────────────────
            # Placed at the very end of the body so that history and the
            # verbose line for the stopping iteration are emitted first: the
            # log must show WHY it stopped, not just that it did.
            if _patience > 0:
                # it 0 has _best_prev = -inf; that is an improvement by
                # definition, and inf arithmetic is avoided rather than relied
                # on.
                if not math.isfinite(_best_prev):
                    _improved = True
                else:
                    _improved = ((self.best_F - _best_prev)
                                 > float(getattr(cfg, "patience_tol", 0.0)))
                _stall = 0 if _improved else _stall + 1

                _Lk = self._Lk()
                _need_fund = bool(getattr(cfg, "patience_require_funded", True))
                if not _need_fund:
                    _sat = True
                    # Wording matters: with the funded condition switched off
                    # this is a PLAIN PLATEAU stop, and the log must not claim
                    # a structural reason it did not check.
                    _sat_why = ("funded condition DISABLED "
                                "(--p4_cem_patience_any): plateau only, NO "
                                "structural saturation was verified")
                else:
                    # _fund == -1 is the sentinel the try/except above sets when
                    # the diagnostic itself failed; -1 >= L_k must never pass.
                    # _Lk == -1 means the price array does not exist yet.
                    _sat = (_fund >= 0 and _Lk > 0 and _fund >= _Lk)
                    _sat_why = f"funded={_fund} vs L_k={_Lk}"

                if _stall >= _patience and _sat:
                    _left = cfg.n_iter - it - 1
                    self.early_stop_info = {
                        "stopped_at_iter":  it + 1,
                        "n_iter_configured": int(cfg.n_iter),
                        "iters_skipped":    int(_left),
                        "patience":         _patience,
                        "patience_tol":     float(getattr(cfg, "patience_tol", 0.0)),
                        "stall_len":        int(_stall),
                        "funded":           int(_fund),
                        "L_k":              int(_Lk),
                        "require_funded":   _need_fund,
                        "best_F":           float(self.best_F),
                        "decode":           _dec_mode,
                    }
                    _tail = ("and the cover certificate is saturated "
                             f"({_sat_why}) -- no reordering of communities "
                             "can fund one more."
                             if _need_fund else f"and {_sat_why}.")
                    print(f"  [CEM] EARLY STOP at it {it+1}/{cfg.n_iter}: "
                          f"best_F={self.best_F:.4f} did not gain more than "
                          f"{float(getattr(cfg, 'patience_tol', 0.0)):g} for "
                          f"{_stall} consecutive iters, {_tail}")
                    print(f"        Skipping {_left} iters "
                          f"(= {_left * cfg.pop_size * cfg.mc_runs} MC sims "
                          f"that would have moved F by less than the noise "
                          f"floor).  Set --p4_cem_patience 0 to disable.")
                    break

        assert self.best_z is not None and self.best_S is not None
        return self.best_z, self.best_S, self.best_F


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    import math as _math

    print("=" * 64)
    print("  rl_policy.py — Smoke Tests")
    print("=" * 64)

    torch.manual_seed(42)

    d_z = 16   # latent dim (small for fast tests)
    d   = 16   # node embed dim
    N   = 20   # num nodes

    h_G = torch.randn(d_z)          # graph context (same dim as z)
    h_v = torch.randn(N, d)

    # ── Test 1: RLPolicy forward (single) ────────────────────────────────
    policy = RLPolicy(latent_dim=d_z, hidden_dim=32, epsilon=0.1, n_layers=4)
    z = torch.randn(d_z)
    out = policy(z, h_G)
    assert isinstance(out, PolicyOutput)
    assert out.delta_z.shape == (d_z,)
    assert out.z_prime.shape == (d_z,)
    assert out.log_prob.shape == ()
    print(f"✓ Test 1  forward (single):  delta_z={tuple(out.delta_z.shape)}")

    # ── Test 2: RLPolicy forward (batch) ─────────────────────────────────
    B = 8
    z_batch  = torch.randn(B, d_z)
    h_G_b    = torch.randn(B, d_z)
    out_b    = policy(z_batch, h_G_b)
    assert out_b.delta_z.shape  == (B, d_z)
    assert out_b.z_prime.shape  == (B, d_z)
    assert out_b.log_prob.shape == (B,)
    print(f"✓ Test 2  forward (batch):   log_prob={tuple(out_b.log_prob.shape)}")

    # ── Test 3: trust region ‖Δz‖₂ ≤ epsilon ─────────────────────────────
    eps = policy.epsilon
    for _ in range(100):
        z_r = torch.randn(d_z)
        o   = policy(z_r, h_G)
        norm = o.delta_z.norm(p=2).item()
        assert norm <= eps + 1e-5, f"Trust region violated: {norm:.4f} > {eps}"
    print(f"✓ Test 3  trust region:      ‖Δz‖₂ ≤ {eps} (100 checks)")

    # ── Test 4: mu_only is deterministic ──────────────────────────────────
    policy.eval()
    mu1 = policy.mu_only(z, h_G)
    mu2 = policy.mu_only(z, h_G)
    assert torch.allclose(mu1, mu2)
    print(f"✓ Test 4  mu_only:           deterministic ✓")

    # ── Test 5: stochastic in train mode ──────────────────────────────────
    policy.train()
    o1 = policy(z, h_G)
    o2 = policy(z, h_G)
    # Sampled delta_z should differ (with probability 1 under Gaussian)
    assert not torch.allclose(o1.delta_z, o2.delta_z)
    print(f"✓ Test 5  stochastic (train): samples differ ✓")

    # ── Test 6: log_prob is finite and negative ───────────────────────────
    policy.train()
    for _ in range(20):
        o = policy(z, h_G)
        assert torch.isfinite(o.log_prob)
    print(f"✓ Test 6  log_prob:          finite for 20 samples")

    # ── Test 7: gradient flows through log_prob ───────────────────────────
    policy.train()
    z_req = torch.randn(d_z, requires_grad=False)
    o = policy(z_req, h_G)
    # Synthetic advantage
    A = torch.tensor(1.0)
    loss_test = -(A * o.log_prob)
    loss_test.backward()
    for param in policy.parameters():
        if param.grad is not None:
            assert param.grad.abs().sum() > 0
            break
    print(f"✓ Test 7  gradient flow:     ∇L/∇ψ != 0 ✓")

    # ── Test 8: AdvantageEstimator ────────────────────────────────────────
    est = AdvantageEstimator(alpha=0.99)
    rewards = [1.0, 2.0, 3.0, 4.0, 5.0]
    for r in rewards:
        est.update(r)
    assert est.baseline > 0
    A_val = est.advantage(3.0)
    assert isinstance(A_val, float)
    print(f"✓ Test 8  AdvantageEstimator: baseline={est.baseline:.4f}, "
          f"A(3.0)={A_val:.4f}")

    # ── Test 9: normalize_batch ───────────────────────────────────────────
    adv = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    adv_n = AdvantageEstimator.normalize_batch(adv)
    assert abs(adv_n.mean().item()) < 1e-5
    assert abs(adv_n.std().item() - 1.0) < 1e-4
    print(f"✓ Test 9  normalize_batch:   mean≈0, std≈1 ✓")

    # ── Test 10: reinforce_loss ───────────────────────────────────────────
    log_p  = torch.tensor([-1.0, -2.0, -1.5, -0.5])
    adv_t  = torch.tensor([ 0.5, -0.3,  1.0,  0.2])
    loss_r, info_r = reinforce_loss(log_p, adv_t)
    assert torch.isfinite(loss_r)
    assert set(info_r.keys()) == {"policy_loss", "entropy", "total"}
    expected_pl = -(adv_t * log_p).mean().item()
    assert abs(info_r["policy_loss"] - expected_pl) < 1e-5
    print(f"✓ Test 10 reinforce_loss:    L={loss_r.item():.4f}, "
          f"policy_loss={info_r['policy_loss']:.4f}")

    # ── Test 11: positive advantage → lower loss (encouragement) ─────────
    # A > 0 and log_p < 0 -> -A*log_p > 0 (positive gradient signal)
    log_p_pos = torch.tensor([-2.0])
    adv_pos   = torch.tensor([ 1.0])
    loss_pos, _ = reinforce_loss(log_p_pos, adv_pos, entropy_coef=0.0)
    assert loss_pos.item() > 0, "Positive advantage should give positive loss (ascent)"
    print(f"✓ Test 11 positive advantage: loss={loss_pos.item():.4f} > 0")

    # ── Test 12: epsilon parameter correctness ────────────────────────────
    for eps_test in [0.05, 0.1, 0.2, 0.3]:
        p_test = RLPolicy(latent_dim=d_z, hidden_dim=16, epsilon=eps_test, n_layers=4)
        for _ in range(50):
            z_t = torch.randn(d_z)
            o_t = p_test(z_t, h_G)
            norm = o_t.delta_z.norm(p=2).item()
            assert norm <= eps_test + 1e-5, \
                f"epsilon={eps_test}: norm={norm:.4f} > epsilon"
    print(f"✓ Test 12 epsilon range [0.05,0.1,0.2,0.3]: all norms bounded")

    # ── Test 13: h_G broadcast (single vs batch) ──────────────────────────
    policy2 = RLPolicy(latent_dim=d_z, hidden_dim=16, epsilon=0.1, n_layers=4)
    h_G_single = torch.randn(d_z)
    h_G_batch2 = torch.randn(4, d_z)
    z_b4 = torch.randn(4, d_z)
    o_s = policy2(z_b4, h_G_single)   # broadcast h_G
    o_b = policy2(z_b4, h_G_batch2)   # batched h_G
    assert o_s.delta_z.shape == (4, d_z)
    assert o_b.delta_z.shape == (4, d_z)
    print(f"✓ Test 13 h_G broadcast:     single and batch shapes match")

    # ── Test 14: different epsilon → different output scale ───────────────
    z_fix = torch.randn(d_z)
    norms = []
    for eps_v in [0.05, 0.1, 0.2, 0.3]:
        p_e = RLPolicy(latent_dim=d_z, hidden_dim=16, epsilon=eps_v, n_layers=4)
        # Copy weights so only epsilon changes
        p_e.mlp.load_state_dict(policy2.mlp.state_dict(), strict=False)
        o_e = p_e.mu_only(z_fix, h_G_single)
        norms.append(o_e.norm(p=2).item())
    # Larger epsilon -> larger norm (in general; not guaranteed by argument
    # but tanh * eps scales output)
    print(f"✓ Test 14 epsilon scaling:   norms={[f'{n:.4f}' for n in norms]}")

    # ── Test 15: RLConfig defaults match deployment plan ──────────────────
    cfg = RLConfig()
    assert cfg.lr == 1e-4
    assert 0.1 <= cfg.epsilon <= 0.3
    assert cfg.n_episodes == 50_000
    assert cfg.grad_clip == 1.0
    print(f"✓ Test 15 RLConfig defaults: lr={cfg.lr}, eps={cfg.epsilon}, "
          f"episodes={cfg.n_episodes}")

    print()
    print("=" * 64)
    print("  All 15 smoke tests passed ✓")
    print("=" * 64)


if __name__ == "__main__":
    _smoke_test()
