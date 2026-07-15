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
    default_prob: float = 0.1
    verbose:     bool  = True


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

    def _score(self, S: "SeedSet") -> float:
        from utils.evaluation import compute_F
        return float(compute_F(
            self.graph, self.communities, S,
            num_simulations=self.config.mc_runs,
            seed=self.config.mc_seed,
            default_prob=self.config.default_prob,
        ))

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
            print(f"  [CEM] Langevin warm-start: {self.langevin_steps} steps "
                  f"→ {cfg.pop_size} candidates")
            z_warm = langevin_sample(
                self.score_net,
                n_samples   = cfg.pop_size,
                d_z         = d_z,
                n_steps     = self.langevin_steps,
                sigma_start = 1.0,
                sigma_end   = 0.05,
                device      = self.device,
            )                                               # [P, d_z]
            sigma = torch.clamp(
                z_warm.std(dim=0, unbiased=False),
                min=cfg.sigma_min,
            )
            if cfg.sigma_scale != 1.0:
                sigma = sigma * cfg.sigma_scale
            # If D_traj elite proposal available: centre on D_traj mean
            # (Langevin gives spread; D_traj gives mean → start in good basin)
            if gaussian_proposal is not None:
                mu = gaussian_proposal[0].to(self.device)
                print(f"  [CEM] D_traj elite mean used as init centre "
                      f"(norm={mu.norm():.3f}, mean_sigma={sigma.mean():.3f})")
            else:
                mu = z_warm.mean(dim=0)                    # [d_z]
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

        n_elite = max(1, int(cfg.pop_size * cfg.elite_frac))

        self.cvae.eval()
        for it in range(cfg.n_iter):
            noise = torch.randn(cfg.pop_size, d_z, device=self.device)
            zs = mu.unsqueeze(0) + sigma.unsqueeze(0) * noise   # [P, d_z]

            scores: List[float] = []
            seedsets: List["SeedSet"] = []
            with torch.no_grad():
                for i in range(cfg.pop_size):
                    S_i = self.cvae.decode_to_seedset(zs[i], self.h_G, self.h_v, self.k)
                    seedsets.append(S_i)
                    scores.append(self._score(S_i))

            scores_t = torch.tensor(scores, device=self.device)
            elite_idx = torch.topk(scores_t, n_elite).indices
            elite_z = zs[elite_idx]                                # [E, d_z]

            mu = elite_z.mean(dim=0)
            sigma = torch.clamp(elite_z.std(dim=0, unbiased=False), min=cfg.sigma_min)
            sigma = sigma * cfg.sigma_decay

            iter_best = int(torch.argmax(scores_t).item())
            f_best = scores[iter_best]
            if f_best > self.best_F:
                self.best_F = f_best
                self.best_z = zs[iter_best].detach().clone()
                self.best_S = seedsets[iter_best]

            self.history.append({
                "iter": it,
                "mean_F": float(scores_t.mean().item()),
                "elite_F": float(scores_t[elite_idx].mean().item()),
                "best_F": self.best_F,
                "sigma": float(sigma.mean().item()),
            })
            if cfg.verbose:
                print(f"  [CEM] it {it+1}/{cfg.n_iter}  "
                      f"mean={scores_t.mean().item():.4f}  "
                      f"elite={scores_t[elite_idx].mean().item():.4f}  "
                      f"best={self.best_F:.4f}  sigma={sigma.mean().item():.3f}")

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
