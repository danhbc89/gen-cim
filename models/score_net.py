r"""
score_net.py — Score-based Latent Distribution Guidance for G_IM Phase 4.

Motivation (from Hexaissa AAAI 2025)
─────────────────────────────────────
Hexaissa uses score-based IRL via SDEs to produce dense per-move reward
signals from sparse win/loss outcomes.  G_IM faces the same sparse-reward
problem: F(S) is only computable after selecting all k seeds, and the
V_phi reward signal is flat (range ~1.04-1.12) causing REINFORCE gradients
to vanish.

Core idea
─────────
Instead of relying solely on gradient ∇F(z) (noisy, reward-dependent,
can flip sign due to F(S) non-submodularity), we learn a second gradient:

    s_θ(z) ≈ ∇_z log p_good(z)

where  p_good(z) ∝ exp(β · F(decode(z))) · p_CVAE(z)

This is the score of the *distribution* of latent codes that decode to
good seed sets.  Unlike ∇F, the score field is:
  (a) Smooth   — learned from many trajectory pairs, not per-evaluation MC
  (b) Stable   — does not flip sign in non-submodular regions
  (c) Offline  — trained once from D_traj, O(1) inference cost

Hybrid gradient used in Phase 4
─────────────────────────────────
    Δz_hybrid = α · ∇F(z)         (value direction, from V_phi / PropagationNet)
              + (1-α) · s_θ(z)    (distribution direction, from ScoreNet)

    α ∈ [0.2, 0.65] — adapts to training phase and F stability

When ∇F is unreliable (early training, non-submodular region), α is small
and the score field provides navigation.  As training matures, α increases
to let the value gradient dominate.

Training (Importance-Weighted Denoising Score Matching)
────────────────────────────────────────────────────────
Objective: learn s_θ(z, σ) = ∇_z log p_σ(z) at multiple noise levels σ

    L_DSM = E_{z ~ w(z)} E_{σ,ε} [ σ² · ||s_θ(z+σε, σ) + ε/σ||² ]

where   w(z) = softmax(β · F_normalized(z))   (importance weight)
        ε ~ N(0, I)  (perturbation noise)
        σ ~ U(σ_min, σ_max)  (noise level)

The σ² weighting (NCSN-style) ensures equal contribution across scales.

Langevin Dynamics for CEM warm-start
──────────────────────────────────────
Instead of initialising CEM from z ~ N(0, I) (random), we use
Annealed Langevin Dynamics guided by s_θ:

    z_{t+1} = z_t + ε_step · s_θ(z_t, σ_t) + √(2ε_step) · ξ_t

This drives the initial population toward high-p_good(z) regions before
CEM elite selection begins, significantly reducing iterations needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ═══════════════════════════════════════════════════════════════════════════════
#  1.  Score Network
# ═══════════════════════════════════════════════════════════════════════════════

class ScoreNet(nn.Module):
    r"""Noise-conditional score network  s_θ(z, σ) ≈ ∇_z log p_σ(z).

    Architecture (NCSN-style):
        [z || embed(σ)]  →  Linear(d_z + d_σ, hidden)  →  SiLU
                         →  Linear(hidden, hidden)       →  SiLU  (× n_layers-2)
                         →  Linear(hidden, d_z)

    σ is encoded as a single scalar appended to z.  The output is the
    score (gradient of log density) at noise level σ.

    Parameters
    ----------
    latent_dim : int    d_z — must match CVAE latent_dim (default 128).
    hidden_dim : int    Hidden layer width (default 256).
    n_layers   : int    Total depth (default 4, min 2).
    """

    def __init__(
        self,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        n_layers:   int = 4,
        sigma_embed: str = "raw",
        n_fourier:   int = 6,
        out_gain:    float = 0.01,
    ) -> None:
        super().__init__()
        self.latent_dim  = latent_dim
        self.hidden_dim  = hidden_dim
        self.sigma_embed = sigma_embed
        self.n_fourier   = int(n_fourier)
        self.out_gain    = float(out_gain)

        # ── sigma conditioning ───────────────────────────────────────────────
        # "raw"     : [z || sigma]                      (original behaviour)
        # "fourier" : [z || sin/cos(log sigma * freqs)] (see forward() notes)
        if sigma_embed == "fourier":
            # Geometric frequencies over log-sigma.  log-sigma spans roughly
            # [log 0.01, log 1.0] = [-4.6, 0], so frequencies 1..32 give the
            # MLP a basis in which a 1/sigma-like gain is a linear readout
            # instead of something it has to construct from one raw scalar.
            freqs = 2.0 ** torch.arange(self.n_fourier, dtype=torch.float32)
            self.register_buffer("sigma_freqs", freqs, persistent=False)
            sigma_dim = 2 * self.n_fourier
        elif sigma_embed == "raw":
            sigma_dim = 1
        else:
            raise ValueError(
                f"sigma_embed must be 'raw' or 'fourier', got {sigma_embed!r}"
            )

        in_dim = latent_dim + sigma_dim

        layers: list[nn.Module] = []
        for i in range(n_layers):
            out_dim = hidden_dim if i < n_layers - 1 else latent_dim
            layers.append(nn.Linear(in_dim, out_dim))
            if i < n_layers - 1:
                layers.append(nn.SiLU())
            in_dim = out_dim

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Output scale.  NOTE: the target is eps ~ N(0, I), i.e. ~1.0 per
        # coordinate (norm sqrt(d_z) = 16 at d_z=256).  The historical default
        # gain=0.01 starts the network 100x below that scale, so with lr=3e-4
        # it has to grow its output norm by two orders of magnitude before it
        # can match eps at all; measured ||eps_pred|| was stuck at ~7.3 (vs the
        # required ~16) and flat in sigma.  out_gain is exposed so that this
        # can be tested separately from the sigma-embedding change.
        last = [m for m in self.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.orthogonal_(last.weight, gain=self.out_gain)

    def forward(self, z: Tensor, sigma: Tensor) -> Tensor:
        r"""Compute score s_θ(z, σ) via ε-prediction.

        The raw network predicts the noise ε, and the score is obtained
        structurally:

            s_θ(z, σ) = −ε_θ(z, σ) / σ

        This is the standard NCSN/DDPM reparameterisation.  It matters here
        because the DSM target is −ε/σ, whose norm grows as 1/σ (‖ε‖≈√d_z,
        so ‖target‖ = √d_z/σ, i.e. 16 → 320 for d_z=256 as σ: 1.0 → 0.05).
        Asking an MLP to learn that 20× modulation from σ supplied as one
        raw coordinate among d_z+1 inputs does not work: measured ‖s_θ‖ was
        flat at ≈12 across σ∈[0.05, 1.0] (27× too small at σ=0.05), so the
        Langevin chain degenerated to Brownian motion.  With the 1/σ factor
        made structural the network only has to regress ε, which is O(1) and
        σ-independent in scale.

        The existing NCSN-weighted loss is unchanged and in fact simplifies:

            σ²‖s_θ − (−ε/σ)‖²  =  ‖ε_θ − ε‖²

        Parameters
        ----------
        z     : Tensor [B, d_z]  or  [d_z]   Latent vectors.
        sigma : Tensor [B]       or  scalar   Noise level.

        Returns
        -------
        score : Tensor, same shape as z
        """
        squeeze = z.dim() == 1
        if squeeze:
            z = z.unsqueeze(0)

        B = z.shape[0]

        # Broadcast sigma to [B, 1]
        if sigma.dim() == 0:
            sigma = sigma.expand(B).unsqueeze(-1)
        elif sigma.dim() == 1:
            sigma = sigma.unsqueeze(-1)
        # sigma: [B, 1]

        if self.sigma_embed == "fourier":
            # sin/cos Fourier features of log sigma.  This does not change the
            # eps-parameterisation below (the structural 1/sigma stays); it only
            # gives the MLP a usable representation of sigma.  With sigma as a
            # single raw coordinate among d_z+1 inputs the network could not
            # modulate its output by sigma at all.
            log_sig = torch.log(sigma.clamp_min(1e-6))        # [B, 1]
            ang     = log_sig * self.sigma_freqs.view(1, -1)  # [B, n_fourier]
            sig_feat = torch.cat(
                [torch.sin(ang), torch.cos(ang)], dim=-1
            )                                                 # [B, 2*n_fourier]
        else:
            sig_feat = sigma                                  # [B, 1]

        inp = torch.cat([z, sig_feat], dim=-1)   # [B, d_z + sigma_dim]
        eps_pred = self.net(inp)                 # [B, d_z]  — predicts ε

        # s_θ = −ε_θ / σ   (clamp guards against σ=0 at the end of a schedule)
        score = -eps_pred / sigma.clamp_min(1e-4)

        return score.squeeze(0) if squeeze else score

    def score_at_default_sigma(
        self, z: Tensor, sigma: float = 0.1
    ) -> Tensor:
        """Convenience: score at a single fixed sigma (for hybrid gradient)."""
        sig = torch.tensor(sigma, dtype=z.dtype, device=z.device)
        return self.forward(z, sig)


# ═══════════════════════════════════════════════════════════════════════════════
#  2.  ScoreNet Training Config + Trainer
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ScoreNetConfig:
    """Hyperparameters for ScoreNet training.

    Attributes
    ----------
    beta          : float   Temperature for importance weights w ∝ exp(β·F_norm).
                            Higher β → focuses more on top-F trajectories.
    n_epochs      : int     Training epochs.
    batch_size    : int     Mini-batch size (sampled with importance weights).
    lr            : float   Adam learning rate.
    sigma_min     : float   Minimum noise level for DSM.
    sigma_max     : float   Maximum noise level for DSM.
    n_sigma_levels: int     Number of discrete σ levels (NCSN multi-scale).
    grad_clip     : float   Gradient clipping norm.
    log_every     : int     Print interval (0 = silent).
    """
    beta:           float = 3.0
    n_epochs:       int   = 300
    batch_size:     int   = 256
    lr:             float = 3e-4
    sigma_min:      float = 0.01
    sigma_max:      float = 1.0
    n_sigma_levels: int   = 10
    grad_clip:      float = 1.0
    log_every:      int   = 50


class ScoreNetTrainer:
    r"""Trains ScoreNet offline from D_traj using importance-weighted DSM.

    Usage
    -----
    After Phase 2 produces D_traj = [{'z': Tensor, 'F': float}, ...]:

        trainer = ScoreNetTrainer(
            score_net = ScoreNet(latent_dim=128),
            d_traj    = d_traj,
            config    = ScoreNetConfig(),
            device    = device,
        )
        trainer.fit()
        score_net = trainer.score_net   # trained, ready for Phase 4

    Parameters
    ----------
    score_net : ScoreNet
    d_traj    : list of dicts with keys 'z' (Tensor [d_z]) and 'F' (float).
    config    : ScoreNetConfig
    device    : torch.device | None
    """

    def __init__(
        self,
        score_net: ScoreNet,
        d_traj:    List[dict],
        config:    Optional[ScoreNetConfig] = None,
        device:    Optional[torch.device]   = None,
    ) -> None:
        self.config    = config or ScoreNetConfig()
        self.device    = device or torch.device("cpu")
        self.score_net = score_net.to(self.device)

        # ── Build tensors from D_traj ──────────────────────────────────────
        self.zs = torch.stack(
            [item["z"].detach() for item in d_traj]
        ).to(self.device)                                  # [N, d_z]

        Fs = torch.tensor(
            [float(item["F"]) for item in d_traj],
            dtype=torch.float32, device=self.device
        )                                                  # [N]

        # Importance weights: softmax(β · F_normalized)
        F_norm          = (Fs - Fs.mean()) / (Fs.std() + 1e-8)
        self.log_w      = self.config.beta * F_norm        # [N] unnormalised
        self.weights    = torch.softmax(self.log_w, dim=0) # [N] normalised
        self.N          = len(d_traj)

        self.optimizer  = torch.optim.Adam(
            self.score_net.parameters(), lr=self.config.lr
        )
        self.train_log: List[dict] = []
        # Diagnostics filled in by _dsm_loss_batch (see note there).
        self._last_sigma_buckets: List[tuple] = []
        self._last_eps_norm: float = float("nan")

    def _dsm_loss_batch(self, z_batch: Tensor) -> Tensor:
        r"""Importance-weighted denoising score matching loss.

        L = mean_over_batch [ σ² · ||s_θ(z+σε, σ) − (−ε/σ)||² ]

        The term (−ε/σ) is the target score:
            ∇_{z_noisy} log p_σ(z_noisy | z) = −(z_noisy − z) / σ² = −ε/σ

        Multiplying by σ² (NCSN weighting) equalises gradient magnitudes
        across noise levels.
        """
        cfg = self.config
        B   = z_batch.shape[0]

        # Sample noise level σ
        sigma = torch.empty(B, device=self.device).uniform_(
            cfg.sigma_min, cfg.sigma_max
        )                                                  # [B]

        # Perturb z
        noise   = torch.randn_like(z_batch)                # [B, d_z]
        z_noisy = z_batch + sigma.unsqueeze(-1) * noise    # [B, d_z]

        # Target score: ∇ log p(z_noisy | z) = −noise / sigma
        target = -noise / sigma.unsqueeze(-1)              # [B, d_z]

        # Predict
        s_pred = self.score_net(z_noisy, sigma)            # [B, d_z]

        # NCSN-weighted MSE: σ² · ||pred - target||²
        per_el = sigma.unsqueeze(-1) ** 2 * (s_pred - target) ** 2  # [B, d_z]
        loss   = per_el.mean()

        # ── Diagnostic: loss split by sigma bucket ───────────────────────────
        # Because s_pred = -eps_pred/sigma and target = -eps/sigma, the NCSN
        # weighting cancels exactly and this loss IS the per-coordinate MSE of
        # eps.  Since eps ~ N(0, I), a model that outputs eps_pred == 0 scores
        # exactly 1.0.  The aggregate number therefore hides where the model is
        # useless: if the small-sigma buckets sit at ~1.0 while the large-sigma
        # buckets are near 0, the network is not conditioning on sigma at all.
        # Recorded here (no effect on the loss) and printed in fit().
        with torch.no_grad():
            per_sample = per_el.mean(dim=-1)               # [B]
            edges  = (0.01, 0.05, 0.2, 0.5, 1.0)
            buckets = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (sigma >= lo) & (sigma < hi) if hi < edges[-1] \
                    else (sigma >= lo) & (sigma <= hi)
                n = int(m.sum())
                buckets.append(
                    (lo, hi, n,
                     float(per_sample[m].mean()) if n > 0 else float("nan"))
                )
            self._last_sigma_buckets = buckets
            self._last_eps_norm = float(
                (-s_pred * sigma.unsqueeze(-1)).norm(dim=-1).mean()
            )

        return loss

    def fit(self) -> List[dict]:
        """Train ScoreNet for config.n_epochs epochs.

        Returns
        -------
        list[dict]  training log.
        """
        cfg = self.config
        self.score_net.train()

        for epoch in range(1, cfg.n_epochs + 1):
            # Importance-weighted sampling
            idx = torch.multinomial(
                self.weights,
                num_samples=min(cfg.batch_size, self.N),
                replacement=True,
            )
            z_batch = self.zs[idx]                         # [B, d_z]

            loss = self._dsm_loss_batch(z_batch)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.score_net.parameters(), cfg.grad_clip
            )
            self.optimizer.step()

            if cfg.log_every > 0 and epoch % cfg.log_every == 0:
                entry = {"epoch": epoch, "dsm_loss": loss.item()}
                # Attach the sigma-bucket breakdown + ||eps_pred||.
                # Reference points: dsm_loss == 1.0 means "predicts zero";
                # ||eps_pred|| should be ~sqrt(d_z) (16.0 at d_z=256).
                for lo, hi, n, v in self._last_sigma_buckets:
                    entry[f"dsm_s{lo:g}_{hi:g}"] = v
                    entry[f"n_s{lo:g}_{hi:g}"]   = n
                entry["eps_norm"] = self._last_eps_norm
                self.train_log.append(entry)
                _bk = "  ".join(
                    f"s[{lo:g},{hi:g}]={v:.3f}(n={n})"
                    for lo, hi, n, v in self._last_sigma_buckets
                )
                print(
                    f"  [ScoreNet epoch {epoch:4d}/{cfg.n_epochs}] "
                    f"dsm_loss={loss.item():.5f}  "
                    f"||eps_pred||={self._last_eps_norm:.2f}"
                    f" (target ~{self.zs.shape[1] ** 0.5:.1f})"
                )
                if _bk:
                    print(f"      by sigma: {_bk}   [1.000 = predicts zero]")

        self.score_net.eval()
        return self.train_log


# ═══════════════════════════════════════════════════════════════════════════════
#  3.  Langevin Dynamics — CEM warm-start population
# ═══════════════════════════════════════════════════════════════════════════════

def langevin_sample(
    score_net:   ScoreNet,
    n_samples:   int,
    d_z:         int,
    n_steps:     int   = 60,
    step_size:   float = 0.01,
    sigma_start: float = 1.0,
    sigma_end:   float = 0.05,
    noise_scale: float = 1.0,
    device:      Optional[torch.device] = None,
    seed:        Optional[int]          = None,
    z_start:     Optional[Tensor]       = None,
    schedule:    str   = "const",
    ncsn_rate:   float = 0.2,
    max_norm:    float = 0.0,
) -> Tensor:
    r"""Annealed Langevin Dynamics to sample from p_good(z).

    Algorithm (Annealed SGLD):
        Linearly anneal σ from sigma_start → sigma_end.
        At each step t:
            z_{t+1} = z_t + step_size · s_θ(z_t, σ_t)
                            + √(2 · step_size) · noise_scale · ξ_t

    Parameters
    ----------
    score_net   : ScoreNet   Trained score model.
    n_samples   : int        Number of parallel chains.
    d_z         : int        Latent dimension.
    n_steps     : int        Number of Langevin steps (default 60).
    step_size   : float      Step size ε (default 0.01).
    sigma_start : float      Initial noise level for annealing (default 1.0).
    sigma_end   : float      Final noise level (default 0.05).
    noise_scale : float      Multiplier on Langevin noise (default 1.0).
    device      : torch.device | None
    seed        : int | None
    z_start     : Tensor [d_z] or [n_samples, d_z] | None
        Initial point(s) for the chains.  ``None`` keeps the historical
        behaviour ``z ~ N(0, I)``, whose norm is √d_z.

        Why this knob exists.  The score is produced by ε-prediction
        (s = −ε/σ), and ε is only ever trained on inputs of the form
        ``z_data + σ·ε`` with ‖ε‖≈√d_z.  A point at distance ``d`` from the
        data manifold is therefore in-distribution for the network only
        while ``σ ≳ d/√d_z``; below that σ the required ‖ε‖ = d/σ exceeds
        anything the MLP emits and the field magnitude stalls.  Measured on
        lastfm (d_z=256): ‖ε_pred‖ was flat at ≈7.3 across σ∈[0.05, 1.0]
        while the value required at d=5.9, σ=0.05 is 118 — 16× short.  The
        direction was fine (cosine to the elite centre = +0.81 at every σ,
        64/64 chains positive); only the magnitude was missing.  With
        ``z ~ N(0,I)`` the chain starts at d≈16.2, i.e. σ_crossover ≈ 1.01
        > sigma_start, so it is out-of-distribution from the very first
        step and the usable travel budget (≈11.2) cannot cover the distance
        (16.2) — it stalls at d≈5.9, which is what was observed.  Starting
        the chain inside the elite basin removes the problem at the source.
    schedule : {"const", "ncsn"}
        ``"const"`` is the historical behaviour: σ annealed *linearly* and a
        *constant* step ``step_size`` at every level.  That combination never
        contracts.  With a constant step the injected noise per coordinate is
        √(2·step_size)·noise_scale — 0.141 at the defaults, independent of σ —
        so the cloud keeps a σ-independent radius.  Measured consequence: the
        chain sat at ‖z−μ_elite‖≈4.0 while being queried at σ=0.05, where the
        network has only ever seen points at distance σ·√d_z = 0.8.  Being 5×
        outside the training support, the field is meaningless there, which is
        also why the raw per-coordinate σ of the resulting cloud froze at
        ≈0.25 regardless of the data.

        ``"ncsn"`` uses the standard annealed-Langevin coupling: σ geometric,
        and ``α_i = ncsn_rate · σ_i²``.  The drift α·s = α(z*−z)/σ² then has a
        σ-independent relaxation rate ``ncsn_rate``, and the injected noise
        √(2α_i) = σ_i·√(2·ncsn_rate) shrinks with σ, so the stationary radius
        at level i is σ_i·√d_z — exactly the distance the network was trained
        on at that σ.  The chain stays in-support at every level and ends at
        0.8 instead of 4.0.  Note ``step_size`` is *ignored* in this mode;
        ``ncsn_rate`` replaces it and must stay below 1 for stability (the
        historical ``step_size=0.01`` would correspond to a rate of
        0.01/0.05² = 4.0, i.e. divergent).
    ncsn_rate : float
        Relaxation rate per step for ``schedule="ncsn"``.  Default 0.2 gives a
        relaxation time of ~5 steps, so the 60-step budget covers all levels.
    max_norm : float
        Per-chain divergence guard; ``0.0`` (default) disables it, preserving
        the historical behaviour exactly.

        Why it is needed.  A *learned* score field is not the gradient of any
        potential, so nothing bounds an individual chain: it can enter a
        region where the predicted ε is simultaneously large and mis-directed
        and then run away, even while the ensemble as a whole converges.
        Measured on lfr (d_z=256, schedule="ncsn", ncsn_rate=0.2, ScoreNet
        trained 20 000 epochs to dsm_loss=0.194, ‖ε_pred‖=12.96): 59 of 60
        chains ended at ‖z‖≈8.8 with median ‖z−μ_elite‖=4.51 — exactly the
        contraction the ncsn coupling is supposed to produce — while a single
        chain reached 8.2e5.  Because the caller summarises the ensemble with
        a mean and a std, that one row moved the centre to 1.38e4 and the
        per-coordinate σ to 5.1e3, and CEM then sampled a ball of radius
        1.05e5 in which the decoder saturates: all 60 candidates decoded to
        the *same* seed set (mean==elite==best==3.4840, i.e. below the D_traj
        elite 3.5900).  A 1-in-60 numerical event therefore erased the entire
        Phase-3.5 contribution.

        What it does.  Non-finite rows are restored to their previous value
        and over-long rows are projected back onto the ball of radius
        ``max_norm``.  The row count is left unchanged, so every caller still
        receives ``[n_samples, d_z]``.  A reasonable cap is a few times
        √d_z (the norm of a draw from the N(0,I) prior): 48 at d_z=256, which
        is 3× the prior norm and ~6.6× the measured elite-centre norm 7.26.
        Note this is a guard, not a fix for a systematically wrong field — if
        many rows are clipped, the schedule or ``ncsn_rate`` is wrong.

    Returns
    -------
    z : Tensor [n_samples, d_z]
    """
    if schedule not in ("const", "ncsn"):
        raise ValueError(
            f"schedule must be 'const' or 'ncsn', got {schedule!r}"
        )
    if device is None:
        device = next(score_net.parameters()).device

    if seed is not None:
        torch.manual_seed(seed)

    score_net.eval()

    if z_start is None:
        z = torch.randn(n_samples, d_z, device=device)
    else:
        z0 = z_start.detach().to(device)
        if z0.dim() == 1:
            z0 = z0.unsqueeze(0).expand(n_samples, -1)
        if z0.shape != (n_samples, d_z):
            raise ValueError(
                f"z_start has shape {tuple(z0.shape)}, expected "
                f"({n_samples}, {d_z}) or ({d_z},)"
            )
        z = z0.clone()
    if schedule == "ncsn":
        # Geometric in sigma (standard for annealed Langevin / NCSN).
        sigmas = torch.exp(
            torch.linspace(
                math.log(max(sigma_start, 1e-8)),
                math.log(max(sigma_end, 1e-8)),
                n_steps, device=device,
            )
        )
    else:
        sigmas = torch.linspace(sigma_start, sigma_end, n_steps, device=device)

    _n_rescued = 0
    _n_clipped = 0
    with torch.no_grad():
        for sigma in sigmas:
            sigma_batch = sigma.expand(n_samples)
            score = score_net(z, sigma_batch)
            noise = torch.randn_like(z)
            if schedule == "ncsn":
                # alpha_i = rate * sigma_i^2  ->  relaxation rate is constant
                # in i, and the injected noise sigma_i*sqrt(2*rate) shrinks
                # with sigma, so the stationary radius tracks sigma_i*sqrt(d_z).
                alpha = ncsn_rate * float(sigma) ** 2
            else:
                alpha = step_size
            z_prev = z
            z = (
                z
                + alpha * score
                + math.sqrt(2 * alpha) * noise_scale * noise
            )
            if max_norm > 0.0:
                # Divergence guard, applied per chain and per step so a
                # runaway is caught at the step it starts rather than after
                # it has reached 1e5.  Row count is preserved by design (see
                # the max_norm docstring): rows are repaired in place, never
                # removed, because callers size their population from
                # n_samples (CEM uses pop_size).
                _bad = ~torch.isfinite(z).all(dim=1)
                if bool(_bad.any()):
                    z = torch.where(_bad.unsqueeze(-1), z_prev, z)
                    _n_rescued += int(_bad.sum())
                _nrm  = z.norm(dim=1, keepdim=True)
                _over = (_nrm > max_norm).squeeze(-1)
                if bool(_over.any()):
                    z = torch.where(
                        _over.unsqueeze(-1),
                        z * (max_norm / _nrm.clamp_min(1e-12)),
                        z,
                    )
                    _n_clipped += int(_over.sum())

    if max_norm > 0.0 and (_n_rescued or _n_clipped):
        print(f"  [langevin] divergence guard: {_n_clipped} row-step(s) "
              f"projected to ||z||<={max_norm:g}, {_n_rescued} non-finite "
              f"row-step(s) restored  "
              f"(budget {n_steps} steps x {n_samples} chains)")

    return z.detach()


# ═══════════════════════════════════════════════════════════════════════════════
#  4.  Hybrid Reward Helper
# ═══════════════════════════════════════════════════════════════════════════════

def score_alignment_reward(
    z:         Tensor,
    z_prime:   Tensor,
    score_net: ScoreNet,
    sigma:     float = 0.1,
) -> float:
    r"""Dense reward from score alignment: r_score = cosine(s_θ(z,σ), Δz).

    R_hybrid = α · R_vphi  +  (1-α) · r_score
    """
    score_net.eval()
    with torch.no_grad():
        sig   = torch.tensor(sigma, dtype=z.dtype, device=z.device)
        score = score_net(z.unsqueeze(0), sig.unsqueeze(0)).squeeze(0)
        delta = z_prime - z
        align = F.cosine_similarity(
            score.unsqueeze(0), delta.unsqueeze(0), dim=-1
        ).item()
    return align


def adaptive_alpha(
    epsilon:    float,
    f_current:  float,
    f_prev:     float,
    alpha_min:  float = 0.2,
    alpha_max:  float = 0.65,
) -> float:
    r"""Compute hybrid weight α for V_phi vs score guidance.

    α = weight on V_phi reward;  (1-α) = weight on score-alignment reward.
    """
    improving = (f_current - f_prev) > 1e-3

    if epsilon > 0.4:
        return alpha_min

    elif epsilon > 0.1:
        return 0.40 if improving else 0.30

    else:
        return alpha_max if improving else 0.50


# ═══════════════════════════════════════════════════════════════════════════════
#  5.  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    print("=" * 64)
    print("  score_net.py — Smoke Tests")
    print("=" * 64)

    torch.manual_seed(0)
    d_z = 16
    B   = 8
    N   = 50

    net   = ScoreNet(latent_dim=d_z, hidden_dim=32, n_layers=3)
    z     = torch.randn(B, d_z)
    sigma = torch.rand(B) * 0.9 + 0.1
    out   = net(z, sigma)
    assert out.shape == (B, d_z)
    print(f"✓ Test 1  forward (batch):     shape={tuple(out.shape)}")

    z1 = torch.randn(d_z)
    s1 = torch.tensor(0.1)
    o1 = net(z1, s1)
    assert o1.shape == (d_z,)
    print(f"✓ Test 2  forward (single):    shape={tuple(o1.shape)}")

    d_traj = [
        {"z": torch.randn(d_z), "F": float(torch.rand(1).item() * 0.5 + 0.5)}
        for _ in range(N)
    ]
    trainer = ScoreNetTrainer(
        score_net = ScoreNet(latent_dim=d_z, hidden_dim=32),
        d_traj    = d_traj,
        config    = ScoreNetConfig(n_epochs=20, batch_size=16, log_every=10),
    )
    log = trainer.fit()
    assert len(log) > 0
    print(f"✓ Test 3  training:            final_loss={log[-1]['dsm_loss']:.5f}")

    net2    = trainer.score_net
    samples = langevin_sample(net2, n_samples=10, d_z=d_z, n_steps=5, seed=42)
    assert samples.shape == (10, d_z)
    print(f"✓ Test 4  langevin_sample:     shape={tuple(samples.shape)}")

    z_a = torch.randn(d_z)
    z_b = torch.randn(d_z)
    r   = score_alignment_reward(z_a, z_b, net2)
    assert -1.0 <= r <= 1.0
    print(f"✓ Test 5  score_alignment_reward: r={r:.4f}")

    a1 = adaptive_alpha(0.5, 0.6, 0.5)
    a2 = adaptive_alpha(0.2, 0.7, 0.65)
    a3 = adaptive_alpha(0.05, 0.8, 0.79)
    assert a1 < a2 < a3
    print(f"✓ Test 6  adaptive_alpha:      early={a1:.2f} mid={a2:.2f} late={a3:.2f}")

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    _smoke_test()
