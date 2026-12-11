"""
value_net.py — Value Network V_φ for G_IM (Generative Influence Maximization).

Maps to ``src/models/value_net.py`` in the deployment plan.

Role in the pipeline
────────────────────
V_φ is a lightweight MLP that predicts F(S) ≈ Σ_c ln(1 + σ_c(S)) from the
mean-pooled GATv2 embedding of a seed set.  It is the **Tier 2 evaluator**:

    Tier 1  →  GNN score  (~0 ms)   — coarse filtering
    Tier 2  →  V_φ proxy  (~1 ms)   — trajectory construction (Phase 2B)   ← HERE
    Tier 3  →  MC / GRR   (~1–5 s)  — ground-truth at endpoints

Lifecycle across phases
───────────────────────
  Phase 2 Stage A   Bootstrap V_φ on 4 MC-verified seed sets (MSE loss).
  Phase 2 Stage B   Use V_φ to score all trajectory midpoints (zero MC cost).
  Phase 2 Stage C   Verify endpoints with MC; online-update V_φ if drift > δ.
  Phase 2 Stage D   Retrain V_φ on ~24 points with weighted loss
                    (endpoints w=1.0, midpoints w=0.3).
  Phase 3           CVAE loss includes  λ · V_φ(S_decoded)  as quality guidance.
  Phase 4           RL reward  R = V_φ(S') − V_φ(S).

Architecture (default)
──────────────────────
    h_S ∈ ℝ^d  →  Linear(d, 256)  →  ReLU
                →  Linear(256, 128) →  ReLU
                →  Linear(128, 1)            →  scalar score

Optionally concatenate graph context h_G for conditional scoring:
    [h_S ‖ h_G] ∈ ℝ^{2d}  →  same MLP shape but with input_dim = 2d
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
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
        pass  # string-literal type hints

# Run-budget counters (M1).  V_phi is the *surrogate* scoring route: candidates
# it rejects never cost a Monte Carlo simulation, so they are invisible in the
# MC budget yet are still candidates the method considered.  Counted in
# predict / predict_batch only — training forward passes are not candidate
# evaluations and must not inflate the figure.
try:
    from utils.run_counters import bump as _ctr_bump
except Exception:
    try:
        from run_counters import bump as _ctr_bump
    except Exception:
        def _ctr_bump(*_a, **_k) -> None:  # type: ignore[misc]
            return None


# ═══════════════════════════════════════════════════════════════════════════════
#  1.  compute_seed_embedding  — h_S from node embeddings + seed set
# ═══════════════════════════════════════════════════════════════════════════════

def compute_seed_embedding(
    h_v: Tensor,
    seed_set: "SeedSet",
) -> Tensor:
    """Mean-pool node embeddings of seed nodes to produce h_S.

    This is the canonical feature extraction for V_φ, matching the
    deployment plan:  h_S = MEAN_POOL({h_v : v ∈ S}).

    Parameters
    ----------
    h_v : Tensor [N, d]
        Node embedding matrix from GATv2 (Phase 1 output).
    seed_set : SeedSet
        Seed node ids.

    Returns
    -------
    Tensor [d]
        Mean-pooled embedding.  Returns a zero vector if the seed set
        is empty (safe for downstream MLP — no NaN).
    """
    if seed_set.k == 0:
        return torch.zeros(h_v.size(1), dtype=h_v.dtype, device=h_v.device)

    idx = torch.tensor(sorted(seed_set.nodes), dtype=torch.long, device=h_v.device)
    return h_v[idx].mean(dim=0)  # [d]


def compute_seed_embedding_batch(
    h_v: Tensor,
    seed_sets: Sequence["SeedSet"],
) -> Tensor:
    """Batched version: returns [B, d] for a list of seed sets.

    Uses zero-padded index gather + mask to avoid a Python for-loop
    over the batch.

    Parameters
    ----------
    h_v : Tensor [N, d]
    seed_sets : sequence of SeedSet  (length B)

    Returns
    -------
    Tensor [B, d]
    """
    B = len(seed_sets)
    d = h_v.size(1)
    device = h_v.device

    if B == 0:
        return torch.empty(0, d, dtype=h_v.dtype, device=device)

    # Find max seed set size for padding
    max_k = max(ss.k for ss in seed_sets) if seed_sets else 0
    if max_k == 0:
        return torch.zeros(B, d, dtype=h_v.dtype, device=device)

    # Build padded index matrix [B, max_k] and mask [B, max_k]
    idx_pad = torch.zeros(B, max_k, dtype=torch.long, device=device)
    mask = torch.zeros(B, max_k, dtype=torch.bool, device=device)

    for i, ss in enumerate(seed_sets):
        nodes = sorted(ss.nodes)
        k = len(nodes)
        if k > 0:
            idx_pad[i, :k] = torch.tensor(nodes, dtype=torch.long, device=device)
            mask[i, :k] = True

    # Gather: [B, max_k, d]
    gathered = h_v[idx_pad]  # safe: padded indices are 0, masked out below

    # Masked mean pooling
    mask_f = mask.unsqueeze(-1).float()  # [B, max_k, 1]
    summed = (gathered * mask_f).sum(dim=1)  # [B, d]
    counts = mask_f.sum(dim=1).clamp(min=1.0)  # [B, 1]  avoid /0

    return summed / counts  # [B, d]


# ═══════════════════════════════════════════════════════════════════════════════
#  2.  ValueNetwork  — the MLP  V_φ
# ═══════════════════════════════════════════════════════════════════════════════

class ValueNetwork(nn.Module):
    """Lightweight MLP proxy for F(S) ≈ Σ_c ln(1 + σ_c(S)).

    Parameters
    ----------
    embed_dim : int
        Dimension of seed embedding h_S (= d from GATv2, default 128).
    hidden_dims : tuple[int, ...]
        Hidden layer widths.  Default (256, 128) matches the deployment plan.
    use_context : bool
        If True, input is [h_S ‖ h_G] of dimension 2·embed_dim.
        Used when graph-level context improves prediction accuracy.
    dropout : float
        Dropout rate between hidden layers (0.0 = off).
    """

    def __init__(
        self,
        embed_dim: int = 128,
        hidden_dims: Tuple[int, ...] = (256, 128),
        use_context: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dims = hidden_dims
        self.use_context = use_context

        input_dim = embed_dim * 2 if use_context else embed_dim

        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))

        self.mlp = nn.Sequential(*layers)

        # Xavier initialisation for stable early training
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        h_S: Tensor,
        h_G: Optional[Tensor] = None,
    ) -> Tensor:
        """Predict F(S) from seed embedding.

        Parameters
        ----------
        h_S : Tensor [d] or [B, d]
            Mean-pooled seed embedding.
        h_G : Tensor [d] or [B, d] | None
            Graph-level context (required if ``use_context=True``).

        Returns
        -------
        Tensor []  or  [B]
            Scalar score(s).
        """
        if self.use_context:
            if h_G is None:
                raise ValueError("h_G is required when use_context=True")
            x = torch.cat([h_S, h_G], dim=-1)
        else:
            x = h_S

        out = self.mlp(x).squeeze(-1)  # remove last dim [B,1]->[B] or [1]->[]
        return out

    def predict(
        self,
        h_v: Tensor,
        seed_set: "SeedSet",
        h_G: Optional[Tensor] = None,
    ) -> float:
        """Convenience: embedding + forward in one call (single seed set).

        Returns a Python float (no gradient).
        """
        _ctr_bump("vphi_evals", 1)
        with torch.no_grad():
            h_S = compute_seed_embedding(h_v, seed_set)
            score = self.forward(h_S.unsqueeze(0), h_G.unsqueeze(0) if h_G is not None else None)
        return score.item()

    def predict_batch(
        self,
        h_v: Tensor,
        seed_sets: Sequence["SeedSet"],
        h_G: Optional[Tensor] = None,
    ) -> List[float]:
        """Convenience: batch embedding + forward (no gradient)."""
        _ctr_bump("vphi_evals", len(seed_sets))
        with torch.no_grad():
            h_S_batch = compute_seed_embedding_batch(h_v, seed_sets)  # [B, d]
            if h_G is not None:
                h_G_batch = h_G.unsqueeze(0).expand(len(seed_sets), -1)
            else:
                h_G_batch = None
            scores = self.forward(h_S_batch, h_G_batch)
        return scores.tolist()

    def __repr__(self) -> str:
        ctx = "+ctx" if self.use_context else ""
        return f"ValueNetwork(d={self.embed_dim}{ctx}, hidden={self.hidden_dims})"


# ═══════════════════════════════════════════════════════════════════════════════
#  3.  Target normaliser for stable training
# ═══════════════════════════════════════════════════════════════════════════════

class RunningNormalizer:
    """Online Welford normaliser for F(S) targets.

    The deployment plan trains V_φ on as few as 4 initial points
    (Stage 2A) and later on ~24 points (Stage 2D).  A running mean/std
    normaliser avoids numerical instability when target magnitudes vary
    across datasets (e.g. Email vs Skitter).

    Usage
    -----
    >>> norm = RunningNormalizer()
    >>> targets_n = norm.normalize(raw_targets)    # for loss computation
    >>> predictions_raw = norm.denormalize(pred_n) # for interpretation
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self._count: int = 0
        self._mean: float = 0.0
        self._M2: float = 0.0  # sum of (x - mean)^2

    @property
    def mean(self) -> float:
        return self._mean

    @property
    def std(self) -> float:
        if self._count < 2:
            return 1.0
        return math.sqrt(self._M2 / self._count) + self.eps

    def update(self, values: Tensor) -> None:
        """Incorporate a batch of raw F(S) values into running stats."""
        for x in values.detach().cpu().tolist():
            self._count += 1
            delta = x - self._mean
            self._mean += delta / self._count
            delta2 = x - self._mean
            self._M2 += delta * delta2

    def normalize(self, values: Tensor) -> Tensor:
        """z-score normalise: (x - μ) / σ."""
        return (values - self._mean) / self.std

    def denormalize(self, values: Tensor) -> Tensor:
        """Inverse z-score: x * σ + μ."""
        return values * self.std + self._mean

    def state_dict(self) -> Dict[str, float]:
        return {"count": float(self._count), "mean": self._mean, "M2": self._M2}

    def load_state_dict(self, d: Dict[str, float]) -> None:
        self._count = int(d["count"])
        self._mean = d["mean"]
        self._M2 = d["M2"]

    def __repr__(self) -> str:
        return f"RunningNormalizer(n={self._count}, μ={self._mean:.4f}, σ={self.std:.4f})"


# ═══════════════════════════════════════════════════════════════════════════════
#  4.  ValueNetTrainer — full training loop
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrainConfig:
    """Hyperparameters for V_φ training."""
    lr: float = 5e-4
    weight_decay: float = 1e-5
    epochs: int = 200
    batch_size: int = 32
    patience: int = 30          # early stopping
    normalize_targets: bool = True
    log_every: int = 50
    lambda_rank: float = 0.5    # weight for pairwise RankNet loss (0 = disabled)
    rank_pairs_per_batch: int = 32  # random pairs sampled per batch for ranking


class ValueNetTrainer:
    """End-to-end trainer for V_φ with weighted MSE and target normalisation.

    The deployment plan specifies:
      - Stage 2A: bootstrap on 4 points (small batch, many epochs)
      - Stage 2D: retrain on ~24 points with sample weights
                  (endpoints w=1.0, midpoints w=0.3)
      - Phase 3 : CVAE loss includes λ·V_φ(S_decoded); V_φ frozen or fine-tuned
      - Online update in Stage 2C when MC verification deviates

    Parameters
    ----------
    model : ValueNetwork
    config : TrainConfig
    device : torch.device
    """

    def __init__(
        self,
        model: ValueNetwork,
        config: Optional[TrainConfig] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config or TrainConfig()
        self.device = device or torch.device("cpu")
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.normalizer = RunningNormalizer()
        self.best_state: Optional[Dict] = None
        self.train_losses: List[float] = []

    def fit(
        self,
        h_S_batch: Tensor,
        targets: Tensor,
        sample_weights: Optional[Tensor] = None,
        h_G_batch: Optional[Tensor] = None,
    ) -> List[float]:
        """Train V_φ on a dataset of (h_S, F(S)) pairs.

        Parameters
        ----------
        h_S_batch : Tensor [N_samples, d]
            Pre-computed seed embeddings.
        targets : Tensor [N_samples]
            Ground-truth F(S) values from Tier 3 MC evaluation.
        sample_weights : Tensor [N_samples] | None
            Per-sample importance weights.  Deployment plan Stage 2D:
            endpoints w=1.0, midpoints w=0.3.
        h_G_batch : Tensor [N_samples, d] | None
            Graph context (if model.use_context=True).

        Returns
        -------
        list[float]
            Loss curve (one value per epoch).
        """
        cfg = self.config
        N = h_S_batch.size(0)

        h_S_batch = h_S_batch.to(self.device)
        targets = targets.to(self.device).float()
        if sample_weights is not None:
            sample_weights = sample_weights.to(self.device).float()
        if h_G_batch is not None:
            h_G_batch = h_G_batch.to(self.device)

        # ── normalise targets ────────────────────────────────────────────
        if cfg.normalize_targets:
            self.normalizer.update(targets)
            targets_n = self.normalizer.normalize(targets)
        else:
            targets_n = targets

        # ── training loop ────────────────────────────────────────────────
        self.model.train()
        best_loss = float("inf")
        patience_counter = 0
        self.train_losses = []

        for epoch in range(1, cfg.epochs + 1):
            # Mini-batch iteration (or full-batch if N ≤ batch_size)
            perm = torch.randperm(N, device=self.device)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, N, cfg.batch_size):
                end = min(start + cfg.batch_size, N)
                idx = perm[start:end]

                h_S_b = h_S_batch[idx]
                t_b = targets_n[idx]
                h_G_b = h_G_batch[idx] if h_G_batch is not None else None
                w_b = sample_weights[idx] if sample_weights is not None else None

                pred = self.model(h_S_b, h_G_b)  # [B]
                residual = (pred - t_b) ** 2      # [B]

                if w_b is not None:
                    mse_loss = (residual * w_b).mean()
                else:
                    mse_loss = residual.mean()

                # Pairwise RankNet loss — directly optimises ranking quality.
                # Samples K random pairs (i, j) where target_i > target_j and
                # penalises pred_i ≤ pred_j.
                rank_loss = torch.tensor(0.0, device=self.device)
                B = pred.size(0)
                if cfg.lambda_rank > 0 and B >= 2:
                    n_pairs = min(cfg.rank_pairs_per_batch, B * (B - 1) // 2)
                    ri = torch.randint(0, B, (n_pairs,), device=self.device)
                    rj = torch.randint(0, B, (n_pairs,), device=self.device)
                    valid = ri != rj
                    ri, rj = ri[valid], rj[valid]
                    if ri.numel() > 0:
                        diff_t = t_b[ri] - t_b[rj]          # positive = i better
                        diff_p = pred[ri] - pred[rj]
                        rank_loss = torch.nn.functional.softplus(-diff_t.sign() * diff_p).mean()

                loss = mse_loss + cfg.lambda_rank * rank_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            self.train_losses.append(avg_loss)

            # ── early stopping ───────────────────────────────────────────
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                self.best_state = copy.deepcopy(self.model.state_dict())
            else:
                patience_counter += 1

            if patience_counter >= cfg.patience:
                if cfg.log_every > 0:
                    print(f"  Early stop at epoch {epoch} (best loss={best_loss:.6f})")
                break

            if cfg.log_every > 0 and epoch % cfg.log_every == 0:
                print(f"  Epoch {epoch:4d}  loss={avg_loss:.6f}  best={best_loss:.6f}")

        # Restore best model
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        self.model.eval()
        return self.train_losses

    def online_update(
        self,
        h_S: Tensor,
        target: float,
        h_G: Optional[Tensor] = None,
        lr_multiplier: float = 0.1,
        n_steps: int = 5,
    ) -> float:
        """Stage 2C: single-sample online fine-tune when MC deviates.

        Performs a few gradient steps on a single (h_S, F_mc) pair using
        a reduced learning rate.  Returns the final per-sample loss.
        """
        self.model.train()
        h_S = h_S.unsqueeze(0).to(self.device)
        h_G_b = h_G.unsqueeze(0).to(self.device) if h_G is not None else None
        t = torch.tensor([target], dtype=torch.float32, device=self.device)

        # FIX #8: Always update normalizer first, then normalize consistently.
        # If not enough data yet, skip update to avoid destabilizing model
        # (model was trained on normalized targets; mixing scales destroys it).
        self.normalizer.update(t)
        if self.normalizer._count >= 2:
            t_n = self.normalizer.normalize(t)
        else:
            # Not enough statistics yet — skip this online update safely
            self.model.eval()
            return 0.0

        lr_orig = self.optimizer.param_groups[0]["lr"]
        self.optimizer.param_groups[0]["lr"] = lr_orig * lr_multiplier

        final_loss = 0.0
        for _ in range(n_steps):
            pred = self.model(h_S, h_G_b)
            loss = ((pred - t_n) ** 2).mean()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            final_loss = loss.item()

        self.optimizer.param_groups[0]["lr"] = lr_orig
        self.model.eval()
        return final_loss

    def evaluate(
        self,
        h_S_batch: Tensor,
        targets: Tensor,
        h_G_batch: Optional[Tensor] = None,
    ) -> Dict[str, float]:
        """Compute evaluation metrics (MSE, MAE, R²) in original scale."""
        self.model.eval()
        h_S_batch = h_S_batch.to(self.device)
        targets = targets.to(self.device).float()
        h_G_batch = h_G_batch.to(self.device) if h_G_batch is not None else None

        with torch.no_grad():
            pred_n = self.model(h_S_batch, h_G_batch)

            # Denormalise to original scale
            if self.config.normalize_targets and self.normalizer._count >= 2:
                pred = self.normalizer.denormalize(pred_n)
            else:
                pred = pred_n

            mse = ((pred - targets) ** 2).mean().item()
            mae = (pred - targets).abs().mean().item()

            ss_res = ((targets - pred) ** 2).sum().item()
            ss_tot = ((targets - targets.mean()) ** 2).sum().item()
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        return {"mse": mse, "mae": mae, "r2": r2}

    def save(self, path: str) -> None:
        """Save model + normaliser state."""
        torch.save({
            "model_state": self.model.state_dict(),
            "normalizer": self.normalizer.state_dict(),
            "config": {
                "embed_dim": self.model.embed_dim,
                "hidden_dims": self.model.hidden_dims,
                "use_context": self.model.use_context,
            },
        }, path)

    def load(self, path: str) -> None:
        """Load model + normaliser state."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.normalizer.load_state_dict(ckpt["normalizer"])
        self.model.eval()


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    """Verify all components on synthetic data."""

    print("=" * 64)
    print("  value_net.py — Smoke Tests")
    print("=" * 64)

    d = 128   # embedding dim (matches deployment plan)
    N = 20    # nodes
    torch.manual_seed(42)

    # ── fake node embeddings (Phase 1 output) ────────────────────────────
    h_v = torch.randn(N, d)

    # Minimal SeedSet stub if import failed
    try:
        from core.types import SeedSet
    except ImportError:
        class SeedSet:  # type: ignore[no-redef]
            def __init__(self, nodes):
                self.nodes = nodes
            @property
            def k(self):
                return len(self.nodes)

    # ── Test 1: compute_seed_embedding ───────────────────────────────────
    s = SeedSet(nodes={0, 3, 7})
    h_S = compute_seed_embedding(h_v, s)
    assert h_S.shape == (d,)
    expected = h_v[[0, 3, 7]].mean(dim=0)
    assert torch.allclose(h_S, expected)
    print(f"✓ Test 1  compute_seed_embedding:   shape={tuple(h_S.shape)}")

    # ── Test 2: empty seed set → zero vector ─────────────────────────────
    h_empty = compute_seed_embedding(h_v, SeedSet(nodes=set()))
    assert torch.all(h_empty == 0)
    print("✓ Test 2  empty seed → zero vector")

    # ── Test 3: compute_seed_embedding_batch ─────────────────────────────
    seeds = [SeedSet(nodes={0, 1}), SeedSet(nodes={5}), SeedSet(nodes=set())]
    h_batch = compute_seed_embedding_batch(h_v, seeds)
    assert h_batch.shape == (3, d)
    assert torch.allclose(h_batch[0], h_v[[0, 1]].mean(dim=0))
    assert torch.allclose(h_batch[1], h_v[5])
    assert torch.all(h_batch[2] == 0)
    print(f"✓ Test 3  batch embedding:          shape={tuple(h_batch.shape)}")

    # ── Test 4: ValueNetwork forward ─────────────────────────────────────
    model = ValueNetwork(embed_dim=d, hidden_dims=(256, 128))
    out = model(h_S.unsqueeze(0))  # [1] -> scalar
    assert out.shape == (1,), f"Expected shape (1,), got {out.shape}"
    print(f"✓ Test 4  ValueNetwork forward:     score={out.item():.4f}")

    # ── Test 5: batch forward ────────────────────────────────────────────
    B = 8
    h_S_b = torch.randn(B, d)
    out_b = model(h_S_b)
    assert out_b.shape == (B,)
    print(f"✓ Test 5  batch forward [B={B}]:     shape={tuple(out_b.shape)}")

    # ── Test 6: with context ─────────────────────────────────────────────
    model_ctx = ValueNetwork(embed_dim=d, use_context=True)
    h_G = torch.randn(d)
    out_ctx = model_ctx(h_S.unsqueeze(0), h_G.unsqueeze(0))
    assert out_ctx.shape == (1,)
    print(f"✓ Test 6  context mode:             score={out_ctx.item():.4f}")

    # ── Test 7: predict convenience ──────────────────────────────────────
    score = model.predict(h_v, s)
    assert isinstance(score, float)
    print(f"✓ Test 7  predict (no grad):        score={score:.4f}")

    # ── Test 8: predict_batch ────────────────────────────────────────────
    scores = model.predict_batch(h_v, seeds)
    assert len(scores) == 3
    print(f"✓ Test 8  predict_batch:            scores={[f'{s:.4f}' for s in scores]}")

    # ── Test 9: RunningNormalizer ────────────────────────────────────────
    norm = RunningNormalizer()
    vals = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    norm.update(vals)
    assert abs(norm.mean - 3.0) < 1e-6
    n = norm.normalize(vals)
    dn = norm.denormalize(n)
    assert torch.allclose(vals, dn, atol=1e-5)
    print(f"✓ Test 9  RunningNormalizer:        μ={norm.mean:.2f}, σ={norm.std:.4f}")

    # ── Test 10: ValueNetTrainer.fit ─────────────────────────────────────
    # Generate synthetic training data: 24 samples (mimics Stage 2D)
    N_train = 24
    h_S_train = torch.randn(N_train, d)
    # Synthetic targets: linear function of first 3 dims (learnable)
    true_w = torch.randn(d)
    targets_train = h_S_train @ true_w + 0.1 * torch.randn(N_train)

    # Weights: endpoints (first 4 and last 4) = 1.0, midpoints = 0.3
    weights = torch.full((N_train,), 0.3)
    weights[:4] = 1.0
    weights[-4:] = 1.0

    cfg = TrainConfig(lr=1e-3, epochs=300, batch_size=12, patience=50, log_every=0)
    trainer = ValueNetTrainer(model=ValueNetwork(embed_dim=d), config=cfg)
    losses = trainer.fit(h_S_train, targets_train, sample_weights=weights)
    assert len(losses) > 0
    assert losses[-1] < losses[0], "Training should reduce loss"
    print(f"✓ Test 10 fit:                      epochs={len(losses)}, "
          f"loss {losses[0]:.4f} → {losses[-1]:.6f}")

    # ── Test 11: evaluate metrics ────────────────────────────────────────
    metrics = trainer.evaluate(h_S_train, targets_train)
    assert "mse" in metrics and "r2" in metrics
    print(f"✓ Test 11 evaluate:                 R²={metrics['r2']:.4f}, MSE={metrics['mse']:.4f}")

    # ── Test 12: online_update ───────────────────────────────────────────
    h_new = torch.randn(d)
    loss_before = trainer.online_update(h_new, target=5.0, n_steps=3)
    assert isinstance(loss_before, float)
    print(f"✓ Test 12 online_update:            loss={loss_before:.4f}")

    # ── Test 13: gradient flows through entire chain ─────────────────────
    model2 = ValueNetwork(embed_dim=d)
    h_v_param = torch.randn(N, d, requires_grad=True)
    ss = SeedSet(nodes={2, 5, 9})
    idx = torch.tensor(sorted(ss.nodes), dtype=torch.long)
    h_S_grad = h_v_param[idx].mean(dim=0)
    score_grad = model2(h_S_grad.unsqueeze(0))
    score_grad.backward()
    assert h_v_param.grad is not None
    assert h_v_param.grad[2].abs().sum() > 0  # node 2 has gradient
    assert h_v_param.grad[0].abs().sum() == 0  # node 0 not in seed set
    print("✓ Test 13 gradient flow:            ∇h_v[seed] ≠ 0, ∇h_v[other] = 0")

    # ── Test 14: save / load roundtrip ───────────────────────────────────
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp_path = f.name
    try:
        trainer.save(tmp_path)
        trainer2 = ValueNetTrainer(model=ValueNetwork(embed_dim=d), config=cfg)
        trainer2.load(tmp_path)
        m1 = trainer.evaluate(h_S_train, targets_train)
        m2 = trainer2.evaluate(h_S_train, targets_train)
        assert abs(m1["mse"] - m2["mse"]) < 1e-6
        print(f"✓ Test 14 save/load roundtrip:      MSE match ✓")
    finally:
        os.unlink(tmp_path)

    print("\n" + "=" * 64)
    print("  All 14 smoke tests passed ✓")
    print("=" * 64)


if __name__ == "__main__":
    _smoke_test()
