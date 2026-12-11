"""
gatv2.py — Phase 1: GATv2 Node Embedding for G_IM.

Maps to ``src/models/gatv2.py`` in the deployment plan.

NEW FILE — this module was completely absent from the original codebase.
All downstream phases used random embeddings (torch.randn) as placeholders.

Architecture (Phase 1 — Representation Learning)
──────────────────────────────────────────────────
    Input:  Graph G = (V, E), node features x_v, community partition C
    GATv2:  e(h_u, h_v) = aᵀ · LeakyReLU(W · [h_u ‖ h_v])
            α_uv = softmax(e)
            Multi-head (H=8), ELU activation

    Output:
        h_v   [N, d]     node embeddings
        h_G   [d]        MEAN_POOL({h_v})
        h_c   [C, d]     MEAN_POOL per community
        h_ctx [d*(C+1)]  CONCAT(h_G, {h_c})

Hyperparameters (from deployment plan Table):
    layers = 2-3
    d = 128
    heads = 8
    activation = ELU
    lr = 5e-4
    epochs = 1000-3000
    patience = 50
    batch = 256
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    from torch_geometric.nn import GATv2Conv
    HAS_PYG = True
except ImportError:
    HAS_PYG = False

try:
    from core.types import CommunityData, GraphData
except ImportError:
    try:
        from src.core.types import CommunityData, GraphData
    except ImportError:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
#  1.  GATv2Encoder
# ═══════════════════════════════════════════════════════════════════════════════

class GATv2Encoder(nn.Module):
    r"""GATv2 encoder — Phase 1 backbone.

    Produces h_v, h_G, h_c, h_ctx as described in the deployment plan.

    GATv2 improves on GAT by computing dynamic attention:
        e(h_u, h_v) = aᵀ · LeakyReLU(W · [h_u ‖ h_v])
    which resolves the "static attention" problem of the original GAT
    (Brody et al. 2022).

    Parameters
    ----------
    in_channels : int
        Input node feature dimension.
    hidden_channels : int
        Output embedding dimension d.  Default 128.
    num_layers : int
        Number of GATv2 layers.  Default 2 (plan: 2-3).
    heads : int
        Multi-head attention heads.  Default 8.
    dropout : float
        Dropout on attention coefficients.  Default 0.1.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        num_layers: int = 2,
        heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if not HAS_PYG:
            raise ImportError(
                "torch_geometric is required for GATv2Encoder.\n"
                "Install with: pip install torch_geometric"
            )

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.heads = heads

        if hidden_channels % heads != 0:
            raise ValueError(
                f"hidden_channels ({hidden_channels}) must be divisible by "
                f"heads ({heads})"
            )
        head_dim = hidden_channels // heads

        self.convs = nn.ModuleList()
        # Layer 1: in_channels → hidden_channels
        self.convs.append(
            GATv2Conv(
                in_channels, head_dim,
                heads=heads, concat=True,
                dropout=dropout,
                add_self_loops=True,
                share_weights=False,
            )
        )
        # Layers 2+: hidden_channels → hidden_channels
        for _ in range(num_layers - 1):
            self.convs.append(
                GATv2Conv(
                    hidden_channels, head_dim,
                    heads=heads, concat=True,
                    dropout=dropout,
                    add_self_loops=True,
                    share_weights=False,
                )
            )

        self.dropout_layer = nn.Dropout(p=dropout)
        self.act = nn.ELU(inplace=True)   # deployment plan: ELU

        self._init_weights()

    def _init_weights(self) -> None:
        for conv in self.convs:
            for name, param in conv.named_parameters():
                if param.dim() >= 2 and "weight" in name:
                    nn.init.xavier_uniform_(param)
                elif "bias" in name and param is not None:
                    nn.init.zeros_(param)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
    ) -> Tensor:
        r"""Encode node features → node embeddings h_v.

        Parameters
        ----------
        x          : Tensor [N, in_channels]   Node feature matrix.
        edge_index : Tensor [2, E]

        Returns
        -------
        h_v : Tensor [N, hidden_channels]
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)     # [N, hidden_channels]
            x = self.act(x)
            if i < len(self.convs) - 1:
                x = self.dropout_layer(x)
        return x  # h_v

    # ── Pooling helpers ────────────────────────────────────────────────────

    def get_graph_embedding(self, h_v: Tensor) -> Tensor:
        """h_G = MEAN_POOL({h_v}) → [d]"""
        return h_v.mean(dim=0)

    def get_community_embeddings(
        self,
        h_v: Tensor,
        communities: "CommunityData",
    ) -> Tensor:
        """h_c = MEAN_POOL({h_v : v ∈ c}) for each community c.

        Returns
        -------
        Tensor [C, d]
        """
        d = h_v.size(1)
        device = h_v.device
        C = len(communities.communities)
        h_comms = torch.zeros(C, d, dtype=h_v.dtype, device=device)

        for c_idx, members in enumerate(communities.communities):
            if members:
                idx = torch.tensor(members, dtype=torch.long, device=device)
                h_comms[c_idx] = h_v[idx].mean(dim=0)
            # empty community → zero vector (safe default)

        return h_comms  # [C, d]

    def get_context_embedding(
        self,
        h_v: Tensor,
        communities: "CommunityData",
    ) -> Tensor:
        """h_ctx = CONCAT(h_G, {h_c}) as specified in Phase 1.

        Returns
        -------
        Tensor [d * (C + 1)]
        """
        h_G = self.get_graph_embedding(h_v)                        # [d]
        h_comms = self.get_community_embeddings(h_v, communities)   # [C, d]
        parts = [h_G] + [h_comms[c] for c in range(h_comms.size(0))]
        return torch.cat(parts, dim=0)  # [d * (C + 1)]

    def encode_all(
        self,
        x: Tensor,
        edge_index: Tensor,
        communities: "CommunityData",
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Single-call encode returning all Phase 1 outputs.

        Returns
        -------
        (h_v, h_G, h_comms, h_ctx)
            h_v     : [N, d]
            h_G     : [d]
            h_comms : [C, d]
            h_ctx   : [d*(C+1)]
        """
        h_v = self.forward(x, edge_index)
        h_G = self.get_graph_embedding(h_v)
        h_comms = self.get_community_embeddings(h_v, communities)
        h_ctx = torch.cat([h_G] + list(h_comms), dim=0)
        return h_v, h_G, h_comms, h_ctx

    def __repr__(self) -> str:
        return (
            f"GATv2Encoder(in={self.in_channels}, d={self.hidden_channels}, "
            f"layers={self.num_layers}, heads={self.heads})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  2.  Influence Ranking Loss  (Phase 1 supervision)
# ═══════════════════════════════════════════════════════════════════════════════

class InfluenceRankingLoss(nn.Module):
    r"""Pairwise margin ranking loss for Phase 1 supervision.

    Encourages nodes with higher MC influence spread to receive
    higher embedding scores.

        L = mean(max(0, margin − (score_high − score_low)))

    Voi ``out_dim > 1`` nhan la VECTOR (vd Y_cov[v, i], i chay tren r
    community) va loss duoc tinh COT-WISE: trong moi community i, node phu
    i tot hon phai duoc diem cao hon o cot i. Day la duong duy nhat dua rank
    vao h_v -- nhan vo huong chi co the sinh ra h_v rank 1.

    Parameters
    ----------
    embed_dim : int       Node embedding dimension d.
    margin    : float     Ranking margin (default 1.0).
    n_pairs   : int       Random pairs per batch (default 1024).
    out_dim   : int       So chieu cua nhan (1 = vo huong, nhu truoc).
    """

    def __init__(
        self,
        embed_dim: int = 128,
        margin: float = 1.0,
        n_pairs: int = 1024,
        out_dim: int = 1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_pairs = n_pairs
        self.margin = margin
        self.out_dim = out_dim

        # Influence score predictor: h_v → [out_dim]
        self.score_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim // 2, out_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.score_head:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        h_v: Tensor,            # [N, d]
        spread_labels: Tensor,  # [N] scalar  OR  [N, out_dim] vector
    ) -> Tensor:
        """Compute pairwise ranking loss.

        Voi ``out_dim == 1`` va nhan vo huong, cong thuc duoi day TRUNG KHIT
        ``nn.MarginRankingLoss`` cu: ca hai deu la
        ``mean(relu(margin - target * (s1 - s2)))`` tren tap ``target != 0``.
        => arm ``p1_label=sigma`` tai lap dung ket qua truoc patch, nen con so
        moi va cu so sanh duoc voi nhau.
        """
        N = h_v.size(0)
        scores = self.score_head(h_v)               # [N, out_dim]

        y = spread_labels
        if y.dim() == 1:
            y = y.unsqueeze(1)                      # [N, 1]
        if scores.size(1) != y.size(1):
            raise ValueError(
                f"out_dim={scores.size(1)} khong khop so chieu nhan {y.size(1)}. "
                "Phase1Trainer(out_dim=...) phai bang labels.size(1)."
            )

        n_actual = min(self.n_pairs, max(N * (N - 1), 1))
        idx1 = torch.randint(0, N, (n_actual,), device=h_v.device)
        idx2 = torch.randint(0, N, (n_actual,), device=h_v.device)

        valid = idx1 != idx2
        idx1, idx2 = idx1[valid], idx2[valid]

        if idx1.numel() == 0:
            return h_v.sum() * 0.0      # keeps the graph, avoids a tensor detached from it

        ds = scores[idx1] - scores[idx2]            # [P, out_dim]
        target = torch.sign(y[idx1] - y[idx2])      # [P, out_dim]
        mask = target != 0

        if not bool(mask.any()):
            return h_v.sum() * 0.0

        loss = F.relu(self.margin - target * ds)    # [P, out_dim]
        return (loss * mask).sum() / mask.sum().clamp(min=1)


# ═══════════════════════════════════════════════════════════════════════════════
#  3.  Phase1Config
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Phase1Config:
    """Hyperparameters for Phase 1 training (from deployment plan)."""
    hidden_channels: int   = 128
    num_layers: int        = 2
    heads: int             = 8
    dropout: float         = 0.1
    lr: float              = 5e-4
    weight_decay: float    = 1e-5
    n_epochs: int          = 1000
    patience: int          = 50
    log_every: int         = 100
    ranking_margin: float  = 1.0
    n_pairs: int           = 1024


# ═══════════════════════════════════════════════════════════════════════════════
#  4.  Phase1Trainer
# ═══════════════════════════════════════════════════════════════════════════════

class Phase1Trainer:
    """Training loop for Phase 1 GATv2.

    Trains GATv2Encoder + InfluenceRankingLoss on per-node MC spread labels.
    After training, call ``encode()`` to extract h_v for downstream phases.

    Parameters
    ----------
    in_channels : int       Node feature dimension.
    config      : Phase1Config
    device      : torch.device | None
    out_dim     : int       So chieu nhan (1 = vo huong; r = nhan Y_cov vector).
    """

    def __init__(
        self,
        in_channels: int,
        config: Optional[Phase1Config] = None,
        device: Optional[torch.device] = None,
        out_dim: int = 1,
    ) -> None:
        self.config = config or Phase1Config()
        self.device = device or torch.device("cpu")

        cfg = self.config
        self.model = GATv2Encoder(
            in_channels=in_channels,
            hidden_channels=cfg.hidden_channels,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            dropout=cfg.dropout,
        ).to(self.device)

        self.out_dim = out_dim
        self.loss_fn = InfluenceRankingLoss(
            embed_dim=cfg.hidden_channels,
            margin=cfg.ranking_margin,
            n_pairs=cfg.n_pairs,
            out_dim=out_dim,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            list(self.model.parameters()) + list(self.loss_fn.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        self._best_loss: float = float("inf")
        self._patience_ctr: int = 0
        self._best_state: Optional[dict] = None
        self.train_log: List[float] = []

    def fit(
        self,
        x: Tensor,
        edge_index: Tensor,
        spread_labels: Tensor,
    ) -> List[float]:
        """Train GATv2 on (x, edge_index, spread_labels).

        Parameters
        ----------
        x             : Tensor [N, in_channels]
        edge_index    : Tensor [2, E]
        spread_labels : Tensor [N] hoac [N, out_dim]
            Nhan vo huong (sigma({v}) / F({v})) hoac vector (Y_cov[v, :]).

        Returns
        -------
        list[float]   Loss curve (one value per epoch).
        """
        cfg = self.config
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        spread_labels = spread_labels.to(self.device)

        for epoch in range(1, cfg.n_epochs + 1):
            self.model.train()
            self.loss_fn.train()

            h_v = self.model(x, edge_index)
            loss = self.loss_fn(h_v, spread_labels)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.model.parameters()) + list(self.loss_fn.parameters()),
                max_norm=1.0,
            )
            self.optimizer.step()

            loss_val = loss.item()
            self.train_log.append(loss_val)

            if loss_val < self._best_loss:
                self._best_loss = loss_val
                self._patience_ctr = 0
                self._best_state = {
                    "model": {k: v.clone() for k, v in self.model.state_dict().items()},
                    "loss_fn": {k: v.clone() for k, v in self.loss_fn.state_dict().items()},
                }
            else:
                self._patience_ctr += 1

            if self._patience_ctr >= cfg.patience:
                if cfg.log_every > 0:
                    print(f"  Early stop at epoch {epoch} (best={self._best_loss:.6f})")
                break

            if cfg.log_every > 0 and epoch % cfg.log_every == 0:
                print(f"  Epoch {epoch:5d}  loss={loss_val:.6f}  best={self._best_loss:.6f}")

        if self._best_state is not None:
            self.model.load_state_dict(self._best_state["model"])
            self.loss_fn.load_state_dict(self._best_state["loss_fn"])

        self.model.eval()
        return self.train_log

    @torch.no_grad()
    def encode(
        self,
        x: Tensor,
        edge_index: Tensor,
    ) -> Tensor:
        """Extract node embeddings h_v after training."""
        self.model.eval()
        return self.model(x.to(self.device), edge_index.to(self.device))

    @torch.no_grad()
    def encode_all(
        self,
        x: Tensor,
        edge_index: Tensor,
        communities: "CommunityData",
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Extract all Phase 1 outputs (h_v, h_G, h_comms, h_ctx)."""
        self.model.eval()
        return self.model.encode_all(
            x.to(self.device), edge_index.to(self.device), communities
        )

    def save(self, path: str) -> None:
        torch.save({
            "model_state": self.model.state_dict(),
            "loss_fn_state": self.loss_fn.state_dict(),
            "config": {
                "in_channels": self.model.in_channels,
                "hidden_channels": self.model.hidden_channels,
                "num_layers": self.model.num_layers,
                "heads": self.model.heads,
                "out_dim": self.out_dim,
            },
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.loss_fn.load_state_dict(ckpt["loss_fn_state"])
        self.model.eval()


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    print("=" * 64)
    print("  gatv2.py — Smoke Tests")
    print("=" * 64)

    if not HAS_PYG:
        print("  [SKIP] torch_geometric not installed.")
        print("  Install: pip install torch_geometric")
        return

    torch.manual_seed(42)

    N, d_in, d = 50, 16, 32

    # Random graph
    src = torch.randint(0, N, (200,))
    dst = torch.randint(0, N, (200,))
    mask = src != dst
    edge_index = torch.stack([src[mask], dst[mask]], dim=0)
    x = torch.randn(N, d_in)

    # Fake communities
    comms_list = [list(range(0, 20)), list(range(20, 35)), list(range(35, N))]
    n2c = {v: c for c, members in enumerate(comms_list) for v in members}
    try:
        from core.types import CommunityData
        communities = CommunityData(communities=comms_list, node_to_community=n2c)
    except Exception:
        class _CD:
            communities = comms_list
            node_to_community = n2c
        communities = _CD()

    # Test 1: GATv2Encoder forward
    model = GATv2Encoder(in_channels=d_in, hidden_channels=d, num_layers=2, heads=4)
    h_v = model(x, edge_index)
    assert h_v.shape == (N, d)
    print(f"✓ Test 1  forward: h_v={tuple(h_v.shape)}")

    # Test 2: graph embedding
    h_G = model.get_graph_embedding(h_v)
    assert h_G.shape == (d,)
    print(f"✓ Test 2  h_G: shape={tuple(h_G.shape)}")

    # Test 3: community embeddings
    h_comms = model.get_community_embeddings(h_v, communities)
    assert h_comms.shape == (3, d)
    print(f"✓ Test 3  h_comms: shape={tuple(h_comms.shape)}")

    # Test 4: context embedding
    h_ctx = model.get_context_embedding(h_v, communities)
    assert h_ctx.shape == (d * 4,)  # d*(C+1) = 32*4 = 128
    print(f"✓ Test 4  h_ctx: shape={tuple(h_ctx.shape)}")

    # Test 5: encode_all
    hv2, hg2, hc2, hctx2 = model.encode_all(x, edge_index, communities)
    assert hv2.shape == (N, d)
    assert hg2.shape == (d,)
    assert hc2.shape == (3, d)
    print(f"✓ Test 5  encode_all: shapes verified")

    # Test 6: gradient flows
    h_v3 = model(x, edge_index)
    h_v3.sum().backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                   for p in model.parameters())
    assert has_grad
    print(f"✓ Test 6  gradient flow: OK")

    # Test 7: InfluenceRankingLoss
    model.zero_grad()
    for p in model.parameters():
        p.grad = None
    spread = torch.rand(N)
    loss_fn = InfluenceRankingLoss(embed_dim=d, n_pairs=100)
    h_v4 = model(x, edge_index)
    rank_loss = loss_fn(h_v4, spread)
    assert torch.isfinite(rank_loss)
    rank_loss.backward()
    print(f"✓ Test 7  ranking loss: {rank_loss.item():.4f}")

    # Test 8: Phase1Trainer fit (tiny)
    cfg = Phase1Config(hidden_channels=d, num_layers=2, heads=4,
                       n_epochs=5, patience=10, log_every=0)
    trainer = Phase1Trainer(in_channels=d_in, config=cfg)
    losses = trainer.fit(x, edge_index, spread)
    assert len(losses) == 5
    print(f"✓ Test 8  trainer fit: {len(losses)} epochs, final={losses[-1]:.4f}")

    # Test 9: encode after training
    h_v5 = trainer.encode(x, edge_index)
    assert h_v5.shape == (N, d)
    print(f"✓ Test 9  encode post-training: {tuple(h_v5.shape)}")

    # Test 10: ELU activation (not ReLU)
    act = model.act
    assert isinstance(act, nn.ELU), f"Expected ELU, got {type(act)}"
    print(f"✓ Test 10 activation: {type(act).__name__} ✓")

    print()
    print("=" * 64)
    print("  All 10 smoke tests passed ✓")
    print("=" * 64)


if __name__ == "__main__":
    _smoke_test()
