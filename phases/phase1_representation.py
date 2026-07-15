"""
phase1_representation.py — Phase 1 Training Script for G_IM.

Maps to ``src/phases/phase1_representation.py`` in the deployment plan.

NEW FILE — absent from the original codebase.

Runs the full Phase 1 pipeline:
  1. Load graph + detect communities
  2. Generate per-node influence labels (via MC / degree proxy)
  3. Train GATv2Encoder on ranking loss
  4. Save h_v checkpoint for downstream phases
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor

try:
    from core.types import CommunityData, GraphData
except ImportError:
    from src.core.types import CommunityData, GraphData

try:
    from models.gatv2 import GATv2Encoder, Phase1Config, Phase1Trainer
except ImportError:
    from src.models.gatv2 import GATv2Encoder, Phase1Config, Phase1Trainer

try:
    from diffusion.ic_model import simulate_ic
except ImportError:
    from src.diffusion.ic_model import simulate_ic

try:
    from core.types import SeedSet
except ImportError:
    from src.core.types import SeedSet


# ═══════════════════════════════════════════════════════════════════════════════
#  Influence label generation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_node_spread_labels(
    graph: GraphData,
    num_simulations: int = 100,
    default_prob: float = 0.1,
    seed: int = 42,
    device: Optional[torch.device] = None,
    use_degree_proxy: bool = False,
) -> Tensor:
    """Compute per-node influence spread labels for Phase 1 supervision.

    For each node v, estimates the spread when v is used as the sole seed:
        spread_v = σ({v})

    Parameters
    ----------
    graph : GraphData
    num_simulations : int
        MC rounds per node.  Set low (e.g. 50) for speed; increase for accuracy.
    default_prob : float
    seed : int
    device : torch.device | None
    use_degree_proxy : bool
        If True, skip MC and use log(1 + out_degree) as a fast proxy.
        Useful for very large graphs where per-node MC is too slow.

    Returns
    -------
    Tensor [N]  spread labels (not normalised)
    """
    N = graph.num_nodes

    if use_degree_proxy:
        print("[Phase1] Using degree proxy for spread labels")
        deg = torch.bincount(graph.edge_index[0], minlength=N).float()
        return torch.log1p(deg)

    print(f"[Phase1] Computing spread labels via MC (T={num_simulations}, N={N})")
    labels = torch.zeros(N)
    t0 = time.perf_counter()

    for v in range(N):
        s = SeedSet(nodes={v})
        labels[v] = simulate_ic(
            graph, s,
            num_simulations=num_simulations,
            default_prob=default_prob,
            seed=seed + v,
            device=device,
        )
        if (v + 1) % 500 == 0:
            elapsed = time.perf_counter() - t0
            eta = elapsed / (v + 1) * (N - v - 1)
            print(f"  [{v+1}/{N}]  elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    print(f"[Phase1] Spread labels done in {time.perf_counter() - t0:.1f}s")
    return labels


# ═══════════════════════════════════════════════════════════════════════════════
#  Node feature construction (when raw features unavailable)
# ═══════════════════════════════════════════════════════════════════════════════

def build_node_features(graph: GraphData) -> Tensor:
    """Build node feature matrix when no raw features are available.

    Uses structural features:
        [log(1+degree), degree/max_degree, 1/sqrt(degree+1)]

    Returns
    -------
    Tensor [N, 3]
    """
    N = graph.num_nodes
    deg = torch.bincount(graph.edge_index[0], minlength=N).float()
    max_deg = deg.max().clamp(min=1.0)

    f1 = torch.log1p(deg)
    f2 = deg / max_deg
    f3 = 1.0 / torch.sqrt(deg + 1.0)

    return torch.stack([f1, f2, f3], dim=1)  # [N, 3]


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Phase 1 runner
# ═══════════════════════════════════════════════════════════════════════════════

def run_phase1(
    graph: GraphData,
    communities: CommunityData,
    node_features: Optional[Tensor] = None,
    config: Optional[Phase1Config] = None,
    device: Optional[torch.device] = None,
    checkpoint_dir: str = "experiments/checkpoints",
    dataset_name: str = "graph",
    use_degree_proxy: bool = False,
    label_num_sim: int = 100,
) -> Tensor:
    """Full Phase 1 pipeline.

    Parameters
    ----------
    graph : GraphData
    communities : CommunityData
    node_features : Tensor [N, d_in] | None
        If None, structural features are auto-built.
    config : Phase1Config | None
    device : torch.device | None
    checkpoint_dir : str
    dataset_name : str
    use_degree_proxy : bool
        Use degree as spread proxy instead of MC (faster for large graphs).
    label_num_sim : int
        MC simulations per node for label generation.

    Returns
    -------
    h_v : Tensor [N, d]   Node embeddings ready for Phase 2.
    """
    cfg = config or Phase1Config()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase1] Running on device: {dev}")

    # --- Node features ---
    if node_features is None:
        print("[Phase1] No node features provided — using structural features")
        node_features = build_node_features(graph)
    in_channels = node_features.size(1)
    print(f"[Phase1] Node features: [N={graph.num_nodes}, d_in={in_channels}]")

    # --- Spread labels ---
    labels = compute_node_spread_labels(
        graph,
        num_simulations=label_num_sim,
        device=dev,
        use_degree_proxy=use_degree_proxy,
    )

    # --- Train ---
    trainer = Phase1Trainer(
        in_channels=in_channels,
        config=cfg,
        device=dev,
    )

    print(f"[Phase1] Training GATv2 for up to {cfg.n_epochs} epochs...")
    t0 = time.perf_counter()
    losses = trainer.fit(
        node_features,
        graph.edge_index,
        labels,
    )
    elapsed = time.perf_counter() - t0
    print(f"[Phase1] Training done: {len(losses)} epochs, "
          f"best_loss={min(losses):.6f}, t={elapsed:.1f}s")

    # --- Extract embeddings ---
    h_v = trainer.encode(node_features, graph.edge_index)
    print(f"[Phase1] h_v shape: {tuple(h_v.shape)}")

    # --- Save checkpoint ---
    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(checkpoint_dir, f"phase1_{dataset_name}.pt")
    trainer.save(ckpt_path)
    torch.save(h_v.cpu(), os.path.join(checkpoint_dir, f"h_v_{dataset_name}.pt"))
    print(f"[Phase1] Saved checkpoint: {ckpt_path}")

    return h_v


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke test
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    try:
        from torch_geometric.nn import GATv2Conv  # noqa
    except ImportError:
        print("[SKIP] torch_geometric not installed")
        return

    from core.types import CommunityData, GraphData

    torch.manual_seed(0)
    N = 30
    src = torch.randint(0, N, (100,))
    dst = torch.randint(0, N, (100,))
    mask = src != dst
    ei = torch.stack([src[mask], dst[mask]])
    g = GraphData(edge_index=ei, num_nodes=N)

    comms = [[i for i in range(0, 10)],
             [i for i in range(10, 20)],
             [i for i in range(20, 30)]]
    n2c = {v: c for c, ms in enumerate(comms) for v in ms}
    communities = CommunityData(communities=comms, node_to_community=n2c)

    cfg = Phase1Config(hidden_channels=16, num_layers=2, heads=4,
                       n_epochs=3, patience=10, log_every=0)
    h_v = run_phase1(
        g, communities,
        config=cfg,
        use_degree_proxy=True,
        checkpoint_dir="/tmp/gim_test_phase1",
        dataset_name="test",
    )
    assert h_v.shape == (N, 16)
    print(f"✓ run_phase1 smoke test: h_v={tuple(h_v.shape)}")


if __name__ == "__main__":
    _smoke_test()
