"""
community.py — Community detection for G_IM.

Strategy
────────
1. Datasets WITH ground-truth labels → use them (more meaningful evaluation).
2. Datasets WITHOUT ground-truth → fall back to Louvain / label propagation.

Ground-truth support
────────────────────
  email-eu-core : SNAP department labels (42 departments)
                  file: data/email-Eu-core-department-labels.txt
  cora          : PyG node class labels (7 classes)  → data/cora_gt_labels.pt
  citeseer      : PyG node class labels (6 classes)  → data/citeseer_gt_labels.pt

Datasets without ground-truth (Louvain used)
────────────────────────────────────────────
  facebook, wiki-vote, epinions, nethept, netphy — no natural label files.
  Louvain gives structurally meaningful communities that reflect actual
  information-flow patterns, which is appropriate for IM.

FIXES applied:
  - BUG #1: Removed duplicate CommunityData definition; imports from core.types
  - BUG #7: Fixed off-by-one error when assigning missing nodes to communities
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import networkx as nx
import torch

from core.types import CommunityData


# ─────────────────────────────────────────────────────────────────────────────
#  Ground-truth registry
# ─────────────────────────────────────────────────────────────────────────────

# Maps dataset_name → ground-truth label file (relative to data_root)
# None means "use PyG .y labels saved as {dataset}_gt_labels.pt"
_GT_SNAP_LABEL_FILES: Dict[str, str] = {
    "email-eu-core": "email-Eu-core-department-labels.txt",
}

_GT_PYG_DATASETS = {"cora", "citeseer", "lastfm", "dblp"}


# ─────────────────────────────────────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────────────────────────────────────

def detect_communities(
    graph,
    dataset_name: Optional[str] = None,
    data_root: str = "data/",
) -> CommunityData:
    """Detect or load communities for a graph.

    Parameters
    ----------
    graph        : GraphData
    dataset_name : str | None
        When provided, checks for ground-truth labels first.
        If None (or dataset has no ground truth), falls back to Louvain.
    data_root    : str
        Directory containing raw label files and caches.

    Returns
    -------
    CommunityData
    """
    # LFR synthetic graphs ship with built-in ground-truth communities under
    # data/synthetic/{name}_communities.pt (see scripts/generate_lfr.py).
    if dataset_name and dataset_name.startswith("lfr_"):
        if not data_root.rstrip("/\\").endswith("synthetic"):
            data_root = os.path.join(data_root, "synthetic")
    print("[INFO] Detecting communities...")

    # ── 1. Try cache ─────────────────────────────────────────────────────────
    if dataset_name:
        cache_path = os.path.join(data_root, f"{dataset_name}_communities.pt")
        if os.path.exists(cache_path):
            try:
                comm = torch.load(cache_path, map_location="cpu", weights_only=False)
                print(f"[INFO] Loaded cached communities: {cache_path}")
                print_community_stats(comm.communities)
                return comm
            except Exception as e:
                print(f"[WARN] Community cache load failed ({e}), regenerating...")
                os.remove(cache_path)

    # ── 2. Try ground-truth labels ────────────────────────────────────────────
    #  For LFR: refuse to fall through to Louvain (would destroy GT structure).
    if dataset_name and dataset_name.startswith("lfr_"):
        raise FileNotFoundError(
            f"LFR ground-truth communities missing: "
            f"{os.path.join(data_root, dataset_name + '_communities.pt')}\n"
            f"  Re-run:  python scripts/generate_lfr.py  to regenerate."
        )
    comm_data = None
    if dataset_name:
        comm_data = _try_load_ground_truth(dataset_name, graph, data_root)

    # ── 3. Fallback: Louvain / label propagation ─────────────────────────────
    if comm_data is None:
        if dataset_name:
            print(f"[INFO] No ground-truth labels for '{dataset_name}' — using Louvain")
        comm_data = _louvain_detect(graph)

    # ── 4. Cache for next run ─────────────────────────────────────────────────
    if dataset_name:
        cache_path = os.path.join(data_root, f"{dataset_name}_communities.pt")
        os.makedirs(data_root, exist_ok=True)
        torch.save(comm_data, cache_path)
        print(f"[INFO] Saved community cache: {cache_path}")

    return comm_data


# ─────────────────────────────────────────────────────────────────────────────
#  Ground-truth loaders
# ─────────────────────────────────────────────────────────────────────────────

def _try_load_ground_truth(
    dataset_name: str,
    graph,
    data_root: str,
) -> Optional[CommunityData]:
    """Return CommunityData from ground-truth labels, or None if unavailable."""

    # SNAP datasets with label files
    if dataset_name in _GT_SNAP_LABEL_FILES:
        label_file = os.path.join(data_root, _GT_SNAP_LABEL_FILES[dataset_name])
        node_map_file = os.path.join(data_root, f"{dataset_name}_node_map.json")

        if not os.path.exists(label_file):
            print(f"[WARN] Ground-truth label file not found: {label_file}")
            print(f"  → Download with: python scripts/download_data.py --datasets {dataset_name}-labels")
            return None

        if not os.path.exists(node_map_file):
            print(f"[WARN] Node map not found: {node_map_file}")
            print(f"  → Delete cache and re-run to regenerate: del {data_root}/{dataset_name}.pt")
            return None

        return _load_snap_gt_labels(label_file, node_map_file, graph.num_nodes)

    # PyG datasets: class labels saved as {dataset}_gt_labels.pt
    if dataset_name in _GT_PYG_DATASETS:
        label_file = os.path.join(data_root, f"{dataset_name}_gt_labels.pt")
        if os.path.exists(label_file):
            return _load_pyg_gt_labels(label_file, graph.num_nodes)
        else:
            print(f"[WARN] PyG GT labels not found: {label_file}")
            print(f"  → Delete graph cache to regenerate: del {data_root}/{dataset_name}.pt")
            return None

    return None  # No ground truth for this dataset


def _load_snap_gt_labels(
    label_file: str,
    node_map_file: str,
    num_nodes: int,
) -> Optional[CommunityData]:
    """Load SNAP-style ground-truth labels: each line = 'orig_node_id dept_id'."""
    try:
        with open(node_map_file) as f:
            raw_map = json.load(f)
        node_map: Dict[int, int] = {int(k): v for k, v in raw_map.items()}

        node_to_dept: Dict[int, int] = {}
        with open(label_file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                orig_id, dept_id = int(parts[0]), int(parts[1])
                if orig_id in node_map:
                    new_id = node_map[orig_id]
                    node_to_dept[new_id] = dept_id

        if not node_to_dept:
            print("[WARN] GT label file parsed but no nodes matched — check file format")
            return None

        # Remap department IDs → 0-based contiguous
        unique_depts = sorted(set(node_to_dept.values()))
        dept_remap   = {d: i for i, d in enumerate(unique_depts)}
        n_comms      = len(unique_depts)

        communities: List[List[int]] = [[] for _ in range(n_comms)]
        node_to_community: Dict[int, int] = {}

        for new_id, dept_id in node_to_dept.items():
            c_idx = dept_remap[dept_id]
            communities[c_idx].append(new_id)
            node_to_community[new_id] = c_idx

        # Assign unlabelled nodes to nearest community (singleton fallback)
        missing = set(range(num_nodes)) - set(node_to_community.keys())
        if missing:
            print(f"[WARN] {len(missing)} nodes have no GT label → singleton communities")
            for node in sorted(missing):
                idx = len(communities)
                node_to_community[node] = idx
                communities.append([node])

        print(f"[INFO] Ground-truth communities loaded: {n_comms} departments "
              f"(+{len(missing)} singletons), file={os.path.basename(label_file)}")
        print_community_stats(communities)
        return CommunityData(communities=communities, node_to_community=node_to_community)

    except Exception as e:
        print(f"[WARN] Failed to load GT labels from {label_file}: {e}")
        return None


def _load_pyg_gt_labels(label_file: str, num_nodes: int) -> Optional[CommunityData]:
    """Load PyG node class labels saved as a LongTensor."""
    try:
        y = torch.load(label_file, map_location="cpu", weights_only=True)
        if y.dim() > 1:
            y = y.squeeze()

        n_classes = int(y.max().item()) + 1
        communities: List[List[int]] = [[] for _ in range(n_classes)]
        node_to_community: Dict[int, int] = {}

        for node_id in range(min(num_nodes, len(y))):
            c = int(y[node_id].item())
            communities[c].append(node_id)
            node_to_community[node_id] = c

        # Handle nodes beyond label length (shouldn't happen with PyG)
        missing = set(range(num_nodes)) - set(node_to_community.keys())
        for node in sorted(missing):
            idx = len(communities)
            node_to_community[node] = idx
            communities.append([node])

        print(f"[INFO] PyG ground-truth communities loaded: {n_classes} classes")
        print_community_stats(communities)
        return CommunityData(communities=communities, node_to_community=node_to_community)

    except Exception as e:
        print(f"[WARN] Failed to load PyG GT labels from {label_file}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  Louvain fallback
# ─────────────────────────────────────────────────────────────────────────────

def _louvain_detect(graph) -> CommunityData:
    """Louvain / label-propagation community detection (no ground truth)."""
    G = to_networkx(graph)
    num_nodes = graph.num_nodes

    if num_nodes < 10000:
        raw = list(nx.algorithms.community.greedy_modularity_communities(G))
    else:
        raw = list(nx.algorithms.community.label_propagation_communities(G))

    communities = [list(c) for c in raw]

    node_to_community: Dict[int, int] = {}
    for cid, comm in enumerate(communities):
        for node in comm:
            node_to_community[node] = cid

    # FIX #7: capture index BEFORE append
    missing = set(range(num_nodes)) - set(node_to_community.keys())
    if missing:
        print(f"[WARNING] {len(missing)} nodes not assigned → creating singleton communities")
        for node in sorted(missing):
            new_idx = len(communities)
            node_to_community[node] = new_idx
            communities.append([node])

    print_community_stats(communities)
    return CommunityData(communities=communities, node_to_community=node_to_community)


# ─────────────────────────────────────────────────────────────────────────────
#  Utils
# ─────────────────────────────────────────────────────────────────────────────

def to_networkx(graph) -> nx.Graph:
    """Convert GraphData → networkx.Graph."""
    G = nx.Graph()
    G.add_nodes_from(range(graph.num_nodes))
    edges = graph.edge_index.t().tolist()
    G.add_edges_from(edges)
    return G


def print_community_stats(communities: List[List[int]]) -> None:
    sizes = [len(c) for c in communities]
    print("===== COMMUNITY STATS =====")
    print(f"Num communities: {len(communities)}")
    print(f"Max size: {max(sizes)}")
    print(f"Min size: {min(sizes)}")
    print(f"Avg size: {sum(sizes) / len(sizes):.2f}")
    print("===========================")
