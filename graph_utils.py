"""
graph_utils.py — Graph loading and preprocessing for G_IM.

FIXES applied:
  - BUG #1: Removed duplicate GraphData definition; now imports from core.types
  - BUG #6: normalize_edge_index now preserves edge_weight correctly
  - PERF:   Edge deduplication vectorised with torch.unique (was Python set loop)
"""

import json
import os
from typing import Dict, Optional, Tuple

import torch

# FIX #1: import from core.types instead of redefining it here
from core.types import GraphData


# =========================
# MAIN LOADER
# =========================

def load_graph(name: str, root: str = "data/", use_cache: bool = True) -> GraphData:
    name = name.lower()
    # LFR synthetic graphs live under data/synthetic/ (see scripts/generate_lfr.py)
    if name.startswith("lfr_"):
        root = os.path.join(root, "synthetic") if not root.rstrip("/\\").endswith("synthetic") else root
    cache_path = os.path.join(root, f"{name}.pt")

    if use_cache and os.path.exists(cache_path):
        print(f"[INFO] Loading cached graph: {cache_path}")
        try:
            return torch.load(cache_path, map_location="cpu", weights_only=False)
        except (AttributeError, Exception) as e:
            print(f"[WARN] Cache load failed ({e}), regenerating from source...")
            os.remove(cache_path)

    if name in ["cora", "citeseer", "lastfm", "dblp"]:
        graph = _load_pyg_dataset(name, root)
    elif name in ["facebook", "wiki-vote", "epinions",
                  "email-eu-core", "nethept", "netphy",
                  "ca-grqc", "ca-hepth", "pokec"]:
        file_path = os.path.join(root, f"{name}.txt")
        graph, snap_node_map = _load_snap_dataset(file_path)

        # FIX #6: normalize_edge_index returns (edge_index, num_nodes, edge_weight)
        # It may re-index nodes again (removes self-loops, deduplicates).
        # We must compose snap_node_map with this second remapping to get
        # the FINAL orig_id → graph_id mapping used by community ground-truth loaders.
        old_ei = graph.edge_index
        new_ei, new_n, new_ew = normalize_edge_index(old_ei, graph.edge_weight)

        # Build intermediate→final mapping from normalize_edge_index
        flat = old_ei.flatten()
        unique_interm, _ = torch.unique(flat, return_inverse=True)
        # unique_interm[final_id] = intermediate_id  →  intermediate_id maps to final_id
        inter_to_final = {int(unique_interm[i].item()): i
                          for i in range(len(unique_interm))}
        # Compose: orig_id → intermediate_id → final_id
        final_node_map = {orig: inter_to_final[interm]
                          for orig, interm in snap_node_map.items()
                          if interm in inter_to_final}

        # Save FINAL node_map (overwrite any previously saved intermediate map)
        map_path = os.path.join(root, f"{name}_node_map.json")
        with open(map_path, "w") as f:
            json.dump({str(k): v for k, v in final_node_map.items()}, f)
        print(f"[INFO] Saved final node map: {map_path}  ({len(final_node_map)} nodes)")

        graph = GraphData(edge_index=new_ei, num_nodes=new_n, edge_weight=new_ew)
    elif name.startswith("lfr_"):
        raise FileNotFoundError(
            f"LFR graph cache not found: {cache_path}\n"
            f"  Run:  python scripts/generate_lfr.py  first to sinh du lieu synthetic."
        )
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    if use_cache:
        os.makedirs(root, exist_ok=True)
        torch.save(graph, cache_path)
        print(f"[INFO] Saved cache: {cache_path}")

    return graph


# =========================
# PYTORCH GEOMETRIC LOADER
# =========================

def _load_pyg_dataset(name: str, root: str) -> GraphData:
    """Load a PyG dataset and save GT node labels for community detection.

    Supported names
    ---------------
    cora, citeseer   — Planetoid citation graphs (7 / 6 topic classes)
    lastfm           — LastFMAsia social graph   (18 country labels)
    dblp             — Coauthor-CS co-authorship (15 field labels)
    """
    if name in ("cora", "citeseer"):
        from torch_geometric.datasets import Planetoid
        dataset = Planetoid(root=root, name=name.capitalize())

    elif name == "lastfm":
        # PyG's LastFMAsia URL (graphmining.ai) is dead (404).
        # Official source: https://snap.stanford.edu/data/feather-lastfm-social.html
        # Strategy:
        #   1. If CSV files already exist in raw/, build npz immediately.
        #   2. Try downloading lastfm_asia.zip from SNAP Stanford and extract.
        #   3. Try direct npz mirrors with User-Agent spoof.
        #   4. Raise with manual instructions.
        _lastfm_dir = os.path.join(root, "LastFMAsia")
        _npz_path   = os.path.join(_lastfm_dir, "raw", "lastfm_asia.npz")

        if not os.path.exists(_npz_path):
            import urllib.request, ssl, zipfile, csv, numpy as np
            _raw_dir = os.path.dirname(_npz_path)
            os.makedirs(_raw_dir, exist_ok=True)

            # Helper: download with browser-like User-Agent + SSL bypass
            _UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/124.0 Safari/537.36")

            def _fetch(url: str, dest: str) -> None:
                req = urllib.request.Request(url, headers={"User-Agent": _UA})
                _ctx = ssl.create_default_context()
                _ctx.check_hostname = False
                _ctx.verify_mode    = ssl.CERT_NONE
                with urllib.request.urlopen(req, context=_ctx, timeout=120) as resp:
                    with open(dest, "wb") as fh:
                        fh.write(resp.read())

            def _build_npz(edges_path: str, target_path: str,
                           ec1="node_1", ec2="node_2",
                           tc_id="id", tc_tgt="target") -> None:
                """Parse edge CSV + target CSV → save lastfm_asia.npz."""
                edges_src, edges_dst = [], []
                with open(edges_path) as _f:
                    rdr = csv.DictReader(_f)
                    for row in rdr:
                        u, v = int(row[ec1]), int(row[ec2])
                        edges_src += [u, v]
                        edges_dst += [v, u]
                tmap = {}
                with open(target_path) as _f:
                    rdr = csv.DictReader(_f)
                    for row in rdr:
                        tmap[int(row[tc_id])] = int(row[tc_tgt])
                n = max(tmap.keys()) + 1
                lbl = np.array([tmap.get(i, 0) for i in range(n)], dtype=np.int64)
                np.savez(_npz_path,
                         edges=np.array([edges_src, edges_dst], dtype=np.int64).T,
                         features=np.zeros((n, 1), dtype=np.float32),
                         target=lbl)
                print(f"[INFO] Built lastfm_asia.npz  (N={n}, E={len(edges_src)//2})")

            _downloaded = False

            # ── Step 1: Check if user already placed CSV files in raw/ ──────────
            _local_ep = os.path.join(_raw_dir, "lastfm_asia_edges.csv")
            _local_tp = os.path.join(_raw_dir, "lastfm_asia_target.csv")
            if os.path.exists(_local_ep) and os.path.exists(_local_tp):
                print(f"[INFO] Found local CSV files in {_raw_dir}, building npz ...")
                try:
                    _build_npz(_local_ep, _local_tp)
                    _downloaded = True
                except Exception as _e:
                    print(f"[WARN] Failed to build from local CSVs: {_e}")

            # ── Step 2: Download zip from SNAP Stanford (official source) ───────
            if not _downloaded:
                _zip_url  = "https://snap.stanford.edu/data/lastfm_asia.zip"
                _zip_path = os.path.join(_raw_dir, "lastfm_asia.zip")
                try:
                    print(f"[INFO] Downloading {_zip_url} ...")
                    _fetch(_zip_url, _zip_path)
                    with zipfile.ZipFile(_zip_path, "r") as zf:
                        zf.extractall(_raw_dir)
                    print(f"[INFO] Extracted lastfm_asia.zip → {_raw_dir}")
                    # Locate extracted CSVs (may be in a subfolder)
                    _ep2, _tp2 = None, None
                    for _dirpath, _, _fnames in os.walk(_raw_dir):
                        for _fn in _fnames:
                            if _fn.lower().endswith("edges.csv"):
                                _ep2 = os.path.join(_dirpath, _fn)
                            elif _fn.lower().endswith("target.csv"):
                                _tp2 = os.path.join(_dirpath, _fn)
                    if _ep2 and _tp2:
                        _build_npz(_ep2, _tp2)
                        _downloaded = True
                    else:
                        print("[WARN] zip extracted but edges/target CSVs not found inside.")
                except Exception as _e:
                    print(f"[WARN] SNAP zip download failed: {_e}")

            # ── Step 3: Try direct npz mirrors with spoofed User-Agent ──────────
            if not _downloaded:
                _mirrors = [
                    "https://data.pyg.org/datasets/lastfm_asia.npz",
                    "https://data.pyg.org/datasets/ptg/lastfm_asia.npz",
                    "https://graphmining.ai/datasets/ptg/lastfm_asia.npz",
                ]
                for _url in _mirrors:
                    try:
                        print(f"[INFO] Trying npz mirror: {_url} ...")
                        _fetch(_url, _npz_path)
                        print(f"[INFO] Downloaded lastfm_asia.npz  ({_url})")
                        _downloaded = True
                        break
                    except Exception as _e:
                        print(f"[WARN] {_url} failed: {_e}")

            if not _downloaded:
                raise RuntimeError(
                    "Cannot auto-download LastFM Asia dataset.\n\n"
                    "MANUAL FIX (fastest):\n"
                    f"  Download zip from: https://snap.stanford.edu/data/lastfm_asia.zip\n"
                    f"  Extract and place CSV files at:\n"
                    f"    {os.path.join(_raw_dir, 'lastfm_asia_edges.csv')}\n"
                    f"    {os.path.join(_raw_dir, 'lastfm_asia_target.csv')}\n"
                    f"  Then re-run — code will auto-build the npz from those CSVs."
                )

        from torch_geometric.datasets import LastFMAsia
        dataset = LastFMAsia(root=_lastfm_dir)

    elif name == "dblp":
        from torch_geometric.datasets import Coauthor
        # Coauthor stores data under {root}/CS/
        dataset = Coauthor(root=os.path.join(root, "Coauthor"), name="CS")

    else:
        raise ValueError(f"Unknown PyG dataset: {name}")

    data = dataset[0]

    # Save node class labels as ground-truth communities for reuse
    if hasattr(data, "y") and data.y is not None:
        label_path = os.path.join(root, f"{name}_gt_labels.pt")
        if not os.path.exists(label_path):
            torch.save(data.y.cpu(), label_path)
            n_classes = int(data.y.max().item()) + 1
            print(f"[INFO] Saved GT labels: {label_path}  ({n_classes} classes)")

    return GraphData(edge_index=data.edge_index, num_nodes=data.num_nodes)


# =========================
# SNAP LOADER
# =========================

def _load_snap_dataset(file_path: str):
    """Load a SNAP edge-list file.

    Returns
    -------
    (GraphData, node_map)
        GraphData  : intermediate graph with 0-based contiguous node IDs
        node_map   : Dict[int, int]  original_id → intermediate_id
                     Caller is responsible for composing this with any
                     further remapping (e.g. normalize_edge_index) and
                     saving the FINAL composed map.
    """
    edges = []

    print(f"[INFO] Loading SNAP dataset: {file_path}")

    with open(file_path, "r") as f:
        for line in f:
            if line.startswith("#") or line.strip() == "":
                continue
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            edges.append((u, v))

    nodes = set()
    for u, v in edges:
        nodes.add(u)
        nodes.add(v)

    node_list = sorted(nodes)
    node_map = {nid: i for i, nid in enumerate(node_list)}

    new_edges = []
    for u, v in edges:
        u_new = node_map[u]
        v_new = node_map[v]
        if u_new != v_new:
            new_edges.append((u_new, v_new))
            new_edges.append((v_new, u_new))  # undirected

    edge_index = torch.tensor(new_edges, dtype=torch.long).t().contiguous()
    num_nodes = len(node_list)

    return GraphData(edge_index=edge_index, num_nodes=num_nodes), node_map


# =========================
# NORMALIZATION
# =========================

def normalize_edge_index(
    edge_index: torch.Tensor,
    edge_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int, Optional[torch.Tensor]]:
    """
    Remove duplicate edges, ensure node ids are contiguous, preserve edge_weight.

    FIX #6: edge_weight filtered in lockstep with edge_index at every step
            (reindex → self-loop removal → dedup) so lengths always match.
    FIX reindex: use torch.unique_consecutive-safe mapping; works for any node IDs
                 (e.g. [10,20,30] → [0,1,2]).

    Returns
    -------
    (edge_index, num_nodes, edge_weight)
        edge_index  : LongTensor [2, E']   — deduplicated, no self-loops, 0-based
        num_nodes   : int                  — number of unique nodes seen in edge_index
        edge_weight : FloatTensor [E'] or None
    """
    # ── Handle empty ──────────────────────────────────────────────────────────
    if edge_index.size(1) == 0:
        return edge_index, 0, edge_weight

    # ── Step 1: Reindex nodes → 0-based contiguous ───────────────────────────
    # Works correctly even when node IDs are non-contiguous (e.g. 10,20,30).
    flat = edge_index.flatten()                          # [2E]
    unique_nodes, inverse = torch.unique(flat, return_inverse=True)
    num_nodes = int(unique_nodes.size(0))

    # inverse has shape [2E]; reshape to [2, E] then split rows
    src = inverse[: edge_index.size(1)]                  # reindexed source
    dst = inverse[edge_index.size(1):]                   # reindexed dest

    # ── Step 2: Remove self-loops ─────────────────────────────────────────────
    no_self = src != dst                                 # BoolTensor [E]
    src = src[no_self]
    dst = dst[no_self]
    # FIX #6: filter edge_weight in lockstep with edges
    ew = edge_weight[no_self] if edge_weight is not None else None

    if src.size(0) == 0:
        empty = torch.zeros(2, 0, dtype=torch.long)
        return empty, num_nodes, (torch.zeros(0) if ew is not None else None)

    # ── Step 3: Deduplicate edges (keep first occurrence) ─────────────────────
    # Encode (u,v) as a single int: u*N + v.  Safe because u,v < num_nodes.
    codes = src * num_nodes + dst                        # [E'] unique key per edge

    # Build first-occurrence boolean mask without Python loop:
    # argsort codes → positions in sorted order → mark first time each code appears
    order = torch.argsort(codes, stable=True)            # stable keeps first occ first
    sorted_codes = codes[order]
    # An edge is a "first occurrence" if it differs from the previous in sorted order
    first_occ_sorted = torch.ones(len(sorted_codes), dtype=torch.bool)
    first_occ_sorted[1:] = sorted_codes[1:] != sorted_codes[:-1]

    # Map back to original indices
    keep = order[first_occ_sorted]                       # indices into src/dst/ew

    src_out = src[keep]
    dst_out = dst[keep]
    ew_out  = ew[keep] if ew is not None else None

    edge_index_out = torch.stack([src_out, dst_out], dim=0)
    return edge_index_out, num_nodes, ew_out


# =========================
# ADJ LIST
# =========================

def build_adj_list(edge_index: torch.Tensor, num_nodes: int):
    adj = [[] for _ in range(num_nodes)]
    for u, v in edge_index.t().tolist():
        adj[u].append(v)
    return adj


# =========================
# STATS
# =========================

def print_graph_stats(graph: GraphData):
    num_nodes = graph.num_nodes
    num_edges = graph.edge_index.shape[1]

    degrees = torch.bincount(graph.edge_index[0], minlength=num_nodes)
    avg_degree = degrees.float().mean().item()

    print("===== GRAPH STATS =====")
    print(f"Nodes: {num_nodes}")
    print(f"Edges: {num_edges}")
    print(f"Avg Degree: {avg_degree:.2f}")
    print(f"Weighted: {graph.is_weighted}")
    print("=======================")


# =========================
# TEST
# =========================

if __name__ == "__main__":
    # Quick sanity check on normalize_edge_index
    ei = torch.tensor([[0, 1, 1, 0, 2], [1, 0, 0, 1, 2]], dtype=torch.long)
    ew = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.9])
    ei2, n, ew2 = normalize_edge_index(ei, ew)
    print(f"edges: {ei2.shape[1]} (expected 2 after dedup+no-self-loop)")
    print(f"num_nodes: {n}")
    print(f"edge_weight: {ew2}")
