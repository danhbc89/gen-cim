#!/usr/bin/env python3
"""
eval_alpha_sensitivity.py — Re-evaluate saved seed sets at multiple α thresholds.

Reads existing result JSON files (produced by train_gim.py and run_baselines.py),
extracts the saved seed sets, and recomputes F(S; α) for each α WITHOUT retraining.

Usage
-----
# Evaluate G_IM + baselines on ca-hepth, k=20 at α = 0.3, 0.5, 0.7
python scripts/eval_alpha_sensitivity.py \
    --dataset ca-hepth --k 20 \
    --gim_result    experiments/results/gim_ca-hepth_k20.json \
    --baseline_result experiments/results/baselines_ca-hepth_k20_alpha0p5.json \
    --methods gim mb deepim \
    --alphas 0.3 0.5 0.7 \
    --out    experiments/alpha_sensitivity/alpha_table_ca-hepth_k20.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

# ── project root on path ──────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from community import detect_communities
from core.types import CommunityData, GraphData, SeedSet
from graph_utils import load_graph
from utils.evaluation import full_evaluate


# ═════════════════════════════════════════════════════════════════════════════
#  1.  Seed-set loaders
# ═════════════════════════════════════════════════════════════════════════════

def load_gim_seeds(path: str) -> Optional[List[int]]:
    """Load seed set from gim_{dataset}_k{k}.json produced by train_gim.py."""
    if not os.path.exists(path):
        print(f"[WARN] G_IM result not found: {path}")
        return None
    with open(path) as f:
        data = json.load(f)
    seeds = data.get("seed_set")
    if not seeds:
        print(f"[WARN] 'seed_set' key missing in {path}")
        return None
    print(f"[G_IM]  Loaded {len(seeds)} seeds from {path}  (F@0.5={data.get('F_score','?')})")
    return seeds


def load_baseline_seeds(path: str, method_name: str) -> Optional[List[int]]:
    """Load seed set for a specific baseline from baselines_*.json.

    Accepts both:
      • new format:  {"baselines": {"mb": {"seeds": [...], ...}, ...}}
      • legacy flat: {"mb": {"seeds": [...], ...}}
    """
    if not os.path.exists(path):
        print(f"[WARN] Baseline result not found: {path}")
        return None
    with open(path) as f:
        data = json.load(f)

    # Try nested format first
    bl_data = data.get("baselines", data)
    entry = bl_data.get(method_name) or bl_data.get(method_name.lower())
    if entry is None:
        print(f"[WARN] Method '{method_name}' not found in {path}. "
              f"Available: {list(bl_data.keys())}")
        return None
    seeds = entry.get("seeds")
    if not seeds:
        print(f"[WARN] 'seeds' key missing for '{method_name}' in {path}")
        return None
    print(f"[{method_name.upper():<8}] Loaded {len(seeds)} seeds  "
          f"(F@0.5={entry.get('F','?')})")
    return seeds


# ═════════════════════════════════════════════════════════════════════════════
#  2.  Core evaluation
# ═════════════════════════════════════════════════════════════════════════════

def evaluate_seeds_at_alphas(
    graph: GraphData,
    communities: CommunityData,
    seeds: List[int],
    alphas: List[float],
    mc_runs: int = 10_000,
    label: str = "method",
) -> Dict[float, float]:
    """Return {alpha: F(S; alpha)} for each alpha in alphas."""
    seed_set = SeedSet(nodes=set(seeds))
    results: Dict[float, float] = {}
    for alpha in alphas:
        t0 = time.perf_counter()
        ev = full_evaluate(
            graph, communities, seed_set,
            num_simulations=mc_runs,
            alpha=alpha,
        )
        elapsed = time.perf_counter() - t0
        results[alpha] = ev.F_score
        print(f"  [{label:<10}] α={alpha:.1f}  →  F(S) = {ev.F_score:.4f}  ({elapsed:.1f}s)")
    return results


# ═════════════════════════════════════════════════════════════════════════════
#  3.  Table printer
# ═════════════════════════════════════════════════════════════════════════════

def print_alpha_table(
    table: Dict[str, Dict[float, float]],
    alphas: List[float],
    dataset: str,
    k: int,
) -> None:
    W = 70
    print(f"\n{'='*W}")
    print(f"  α-Sensitivity Table  —  dataset={dataset}  k={k}")
    print(f"  F(S; α) = Σ_c P(σ_c(S)/|c| ≥ α)")
    print(f"{'='*W}")

    # Header
    col_w = 12
    header = f"  {'Method':<12}" + "".join(f"  {'α='+str(a):>{col_w}}" for a in alphas)
    print(header)
    print(f"  {'-'*12}" + "".join(f"  {'-'*col_w}" for _ in alphas))

    for method, f_by_alpha in table.items():
        row = f"  {method:<12}"
        for a in alphas:
            val = f_by_alpha.get(a)
            row += f"  {val:>{col_w}.4f}" if val is not None else f"  {'—':>{col_w}}"
        print(row)

    print(f"{'='*W}")
    print()
    print("  LaTeX snippet:")
    print("  \\begin{tabular}{l" + "r" * len(alphas) + "}")
    print("  \\toprule")
    alpha_header = " & ".join(f"$\\alpha={a}$" for a in alphas)
    print(f"  Method & {alpha_header} \\\\")
    print("  \\midrule")
    for method, f_by_alpha in table.items():
        vals = " & ".join(
            f"{f_by_alpha[a]:.4f}" if f_by_alpha.get(a) is not None else "—"
            for a in alphas
        )
        print(f"  {method} & {vals} \\\\")
    print("  \\bottomrule")
    print("  \\end{tabular}")


# ═════════════════════════════════════════════════════════════════════════════
#  4.  CLI
# ═════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Re-evaluate saved seed sets at multiple α thresholds.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Graph
    p.add_argument("--dataset", required=True,
                   choices=["cora", "citeseer", "facebook", "email-eu-core",
                            "ca-grqc", "ca-hepth", "lastfm", "epinions",
                            "nethept", "netphy", "dblp", "wiki-vote", "pokec"])
    p.add_argument("--k",       type=int, required=True, help="Seed budget")
    p.add_argument("--data_root", default="data/")

    # Input files
    p.add_argument("--gim_result",      default=None,
                   help="Path to gim_{dataset}_k{k}.json (train_gim output)")
    p.add_argument("--baseline_result", default=None,
                   help="Path to baselines_{dataset}_k{k}_*.json (run_baselines output)")

    # Methods to evaluate (baselines read from --baseline_result)
    p.add_argument("--methods", nargs="*", default=["gim", "mb", "deepim"],
                   help="Methods to include. 'gim' reads --gim_result; others "
                        "read --baseline_result. (default: gim mb deepim)")

    # Alpha values
    p.add_argument("--alphas", nargs="+", type=float, default=[0.3, 0.5, 0.7],
                   help="α values to evaluate (default: 0.3 0.5 0.7)")

    # Evaluation
    p.add_argument("--mc_runs", type=int, default=10_000,
                   help="MC simulations per evaluation (default: 10000)")

    # Output
    p.add_argument("--out", default=None,
                   help="Path to save results JSON (optional)")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── Auto-resolve result paths if not given ────────────────────────────────
    results_dir = "experiments/results"
    if args.gim_result is None:
        args.gim_result = os.path.join(
            results_dir, f"gim_{args.dataset}_k{args.k}.json"
        )
    if args.baseline_result is None:
        # Try alpha0p5 tag first (new format), fall back to legacy
        candidate = os.path.join(
            results_dir, f"baselines_{args.dataset}_k{args.k}_alpha0p5.json"
        )
        legacy = os.path.join(
            results_dir, f"baselines_{args.dataset}_k{args.k}.json"
        )
        args.baseline_result = candidate if os.path.exists(candidate) else legacy

    print(f"\n{'='*60}")
    print(f"  α-Sensitivity Re-evaluation")
    print(f"  dataset={args.dataset}  k={args.k}  "
          f"αs={args.alphas}  MC={args.mc_runs:,}")
    print(f"{'='*60}")

    # ── Load graph + communities ──────────────────────────────────────────────
    print("\n[Loading graph...]")
    graph = load_graph(args.dataset, root=args.data_root)
    communities = detect_communities(graph, dataset_name=args.dataset,
                                     data_root=args.data_root)
    print(f"  N={graph.num_nodes}  |C|={len(communities.communities)}")

    # ── Load seed sets ────────────────────────────────────────────────────────
    seeds_by_method: Dict[str, List[int]] = {}
    for method in args.methods:
        if method.lower() == "gim":
            seeds = load_gim_seeds(args.gim_result)
        else:
            seeds = load_baseline_seeds(args.baseline_result, method)
        if seeds is not None:
            seeds_by_method[method] = seeds

    if not seeds_by_method:
        print("\n[ERROR] No seed sets loaded. Check file paths.")
        sys.exit(1)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print(f"\n[Evaluating {len(seeds_by_method)} methods × "
          f"{len(args.alphas)} α values = "
          f"{len(seeds_by_method)*len(args.alphas)} runs...]")

    table: Dict[str, Dict[float, float]] = {}
    for method, seeds in seeds_by_method.items():
        print(f"\n  --- {method.upper()} (seed_set size={len(seeds)}) ---")
        table[method] = evaluate_seeds_at_alphas(
            graph, communities, seeds,
            alphas=args.alphas,
            mc_runs=args.mc_runs,
            label=method,
        )

    # ── Print table ───────────────────────────────────────────────────────────
    print_alpha_table(table, args.alphas, args.dataset, args.k)

    # ── Save ──────────────────────────────────────────────────────────────────
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        payload = {
            "meta": {
                "dataset": args.dataset,
                "k": args.k,
                "alphas": args.alphas,
                "mc_runs": args.mc_runs,
                "methods": list(seeds_by_method.keys()),
            },
            "results": {
                method: {str(a): f for a, f in f_by_alpha.items()}
                for method, f_by_alpha in table.items()
            },
        }
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[Saved] {args.out}")


if __name__ == "__main__":
    main()
