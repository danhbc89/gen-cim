"""
evaluate.py — Evaluation and comparison script for G_IM.

Maps to ``scripts/evaluate.py`` in the deployment plan.

NEW FILE — absent from the original codebase.

Evaluates G_IM against baselines (or just evaluates a saved G_IM run)
and prints a formatted comparison table.

Usage:
    python scripts/evaluate.py --dataset cora --k 10
    python scripts/evaluate.py --dataset facebook --k 20 --methods gim greedy
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graph_utils import load_graph
from community import detect_communities
from core.types import SeedSet
from utils.evaluation import compare_methods, print_comparison_table, full_evaluate
from diffusion.ic_model import simulate_ic


# ═══════════════════════════════════════════════════════════════════════════════
#  Simple baselines implemented inline (no external deps)
# ═══════════════════════════════════════════════════════════════════════════════

def greedy_degree(graph, k: int) -> SeedSet:
    """Select top-k nodes by out-degree."""
    deg = torch.bincount(graph.edge_index[0], minlength=graph.num_nodes)
    _, idx = torch.topk(deg, k=min(k, graph.num_nodes))
    return SeedSet(nodes=set(idx.tolist()))


def random_seeds(graph, k: int, seed: int = 42) -> SeedSet:
    """Random seed set."""
    import random
    rng = random.Random(seed)
    nodes = rng.sample(range(graph.num_nodes), min(k, graph.num_nodes))
    return SeedSet(nodes=set(nodes))


def greedy_mc(graph, k: int, num_sim: int = 500, seed: int = 42) -> SeedSet:
    """Classic greedy Kempe et al. — marginal gain with MC."""
    selected = set()
    for _ in range(min(k, graph.num_nodes)):
        best_v, best_gain = -1, -1.0
        current_S = SeedSet(nodes=selected)
        for v in range(graph.num_nodes):
            if v in selected:
                continue
            candidate = SeedSet(nodes=selected | {v})
            gain = simulate_ic(graph, candidate, num_simulations=num_sim,
                               seed=seed) - \
                   simulate_ic(graph, current_S, num_simulations=num_sim,
                               seed=seed)
            if gain > best_gain:
                best_gain = gain
                best_v = v
        if best_v >= 0:
            selected.add(best_v)
    return SeedSet(nodes=selected)


# ═══════════════════════════════════════════════════════════════════════════════
#  Load G_IM result
# ═══════════════════════════════════════════════════════════════════════════════

def load_gim_result(
    dataset: str,
    k: int,
    results_dir: str = "experiments/results",
) -> SeedSet:
    """Load G_IM seed set from saved JSON result."""
    path = os.path.join(results_dir, f"gim_{dataset}_k{k}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"G_IM result not found: {path}\n"
            f"Run: python scripts/train_gim.py --dataset {dataset} --k {k}"
        )
    with open(path) as f:
        data = json.load(f)
    return SeedSet(nodes=set(data["seed_set"]))


# ═══════════════════════════════════════════════════════════════════════════════
#  Main evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def main(args) -> None:
    print(f"\n{'='*60}")
    print(f"  G_IM Evaluation — dataset={args.dataset}, k={args.k}")
    print(f"{'='*60}\n")

    graph = load_graph(args.dataset, root=args.data_root)
    communities = detect_communities(graph, dataset_name=args.dataset, data_root=args.data_root)

    methods: dict = {}

    # Load G_IM if requested
    if "gim" in args.methods:
        try:
            gim_ss = load_gim_result(args.dataset, args.k, args.results_dir)
            methods["G_IM"] = gim_ss
            print(f"[G_IM] Loaded seed set: {gim_ss}")
        except FileNotFoundError as e:
            print(f"[WARNING] {e}")

    # Baselines
    if "degree" in args.methods:
        methods["Degree"] = greedy_degree(graph, args.k)

    if "random" in args.methods:
        methods["Random"] = random_seeds(graph, args.k)

    if "greedy" in args.methods:
        print(f"[Greedy] Running MC greedy (T={args.greedy_sims}, k={args.k})...")
        t0 = time.perf_counter()
        methods["Greedy-MC"] = greedy_mc(graph, args.k, num_sim=args.greedy_sims)
        print(f"[Greedy] Done in {time.perf_counter()-t0:.1f}s")

    if not methods:
        print("[ERROR] No methods to evaluate. Use --methods gim degree greedy random")
        return

    print(f"\nEvaluating {len(methods)} method(s) with T={args.eval_sims} MC sims...\n")
    results = compare_methods(
        graph=graph,
        communities=communities,
        methods=methods,
        num_simulations=args.eval_sims,
        seed=args.seed,
    )

    print_comparison_table(results)

    # Save results
    os.makedirs(args.results_dir, exist_ok=True)
    out = []
    for r in results:
        out.append({
            "method": r.name,
            "F_score": r.eval_result.F_score,
            "sigma_total": r.eval_result.sigma_total,
            "k": r.eval_result.seed_set_size,
            "gini": r.eval_result.fairness["gini"],
            "time_s": r.eval_result.elapsed_seconds,
        })
    out_path = os.path.join(
        args.results_dir,
        f"eval_{args.dataset}_k{args.k}.json"
    )
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Saved] {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cora",
                   choices=["cora", "citeseer", "facebook", "wiki-vote", "epinions",
                            "email-eu-core", "nethept", "netphy",
                            "lastfm", "dblp"])
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--methods", nargs="+", default=["gim", "degree", "random"],
                   help="Methods to evaluate: gim degree random greedy")
    p.add_argument("--eval_sims", type=int, default=10000)
    p.add_argument("--greedy_sims", type=int, default=500,
                   help="MC sims per step for greedy baseline")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_root", default="data/")
    p.add_argument("--results_dir", default="experiments/results")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
