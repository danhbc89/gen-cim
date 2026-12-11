#!/usr/bin/env python3
"""
run_baselines.py — Baseline comparison script for G_IM.

Mirrors scripts/train_gim.py CLI so both can be invoked with the same
--dataset / --k / --device flags.  Loads the graph and communities
identically to train_gim.py (same load_graph + detect_communities),
then runs each selected baseline and evaluates F(S) with the same
MC oracle (evaluate_seed_set from baselines._shared).

Usage
-----
# Run all 7 baselines — Cora, k=10 (mirrors your train command):
python scripts/run_baselines.py \\
    --dataset cora --k 10 --degree_proxy --device cpu

# Quick smoke-test (reduced iterations, ~5 min on CPU):
python scripts/run_baselines.py --dataset cora --k 10 --fast

# Run a subset:
python scripts/run_baselines.py --dataset cora --k 10 \\
    --baselines greedy_celf fimm difusco

# Add G_IM result to comparison table:
python scripts/run_baselines.py --dataset cora --k 10 \\
    --gim_result experiments/results/gim_cora_k10.json

# CUDA run:
python scripts/run_baselines.py --dataset facebook --k 20 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

import torch
from torch_geometric.data import Data as PyGData

# ── project root on path (same trick as train_gim.py) ─────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from community import detect_communities
from core.types import CommunityData, GraphData, SeedSet
from graph_utils import load_graph, print_graph_stats


# ══════════════════════════════════════════════════════════════════════════════
# 1.  TYPE CONVERTERS
#     GraphData / CommunityData (G_IM internals) → types expected by baselines
# ══════════════════════════════════════════════════════════════════════════════

def to_pyg(graph: GraphData, default_prob: float = 0.1) -> PyGData:
    """GraphData → torch_geometric.data.Data for baseline consumption.

    All baselines accept PyG Data with:
        .x          — node features  (dummy ones(N, 4) when graph has none)
        .edge_index — [2, E] long
        .edge_attr  — [E] float  activation probabilities
        .num_nodes  — int (explicit; avoids PyG's inference from edge_index)
    """
    N = graph.num_nodes
    x = torch.ones(N, 4)           # 4-dim dummy features
    ea = graph.edge_weight
    if ea is None:
        ea = torch.full((graph.edge_index.shape[1],), default_prob)
    return PyGData(
        x=x.float(),
        edge_index=graph.edge_index,
        edge_attr=ea.float(),
        num_nodes=N,
    )


def to_comm_dict(cd: CommunityData) -> Dict[int, List[int]]:
    """CommunityData → Dict[int, List[int]] (baseline standard)."""
    return {i: list(c) for i, c in enumerate(cd.communities)}


# ══════════════════════════════════════════════════════════════════════════════
# 2.  BASELINE RUNNER FUNCTIONS
#     Each has signature (pyg, comms, k, mc_eval, device, seed, cfg) → dict
#     Returns: {"F": float, "sigma_total": float, "sigma_per_community": {...}}
# ══════════════════════════════════════════════════════════════════════════════

def run_greedy_celf(pyg, comms, k, mc_eval, device, seed, cfg):
    from baselines.greedy_kempe import GreedyCELF
    m = GreedyCELF(
        graph=pyg, communities=comms, k=k,
        mc_runs=cfg["mc_runs"], mc_runs_init=cfg["mc_runs_init"],
        seed=seed, device=device,
    )
    S = m.infer(verbose=True)
    return m.evaluate(S, mc_runs=mc_eval, alpha=cfg.get("alpha", 0.5))


def run_fimm(pyg, comms, k, mc_eval, device, seed, cfg):
    """FIMM — welfare fairness (Rui et al., NeurIPS 2023).

    Two distinct exponents, do not conflate them:
      cfg["beta"]  = inequality aversion, ∈ (0,1).  Called α in the original
                     paper; drives SEED SELECTION.  Paper default: 0.5.
      cfg["alpha"] = Gen-CIM community activation threshold; drives the
                     REPORTED F(S) only.  Comes from --alpha.
    """
    from baselines.fimm import FIMM
    alpha = cfg.get("alpha", 0.5)
    m = FIMM(
        graph=pyg, communities=comms, k=k,
        beta=cfg.get("beta", 0.5),
        epsilon=cfg["epsilon"], l=cfg["l"],
        seed=seed, device=device,
        theta_override=cfg.get("theta"),
        alpha=alpha,
    )
    S = m.infer(verbose=True)
    return m.evaluate(S, mc_runs=mc_eval, alpha=alpha)


def run_deepim(pyg, comms, k, mc_eval, device, seed, cfg):
    torch.manual_seed(seed)
    random.seed(seed)
    from baselines.DeepIM import DeepIM
    from torch_geometric.data import Data as _PygData

    # Fix 1: convert CommunityData → Dict[int, List[int]] for DeepIM
    if hasattr(comms, "communities"):
        _comms_dict = {i: list(c) for i, c in enumerate(comms.communities)}
    elif isinstance(comms, dict):
        _comms_dict = comms
    else:
        _comms_dict = {i: list(c) for i, c in enumerate(comms)}

    # Fix 2: ensure graph.x exists (DeepIM's GNNDiffusionModel requires node feats)
    # If missing, create degree-based features [degree, log_degree, 1.0]
    if not isinstance(pyg, _PygData) or pyg.x is None:
        import torch as _torch
        _n = int(pyg.num_nodes)
        _deg = _torch.zeros(_n)
        _deg.scatter_add_(0, pyg.edge_index[0], _torch.ones(pyg.edge_index.size(1)))
        _log_deg = _torch.log1p(_deg)
        _ones = _torch.ones(_n)
        _x = _torch.stack([_deg / (_deg.max() + 1e-8), _log_deg / (_log_deg.max() + 1e-8), _ones], dim=1)
        if isinstance(pyg, _PygData):
            pyg = pyg.clone()
            pyg.x = _x
        else:
            # GraphData → wrap in PyG Data
            pyg = _PygData(
                x=_x,
                edge_index=pyg.edge_index,
                edge_attr=pyg.edge_weight,
                num_nodes=_n,
            )
    elif not isinstance(pyg, _PygData):
        pyg = _PygData(
            x=pyg.x if hasattr(pyg, "x") else None,
            edge_index=pyg.edge_index,
            edge_attr=getattr(pyg, "edge_weight", None),
            num_nodes=int(pyg.num_nodes),
        )

    m = DeepIM(
        graph=pyg, communities=_comms_dict, k=k,
        latent_dim=cfg.get("latent_dim", 128),
        hidden_dim=cfg.get("hidden_dim", 256),
        device=device,
    )
    m.train(
        num_epochs=cfg["epochs"],
        mc_samples=cfg["mc_samples"],
        mc_runs=cfg["mc_runs_train"],
        verbose=True,
    )
    seeds = m.infer(verbose=True)
    alpha = cfg.get("alpha", 0.5)
    from utils.evaluation import full_evaluate
    from core.types import GraphData as _GData, SeedSet as _SS
    _gdata = _GData(
        edge_index=pyg.edge_index,
        num_nodes=int(pyg.num_nodes),
        edge_weight=pyg.edge_attr.squeeze() if pyg.edge_attr is not None else None,
    )
    ev = full_evaluate(_gdata, comms, _SS(nodes=set(seeds)),
                       num_simulations=mc_eval, alpha=alpha)
    return {
        "F": ev.F_score, "F_log": ev.F_log,
        "coverage_pct": ev.coverage_pct, "sigma_total": ev.sigma_total,
        "seeds": seeds, "num_communities": ev.num_communities,
        "sigma_per_community": {
            i: v for i, v in enumerate(ev.sigma_per_community)
        },
    }


def run_deepim_voting(pyg, comms, k, mc_eval, device, seed, cfg):
    """Per-community DeepIM ensemble with vote aggregation."""
    torch.manual_seed(seed)
    random.seed(seed)
    from baselines.DeepIM import DeepIMVoting
    from torch_geometric.data import Data as _PygData

    # Ensure graph has node features (same fix as run_deepim)
    if not isinstance(pyg, _PygData) or pyg.x is None:
        import torch as _torch
        _n = int(pyg.num_nodes)
        _deg = _torch.zeros(_n)
        _deg.scatter_add_(0, pyg.edge_index[0], _torch.ones(pyg.edge_index.size(1)))
        _log_deg = _torch.log1p(_deg)
        _x = _torch.stack([
            _deg / (_deg.max() + 1e-8),
            _log_deg / (_log_deg.max() + 1e-8),
            _torch.ones(_n),
        ], dim=1)
        pyg = _PygData(x=_x, edge_index=pyg.edge_index,
                       edge_attr=pyg.edge_attr, num_nodes=_n)
    elif not isinstance(pyg, _PygData):
        pyg = _PygData(x=pyg.x, edge_index=pyg.edge_index,
                       edge_attr=getattr(pyg, "edge_weight", None),
                       num_nodes=int(pyg.num_nodes))

    # comms is already Dict[int, List[int]] (converted by main before calling runners)
    m = DeepIMVoting(
        graph=pyg,
        communities=comms,
        k=k,
        latent_dim=cfg.get("latent_dim", 64),
        hidden_dim=cfg.get("hidden_dim", 128),
        per_comm_epochs=cfg.get("per_comm_epochs", 40),
        per_comm_samples=cfg.get("per_comm_samples", 20),
        per_comm_mc_runs=cfg.get("per_comm_mc_runs", 200),
        device=device,
    )
    # Separate train / infer — mirrors deepim pattern (run_deepim calls
    # m.train() then m.infer() separately so timing is comparable)
    m.train_all(base_seed=seed, verbose=True)
    seeds = m.infer_all(verbose=True)
    result = m.evaluate(seeds, mc_runs=mc_eval, alpha=cfg.get("alpha", 0.5))
    # Attach timing breakdown so the saved JSON records train vs infer separately
    result["train_time_s"] = round(getattr(m, "train_time_s", 0.0), 2)
    result["infer_time_s"] = round(getattr(m, "infer_time_s", 0.0), 2)
    return result


def run_touple_gdd(pyg, comms, k, mc_eval, device, seed, cfg):
    torch.manual_seed(seed)
    random.seed(seed)
    from baselines.ToupleGDD import ToupleGDD
    m = ToupleGDD(
        graph=pyg, communities=comms, k=k,
        branch_dim=64, hidden_dim=128, device=device,
    )
    m.train(
        num_episodes=cfg["episodes"],
        mc_samples_proxy=cfg["mc_proxy"],
        mc_runs_proxy=cfg["mc_proxy_runs"],
        proxy_epochs=cfg["proxy_epochs"],
        verbose=True,
    )
    S = m.infer(verbose=True)
    # save seeds + respect alpha (same pattern as run_mb / run_deepim)
    seeds = list(S) if not isinstance(S, list) else S
    alpha = cfg.get("alpha", 0.5)
    from utils.evaluation import full_evaluate
    from core.types import GraphData as _GData, SeedSet as _SS
    _gdata = _GData(
        edge_index=pyg.edge_index,
        num_nodes=int(pyg.num_nodes),
        edge_weight=pyg.edge_attr.squeeze() if pyg.edge_attr is not None else None,
    )
    ev = full_evaluate(_gdata, comms, _SS(nodes=set(seeds)),
                       num_simulations=mc_eval, alpha=alpha)
    return {
        "F": ev.F_score, "F_log": ev.F_log,
        "coverage_pct": ev.coverage_pct, "sigma_total": ev.sigma_total,
        "seeds": seeds,
        "num_communities": ev.num_communities,
        "sigma_per_community": {i: v for i, v in enumerate(ev.sigma_per_community)},
    }


def run_difusco(pyg, comms, k, mc_eval, device, seed, cfg):
    torch.manual_seed(seed)
    random.seed(seed)
    from baselines.DIFUSCO import DIFUSCO
    m = DIFUSCO(
        graph=pyg, communities=comms, k=k,
        T=cfg["T"], hidden_dim=128, time_dim=64, device=device,
    )
    m.train(
        num_epochs=cfg["epochs"],
        num_samples=cfg["mc_samples"],
        mc_runs=cfg["mc_runs_train"],
        verbose=True,
    )
    S = m.infer(num_samples=cfg["infer_samples"], verbose=True)
    return m.evaluate(S, mc_runs=mc_eval, alpha=cfg.get("alpha", 0.5))


def run_gcomb(pyg, comms, k, mc_eval, device, seed, cfg):
    from baselines.gcomb import GCOMB
    m = GCOMB(
        graph=pyg, communities=comms, k=k,
        hidden_dim=64,
        mc_runs=cfg["mc_runs"], mc_runs_init=cfg["mc_runs_init"],
        num_train_eps=cfg["num_train_eps"],
        seed=seed, device=device,
    )
    m.train(
        epochs=cfg["rl_epochs"],
        pretrain_samples=cfg["pretrain_samples"],
        pretrain_mc_runs=cfg["pretrain_mc_runs"],
        pretrain_epochs=cfg["pretrain_epochs"],
        verbose=True,
    )
    S = m.infer(verbose=True)
    return m.evaluate(S, mc_runs=mc_eval, alpha=cfg.get("alpha", 0.5))


def run_piano(pyg, comms, k, mc_eval, device, seed, cfg):
    from baselines.piano import PIANO
    m = PIANO(
        graph=pyg, communities=comms, k=k,
        hidden_dim=64, heads=4,
        mc_runs=cfg["mc_runs"],
        rollouts_per_ep=cfg["rollouts"],
        seed=seed, device=device,
    )
    m.train(epochs=cfg["epochs"], verbose=True)
    S = m.infer(verbose=True)
    return m.evaluate(S, mc_runs=mc_eval, alpha=cfg.get("alpha", 0.5))


# ── IMC baselines (ICDCS 2019) ────────────────────────────────────────────────

def run_maf(pyg, comms, k, mc_eval, device, seed, cfg):
    from baselines.imc import MAF
    from core.types import GraphData
    graph_data = GraphData(
        edge_index=pyg.edge_index,
        num_nodes=int(pyg.num_nodes),
        edge_weight=pyg.edge_attr.squeeze() if pyg.edge_attr is not None else None,
    )
    m = MAF(graph_data, comms, k=k,
            num_ric_samples=cfg["ric_samples"], seed=seed, device=device)
    S = m.infer(verbose=True)
    return m.evaluate(S, mc_runs=mc_eval, alpha=cfg.get("alpha", 0.5))


def run_ubg(pyg, comms, k, mc_eval, device, seed, cfg):
    from baselines.imc import UBG
    from core.types import GraphData
    graph_data = GraphData(
        edge_index=pyg.edge_index,
        num_nodes=int(pyg.num_nodes),
        edge_weight=pyg.edge_attr.squeeze() if pyg.edge_attr is not None else None,
    )
    m = UBG(graph_data, comms, k=k,
            mc_runs=cfg["mc_runs"], seed=seed, device=device)
    S = m.infer(verbose=True)
    return m.evaluate(S, mc_runs=mc_eval, alpha=cfg.get("alpha", 0.5))


def run_ks(pyg, comms, k, mc_eval, device, seed, cfg):
    from baselines.imc import KS
    from core.types import GraphData
    graph_data = GraphData(
        edge_index=pyg.edge_index,
        num_nodes=int(pyg.num_nodes),
        edge_weight=pyg.edge_attr.squeeze() if pyg.edge_attr is not None else None,
    )
    m = KS(graph_data, comms, k=k, seed=seed, device=device)
    S = m.infer(verbose=True)
    return m.evaluate(S, mc_runs=mc_eval, alpha=cfg.get("alpha", 0.5))


def run_hbc(pyg, comms, k, mc_eval, device, seed, cfg):
    from baselines.imc import HBC
    from core.types import GraphData
    graph_data = GraphData(
        edge_index=pyg.edge_index,
        num_nodes=int(pyg.num_nodes),
        edge_weight=pyg.edge_attr.squeeze() if pyg.edge_attr is not None else None,
    )
    m = HBC(graph_data, comms, k=k, seed=seed, device=device)
    S = m.infer(verbose=True)
    return m.evaluate(S, mc_runs=mc_eval, alpha=cfg.get("alpha", 0.5))


def run_bt(pyg, comms, k, mc_eval, device, seed, cfg):
    from baselines.imc import BT
    from core.types import GraphData
    graph_data = GraphData(
        edge_index=pyg.edge_index,
        num_nodes=int(pyg.num_nodes),
        edge_weight=pyg.edge_attr.squeeze() if pyg.edge_attr is not None else None,
    )
    m = BT(
        graph_data, comms, k=k,
        num_ric_samples=cfg.get("ric_samples", 500),
        max_candidates=cfg.get("max_candidates", 200),
        threshold_frac=cfg.get("threshold_frac", 0.5),
        seed=seed, device=device,
    )
    S = m.infer(verbose=True)
    return m.evaluate(S, mc_runs=mc_eval, alpha=cfg.get("alpha", 0.5))


def run_mb(pyg, comms, k, mc_eval, device, seed, cfg):
    from baselines.imc import MB
    from core.types import GraphData, SeedSet
    from utils.evaluation import full_evaluate
    alpha = cfg.get("alpha", 0.5)
    graph_data = GraphData(
        edge_index=pyg.edge_index,
        num_nodes=int(pyg.num_nodes),
        edge_weight=pyg.edge_attr.squeeze() if pyg.edge_attr is not None else None,
    )
    m = MB(
        graph_data, comms, k=k,
        num_ric_samples=cfg.get("ric_samples", 500),
        max_candidates=cfg.get("max_candidates", 200),
        threshold_frac=cfg.get("threshold_frac", 0.5),
        mc_runs_compare=cfg.get("mc_runs_compare", 500),
        seed=seed, device=device,
    )
    seeds = m.infer(verbose=True)
    ev = full_evaluate(graph_data, comms, SeedSet(nodes=set(seeds)),
                       num_simulations=mc_eval, alpha=alpha)
    return {
        "F": ev.F_score, "F_log": ev.F_log,
        "coverage_pct": ev.coverage_pct, "sigma_total": ev.sigma_total,
        "seeds": seeds, "num_communities": ev.num_communities,
        "sigma_per_community": {
            i: v for i, v in enumerate(ev.sigma_per_community)
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3.  REGISTRY + DEFAULT CONFIGS
# ══════════════════════════════════════════════════════════════════════════════

RUNNERS: Dict[str, Any] = {
    "greedy_celf":   run_greedy_celf,
    "fimm":          run_fimm,   # welfare fairness, Rui et al. NeurIPS 2023
    "deepim":        run_deepim,
    "deepim_voting": run_deepim_voting,   # per-community ensemble + vote aggregation
    "touple_gdd":    run_touple_gdd,
    "touplegdd":     run_touple_gdd,      # alias
    "difusco":       run_difusco,
    "gcomb":         run_gcomb,
    "piano":         run_piano,
    # IMC (ICDCS 2019)
    "maf":           run_maf,
    "ubg":           run_ubg,
    "ks":            run_ks,
    "hbc":           run_hbc,
    "bt":            run_bt,    # Bounded Threshold (Algorithm 4)
    "mb":            run_mb,    # MAF+BT combined  (best, Theorem 5)
}

ALL_BASELINES = [k for k in RUNNERS if k != "touplegdd"]  # deduplicate alias

# ── Publication-quality defaults ──────────────────────────────────────────────
DEFAULTS: Dict[str, Dict] = {
    "greedy_celf": {
        "mc_runs": 1_000, "mc_runs_init": 500,
    },
    "fimm": {
        # beta = inequality aversion (α in Rui et al. 2023); their experiments
        # use 0.5 everywhere except the Flixster sweep over 0.1…0.9.
        "beta": 0.5,
        "epsilon": 0.1, "l": 1.0,
        # Fixed RRR budget per community.  The Thm-1 bound is far too
        # conservative once applied per community; set to None to use it.
        "theta": 20_000,
    },
    "deepim": {
        "epochs": 100, "mc_samples": 50, "mc_runs_train": 300,
    },
    "deepim_voting": {
        # Per-community runs are lighter (C × this cost vs 1× global deepim)
        "per_comm_epochs": 40, "per_comm_samples": 20, "per_comm_mc_runs": 200,
        "latent_dim": 64, "hidden_dim": 128,
    },
    "touple_gdd": {
        "episodes": 200, "mc_proxy": 50, "mc_proxy_runs": 200, "proxy_epochs": 50,
    },
    "difusco": {
        "epochs": 100, "mc_samples": 200, "mc_runs_train": 200,
        "T": 500, "infer_samples": 16,
    },
    "gcomb": {
        "mc_runs": 300, "mc_runs_init": 100, "num_train_eps": 5,
        "rl_epochs": 20, "pretrain_samples": 50,
        "pretrain_mc_runs": 100, "pretrain_epochs": 15,
    },
    "piano": {
        "mc_runs": 200, "epochs": 50, "rollouts": 3,
    },
    # IMC (ICDCS 2019) — no training, just hyperparams for infer
    "maf": {"ric_samples": 1_000},
    "ubg": {"mc_runs": 500},
    "ks":  {},
    "hbc": {},
    "bt":  {"ric_samples": 500, "max_candidates": 200, "threshold_frac": 0.5},
    "mb":  {"ric_samples": 500, "max_candidates": 200, "threshold_frac": 0.5,
            "mc_runs_compare": 500},
}

# ── Fast / smoke-test defaults (--fast flag) ──────────────────────────────────
DEFAULTS_FAST: Dict[str, Dict] = {
    "greedy_celf": {
        "mc_runs": 100, "mc_runs_init": 50,
    },
    "fimm": {
        "beta": 0.5,
        "epsilon": 0.5, "l": 1.0,   # larger ε → smaller θ → faster
        "theta": 2_000,
    },
    "deepim": {
        "epochs": 10, "mc_samples": 10, "mc_runs_train": 50,
    },
    "deepim_voting": {
        "per_comm_epochs": 5, "per_comm_samples": 5, "per_comm_mc_runs": 50,
        "latent_dim": 32, "hidden_dim": 64,
    },
    "touple_gdd": {
        "episodes": 20, "mc_proxy": 10, "mc_proxy_runs": 50, "proxy_epochs": 10,
    },
    "difusco": {
        "epochs": 10, "mc_samples": 20, "mc_runs_train": 50,
        "T": 50, "infer_samples": 4,
    },
    "gcomb": {
        "mc_runs": 50, "mc_runs_init": 30, "num_train_eps": 2,
        "rl_epochs": 3, "pretrain_samples": 10,
        "pretrain_mc_runs": 30, "pretrain_epochs": 3,
    },
    "piano": {
        "mc_runs": 50, "epochs": 5, "rollouts": 2,
    },
    # IMC — fast versions
    "maf": {"ric_samples": 200},
    "ubg": {"mc_runs": 100},
    "ks":  {},
    "hbc": {},
    "bt":  {"ric_samples": 100, "max_candidates": 50,  "threshold_frac": 0.5},
    "mb":  {"ric_samples": 100, "max_candidates": 50,  "threshold_frac": 0.5,
            "mc_runs_compare": 100},
}


# ══════════════════════════════════════════════════════════════════════════════
# 4.  OUTPUT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _fmt_f(val: Optional[float], w: int = 8) -> str:
    return f"{'—':>{w}}" if val is None else f"{val:>{w}.4f}"


def _fmt_s(val: Optional[float], w: int = 9) -> str:
    return f"{'—':>{w}}" if val is None else f"{val:>{w}.2f}"


def print_comparison_table(
    results: Dict[str, Dict],
    gim: Optional[Dict],
    dataset: str,
    k: int,
    mc_runs_eval: int,
    alpha: float = 0.5,
) -> None:
    W = 88
    print(f"\n{'='*W}")
    print(f"  COMPARISON  —  dataset={dataset}   k={k}   MC eval={mc_runs_eval:,}   α={alpha}")
    print(f"  Objective: F(S) = Σ_c P(σ_c(S)/|c| ≥ {alpha})  =  E[# communities ≥{alpha*100:.0f}% activated]  ∈ [0,|C|]")
    print(f"  Auxiliary: F_log = Σ_c ln(1+σ_c)  (shown for reference)")
    print(f"{'='*W}")
    print(f"  {'Method':<22}  {'F(S)':>8}  {'Cov%':>6}  {'F_log':>8}  "
          f"{'σ_total':>9}  {'Time(s)':>8}  Rank")
    print(f"  {'-'*22}  {'-'*8}  {'-'*6}  {'-'*8}  {'-'*9}  {'-'*8}  {'-'*6}")

    # Build rows: (display_name, F, cov_pct, F_log, sigma, elapsed, status)
    rows = []
    if gim:
        g_F     = gim.get("F_score")
        g_nc    = gim.get("num_communities", 1) or 1
        g_cov   = (g_F / g_nc * 100) if g_F is not None else None
        g_Flog  = gim.get("F_log")
        rows.append(("G_IM ★ (ours)", g_F, g_cov, g_Flog, None,
                     gim.get("elapsed_s"), "target"))
    for name, res in results.items():
        if res.get("status") == "ok":
            import math as _math
            _f     = res.get("F")
            _cov   = res.get("coverage_pct")
            _flog  = res.get("F_log")
            # Fallback: compute F_log from sigma_per_community if missing
            if _flog is None and "sigma_per_community" in res:
                _flog = sum(_math.log(1 + v)
                            for v in res["sigma_per_community"].values())
            # Fallback: compute coverage_pct from F / |C| if missing
            if _cov is None and _f is not None:
                _nc = res.get("num_communities") or (
                    len(res["sigma_per_community"]) if "sigma_per_community" in res else None)
                if _nc:
                    _cov = _f / _nc * 100
            rows.append((name, _f, _cov, _flog,
                         res.get("sigma_total"),
                         res.get("elapsed_s"), "ok"))
        else:
            rows.append((name, None, None, None, None,
                         res.get("elapsed_s"), "error"))

    # Sort: errors last, then by F descending
    rows.sort(key=lambda r: (r[6] == "error", -(r[1] or -999)))

    def _fmt_cov(v):
        return f"{v:>5.1f}%" if v is not None else f"{'—':>6}"

    rank = 1
    for name, F, cov, F_log, sigma, elapsed, status in rows:
        t_str = f"{elapsed:>8.1f}" if elapsed is not None else f"{'—':>8}"
        if status == "target":
            rank_str = "★"
        elif status == "error":
            rank_str = "✗ fail"
        else:
            rank_str = f"#{rank}"; rank += 1
        print(f"  {name:<22}  {_fmt_f(F)}  {_fmt_cov(cov)}  "
              f"{_fmt_f(F_log)}  {_fmt_s(sigma)}  {t_str}  {rank_str}")

    print(f"{'='*W}")


def save_results(
    results: Dict[str, Dict],
    gim: Optional[Dict],
    args: argparse.Namespace,
) -> str:
    os.makedirs(args.results_dir, exist_ok=True)
    alpha_tag = f"alpha{str(args.alpha).replace('.', 'p')}"
    path = os.path.join(
        args.results_dir,
        f"baselines_{args.dataset}_k{args.k}_{alpha_tag}_seed{args.seed}.json",
    )
    # Merge with existing results so separate runs accumulate
    #
    # This file is append-only *by convention*: every baseline run merges its
    # own method into whatever is already there, and nothing else re-creates
    # the old entries. For email-eu-core k=10 the accumulated contents are
    # ~7.6 h of compute (ubg 8,472 s + deepim_voting 14,783 s + fimm 4,112 s).
    #
    # The previous handler here was `except Exception: pass`, which turned
    # "this file is unreadable" into "this file is empty" — and three lines
    # later json.dump() overwrote it with only the current run's results.
    # One stray character in the JSON (a missing comma from a hand-pasted
    # block did happen) was enough to silently delete hours of work. Silently
    # treating a fault as an empty input is data destruction, not fault
    # tolerance.
    #
    # New behaviour: destroy nothing, and refuse to proceed.
    #   - the unreadable file is MOVED ASIDE (never overwritten in place)
    #   - the freshly computed results are written to a sidecar so the compute
    #     that just finished is not thrown away either
    #   - we exit non-zero so a wrapper script cannot miss it
    existing_baselines: Dict = {}
    existing_gim = None
    if os.path.exists(path):
        try:
            with open(path) as f:
                old = json.load(f)
            existing_baselines = old.get("baselines", {})
            existing_gim = old.get("gim_result")
        except Exception as e:
            ts        = time.strftime("%Y%m%d_%H%M%S")
            quarantine = f"{path}.corrupt.{ts}"
            sidecar    = f"{path}.recovered.{ts}.json"
            os.replace(path, quarantine)
            with open(sidecar, "w") as f:
                json.dump({"baselines": results, "gim_result": gim}, f, indent=2)
            print("\n" + "!" * 78)
            print("  ABORT: refusing to overwrite an unreadable baselines file")
            print(f"    file  : {path}")
            print(f"    error : {type(e).__name__}: {e}")
            print("")
            print("  Merging into it would have silently dropped every baseline")
            print("  already accumulated there. Nothing was deleted:")
            print(f"    old (broken), moved aside : {quarantine}")
            print(f"    this run's results, saved  : {sidecar}")
            print("")
            print("  Fix the JSON in the quarantined file, rename it back to")
            print("  the original name, then merge the sidecar into it (or just")
            print("  re-run this baseline, which is now the cheap option).")
            print("!" * 78 + "\n")
            raise SystemExit(4)
    merged_baselines = {**existing_baselines, **results}   # new results override old
    merged_gim = gim if gim is not None else existing_gim  # prefer fresh gim
    payload = {
        "meta": {
            "dataset":     args.dataset,
            "k":           args.k,
            "mc_runs_eval": args.mc_runs_eval,
            "alpha":       args.alpha,
            "seed":        args.seed,
            "device":      args.device,
            "fast":        args.fast,
            "default_prob": args.default_prob,
            # None ⇒ the per-tier DEFAULTS["fimm"] value was used.
            "fimm_beta":   args.fimm_beta,
            "fimm_theta":  args.fimm_theta,
        },
        "gim_result": merged_gim,
        "baselines":  merged_baselines,
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


# ══════════════════════════════════════════════════════════════════════════════
# 5.  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main(args: argparse.Namespace) -> None:
    t_total = time.perf_counter()

    print(f"\n{'='*60}")
    print(f"  Baseline Comparison Run")
    print(f"  dataset={args.dataset}  k={args.k}  device={args.device}")
    print(f"  fast={args.fast}  mc_eval={args.mc_runs_eval:,}  seed={args.seed}")
    print(f"{'='*60}")

    # ── Load data (identical to train_gim.py) ─────────────────────────────────
    graph = load_graph(args.dataset, root=args.data_root)
    print_graph_stats(graph)
    communities = detect_communities(graph, dataset_name=args.dataset, data_root=args.data_root)

    # ── Convert to baseline-compatible types ──────────────────────────────────
    pyg   = to_pyg(graph, args.default_prob)
    comms = to_comm_dict(communities)

    n_comms = len(comms)
    print(f"\n  N={graph.num_nodes}  E={graph.edge_index.shape[1]}  "
          f"communities={n_comms}  k={args.k}")

    # ── Pick config tier ──────────────────────────────────────────────────────
    defaults = DEFAULTS_FAST if args.fast else DEFAULTS

    # ── Select baselines ──────────────────────────────────────────────────────
    to_run: List[str] = args.baselines if args.baselines is not None else ALL_BASELINES

    # ── Run each baseline ─────────────────────────────────────────────────────
    # Pre-load existing results so --baselines (empty) shows accumulated history
    _alpha_tag  = f"alpha{str(args.alpha).replace('.', 'p')}"
    _cache_path = os.path.join(
        args.results_dir, f"baselines_{args.dataset}_k{args.k}_{_alpha_tag}_seed{args.seed}.json"
    )
    results: Dict[str, Dict] = {}
    if os.path.exists(_cache_path):
        try:
            with open(_cache_path) as _f:
                _cached = json.load(_f)
            results = _cached.get("baselines", {})
            if results and not to_run:
                print(f"[Cache] Loaded {len(results)} baseline result(s) from {_cache_path}")
        except Exception as _e:
            # Fail here, before a single second of compute, rather than at
            # save_results() after hours of it. Same reasoning as the handler
            # in save_results(): `results = {}` would have meant the final
            # json.dump() wipes every accumulated baseline in this file.
            print("\n" + "!" * 78)
            print("  ABORT: existing baselines file is unreadable")
            print(f"    file  : {_cache_path}")
            print(f"    error : {type(_e).__name__}: {_e}")
            print("")
            print("  Running on would end with this file being overwritten by")
            print("  only the current run, losing everything accumulated in it.")
            print("  Nothing has been touched. Repair the JSON (or move it out of")
            print("  the way yourself) and re-run.")
            print("!" * 78 + "\n")
            raise SystemExit(4)

    for idx, name in enumerate(to_run, 1):
        if name not in RUNNERS:
            print(f"\n[SKIP] '{name}' not recognised. "
                  f"Valid: {', '.join(ALL_BASELINES)}")
            continue

        print(f"\n{'='*60}")
        print(f"  [{idx}/{len(to_run)}]  {name.upper()}")
        if args.fast:
            print(f"  (fast mode — reduced iterations)")
        print(f"{'='*60}")

        t0 = time.perf_counter()
        try:
            cfg_key  = "touple_gdd" if name == "touplegdd" else name
            base_cfg = defaults.get(cfg_key, {})
            run_cfg  = {**base_cfg, "alpha": args.alpha}
            if args.fimm_beta is not None:
                run_cfg["beta"] = args.fimm_beta
            if args.fimm_theta is not None:
                run_cfg["theta"] = args.fimm_theta
            res = RUNNERS[name](
                pyg, comms,
                args.k, args.mc_runs_eval,
                args.device, args.seed,
                run_cfg,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            res["elapsed_s"] = elapsed
            res["status"]    = "ok"
            results[name]    = res
            print(f"\n  ✓ {name}:  F={res['F']:.4f}  "
                  f"σ_total={res['sigma_total']:.2f}  time={elapsed:.1f}s")

        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            print(f"\n  ✗ {name} FAILED ({elapsed:.1f}s): {exc}")
            traceback.print_exc()
            results[name] = {
                "status":    "error",
                "error":     str(exc),
                "elapsed_s": elapsed,
            }

    # ── Load G_IM result for comparison ──────────────────────────────────────
    gim_result: Optional[Dict] = None
    if args.gim_result:
        if os.path.exists(args.gim_result):
            with open(args.gim_result) as f:
                gim_result = json.load(f)
            print(f"\n[G_IM] result loaded: F={gim_result.get('F_score', '?'):.4f}")
        else:
            print(f"\n[WARNING] --gim_result not found: {args.gim_result}")

    # ── Print table ───────────────────────────────────────────────────────────
    print_comparison_table(
        results, gim_result,
        args.dataset, args.k, args.mc_runs_eval,
        alpha=args.alpha,
    )

    # ── Save JSON ─────────────────────────────────────────────────────────────
    out = save_results(results, gim_result, args)
    print(f"\n[Saved] {out}")

    ok = sum(1 for r in results.values() if r.get("status") == "ok")
    print(f"[Done] {ok}/{len(to_run)} succeeded  "
          f"total={time.perf_counter() - t_total:.1f}s\n")


# ══════════════════════════════════════════════════════════════════════════════
# 6.  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run G_IM baselines and compare F(S)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Baseline list
-------------
  greedy_celf  — Kempe et al. 2003 + CELF optimisation (Leskovec 2007)
  fimm         — Rui et al. NeurIPS 2023 (welfare fairness, RIS + CELF).
                 Exponent --fimm_beta (α in their paper, default 0.5) is the
                 inequality aversion; it is NOT the --alpha threshold.
  deepim       — Ling et al. ICML 2023  (VAE + KD)
  touple_gdd   — Chen, IEEE TCSS 2023   (Double DQN)
  difusco      — Sun & Yang NeurIPS 2023 (Bernoulli diffusion)
  gcomb        — Manchanda et al. NeurIPS 2020 (GNN Q-learning)
  piano        — Li et al. IEEE TCSS 2022 (Actor-Critic PPO)

All baselines use the same MC oracle as G_IM (baselines._shared).
Final evaluation: evaluate_seed_set with --mc_runs_eval simulations.
        """,
    )

    # Data
    # choices removed to allow lfr_* synthetic datasets (see scripts/generate_lfr.py);
    # load_graph() will raise a clear error for truly unsupported names.
    p.add_argument("--dataset", default="cora",
                   help="Dataset name. Real: cora|citeseer|facebook|wiki-vote|epinions|"
                        "email-eu-core|nethept|netphy|lastfm|dblp|ca-grqc|ca-hepth|pokec. "
                        "Synthetic: lfr_base|lfr_density-d{4,16}|lfr_comm-r{15,50,120}|"
                        "lfr_imbal-t{1.5,3.0}|lfr_mixing-mu{0.1,0.5}.")
    p.add_argument("--k", type=int, default=10, help="Seed budget (default: 10)")
    p.add_argument("--data_root", default="data/")
    p.add_argument("--default_prob", type=float, default=0.1,
                   help="Edge propagation probability when no weights (default: 0.1)")

    # Compute
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    p.add_argument("--seed", type=int, default=42)

    # Evaluation
    p.add_argument("--mc_runs_eval", type=int, default=10_000,
                   help="MC simulations for final F(S) (default: 10000)")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Community activation threshold α for F(S) (default: 0.5). "
                        "Use 0.3/0.5/0.7 for sensitivity analysis.")

    # FIMM-specific
    p.add_argument("--fimm_beta", type=float, default=None,
                   help="FIMM inequality-aversion exponent β ∈ (0,1) — this is "
                        "α in Rui et al. NeurIPS 2023, renamed to avoid the "
                        "clash with --alpha. Default: 0.5 (their setting). "
                        "Sweep 0.1…0.9 to reproduce their Flixster study.")
    p.add_argument("--fimm_theta", type=int, default=None,
                   help="FIMM: fixed number of RRR sets PER COMMUNITY. Total "
                        "cost is r×theta, so graphs with many communities need "
                        "a smaller value (Epinions has r=4,587). Default: "
                        "20,000 (2,000 with --fast).")

    # Baseline selection
    p.add_argument("--baselines", nargs="*",
                   choices=ALL_BASELINES + ["touplegdd"],
                   metavar="NAME",
                   help=f"Subset of baselines to run (default: all).\n"
                        f"Available: {', '.join(ALL_BASELINES)}")

    # Speed toggle
    p.add_argument("--fast", action="store_true",
                   help="Reduced iterations for quick smoke-test (~5 min on CPU)")

    # Ignored flag for parity with train_gim.py CLI (--degree_proxy is G_IM-only)
    p.add_argument("--degree_proxy", action="store_true",
                   help="(ignored — G_IM Phase 1 flag, accepted for CLI parity)")

    # Output
    p.add_argument("--results_dir", default="experiments/results")
    p.add_argument("--gim_result", default=None,
                   help="Path to gim_<dataset>_k<k>.json to include G_IM in table")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    main(args)
