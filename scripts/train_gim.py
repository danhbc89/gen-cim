"""
train_gim.py — End-to-end G_IM Training Script.

Maps to ``scripts/train_gim.py`` in the deployment plan.

NEW FILE — absent from the original codebase.

Runs all 4 phases sequentially:
  Phase 1  GATv2 representation learning
  Phase 2  Trajectory dataset construction (Stages A-D)
  Phase 3  CVAE training on D_traj
  Phase 4  Lightweight RL refinement in latent space

Usage:
    python scripts/train_gim.py --dataset cora --k 10
    python scripts/train_gim.py --dataset facebook --k 20 --device cuda
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch

# Add src/ to path so relative imports work
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graph_utils import load_graph, print_graph_stats
from community import detect_communities
from core.types import CommunityData, GraphData, SeedSet

from diffusion.ic_model import simulate_ic
from utils.evaluation import compute_F, full_evaluate

from models.gatv2 import GATv2Encoder, Phase1Config, Phase1Trainer
from models.cvae import CVAE, CVAETrainConfig, CVAETrainer
from models.value_net import TrainConfig as VPhiConfig, ValueNetwork, ValueNetTrainer
from models.rl_policy import NullPolicy, RLConfig, RLPolicy, RLTrainer
try:
    from models.score_net import (
        ScoreNet, ScoreNetConfig, ScoreNetTrainer, langevin_sample,
    )
    _SCORENET_AVAILABLE = True
except ImportError:
    _SCORENET_AVAILABLE = False

from phases.phase1_representation import build_node_features, run_phase1
from phases.phase2_trajectory import build_all_trajectories
from phases.dataset_builder import (
    DataSample,
    build_dataset_from_trajectory_dataset,
    samples_to_tensors,
)
from utils.evaluation import compute_F
from inference import run_full_inference, InferenceConfig


# ═══════════════════════════════════════════════════════════════════════════════
#  Config
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class GIMConfig:
    """Master config for the full G_IM training run."""
    # Data
    dataset: str       = "cora"
    data_root: str     = "data/"
    k: int             = 10          # seed budget
    diffusion: str     = "ic"        # "ic" or "lt"
    default_prob: float = 0.1

    # Phase 1
    p1_hidden: int     = 128
    p1_layers: int     = 2
    p1_heads: int      = 8
    p1_epochs: int     = 1000
    p1_lr: float       = 5e-4
    p1_degree_proxy: bool = False    # use degree proxy for labels (faster)
    p1_label_sims: int = 100

    # Phase 2
    p2_H: int          = 5           # trajectory length
    p2_k_neighbors: int = 5
    p2_mc_stage_a: int = 500         # MC sims for initial seed sets
    p2_mc_stage_c: int = 200         # MC sims for endpoint verification
    # Quality gate: keep only top-N seed sets by MC score after Stage A.
    # Strong strategies (degree, community, bridge) are always kept.
    # 0 = no filter (keep all). Default 50 → keeps ~50 of 60 candidates.
    p2_top_trajectories: int = 50
    # Adaptive quality threshold for random seeds:
    #   threshold = max(p2_quality_floor, p2_quality_ratio × best_random_F)
    # This scales automatically per dataset — no hardcoded F≥10 that breaks on
    # datasets where random seeds all score low (e.g. wiki-vote: F≈6–8).
    # p2_min_random_keep guarantees CVAE always has enough training examples.
    p2_quality_floor: float = 1.0       # absolute minimum floor (never filter below this)
    p2_quality_ratio: float = 0.50      # fraction of best random seed's F score
    p2_min_random_keep: int = 10        # always keep at least this many random seeds

    # Phase 3
    p3_latent_dim: int = 256
    p3_hidden: int     = 512
    p3_lr: float       = 8e-4
    p3_iters: int      = 3_000
    p3_beta_max: float = 1.0
    p3_lambda_vp: float = 0.1
    p3_gamma: float    = 0.05

    # Phase 4
    p4_lr: float         = 1e-4
    p4_epsilon: float    = 0.3       # trust region radius
    p4_episodes: int     = 20_000
    p4_use_rl: bool      = True      # False = skip RL, rely on greedy swap (Option A)
    p4_use_mc_reward: bool = True    # True = IC simulation reward; False = flat V_phi proxy
    p4_mc_runs: int      = 20        # IC sims per RL reward call (speed vs accuracy)
    # Phase 4 method dispatch (Tier 2). Values: "reinforce" | "cem" | "none".
    # Overrides p4_use_rl when set (kept for back-compat).
    p4_method: str       = "cem"
    # CEM hyperparameters
    p4_cem_pop: int      = 60
    p4_cem_elite: float  = 0.2
    p4_cem_iter: int     = 25
    p4_cem_mc: int       = 500
    p4_cem_sigma: float  = 1.0
    p4_cem_sigma_scale: float = 1.0   # scale Langevin sigma before CEM init

    # Inference upgrades (Tier 1)
    inf_n_samples: int    = 200
    inf_swap_two_hop: bool = False
    inf_multi_polish: bool = False
    inf_multi_topk: int    = 5
    inf_multi_rounds: int  = 3
    inf_multi_mc: int      = 400

    # Multi-start swap: also polish D_traj top-K seeds as extra starting points
    inf_extra_starts: int  = 3    # 0 = disabled; N = use top-N D_traj seeds as extra starts

    # Perturbation restart: kick current best + swap again to escape local optima
    inf_perturb_restarts: int = 3   # 0 = disabled; N = number of kick+swap restarts
    inf_perturb_kick: int = 1       # how many seeds to randomly replace per kick

    # Skip swap entirely: use CEM best directly, only run final eval (fast mode)
    inf_skip_swap: bool = True      # True = skip CVAE sampling & all polish steps
    inf_dtraj_only: bool = False    # True = ignore CEM checkpoint, use only D_traj top seeds

    # Hephaestus iterative refinement (loop-back after RL)
    n_hephaestus_loops: int  = 2     # 0 = disabled; 2 = two extra loop iterations
    gold_top_k: int          = 50    # top-k RL seed sets to MC-verify per loop
    gold_n_samples: int      = 200   # z samples from CVAE+policy per loop
    gold_mc_runs: int        = 500   # MC simulations to verify each gold seed set
    gold_weight: float       = 3.0   # DataSample weight for gold trajectories
    gold_threshold_gap: float = 4.0  # threshold = max(p90, best_F - gap)

    # Phase 2 extra init strategies using pre-computed baselines
    p2_extra_init: List[str] = field(default_factory=list)  # e.g. ["ks", "hbc"]

    # Phase 2 Stage B+: Endpoint neighborhood perturbation (Rec 1 + Rec 3)
    # After Stage C+D, generate r-swap variants around top MC-verified endpoints.
    # Radius scheduling: rank-1 endpoint gets most variants, lower ranks get fewer.
    p2_perturb_sampling: bool  = False   # enable endpoint neighborhood
    p2_perturb_top_k: int      = 5       # perturb top-K endpoints (rank-based)
    p2_perturb_r1_n: int       = 10      # #variants at r=1 (for rank-1 seed)
    p2_perturb_r2_n: int       = 5       # #variants at r=2
    p2_perturb_r3_n: int       = 2       # #variants at r=3
    p2_perturb_threshold: float = 0.85   # keep variant if F >= ratio × F(S_good)

    # Phase 2 Stage B+: Crossover between top endpoints (Rec 2)
    # Sample k nodes from union of two good endpoints → new candidate.
    p2_crossover: bool        = False    # enable crossover
    p2_crossover_pairs: int   = 3        # #endpoint pairs to cross
    p2_crossover_n: int       = 3        # #children per pair

    # Elite buffer: top-K seeds permanently kept in D_traj with high weight
    # Prevents CVAE from forgetting peak-quality seeds during iterative retraining.
    elite_top_k: int         = 5     # number of elite seeds to pin
    elite_weight: float      = 4.0   # max weight for best elite sample
    soft_weight_temp: float  = 2.0   # temperature for exp weighting (used when elite_rank_weights=False)
    # Rank-based elite weights: top seed gets elite_weight, each subsequent
    # seed gets half, giving [4, 2, 1, 0.5, 0.25].  Prevents single dominant
    # elite (e.g. community seed on wiki-vote) from collapsing CVAE to one mode.
    # Set False to revert to old exp((F-mean)/temp) weighting.
    elite_rank_weights: bool = True

    # Inference temperature (Fix 4): <1.0 promotes diversity, avoids mode collapse
    inference_temperature: float = 0.8

    # ── Hexaïssa ScoreNet (Phase 3.5) ────────────────────────────────────────
    # Trains ∇_z log p_good(z) via Denoising Score Matching on D_traj latents.
    # Provides two benefits:
    #   (a) CEM warm-start via Annealed Langevin Dynamics  (Idea 2)
    #   (b) Hybrid reward α·R_value + (1-α)·R_score in REINFORCE  (Idea 3)
    score_enabled:        bool  = True   # train ScoreNet after CVAE
    score_epochs:         int   = 300    # DSM training epochs
    score_beta:           float = 3.0    # importance weight temperature β
    score_langevin_steps: int   = 60     # Langevin steps for CEM population init
    score_use_guidance:   bool  = True   # enable hybrid reward in REINFORCE
    # Gaussian proposal (Idea 4): init CEM from N(μ,Σ) fitted on top D_traj
    gaussian_proposal_topk: int = 20     # number of top D_traj latents to fit

    # Evaluation
    eval_sims: int     = 10_000
    eval_seed: int     = 42

    # Reproducibility
    global_seed: int   = 42   # master RNG seed for torch / random / numpy

    # Output
    checkpoint_dir: str = "experiments/checkpoints"
    results_dir: str    = "experiments/results"
    device: str         = "cpu"

    # ── Resume / skip flags ───────────────────────────────────────────────────
    # When True, load checkpoint and skip that phase entirely.
    # --resume sets all skip flags automatically if checkpoint exists.
    resume:     bool = True    # auto-detect: skip any phase with valid checkpoint
    skip_p1:    bool = False   # skip Phase 1  (load h_v from checkpoint)
    skip_p2:    bool = False   # skip Phase 2  (load D_traj, h_G, v_phi)
    skip_p3:    bool = False   # skip Phase 3  (load CVAE)
    skip_p35:   bool = False   # skip Phase 3.5 (load ScoreNet)
    skip_p4:    bool = False   # skip Phase 4  (load policy / CEM result)

    def get_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase runners
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
#  Checkpoint helpers  (save / load per phase)
# ═══════════════════════════════════════════════════════════════════════════════

import pickle as _pickle

def _ckpt(cfg: GIMConfig, name: str) -> str:
    """Return full path for a checkpoint file."""
    return os.path.join(cfg.checkpoint_dir, f"{name}_{cfg.dataset}.pt")

def _ckpt_pkl(cfg: GIMConfig, name: str) -> str:
    return os.path.join(cfg.checkpoint_dir, f"{name}_{cfg.dataset}.pkl")

def _save_phase2(samples, mc_cache, h_G, v_phi, cfg: GIMConfig) -> None:
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    torch.save(h_G.cpu(), _ckpt(cfg, "h_G"))
    torch.save(v_phi.state_dict(), _ckpt(cfg, "v_phi"))
    with open(_ckpt_pkl(cfg, "d_traj"), "wb") as f:
        _pickle.dump(samples, f)
    with open(_ckpt_pkl(cfg, "mc_cache"), "wb") as f:
        _pickle.dump(mc_cache, f)
    print(f"[Checkpoint] Phase 2 saved: h_G, v_phi, d_traj, mc_cache")

def _load_phase2(cfg: GIMConfig, h_v: torch.Tensor):
    """Load Phase 2 outputs. Returns (samples, mc_cache, h_G, v_phi) or None."""
    paths = [_ckpt(cfg, "h_G"), _ckpt(cfg, "v_phi"),
             _ckpt_pkl(cfg, "d_traj"), _ckpt_pkl(cfg, "mc_cache")]
    if not all(os.path.exists(p) for p in paths):
        return None
    dev = cfg.get_device()
    h_G = torch.load(_ckpt(cfg, "h_G"), map_location=dev)
    v_phi = ValueNetwork(embed_dim=h_v.shape[-1]).to(dev)
    v_phi.load_state_dict(torch.load(_ckpt(cfg, "v_phi"), map_location=dev))
    v_phi.eval()
    with open(_ckpt_pkl(cfg, "d_traj"), "rb") as f:
        samples = _pickle.load(f)
    with open(_ckpt_pkl(cfg, "mc_cache"), "rb") as f:
        mc_cache = _pickle.load(f)
    print(f"[Checkpoint] Phase 2 loaded: {len(samples)} samples, "
          f"best_F={max(s.score for s in samples):.4f}")
    return samples, mc_cache, h_G, v_phi

def _save_phase4_cem(cem_best_z, cem_best_S, cem_best_F, cfg: GIMConfig) -> None:
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    torch.save({
        "cem_best_z": cem_best_z.cpu() if cem_best_z is not None else None,
        "cem_best_S": sorted(cem_best_S.nodes) if cem_best_S is not None else [],
        "cem_best_F": float(cem_best_F),
    }, _ckpt(cfg, "cem_result"))
    print(f"[Checkpoint] CEM result saved: best_F={cem_best_F:.4f}")

def _load_phase4_cem(cfg: GIMConfig):
    """Returns dict with cem_best_z, cem_best_S, cem_best_F or None."""
    path = _ckpt(cfg, "cem_result")
    if not os.path.exists(path):
        return None
    dev = cfg.get_device()
    d = torch.load(path, map_location=dev, weights_only=False)
    print(f"[Checkpoint] CEM result loaded: best_F={d['cem_best_F']:.4f}")
    return d

def _should_skip(flag: bool, resume: bool, *ckpt_paths) -> bool:
    """Return True if this phase should be skipped."""
    if flag:
        return True
    if resume:
        return all(os.path.exists(p) for p in ckpt_paths)
    return False


def phase1(
    graph: GraphData,
    communities: CommunityData,
    cfg: GIMConfig,
) -> torch.Tensor:
    """Phase 1: Train GATv2, return h_v [N, d]."""
    print("\n" + "=" * 60)
    print("  PHASE 1: Representation Learning (GATv2)")
    print("=" * 60)
    dev = cfg.get_device()

    p1_cfg = Phase1Config(
        hidden_channels=cfg.p1_hidden,
        num_layers=cfg.p1_layers,
        heads=cfg.p1_heads,
        n_epochs=cfg.p1_epochs,
        lr=cfg.p1_lr,
        log_every=100,
    )

    h_v = run_phase1(
        graph, communities,
        config=p1_cfg,
        device=dev,
        checkpoint_dir=cfg.checkpoint_dir,
        dataset_name=cfg.dataset,
        use_degree_proxy=cfg.p1_degree_proxy,
        label_num_sim=cfg.p1_label_sims,
    )
    return h_v


def phase2(
    graph: GraphData,
    communities: CommunityData,
    h_v: torch.Tensor,
    cfg: GIMConfig,
) -> tuple:
    """Phase 2: Build D_traj. Returns (samples, cache, h_G)."""
    print("\n" + "=" * 60)
    print("  PHASE 2: Solution Dataset Construction (Trajectories)")
    print("=" * 60)
    dev = cfg.get_device()
    h_v = h_v.to(dev)

    from models.value_net import ValueNetwork, ValueNetTrainer, TrainConfig
    from models.value_net import compute_seed_embedding_batch
    from phases.phase2_trajectory import init_seed_sets

    v_phi = ValueNetwork(embed_dim=cfg.p1_hidden).to(dev)
    h_G = h_v.mean(dim=0)  # graph-level context

    # ── Stage A: MC-evaluate all candidate seed sets ──────────────────────
    # IMPORTANT: use full_evaluate (F score) — NOT simulate_ic (σ spread).
    # Both V_phi bootstrap here and Stage C+D use F(S); mixing scales causes
    # V_phi to be miscalibrated and makes L_quality useless in Phase 3.
    seed_sets = init_seed_sets(graph, cfg.k, h_v, communities)

    # Inject pre-computed baseline seeds (KS / HBC / UBG / CELF) as extra high-quality init.
    # Priority order (fastest first):
    #   1. experiments/results/baselines_{dataset}_k{k}.json  — from run_baselines.py runs
    #   2. experiments/checkpoints/p2_extra_init_*.json       — local per-phase cache
    #   3. Re-compute on the fly (fallback, slowest)
    _extra_always_keep: set = set()
    _cached: dict = {}
    if cfg.p2_extra_init:
        import json as _json
        from baselines.imc import HBC, KS, UBG
        from baselines.greedy_kempe import GreedyCELF

        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        _cache_key = "_".join(sorted(n.lower() for n in cfg.p2_extra_init))
        _cache_path = os.path.join(
            cfg.checkpoint_dir,
            f"p2_extra_init_{cfg.dataset}_k{cfg.k}_seed{cfg.eval_seed}_{_cache_key}.json",
        )

        # ── Priority 1: load seeds from run_baselines.py results JSON ────────
        # File: experiments/results/baselines_{dataset}_k{k}.json
        # Contains {"baselines": {"ks": {"seeds": [...], "F": ...}, ...}}
        # Same default as run_baselines.py --results_dir
        _bl_results_dir = os.path.join(
            os.path.dirname(cfg.checkpoint_dir),  # experiments/checkpoints → experiments/
            "results",
        )
        _bl_results_path = os.path.join(
            _bl_results_dir,
            f"baselines_{cfg.dataset}_k{cfg.k}.json",
        )
        _bl_seeds_from_results: dict = {}  # name_lower → List[int]
        if os.path.exists(_bl_results_path):
            try:
                with open(_bl_results_path) as _f:
                    _bl_data = _json.load(_f)
                for _bl_name, _bl_res in _bl_data.get("baselines", {}).items():
                    _bl_seeds = _bl_res.get("seeds")
                    if _bl_seeds and len(_bl_seeds) == cfg.k:
                        _bl_seeds_from_results[_bl_name.lower()] = _bl_seeds
                if _bl_seeds_from_results:
                    print(f"[Phase2] Found pre-computed baseline seeds in {_bl_results_path}: "
                          f"{list(_bl_seeds_from_results.keys())}")
            except Exception as _e:
                print(f"[Phase2] Warning: could not parse {_bl_results_path}: {_e}")

        # ── Priority 2: local per-phase cache ────────────────────────────────
        _cached: dict = {}
        if os.path.exists(_cache_path):
            with open(_cache_path) as _f:
                _cached = _json.load(_f)
            print(f"[Phase2] Loaded extra-init cache: {_cache_path}")

        _newly_computed: dict = {}
        for _name in cfg.p2_extra_init:
            _name_lower = _name.lower()
            _key = f"{_name_lower}_init"

            # Check priority 1: run_baselines results JSON
            if _name_lower in _bl_seeds_from_results:
                _nodes = _bl_seeds_from_results[_name_lower]
                seed_sets[_key] = SeedSet(nodes=set(_nodes))
                _extra_always_keep.add(_key)
                # Also write into local cache so future runs are faster
                if _key not in _cached:
                    _newly_computed[_key] = _nodes
                print(f"[Phase2] {_name.upper()} init loaded from baselines results JSON (F already computed)")

            # Check priority 2: local p2_extra_init cache
            elif _key in _cached:
                seed_sets[_key] = SeedSet(nodes=set(_cached[_key]))
                _extra_always_keep.add(_key)
                print(f"[Phase2] {_name.upper()} init loaded from local cache")

            # Fallback: compute on the fly
            elif _name_lower == "ks":
                _m = KS(graph, communities, k=cfg.k, seed=cfg.eval_seed, device=cfg.device)
                _nodes = _m.infer(verbose=False)
                seed_sets[_key] = SeedSet(nodes=set(_nodes))
                _extra_always_keep.add(_key)
                _newly_computed[_key] = _nodes
                print(f"[Phase2] Injected KS init seed set (computed)")
            elif _name_lower == "hbc":
                _m = HBC(graph, communities, k=cfg.k, seed=cfg.eval_seed, device=cfg.device)
                _nodes = _m.infer(verbose=False)
                seed_sets[_key] = SeedSet(nodes=set(_nodes))
                _extra_always_keep.add(_key)
                _newly_computed[_key] = _nodes
                print(f"[Phase2] Injected HBC init seed set (computed)")
            elif _name_lower == "ubg":
                _mc = max(100, cfg.p2_mc_stage_a // 2)
                _m = UBG(graph, communities, k=cfg.k, mc_runs=_mc,
                         seed=cfg.eval_seed, device=cfg.device)
                _nodes = _m.infer(verbose=False)
                seed_sets[_key] = SeedSet(nodes=set(_nodes))
                _extra_always_keep.add(_key)
                _newly_computed[_key] = _nodes
                print(f"[Phase2] Injected UBG init seed set (computed, mc_runs={_mc})")
            elif _name_lower == "celf":
                _mc_celf = max(100, cfg.p2_mc_stage_a // 5)
                _m = GreedyCELF(graph, communities, k=cfg.k,
                                mc_runs=_mc_celf, mc_runs_init=max(50, _mc_celf // 2),
                                seed=cfg.eval_seed, device=cfg.device)
                _nodes = _m.infer(verbose=False)
                seed_sets[_key] = SeedSet(nodes=set(_nodes))
                _extra_always_keep.add(_key)
                _newly_computed[_key] = _nodes
                print(f"[Phase2] Injected CELF init seed set (computed, mc_runs={_mc_celf})")
            else:
                print(f"[Phase2] WARNING: unknown extra-init baseline '{_name}', skipping")

        if _newly_computed:
            _cached.update(_newly_computed)
            with open(_cache_path, "w") as _f:
                _json.dump(_cached, _f)
            print(f"[Phase2] Saved extra-init cache: {_cache_path}")

    print(f"[Phase2 Stage A] Evaluating {len(seed_sets)} seed sets with MC "
          f"(T={cfg.p2_mc_stage_a}, metric=F) ...")

    _ALWAYS_KEEP = {"degree", "community", "bridge",
                    "community_spread", "community_intra"} | _extra_always_keep
    stage_a: List[Tuple] = []
    for name, S in seed_sets.items():
        eval_result = full_evaluate(
            graph, communities, S,
            num_simulations=cfg.p2_mc_stage_a,
            default_prob=cfg.default_prob,
            seed=cfg.eval_seed,
            device=dev,
        )
        f_score = float(eval_result.F_score)
        h_S = compute_seed_embedding_batch(h_v, [S])[0]
        stage_a.append((name, S, h_S, f_score))
        print(f"  {name}: F={f_score:.4f}")

    # ── Quality gate ──────────────────────────────────────────────────────
    # Two-stage filter:
    # 1. Adaptive threshold: max(floor, ratio × best_random_F) — scales per dataset
    # 2. Top-N count filter (cfg.p2_top_trajectories)
    # Strong strategies (degree, community, bridge) bypass the threshold.
    n_total = len(stage_a)
    strong_rows = [(n, S, h, sc) for (n, S, h, sc) in stage_a if n in _ALWAYS_KEEP]
    random_rows = sorted(
        [(n, S, h, sc) for (n, S, h, sc) in stage_a if n not in _ALWAYS_KEEP],
        key=lambda x: x[3], reverse=True,
    )
    # Adaptive threshold: scales with the dataset's own score distribution
    _all_random_scores = [sc for (_, _, _, sc) in random_rows]
    _best_random_F = max(_all_random_scores) if _all_random_scores else 0.0
    _F_HARD_MIN = max(cfg.p2_quality_floor, cfg.p2_quality_ratio * _best_random_F)
    random_rows_filtered = [(n, S, h, sc) for (n, S, h, sc) in random_rows
                            if sc >= _F_HARD_MIN]
    # Guarantee minimum keep: always keep at least p2_min_random_keep seeds
    if len(random_rows_filtered) < cfg.p2_min_random_keep:
        random_rows_filtered = random_rows[:cfg.p2_min_random_keep]
    n_after_hard = len(strong_rows) + len(random_rows_filtered)

    # Count-based cap
    if cfg.p2_top_trajectories > 0 and n_after_hard > cfg.p2_top_trajectories:
        n_random_slots = max(0, cfg.p2_top_trajectories - len(strong_rows))
        random_rows_filtered = random_rows_filtered[:n_random_slots]

    stage_a = strong_rows + random_rows_filtered
    kept_scores = [sc for _, _, _, sc in stage_a]
    print(f"[Phase2 Stage A] Quality filter: {n_total} → {len(stage_a)} seed sets "
          f"(adaptive F≥{_F_HARD_MIN:.2f} [floor={cfg.p2_quality_floor}, "
          f"ratio={cfg.p2_quality_ratio}×{_best_random_F:.2f}], "
          f"min_keep={cfg.p2_min_random_keep}, cap={cfg.p2_top_trajectories}; "
          f"min kept={min(kept_scores):.4f})")

    # Rebuild filtered seed_sets and bootstrap tensors
    seed_sets      = {name: S        for name, S, h_S, sc in stage_a}
    h_S_bootstrap  = [h_S            for name, S, h_S, sc in stage_a]
    labels_bootstrap = [sc           for name, S, h_S, sc in stage_a]

    # Bootstrap V_phi on filtered seed sets
    h_S_boot_t   = torch.stack(h_S_bootstrap).to(dev)
    labels_boot_t = torch.tensor(labels_bootstrap, dtype=torch.float32, device=dev)

    vphi_cfg = TrainConfig(lr=5e-4, epochs=500, patience=50, log_every=0)
    vphi_trainer = ValueNetTrainer(model=v_phi, config=vphi_cfg, device=dev)
    vphi_trainer.fit(h_S_boot_t, labels_boot_t)
    print(f"[Phase2 Stage A] V_phi bootstrapped on {len(seed_sets)} "
          f"quality-filtered seed sets")

    # Stage B: Build trajectories (no MC) — use quality-filtered seed sets from Stage A
    print(f"[Phase2 Stage B] Building trajectories from {len(seed_sets)} filtered seed sets...")
    traj_dataset = build_all_trajectories(
        graph=graph,
        k=cfg.k,
        h_v=h_v,
        V_phi=v_phi,
        communities=communities,
        H=cfg.p2_H,
        k_neighbors=cfg.p2_k_neighbors,
        h_G=h_G,
        early_stop=True,
        seed_sets_override=seed_sets,
    )
    print(f"  {traj_dataset}")

    # Stage C+D: MC verify endpoints, assemble D_traj
    print("[Phase2 Stage C+D] MC verifying endpoints + assembling D_traj")
    samples, mc_cache = build_dataset_from_trajectory_dataset(
        graph=graph,
        traj_dataset=traj_dataset,
        communities=communities,
        num_simulations=cfg.p2_mc_stage_c,
        default_prob=cfg.default_prob,
        mc_seed=cfg.eval_seed,
        device=dev,
    )

    # Retrain V_phi on all ~24 samples with weights
    h_S_all, scores_all, weights_all = samples_to_tensors(samples, h_v)
    vphi_cfg2 = TrainConfig(lr=5e-4, epochs=500, patience=50, log_every=0)
    vphi_trainer2 = ValueNetTrainer(model=v_phi, config=vphi_cfg2, device=dev)
    vphi_trainer2.fit(h_S_all.to(dev), scores_all.to(dev), weights_all.to(dev))
    print(f"  D_traj: {len(samples)} samples, V_phi retrained")

    # ── Stage B+: Endpoint neighborhood + crossover ───────────────────────
    # Rec 1+3: perturb around top MC-verified endpoints with radius scheduling
    # Rec 2:   crossover union-sample between pairs of top endpoints
    if cfg.p2_perturb_sampling or cfg.p2_crossover:
        import random as _rnd_p2
        _rng_p2 = _rnd_p2.Random(cfg.eval_seed + 9999)
        from phases.dataset_builder import DataSample as _DataSample2
        from models.value_net import compute_seed_embedding_batch as _cseb

        # Collect top MC-verified endpoints ranked by F score
        _top_n_ep = min(cfg.p2_perturb_top_k, len(samples))
        _verified_ep = sorted(
            [s for s in samples if s.is_mc_verified],
            key=lambda s: s.score, reverse=True
        )[:_top_n_ep]

        _perturb_new: List = []
        _next_traj_idx = max((s.trajectory_idx for s in samples), default=0) + 1
        all_nodes_p2 = list(range(graph.num_nodes))

        # Pre-compute h_v norms for all nodes (used by sorted-greedy r=1 swap)
        # h_v[v].norm() ≈ influence potential of node v from GNN embedding.
        _hv_norms = h_v.norm(dim=-1)  # shape [N]

        # ── Rec 1+3: Endpoint neighborhood with radius scheduling ─────────
        # r=1: sorted-greedy swap (rearrangement inequality)
        #      → remove weakest seed, add strongest non-seed by h_v norm
        #      → deterministic, same MC cost, higher expected gain
        # r=2, r=3: random (preserve diversity)
        if cfg.p2_perturb_sampling and _verified_ep:
            print(f"  [Stage B+] Perturb neighborhood: top-{len(_verified_ep)} endpoints "
                  f"× (r1={cfg.p2_perturb_r1_n}, r2={cfg.p2_perturb_r2_n}, r3={cfg.p2_perturb_r3_n})"
                  f"  [sorted-greedy on r=1]")
            for _rank, _ep in enumerate(_verified_ep):
                _S_nodes = list(_ep.seed_set.nodes)
                _non_seeds = [v for v in all_nodes_p2 if v not in _ep.seed_set.nodes]
                _f_good = _ep.score
                _threshold = cfg.p2_perturb_threshold * _f_good

                # Rank-based scaling: rank-0 gets full n, rank-4 gets 25%
                _scale = max(0.25, 1.0 - _rank * 0.2)
                _n1 = max(1, round(cfg.p2_perturb_r1_n * _scale))
                _n2 = max(1, round(cfg.p2_perturb_r2_n * _scale))
                _n3 = max(1, round(cfg.p2_perturb_r3_n * _scale))

                # Sorted-greedy for r=1: sort seeds ↑ (weakest out),
                # sort non-seeds ↓ (strongest in) — rearrangement inequality
                _seeds_sorted_asc  = sorted(_S_nodes,  key=lambda v: _hv_norms[v].item())
                _nonseeds_sorted_desc = sorted(_non_seeds, key=lambda v: _hv_norms[v].item(),
                                               reverse=True)

                for _r, _n_var, _w_base in [(1, _n1, 1.0), (2, _n2, 0.9), (3, _n3, 0.8)]:
                    _r_eff = min(_r, cfg.k, len(_non_seeds))
                    if _r_eff == 0:
                        continue
                    for _vi in range(_n_var):
                        if _r == 1:
                            # ── Sorted-greedy: pair i-th weakest seed
                            #    with i-th strongest non-seed ────────────
                            # Cycle through pairs so _n1 variants cover
                            # different (weak-seed, strong-nonseed) pairs.
                            _pair_idx = _vi % min(len(_seeds_sorted_asc),
                                                  len(_nonseeds_sorted_desc))
                            _v_out = _seeds_sorted_asc[_pair_idx]
                            _v_in  = _nonseeds_sorted_desc[_pair_idx]
                            _new_nodes = (set(_S_nodes) - {_v_out}) | {_v_in}
                        else:
                            # ── r=2, r=3: random (diversity) ─────────────
                            _out_idx  = _rng_p2.sample(range(len(_S_nodes)), _r_eff)
                            _in_nodes = _rng_p2.sample(_non_seeds, _r_eff)
                            _new_nodes = set(_S_nodes)
                            for _oi, _ii in zip(_out_idx, _in_nodes):
                                _new_nodes.discard(_S_nodes[_oi])
                                _new_nodes.add(_ii)

                        _S_var = SeedSet(nodes=_new_nodes)
                        _res_var = full_evaluate(
                            graph, communities, _S_var,
                            num_simulations=cfg.p2_mc_stage_c,
                            default_prob=cfg.default_prob,
                            seed=cfg.eval_seed + _vi + _rank * 1000,
                            device=dev,
                        )
                        _f_var = float(_res_var.F_score)
                        if _f_var >= _threshold:
                            _perturb_new.append(_DataSample2(
                                seed_set=_S_var,
                                score=_f_var,
                                weight=_w_base,
                                is_mc_verified=True,
                                trajectory_idx=_next_traj_idx,
                                step_idx=0,
                                strategy=f"perturb_r{_r}_rank{_rank}",
                            ))
                            _next_traj_idx += 1

        # ── Rec 2: Crossover between top endpoint pairs ───────────────────
        if cfg.p2_crossover and len(_verified_ep) >= 2:
            _cross_pairs: List = []
            for _i in range(len(_verified_ep)):
                for _j in range(_i + 1, len(_verified_ep)):
                    _cross_pairs.append((_i, _j))
                    if len(_cross_pairs) >= cfg.p2_crossover_pairs:
                        break
                if len(_cross_pairs) >= cfg.p2_crossover_pairs:
                    break
            print(f"  [Stage B+] Crossover: {len(_cross_pairs)} pairs "
                  f"× {cfg.p2_crossover_n} children each")
            for _pi, (_i, _j) in enumerate(_cross_pairs):
                _ep1, _ep2 = _verified_ep[_i], _verified_ep[_j]
                _union = list(_ep1.seed_set.nodes | _ep2.seed_set.nodes)
                if len(_union) < cfg.k:
                    continue
                _f_thresh_cross = cfg.p2_perturb_threshold * max(_ep1.score, _ep2.score)
                for _ci in range(cfg.p2_crossover_n):
                    _child_nodes = set(_rng_p2.sample(_union, cfg.k))
                    _S_child = SeedSet(nodes=_child_nodes)
                    _res_child = full_evaluate(
                        graph, communities, _S_child,
                        num_simulations=cfg.p2_mc_stage_c,
                        default_prob=cfg.default_prob,
                        seed=cfg.eval_seed + _pi * 100 + _ci + 50000,
                        device=dev,
                    )
                    _f_child = float(_res_child.F_score)
                    if _f_child >= _f_thresh_cross:
                        _perturb_new.append(_DataSample2(
                            seed_set=_S_child,
                            score=_f_child,
                            weight=1.0,
                            is_mc_verified=True,
                            trajectory_idx=_next_traj_idx,
                            step_idx=0,
                            strategy=f"crossover_ep{_i}xep{_j}",
                        ))
                        _next_traj_idx += 1

        if _perturb_new:
            _f_p_min = min(s.score for s in _perturb_new)
            _f_p_max = max(s.score for s in _perturb_new)
            samples = samples + _perturb_new
            print(f"  [Stage B+] +{len(_perturb_new)} samples "
                  f"(F={_f_p_min:.4f}–{_f_p_max:.4f}) → D_traj={len(samples)}")
        else:
            print(f"  [Stage B+] 0 samples passed threshold "
                  f"(top endpoint F={_verified_ep[0].score:.4f} × {cfg.p2_perturb_threshold:.2f}"
                  f" = {_verified_ep[0].score * cfg.p2_perturb_threshold:.4f})")

    # ── Elite buffer: pin top-K seeds with rank-based weights ────────────
    # Two weighting modes:
    #
    # [Default] elite_rank_weights=True — rank-based geometric decay:
    #   weight_i = elite_weight × 0.5^i  →  [4.0, 2.0, 1.0, 0.5, 0.25]
    #   Ensures ALL top-K elites get non-trivial weight even when one elite
    #   dominates the score range (e.g. community seed F=34 vs others F≈7 on
    #   wiki-vote). Prevents CVAE from collapsing to a single-mode distribution.
    #
    # [Legacy] elite_rank_weights=False — exp((F-mean)/temp) scaling:
    #   Works well when elite F scores are spread over a moderate range
    #   (e.g. email-eu-core where top-5 range from 38–41).
    import math as _math
    from phases.dataset_builder import DataSample as _DataSample
    # Elite selection: prefer MC-verified samples so V_phi proxy scores
    # (which may be on a different scale) do not crowd out real F(S) values.
    _mc_verified = [s for s in samples if s.is_mc_verified]
    _pool = _mc_verified if len(_mc_verified) >= cfg.elite_top_k else samples
    sorted_by_score = sorted(_pool, key=lambda s: s.score, reverse=True)
    elite_candidates = sorted_by_score[:cfg.elite_top_k]

    if cfg.elite_rank_weights:
        # Geometric decay: top gets elite_weight, each next gets half
        _raw_sw = [cfg.elite_weight * (0.5 ** i) for i in range(len(elite_candidates))]
    else:
        _mean_F = sum(s.score for s in samples) / len(samples)
        _raw_sw = [_math.exp((s.score - _mean_F) / cfg.soft_weight_temp)
                   for s in elite_candidates]
        _scale = cfg.elite_weight / max(_raw_sw)
        _raw_sw = [w * _scale for w in _raw_sw]

    elite_samples = [
        _DataSample(
            seed_set=s.seed_set,
            score=s.score,
            weight=_raw_sw[i],
            is_mc_verified=s.is_mc_verified,
            trajectory_idx=len(samples) + i,
            step_idx=s.step_idx,
            strategy=f"elite_{s.strategy}",
        )
        for i, s in enumerate(elite_candidates)
    ]
    samples = samples + elite_samples
    elite_min_F = min(e.score for e in elite_samples)
    elite_weights_fmt = ", ".join(f"{e.weight:.2f}" for e in elite_samples)
    _wmode = "rank" if cfg.elite_rank_weights else "exp"
    print(f"  [Elite] Pinned top-{len(elite_samples)} seeds "
          f"(mode={_wmode}, weights=[{elite_weights_fmt}], "
          f"F range={elite_min_F:.4f}–{elite_samples[0].score:.4f}) "
          f"→ D_traj={len(samples)} total")

    # Save all Phase 2 outputs for resume/inference_only
    _save_phase2(samples, mc_cache, h_G, v_phi, cfg)

    return samples, mc_cache, h_G, v_phi, _cached


def phase3(
    samples,
    h_v: torch.Tensor,
    h_G: torch.Tensor,
    v_phi: ValueNetwork,
    cfg: GIMConfig,
    warm_cvae: Optional["CVAE"] = None,
) -> CVAE:
    """Phase 3: Train CVAE on D_traj. Returns trained CVAE.

    Parameters
    ----------
    warm_cvae : CVAE or None
        If provided (Hephaestus re-train), load its weights as a warm-start
        and fine-tune with a reduced iteration budget (p3_iters // 3).
        The architecture must match (same latent_dim / hidden_dim).
        If None (initial training), trains from scratch with full budget.
    """
    print("\n" + "=" * 60)
    is_finetune = warm_cvae is not None
    if is_finetune:
        print("  PHASE 3 (fine-tune): CVAE warm-start on augmented D_traj")
    else:
        print("  PHASE 3: Distribution Learning (CVAE)")
    print("=" * 60)
    dev = cfg.get_device()
    h_v = h_v.to(dev)
    h_G = h_G.to(dev)

    N = h_v.size(0)

    # Build training tensors
    h_S_all, scores_all, weights_all = samples_to_tensors(samples, h_v)

    # Build binary target vectors [M, N]
    M = len(samples)
    target_v = torch.zeros(M, N, dtype=torch.float32)
    for i, sample in enumerate(samples):
        for node in sample.seed_set.nodes:
            if node < N:
                target_v[i, node] = 1.0

    cvae = CVAE(
        embed_dim=cfg.p1_hidden,
        latent_dim=cfg.p3_latent_dim,
        hidden_dim=cfg.p3_hidden,
    ).to(dev)

    # Warm-start: copy weights from previous CVAE, then fine-tune
    if is_finetune:
        cvae.load_state_dict(warm_cvae.state_dict())
        # Fine-tune budget: 1/3 of original iters, lower LR, no warmup needed
        finetune_iters = max(500, cfg.p3_iters // 3)
        finetune_lr    = cfg.p3_lr * 0.3
        print(f"  [Phase3-FT] iters={finetune_iters}  lr={finetune_lr:.2e}  "
              f"(from {cfg.p3_iters} iters full-train)")
        cvae_cfg = CVAETrainConfig(
            lr=finetune_lr,
            max_iterations=finetune_iters,
            warmup_steps=0,                  # already warm — skip ramp-up
            beta_max=cfg.p3_beta_max,
            lambda_vp=cfg.p3_lambda_vp,
            gamma=cfg.p3_gamma,
        )
    else:
        cvae_cfg = CVAETrainConfig(
            lr=cfg.p3_lr,
            max_iterations=cfg.p3_iters,
            warmup_steps=max(1, cfg.p3_iters // 5),
            beta_max=cfg.p3_beta_max,
            lambda_vp=cfg.p3_lambda_vp,
            gamma=cfg.p3_gamma,
        )

    trainer = CVAETrainer(model=cvae, config=cvae_cfg, v_phi=v_phi, device=dev)
    trainer.fit(h_S_all.to(dev), h_G, h_v, target_v.to(dev),
                sample_weights=weights_all.to(dev))

    # Save checkpoint with architecture config (for safe resume across hyperparams)
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    ckpt = os.path.join(cfg.checkpoint_dir, f"cvae_{cfg.dataset}.pt")
    torch.save({
        "state_dict": cvae.state_dict(),
        "config": {
            "embed_dim":  h_v.shape[-1],
            "latent_dim": cfg.p3_latent_dim,
            "hidden_dim": cfg.p3_hidden,
        },
    }, ckpt)
    print(f"[Phase3] CVAE checkpoint saved: {ckpt}")

    return cvae


# ═══════════════════════════════════════════════════════════════════════════════
#  Phase 3.5 — ScoreNet Training  (Hexaïssa Idea 1)
# ═══════════════════════════════════════════════════════════════════════════════

def phase3_5(
    samples,
    cvae: CVAE,
    h_v: torch.Tensor,
    h_G: torch.Tensor,
    cfg: "GIMConfig",
) -> Optional["ScoreNet"]:
    """Phase 3.5: Train ScoreNet s_θ(z,σ) ≈ ∇_z log p_good(z) on D_traj.

    Encodes every D_traj seed set through the CVAE posterior to obtain
    latent vectors z, then trains ScoreNet using Importance-Weighted
    Denoising Score Matching (IW-DSM).

    Returns
    -------
    ScoreNet (eval mode) if score_enabled=True, else None.
    """
    if not cfg.score_enabled or not _SCORENET_AVAILABLE:
        if not _SCORENET_AVAILABLE:
            print("[Phase3.5] ScoreNet module not available — skipping")
        return None

    print("\n" + "=" * 60)
    print("  PHASE 3.5: ScoreNet Training  (Hexaïssa Score Field)")
    print("=" * 60)
    dev = cfg.get_device()
    cvae.eval()
    h_v = h_v.to(dev)
    h_G = h_G.to(dev)

    # ── Encode D_traj samples → latent vectors ────────────────────────────
    from models.value_net import compute_seed_embedding
    d_traj_encoded: List[dict] = []
    with torch.no_grad():
        for sample in samples:
            try:
                h_S = compute_seed_embedding(h_v, sample.seed_set)   # [d]
                mu, _ = cvae.encode(
                    h_S.unsqueeze(0).to(dev),
                    h_G.unsqueeze(0),
                )
                d_traj_encoded.append({
                    "z": mu.squeeze(0).cpu(),
                    "F": float(sample.score),
                })
            except Exception:
                pass   # skip malformed samples

    if len(d_traj_encoded) < 3:
        print(f"[Phase3.5] Too few encoded samples ({len(d_traj_encoded)}) — skipping")
        return None

    print(f"  [Phase3.5] Encoded {len(d_traj_encoded)} D_traj samples → latent z  "
          f"(d_z={cfg.p3_latent_dim})")
    F_vals = [item["F"] for item in d_traj_encoded]
    print(f"  [Phase3.5] F range: [{min(F_vals):.4f}, {max(F_vals):.4f}]  "
          f"epochs={cfg.score_epochs}  β={cfg.score_beta}")

    # ── Train ScoreNet ────────────────────────────────────────────────────
    score_net = ScoreNet(
        latent_dim=cfg.p3_latent_dim,
        hidden_dim=256,
        n_layers=3,
    ).to(dev)

    trainer = ScoreNetTrainer(
        score_net=score_net,
        d_traj=d_traj_encoded,
        config=ScoreNetConfig(
            beta=cfg.score_beta,
            n_epochs=cfg.score_epochs,
            batch_size=min(256, len(d_traj_encoded) * 4),
            log_every=max(1, cfg.score_epochs // 5),
        ),
        device=dev,
    )
    trainer.fit()

    # ── Save checkpoint with architecture config ──────────────────────────
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    ckpt = os.path.join(cfg.checkpoint_dir, f"score_net_{cfg.dataset}.pt")
    torch.save({
        "state_dict": score_net.state_dict(),
        "config": {
            "latent_dim": cfg.p3_latent_dim,
            "hidden_dim": 256,
            "n_layers":   3,
        },
    }, ckpt)
    print(f"[Phase3.5] ScoreNet checkpoint saved: {ckpt}")

    score_net.eval()
    return score_net


def build_gaussian_proposal(
    samples,
    cvae: CVAE,
    h_v: torch.Tensor,
    h_G: torch.Tensor,
    cfg: "GIMConfig",
    top_k: int = 20,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Hexaïssa Idea 4: fit N(μ, diag(σ²)) from top-k D_traj latents.

    Returns (mu [d_z], sigma [d_z]) or None if not enough samples.
    """
    if not _SCORENET_AVAILABLE:
        return None
    if cvae is None:
        return None

    dev = cfg.get_device()
    cvae.eval()
    h_v = h_v.to(dev)
    h_G = h_G.to(dev)

    # Sort by F, take top_k
    sorted_samples = sorted(samples, key=lambda s: s.score, reverse=True)
    top_samples = sorted_samples[:min(top_k, len(sorted_samples))]

    from models.value_net import compute_seed_embedding
    zs = []
    with torch.no_grad():
        for sample in top_samples:
            try:
                h_S = compute_seed_embedding(h_v, sample.seed_set)
                mu, _ = cvae.encode(
                    h_S.unsqueeze(0).to(dev),
                    h_G.unsqueeze(0),
                )
                zs.append(mu.squeeze(0))
            except Exception:
                pass

    if len(zs) < 2:
        return None

    Z = torch.stack(zs)                      # [K, d_z]
    mu_g    = Z.mean(dim=0)                  # [d_z]
    sigma_g = Z.std(dim=0, unbiased=False).clamp(min=0.05)  # [d_z]
    print(f"  [GaussianProposal] top-{len(zs)} latents: "
          f"mu_norm={mu_g.norm():.3f}  mean_sigma={sigma_g.mean():.3f}")
    return mu_g, sigma_g


def phase4(
    cvae: CVAE,
    v_phi: ValueNetwork,
    h_v: torch.Tensor,
    h_G: torch.Tensor,
    cfg: GIMConfig,
    graph: GraphData,
    communities: CommunityData,
    warm_policy=None,
    loop_iter: int = 0,
    score_net=None,
    gaussian_proposal=None,
) -> tuple:
    """Phase 4: RL latent-space refinement.

    Option A (--no_phase4_rl): returns (NullPolicy, None) immediately.
    Option B (reinforce):      REINFORCE with MC IC reward + optional ScoreNet hybrid.
    Option C (cem):            CEM with optional Langevin warm-start + Gaussian proposal.

    Hexaïssa integration
    ─────────────────────
    score_net        : ScoreNet | None
        If provided and method=cem  → Langevin warm-start for population init.
        If provided and method=reinforce → hybrid reward α·R_value+(1-α)·R_score.
    gaussian_proposal: (mu, sigma) | None
        Fitted from top D_traj latents.  Used as CEM initial distribution
        when score_net is None (Idea 4 fallback).

    Returns
    -------
    (policy, rl_trainer)
    """
    from models.rl_policy import NullPolicy

    tag = f" [loop {loop_iter}]" if loop_iter > 0 else ""
    score_tag = " +ScoreNet" if score_net is not None else ""
    print("\n" + "=" * 60)

    # Resolve method
    method = (cfg.p4_method or "reinforce").lower()
    if not cfg.p4_use_rl and method == "reinforce":
        method = "none"

    # ── Option A: RL disabled ─────────────────────────────────────────────
    if method == "none":
        print(f"  PHASE 4{tag}: DISABLED — using NullPolicy (Δz=0)")
        print("=" * 60)
        print("  Greedy swap / multi-candidate polish at inference will compensate.")
        return NullPolicy(latent_dim=cfg.p3_latent_dim), None

    # ── Option C: CEM + Hexaïssa Langevin/Gaussian warm-start ────────────
    if method == "cem":
        from models.rl_policy import CEMConfig, CEMTrainer
        init_mode = ("Langevin" if score_net is not None
                     else "GaussProposal" if gaussian_proposal is not None
                     else "N(0,I)")
        print(f"  PHASE 4{tag}: CEM{score_tag} (pop={cfg.p4_cem_pop}, "
              f"iter={cfg.p4_cem_iter}, mc={cfg.p4_cem_mc}, init={init_mode})")
        print("=" * 60)
        dev = cfg.get_device()
        cvae.eval()
        h_v_d = h_v.to(dev)
        h_G_d = h_G.to(dev)

        cem_cfg = CEMConfig(
            pop_size=cfg.p4_cem_pop,
            elite_frac=cfg.p4_cem_elite,
            n_iter=cfg.p4_cem_iter,
            mc_runs=cfg.p4_cem_mc,
            mc_seed=cfg.eval_seed,
            sigma_init=cfg.p4_cem_sigma,
            sigma_scale=cfg.p4_cem_sigma_scale,
            default_prob=cfg.default_prob,
            verbose=True,
        )
        # Pass score_net for Langevin warm-start (Hexaïssa Idea 2)
        cem = CEMTrainer(
            cvae=cvae, h_v=h_v_d, h_G=h_G_d, k=cfg.k,
            graph=graph, communities=communities,
            config=cem_cfg, device=dev,
            score_net=score_net,
            langevin_steps=cfg.score_langevin_steps,
        )
        # Pass Gaussian proposal (Hexaïssa Idea 4): always pass so CEM can
        # blend Langevin spread with D_traj-elite mean for better warm-start.
        z_star, S_star, F_star = cem.fit(
            gaussian_proposal=gaussian_proposal,
        )
        print(f"[Phase4/CEM] best F={F_star:.4f}  (z* shape={tuple(z_star.shape)})")
        # Save CEM result for resume/inference_only
        _save_phase4_cem(z_star.detach().cpu(), S_star, F_star, cfg)
        null = NullPolicy(latent_dim=cfg.p3_latent_dim)
        null.cem_best_z = z_star.detach().cpu()
        null.cem_best_S = S_star
        null.cem_best_F = F_star
        return null, None

    # ── Option B: REINFORCE + optional ScoreNet hybrid reward ────────────
    reward_mode = "MC IC" if cfg.p4_use_mc_reward else "V_phi proxy"
    if score_net is not None and cfg.score_use_guidance:
        reward_mode += " + ScoreNet hybrid"
    print(f"  PHASE 4: Latent Space Optimization (RL){tag}{score_tag}  "
          f"[reward={reward_mode}]")
    print("=" * 60)
    dev = cfg.get_device()
    h_v = h_v.to(dev)
    h_G = h_G.to(dev)

    policy = RLPolicy(
        latent_dim=cfg.p3_latent_dim,
        hidden_dim=256,
        epsilon=cfg.p4_epsilon,
        n_layers=4,
        enforce_l2=True,
    ).to(dev)

    # Warm-start from previous loop's policy
    if warm_policy is not None and not isinstance(warm_policy, NullPolicy):
        policy.load_state_dict(warm_policy.state_dict())
        print("[Phase4] Warm-started from previous loop's policy weights")

    rl_cfg = RLConfig(
        lr=cfg.p4_lr,
        epsilon=cfg.p4_epsilon,
        n_episodes=cfg.p4_episodes,
        log_every=5000,
        use_mc_reward=cfg.p4_use_mc_reward,
        mc_runs=cfg.p4_mc_runs,
        mc_seed=cfg.eval_seed,
        default_prob=cfg.default_prob,
        # Hexaïssa hybrid reward settings
        use_score_guidance=(score_net is not None and cfg.score_use_guidance),
        score_sigma=0.1,
        score_alpha_min=0.2,
        score_alpha_max=0.65,
    )
    if cfg.p4_use_mc_reward:
        print(f"[Phase4] MC reward: {cfg.p4_mc_runs} IC sims/episode × "
              f"batch={rl_cfg.batch_size} = "
              f"{cfg.p4_mc_runs * rl_cfg.batch_size * 2} sims/step")

    # z_pool: if ScoreNet available use Langevin warm-start, else N(0,I)
    print("[Phase4] Building z_pool ...")
    cvae.eval()
    if score_net is not None and _SCORENET_AVAILABLE:
        print(f"  [Phase4] Langevin warm-start for z_pool "
              f"({cfg.score_langevin_steps} steps)")
        z_pool = langevin_sample(
            score_net,
            n_samples=200,
            d_z=cfg.p3_latent_dim,
            n_steps=cfg.score_langevin_steps,
            device=dev,
        )
    else:
        with torch.no_grad():
            z_pool = torch.randn(200, cfg.p3_latent_dim, device=dev)

    rl_trainer = RLTrainer(
        policy=policy,
        cvae=cvae,
        v_phi=v_phi,
        h_v=h_v,
        h_G=h_G,
        k=cfg.k,
        config=rl_cfg,
        device=dev,
        graph=graph,
        communities=communities,
    )
    # Attach ScoreNet for hybrid reward
    if score_net is not None and cfg.score_use_guidance:
        rl_trainer.attach_score_net(score_net)
        print("[Phase4] ScoreNet attached for hybrid reward")

    rl_trainer.fit(z_pool)

    suffix = f"_loop{loop_iter}" if loop_iter > 0 else ""
    ckpt = os.path.join(cfg.checkpoint_dir, f"rl_policy_{cfg.dataset}{suffix}.pt")
    rl_trainer.save(ckpt)
    print(f"[Phase4] RL policy checkpoint saved: {ckpt}")

    return policy, rl_trainer


# ═══════════════════════════════════════════════════════════════════════════════
#  Hephaestus Gold Trajectory Injection
# ═══════════════════════════════════════════════════════════════════════════════

def collect_gold_seeds(
    rl_trainer: "RLTrainer",
    graph: GraphData,
    communities: CommunityData,
    cfg: GIMConfig,
) -> List[Tuple]:
    """Sample seed sets from CVAE+policy, swap-polish, MC-verify top-k.

    Algorithm:
      1. Sample ``gold_n_samples`` z vectors from the prior N(0,I).
      2. Apply the trained RL policy: z' = z + Δz.
      3. Decode each z' to a SeedSet via CVAE.
      4. Score each SeedSet with V_phi (fast proxy).
      5. Keep top ``gold_top_k`` by V_phi score.
      6. **Greedy-swap polish** each candidate (1 round, lightweight MC).
         Refines seed quality before committing to expensive verification.
      7. MC-verify each polished set with ``gold_mc_runs`` simulations.
      8. Return sorted by MC F(S) descending.

    Returns
    -------
    List of (SeedSet, F_score) sorted by F_score descending.
    """
    dev = cfg.get_device()
    n_samples = cfg.gold_n_samples
    top_k     = cfg.gold_top_k
    mc_runs   = cfg.gold_mc_runs
    k         = cfg.k

    rl_trainer.policy.eval()
    rl_trainer.cvae.eval()
    rl_trainer.v_phi.eval()

    print(f"  [Gold] Sampling {n_samples} seed sets from CVAE+policy ...")
    z_pool = torch.randn(n_samples, rl_trainer.policy.latent_dim, device=dev)
    h_G_policy = rl_trainer.h_G       # [d_z] — already projected for policy
    h_G_orig   = rl_trainer.h_G_orig  # [d]   — for CVAE decoder and V_phi

    candidates: List[Tuple[float, object]] = []
    with torch.no_grad():
        # Batch policy forward: [n_samples, d_z]
        h_G_batch = h_G_policy.unsqueeze(0).expand(n_samples, -1)
        out = rl_trainer.policy(z_pool, h_G_batch)
        z_prime_pool = out.z_prime  # [n_samples, d_z]

        for i in range(n_samples):
            S = rl_trainer.cvae.decode_to_seedset(
                z_prime_pool[i], h_G_orig, rl_trainer.h_v, k
            )
            score = rl_trainer.v_phi.predict(
                rl_trainer.h_v, S,
                h_G=h_G_orig if rl_trainer.v_phi.use_context else None,
            )
            candidates.append((float(score), S))

    # Keep top_k by V_phi proxy
    candidates.sort(key=lambda x: x[0], reverse=True)
    top_candidates = candidates[:top_k]
    print(f"  [Gold] V_phi top-1 score: {top_candidates[0][0]:.4f}  "
          f"top-{top_k} threshold: {top_candidates[-1][0]:.4f}")

    # ── Greedy-swap polish before MC-verify ──────────────────────────────
    # 1 round, 50 MC sims (lightweight) — improves gold quality cheaply.
    # Only polished if the swap actually improves V_phi proxy.
    from inference import greedy_swap_polish
    print(f"  [Gold] Greedy-swap polishing {top_k} candidates (1 round, T=50) ...")
    polished_candidates: List[Tuple[float, object]] = []
    for v_score, S in top_candidates:
        try:
            S_polished = greedy_swap_polish(
                S, graph, communities,
                n_rounds=1, mc_runs=50,
                mc_seed=cfg.eval_seed, device=cfg.get_device(),
                verbose=False, two_hop=True,
            )
            polished_candidates.append((v_score, S_polished))
        except Exception:
            polished_candidates.append((v_score, S))  # fallback: keep original

    # MC-verify polished candidates
    print(f"  [Gold] MC-verifying {top_k} polished candidates (T={mc_runs}) ...")
    gold: List[Tuple] = []
    for i, (_, S) in enumerate(polished_candidates):
        F = compute_F(
            graph, communities, S,
            num_simulations=mc_runs,
            default_prob=cfg.default_prob,
            seed=cfg.eval_seed + i,
        )
        gold.append((S, float(F)))
        if (i + 1) % 10 == 0:
            print(f"    {i+1}/{top_k} verified, last F={F:.4f}")

    gold.sort(key=lambda x: x[1], reverse=True)
    print(f"  [Gold] Best MC F(S) = {gold[0][1]:.4f}  "
          f"Mean top-10 F(S) = {sum(g[1] for g in gold[:10])/10:.4f}")
    return gold


def inject_gold_trajectories(
    samples: List[DataSample],
    gold_seeds: List[Tuple],
    gold_weight: float = 3.0,
    loop_iter: int = 0,
) -> List[DataSample]:
    """Append gold seed sets as high-weight DataSamples to D_traj.

    Each gold seed set becomes a single-step "trajectory" (endpoint only),
    weighted ``gold_weight`` times higher than normal endpoints.  This
    biases CVAE retraining toward the high-F(S) region of solution space.

    Parameters
    ----------
    samples : existing D_traj list
    gold_seeds : list of (SeedSet, F_score) from collect_gold_seeds
    gold_weight : DataSample weight (default 3.0)
    loop_iter : loop index for strategy label

    Returns
    -------
    Extended D_traj list with gold samples appended.
    """
    base_idx = len(samples)
    gold_samples = [
        DataSample(
            seed_set=S,
            score=F_score,
            weight=gold_weight,
            is_mc_verified=True,
            trajectory_idx=base_idx + i,
            step_idx=0,
            strategy=f"gold_rl_loop{loop_iter}",
        )
        for i, (S, F_score) in enumerate(gold_seeds)
    ]
    return samples + gold_samples


# ═══════════════════════════════════════════════════════════════════════════════
#  Inference + Final Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def run_inference_and_evaluate(
    cvae: CVAE,
    policy: RLPolicy,
    v_phi: ValueNetwork,
    graph: GraphData,
    communities: CommunityData,
    h_v: torch.Tensor,
    h_G: torch.Tensor,
    cfg: GIMConfig,
    n_candidates: int = 200,
    mc_prescreen_top: int = 20,
    mc_prescreen_sims: int = 500,
    cem_best=None,
    extra_starts: Optional[List["SeedSet"]] = None,
) -> dict:
    """Sample → V_phi pre-rank → MC-verify top-N → return best by F.

    V_phi is not well-calibrated (predicts relative order, not absolute F),
    so picking the single top-V_phi candidate misses better solutions that
    ranked lower.  This function:

        1. Generates ``n_candidates`` seed sets via CVAE + RL.
        2. Pre-ranks by V_phi, keeps top ``mc_prescreen_top``.
        3. MC-verifies each with ``mc_prescreen_sims`` simulations (fast).
        4. Returns the best by MC F score, then re-evaluates with full
           ``cfg.eval_sims`` for the final reported number.
    """
    from inference import run_inference

    dev = cfg.get_device()
    h_v = h_v.to(dev)
    h_G = h_G.to(dev)

    # ── CEM best reference + winner tracking ─────────────────────────────
    from inference import greedy_swap_polish, multi_candidate_polish
    _cem_S        = cem_best.get("S")   if cem_best is not None else None
    _cem_F_approx = float(cem_best.get("F", 0.0)) if cem_best is not None else 0.0

    polished_set  = None
    _winner_name  = "none"
    _winner_time  = 0.0   # time of the step that produced the final result
    best_f_pre    = 0.0   # N/A when skip_swap=True
    best_sample   = None  # N/A when skip_swap=True
    mc_ranked     = []    # N/A when skip_swap=True

    # ── Fast path: skip CVAE sampling & swap, use CEM best or D_traj best ──
    if cfg.inf_dtraj_only:
        # Force D_traj-only mode: ignore any CEM checkpoint
        _cem_S = None
        _cem_F_approx = 0.0
        print(f"\n[Inference] --inf_dtraj_only: ignoring CEM checkpoint — using D_traj seeds only.")

    if cfg.inf_skip_swap:
        if _cem_S is None and not extra_starts:
            raise RuntimeError(
                "--inf_skip_swap requires either a CEM checkpoint or "
                "--inf_extra_starts > 0 (D_traj seeds). "
                "Run Phase 4 first or add --inf_extra_starts N."
            )

        if _cem_S is not None:
            polished_set = _cem_S
            _winner_name = "cem_direct"
            print(f"\n[Inference] --inf_skip_swap: skipping CVAE sampling & swap.")
            print(f"  Using CEM best directly  (F≈{_cem_F_approx:.4f})")
        else:
            # No CEM checkpoint (e.g. --skip_p4 on first run) — seed from D_traj best
            polished_set = extra_starts[0]
            _winner_name = "dtraj_direct_1"
            print(f"\n[Inference] --inf_skip_swap: no CEM checkpoint — "
                  f"seeding from D_traj best (no swap).")

        # ── Also compare D_traj top seeds (no swap, just direct MC eval) ──
        # D_traj may contain solutions found by B+ augmentation that exceed
        # CEM best (e.g. perturbations around high-quality baseline seeds).
        if extra_starts:
            print(f"\n[Inference] --inf_skip_swap: evaluating {len(extra_starts)} "
                  f"D_traj top seeds as direct candidates (no swap) ...")
            _f_curr = float(full_evaluate(graph, communities, polished_set,
                            num_simulations=500, default_prob=cfg.default_prob,
                            seed=cfg.eval_seed, device=dev).F_score)
            _label_curr = "CEM" if _cem_S is not None else "D_traj-1"
            print(f"  [{_label_curr}] F={_f_curr:.4f}")
            _start_idx = 0 if _cem_S is None else 0
            for _ei, _es in enumerate(extra_starts):
                if _cem_S is None and _ei == 0:
                    continue   # already used as seed, skip re-evaluation
                _f_es = float(full_evaluate(graph, communities, _es,
                              num_simulations=500, default_prob=cfg.default_prob,
                              seed=cfg.eval_seed, device=dev).F_score)
                print(f"  [D_traj {_ei+1}/{len(extra_starts)}] F={_f_es:.4f}  "
                      f"(current best={_f_curr:.4f})")
                if _f_es > _f_curr + 1e-4:
                    _f_curr = _f_es
                    polished_set = _es
                    _winner_name = f"dtraj_direct_{_ei+1}"
                    print(f"  [D_traj {_ei+1}] *** New best: {_f_curr:.4f} ***")

    else:
        # ── Full path: CVAE sample → MC prescreen → polish ───────────────
        print(f"\n[Inference] Sampling {n_candidates} candidates via CVAE+RL "
              f"(temperature={cfg.inference_temperature}) ...")
        all_samples = run_inference(
            cvae=cvae, policy=policy, v_phi=v_phi,
            h_v=h_v, h_G=h_G, k=cfg.k,
            n_samples=n_candidates,
            temperature=cfg.inference_temperature,
        )  # sorted best-first by V_phi

        # ── MC pre-screen: verify top-N by V_phi with lightweight T ──────
        top_by_vphi = all_samples[:mc_prescreen_top]
        print(f"[Inference] MC pre-screening top-{mc_prescreen_top} "
              f"(T={mc_prescreen_sims}) ...")

        for i, sample in enumerate(top_by_vphi):
            f_val = float(full_evaluate(
                graph, communities, sample.seed_set,
                num_simulations=mc_prescreen_sims,
                default_prob=cfg.default_prob,
                seed=cfg.eval_seed + i,
                device=dev,
            ).F_score)
            mc_ranked.append((f_val, sample))
            print(f"  [{i+1:2d}/{mc_prescreen_top}] V_phi={sample.v_phi_score:.4f}  "
                  f"MC F={f_val:.4f}")

        mc_ranked.sort(key=lambda x: x[0], reverse=True)
        best_f_pre, best_sample = mc_ranked[0]

        # ── CVAE polish ──────────────────────────────────────────────────
        if cfg.inf_multi_polish:
            print(f"\n[Inference] Multi-candidate polish (top_k={cfg.inf_multi_topk}, "
                  f"rounds={cfg.inf_multi_rounds}, mc={cfg.inf_multi_mc}, "
                  f"two_hop={cfg.inf_swap_two_hop or True}) ...")
            cand_sets = [s.seed_set for _, s in mc_ranked]
            _t0_step = time.perf_counter()
            polished_set, _polF = multi_candidate_polish(
                cand_sets, graph, communities,
                top_k=cfg.inf_multi_topk,
                n_rounds=cfg.inf_multi_rounds,
                mc_runs=cfg.inf_multi_mc,
                mc_seed=cfg.eval_seed,
                device=dev,
                two_hop=True,
                verbose=True,
            )
            _winner_name = "cvae_multi_polish"
            _winner_time = time.perf_counter() - _t0_step
        else:
            print(f"\n[Inference] Greedy swap polish "
                  f"(rounds=2, mc=200, two_hop={cfg.inf_swap_two_hop}) ...")
            _t0_step = time.perf_counter()
            polished_set = greedy_swap_polish(
                best_sample.seed_set, graph, communities,
                n_rounds=2, mc_runs=200, mc_seed=cfg.eval_seed,
                device=dev, verbose=True, two_hop=cfg.inf_swap_two_hop,
            )
            _winner_name = "cvae_swap"
            _winner_time = time.perf_counter() - _t0_step

        # ── CEM polish — only when multi_polish is OFF (fallback path) ────
        # When inf_multi_polish=True, CVAE multi-polish already covers diverse basins.
        if _cem_S is not None and not cfg.inf_multi_polish:
            print(f"\n[Inference] Polishing CEM candidate "
                  f"(F≈{_cem_F_approx:.4f}, rounds={max(cfg.inf_multi_rounds, 3)}, "
                  f"mc={max(cfg.inf_multi_mc, 400)}) ...")
            _t0_step = time.perf_counter()
            cem_polished = greedy_swap_polish(
                _cem_S, graph, communities,
                n_rounds=max(cfg.inf_multi_rounds, 3),
                mc_runs=max(cfg.inf_multi_mc, 400),
                mc_seed=cfg.eval_seed, device=dev,
                verbose=True, two_hop=True,
            )
            _t_cem_step = time.perf_counter() - _t0_step
            if polished_set is None:
                polished_set = cem_polished
                _winner_name = "cem_polish"
                _winner_time = _t_cem_step
            else:
                f_a = float(full_evaluate(graph, communities, polished_set,
                            num_simulations=500, default_prob=cfg.default_prob,
                            seed=cfg.eval_seed, device=dev).F_score)
                f_b = float(full_evaluate(graph, communities, cem_polished,
                            num_simulations=500, default_prob=cfg.default_prob,
                            seed=cfg.eval_seed, device=dev).F_score)
                print(f"  [Compare] cvae_polished={f_a:.4f}  cem_polished={f_b:.4f}")
                if f_b > f_a:
                    polished_set = cem_polished
                    _winner_name = "cem_polish"
                    _winner_time = _t_cem_step

        # Fallback: if somehow polished_set is still None
        if polished_set is None:
            polished_set = best_sample.seed_set

        # ── Extra starting points (D_traj top-K seeds) ───────────────────
        _swap_rounds_e = max(cfg.inf_multi_rounds, 2)
        _swap_mc_e = max(cfg.inf_multi_mc, 400)
        if extra_starts:
            print(f"\n[Inference] Extra starts: polishing {len(extra_starts)} additional "
                  f"seed sets (rounds={_swap_rounds_e}, mc={_swap_mc_e}) ...")
            _f_curr = float(full_evaluate(graph, communities, polished_set,
                            num_simulations=500, default_prob=cfg.default_prob,
                            seed=cfg.eval_seed, device=dev).F_score)
            for _ei, _es in enumerate(extra_starts):
                print(f"  [Extra {_ei+1}/{len(extra_starts)}] Polishing D_traj seed ...")
                _t0_step = time.perf_counter()
                _es_polished = greedy_swap_polish(
                    _es, graph, communities,
                    n_rounds=_swap_rounds_e, mc_runs=_swap_mc_e,
                    mc_seed=cfg.eval_seed, device=dev,
                    verbose=True, two_hop=True,
                )
                _t_es_step = time.perf_counter() - _t0_step
                _f_es = float(full_evaluate(graph, communities, _es_polished,
                              num_simulations=500, default_prob=cfg.default_prob,
                              seed=cfg.eval_seed, device=dev).F_score)
                print(f"  [Extra {_ei+1}] current_best={_f_curr:.4f}  "
                      f"extra_polished={_f_es:.4f}")
                if _f_es > _f_curr + 1e-4:
                    _f_curr = _f_es
                    polished_set = _es_polished
                    _winner_name = f"extra_start_{_ei+1}"
                    _winner_time = _t_es_step
                    print(f"  [Extra {_ei+1}] *** New best: {_f_curr:.4f} ***")

        # ── Perturbation restart ──────────────────────────────────────────
        if cfg.inf_perturb_restarts > 0:
            import random as _random
            _swap_mc_p = max(cfg.inf_multi_mc // 2, 200) if cfg.inf_multi_polish else 200
            _best_perturb_F = float(full_evaluate(graph, communities, polished_set,
                                    num_simulations=500, default_prob=cfg.default_prob,
                                    seed=cfg.eval_seed, device=dev).F_score)
            _N = graph.num_nodes
            print(f"\n[Inference] Perturbation restart "
                  f"(n={cfg.inf_perturb_restarts}, kick={cfg.inf_perturb_kick}, "
                  f"mc={_swap_mc_p}) starting from F={_best_perturb_F:.4f} ...")
            _rng = _random.Random(cfg.eval_seed + 7777)
            for _ri in range(cfg.inf_perturb_restarts):
                _kicked = set(polished_set.nodes)
                _non_seeds = [v for v in range(_N) if v not in _kicked]
                if not _non_seeds:
                    break
                for _ in range(min(cfg.inf_perturb_kick, len(_kicked))):
                    _v_out = _rng.choice(sorted(_kicked))
                    _v_in = _rng.choice(_non_seeds)
                    _kicked.discard(_v_out)
                    _kicked.add(_v_in)
                    _non_seeds = [u for u in _non_seeds if u != _v_in]
                from core.types import SeedSet as _SS2
                _t0_step = time.perf_counter()
                _kicked_polished = greedy_swap_polish(
                    _SS2(nodes=_kicked), graph, communities,
                    n_rounds=2, mc_runs=_swap_mc_p,
                    mc_seed=cfg.eval_seed + _ri, device=dev,
                    verbose=False, two_hop=True,
                )
                _t_kick_step = time.perf_counter() - _t0_step
                _f_kicked = float(full_evaluate(graph, communities, _kicked_polished,
                                  num_simulations=500, default_prob=cfg.default_prob,
                                  seed=cfg.eval_seed, device=dev).F_score)
                print(f"  [Perturb {_ri+1}/{cfg.inf_perturb_restarts}] "
                      f"polished_F={_f_kicked:.4f}  (best={_best_perturb_F:.4f})")
                if _f_kicked > _best_perturb_F + 1e-4:
                    _best_perturb_F = _f_kicked
                    polished_set = _kicked_polished
                    _winner_name = f"perturb_{_ri+1}"
                    _winner_time = _t_kick_step
                    print(f"  [Perturb {_ri+1}] *** New best: {_best_perturb_F:.4f} ***")

    # ── CEM floor guarantee: never return worse than CEM best ────────────
    # Regardless of what polish produced, the CEM best (computed before inference)
    # is a known lower bound — always fall back to it if polish underperformed.
    if _cem_S is not None:
        _f_polished_now = float(full_evaluate(graph, communities, polished_set,
                                num_simulations=500, default_prob=cfg.default_prob,
                                seed=cfg.eval_seed, device=dev).F_score)
        _f_cem_floor = float(full_evaluate(graph, communities, _cem_S,
                             num_simulations=500, default_prob=cfg.default_prob,
                             seed=cfg.eval_seed, device=dev).F_score)
        if _f_cem_floor > _f_polished_now + 1e-4:
            print(f"\n[Floor] CEM best ({_f_cem_floor:.4f}) > polished ({_f_polished_now:.4f})"
                  f" — reverting to CEM best as final candidate")
            polished_set = _cem_S
            _winner_name = "cem_floor"
            _winner_time = 0.0   # CEM best was computed during training, not inference
        else:
            print(f"\n[Floor] Polish ({_f_polished_now:.4f}) >= CEM floor ({_f_cem_floor:.4f}) ✓")

    # ── Gap diagnostic: D_traj best vs generated best ────────────────────
    if mc_ranked:
        best_generated_F = mc_ranked[0][0]
        print(f"\n[Gap] Best generated F={best_generated_F:.4f}")

    # ── Final evaluation with full eval_sims ─────────────────────────────
    print(f"\n[Inference] Final eval of best candidate (T={cfg.eval_sims}) ...")
    final_result = full_evaluate(
        graph, communities, polished_set,
        num_simulations=cfg.eval_sims,
        default_prob=cfg.default_prob,
        seed=cfg.eval_seed,
        device=dev,
    )
    final_F = float(final_result.F_score)

    print(f"\n[Result] Best seed set: {polished_set}")
    if best_sample is not None:
        print(f"  V_phi score : {best_sample.v_phi_score:.4f}")
        print(f"  MC pre-screen F : {best_f_pre:.4f}  (T={mc_prescreen_sims})")
    print(f"  F(S) final  : {final_F:.4f}  (T={cfg.eval_sims})")

    return {
        "dataset":           cfg.dataset,
        "k":                 cfg.k,
        "F_score":           final_F,
        "F_log":             float(final_result.F_log),
        "coverage_pct":      final_result.coverage_pct,
        "sigma_total":       final_result.sigma_total,
        "num_communities":   final_result.num_communities,
        "coverage_per_community": final_result.coverage_per_community,
        "v_phi_score":       best_sample.v_phi_score if best_sample is not None else -1.0,
        "seed_set":          sorted(polished_set.nodes),
        "eval_sims":         cfg.eval_sims,
        "inference_method":     _winner_name,
        "inference_elapsed_s":  _winner_time,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main(cfg: GIMConfig) -> None:
    t_total = time.perf_counter()

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.results_dir, exist_ok=True)

    # ── Set global random seed for reproducibility ────────────────────────────
    import random as _random
    import numpy as _np
    _random.seed(cfg.global_seed)
    _np.random.seed(cfg.global_seed)
    torch.manual_seed(cfg.global_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.global_seed)

    print(f"\n{'='*60}")
    print(f"  G_IM Training — dataset={cfg.dataset}, k={cfg.k}")
    print(f"  device={cfg.get_device()}  global_seed={cfg.global_seed}")
    print(f"{'='*60}")

    # Load data
    graph = load_graph(cfg.dataset, root=cfg.data_root)
    print_graph_stats(graph)
    communities = detect_communities(graph, dataset_name=cfg.dataset, data_root=cfg.data_root)

    # Per-phase timing dict — populated as each phase completes
    _phase_times: dict = {}

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    _p1_ckpt = os.path.join(cfg.checkpoint_dir, f"h_v_{cfg.dataset}.pt")
    _t0_p1 = time.perf_counter()
    if _should_skip(cfg.skip_p1, cfg.resume, _p1_ckpt):
        h_v = torch.load(_p1_ckpt, map_location=cfg.get_device())
        print(f"[Skip P1] Loaded h_v from {_p1_ckpt}  shape={tuple(h_v.shape)}")
    else:
        h_v = phase1(graph, communities, cfg)
    _phase_times["P1 (GNN embed)"] = time.perf_counter() - _t0_p1

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    _t0_p2 = time.perf_counter()
    _p2_loaded = None
    if _should_skip(cfg.skip_p2, cfg.resume,
                    _ckpt(cfg, "h_G"), _ckpt(cfg, "v_phi"),
                    _ckpt_pkl(cfg, "d_traj"), _ckpt_pkl(cfg, "mc_cache")):
        _p2_loaded = _load_phase2(cfg, h_v)

    if _p2_loaded is not None:
        samples, mc_cache, h_G, v_phi = _p2_loaded
        _expert_seeds_cache = {}   # not cached; expert re-injection skipped
    else:
        samples, mc_cache, h_G, v_phi, _expert_seeds_cache = phase2(
            graph, communities, h_v, cfg)
    _phase_times["P2 (D_traj)"] = time.perf_counter() - _t0_p2

    # Log D_traj quality before CVAE training
    _d_traj_best = max(s.score for s in samples)
    _d_traj_mean = sum(s.score for s in samples) / len(samples)
    _mc_samples = [s for s in samples if s.is_mc_verified]
    _d_traj_best_mc = max(s.score for s in _mc_samples) if _mc_samples else float("nan")
    print(f"[D_traj] best_MC={_d_traj_best_mc:.4f}  best_Vphi={_d_traj_best:.4f}  "
          f"mean_F={_d_traj_mean:.4f}  n={len(samples)}  (mc={len(_mc_samples)})")

    # ── Phase 3 ───────────────────────────────────────────────────────────────
    _t0_p3 = time.perf_counter()
    _p3_ckpt = _ckpt(cfg, "cvae")
    if _should_skip(cfg.skip_p3, cfg.resume, _p3_ckpt):
        dev = cfg.get_device()
        try:
            _p3_data = torch.load(_p3_ckpt, map_location=dev, weights_only=False)
            # New format: {"state_dict": ..., "config": {...}}
            if isinstance(_p3_data, dict) and "config" in _p3_data:
                _p3_cfg = _p3_data["config"]
                cvae = CVAE(embed_dim=_p3_cfg["embed_dim"],
                            latent_dim=_p3_cfg["latent_dim"],
                            hidden_dim=_p3_cfg["hidden_dim"]).to(dev)
                cvae.load_state_dict(_p3_data["state_dict"])
                print(f"[Skip P3] Loaded CVAE from {_p3_ckpt}  "
                      f"(embed={_p3_cfg['embed_dim']}, latent={_p3_cfg['latent_dim']}, "
                      f"hidden={_p3_cfg['hidden_dim']})")
            else:
                # Old format: raw state_dict — use current cfg dims
                cvae = CVAE(embed_dim=h_v.shape[-1],
                            latent_dim=cfg.p3_latent_dim,
                            hidden_dim=cfg.p3_hidden).to(dev)
                cvae.load_state_dict(_p3_data)
                print(f"[Skip P3] Loaded CVAE (old format) from {_p3_ckpt}")
            cvae.eval()
        except FileNotFoundError:
            if cfg.inf_skip_swap:
                print(f"[Skip P3] No CVAE checkpoint found — skipped (inf_skip_swap=True, CVAE not needed).")
                cvae = None
            else:
                print(f"[Skip P3] No CVAE checkpoint found — training CVAE from scratch ...")
                cvae = phase3(samples, h_v, h_G, v_phi, cfg)
        except RuntimeError as _e:
            print(f"[Skip P3] Checkpoint incompatible (arch changed): {_e}")
            print(f"[Skip P3] Re-training CVAE from scratch ...")
            cvae = phase3(samples, h_v, h_G, v_phi, cfg)
    else:
        cvae = phase3(samples, h_v, h_G, v_phi, cfg)

    _phase_times["P3 (CVAE)"] = time.perf_counter() - _t0_p3

    # ── Phase 3.5 — ScoreNet ──────────────────────────────────────────────────
    _t0_p35 = time.perf_counter()
    _p35_ckpt = _ckpt(cfg, "score_net")
    if _should_skip(cfg.skip_p35, cfg.resume, _p35_ckpt):
        score_net = None
        if cfg.score_enabled and _SCORENET_AVAILABLE:
            from models.score_net import ScoreNet
            dev = cfg.get_device()
            try:
                _p35_data = torch.load(_p35_ckpt, map_location=dev, weights_only=False)
                if isinstance(_p35_data, dict) and "config" in _p35_data:
                    _p35_cfg = _p35_data["config"]
                    score_net = ScoreNet(latent_dim=_p35_cfg["latent_dim"],
                                        hidden_dim=_p35_cfg["hidden_dim"],
                                        n_layers=_p35_cfg["n_layers"]).to(dev)
                    score_net.load_state_dict(_p35_data["state_dict"])
                else:
                    score_net = ScoreNet(latent_dim=cfg.p3_latent_dim,
                                        hidden_dim=256, n_layers=3).to(dev)
                    score_net.load_state_dict(_p35_data)
                score_net.eval()
                print(f"[Skip P35] Loaded ScoreNet from {_p35_ckpt}")
            except FileNotFoundError:
                print(f"[Skip P35] No ScoreNet checkpoint found — skipped (score_net=None).")
                score_net = None
            except RuntimeError as _e:
                print(f"[Skip P35] ScoreNet checkpoint incompatible: {_e}")
                print(f"[Skip P35] Re-training ScoreNet from scratch ...")
                score_net = phase3_5(samples, cvae, h_v, h_G, cfg)
    else:
        score_net = phase3_5(samples, cvae, h_v, h_G, cfg)

    _phase_times["P3.5 (ScoreNet)"] = time.perf_counter() - _t0_p35

    # Gaussian proposal: N(μ,Σ) fitted from top D_traj latents  (Hexaïssa Idea 4)
    # Always built — used to centre CEM on the good D_traj basin even when
    # ScoreNet is available (Langevin provides spread; D_traj provides mean).
    gaussian_proposal = build_gaussian_proposal(
        samples, cvae, h_v, h_G, cfg,
        top_k=cfg.gaussian_proposal_topk,
    )

    # ── Phase 4 skip check ────────────────────────────────────────────────────
    _p4_policy_ckpt = _ckpt(cfg, "rl_policy")
    _p4_cem_ckpt    = _ckpt(cfg, "cem_result")
    _p4_skip = _should_skip(cfg.skip_p4, cfg.resume, _p4_policy_ckpt) or \
               _should_skip(cfg.skip_p4, cfg.resume, _p4_cem_ckpt)
    if _p4_skip:
        dev = cfg.get_device()
        policy = NullPolicy(latent_dim=cfg.p3_latent_dim)
        # Try CEM result first
        _cem_d = _load_phase4_cem(cfg)
        if _cem_d is not None:
            from core.types import SeedSet as _SS
            policy.cem_best_z = _cem_d["cem_best_z"]
            policy.cem_best_S = _SS(nodes=set(_cem_d["cem_best_S"]))
            policy.cem_best_F = _cem_d["cem_best_F"]
            print(f"[Skip P4] CEM result loaded: best_F={_cem_d['cem_best_F']:.4f}")
        elif os.path.exists(_p4_policy_ckpt):
            _pol = RLPolicy(latent_dim=cfg.p3_latent_dim).to(dev)
            try:
                _ckpt_d = torch.load(_p4_policy_ckpt, map_location=dev, weights_only=False)
                _state = _ckpt_d["policy_state"] if isinstance(_ckpt_d, dict) else _ckpt_d
                _pol.load_state_dict(_state)
                _pol.eval()
                policy = _pol
                print(f"[Skip P4] RL policy loaded from {_p4_policy_ckpt}")
            except Exception as _e:
                print(f"[Skip P4] Could not load RL policy ({_e}) — using NullPolicy")
    else:
        # Phase 4 (initial RL) + Hephaestus iterative refinement loop
        # When RL is disabled the loop serves no purpose (no gold collection).
        # CEM is self-contained: it does not produce an rl_trainer, so Hephaestus
        # gold injection is always skipped — running multiple CEM loops is wasteful.
        pass

    method = (cfg.p4_method or "reinforce").lower()
    _rl_active  = method == "reinforce" and cfg.p4_use_rl
    _cem_active = method == "cem"
    # Both REINFORCE and CEM support iterative refinement loops.
    # CEM loop: best z*/S* from each iteration is injected back into D_traj
    # → CVAE re-trains on augmented D_traj → next CEM starts from better latent space.
    _effective_loops = cfg.n_hephaestus_loops if (_rl_active or _cem_active) else 0
    if not _rl_active and not _cem_active and cfg.n_hephaestus_loops > 0:
        reason = "RL disabled" if method == "none" else f"method='{method}' has no gold collector"
        print(f"[Info] {reason} — skipping refinement loops "
              f"(n_hephaestus_loops={cfg.n_hephaestus_loops} ignored)")

    if _p4_skip:
        _effective_loops = -1  # range(-1+1)=range(0)=[] → loop body never runs
        print(f"[Skip P4] Phase 4 checkpoint found — skipping training, going straight to inference.")

    _t0_p4 = time.perf_counter()
    policy = policy if _p4_skip else None
    # Track global best across all loops — each loop may find worse solution
    # than a previous one (ScoreNet overfit, different Langevin region, etc.)
    _global_best_F: float = -1.0
    _global_best_policy = None
    for loop_iter in range(_effective_loops + 1):
        is_final = (loop_iter == _effective_loops)

        policy, rl_trainer = phase4(
            cvae, v_phi, h_v, h_G, cfg,
            graph=graph, communities=communities,
            warm_policy=policy,
            loop_iter=loop_iter,
            score_net=score_net,
            gaussian_proposal=gaussian_proposal,
        )

        # ── Update global best across loops ──────────────────────────────
        _loop_F = getattr(policy, "cem_best_F", -1.0)
        if _loop_F > _global_best_F:
            _global_best_F = _loop_F
            _global_best_policy = policy
            if loop_iter > 0:
                print(f"  [GlobalBest] Loop {loop_iter} improved: "
                      f"F={_loop_F:.4f} (new global best)")
        else:
            if loop_iter > 0:
                print(f"  [GlobalBest] Loop {loop_iter} did NOT improve: "
                      f"F={_loop_F:.4f} < global best {_global_best_F:.4f} "
                      f"— keeping previous best")

        # ── Quick inference snapshot after each RL phase ─────────────────
        _snap_dev = cfg.get_device()
        from inference import run_inference, greedy_swap_polish
        _snap_samples = run_inference(
            cvae=cvae, policy=policy, v_phi=v_phi,
            h_v=h_v.to(_snap_dev), h_G=h_G.to(_snap_dev), k=cfg.k,
            n_samples=50, temperature=cfg.inference_temperature,
        )
        _snap_best = _snap_samples[0].seed_set
        _snap_f = float(full_evaluate(
            graph, communities, _snap_best,
            num_simulations=500, default_prob=cfg.default_prob,
            seed=cfg.eval_seed, device=_snap_dev,
        ).F_score)
        print(f"\n  [Snapshot loop={loop_iter}] Quick F(S)={_snap_f:.4f}  "
              f"(T=500, n=50)  D_traj_best={max(s.score for s in samples):.4f}")

        if not is_final:
            _loop_label = "CEM-REFINE" if _cem_active else "HEPHAESTUS"
            print(f"\n{'='*60}")
            print(f"  {_loop_label} LOOP {loop_iter+1}/{cfg.n_hephaestus_loops} — Gold Injection + CVAE Fine-tune")
            print(f"{'='*60}")

            # ── Gold injection: CEM best OR RL discoveries ────────────────
            import numpy as _np
            # Threshold must be computed from MC-verified scores only —
            # V_phi proxy scores are on a different scale and must not inflate threshold.
            _mc_scores = [s.score for s in samples if s.is_mc_verified]
            _all_scores = [s.score for s in samples]
            if _mc_scores:
                d_traj_best_F = max(_mc_scores)
                _p90 = float(_np.percentile(_mc_scores, 90))
            else:
                d_traj_best_F = max(_all_scores)
                _p90 = float(_np.percentile(_all_scores, 90))
            gold_threshold = max(_p90, d_traj_best_F - cfg.gold_threshold_gap)

            if _cem_active and hasattr(policy, "cem_best_S") and policy.cem_best_S is not None:
                # CEM Hephaestus: inject GLOBAL best CEM seed set (not just current loop)
                # so a worse loop does not drop a previously good solution.
                _inject_policy = _global_best_policy if (
                    _global_best_policy is not None
                    and _global_best_F > getattr(policy, "cem_best_F", -1.0)
                ) else policy
                _cem_S = _inject_policy.cem_best_S
                _cem_F_approx = getattr(_inject_policy, "cem_best_F", 0.0)
                print(f"  [CEM-Gold] CEM best F≈{_cem_F_approx:.4f}  "
                      f"threshold={gold_threshold:.4f}")
                if _cem_F_approx >= gold_threshold:
                    _dev_g = cfg.get_device()
                    _cem_F_verified = float(full_evaluate(
                        graph, communities, _cem_S,
                        num_simulations=cfg.p2_mc_stage_a,
                        default_prob=cfg.default_prob,
                        seed=cfg.eval_seed,
                        device=_dev_g,
                    ).F_score)
                    print(f"  [CEM-Gold] Verified F={_cem_F_verified:.4f} "
                          f"(T={cfg.p2_mc_stage_a})")
                    if _cem_F_verified >= gold_threshold:
                        n_before = len(samples)
                        samples = inject_gold_trajectories(
                            samples, [(_cem_S, _cem_F_verified)],
                            gold_weight=cfg.gold_weight,
                            loop_iter=loop_iter + 1,
                        )
                        print(f"  [CEM-Gold] Injected CEM best: "
                              f"{n_before} → {len(samples)} samples "
                              f"(weight={cfg.gold_weight}x)")
                    else:
                        print(f"  [CEM-Gold] Verified F below threshold — skipping")
                else:
                    print(f"  [CEM-Gold] CEM F below threshold — skipping injection")

            elif rl_trainer is not None:
                # REINFORCE Hephaestus: collect gold from RL replay buffer.
                gold = collect_gold_seeds(rl_trainer, graph, communities, cfg)
                gold_best_F = gold[0][1] if gold else 0.0
                print(f"  [Gold] D_traj best F={d_traj_best_F:.4f}  "
                      f"threshold={gold_threshold:.4f}  gold best F={gold_best_F:.4f}")

                if gold_best_F < gold_threshold:
                    print(f"  [Gold] Skipping injection — gold quality below threshold "
                          f"({gold_best_F:.4f} < {gold_threshold:.4f})")
                else:
                    gold_qualified = [(S, f) for S, f in gold if f >= gold_threshold]
                    n_before = len(samples)
                    samples = inject_gold_trajectories(
                        samples, gold_qualified,
                        gold_weight=cfg.gold_weight,
                        loop_iter=loop_iter + 1,
                    )
                    print(f"  D_traj: {n_before} → {len(samples)} samples "
                          f"(+{len(gold_qualified)} gold ≥ {gold_threshold:.4f}, "
                          f"weight={cfg.gold_weight}x)")
            else:
                print("  [Hephaestus] No gold collector available — skipping gold injection")

            # Expert Iteration: re-inject KS/HBC/UBG as permanent anchors each loop.
            # Prevents CVAE from drifting away from the best known solutions.
            if _expert_seeds_cache:
                _exit_dev = cfg.get_device()
                _expert_pairs: list = []
                for _key, _nodes in _expert_seeds_cache.items():
                    _ss = SeedSet(nodes=set(_nodes))
                    _f = float(full_evaluate(
                        graph, communities, _ss,
                        num_simulations=cfg.p2_mc_stage_a,
                        default_prob=cfg.default_prob,
                        seed=cfg.eval_seed,
                        device=_exit_dev,
                    ).F_score)
                    _expert_pairs.append((_ss, _f))
                n_before = len(samples)
                samples = inject_gold_trajectories(
                    samples, _expert_pairs,
                    gold_weight=cfg.gold_weight,
                    loop_iter=loop_iter + 1,
                )
                print(f"  [ExIt] Re-injected {len(_expert_pairs)} expert seeds "
                      f"({', '.join(_expert_seeds_cache)}): "
                      f"{n_before} → {len(samples)} samples")

            # Fine-tune CVAE on augmented D_traj (warm-start, NOT from scratch)
            print(f"\n  Fine-tuning CVAE on augmented D_traj (warm-start) ...")
            cvae = phase3(samples, h_v, h_G, v_phi, cfg, warm_cvae=cvae)

            # Re-train ScoreNet on augmented D_traj (gold seeds improve score field)
            score_net = phase3_5(samples, cvae, h_v, h_G, cfg)
            gaussian_proposal = build_gaussian_proposal(
                samples, cvae, h_v, h_G, cfg,
                top_k=cfg.gaussian_proposal_topk,
            ) if score_net is None else None

            # Re-save augmented D_traj so --resume loads gold-injected samples
            _save_phase2(samples, mc_cache, h_G, v_phi, cfg)

    # ── Restore global best policy before inference ──────────────────────────
    # If any earlier loop found a better solution than the final loop,
    # use that policy for inference (prevents regression from later loops).
    if _global_best_policy is not None and _global_best_policy is not policy:
        print(f"  [GlobalBest] Restoring best policy from earlier loop "
              f"(F={_global_best_F:.4f} > last loop F={getattr(policy, 'cem_best_F', -1.0):.4f})")
        policy = _global_best_policy

    # ── [1/2] Pre-inference result: best from training phases ────────────────
    _n_comm = len(communities.communities)
    _d_traj_best_now = max(s.score for s in samples)
    _d_traj_best_ss  = max(samples, key=lambda s: s.score).seed_set
    _cem_avail = hasattr(policy, "cem_best_S") and getattr(policy, "cem_best_S", None) is not None
    _pre_F  = getattr(policy, "cem_best_F", 0.0) if _cem_avail else _d_traj_best_now
    _pre_ss = sorted(policy.cem_best_S.nodes) if _cem_avail else sorted(_d_traj_best_ss.nodes)
    _pre_src = "CEM" if _cem_avail else "D_traj"
    print(f"\n{'═'*60}")
    print(f"  [BEFORE INFERENCE]  dataset={cfg.dataset}  k={cfg.k}")
    print(f"{'─'*60}")
    print(f"  Source     : {_pre_src} best (before polish/inference)")
    print(f"  F(S)       = {_pre_F:.4f}  ({_pre_F:.2f}/{_n_comm} communities)")
    print(f"  Seeds      = {_pre_ss}")
    print(f"{'═'*60}\n")

    # Final evaluation — surface CEM best if available
    cem_best = None
    if hasattr(policy, "cem_best_S"):
        cem_best = {
            "S": getattr(policy, "cem_best_S", None),
            "z": getattr(policy, "cem_best_z", None),
            "F": getattr(policy, "cem_best_F", 0.0),
        }

    # ── Multi-start: D_traj top-K seeds as additional swap starting points ─
    _extra_starts: Optional[List[SeedSet]] = None
    if cfg.inf_extra_starts > 0:
        # Rank by MC-verified F(S) only — proxy scores (V_phi) are on a different
        # scale and must not crowd out genuinely good MC-verified seed sets.
        _mc_ver = [s for s in samples if s.is_mc_verified]
        _rank_pool = _mc_ver if _mc_ver else samples
        _dtraj_top = sorted(_rank_pool, key=lambda s: s.score, reverse=True)
        _dtraj_top = _dtraj_top[:cfg.inf_extra_starts]
        _extra_starts = [s.seed_set for s in _dtraj_top]
        _dtraj_top_f = [s.score for s in _dtraj_top]
        print(f"[MultiStart] D_traj top-{len(_extra_starts)} seeds "
              f"(MC-verified F scores: {[f'{f:.4f}' for f in _dtraj_top_f]})")

    _phase_times["P4 (CEM+loops)"] = time.perf_counter() - _t0_p4

    _t_inf_start = time.perf_counter()
    metrics = run_inference_and_evaluate(
        cvae, policy, v_phi, graph, communities, h_v, h_G, cfg,
        n_candidates=cfg.inf_n_samples,
        cem_best=cem_best,
        extra_starts=_extra_starts,
    )
    _t_inf = time.perf_counter() - _t_inf_start

    elapsed = time.perf_counter() - t_total

    # ── [2/2] Post-inference result table ────────────────────────────────────
    _nc   = metrics.get("num_communities", _n_comm)
    _cov  = metrics.get("coverage_pct",    0.0)
    _sig  = metrics.get("sigma_total",     0.0)
    _ss   = metrics.get("seed_set",        [])
    _esim = metrics.get("eval_sims",       cfg.eval_sims)
    _gain = metrics["F_score"] - _pre_F
    print(f"\n{'═'*60}")
    print(f"  [AFTER INFERENCE]  dataset={cfg.dataset}  k={cfg.k}")
    print(f"{'─'*60}")
    print(f"  F(S)  = {metrics['F_score']:.4f}   ({metrics['F_score']:.2f}/{_nc} communities)")
    print(f"  Cov%  = {_cov:.1f}%   (% communities reached ≥1 node)")
    print(f"  σ     = {_sig:.2f}   (mean activated nodes, T={_esim})")
    print(f"  Seeds = {_ss}")
    print(f"{'─'*60}")
    print(f"  Gain  = {_gain:+.4f}   (vs {_pre_src} best {_pre_F:.4f})")
    _t_winner = metrics.get("inference_elapsed_s", _t_inf)
    _m_winner = metrics.get("inference_method", "unknown")
    print(f"  Method= {_m_winner}  ({_t_winner:.1f}s)")
    print(f"  Time  = {_t_inf:.1f}s  (total inference)   /   {elapsed:.1f}s  (total)")
    print(f"{'═'*60}\n")

    _phase_times["Inference"] = _t_inf
    print(f"\n[Done] Total time: {elapsed:.1f}s")
    print(f"[Result] F(S) = {metrics['F_score']:.4f}  via {_m_winner}")

    # ── Per-phase timing summary (printed before merge, using raw current times) ─
    # Build merged view early so print shows historical times for cached phases
    _result_path_peek = os.path.join(cfg.results_dir, f"gim_{cfg.dataset}_k{cfg.k}.json")
    _existing_phase_times_peek: dict = {}
    if os.path.exists(_result_path_peek):
        try:
            with open(_result_path_peek) as _rf2:
                _existing2 = json.load(_rf2)
            _existing_phase_times_peek = _existing2.get("phase_times_s", {})
        except Exception:
            pass
    _CACHE_THRESH_PRINT = 2.0
    _print_phase_times = {}
    for _pn, _pt in _phase_times.items():
        if _pt < _CACHE_THRESH_PRINT and _pn in _existing_phase_times_peek:
            _print_phase_times[_pn] = (_existing_phase_times_peek[_pn], True)   # (t, from_history)
        else:
            _print_phase_times[_pn] = (_pt, False)
    _t_training_sum = sum(t for t, _ in _print_phase_times.values())
    print(f"\n{'─'*50}")
    print(f"  Phase timing breakdown:")
    for _pname, (_pt, _from_hist) in _print_phase_times.items():
        _pct = _pt / max(_t_training_sum, 1e-6) * 100
        _tag = " (historical)" if _from_hist else (" (cached)" if _phase_times[_pname] < _CACHE_THRESH_PRINT else "")
        print(f"    {_pname:<20s} {_pt:>8.1f}s  ({_pct:4.1f}%){_tag}")
    print(f"    {'Total (training)':<20s} {_t_training_sum:>8.1f}s  (100.0%)")
    print(f"{'─'*50}")

    # Save results — elapsed_s = winning inference path time only
    import json
    metrics["elapsed_s"]       = _t_winner    # winning inference method time only
    metrics["elapsed_total_s"] = elapsed      # total time (training + inference)

    # ── Merge phase_times: keep historical training times when phase is cached ──
    # Cached phases show ~0s in the current run; preserve the original training
    # times from previous runs so the JSON always reflects real compute costs.
    result_path = os.path.join(cfg.results_dir, f"gim_{cfg.dataset}_k{cfg.k}.json")
    _existing_phase_times: dict = {}
    if os.path.exists(result_path):
        try:
            with open(result_path) as _rf:
                _existing = json.load(_rf)
            _existing_phase_times = _existing.get("phase_times_s", {})
        except Exception:
            pass
    _CACHE_THRESHOLD = 2.0   # seconds — below this = cached run
    _merged_phase_times = {}
    for _pn, _pt in _phase_times.items():
        if _pt < _CACHE_THRESHOLD and _pn in _existing_phase_times:
            _merged_phase_times[_pn] = _existing_phase_times[_pn]  # keep historical
        else:
            _merged_phase_times[_pn] = _pt                          # use current
    metrics["phase_times_s"] = _merged_phase_times

    with open(result_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Saved] {result_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> GIMConfig:
    p = argparse.ArgumentParser(description="Train G_IM end-to-end")
    p.add_argument("--dataset", default="cora",
                   choices=["cora", "citeseer", "facebook", "wiki-vote", "epinions",
                            "email-eu-core", "nethept", "netphy",
                            "lastfm", "dblp",
                            "ca-grqc", "ca-hepth",
                            "pokec"])
    p.add_argument("--k", type=int, default=10, help="Seed budget")
    p.add_argument("--device", default="auto", help="cpu / cuda / auto")
    p.add_argument("--data_root", default="data/")
    p.add_argument("--checkpoint_dir", default="experiments/checkpoints")
    p.add_argument("--results_dir", default="experiments/results")
    p.add_argument("--p1_epochs", type=int, default=1000)
    p.add_argument("--p3_iters", type=int, default=3000)
    p.add_argument("--p4_episodes", type=int, default=20000)
    p.add_argument("--degree_proxy", action="store_true",
                   help="Use degree as Phase 1 label proxy (faster)")
    p.add_argument("--eval_sims", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42,
                   help="Master RNG seed for torch/random/numpy (default: 42). "
                        "Use different values for 5-run std study.")
    p.add_argument("--p2_mc_stage_a", type=int, default=500,
                   help="MC simulations for Phase 2 Stage A seed set evaluation (default 500; use 2000-10000 for accuracy)")
    p.add_argument("--p2_mc_stage_c", type=int, default=200,
                   help="MC simulations for Phase 2 Stage C endpoint verification (default 200)")
    p.add_argument("--p2_quality_floor", type=float, default=1.0,
                   help="Adaptive quality filter floor: threshold >= this value (default 1.0)")
    p.add_argument("--p2_quality_ratio", type=float, default=0.50,
                   help="Adaptive quality filter ratio: threshold = ratio × best_random_F (default 0.50)")
    p.add_argument("--p2_min_random_keep", type=int, default=10,
                   help="Always keep at least this many random seeds regardless of threshold (default 10)")
    p.add_argument("--top_traj", type=int, default=50,
                   help="Keep top-N seed sets by F(S) after Stage A (0=no filter)")
    # Hephaestus loop args
    p.add_argument("--n_loops", type=int, default=2,
                   help="Hephaestus loop iterations (0 = disabled)")
    p.add_argument("--gold_top_k", type=int, default=50,
                   help="Top-k RL seed sets to MC-verify per loop")
    p.add_argument("--gold_mc_runs", type=int, default=500,
                   help="MC simulations to verify each gold seed set")
    p.add_argument("--gold_weight", type=float, default=3.0,
                   help="Sample weight multiplier for gold trajectories")
    p.add_argument("--gold_threshold_gap", type=float, default=4.0,
                   help="Hephaestus threshold = max(p90, best_F - gap). Larger = easier to inject.")
    p.add_argument("--elite_exp_weights", action="store_true",
                   help="Use legacy exp((F-mean)/temp) elite weights instead of rank-based decay")
    p.add_argument("--p2_extra_init", nargs="*", default=[],
                   metavar="BASELINE",
                   help="Extra init strategies for Phase 2: ks hbc (space-separated)")
    # Stage B+: endpoint perturbation (Rec 1+3)
    p.add_argument("--p2_perturb_sampling", action="store_true",
                   help="Stage B+: generate r-swap variants around top MC-verified endpoints")
    p.add_argument("--p2_perturb_top_k", type=int, default=5,
                   help="Perturb top-K endpoints by F score (default 5)")
    p.add_argument("--p2_perturb_r1_n", type=int, default=10,
                   help="Variants at r=1 for rank-1 endpoint (default 10)")
    p.add_argument("--p2_perturb_r2_n", type=int, default=5,
                   help="Variants at r=2 for rank-1 endpoint (default 5)")
    p.add_argument("--p2_perturb_r3_n", type=int, default=2,
                   help="Variants at r=3 for rank-1 endpoint (default 2)")
    p.add_argument("--p2_perturb_threshold", type=float, default=0.85,
                   help="Keep variant if F >= ratio × F(S_good) (default 0.85)")
    # Stage B+: crossover (Rec 2)
    p.add_argument("--p2_crossover", action="store_true",
                   help="Stage B+: crossover (union-sample) between pairs of top endpoints")
    p.add_argument("--p2_crossover_pairs", type=int, default=3,
                   help="Number of endpoint pairs to cross (default 3)")
    p.add_argument("--p2_crossover_n", type=int, default=3,
                   help="Children per crossover pair (default 3)")
    # Phase 4 on/off and reward mode
    p.add_argument("--no_phase4_rl", action="store_true",
                   help="Option A: disable Phase 4 RL entirely; rely on greedy swap polish")
    p.add_argument("--p4_epsilon", type=float, default=0.3,
                   help="RL trust region radius (default 0.3; 0.1 was too small for d_z=128)")
    p.add_argument("--no_mc_reward", action="store_true",
                   help="Use V_phi proxy reward instead of MC IC reward (not recommended)")
    p.add_argument("--p4_mc_runs", type=int, default=20,
                   help="IC simulations per RL reward call when --no_mc_reward is not set (default 20)")
    # Phase 4 method dispatch (Tier 2)
    p.add_argument("--p4_method", choices=["reinforce", "cem", "none"], default="cem",
                   help="Phase 4 algorithm: REINFORCE / CEM (gradient-free) / none")
    p.add_argument("--p4_cem_pop", type=int, default=60, help="CEM population size")
    p.add_argument("--p4_cem_elite", type=float, default=0.2, help="CEM elite fraction")
    p.add_argument("--p4_cem_iter", type=int, default=25, help="CEM iterations")
    p.add_argument("--p4_cem_mc", type=int, default=500, help="CEM MC runs per candidate")
    p.add_argument("--p4_cem_sigma", type=float, default=1.0, help="CEM initial sigma")
    p.add_argument("--p4_cem_sigma_scale", type=float, default=1.0,
                   help="Multiplicative scale applied to Langevin sigma before CEM init "
                        "(>1 widens exploration, default 1.0)")
    # CVAE capacity (Tier 3)
    p.add_argument("--p3_latent_dim", type=int, default=256,
                   help="CVAE latent dim (default 256)")
    p.add_argument("--p3_hidden", type=int, default=512,
                   help="CVAE hidden width (default 512)")
    # ScoreNet / Hexaïssa guidance
    p.add_argument("--no_score", action="store_true",
                   help="Disable ScoreNet (Phase 3.5) entirely")
    p.add_argument("--score_epochs", type=int, default=300,
                   help="DSM training epochs for ScoreNet (default 300)")
    p.add_argument("--score_langevin_steps", type=int, default=60,
                   help="Langevin steps for CEM warm-start (default 60)")
    p.add_argument("--no_score_guidance", action="store_true",
                   help="Train ScoreNet but do NOT use hybrid reward in REINFORCE")
    p.add_argument("--gaussian_proposal_topk", type=int, default=20,
                   help="Top-K D_traj samples used to build Gaussian proposal "
                        "for CEM init centre (default 20)")
    # Inference upgrades (Tier 1)
    p.add_argument("--inf_n_samples", type=int, default=200,
                   help="Number of inference candidates (default 200; try 500 for Facebook)")
    p.add_argument("--inf_swap_two_hop", action="store_true",
                   help="Extend greedy swap to 2-hop neighbours after 1-hop converges")
    p.add_argument("--inf_multi_polish", action="store_true",
                   help="Apply greedy swap to top-K candidates and pick the best")
    p.add_argument("--inf_multi_topk", type=int, default=5)
    p.add_argument("--inf_multi_rounds", type=int, default=3)
    p.add_argument("--inf_multi_mc", type=int, default=400)
    p.add_argument("--inf_extra_starts", type=int, default=3,
                   help="Use top-N D_traj seeds as additional swap starting points (0=disabled)")
    p.add_argument("--inf_perturb_restarts", type=int, default=3,
                   help="Perturbation restarts to escape local optima (0=disabled)")
    p.add_argument("--inf_perturb_kick", type=int, default=1,
                   help="Number of seeds to randomly replace per perturbation kick")
    p.add_argument("--inf_skip_swap", action="store_true",
                   help="Skip CVAE sampling & all swap steps; use CEM best directly + final eval only")
    p.add_argument("--inf_dtraj_only", action="store_true",
                   help="Ignore CEM checkpoint; evaluate only D_traj top seeds (requires --inf_extra_starts > 0)")
    # Inference-only mode: skip all training phases, load checkpoints
    p.add_argument("--inference_only", action="store_true",
                   help="Skip all training phases; load saved checkpoints and run inference only")
    # Resume / skip individual phases
    p.add_argument("--resume", action="store_true", default=True,
                   help="Auto-skip any phase whose checkpoint already exists (default: True)")
    p.add_argument("--skip_p1", action="store_true", help="Skip Phase 1 (load h_v checkpoint)")
    p.add_argument("--skip_p2", action="store_true", help="Skip Phase 2 (load D_traj checkpoint)")
    p.add_argument("--skip_p3", action="store_true", help="Skip Phase 3 (load CVAE checkpoint)")
    p.add_argument("--skip_p35", action="store_true", help="Skip Phase 3.5 (load ScoreNet checkpoint)")
    p.add_argument("--skip_p4", action="store_true", help="Skip Phase 4 (load policy/CEM checkpoint)")
    args = p.parse_args()

    return GIMConfig(
        dataset=args.dataset,
        data_root=args.data_root,
        k=args.k,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        p1_epochs=args.p1_epochs,
        p3_iters=args.p3_iters,
        p4_episodes=args.p4_episodes,
        p1_degree_proxy=args.degree_proxy,
        eval_sims=args.eval_sims,
        global_seed=args.seed,
        n_hephaestus_loops=args.n_loops,
        gold_top_k=args.gold_top_k,
        gold_mc_runs=args.gold_mc_runs,
        gold_weight=args.gold_weight,
        gold_threshold_gap=args.gold_threshold_gap,
        elite_rank_weights=not args.elite_exp_weights,
        p2_mc_stage_a=args.p2_mc_stage_a,
        p2_mc_stage_c=args.p2_mc_stage_c,
        p2_top_trajectories=args.top_traj,
        p2_quality_floor=args.p2_quality_floor,
        p2_quality_ratio=args.p2_quality_ratio,
        p2_min_random_keep=args.p2_min_random_keep,
        p2_extra_init=args.p2_extra_init or [],
        p2_perturb_sampling=args.p2_perturb_sampling,
        p2_perturb_top_k=args.p2_perturb_top_k,
        p2_perturb_r1_n=args.p2_perturb_r1_n,
        p2_perturb_r2_n=args.p2_perturb_r2_n,
        p2_perturb_r3_n=args.p2_perturb_r3_n,
        p2_perturb_threshold=args.p2_perturb_threshold,
        p2_crossover=args.p2_crossover,
        p2_crossover_pairs=args.p2_crossover_pairs,
        p2_crossover_n=args.p2_crossover_n,
        p4_use_rl=not args.no_phase4_rl,
        p4_epsilon=args.p4_epsilon,
        p4_use_mc_reward=not args.no_mc_reward,
        p4_mc_runs=args.p4_mc_runs,
        p4_method=args.p4_method,
        p4_cem_pop=args.p4_cem_pop,
        p4_cem_elite=args.p4_cem_elite,
        p4_cem_iter=args.p4_cem_iter,
        p4_cem_mc=args.p4_cem_mc,
        p4_cem_sigma=args.p4_cem_sigma,
        p4_cem_sigma_scale=args.p4_cem_sigma_scale,
        p3_latent_dim=args.p3_latent_dim,
        p3_hidden=args.p3_hidden,
        inf_n_samples=args.inf_n_samples,
        inf_swap_two_hop=args.inf_swap_two_hop,
        inf_multi_polish=args.inf_multi_polish,
        inf_multi_topk=args.inf_multi_topk,
        inf_multi_rounds=args.inf_multi_rounds,
        inf_multi_mc=args.inf_multi_mc,
        inf_extra_starts=args.inf_extra_starts,
        inf_perturb_restarts=args.inf_perturb_restarts,
        inf_perturb_kick=args.inf_perturb_kick,
        inf_skip_swap=args.inf_skip_swap,
        inf_dtraj_only=args.inf_dtraj_only,
        # ScoreNet / Hexaïssa
        score_enabled=not args.no_score,
        score_epochs=args.score_epochs,
        score_langevin_steps=args.score_langevin_steps,
        score_use_guidance=not args.no_score_guidance,
        gaussian_proposal_topk=args.gaussian_proposal_topk,
        # Resume / skip flags
        resume=args.resume,
        skip_p1=args.skip_p1,
        skip_p2=args.skip_p2,
        skip_p3=args.skip_p3,
        skip_p35=args.skip_p35,
        skip_p4=args.skip_p4,
    )


def main_inference_only(cfg: GIMConfig) -> None:
    """Load saved checkpoints and run inference only (skip all training phases)."""
    import argparse as _ap
    t0 = time.perf_counter()
    dev = cfg.get_device()

    print(f"\n{'='*60}")
    print(f"  G_IM Inference Only — dataset={cfg.dataset}, k={cfg.k}")
    print(f"  device={dev}")
    print(f"{'='*60}")

    graph = load_graph(cfg.dataset, root=cfg.data_root)
    print_graph_stats(graph)
    communities = detect_communities(graph, dataset_name=cfg.dataset, data_root=cfg.data_root)

    # ── Load h_v ─────────────────────────────────────────────────────────
    h_v_path = os.path.join(cfg.checkpoint_dir, f"h_v_{cfg.dataset}.pt")
    if not os.path.exists(h_v_path):
        raise FileNotFoundError(
            f"[InferenceOnly] h_v checkpoint not found: {h_v_path}\n"
            f"Run full training first."
        )
    h_v = torch.load(h_v_path, map_location=dev)
    print(f"[InferenceOnly] Loaded h_v: {tuple(h_v.shape)}")

    # ── Compute h_G = mean_pool(h_v) ─────────────────────────────────────
    h_G = h_v.mean(dim=0)

    # ── Load V_phi ───────────────────────────────────────────────────────
    from models.value_net import ValueNetwork
    v_phi = ValueNetwork(
        embed_dim=h_v.shape[-1],
    ).to(dev)
    vphi_path = os.path.join(cfg.checkpoint_dir, f"v_phi_{cfg.dataset}.pt")
    if os.path.exists(vphi_path):
        v_phi.load_state_dict(torch.load(vphi_path, map_location=dev))
        v_phi.eval()
        print(f"[InferenceOnly] Loaded V_phi from {vphi_path}")
    else:
        print(f"[InferenceOnly] V_phi checkpoint not found ({vphi_path})")
        print(f"[InferenceOnly] Using random V_phi — MC pre-screen will still rank correctly")
    v_phi.eval()

    # ── Load CVAE ────────────────────────────────────────────────────────
    cvae_path = os.path.join(cfg.checkpoint_dir, f"cvae_{cfg.dataset}.pt")
    if not os.path.exists(cvae_path):
        raise FileNotFoundError(f"[InferenceOnly] CVAE checkpoint not found: {cvae_path}")
    _cvae_data = torch.load(cvae_path, map_location=dev, weights_only=False)
    if isinstance(_cvae_data, dict) and "config" in _cvae_data:
        _cc = _cvae_data["config"]
        cvae = CVAE(embed_dim=_cc["embed_dim"],
                    latent_dim=_cc["latent_dim"],
                    hidden_dim=_cc["hidden_dim"]).to(dev)
        cvae.load_state_dict(_cvae_data["state_dict"])
        print(f"[InferenceOnly] Loaded CVAE from {cvae_path}  "
              f"(embed={_cc['embed_dim']}, latent={_cc['latent_dim']}, hidden={_cc['hidden_dim']})")
    else:
        cvae = CVAE(embed_dim=h_v.shape[-1],
                    latent_dim=cfg.p3_latent_dim,
                    hidden_dim=cfg.p3_hidden).to(dev)
        cvae.load_state_dict(_cvae_data)
        print(f"[InferenceOnly] Loaded CVAE (old format) from {cvae_path}")
    cvae.eval()

    # ── Load RL policy (optional) ─────────────────────────────────────────
    from models.rl_policy import RLPolicy, NullPolicy
    policy_path = os.path.join(cfg.checkpoint_dir, f"rl_policy_{cfg.dataset}.pt")
    policy = NullPolicy(latent_dim=cfg.p3_latent_dim)
    if os.path.exists(policy_path):
        try:
            _ckpt = torch.load(policy_path, map_location=dev, weights_only=False)
            _pol = RLPolicy(latent_dim=cfg.p3_latent_dim).to(dev)
            _state = _ckpt["policy_state"] if isinstance(_ckpt, dict) and "policy_state" in _ckpt else _ckpt
            _pol.load_state_dict(_state)
            _pol.eval()
            policy = _pol
            print(f"[InferenceOnly] Loaded RL policy from {policy_path}")
        except Exception as _e:
            print(f"[InferenceOnly] Could not load RL policy ({_e}) — using NullPolicy")
    else:
        print(f"[InferenceOnly] No RL policy found — using NullPolicy")

    # ── Load ScoreNet (optional) ──────────────────────────────────────────
    score_net = None
    if cfg.score_enabled and _SCORENET_AVAILABLE:
        sn_path = os.path.join(cfg.checkpoint_dir, f"score_net_{cfg.dataset}.pt")
        if os.path.exists(sn_path):
            from models.score_net import ScoreNet
            try:
                _sn_data = torch.load(sn_path, map_location=dev, weights_only=False)
                if isinstance(_sn_data, dict) and "config" in _sn_data:
                    _sc = _sn_data["config"]
                    score_net = ScoreNet(latent_dim=_sc["latent_dim"],
                                        hidden_dim=_sc["hidden_dim"],
                                        n_layers=_sc["n_layers"]).to(dev)
                    score_net.load_state_dict(_sn_data["state_dict"])
                else:
                    score_net = ScoreNet(latent_dim=cfg.p3_latent_dim,
                                        hidden_dim=256, n_layers=3).to(dev)
                    score_net.load_state_dict(_sn_data)
                score_net.eval()
                print(f"[InferenceOnly] Loaded ScoreNet from {sn_path}")
            except RuntimeError as _e:
                print(f"[InferenceOnly] ScoreNet checkpoint incompatible ({_e}) — skipping")

    # ── Load CEM result (optional) ────────────────────────────────────────
    cem_best = None
    _cem_d = _load_phase4_cem(cfg)
    if _cem_d is not None:
        from core.types import SeedSet as _SS
        policy.cem_best_z = _cem_d["cem_best_z"]
        policy.cem_best_S = _SS(nodes=set(_cem_d["cem_best_S"]))
        policy.cem_best_F = _cem_d["cem_best_F"]
        cem_best = {
            "S": policy.cem_best_S,
            "z": policy.cem_best_z,
            "F": policy.cem_best_F,
        }
        print(f"[InferenceOnly] CEM result loaded: best_F={_cem_d['cem_best_F']:.4f}")

    # ── Load D_traj for extra starting points (optional) ─────────────────
    _io_extra_starts: Optional[List[SeedSet]] = None
    if cfg.inf_extra_starts > 0:
        _dtraj_path = _ckpt_pkl(cfg, "d_traj")
        if os.path.exists(_dtraj_path):
            try:
                import pickle as _pkl
                with open(_dtraj_path, "rb") as _f:
                    _io_samples = _pkl.load(_f)
                _io_top = sorted(_io_samples, key=lambda s: s.score, reverse=True)
                _io_top = _io_top[:cfg.inf_extra_starts]
                _io_extra_starts = [s.seed_set for s in _io_top]
                _io_top_f = [s.score for s in _io_top]
                print(f"[MultiStart] D_traj top-{len(_io_extra_starts)} seeds "
                      f"(F scores: {[f'{f:.4f}' for f in _io_top_f]})")
            except Exception as _e:
                print(f"[MultiStart] Could not load D_traj ({_e}) — skipping extra starts")
        else:
            print(f"[MultiStart] D_traj not found at {_dtraj_path} — skipping extra starts")

    # ── Run inference & evaluate ──────────────────────────────────────────
    metrics = run_inference_and_evaluate(
        cvae, policy, v_phi, graph, communities,
        h_v.to(dev), h_G.to(dev), cfg,
        n_candidates=cfg.inf_n_samples,
        cem_best=cem_best,
        extra_starts=_io_extra_starts,
    )

    elapsed = time.perf_counter() - t0
    print(f"\n[Done] Inference time: {elapsed:.1f}s")
    print(f"[Result] F(S) = {metrics['F_score']:.4f}")

    import json
    metrics["elapsed_s"] = elapsed
    result_path = os.path.join(cfg.results_dir, f"gim_{cfg.dataset}_k{cfg.k}_inf.json")
    os.makedirs(cfg.results_dir, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Saved] {result_path}")


if __name__ == "__main__":
    cfg = parse_args()
    # Check if --inference_only was passed (not stored in GIMConfig, read from sys.argv)
    import sys as _sys
    if "--inference_only" in _sys.argv:
        main_inference_only(cfg)
    else:
        main(cfg)
