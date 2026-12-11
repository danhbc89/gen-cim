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

# Run-budget accounting (reviewer M1: "keeping the candidate number, Monte
# Carlo budget, and runtime comparable").  See utils/run_counters.py.
try:
    import utils.run_counters as _ctr
except Exception:                                     # pragma: no cover
    class _ctr:                                       # type: ignore[no-redef]
        """No-op stand-in: the run proceeds, the budget table is just absent."""
        @staticmethod
        def set_phase(name): return ""
        @staticmethod
        def bump(key, n=1): return None
        @staticmethod
        def reset(): return None
        @staticmethod
        def snapshot(): return {}
        @staticmethod
        def format_table(width=50): return ""
        @staticmethod
        def git_commit(repo_dir=None): return {"commit": None, "dirty": None}
        @staticmethod
        def source_fingerprint(repo_dir=None): return {}
        @staticmethod
        def code_version(repo_dir=None):
            return {"commit": None, "dirty": None, "source": {}}


# ---------------------------------------------------------------------------
#  ASCII-only stdout  (Windows / redirected output)
# ---------------------------------------------------------------------------
# Printing box-drawing and maths glyphs killed the run whenever stdout was a
# pipe on Windows: a pipe gets the ANSI code page (cp1252), so a banner built
# from U+2550 raised UnicodeEncodeError and the whole run was lost AFTER the
# expensive phases had already finished.  Forcing UTF-8 (-X utf8) stops the
# crash but not the damage: PowerShell decodes the pipe as cp1252, so an em
# dash arrives as three mojibake characters and the log is unreadable.
#
# Transliterating at the stream level fixes every print in every module at
# once -- including models/ and phases/, which this file does not own -- and
# cannot be defeated by a glyph nobody remembered to replace.  Only the
# BYTES WRITTEN change; no computed value is touched.
_GLYPH_ASCII = {
    # box drawing
    "\u2550": "=", "\u2500": "-", "\u2501": "-", "\u2502": "|",
    "\u2503": "|", "\u251c": "+", "\u2524": "+", "\u252c": "+",
    "\u2534": "+", "\u253c": "+", "\u2554": "+", "\u2557": "+",
    "\u255a": "+", "\u255d": "+", "\u250c": "+", "\u2510": "+",
    "\u2514": "+", "\u2518": "+",
    # punctuation
    "\u2014": "--", "\u2013": "-", "\u2212": "-", "\u2026": "...",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u00b7": ".", "\u2032": "'", "\u00d7": "x", "\u00ef": "i",
    # arrows / relations
    "\u2192": "->", "\u2190": "<-", "\u2194": "<->",
    "\u2265": ">=", "\u2264": "<=", "\u2248": "~", "\u2260": "!=",
    "\u2261": "==", "\u221d": "prop",
    # marks
    "\u2713": "OK", "\u2714": "OK", "\u2717": "X", "\u2718": "X",
    # maths
    "\u2016": "||", "\u221a": "sqrt", "\u2207": "grad", "\u2211": "sum",
    "\u222b": "int", "\u221e": "inf", "\u00b2": "^2", "\u00b3": "^3",
    # greek (spelled out: these appear inside sentences, not as symbols)
    "\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma",
    "\u0394": "delta", "\u03b4": "delta", "\u03b5": "eps",
    "\u03b8": "theta", "\u03bb": "lambda", "\u03bc": "mu",
    "\u03c0": "pi", "\u03c3": "sigma", "\u03c6": "phi", "\u03c8": "psi",
    "\u03a3": "Sum", "\u03a6": "Phi", "\u03a9": "Omega",
}
_GLYPH_TABLE = str.maketrans(_GLYPH_ASCII)


class _AsciiStream:
    """Wrap a text stream, transliterating non-ASCII glyphs on write.

    Everything other than ``write``/``writelines`` is delegated, so anything
    that inspects the stream (``flush``, ``isatty``, ``encoding``, tqdm,
    logging handlers) keeps working.  Unknown non-ASCII characters fall back
    to ``?`` rather than raising, because a lost run costs more than a lost
    character.
    """

    def __init__(self, stream):
        self._stream = stream

    def write(self, text):
        if not isinstance(text, str):
            return self._stream.write(text)
        out = text.translate(_GLYPH_TABLE)
        if not out.isascii():
            out = out.encode("ascii", "replace").decode("ascii")
        return self._stream.write(out)

    def writelines(self, lines):
        for _line in lines:
            self.write(_line)

    def flush(self):
        self._stream.flush()

    def __getattr__(self, name):
        # Guard against recursion if __getattr__ is reached before __init__
        # has run (pickling, copy, early interpreter teardown).
        if name == "_stream":
            raise AttributeError(name)
        return getattr(self.__dict__["_stream"], name)


def _install_ascii_stdout() -> None:
    """Make stdout/stderr ASCII-only.  Idempotent, so calling twice is safe."""
    if not isinstance(sys.stdout, _AsciiStream):
        sys.stdout = _AsciiStream(sys.stdout)
    if not isinstance(sys.stderr, _AsciiStream):
        sys.stderr = _AsciiStream(sys.stderr)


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
    # Community activation threshold: community c counts as influenced iff
    # sigma_c(S)/|c| >= alpha.  0.5 = the paper's F(S); keep the default so
    # every existing command reproduces bit-identically.
    #
    # WARNING -- alpha changes WHAT IS BEING OPTIMISED, so every artifact that
    # stores an F value is alpha-specific: D_traj / mc_cache / v_phi (P2), the
    # CVAE (P3), the ScoreNet (P3.5), cem_result (P4).  _alpha_tag() below
    # therefore puts alpha into those filenames whenever alpha != 0.5, so an
    # alpha=0.75 run can NEVER silently load a model trained at 0.5.
    # P1's h_v is NOT tagged: p1_label="sigma" and sigma does not depend on
    # alpha, so those labels stay valid across alpha.
    alpha: float       = 0.5

    # Phase 1
    p1_hidden: int     = 128
    p1_layers: int     = 2
    p1_heads: int      = 8
    p1_epochs: int     = 1000
    p1_lr: float       = 5e-4
    p1_degree_proxy: bool = False    # use degree proxy for labels (faster)
    p1_label_sims: int = 100
    p1_skip_training: bool = False   # [ABL gatv2_raw] use random-init (untrained) GATv2 encoder
    # Phase-1 label: "sigma" (old) | "f" = scalar F({v}) | "cov" = Y_cov vector [N,r]
    p1_label: str = "sigma"
    p1_feat_community: bool = False  # +6 community features into the input (d_in 3 -> 9)
    p1_feat_hist: bool = False       # + neighbour/community histogram (d_in += r)
    p1_only: bool = False            # stop after Phase 1 (seed sweep / measure h_v)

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
    # Floor on the per-coordinate CEM sigma.  Applied in THREE places that used
    # to hardcode 0.05 independently: build_gaussian_proposal (the D_traj elite
    # covariance), CEMTrainer._init_population (iteration 0) and the CEM update
    # (every iteration).  With d_z=256 a floor of 0.05 pins the reach at
    # R = 0.05*sqrt(256) = 0.80, while the measured D_traj elite cloud on
    # lastfm has radius 0.5231 (per-coordinate std ~0.0327).  The floor
    # therefore INFLATES the search ball past the region the decoder was
    # trained on, and re-applies itself every CEM iteration so no contraction
    # can ever undo it.  Default 0.05 reproduces every result obtained so far.
    p4_cem_sigma_min: float = 0.05
    # Absolute target reach(es) R = ||sigma||_2 for CEM init.  One CEM arm per
    # value; the MC-max (re-verified at eval_sims) wins.  Empty = legacy
    # behaviour, where R is whatever z_warm.std happens to be.
    p4_cem_reach: List[float] = field(default_factory=list)
    # Which norm --p4_cem_reach is expressed in.  "mean" = historical (R was
    # compared against sigma.mean()*sqrt(d_z), not ||sigma||_2 as every log
    # line claimed); "l2" = what the logs say.  The gap is 34% on the lastfm
    # elite cloud and grows with anisotropy, so every hand-tuned R so far is
    # off by an unrecorded factor.  Default "mean" reproduces past numbers.
    p4_cem_reach_norm: str = "mean"          # {mean, l2}
    # Auto reach: measure R from decoded-set overlap instead of declaring it.
    # Supersedes p4_cem_reach and p4_cem_sigma_scale when on.
    p4_cem_reach_auto: bool = False
    p4_cem_reach_auto_target: float = 0.5    # target mean pairwise |Si n Sj|/k
    p4_cem_reach_auto_lo: float = 0.25
    p4_cem_reach_auto_hi: float = 128.0
    p4_cem_reach_auto_steps: int = 7
    p4_cem_reach_auto_pop: int = 32
    # Scale the overlap target is expressed on: raw ovl, or ovl re-baselined
    # on the MEASURED chance floor ovl(hi).  "auto" = excess iff
    # p4_cem_decode == "cover".  See CEMConfig.reach_auto_norm.
    p4_cem_reach_auto_norm: str = "auto"     # {auto, raw, excess}
    p4_cem_reach_auto_min_span: float = 0.05
    # ── CEM elite ranking score (reward shaping) ─────────────────────────
    # "F" = legacy, rank by the true threshold objective (every published
    # number was produced this way).  "F_soft" = rank by the ramp
    # Sum_c E[min(1, sigma_c/(alpha|c|))].  Reported F is the true F either
    # way.  See CEMConfig.elite_score in models/rl_policy.py.
    p4_cem_elite_score: str = "F"
    p4_cem_elite_mix: float = 1.0
    # ── CEM decode ALLOCATION rule ───────────────────────────────────────
    # "topk" = legacy global top-k over p_v (every published number).
    # "cover" = cheapest-first per community, p_v ranking only INSIDE a
    # community.  Measured +1.9920 on lastfm k=50 with p held fixed.
    # See CEMConfig.decode in models/rl_policy.py.
    p4_cem_decode: str = "topk"              # {topk, cover, alloc}
    # Weight on g_c(z) under p4_cem_decode == "alloc"; ignored otherwise.
    # 0.0 keeps the community order pure cheapest-first.  The only value with
    # evidence is 1.0 on email-eu-core k=10 alpha=0.50 (+0.4801 at T=10000,
    # 21x sem_lb, disjoint F ranges).  lfr_base k=50 was NEGATIVE under the
    # same rule, so this is a PER-DATASET switch and stays OFF by default.
    # Full evidence and the list of things it does NOT establish: see
    # CEMConfig.decode / CEMConfig.alloc_lam in models/rl_policy.py.
    p4_cem_alloc_lam: float = 0.0
    # ── CEM measured early stop ──────────────────────────────────────────
    # 0 = OFF = every published number unchanged (the CEM loop never had a
    # break).  > 0 stops when BOTH: best_F gained <= p4_cem_patience_tol for
    # that many consecutive iterations, AND funded == L_k, i.e. the cover
    # certificate is saturated so no reordering of communities can fund one
    # more.  Measured motivation: lastfm k=50 cover read best=2.0260 at it 1
    # and 2.0260 at it 25 -- iterations 2..25 bought exactly +0.0000 for
    # 24*60*500 = 720k MC sims.  Both conditions are required; see
    # CEMConfig.patience in models/rl_policy.py for why either alone is wrong.
    p4_cem_patience: int = 0
    # Gain of at most this counts as no gain.  Set it from the MC noise at the
    # SAME p4_cem_mc, do not guess: at mc_runs=500, F~2 on lastfm, 2*sem was
    # 0.0104 and the within-cover spread 0.0080 (i.e. below the floor).
    # 0.0 = any strictly positive gain resets the counter (conservative).
    p4_cem_patience_tol: float = 0.0
    # Drop the funded == L_k requirement.  Only meaningful with
    # --p4_decode topk, where there is no cover certificate to saturate.  Under
    # cover/alloc this turns a measured stop into a plain plateau stop, so it
    # stays OFF.
    p4_cem_patience_any: bool = False
    # CEM init CENTRE taken from the D_traj elite latents: the mean (historical),
    # the medoid (a real elite latent), or "auto" = medoid iff R_g/||mean|| > 1.
    p4_mu_centre: str = "mean"               # {mean, medoid, auto}

    # Inference upgrades (Tier 1)
    inf_n_samples: int    = 200
    inf_swap_two_hop: bool = False
    inf_multi_polish: bool = False
    inf_no_polish: bool    = False   # [ABL Phase4] True = raw best CVAE sample, ZERO swap-polish (pure Phase 3.5 output)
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

    # Phase 2: ALLOCATION-based initialisation pool (phases/phase2_alloc_init.py)
    #   "off"     -> unchanged legacy behaviour (DEFAULT; reproduces the reported results)
    #   "merge"   -> 42 old + p2_alloc_n new  => Stage A costs (42+n) MC rounds
    #   "replace" -> keep the 6 structured old families + p2_alloc_n new, drop 36 random
    p2_alloc_init: str = "off"
    p2_alloc_n: int = 42
    # Stage B climbs on (delta_cert, V_phi) instead of V_phi alone.
    # MEASURED (probe_dtraj, lfr_comm-r50 k=50): tier A = 0 in every family EXCEPT "nm";
    # turning this on when the pool has no "nm" family changes nothing.
    p2_transfer_neighbors: bool = False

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
    # Langevin warm-start placement (see rl_policy._init_population).  The
    # chain used to start at N(0,I), i.e. ||z||=sqrt(d_z)=16 for d_z=256,
    # while the D_traj elite basin sits at ||mu||=2.2 — far enough off the
    # manifold that an eps-prediction score net is out-of-distribution at
    # every sigma in the anneal.  Measured on lastfm/seed42: 0/64 chains
    # ended inside the elite ball, stalling 11.1x its radius away.
    p4_langevin_from_proposal: bool  = True
    p4_langevin_noise_scale:   float = 1.0
    p4_langevin_seed:          int   = 0   # was unseeded -> irreproducible
    # ── Fixes for the three measured stage failures ──────────────────────────
    # Stage 1 (CVAE decode).  Per-row positive rate is k/N (5.0% on lfr, 1.0%
    # on email-eu-core), so unweighted BCE is minimised by predicting the
    # marginal and ignoring z.  Measured: trained BCE 0.19001 vs the
    # input-ignoring base rate H(0.05)=0.19852 (only 4.3% better); a prior
    # sample decoded to F=3.8856 while the best training elite scored 3.4140;
    # decode(encode(S)) overlapped S on 8.8/50 nodes.  -1.0 = auto (N-k)/k.
    p3_pos_weight: float = 0.0
    # Stage 2 (ScoreNet representation).  sigma was supplied as one raw
    # coordinate among d_z+1 inputs, so the net could not modulate its output
    # by sigma: measured ||eps_pred|| was flat at ~7.3 across the whole sigma
    # range while the target norm is sqrt(d_z)=16.
    p35_sigma_embed: str   = "raw"      # {raw, fourier}
    p35_n_fourier:   int   = 6
    # Output layer init gain.  eps ~ N(0,I) needs ~1.0 per coordinate, but the
    # historical gain 0.01 starts the net 100x below that scale.
    p35_out_gain:    float = 0.01
    # Stage 3 (sampler).  Constant step + linear sigma never contracts; the
    # chain sat 4.0 from the elite centre while at sigma=0.05 the net has only
    # ever seen distance 0.05*sqrt(d_z)=0.8, i.e. 5x outside its support.
    p4_langevin_schedule:  str   = "const"   # {const, ncsn}
    p4_langevin_ncsn_rate: float = 0.2
    # Stage 4 (plumbing).  mu came from gaussian_proposal[0], so z_warm
    # reached CEM only through sigma -- and on email-eu-core that sigma was
    # 256/256 clamped at the floor, i.e. carried zero elite information.
    p4_mu_from: str = "proposal"             # {proposal, langevin_mean}
    # Stage 4b (estimator).  mu/sigma are a mean and a std over pop_size
    # chains, both non-robust.  On lfr with the fixes above, 59/60 chains
    # contracted correctly (median ||z-mu_elite||=4.51, down from 20.74) but
    # one diverged to ||z||=8.2e5, which moved mu to 1.38e4 and sigma to
    # 5.1e3; CEM then saturated the decoder and all 60 candidates decoded
    # identically (mean==elite==best==3.4840 < D_traj elite 3.5900).
    p4_langevin_robust:   bool  = False      # median/MAD + outlier exclusion
    p4_langevin_max_norm: float = 0.0        # per-step guard; 48 = 3*sqrt(256)
    # Stage 4c (where the chain is allowed to go).  The score field is only as
    # useful as the sigma band it was actually fitted on.  Measured on lfr
    # (d_z=256, 78 MC-verified samples, 20000 epochs; 1.000 = predicts zero):
    #   s[0.5,1.0]=0.121  s[0.2,0.5]=0.121  s[0.05,0.2]=0.567  s[0.01,0.05]=0.939
    # The historical end point 0.05 therefore spends the tail of the anneal in
    # a regime the net never learnt, and 20000 epochs did not fix it (the
    # small-sigma bucket wandered 0.893/0.859/0.949/0.978/0.939 across epochs,
    # i.e. noise around "learnt nothing", not slow convergence).  78 points
    # span at most a 77-dim affine subspace of 256, so this is a sample-count
    # limit, not a compute limit.  Defaults reproduce the published runs.
    p4_langevin_sigma_start: float = 1.0
    p4_langevin_sigma_end:   float = 0.05
    # Gaussian proposal (Idea 4): init CEM from N(μ,Σ) fitted on top D_traj
    gaussian_proposal_topk: int = 20     # number of top D_traj latents to fit
    p4_no_gaussian_proposal: bool = False  # [ABL cvae_prior] init CEM from prior, no CVAE-fitted proposal
    # [Tier 1.1] P3a cover-decode: EVAL-ONLY diagnostic, OFF by default.
    # Decodes the SAME z with CVAE.decode_to_seedset_cover (cost-aware
    # cheapest-first) and compares it against decode_to_seedset (global top-k).  It
    # writes no checkpoint, does not touch samples/D_traj, and does not change the
    # RNG (evaluation.py uses a local torch.Generator); it never enters CEM/RL.
    p3a_cover_decode: bool = False
    p3a_cover_decode_n: int = 0   # number of elite latents ADDED to mu_proposal
    # [Gate] Turns the P3a diagnostic block above into a DECISION: after Phase 3.5,
    # picks p4_cem_decode = argmax{topk, cover} from the measured F and then enters
    # Phase 4 IMMEDIATELY in the same run.  Enabling this flag AUTO-enables
    # p3a_cover_decode, because that block is what produces the numbers; without
    # it there is nothing to read and the gate is a silent no-op.
    #
    # Why it is needed: on lastfm k=50 topk measured F=1.0460 while cover gave
    # F~2.0100 (topk takes the k globally largest p_v and funds 1 community,
    # whereas cheapest-first packing funds 2).  On email it is the other way
    # round.  No single rule is right on every graph, so it has to be MEASURED.
    p4_decode_auto: bool = False
    # Below this threshold the two count as statistically EQUAL -> pick 'cover'.
    # 0.02 is taken verbatim from compare_decode_alloc.py:705; cover wins in case
    # of a tie: cover has a DETERMINISTIC lower bound on F, topk has no
    # guarantee at all.  On a tie, take the one with the guarantee.
    p4_decode_auto_margin: float = 0.02
    # A SEPARATE seed for the gate measurement.  0 => global_seed + 7919.
    #
    # eval_seed must NOT be used here.  Reason: eval_seed is pinned to 42 and is
    # used along the whole search path, while the final F(S) uses global_seed so
    # that the reported number does not share one noise realisation with the
    # selection.  If the gate picked the rule at eval_seed=42 and the headline
    # were also measured at global_seed=42 (the defaults COINCIDE), selection and
    # reporting would share one coin flip => winner's curse straight into the
    # reported table.  Offsetting the seed lets the gate choose without that.
    p4_decode_auto_seed: int = 0
    # T for the gate measurement. 0 => eval_sims.  See the comment on the
    # relation between T and the margin: at T=500 the s.e.m. (~0.02-0.05) >= margin (0.02),
    # i.e. the gate would be deciding on noise.
    p4_decode_auto_mc: int = 0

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
import shutil as _shutil

def _alpha_tag(cfg: GIMConfig) -> str:
    """Filename suffix carrying alpha -- EMPTY at the default alpha=0.5.

    Rationale: every F-bearing artifact (D_traj, mc_cache, v_phi, CVAE,
    ScoreNet, cem_result) is trained against F at a specific alpha, but the
    legacy filenames contain no alpha.  Running --alpha 0.75 with an old
    --checkpoint_dir would therefore load a 0.5-trained model and report it as
    a 0.75 result -- the same silent-staleness class of bug as the missing
    default_prob in the P1 label cache key (:634) and the missing alpha in
    IMC.evaluate.

    Returning "" at 0.5 is deliberate, not laziness: it keeps every existing
    checkpoint on disk reachable and makes the default path byte-identical to
    the pre-alpha code, so old runs still resume and still reproduce.
    """
    if abs(float(cfg.alpha) - 0.5) < 1e-12:
        return ""
    return "_alpha" + f"{float(cfg.alpha):g}".replace(".", "p")

def _p1_alpha_tag(cfg: GIMConfig) -> str:
    """Alpha tag for the PHASE 1 artifacts (h_v / phase1), or "".

    Phase 1 is alpha-dependent only on two paths, and only those two:

      * ``--p1_feat_community`` -> ``build_node_features`` builds the column
        ``need = ceil(alpha|c|)`` (and ``1/need``, and the ``need==1``
        indicator), so h_v encodes the price of every community AT THIS ALPHA;
      * ``--p1_label f`` / ``cov`` -> the training target is
        ``Y_cov = Pr(sigma_c >= alpha|c|)``, i.e. F's own summand at this
        alpha.

    On the default path (``--p1_label sigma`` with degree/structural features)
    h_v does NOT depend on alpha: the labels are sigma({v}) and the features
    are pure degree.  Tagging there would fork the cache for no reason and
    force a Phase-1 retrain per alpha, so it returns "".

    Why this matters: ``h_v_<ds>.pt`` carries no alpha in its name, so without
    this an ``--alpha 0.75 --resume`` run would silently load the h_v trained
    at 0.5 and build everything above it -- the same silent-staleness bug the
    other tags exist to prevent.  The tag is also "" at alpha=0.5, so every
    checkpoint already on disk stays reachable.
    """
    if _alpha_tag(cfg) == "":
        return ""
    if cfg.p1_feat_community or str(cfg.p1_label).lower() != "sigma":
        return _alpha_tag(cfg)
    return ""

def _ckpt(cfg: GIMConfig, name: str) -> str:
    """Return full path for a checkpoint file."""
    return os.path.join(cfg.checkpoint_dir,
                        f"{name}_{cfg.dataset}{_alpha_tag(cfg)}.pt")

def _ckpt_pkl(cfg: GIMConfig, name: str) -> str:
    return os.path.join(cfg.checkpoint_dir,
                        f"{name}_{cfg.dataset}{_alpha_tag(cfg)}.pkl")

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

def _save_phase4_cem(cem_best_z, cem_best_S, cem_best_F, cfg: GIMConfig,
                     loop_iter: int = 0) -> None:
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    _payload = {
        "cem_best_z": cem_best_z.cpu() if cem_best_z is not None else None,
        "cem_best_S": sorted(cem_best_S.nodes) if cem_best_S is not None else [],
        "cem_best_F": float(cem_best_F),
    }
    torch.save(_payload, _ckpt(cfg, "cem_result"))
    print(f"[Checkpoint] CEM result saved: best_F={cem_best_F:.4f}")
    # ── Per-loop archival copy (2026-11-09) ──────────────────────────────────
    # This is the CEM branch.  Unlike the REINFORCE branch (which carries a
    # _loop{i} suffix), this branch used to overwrite the same name every loop,
    # so after --n_loops 2 the unsuffixed file held only the LAST loop and the F
    # of loops 0/1 disappeared from disk, surviving only in the log (which
    #
    # We do NOT rename the unsuffixed file: _should_skip, _p4_cem_ckpt and
    # b0.ps1 all refer to it by that name, and renaming would break
    # --resume, -Phase4Only and --inference_only, and would stop older numbers
    # from reproducing.  So this is an ADDITIONAL archive copy; the torch.save
    # above keeps every key as before (the "loop_iter" key is archive-only).
    #
    # With this, the F of each loop can be recovered by torch.load on 3 files and
    # comparing cem_best_F -- machine-readable, not log-scraping.
    #
    # Guard n_hephaestus_loops > 0: every dataset in the b0.ps1 $CFG uses loops=0,
    # so the current runs produce no extra file.  (Note: the argparse default for
    # --n_loops is 2, so calling train_gim.py directly without --n_loops WILL
    # produce them -- correctly, since such a run really does execute 3 loops.)
    if cfg.n_hephaestus_loops > 0:
        _arch = os.path.join(cfg.checkpoint_dir,
            f"cem_result_{cfg.dataset}{_alpha_tag(cfg)}_loop{loop_iter}.pt")
        torch.save({**_payload, "loop_iter": int(loop_iter)}, _arch)
        print(f"[Checkpoint] CEM result archived: {os.path.basename(_arch)}")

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

    # Phase-1 label cache.  Placed under cfg.data_root, NOT under checkpoint_dir:
    # :3995-3997 injects "seed{N}/" into checkpoint_dir, so a cache placed there
    # would give each seed its own copy -- exactly the problem being fixed.  The
    # label does not depend on the seed (phase1_representation.py uses seed=42+v
    # and run_phase1 never overrides it) nor on node features, so it belongs to
    # the DATASET, in the same place as the cached {ds}.pt and {ds}_communities.pt.
    # The key MUST carry T: changing --p1_label_sims while keeping the name would
    # let a stale cache poison results silently.  default_prob is not in the key
    # because nothing in the repo moves it off 0.1 -- add it if p is ever swept.
    _lbl_cache = None
    if cfg.p1_label == "sigma" and not cfg.p1_degree_proxy:
        _lbl_cache = os.path.join(
            cfg.data_root,
            f"{cfg.dataset}_p1labels_sigma_T{cfg.p1_label_sims}.pt")

    h_v = run_phase1(
        graph, communities,
        config=p1_cfg,
        device=dev,
        checkpoint_dir=cfg.checkpoint_dir,
        # dataset_name is used only to build the FILE NAME in
        # phase1_representation.py (:473 phase1_<name>.pt, :475 h_v_<name>.pt),
        # so appending the alpha tag here is how Phase-1 artefacts get named by
        # alpha without changing the signature of run_phase1.  Tag = "" at
        # alpha=0.5 AND in every configuration where h_v does not depend on alpha.
        dataset_name=cfg.dataset + _p1_alpha_tag(cfg),
        use_degree_proxy=cfg.p1_degree_proxy,
        label_num_sim=cfg.p1_label_sims,
        label_cache=_lbl_cache,
        skip_training=cfg.p1_skip_training,
        p1_label=cfg.p1_label,
        feat_community=cfg.p1_feat_community,
        feat_hist=cfg.p1_feat_hist,
        # Pass alpha AS A PARAMETER: Phase 1 uses it in two places that really pay --
        # the feature `need = ceil(alpha|c|)` in build_node_features and the label
        # Y_cov = Pr(sigma_c >= alpha|c|) in compute_node_coverage_labels.
        # If not passed, both would take the alpha of the run via resolve_alpha() and
        # still be correct; passing it explicitly makes it visible on reading that
        # Phase 1 depends on alpha (see the h_v cache warning below).
        alpha=cfg.alpha,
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

    # -- ALLOCATION-based initialisation pool (OFF by default) -------------
    # Why it exists: the old pool had 36/42 entries random OVER NODES, and as
    # measured on lfr_comm-r50 k=50 gives only L_max = 1, mean 0.06 -- i.e.
    # ~86% of the pool sat in the F == 0 region.  The allocation pool gives L = 6..7 (the
    # certificate L_k = 8).
    if cfg.p2_alloc_init != "off":
        from phases.neighbor_transfer import community_costs as _ccost
        from phases.phase2_alloc_init import build_alloc_pool
        _ALPHA_AI = cfg.alpha   # was: utils.evaluation.COMMUNITY_COVERAGE_THRESHOLD
        if cfg.p2_alloc_init == "replace":
            _keep_old = {"degree", "community", "bridge",
                         "community_spread", "community_intra",
                         "greedy_embedding"}
            seed_sets = {n: S for n, S in seed_sets.items() if n in _keep_old}
        # global_seed (NOT eval_seed) -- same convention as the block below:
        # eval_seed is for MC, global_seed is for everything else.
        _alloc_sets, _alloc_meta = build_alloc_pool(
            graph, cfg.k, communities, alpha=_ALPHA_AI,
            n_total=cfg.p2_alloc_n, seed=cfg.global_seed, verbose=True)
        _pm = _alloc_meta.get("__pool__", {})
        _n_nm = 0
        for _n, _S in _alloc_sets.items():
            seed_sets[f"alloc_{_n}"] = _S
            _fam = str(_alloc_meta[_n].get("family"))
            if _fam == "nm":
                _n_nm += 1
            # ress (spread the remainder), nctrl (pure random) and nm (one community
            # left exactly at cost-1) is a deliberate CONTROL / structure.  If the
            # quality filter below removed them, the resc-vs-ress comparison would lose
            # them, and the nm family -- the ONLY one with tier-A neighbours -- would be
            # dropped because its L is exactly one level below resc.
            if _fam in ("ress", "nctrl", "nm"):
                _extra_always_keep.add(f"alloc_{_n}")
        _gall = _pm.get("greedy_alloc", {}) or {}
        _gcost = _ccost(communities, _ALPHA_AI)
        _Lk = sum(1 for _ci, _a in _gall.items()
                  if int(_a) >= int(_gcost[int(_ci)]))
        print(f"[Phase2] alloc pool: +{len(_alloc_sets)} seed sets "
              f"(mode={cfg.p2_alloc_init}, ho nm={_n_nm}, drop greedy="
              f"{_pm.get('n_dropped_greedy')}, drop dup="
              f"{_pm.get('n_dropped_dup')}); |pool| = {len(seed_sets)}")
        print(f"  [Phase2] cheapest-first packing count L_k = {_Lk}.  The pool "
              f"excludes the cheapest-first plan itself (forbid_greedy=True), "
              f"but it does contain plans reaching L = L_k - 1, so F >= L_k is "
              f"not treated as evidence anywhere; L_k is used only as the "
              f"structural-saturation test for CEM early stopping.")
        if _n_nm == 0:
            print(f"  [Phase2] CANH BAO: ho nm rong => KHONG co lang gieng "
                  f"bac A nao trong pool, nen --p2_transfer_neighbors (neu "
                  f"bat) se khong doi gi so voi nhanh cu.")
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
        # run_baselines.py may write files under several naming conventions:
        #   - baselines_{dataset}_k{k}_{alpha_tag}_seed{seed}.json  (current)
        #   - baselines_{dataset}_k{k}_seed{seed}.json              (no alpha_tag)
        #   - baselines_{dataset}_k{k}.json                         (legacy)
        # Search all three, prefer the newest match, and pick by dataset/k/eval_seed.
        import glob as _glob
        # Baselines JSON lives in cfg.results_dir (not derived from checkpoint_dir),
        # because checkpoint_dir may be seed-namespaced (e.g. experiments/checkpoints/seed42).
        _bl_results_dir = cfg.results_dir
        _bl_patterns = [
            f"baselines_{cfg.dataset}_k{cfg.k}_*_seed{cfg.eval_seed}.json",
            f"baselines_{cfg.dataset}_k{cfg.k}_seed{cfg.eval_seed}.json",
        ]
        _bl_candidates: list = []
        for _pat in _bl_patterns:
            _bl_candidates.extend(_glob.glob(os.path.join(_bl_results_dir, _pat)))
        # Deduplicate while preserving newest-first ordering by mtime.
        _bl_candidates = sorted(
            set(_bl_candidates), key=os.path.getmtime, reverse=True
        )
        _bl_legacy_path = os.path.join(
            _bl_results_dir,
            f"baselines_{cfg.dataset}_k{cfg.k}.json",
        )
        if os.path.exists(_bl_legacy_path) and _bl_legacy_path not in _bl_candidates:
            _bl_candidates.append(_bl_legacy_path)

        # Walk the WHOLE candidate list, newest first, and stop at the first
        # file that actually yields usable seed sets.
        #
        # Previously this was `_bl_candidates[0]` — only the newest file was
        # ever opened. If that one file was malformed (one such file had a
        # missing comma from a hand-pasted block) the code printed a single
        # easily-missed warning and silently fell through to re-computing UBG
        # on the fly at mc_runs=max(100, p2_mc_stage_a//2), *even though a
        # perfectly valid baselines_{ds}_k{k}_seed42.json was sitting right
        # next to it*. That substitutes a different seed set under a different
        # MC budget without anything in the result JSON recording the switch —
        # exactly the class of silent config drift Reviewer M1 is asking us to
        # rule out. Trying the next candidate costs nothing and closes it.
        _bl_results_path = None
        _bl_seeds_from_results: dict = {}  # name_lower → List[int]
        _bl_rejected: list = []
        for _cand in _bl_candidates:
            _found: dict = {}
            try:
                with open(_cand) as _f:
                    _bl_data = _json.load(_f)
                for _bl_name, _bl_res in _bl_data.get("baselines", {}).items():
                    _bl_seeds = _bl_res.get("seeds")
                    if _bl_seeds and len(_bl_seeds) == cfg.k:
                        _found[_bl_name.lower()] = _bl_seeds
            except Exception as _e:
                _bl_rejected.append(f"{os.path.basename(_cand)}: unreadable ({_e})")
                continue
            if not _found:
                _bl_rejected.append(
                    f"{os.path.basename(_cand)}: no baseline entry with len(seeds)=={cfg.k}")
                continue
            _bl_results_path = _cand
            _bl_seeds_from_results = _found
            break

        for _msg in _bl_rejected:
            print(f"[Phase2] Warning: skipped baselines candidate -- {_msg}")
        if _bl_seeds_from_results:
            print(f"[Phase2] Found pre-computed baseline seeds in {_bl_results_path}: "
                  f"{list(_bl_seeds_from_results.keys())}")
        elif _bl_candidates:
            print(f"[Phase2] Warning: none of the {len(_bl_candidates)} baselines "
                  f"candidate file(s) were usable; extra-init will be re-computed.")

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
            alpha=cfg.alpha,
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
    if cfg.p2_transfer_neighbors:
        from phases.neighbor_transfer import (build_transfer_trajectory,
                                              community_costs,
                                              transfer_structures)
        from phases.phase2_trajectory import TrajectoryDataset
        _ALPHA_TN = cfg.alpha   # was: utils.evaluation.COMMUNITY_COVERAGE_THRESHOLD
        _struct = transfer_structures(graph, communities)
        _cost_tn = community_costs(communities, _ALPHA_TN)
        traj_dataset = TrajectoryDataset()
        _n_cert = 0
        for _nm_t, _S0 in seed_sets.items():
            _res = build_transfer_trajectory(
                S_init=_S0,
                h_v=h_v,
                V_phi=v_phi,
                communities=communities,
                graph=graph,
                H=cfg.p2_H,
                k_neighbors=cfg.p2_k_neighbors,
                alpha=_ALPHA_TN,
                h_G=h_G,
                early_stop=True,
                certified_override=True,
                mix_embedding=True,
                struct=_struct,
                cost=_cost_tn,
            )
            traj_dataset.add(_res.trajectory, _nm_t)
            _n_cert += _res.n_certified_steps
        print(f"[Phase2 Stage B] transfer: {_n_cert} buoc duoc CHUNG NHAN "
              f"(delta_cert > 0) / {traj_dataset.total_steps()} buoc.")
        print(f"  _n_cert = 0 nghia la khong co duong nao tang L, va ket qua "
              f"phai GIONG nhanh cu tru nhieu V_phi -- KHONG duoc doc la cai "
              f"tien.  Chi ho 'nm' cua phase2_alloc_init co lang gieng bac A; "
              f"neu --p2_alloc_init off thi 0 la gia tri DU KIEN o day.")
    else:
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
                            alpha=cfg.alpha,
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
                        alpha=cfg.alpha,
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
    loop_iter: int = 0,
) -> CVAE:
    """Phase 3: Train CVAE on D_traj. Returns trained CVAE.

    Parameters
    ----------
    warm_cvae : CVAE or None
        If provided (Hephaestus re-train), load its weights as a warm-start
        and fine-tune with a reduced iteration budget (p3_iters // 3).
        The architecture must match (same latent_dim / hidden_dim).
        If None (initial training), trains from scratch with full budget.
    loop_iter : int
        Nhan cho ban luu tru _loop{i} cua checkpoint (xem cuoi ham).  CHI dung
        de dat ten file archive; khong anh huong gi den training.  Call-site
        TRONG vong Hephaestus truyen loop_iter+1 vi CVAE sinh ra o day la cai
        ma LOOP SAU se chay voi -- trung quy uoc cua 3 call-site anh em
        (:3315/:3341/:3369 gold-injection) da dung loop_iter+1.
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
    # Positive-class upweight for L_recon.  -1.0 means "auto" = (N-k)/k, the
    # value that exactly balances the two classes.  See cvae.bce_weight().
    _pw = float(cfg.p3_pos_weight)
    if _pw < 0.0:
        _N_nodes = int(h_v.shape[0])
        _pw = float(_N_nodes - cfg.k) / max(cfg.k, 1)
        print(f"  [Phase3] pos_weight AUTO = (N-k)/k = "
              f"({_N_nodes}-{cfg.k})/{cfg.k} = {_pw:.2f}")
    elif _pw > 0.0:
        print(f"  [Phase3] pos_weight = {_pw:.2f} "
              f"(balancing value would be {(int(h_v.shape[0]) - cfg.k) / max(cfg.k, 1):.2f})")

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
            pos_weight=_pw,
        )
    else:
        cvae_cfg = CVAETrainConfig(
            lr=cfg.p3_lr,
            max_iterations=cfg.p3_iters,
            warmup_steps=max(1, cfg.p3_iters // 5),
            beta_max=cfg.p3_beta_max,
            lambda_vp=cfg.p3_lambda_vp,
            gamma=cfg.p3_gamma,
            pos_weight=_pw,
        )

    trainer = CVAETrainer(model=cvae, config=cvae_cfg, v_phi=v_phi, device=dev)
    trainer.fit(h_S_all.to(dev), h_G, h_v, target_v.to(dev),
                sample_weights=weights_all.to(dev))

    # Save checkpoint with architecture config (for safe resume across hyperparams)
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    # NOTE: must stay byte-identical to _ckpt(cfg, "cvae") at the load site
    # (:2561) -- this save path bypasses the helper.
    ckpt = _ckpt(cfg, "cvae")
    torch.save({
        "state_dict": cvae.state_dict(),
        "config": {
            "embed_dim":  h_v.shape[-1],
            "latent_dim": cfg.p3_latent_dim,
            "hidden_dim": cfg.p3_hidden,
        },
    }, ckpt)
    print(f"[Phase3] CVAE checkpoint saved: {ckpt}")

    # Per-loop archive copy.  Every refinement pass in the Hephaestus loop called
    # phase3() and overwrote the same `ckpt` path above, so "which loop's decoder"
    # could not be recovered.  Write an extra suffixed copy; the unsuffixed path
    # keeps its name because :2775 reads that name under --resume/--skip_p3.
    if cfg.n_hephaestus_loops > 0:
        _arch = os.path.join(cfg.checkpoint_dir,
            f"cvae_{cfg.dataset}{_alpha_tag(cfg)}_loop{loop_iter}.pt")
        _shutil.copy2(ckpt, _arch)
        print(f"[Phase3] CVAE archived: {os.path.basename(_arch)}")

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
    loop_iter: int = 0,
) -> Optional["ScoreNet"]:
    """Phase 3.5: Train ScoreNet s_θ(z,σ) ≈ ∇_z log p_good(z) on D_traj.

    Encodes every D_traj seed set through the CVAE posterior to obtain
    latent vectors z, then trains ScoreNet using Importance-Weighted
    Denoising Score Matching (IW-DSM).

    loop_iter : int
        Nhan cho ban luu tru _loop{i}; chi dat ten file, khong doi training.
        Xem docstring phase3() de biet vi sao call-site trong vong truyen
        loop_iter+1.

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
    # NOTE: only MC-verified samples carry F on the true objective scale.
    # Proxy-scored samples live on a disjoint scale (observed gap ~31 on
    # email-eu-core), so mixing them inflates std(F) and silently collapses
    # the effective importance-weight temperature β (3.0 → ~0.27), i.e. it
    # turns off the only mechanism by which F enters ScoreNet training.
    from models.value_net import compute_seed_embedding
    _score_samples = [s for s in samples if getattr(s, "is_mc_verified", False)]
    if len(_score_samples) < 3:
        print(f"  [Phase3.5] Only {len(_score_samples)} MC-verified samples — "
              f"falling back to all {len(samples)} (F scale may be mixed)")
        _score_samples = list(samples)
    else:
        print(f"  [Phase3.5] Using {len(_score_samples)}/{len(samples)} "
              f"MC-verified samples for the score field")

    d_traj_encoded: List[dict] = []
    with torch.no_grad():
        for sample in _score_samples:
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
    print(f"  [Phase3.5] sigma_embed={cfg.p35_sigma_embed}"
          f"{f' (n_fourier={cfg.p35_n_fourier})' if cfg.p35_sigma_embed == 'fourier' else ''}"
          f"  out_gain={cfg.p35_out_gain:g}"
          f"   (eps target norm = sqrt(d_z) = "
          f"{cfg.p3_latent_dim ** 0.5:.1f})")
    score_net = ScoreNet(
        latent_dim=cfg.p3_latent_dim,
        hidden_dim=256,
        n_layers=3,
        sigma_embed=cfg.p35_sigma_embed,
        n_fourier=cfg.p35_n_fourier,
        out_gain=cfg.p35_out_gain,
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
    # NOTE: must stay byte-identical to _ckpt(cfg, "score_net") at the load
    # site (:2603) -- this save path bypasses the helper.
    ckpt = _ckpt(cfg, "score_net")
    torch.save({
        "state_dict": score_net.state_dict(),
        "config": {
            "latent_dim": cfg.p3_latent_dim,
            "hidden_dim": 256,
            "n_layers":   3,
            # Architecture-affecting: sigma_embed changes the input width, so a
            # checkpoint written with "fourier" CANNOT be loaded as "raw".
            # Persisted here so the loaders below rebuild the right shape
            # instead of failing on a size mismatch (or, worse, silently
            # loading a stale net).
            "sigma_embed": cfg.p35_sigma_embed,
            "n_fourier":   cfg.p35_n_fourier,
            "out_gain":    cfg.p35_out_gain,
        },
    }, ckpt)
    print(f"[Phase3.5] ScoreNet checkpoint saved: {ckpt}")

    # Per-loop archive copy -- same reason as the CVAE in phase3().  The
    # unsuffixed path keeps its name because :2817 reads it under --resume/--skip_p35.
    if cfg.n_hephaestus_loops > 0:
        _arch = os.path.join(cfg.checkpoint_dir,
            f"score_net_{cfg.dataset}{_alpha_tag(cfg)}_loop{loop_iter}.pt")
        _shutil.copy2(ckpt, _arch)
        print(f"[Phase3.5] ScoreNet archived: {os.path.basename(_arch)}")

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

    # Sort by F, take top_k.
    # Only MC-verified samples may be ranked against each other: a sample
    # with is_mc_verified=False carries the V_phi proxy in .score, not an IC
    # Monte-Carlo estimate (dataset_builder.py:317-332), and the two live on
    # different scales (~31x apart on email-eu-core).  Mixing them in one
    # sort compares different units, and the result lands directly on the
    # CEM init centre.  phase3_5 already applies this filter (see :1012);
    # this call did not.  Measured on the lastfm/seed42 checkpoint the top-20
    # happened to contain 0 proxy samples, so this is a no-op there — but it
    # is not guaranteed on any other dataset or run.
    _mc = [s for s in samples if getattr(s, "is_mc_verified", False)]
    if len(_mc) >= 2:
        if len(_mc) < len(samples):
            print(f"  [GaussianProposal] MC-verified filter: "
                  f"{len(_mc)}/{len(samples)} samples")
        _pool = _mc
    else:
        print(f"  [GaussianProposal] only {len(_mc)} MC-verified samples "
              f"-> falling back to all {len(samples)} (scores are mixed "
              f"proxy/MC, treat the centre with suspicion)")
        _pool = samples
    sorted_samples = sorted(_pool, key=lambda s: s.score, reverse=True)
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
    # The floor used to be the literal 0.05, which hid its own effect: the
    # printed mean_sigma was the CLAMPED value, so a log line reading
    # "mean_sigma=0.050" was indistinguishable from an elite cloud whose true
    # spread happened to be 0.050.  On lastfm the raw spread is ~0.0327
    # (elite radius 0.5231 / sqrt(256)), i.e. the floor was inflating the
    # proposal by 53% in every coordinate before CEM even started.  Print both
    # so the log says which regime it is in.
    _sig_raw = Z.std(dim=0, unbiased=False)                     # [d_z]
    _smin    = float(getattr(cfg, "p4_cem_sigma_min", 0.05))
    sigma_g  = _sig_raw.clamp(min=_smin)                        # [d_z]
    _n_clamped = int((_sig_raw < _smin).sum())
    print(f"  [GaussianProposal] top-{len(zs)} latents: "
          f"mu_norm={mu_g.norm():.3f}  mean_sigma={sigma_g.mean():.3f}  "
          f"(raw={_sig_raw.mean():.4f}, floor={_smin:g}, "
          f"clamped={_n_clamped}/{_sig_raw.numel()} dims)")
    print(f"  [GaussianProposal] reach R=||sigma||_2: "
          f"raw={_sig_raw.norm():.4f} -> after floor={sigma_g.norm():.4f}")

    # ── Centre: mean or medoid ───────────────────────────────────────────
    # The mean of K points in d_z=256 dimensions is not itself a data point.
    # If the K elite latents lie on a shell of radius n with roughly
    # independent directions, their mean has norm ~n/sqrt(K) -- a location no
    # elite occupies and the decoder was never trained on.  On lastfm/seed42
    # ||mean||=3.161 and sqrt(20)*3.161=14.1, which is the prior shell
    # sqrt(d_z)=16.0, so the individual elites plausibly sit at norm ~14 and
    # their centroid at 3.2 is a hole.  That also reinterprets the Langevin
    # diagnostic: the chain moving 3.161 -> 8.396 is then travelling TOWARD
    # the data shell and stopping short, not escaping the manifold.
    #
    # The discriminator between the two regimes is R_g/||mu||, i.e. whether
    # the spread exceeds the centre's own norm -- which can only happen for a
    # diffuse cloud whose centroid is unoccupied:
    #     lastfm         4.2976/3.161 = 1.36  -> diffuse, use the medoid
    #     email-eu-core  ~0.80 /3.557 = 0.22  -> tight cluster, mean is fine
    # (email's raw spread is 0.0053 with 256/256 dims clamped: 20 near
    # duplicate elites, for which the mean IS representative.)
    #
    # The medoid -- smallest total distance to the other elites -- is always a
    # real elite latent, so every sigma drawn around it is in-distribution.
    # Cost: one K x K distance matrix, K=20 by default.
    #
    # NOTE: sigma_g keeps being the spread about the MEAN even when the centre
    # moves to the medoid.  For a Gaussian the spread about a random member is
    # sqrt(2) larger, so sigma_g understates it -- which is harmless here
    # because sigma_g is consumed as a SHAPE and its magnitude is set either
    # by p4_cem_reach or by the reach_auto calibration.  It would matter if
    # both were left off.
    _nrm_i   = Z.norm(dim=1)
    _med_nrm = float(_nrm_i.median())
    _mu_nrm  = float(mu_g.norm())
    _spread  = float(sigma_g.norm()) / max(_mu_nrm, 1e-8)
    print(f"  [GaussianProposal] centre check: ||mean||={_mu_nrm:.3f}  "
          f"median||z_i||={_med_nrm:.3f}  "
          f"||mean||/median||z_i||={_mu_nrm / max(_med_nrm, 1e-8):.3f}  "
          f"R_g/||mean||={_spread:.3f}")
    _centre = str(getattr(cfg, "p4_mu_centre", "mean")).lower()
    if _centre == "auto":
        _centre = "medoid" if _spread > 1.0 else "mean"
        print(f"  [GaussianProposal] centre=auto -> {_centre}  "
              f"(R_g/||mean||={_spread:.3f} vs threshold 1.0)")
    if _centre == "medoid":
        _D    = torch.cdist(Z, Z)                        # [K, K]
        _mi   = int(_D.sum(dim=1).argmin())
        _moved = float((Z[_mi] - mu_g).norm())
        mu_g  = Z[_mi].clone()
        print(f"  [GaussianProposal] centre = medoid elite #{_mi}  "
              f"(norm={mu_g.norm():.3f}, moved {_moved:.3f} from the mean)")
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

        # ── Multi-reach restarts ──────────────────────────────────────────
        # The initial CEM spread (reach R = ||sigma||_2) is decisive and is
        # not comparable across datasets when left to z_warm.std: measured R
        # ranges 5.5 (ca-hepth) to 143 (facebook).  Running one arm per
        # declared R and taking the MC-max is a maximum over a superset, so
        # it cannot be worse than any single arm.  Empty list => legacy
        # single-arm behaviour driven by sigma_scale.
        _reach_list: List[Optional[float]] = (
            [float(r) for r in cfg.p4_cem_reach] if cfg.p4_cem_reach else [None]
        )
        _arms: list = []   # [(z, SeedSet, F_at_mc_runs, R)]
        for _ri, _R in enumerate(_reach_list):
            if len(_reach_list) > 1:
                print(f"\n  [CEM/MultiReach] arm {_ri + 1}/{len(_reach_list)}  "
                      f"R={_R:.1f}")
            cem_cfg = CEMConfig(
                pop_size=cfg.p4_cem_pop,
                elite_frac=cfg.p4_cem_elite,
                n_iter=cfg.p4_cem_iter,
                mc_runs=cfg.p4_cem_mc,
                mc_seed=cfg.eval_seed,
                sigma_init=cfg.p4_cem_sigma,
                sigma_scale=cfg.p4_cem_sigma_scale,
                sigma_min=cfg.p4_cem_sigma_min,
                reach_init=(-1.0 if _R is None else _R),
                reach_norm=cfg.p4_cem_reach_norm,
                reach_auto=cfg.p4_cem_reach_auto,
                reach_auto_target=cfg.p4_cem_reach_auto_target,
                reach_auto_lo=cfg.p4_cem_reach_auto_lo,
                reach_auto_hi=cfg.p4_cem_reach_auto_hi,
                reach_auto_steps=cfg.p4_cem_reach_auto_steps,
                reach_auto_pop=cfg.p4_cem_reach_auto_pop,
                reach_auto_norm=cfg.p4_cem_reach_auto_norm,
                reach_auto_min_span=cfg.p4_cem_reach_auto_min_span,
                default_prob=cfg.default_prob,
                verbose=True,
                langevin_from_proposal=cfg.p4_langevin_from_proposal,
                langevin_noise_scale=cfg.p4_langevin_noise_scale,
                langevin_seed=cfg.p4_langevin_seed,
                langevin_schedule=cfg.p4_langevin_schedule,
                langevin_ncsn_rate=cfg.p4_langevin_ncsn_rate,
                mu_from=cfg.p4_mu_from,
                langevin_robust=cfg.p4_langevin_robust,
                langevin_max_norm=cfg.p4_langevin_max_norm,
                langevin_sigma_start=cfg.p4_langevin_sigma_start,
                langevin_sigma_end=cfg.p4_langevin_sigma_end,
                elite_score=cfg.p4_cem_elite_score,
                elite_score_mix=cfg.p4_cem_elite_mix,
                decode=cfg.p4_cem_decode,
                alloc_lam=cfg.p4_cem_alloc_lam,
                patience=cfg.p4_cem_patience,
                patience_tol=cfg.p4_cem_patience_tol,
                patience_require_funded=(not cfg.p4_cem_patience_any),
            )
            # --p4_alloc_lam is read ONLY under decode="alloc".  Passing it
            # with any other decode would be a silent no-op, and a silent
            # no-op is how a run ends up reporting a cheapest-first number
            # under an "alloc lam=1" label.  Fail loudly instead.
            if (float(cfg.p4_cem_alloc_lam) != 0.0
                    and str(cfg.p4_cem_decode).lower() != "alloc"):
                raise ValueError(
                    f"--p4_alloc_lam={cfg.p4_cem_alloc_lam} has NO EFFECT "
                    f"with --p4_decode {cfg.p4_cem_decode}: lam is only read "
                    f"by decode='alloc'.  Either add --p4_decode alloc or "
                    f"drop --p4_alloc_lam."
                )
            # Same class of silent no-op as --p4_alloc_lam above: tol and
            # --p4_cem_patience_any are read ONLY when patience > 0, so passing
            # them alone produces a full-length run under a flag set that reads
            # like an early-stopped one.  b0.ps1 aborts on this in one second,
            # but train_gim.py is also called directly.
            if int(cfg.p4_cem_patience) <= 0:
                if float(cfg.p4_cem_patience_tol) != 0.0:
                    raise ValueError(
                        f"--p4_cem_patience_tol={cfg.p4_cem_patience_tol} has "
                        f"NO EFFECT with --p4_cem_patience="
                        f"{cfg.p4_cem_patience}: the tolerance is only read "
                        f"when patience > 0.  Either add --p4_cem_patience <P> "
                        f"or drop --p4_cem_patience_tol."
                    )
                if bool(cfg.p4_cem_patience_any):
                    raise ValueError(
                        "--p4_cem_patience_any has NO EFFECT with "
                        "--p4_cem_patience=0: it only relaxes a stop that is "
                        "not armed.  Either add --p4_cem_patience <P> or drop "
                        "--p4_cem_patience_any."
                    )
            elif float(cfg.p4_cem_patience_tol) < 0.0:
                # The test is (gain > tol), so a negative tol makes a DROP count
                # as a gain: the stall counter never advances, the stop never
                # fires, and the log still prints "early stop armed".
                raise ValueError(
                    f"--p4_cem_patience_tol={cfg.p4_cem_patience_tol} < 0: the "
                    f"test is (best_F gain > tol), so a negative tolerance "
                    f"counts even a DROP as an improvement -- the stall counter "
                    f"never advances and the early stop can never fire, while "
                    f"the log still announces it as armed.  Use 0.0 (any "
                    f"strictly positive gain resets the counter) or a positive "
                    f"value taken from 2*sem at the same --p4_cem_mc."
                )
            if str(cfg.p4_cem_decode).lower() == "alloc":
                print(f"{'!'*78}")
                print(f"  --p4_decode alloc  (lam={cfg.p4_cem_alloc_lam:g})")
                print(f"  XAC NHAN tren DUNG MOT dataset: email-eu-core k=10 "
                      f"alpha=0.50, T=10000,")
                print(f"  cung ngan sach z ca hai nhanh -> lai >= +0.4801 = "
                      f"21x sem_lb, hai khoang F ROI NHAU.")
                print(f"  CO HAI tren lfr_base k=50 (-0.1980).  KHONG ket luan "
                      f"duoc tren lfr_comm-r50 (1.26x).")
                print(f"  n=1 o training seed (seed42).  LATENT khong gop gi: "
                      f"3 z_seed cho so GIONG HET,")
                print(f"  xep hang giua cac tap funded DAO NGUOC (-0.1382).  "
                      f"Thu thang la LUAT CAP PHAT,")
                print(f"  khong phai mau latent -- dung dung run nay de ket "
                      f"luan CVAE/ScoreNet/CEM hoat dong.")
                print(f"  Chon candidate bang F o T thap la chon SAI: set tot "
                      f"nhat o T=500 xep CUOI o T=10000.")
                print(f"{'!'*78}\n")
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
            _z, _S, _F = cem.fit(
                gaussian_proposal=gaussian_proposal,
            )
            # Provenance for the measured early stop (CEMConfig.patience).  One
            # entry per MultiReach arm, in arm order; None means that arm ran
            # all n_iter.  Stashed on cfg because arm_config is assembled after
            # this function has already returned, and an early stop that is not
            # recorded in the results json is an undeclared change to the
            # search -- the exact thing that must never be silent.
            if not hasattr(cfg, "_cem_early_stop"):
                cfg._cem_early_stop = []
            cfg._cem_early_stop.append(getattr(cem, "early_stop_info", None))
            _arms.append((_z, _S, _F, _R))
            if len(_reach_list) > 1:
                print(f"  [CEM/MultiReach] arm R={_R:.1f}  "
                      f"F={_F:.4f}  (T={cfg.p4_cem_mc})")

        if len(_arms) == 1:
            z_star, S_star, F_star, _ = _arms[0]
        else:
            # Re-verify every arm at the reporting sim count before choosing.
            # Picking the argmax at mc_runs=500 and then reporting at
            # eval_sims inflates selection noise (observed: 4.7980 -> 4.7696
            # on ca-hepth for a single candidate); with several arms the bias
            # compounds, so the selection itself must use the honest T.
            print(f"\n  [CEM/MultiReach] re-verifying {len(_arms)} arms at "
                  f"T={cfg.eval_sims}")
            _best_i, _best_F = 0, float("-inf")
            for _i, (_z, _S, _F_sel, _R) in enumerate(_arms):
                _F_ver = compute_F(
                    graph, communities, _S,
                    num_simulations=cfg.eval_sims,
                    default_prob=cfg.default_prob,
                    seed=cfg.eval_seed,
                    alpha=cfg.alpha,
                )
                print(f"    R={_R:.1f}  F(T={cfg.p4_cem_mc})={_F_sel:.4f}  "
                      f"->  F(T={cfg.eval_sims})={_F_ver:.4f}")
                if _F_ver > _best_F:
                    _best_i, _best_F = _i, _F_ver
            z_star, S_star, _F_sel_win, _R_win = _arms[_best_i]
            F_star = _best_F
            print(f"  [CEM/MultiReach] winner: R={_R_win:.1f}  F={F_star:.4f}")

        print(f"[Phase4/CEM] best F={F_star:.4f}  (z* shape={tuple(z_star.shape)})")
        # Save CEM result for resume/inference_only.  loop_iter is used only for the
        # archive copy _loop{i}; the unsuffixed path is unchanged.
        _save_phase4_cem(z_star.detach().cpu(), S_star, F_star, cfg,
                         loop_iter=loop_iter)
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
            schedule=cfg.p4_langevin_schedule,
            ncsn_rate=cfg.p4_langevin_ncsn_rate,
            max_norm=cfg.p4_langevin_max_norm,
            sigma_start=cfg.p4_langevin_sigma_start,
            sigma_end=cfg.p4_langevin_sigma_end,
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
    ckpt = os.path.join(
        cfg.checkpoint_dir,
        f"rl_policy_{cfg.dataset}{_alpha_tag(cfg)}{suffix}.pt")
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
            alpha=cfg.alpha,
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
                            seed=cfg.eval_seed, device=dev,
                            alpha=cfg.alpha).F_score)
            _label_curr = "CEM" if _cem_S is not None else "D_traj-1"
            print(f"  [{_label_curr}] F={_f_curr:.4f}")
            _start_idx = 0 if _cem_S is None else 0
            for _ei, _es in enumerate(extra_starts):
                if _cem_S is None and _ei == 0:
                    continue   # already used as seed, skip re-evaluation
                _f_es = float(full_evaluate(graph, communities, _es,
                              num_simulations=500, default_prob=cfg.default_prob,
                              seed=cfg.eval_seed, device=dev,
                              alpha=cfg.alpha).F_score)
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
                alpha=cfg.alpha,
            ).F_score)
            mc_ranked.append((f_val, sample))
            print(f"  [{i+1:2d}/{mc_prescreen_top}] V_phi={sample.v_phi_score:.4f}  "
                  f"MC F={f_val:.4f}")

        mc_ranked.sort(key=lambda x: x[0], reverse=True)
        best_f_pre, best_sample = mc_ranked[0]

        # ── CVAE polish ──────────────────────────────────────────────────
        if cfg.inf_no_polish:
            # [ABL Phase4] pure Phase 3.5 output: raw best CVAE sample, no swap search.
            polished_set = best_sample.seed_set
            _winner_name = "cvae_raw_nopolish"
            _winner_time = 0.0
            print(f"\n[Inference] --inf_no_polish: skipping ALL swap-polish — "
                  f"using raw best CVAE sample (pure Phase 3.5 output, pre-polish F≈{best_f_pre:.4f})")
        elif cfg.inf_multi_polish:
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
                            seed=cfg.eval_seed, device=dev,
                            alpha=cfg.alpha).F_score)
                f_b = float(full_evaluate(graph, communities, cem_polished,
                            num_simulations=500, default_prob=cfg.default_prob,
                            seed=cfg.eval_seed, device=dev,
                            alpha=cfg.alpha).F_score)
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
                            seed=cfg.eval_seed, device=dev,
                            alpha=cfg.alpha).F_score)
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
                              seed=cfg.eval_seed, device=dev,
                              alpha=cfg.alpha).F_score)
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
                                    seed=cfg.eval_seed, device=dev,
                                    alpha=cfg.alpha).F_score)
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
                                  seed=cfg.eval_seed, device=dev,
                                  alpha=cfg.alpha).F_score)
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
                                seed=cfg.eval_seed, device=dev,
                                alpha=cfg.alpha).F_score)
        _f_cem_floor = float(full_evaluate(graph, communities, _cem_S,
                             num_simulations=500, default_prob=cfg.default_prob,
                             seed=cfg.eval_seed, device=dev,
                             alpha=cfg.alpha).F_score)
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
    #
    # NOTE  seed=cfg.global_seed, *not* cfg.eval_seed.
    #
    # cfg.eval_seed is pinned to 42 and is used everywhere along the search
    # path (UBG lookup, D_traj, CEM, the floor comparison above).  That is
    # deliberate and must stay: it is what makes runs comparable to each other
    # and what makes the cached baselines JSON still apply.
    #
    # But if the *final* evaluation also used it, every "independent run" would
    # share one Monte-Carlo noise realisation, so the std across --seed values
    # would measure optimiser variance only — not run-to-run variance.  That is
    # why Table 3 reported +-0.000 while its caption claimed three independent
    # runs.  Using global_seed here costs zero extra compute and makes the std
    # mean what the caption says.  For --seed 42 the number is unchanged
    # (global_seed == eval_seed == 42), so older seed-42 results stay valid.
    #
    # Datasets where the metric is genuinely deterministic (ca-GrQc: alpha=0.5
    # with |c|=2 makes 1 >= 1.0 certain) will still report +-0.000.  That is
    # correct and should be stated in the caption rather than hidden.
    print(f"\n[Inference] Final eval of best candidate (T={cfg.eval_sims}) ...")
    final_result = full_evaluate(
        graph, communities, polished_set,
        num_simulations=cfg.eval_sims,
        default_prob=cfg.default_prob,
        seed=cfg.global_seed,
        device=dev,
        # THE reported number.  Passing alpha explicitly here matters most: the
        # result file name carries an alpha tag (_alpha_tag), so the number inside
        # it MUST have been measured at exactly that alpha.
        alpha=cfg.alpha,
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
        # NOTE: coverage_pct is F_score/|C|*100 (see utils/evaluation.py:152).
        # It is NOT the fraction of communities that got reached -- a seed set
        # covering 2 of 18 communities with certainty and one covering all 18
        # with probability 1/9 both report 11.1%.  Kept under its historical
        # name and value so older result files stay comparable; the two
        # genuine counts are added alongside it below.
        "coverage_pct":      final_result.coverage_pct,
        "sigma_total":       final_result.sigma_total,
        "num_communities":   final_result.num_communities,
        "coverage_per_community": final_result.coverage_per_community,
        "sigma_per_community":    final_result.sigma_per_community,
        # Number of communities with a NON-ZERO chance of being covered, i.e.
        # where some MC round reached the alpha*|c| threshold at least once.
        "n_comm_cover_possible": int(sum(
            1 for _p in final_result.coverage_per_community if _p > 0.0)),
        # Number of communities that are covered more often than not.
        "n_comm_cover_majority": int(sum(
            1 for _p in final_result.coverage_per_community if _p >= 0.5)),
        # Number of communities the diffusion touches at all (mean >= 1 node).
        "n_comm_touched": int(sum(
            1 for _s in final_result.sigma_per_community if _s >= 1.0)),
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

    # Budget accounting starts from zero for every run and is labelled with the
    # same phase names as _phase_times, so the two tables can be read together.
    _ctr.reset()
    _ctr.set_phase("Setup")

    # ── alpha for the whole run -- MUST be the first thing after _ctr ─────────
    # Every evaluation in the pipeline funnels through
    # utils.evaluation._run_mc_full, which resolves alpha=None to this value.
    # It has to be set BEFORE anything evaluates, and in particular before the
    # first CVAE decode, because models/rl_policy.py caches alpha in
    # self._cover_cache on first use.  set_active_alpha raises if it is ever
    # called again with a different value inside one process.
    from utils.evaluation import set_active_alpha as _set_active_alpha
    _set_active_alpha(cfg.alpha)
    if abs(float(cfg.alpha) - 0.5) > 1e-12:
        print(f"[Config] alpha = {cfg.alpha}  (!= 0.5 default): objective is "
              f"F(S) = sum_c P(sigma_c/|c| >= {cfg.alpha}). P2/P3/P3.5/P4 "
              f"checkpoints and the result JSON carry the tag "
              f"'{_alpha_tag(cfg)}'.")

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
    # The alpha tag appears only when h_v REALLY depends on alpha -- see
    # _p1_alpha_tag.  Must match EXACTLY the dataset_name passed to run_phase1
    # in phase1(); otherwise P1 writes one name and reads another, and every
    # run retrains it without anyone noticing.
    _p1_ckpt = os.path.join(
        cfg.checkpoint_dir, f"h_v_{cfg.dataset}{_p1_alpha_tag(cfg)}.pt")
    _ctr.set_phase("P1 (GNN embed)")
    _t0_p1 = time.perf_counter()
    if _should_skip(cfg.skip_p1, cfg.resume, _p1_ckpt):
        h_v = torch.load(_p1_ckpt, map_location=cfg.get_device())
        print(f"[Skip P1] Loaded h_v from {_p1_ckpt}  shape={tuple(h_v.shape)}")
    else:
        h_v = phase1(graph, communities, cfg)
    _phase_times["P1 (GNN embed)"] = time.perf_counter() - _t0_p1

    # --p1_only: exit before P2.  run_phase1 has already written h_v_<ds>.pt and
    # phase1_<ds>.pt, so nothing is lost by stopping here.
    # Purpose: sweep several --seed values paying only for Phase 1, then probe
    # h_v with scripts/hv_funded_probe.py (0 MC, 0 training) before committing
    if cfg.p1_only:
        print(f"\n[Phase1] --p1_only: dung lai sau Phase 1 "
              f"({_phase_times['P1 (GNN embed)']:.1f}s).")
        print(f"[Phase1] h_v shape={tuple(h_v.shape)}  ->  {_p1_ckpt}")
        print(f"[Phase1] Do funded:  python -u -X utf8 "
              f"scripts/hv_funded_probe.py --dataset {cfg.dataset} "
              f"--k {cfg.k} --hv tag={_p1_ckpt}")
        return

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    _ctr.set_phase("P2 (D_traj)")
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
    _ctr.set_phase("P3 (CVAE)")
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
    _ctr.set_phase("P3.5 (ScoreNet)")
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
                    score_net = ScoreNet(
                        latent_dim=_p35_cfg["latent_dim"],
                        hidden_dim=_p35_cfg["hidden_dim"],
                        n_layers=_p35_cfg["n_layers"],
                        sigma_embed=_p35_cfg.get("sigma_embed", "raw"),
                        n_fourier=_p35_cfg.get("n_fourier", 6),
                        out_gain=_p35_cfg.get("out_gain", 0.01),
                    ).to(dev)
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
    if cfg.p4_no_gaussian_proposal:
        print("[ABL cvae_prior] Gaussian proposal DISABLED — CEM init from prior/Langevin")
        gaussian_proposal = None
    else:
        gaussian_proposal = build_gaussian_proposal(
            samples, cvae, h_v, h_G, cfg,
            top_k=cfg.gaussian_proposal_topk,
        )

    # -- [Tier 1.1] P3a cover-decode - EVAL-ONLY diagnostic -------------------
    # Runs only under --p3a_cover_decode (OFF by default).  It decodes THE SAME z
    # with TWO allocation rules and measures them side by side, so any gap is
    # due to the DECODE RULE and not to a different checkpoint / D_traj / RNG /
    #
    # Does not disturb the RNG: evaluation.py builds a LOCAL torch.Generator and
    # ic_model.py calls torch.rand(..., generator=gen), so no global
    # torch/numpy/random state is drawn.  cvae.encode returns (mu, logvar)
    # reparameterize.  decode_to_seedset(temperature=1.0) goes straight to torch.topk
    # rather than a multinomial draw.  Phase 4 below therefore receives the same
    # state whether or not this is enabled.
    # There IS one side effect: evaluation.py:530/577 bump F_evals/mc_sims, so
    # this block is tagged as its own phase so the per-phase table separates it.
    # The `total` row of the budget table IS still incremented, so do not read
    # that total as the budget of the original pipeline.
    _cd_on = bool(getattr(cfg, "p3a_cover_decode", False)) and cvae is not None
    _bad_cd: List[str] = []

    if _cd_on:
        _comms_cd = [list(c) for c in communities.communities]
        _n2c_cd   = communities.node_to_community
        # Invariant gate.  core/types.py checks these three conditions in
        # __post_init__, BUT CommunityData is a dataclass(slots=True) and
        # community.py:88 loads it with torch.load(weights_only=False), i.e.
        # unpickling does NOT run __post_init__.  nCov is only a lower bound on F
        # when the invariant holds, so it must be re-checked here before printing.
        _seen_cd = set()
        for _ci_cd, _mem_cd in enumerate(_comms_cd):
            for _v_cd in _mem_cd:
                if _v_cd in _seen_cd and len(_bad_cd) < 5:
                    _bad_cd.append(f"node {_v_cd} thuoc >1 community")
                _seen_cd.add(_v_cd)
                try:
                    _cv_cd = int(_n2c_cd[_v_cd])
                except (KeyError, IndexError):
                    _cv_cd = -1
                if _cv_cd != _ci_cd and len(_bad_cd) < 5:
                    _bad_cd.append(f"n2c[{_v_cd}]={_cv_cd} != {_ci_cd}")
        if hasattr(_n2c_cd, "keys"):
            if set(_n2c_cd.keys()) != _seen_cd:
                _bad_cd.append(f"|n2c|={len(_n2c_cd)} != "
                               f"|union(comms)|={len(_seen_cd)}")
        else:
            print("  [P3a cover-decode] LUU Y: node_to_community khong phai "
                  "dict -> bo qua phep kiem tap key. Phep kiem disjoint va "
                  "index-range van hieu luc, nhung doi chieu funded/nCov da "
                  "bi GIAM CAP.")
        _maxid_cd = max(_seen_cd) if _seen_cd else -1
        _minid_cd = min(_seen_cd) if _seen_cd else 0
        if _maxid_cd >= graph.num_nodes:
            _bad_cd.append(f"max node id {_maxid_cd} >= num_nodes "
                           f"{graph.num_nodes}")
        if _minid_cd < 0:
            _bad_cd.append(f"node id am: {_minid_cd}")

    if _cd_on and _bad_cd:
        print(f"\n[P3a cover-decode] ABORT — invariant communities/"
              f"node_to_community khong nhat quan ({len(_bad_cd)} loi dau):")
        for _m_cd in _bad_cd:
            print(f"    {_m_cd}")
        print("  Khong in nCov vi no khong con la chan duoi cua F. Xoa cache "
              "data/.../*_communities.pt roi chay lai de __post_init__ "
              "validate, hoac sua nguon sinh community.")

    if _cd_on and not _bad_cd:
        import math as _math_cd
        _ALPHA_CD = cfg.alpha   # was: utils.evaluation.COMMUNITY_COVERAGE_THRESHOLD
        from models.value_net import compute_seed_embedding as _cse_cd

        # Use _ctr (module level, with a no-op shim above) rather than importing
        # utils.run_counters directly: a hard import would blow up in the environment that
        # the shim above exists to rescue.
        _prev_phase_cd = _ctr.set_phase("P3a cover-decode (diag)")
        try:
            _dev_cd = cfg.get_device()
            _hv_cd  = h_v.to(_dev_cd)
            _hG_cd  = h_G.to(_dev_cd)
            _nempty_cd = sum(1 for _c in _comms_cd if len(_c) == 0)

            # Seed of the measurement.  When the gate is OFF, keep eval_seed exactly as
            # before (so no already-run diagnostic changes its number).  When the gate
            # is ON it must differ from global_seed; see the comment in GIMConfig.
            _gate_on_cd = bool(getattr(cfg, "p4_decode_auto", False))
            if _gate_on_cd:
                _seed_cd = (int(cfg.p4_decode_auto_seed)
                            if int(getattr(cfg, "p4_decode_auto_seed", 0)) != 0
                            else int(cfg.global_seed) + 7919)
            else:
                _seed_cd = int(cfg.eval_seed)
            # T of the measurement.  Default = eval_sims (10000), and this is NOT
            # wasteful: the gate margin is 0.02, while the sem of F at T=500 with
            # F~2 is about 0.02-0.05, i.e. EQUAL TO or LARGER THAN the margin, so
            # T=500 would make the margin meaningless.  A cheaper T needs a wider margin.
            _mc_cd = int(cfg.eval_sims)
            if _gate_on_cd and int(getattr(cfg, "p4_decode_auto_mc", 0)) > 0:
                _mc_cd = int(cfg.p4_decode_auto_mc)
            # rule -> list[(z name, F)].  Only used when _gate_on_cd.
            # Not annotated with Dict[...]: only List/Optional/Tuple are imported above.
            _gate_F_cd = {"topk": [], "cover": []}
            _GATE_NAME_CD = {"decode_to_seedset": "topk",
                             "decode_to_seedset_cover": "cover"}

            _zs_cd = []
            if gaussian_proposal is not None:
                _zs_cd.append(("mu_proposal", gaussian_proposal[0].to(_dev_cd)))
            if cfg.p3a_cover_decode_n > 0:
                _mcv_cd  = [s for s in samples
                            if getattr(s, "is_mc_verified", False)]
                _pool_cd = _mcv_cd if len(_mcv_cd) >= 1 else list(samples)
                _pool_cd = sorted(_pool_cd, key=lambda s: s.score, reverse=True)
                with torch.no_grad():
                    for _i_cd, _s_cd in enumerate(
                            _pool_cd[:cfg.p3a_cover_decode_n]):
                        try:
                            _hS_cd = _cse_cd(_hv_cd, _s_cd.seed_set)
                            _mu_cd, _ = cvae.encode(
                                _hS_cd.unsqueeze(0).to(_dev_cd),
                                _hG_cd.unsqueeze(0))
                            _zs_cd.append((f"elite{_i_cd}", _mu_cd.squeeze(0)))
                        except Exception as _e_cd:
                            print(f"  [P3a cover-decode] skip elite{_i_cd}: "
                                  f"{_e_cd}")

            print(f"\n[P3a cover-decode] alpha={_ALPHA_CD}  "
                  f"|C|={len(_comms_cd)}  n_empty={_nempty_cd}  k={cfg.k}  "
                  f"mc={_mc_cd}  seed={_seed_cd}"
                  f"{' (GATE, lech global_seed)' if _gate_on_cd else ' (=eval_seed)'}"
                  f"  default_prob={cfg.default_prob}  n_z={len(_zs_cd)}  "
                  f"({2 * len(_zs_cd)} MC evals)")
            print(f"  [P3a cover-decode] alpha={_ALPHA_CD} lay tu cfg.alpha "
                  f"(--alpha), KHONG con lay tu hang so module "
                  f"utils.evaluation.COMMUNITY_COVERAGE_THRESHOLD. Cung gia "
                  f"tri nay duoc truyen TUONG MINH cho ca "
                  f"decode_to_seedset_cover (ra funded/nCov) lan full_evaluate "
                  f"(ra F), nen hai ben cung mot nguong do CACH TRUYEN chu "
                  f"khong do tinh co chia nhau mot mac dinh. KHONG doi chieu "
                  f"voi bang L_k nao in o alpha khac "
                  f"(cover_certificate.py:401 quet mac dinh [0.3, 0.5, 0.7]).")
            if _nempty_cd > 0:
                print(f"  [P3a cover-decode] CANH BAO: {_nempty_cd} community "
                      f"rong. evaluation.py:595 dem chung la DA PHU "
                      f"(0 >= alpha*0) o MOI run, nen moi F duoi day da san "
                      f"+{_nempty_cd}. Dung F_adj de doi chieu voi nCov.")

            for _name_cd, _z_cd in _zs_cd:
                for _dec_cd in ("decode_to_seedset", "decode_to_seedset_cover"):
                    if _dec_cd == "decode_to_seedset":
                        _S_cd    = cvae.decode_to_seedset(
                            _z_cd, _hG_cd, _hv_cd, cfg.k)
                        _info_cd = {}
                    else:
                        _S_cd, _info_cd = cvae.decode_to_seedset_cover(
                            _z_cd, _hG_cd, _hv_cd, cfg.k, _comms_cd,
                            alpha=_ALPHA_CD)
                    _F_cd = float(full_evaluate(
                        graph, communities, _S_cd,
                        num_simulations=_mc_cd,
                        default_prob=cfg.default_prob,
                        seed=_seed_cd,
                        device=_dev_cd,
                        # MUST be the same alpha that _ALPHA_CD uses in the cover-decode
                        # block just above -- a mismatch would have the gate compare costs
                        # and payouts at different thresholds.
                        alpha=_ALPHA_CD,
                    ).F_score)
                    _gate_F_cd[_GATE_NAME_CD[_dec_cd]].append(
                        (_name_cd, _F_cd))
                    # nCov is DETERMINISTIC (a lower bound on F_adj, not an MC
                    # estimate).  Recounted FROM node_to_community, hence independent of
                    # the method's own `funded`, so a disagreement between the two is a problem;
                    # the gate above has already ruled out the broken-invariant case.
                    _cnt_cd = {}
                    for _v_cd in _S_cd.nodes:
                        _c_cd = int(_n2c_cd[_v_cd])
                        _cnt_cd[_c_cd] = _cnt_cd.get(_c_cd, 0) + 1
                    _ncov_cd = 0
                    for _c_cd, _got_cd in _cnt_cd.items():
                        _sz_cd = len(_comms_cd[_c_cd])
                        if _sz_cd == 0:
                            continue
                        _cost_cd = max(1, min(_sz_cd, int(_math_cd.ceil(
                            _ALPHA_CD * _sz_cd - 1e-9))))
                        if _got_cd >= _cost_cd:
                            _ncov_cd += 1
                    print(f"  [P3a cover-decode] z={_name_cd:<12s} "
                          f"decoder={_dec_cd:<24s} "
                          f"|S|={len(_S_cd.nodes):<4d} "
                          f"nCov={_ncov_cd:<4d} "
                          f"funded={_info_cd.get('funded', -1):<4d} "
                          f"spent={_info_cd.get('spent', -1):<4d} "
                          f"spread={_info_cd.get('spread', -1):<4d}"
                          f"/{_info_cd.get('spread_ncomm', -1):<3d}c "
                          f"unspent={_info_cd.get('unspent', -1):<4d} "
                          f"F={_F_cd:.4f}  F_adj={_F_cd - _nempty_cd:.4f}")
                    if _info_cd and _info_cd.get("funded", -1) != _ncov_cd:
                        print(f"    [P3a cover-decode] CANH BAO: funded="
                              f"{_info_cd['funded']} != nCov={_ncov_cd} -- hai "
                              f"phep dem le ra phai trung. Khong tin so nay.")
        finally:
            _ctr.set_phase(_prev_phase_cd)

    # -- [Gate] pick p4_cem_decode from the numbers just measured, then Phase 4 --
    # Placed IMMEDIATELY BEFORE the Phase-4 skip check: cfg.p4_cem_decode is read
    # by CEMConfig when Phase 4 runs, i.e. after this point, so writing it here
    # means Phase 4 receives the chosen value.  metrics["arm_config"] is built
    # AFTER the run, so it records the rule that was CHOSEN, not the default.
    if bool(getattr(cfg, "p4_decode_auto", False)):
        # Must not silently fall back to topk: the log would say "auto" while the
        # default was actually used.  If the numbers are missing, STOP.
        if not _cd_on:
            raise ValueError(
                "--p4_decode_auto nhung khoi do [P3a cover-decode] khong chay "
                "(cvae is None hoac p3a_cover_decode tat). Gate khong co so "
                "de doc. Neu cvae is None thi Phase 4 cung khong chay duoc.")
        if _bad_cd:
            raise ValueError(
                f"--p4_decode_auto nhung invariant communities/"
                f"node_to_community sai ({len(_bad_cd)} loi) nen khoi do da "
                f"ABORT. Khong chon decode tu so khong tin duoc. Xoa cache "
                f"data/.../*_communities.pt roi chay lai.")
        if str(cfg.p4_cem_decode).lower() == "alloc":
            raise ValueError(
                f"--p4_decode alloc di cung --p4_decode_auto: gate chi chon "
                f"giua 'topk' va 'cover', nen no se GHI DE 'alloc' va "
                f"lam={cfg.p4_cem_alloc_lam:g} bi bo im lang. Chon mot: bo "
                f"--p4_decode_auto (giu alloc), hoac doi --p4_decode cover "
                f"(lam duoc bo co y).")
        if not _gate_F_cd["topk"] or not _gate_F_cd["cover"]:
            raise ValueError(
                f"--p4_decode_auto nhung khong do duoc du hai luat "
                f"(topk={len(_gate_F_cd['topk'])} z, "
                f"cover={len(_gate_F_cd['cover'])} z). Thuong la "
                f"gaussian_proposal is None VA --p3a_cover_decode_n 0 => "
                f"khong co z nao. Them --p3a_cover_decode_n N.")

        _zt_cd, _ft_cd = max(_gate_F_cd["topk"],   key=lambda t: t[1])
        _zc_cd, _fc_cd = max(_gate_F_cd["cover"],  key=lambda t: t[1])
        _marg_cd = float(cfg.p4_decode_auto_margin)
        _d_cd    = _fc_cd - _ft_cd
        _prev_dec_cd = str(cfg.p4_cem_decode)

        if abs(_d_cd) < _marg_cd:
            _pick_cd = "cover"
            _why_cd  = (f"|{_d_cd:+.4f}| < margin {_marg_cd:g} => BANG NHAU ve "
                        f"thong ke. Chon 'cover' vi no co chan duoi tat dinh "
                        f"F >= L_k (certificate), topk khong co bao dam nao.")
        elif _d_cd > 0:
            _pick_cd = "cover"
            _why_cd  = (f"cover hon topk {_d_cd:+.4f} (> margin {_marg_cd:g}). "
                        f"Dau hieu topk don seed vao it community hon L_k.")
        else:
            _pick_cd = "topk"
            _why_cd  = (f"topk hon cover {-_d_cd:+.4f} (> margin {_marg_cd:g}). "
                        f"Do thi co lan toa lien community du manh de k node "
                        f"p_v cao nhat an hon viec cap von tung community.")

        print(f"\n{'=' * 78}")
        print(f"  [Gate] --p4_decode_auto: chon luat phan bo cho Phase 4")
        print(f"{'=' * 78}")
        print(f"  do o T={_mc_cd}  seed={_seed_cd}  "
              f"(LECH global_seed={cfg.global_seed} co y: xem GIMConfig."
              f"p4_decode_auto_seed)")
        print(f"  topk  max F = {_ft_cd:9.4f}  @ z={_zt_cd}   "
              f"({len(_gate_F_cd['topk'])} z)")
        print(f"  cover max F = {_fc_cd:9.4f}  @ z={_zc_cd}   "
              f"({len(_gate_F_cd['cover'])} z)")
        print(f"  cover - topk = {_d_cd:+.4f}")
        print(f"  => CHON --p4_decode {_pick_cd}   (mac dinh truyen vao la "
              f"'{_prev_dec_cd}')")
        print(f"  Ly do: {_why_cd}")
        if len(_gate_F_cd["topk"]) == 1:
            print(f"  CANH BAO: chi 1 z (mu_proposal). max tren 1 mau la chinh "
                  f"mau do, nen phep chon nay nhay voi nhieu MC. Them "
                  f"--p3a_cover_decode_n 3 de lay max tren nhieu z hon -- "
                  f"nhung LUU Y max cua nhieu mau > max cua it mau, nen giu "
                  f"n GIONG NHAU giua cac dataset de so sanh duoc.")
        print(f"{'=' * 78}\n")

        if cfg.skip_p4:
            print(f"  CANH BAO: --skip_p4 dang bat, nen Phase 4 KHONG chay va "
                  f"rule '{_pick_cd}' vua chon se KHONG duoc dung. Gate o day "
                  f"chi con la phep do. Con so F(S) cuoi se den tu D_traj "
                  f"(:2053), khong tu luat phan bo nao.\n")

        cfg.p4_cem_decode = _pick_cd
        # Stashed so arm_config (:3247) records the full provenance.  GIMConfig is
        # A plain @dataclass, not frozen/slots, so extra attributes can be set.
        cfg._decode_gate_record = {
            "picked": _pick_cd,
            "passed_in": _prev_dec_cd,
            "F_topk_max": _ft_cd, "z_topk": _zt_cd,
            "F_cover_max": _fc_cd, "z_cover": _zc_cd,
            "delta_cover_minus_topk": _d_cd,
            "margin": _marg_cd,
            "gate_seed": _seed_cd,
            "gate_mc": _mc_cd,
            "n_z": len(_gate_F_cd["topk"]),
            "reason": _why_cd,
        }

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

    _ctr.set_phase("P4 (CEM+loops)")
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
            alpha=cfg.alpha,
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
                        alpha=cfg.alpha,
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
                        alpha=cfg.alpha,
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
            # loop_iter+1: the CVAE produced here is the one the NEXT LOOP runs with, so
            # the archive label is the NEXT loop -- the same convention inject_gold_trajectories
            # above (:3369) already uses for loop_iter+1.
            cvae = phase3(samples, h_v, h_G, v_phi, cfg, warm_cvae=cvae,
                          loop_iter=loop_iter + 1)

            # Re-train ScoreNet on augmented D_traj (gold seeds improve score field)
            score_net = phase3_5(samples, cvae, h_v, h_G, cfg,
                                 loop_iter=loop_iter + 1)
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
    print(f"\n{'='*60}")
    print(f"  [BEFORE INFERENCE]  dataset={cfg.dataset}  k={cfg.k}")
    print(f"{'-'*60}")
    print(f"  Source     : {_pre_src} best (before polish/inference)")
    print(f"  F(S)       = {_pre_F:.4f}  ({_pre_F:.2f}/{_n_comm} communities)")
    print(f"  D_traj best= {_d_traj_best_now:.4f}  (Phase 2, for reference)")
    print(f"  Seeds      = {_pre_ss}")
    print(f"{'='*60}\n")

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

    _ctr.set_phase("Inference")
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
    _m_winner = metrics.get("inference_method", "unknown")
    _t_winner = metrics.get("inference_elapsed_s", _t_inf)
    print(f"\n{'='*60}")
    print(f"  [AFTER INFERENCE]  dataset={cfg.dataset}  k={cfg.k}")
    print(f"{'-'*60}")
    print(f"  F(S)  = {metrics['F_score']:.4f}   ({metrics['F_score']:.2f}/{_nc} communities)")
    # Historical name kept, label corrected: this is F/|C|, a RESCALING of
    # F(S) and not a count of communities reached.  The three counts below are
    # the quantities the old label claimed to report.
    print(f"  F/|C| = {_cov:.1f}%   (= F(S)/{_nc}; NOT a count of communities)")
    _ncp = metrics.get("n_comm_cover_possible")
    _ncm = metrics.get("n_comm_cover_majority")
    _nct = metrics.get("n_comm_touched")
    if _ncp is not None:
        print(f"  Covered: {_ncm}/{_nc} communities with P(cover)>=0.5, "
              f"{_ncp}/{_nc} with P(cover)>0")
        print(f"  Touched: {_nct}/{_nc} communities with mean >=1 activated node")
    print(f"  sigma = {_sig:.2f}   (mean activated nodes, T={_esim})")
    print(f"  Seeds = {_ss}")
    print(f"{'-'*60}")
    print(f"  Gain  = {_gain:+.4f}   (vs {_pre_src} best {_pre_F:.4f})")
    print(f"  Method= {_m_winner}  ({_t_winner:.1f}s)")
    print(f"  Time  = {_t_inf:.1f}s  (total inference)   /   {elapsed:.1f}s  (total)")
    # Provenance of the headline number.  "dtraj_direct_*" means the winning
    # seed set is a Phase-2 trajectory sample passed straight through, so the
    # generative stack (P3 CVAE, P3.5 ScoreNet, P4 CEM) contributed nothing to
    # it.  That is a legitimate outcome, but it must not be read as evidence
    # for the generative model, and the [Floor] guarantee makes it invisible
    # unless it is said out loud here.
    if str(_m_winner).startswith("dtraj"):
        print(f"{'-'*60}")
        print(f"  *** HEADLINE NUMBER IS NOT FROM THE MODEL ***")
        print(f"  winner='{_m_winner}': a Phase-2 D_traj sample won outright.")
        print(f"  P3 (CVAE) + P3.5 (ScoreNet) + P4 (CEM) contributed 0.")
        if _cem_avail:
            print(f"  CEM best was {_pre_F:.4f} vs D_traj {_d_traj_best_now:.4f} "
                  f"({_d_traj_best_now / max(_pre_F, 1e-9):.1f}x worse); the "
                  f"[Floor] guard is what kept it out of the result.")
    print(f"{'='*60}\n")

    _phase_times["Inference"] = _t_inf
    print(f"\n[Done] Total time: {elapsed:.1f}s")
    print(f"[Result] F(S) = {metrics['F_score']:.4f}  via {_m_winner}")

    # ── Per-phase timing summary (printed before merge, using raw current times) ─
    # Build merged view early so print shows historical times for cached phases
    _result_path_peek = os.path.join(cfg.results_dir, f"gim_{cfg.dataset}_k{cfg.k}{_alpha_tag(cfg)}_seed{cfg.global_seed}.json")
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
    print(f"\n{'-'*50}")
    print(f"  Phase timing breakdown:")
    for _pname, (_pt, _from_hist) in _print_phase_times.items():
        _pct = _pt / max(_t_training_sum, 1e-6) * 100
        _tag = " (historical)" if _from_hist else (" (cached)" if _phase_times[_pname] < _CACHE_THRESH_PRINT else "")
        print(f"    {_pname:<20s} {_pt:>8.1f}s  ({_pct:4.1f}%){_tag}")
    print(f"    {'Total (training)':<20s} {_t_training_sum:>8.1f}s  (100.0%)")
    print(f"{'-'*50}")

    # ── Run-budget breakdown (reviewer M1) ───────────────────────────────────
    # Printed next to the timing table so an ablation arm can be audited on
    # all three axes M1 names — candidates, MC budget, runtime — from the log
    # alone, without re-deriving them from hyperparameters by hand.
    _budget_snapshot = _ctr.snapshot()
    _budget_table = _ctr.format_table()
    if _budget_table:
        print(f"\n{_budget_table}")
    # Provenance: git if this machine has it, content hash either way.  The
    # hash is the part that actually answers "did these arms run the same
    # code?" — a commit id with a dirty tree does not.
    _code_version = _ctr.code_version()
    _src = _code_version.get("source") or {}
    print(f"  [code] commit={_code_version.get('commit') or 'n/a'}"
          f"{'  (DIRTY working tree)' if _code_version.get('dirty') else ''}"
          f"  src={_src.get('core') or 'n/a'} ({_src.get('n_files', 0)} .py)")

    # Save results — elapsed_s = winning inference path time only
    import json
    metrics["elapsed_s"]       = _t_winner    # winning inference method time only
    metrics["elapsed_total_s"] = elapsed      # total time (training + inference)

    # ── Merge phase_times: keep historical training times when phase is cached ──
    # Cached phases show ~0s in the current run; preserve the original training
    # times from previous runs so the JSON always reflects real compute costs.
    result_path = os.path.join(cfg.results_dir, f"gim_{cfg.dataset}_k{cfg.k}{_alpha_tag(cfg)}_seed{cfg.global_seed}.json")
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

    # ── Self-describing provenance ───────────────────────────────────────────
    # Each result file now states, in itself, (a) what code produced it,
    # (b) the exact command line, and (c) the resolved values of every switch
    # that defines an ablation arm.  This closes a real hole: the previous
    # wrappers (scripts/ablation_major1_elbo.py) mutated cfg *after*
    # parse_args(), so the logged arguments did not reflect what actually ran
    # and an arm could not be verified after the fact.  These values are read
    # off cfg at the end of the run, so in-process overrides are captured too.
    metrics["run_budget"]   = _budget_snapshot
    metrics["code_version"] = _code_version
    metrics["cmdline"]      = " ".join(sys.argv)
    metrics["arm_config"] = {
        # architecture switches (B1–B8)
        "p4_method":               cfg.p4_method,
        "score_enabled":           cfg.score_enabled,
        "score_langevin_steps":    cfg.score_langevin_steps,
        "p4_no_gaussian_proposal": cfg.p4_no_gaussian_proposal,
        "p1_skip_training":        cfg.p1_skip_training,
        "p1_label":                cfg.p1_label,
        "p1_feat_community":       cfg.p1_feat_community,
        "p1_feat_hist":            cfg.p1_feat_hist,
        "inf_dtraj_only":          cfg.inf_dtraj_only,
        "p3_gamma":                cfg.p3_gamma,
        "p3_lambda_vp":            cfg.p3_lambda_vp,
        # candidate-generation / budget switches
        "p2_extra_init":           list(cfg.p2_extra_init),
        "p2_alloc_init":           cfg.p2_alloc_init,
        "p2_alloc_n":              cfg.p2_alloc_n,
        "p2_transfer_neighbors":   cfg.p2_transfer_neighbors,
        "p2_perturb_sampling":     cfg.p2_perturb_sampling,
        # Recorded because b0.ps1 overrides this value PER DATASET (20 for
        # email-eu-core/facebook, 15 for the other four datasets and all 10 LFR).
        # Previously it lived only in the argv of the log, so b0_collect.ps1 -Verify
        # was blind to it.  Only takes effect for NEW runs; older JSON lacks the key.
        "p2_perturb_r1_n":         cfg.p2_perturb_r1_n,
        "n_hephaestus_loops":      cfg.n_hephaestus_loops,
        "p4_cem_pop":              cfg.p4_cem_pop,
        "p4_cem_iter":             cfg.p4_cem_iter,
        "p4_cem_mc":               cfg.p4_cem_mc,
        "inf_n_samples":           cfg.inf_n_samples,
        "inf_skip_swap":           cfg.inf_skip_swap,
        # Phase-4 latent-geometry switches.  These decide where CEM looks and
        # how wide, which on lastfm is the difference between F=0.084 and the
        # D_traj incumbent 2.034 -- so an arm is not identifiable without them.
        "p4_cem_sigma_min":          cfg.p4_cem_sigma_min,
        "p4_cem_sigma_scale":        cfg.p4_cem_sigma_scale,
        "p4_cem_reach":              list(cfg.p4_cem_reach),
        "p4_cem_reach_norm":         cfg.p4_cem_reach_norm,
        "p4_cem_reach_auto":         cfg.p4_cem_reach_auto,
        "p4_cem_reach_auto_target":  cfg.p4_cem_reach_auto_target,
        "p4_cem_reach_auto_pop":     cfg.p4_cem_reach_auto_pop,
        "p4_cem_reach_auto_norm":    cfg.p4_cem_reach_auto_norm,
        "p4_cem_reach_auto_min_span": cfg.p4_cem_reach_auto_min_span,
        # recorded so a results json can never be mistaken for an unshaped run
        "p4_cem_elite_score":        cfg.p4_cem_elite_score,
        "p4_cem_elite_mix":          cfg.p4_cem_elite_mix,
        "p4_cem_decode":             cfg.p4_cem_decode,
        "p4_cem_alloc_lam":          cfg.p4_cem_alloc_lam,
        # Early stop: the flags AND what actually happened.  "cem_early_stop"
        # is a list with one entry per MultiReach arm; None = ran all n_iter.
        # Without the second key a 6-iteration run and a 25-iteration run look
        # identical in the json.
        "p4_cem_patience":           cfg.p4_cem_patience,
        "p4_cem_patience_tol":       cfg.p4_cem_patience_tol,
        "p4_cem_patience_any":       cfg.p4_cem_patience_any,
        "cem_early_stop":            getattr(cfg, "_cem_early_stop", None),
        # With --p4_decode_auto on, "p4_cem_decode" above is the CHOSEN rule
        # (the gate writes into cfg before Phase 4), NOT the rule passed on the CLI.
        # The two keys below make the whole selection recoverable from the json file.
        "p4_decode_auto":            cfg.p4_decode_auto,
        "decode_gate":               getattr(cfg, "_decode_gate_record", None),
        "p4_mu_centre":              cfg.p4_mu_centre,
        "p4_langevin_from_proposal": cfg.p4_langevin_from_proposal,
        "p4_langevin_noise_scale":   cfg.p4_langevin_noise_scale,
        "p4_langevin_seed":          cfg.p4_langevin_seed,
        "p3_pos_weight":             cfg.p3_pos_weight,
        "p35_sigma_embed":           cfg.p35_sigma_embed,
        "p35_n_fourier":             cfg.p35_n_fourier,
        "p35_out_gain":              cfg.p35_out_gain,
        "p4_langevin_schedule":      cfg.p4_langevin_schedule,
        "p4_langevin_ncsn_rate":     cfg.p4_langevin_ncsn_rate,
        "p4_mu_from":                cfg.p4_mu_from,
        "p4_langevin_robust":        cfg.p4_langevin_robust,
        "p4_langevin_max_norm":      cfg.p4_langevin_max_norm,
        "p4_langevin_sigma_start":   cfg.p4_langevin_sigma_start,
        "p4_langevin_sigma_end":     cfg.p4_langevin_sigma_end,
        "gaussian_proposal_topk":    cfg.gaussian_proposal_topk,
        # resume/skip state: a cached phase did not run in THIS process, so an
        # arm's numbers may come from an older checkpoint.  Record it.
        "resume":                    cfg.resume,
        "skip_p1":                   cfg.skip_p1,
        "skip_p2":                   cfg.skip_p2,
        "skip_p3":                   cfg.skip_p3,
        "skip_p35":                  cfg.skip_p35,
        "skip_p4":                   cfg.skip_p4,
        # protocol
        "k":                       cfg.k,
        "eval_sims":               cfg.eval_sims,
        "global_seed":             cfg.global_seed,
        # alpha DEFINES the objective: F(S) = sum_c P(sigma_c/|c| >= alpha).  So
        # two files with the same dataset/k/seed but different alpha are two
        # DIFFERENT problems, not two measurements of one number.  The file name
        # already carries a tag (_alpha_tag) but the tag is empty at 0.5, so this
        # key is the only place alpha can be read back for every file, old ones included.
        "alpha":                   float(cfg.alpha),
        "default_prob":            float(cfg.default_prob),
    }

    with open(result_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Saved] {result_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> GIMConfig:
    p = argparse.ArgumentParser(description="Train G_IM end-to-end")
    # choices removed to allow lfr_* synthetic datasets (see scripts/generate_lfr.py);
    # load_graph() will raise a clear error for truly unsupported names.
    p.add_argument("--dataset", default="cora",
                   help="Dataset name. Real: cora|citeseer|facebook|wiki-vote|epinions|"
                        "email-eu-core|nethept|netphy|lastfm|dblp|ca-grqc|ca-hepth|pokec. "
                        "Synthetic: lfr_base|lfr_density-d{4,16}|lfr_comm-r{15,50,120}|"
                        "lfr_imbal-t{1.5,3.0}|lfr_mixing-mu{0.1,0.5}.")
    p.add_argument("--k", type=int, default=10, help="Seed budget")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Community activation threshold: community c counts as "
                        "influenced iff sigma_c(S)/|c| >= alpha. Default 0.5 = "
                        "the paper's F(S). alpha != 0.5 changes WHAT IS "
                        "OPTIMISED, so P2/P3/P3.5/P4 checkpoints and the result "
                        "JSON get an _alphaXpYY tag (see _alpha_tag) and cannot "
                        "collide with 0.5 artefacts.")
    p.add_argument("--device", default="auto", help="cpu / cuda / auto")
    p.add_argument("--data_root", default="data/")
    p.add_argument("--checkpoint_dir", default="experiments/checkpoints")
    p.add_argument("--results_dir", default="experiments/results")
    p.add_argument("--p1_epochs", type=int, default=1000)
    p.add_argument("--p3_iters", type=int, default=3000)
    p.add_argument("--p4_episodes", type=int, default=20000)
    p.add_argument("--degree_proxy", action="store_true",
                   help="Use degree as Phase 1 label proxy (faster)")
    p.add_argument("--p1_label", choices=["sigma", "f", "cov"], default="sigma",
                   help="Nhan Phase 1: sigma=sigma({v}) (cu) | "
                        "f=F({v}) vo huong | cov=Y_cov vector [N,r] (rank cao)")
    p.add_argument("--p1_feat_community", action="store_true",
                   help="Them 6 dac trung community vao input Phase 1 "
                        "(|C|, need, 1/need, need==1, own/deg, n_distinct); d_in 3 -> 9")
    p.add_argument("--p1_feat_hist", action="store_true",
                   help="Them histogram lang gieng/community vao input (d_in += r). "
                        "NANG tren epinions (r=4587)")
    p.add_argument("--p1_only", action="store_true",
                   help="Dung ngay sau Phase 1, KHONG chay P2/P3/P3.5/P4. "
                        "h_v_<ds>.pt va phase1_<ds>.pt da duoc ghi truoc khi "
                        "thoat. Dung de quet nhieu --seed roi do h_v bang "
                        "scripts/hv_funded_probe.py ma khong tra gia P2+P3+P4 "
                        "(tren epinions CPU do la ~13.6 gio moi seed). Ket hop "
                        "voi --skip_p1 thi chi nap h_v roi thoat, khong train.")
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
                   help="Extra init strategies for Phase 2: ks hbc ubg celf "
                        "(space-separated).  Each one injects the seed set of "
                        "that baseline into the Stage-A pool.  Note that "
                        "_ckpt() encodes only dataset+alpha (:603-606), so a "
                        "run using these must pass its own --checkpoint_dir or "
                        "its D_traj/CVAE will overwrite the default arm.  Off "
                        "by default.")
    p.add_argument("--p2_alloc_init", choices=["off", "merge", "replace"],
                   default="off",
                   help="Pool khoi tao theo cap phat (phase2_alloc_init). "
                        "merge: +N vao 42 cu => Stage A ton (42+N) lan MC. "
                        "replace: bo 36 seed set random cua pool cu.")
    p.add_argument("--p2_alloc_n", type=int, default=42,
                   help="So mau pool cap phat (mac dinh 42).")
    p.add_argument("--p2_transfer_neighbors", action="store_true",
                   help="Stage B leo theo (delta_cert, V_phi). Chi co tac "
                        "dung khi pool co ho 'nm' (tuc --p2_alloc_init != off); "
                        "cac ho khac do duoc bac A = 0.")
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
    p.add_argument("--p4_cem_sigma_min", type=float, default=0.05,
                   help="Floor on the per-coordinate CEM sigma (default 0.05, "
                        "the historical hardcoded value). With d_z=256 this "
                        "pins the reach at R=sigma_min*sqrt(d_z)=0.80, while "
                        "the measured lastfm D_traj elite cloud has radius "
                        "0.5231 -- i.e. the default floor makes CEM sample a "
                        "shell OUTSIDE the region the decoder was trained on, "
                        "and re-applies itself every iteration so contraction "
                        "cannot fix it. Try 0.02 (R=0.32) to test that.")
    p.add_argument("--p4_cem_reach", type=float, nargs="*", default=[],
                   metavar="R",
                   help="Absolute target reach(es) R=||sigma||_2 for CEM init, e.g. "
                        "--p4_cem_reach 10 30 60. One CEM arm per value; arms are "
                        "re-verified at --eval_sims and the max wins. Overrides "
                        "--p4_cem_sigma_scale. Empty (default) = legacy behaviour, "
                        "where R is whatever the Langevin warm-start happens to give.")
    p.add_argument("--p4_cem_reach_norm", type=str, default="mean",
                   choices=["mean", "l2"],
                   help="Which norm --p4_cem_reach declares. 'mean' (default, "
                        "historical) compares R against sigma.mean()*sqrt(d_z); "
                        "'l2' against ||sigma||_2, which is what every log line "
                        "and docstring claims. ||sigma||_2 >= mean*sqrt(d_z) "
                        "always, so 'mean' UNDERSTATES the reach by a factor set "
                        "by anisotropy (34% on the lastfm elite cloud). Every "
                        "hand-tuned R, including the R=30 behind ca-hepth "
                        "F=19.00, is therefore off by an unrecorded factor. "
                        "Default keeps published numbers bit-identical.")
    p.add_argument("--p4_cem_reach_auto", action="store_true",
                   help="Measure the CEM reach R from decoded-set overlap "
                        "instead of declaring it. Draws --p4_cem_reach_auto_pop "
                        "candidates at each probe R, decodes them, and bisects "
                        "for the R where the mean pairwise seed-set overlap "
                        "equals --p4_cem_reach_auto_target. Costs "
                        "(2+steps)*pop decoder calls and ZERO Monte Carlo, "
                        "against 750k MC sims for one CEM arm. Per-dataset by "
                        "construction: it measures that dataset's own decoder "
                        "at that dataset's own k. Supersedes --p4_cem_reach "
                        "and --p4_cem_sigma_scale.")
    p.add_argument("--p4_cem_reach_auto_target", type=float, default=0.5,
                   help="Target mean pairwise |S_i n S_j| / k for reach_auto. "
                        "1.0 = every candidate decodes identically (no CEM "
                        "gradient); ~k/N = candidates unrelated (elite "
                        "direction is noise). 0.5 = half the seeds shared, a "
                        "local neighbourhood that still varies.")
    p.add_argument("--p4_cem_reach_auto_lo", type=float, default=0.25,
                   help="Low end of the reach_auto bisection bracket.")
    p.add_argument("--p4_cem_reach_auto_hi", type=float, default=128.0,
                   help="High end of the reach_auto bisection bracket.")
    p.add_argument("--p4_cem_reach_auto_steps", type=int, default=7,
                   help="Geometric bisection steps for reach_auto (default 7).")
    p.add_argument("--p4_cem_reach_auto_pop", type=int, default=32,
                   help="Candidates decoded per reach_auto probe (default 32).")
    p.add_argument("--p4_cem_reach_auto_norm", type=str, default="auto",
                   choices=["auto", "raw", "excess"],
                   help="Scale --p4_cem_reach_auto_target is measured on. "
                        "'raw' (historical) compares it to the overlap "
                        "directly. 'excess' re-baselines on the MEASURED "
                        "chance floor: (ovl(R)-ovl(hi))/(1-ovl(hi)). 'auto' "
                        "(default) = excess iff --p4_decode cover, raw "
                        "otherwise. Why: the raw overlap floor is not zero. "
                        "Under 'cover' each funded community contributes "
                        "ceil(alpha*n_c) seeds out of n_c members, so two "
                        "independent decodes share alpha=0.50 of them BY "
                        "CHANCE -- exactly the default target, i.e. on the "
                        "raw scale the bisection target sits on the "
                        "asymptote, the bracket check always fires and R* is "
                        "always reported as the upper bound. The excess scale "
                        "is dataset-free, so no run needs a hand-pinned R.")
    p.add_argument("--p4_cem_reach_auto_min_span", type=float, default=0.05,
                   help="With --p4_cem_reach_auto_norm excess: if "
                        "ovl(lo)-ovl(hi) is below this, R has no leverage "
                        "over the decoded set at all and the run says so "
                        "instead of reporting a calibrated R.")
    p.add_argument("--p4_decode", dest="p4_cem_decode", type=str,
                   default="topk", choices=["topk", "cover", "alloc"],
                   help="How CEM turns a latent z into a seed set. 'topk' "
                        "(default, historical) takes the k nodes with the "
                        "largest p_v GLOBALLY, which spreads the budget over "
                        "~all communities: on lastfm k=50 that funds ZERO of "
                        "the 18 communities (the cheapest costs 8 seeds) and "
                        "F sits at 0.024 against a cover-greedy ceiling of "
                        "2.026. 'cover' funds communities cheapest-first and "
                        "uses p_v only to rank nodes INSIDE a community; with "
                        "p held fixed that measured F=2.0160 nCov=2, i.e. "
                        "+1.9920 from the allocation rule alone. Note the "
                        "interaction with --p4_cem_reach_auto: under 'cover' "
                        "the community CHOICE is cost-driven, so decoded sets "
                        "overlap by construction and the 0.5 overlap target "
                        "is no longer meaningful -- prefer a declared "
                        "--p4_cem_reach in that mode. 'alloc' is 'cover' with "
                        "the community ORDER shifted by --p4_alloc_lam * "
                        "g_c(z), so z can change WHICH communities are funded "
                        "(under 'cover' that set is fully z-independent). "
                        "'alloc' with lam=0 is 'cover' at the community "
                        "level.")
    p.add_argument("--p4_alloc_lam", dest="p4_cem_alloc_lam", type=float,
                   default=0.0,
                   help="Weight on g_c(z) under --p4_decode alloc; ignored "
                        "otherwise. 0.0 (default) = pure cheapest-first "
                        "order. MEASURED, at the submitted cell email-eu-core "
                        "k=10 alpha=0.50, same z budget both arms (20 vs 20), "
                        "T=10000: cheapest-first best-of-20 = 39.9829, alloc "
                        "lam=1 = 40.4630/40.5909/40.6012, i.e. gain >= "
                        "+0.4801 vs 2*sem_lb 0.0229 (21x) and the two F "
                        "ranges are DISJOINT (worst alloc set beats best "
                        "cheapest-first set), so it is stochastic dominance, "
                        "not a cherry-picked max. NOT established: only ONE "
                        "dataset (lfr_comm-r50 gave 1.26x = inconclusive, "
                        "lfr_base was NEGATIVE -0.1980); n=1 in training "
                        "seed; and the LATENT contributes nothing (3 z_seed "
                        "replicates gave bit-identical numbers, ranking "
                        "between funded sets INVERTED). Keep lam inside the "
                        "FREE ZONE where funded_min == L_k(alpha) -- on email "
                        "k=10 that was {0.1,0.5,1.0} and it broke at 1.5. "
                        "Re-measure with scripts/funded_spread.py --lam_grid "
                        "before using any value on any other dataset.")
    p.add_argument("--p4_cem_patience", type=int, default=0,
                   help="MEASURED early stop for CEM. 0 (default) = OFF, and "
                        "OFF reproduces every published number bit-for-bit "
                        "because the CEM loop has never contained a break. "
                        "P > 0 stops the loop when BOTH hold: (1) best_F gained "
                        "no more than --p4_cem_patience_tol for P consecutive "
                        "iterations, AND (2) funded == L_k, i.e. the "
                        "cheapest-first cover certificate is saturated so no "
                        "reordering of communities can fund one more. WHY "
                        "BOTH: (2) alone fires at iteration 1 on lastfm "
                        "(funded=2/2 straight out of the first population) and "
                        "would cut the search before it sampled anything; (1) "
                        "alone would stop a run that is still structurally "
                        "improving but sits on a short plateau. MEASURED "
                        "motivation: lastfm k=50 --p4_decode cover printed "
                        "best=2.0260 at it 1 and best=2.0260 at it 25 -- "
                        "iterations 2..25 bought exactly +0.0000 for "
                        "24*60*500 = 720k MC simulations, with funded=2/2 and "
                        "spent=35/50 the whole way. This is preferred over "
                        "simply passing a small --p4_cem_iter, which is a "
                        "per-dataset guess: on email-eu-core the decode gate "
                        "picks topk, funded does move across iterations, and "
                        "the published number needs all 25. Any early stop IS "
                        "a change to the search and must be declared in the "
                        "paper; arm_config records stopped_at_iter.")
    p.add_argument("--p4_cem_patience_tol", type=float, default=0.0,
                   help="Gain of at most this counts as NO gain for "
                        "--p4_cem_patience. Set it from the MC noise at the "
                        "SAME --p4_cem_mc, do not guess: at mc_runs=500 and "
                        "F ~ 2 on lastfm the measured 2*sem was 0.0104 while "
                        "the within-cover spread was 0.0080, i.e. BELOW the "
                        "noise floor -- which is precisely why the extra "
                        "iterations bought nothing. 0.0 (default) means any "
                        "strictly positive gain resets the counter, the "
                        "conservative choice, and it still stops the lastfm "
                        "case where best was flat to the 4th decimal.")
    p.add_argument("--p4_cem_patience_any", action="store_true",
                   help="Drop condition (2) (funded == L_k) from "
                        "--p4_cem_patience, leaving a plain plateau stop. Only "
                        "meaningful with --p4_decode topk, where there is no "
                        "cover certificate to saturate and 'funded' is an "
                        "incidental by-product of the global top-k ordering, so "
                        "demanding funded == L_k makes the stop unreachable. "
                        "Under cover/alloc this REMOVES the structural "
                        "justification for stopping, so it stays off: leaving "
                        "condition (2) on under topk is safe because it "
                        "degrades to 'never stop early'.")
    p.add_argument("--p4_cem_elite_score", type=str, default="F",
                   choices=["F", "F_soft"],
                   help="Score CEM ranks its elites by. 'F' (default) is the "
                        "true objective Sum_c P(sigma_c >= alpha|c|) and "
                        "reproduces every published number bit-identically. "
                        "'F_soft' ranks by the ramp "
                        "Sum_c E[min(1, sigma_c/(alpha|c|))] computed from the "
                        "SAME MC runs at zero extra simulations. Use it when "
                        "'funded=0/0' in the [CEM] log: there F is flat over "
                        "the whole reachable population (lastfm k=50: four "
                        "initialisers at 0.0240/0.0255/0.0250/0.0240 against "
                        "an MC standard error of 0.047, so topk() was ranking "
                        "noise and 7 CEM iterations moved best by 0.0000). "
                        "The returned/reported F is the true F in both modes; "
                        "only elite selection changes, so this is reward "
                        "shaping and must be declared as such.")
    p.add_argument("--p4_cem_elite_mix", type=float, default=1.0,
                   help="With --p4_cem_elite_score F_soft, rank elites by "
                        "(1-mix)*F + mix*F_soft. 1.0 (default) = pure ramp. "
                        "Lower it if the ramp spreads the budget thin across "
                        "many part-filled communities instead of closing one "
                        "out, since F is what rewards actually crossing "
                        "alpha|c|.")
    p.add_argument("--p4_mu_centre", type=str, default="mean",
                   choices=["mean", "medoid", "auto"],
                   help="CEM init centre taken from the D_traj elite latents. "
                        "'mean' (default, historical) is the centroid, which in "
                        "d_z=256 is NOT a data point: K elites on a shell of "
                        "radius n with independent directions have a mean of "
                        "norm ~n/sqrt(K), a location no elite occupies and the "
                        "decoder never saw. 'medoid' is the elite with smallest "
                        "total distance to the others, hence always real. "
                        "'auto' picks the medoid iff R_g/||mean|| > 1, i.e. iff "
                        "the cloud's spread exceeds its centre's own norm "
                        "(lastfm 1.36 -> medoid; email 0.22 -> mean).")
    # CVAE capacity (Tier 3)
    p.add_argument("--p3_latent_dim", type=int, default=256,
                   help="CVAE latent dim (default 256)")
    p.add_argument("--p3_hidden", type=int, default=512,
                   help="CVAE hidden width (default 512)")
    # CVAE objective weights — exposed on the CLI so that the value actually used
    # is recorded in the run's argument log. Previously these were reachable only
    # by in-process override (scripts/ablation_major1_elbo.py --abl smoothness /
    # valueguide), which left no trace in the log and made an ablation arm
    # impossible to verify after the fact.
    p.add_argument("--p3_gamma", type=float, default=0.05,
                   help="[ABL] Trajectory-smoothness regulariser weight in the CVAE "
                        "objective. 0.0 = smoothness OFF (arm B7 / W3).")
    p.add_argument("--p3_lambda_vp", type=float, default=0.1,
                   help="[ABL] Value/quality-guidance weight in the CVAE objective. "
                        "0.0 = value guidance OFF (arm B8 / W3).")
    # ScoreNet / Hexaïssa guidance
    p.add_argument("--no_score", action="store_true",
                   help="Disable ScoreNet (Phase 3.5) entirely")
    p.add_argument("--score_epochs", type=int, default=300,
                   help="DSM training epochs for ScoreNet (default 300)")
    p.add_argument("--score_langevin_steps", type=int, default=60,
                   help="Langevin steps for CEM warm-start (default 60)")
    p.add_argument("--p4_langevin_from_n0", action="store_true",
                   help="Start the Langevin warm-start chains at N(0,I) "
                        "(the old behaviour) instead of the D_traj elite "
                        "mean. Only for A/B comparison: N(0,I) puts the "
                        "chain sqrt(d_z) away from the elite basin, which "
                        "is out-of-distribution for the score net.")
    p.add_argument("--p4_langevin_noise_scale", type=float, default=1.0,
                   help="Multiplier on the Langevin noise term. Per-step "
                        "noise is sqrt(2*step)*scale*sqrt(d_z) = 2.26 at "
                        "d_z=256 vs a drift of at most 1.46, so the chain "
                        "is noise-dominated at the default 1.0.")
    # ── Stage fixes (all default to the historical behaviour) ────────────────
    p.add_argument("--p3_pos_weight", type=float, default=0.0,
                   help="Positive-class upweight in the CVAE reconstruction "
                        "loss. 0.0 = off (historical). -1.0 = auto (N-k)/k, "
                        "the class-balancing value (19.0 on lfr k=50, 97.6 on "
                        "email-eu-core k=10). Each target row has only k ones "
                        "out of N, so unweighted BCE is minimised by "
                        "predicting the marginal and ignoring z: measured BCE "
                        "0.19001 vs the input-ignoring base rate H(0.05)="
                        "0.19852, only 4.3% better, and a prior sample "
                        "decoded to F=3.8856 against a best training elite of "
                        "3.4140.")
    p.add_argument("--p35_sigma_embed", type=str, default="raw",
                   choices=["raw", "fourier"],
                   help="How sigma enters ScoreNet. 'raw' (historical) "
                        "appends it as ONE coordinate among d_z+1 inputs, so "
                        "the net cannot modulate its output magnitude by "
                        "sigma: measured ||eps_pred|| was flat at ~7.3 across "
                        "sigma in [0.05,1.0] while the target norm is "
                        "sqrt(d_z)=16. 'fourier' uses sin/cos features of "
                        "log sigma. NOTE: changes the input width, so the "
                        "ScoreNet checkpoint is NOT interchangeable.")
    p.add_argument("--p35_n_fourier", type=int, default=6,
                   help="Number of Fourier frequencies for "
                        "--p35_sigma_embed fourier.")
    p.add_argument("--p35_out_gain", type=float, default=0.01,
                   help="Orthogonal init gain on the ScoreNet output layer. "
                        "The regression target is eps ~ N(0,I), i.e. ~1.0 per "
                        "coordinate, but the historical 0.01 starts the net "
                        "100x below that scale and with lr=3e-4 it never gets "
                        "there (measured ||eps_pred||=7.3 vs 16 required). "
                        "Try 1.0. Separate flag so this can be tested "
                        "independently of --p35_sigma_embed.")
    p.add_argument("--p4_langevin_schedule", type=str, default="const",
                   choices=["const", "ncsn"],
                   help="'const' (historical) anneals sigma linearly with a "
                        "CONSTANT step, so the injected noise per coordinate "
                        "is sigma-independent and the cloud never contracts: "
                        "the chain sat at ||z-mu_elite||=4.0 while at "
                        "sigma=0.05 the net has only ever seen distance "
                        "0.05*sqrt(d_z)=0.8, i.e. 5x outside its training "
                        "support, where the score is meaningless. 'ncsn' uses "
                        "geometric sigma with alpha = rate*sigma^2, so the "
                        "stationary radius tracks sigma*sqrt(d_z) and every "
                        "query stays in support.")
    p.add_argument("--p4_langevin_ncsn_rate", type=float, default=0.2,
                   help="Relaxation rate for --p4_langevin_schedule ncsn. "
                        "Must be < 1 for stability (the historical step_size "
                        "0.01 corresponds to a rate of 0.01/0.05^2 = 4.0, "
                        "which would diverge). step_size is ignored in that "
                        "mode.")
    p.add_argument("--p4_mu_from", type=str, default="proposal",
                   choices=["proposal", "langevin_mean"],
                   help="Where the CEM init centre comes from. 'proposal' "
                        "(historical) uses the D_traj elite mean, so the "
                        "Langevin result reaches CEM ONLY through sigma -- and "
                        "on email-eu-core that sigma had 256/256 dims clamped "
                        "at the floor with a raw value of 0.0053, i.e. it "
                        "carried zero elite information and the search radius "
                        "was decided entirely by the sigma_min constant. "
                        "'langevin_mean' lets the chain move the centre.")
    p.add_argument("--p4_langevin_robust", action="store_true",
                   help="Summarise the Langevin ensemble with median/MAD "
                        "instead of mean/std, excluding chains whose ||z|| "
                        "exceeds 10x the median. mu and sigma are otherwise "
                        "non-robust: measured on lfr (ncsn, 20k-epoch "
                        "ScoreNet, pop=60), 59 chains contracted correctly to "
                        "||z||~8.8 with median ||z-mu_elite||=4.51 (down from "
                        "20.74 under the const schedule) but ONE chain "
                        "reached 8.2e5, which alone moved mu to norm 1.38e4 "
                        "and the per-coordinate sigma to 5.1e3. CEM then drew "
                        "every candidate from a ball of radius 1.05e5, where "
                        "the decoder saturates and all 60 candidates decoded "
                        "to the SAME seed set -- mean==elite==best==3.4840, "
                        "below the D_traj elite 3.5900. Off by default so no "
                        "published number moves.")
    p.add_argument("--p4_langevin_max_norm", type=float, default=0.0,
                   help="Per-chain, per-step divergence guard inside "
                        "langevin_sample: non-finite rows are restored and "
                        "over-long rows are projected back onto the ball of "
                        "this radius, leaving the row count unchanged. 0.0 "
                        "(default) disables it. This stops the runaway at its "
                        "source, whereas --p4_langevin_robust repairs the "
                        "summary after the fact; they are independent and "
                        "complementary. A learned score field is not the "
                        "gradient of a potential, so nothing otherwise bounds "
                        "a single chain. Suggested 48 = 3*sqrt(d_z) at "
                        "d_z=256 (N(0,I) prior norm 16, measured elite-centre "
                        "norm 7.26). If MANY rows get clipped, the schedule "
                        "or --p4_langevin_ncsn_rate is wrong -- the guard is "
                        "not a substitute for a correct field.")
    p.add_argument("--p4_langevin_sigma_start", type=float, default=1.0,
                   help="First sigma of the Langevin anneal (was hard-coded "
                        "1.0). Together with --p4_langevin_sigma_end this is "
                        "the band the chain is allowed to visit.")
    p.add_argument("--p4_langevin_sigma_end", type=float, default=0.05,
                   help="Last sigma of the Langevin anneal (was hard-coded "
                        "0.05). The score field is only useful where it was "
                        "actually fitted: measured on lfr at d_z=256 with 78 "
                        "MC-verified samples and 20000 epochs, the per-bucket "
                        "DSM score (1.000 = predicts zero, i.e. learnt "
                        "nothing) was 0.121 on [0.5,1.0], 0.121 on [0.2,0.5], "
                        "0.567 on [0.05,0.2] and 0.939 on [0.01,0.05]. So the "
                        "default 0.05 ends the chain inside the regime the net "
                        "never learnt. Under schedule=const that wastes 10 of "
                        "60 steps; under ncsn the geometric spacing puts 28 of "
                        "60 steps below sigma=0.2 and shrinks the step to "
                        "0.2*0.05^2 = 5e-4 (20x below the constant 0.01), so "
                        "the chain crawls there -- which is the measured cause "
                        "of the ensemble collapsing toward the data mean and "
                        "the CEM reach falling from 6.2508 (Gaussian proposal) "
                        "to 4.6192. Try 0.2 to keep every step inside the "
                        "learnt band. Note the trade-off: at large sigma the "
                        "score points at the data mean rather than at fine "
                        "structure, so stopping early leaves the chain further "
                        "from the data. More epochs do NOT fix the small-sigma "
                        "end (the bucket wandered 0.893/0.859/0.949/0.978/"
                        "0.939 across 4k-20k epochs); 78 points span at most a "
                        "77-dim affine subspace of 256, so it is a "
                        "sample-count limit. Raise the sample count with "
                        "--p2_perturb_sampling / --p2_crossover instead.")
    p.add_argument("--p4_langevin_seed", type=int, default=0,
                   help="Seed for the Langevin warm-start (was unseeded, "
                        "making Phase 4 results irreproducible).")
    p.add_argument("--no_score_guidance", action="store_true",
                   help="Train ScoreNet but do NOT use hybrid reward in REINFORCE")
    p.add_argument("--gaussian_proposal_topk", type=int, default=20,
                   help="Top-K D_traj samples used to build Gaussian proposal "
                        "for CEM init centre (default 20)")
    p.add_argument("--p3a_cover_decode", action="store_true",
                   help="[diagnostic, default OFF] Decode the SAME latents "
                        "with cost-aware cheapest-first cover and log "
                        "decoder / nCov / budget / |S| / F(S) next to the "
                        "current global top-k decoder. Eval-only: does not "
                        "touch checkpoints, D_traj, RNG, CEM or RL. NOTE: it "
                        "DOES add to the F_evals/mc_sims budget counters, "
                        "under its own phase label.")
    p.add_argument("--p3a_cover_decode_n", type=int, default=0,
                   help="Extra D_traj elite latents to probe beyond "
                        "mu_proposal (default 0 = mu_proposal only, 2 MC "
                        "evals). Each extra latent costs 2 more evals.")
    p.add_argument("--p4_decode_auto", action="store_true",
                   help="Turn the --p3a_cover_decode diagnostic into a "
                        "DECISION: after Phase 3.5, set --p4_decode to "
                        "argmax{topk, cover} of the F just measured, then "
                        "run Phase 4 with it in the SAME run. Implies "
                        "--p3a_cover_decode. Measured, not assumed: on "
                        "lastfm k=50 topk gave F=1.0460 but cover ~2.0100 "
                        "(L_k=2), while on email topk wins -- no fixed rule "
                        "is right for every graph. Conflicts with "
                        "--p4_decode alloc (gate only ranks topk vs cover, "
                        "so it would silently discard lam): that raises. "
                        "The chosen rule lands in arm_config.p4_cem_decode "
                        "and the full comparison in arm_config.decode_gate.")
    p.add_argument("--p4_decode_auto_margin", type=float, default=0.02,
                   help="|F_cover - F_topk| below this counts as a "
                        "statistical tie and 'cover' wins, because cover has "
                        "a deterministic floor F >= L_k (certificate) while "
                        "top-k has no guarantee. 0.02 is the same threshold "
                        "compare_decode_alloc.py:705 uses.")
    p.add_argument("--p4_decode_auto_seed", type=int, default=0,
                   help="MC seed for the gate measurement; 0 = global_seed + "
                        "7919. Must NOT equal global_seed: the final F(S) is "
                        "evaluated at global_seed (train_gim.py:2291-2304), "
                        "so selecting the rule on the same noise realisation "
                        "would push winner's curse straight into the reported "
                        "number.")
    p.add_argument("--p4_decode_auto_mc", type=int, default=0,
                   help="MC sims per gate measurement; 0 = --eval_sims "
                        "(10000). Cost = 2*(1+--p3a_cover_decode_n) evals at "
                        "this T. Do NOT drop it to 500 without widening "
                        "--p4_decode_auto_margin: at T=500 and F~2 the sem is "
                        "0.02-0.05, i.e. at or above the 0.02 margin, so the "
                        "gate would be picking on noise.")
    # Inference upgrades (Tier 1)
    p.add_argument("--inf_n_samples", type=int, default=200,
                   help="Number of inference candidates (default 200; try 500 for Facebook)")
    p.add_argument("--inf_swap_two_hop", action="store_true",
                   help="Extend greedy swap to 2-hop neighbours after 1-hop converges")
    p.add_argument("--inf_multi_polish", action="store_true",
                   help="Apply greedy swap to top-K candidates and pick the best")
    p.add_argument("--inf_no_polish", action="store_true",
                   help="Skip ALL swap-polish in CVAE path; eval raw best CVAE sample (pure Phase 3.5 output)")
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
    #
    # --resume was declared as action="store_true" WITH default=True, which
    # makes it permanently True: there was no way to re-run a phase whose
    # checkpoint existed short of deleting the file by hand.  That silently
    # voided an A/B comparison of Phase 4 -- both arms printed "[Skip P4] CEM
    # result loaded" and reported the same number from the same stale
    # checkpoint.  --no_resume now turns it off; the default is unchanged.
    p.add_argument("--resume", action="store_true", default=True,
                   help="Auto-skip any phase whose checkpoint already exists (default: True)")
    p.add_argument("--no_resume", dest="resume", action="store_false",
                   help="Do NOT auto-skip phases that have checkpoints. Phases "
                        "are then run unless their own --skip_pN flag is given, "
                        "so '--no_resume --skip_p1 --skip_p2 --skip_p3 "
                        "--skip_p35' re-runs Phase 4 only.")
    p.add_argument("--skip_p1", action="store_true", help="Skip Phase 1 (load h_v checkpoint)")
    p.add_argument("--skip_p2", action="store_true", help="Skip Phase 2 (load D_traj checkpoint)")
    p.add_argument("--skip_p3", action="store_true", help="Skip Phase 3 (load CVAE checkpoint)")
    p.add_argument("--skip_p35", action="store_true", help="Skip Phase 3.5 (load ScoreNet checkpoint)")
    p.add_argument("--skip_p4", action="store_true", help="Skip Phase 4 (load policy/CEM checkpoint)")
    p.add_argument("--flat_ckpt", action="store_true",
                   help="Use flat checkpoint_dir layout (legacy). By default, checkpoints "
                        "are saved under {checkpoint_dir}/seed{seed}/ so multiple --seed runs "
                        "do not overwrite each other (end-to-end per-seed reproducibility).")
    args = p.parse_args()

    # ── alpha ────────────────────────────────────────────────────────────────
    # The NotImplementedError guard that used to stand here (refusing any
    # --alpha != 0.5 because alpha did not reach full_evaluate / rl_policy /
    # phase1_representation) is gone: alpha is now resolved at the single MC
    # funnel utils.evaluation._run_mc_full via resolve_alpha(), and set once
    # per run by set_active_alpha() in main() / main_inference_only() below.
    # Validation of the value itself lives in set_active_alpha.

    # Auto-namespace checkpoint_dir by seed so runs with different --seed do NOT
    # overwrite each other's Phase 1--4 artefacts (h_v, cvae, score_net, cem_result,
    # d_traj, mc_cache, rl_policy, ...). Opt-out via --flat_ckpt for the legacy layout.
    _ckpt_dir = args.checkpoint_dir if args.flat_ckpt else os.path.join(
        args.checkpoint_dir, f"seed{args.seed}"
    )
    os.makedirs(_ckpt_dir, exist_ok=True)
    if not args.flat_ckpt:
        print(f"[Config] Per-seed checkpoint directory: {_ckpt_dir}")

    return GIMConfig(
        dataset=args.dataset,
        data_root=args.data_root,
        k=args.k,
        alpha=args.alpha,
        device=args.device,
        checkpoint_dir=_ckpt_dir,
        results_dir=args.results_dir,
        p1_epochs=args.p1_epochs,
        p3_iters=args.p3_iters,
        p4_episodes=args.p4_episodes,
        p1_degree_proxy=args.degree_proxy,
        p1_label=args.p1_label,
        p1_feat_community=args.p1_feat_community,
        p1_feat_hist=args.p1_feat_hist,
        p1_only=args.p1_only,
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
        p2_alloc_init=args.p2_alloc_init,
        p2_alloc_n=args.p2_alloc_n,
        p2_transfer_neighbors=args.p2_transfer_neighbors,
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
        p4_cem_sigma_min=args.p4_cem_sigma_min,
        p4_cem_reach=list(args.p4_cem_reach or []),
        p4_cem_reach_norm=args.p4_cem_reach_norm,
        p4_cem_reach_auto=args.p4_cem_reach_auto,
        p4_cem_reach_auto_target=args.p4_cem_reach_auto_target,
        p4_cem_reach_auto_lo=args.p4_cem_reach_auto_lo,
        p4_cem_reach_auto_hi=args.p4_cem_reach_auto_hi,
        p4_cem_reach_auto_steps=args.p4_cem_reach_auto_steps,
        p4_cem_reach_auto_pop=args.p4_cem_reach_auto_pop,
        p4_cem_reach_auto_norm=args.p4_cem_reach_auto_norm,
        p4_cem_reach_auto_min_span=args.p4_cem_reach_auto_min_span,
        p4_cem_elite_score=args.p4_cem_elite_score,
        p4_cem_elite_mix=args.p4_cem_elite_mix,
        p4_cem_decode=args.p4_cem_decode,
        p4_cem_alloc_lam=args.p4_cem_alloc_lam,
        p4_cem_patience=args.p4_cem_patience,
        p4_cem_patience_tol=args.p4_cem_patience_tol,
        p4_cem_patience_any=args.p4_cem_patience_any,
        p4_mu_centre=args.p4_mu_centre,
        p3_latent_dim=args.p3_latent_dim,
        p3_hidden=args.p3_hidden,
        p3_gamma=args.p3_gamma,
        p3_lambda_vp=args.p3_lambda_vp,
        inf_n_samples=args.inf_n_samples,
        inf_swap_two_hop=args.inf_swap_two_hop,
        inf_multi_polish=args.inf_multi_polish,
        inf_no_polish=args.inf_no_polish,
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
        p4_langevin_from_proposal=not args.p4_langevin_from_n0,
        p4_langevin_noise_scale=args.p4_langevin_noise_scale,
        p4_langevin_seed=args.p4_langevin_seed,
        p3_pos_weight=args.p3_pos_weight,
        p35_sigma_embed=args.p35_sigma_embed,
        p35_n_fourier=args.p35_n_fourier,
        p35_out_gain=args.p35_out_gain,
        p4_langevin_schedule=args.p4_langevin_schedule,
        p4_langevin_ncsn_rate=args.p4_langevin_ncsn_rate,
        p4_mu_from=args.p4_mu_from,
        p4_langevin_robust=args.p4_langevin_robust,
        p4_langevin_max_norm=args.p4_langevin_max_norm,
        p4_langevin_sigma_start=args.p4_langevin_sigma_start,
        p4_langevin_sigma_end=args.p4_langevin_sigma_end,
        score_use_guidance=not args.no_score_guidance,
        gaussian_proposal_topk=args.gaussian_proposal_topk,
        # --p4_decode_auto MUST imply p3a_cover_decode: that block is the only
        # source of numbers for the gate.  Leaving it to the user to set both would
        # mean that forgetting one gives a run that ABORTS after paying the full cost
        # of Phase 1-3.5 -- i.e. hours lost to report one CLI mistake.
        p3a_cover_decode=(args.p3a_cover_decode or args.p4_decode_auto),
        p3a_cover_decode_n=args.p3a_cover_decode_n,
        p4_decode_auto=args.p4_decode_auto,
        p4_decode_auto_margin=args.p4_decode_auto_margin,
        p4_decode_auto_seed=args.p4_decode_auto_seed,
        p4_decode_auto_mc=args.p4_decode_auto_mc,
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

    # Budget accounting for the inference-only route too.  Note the totals here
    # cover *inference alone* — the training budget sits in the full run's JSON.
    _ctr.reset()
    _ctr.set_phase("Inference")

    # Same contract as main(): alpha fixed for the whole process, before any
    # evaluation or CVAE decode.  See utils.evaluation.set_active_alpha.
    from utils.evaluation import set_active_alpha as _set_active_alpha
    _set_active_alpha(cfg.alpha)

    print(f"\n{'='*60}")
    print(f"  G_IM Inference Only — dataset={cfg.dataset}, k={cfg.k}  "
          f"alpha={cfg.alpha}")
    print(f"  device={dev}")
    print(f"{'='*60}")

    graph = load_graph(cfg.dataset, root=cfg.data_root)
    print_graph_stats(graph)
    communities = detect_communities(graph, dataset_name=cfg.dataset, data_root=cfg.data_root)

    # ── Load h_v ─────────────────────────────────────────────────────────
    h_v_path = os.path.join(
        cfg.checkpoint_dir, f"h_v_{cfg.dataset}{_p1_alpha_tag(cfg)}.pt")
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
                    score_net = ScoreNet(
                        latent_dim=_sc["latent_dim"],
                        hidden_dim=_sc["hidden_dim"],
                        n_layers=_sc["n_layers"],
                        sigma_embed=_sc.get("sigma_embed", "raw"),
                        n_fourier=_sc.get("n_fourier", 6),
                        out_gain=_sc.get("out_gain", 0.01),
                    ).to(dev)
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

    _io_budget_table = _ctr.format_table()
    if _io_budget_table:
        print(f"\n{_io_budget_table}")

    import json
    metrics["elapsed_s"]    = elapsed
    metrics["run_budget"]   = _ctr.snapshot()
    metrics["code_version"] = _ctr.code_version()
    metrics["cmdline"]      = " ".join(sys.argv)
    # Same reason as in main(): the file must state which alpha produced it.
    metrics["alpha"]        = float(cfg.alpha)
    metrics["default_prob"] = float(cfg.default_prob)
    result_path = os.path.join(cfg.results_dir, f"gim_{cfg.dataset}_k{cfg.k}{_alpha_tag(cfg)}_seed{cfg.global_seed}_inf.json")
    os.makedirs(cfg.results_dir, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Saved] {result_path}")


if __name__ == "__main__":
    # Before anything prints: see _install_ascii_stdout above.
    _install_ascii_stdout()
    cfg = parse_args()
    # Check if --inference_only was passed (not stored in GIMConfig, read from sys.argv)
    import sys as _sys
    if "--inference_only" in _sys.argv:
        main_inference_only(cfg)
    else:
        main(cfg)
