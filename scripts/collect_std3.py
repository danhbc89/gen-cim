#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregate results across several arms x several datasets x 3 seeds -> mean+-std of F(S) and time.

WHY THIS FILE EXISTS
--------------------
Table 3 and Table 4 of the paper report mean+-std over 3 runs (seeds 42/43/44).
Until now those numbers were merged by hand from the logs, and that has already
produced a real error: the current Table 3 mixes seed 42 run at n_loops=2 with
seeds 43/44 run at n_loops=0 on facebook and ca-hepth, so what was called
"run-to-run std" on those two datasets is really the difference between two
CONFIGURATIONS.  This file reads each results json directly, so the numbers
entering the table no longer pass through human hands.

THREE TRAPS HANDLED (do not remove any of them when editing this file)
----------------------------------------------------------------------
(1) TRAINING TIME = sum(phase_times_s.values()), NOT elapsed_total_s.
    train_gim.py:3525 defines _t_training_sum as exactly the sum of the phase
    times, and Table 4 separates Training from Inference.  elapsed_total_s
    (:3555) is training + inference, so using it for the Training column would
    add things up twice.

(2) A CACHED PHASE INHERITS ITS TIME FROM THE PREVIOUS RUN.
    train_gim.py:3569-3575: any phase that ran for < 2.0s has its json value
    OVERWRITTEN with the old value read from the earlier result file, so that
    the json always reflects the real compute cost.
    Consequence: for the -Phase4Only / -P2Only / -P3Only arms (which use
    --skip_p1 ... --skip_p35), t_train is NOT the arm's own measurement but an
    inherited number.  The script detects this by reading metrics["cmdline"]
    (:3588) and reports [INHERITED] -- reporting the t_train of these arms as a
    fresh measurement would be wrong.

(3) cover-initialised runs => BARRED FROM THE REPORTED TABLES.
    A run whose Phase-2 pool was seeded with a cheapest-first cover solution
    cannot be compared against that same construction, so its number must not
    enter a reported table.  The script reports [COVER_INIT] and, under
    --strict, exits non-zero.

FOUR TIME COLUMNS -- mixing them up gives wrong numbers
-------------------------------------------------------
    t_train      sum(phase_times_s) EXCLUDING "Inference"   <- Training column, Table 4
    t_inf_tot    phase_times_s["Inference"]                 <- Inference column, Table 4
    t_inf_win    elapsed_s / inference_elapsed_s            <- the WINNING path ONLY
    t_total      elapsed_total_s                            <- training + inference

The crucial subtlety: "Inference" IS A KEY of phase_times_s (train_gim.py:3503),
so sum(phase_times_s) is the TOTAL, not the training -- see the docstring of
training_seconds().  And because that key exists, the whole _t_inf (:3452) is
already in the json; there is no need to infer it as the difference
elapsed_total_s - sum(...) as the previous version of this file did (that
subtraction gives ~0, because the sum already includes Inference).

t_inf_win is different: it is only the time of the WINNING path
(:2662 -> :3554), smaller than t_inf_tot because it does not count scoring the
candidate paths that were rejected.

Cross-check against the paper: Table 4 reports Inference for email-eu-core as
66+-11, and phase_times_s["Inference"] in an email-eu-core results json is
65.49 => the Inference column of Table 4 is t_inf_tot.

ARM_CONFIG DRIFT -- why it must be checked before taking the mean
-----------------------------------------------------------------
mean+-std over 3 seeds only means something when the three runs are the SAME
ARM.  If one seed ran with a switch changed (for example inf_n_samples,
p4_cem_sigma_min, n_hephaestus_loops), the std obtained comes from the
configuration difference rather than from seed noise -- exactly the error that
happened with facebook/ca-hepth.  The script compares metrics["arm_config"]
(:3589) across seeds and prints every key that differs.  global_seed and the
fields named after the seed are ignored because they MUST differ.

STD IS THE SAMPLE STD (ddof=1)
------------------------------
Cross-check: ca-hepth in the paper is 19.1519/19.0039/19.0039 -> std 0.08545,
and the paper prints +-0.085.  So the paper uses the sample std, i.e.
statistics.stdev, not pstdev.  Kept as is.

STDLIB ONLY
-----------
Does not import torch / networkx / graph_utils.  Runs on any checkout, with no
venv needed -- unlike cem_reeval.py, which needs torch.

EXAMPLES
--------
    python -u -X utf8 scripts/collect_std3.py --root experiments

    python -u -X utf8 scripts/collect_std3.py --root experiments \
        --dirs results_STD3_L0_topk results_STD3_L2_topk \
        --seeds 42,43,44 --out std3.csv --latex
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

# Result file naming convention
#   f"gim_{dataset}_k{k}{_alpha_tag(cfg)}_seed{global_seed}.json"
# _alpha_tag returns "" at alpha=0.5 (:556, :200), so the alpha group is optional.
FNAME_RE = re.compile(
    r"^gim_(?P<ds>.+?)_k(?P<k>\d+)(?P<atag>_alpha[0-9A-Za-z.]+)?_seed(?P<seed>\d+)\.json$"
)

# The five default arms, by directory name as written on disk.
DEFAULT_DIRS = [
    "results_STD3_L0_topk",
    "results_STD3_L2_topk",
    "results_STD3_L0_topk_nosc",
    "results_STD3_L0_topk_p2only",
    "results_STD3_L0_topk_p3only",
]

# Dataset order as in Table 3, so the output matches the table order.
TABLE3_ORDER = ["email-eu-core", "facebook", "ca-grqc", "ca-hepth", "lastfm", "epinions"]

# arm_config keys that are ALLOWED to differ between seeds (they MUST differ).
DRIFT_IGNORE = {"global_seed", "seed", "eval_seed", "mc_seed"}

# A --skip_* flag in the cmdline => that phase was cached => t_train inherited.
SKIP_FLAGS = {
    "--skip_p1": "P1",
    "--skip_p2": "P2",
    "--skip_p3": "P3",
    "--skip_p35": "P3.5",
    "--skip_p4": "P4",
}

# The "Inference" key in phase_times_s.  It must be excluded when
# computing training time, and read directly when the whole inference phase is needed.
INFERENCE_KEY = "Inference"

# The paper states that the CV of F(S) never exceeds 0.5% on any dataset,
# so a run above that threshold has to be noticed.
CV_CLAIM_PCT = 0.5


# ──────────────────────────────────────────────────────────────────────────────
# Read one result file
# ──────────────────────────────────────────────────────────────────────────────
def load_run(path: str) -> Optional[Dict[str, Any]]:
    """Read one results json.  Returns None when the file is bad, with a warning on stderr.

    A corrupt json file must NOT be silently turned into "no data" -- there is
    precedent: baselines_email-eu-core_k10_seed42.json was corrupt at
    char 17800 and nobody knew.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
    except json.JSONDecodeError as e:
        print(f"  [JSON LOI] {path}: {e}", file=sys.stderr)
        return None
    except OSError as e:
        print(f"  [DOC LOI]  {path}: {e}", file=sys.stderr)
        return None
    if not isinstance(d, dict) or "F_score" not in d:
        print(f"  [BO QUA]   {path}: thieu key 'F_score'", file=sys.stderr)
        return None
    return d


def training_seconds(d: Dict[str, Any]) -> Optional[float]:
    """Training = sum of phase_times_s EXCLUDING the key "Inference".

    THIS IS THE EASIEST PLACE TO GO WRONG IN THE WHOLE FILE.  train_gim.py:3503
    writes
        _phase_times["Inference"] = _t_inf
    so "Inference" IS A KEY of phase_times_s.  Hence :3525
        _t_training_sum = sum(t for t, _ in _print_phase_times.values())
    adds Inference IN TOO, and :3532 prints it with the label 'Total (training)'.
    That label is wrong: the number is the TOTAL, not the training.

    Using the raw sum() as the Training column of Table 4 would count inference
    time TWICE -- once in the Training column, once in the Inference column.
    On email-eu-core that is 65/12540 = 0.5%, which changes no conclusion, but
    where it can be separated it should be.
    """
    pt = d.get("phase_times_s")
    if not isinstance(pt, dict) or not pt:
        return None
    vals = [v for k, v in pt.items()
            if k != INFERENCE_KEY and isinstance(v, (int, float))]
    return float(sum(vals)) if vals else None


def total_seconds(d: Dict[str, Any]) -> Optional[float]:
    """elapsed_total_s = training + inference (train_gim.py:3555), doc truc tiep."""
    v = d.get("elapsed_total_s")
    return float(v) if isinstance(v, (int, float)) else None


def inference_total_seconds(d: Dict[str, Any]) -> Optional[float]:
    """WHOLE inference phase = phase_times_s["Inference"] (train_gim.py:3503).

    This is exactly _t_inf (:3452): the whole inference phase, including the
    scoring of EVERY candidate path and not only the winning one.  This file
    used to infer it as the difference elapsed_total_s - sum(phase_times_s);
    that subtraction is WRONG, because sum() already contains Inference so the
    difference comes out ~0.  Reading the key directly is correct.

    Different from t_inf_win = elapsed_s (:3554) = inference_elapsed_s (:2662),
    which is only the time of the WINNING path.

    Cross-check against the paper: Table 4 reports Inference for email-eu-core
    as 66+-11, and this key in an email-eu-core results json is 65.49 -- so the
    Inference column of Table 4 is THIS number, not elapsed_s.
    """
    pt = d.get("phase_times_s")
    if not isinstance(pt, dict):
        return None
    v = pt.get(INFERENCE_KEY)
    return float(v) if isinstance(v, (int, float)) else None


def inherited_phases(d: Dict[str, Any]) -> List[str]:
    """Which phases have a time inherited from a previous run, inferred from cmdline.

    See trap (2) in the module docstring.  Reads cmdline rather than
    phase_times_s, because an inherited phase in the json holds a LARGE value
    (from the old run), so it cannot be told apart from a real measurement by
    value alone.
    """
    cmd = d.get("cmdline") or ""
    return [name for flag, name in SKIP_FLAGS.items() if flag in cmd]


def has_cover_init(d: Dict[str, Any]) -> bool:
    """True if this run was cover-initialised, i.e. barred from the tables."""
    ac = d.get("arm_config") or {}
    if ac.get("cover_init") is True:
        return True
    # Fallback for older JSON without the key: read p2_extra_init directly.
    extra = ac.get("p2_extra_init") or []
    if isinstance(extra, (list, tuple)):
        return any(str(x).lower() == "cover" for x in extra)
    return False


# ──────────────────────────────────────────────────────────────────────────────
# Statistics
# ──────────────────────────────────────────────────────────────────────────────
def mean_std(xs: List[float]) -> Tuple[Optional[float], Optional[float]]:
    """mean va std MAU (ddof=1).  std = None khi n < 2."""
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    if not xs:
        return None, None
    m = statistics.fmean(xs)
    sd = statistics.stdev(xs) if len(xs) >= 2 else None
    return m, sd


def fmt(m: Optional[float], sd: Optional[float], nd: int = 4) -> str:
    if m is None:
        return "n/a"
    if sd is None:
        return f"{m:.{nd}f} (n=1)"
    return f"{m:.{nd}f}+-{sd:.{nd}f}"


def arm_drift(runs: Dict[int, Dict[str, Any]]) -> List[str]:
    """Which keys of arm_config differ between seeds.  Empty = the three runs are the same arm."""
    cfgs = {s: (d.get("arm_config") or {}) for s, d in runs.items()}
    cfgs = {s: c for s, c in cfgs.items() if c}
    if len(cfgs) < 2:
        return []
    keys = set()
    for c in cfgs.values():
        keys |= set(c.keys())
    out = []
    for k in sorted(keys - DRIFT_IGNORE):
        # json.dumps gives a stable comparison even for nested list/dict.
        vals = {json.dumps(c.get(k), sort_keys=True, default=str) for c in cfgs.values()}
        if len(vals) > 1:
            shown = " | ".join(f"seed{s}={json.dumps(c.get(k), default=str)}"
                               for s, c in sorted(cfgs.items()))
            out.append(f"{k}: {shown}")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Collect one arm (one directory)
# ──────────────────────────────────────────────────────────────────────────────
def scan_dir(dpath: str, seeds: List[int], only_ds: Optional[List[str]],
             alpha_tag: Optional[str]) -> Dict[Tuple[str, int], Dict[int, Dict[str, Any]]]:
    """Return {(dataset, k): {seed: metrics}} for one results directory."""
    found: Dict[Tuple[str, int], Dict[int, Dict[str, Any]]] = {}
    if not os.path.isdir(dpath):
        return found
    for fn in sorted(os.listdir(dpath)):
        m = FNAME_RE.match(fn)
        if not m:
            continue
        ds, k, seed = m["ds"], int(m["k"]), int(m["seed"])
        atag = m["atag"] or ""
        if alpha_tag is not None and atag != alpha_tag:
            continue
        if seed not in seeds:
            continue
        if only_ds and ds not in only_ds:
            continue
        d = load_run(os.path.join(dpath, fn))
        if d is None:
            continue
        found.setdefault((ds, k), {})[seed] = d
    return found


def ds_sort_key(ds: str) -> Tuple[int, str]:
    low = ds.lower()
    return (TABLE3_ORDER.index(low), "") if low in TABLE3_ORDER else (len(TABLE3_ORDER), low)


# ──────────────────────────────────────────────────────────────────────────────
def main() -> int:
    p = argparse.ArgumentParser(
        description="Tong hop results_STD3_* -> mean+-std cho F(S), t_train, t_inf.")
    p.add_argument("--root", default="experiments",
                   help="Thu muc chua cac results_*.  Mac dinh 'experiments'.")
    p.add_argument("--dirs", nargs="*", default=None,
                   help=f"Ten cac thu muc arm.  Mac dinh 5 arm: {', '.join(DEFAULT_DIRS)}")
    p.add_argument("--all-dirs", action="store_true",
                   help="Quet moi thu muc results_* trong --root thay vi danh sach tren.")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--datasets", nargs="*", default=None,
                   help="Chi lay nhung dataset nay.  Mac dinh: tat ca tim duoc.")
    p.add_argument("--alpha-tag", default=None,
                   help="Chi lay file co hau to alpha nay ('' = alpha mac dinh 0.5). "
                        "Bo qua = khong loc.")
    p.add_argument("--time-field", default="elapsed_s",
                   choices=["elapsed_s", "inference_elapsed_s"],
                   help="Truong thoi gian inference.  Ca hai deu la thoi gian cua "
                        "DUONG THANG (winning path) chu khong phai toan bo loi goi "
                        "inference: elapsed_s (:3554) = inference_elapsed_s (:2662) "
                        "voi fallback sang _t_inf.  Toan bo _t_inf khong duoc luu "
                        "rieng vao json.")
    p.add_argument("--nd", type=int, default=4, help="So chu so thap phan cho F(S).")
    p.add_argument("--out", default="", help="Ghi CSV ra duong dan nay.")
    p.add_argument("--out-json", default="", help="Ghi JSON day du ra duong dan nay.")
    p.add_argument("--latex", action="store_true",
                   help="In them dong LaTeX dang mean{\\tiny$\\pm$std} cho Table 3/4.")
    p.add_argument("--strict", action="store_true",
                   help="Exit non-zero on arm drift, a cover-initialised run, or a missing seed.")
    a = p.parse_args()

    seeds = [int(s) for s in a.seeds.replace(";", ",").split(",") if s.strip()]
    if not seeds:
        raise SystemExit("[ABORT] --seeds rong.")

    if a.all_dirs:
        if not os.path.isdir(a.root):
            raise SystemExit(f"[ABORT] khong co thu muc --root: {a.root}")
        dirs = sorted(d for d in os.listdir(a.root)
                      if d.startswith("results_") and os.path.isdir(os.path.join(a.root, d)))
    else:
        dirs = a.dirs if a.dirs else list(DEFAULT_DIRS)

    only_ds = [d.lower() for d in a.datasets] if a.datasets else None

    print("=" * 125)
    print(f"  TONG HOP results  root={a.root}  seeds={seeds}  t_inf field={a.time_field}")
    print(f"  std = std MAU (ddof=1)")
    print(f"  t_train   = sum(phase_times_s) TRU key 'Inference'   -> cot Training, Table 4")
    print(f"  t_inf_tot = phase_times_s['Inference'] (:3503)        -> cot Inference, Table 4")
    print(f"  t_inf_win = {a.time_field} -- thuong =0 khi --inf_skip_swap, KHONG dung")
    print("=" * 125)

    rows: List[Dict[str, Any]] = []
    n_problem = 0
    n_missing = 0

    for dname in dirs:
        dpath = os.path.join(a.root, dname)
        found = scan_dir(dpath, seeds, only_ds, a.alpha_tag)

        print("")
        print("-" * 125)
        if not os.path.isdir(dpath):
            print(f"  {dname}   [KHONG CO THU MUC] {dpath}")
            continue
        if not found:
            print(f"  {dname}   [TRONG] khong co file gim_*_seed* nao khop")
            continue
        print(f"  {dname}")
        print("-" * 125)
        print(f"  {'dataset':<16} {'k':>3} {'n':>2}  {'F(S)':>22}  "
              f"{'t_train [s]':>14}  {'t_inf_tot [s]':>14}  "
              f"{'t_inf_win [s]':>14}  {'t_total [s]':>14}  {'CV%':>6}")

        for (ds, k) in sorted(found.keys(), key=lambda t: (ds_sort_key(t[0]), t[1])):
            runs = found[(ds, k)]
            got = sorted(runs.keys())

            fs = [float(runs[s]["F_score"]) for s in got]
            tt = [training_seconds(runs[s]) for s in got]
            ti = [runs[s].get(a.time_field) for s in got]
            ti = [float(x) if isinstance(x, (int, float)) else None for x in ti]
            tot = [total_seconds(runs[s]) for s in got]
            itot = [inference_total_seconds(runs[s]) for s in got]

            fm, fsd = mean_std(fs)
            tm, tsd = mean_std([x for x in tt if x is not None])
            im, isd = mean_std([x for x in ti if x is not None])
            qm, qsd = mean_std([x for x in itot if x is not None])
            om, osd = mean_std([x for x in tot if x is not None])
            cv = (fsd / fm * 100.0) if (fm and fsd and fm != 0) else None

            print(f"  {ds:<16} {k:>3} {len(got):>2}  {fmt(fm, fsd, a.nd):>22}  "
                  f"{fmt(tm, tsd, 0):>14}  {fmt(qm, qsd, 1):>14}  "
                  f"{fmt(im, isd, 1):>14}  {fmt(om, osd, 0):>14}  "
                  f"{(f'{cv:.3f}' if cv is not None else 'n/a'):>6}")

            # -- warnings -----------------------------------------------------
            flags: List[str] = []

            miss = [s for s in seeds if s not in runs]
            if miss:
                flags.append(f"[THIEU SEED] {miss}")
                n_missing += 1

            drift = arm_drift(runs)
            if drift:
                flags.append("[ARM DRIFT] mean+-std qua cac seed KHONG hop le khi "
                             "arm lech nhau:")
                flags += [f"    - {x}" for x in drift]

            cov = [s for s in got if has_cover_init(runs[s])]
            if cov:
                flags.append(f"[COVER_INIT] seed {cov}: cover-initialised run "
                             f"=> must not enter a reported table")

            inh = {s: inherited_phases(runs[s]) for s in got}
            inh = {s: v for s, v in inh.items() if v}
            if inh:
                flags.append("[INHERITED t_train] phase bi skip => thoi gian ke thua "
                             "tu run truoc (train_gim.py:3569-3575), KHONG phai phep "
                             "do cua arm nay:")
                flags += [f"    - seed{s}: {', '.join(v)}" for s, v in sorted(inh.items())]

            neg = [s for s in got if inference_total_seconds(runs[s]) is None]
            if neg:
                flags.append(f"[THIEU key 'Inference'] seed {neg}: phase_times_s "
                             f"khong co key 'Inference' (json cu, truoc "
                             f"train_gim.py:3503) => dung t_inf_win cho arm nay")

            if ti and all(x == 0.0 for x in ti):
                flags.append(f"[t_inf_win TOAN 0] '{a.time_field}' = 0.0 o moi seed.  "
                             f"--inf_skip_swap di vao nhanh nhanh (:2331-2343) nen "
                             f"_winner_time khong duoc gan, va :3464 .get(...) tra "
                             f"0.0 thay vi roi ve _t_inf vi KEY CO TON TAI.  Dung "
                             f"t_inf_tot cho cot Inference cua Table 4.")

            winners = {s: runs[s].get("inference_method") for s in got}
            fams = {s: re.sub(r"_\d+$", "", str(w)) for s, w in winners.items()}
            _show = ", ".join(f"seed{s}={w}" for s, w in sorted(winners.items()))
            if len(set(fams.values())) > 1:
                # Different FAMILY (dtraj / cem / cvae) => the mean mixes mechanisms.
                flags.append(f"[WINNER KHAC HO] duong thang khong cung co che: {_show}")
            elif len(set(winners.values())) > 1:
                # Same family, different candidate index (dtraj_direct_1 vs _3) => benign.
                flags.append(f"[winner khac chi so] cung ho "
                             f"'{sorted(set(fams.values()))[0]}', khac ung vien: {_show}")

            es = {s: runs[s].get("eval_sims") for s in got}
            if len(set(es.values())) > 1:
                flags.append(f"[eval_sims KHAC NHAU] {es} -- F khong cung estimator")

            if cv is not None and cv > CV_CLAIM_PCT:
                flags.append(f"[CV > {CV_CLAIM_PCT}%] CV={cv:.3f}% vuot nguong paper "
                             f"tuyen bo o tex:961 va tex:1238")

            for ln in flags:
                print(f"      {ln}")
            if any(f.startswith(("[ARM DRIFT]", "[COVER_INIT]")) for f in flags):
                n_problem += 1

            rows.append({
                "arm_dir": dname, "dataset": ds, "k": k,
                "n_seeds": len(got), "seeds_found": ",".join(str(s) for s in got),
                "F_mean": fm, "F_std": fsd, "F_cv_pct": cv,
                "F_per_seed": {str(s): float(runs[s]["F_score"]) for s in got},
                "t_train_mean": tm, "t_train_std": tsd,
                "t_train_per_seed": {str(s): training_seconds(runs[s]) for s in got},
                "t_inf_mean": im, "t_inf_std": isd,
                "t_inf_total_mean": qm, "t_inf_total_std": qsd,
                "t_inf_total_per_seed": {str(s): inference_total_seconds(runs[s])
                                         for s in got},
                "t_total_mean": om, "t_total_std": osd,
                "t_total_per_seed": {str(s): total_seconds(runs[s]) for s in got},
                "t_inf_total_unmeasurable_seeds": neg,
                "t_inf_field": a.time_field,
                "t_inf_per_seed": {str(s): (float(runs[s][a.time_field])
                                            if isinstance(runs[s].get(a.time_field), (int, float))
                                            else None) for s in got},
                "winners": {str(s): winners[s] for s in got},
                "missing_seeds": miss,
                "arm_drift": drift,
                "cover_init_seeds": cov,
                "inherited_phases": {str(s): v for s, v in inh.items()},
            })

    # -- LaTeX row ----------------------------------------------------------
    if a.latex and rows:
        print("")
        print("=" * 125)
        print("  DONG LaTeX (mean{\\tiny$\\pm$std}) -- kiem lai so chu so truoc khi dan")
        print("=" * 125)
        for dname in dirs:
            rs = [r for r in rows if r["arm_dir"] == dname]
            if not rs:
                continue
            rs.sort(key=lambda r: (ds_sort_key(r["dataset"]), r["k"]))

            def cell(v: Optional[float], sd: Optional[float], nd: int) -> str:
                if v is None:
                    return "---"
                if sd is None:
                    return f"{v:.{nd}f}"
                return f"{v:.{nd}f}\\,{{\\tiny$\\pm${sd:.{nd}f}}}"

            print(f"\n  % {dname}  ({', '.join(r['dataset'] for r in rs)})")
            print("  % F(S) -- Table 3")
            print("  & " + " & ".join(cell(r["F_mean"], r["F_std"], a.nd) for r in rs) + r" \\")
            print("  % Training [s] -- Table 4")
            print("  & " + " & ".join(cell(r["t_train_mean"], r["t_train_std"], 0)
                                      for r in rs) + r" \\")
            print("  % Inference [s] -- Table 4   (= phase_times_s['Inference'])")
            print("  & " + " & ".join(cell(r["t_inf_total_mean"], r["t_inf_total_std"], 0)
                                      for r in rs) + r" \\")
            print("  % t_inf_win (duong thang) -- =0 khi --inf_skip_swap, KHONG dung cho bang")
            print("  & " + " & ".join(cell(r["t_inf_mean"], r["t_inf_std"], 0)
                                      for r in rs) + r" \\")
            print("  % Total [s] = training + inference (khong vao Table 4)")
            print("  & " + " & ".join(cell(r["t_total_mean"], r["t_total_std"], 0)
                                      for r in rs) + r" \\")

    # -- write output files -------------------------------------------------
    if a.out:
        _d = os.path.dirname(a.out)
        if _d:
            os.makedirs(_d, exist_ok=True)
        cols = ["arm_dir", "dataset", "k", "n_seeds", "seeds_found",
                "F_mean", "F_std", "F_cv_pct",
                "t_train_mean", "t_train_std",
                "t_inf_mean", "t_inf_std",
                "t_inf_total_mean", "t_inf_total_std",
                "t_total_mean", "t_total_std",
                "t_inf_field", "t_inf_total_unmeasurable_seeds",
                "missing_seeds", "cover_init_seeds", "arm_drift"]
        with open(a.out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                rr = dict(r)
                rr["missing_seeds"] = ",".join(str(x) for x in r["missing_seeds"])
                rr["t_inf_total_unmeasurable_seeds"] = ",".join(
                    str(x) for x in r["t_inf_total_unmeasurable_seeds"])
                rr["cover_init_seeds"] = ",".join(str(x) for x in r["cover_init_seeds"])
                rr["arm_drift"] = " ; ".join(r["arm_drift"])
                w.writerow(rr)
        print(f"\n  [Saved] {a.out}")

    if a.out_json:
        _d = os.path.dirname(a.out_json)
        if _d:
            os.makedirs(_d, exist_ok=True)
        with open(a.out_json, "w", encoding="utf-8") as f:
            json.dump({"root": a.root, "dirs": dirs, "seeds": seeds,
                       "time_field": a.time_field, "rows": rows},
                      f, indent=2, ensure_ascii=False)
        print(f"  [Saved] {a.out_json}")

    print("")
    print("=" * 125)
    print(f"  {len(rows)} (arm x dataset) aggregated; "
          f"{n_problem} with drift or cover-init; {n_missing} missing a seed.")
    print("=" * 125)

    if not rows:
        print("  Khong co du lieu nao.  Kiem --root va --dirs.")
        return 2
    if a.strict and (n_problem or n_missing):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
