#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Re-evaluate the F of the CEM best of BOTH arms at the SAME T, with the SAME MC seed.

WHY THIS FILE EXISTS
--------------------
The CEM `best_F` -- the number printed on the `[Phase4/CEM] best F=` line and
printed again in the `[BEFORE INFERENCE]` block as `F(S) =` -- is measured at
`--p4_cem_mc`, which b0.ps1 sets to 500.  The headline F(S) of each run, on the
other hand, is measured at `--eval_sims` = 10000.

The two numbers are NOT the same estimator.  So a statement such as "ScoreNet
lifts CEM by +6.09" is being made on a different estimator from every other
number in the table.  A reviewer is entitled to ask for it to be re-measured,
and this script does exactly that: it loads `cem_result_<ds>.pt` from the two
checkpoint directories (FULL arm and --no_score arm), takes out `cem_best_S`,
and re-evaluates both at --eval_sims.

COMMON RANDOM NUMBERS -- why measure HERE instead of reading two numbers from two logs
-----------------------------------------------------------------------------
Both arms are evaluated with the SAME `seed` value passed to full_evaluate, so
both sides see EXACTLY the same cascade realizations.  The paired difference

    delta = F_full - F_nosc

then has a far smaller variance than the difference of two independent T=10000
estimates: the shared MC noise cancels.  Reading two numbers from two logs
gives two independent estimates, in which the noise cannot cancel.

ESTIMATOR
---------
The full_evaluate call below copies argument by argument from
train_gim.py:2396-2403 (default_prob, alpha, device, .F_score) so that the
result is directly comparable with the headline.  Do not change a single
argument here without changing the other.

FILE NAME
---------
_ckpt() (train_gim.py:604-607) uses
    f"{name}_{dataset}{_alpha_tag(cfg)}.pt"
and _alpha_tag returns "" at the default alpha=0.5 (train_gim.py:556, :200).
Every run in b0.ps1 uses alpha=0.5, so --alpha_tag defaults to ''.  If another
alpha is ever run, pass --alpha_tag with the suffix that _alpha_tag generates.

EXAMPLE
-------
    python -u -X utf8 scripts/cem_reeval.py --dataset email-eu-core \
        --seeds 42,43,44 \
        --ckpt_full experiments/ckpt_STD2_L0 \
        --ckpt_nosc experiments/ckpt_STD2_L0_nosc \
        --eval_sims 10000 --mc_seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402

from graph_utils import load_graph, print_graph_stats  # noqa: E402
from community import detect_communities  # noqa: E402
from core.types import SeedSet  # noqa: E402
from utils.evaluation import full_evaluate  # noqa: E402

ARMS = ("full", "nosc")
ARM_LABEL = {"full": "FULL (co ScoreNet)", "nosc": "noScoreNet"}


def _load_cem(path: str):
    """Load cem_result_*.pt.  Returns None when the file does not exist (that is not an error)."""
    if not os.path.exists(path):
        return None
    d = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(d, dict) or "cem_best_S" not in d:
        raise SystemExit(
            f"[ABORT] {path}: khong phai mot cem_result (thieu key "
            f"'cem_best_S').  Keys thay duoc: "
            f"{sorted(d.keys()) if isinstance(d, dict) else type(d).__name__}"
        )
    return d


def main() -> int:
    p = argparse.ArgumentParser(
        description="Do lai CEM best cua arm FULL va arm --no_score tai cung T.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--seeds", default="42,43,44",
                   help="Danh sach global_seed, phan cach bang dau phay.")
    p.add_argument("--ckpt_full", required=True,
                   help="Thu muc checkpoint cua arm FULL, vi du "
                        "experiments/ckpt_STD2_L0 (KHONG co hau to _nosc).")
    p.add_argument("--ckpt_nosc", required=True,
                   help="Thu muc checkpoint cua arm --no_score, vi du "
                        "experiments/ckpt_STD2_L0_nosc.")
    p.add_argument("--eval_sims", type=int, default=10000,
                   help="T cho phep do lai.  Mac dinh 10000 = --eval_sims cua "
                        "$COMMON, tuc cung T voi headline.")
    p.add_argument("--mc_seed", type=int, default=42,
                   help="Seed MC dung CHO CA HAI arm (common random numbers). "
                        "Mac dinh 42 = cfg.eval_seed (train_gim.py:206).")
    p.add_argument("--reps", type=int, default=1,
                   help="So lan do lai voi mc_seed, mc_seed+1, ...  >1 cho them "
                        "nhieu DO LUONG; std chinh de bao cao van la std qua "
                        "cac global_seed, khong phai qua reps.")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--default_prob", type=float, default=0.1)
    p.add_argument("--alpha_tag", default="",
                   help="Hau to alpha trong ten file; '' tai alpha=0.5.")
    p.add_argument("--data_root", default="data/")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="",
                   help="Duong dan JSON de ghi ket qua.  Rong = khong ghi.")
    a = p.parse_args()

    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("[ABORT] --seeds rong.")
    if a.reps < 1:
        raise SystemExit("[ABORT] --reps phai >= 1.")

    graph = load_graph(a.dataset, root=a.data_root)
    print_graph_stats(graph)
    communities = detect_communities(graph, dataset_name=a.dataset,
                                     data_root=a.data_root)

    fname = f"cem_result_{a.dataset}{a.alpha_tag}.pt"
    dirs = {"full": a.ckpt_full, "nosc": a.ckpt_nosc}

    print("")
    print("=" * 78)
    print(f"  Do lai CEM best  --  {a.dataset}  T={a.eval_sims}  "
          f"mc_seed={a.mc_seed}  reps={a.reps}")
    print(f"  alpha={a.alpha}  default_prob={a.default_prob}  file={fname}")
    print("=" * 78)

    rows = []
    for s in seeds:
        row = {"seed": s, "full": None, "nosc": None}
        for arm in ARMS:
            path = os.path.join(dirs[arm], f"seed{s}", fname)
            d = _load_cem(path)
            if d is None:
                print(f"  [thieu] seed {s:>3}  {arm:<4}  khong co {path}")
                continue
            S = SeedSet(nodes=set(int(x) for x in d["cem_best_S"]))
            f_reps = []
            t0 = time.perf_counter()
            for r in range(a.reps):
                f_reps.append(float(full_evaluate(
                    graph, communities, S,
                    num_simulations=a.eval_sims,
                    default_prob=a.default_prob,
                    seed=a.mc_seed + r,
                    device=a.device,
                    alpha=a.alpha,
                ).F_score))
            dt = time.perf_counter() - t0
            stored = d.get("cem_best_F", None)
            row[arm] = {
                "F_stored": (float(stored) if stored is not None else None),
                "F_reeval": f_reps[0],
                "F_reeval_all": f_reps,
                "k": len(S.nodes),
                "nodes": sorted(S.nodes),
                "path": path,
                "seconds": dt,
            }
            _st = "   n/a  " if stored is None else f"{float(stored):9.4f}"
            print(f"  seed {s:>3}  {arm:<4}  stored(T=p4_cem_mc)={_st}   "
                  f"re-eval(T={a.eval_sims})={f_reps[0]:9.4f}   "
                  f"k={len(S.nodes)}   {dt:.1f}s")
        rows.append(row)

    pairs = [(r["seed"], r["full"], r["nosc"]) for r in rows
             if r["full"] is not None and r["nosc"] is not None]

    print("")
    print("=" * 78)
    print(f"  HIEU GHEP DOI tai T={a.eval_sims}, cung mc_seed={a.mc_seed}")
    print("=" * 78)

    if not pairs:
        print("  Khong seed nao co DU CA HAI arm => khong ket luan duoc gi.")
        print("  Kiem lai hai thu muc:")
        for arm in ARMS:
            print(f"    {arm:<4} {dirs[arm]}")
        print("  Arm FULL can da chay xong; arm nosc can -NoScoreNet "
              "-Phase4Only da chay xong.")
        return 2

    print(f"  {'seed':>5}  {'FULL':>10}  {'noScoreNet':>12}  {'delta':>10}  "
          f"{'delta(stored)':>14}")
    deltas, deltas_stored = [], []
    for s, rf, rn in pairs:
        d_new = rf["F_reeval"] - rn["F_reeval"]
        deltas.append(d_new)
        if rf["F_stored"] is not None and rn["F_stored"] is not None:
            d_old = rf["F_stored"] - rn["F_stored"]
            deltas_stored.append(d_old)
            _ds = f"{d_old:>+14.4f}"
        else:
            _ds = f"{'n/a':>14}"
        print(f"  {s:>5}  {rf['F_reeval']:>10.4f}  {rn['F_reeval']:>12.4f}  "
              f"{d_new:>+10.4f}  {_ds}")

    m = statistics.fmean(deltas)
    sd = statistics.stdev(deltas) if len(deltas) >= 2 else float("nan")
    print("  " + "-" * 74)
    if len(deltas) >= 2:
        print(f"  delta trung binh = {m:+.4f}  std = {sd:.4f}  (n={len(deltas)} "
              f"global_seed)")
    else:
        print(f"  delta trung binh = {m:+.4f}  std = n/a (chi {len(deltas)} "
              f"seed, std can >= 2)")
    if deltas_stored:
        ms = statistics.fmean(deltas_stored)
        print(f"  doi chieu o T=p4_cem_mc: delta trung binh = {ms:+.4f}  "
              f"(lech {m - ms:+.4f} so voi T={a.eval_sims})")

    signs = {(1 if d > 0 else (-1 if d < 0 else 0)) for d in deltas}
    if len(signs) > 1:
        print("")
        print("  [CANH BAO] dau cua delta KHONG dong nhat giua cac seed.  Hieu "
              "nay chua on dinh;")
        print("             dung bao mot con so trung binh ma khong bao ca ba "
              "gia tri.")
    elif len(deltas) >= 2 and abs(m) < 2.0 * sd:
        print("")
        print(f"  [CANH BAO] |delta trung binh| ({abs(m):.4f}) < 2*std "
              f"({2.0 * sd:.4f}).")
        print("             Cung dau nhung chua tach khoi phuong sai train; "
              "bao kem std.")

    if a.out:
        _d = os.path.dirname(a.out)
        if _d:
            os.makedirs(_d, exist_ok=True)
        payload = {
            "dataset": a.dataset,
            "seeds": seeds,
            "eval_sims": a.eval_sims,
            "mc_seed": a.mc_seed,
            "reps": a.reps,
            "alpha": a.alpha,
            "default_prob": a.default_prob,
            "ckpt_full": a.ckpt_full,
            "ckpt_nosc": a.ckpt_nosc,
            "rows": rows,
            "delta_mean": m,
            "delta_std": (None if len(deltas) < 2 else sd),
            "delta_per_seed": {str(s): (rf["F_reeval"] - rn["F_reeval"])
                               for s, rf, rn in pairs},
            "n_paired": len(pairs),
        }
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print("")
        print(f"  [Saved] {a.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
