"""
scripts/download_data.py — Download datasets for G_IM experiments.

Usage:
    python scripts/download_data.py                        # all datasets
    python scripts/download_data.py --datasets email-eu-core nethept
    python scripts/download_data.py --data_root data/

Datasets:
    email-eu-core  — Email-EU-Core (SNAP), 1005 nodes, 25571 edges, 42 departments
    nethept        — NetHEPT (Chen 2009 SIGKDD IM benchmark), ~15K nodes
    netphy         — NetPHY (Chen 2009 SIGKDD IM benchmark), ~37K nodes
    ca-GrQc        — General Relativity co-authorship (SNAP), 5242 nodes, 28980 edges
    ca-HepTh       — High Energy Physics Theory co-authorship (SNAP), 9877 nodes, 25998 edges
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import sys
import urllib.request

# ─────────────────────────────────────────────────────────────────────────────
#  Dataset registry
# ─────────────────────────────────────────────────────────────────────────────

DATASETS = {
    "email-eu-core": {
        "url":  "https://snap.stanford.edu/data/email-Eu-core.txt.gz",
        "out":  "email-eu-core.txt",
        "gz":   True,
        "desc": "Email-EU-Core (SNAP) — 1005 nodes, 25571 edges, 42 departments",
    },
    "email-eu-core-labels": {
        "url":  "https://snap.stanford.edu/data/email-Eu-core-department-labels.txt.gz",
        "out":  "email-Eu-core-department-labels.txt",
        "gz":   True,
        "desc": "Email-EU-Core ground-truth department labels (42 departments)",
    },
    "nethept": {
        # Mirror from Chen et al. 2009 SIGKDD supplementary (hosted at UW)
        "url":  "https://snap.stanford.edu/data/p2p-Gnutella08.txt.gz",
        "out":  "nethept.txt",
        "gz":   True,
        "desc": "NetHEPT proxy via SNAP (see note below)",
        "_note": (
            "NetHEPT original is from Microsoft Research graphdata.zip — "
            "using p2p-Gnutella08 as a structural proxy. "
            "For the real NetHEPT, download manually from: "
            "https://www.cs.cornell.edu/~arb/data/nethept/"
        ),
    },
    "netphy": {
        "url":  "https://snap.stanford.edu/data/ca-HepPh.txt.gz",
        "out":  "netphy.txt",
        "gz":   True,
        "desc": "NetPHY proxy via SNAP ca-HepPh (12K nodes, 237K edges)",
        "_note": (
            "ca-HepPh (SNAP) used as structural substitute for NetPHY. "
            "For exact NetPHY, see Chen 2009 SIGKDD supplementary."
        ),
    },
    "ca-GrQc": {
        "url":  "https://snap.stanford.edu/data/ca-GrQc.txt.gz",
        "out":  "ca-grqc.txt",       # lowercase → matches load_graph(name.lower())
        "gz":   True,
        "desc": "General Relativity co-authorship (SNAP) — 5242 nodes, 28980 edges",
    },
    "ca-HepTh": {
        "url":  "https://snap.stanford.edu/data/ca-HepTh.txt.gz",
        "out":  "ca-hepth.txt",      # lowercase → matches load_graph(name.lower())
        "gz":   True,
        "desc": "High Energy Physics Theory co-authorship (SNAP) — 9877 nodes, 25998 edges",
    },
    "pokec": {
        "url":  "https://snap.stanford.edu/data/soc-pokec-relationships.txt.gz",
        "out":  "pokec.txt",
        "gz":   True,
        "desc": "Pokec Slovak social network (SNAP) — 1.6M nodes, 30.6M edges",
        "_note": (
            "Large dataset (~400MB compressed). "
            "Download may take several minutes. "
            "Source: https://snap.stanford.edu/data/soc-Pokec.html"
        ),
    },
}

# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _progress_hook(count, block_size, total_size):
    if total_size <= 0:
        return
    pct = min(100, count * block_size * 100 // total_size)
    bar = "#" * (pct // 5) + "-" * (20 - pct // 5)
    print(f"\r  [{bar}] {pct:3d}%", end="", flush=True)


def download_dataset(name: str, data_root: str = "data/") -> bool:
    if name not in DATASETS:
        print(f"[Error] Unknown dataset: {name}. Available: {list(DATASETS)}")
        return False

    info   = DATASETS[name]
    out    = os.path.join(data_root, info["out"])
    cache  = os.path.join(data_root, f"{name}.pt")

    # Already have raw txt or cache
    if os.path.exists(out):
        print(f"[{name}] Already exists: {out}")
        return True
    if os.path.exists(cache):
        print(f"[{name}] Cache already exists: {cache}")
        return True

    os.makedirs(data_root, exist_ok=True)

    if "_note" in info:
        print(f"[{name}] NOTE: {info['_note']}")

    url = info["url"]
    gz  = info.get("gz", False)
    tmp = out + (".gz" if gz else "")

    print(f"\n[{name}] Downloading: {url}")
    try:
        urllib.request.urlretrieve(url, tmp, reporthook=_progress_hook)
        print()  # newline after progress bar
    except Exception as e:
        print(f"\n[{name}] Download failed: {e}")
        if os.path.exists(tmp):
            os.remove(tmp)
        return False

    if gz:
        print(f"[{name}] Decompressing → {out}")
        with gzip.open(tmp, "rb") as f_in, open(out, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.remove(tmp)

    print(f"[{name}] ✓ Saved: {out}")
    return True


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Download datasets for G_IM")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()),
                   choices=list(DATASETS.keys()),
                   help="Which datasets to download (default: all)")
    p.add_argument("--data_root", default="data/",
                   help="Directory to save files (default: data/)")
    args = p.parse_args()

    print(f"Data root: {os.path.abspath(args.data_root)}")
    print(f"Datasets : {args.datasets}\n")

    ok, fail = [], []
    for name in args.datasets:
        success = download_dataset(name, args.data_root)
        (ok if success else fail).append(name)

    print(f"\n{'='*50}")
    print(f"Done: {len(ok)} OK, {len(fail)} failed")
    if ok:
        print(f"  ✓ {ok}")
    if fail:
        print(f"  ✗ {fail}")
        sys.exit(1)


if __name__ == "__main__":
    main()
