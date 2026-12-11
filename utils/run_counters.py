"""Run-budget counters  —  dependency-free leaf module.

Why this exists
---------------
Reviewer **Major-1** asks us to ablate components *"while keeping the candidate
number, Monte Carlo budget, and runtime comparable."*  Runtime we already log
(``Phase timing breakdown`` in ``scripts/train_gim.py``).  The other two were
never measured — they were only *argued* analytically (e.g. "CEM = 60 pop x 25
iter x 500 MC = 750,000 sims").  An analytical argument is not auditable: a
reviewer cannot check it, and neither can we after the fact.

This module records the two missing quantities *as the run happens*:

    mc_sims     total number of individual IC cascade simulations executed
    F_evals     number of MC-based objective evaluations  F(S)  (= candidates
                that were actually scored against the ground-truth objective)
    sigma_evals number of plain-spread sigma(S) evaluations (``simulate_ic``,
                ``simulate_ic_batch``) — these are MC too, and their sims are
                also folded into ``mc_sims``
    vphi_evals  number of candidate seed sets scored by the **surrogate**
                V_phi instead of by MC (``ValueNetwork.predict`` /
                ``predict_batch``).  Training forward passes are deliberately
                *not* counted — only candidate scoring.

The total number of candidate solutions a run considered is therefore
``F_evals + sigma_evals + vphi_evals``; the "cand" column of the report shows
that sum, and nothing is double-counted because each of the three records a
different scoring route.

Everything is additionally broken down **per phase**, so the response letter
can show where each arm's budget is actually spent — which is exactly the
evidence M1 is asking for.

Design constraints (deliberate)
-------------------------------
* **No imports beyond the stdlib.**  This module sits at the bottom of the
  dependency graph so that ``utils.evaluation`` and ``diffusion.ic_model`` can
  both use it without creating a cycle.
* **Every public function is cheap and cannot raise.**  ``bump()`` is called
  from the hottest code path in the project (``_run_mc_full``); it must never
  be the reason a 7-day run dies.  Note it is called once per *evaluation*,
  not once per simulation, so the overhead is ~1e-7 s against ~1e-1 s of MC.
* **Single-threaded by assumption.**  The MC engine is sequential, so the
  counters take no lock; ``n += 1`` under the GIL is good enough for counting
  and a lock in this position would be pure cost.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from typing import Dict, List, Optional

# Counter keys, in the order they should be printed / serialised.
KEYS = ("F_evals", "sigma_evals", "vphi_evals", "mc_sims")

# Candidate count = every seed set that was scored, by whichever route.
_CANDIDATE_KEYS = ("F_evals", "sigma_evals", "vphi_evals")

UNASSIGNED = "unassigned"

_phase: str = UNASSIGNED
_totals: Dict[str, int] = {k: 0 for k in KEYS}
_by_phase: Dict[str, Dict[str, int]] = {}


# ─────────────────────────────────────────────────────────────────────────────
#  Phase labelling
# ─────────────────────────────────────────────────────────────────────────────

def set_phase(name: str) -> str:
    """Label every subsequent bump as belonging to phase ``name``.

    Returns the *previous* phase name so a caller can restore it::

        prev = set_phase("Inference")
        ...
        set_phase(prev)

    Use the same labels as ``_phase_times`` in ``scripts/train_gim.py`` so the
    timing table and the budget table line up row-for-row.
    """
    global _phase
    prev = _phase
    _phase = str(name) if name else UNASSIGNED
    return prev


def get_phase() -> str:
    return _phase


# ─────────────────────────────────────────────────────────────────────────────
#  Counting
# ─────────────────────────────────────────────────────────────────────────────

def bump(key: str, n: int = 1) -> None:
    """Add ``n`` to counter ``key`` (globally and for the current phase).

    Unknown keys are accepted and recorded — a typo shows up as a stray row in
    the report rather than as a crash mid-run.
    """
    try:
        if n <= 0:
            return
        _totals[key] = _totals.get(key, 0) + n
        slot = _by_phase.get(_phase)
        if slot is None:
            slot = _by_phase[_phase] = {}
        slot[key] = slot.get(key, 0) + n
    except Exception:
        # Instrumentation must never abort the run it is measuring.
        pass


def reset() -> None:
    """Zero everything.  Call once at the start of ``main()``."""
    global _phase, _totals, _by_phase
    _phase = UNASSIGNED
    _totals = {k: 0 for k in KEYS}
    _by_phase = {}


# ─────────────────────────────────────────────────────────────────────────────
#  Reporting
# ─────────────────────────────────────────────────────────────────────────────

def candidates(counts: Optional[Dict[str, int]] = None) -> int:
    """Total candidate seed sets scored (MC-based + surrogate)."""
    src = _totals if counts is None else counts
    return sum(src.get(k, 0) for k in _CANDIDATE_KEYS)


def snapshot() -> Dict[str, object]:
    """JSON-serialisable view of the counters.

    Shape::

        {"total": {"F_evals": .., "sigma_evals": .., "vphi_evals": ..,
                   "mc_sims": .., "candidates": ..},
         "by_phase": {"P2 (D_traj)": {...}, "P4 (CEM+loops)": {...}, ...}}

    ``candidates`` is derived, not stored, so it can never drift out of sync
    with the three counters it sums.
    """
    total = dict(_totals)
    total["candidates"] = candidates()
    by_phase = {}
    for ph, c in _by_phase.items():
        row = dict(c)
        row["candidates"] = candidates(c)
        by_phase[ph] = row
    return {"total": total, "by_phase": by_phase}


def format_table(width: int = 64) -> str:
    """Human-readable budget table, mirroring the phase-timing table."""
    lines = ["─" * width, "  Run budget (M1: candidate / MC accounting):"]
    lines.append(
        f"    {'phase':<20s} {'cand':>8s} {'F(S) MC':>9s} "
        f"{'V_phi':>9s} {'MC sims':>12s}"
    )
    for ph, c in _by_phase.items():
        lines.append(
            f"    {ph:<20s} {candidates(c):>8,d} "
            f"{c.get('F_evals', 0) + c.get('sigma_evals', 0):>9,d} "
            f"{c.get('vphi_evals', 0):>9,d} {c.get('mc_sims', 0):>12,d}"
        )
    lines.append(
        f"    {'TOTAL':<20s} {candidates():>8,d} "
        f"{_totals.get('F_evals', 0) + _totals.get('sigma_evals', 0):>9,d} "
        f"{_totals.get('vphi_evals', 0):>9,d} {_totals.get('mc_sims', 0):>12,d}"
    )
    lines.append("─" * width)
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
#  Provenance — which code produced these numbers?
# ─────────────────────────────────────────────────────────────────────────────

def git_commit(repo_dir: Optional[str] = None) -> Dict[str, object]:
    """``{"commit": <sha|None>, "dirty": <bool|None>}`` for the working tree.

    Ablation arms are only comparable if they ran the same code.  Recording the
    commit (and whether the tree had uncommitted edits) makes that checkable
    months later instead of a matter of memory.  Any failure — no git, not a
    repo, git too slow — degrades to ``None`` rather than raising.
    """
    if repo_dir is None:
        repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out: Dict[str, object] = {"commit": None, "dirty": None}
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir, capture_output=True, text=True, timeout=10,
        )
        if sha.returncode == 0:
            out["commit"] = sha.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_dir, capture_output=True, text=True, timeout=20,
        )
        if st.returncode == 0:
            out["dirty"] = bool(st.stdout.strip())
    except Exception:
        pass
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Source fingerprint — provenance that does not need git
# ─────────────────────────────────────────────────────────────────────────────
#
# Why not just git?  Two reasons, both practical:
#
#   1. The machine that actually runs the 7-day job is a deploy *copy* with no
#      ``.git``, so ``git_commit()`` degrades to ``{None, None}`` and the result
#      files carry no provenance at all.
#   2. Even where git exists, ``commit=abc123 dirty=True`` is worthless — it
#      says the tree differed from the commit but not *how*.  A reviewer asking
#      "were these arms produced by the same code?" cannot be answered.
#
# A content hash answers that question directly and always: identical ``core``
# across two runs *is* proof they ran the same code, dirty tree or not.  When
# they differ, ``key`` localises the change to a file.
#
# Directory sets, not file lists, on purpose: a file list silently omits any
# module added later, which is the one failure mode that matters here (a
# fingerprint that misses the file you changed is worse than no fingerprint).

# Every .py that can influence a number we report.
_CORE_DIRS = ("core", "diffusion", "models", "phases", "utils")
# Entry points that live under scripts/ but *are* on the compute path, so they
# must be in ``core``.  (``scripts/`` as a whole is not: it holds dozens of
# one-off .ps1/.py helpers whose edits would otherwise make ``core`` look
# different for no reason.)  Listed explicitly because the distinction is a
# judgement call, not something a directory walk can infer.
# (Root-level .py — inference.py, community.py, graph_utils.py, mc_cache.py —
# are picked up by the os.listdir pass below, so they are not listed here.)
_CORE_FILES = (
    "scripts/train_gim.py",
    "scripts/ablation_major1_elbo.py",
)
# Extras that normally do not run (UBG is read from the cached JSON), kept
# separate so a tweak to an unrelated helper script does not move ``core``.
_EXTRA_DIRS = ("baselines", "scripts")
# Hashed individually so a ``core`` mismatch can be localised immediately.
_KEY_FILES = (
    "scripts/train_gim.py",
    "utils/evaluation.py",
    "utils/run_counters.py",
    "diffusion/ic_model.py",
    "models/value_net.py",
)


def _repo_root(repo_dir: Optional[str] = None) -> str:
    if repo_dir is not None:
        return repo_dir
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sha256_file(path: str) -> Optional[str]:
    """Hex digest of one file, or ``None`` if it cannot be read."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _collect_py(repo_dir: str, dirs) -> List[str]:
    out: List[str] = []
    for d in dirs:
        root = os.path.join(repo_dir, d)
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            # Prune in place so os.walk does not descend into caches.
            dirnames[:] = [x for x in dirnames
                           if x not in ("__pycache__", ".git", ".venv")]
            for fn in filenames:
                if fn.endswith(".py"):
                    out.append(os.path.join(dirpath, fn))
    return out


def _gather(paths, repo_dir: str):
    """Order-independent-of-filesystem digest over ``paths``.

    The relative path is fed into the hash alongside the content, so renaming a
    file changes the digest too — otherwise two different trees could collide.
    """
    h = hashlib.sha256()
    n = 0
    for p in sorted(set(paths)):
        d = _sha256_file(p)
        if d is None:
            continue
        rel = os.path.relpath(p, repo_dir).replace("\\", "/")
        h.update(rel.encode("utf-8"))
        h.update(d.encode("ascii"))
        n += 1
    return h.hexdigest()[:16], n


def source_fingerprint(repo_dir: Optional[str] = None) -> Dict[str, object]:
    """``{"core", "all_py", "n_files", "key"}`` — SHA-256 of the source tree.

    ``core``    digest over every .py on the compute path.  Two runs with the
                same value provably ran the same code.
    ``all_py``  ``core`` plus ``baselines/`` and ``scripts/``.
    ``n_files`` how many files went into ``core`` — guards against a digest
                computed over an empty set looking like a valid answer.
    ``key``     per-file digests of the five modules instrumented for M1.

    Never raises; every field degrades to ``None``/``{}``.
    """
    repo_dir = _repo_root(repo_dir)
    out: Dict[str, object] = {
        "core": None, "all_py": None, "n_files": 0, "key": {},
    }
    try:
        core = _collect_py(repo_dir, _CORE_DIRS)
        core += [os.path.join(repo_dir, *rel.split("/")) for rel in _CORE_FILES]
        try:
            core += [os.path.join(repo_dir, f) for f in os.listdir(repo_dir)
                     if f.endswith(".py")]
        except Exception:
            pass
        out["core"], out["n_files"] = _gather(core, repo_dir)
        out["all_py"], _ = _gather(
            core + _collect_py(repo_dir, _EXTRA_DIRS), repo_dir
        )

        key: Dict[str, Optional[str]] = {}
        for rel in _KEY_FILES:
            d = _sha256_file(os.path.join(repo_dir, *rel.split("/")))
            key[rel] = d[:16] if d else None
        out["key"] = key
    except Exception:
        pass
    return out


def code_version(repo_dir: Optional[str] = None) -> Dict[str, object]:
    """Full provenance: git when available, fingerprint always.

    This is what ``scripts/train_gim.py`` writes into every result file, so each
    JSON states for itself which code produced it.
    """
    out = git_commit(repo_dir)
    out["source"] = source_fingerprint(repo_dir)
    return out
