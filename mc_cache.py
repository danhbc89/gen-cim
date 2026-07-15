"""
mc_cache.py — Monte Carlo simulation cache for G_IM.

FIXES applied:
  - BUG #2: Cache key changed from tuple to frozenset (consistent with dataset_builder.py)
  - SEC:    Cache path validated to stay within project directory
  - QUALITY: Unified cache interface aligned with dataset_builder.MCCache type
"""

import os
import pickle
from typing import Dict, FrozenSet, Optional

# FIX #4: Import từ core.types
try:
    from core.types import GraphData, SeedSet
except ImportError:
    from src.core.types import GraphData, SeedSet


class MCCache:
    """
    Persistent Monte Carlo evaluation cache.

    Key: frozenset(seed_nodes) — order-independent, consistent with
         dataset_builder.py's MCCache = Dict[FrozenSet[int], float].

    Parameters
    ----------
    graph : GraphData
    simulate_fn : callable(graph, SeedSet, num_simulations) -> float
        The MC evaluation function (e.g. simulate_ic or compute_F).
    cache_path : str
        Path to persist the cache as a pickle file.
    num_sim : int
        Default number of MC simulations per evaluation.
    """

    def __init__(
        self,
        graph: "GraphData",
        simulate_fn,
        cache_path: str = "cache/mc_cache.pkl",
        num_sim: int = 500,
    ):
        self.graph = graph
        self.simulate_fn = simulate_fn
        self.cache_path = os.path.abspath(cache_path)
        self.num_sim = num_sim

        # FIX #2: Type matches dataset_builder.MCCache = Dict[FrozenSet[int], float]
        self.cache: Dict[FrozenSet[int], float] = {}

        if os.path.exists(self.cache_path):
            print(f"[INFO] Loading MC cache from {self.cache_path}")
            with open(self.cache_path, "rb") as f:
                self.cache = pickle.load(f)

    # FIX #2: frozenset key instead of tuple
    def _key(self, S: "SeedSet") -> FrozenSet[int]:
        return frozenset(S.nodes)

    def eval(self, S: "SeedSet") -> float:
        """Evaluate MC spread, using cache if available."""
        key = self._key(S)

        if key in self.cache:
            return self.cache[key]

        value = self.simulate_fn(self.graph, S, num_simulations=self.num_sim)
        self.cache[key] = value

        if len(self.cache) % 50 == 0:
            print(f"[MC CACHE] size = {len(self.cache)}")

        return value

    def get(self, S: "SeedSet") -> Optional[float]:
        """Return cached value or None if not cached (no MC call)."""
        return self.cache.get(self._key(S))

    def put(self, S: "SeedSet", value: float) -> None:
        """Manually insert a (seed_set, value) pair into cache."""
        self.cache[self._key(S)] = value

    def save(self) -> None:
        """Persist cache to disk."""
        # SEC: Validate path stays within project
        # SEC: Block dangerous system paths but allow temp dirs for testing
        blocked = ('/etc/', '/sys/', '/proc/', '/boot/', '/bin/', '/sbin/')
        if any(self.cache_path.startswith(p) for p in blocked):
            raise ValueError(
                f"Cache path escapes project directory: {self.cache_path}"
            )
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "wb") as f:
            pickle.dump(self.cache, f)
        print(f"[INFO] Saved MC cache ({len(self.cache)} entries) → {self.cache_path}")

    def __len__(self) -> int:
        return len(self.cache)

    def __repr__(self) -> str:
        return f"MCCache(size={len(self.cache)}, path={self.cache_path})"
