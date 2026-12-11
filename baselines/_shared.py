"""
baselines/_shared.py — Single adapter layer between G_IM core and all baselines.

Every baseline imports evaluation/simulation helpers from HERE, never directly
from G_IM internals.  This guarantees a single source of truth for all metrics.

Two distinct objectives are exposed — use the right one for the right purpose:

  run_mc()            → returns (F_log, sigma_per_community)
                        F_log = Σ_c log(1 + σ_c(S))   [auxiliary / internal proxy]
                        Used internally by UBG/DeepIM as a differentiable search signal.

  evaluate_seed_set() → returns EvalResult with .F_score = PRIMARY objective
                        F(S) = Σ_c P(σ_c(S)/|c| ≥ 0.5)  [50% threshold, G_IM paper]
                        MUST be used for all final reported numbers in the comparison table.

  σ_c(S)  : E[|activated ∩ C_c|]  (raw expected count, not normalised)
  MC engine: G_IM's vectorised CSR implementation

Adding a new baseline:
    from baselines._shared import run_mc, evaluate_seed_set, to_graph_data, to_seed_set
    # Use run_mc() for internal search; evaluate_seed_set() for final reporting.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor
from torch_geometric.data import Data

# ── G_IM reference modules ────────────────────────────────────────────────────
from core.types import CommunityData, GraphData, SeedSet
from diffusion.ic_model import simulate_ic_community
from utils.evaluation import full_evaluate, EvalResult

# ── Re-export so baselines only need to import from _shared ──────────────────
__all__ = [
    "to_graph_data",
    "to_communities_list",
    "to_seed_set",
    "run_mc",
    "evaluate_seed_set",
    "EvalResult",
]


# ─────────────────────────────────────────────────────────────────────────────
#  Type converters  (torch_geometric.Data / plain dicts  →  G_IM types)
# ─────────────────────────────────────────────────────────────────────────────

def to_graph_data(
    pyg_data,
    edge_prob: Optional[Tensor] = None,
) -> GraphData:
    """Convert a torch_geometric Data object to G_IM GraphData.

    Also accepts a G_IM GraphData directly (pass-through), so baselines
    can be called from train_gim.py without manual type conversion.

    Parameters
    ----------
    pyg_data  : torch_geometric.data.Data  OR  GraphData
        Must have .edge_index and .num_nodes.
    edge_prob : Tensor [E] | None
        Per-edge activation probabilities.  If None, falls back to
        pyg_data.edge_attr (squeezed to 1-D) for PyG Data, or
        pyg_data.edge_weight for GraphData.
    """
    # ── Pass-through: already a G_IM GraphData ────────────────────────────
    if isinstance(pyg_data, GraphData):
        if edge_prob is not None:
            return GraphData(
                edge_index=pyg_data.edge_index,
                num_nodes=pyg_data.num_nodes,
                edge_weight=edge_prob,
            )
        return pyg_data

    # ── PyG Data → GraphData conversion ──────────────────────────────────
    weight = edge_prob
    if weight is None and getattr(pyg_data, "edge_attr", None) is not None:
        weight = pyg_data.edge_attr.float().squeeze()
    return GraphData(
        edge_index=pyg_data.edge_index,
        num_nodes=int(pyg_data.num_nodes),
        edge_weight=weight,
    )


def to_communities_list(communities) -> List[List[int]]:
    """Convert community representation → [[nodes], ...].

    Accepts:
      • G_IM CommunityData object  (.communities attribute)
      • Dict[int, List[int]]       ({comm_id: [nodes]})
      • List[List[int]]            (pass-through)
    """
    if hasattr(communities, "communities"):   # CommunityData object
        return communities.communities
    if isinstance(communities, dict):
        return [communities[c] for c in sorted(communities.keys())]
    return list(communities)  # already a list of lists


def to_seed_set(seeds: Union[List[int], set]) -> SeedSet:
    """Wrap a list/set of node indices into a G_IM SeedSet."""
    return SeedSet(nodes=set(seeds))


# ─────────────────────────────────────────────────────────────────────────────
#  MC simulation  (thin wrapper around G_IM's vectorised engine)
# ─────────────────────────────────────────────────────────────────────────────

def run_mc(
    graph_data: GraphData,
    communities_list: List[List[int]],
    seeds: Union[List[int], set],
    num_simulations: int,
    default_prob: float = 0.1,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[float, List[float]]:
    """Run Monte Carlo IC simulation and return (F_log, sigma_per_community).

    ⚠️  Returns the AUXILIARY log objective, NOT the primary 50%-threshold F(S).
        Use evaluate_seed_set() for official final reporting.

    σ_c(S)  = E[|activated ∩ C_c|]   (raw expected count)
    F_log   = Σ_c log(1 + σ_c(S))    (← this is what the first return value is)

    Suitable as an internal search signal (UBG CELF arms, DeepIM training).
    DO NOT use the returned float directly in comparison tables — call
    evaluate_seed_set() instead, which returns the 50%-threshold F(S).

    Returns
    -------
    F_log               : float       — Σ_c log(1 + σ_c(S))
    sigma_per_community : list[float] — one entry per community, same order
                          as communities_list
    """
    ss = to_seed_set(seeds)
    return simulate_ic_community(
        graph_data, ss, communities_list,
        num_simulations=num_simulations,
        default_prob=default_prob,
        seed=seed,
        device=device,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Full evaluation  (official reporting — always call this for final numbers)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_seed_set(
    graph_data: GraphData,
    communities: Union[Dict[int, List[int]], CommunityData],
    seeds: Union[List[int], set],
    num_simulations: int = 10_000,
    default_prob: float = 0.1,
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
    alpha: float = 0.5,
) -> EvalResult:
    """Official evaluation of a seed set using G_IM's full_evaluate.

    All baselines MUST call this for final reported numbers so that F(S)
    values are computed identically across methods.

    Parameters
    ----------
    alpha : float
        Community activation threshold; community c counts as influenced iff
        sigma_c(S)/|c| >= alpha.  Default 0.5 (the paper's F(S) definition).
        Callers running the alpha-sensitivity study MUST forward the value
        here, otherwise results are silently computed at 0.5.

    Returns an EvalResult with .F_score, .sigma_total, .sigma_per_community.
    """
    ss = to_seed_set(seeds)
    return full_evaluate(
        graph_data, communities, ss,
        num_simulations=num_simulations,
        default_prob=default_prob,
        seed=seed,
        device=device,
        alpha=alpha,
    )
