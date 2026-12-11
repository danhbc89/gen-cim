"""
phase1_representation.py — Phase 1 Training Script for G_IM.

Maps to ``src/phases/phase1_representation.py`` in the deployment plan.

NEW FILE — absent from the original codebase.

Runs the full Phase 1 pipeline:
  1. Load graph + detect communities
  2. Generate per-node influence labels (via MC / degree proxy)
  3. Train GATv2Encoder on ranking loss
  4. Save h_v checkpoint for downstream phases
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor

try:
    from core.types import CommunityData, GraphData
except ImportError:
    from src.core.types import CommunityData, GraphData

try:
    from models.gatv2 import GATv2Encoder, Phase1Config, Phase1Trainer
except ImportError:
    from src.models.gatv2 import GATv2Encoder, Phase1Config, Phase1Trainer

try:
    from diffusion.ic_model import simulate_ic
except ImportError:
    from src.diffusion.ic_model import simulate_ic

try:
    from core.types import SeedSet
except ImportError:
    from src.core.types import SeedSet


# Alpha is NO LONGER bound as a default here.
#
# This file used to define `_ALPHA_DEFAULT = 0.5` and three `def`s took it as
# a default value.  A parameter default is bound when the `def` executes, not
# at call time, so 0.5 was FROZEN into the signature: a run with `--alpha 0.75`
# whose caller did not pass alpha would build Y_cov labels and the `need`
# feature at threshold 0.5 while Phases 2-4 optimise at 0.75 -- Phase 1 would
# learn a different objective from the one measured, with no signal saying so.
#
# Instead the three `def`s take `alpha: Optional[float] = None` and resolve it
# IN THE BODY via utils.evaluation.resolve_alpha() -> the alpha of the run.


# ═══════════════════════════════════════════════════════════════════════════════
#  Influence label generation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_node_spread_labels(
    graph: GraphData,
    num_simulations: int = 100,
    default_prob: float = 0.1,
    seed: int = 42,
    device: Optional[torch.device] = None,
    use_degree_proxy: bool = False,
    cache_path: Optional[str] = None,
) -> Tensor:
    """Compute per-node influence spread labels for Phase 1 supervision.

    For each node v, estimates the spread when v is used as the sole seed:
        spread_v = σ({v})

    Parameters
    ----------
    graph : GraphData
    num_simulations : int
        MC rounds per node.  Set low (e.g. 50) for speed; increase for accuracy.
    default_prob : float
    seed : int
    device : torch.device | None
    use_degree_proxy : bool
        If True, skip MC and use log(1 + out_degree) as a fast proxy.
        Useful for very large graphs where per-node MC is too slow.
    cache_path : str | None
        Duong dan cache nhan tren dia.  Co file va dung do dai N thi doc,
        khong thi tinh roi ghi.  Chi hop le vi nhan la TAT DINH (xem duoi).
        Nhanh use_degree_proxy=True thoat TRUOC cache -- proxy re hon doc dia.

    Returns
    -------
    Tensor [N]  spread labels (not normalised)
    """
    N = graph.num_nodes

    if use_degree_proxy:
        print("[Phase1] Using degree proxy for spread labels")
        deg = torch.bincount(graph.edge_index[0], minlength=N).float()
        return torch.log1p(deg)

    # The label is a DETERMINISTIC function of (graph, num_simulations,
    # default_prob, seed): simulate_ic is called with seed=seed+v below, `seed`
    # defaults to 42, and run_phase1 NEVER overrides it.  Node features do not
    # enter the label formula.  So the same (dataset, T) yields exactly one
    # vector on every run.  A sweep over --seed, or toggling --p1_feat_community,
    # can therefore reuse one cache: both affect only the GATv2 part.
    # (this cuts Phase-1 time on ca-grqc: 36.0s out of 425.5s total).
    if cache_path and os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu")
        if isinstance(cached, Tensor) and cached.numel() == N:
            print(f"[Phase1] Loaded cached spread labels: {cache_path}")
            return cached
        # Do not fail silently: a stale cache would poison results without crashing.
        print(f"[Phase1] BO QUA cache {cache_path}: khong khop N={N} "
              f"(type={type(cached).__name__})")

    print(f"[Phase1] Computing spread labels via MC (T={num_simulations}, N={N})")
    labels = torch.zeros(N)
    t0 = time.perf_counter()

    for v in range(N):
        s = SeedSet(nodes={v})
        labels[v] = simulate_ic(
            graph, s,
            num_simulations=num_simulations,
            default_prob=default_prob,
            seed=seed + v,
            device=device,
        )
        if (v + 1) % 500 == 0:
            elapsed = time.perf_counter() - t0
            eta = elapsed / (v + 1) * (N - v - 1)
            print(f"  [{v+1}/{N}]  elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    print(f"[Phase1] Spread labels done in {time.perf_counter() - t0:.1f}s")

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save(labels, cache_path)
        print(f"[Phase1] Saved spread labels cache: {cache_path}")

    return labels


def compute_node_coverage_labels(
    graph: GraphData,
    communities: CommunityData,
    num_simulations: int = 100,
    default_prob: float = 0.1,
    seed: int = 42,
    device: Optional[torch.device] = None,
    alpha: Optional[float] = None,
) -> Tensor:
    """Nhan VECTOR Y_cov[v, i] = Pr(sigma_i({v}) >= alpha * |C_i|)   -> [N, r].

    Day DUNG LA so hang cua F(S) = sum_i Pr(sigma_i(S) >= alpha|C_i|).

    Nhan hien tai ``sigma({v})`` dem NODE duoc kich hoat; F dem PREDICATE
    duoc thoa. Hai dai luong nay phan ky khi co community khong deu
    (ca-GrQc: |C| max 1011 / min 2 = 500x), nen toi uu sigma khong keo theo
    toi uu F.

    CHI PHI: dung so cascade nhu nhan sigma (N x T mo phong). ``full_evaluate``
    DA tinh truong ``coverage_per_community`` tu cung bo mo phong do va dang
    bi nem di.

    Do PR da do: tren ca-grqc Y_cov cho PR = 23.00 (so voi sigma 1.08) va
    phan du nhan tu hoa 0.298; tren email PR = 1.01, phan du 0.008 -- tuc
    loi ich cua nhan nay PHU THUOC DATASET, khong pho quat.
    """
    try:
        from utils.evaluation import full_evaluate, resolve_alpha as _resolve_alpha
    except ImportError:
        from src.utils.evaluation import (          # type: ignore[no-redef]
            full_evaluate, resolve_alpha as _resolve_alpha,
        )

    alpha = _resolve_alpha(alpha)
    N = graph.num_nodes
    r = len(communities.communities)
    print(f"[Phase1] Computing Y_cov via MC (T={num_simulations}, N={N}, r={r}, "
          f"alpha={alpha})")

    Y = torch.zeros(N, r)
    t0 = time.perf_counter()
    for v in range(N):
        er = full_evaluate(
            graph, communities, SeedSet(nodes={v}),
            num_simulations=num_simulations,
            default_prob=default_prob,
            seed=seed + v,
            device=device,
            alpha=alpha,
        )
        Y[v] = torch.as_tensor(er.coverage_per_community, dtype=torch.float)
        if (v + 1) % 500 == 0:
            el = time.perf_counter() - t0
            print(f"  [{v+1}/{N}]  elapsed={el:.0f}s  ETA={el / (v + 1) * (N - v - 1):.0f}s")

    print(f"[Phase1] Y_cov done in {time.perf_counter() - t0:.1f}s  "
          f"shape={tuple(Y.shape)}  mean F({{v}})={float(Y.sum(1).mean()):.4f}  "
          f"max F({{v}})={float(Y.sum(1).max()):.4f}")
    return Y


# ═══════════════════════════════════════════════════════════════════════════════
#  Node feature construction (when raw features unavailable)
# ═══════════════════════════════════════════════════════════════════════════════

def _std_cols(X: Tensor) -> Tensor:
    """Chuan hoa tung cot.

    BAT BUOC truoc khi ghep khoi: da do duoc rang ghep tho lam PR TUT
    (khoi "3 degree + 4 scalar + H" cho PR=6.19, thap hon H mot minh 8.46).

    Cot HANG duoc dat ve 0 chu khong chia cho eps -- day la truong hop THAT,
    khong phai phong xa: cot chi bao `need == 1` dong nhat 0 tren facebook va
    lastfm (n_1 = 0), chia cho 1e-8 se lam no dau vao.
    """
    X = X.float()
    mu = X.mean(0)
    sd = X.std(0, unbiased=False)
    out = (X - mu) / sd.clamp(min=1e-8)
    out[:, sd < 1e-8] = 0.0
    return out


def build_node_features(
    graph: GraphData,
    communities: Optional[CommunityData] = None,
    alpha: Optional[float] = None,
    include_hist: bool = False,
) -> Tensor:
    """Build node feature matrix when no raw features are available.

    Duong CU (``communities=None``) -- khong doi gi:
        [log(1+degree), degree/max_degree, 1/sqrt(degree+1)]        -> [N, 3]
    Ca ba cot deu la ham DON DIEU cua degree, nen khoi nay co PR ~ 1.01
    (top1 99.6%): no mang dung MOT chieu thong tin = degree.

    Duong MOI (``communities`` duoc truyen) -- ghep them 6 vo huong co cau
    truc community, trong do quan trong nhat la ``1/need``:

        need_i = so node NHO NHAT phai kich hoat de C_i thoa predicate cua F.

    Tren ca-GrQc, 20 node degree cao nhat cho F = 1.3540 trong khi 20 node
    chon theo co community cho F = 20.0000 (gap 14.8x). Dai luong phan biet
    duoc hai tap do dung la ``need`` -- va no VANG MAT khoi duong cu theo
    thiet ke, nen Phase 1 khong the hoc duoc dieu nay tu input.

    Returns
    -------
    Tensor [N, 3]         neu communities is None
    Tensor [N, 9]         neu co communities
    Tensor [N, 9 + r]     neu co communities va include_hist=True
    """
    N = graph.num_nodes
    deg = torch.bincount(graph.edge_index[0], minlength=N).float()
    max_deg = deg.max().clamp(min=1.0)

    f1 = torch.log1p(deg)
    f2 = deg / max_deg
    f3 = 1.0 / torch.sqrt(deg + 1.0)
    base = torch.stack([f1, f2, f3], dim=1)  # [N, 3]

    if communities is None:
        return base  # <-- old path, NOT a single bit changed

    # alpha=None -> the alpha of the run.  Resolve AFTER the early return so the
    # old path (communities=None) does not add an import.
    try:
        from utils.evaluation import resolve_alpha as _resolve_alpha
    except ImportError:
        from src.utils.evaluation import (          # type: ignore[no-redef]
            resolve_alpha as _resolve_alpha,
        )
    alpha = _resolve_alpha(alpha)

    comms = communities.communities
    r = len(comms)

    cid = torch.zeros(N, dtype=torch.long)
    has_c = torch.zeros(N, dtype=torch.bool)
    for v, c in communities.node_to_community.items():
        if 0 <= v < N and 0 <= c < r:
            cid[v] = c
            has_c[v] = True
    n_orphan = int((~has_c).sum())
    if n_orphan:
        print(f"[Phase1] canh bao: {n_orphan}/{N} node khong thuoc community nao "
              f"-> dac trung community cua chung = 0")

    csize = torch.tensor([max(len(c), 1) for c in comms], dtype=torch.float)
    need = torch.ceil(alpha * csize - 1e-9).clamp(min=1.0)

    src, dst = graph.edge_index[0], graph.edge_index[1]
    ok = has_c[dst]

    # own / n_distinct are computed SPARSELY (edge-wise), NOT by materialising H.
    # Dense H is [N, r]: on epinions that is 75,879 x 4,587 x 4B = 1.39 GB.
    # own[v] = number of neighbours of v inside v's OWN community
    same = ok & has_c[src] & (cid[src] == cid[dst])
    own = torch.bincount(src[same], minlength=N).float()
    # n_distinct[v] = number of DISTINCT communities v's neighbours belong to
    #   (N*r <= 3.5e8 on epinions => safe in int64)
    pair = torch.unique(src[ok].to(torch.int64) * r + cid[dst][ok].to(torch.int64))
    n_distinct = torch.bincount(pair // r, minlength=N).float()

    degc = deg.clamp(min=1.0)
    my_size, my_need = csize[cid], need[cid]
    extra = torch.stack([
        torch.log1p(my_size),                        # size of v's community
        torch.log1p(my_need),                        # threshold that must be met
        1.0 / my_need,                               # value density: gain<=1 / cost=need
        (my_need <= 1.0).float(),                    # indicator for need==1
        own / degc,                                  # embed ratio
        n_distinct / float(max(r, 1)),               # community coverage of the neighbourhood
    ], dim=1)                                        # [N, 6]
    extra[~has_c] = 0.0

    blocks = [_std_cols(base), _std_cols(extra)]
    if include_hist:
        # ONLY here is the [N, r] memory cost paid
        H = torch.zeros(N, r)
        H.index_put_((src[ok], cid[dst][ok]), torch.ones(int(ok.sum())), accumulate=True)
        blocks.append(_std_cols(H / H.sum(1, keepdim=True).clamp(min=1.0)))
    out = torch.cat(blocks, dim=1)
    print(f"[Phase1] dac trung community BAT: d_in={out.size(1)} "
          f"(3 degree + 6 community{f' + {r} hist' if include_hist else ''}), "
          f"need==1 chiem {float((my_need <= 1.0).float().mean()) * 100:.1f}% node")
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Phase 1 runner
# ═══════════════════════════════════════════════════════════════════════════════

def run_phase1(
    graph: GraphData,
    communities: CommunityData,
    node_features: Optional[Tensor] = None,
    config: Optional[Phase1Config] = None,
    device: Optional[torch.device] = None,
    checkpoint_dir: str = "experiments/checkpoints",
    dataset_name: str = "graph",
    use_degree_proxy: bool = False,
    label_num_sim: int = 100,
    label_cache: Optional[str] = None,
    skip_training: bool = False,
    p1_label: str = "sigma",
    feat_community: bool = False,
    feat_hist: bool = False,
    alpha: Optional[float] = None,
) -> Tensor:
    """Full Phase 1 pipeline.

    Parameters
    ----------
    graph : GraphData
    communities : CommunityData
    node_features : Tensor [N, d_in] | None
        If None, structural features are auto-built.
    config : Phase1Config | None
    device : torch.device | None
    checkpoint_dir : str
    dataset_name : str
    use_degree_proxy : bool
        Use degree as spread proxy instead of MC (faster for large graphs).
    label_num_sim : int
        MC simulations per node for label generation.
    label_cache : str | None
        Cache nhan tren dia, CHI dung cho p1_label="sigma".  Nhanh "f"/"cov"
        goi compute_node_coverage_labels, khong lien quan.
    p1_label : str
        Nhan huan luyen Phase 1:
          "sigma" -- sigma({v}) vo huong                       (hanh vi CU)
          "f"     -- F({v}) = sum_i Y_cov[v,i], vo huong       (dung objective)
          "cov"   -- Y_cov[v, :] vector [N, r]                 (rank cao, cho 3a)
    feat_community : bool
        Ghep 6 dac trung cau truc community vao input (|C|, need, 1/need,
        need==1, own/deg, n_distinct).  d_in: 3 -> 9.
    feat_hist : bool
        Ghep them histogram lang gieng/community.  d_in += r.
        NANG tren epinions (r = 4587).

    Returns
    -------
    h_v : Tensor [N, d]   Node embeddings ready for Phase 2.
    """
    if p1_label not in ("sigma", "f", "cov"):
        raise ValueError(f"p1_label phai la sigma|f|cov, nhan duoc {p1_label!r}")
    cfg = config or Phase1Config()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase1] Running on device: {dev}")

    # --- Node features ---
    if node_features is None:
        print("[Phase1] No node features provided — using structural features")
        node_features = build_node_features(
            graph,
            communities if feat_community else None,
            alpha=alpha,
            include_hist=feat_hist,
        )
    in_channels = node_features.size(1)
    print(f"[Phase1] Node features: [N={graph.num_nodes}, d_in={in_channels}]")

    # --- Labels (skipped when not training the encoder) ---
    labels, out_dim = None, 1
    if not skip_training:
        if p1_label == "sigma":
            labels = compute_node_spread_labels(
                graph,
                num_simulations=label_num_sim,
                device=dev,
                use_degree_proxy=use_degree_proxy,
                cache_path=label_cache,
            )
        else:
            if use_degree_proxy:
                raise ValueError(
                    "use_degree_proxy=True khong tuong thich voi p1_label="
                    f"{p1_label!r}: degree proxy chi sinh duoc nhan sigma. "
                    "Bo --degree_proxy hoac dung --p1_label sigma."
                )
            Y = compute_node_coverage_labels(
                graph, communities,
                num_simulations=label_num_sim,
                device=dev,
                alpha=alpha,
            )
            if p1_label == "f":
                labels = Y.sum(1)          # [N]  = F({v})
            else:
                labels = Y                 # [N, r]
                out_dim = Y.size(1)
        print(f"[Phase1] nhan = {p1_label!r}  shape={tuple(labels.shape)}  "
              f"out_dim={out_dim}")

    # --- Train ---
    trainer = Phase1Trainer(
        in_channels=in_channels,
        config=cfg,
        device=dev,
        out_dim=out_dim,
    )

    if skip_training:
        # [ABL gatv2_raw] isolate the value of TRAINING the representation:
        # keep the GATv2 architecture/dim but use random-initialised weights.
        print("[Phase1][ABL gatv2_raw] SKIP training — using random-init GATv2 encoder")
    else:
        print(f"[Phase1] Training GATv2 for up to {cfg.n_epochs} epochs...")
        t0 = time.perf_counter()
        losses = trainer.fit(
            node_features,
            graph.edge_index,
            labels,
        )
        elapsed = time.perf_counter() - t0
        print(f"[Phase1] Training done: {len(losses)} epochs, "
              f"best_loss={min(losses):.6f}, t={elapsed:.1f}s")

    # --- Extract embeddings ---
    h_v = trainer.encode(node_features, graph.edge_index)
    print(f"[Phase1] h_v shape: {tuple(h_v.shape)}")

    # --- Save checkpoint ---
    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(checkpoint_dir, f"phase1_{dataset_name}.pt")
    trainer.save(ckpt_path)
    torch.save(h_v.cpu(), os.path.join(checkpoint_dir, f"h_v_{dataset_name}.pt"))
    print(f"[Phase1] Saved checkpoint: {ckpt_path}")

    return h_v


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke test
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    try:
        from torch_geometric.nn import GATv2Conv  # noqa
    except ImportError:
        print("[SKIP] torch_geometric not installed")
        return

    from core.types import CommunityData, GraphData

    torch.manual_seed(0)
    N = 30
    src = torch.randint(0, N, (100,))
    dst = torch.randint(0, N, (100,))
    mask = src != dst
    ei = torch.stack([src[mask], dst[mask]])
    g = GraphData(edge_index=ei, num_nodes=N)

    comms = [[i for i in range(0, 10)],
             [i for i in range(10, 20)],
             [i for i in range(20, 30)]]
    n2c = {v: c for c, ms in enumerate(comms) for v in ms}
    communities = CommunityData(communities=comms, node_to_community=n2c)

    cfg = Phase1Config(hidden_channels=16, num_layers=2, heads=4,
                       n_epochs=3, patience=10, log_every=0)
    h_v = run_phase1(
        g, communities,
        config=cfg,
        use_degree_proxy=True,
        checkpoint_dir="/tmp/gim_test_phase1",
        dataset_name="test",
    )
    assert h_v.shape == (N, 16)
    print(f"✓ run_phase1 smoke test: h_v={tuple(h_v.shape)}")


if __name__ == "__main__":
    _smoke_test()
