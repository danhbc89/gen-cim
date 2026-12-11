r"""
phase2_alloc_init.py -- khoi tao D_traj theo HAI TRUC DOC LAP.

Tai sao file nay ton tai
────────────────────────
Pool khoi tao hien tai (``phase2_trajectory.py:914-946``) la

    2 strong + 4 community + 28 good_random + 8 semi_random  =  42

trong do 36/42 = 86% la ngau nhien tren NODE.  Duoi muc tieu

    F(S) = sum_c Pr[ sigma_c(S) >= alpha*|c| ]

rai k hat tren |C| community thi xac suat co community nao nhan du
``cost(c) = max(1, ceil(alpha*|c|))`` hat gan nhu bang 0.  Do la ly do DEM
DUOC cua chuyen "D_traj du k hat nhung hau het mau co L = 0" (tren LFR r50:
2/190 mau co L > 0).  Khong phai thieu mau, ma la 86% ngan sach tieu trong
vung ``F ~ 0``.

Lay mau ``a`` DEU TREN SIMPLEX mac dung benh do.  Nen moi ho trong file nay
deu sinh ``a`` theo cach "cap DU cho mot tap con kha thi TRUOC, roi moi rai
phan du".  Hau qua: ``L > 0`` THEO CAU TRUC cho moi mau, khong phai nho may.

Hai truc, co y tach roi
───────────────────────
Truc 1 -- CAP PHAT: vector ``a_c`` voi ``sum_c a_c = k``.
Truc 2 -- CHON NODE: giu ``a`` co dinh, doi quy tac chon node trong community.

Khong tach hai truc nay thi Phase 3 hoc tuong quan "heuristic X <-> diem cua
X" thay vi hoc cau truc nghiem.

Mot quy tac SUY RA TU MUC TIEU, khong phai tuy chon
───────────────────────────────────────────────────
Voi community da cap DU (``a_c >= cost(c)``), community do dong gop dung 1
diem TAT DINH -- chon node nao BEN TRONG khong he doi dong gop do.  Chon node
chi con anh huong qua lan truyen RA NGOAI.
Voi community cap THIEU (``a_c < cost(c)``), thu duy nhat con cua lai la
cascade NOI BO day no qua nguong.

=> picker dung phai KHAC NHAU cho hai truong hop:
      a_c >= cost(c)  ->  uu tien ``cross_deg`` (node cau noi)
      a_c <  cost(c)  ->  uu tien ``intra_deg`` co degree-discount
Day la ``pick="auto"``, mac dinh cua file nay.  Luu y rationale bridge o
``phase2_trajectory.py:792-795`` duoc viet cho muc tieu CU
``F = sum_c log(1+sigma_c)`` ("one node in each of C communities contributes
0.69C"); duoi muc tieu nguong, kich hoat MOT node trong mot community dong
gop dung 0.  Bien do do duoc: kenh lan truyen ~0.0018 F/node tren
ca-grqc-mc10 so voi 0.2 F/hat cua viec hoan tat nguong (~110 lan kem hon).
Nen bridge chi co gia khi no HOAN TAT mot nguong -- tuc dung o community da
fund, dung nhu quy tac tren.

Tautology guard (mandatory)
───────────────────────────
A plain cheapest-first cover plan must never enter the pool: if it did, the
model would be handed the packing solution rather than having to learn the
ordering, and any statement about the pool reaching a given coverage level
would hold by construction.  This file enforces that:

  * no family constructs a cheapest-first plan directly;
  * every allocation ``a`` produced here is compared against
    ``greedy_cover_alloc`` (an independent reimplementation of cheapest-first)
    and DROPPED if it matches exactly.

The pool therefore contains plans that fund some communities while the plain
cheapest-first plan itself is absent, so the model has to recover the
cheapest-first ordering from examples of arbitrarily funded subsets.  That is
the axis with measurable headroom: on ca-grqc-mc10 at k=20 the spread of the
community-selection axis is 0.0962 = 14.8 sigma, within which greedy wins
only by a lucky index tie-break.

Operational notes
─────────────────
``phase2_trajectory.py`` is not modified by this module;
``_pick_within_community`` is imported rather than reimplemented, so the
member-selection step stays identical to the one used elsewhere.  The pool is
injected through the existing ``seed_sets_override`` hook.

This module is OFF by default (``--p2_alloc_init off``) and is not used by any
reported result.
"""

from __future__ import annotations

import math as _math
import random as _random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

# See the note of the same name in ``neighbor_transfer.py``: running this file
# directly leaves ``core.types`` off sys.path and the fallback hits ``pass``.
if __package__ in (None, ""):                                  # pragma: no cover
    import os as _os
    import sys as _sys
    _sys.path.insert(
        0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

try:
    from core.types import CommunityData, GraphData, SeedSet
except ImportError:                                            # pragma: no cover
    try:
        from src.core.types import CommunityData, GraphData, SeedSet  # type: ignore
    except ImportError:
        pass

# Reuse the already unit-tested picker rather than reimplementing it.
try:
    from phases.phase2_trajectory import _pick_within_community
except ImportError:                                            # pragma: no cover
    try:
        from phase2_trajectory import _pick_within_community   # type: ignore
    except ImportError:
        from src.phases.phase2_trajectory import _pick_within_community  # type: ignore

try:
    from phases.neighbor_transfer import (
        ORPHAN_COMM,
        alloc_of,
        certificate_level,
        community_costs,
        transfer_structures,
    )
except ImportError:                                            # pragma: no cover
    from neighbor_transfer import (                            # type: ignore
        ORPHAN_COMM,
        alloc_of,
        certificate_level,
        community_costs,
        transfer_structures,
    )


PICK_MODES: Tuple[str, ...] = (
    "auto", "intra_deg", "intra_nodisc", "degree", "kcore", "bridge", "random",
)


# ═══════════════════════════════════════════════════════════════════════════════
#  Structural utilities
# ═══════════════════════════════════════════════════════════════════════════════

def global_degree(graph: "GraphData") -> List[int]:
    """Bac toan cuc, dem phia nguon (cung quy uoc voi ``transfer_structures``)."""
    n = int(graph.num_nodes)
    deg = [0] * n
    if int(graph.num_edges) > 0:
        for u in graph.edge_index[0].tolist():
            if 0 <= u < n:
                deg[u] += 1
    return deg


def kcore_in_community(
    members: Sequence[int],
    intra_adj: Sequence[Sequence[int]],
) -> Dict[int, int]:
    """k-shell cua subgraph CAM SINH tren ``members``, boc dan.

    Chi dung canh noi bo: k-shell toan cuc bi hub lien community lam nhieu,
    con day ta can "nhan dac cua chinh community nay".
    """
    mset = set(int(v) for v in members)
    deg: Dict[int, int] = {
        v: sum(1 for w in intra_adj[v] if w in mset) for v in mset
    }
    shell: Dict[int, int] = {}
    cur = 0
    remaining = dict(deg)
    while remaining:
        cur = max(cur, min(remaining.values()))
        peeled = [v for v, d in remaining.items() if d <= cur]
        if not peeled:
            cur += 1
            continue
        for v in peeled:
            shell[v] = cur
            del remaining[v]
            for w in intra_adj[v]:
                if w in remaining:
                    remaining[w] -= 1
    return shell


def greedy_cover_alloc(
    communities: "CommunityData",
    k: int,
    cost: Sequence[int],
) -> Dict[int, int]:
    """INDEPENDENT reimplementation of the cheapest-first allocation.

    Used ONLY as the tautology guard: every ``a`` produced by this file is
    compared against the result here and dropped if it matches exactly.  This
    function must NOT be used to generate training samples.

    It mirrors the three steps of a plain cheapest-first cover:
      1-2. fund cheapest-first, ``break`` at the first community that is no
           longer affordable (costs do not decrease along ``order``, so
           nothing later can fit either);
      3.   put any remainder into the cheapest still-unfunded community.
    (Buoc 4 -- pad theo intra-degree toan cuc -- khong anh huong ``a`` theo
    community nen khong can mo phong o day.)
    """
    comms = communities.communities
    sizes = [len(c) for c in comms]
    order = sorted(range(len(comms)), key=lambda ci: (cost[ci], sizes[ci], ci))

    alloc: Dict[int, int] = {}
    spent = 0
    for ci in order:
        c = int(cost[ci])
        if spent + c > k:
            break
        alloc[ci] = c
        spent += c
    if spent < k:
        for ci in order:
            if ci in alloc:
                continue
            add = min(k - spent, sizes[ci])
            if add <= 0:
                continue
            alloc[ci] = add
            spent += add
            break
    return alloc


# ═══════════════════════════════════════════════════════════════════════════════
#  AXIS 1 -- allocation
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AllocPlan:
    """Mot ke hoach cap phat + xuat xu cua no.

    ``alloc[ci] = so hat tra cho community ci``.  Bat buoc
    ``sum(alloc.values()) == k`` -- duoc assert o ``materialise_alloc``.
    """

    alloc: Dict[int, int]
    family: str
    label: str
    funded: Tuple[int, ...] = ()
    leftover_to: Tuple[int, ...] = ()
    meta: Dict = field(default_factory=dict)

    @property
    def spent(self) -> int:
        return sum(int(v) for v in self.alloc.values())

    def __repr__(self) -> str:
        return (
            f"AllocPlan({self.label}, |T|={len(self.funded)}, "
            f"spent={self.spent}, du->{list(self.leftover_to)})"
        )


def _sample_feasible_subset(
    order_weights: Sequence[Tuple[int, float]],
    k: int,
    cost: Sequence[int],
    rng: "_random.Random",
) -> List[int]:
    """Lay mau mot tap con kha thi ``T`` (``sum_{c in T} cost(c) <= k``).

    Lay mau KHONG HOAN LAI voi trong so ``w_c`` cho truoc, roi them lan luot
    while budget remains.  Unlike greedy, there is no ``break``: the walk
    continues, so an expensive community can be skipped while a cheaper one
    further along is still taken -- that is where this DIFFERS from
    cheapest-first.
    """
    pool = list(order_weights)
    chosen: List[int] = []
    spent = 0
    while pool:
        tot = sum(w for _, w in pool)
        if tot <= 0.0:
            pick_i = rng.randrange(len(pool))
        else:
            x = rng.random() * tot
            acc = 0.0
            pick_i = len(pool) - 1
            for i, (_, w) in enumerate(pool):
                acc += w
                if x <= acc:
                    pick_i = i
                    break
        ci, _w = pool.pop(pick_i)
        c = int(cost[ci])
        if spent + c <= k:
            chosen.append(int(ci))
            spent += c
    return chosen


def plan_random_funded_subset(
    communities: "CommunityData",
    k: int,
    cost: Sequence[int],
    rng: "_random.Random",
    cost_bias: float = 1.0,
    spread_leftover: bool = False,
    label: str = "rfs",
) -> AllocPlan:
    """Ho A' -- cap DU cho mot tap con NGAU NHIEN kha thi.

    This family reaches ``L > 0`` structurally while never being the plain
    cheapest-first plan itself, so it does not make any coverage statement
    hold by construction (see the "Tautology guard" block at the top).

    ``cost_bias`` dieu khien trong so lay mau ``w_c = cost(c)^(-cost_bias)``:
      0.0 -> deu tren moi community.  Tren dataset co chi phi rat lech
             (lastfm: 8, 27, 29, 29, 32, ..., 786) thi gan nhu luon nhan
             community dat truoc => ``L`` nho.
      1.0 -> nghieng ve community re (mac dinh).  Giu ``L`` cao ma van ngau
             nhien ve thu tu, tuc khong phai greedy.
    Phan du duoc DON vao mot community chua fund (``spread_leftover=False``)
    hoac rai (``True``).  Mac dinh don, vi do la cau hinh do duoc tot hon:
    tren lfr_comm-r50 vi tri phan du do duoc ``+0.1945`` (``z = 16``) -- truc
    manh nhat trong toan bo dot kiem tra -- va tap trung hon rai ~8 lan tren
    moi don vi thieu.
    """
    comms = communities.communities
    sizes = [len(c) for c in comms]
    w = [
        (ci, (1.0 / max(1.0, float(cost[ci])) ** cost_bias))
        for ci in range(len(comms))
    ]
    T = _sample_feasible_subset(w, k, cost, rng)

    alloc: Dict[int, int] = {int(ci): int(cost[ci]) for ci in T}
    spent = sum(alloc.values())
    leftover = k - spent
    to: List[int] = []

    if leftover > 0:
        unfunded = [ci for ci in range(len(comms))
                    if ci not in alloc and sizes[ci] > 0]
        rng.shuffle(unfunded)
        if spread_leftover and len(unfunded) >= 2:
            for ci in unfunded:
                if leftover <= 0:
                    break
                add = min(leftover, sizes[ci], max(1, leftover // 2))
                alloc[int(ci)] = alloc.get(int(ci), 0) + int(add)
                leftover -= int(add)
                to.append(int(ci))
        else:
            for ci in unfunded:
                if leftover <= 0:
                    break
                add = min(leftover, sizes[ci])
                alloc[int(ci)] = alloc.get(int(ci), 0) + int(add)
                leftover -= int(add)
                to.append(int(ci))

    return AllocPlan(
        alloc=alloc, family="rfs",
        label=f"{label}_cb{cost_bias:g}",
        funded=tuple(sorted(int(c) for c in T)),
        leftover_to=tuple(to),
        meta={"leftover": k - spent, "unspent": leftover,
              "cost_bias": float(cost_bias),
              "spread_leftover": bool(spread_leftover)},
    )


def plan_residual_concentrated(
    base: Dict[int, int],
    communities: "CommunityData",
    k: int,
    cost: Sequence[int],
    target: int,
) -> AllocPlan:
    """Ho B -- giu phan cap du, DON toan bo phan du vao DUNG MOT community.

    ``target`` la community nhan phan du.  Goi ham nay nhieu lan voi
    ``target`` khac nhau de quet truc dat-phan-du; day la truc do duoc
    ``+0.1945`` (``z = 16``) tren lfr_comm-r50.
    """
    sizes = [len(c) for c in communities.communities]
    alloc = {int(ci): int(v) for ci, v in base.items() if int(v) > 0}
    spent = sum(alloc.values())
    leftover = k - spent
    to: List[int] = []
    if leftover > 0:
        room = sizes[target] - alloc.get(int(target), 0)
        add = max(0, min(leftover, room))
        if add > 0:
            alloc[int(target)] = alloc.get(int(target), 0) + int(add)
            leftover -= int(add)
            to.append(int(target))
    return AllocPlan(
        alloc=alloc, family="resc", label=f"resc_c{target}",
        funded=tuple(sorted(int(ci) for ci, v in base.items()
                            if int(v) >= int(cost[ci]))),
        leftover_to=tuple(to),
        meta={"target": int(target), "unspent": leftover},
    )


def plan_residual_spread(
    base: Dict[int, int],
    communities: "CommunityData",
    k: int,
    cost: Sequence[int],
    targets: Sequence[int],
    ratios: Sequence[float],
) -> AllocPlan:
    """Ho C -- giu phan cap du, RAI phan du theo ``ratios`` (25/75, 50/50, deu).

    Doi chung truc tiep voi ho B.  KHONG gia dinh truoc ben nao thang: so do
    duoc tren lfr_comm-r50 nghieng ve TAP TRUNG (4 hat o hut-3 cho 21.8%, o
    hut-4 chi 2.7%), nhung do la mot dataset va mot ``k``.
    """
    sizes = [len(c) for c in communities.communities]
    alloc = {int(ci): int(v) for ci, v in base.items() if int(v) > 0}
    spent = sum(alloc.values())
    leftover = k - spent
    tot = sum(float(r) for r in ratios) or 1.0
    to: List[int] = []

    parts = [int(_math.floor(leftover * float(r) / tot)) for r in ratios]
    # give the rounding remainder back to the first target that still has room
    rem = leftover - sum(parts)
    for i in range(len(parts)):
        if rem <= 0:
            break
        parts[i] += 1
        rem -= 1

    for ci, part in zip(targets, parts):
        if part <= 0:
            continue
        room = sizes[int(ci)] - alloc.get(int(ci), 0)
        add = max(0, min(int(part), room))
        if add > 0:
            alloc[int(ci)] = alloc.get(int(ci), 0) + int(add)
            leftover -= int(add)
            to.append(int(ci))

    tag = "-".join(f"{int(round(100*float(r)/tot))}" for r in ratios)
    return AllocPlan(
        alloc=alloc, family="ress", label=f"ress_{tag}",
        funded=tuple(sorted(int(ci) for ci, v in base.items()
                            if int(v) >= int(cost[ci]))),
        leftover_to=tuple(to),
        meta={"targets": [int(c) for c in targets],
              "ratios": [float(r) for r in ratios],
              "unspent": leftover},
    )


def plan_near_miss(
    base: Dict[int, int],
    communities: "CommunityData",
    k: int,
    cost: Sequence[int],
    recipient: int,
    donor: int,
) -> Optional[AllocPlan]:
    """Ho NM -- dat ``recipient`` o DUNG ``cost - 1``, phan du don vao ``donor``.

    Vi sao can mot ho rieng cho viec nay
    ────────────────────────────────────
    Do duoc tren lfr_comm-r50 (probe_dtraj, 67 mau): nguon cho ``loss = 0``
    co o 66/67 mau, nhung nguoi nhan ``gain = 1`` chi co o 2/67 -- va ca hai
    deu thuoc pool CU.  Nut co chai la nguoi nhan, khong phai nguon cho.

    Ly do la so hoc: ``gain = 1`` doi ``a_{c} + 1 == cost(c)``, con moi ke
    hoach rfs/resc/ress dat ``a`` HOAC 0 HOAC dung ``cost``.  Voi
    ``cost_min = 5`` (community nho nhat 10 node) thi khong co ``cost = 1``
    nao, nen ``a = 0`` khong bao gio cho ``gain = 1``.  Ket qua: bac A rong,
    va Stage B khong co duong nao tang phan tat dinh -- dung tinh huong
    ``+0.0000`` da do tren lfr_comm-r120.

    Ho nay pha the bang cach dat ``a_recipient = cost - 1`` co y:
      * ``recipient`` => ``gain = 1`` (dung mot hat nua la du nguong);
      * ``donor``     => thieu nguong nen ``a != cost`` => ``loss = 0``;
      * ``recipient != donor`` nen cap do KHONG bi loai o
        ``neighbor_transfer.py:555``.
    => ton tai DUNG mot move bac A, va move do dua ``L`` len mot bac.

    This is not circular: the plan has ``L = L(base)``, i.e. BELOW the
    cheapest-first level, and exactly one climbing move is needed to match it.
    The model still has to find that move; all we do is make it EXIST.

    Tra ``None`` neu khong du phan du de dat ``cost - 1``, hoac neu hai muc
    tieu trung nhau -- goi ben ngoai phai kiem.
    """
    if int(recipient) == int(donor):
        return None
    sizes = [len(c) for c in communities.communities]
    alloc = {int(ci): int(v) for ci, v in base.items() if int(v) > 0}
    spent = sum(alloc.values())
    leftover = k - spent
    need = int(cost[int(recipient)]) - 1 - alloc.get(int(recipient), 0)
    if need <= 0:
        # ``recipient`` is already at >= cost-1; adding more would make it funded and lose
        # dung tinh chat ta can.
        return None
    if need > leftover:
        return None
    if alloc.get(int(recipient), 0) + need > sizes[int(recipient)]:
        return None
    alloc[int(recipient)] = alloc.get(int(recipient), 0) + need
    leftover -= need

    # The remaining budget MUST leave at least 1 seed on the ``donor``, otherwise
    # no source with ``loss = 0`` would remain and tier A would be empty again.
    if leftover <= 0:
        return None
    room = sizes[int(donor)] - alloc.get(int(donor), 0)
    add = max(0, min(leftover, room))
    if add <= 0:
        return None
    # The ``donor`` must not end up over its threshold: if it did, ``loss = 1``.
    if alloc.get(int(donor), 0) + add >= int(cost[int(donor)]):
        add = int(cost[int(donor)]) - 1 - alloc.get(int(donor), 0)
        if add <= 0:
            return None
    alloc[int(donor)] = alloc.get(int(donor), 0) + int(add)
    leftover -= int(add)

    # The REMAINING budget must be fully assigned here.  If any were left over,
    # ``materialise_alloc`` would pad by GLOBAL intra-degree -- a blind choice
    # ``cost`` -- and it could accidentally give ``recipient`` enough, breaking exactly
    # the property just built.  So spread the rest over other communities, each capped at
    # ``cost - 1`` so that no additional community crosses its threshold.
    if leftover > 0:
        for ci in sorted(range(len(sizes)),
                         key=lambda x: (int(cost[x]), sizes[x], x)):
            if leftover <= 0:
                break
            ci = int(ci)
            if ci == int(recipient):
                continue            # adding here would lose ``gain = 1``
            cur = alloc.get(ci, 0)
            if cur >= int(cost[ci]):
                continue            # already at threshold, adding changes nothing
            cap = min(int(cost[ci]) - 1, sizes[ci])
            room = cap - cur
            if room <= 0:
                continue
            take = min(leftover, room)
            alloc[ci] = cur + int(take)
            leftover -= int(take)

    return AllocPlan(
        alloc=alloc, family="nm",
        label=f"nm_r{int(recipient)}_d{int(donor)}",
        funded=tuple(sorted(int(ci) for ci, v in base.items()
                            if int(v) >= int(cost[ci]))),
        leftover_to=(int(recipient), int(donor)),
        meta={"recipient": int(recipient), "donor": int(donor),
              "a_recipient": int(alloc[int(recipient)]),
              "cost_recipient": int(cost[int(recipient)]),
              "a_donor": int(alloc[int(donor)]),
              "cost_donor": int(cost[int(donor)]),
              "unspent": int(leftover)},
    )


def plan_structured_random(
    communities: "CommunityData",
    k: int,
    cost: Sequence[int],
    rng: "_random.Random",
    min_funded: int = 1,
) -> AllocPlan:
    """Ho F -- ngau nhien CO RANG BUOC, khong phai deu tren simplex.

    Rang buoc: phai cap DU cho it nhat ``min_funded`` community truoc khi rai.
    Khong co rang buoc nay thi mau roi vao vung ``F ~ 0`` (xem khoi dau file:
    36/42 pool hien tai, 2/190 mau co ``L > 0`` tren r50).
    """
    comms = communities.communities
    sizes = [len(c) for c in comms]
    affordable = [ci for ci in range(len(comms)) if int(cost[ci]) <= k]
    rng.shuffle(affordable)

    alloc: Dict[int, int] = {}
    spent = 0
    n_funded = 0
    for ci in affordable:
        if n_funded >= min_funded:
            break
        c = int(cost[ci])
        if spent + c <= k:
            alloc[int(ci)] = c
            spent += c
            n_funded += 1

    # scatter the remainder into random pieces
    leftover = k - spent
    pool = [ci for ci in range(len(comms)) if sizes[ci] > 0]
    rng.shuffle(pool)
    i = 0
    guard = 0
    while leftover > 0 and pool and guard < 10 * len(pool) + 50:
        guard += 1
        ci = pool[i % len(pool)]
        i += 1
        room = sizes[ci] - alloc.get(int(ci), 0)
        if room <= 0:
            continue
        add = rng.randint(1, max(1, min(room, leftover)))
        alloc[int(ci)] = alloc.get(int(ci), 0) + int(add)
        leftover -= int(add)

    return AllocPlan(
        alloc=alloc, family="srand", label="srand",
        funded=tuple(sorted(int(ci) for ci, v in alloc.items()
                            if int(v) >= int(cost[ci]))),
        leftover_to=(),
        meta={"min_funded": int(min_funded), "unspent": leftover},
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  AXIS 2 -- picking nodes inside a community
# ═══════════════════════════════════════════════════════════════════════════════

def pick_members(
    mode: str,
    members: Sequence[int],
    m: int,
    intra_deg: Sequence[int],
    intra_adj: Sequence[Sequence[int]],
    cross_deg: Sequence[int],
    deg_all: Sequence[int],
    taken: Set[int],
    funded: bool,
    rng: Optional["_random.Random"] = None,
) -> Set[int]:
    """Chon ``m`` node trong ``members``.  CHI tieu chi thay doi, khong phai ``m``.

    ``mode="auto"`` ap dung quy tac suy ra tu muc tieu (xem dau file):
        ``funded=True``  -> ``bridge``     (dong gop noi bo da la 1, tat dinh;
                                            chi con lan truyen ra ngoai)
        ``funded=False`` -> ``intra_deg``  (chi con cascade noi bo de qua nguong)

    ``mode="intra_deg"`` reuses the shared ``_pick_within_community`` helper,
    so its output is comparable node by node with the other initialisers.
    """
    cand = [int(v) for v in members if int(v) not in taken]
    if m <= 0 or not cand:
        return set()
    if m >= len(cand):
        return set(cand)

    if mode == "auto":
        mode = "bridge" if funded else "intra_deg"

    if mode == "intra_deg":
        return _pick_within_community(
            list(members), m, list(intra_deg), [list(a) for a in intra_adj],
            taken, True)
    if mode == "intra_nodisc":
        return _pick_within_community(
            list(members), m, list(intra_deg), [list(a) for a in intra_adj],
            taken, False)
    if mode == "degree":
        cand.sort(key=lambda v: (-deg_all[v], v))
        return set(cand[:m])
    if mode == "kcore":
        shell = kcore_in_community(members, intra_adj)
        cand.sort(key=lambda v: (-shell.get(v, 0), -intra_deg[v], v))
        return set(cand[:m])
    if mode == "bridge":
        cand.sort(key=lambda v: (-cross_deg[v], -intra_deg[v], v))
        return set(cand[:m])
    if mode == "random":
        if rng is None:
            raise ValueError("pick_members: mode 'random' can rng")
        return set(rng.sample(cand, m))
    raise ValueError(f"pick_members: khong hieu mode '{mode}'; chon trong {PICK_MODES}")


def materialise_alloc(
    graph: "GraphData",
    communities: "CommunityData",
    k: int,
    plan: AllocPlan,
    cost: Sequence[int],
    pick: str = "auto",
    rng: Optional["_random.Random"] = None,
    struct: Optional[Tuple[Sequence[int], Sequence[int]]] = None,
    intra_adj: Optional[Sequence[Sequence[int]]] = None,
    deg_all: Optional[Sequence[int]] = None,
    strict_budget: bool = True,
) -> Tuple["SeedSet", Dict]:
    """``AllocPlan`` -> ``SeedSet``, kem meta.  Assert ``|S| == k``.

    Day la diem P0 trong thu tu trien khai: moi initializer phai tra ve dung
    ``k`` hat, khong trung node, khong node ngoai do thi.  Kiem o DAY mot lan
    thay vi tin tung ho.

    Khi ``|S| < k`` sau khi da duyet het ``alloc`` (vi community het cho), ta
    pad by global ``intra_deg`` and set ``meta["padded"] = True``.  A padded
    row is CONTAMINATED: the padding path is not independent of the modes
    being measured, so padded rows must be counted separately.
    """
    n = int(graph.num_nodes)
    comms = communities.communities

    if struct is None:
        intra_deg, cross_deg = transfer_structures(graph, communities)
    else:
        intra_deg, cross_deg = struct

    if intra_adj is None:
        intra_adj_l: List[List[int]] = [[] for _ in range(n)]
        n2c = communities.node_to_community
        if int(graph.num_edges) > 0:
            src_l = graph.edge_index[0].tolist()
            dst_l = graph.edge_index[1].tolist()
            for u, v in zip(src_l, dst_l):
                if 0 <= u < n:
                    cu = n2c.get(u, -1)
                    if cu >= 0 and cu == n2c.get(v, -2):
                        intra_adj_l[u].append(v)
    else:
        intra_adj_l = [list(a) for a in intra_adj]

    if deg_all is None:
        deg_all = global_degree(graph)

    selected: Set[int] = set()
    per_comm: Dict[int, int] = {}

    # Canonical visiting order ``(cost, size, ci)``, shared with every other
    # routine that walks communities by price.
    for ci in sorted(plan.alloc, key=lambda x: (int(cost[x]), len(comms[x]), int(x))):
        m = int(plan.alloc[ci])
        if m <= 0:
            continue
        is_funded = m >= int(cost[ci])
        got = pick_members(
            pick, comms[ci], m, intra_deg, intra_adj_l, cross_deg,
            deg_all, selected, is_funded, rng,
        )
        selected.update(got)
        per_comm[int(ci)] = len(got)

    padded = False
    if len(selected) < k:
        padded = True
        for v in sorted(range(n), key=lambda x: (-intra_deg[x], x)):
            if len(selected) >= k:
                break
            selected.add(int(v))

    if len(selected) > k:
        # Can only happen when ``plan.spent > k``; that is a planning bug and must
        # not be silently trimmed.
        raise AssertionError(
            f"materialise_alloc: |S|={len(selected)} > k={k} "
            f"(plan.spent={plan.spent}, label={plan.label})")

    if strict_budget and len(selected) != k:
        raise AssertionError(
            f"materialise_alloc: |S|={len(selected)} != k={k} "
            f"(label={plan.label}); do thi chi co {n} node?")

    for v in selected:
        if not (0 <= int(v) < n):
            raise AssertionError(f"node {v} ngoai do thi (N={n})")

    S = SeedSet(nodes=set(int(v) for v in selected))
    meta = {
        "family": plan.family,
        "label": plan.label,
        "pick": pick,
        "alloc": {int(a): int(b) for a, b in plan.alloc.items()},
        "alloc_realised": per_comm,
        "plan_spent": plan.spent,
        "padded": padded,
        "funded": list(plan.funded),
        "leftover_to": list(plan.leftover_to),
        "L": certificate_level(S, communities, cost=cost),
        "hash": hash(frozenset(S.nodes)),
    }
    meta.update({f"plan_{a}": b for a, b in plan.meta.items()})
    return S, meta


# ═══════════════════════════════════════════════════════════════════════════════
#  Pool -- combining the two axes by quota
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_QUOTAS: Dict[str, float] = {
    "rfs":    0.20,   # cap du tap con ngau nhien
    "resc":   0.15,   # don phan du
    "ress":   0.10,   # rai phan du  (doi chung cua resc)
    "nm":     0.15,   # mot community o DUNG cost-1 => ton tai move bac A
    "intraq": 0.20,   # Truc 2: ``a`` co dinh, doi picker (gom bridge)
    "srand":  0.10,   # ngau nhien co rang buoc
    "nctrl":  0.10,   # DOI CHUNG AM: ngau nhien thuan, PHAI cho L = 0
}


def build_alloc_pool(
    graph: "GraphData",
    k: int,
    communities: "CommunityData",
    alpha: Optional[float] = None,
    n_total: int = 42,
    seed: int = 42,
    quotas: Optional[Dict[str, float]] = None,
    pick_modes: Sequence[str] = ("auto", "intra_deg", "bridge", "kcore", "degree"),
    forbid_greedy: bool = True,
    verbose: bool = False,
) -> Tuple[Dict[str, "SeedSet"], Dict[str, Dict]]:
    """Build a quota-based initialization pool; returns ``(seed_sets, meta)``.

    ``seed_sets`` uses the ``Dict[str, SeedSet]`` shape, so it can be passed
    straight to ``build_all_trajectories(..., seed_sets_override=...)`` with no
    change to ``phase2_trajectory.py``.

    ``forbid_greedy=True`` drops every plan whose ``alloc`` MATCHES
    ``greedy_cover_alloc`` exactly -- this is the tautology guard, independent
    of the one in ``init_seed_sets``.  The number of plans dropped is recorded
    in ``meta["__pool__"]["n_dropped_greedy"]``, and that count doubles as a
    diagnostic: if it is 0 on every dataset then ``cost_bias`` is too low ever
    to reach the greedy solution, while a very high count means ``cost_bias``
    is too high and the pool is merely regenerating greedy.

    ``nctrl`` is a deliberate NEGATIVE control: plain uniform sampling over
    nodes.  If it does NOT give ``L = 0`` on some dataset, then the assumption
    "random => F ~ 0" fails on that dataset and must be re-examined before any
    conclusion is drawn from it.
    """
    # alpha=None -> the alpha of the run.  Resolve it HERE rather than letting
    # community_costs resolve it, because meta["__pool__"]["alpha"] below logs
    # float(alpha): a None would both crash and -- if it slipped through --
    # label the whole pool with the wrong alpha.
    from utils.evaluation import resolve_alpha as _resolve_alpha
    alpha = _resolve_alpha(alpha)
    rng = _random.Random(seed)
    cost = community_costs(communities, alpha)
    struct = transfer_structures(graph, communities)
    deg_all = global_degree(graph)
    sizes = [len(c) for c in communities.communities]
    n_comm = len(communities.communities)

    q = dict(DEFAULT_QUOTAS if quotas is None else quotas)
    tot_q = sum(float(v) for v in q.values()) or 1.0
    want = {kk: max(0, int(round(n_total * float(vv) / tot_q)))
            for kk, vv in q.items()}

    greedy = greedy_cover_alloc(communities, k, cost) if forbid_greedy else {}
    greedy_key = tuple(sorted((int(a), int(b)) for a, b in greedy.items()))

    seed_sets: Dict[str, "SeedSet"] = {}
    metas: Dict[str, Dict] = {}
    seen: Set[frozenset] = set()
    n_drop_greedy = 0
    n_drop_dup = 0

    def _emit(plan: AllocPlan, pick: str, tag: str,
              family: Optional[str] = None) -> bool:
        """``family`` ghi de ``plan.family``.

        Ho ``intraq`` DUNG LAI doi tuong ``plan`` cua rfs/resc (do dinh nghia:
        giu ``a`` co dinh, chi doi picker), nen neu lay ``plan.family`` thi moi
        dong intraq bi dem vao rfs/resc.  Do la dung confound ma thiet ke hai
        truc dat ra de tranh: Truc 2 (doi picker) se bi cong vao thong ke cua
        Truc 1 (doi cap phat).
        """
        nonlocal n_drop_greedy, n_drop_dup
        if forbid_greedy:
            kk = tuple(sorted((int(a), int(b)) for a, b in plan.alloc.items()))
            if kk == greedy_key:
                n_drop_greedy += 1
                return False
        try:
            S, m = materialise_alloc(
                graph, communities, k, plan, cost, pick=pick, rng=rng,
                struct=struct, deg_all=deg_all)
        except AssertionError as exc:
            if verbose:
                print(f"  [skip] {tag}: {exc}")
            return False
        fs = frozenset(S.nodes)
        if fs in seen:
            # Two differently named families producing the SAME S are stored once; the
            # second source is recorded in the metadata of the first.
            n_drop_dup += 1
            for name, mm in metas.items():
                if mm.get("hash") == hash(fs):
                    mm.setdefault("also_from", []).append(tag)
                    break
            return False
        seen.add(fs)
        if family is not None:
            m["family"] = str(family)
            m["family_of_plan"] = str(plan.family)
        seed_sets[tag] = S
        metas[tag] = m
        return True

    # -- rfs family ------------------------------------------------------
    base_for_resc: Optional[AllocPlan] = None
    tries = 0
    made = 0
    while made < want.get("rfs", 0) and tries < 20 * max(1, want.get("rfs", 0)) + 50:
        tries += 1
        cb = rng.choice([1.0, 1.0, 1.0, 0.5, 0.0])
        plan = plan_random_funded_subset(communities, k, cost, rng, cost_bias=cb)
        if _emit(plan, "auto", f"rfs_{made}"):
            made += 1
            if base_for_resc is None or len(plan.funded) > len(base_for_resc.funded):
                base_for_resc = plan

    # Base for resc/ress: the UNDER-funded part of the best rfs plan.
    if base_for_resc is not None:
        base_funded = {int(ci): int(cost[ci]) for ci in base_for_resc.funded}
    else:
        base_funded = {}
    base_spent = sum(base_funded.values())
    unfunded_pool = [ci for ci in range(n_comm)
                     if ci not in base_funded and sizes[ci] > 0]
    unfunded_pool.sort(key=lambda ci: (int(cost[ci]), sizes[ci], ci))

    # -- resc family: sweep the remainder into one community at a time ----
    if base_spent < k and unfunded_pool:
        made = 0
        for ci in unfunded_pool:
            if made >= want.get("resc", 0):
                break
            plan = plan_residual_concentrated(
                base_funded, communities, k, cost, target=int(ci))
            if _emit(plan, "auto", f"resc_c{int(ci)}"):
                made += 1

    # -- ress family: spread the remainder over three ratios -------------
    if base_spent < k and len(unfunded_pool) >= 2:
        ratio_sets: List[Sequence[float]] = [
            (0.5, 0.5), (0.25, 0.75), (0.75, 0.25),
            (1 / 3, 1 / 3, 1 / 3),
        ]
        made = 0
        for rs in ratio_sets:
            if made >= want.get("ress", 0):
                break
            tgt = unfunded_pool[:len(rs)]
            if len(tgt) < len(rs):
                continue
            plan = plan_residual_spread(
                base_funded, communities, k, cost, tgt, rs)
            if _emit(plan, "auto", f"ress_{made}"):
                made += 1

    # -- nm family: put one community at EXACTLY cost-1 so tier A exists --
    # If the remainder of ``base_funded`` is below ``cost-1``, DROP one community
    # the most expensive one in the funded surplus to free budget.  That lowers ``L``
    # of the plan down one level -- deliberately: we want a plan ONE step short
    # of certification, not a plan that already reached it.
    if unfunded_pool:
        made = 0
        _by_cost_desc = sorted(base_funded.items(),
                               key=lambda x: (-int(cost[x[0]]), x[0]))
        for n_drop in (0, 1, 2):
            if made >= want.get("nm", 0):
                break
            _b = dict(base_funded)
            for ci_drop, _ in _by_cost_desc[:n_drop]:
                _b.pop(int(ci_drop), None)
            for i_r in range(min(3, len(unfunded_pool))):
                if made >= want.get("nm", 0):
                    break
                for i_d in range(min(4, len(unfunded_pool))):
                    if made >= want.get("nm", 0):
                        break
                    if i_r == i_d:
                        continue
                    plan = plan_near_miss(
                        _b, communities, k, cost,
                        recipient=int(unfunded_pool[i_r]),
                        donor=int(unfunded_pool[i_d]))
                    if plan is None:
                        continue
                    if _emit(plan, "auto",
                             f"nm_r{unfunded_pool[i_r]}_d{unfunded_pool[i_d]}"
                             + (f"_x{n_drop}" if n_drop else ""),
                             family="nm"):
                        made += 1

    # -- intraq family: HOLD ``a`` FIXED, vary the picker (axis 2) -------
    if base_for_resc is not None:
        made = 0
        for pm in pick_modes:
            if made >= want.get("intraq", 0):
                break
            if _emit(base_for_resc, pm, f"intraq_{pm}", family="intraq"):
                made += 1
        # If quota remains, repeat on a different resc plan so that axis 2 is not
        # measured on EXACTLY one ``a``.
        if unfunded_pool and made < want.get("intraq", 0):
            plan2 = plan_residual_concentrated(
                base_funded, communities, k, cost, target=int(unfunded_pool[0]))
            for pm in pick_modes:
                if made >= want.get("intraq", 0):
                    break
                if _emit(plan2, pm, f"intraq2_{pm}", family="intraq"):
                    made += 1

    # -- srand family ----------------------------------------------------
    made = 0
    tries = 0
    while made < want.get("srand", 0) and tries < 20 * max(1, want.get("srand", 0)) + 50:
        tries += 1
        plan = plan_structured_random(communities, k, cost, rng, min_funded=1)
        if _emit(plan, "auto", f"srand_{made}"):
            made += 1

    # -- nctrl family: NEGATIVE CONTROL, pure random over nodes ----------
    n_nodes = int(graph.num_nodes)
    made = 0
    tries = 0
    while made < want.get("nctrl", 0) and tries < 50:
        tries += 1
        nodes = set(rng.sample(range(n_nodes), min(k, n_nodes)))
        S = SeedSet(nodes=nodes)
        fs = frozenset(nodes)
        if fs in seen:
            continue
        seen.add(fs)
        tag = f"nctrl_{made}"
        seed_sets[tag] = S
        metas[tag] = {
            "family": "nctrl", "label": tag, "pick": "random",
            "alloc": {int(a): int(b) for a, b in alloc_of(S, communities).items()},
            "alloc_realised": {}, "plan_spent": len(nodes), "padded": False,
            "funded": [], "leftover_to": [],
            "L": certificate_level(S, communities, cost=cost),
            "hash": hash(fs),
        }
        made += 1

    metas["__pool__"] = {
        "k": int(k), "alpha": float(alpha), "n_total": int(n_total),
        "n_emitted": len(seed_sets), "seed": int(seed),
        "n_dropped_greedy": int(n_drop_greedy),
        "n_dropped_dup": int(n_drop_dup),
        "quotas": {a: float(b) for a, b in q.items()},
        "want": {a: int(b) for a, b in want.items()},
        "greedy_alloc": {int(a): int(b) for a, b in greedy.items()},
        "cost_min": int(min(cost)) if cost else 0,
        "cost_max": int(max(cost)) if cost else 0,
        "n_comm": int(n_comm),
    }

    if verbose:
        pp = metas["__pool__"]
        print(f"  [alloc_pool] k={k} |C|={n_comm} cost[{pp['cost_min']},"
              f"{pp['cost_max']}]  emitted={pp['n_emitted']}/{n_total}"
              f"  drop(greedy)={n_drop_greedy} drop(dup)={n_drop_dup}")
        byfam: Dict[str, List[int]] = {}
        for nm, mm in metas.items():
            if nm == "__pool__":
                continue
            byfam.setdefault(str(mm.get("family")), []).append(int(mm.get("L", 0)))
        for fam in sorted(byfam):
            Ls = byfam[fam]
            print(f"    {fam:7s} n={len(Ls):3d}  L: min={min(Ls)} "
                  f"max={max(Ls)} mean={sum(Ls)/len(Ls):.2f}")

    return seed_sets, metas


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke test -- not part of the pipeline; run this file as a script
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    import torch

    edges: List[Tuple[int, int]] = []
    # 5 communities x 6 nodes, each one a STAR (centre = base+0) => cost = 3.
    # Deliberately NOT a clique: in a clique every node has the same
    # ``intra_deg``, so EVERY picker returns the same set and the axis-2 check
    for base in (0, 6, 12, 18, 24):
        for i in range(1, 6):
            edges.append((base, base + i))
            edges.append((base + i, base))
    # The cross-community edge is attached to a LEAF (base+5), not to the centre:
    # that forces the ``bridge`` and ``intra_deg`` pickers to differ.
    for a, b in ((5, 11), (11, 17), (17, 23), (23, 29)):
        edges.append((a, b))
        edges.append((b, a))

    ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
    graph = GraphData(edge_index=ei, num_nodes=30)
    comms = CommunityData(
        communities=[[base + i for i in range(6)] for base in (0, 6, 12, 18, 24)],
        node_to_community={v: v // 6 for v in range(30)},
    )
    k = 10
    cost = community_costs(comms, 0.5)
    assert cost == [3, 3, 3, 3, 3], cost

    g = greedy_cover_alloc(comms, k, cost)
    assert sum(g.values()) == k, g          # 3+3+3 = 9, 1 left -> the 4th community
    assert sorted(g.values()) == [1, 3, 3, 3], g

    sets, metas = build_alloc_pool(
        graph, k, comms, alpha=0.5, n_total=20, seed=7, verbose=True)

    assert "__pool__" in metas
    for name, S in sets.items():
        assert len(S.nodes) == k, (name, len(S.nodes))
        for v in S.nodes:
            assert 0 <= v < 30

    # every sample outside the negative control must have L > 0 structurally
    struct_fams = {"rfs", "resc", "ress", "srand"}
    for name, mm in metas.items():
        if name == "__pool__":
            continue
        if mm["family"] in struct_fams:
            assert mm["L"] >= 1, (name, mm["L"])

    # Axis 2: same ``a``, different picker => must give a DIFFERENT seed set
    iq = [n for n in sets if n.startswith("intraq_")]
    if len(iq) >= 2:
        allocs = {tuple(sorted(metas[n]["alloc"].items())) for n in iq}
        assert len(allocs) == 1, "intraq phai giu ``a`` co dinh"
        hashes = {metas[n]["hash"] for n in iq}
        assert len(hashes) == len(iq), "different pickers must give different S"

    # tautology guard: no sample may have an alloc equal to the greedy one
    gk = tuple(sorted((int(a), int(b)) for a, b in g.items()))
    for name, mm in metas.items():
        if name == "__pool__" or mm["family"] == "nctrl":
            continue
        kk = tuple(sorted((int(a), int(b)) for a, b in mm["alloc"].items()))
        assert kk != gk, f"{name} trung cap phat greedy"

    print("phase2_alloc_init._smoke_test: OK")
    print(f"  pool={len(sets)}  {metas['__pool__']}")


if __name__ == "__main__":
    _smoke_test()
