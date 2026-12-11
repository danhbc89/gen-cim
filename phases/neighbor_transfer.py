r"""
neighbor_transfer.py -- lang gieng CHUYEN-COMMUNITY cho Phase 2 Stage B.

Tai sao file nay ton tai
────────────────────────
Duoi muc tieu dang chay

    F(S) = sum_c  Pr[ sigma_c(S) >= alpha * |c| ]

mot community dang DUNG 1 diem bat ke kich thuoc, va dat du
``cost(c) = max(1, ceil(alpha*|c|))`` hat BEN TRONG c thi nguong dat duoc
theo DINH NGHIA.  Vi vay F la mot HAM BAC THANG tren vector cap phat

    a_c = | S ∩ c |        (sum_c a_c <= k)

``neighbor.py`` sinh lang gieng 1-opt bang KNN trong khong gian embedding
GATv2.  Phep swap do KHONG nhin thay bac thang: hai node gan nhau trong
embedding thuong nam trong CUNG mot community, nen ``a`` khong doi.  Khi
``a`` co doi thi no doi mot cach tinh co.

Hau qua da DO DUOC, khong phai suy dien
───────────────────────────────────────
1. ``phase2_underfund.py:45-49`` ghi: voi khoi tao kieu cover (``beta=1``) tren
   ``lfr_comm-r120``, Stage A nhay ``3.35 -> 16.63`` nhung Stage B/C cai thien
   dung ``+0.0000`` qua 5 step.  Ly do: rut 1 hat khoi mot community da cap du
   lam community do tut duoi nguong, ``ΔF = -1`` DUNG MOT BAC -- khong phai
   gradient nho.  Moi swap deu xau, ``early_stop`` cat ngay, trajectory dai 1.
2. Nguoc lai, khoi tao ngau nhien cho ``L = 0`` o moi buoc (tren LFR r50:
   2/190 mau co ``L > 0``), nen co chuyen dong nhung o trong vung ``F ~ 0``.

=> Khong co che do thu ba.  Tang quota initializer KHONG pha duoc the nay,
vi ca sau ho initializer deu chi tac dong vao BUOC 0.  Thu con thieu la mot
phep bien doi lam DOI ``a`` ma van giu ``|S| = k``:

    move(v_out in c, v_in in c')    =>    a_c -= 1,  a_c' += 1

Day la phep bien doi duy nhat lam doi ``a`` ma khong doi ngan sach.

Phan bac thang tinh duoc khong can Monte Carlo
──────────────────────────────────────────────
Dat ``funded(c) = [ a_c >= cost(c) ]``.  Phan TAT DINH cua F la
``L(a) = sum_c funded(c)``.  Voi mot phep move tu c sang c':

    gain = [ a_c' + 1 >= cost(c') ] - [ a_c' >= cost(c') ]   in {0, 1}
    loss = [ a_c >= cost(c) ]       - [ a_c - 1 >= cost(c) ] in {0, 1}
    delta_cert = gain - loss                                 in {-1, 0, +1}

``gain = 1``  <=>  ``a_c' + 1 == cost(c')``   (c' dang THIEU DUNG 1 hat)
``loss = 1``  <=>  ``a_c == cost(c)``         (c dang du DUNG KHIT)

Bon lop move, phan loai duoc voi 0 sim:

    tier A : gain=1, loss=0  =>  delta_cert = +1   (thu hoach phan du)
    tier B : gain=1, loss=1  =>  delta_cert =  0   (DOI community duoc fund)
    tier C : gain=0, loss=0  =>  delta_cert =  0   (vung phang, nhu KNN cu)
    tier D : gain=0, loss=1  =>  delta_cert = -1   (khong de xuat)

CANH BAO VE PHAM VI CUA ``delta_cert``
``delta_cert`` la do thay doi CHINH XAC cua ``L(a)`` -- phan tat dinh.  No
KHONG phai ``ΔF``.  Rut mot hat khoi community thua van co the lam giam phan
XAC SUAT o cho khac (hat do dang kich hoat node xuyen community).  Dang bien
do do duoc: kenh lan truyen ~``0.0018`` F/node tren ca-grqc-mc10, so voi
``0.2`` F/hat cua viec hoan tat nguong -- kem ~110 lan.  Nen ``delta_cert``
chi phoi o che do alpha=0.5 nhung KHONG duoc phat bieu nhu mot bao dam.

Hai lop move dang gia nhat, ca hai deu do duoc
──────────────────────────────────────────────
• tier A = dung co che da thang chung chi tren ``lfr_comm-r50 k=50``:
  ``+0.1825`` (``z = +9.5``).  O do cover tieu 46/50 hat, 4 hat du nam khong;
  giai phong 3 hat tu lop re nhat mua them DUNG mot community gia 7.
  tier A lam dung viec do nhung o dang MOT BUOC LOCAL.
• tier B = truc "chon community nao duoc fund".  Tren ``ca-grqc-mc10 k=20``
  truc nay co bien do ``4.1262 - 4.0300 = 0.0962 = 14.8 sigma``, va greedy
  thang nho MAY MAN tie-break theo index (``phase2_trajectory.py:525`` sap
  theo ``(cost, size, ci)``).  Duoi F thi moi community dang dung 1 diem, nen
  the trong tier B la TU Y VE MAT MUC TIEU -- day chinh la ly do ta sinh
  NHIEU ung vien tier B thay vi chot mot cai: de phan hoc duoc chon.

Tuong tac voi ``early_stop`` -- diem phai doc truoc khi dung
───────────────────────────────────────────────────────────
``build_trajectory`` (``phase2_trajectory.py:1030``) cat khi
``best_score <= traj.terminal.score``, trong do ``score`` la gia tri
``V_phi``.  Mot move tier A co ``delta_cert = +1`` nhung ``V_phi`` CHUA
TUNG thay bac thang (no duoc huan luyen tren D_traj khong co mau L>0), nen
rat co the cham diem no THAP hon.  Tuc la: neu cu dung ``early_stop`` theo
``V_phi``, lang gieng moi nay se bi veto ngay tai buoc 1 va file nay vo ich.

Vi vay ``build_transfer_trajectory`` o duoi doi tieu chi leo doi sang
THU TU TU DIEN ``(delta_cert, V_phi)``:  mot ung vien co ``delta_cert > 0``
luon duoc uu tien hon moi ung vien ``delta_cert <= 0``, bat ke ``V_phi``.
Day la mot THAY DOI NGU NGHIA cua Stage B, co y, va dat sau co
``certified_override`` de tat duoc.

Ghi chu van hanh
────────────────
File MOI.  ``phase2_trajectory.py`` va ``neighbor.py`` khong bi sua mot dong
nao: ``build_transfer_trajectory`` la mot builder song song chu khong
monkeypatch ``generate_neighbors``.  Mac dinh khong co call site nao -- phai
bat tuong minh tu ``train_gim.py``.

CHUA TUNG CHAY: may viet file nay khong co Python, nen ca ``_smoke_test``
o cuoi cung chua bao gio duoc thuc thi.
"""

from __future__ import annotations

import math as _math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

# When run DIRECTLY (``python phases/neighbor_transfer.py``), ``sys.path[0]``
# is ``phases/``, so ``core.types`` is not visible and the fallback below
# falls through to ``pass`` => NameError in the smoke test.  Add the repo root
# to the path, but only when this file is run as a script.
if __package__ in (None, ""):                                  # pragma: no cover
    import os as _os
    import sys as _sys
    _sys.path.insert(
        0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

# -- Sibling imports: the same fallback chain phase2_trajectory.py uses ------
try:
    from core.types import (
        CommunityData,
        GraphData,
        SeedSet,
        Trajectory,
        TrajectoryStep,
    )
except ImportError:                                            # pragma: no cover
    try:
        from src.core.types import (                           # type: ignore
            CommunityData,
            GraphData,
            SeedSet,
            Trajectory,
            TrajectoryStep,
        )
    except ImportError:
        pass                                                   # stubs used in the smoke test


# Pseudo-community for nodes belonging to NO community (orphans).  On the
# micro-filtered dataset aliases this is a sizeable fraction (those aliases
# are exploratory and are not used by any reported result).  A seed placed on
# an orphan cannot contribute to any community threshold => it is the IDEAL
ORPHAN_COMM: int = -1

# ``cost`` of an orphan is infinite, so ``a_c == cost_c`` never holds and a
# seeded orphan always has ``loss = 0``.
_COST_INF = float("inf")

# Tier order when ranking candidates.  "D" is not in this list.
_TIER_ORDER: Tuple[str, ...] = ("A", "B", "C")


# ═══════════════════════════════════════════════════════════════════════════════
#  Auxiliary structures (0 MC, one pass over the edge list)
# ═══════════════════════════════════════════════════════════════════════════════

def transfer_structures(
    graph: "GraphData",
    communities: "CommunityData",
) -> Tuple[List[int], List[int]]:
    """Return ``(intra_deg, cross_deg)`` in a single pass over ``edge_index``.

    Counting convention: ``edge_index`` stores both directions, so only the
    source side is counted to obtain the true degree.  The same convention is
    used by every other module that reports an intra-community degree, so that
    the two can never disagree on what "intra degree" means.

    ``cross_deg[v]`` dem canh di ra NGOAI community cua v.  Node orphan co
    ``intra_deg = 0`` va ``cross_deg = deg``, nen no tu dong roi xuong cuoi
    bang xep hang "node nen cho di".

    Complexity: O(E) thoi gian, O(N) bo nho.  Goi mot lan roi truyen lai qua
    tham so ``struct=`` o cac ham duoi -- chung duoc goi mot lan cho MOI buoc
    cua MOI trajectory.
    """
    n = int(graph.num_nodes)
    intra_deg: List[int] = [0] * n
    cross_deg: List[int] = [0] * n
    n2c = communities.node_to_community

    if int(graph.num_edges) > 0:
        src_l = graph.edge_index[0].tolist()
        dst_l = graph.edge_index[1].tolist()
        for u, v in zip(src_l, dst_l):
            if u < 0 or u >= n:
                continue
            cu = n2c.get(u, ORPHAN_COMM)
            cv = n2c.get(v, -2)          # -2 != -1 => orphan-orphan counts as cross
            if cu >= 0 and cu == cv:
                intra_deg[u] += 1
            else:
                cross_deg[u] += 1

    return intra_deg, cross_deg


def community_costs(
    communities: "CommunityData",
    alpha: Optional[float] = None,
) -> List[int]:
    """``cost(c) = max(1, ceil(alpha * |c|))`` cho moi community.

    This is the single definition of community cost used across the package;
    do not restate the formula elsewhere.

    ``alpha=None`` lay alpha cua run hien tai
    (``utils.evaluation.get_active_alpha()``).  Mac dinh cu la 0.5 cung: mot
    run ``--alpha 0.75`` ma caller quen truyen alpha se dinh gia cost theo
    0.5 trong khi evaluator do nguong 0.75 -- cert/funded sai mot chieu ma
    khong co tin hieu nao.
    """
    from utils.evaluation import resolve_alpha as _resolve_alpha
    alpha = _resolve_alpha(alpha)
    return [max(1, int(_math.ceil(alpha * len(c)))) for c in communities.communities]


def alloc_of(
    S: "SeedSet",
    communities: "CommunityData",
) -> Dict[int, int]:
    """Vector cap phat ``a_c = |S ∩ c|``, dang dict thua (chi key co hat).

    Key ``ORPHAN_COMM = -1`` dem so hat KHONG thuoc community nao.  Giu no
    trong cung dict (thay vi tra rieng) de ``sum(alloc.values()) == |S|`` luon
    dung -- bat duoc loi mat hat ngay tai cho.
    """
    a: Dict[int, int] = {}
    n2c = communities.node_to_community
    for v in S.nodes:
        c = int(n2c.get(int(v), ORPHAN_COMM))
        if c < 0:
            c = ORPHAN_COMM
        a[c] = a.get(c, 0) + 1
    return a


def seeds_by_community(
    S: "SeedSet",
    communities: "CommunityData",
) -> Dict[int, List[int]]:
    """``{c: [cac hat cua S nam trong c]}``, da sort tang dan theo id."""
    out: Dict[int, List[int]] = {}
    n2c = communities.node_to_community
    for v in sorted(S.nodes):
        c = int(n2c.get(int(v), ORPHAN_COMM))
        if c < 0:
            c = ORPHAN_COMM
        out.setdefault(c, []).append(int(v))
    return out


def certificate_level(
    S: "SeedSet",
    communities: "CommunityData",
    alpha: Optional[float] = None,
    cost: Optional[Sequence[int]] = None,
) -> int:
    """``L(a) = so community co ``a_c >= cost(c)`` -- phan TAT DINH cua F.

    Day la dai luong ma ``probe_dtraj.py`` dung de do do phu cua D_traj, va
    la dai luong ma ``delta_cert`` o duoi do thay doi cua.  0 MC.
    """
    costs = list(cost) if cost is not None else community_costs(communities, alpha)
    a = alloc_of(S, communities)
    lvl = 0
    for c, ac in a.items():
        if c < 0:
            continue
        if c < len(costs) and ac >= costs[c]:
            lvl += 1
    return lvl


# ═══════════════════════════════════════════════════════════════════════════════
#  Candidates
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class TransferCandidate:
    """Mot move chuyen-community, kem day du xuat xu.

    Attributes
    ----------
    seed_set : SeedSet
        ``S' = (S \\ {removed}) ∪ {added}``.  ``|S'| == |S|`` -- da assert.
    removed, added : int
        Hat bi rut / node duoc them.  ``added`` luon KHONG thuoc S.
    c_from, c_to : int
        Community cua ``removed`` / ``added``.  ``c_from`` co the la
        ``ORPHAN_COMM``; ``c_to`` thi khong bao gio.
    delta_cert : int
        Do thay doi CHINH XAC cua ``L(a)``, thuoc ``{-1, 0, +1}``.
        KHONG phai ``ΔF``: xem canh bao o docstring dau file.
    tier : str
        ``"A"`` / ``"B"`` / ``"C"`` / ``"D"`` -- xem bang phan loai o dau file.
    a_from_before, a_to_before : int
        ``a_c`` truoc khi move.  Giu lai de ``probe_dtraj.py`` dung duoc ma
        khong phai tinh lai alloc.
    cost_from, cost_to : int
        ``cost(c)``.  ``cost_from = -1`` khi ``c_from`` la orphan.
    rank : int
        Vi tri trong danh sach tra ve (0 = tot nhat theo xep hang tat dinh).
    """

    seed_set: "SeedSet"
    removed: int
    added: int
    c_from: int
    c_to: int
    delta_cert: int
    tier: str
    a_from_before: int
    a_to_before: int
    cost_from: int
    cost_to: int
    rank: int = 0

    def __repr__(self) -> str:
        return (
            f"TransferCandidate(tier={self.tier}, d_cert={self.delta_cert:+d}, "
            f"c{self.c_from}->c{self.c_to}, {self.removed}->{self.added}, "
            f"a_to={self.a_to_before}/{self.cost_to}, rank={self.rank})"
        )


def _classify(gain: int, loss: int) -> Tuple[int, str]:
    """``(gain, loss) -> (delta_cert, tier)``.  Bang o docstring dau file."""
    delta = int(gain) - int(loss)
    if gain == 1 and loss == 0:
        return delta, "A"
    if gain == 1 and loss == 1:
        return delta, "B"
    if gain == 0 and loss == 0:
        return delta, "C"
    return delta, "D"


def _donor_class(a_c: int, cost_c: float, c: int) -> int:
    """Thu tu uu tien nguon cho, nho hon = cho di it thiet hai hon.

    0 = orphan        : hat nay khong gop vao nguong cua community nao ca.
    1 = thua khit     : ``a_c > cost_c`` -- dung co che "thu hoach phan du"
                        da thang +0.1825 (z=+9.5) tren lfr_comm-r50.
    2 = thieu         : ``a_c < cost_c`` -- cho di cang xa nguong cang do
                        rui ro pha mot ca gan-trung.

    Trong lop 2, ``generate_transfer_neighbors`` con sap theo DO THIEU giam
    dan, tuc community vo vong nhat cho truoc.
    """
    if c < 0:
        return 0
    if a_c > cost_c:
        return 1
    return 2


def _pick_donor_node(
    seeded: Sequence[int],
    intra_deg: Sequence[int],
    cross_deg: Sequence[int],
    bridge_aware: bool,
) -> int:
    """Hat nen cho di: bac NOI BO thap nhat.

    Ly do: hat co ``intra_deg`` thap gop it nhat vao viec day chinh community
    do qua nguong.  Voi ``bridge_aware=True`` ta pha the bang ``cross_deg``
    THAP -- tuc GIU LAI node cau noi.  Can cu: tren ca-grqc-mc10, mot minh
    ``c42`` sinh ~52/70 kich hoat xuyen community; loai no lam F tut
    ``4.1262 -> 4.0300``.  Tie-break cuoi la id nho nhat => tat dinh.
    """
    if bridge_aware:
        return min(seeded, key=lambda v: (intra_deg[v], cross_deg[v], v))
    return min(seeded, key=lambda v: (intra_deg[v], v))


def _pick_recipient_node(
    cands: Sequence[int],
    intra_deg: Sequence[int],
    cross_deg: Sequence[int],
    bridge_aware: bool,
) -> int:
    """Node nen nhan hat: bac NOI BO cao nhat trong so node chua phai hat.

    Day la buoc di MOT HAT, nen co y KHONG goi lai
    ``_pick_within_community``: goi ham do voi ``m = a_c' + 1`` se xep lai
    TOAN BO cho dat hat trong c', tuc doi nhieu hon mot node va khong con la
    1-opt.  Truc "chon node nao trong community" duoc xu ly rieng o
    ``phase2_alloc_init.py`` (Truc 2), khong o day.
    """
    if bridge_aware:
        return min(cands, key=lambda v: (-intra_deg[v], -cross_deg[v], v))
    return min(cands, key=lambda v: (-intra_deg[v], v))


def _assert_budget(S: "SeedSet", S_new: "SeedSet", removed: int, added: int) -> None:
    """Bao toan ngan sach.  Day la yeu cau P0, nen no la assert chu khong
    phai comment.

    Ba cach mot move co the lam hong ``|S| = k``:
      * ``added`` da nam trong S  -> ``|S'| = |S| - 1``
      * ``removed`` khong trong S -> ``|S'| = |S| + 1``
      * ``removed == added``      -> move rong, lam trajectory dung yen
    Ca ba deu bi bat o day thay vi hien ra thanh mot canh bao ``|S| != k``
    nhieu buoc ve sau.
    """
    if removed == added:
        raise AssertionError(f"move rong: removed == added == {removed}")
    if added in S.nodes:
        raise AssertionError(f"added={added} da la hat trong S")
    if removed not in S.nodes:
        raise AssertionError(f"removed={removed} khong phai hat trong S")
    if len(S_new.nodes) != len(S.nodes):
        raise AssertionError(
            f"vi pham ngan sach: |S'|={len(S_new.nodes)} != |S|={len(S.nodes)}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Main API
# ═══════════════════════════════════════════════════════════════════════════════

def generate_transfer_neighbors(
    S: "SeedSet",
    communities: "CommunityData",
    graph: Optional["GraphData"] = None,
    k: int = 5,
    alpha: Optional[float] = None,
    struct: Optional[Tuple[Sequence[int], Sequence[int]]] = None,
    cost: Optional[Sequence[int]] = None,
    bridge_aware: bool = False,
    allow_negative: bool = False,
    tiers: Sequence[str] = _TIER_ORDER,
    max_per_tier: Optional[int] = None,
) -> List[TransferCandidate]:
    """Sinh toi da ``k`` lang gieng CHUYEN-COMMUNITY, xep theo ``delta_cert``.

    Khac ``neighbor.generate_neighbors`` o dung mot diem ban chat: moi ung
    vien o day DOI vector cap phat ``a``, va do thay doi phan tat dinh
    ``delta_cert`` duoc tinh TRUOC khi cham diem -- 0 Monte Carlo, 0 goi
    ``V_phi``.

    Parameters
    ----------
    S : SeedSet
        Tap hat hien tai.  Khong bi sua.
    communities : CommunityData
    graph : GraphData | None
        Chi can khi ``struct`` khong duoc truyen vao (de tinh bac noi bo).
    k : int
        So lang gieng toi da tra ve.
    alpha : float | None
        Nguong cua muc tieu.  Phai KHOP voi ``utils/evaluation.py``; lech la
        moi ``delta_cert`` sai.  ``None`` (mac dinh) lay dung alpha cua run
        qua ``get_active_alpha()``, nen khop LA MAC DINH thay vi la dieu
        caller phai nho.
    struct : (intra_deg, cross_deg) | None
        Ket qua ``transfer_structures`` dung san.  Nen truyen vao: ham nay bi
        goi mot lan moi buoc moi trajectory, tinh lai la O(E) moi lan.
    cost : Sequence[int] | None
        Ket qua ``community_costs`` dung san.
    bridge_aware : bool
        Pha the khi chon node theo ``cross_deg`` (giu node cau noi).  Day la
        cho dat Truc 2 vao, va la cach dung bridge DUNG voi muc tieu nguong:
        bridge chi co gia khi no HOAN TAT nguong, chu khong phai khi no rai
        mot node sang that nhieu community (xem canh bao ``log(1+sigma)`` o
        ``phase2_trajectory.py:792-795`` -- rationale do thuoc muc tieu CU).
    allow_negative : bool
        Cho phep ca tier D (``delta_cert = -1``).  Mac dinh ``False``: mot
        move tier D pha vo mot community da fund de doi lay mot community con
        thieu >= 2 hat, tuc gan nhu chac chan lo.
    tiers : Sequence[str]
        Loc tier.  Vi du ``("A",)`` chi lay move thu hoach phan du;
        ``("B",)`` chi do truc chon-community.
    max_per_tier : int | None
        Tran so ung vien moi tier, de mot tier day khong chiem het ``k``.

    Returns
    -------
    list[TransferCandidate]
        Dai <= k, da khu trung theo ``frozenset(S'.nodes)``, xep theo khoa
        tat dinh ``(-delta_cert, tier, donor_class, -deficit, cost_to, c_to)``.

        Danh sach RONG la mot ket qua co nghia, khong phai loi: no co nghia
        ``a`` hien tai khong co move nao doi duoc ``L``, va la dung tin hieu
        ta muon ghi lai.

    Notes
    -----
    Vi sao tra NHIEU ung vien cung tier thay vi chot mot cai: duoi F thi moi
    community dang dung 1 diem, nen the trong tier A / tier B la TU Y VE MAT
    MUC TIEU.  Tren ca-grqc-mc10 k=20 the nay co bien do ``0.0962 = 14.8
    sigma`` va greedy thang nho may man index.  Chot mot ung vien = lap lai
    dung cai tie-break mu do.
    """
    if k <= 0 or S.k == 0:
        return []

    costs: List[int] = list(cost) if cost is not None else community_costs(
        communities, alpha)
    n_comm = len(communities.communities)

    if struct is not None:
        intra_deg, cross_deg = struct
    else:
        if graph is None:
            raise ValueError(
                "generate_transfer_neighbors: can `graph` hoac `struct` de "
                "tinh bac noi bo")
        intra_deg, cross_deg = transfer_structures(graph, communities)

    a = alloc_of(S, communities)
    donors = seeds_by_community(S, communities)
    tier_set = set(tiers)
    if allow_negative:
        tier_set.add("D")

    # -- donors: communities with >= 1 seed -------------------------------
    donor_info: List[Tuple[int, int, int, float, int]] = []
    #            (donor_class, -deficit, c, cost_c, a_c)
    for c, seeded in donors.items():
        if not seeded:
            continue
        a_c = int(a.get(c, 0))
        cost_c: float = _COST_INF if c < 0 else float(costs[c])
        loss = 1 if (c >= 0 and a_c == costs[c]) else 0
        if loss == 1 and not ({"B", "D"} & tier_set):
            # every move from this source has loss=1 => it can only produce tier B/D.
            continue
        deficit = 0 if c < 0 else max(0, costs[c] - a_c)
        donor_info.append(
            (_donor_class(a_c, cost_c, c), -deficit, c, cost_c, a_c))
    if not donor_info:
        return []
    donor_info.sort()

    # -- receiver: a community holding nodes that are not seeds yet ------
    # Only walk communities that can reach the requested tier, to avoid paying
    # O(N) khi chi can tier A.
    want_gain1 = bool({"A", "B"} & tier_set)
    want_gain0 = bool({"C", "D"} & tier_set)

    recip_info: List[Tuple[int, int, int, int, int]] = []
    #            (gain_rank, cost_c2, c2, a_c2, gain)
    for c2 in range(n_comm):
        a_c2 = int(a.get(c2, 0))
        if a_c2 >= len(communities.communities[c2]):
            continue                      # every community already bought, no room left
        gain = 1 if (a_c2 + 1 == costs[c2]) else 0
        if gain == 1 and not want_gain1:
            continue
        if gain == 0 and not want_gain0:
            continue
        recip_info.append((1 - gain, int(costs[c2]), c2, a_c2, gain))
    if not recip_info:
        return []
    recip_info.sort()

    # -- pair up, assign tiers, rank --------------------------------------
    scored: List[Tuple[Tuple[int, int, int, int, int, int], TransferCandidate]] = []
    seen: Set[frozenset] = set()
    per_tier: Dict[str, int] = {}

    for gain_rank, cost_c2, c2, a_c2, gain in recip_info:
        members_c2 = communities.communities[c2]
        free_c2 = [int(v) for v in members_c2 if int(v) not in S.nodes]
        if not free_c2:
            continue
        v_in = _pick_recipient_node(free_c2, intra_deg, cross_deg, bridge_aware)

        for donor_class, neg_deficit, c, cost_c, a_c in donor_info:
            if c == c2:
                continue
            loss = 1 if (c >= 0 and a_c == costs[c]) else 0
            delta, tier = _classify(gain, loss)
            if tier not in tier_set:
                continue
            if max_per_tier is not None and per_tier.get(tier, 0) >= max_per_tier:
                continue

            seeded = donors.get(c) or []
            if not seeded:
                continue
            v_out = _pick_donor_node(seeded, intra_deg, cross_deg, bridge_aware)
            if v_out == v_in:
                continue

            S_new = S.swap(v_out, v_in)
            _assert_budget(S, S_new, v_out, v_in)

            key_set = frozenset(S_new.nodes)
            if key_set in seen:
                continue
            seen.add(key_set)
            per_tier[tier] = per_tier.get(tier, 0) + 1

            cand = TransferCandidate(
                seed_set=S_new,
                removed=int(v_out),
                added=int(v_in),
                c_from=int(c),
                c_to=int(c2),
                delta_cert=int(delta),
                tier=tier,
                a_from_before=int(a_c),
                a_to_before=int(a_c2),
                cost_from=(-1 if c < 0 else int(costs[c])),
                cost_to=int(costs[c2]),
            )
            order = (
                -int(delta),                        # +1 before 0 before -1
                _TIER_ORDER.index(tier) if tier in _TIER_ORDER else 9,
                int(donor_class),
                int(neg_deficit),                   # largest deficit served first
                int(cost_c2),                       # canonical tie-break
                int(c2),
            )
            scored.append((order, cand))

    scored.sort(key=lambda t: t[0])
    out: List[TransferCandidate] = []
    for rank, (_order, cand) in enumerate(scored[:k]):
        out.append(
            TransferCandidate(
                seed_set=cand.seed_set,
                removed=cand.removed,
                added=cand.added,
                c_from=cand.c_from,
                c_to=cand.c_to,
                delta_cert=cand.delta_cert,
                tier=cand.tier,
                a_from_before=cand.a_from_before,
                a_to_before=cand.a_to_before,
                cost_from=cand.cost_from,
                cost_to=cand.cost_to,
                rank=rank,
            )
        )
    return out


def transfer_neighbors_as_seedsets(
    S: "SeedSet",
    communities: "CommunityData",
    graph: Optional["GraphData"] = None,
    k: int = 5,
    **kwargs,
) -> List["SeedSet"]:
    """Phien ban chi tra ``SeedSet``, cung dang voi ``generate_neighbors``.

    Chi dung khi can mot drop-in; no NEM BO ``delta_cert``, tuc nem bo dung
    thong tin lam file nay co ich.  ``build_transfer_trajectory`` khong dung
    ham nay.
    """
    return [c.seed_set for c in generate_transfer_neighbors(
        S, communities, graph=graph, k=k, **kwargs)]


# ═══════════════════════════════════════════════════════════════════════════════
#  Parallel trajectory builder (does NOT modify build_trajectory)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TransferTrajectoryResult:
    """``Trajectory`` + side-car metadata.

    ``TrajectoryStep`` la ``@dataclass(slots=True)`` voi dung hai truong
    (``core/types.py:257-270``), nen KHONG gan them thuoc tinh dong duoc, va
    them slot se doi layout pickle cua cac ``d_traj_*.pkl`` da sinh.  Vi vay
    metadata di RA NGOAI, trong ``meta`` -- 0 dong sua ``core/types.py``.

    ``meta[i]`` ung voi ``trajectory.steps[i]`` va chua:
    ``L`` (muc chung chi), ``delta_cert`` cua move dan den buoc do, ``tier``,
    ``removed``/``added``, ``c_from``/``c_to``, ``source`` ("transfer" hoac
    "embedding"), ``v_phi`` (diem V_phi) va ``hash`` (frozenset hat).
    """

    trajectory: "Trajectory"
    meta: List[Dict] = field(default_factory=list)
    n_certified_steps: int = 0
    L_initial: int = 0
    L_terminal: int = 0

    def __repr__(self) -> str:
        return (
            f"TransferTrajectoryResult(steps={self.trajectory.length}, "
            f"L {self.L_initial}->{self.L_terminal}, "
            f"certified={self.n_certified_steps})"
        )


def build_transfer_trajectory(
    S_init: "SeedSet",
    h_v,
    V_phi,
    communities: "CommunityData",
    graph: Optional["GraphData"] = None,
    H: int = 5,
    k_neighbors: int = 5,
    alpha: Optional[float] = None,
    h_G=None,
    early_stop: bool = True,
    certified_override: bool = True,
    mix_embedding: bool = True,
    bridge_aware: bool = False,
    struct: Optional[Tuple[Sequence[int], Sequence[int]]] = None,
    cost: Optional[Sequence[int]] = None,
) -> TransferTrajectoryResult:
    """Nhu ``build_trajectory`` nhung leo theo ``(delta_cert, V_phi)``.

    Vi sao khong sua ``build_trajectory``
    ─────────────────────────────────────
    ``build_trajectory`` goi ``generate_neighbors`` TRUC TIEP
    (``phase2_trajectory.py:1015``), khong qua tham so, nen muon doi lang
    gieng thi phai hoac sua file do hoac monkeypatch module.  Ca hai deu lam
    moi ket qua da bao cao kho tai lap.  Builder song song nay giu
    ``phase2_trajectory.py`` o 0 dong bi sua.

    Tieu chi chon buoc
    ──────────────────
    ``certified_override=True`` (mac dinh):
        neu co ung vien ``delta_cert > 0`` thi chi xet rieng nhom do va chon
        cai ``V_phi`` cao nhat TRONG nhom.  ``early_stop`` KHONG ap vao buoc
        nay -- do la ca diem cua file.  Ly do: ``V_phi`` duoc huan luyen tren
        D_traj khong he co mau ``L > 0``, nen no khong the biet mot bac thang
        ma no chua tung thay; de no veto mot ``delta_cert = +1`` la de nguyen
        the ``+0.0000`` da do tren lfr_comm-r120.
    ``certified_override=False``:
        y het Stage B cu, chi khac tap lang gieng.  Che do nay de DO rieng
        xem bao nhieu phan loi ich den tu lang gieng moi va bao nhieu den tu
        viec doi tieu chi -- hai thay doi, phai tach duoc.

    ``mix_embedding=True`` noi them lang gieng KNN-embedding cu vao cuoi danh
    sach ung vien (tier C mo rong).  Khi ``a`` khong con move nao doi duoc
    ``L``, day la duong duy nhat trajectory con di tiep.

    Returns
    -------
    TransferTrajectoryResult
        ``.trajectory`` tuong thich moi consumer hien co (``score`` van la
        gia tri ``V_phi``); ``.meta`` la side-car cho P2/P3.
    """
    costs: List[int] = list(cost) if cost is not None else community_costs(
        communities, alpha)
    if struct is None:
        if graph is None:
            raise ValueError(
                "build_transfer_trajectory: can `graph` hoac `struct`")
        struct = transfer_structures(graph, communities)

    traj = Trajectory()
    s0 = float(V_phi.predict(h_v, S_init, h_G=h_G))
    traj.append(TrajectoryStep(S=S_init, score=s0))

    L0 = certificate_level(S_init, communities, alpha, costs)
    meta: List[Dict] = [{
        "step": 0,
        "L": L0,
        "delta_cert": 0,
        "tier": None,
        "removed": None,
        "added": None,
        "c_from": None,
        "c_to": None,
        "source": "init",
        "v_phi": s0,
        "hash": hash(frozenset(S_init.nodes)),
    }]

    S_current = S_init
    L_cur = L0
    n_cert = 0

    for step in range(1, H + 1):
        cands = generate_transfer_neighbors(
            S_current, communities, k=k_neighbors, alpha=alpha,
            struct=struct, cost=costs, bridge_aware=bridge_aware,
        )
        sources = ["transfer"] * len(cands)
        sets = [c.seed_set for c in cands]

        if mix_embedding and len(sets) < k_neighbors:
            try:
                from phases.neighbor import generate_neighbors as _gn
            except ImportError:                                # pragma: no cover
                try:
                    from neighbor import generate_neighbors as _gn   # type: ignore
                except ImportError:
                    _gn = None                                 # type: ignore
            if _gn is not None and h_v is not None:
                have = {frozenset(s.nodes) for s in sets}
                for s_extra in _gn(S_current, h_v, k=k_neighbors - len(sets)):
                    fs = frozenset(s_extra.nodes)
                    if fs in have:
                        continue
                    have.add(fs)
                    sets.append(s_extra)
                    sources.append("embedding")
                    cands.append(None)                         # type: ignore

        if not sets:
            break

        scores = [float(x) for x in V_phi.predict_batch(h_v, sets, h_G=h_G)]

        # -- step selection -----------------------------------------------
        # ``L`` for EACH candidate: for a transfer it follows algebraically from
        # gain/loss, for an embedding step it must be MEASURED (no ``delta_cert``).
        L_of: List[int] = []
        for i, c in enumerate(cands):
            if c is not None:
                L_of.append(L_cur + int(c.delta_cert))
            else:
                L_of.append(
                    certificate_level(sets[i], communities, alpha, costs))

        if certified_override:
            # Lexicographic order (L, V_phi).  Applied to embedding candidates too, not
            # only to transfer candidates: on an observed embedding step L
            # dropped from 8 to 7 on the ``alloc_nm_*`` plans of lfr_comm-r50, because
            # V_phi -- trained on data WITHOUT the step structure -- scored it higher.
            # Filtering tier D in ``generate_transfer_neighbors`` is not enough: that
            # only blocks the transfer path, while the embedding path can still descend.
            # Consequence: ``L`` would not be monotone non-decreasing along a trajectory.
            L_best = max(L_of)
            pool: Sequence[int] = [i for i in range(len(sets))
                                   if L_of[i] == L_best]
            is_cert = bool(L_best > L_cur)
        else:
            pool = list(range(len(sets)))
            is_cert = False
        best_i = max(pool, key=lambda i: scores[i])

        # ``early_stop`` does NOT apply to an already-certified step: see docstring.
        if early_stop and not is_cert and scores[best_i] <= traj.terminal.score:
            break

        S_current = sets[best_i]
        traj.append(TrajectoryStep(S=S_current, score=scores[best_i]))

        c_best = cands[best_i] if best_i < len(cands) else None
        # ``L`` is now MEASURED at every step.  Previously only ``delta_cert`` was
        # 0 for an embedding step -- WRONG: the neighbours from ``generate_neighbors`` are
        # ANY swap, and a swap that removes a node from a community currently
        # exactly AT its threshold makes ``L`` DROP by 1.  The accumulator then stalls while
        # ``L`` actually falls, and the end-of-function assert breaks (observed: accrued 8, actual
        # 7, on the alloc_nm_* plans of lfr_comm-r50).
        L_meas = certificate_level(S_current, communities, alpha, costs)
        if c_best is not None:
            d_cert = int(c_best.delta_cert)
            # The algebra must agree AT THIS STEP, not only at the end: an error here
            # points to a wrong gain/loss formula, whereas an error at the end may be only an
            # embedding step.
            if L_meas != L_cur + d_cert:
                raise AssertionError(
                    f"buoc {step} ({c_best.tier}, c{c_best.c_from}->"
                    f"c{c_best.c_to}): delta_cert={d_cert:+d} du bao L="
                    f"{L_cur + d_cert} nhung do duoc L={L_meas}.  Cong thuc "
                    f"gain/loss sai -- khong duoc bo qua.")
            n_cert += 1 if d_cert > 0 else 0
        else:
            # Embedding step: ``delta_cert`` is undefined, so it must be measured.
            d_cert = L_meas - L_cur
        L_cur = L_meas

        meta.append({
            "step": step,
            "L": L_cur,
            "delta_cert": d_cert,
            "tier": (c_best.tier if c_best is not None else None),
            "removed": (c_best.removed if c_best is not None else None),
            "added": (c_best.added if c_best is not None else None),
            "c_from": (c_best.c_from if c_best is not None else None),
            "c_to": (c_best.c_to if c_best is not None else None),
            "source": sources[best_i] if best_i < len(sources) else "embedding",
            # True = ``delta_cert`` comes from the gain/loss algebra (transfer step);
            # False = measured as a difference of ``certificate_level`` (embedding step).
            "delta_from_algebra": c_best is not None,
            "v_phi": scores[best_i],
            "hash": hash(frozenset(S_current.nodes)),
        })

        if len(S_current.nodes) != len(S_init.nodes):
            raise AssertionError(
                f"vi pham ngan sach tai buoc {step}: "
                f"|S|={len(S_current.nodes)} != {len(S_init.nodes)}")

    # ``L_cur`` is now MEASURED at every step, so comparing it against
    # ``certificate_level`` would be circular.  The check that remains
    # meaningful is: the sum of the ``delta_cert`` values RECORDED in ``meta``
    # must match the measured change, else ``meta`` is wrong -- and Phase 3 reads ``meta``.
    L_end = certificate_level(S_current, communities, alpha, costs)
    _sum_d = sum(int(m.get("delta_cert", 0)) for m in meta)
    if _sum_d != L_end - L0:
        raise AssertionError(
            f"so sach meta sai: tong delta_cert={_sum_d:+d} nhung L di tu "
            f"{L0} den {L_end} (lech {L_end - L0:+d}).")

    return TransferTrajectoryResult(
        trajectory=traj,
        meta=meta,
        n_certified_steps=n_cert,
        L_initial=L0,
        L_terminal=L_end,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke test -- not part of the pipeline; run this file as a script
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    """Kiem ba thu: bao toan ngan sach, phan tier dung, va tier A ton tai.

    Do thi: 3 community x 4 node = 12 node, moi community la mot clique nho.
    ``alpha=0.5`` => ``cost(c) = 2`` cho ca ba.
    """
    import torch

    edges: List[Tuple[int, int]] = []
    for base in (0, 4, 8):
        members = [base + i for i in range(4)]
        for i, u in enumerate(members):
            for v in members[i + 1:]:
                edges.append((u, v))
                edges.append((v, u))
    # one cross-community edge, so that cross_deg is not uniformly zero
    edges.append((0, 4))
    edges.append((4, 0))

    ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
    graph = GraphData(edge_index=ei, num_nodes=12)
    comms = CommunityData(
        communities=[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
        node_to_community={v: v // 4 for v in range(12)},
    )

    costs = community_costs(comms, alpha=0.5)
    assert costs == [2, 2, 2], costs

    # a = {c0: 3, c1: 1, c2: 1}:  c0 is OVER (3 > 2), c1 and c2 each short by 1.
    S = SeedSet(nodes={0, 1, 2, 4, 8})
    assert alloc_of(S, comms) == {0: 3, 1: 1, 2: 1}
    assert certificate_level(S, comms, 0.5, costs) == 1   # only c0 reaches its threshold

    struct = transfer_structures(graph, comms)
    cands = generate_transfer_neighbors(
        S, comms, k=8, alpha=0.5, struct=struct, cost=costs)

    assert cands, "phai co it nhat mot move: c0 thua, c1/c2 thieu dung 1"
    for c in cands:
        assert len(c.seed_set.nodes) == len(S.nodes), "vi pham ngan sach"
        assert c.added not in S.nodes
        assert c.removed in S.nodes
        assert c.tier in ("A", "B", "C")

    tierA = [c for c in cands if c.tier == "A"]
    assert tierA, "khong tim ra tier A"
    assert cands[0].tier == "A", f"tier A phai xep dau, got {cands[0].tier}"
    assert cands[0].delta_cert == +1
    assert cands[0].c_from == 0, "nguon cho phai la c0 (thua khit)"

    # check ``delta_cert`` by recomputing L
    for c in tierA:
        L_new = certificate_level(c.seed_set, comms, 0.5, costs)
        assert L_new == 1 + c.delta_cert, (L_new, c.delta_cert)

    # tier filter: only ask for tier B when there is no loss=1 source => empty
    only_b = generate_transfer_neighbors(
        S, comms, k=8, alpha=0.5, struct=struct, cost=costs, tiers=("B",))
    assert not only_b, "a hien tai khong co community du KHIT => khong co tier B"

    # a = {c0: 2, c1: 2, c2: 1}: c0 and c1 are EXACTLY funded => tier B exists
    S2 = SeedSet(nodes={0, 1, 4, 5, 8})
    assert certificate_level(S2, comms, 0.5, costs) == 2
    b_cands = generate_transfer_neighbors(
        S2, comms, k=8, alpha=0.5, struct=struct, cost=costs, tiers=("B",))
    for c in b_cands:
        assert c.delta_cert == 0 and c.tier == "B"
        assert certificate_level(c.seed_set, comms, 0.5, costs) == 2

    print("neighbor_transfer._smoke_test: OK")
    print(f"  tier A dau tien: {cands[0]}")
    print(f"  so ung vien: {len(cands)}  (tier A: {len(tierA)})")
    print(f"  tier B tu S2:   {len(b_cands)}")


if __name__ == "__main__":
    _smoke_test()
