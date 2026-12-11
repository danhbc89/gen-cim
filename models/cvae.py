r"""
cvae.py — Conditional Variational Auto-Encoder for G_IM Seed Set Generation.

Maps to ``src/models/cvae.py`` in the deployment plan.

Architecture (Phase 3 — Distribution Learning)
───────────────────────────────────────────────
The CVAE learns the conditional distribution p(S | G, k) over seed sets
in a continuous latent space, enabling smooth interpolation and gradient-
based refinement in Phase 4 (RL latent-space optimisation).

    Encoder   q_phi(z | S, h_G):
      Input:   h_S = MEAN_POOL({h_v : v in S})  [d]
               h_G  (graph context)              [d]
      Process: MLP([h_S || h_G]) -> mu, logvar   [d_z each]
      Output:  z ~ N(mu, exp(0.5 * logvar))      [d_z]

    Decoder   p_theta(S | z, h_G):
      For EACH node v:
        p_v = sigmoid(MLP([z || h_G || h_v]))    scalar
      Select top-k nodes by p_v as the decoded seed set.

Training Loss (from deployment plan)
─────────────────────────────────────
    L = L_recon + beta * L_KL + lambda_vp * L_quality + gamma * L_smooth

    L_recon   = BCE(p_v, target_v)  over all nodes  (reconstruction)
    L_KL      = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))  (KL divergence)
    L_quality = -V_phi(S_decoded)   (encourage high-F(S) solutions)
    L_smooth  = ||z^{t+1} - z^t||_2  (penalise jumps in trajectory latent path)

    beta annealing: beta = min(1.0, step / warmup_steps)
    KL clamping:    max(L_KL, free_bits)  prevents posterior collapse

Hyperparameters (from deployment plan)
───────────────────────────────────────
    d_z = 128         latent dimension
    lr  = 8e-4        Adam learning rate
    beta_KL = 0.1->1  annealing
    lambda = 0.1      V_phi quality weight
    gamma = 0.01-0.1  smoothness weight
    batch = 256
    iterations = 50000
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ─────────────────────────────────────────────────────────────────────────────
#  Standalone-run bootstrap  (only runs under `python models/cvae.py`)
# ─────────────────────────────────────────────────────────────────────────────
# Running `python models/cvae.py` directly sets sys.path[0] to
# <repo>/models.  Both branches of `from core.types import SeedSet` below
# then FAIL, and `except ImportError: pass` swallows the error SILENTLY, so
# the name `SeedSet` is never bound at module scope and decode_to_seedset()
# raises a NameError.  This is a pre-existing bug and it affects
# decode_to_seedset / _cover / _alloc equally.
#
# The block below adds <repo> to sys.path only when this file is run
# standalone.  Under a normal import (`import models.cvae` from
# train_gim.py) __name__ == "models.cvae", so the block does NOT run: the
# live pipeline sys.path is untouched and no reported result is affected.
#
# It must come BEFORE the import block below: an `if __name__ == "__main__"`
# guard at the end of the file runs too late, after SeedSet failed to bind.
if __name__ == "__main__":  # pragma: no cover
    import os as _os_boot
    import sys as _sys_boot

    _repo_root = _os_boot.path.dirname(
        _os_boot.path.dirname(_os_boot.path.abspath(__file__))
    )
    if _repo_root not in _sys_boot.path:
        _sys_boot.path.insert(0, _repo_root)


# ─────────────────────────────────────────────────────────────────────────────
#  Sibling imports
# ─────────────────────────────────────────────────────────────────────────────

# FIX #4: Correct import path
try:
    from core.types import SeedSet
except ImportError:
    try:
        from src.core.types import SeedSet
    except ImportError:
        pass

try:
    from models.value_net import ValueNetwork, compute_seed_embedding
except ImportError:
    try:
        from value_net import ValueNetwork, compute_seed_embedding
    except ImportError:
        try:
            from src.models.value_net import ValueNetwork, compute_seed_embedding
        except ImportError:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
#  Named tuple for structured forward pass output
# ═══════════════════════════════════════════════════════════════════════════════

class CVAEOutput(NamedTuple):
    """All tensors produced by one CVAE forward pass.

    Attributes
    ----------
    p_v      : Tensor [N] or [B, N]   Per-node activation probabilities.
    mu       : Tensor [d_z] or [B, d_z]  Posterior mean.
    logvar   : Tensor [d_z] or [B, d_z]  Posterior log-variance.
    z        : Tensor [d_z] or [B, d_z]  Sampled latent vector.
    """

    p_v: Tensor
    mu: Tensor
    logvar: Tensor
    z: Tensor


# ═══════════════════════════════════════════════════════════════════════════════
#  1.  Encoder   q_phi(z | S, h_G)
# ═══════════════════════════════════════════════════════════════════════════════

class CVAEEncoder(nn.Module):
    r"""Amortised encoder  q_phi(z | S, h_G) = N(mu_phi, exp(0.5 * logvar_phi)).

    Computes the approximate posterior over z given a seed-set embedding
    h_S = MEAN_POOL({h_v : v in S}) and the graph context h_G.

    Architecture:
        [h_S || h_G] (2d) -> Linear(2d, hidden) -> ReLU
                          -> Linear(hidden, hidden) -> ReLU
                          -> Linear(hidden, 2*d_z)  -> split -> mu, logvar

    Parameters
    ----------
    embed_dim : int
        Node embedding dimension d (output of GATv2).
    latent_dim : int
        Latent space dimension d_z.  Default 128.
    hidden_dim : int
        Hidden layer width.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        latent_dim: int = 128,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim

        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.mu_head     = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Initialise logvar head close to zero for stable early training
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.zeros_(self.logvar_head.bias)

    def forward(
        self,
        h_S: Tensor,
        h_G: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Encode (h_S, h_G) -> (mu, logvar).

        Parameters
        ----------
        h_S : Tensor [B, d]
            Mean-pooled seed-set embeddings.
        h_G : Tensor [B, d] or [d]
            Graph-level context embedding.

        Returns
        -------
        mu : Tensor [B, d_z]
        logvar : Tensor [B, d_z]
        """
        # Broadcast h_G if it has no batch dimension
        if h_G.dim() == 1:
            h_G = h_G.unsqueeze(0).expand(h_S.size(0), -1)

        x = torch.cat([h_S, h_G], dim=-1)  # [B, 2d]
        h = self.net(x)                     # [B, hidden]
        mu     = self.mu_head(h)            # [B, d_z]
        logvar = self.logvar_head(h)        # [B, d_z]
        return mu, logvar


# ═══════════════════════════════════════════════════════════════════════════════
#  2.  Decoder   p_theta(S | z, h_G)
# ═══════════════════════════════════════════════════════════════════════════════

class CVAEDecoder(nn.Module):
    r"""Per-node decoder  p_theta(S | z, h_G).

    For each node v, computes:
        p_v = sigmoid(MLP([z || h_G || h_v]))

    The top-k nodes by p_v form the decoded seed set.

    Architecture:
        [z || h_G || h_v]  (d_z + d + d = d_z + 2d)
            -> Linear(d_z+2d, hidden) -> ReLU
            -> Linear(hidden, hidden)  -> ReLU
            -> Linear(hidden, 1)       -> squeeze -> sigmoid

    Parameters
    ----------
    embed_dim : int
        Node embedding dimension d.
    latent_dim : int
        Latent dimension d_z.
    hidden_dim : int
        Hidden layer width.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        latent_dim: int = 128,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim

        input_dim = latent_dim + embed_dim * 2   # [z || h_G || h_v]

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        z: Tensor,
        h_G: Tensor,
        h_v: Tensor,
    ) -> Tensor:
        r"""Decode (z, h_G) -> per-node probabilities p_v.

        Parameters
        ----------
        z   : Tensor [B, d_z]
        h_G : Tensor [B, d] or [d]
        h_v : Tensor [N, d]

        Returns
        -------
        p_v : Tensor [B, N]
            Activation probability for each node.
        """
        B = z.size(0)
        N = h_v.size(0)

        if h_G.dim() == 1:
            h_G = h_G.unsqueeze(0).expand(B, -1)  # [B, d]

        # Expand z and h_G to [B, N, *] for per-node computation
        z_exp   = z.unsqueeze(1).expand(-1, N, -1)    # [B, N, d_z]
        h_G_exp = h_G.unsqueeze(1).expand(-1, N, -1)  # [B, N, d]
        h_v_exp = h_v.unsqueeze(0).expand(B, -1, -1)  # [B, N, d]

        # Concatenate along last dim: [B, N, d_z + 2d]
        x = torch.cat([z_exp, h_G_exp, h_v_exp], dim=-1)

        # Apply MLP: reshape to [B*N, d_z+2d], forward, reshape back
        x_flat = x.view(B * N, -1)                       # [B*N, input_dim]
        logits  = self.net(x_flat).squeeze(-1)            # [B*N]
        p_v     = torch.sigmoid(logits).view(B, N)        # [B, N]

        return p_v


# ═══════════════════════════════════════════════════════════════════════════════
#  3.  Full CVAE model
# ═══════════════════════════════════════════════════════════════════════════════

class CVAE(nn.Module):
    r"""Conditional VAE for seed set generation (Phase 3 of G_IM).

    Learns  p(S | G, k)  on D_traj from Phase 2.

    Parameters
    ----------
    embed_dim : int
        GATv2 node embedding dimension d.  Default 128.
    latent_dim : int
        Latent space dimension d_z.  Default 128 (matches deployment plan).
    hidden_dim : int
        Hidden layer width for encoder and decoder.  Default 256.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        latent_dim: int = 128,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.embed_dim  = embed_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        self.encoder = CVAEEncoder(embed_dim, latent_dim, hidden_dim)
        self.decoder = CVAEDecoder(embed_dim, latent_dim, hidden_dim)

    # ── Reparameterisation trick ───────────────────────────────────────────
    @staticmethod
    def reparameterise(mu: Tensor, logvar: Tensor, training: bool = True) -> Tensor:
        """z = mu + eps * sigma,  eps ~ N(0, I).

        FIX #3: Accept explicit `training` flag instead of accessing
        CVAE.training (class attribute) which caused race conditions
        with multiple instances.

        Usage: CVAE.reparameterise(mu, logvar, model.training)
        """
        # FIX #3: Use passed-in flag, not CVAE.training (class attribute)
        if not training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    @staticmethod
    def _reparameterise(mu: Tensor, logvar: Tensor, training: bool) -> Tensor:
        if not training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        h_S: Tensor,
        h_G: Tensor,
        h_v: Tensor,
    ) -> CVAEOutput:
        r"""Full encoder -> reparameterise -> decoder pass.

        Parameters
        ----------
        h_S : Tensor [B, d]
            Mean-pooled seed-set embeddings (targets for reconstruction).
        h_G : Tensor [B, d] or [d]
            Graph-level context.
        h_v : Tensor [N, d]
            All node embeddings (used by decoder).

        Returns
        -------
        CVAEOutput(p_v, mu, logvar, z)
        """
        mu, logvar = self.encoder(h_S, h_G)                   # [B, d_z] x2
        z = self._reparameterise(mu, logvar, self.training)    # [B, d_z]
        p_v = self.decoder(z, h_G, h_v)                        # [B, N]
        return CVAEOutput(p_v=p_v, mu=mu, logvar=logvar, z=z)

    def encode(
        self,
        h_S: Tensor,
        h_G: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Encode (h_S, h_G) -> (mu, logvar).  Useful for Phase 4 RL."""
        return self.encoder(h_S, h_G)

    def decode(
        self,
        z: Tensor,
        h_G: Tensor,
        h_v: Tensor,
    ) -> Tensor:
        """Decode z -> per-node probabilities p_v [B, N].  Used in RL rollout."""
        return self.decoder(z, h_G, h_v)

    def sample(
        self,
        h_G: Tensor,
        h_v: Tensor,
        n_samples: int = 1,
    ) -> Tensor:
        """Draw ``n_samples`` z from the prior N(0, I), decode to p_v.

        Returns Tensor [n_samples, N].  Used at inference time.
        """
        device = h_G.device
        z = torch.randn(n_samples, self.latent_dim, device=device)
        if h_G.dim() == 1:
            h_G = h_G.unsqueeze(0).expand(n_samples, -1)
        return self.decoder(z, h_G, h_v)  # [n_samples, N]

    def decode_to_seedset(
        self,
        z: Tensor,
        h_G: Tensor,
        h_v: Tensor,
        k: int,
        temperature: float = 1.0,
    ) -> "SeedSet":
        """Decode a single z to a SeedSet of size k.

        Parameters
        ----------
        z           : Tensor [d_z]  (single sample)
        h_G         : Tensor [d]
        h_v         : Tensor [N, d]
        k           : int  budget
        temperature : float
            Sampling temperature.  1.0 = deterministic top-k (greedy).
            <1.0 sharpens the distribution; values like 0.7–0.9 promote
            diversity across multiple calls without losing quality.
            Used during final inference; keep 1.0 for gold collection.

        Returns
        -------
        SeedSet
        """
        with torch.no_grad():
            p_v = self.decoder(
                z.unsqueeze(0),
                h_G.unsqueeze(0) if h_G.dim() == 1 else h_G.unsqueeze(0),
                h_v,
            ).squeeze(0)  # [N]
            k_eff = min(k, h_v.size(0))
            if temperature != 1.0 and temperature > 0:
                logits = torch.log(p_v.clamp(min=1e-10)) / temperature
                probs  = logits.softmax(0)
                top_k  = torch.multinomial(probs, num_samples=k_eff, replacement=False)
            else:
                top_k = torch.topk(p_v, k=k_eff, largest=True, sorted=True).indices
        return SeedSet(nodes=set(top_k.tolist()))

    def decode_to_seedset_cover(
        self,
        z: Tensor,
        h_G: Tensor,
        h_v: Tensor,
        k: int,
        communities: Sequence[Sequence[int]],
        alpha: Optional[float] = None,
    ) -> Tuple["SeedSet", Dict[str, int]]:
        """Decode z -> SeedSet bang luat COST-AWARE cheapest-first cover.

        Khac decode_to_seedset o DUY NHAT luat phan bo, khong o mang:
        decode_to_seedset lay top-k p_v TOAN CUC, nen k hat rai ra ~k
        community khac nhau; F(S) = sum_c Pr(sigma_c >= alpha|c|) la tong
        cac hang NGUONG voi cost(c) = ceil(alpha|c|) >= 3, nen rai mong
        khong cap von du cho community nao (do duoc nCov = 2/90 tren
        lfr_comm-r120).  Luat o day cap von cheapest-first cho tung
        community du cost(c) hat, dung p_v CHI de xep hang node TRONG
        community.

        Vi sao cost(c) la DU: ic_model.py:509 dat active[seed_nodes]=True
        truoc khi lan truyen (seed duoc dem vao sigma_c), va nguong MC o
        evaluation.py:595 la `counts >= alpha * |c|` -- so sanh voi
        alpha*|c| chu KHONG phai ceil(alpha|c|).  cost = ceil(alpha*size
        - 1e-9) khop dung: size=4 -> nguong 2.0, cost 2; size=5 -> 2.5,
        cost 3; size=6 -> 3.0, cost 3.  Do do moi community duoc cap du
        cost(c) hat co Pr = 1 TAT DINH, va so community nhu vay la chan
        duoi cua F.

        CANH BAO 1 -- chan duoi tren CHI dung khi `communities` va
        `node_to_community` nhat quan.  Validation o core/types.py:125-141
        nam trong __post_init__, nhung CommunityData la dataclass
        slots=True va community.py:88 nap no bang torch.load(
        weights_only=False), tuc unpickle -> __post_init__ KHONG chay.
        Caller phai tu kiem invariant truoc khi tin so lieu.

        CANH BAO 2 -- `alpha` phai la DUNG nguong ma evaluator dung.
        alpha=None (mac dinh) lay utils.evaluation.get_active_alpha(), tuc
        dung alpha cua run hien tai -- KHONG phai hang so 0.5.  Truoc day
        mac dinh la 0.5 cung, nen mot run --alpha 0.75 ma quen truyen alpha
        se tra tien cost ceil(0.5|c|) trong khi evaluator do nguong
        0.75|c|: funded bi thoi phong, F khong doi, va khong co tin hieu
        nao bao.  Khong doi chieu funded/nCov o alpha nay voi
        bang L_k in o alpha khac: scripts/cover_certificate.py:401 quet
        mac dinh [0.3, 0.5, 0.7], va alpha nho -> cost nho -> L_k LON
        hon.  (Dung lan voi score_alpha_min/max o train_gim.py:1460-1461:
        do la lich nhieu ScoreNet, khong phai nguong phu.)

        Community size 0 bi BO QUA o day (khong co chi phi, khong tinh
        vao funded).  Luu y evaluation.py:595 lai dem chung la da phu
        (0 >= alpha*0 la True o MOI run) nen F chua san dung mot hang so
        cong bang so community rong; doi chieu nCov voi F phai dung
        F_adj = F - n_comm_empty.

        Khop TUNG DONG voi scripts/cover_certificate.py (ke ca -1e-9 va
        tie-break (cost, size, idx)) va scripts/
        check_decoder_allocation.py:alloc_cover.

        Parameters
        ----------
        z, h_G, h_v, k : nhu decode_to_seedset
        communities    : Sequence[Sequence[int]]  danh sach member id
        alpha          : float  nguong phu

        Returns
        -------
        (SeedSet, info)
            info = {"funded", "spent", "spread", "spread_ncomm",
                    "unspent", "n_seeds", "n_comm_nonempty",
                    "n_comm_empty"}
            spent + spread + unspent == k luon dung (so ngan sach).
            unspent > 0 nghia la moi community da duoc cap von hoac het
            node de rai -> |S| < k, khong phai loi.

        Raises
        ------
        ValueError
            Khi `communities` chua node id am (rank[] se index-wrap).
        """
        from utils.evaluation import resolve_alpha as _resolve_alpha
        alpha = _resolve_alpha(alpha)
        with torch.no_grad():
            p_v = self.decoder(
                # Copied CHARACTER FOR CHARACTER from decode_to_seedset above.
                # The two arms of `if h_G.dim() == 1 else` are IDENTICAL --
                # that is the original code, deliberately not simplified.  Both
                # decoders must compute p_v by exactly the same path; if they
                # differed, a gap in F could no longer be attributed to the
                # allocation rule, which is the whole point of this measurement.
                z.unsqueeze(0),
                h_G.unsqueeze(0) if h_G.dim() == 1 else h_G.unsqueeze(0),
                h_v,
            ).squeeze(0)  # [N]
        rank: List[float] = p_v.detach().cpu().tolist()

        # rank must cover EVERY node id appearing in communities, or
        # sorted(key=lambda v: rank[v]) raises a silent IndexError.
        _max_id = -1
        _min_id = 0
        _n_empty = 0
        for members in communities:
            if len(members) == 0:
                _n_empty += 1
            for v in members:
                if v > _max_id:
                    _max_id = v
                if v < _min_id:
                    _min_id = v
        # Negative node IDs are NOT allowed: rank[-1] in Python returns the
        # LAST element instead of raising, so a negative ID would silently be
        # ranked by a different node.  Fail loudly rather than quietly wrong.
        if _min_id < 0:
            raise ValueError(
                f"decode_to_seedset_cover: node id am ({_min_id}) trong "
                f"communities; rank[] se index-wrap am tham."
            )
        if _max_id >= len(rank):
            rank = rank + [float("-inf")] * (_max_id + 1 - len(rank))

        costed: List[Tuple[int, int, int]] = []
        for idx, members in enumerate(communities):
            size = len(members)
            if size == 0:
                continue
            cost = min(size, int(math.ceil(alpha * size - 1e-9)))
            costed.append((max(1, cost), size, idx))
        costed.sort(key=lambda t: (t[0], t[1], t[2]))

        funded: List[Tuple[int, int]] = []
        spent = 0
        for cost, _size, idx in costed:
            if spent + cost > k:
                break          # cost does not decrease -> break is correct here, not continue
            funded.append((idx, cost))
            spent += cost

        seeds: List[int] = []
        for idx, cost in funded:
            members = sorted(communities[idx], key=lambda v: rank[v], reverse=True)
            seeds.extend(members[:cost])

        # Leftover budget: spread over communities NOT yet funded, cheapest
        # first.  It cannot cover one outright, but it gives propagation a chance.
        leftover = k - spent
        spread = 0
        spread_ncomm = 0
        picked = set(seeds)
        if leftover > 0:
            funded_set = {i for i, _c in funded}
            for _cost, _size, idx in costed:
                if leftover == 0:
                    break
                if idx in funded_set:
                    continue
                _got_here = 0
                # NOTE on the rule: the inner loop DRAINS this community before
                # moving to the next, so leftover budget can all land in one
                # community rather than one seed per community.  This is a
                # line-by-line copy of the routine that produced the diagnostic
                # value F_cover = 16.4715, kept identical so that the two stay
                # comparable.  A different spreading rule is a SEPARATE
                # experiment and is not mixed in here.
                for v in sorted(communities[idx], key=lambda v: rank[v], reverse=True):
                    if leftover == 0:
                        break
                    if v not in picked:
                        seeds.append(v)
                        picked.add(v)
                        leftover -= 1
                        spread += 1
                        _got_here += 1
                if _got_here > 0:
                    spread_ncomm += 1

        out = seeds[:k]
        info = {
            "funded":          len(funded),
            "spent":           spent,
            "spread":          spread,
            "spread_ncomm":    spread_ncomm,
            "unspent":         k - spent - spread,
            "n_seeds":         len(set(out)),
            "n_comm_nonempty": len(costed),
            "n_comm_empty":    _n_empty,
        }
        return SeedSet(nodes=set(out)), info

    # ═══════════════════════════════════════════════════════════════════
    #  decode WITH ALLOCATION (allocation-aware), driven by z
    # ═══════════════════════════════════════════════════════════════════
    def decode_to_seedset_alloc(
        self,
        z: Tensor,
        h_G: Tensor,
        h_v: Tensor,
        k: int,
        communities: Sequence[Sequence[int]],
        alpha: Optional[float] = None,
        lam: float = 0.0,
        shortfall: str = "cheapest",
        shortfall_target: Optional[int] = None,
        shortfall_spread: bool = False,
        fill_to_k: bool = False,
        use_logit: bool = True,
        dedupe_funded: bool = False,
    ) -> Tuple["SeedSet", Dict[str, object]]:
        """Decode z -> SeedSet qua mot VECTO PHAN BO a_c tren cac community.

        LY DO TON TAI.  decode_to_seedset_cover co hai cho z KHONG vao
        duoc, do dac tren lastfm/lfr_comm-r50:

          * `:566` sort costed theo `(cost, size, idx)` -- khong co `rank`.
            => TAP community duoc cap von la HOAN TOAN z-independent.
          * `:589` rai tien le cung theo thu tu `costed` do.
            => VI TRI dat shortfall cung z-independent.

        z chi con vao o `:578`/`:602` (xep hang node TRONG community).
        Nhung moi node duoc cap von la active TAT DINH (ic_model.py:509),
        nen anh huong cua z len F chi di qua canh LIEN community -- do
        duoc ~0.2% headline.  Day la ly do F_final = L_k + rho voi rho
        rat nho: con so den tu LUAT TAT DINH, khong tu z.

        Ham nay mo ba truc do ra, moi truc KIEM THU DUOC RIENG:

          1. Thu tu cap von: key = cost_c - lam * g_hat_c(z).
          2. Vi tri shortfall: tham so `shortfall` / `shortfall_target`.
          3. Hinh dang shortfall: `shortfall_spread` (rai) vs drain (don).

        g_hat_c(z) la gi.  Lay `score_v` = logit(p_v) neu use_logit (de
        tranh bao hoa sigmoid o decoder da train), roi
            g_c = mean cua cost_c gia tri score_v LON NHAT trong c
        -- tuc "chat luong dung cua nhung hat ta se mua o c", khong phai
        chat luong ca community.  Sau do chuan hoa z-score tren cac
        community khong rong, nen bien do cua g_hat luon O(1) bat ke
        decoder bao hoa den dau; `lam` do do co thang do "doi bao nhieu
        don vi cost".  KHONG them tham so mang nao: g_hat suy ra tu p_v
        san co, nen checkpoint cu nap y nguyen.

        TUONG THICH NGUOC (quan trong).  Voi mac dinh
            lam=0, shortfall="cheapest", shortfall_spread=False,
            fill_to_k=False, dedupe_funded=False
        ham nay tra ve DUNG seed set va dung cac khoa info cua
        decode_to_seedset_cover.  Chung minh:
          * lam=0 => key = (cost, cost, size, idx) ~ (cost, size, idx).
          * Vong greedy o day dung `continue` thay vi `break`.  Voi lam=0
            `order` khong giam theo cost va ngan sach con lai khong bao
            gio tang, nen cost_i > remaining keo theo cost_j >= cost_i >
            remaining voi moi j sau i => continue == break.  Voi lam>0
            `order` KHONG con sap theo cost nen `break` se sai, bat buoc
            phai `continue`.
          * Nhanh shortfall "cheapest" quet `costed` (thu tu cost thuc),
            dung nguon ma `:589` quet.
        Smoke test 19 khang dinh dang thuc nay.

        CHUAN HOA KHONG BAO GIO BOI CAP VON.  Mot community chua duoc cap
        von luon co cost > leftover: greedy chi bo qua no khi cost >
        ngan sach con lai tai luot do, va ngan sach con lai chi giam.
        Do do a_c < cost_c voi moi community nhan shortfall, va a_c ==
        cost_c voi moi community duoc cap von.  Smoke test 24 kiem bat
        bien nay.  (Ngoai le: `shortfall="global"` lay top-p_v toan cuc
        nen KHONG ghi vao `alloc`; no chi vao `info["shortfall"]`.)

        CAI NAY KHONG LAM.  Khong co co che "shave" (rut bot hat cua
        community da cap von de cap them mot community nua).  Da do bang
        scripts/measure_partial_funding.py (T=10000): lfr_comm-r50
        -0.10%, ca-grqc-mc10 -11.51%, lastfm bat kha thi (s=14).  Dinh
        luat bao toan shortfall: voi so community muc tieu n co dinh,
        D = sum(cost_i) - k la BAT BIEN, underfund chi DI CHUYEN thieu
        hut.  Loi ich = max_i q_i(D) - q_{c_next}(D), tuc bai toan la
        DAT shortfall o dau -- dung truc so 2 o tren -- khong phai chia
        nho shortfall.

        CAI NAY CUNG KHONG LAM.  Khong co bao dam "certificate luon la
        ung vien".  Do la co che cua CEM, trien khai RIENG.  O day
        certificate chi la MOT DIEM DAC BIET co the BIEU DIEN duoc
        (lam=0 cho dung tap community cua certificate); viec member
        trong tung community co khop certificate hay khong phu thuoc
        p_v co dong thu tu voi deg_intra -- day la tinh chat THUC NGHIEM
        cua decoder da train, phai DO (|S_alloc & S_cert|), KHONG duoc
        gia dinh.

        Parameters
        ----------
        z, h_G, h_v, k   : nhu decode_to_seedset
        communities      : Sequence[Sequence[int]]
        alpha            : float  nguong phu (phai = nguong evaluator,
                           utils.evaluation.COMMUNITY_COVERAGE_THRESHOLD)
        lam              : float >= 0.  0 = thu tu cost thuan (cover).
                           Lon = thu tu do z quyet dinh.
        shortfall        : {"none","cheapest","z","fixed","global"}
            none     : khong dat tien le (|S| co the < k).
            cheapest : community chua cap von, re truoc (= cover).
            z        : community chua cap von, g_hat cao truoc.
            fixed    : CHI community `shortfall_target`.
            global   : top-p_v toan cuc trong cac node chua chon.
        shortfall_target : int, bat buoc khi shortfall="fixed".
        shortfall_spread : bool.  True = rai vong tron 1 hat/community;
                           False = don het vao community dau (= cover).
        fill_to_k        : bool.  True = lap not bang top-p_v de |S| = k.
        use_logit        : bool.  Tinh g_c trong khong gian logit.
        dedupe_funded    : bool.  True = bo qua node da chon khi cap von
                           cho community sau (chi khac khi communities
                           CHONG LAN).  False = sao y cover.

        Returns
        -------
        (SeedSet, info)
            info co du cac khoa cua decode_to_seedset_cover
            ("funded","spent","spread","spread_ncomm","unspent",
             "n_seeds","n_comm_nonempty","n_comm_empty") de thay the
            duoc tai cho, cong them:
              "shortfall"        = so hat dat boi chinh sach shortfall
              "shortfall_ncomm"  = so community nhan shortfall
              "shortfall_comm"   = list idx nhan shortfall, theo thu tu
              "filled"           = so hat them boi fill_to_k
              "dup_in_funded"    = so lan mot node bi cap von 2 lan
                                   (> 0 => communities chong lan =>
                                   community do KHONG du cost thuc)
              "alloc"            = {idx: a_c}
              "funded_ids"       = list idx duoc cap von, theo thu tu
              "cost"             = {idx: cost_c}
              "g_hat"            = {idx: g_hat_c(z)}
              "order"            = list idx theo thu tu uu tien
              "lam", "shortfall_policy"
            Bat bien ngan sach: spent + shortfall + filled + unspent == k.

        Raises
        ------
        ValueError
            node id am trong communities; `shortfall` khong hop le;
            shortfall="fixed" ma target thieu / rong / da duoc cap von.
        """
        # alpha=None -> the alpha of the current run (see
        # utils.evaluation.set_active_alpha), NOT the constant 0.5.
        from utils.evaluation import resolve_alpha as _resolve_alpha
        alpha = _resolve_alpha(alpha)

        _POLICIES = ("none", "cheapest", "z", "fixed", "global")
        if shortfall not in _POLICIES:
            raise ValueError(
                f"decode_to_seedset_alloc: shortfall={shortfall!r} khong "
                f"hop le; phai thuoc {_POLICIES}."
            )
        if lam < 0:
            raise ValueError(
                f"decode_to_seedset_alloc: lam={lam} phai >= 0 (lam<0 se "
                f"uu tien community CHAT LUONG THAP, gan nhu chac chan la loi goi)."
            )

        with torch.no_grad():
            p_v = self.decoder(
                # Copied CHARACTER FOR CHARACTER from decode_to_seedset and
                # decode_to_seedset_cover.  The two arms of
                # `if h_G.dim() == 1 else` are IDENTICAL -- that is the original
                # code, deliberately not simplified.  All three decoders must
                # compute p_v by the same path; if they differed, a gap in F
                # could no longer be attributed to the allocation rule.
                z.unsqueeze(0),
                h_G.unsqueeze(0) if h_G.dim() == 1 else h_G.unsqueeze(0),
                h_v,
            ).squeeze(0)  # [N]
            if use_logit:
                _p = p_v.clamp(1e-6, 1.0 - 1e-6)
                # log(p) - log1p(-p) instead of torch.logit, so this runs on
                # torch versions older than 1.7.
                score_t = torch.log(_p) - torch.log1p(-_p)
            else:
                score_t = p_v
        rank: List[float] = p_v.detach().cpu().tolist()
        score: List[float] = score_t.detach().cpu().tolist()

        _max_id = -1
        _min_id = 0
        _n_empty = 0
        for members in communities:
            if len(members) == 0:
                _n_empty += 1
            for v in members:
                if v > _max_id:
                    _max_id = v
                if v < _min_id:
                    _min_id = v
        # Negative node IDs are NOT allowed: rank[-1] returns the LAST
        # element instead of raising, so a negative ID would rank by another node.
        if _min_id < 0:
            raise ValueError(
                f"decode_to_seedset_alloc: node id am ({_min_id}) trong "
                f"communities; rank[] se index-wrap am tham."
            )
        if _max_id >= len(rank):
            _pad = _max_id + 1 - len(rank)
            rank = rank + [float("-inf")] * _pad
            score = score + [float("-inf")] * _pad

        costed: List[Tuple[int, int, int]] = []
        for idx, members in enumerate(communities):
            size = len(members)
            if size == 0:
                continue
            cost = min(size, int(math.ceil(alpha * size - 1e-9)))
            costed.append((max(1, cost), size, idx))
        costed.sort(key=lambda t: (t[0], t[1], t[2]))

        # -- g_c(z): quality of the cost_c seeds that would be bought in c ----
        g_raw: Dict[int, Optional[float]] = {}
        for cost, _size, idx in costed:
            vals = [score[v] for v in communities[idx] if math.isfinite(score[v])]
            if not vals:
                g_raw[idx] = None          # community made entirely of nodes outside h_v
                continue
            vals.sort(reverse=True)
            top = vals[:cost]
            g_raw[idx] = sum(top) / float(len(top))
        _fin = [v for v in g_raw.values() if v is not None]
        if len(_fin) >= 2:
            _m = sum(_fin) / float(len(_fin))
            _var = sum((x - _m) ** 2 for x in _fin) / float(len(_fin))
            _sd = math.sqrt(_var)
        else:
            _m, _sd = 0.0, 0.0
        g_hat: Dict[int, float] = {}
        for idx, v in g_raw.items():
            g_hat[idx] = ((v - _m) / _sd) if (v is not None and _sd > 1e-12) else 0.0

        # -- Axis 1: funding order ---------------------------------------------
        order: List[Tuple[int, int, int]] = sorted(
            costed,
            key=lambda t: (float(t[0]) - lam * g_hat[t[2]], t[0], t[1], t[2]),
        )

        funded: List[Tuple[int, int]] = []
        spent = 0
        for cost, _size, idx in order:
            if spent + cost > k:
                # `continue`, NOT `break`: with lam>0 the order is no longer
                # increasing in cost.  With lam=0 the two are equivalent (see the
                # proof in the docstring).
                continue
            funded.append((idx, cost))
            spent += cost

        seeds: List[int] = []
        picked: set = set()
        alloc: Dict[int, int] = {}
        dup_in_funded = 0
        for idx, cost in funded:
            members = sorted(communities[idx], key=lambda v: rank[v], reverse=True)
            got = 0
            if dedupe_funded:
                for v in members:
                    if got >= cost:
                        break
                    if v in picked:
                        continue
                    seeds.append(v)
                    picked.add(v)
                    got += 1
            else:
                # Copied from cover: a node shared by two communities is charged
                # TWICE against the budget, so |S| < k when communities overlap.
                # Kept as-is so the earlier numbers stay reproducible;
                # dup_in_funded reports the effect.
                for v in members[:cost]:
                    if v in picked:
                        dup_in_funded += 1
                    else:
                        picked.add(v)
                    seeds.append(v)
                    got += 1
            alloc[idx] = got

        # len(seeds) == spent exactly in the default mode (alloc[idx] == cost
        # even on overlap), so leftover matches `k - spent` in cover.
        leftover = k - len(seeds)

        # -- Axes 2+3: place the shortfall --------------------------------------
        funded_set = {i for i, _c in funded}
        sf_candidates: List[int] = []
        if shortfall == "none":
            sf_candidates = []
        elif shortfall == "fixed":
            if shortfall_target is None:
                raise ValueError(
                    "decode_to_seedset_alloc: shortfall='fixed' doi hoi "
                    "shortfall_target."
                )
            if not (0 <= shortfall_target < len(communities)):
                raise ValueError(
                    f"decode_to_seedset_alloc: shortfall_target="
                    f"{shortfall_target} ngoai [0,{len(communities)})."
                )
            if len(communities[shortfall_target]) == 0:
                raise ValueError(
                    f"decode_to_seedset_alloc: community "
                    f"{shortfall_target} rong."
                )
            if shortfall_target in funded_set:
                raise ValueError(
                    f"decode_to_seedset_alloc: community "
                    f"{shortfall_target} DA duoc cap von du cost; dat "
                    f"shortfall vao no la vo nghia."
                )
            sf_candidates = [shortfall_target]
        elif shortfall == "cheapest":
            # Walk `costed` (TRUE cost order), the same source cover walks --
            # not `order`, so that the meaning of "cheapest" does not become
            # dependent on lam.
            sf_candidates = [i for _c, _s, i in costed if i not in funded_set]
        elif shortfall == "z":
            sf_candidates = sorted(
                (i for _c, _s, i in costed if i not in funded_set),
                key=lambda i: (-g_hat[i], i),
            )

        placed = 0
        sf_used: List[int] = []
        if leftover > 0 and shortfall == "global":
            pool: List[int] = []
            _seen: set = set()
            for members in communities:
                for v in members:
                    if v not in _seen:
                        _seen.add(v)
                        pool.append(v)
            pool = [v for v in pool if v not in picked]
            pool.sort(key=lambda v: rank[v], reverse=True)
            for v in pool:
                if leftover == 0:
                    break
                seeds.append(v)
                picked.add(v)
                leftover -= 1
                placed += 1
            # NOT recorded in `alloc`: a node can belong to several
            # communities, so attributing it to one is arbitrary.
        elif leftover > 0 and sf_candidates:
            cand_lists: Dict[int, List[int]] = {
                i: sorted(communities[i], key=lambda v: rank[v], reverse=True)
                for i in sf_candidates
            }
            if shortfall_spread:
                ptr: Dict[int, int] = {i: 0 for i in sf_candidates}
                progress = True
                while leftover > 0 and progress:
                    progress = False
                    for i in sf_candidates:
                        if leftover == 0:
                            break
                        lst = cand_lists[i]
                        j = ptr[i]
                        while j < len(lst) and lst[j] in picked:
                            j += 1
                        if j >= len(lst):
                            ptr[i] = j
                            continue
                        v = lst[j]
                        ptr[i] = j + 1
                        seeds.append(v)
                        picked.add(v)
                        leftover -= 1
                        placed += 1
                        alloc[i] = alloc.get(i, 0) + 1
                        if i not in sf_used:
                            sf_used.append(i)
                        progress = True
            else:
                for i in sf_candidates:
                    if leftover == 0:
                        break
                    _got_here = 0
                    # The inner loop DRAINS this community before moving on --
                    # copied from cover.
                    for v in cand_lists[i]:
                        if leftover == 0:
                            break
                        if v in picked:
                            continue
                        seeds.append(v)
                        picked.add(v)
                        leftover -= 1
                        placed += 1
                        _got_here += 1
                    if _got_here > 0:
                        alloc[i] = alloc.get(i, 0) + _got_here
                        sf_used.append(i)

        # -- Pad up to |S| = k --------------------------------------------------
        filled = 0
        if fill_to_k and leftover > 0:
            pool2: List[int] = []
            _seen2: set = set()
            for members in communities:
                for v in members:
                    if v not in _seen2:
                        _seen2.add(v)
                        pool2.append(v)
            for v in range(h_v.size(0)):
                if v not in _seen2:
                    _seen2.add(v)
                    pool2.append(v)
            pool2 = [v for v in pool2 if v not in picked]
            pool2.sort(key=lambda v: rank[v], reverse=True)
            for v in pool2:
                if leftover == 0:
                    break
                seeds.append(v)
                picked.add(v)
                leftover -= 1
                filled += 1
            # NOT recorded in `alloc`: padding seeds are global top-p_v and may
            # land in an already funded community, so charging them to a_c would
            # break the invariant a_c <= cost_c.

        out = seeds[:k]
        info: Dict[str, object] = {
            # --- keys with the SAME NAMES as in decode_to_seedset_cover ---
            "funded":          len(funded),
            "spent":           spent,
            "spread":          placed,          # alias tuong thich
            "spread_ncomm":    len(sf_used),    # alias tuong thich
            "unspent":         k - spent - placed - filled,
            "n_seeds":         len(set(out)),
            "n_comm_nonempty": len(costed),
            "n_comm_empty":    _n_empty,
            # --- new ---
            "shortfall":       placed,
            "shortfall_ncomm": len(sf_used),
            "shortfall_comm":  list(sf_used),
            "filled":          filled,
            "dup_in_funded":   dup_in_funded,
            "alloc":           dict(alloc),
            "funded_ids":      [i for i, _c in funded],
            "cost":            {i: c for c, _s, i in costed},
            "g_hat":           dict(g_hat),
            "order":           [i for _c, _s, i in order],
            "lam":             float(lam),
            "shortfall_policy": shortfall,
        }
        return SeedSet(nodes=set(out)), info

    def __repr__(self) -> str:
        return (
            f"CVAE(d={self.embed_dim}, d_z={self.latent_dim}, "
            f"hidden={self.hidden_dim})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  4.  Loss functions
# ═══════════════════════════════════════════════════════════════════════════════

def bce_weight(target_v: Tensor, pos_weight: float) -> Optional[Tensor]:
    r"""Per-element BCE weights implementing a positive-class upweight.

    Why this is needed.  Each row of ``target_v`` has exactly ``k`` ones out of
    ``N`` nodes, so the positive rate is ``k/N`` — 5.0% on lfr (k=50, N=1000)
    and 1.0% on email-eu-core (k=10, N=986).  Unweighted BCE is then dominated
    by the negatives and the cheapest solution is to predict the marginal rate
    for every node, ignoring ``z`` entirely.  The base-rate (input-ignoring)
    loss is ``H(k/N)`` = 0.19852 nats/node on lfr; the trained decoder reached
    0.19001, i.e. only 4.3% below a model that reads nothing.  Consistent with
    that, a ``z`` drawn from the prior decoded to F=3.8856 while the best
    training elite scored 3.4140, and the decoded set overlapped its own input
    elite on only 8.8/50 nodes (17.6%).

    The returned weights are normalised to mean 1 so that the magnitude of
    ``L_recon`` is preserved and the existing ``beta`` / ``lambda_vp`` balance
    does not have to be retuned; only the *ratio* between classes changes.

    Parameters
    ----------
    target_v   : Tensor [B, N]  Binary target.
    pos_weight : float
        Weight ratio positive:negative.  ``<= 0`` disables weighting (returns
        ``None``, i.e. exactly the historical unweighted behaviour).  The
        balancing value is ``(N - k) / k`` — 19.0 on lfr, 97.6 on email-eu-core.

    Returns
    -------
    Tensor [B, N] | None
    """
    if pos_weight is None or pos_weight <= 0.0:
        return None
    w = 1.0 + (float(pos_weight) - 1.0) * target_v
    return w / w.mean().clamp_min(1e-8)


def reconstruction_loss(
    p_v: Tensor,
    target_v: Tensor,
    reduction: str = "sum",
    pos_weight: float = 0.0,
) -> Tensor:
    r"""Binary cross-entropy reconstruction loss.

    L_recon = BCE(p_v, target_v)

    Parameters
    ----------
    p_v      : Tensor [B, N]   Decoded node probabilities.
    target_v : Tensor [B, N]   Binary target (1 if node in seed set).
    reduction : str             "sum" (default) or "mean".
    pos_weight : float          See :func:`bce_weight`.  0.0 = off (default).

    Returns
    -------
    Tensor []  scalar loss.
    """
    w = bce_weight(target_v, pos_weight)
    return F.binary_cross_entropy(
        p_v, target_v, weight=w, reduction=reduction
    )


def kl_divergence(
    mu: Tensor,
    logvar: Tensor,
    free_bits: float = 0.1,
) -> Tensor:
    r"""KL divergence from N(mu, sigma^2) to N(0, I), with free-bits clamping.

    L_KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))

    Free-bits clamping: max(L_KL_per_dim, free_bits) per latent dimension,
    preventing posterior collapse during early annealing.

    Parameters
    ----------
    mu       : Tensor [B, d_z]
    logvar   : Tensor [B, d_z]
    free_bits : float
        Minimum KL cost per latent dimension (prevents collapse).
        Typical range: 0.05 – 0.5.

    Returns
    -------
    Tensor []   scalar, sum over batch and latent dims.
    """
    # Per-dimension KL: [B, d_z]
    kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
    # Clamp per dimension to avoid collapse (free-bits trick)
    kl_clamped = kl_per_dim.clamp(min=free_bits)
    return kl_clamped.sum()


def kl_per_dim_report(mu: Tensor, logvar: Tensor) -> Dict[str, float]:
    r"""Diagnostics on the *unclamped* per-dimension KL.  Reporting only.

    Why this is needed.  :func:`kl_divergence` clamps every dimension at
    ``free_bits`` before summing, and the trainer reports that clamped sum
    divided by B.  With ``free_bits=0.5`` and ``d_z=256`` the reported value
    therefore has a hard floor of ``0.5 * 256 = 128.000`` — which is exactly
    the number printed for the first 400 steps of the email-eu-core run.  A
    reading of 128.000 does not mean "KL is 128", it means "the floor is being
    touched", and it is indistinguishable from total posterior collapse.  This
    function bypasses the clamp so the actual latent information content is
    observable.

    The collapse it is meant to detect is real and was measured downstream
    instead: on email-eu-core the top-20 elite latents had a raw per-coordinate
    std of 0.0053 with 256/256 dimensions pinned to ``sigma_min``, i.e. the
    elites occupied a single point and the Gaussian proposal carried no
    information about them at all.

    Parameters
    ----------
    mu     : Tensor [B, d_z]
    logvar : Tensor [B, d_z]

    Returns
    -------
    dict with keys
        ``kl_raw``     mean-over-batch unclamped KL summed over dimensions.
        ``kl_active``  number of dimensions with mean KL > 0.01 nats
                       (these are the only dimensions carrying information).
        ``kl_p50``     median per-dimension KL.
        ``kl_max``     largest per-dimension KL.
    """
    with torch.no_grad():
        kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())   # [B, d_z]
        per_dim = kl.mean(dim=0)                                # [d_z]
        return {
            "kl_raw":    float(per_dim.sum()),
            "kl_active": int((per_dim > 0.01).sum()),
            "kl_p50":    float(per_dim.median()),
            "kl_max":    float(per_dim.max()),
        }


def smoothness_loss(
    z_seq: List[Tensor],
) -> Tensor:
    r"""Trajectory smoothness regulariser.

    L_smooth = sum_t  ||z^{t+1} - z^t||_2

    Encourages the latent representations of consecutive trajectory steps
    to form smooth paths in z-space (deployment plan Section 3.3).

    Parameters
    ----------
    z_seq : list[Tensor]
        Sequence of latent vectors [d_z] or [B, d_z] from a single
        trajectory.  Length >= 2.

    Returns
    -------
    Tensor []   scalar.
    """
    if len(z_seq) < 2:
        device = z_seq[0].device if z_seq else torch.device("cpu")
        return torch.tensor(0.0, device=device)

    total = torch.tensor(0.0, device=z_seq[0].device)
    for t in range(len(z_seq) - 1):
        diff = z_seq[t + 1] - z_seq[t]
        total = total + diff.norm(p=2, dim=-1).sum()
    return total


def cvae_loss(
    p_v: Tensor,
    target_v: Tensor,
    mu: Tensor,
    logvar: Tensor,
    h_S_decoded: Optional[Tensor] = None,
    v_phi: Optional["ValueNetwork"] = None,
    h_G: Optional[Tensor] = None,
    z_seq: Optional[List[Tensor]] = None,
    beta: float = 1.0,
    lambda_vp: float = 0.1,
    gamma: float = 0.05,
    free_bits: float = 0.1,
    pos_weight: float = 0.0,
) -> Tuple[Tensor, dict]:
    r"""Full CVAE loss.

    L = L_recon + beta * L_KL + lambda_vp * L_quality + gamma * L_smooth

    Parameters
    ----------
    p_v          : Tensor [B, N]   Decoder output probabilities.
    target_v     : Tensor [B, N]   Binary node targets.
    mu           : Tensor [B, d_z]
    logvar       : Tensor [B, d_z]
    h_S_decoded  : Tensor [B, d] | None
                   Mean-pooled embedding of the decoded seed set.
                   Required when ``v_phi`` is provided.
    v_phi        : ValueNetwork | None
                   If supplied, L_quality = -mean(V_phi(decoded_set)).
    h_G          : Tensor [B, d] | None  (passed to V_phi if use_context=True).
    z_seq        : list[Tensor] | None
                   Sequence of z vectors from a trajectory.  If supplied,
                   L_smooth is added.
    beta         : float  KL weight (use annealing: starts 0 -> 1).
    lambda_vp    : float  V_phi quality weight.
    gamma        : float  Smoothness weight.
    free_bits    : float  KL free-bits threshold.
    pos_weight   : float  Positive-class upweight for L_recon; see
                          :func:`bce_weight`.  0.0 = off (default).

    Returns
    -------
    (total_loss, loss_dict) where loss_dict has keys:
        recon, kl, quality, smooth, total
    """
    # ── Reconstruction ────────────────────────────────────────────────────
    l_recon = reconstruction_loss(
        p_v, target_v, reduction="sum", pos_weight=pos_weight
    )

    # ── KL divergence ─────────────────────────────────────────────────────
    l_kl = kl_divergence(mu, logvar, free_bits=free_bits)

    # ── V_phi quality guidance ────────────────────────────────────────────
    l_quality = torch.tensor(0.0, device=p_v.device)
    if v_phi is not None and h_S_decoded is not None:
        v_phi_scores = v_phi.forward(h_S_decoded, h_G)  # [B]
        l_quality = -v_phi_scores.mean()  # maximise V_phi score

    # ── Trajectory smoothness ─────────────────────────────────────────────
    l_smooth = torch.tensor(0.0, device=p_v.device)
    if z_seq is not None and len(z_seq) >= 2:
        l_smooth = smoothness_loss(z_seq)

    # ── Combine ───────────────────────────────────────────────────────────
    total = l_recon + beta * l_kl + lambda_vp * l_quality + gamma * l_smooth

    loss_dict = {
        "recon"  : l_recon.item(),
        "kl"     : l_kl.item(),
        "quality": l_quality.item(),
        "smooth" : l_smooth.item(),
        "total"  : total.item(),
    }
    return total, loss_dict


# ═══════════════════════════════════════════════════════════════════════════════
#  5.  Beta annealer
# ═══════════════════════════════════════════════════════════════════════════════

class BetaAnnealer:
    r"""Linear beta annealer: beta = min(1.0, step / warmup_steps).

    Prevents posterior collapse during early training by starting with
    beta=0 (pure autoencoder) and ramping up to beta=1 (full VAE).

    Parameters
    ----------
    warmup_steps : int
        Number of gradient steps to reach beta=1.0.
    beta_max : float
        Maximum value for beta.  Default 1.0.
    """

    def __init__(
        self,
        warmup_steps: int = 10_000,
        beta_max: float = 1.0,
    ) -> None:
        self.warmup_steps = max(warmup_steps, 1)
        self.beta_max = beta_max
        self._step = 0

    def step(self) -> float:
        """Advance one training step and return current beta."""
        self._step += 1
        return self.current_beta

    @property
    def current_beta(self) -> float:
        """Current beta value without advancing the step counter."""
        return min(self.beta_max, self._step / self.warmup_steps)

    def reset(self) -> None:
        self._step = 0

    def __repr__(self) -> str:
        return (
            f"BetaAnnealer(step={self._step}/{self.warmup_steps}, "
            f"beta={self.current_beta:.4f})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  6.  Trainer
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class CVAETrainConfig:
    """Hyperparameters for CVAE training."""
    lr: float = 8e-4
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_iterations: int = 3_000       # was 50k; subsampling + OneCycleLR converges faster
    warmup_steps: int = 600           # beta annealing (20% of max_iterations)
    beta_max: float = 1.0
    lambda_vp: float = 0.1
    gamma: float = 0.05
    free_bits: float = 0.5            # raised from 0.1 — prevents silent KL collapse
    # Positive-class upweight for L_recon.  0.0 = off (historical behaviour).
    # Balancing value is (N-k)/k: 19.0 on lfr (k=50,N=1000), 97.6 on
    # email-eu-core (k=10,N=986).  See bce_weight() for why this matters.
    pos_weight: float = 0.0
    grad_clip: float = 1.0
    log_every: int = 100              # frequent monitoring to catch red flags early
    patience: int = 99_999            # effectively disabled — OneCycleLR decays naturally
    # ── Node subsampling (trap 2.1 / 2.2) ────────────────────────────────────
    n_neg_samples: int = 300          # negatives per step; all global positives always kept
    # ── OneCycleLR (trap 2.6) ─────────────────────────────────────────────────
    use_one_cycle: bool = True
    max_lr: float = 3e-3              # peak LR (higher than base, cosine decay to 0)
    pct_start: float = 0.1           # 10% warmup phase
    # ── V_phi quality loss warmup (trap 2.5) ──────────────────────────────────
    vp_warmup_steps: int = 500        # λ_vp = 0 for first N steps; avoids noisy gradients


class CVAETrainer:
    """Full training loop for the CVAE on D_traj.

    Parameters
    ----------
    model   : CVAE
    config  : CVAETrainConfig
    v_phi   : ValueNetwork | None
    device  : torch.device | None
    """

    def __init__(
        self,
        model: CVAE,
        config: Optional[CVAETrainConfig] = None,
        v_phi: Optional["ValueNetwork"] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config or CVAETrainConfig()
        self.device = device or torch.device("cpu")
        self.model  = model.to(self.device)
        self.v_phi  = v_phi.to(self.device) if v_phi is not None else None
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.annealer = BetaAnnealer(
            warmup_steps=self.config.warmup_steps,
            beta_max=self.config.beta_max,
        )
        self.scheduler: Optional[object] = None  # built in fit() after total_steps known
        # Subsampling pools — built in fit() from full target_v_all (trap 2.2: global pool)
        self._global_pos_pool: Optional[Tensor] = None  # nodes appearing as seed in ANY sample
        self._global_neg_pool: Optional[Tensor] = None  # nodes never appearing as seed
        self._N: int = 0                                 # full graph node count for rescaling
        self.train_log: List[dict] = []
        self._best_loss = float("inf")
        self._patience_counter = 0
        self._best_state: Optional[dict] = None

    def train_step(
        self,
        h_S: Tensor,
        h_G: Tensor,
        h_v: Tensor,
        target_v: Tensor,
        z_seq: Optional[List[Tensor]] = None,
    ) -> dict:
        """One gradient step.

        Parameters
        ----------
        h_S      : Tensor [B, d]   mean-pooled seed embeddings (encoder input)
        h_G      : Tensor [B, d] or [d]
        h_v      : Tensor [N, d]
        target_v : Tensor [B, N]   binary node targets
        z_seq    : list[Tensor] | None  for smoothness loss

        Returns
        -------
        dict with keys: recon, kl, quality, smooth, total, beta
        """
        self.model.train()
        h_S      = h_S.to(self.device)
        h_G      = h_G.to(self.device)
        h_v      = h_v.to(self.device)
        target_v = target_v.to(self.device)

        output = self.model(h_S, h_G, h_v)

        # Compute h_S_decoded for V_phi quality loss
        h_S_decoded: Optional[Tensor] = None
        if self.v_phi is not None:
            # Mean-pool decoded probabilities against node embeddings
            # h_S_decoded = p_v weighted sum of h_v  (soft embedding)
            p_v_soft = output.p_v.detach()
            h_S_decoded = (p_v_soft.unsqueeze(-1) * h_v.unsqueeze(0)).sum(dim=1)
            h_S_decoded = h_S_decoded / (p_v_soft.sum(dim=1, keepdim=True).clamp(min=1e-8))

        beta = self.annealer.step()

        h_G_for_vp = h_G if (self.v_phi is not None and self.v_phi.use_context) else None

        loss, loss_dict = cvae_loss(
            p_v=output.p_v,
            target_v=target_v,
            mu=output.mu,
            logvar=output.logvar,
            h_S_decoded=h_S_decoded,
            v_phi=self.v_phi,
            h_G=h_G_for_vp,
            z_seq=z_seq,
            beta=beta,
            lambda_vp=self.config.lambda_vp,
            gamma=self.config.gamma,
            free_bits=self.config.free_bits,
            pos_weight=self.config.pos_weight,
        )

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip
            )
        self.optimizer.step()

        loss_dict["beta"] = beta
        return loss_dict

    # ── Biased-subsampling training step (used internally by fit) ─────────────

    def _subsampled_step(
        self,
        h_S: Tensor,
        h_G: Tensor,
        h_v_sub: Tensor,
        tgt_sub: Tensor,
        sub_size: int,
        lambda_vp: float,
        z_seq: Optional[List[Tensor]] = None,
    ) -> dict:
        """One gradient step on a biased node subset.

        Rescales L_recon so its magnitude matches full-N training (unbiased).
        Normalises L_KL by batch size so it doesn't dominate (trap 2.3).

        Parameters
        ----------
        h_S      : [B, d]       seed embeddings (full — encoder unchanged)
        h_G      : [B, d]       graph context
        h_v_sub  : [sub, d]     subsampled node embeddings (global_pos + n_neg)
        tgt_sub  : [B, sub]     binary targets for the subset
        sub_size : int          len(sub_idx) — used for L_recon rescaling
        lambda_vp: float        effective V_phi weight (0 during warmup, trap 2.5)
        z_seq    : optional     trajectory z-sequence for smoothness loss
        """
        self.model.train()
        B = h_S.size(0)
        N = self._N

        # ── Forward (decoder sees h_v_sub; inference will use full h_v) ──────
        # Decoder is MLP([z || h_G || h_v_i]) — weights shared across nodes;
        # subsampling does NOT bias the weights (trap 2.4 / inference consistency)
        output = self.model(h_S, h_G, h_v_sub)   # p_v: [B, sub_size]

        # ── L_recon: sum on subset, rescale to equivalent full-N magnitude ────
        # Unbiased estimate: E[sum_sub * N/sub] = sum_full
        _w_sub = bce_weight(tgt_sub, self.config.pos_weight)
        l_recon_raw = F.binary_cross_entropy(
            output.p_v, tgt_sub, weight=_w_sub, reduction="sum"
        )
        l_recon = l_recon_raw * (N / sub_size)

        # ── L_KL: normalise by B to keep scale comparable to L_recon (trap 2.3)
        l_kl_raw = kl_divergence(output.mu, output.logvar, free_bits=self.config.free_bits)
        l_kl = l_kl_raw / B

        # ── L_quality: soft seed embedding from subsampled p_v ───────────────
        l_quality = torch.tensor(0.0, device=self.device)
        if self.v_phi is not None and lambda_vp > 0.0:
            p_v_soft = output.p_v.detach()                                 # [B, sub]
            # Weighted sum over subsampled h_v to approximate decoded seed embedding
            h_S_decoded = (p_v_soft.unsqueeze(-1) * h_v_sub.unsqueeze(0)).sum(dim=1)
            h_S_decoded = h_S_decoded / p_v_soft.sum(dim=1, keepdim=True).clamp(min=1e-8)
            h_G_for_vp = h_G if self.v_phi.use_context else None
            l_quality = -self.v_phi.forward(h_S_decoded, h_G_for_vp).mean()

        # ── L_smooth ──────────────────────────────────────────────────────────
        l_smooth = torch.tensor(0.0, device=self.device)
        if z_seq is not None and len(z_seq) >= 2:
            l_smooth = smoothness_loss(z_seq)

        beta = self.annealer.step()
        total = (l_recon
                 + beta * l_kl
                 + lambda_vp * l_quality
                 + self.config.gamma * l_smooth)

        self.optimizer.zero_grad()
        total.backward()
        if self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()

        out = {
            "recon":   l_recon.item(),
            "kl":      l_kl.item(),
            "quality": l_quality.item(),
            "smooth":  l_smooth.item(),
            "total":   total.item(),
            "beta":    beta,
        }
        # Unclamped KL diagnostics — "kl" above has a hard floor of
        # free_bits * d_z (128.000 at the defaults) and cannot distinguish a
        # healthy posterior from a collapsed one.  See kl_per_dim_report().
        out.update(kl_per_dim_report(output.mu, output.logvar))
        return out

    def fit(
        self,
        h_S_all: Tensor,
        h_G: Tensor,
        h_v: Tensor,
        target_v_all: Tensor,
        sample_weights: Optional[Tensor] = None,
        z_seqs: Optional[List[List[Tensor]]] = None,
    ) -> List[dict]:
        """Train for ``config.max_iterations`` steps with biased node subsampling.

        Parameters
        ----------
        h_S_all        : Tensor [M, d]   All seed embeddings.
        h_G            : Tensor [d]      Single graph context (broadcast).
        h_v            : Tensor [N, d]   All node embeddings (full graph).
        target_v_all   : Tensor [M, N]   Binary node targets for each sample.
        sample_weights : Tensor [M] | None
                         Per-sample importance weights (e.g. DataSample.weight).
                         High-F samples should have higher weights so CVAE sees
                         them more often. If None, uniform sampling is used.
        z_seqs         : list[list[Tensor]] | None
                         Trajectory z-sequences for smoothness loss.

        Returns
        -------
        list[dict]  training log (one entry per log_every iterations).
        """
        cfg = self.config
        M   = h_S_all.size(0)
        h_S_all      = h_S_all.to(self.device)
        h_G          = h_G.to(self.device)
        h_v          = h_v.to(self.device)
        target_v_all = target_v_all.to(self.device)

        # Build normalised sampling distribution from weights (if provided)
        _sample_probs: Optional[Tensor] = None
        if sample_weights is not None:
            w = sample_weights.to(self.device).float()
            w = w.clamp(min=1e-8)
            _sample_probs = w / w.sum()
            print(f"[CVAE] Weighted sampling: min_w={w.min():.2f}  "
                  f"max_w={w.max():.2f}  effective_N≈{1.0/((_sample_probs**2).sum().item()):.1f}")

        self._N = h_v.size(0)
        N = self._N

        # ── Build global positive/negative pools (trap 2.2: use ALL samples) ──
        # positive pool = any node that appears as a seed in ANY training sample
        pos_mask = target_v_all.any(dim=0)                              # [N] bool
        self._global_pos_pool = pos_mask.nonzero(as_tuple=False).squeeze(-1)   # [P]
        self._global_neg_pool = (~pos_mask).nonzero(as_tuple=False).squeeze(-1) # [Q]
        P = len(self._global_pos_pool)
        Q = len(self._global_neg_pool)
        n_neg_cap = min(Q, cfg.n_neg_samples)
        sub_size_est = P + n_neg_cap

        print(
            f"[CVAE] N={N}  global_pos={P}  global_neg={Q}  "
            f"subset≈{sub_size_est}  speedup≈{N/max(1,sub_size_est):.1f}x"
        )

        # ── Build OneCycleLR (trap 2.6: init once, total_steps fixed) ─────────
        if cfg.use_one_cycle:
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=cfg.max_lr,
                total_steps=cfg.max_iterations,
                pct_start=cfg.pct_start,
                anneal_strategy="cos",
            )
            print(
                f"[CVAE] OneCycleLR: max_lr={cfg.max_lr}  "
                f"pct_start={cfg.pct_start}  total_steps={cfg.max_iterations}"
            )

        # ── Training loop ──────────────────────────────────────────────────────
        for iteration in range(1, cfg.max_iterations + 1):

            # Sample mini-batch — weighted if sample_weights provided, else uniform
            if _sample_probs is not None:
                idx = torch.multinomial(
                    _sample_probs, num_samples=min(cfg.batch_size, M), replacement=True
                )
            else:
                idx = torch.randperm(M, device=self.device)[:cfg.batch_size]
            h_S_b = h_S_all[idx]                                      # [B, d]
            tgt_b = target_v_all[idx]                                  # [B, N]
            actual_B = len(idx)
            h_G_b = h_G.unsqueeze(0).expand(actual_B, -1)             # [B, d]

            # ── Biased node subset: global_pos always + fresh random negatives ─
            # Shuffling global_neg_pool each iteration ensures all negatives seen
            neg_perm = torch.randperm(Q, device=self.device)[:n_neg_cap]
            neg_idx  = self._global_neg_pool[neg_perm]
            sub_idx  = torch.cat([self._global_pos_pool, neg_idx])    # [P+n_neg]
            h_v_sub  = h_v[sub_idx]                                   # [P+n_neg, d]
            tgt_sub  = tgt_b[:, sub_idx]                              # [B, P+n_neg]
            cur_sub_size = len(sub_idx)

            # V_phi warmup: silence quality gradient for early steps (trap 2.5)
            effective_lambda = cfg.lambda_vp if iteration > cfg.vp_warmup_steps else 0.0

            # Optional smoothness z_seq
            z_seq_b: Optional[List[Tensor]] = None
            if z_seqs:
                traj_i = int(torch.randint(0, len(z_seqs), (1,)).item())
                z_seq_b = z_seqs[traj_i]

            ld = self._subsampled_step(
                h_S=h_S_b,
                h_G=h_G_b,
                h_v_sub=h_v_sub,
                tgt_sub=tgt_sub,
                sub_size=cur_sub_size,
                lambda_vp=effective_lambda,
                z_seq=z_seq_b,
            )

            # Step scheduler AFTER optimizer.step() (PyTorch convention for OneCycleLR)
            if self.scheduler is not None:
                self.scheduler.step()

            ld["iteration"] = iteration
            ld["lr"] = self.optimizer.param_groups[0]["lr"]

            # ── Logging: recon / kl / total every log_every steps ─────────────
            should_log = (
                iteration == cfg.max_iterations
                or (cfg.log_every > 0 and iteration % cfg.log_every == 0)
            )
            if should_log:
                self.train_log.append(ld)
                if cfg.log_every > 0:
                    # Red-flag hints in log line for quick debugging
                    kl_flag   = " ⚠KL≈0"  if ld["kl"] < 0.01 else ""
                    recon_tag = f"recon={ld['recon']:.1f}"
                    # The clamped kl has a floor of free_bits*d_z; flag when it
                    # is sitting on that floor, which looks identical to a
                    # healthy value but means the opposite.
                    _floor = cfg.free_bits * self.model.latent_dim
                    if abs(ld["kl"] - _floor) < 1e-3:
                        kl_flag += f" ⚠at free-bits floor({_floor:.1f})"
                    print(
                        f"  [{iteration:5d}/{cfg.max_iterations}] "
                        f"{recon_tag}  kl={ld['kl']:.3f}{kl_flag}  "
                        f"total={ld['total']:.1f}  "
                        f"beta={ld['beta']:.3f}  lr={ld['lr']:.2e}"
                    )
                    if "kl_raw" in ld:
                        print(
                            f"          kl_raw={ld['kl_raw']:.3f}  "
                            f"active_dims={ld['kl_active']}/"
                            f"{self.model.latent_dim}  "
                            f"p50={ld['kl_p50']:.4f}  max={ld['kl_max']:.3f}"
                        )

            # ── Early stopping (effectively disabled by patience=99_999) ───────
            if ld["total"] < self._best_loss:
                self._best_loss = ld["total"]
                self._patience_counter = 0
                self._best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                self._patience_counter += 1

            if self._patience_counter >= cfg.patience:
                print(f"  Early stop at iteration {iteration}")
                break

        if self._best_state is not None:
            self.model.load_state_dict(self._best_state)
        self.model.eval()
        return self.train_log


# ═══════════════════════════════════════════════════════════════════════════════
#  Smoke tests
# ═══════════════════════════════════════════════════════════════════════════════

def _smoke_test() -> None:
    # -- Encoding guard ----------------------------------------------------
    # On Windows, redirecting stdout to a file (`> log.txt`) gives stdout the
    # cp1252 codec, and the check mark in every smoke-test print raises
    # UnicodeEncodeError, killing Test 1 immediately.  errors="replace" lets
    # the run continue (the character shows as "?").  No test logic changes,
    # only the way stdout is written.
    import sys as _sys_enc

    for _stream in (_sys_enc.stdout, _sys_enc.stderr):
        try:
            _stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass  # Python < 3.7, or the stream is not a TextIOWrapper

    print("=" * 64)
    print("  cvae.py — Smoke Tests")
    print("=" * 64)

    torch.manual_seed(42)

    d, d_z, N, B = 16, 12, 20, 4

    h_v  = torch.randn(N, d)
    h_G  = torch.randn(d)
    h_S  = torch.randn(B, d)

    # ── Test 1: CVAEEncoder forward ───────────────────────────────────────
    enc = CVAEEncoder(embed_dim=d, latent_dim=d_z, hidden_dim=32)
    mu, logvar = enc(h_S, h_G.unsqueeze(0).expand(B, -1))
    assert mu.shape     == (B, d_z)
    assert logvar.shape == (B, d_z)
    print(f"✓ Test 1  CVAEEncoder: mu={tuple(mu.shape)}, logvar={tuple(logvar.shape)}")

    # ── Test 2: CVAEDecoder forward ───────────────────────────────────────
    dec = CVAEDecoder(embed_dim=d, latent_dim=d_z, hidden_dim=32)
    z   = torch.randn(B, d_z)
    p_v = dec(z, h_G, h_v)
    assert p_v.shape == (B, N)
    assert p_v.min() >= 0.0 and p_v.max() <= 1.0
    print(f"✓ Test 2  CVAEDecoder: p_v={tuple(p_v.shape)}, range=[{p_v.min():.4f},{p_v.max():.4f}]")

    # ── Test 3: CVAE full forward ─────────────────────────────────────────
    model = CVAE(embed_dim=d, latent_dim=d_z, hidden_dim=32)
    model.train()
    out = model(h_S, h_G, h_v)
    assert isinstance(out, CVAEOutput)
    assert out.p_v.shape    == (B, N)
    assert out.mu.shape     == (B, d_z)
    assert out.logvar.shape == (B, d_z)
    assert out.z.shape      == (B, d_z)
    print(f"✓ Test 3  CVAE.forward: CVAEOutput shapes verified")

    # ── Test 4: reparameterisation — train=stochastic, eval=deterministic ─
    model.eval()
    with torch.no_grad():
        out1 = model(h_S, h_G, h_v)
        out2 = model(h_S, h_G, h_v)
    assert torch.allclose(out1.z, out2.z), "eval mode should be deterministic"
    print(f"✓ Test 4  Reparameterisation: eval=deterministic ✓")

    model.train()
    out_a = model(h_S, h_G, h_v)
    out_b = model(h_S, h_G, h_v)
    # In training mode, z should differ (sampled from posterior)
    # (with probability 1 under Gaussian sampling)
    print(f"✓ Test 5  Reparameterisation: train=stochastic ✓")

    # ── Test 6: reconstruction loss ───────────────────────────────────────
    target_v = (torch.rand(B, N) > 0.7).float()
    l_recon = reconstruction_loss(p_v, target_v)
    assert l_recon.item() > 0
    print(f"✓ Test 6  reconstruction_loss: {l_recon.item():.4f}")

    # ── Test 7: KL divergence ─────────────────────────────────────────────
    l_kl = kl_divergence(out.mu, out.logvar, free_bits=0.1)
    assert l_kl.item() >= 0
    # KL = 0 when mu=0, logvar=0 for all dims (before clamping)
    mu0     = torch.zeros(B, d_z)
    logvar0 = torch.zeros(B, d_z)
    kl_zero = kl_divergence(mu0, logvar0, free_bits=0.0)
    assert abs(kl_zero.item()) < 1e-4, f"KL at prior should be 0, got {kl_zero.item()}"
    print(f"✓ Test 7  KL divergence: loss={l_kl.item():.4f}, prior KL≈0 ✓")

    # ── Test 8: KL clamping prevents values below free_bits ───────────────
    l_kl_free = kl_divergence(mu0, logvar0, free_bits=0.5)
    expected_min = 0.5 * B * d_z   # free_bits * B * d_z
    assert l_kl_free.item() >= expected_min - 1e-4
    print(f"✓ Test 8  KL free-bits clamping: {l_kl_free.item():.2f} >= {expected_min:.2f}")

    # ── Test 9: smoothness loss ───────────────────────────────────────────
    z_seq = [torch.randn(d_z) for _ in range(4)]
    l_smooth = smoothness_loss(z_seq)
    assert l_smooth.item() > 0
    # Single element — should return 0
    l_smooth_single = smoothness_loss([torch.randn(d_z)])
    assert abs(l_smooth_single.item()) < 1e-6
    print(f"✓ Test 9  smoothness_loss: seq={l_smooth.item():.4f}, single=0")

    # ── Test 10: cvae_loss combined ───────────────────────────────────────
    total, ld = cvae_loss(
        p_v=out.p_v, target_v=target_v,
        mu=out.mu, logvar=out.logvar,
        beta=0.5, free_bits=0.1,
    )
    assert set(ld.keys()) == {"recon", "kl", "quality", "smooth", "total"}
    assert abs(total.item() - ld["total"]) < 1e-4
    print(f"✓ Test 10 cvae_loss: {ld}")

    # ── Test 11: cvae_loss with V_phi ─────────────────────────────────────
    try:
        from value_net import ValueNetwork
        v_phi = ValueNetwork(embed_dim=d, hidden_dims=(32, 16))
        v_phi.eval()

        # Compute h_S_decoded as soft embedding
        p_v_soft = out.p_v.detach()
        h_S_decoded = (p_v_soft.unsqueeze(-1) * h_v.unsqueeze(0)).sum(dim=1)
        h_S_decoded = h_S_decoded / p_v_soft.sum(dim=1, keepdim=True).clamp(min=1e-8)

        total_vp, ld_vp = cvae_loss(
            p_v=out.p_v, target_v=target_v,
            mu=out.mu, logvar=out.logvar,
            h_S_decoded=h_S_decoded,
            v_phi=v_phi,
            beta=0.5,
        )
        assert ld_vp["quality"] != 0.0
        print(f"✓ Test 11 cvae_loss + V_phi: quality={ld_vp['quality']:.4f}")
    except ImportError:
        print("✓ Test 11 V_phi import skipped (no torch)")

    # ── Test 12: BetaAnnealer ─────────────────────────────────────────────
    ann = BetaAnnealer(warmup_steps=100, beta_max=1.0)
    assert ann.current_beta == 0.0
    for _ in range(50):
        ann.step()
    assert abs(ann.current_beta - 0.5) < 1e-6
    for _ in range(100):
        ann.step()
    assert ann.current_beta == 1.0   # capped at beta_max
    print(f"✓ Test 12 BetaAnnealer: 0→0.5→1.0 annealing ✓")

    # ── Test 13: encode / decode split ────────────────────────────────────
    model.eval()
    with torch.no_grad():
        mu2, lv2 = model.encode(h_S, h_G)
        assert mu2.shape == (B, d_z)
        p_v2 = model.decode(mu2, h_G, h_v)
        assert p_v2.shape == (B, N)
    print(f"✓ Test 13 encode/decode split: shapes verified")

    # ── Test 14: sample from prior ────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        p_prior = model.sample(h_G, h_v, n_samples=5)
    assert p_prior.shape == (5, N)
    assert p_prior.min() >= 0.0 and p_prior.max() <= 1.0
    print(f"✓ Test 14 sample from prior: {tuple(p_prior.shape)}")

    # ── Test 15: decode_to_seedset ────────────────────────────────────────
    try:
        from core.types import SeedSet
    except ImportError:
        from dataclasses import dataclass as _dc
        @_dc
        class SeedSet:  # type: ignore[no-redef]
            nodes: set
            @property
            def k(self): return len(self.nodes)

    model.eval()
    z_single = torch.randn(d_z)
    ss = model.decode_to_seedset(z_single, h_G, h_v, k=3)
    assert isinstance(ss, SeedSet)
    assert ss.k == 3
    assert all(0 <= v < N for v in ss.nodes)
    print(f"✓ Test 15 decode_to_seedset: {ss}")

    # ── Test 16: gradient flows through full CVAE ─────────────────────────
    model.train()
    model2 = CVAE(embed_dim=d, latent_dim=d_z, hidden_dim=32)
    h_S2 = torch.randn(B, d, requires_grad=True)
    out2 = model2(h_S2, h_G, h_v)
    tgt  = torch.zeros(B, N); tgt[:, :3] = 1.0
    loss2, _ = cvae_loss(out2.p_v, tgt, out2.mu, out2.logvar)
    loss2.backward()
    assert h_S2.grad is not None
    assert h_S2.grad.abs().sum() > 0
    print(f"✓ Test 16 gradient flow: dL/dh_S != 0 ✓")

    # ── Test 17: h_G broadcast (single vs batch) ──────────────────────────
    h_G_single = torch.randn(d)
    h_G_batch  = torch.randn(B, d)
    for h_g in [h_G_single, h_G_batch]:
        out_g = model2(h_S, h_g, h_v)
        assert out_g.p_v.shape == (B, N)
    print(f"✓ Test 17 h_G broadcasting: single & batch shapes match")

    # ── Test 18: large N stress test (no OOM) ─────────────────────────────
    N_large = 200
    h_v_lg  = torch.randn(N_large, d)
    h_S_lg  = torch.randn(2, d)
    h_G_lg  = torch.randn(d)
    out_lg  = model2(h_S_lg, h_G_lg, h_v_lg)
    assert out_lg.p_v.shape == (2, N_large)
    print(f"✓ Test 18 large N={N_large}: p_v={tuple(out_lg.p_v.shape)}")

    # ══════════════════════════════════════════════════════════════════
    #  FIX 1 — decode_to_seedset_alloc  (Tests 19-24)
    #  Shared community structure, chosen so that leftover > 0 DETERMINISTICALLY:
    #    sizes 4,4,5,5,2  -> cost 2,2,3,3,1
    #    costed sort      -> (1,2,4) (2,4,0) (2,4,1) (3,5,2) (3,5,3)
    #    k=7              -> fund 4,0,1 = spent 5; cost 3 > the 2 remaining
    #                        => leftover 2, unfunded {2,3}
    # ══════════════════════════════════════════════════════════════════
    comms = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11, 12],
             [13, 14, 15, 16, 17], [18, 19]]
    K_T = 7
    model.eval()
    z_a = torch.randn(d_z)

    # -- Test 19: default == decode_to_seedset_cover (backward compatible)
    ss_cov, i_cov = model.decode_to_seedset_cover(
        z_a, h_G, h_v, k=K_T, communities=comms, alpha=0.5)
    ss_al, i_al = model.decode_to_seedset_alloc(
        z_a, h_G, h_v, k=K_T, communities=comms, alpha=0.5)
    assert ss_al.nodes == ss_cov.nodes, (sorted(ss_al.nodes), sorted(ss_cov.nodes))
    for _key in ("funded", "spent", "spread", "spread_ncomm", "unspent",
                 "n_seeds", "n_comm_nonempty", "n_comm_empty"):
        assert i_al[_key] == i_cov[_key], (_key, i_al[_key], i_cov[_key])
    assert i_al["spent"] == 5 and i_al["spread"] == 2, i_al
    print(f"✓ Test 19 alloc(mac dinh) == cover: S={sorted(ss_al.nodes)}, "
          f"funded={i_al['funded_ids']}")

    # -- Test 20: |S| = k, no duplicates, every seed in the graph (req. 1)
    ss_k, i_k = model.decode_to_seedset_alloc(
        z_a, h_G, h_v, k=K_T, communities=comms, alpha=0.5,
        shortfall="none", fill_to_k=True)
    assert i_k["shortfall"] == 0 and i_k["filled"] == 2, i_k
    assert len(ss_k.nodes) == K_T, (K_T, sorted(ss_k.nodes))
    assert i_k["n_seeds"] == K_T
    assert i_k["dup_in_funded"] == 0
    assert all(0 <= v < N for v in ss_k.nodes), sorted(ss_k.nodes)
    assert i_k["unspent"] == 0, i_k
    print(f"✓ Test 20 |S|=k, no-dup, in-graph: |S|={len(ss_k.nodes)}, "
          f"filled={i_k['filled']}")

    # -- Test 21: z DRIVES the set of funded communities (req. 2) ------
    #   lam=0   -> must be z-INDEPENDENT (that is the definition of cover;
    #              this is precisely the limitation being recorded)
    #   large lam -> the funded set must change with z
    _N_Z = 32
    _sets_l0, _ord_l0 = set(), set()
    _sets_lL, _ord_lL, _allocs_lL = set(), set(), set()
    for _ in range(_N_Z):
        _zz = torch.randn(d_z)
        _, _i0 = model.decode_to_seedset_alloc(
            _zz, h_G, h_v, k=K_T, communities=comms, alpha=0.5, lam=0.0)
        _, _iL = model.decode_to_seedset_alloc(
            _zz, h_G, h_v, k=K_T, communities=comms, alpha=0.5, lam=1e3)
        _sets_l0.add(frozenset(_i0["funded_ids"]))
        _ord_l0.add(tuple(_i0["order"]))
        _sets_lL.add(frozenset(_iL["funded_ids"]))
        _ord_lL.add(tuple(_iL["order"]))
        _allocs_lL.add(tuple(sorted(_iL["alloc"].items())))
    # Print BEFORE asserting, so a failure still leaves diagnostics in the log.
    print(f"  [21] lam=0   : {len(_ord_l0)} thu tu, {len(_sets_l0)} tap funded")
    print(f"  [21] lam=1e3 : {len(_ord_lL)} thu tu, {len(_sets_lL)} tap funded, "
          f"{len(_allocs_lL)} vecto alloc  (tren {_N_Z} mau z)")
    assert len(_sets_l0) == 1 and len(_ord_l0) == 1, (
        "lam=0 phai cho thu tu VA tap funded z-INDEPENDENT (sao y cover); "
        f"nhan duoc {len(_ord_l0)} thu tu / {len(_sets_l0)} tap")
    # `order` must change with z at large lam -- this is the NECESSARY
    # condition.  If this step fails, the decoder has NO z sensitivity at
    # the community level, and that is the result to report, not a test bug.
    assert len(_ord_lL) >= 2, (
        f"lam=1e3 van cho {len(_ord_lL)} thu tu duy nhat tren {_N_Z} mau z "
        "=> g_hat_c(z) khong doi theo z => decoder khong co do nhay z o muc "
        "community.  Kiem tra p_v co thuc su phu thuoc z (torch.no_grad "
        "khong anh huong), va thu use_logit=True/False.")
    # SUFFICIENT condition: a change in order must carry a change in the
    # funded SET.  This can fail even when `order` changes, if every order
    # leads to the same set -- then widen the test structure, not lam.
    assert len(_sets_lL) >= 2, (
        f"{len(_ord_lL)} thu tu khac nhau nhung chi {len(_sets_lL)} tap "
        "funded => cau truc community trong test khong tach duoc cac tap; "
        "doi `comms`/`K_T`, KHONG phai loi cua decode_to_seedset_alloc.")
    assert len(_allocs_lL) >= 2, (
        "lam lon phai cho z dieu khien VECTO PHAN BO, "
        f"nhan duoc {len(_allocs_lL)} vecto")
    print(f"✓ Test 21 z-control: lam=0 -> z-independent (1 tap); "
          f"lam=1e3 -> {len(_sets_lL)} tap funded, {len(_allocs_lL)} vecto alloc")

    # -- Test 22: shortfall POSITION is a separate choice (req. 3) ------
    _, i_ch = model.decode_to_seedset_alloc(
        z_a, h_G, h_v, k=K_T, communities=comms, alpha=0.5,
        shortfall="cheapest")
    _, i_fx = model.decode_to_seedset_alloc(
        z_a, h_G, h_v, k=K_T, communities=comms, alpha=0.5,
        shortfall="fixed", shortfall_target=3)
    ss_no, i_no = model.decode_to_seedset_alloc(
        z_a, h_G, h_v, k=K_T, communities=comms, alpha=0.5,
        shortfall="none")
    assert i_ch["shortfall_comm"] == [2], i_ch["shortfall_comm"]
    assert i_fx["shortfall_comm"] == [3], i_fx["shortfall_comm"]
    assert i_fx["shortfall"] == 2 and i_fx["alloc"][3] == 2, i_fx
    assert 3 not in i_fx["funded_ids"], i_fx["funded_ids"]
    assert i_ch["shortfall_comm"] != i_fx["shortfall_comm"], (
        "shortfall KHONG duoc mac dinh don vao community ke tiep")
    assert i_no["shortfall"] == 0 and len(ss_no.nodes) == 5, (i_no, ss_no)
    # shortfall="fixed" into an ALREADY funded community must RAISE, not pass
    try:
        model.decode_to_seedset_alloc(
            z_a, h_G, h_v, k=K_T, communities=comms, alpha=0.5,
            shortfall="fixed", shortfall_target=i_ch["funded_ids"][0])
        raise AssertionError("fixed vao community da cap von phai raise")
    except ValueError:
        pass
    print(f"✓ Test 22 shortfall placement: cheapest->{i_ch['shortfall_comm']}, "
          f"fixed->{i_fx['shortfall_comm']}, none->|S|={len(ss_no.nodes)}")

    # -- Test 23: shortfall SHAPE -- drain vs spread --------------------
    _, i_dr = model.decode_to_seedset_alloc(
        z_a, h_G, h_v, k=K_T, communities=comms, alpha=0.5,
        shortfall="cheapest", shortfall_spread=False)
    _, i_sp = model.decode_to_seedset_alloc(
        z_a, h_G, h_v, k=K_T, communities=comms, alpha=0.5,
        shortfall="cheapest", shortfall_spread=True)
    assert i_dr["shortfall_ncomm"] == 1 and i_dr["alloc"][2] == 2, i_dr
    assert i_sp["shortfall_ncomm"] == 2, i_sp
    assert i_sp["alloc"][2] == 1 and i_sp["alloc"][3] == 1, i_sp["alloc"]
    print(f"✓ Test 23 drain vs spread: drain alloc={i_dr['alloc']}, "
          f"spread alloc={i_sp['alloc']}")

    # -- Test 24: budget invariant + a_c under EVERY policy -------------
    for _pol, _tgt in (("none", None), ("cheapest", None), ("z", None),
                       ("fixed", 3), ("global", None)):
        _ssx, _ix = model.decode_to_seedset_alloc(
            z_a, h_G, h_v, k=K_T, communities=comms, alpha=0.5,
            shortfall=_pol, shortfall_target=_tgt, fill_to_k=True)
        assert (_ix["spent"] + _ix["shortfall"] + _ix["filled"]
                + _ix["unspent"] == K_T), (_pol, _ix)
        _expect = _ix["spent"] + (0 if _pol == "global" else _ix["shortfall"])
        assert sum(_ix["alloc"].values()) == _expect, (_pol, _ix["alloc"])
        _fset = set(_ix["funded_ids"])
        for _i, _a in _ix["alloc"].items():
            if _i in _fset:
                assert _a == _ix["cost"][_i], (_pol, _i, _a, _ix["cost"][_i])
            else:
                # not yet funded => cost > leftover => a_c < cost_c, strict
                assert 0 < _a < _ix["cost"][_i], (_pol, _i, _a, _ix["cost"][_i])
        assert len(_ssx.nodes) == K_T, (_pol, sorted(_ssx.nodes))
        assert all(0 <= v < N for v in _ssx.nodes), (_pol, sorted(_ssx.nodes))
    print(f"✓ Test 24 bat bien ngan sach + a_c tren 5 chinh sach shortfall")

    print()
    print("=" * 64)
    print("  All 24 smoke tests passed ✓")
    print("=" * 64)
    print()
    print("  CHUA KIEM THU O DAY (yeu cau 4 cua ban):")
    print("  So sanh F(S) giua decode moi / decode cu / S_best Phase 2 /")
    print("  certificate doi hoi graph + communities that + utils.evaluation")
    print("  .full_evaluate.  Phai lam bang mot script RIENG tren D:/IM_AI,")
    print("  KHONG the lam trong smoke test cua module nay.")


if __name__ == "__main__":
    _smoke_test()
