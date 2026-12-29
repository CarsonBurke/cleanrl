"""What limits gain per turn on risen saved lives? (Lead 64f202ca + 5ac03f47 + e8ee3102 + 9f4c1e5f + 9dc80452).

Simulator is used STRICTLY for grading held policies and collecting fresh on-policy measurement rows
(zero sampled critics, zero lookahead in a learnt body, zero rows fed back into live training).
Pre-registration fixed before running: /var/tmp/oab/neon/prereg_climb_limit.md.

CLI:
  --test-only         Run mandatory unit tests UT1-UT4 only (~5s).
  --ckpt {10,29,49}   Run all 8 non-stuck settings at ckpt_ep{k}.pt and save to /var/tmp/oab/neon/climb_limit/.
  --pool              Load all 3 saved checkpoint files and print full pooled analysis, MDEs, verdicts, L-grading, visits, and guess scores.
"""
import argparse
import copy
import glob
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.tensorboard import SummaryWriter

sys.path[:0] = ["/home/marvin/Documents/repositories/cleanrl", "/var/tmp/oab/neon"]
from cleanrl.one_life_neural_v5_lives import ActorNet, Box, WorthNet
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, short_life_name

SAVE_DIR = "/var/tmp/oab/neon/climb_limit"
SKIP_SUBSTR = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")

# Exact 8 non-stuck settings from where_pay_is_lost.py (1 canonical risen life per setting; gait flagged in every row).
CANONICAL_LIVES = [
    ("diag_gamma99", "diag_gamma99",   "level"),
    ("w3_w32_g99",   "w3_w32_g99_n0",  "level"),
    ("w3_w1_g1",     "w3_w1_g1_n0",    "level"),
    ("w3_w8_g1",     "w3_w8_g1_n0",    "level"),
    ("w3_w8_g99",    "w3_w8_g99_n1",   "level"),
    ("v5_noise",     "v5_noise",       "mixed_tilt"),
    ("w3_w32_g1",    "w3_w32_g1_n0",   "level"),
    ("w3_w32_g997",  "w3_w32_g997_n0", "level"),
]

# Strictly disjoint train vs grade seeds & noise RNG seeds (Edit 3)
TRAIN_SEEDS = list(range(1000, 1032))
GRADE_SEEDS_32 = list(range(2000, 2032))
GRADE_SEEDS_16 = list(range(2000, 2016))
TRAIN_NOISE_SEED = 10000
GRADE_NOISE_SEED = 20000
CV_MC_SEED = 30000
assert set(TRAIN_SEEDS).isdisjoint(set(GRADE_SEEDS_32))

N_UPD_FULL = 8000
BATCH_Q = 512
LR_Q = 5e-4
LR_RHO = 3e-3
ACT_STD_DEFAULT = 0.1
RMS_BASE = 0.03
N_ADAM_ACTOR = 25
Z_80_2SIDED = 1.959963984540054 + 0.8416212335729143  # 2.8015852... (two-sided alpha=0.05, 80% power)


# ---------------------------------------------------------------------------
# BatchedWorthNet: K independent WorthNet(17, 6, H) MLPs in batched GEMMs
# ---------------------------------------------------------------------------
class BatchedWorthNet(nn.Module):
    """Exact batched mirror of K independent WorthNet(obs_dim, act_dim, width) modules."""

    def __init__(self, K: int, obs_dim: int = 17, act_dim: int = 6, width: int = 256):
        super().__init__()
        self.K = K
        self.d_in = obs_dim + act_dim
        self.H = width
        dims = [(self.d_in, width), (width, width), (width, width)]
        self.W = nn.ParameterList([nn.Parameter(torch.empty(K, di, do)) for di, do in dims])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(K, do)) for _, do in dims])
        self.ln_g = nn.ParameterList([nn.Parameter(torch.ones(K, do)) for _, do in dims])
        self.ln_b = nn.ParameterList([nn.Parameter(torch.zeros(K, do)) for _, do in dims])
        self.W_out = nn.Parameter(torch.zeros(K, width, 1))
        self.b_out = nn.Parameter(torch.zeros(K, 1))

    @classmethod
    def from_worth_nets(cls, nets: list[WorthNet]) -> "BatchedWorthNet":
        K = len(nets)
        lin0 = nets[0].net[0]
        H = lin0.out_features
        d_in = lin0.in_features
        obj = cls(K, obs_dim=d_in - 6, act_dim=6, width=H).to(lin0.weight.device)
        with torch.no_grad():
            for k, m in enumerate(nets):
                for l in range(3):
                    lin = m.net[3 * l]
                    ln = m.net[3 * l + 1]
                    obj.W[l][k].copy_(lin.weight.T)
                    obj.b[l][k].copy_(lin.bias)
                    obj.ln_g[l][k].copy_(ln.weight)
                    obj.ln_b[l][k].copy_(ln.bias)
                out = m.net[9]
                obj.W_out[k].copy_(out.weight.T)
                obj.b_out[k].copy_(out.bias)
        return obj

    def to_worth_net(self, k: int) -> WorthNet:
        m = WorthNet(self.d_in - 6, 6, self.H).to(self.W_out.device)
        with torch.no_grad():
            for l in range(3):
                m.net[3 * l].weight.copy_(self.W[l][k].T)
                m.net[3 * l].bias.copy_(self.b[l][k])
                m.net[3 * l + 1].weight.copy_(self.ln_g[l][k])
                m.net[3 * l + 1].bias.copy_(self.ln_b[l][k])
            m.net[9].weight.copy_(self.W_out[k].T)
            m.net[9].bias.copy_(self.b_out[k])
        return m

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        """x: (K, N, d_in) -> (K, N, H)."""
        h = x
        for l in range(3):
            h = torch.bmm(h, self.W[l]) + self.b[l][:, None, :]
            mean = h.mean(dim=-1, keepdim=True)
            var = (h - mean).square().mean(dim=-1, keepdim=True)
            h = (h - mean) * torch.rsqrt(var + 1e-5)
            h = h * self.ln_g[l][:, None, :] + self.ln_b[l][:, None, :]
            h = F.silu(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (K, N, d_in) -> (K, N)."""
        h = self.trunk(x)
        return (torch.bmm(h, self.W_out) + self.b_out[:, None, :]).squeeze(-1)

    @torch.no_grad()
    def clip_grad_norm_per_head(self, max_norm: float = 0.5):
        """Exact per-head L2 gradient clipping matching independent WorthNets."""
        sq = torch.zeros(self.K, device=self.W_out.device, dtype=torch.float32)
        for p in self.parameters():
            if p.grad is not None:
                sq += p.grad.flatten(1).square().sum(dim=1)
        norm = sq.sqrt()
        scale = (max_norm / (norm + 1e-6)).clamp_max(1.0)
        for p in self.parameters():
            if p.grad is not None:
                p.grad.mul_(scale.view(self.K, *([1] * (p.grad.ndim - 1))))


def make_identical_batched_worth(K: int, width: int, dev: torch.device, seed: int = 1) -> BatchedWorthNet:
    torch.manual_seed(seed)
    base = WorthNet(17, 6, width).to(dev)
    return BatchedWorthNet.from_worth_nets([copy.deepcopy(base) for _ in range(K)])


# ---------------------------------------------------------------------------
# Exact FP64 LSTD head & Exact Fitted-Visits Adjoint Solve (fitted_pay_bend.py)
# ---------------------------------------------------------------------------
@torch.no_grad()
def solve_lstd_fp64(X_f: torch.Tensor, Y_f: torch.Tensor, R_d: torch.Tensor, gamma: float, rel_ridge: float = 0.002) -> dict:
    """Solve r_i = rho + w'(x_i - gamma y_i) with centred instruments [1, X_c], FP64.
    ridge lam = rel_ridge * n applied ONLY to feature weights w (never rho).
    """
    n, d = X_f.shape
    xm = X_f.mean(dim=0, keepdim=True)
    Xc = X_f - xm
    Yc = Y_f - xm
    ones = torch.ones((n, 1), device=X_f.device, dtype=torch.float64)
    Z = torch.cat([ones, Xc], dim=1)
    D = torch.cat([ones, Xc - gamma * Yc], dim=1)
    A = Z.T @ D
    b = Z.T @ R_d
    lam = rel_ridge * float(n)
    reg = torch.full((d + 1,), lam, device=X_f.device, dtype=torch.float64)
    reg[0] = 0.0
    A_reg = A + torch.diag(reg)
    th = torch.linalg.solve(A_reg, b)
    rho = float(th[0].item())
    w = th[1:]
    e = R_d - rho - (Xc - gamma * Yc) @ w
    sv = torch.linalg.svdvals(A_reg)
    return dict(
        rho=rho,
        w=w,
        xm=xm[0],
        e_rms_train=float(e.square().mean().sqrt().item()),
        w_norm=float(w.norm().item()),
        cond_A=float((sv[0] / sv[-1].clamp_min(1e-12)).item()),
    )


@torch.no_grad()
def solve_visits_weights_fp64(
    q_trunk: nn.Module,
    X_f: torch.Tensor,
    Y_f: torch.Tensor,
    R_d: torch.Tensor,
    S0_n: torch.Tensor,
    M_s0: torch.Tensor,
    act_std: float,
    g_vis: float,
    rel_ridge: float = 0.002,
    seed: int = 999,
) -> dict:
    """Exact fitted-visits adjoint solve (Lead 9f4c1e5f / fitted_pay_bend.py part 2):
      X = [1, X_f - xm], Y = [1, Y_f - xm], c0 = mean_{s0} E_e[[1, trunk(s0, clip(m(s0)+std*e)) - xm]],
      A = X'(X - g_vis Y) + diag(0, lam, ..., lam),  A w = X' r,  A' j = c0,  L = X j.
    Note: exact grad of fitted pay J^(th) = c0(th)' w(th) equals
      grad_th [ mean_s0 E_e Q(s0, rule(s0,e)) + g_vis * sum_i L_i E_e Q(s'_i, rule(s'_i,e)) ] (Q, L held).
    """
    assert g_vis < 1.0 - 1e-6, f"solve_visits_weights_fp64 requires g_vis < 1, got {g_vis}"
    dev = X_f.device
    n, d = X_f.shape
    xm = X_f.mean(dim=0, keepdim=True)
    ones = torch.ones((n, 1), device=dev, dtype=torch.float64)
    X = torch.cat([ones, X_f - xm], dim=1)
    Y = torch.cat([ones, Y_f - xm], dim=1)

    # Mean start features c0 under current noisy rule (16 mirrored draws per start state)
    gen = torch.Generator(device=dev).manual_seed(seed)
    n0 = len(S0_n)
    zh = torch.randn((n0, 8, 6), generator=gen, device=dev) * act_std
    za = torch.cat([zh, -zh], dim=1)  # (n0, 16, 6)
    a0_mc = (M_s0[:, None, :] + za).clamp(-1.0, 1.0)
    s0_mc = S0_n[:, None, :].expand(-1, 16, -1)
    phi0 = q_trunk(torch.cat([s0_mc, a0_mc], dim=-1).reshape(n0 * 16, -1)).view(n0, 16, d).double().mean(dim=(0, 1))
    c0 = torch.cat([torch.ones(1, device=dev, dtype=torch.float64), phi0 - xm[0]], dim=0)

    A = X.T @ (X - g_vis * Y)
    lam = rel_ridge * float(n)
    reg = torch.full((d + 1,), lam, device=dev, dtype=torch.float64)
    reg[0] = 0.0
    A_reg = A + torch.diag(reg)

    w_full = torch.linalg.solve(A_reg, X.T @ R_d)
    j_full = torch.linalg.solve(A_reg.T, c0)
    L = X @ j_full  # (n,) FP64, unclipped!

    # Exact algebraic sum check: sum(L) == 1 / (1 - g_vis)
    target_sum = 1.0 / (1.0 - g_vis)
    L_sum = float(L.sum().item())
    assert abs(L_sum - target_sum) < 1e-5 * target_sum, f"Visits sum check failed: {L_sum} vs {target_sum}"

    L_abs_sum = float(L.abs().sum().item())
    L_sq_sum = float(L.square().sum().item())
    L_np = L.cpu().numpy()
    n_rec = min(4000, n)
    sp_age = float(spearmanr(np.arange(n), L_np).statistic)
    rec_signed_share = float(L_np[-n_rec:].sum() / L_sum)
    rec_abs_share = float(np.abs(L_np[-n_rec:]).sum() / max(L_abs_sum, 1e-30))
    old_mean = float(L_np[:-n_rec].mean()) if n > n_rec else float("nan")
    rec_mean = float(L_np[-n_rec:].mean())
    rec_over_old = rec_mean / old_mean if (n > n_rec and abs(old_mean) > 1e-12) else float("nan")

    return dict(
        w_feat=w_full[1:],
        w0=float(w_full[0].item()),
        xm=xm[0],
        L=L,
        g_vis=g_vis,
        neg_frac=float((L_np < 0.0).mean()),
        n_eff_signed=float((L_sum ** 2) / max(L_sq_sum, 1e-30)),
        n_eff_abs=float((L_abs_sum ** 2) / max(L_sq_sum, 1e-30)),
        l1_over_sum=float(L_abs_sum / max(abs(L_sum), 1e-30)),
        spearman_age=sp_age,
        rec4k_signed_share=rec_signed_share,
        rec4k_abs_share=rec_abs_share,
        unif_rec4k_share=float(n_rec) / float(n),
        rec_over_old_mean=rec_over_old,
        J_hat=float((c0 @ w_full).item()),
    )


@torch.no_grad()
def extract_trunk_XY_single(q_net: WorthNet, S_n: torch.Tensor, A: torch.Tensor, Sn_n: torch.Tensor, M_sn: torch.Tensor, act_std: float, seed: int = 777) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP64 trunk features X_f = trunk(S_n, A) and Y_f = E_e[trunk(Sn_n, clip(M_sn + std*e, -1, 1))]
    using 16 mirrored noise draws (8 pairs)."""
    trunk = q_net.net[:-1]
    dev = S_n.device
    n = len(S_n)
    H = q_net.net[0].out_features
    X_f = torch.empty((n, H), device=dev, dtype=torch.float64)
    Y_f = torch.empty((n, H), device=dev, dtype=torch.float64)
    gen = torch.Generator(device=dev).manual_seed(seed)
    chunk = 4096
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        c = i1 - i0
        X_f[i0:i1] = trunk(torch.cat([S_n[i0:i1], A[i0:i1]], dim=-1)).double()
        z_half = torch.randn((c, 8, 6), generator=gen, device=dev) * act_std
        z_all = torch.cat([z_half, -z_half], dim=1)
        a_mc = (M_sn[i0:i1, None, :] + z_all).clamp(-1.0, 1.0)
        s_mc = Sn_n[i0:i1, None, :].expand(-1, 16, -1)
        y_mc = trunk(torch.cat([s_mc, a_mc], dim=-1).reshape(c * 16, -1)).view(c, 16, H)
        Y_f[i0:i1] = y_mc.double().mean(dim=1)
    return X_f, Y_f


@torch.no_grad()
def eval_held_td_rms(q_net: WorthNet, rho: float, gamma: float, S_n: torch.Tensor, A: torch.Tensor, R: torch.Tensor, Sn_n: torch.Tensor, M_sn: torch.Tensor, act_std: float, seed: int = 888) -> float:
    """Held-out 1-turn TD residual RMS on disjoint grading rollout (16 mirrored draws for E[q(s', a')])."""
    dev = S_n.device
    n = len(R)
    gen = torch.Generator(device=dev).manual_seed(seed)
    sq_sum = 0.0
    chunk = 4096
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        c = i1 - i0
        qa = q_net.net(torch.cat([S_n[i0:i1], A[i0:i1]], dim=-1))[..., 0].double()
        z_half = torch.randn((c, 8, 6), generator=gen, device=dev) * act_std
        z_all = torch.cat([z_half, -z_half], dim=1)
        a_mc = (M_sn[i0:i1, None, :] + z_all).clamp(-1.0, 1.0)
        s_mc = Sn_n[i0:i1, None, :].expand(-1, 16, -1)
        qn = q_net.net(torch.cat([s_mc, a_mc], dim=-1).reshape(c * 16, -1))[..., 0].view(c, 16).double().mean(dim=1)
        de = R[i0:i1].double() + gamma * qn - rho - qa
        sq_sum += float(de.square().sum().item())
    return math.sqrt(sq_sum / float(n))


def fit_batched_critics(
    datasets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    gammas: list[float],
    act_std: float,
    width: int,
    dev: torch.device,
    n_steps: int = N_UPD_FULL,
    eval_half_on: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    return_xy_mask: list[bool] | None = None,
    seed: int = 1,
) -> list[dict]:
    """Train K independent WorthNet critics simultaneously via BatchedWorthNet with identical update budget.
    return_xy_mask controls which heads keep their FP64 (X_f, Y_f) tensors (saves ~1.75 GB VRAM).
    """
    K = len(datasets)
    if return_xy_mask is None:
        return_xy_mask = [False] * K
    net = make_identical_batched_worth(K, width, dev, seed=seed)
    opt = torch.optim.Adam(net.parameters(), lr=LR_Q, betas=(0.0, 0.999))
    g_t = torch.tensor(gammas, device=dev, dtype=torch.float32)[:, None]
    rho = torch.tensor([float(ds[2].mean().item()) for ds in datasets], device=dev, dtype=torch.float32)[:, None]
    sizes = [len(ds[2]) for ds in datasets]
    SAs = [torch.cat([ds[0], ds[1]], dim=-1).contiguous() for ds in datasets]
    Rs = [ds[2].contiguous() for ds in datasets]
    Sns = [ds[3].contiguous() for ds in datasets]
    M_sns = [ds[4].contiguous() for ds in datasets]

    gen = torch.Generator(device=dev).manual_seed(seed + 17)
    half_step = n_steps // 2
    half_info = [None] * K

    def snapshot_lstd_and_eval(tag_seed: int, write_back: bool) -> list[dict]:
        out = []
        for k in range(K):
            qk = net.to_worth_net(k)
            qk.requires_grad_(False)
            S_n_k, A_k, R_k, Sn_n_k, M_sn_k = datasets[k]
            e_td_held = None
            if eval_half_on is not None:
                e_td_held = eval_held_td_rms(qk, float(rho[k, 0].item()), gammas[k], *eval_half_on, act_std, seed=tag_seed + 100)
            X_f, Y_f = extract_trunk_XY_single(qk, S_n_k, A_k, Sn_n_k, M_sn_k, act_std, seed=tag_seed + k)
            lstd = solve_lstd_fp64(X_f, Y_f, R_k.double(), gamma=gammas[k], rel_ridge=0.002)
            with torch.no_grad():
                qk.net[-1].weight[0].copy_(lstd["w"].float())
                qk.net[-1].bias[0].copy_(-(lstd["w"] @ lstd["xm"]).float())
            e_lstd_held = None
            if eval_half_on is not None:
                e_lstd_held = eval_held_td_rms(qk, lstd["rho"], gammas[k], *eval_half_on, act_std, seed=tag_seed + 200)
            keep_xy = write_back and return_xy_mask[k]
            rec = dict(
                q=qk if write_back else None,
                rho=lstd["rho"],
                rho_td=float(rho[k, 0].item()),
                e_rms_train=lstd["e_rms_train"],
                e_rms_td_held=e_td_held,
                e_rms_lstd_held=e_lstd_held,
                w_norm=lstd["w_norm"],
                cond_A=lstd["cond_A"],
                X_f=X_f if keep_xy else None,
                Y_f=Y_f if keep_xy else None,
            )
            if not keep_xy:
                del X_f, Y_f
            out.append(rec)
        return out

    B = BATCH_Q
    for step in range(1, n_steps + 1):
        sa_b = torch.empty((K, B, 23), device=dev, dtype=torch.float32)
        r_b = torch.empty((K, B), device=dev, dtype=torch.float32)
        sn_b = torch.empty((K, B, 17), device=dev, dtype=torch.float32)
        m_b = torch.empty((K, B, 6), device=dev, dtype=torch.float32)
        for k in range(K):
            idx = torch.randint(0, sizes[k], (B,), generator=gen, device=dev)
            sa_b[k] = SAs[k][idx]
            r_b[k] = Rs[k][idx]
            sn_b[k] = Sns[k][idx]
            m_b[k] = M_sns[k][idx]

        with torch.no_grad():
            e_n = torch.randn((K, B, 6), generator=gen, device=dev) * act_std
            a_p = (m_b + e_n).clamp(-1.0, 1.0)
            a_m = (m_b - e_n).clamp(-1.0, 1.0)
            sa_next = torch.cat([torch.cat([sn_b, a_p], dim=-1), torch.cat([sn_b, a_m], dim=-1)], dim=1)
            qn = net(sa_next).view(K, 2, B).mean(dim=1)

        qv = net(sa_b)
        with torch.no_grad():
            delta = r_b + g_t * qn - rho - qv
            target = qv + delta - qv.mean(dim=1, keepdim=True)
            rho = rho + LR_RHO * delta.mean(dim=1, keepdim=True)
        loss = 0.5 * (qv - target).square().mean(dim=1).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        net.clip_grad_norm_per_head(0.5)
        opt.step()

        if eval_half_on is not None and step == half_step:
            half_info = snapshot_lstd_and_eval(tag_seed=7000 + seed, write_back=False)

    full_info = snapshot_lstd_and_eval(tag_seed=8000 + seed, write_back=True)
    for k in range(K):
        if half_info[k] is not None:
            full_info[k]["half_e_rms_lstd_held"] = half_info[k]["e_rms_lstd_held"]
            full_info[k]["half_e_rms_td_held"] = half_info[k]["e_rms_td_held"]
            full_info[k]["half_e_rms_train"] = half_info[k]["e_rms_train"]
            full_info[k]["half_cond_A"] = half_info[k]["cond_A"]
            e_h = half_info[k]["e_rms_lstd_held"]
            e_f = full_info[k]["e_rms_lstd_held"]
            full_info[k]["rel_change_half_to_full"] = (e_f - e_h) / max(e_h, 1e-12)
    return full_info


# ---------------------------------------------------------------------------
# Policy helpers: pointwise slope, match_plain_eta, actor-weight steps (uniform & fitted visits)
# ---------------------------------------------------------------------------
def q_slope_at(q_net: WorthNet, s_n: torch.Tensor, m_act: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    """Exact grad_a Q(s_n, m_act) without keeping graph."""
    n = len(s_n)
    out = torch.empty_like(m_act)
    with torch.enable_grad():
        for i0 in range(0, n, chunk):
            i1 = min(i0 + chunk, n)
            u = m_act[i0:i1].detach().requires_grad_(True)
            qv = q_net.net(torch.cat([s_n[i0:i1].detach(), u], dim=-1))[..., 0]
            out[i0:i1] = torch.autograd.grad(qv.sum(), u)[0].detach()
    return out


@torch.no_grad()
def match_plain_eta(m_s: torch.Tensor, b_s: torch.Tensor, target_rms: float) -> float:
    """Bisect eta >= 0 so rms(clip(m_s + eta*b_s, -1, 1) - m_s) == target_rms."""
    if target_rms <= 1e-9:
        return 0.0
    max_a = torch.where(b_s > 0, 1.0, torch.where(b_s < 0, -1.0, m_s))
    max_rms = float((max_a - m_s).square().mean().sqrt().item())
    if target_rms >= max_rms - 1e-6:
        return 1e4
    lo, hi = 0.0, 1.0
    while float(((m_s + hi * b_s).clamp(-1.0, 1.0) - m_s).square().mean().sqrt().item()) < target_rms and hi < 1e4:
        hi *= 2.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        val = float(((m_s + mid * b_s).clamp(-1.0, 1.0) - m_s).square().mean().sqrt().item())
        if val < target_rms:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_pointwise_chain_fn(actor_0: ActorNet, om: torch.Tensor, os_: torch.Tensor, steps: list[tuple[WorthNet, float]]):
    """Return callable m(s_raw) -> clipped mean action in [-1, 1]^6 applying sequential pointwise steps."""
    def mean_fn(s_raw: torch.Tensor) -> torch.Tensor:
        s_n = ((s_raw - om) / os_).clamp(-10.0, 10.0)
        with torch.no_grad():
            m = actor_0.net(s_n).clamp(-1.0, 1.0)
        for q_j, eta_j in steps:
            b = q_slope_at(q_j, s_n, m)
            m = (m + eta_j * b).clamp(-1.0, 1.0)
        return m
    return mean_fn


@torch.no_grad()
def bisect_actor_scale(actor_prev: ActorNet, cand: ActorNet, S_cal_n: torch.Tensor, target_rms: float) -> tuple[ActorNet, float, float]:
    """Bisect alpha >= 0 along theta_0 + alpha*(theta_cand - theta_0) so
    rms(clip(actor_new(S_cal_n)) - clip(actor_prev(S_cal_n))) == target_rms."""
    dev = S_cal_n.device
    m_prev = actor_prev.net(S_cal_n).clamp(-1.0, 1.0)
    p0 = [p.detach().clone() for p in actor_prev.parameters()]
    dp = [pc.detach() - p_0 for pc, p_0 in zip(cand.parameters(), p0)]
    out = copy.deepcopy(actor_prev).to(dev)
    out.requires_grad_(False)

    def eval_rms(alpha: float) -> float:
        for p_out, p_0, d in zip(out.parameters(), p0, dp):
            p_out.copy_(p_0 + alpha * d)
        m_new = out.net(S_cal_n).clamp(-1.0, 1.0)
        return float((m_new - m_prev).square().mean().sqrt().item())

    raw_rms = eval_rms(1.0)
    if raw_rms < 1e-8:
        eval_rms(0.0)
        return out, 0.0, 0.0
    lo, hi = 0.0, 1.0
    while eval_rms(hi) < target_rms and hi < 64.0:
        hi *= 2.0
    if eval_rms(hi) < target_rms:
        return out, eval_rms(hi), hi
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if eval_rms(mid) < target_rms:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    return out, eval_rms(alpha), alpha


def step_actor_weights(
    actor_prev: ActorNet,
    q_net: WorthNet,
    S_actor_n: torch.Tensor,
    S_cal_n: torch.Tensor,
    act_std: float,
    target_rms: float = RMS_BASE,
    n_adam: int = N_ADAM_ACTOR,
    lr: float = 5e-4,
    batch_size: int = 256,
    seed: int = 123,
) -> tuple[ActorNet, float, float]:
    """Actor-weight step on S_actor_n (exact live actor_loss with 4 mirrored noise draws), calibrated on S_cal_n."""
    dev = S_cal_n.device
    actor_prev.requires_grad_(False)
    q_net.requires_grad_(False)
    cand = copy.deepcopy(actor_prev).to(dev)
    cand.requires_grad_(True)
    opt = torch.optim.Adam(cand.parameters(), lr=lr, betas=(0.9, 0.999))
    gen = torch.Generator(device=dev).manual_seed(seed)
    n_st = len(S_actor_n)

    for _ in range(n_adam):
        idx = torch.randint(0, n_st, (batch_size,), generator=gen, device=dev)
        sb = S_actor_n[idx]
        m_box = Box.apply(cand.net(sb))
        e = torch.randn((2, batch_size, 6), generator=gen, device=dev) * act_std
        e_all = torch.cat([e, -e], dim=0)
        a_noisy = (m_box[None] + e_all).clamp(-1.0, 1.0)
        s_rep = sb[None].expand(4, -1, -1)
        loss = -q_net.net(torch.cat([s_rep, a_noisy], dim=-1).reshape(4 * batch_size, -1))[..., 0].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cand.parameters(), 0.5)
        opt.step()

    return bisect_actor_scale(actor_prev, cand, S_cal_n, target_rms)


def step_actor_weights_visits(
    actor_prev: ActorNet,
    q_vis: WorthNet,
    S0_n: torch.Tensor,
    Sn_all_n: torch.Tensor,
    L_weights: torch.Tensor,
    g_vis: float,
    S_cal_n: torch.Tensor,
    act_std: float,
    target_rms: float = RMS_BASE,
    n_adam: int = N_ADAM_ACTOR,
    lr: float = 5e-4,
    batch_size: int = 512,
    seed: int = 456,
) -> tuple[ActorNet, float, float]:
    """Actor-weight step along the exact slope of fitted pay (Lead 9f4c1e5f / fitted_pay_bend.py part 2):
      loss = -(1 - g_vis) * [ mean_{s0} E_e Q(s0, rule(s0,e)) + g_vis * sum_i L_i E_e Q(s'_i, rule(s'_i,e)) ].
    Uses exact unbiased |L_i| importance sampling (no clipping of negative L_i!) + exact start states S0_n.
    """
    dev = S_cal_n.device
    actor_prev.requires_grad_(False)
    q_vis.requires_grad_(False)
    cand = copy.deepcopy(actor_prev).to(dev)
    cand.requires_grad_(True)
    opt = torch.optim.Adam(cand.parameters(), lr=lr, betas=(0.9, 0.999))
    gen = torch.Generator(device=dev).manual_seed(seed)

    abs_L = L_weights.abs().clamp_min(1e-30)
    Z_L = float(abs_L.sum().item())
    probs = (abs_L / Z_L).float()
    signs = torch.where(L_weights >= 0.0, 1.0, -1.0).float()
    scale_next = g_vis * (1.0 - g_vis) * Z_L  # unbiased IS scale: E_{i~|L|/Z}[sign(L_i)*Z*f_i] = sum L_i f_i
    scale_start = 1.0 - g_vis
    n0 = len(S0_n)

    for _ in range(n_adam):
        # Exact start-state term
        m0 = Box.apply(cand.net(S0_n))
        e0 = torch.randn((2, n0, 6), generator=gen, device=dev) * act_std
        e0_all = torch.cat([e0, -e0], dim=0)
        a0 = (m0[None] + e0_all).clamp(-1.0, 1.0)
        s0_rep = S0_n[None].expand(4, -1, -1)
        q0_mean = q_vis.net(torch.cat([s0_rep, a0], dim=-1).reshape(4 * n0, -1))[..., 0].mean()

        # Unbiased |L_i|-sampled next-state term (preserves negative L_i signs with zero clipping!)
        idx = torch.multinomial(probs, batch_size, replacement=True, generator=gen)
        sb = Sn_all_n[idx]
        sg = signs[idx]
        mb = Box.apply(cand.net(sb))
        eb = torch.randn((2, batch_size, 6), generator=gen, device=dev) * act_std
        eb_all = torch.cat([eb, -eb], dim=0)
        ab = (mb[None] + eb_all).clamp(-1.0, 1.0)
        sb_rep = sb[None].expand(4, -1, -1)
        qb = q_vis.net(torch.cat([sb_rep, ab], dim=-1).reshape(4 * batch_size, -1))[..., 0].view(4, batch_size).mean(dim=0)
        q_next_weighted = (sg * qb).mean()

        loss = -(scale_start * q0_mean + scale_next * q_next_weighted)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cand.parameters(), 0.5)
        opt.step()

    return bisect_actor_scale(actor_prev, cand, S_cal_n, target_rms)


# ---------------------------------------------------------------------------
# Vectorized MuJoCo Rollouts (explicit pre-drawn Z tensor for exact CRN pairing!)
# + Exact Control-Variate L Grading (Lead e8ee3102)
# ---------------------------------------------------------------------------
def rollout_batched_policy(
    env,
    seeds: list[int],
    mean_fn,
    act_std: float,
    Z_noise: torch.Tensor | None,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Run len(seeds) episodes in parallel with exact paired starts and explicit Z_noise[:E, t] (zero Philox dependence).
    Returns (S_flat, A_flat, M_flat, R_flat, Sn_flat, G_ep[E]).
    """
    E, H = len(seeds), 1000
    S_b = np.empty((E, H, 17), dtype=np.float32)
    A_b = np.empty((E, H, 6), dtype=np.float32)
    M_b = np.empty((E, H, 6), dtype=np.float32)
    R_b = np.empty((E, H), dtype=np.float32)
    Sn_b = np.empty((E, H, 17), dtype=np.float32)

    obs = env.reset(seed=seeds)[0].copy()
    done = False
    for t in range(H):
        obs_t = torch.from_numpy(obs.astype(np.float32)).to(dev)
        m_t = mean_fn(obs_t).detach()
        if act_std > 0.0:
            assert Z_noise is not None
            a_t = (m_t + act_std * Z_noise[:E, t]).clamp(-1.0, 1.0)
        else:
            a_t = m_t.clamp(-1.0, 1.0)
        acts_np = a_t.cpu().numpy().astype(np.float32)
        here, pay, _, ended, info = env.step(acts_np)
        done = bool(ended[0])
        after = np.stack(info["final_observation"]).astype(np.float32) if done else here
        S_b[:, t] = obs
        A_b[:, t] = acts_np
        M_b[:, t] = m_t.cpu().numpy().astype(np.float32)
        R_b[:, t] = pay
        Sn_b[:, t] = after
        obs = here.copy()
    assert done
    G_ep = R_b.sum(axis=1).astype(np.float64)
    return (
        torch.from_numpy(S_b.reshape(-1, 17)).to(dev),
        torch.from_numpy(A_b.reshape(-1, 6)).to(dev),
        torch.from_numpy(M_b.reshape(-1, 6)).to(dev),
        torch.from_numpy(R_b.reshape(-1)).to(dev),
        torch.from_numpy(Sn_b.reshape(-1, 17)).to(dev),
        G_ep,
    )


@torch.no_grad()
def eval_control_variate_L(
    S_flat: torch.Tensor,
    A_flat: torch.Tensor,
    M_flat: torch.Tensor,
    G_ep: np.ndarray,
    f_batch: BatchedWorthNet,
    om: torch.Tensor,
    os_: torch.Tensor,
    act_std: float,
    Z_mc_half: torch.Tensor,
    ep_len: int = 1000,
) -> np.ndarray:
    """Exact Astra/Lead control-variate episode score (e8ee3102):
      L_e = G_e - sum_{i=0..ep_len-1} [ f(s_{e,i}, a_{e,i}) - E_{a ~ clip(M_{e,i} + std*z, -1, 1)} f(s_{e,i}, a) ]
    using 64 mirrored draws (32 pairs) from Z_mc_half[:E] (independent across (e,t), shared across passes).
    Returns L_ep of shape (K, E) float64.
    """
    E = len(G_ep)
    K = f_batch.K
    N = E * ep_len
    S_n = ((S_flat - om) / os_).clamp(-10.0, 10.0)
    Z_h = Z_mc_half[:E, :ep_len].reshape(N, 32, 6)
    cv_step = torch.empty((K, N), device=S_flat.device, dtype=torch.float64)

    chunk = 2000
    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        c = i1 - i0
        sa = torch.cat([S_n[i0:i1], A_flat[i0:i1]], dim=-1)[None].expand(K, -1, -1)
        f_act = f_batch(sa).double()

        zh = Z_h[i0:i1]
        z_all = torch.cat([zh, -zh], dim=1) * act_std
        a_mc = (M_flat[i0:i1, None, :] + z_all).clamp(-1.0, 1.0)
        s_mc = S_n[i0:i1, None, :].expand(-1, 64, -1)
        sa_mc = torch.cat([s_mc, a_mc], dim=-1).reshape(c * 64, 23)[None].expand(K, -1, -1)
        f_mc = f_batch(sa_mc).view(K, c, 64).double().mean(dim=-1)
        cv_step[:, i0:i1] = f_act - f_mc

    cv_ep = cv_step.view(K, E, ep_len).sum(dim=-1).cpu().numpy()
    return G_ep[None, :] - cv_ep


@torch.no_grad()
def advice_diagnostics(
    q_net: WorthNet,
    rho: float,
    gamma: float,
    X_ref_n: torch.Tensor,
    U_ref: torch.Tensor,
    M_ref: torch.Tensor,
    P_ref: torch.Tensor,
    Y_ref_n: torch.Tensor,
    M_y_ref: torch.Tensor,
    act_std: float,
    eta: float,
    b_ref: torch.Tensor,
    b_32k_ref: torch.Tensor,
    seed: int = 444,
) -> dict:
    """Compute advice.py diagnostics on the 32-ep base rollout:
      told (per turn, symmetric clamped displacement d_sym = (d_up - d_dn)/2),
      c(1), c(8), c(32), c(128) (per turn), sd(miss), cos(b, b_32k).
    """
    dev = X_ref_n.device
    E = len(P_ref) // 1000
    N_dist = torch.distributions.Normal(0.0, 1.0)
    lo, hi = (-1.0 - M_ref) / act_std, (1.0 - M_ref) / act_std
    sc = torch.where(
        U_ref >= 1.0,
        N_dist.log_prob(hi).exp() / N_dist.cdf(-hi).clamp_min(1e-30),
        torch.where(
            U_ref <= -1.0,
            -N_dist.log_prob(lo).exp() / N_dist.cdf(lo).clamp_min(1e-30),
            (U_ref - M_ref) / act_std,
        ),
    ) / act_std
    d_up = (M_ref + eta * b_ref).clamp(-1.0, 1.0) - M_ref
    d_dn = (M_ref - eta * b_ref).clamp(-1.0, 1.0) - M_ref
    d_sym = 0.5 * (d_up - d_dn)
    s_score = (sc * d_sym).sum(dim=-1).double()

    gen = torch.Generator(device=dev).manual_seed(seed)
    n = len(P_ref)
    v_x = torch.empty(n, device=dev, dtype=torch.float64)
    v_y = torch.empty(n, device=dev, dtype=torch.float64)
    qa = torch.empty(n, device=dev, dtype=torch.float64)
    chunk = 4096
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        c = i1 - i0
        qa[i0:i1] = q_net.net(torch.cat([X_ref_n[i0:i1], U_ref[i0:i1]], dim=-1))[..., 0].double()
        zh = torch.randn((c, 16, 6), generator=gen, device=dev) * act_std
        za = torch.cat([zh, -zh], dim=1)
        ax = (M_ref[i0:i1, None, :] + za).clamp(-1.0, 1.0)
        sx = X_ref_n[i0:i1, None, :].expand(-1, 32, -1)
        v_x[i0:i1] = q_net.net(torch.cat([sx, ax], dim=-1).reshape(c * 32, -1))[..., 0].view(c, 32).double().mean(dim=1)
        ay = (M_y_ref[i0:i1, None, :] + za).clamp(-1.0, 1.0)
        sy = Y_ref_n[i0:i1, None, :].expand(-1, 32, -1)
        v_y[i0:i1] = q_net.net(torch.cat([sy, ay], dim=-1).reshape(c * 32, -1))[..., 0].view(c, 32).double().mean(dim=1)

    de = P_ref.double() - rho + gamma * v_y - qa
    told_ep = (s_score * (qa - v_x)).view(E, 1000).mean(dim=1)
    S_ = s_score.view(E, 1000)
    D_ = (de - de.mean()).view(E, 1000)
    cs = F.pad(D_.cumsum(dim=1), (1, 0))
    idx_t = torch.arange(1000, device=dev)

    def c_n(win: int):
        end = (idx_t + win).clamp_max(1000)
        val = (S_ * (cs[:, end] - cs[:, :1000])).mean(dim=1)
        return float(val.mean().item()), float(val.std(unbiased=True).item() / math.sqrt(E))

    num = float((b_ref.double() * b_32k_ref.double()).sum().item())
    den = float(b_ref.double().norm().item() * b_32k_ref.double().norm().item())
    cos_32k = num / max(den, 1e-12)
    b_rms = float(b_ref.double().square().mean().sqrt().item())

    return dict(
        told=float(told_ep.mean().item()),
        told_se=float(told_ep.std(unbiased=True).item() / math.sqrt(E)),
        c1=c_n(1),
        c8=c_n(8),
        c32=c_n(32),
        c128=c_n(128),
        sd_miss=float(de.std(unbiased=True).item()),
        cos_32k=cos_32k,
        b_rms=b_rms,
    )


# ---------------------------------------------------------------------------
# Mandatory Unit Tests UT1 - UT4
# ---------------------------------------------------------------------------
def run_unit_tests(dev: torch.device):
    t0 = time.perf_counter()
    print("=== Running mandatory unit tests UT1-UT4 ===", flush=True)

    # UT1: BatchedWorthNet exact FP32 parity (<1e-5 with TF32 off; also check TF32 <1e-4) + FP64 LSTD (g=.99 & 1.0)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        K, H = 3, 64
        singles = []
        for k in range(K):
            torch.manual_seed(10 + k)
            singles.append(WorthNet(17, 6, H).to(dev))
        batched = BatchedWorthNet.from_worth_nets(singles)
        opts_s = [torch.optim.Adam(m.parameters(), lr=5e-4, betas=(0.0, 0.999)) for m in singles]
        opt_b = torch.optim.Adam(batched.parameters(), lr=5e-4, betas=(0.0, 0.999))
        gammas = [0.99, 0.997, 1.0]
        g_t = torch.tensor(gammas, device=dev)[:, None]
        rho_s = [torch.zeros(1, device=dev) for _ in range(K)]
        rho_b = torch.zeros((K, 1), device=dev)
        gen = torch.Generator(device=dev).manual_seed(99)
        for _ in range(20):
            sa = torch.randn((K, 64, 23), generator=gen, device=dev)
            san = torch.randn((K, 64, 23), generator=gen, device=dev)
            r = torch.randn((K, 64), generator=gen, device=dev)
            with torch.no_grad():
                qn_b = batched(san)
            qv_b = batched(sa)
            with torch.no_grad():
                d_b = r + g_t * qn_b - rho_b - qv_b
                tgt_b = qv_b + d_b - qv_b.mean(dim=1, keepdim=True)
                rho_b = rho_b + 3e-3 * d_b.mean(dim=1, keepdim=True)
            loss_b = 0.5 * (qv_b - tgt_b).square().mean(dim=1).sum()
            opt_b.zero_grad(set_to_none=True)
            loss_b.backward()
            batched.clip_grad_norm_per_head(0.5)
            opt_b.step()
            for k in range(K):
                with torch.no_grad():
                    qn_k = singles[k].net(san[k])[..., 0]
                qv_k = singles[k].net(sa[k])[..., 0]
                with torch.no_grad():
                    d_k = r[k] + gammas[k] * qn_k - rho_s[k] - qv_k
                    tgt_k = qv_k + d_k - qv_k.mean()
                    rho_s[k] = rho_s[k] + 3e-3 * d_k.mean()
                loss_k = 0.5 * (qv_k - tgt_k).square().mean()
                opts_s[k].zero_grad(set_to_none=True)
                loss_k.backward()
                torch.nn.utils.clip_grad_norm_(singles[k].parameters(), 0.5)
                opts_s[k].step()
        x_test = torch.randn((K, 128, 23), generator=gen, device=dev)
        with torch.no_grad():
            y_b = batched(x_test)
            max_diff_fp32 = max(float((y_b[k] - singles[k].net(x_test[k])[..., 0]).abs().max().item()) for k in range(K))
        assert max_diff_fp32 < 1e-5, f"UT1 exact FP32 BatchedWorthNet mismatch: {max_diff_fp32}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # UT1b: FP64 LSTD exact recovery on synthetic linear-in-features MDP for BOTH gamma=0.99 and gamma=1.0
    torch.manual_seed(42)
    N_syn, d_syn = 4000, 12
    X_syn = torch.zeros((N_syn, d_syn), device=dev, dtype=torch.float64)
    Y_syn = torch.zeros((N_syn, d_syn), device=dev, dtype=torch.float64)
    cur = torch.randn(d_syn, device=dev, dtype=torch.float64)
    for t in range(N_syn):
        X_syn[t] = cur
        cur = 0.8 * cur + 0.6 * torch.randn(d_syn, device=dev, dtype=torch.float64)
        Y_syn[t] = cur
    w_true = torch.randn(d_syn, device=dev, dtype=torch.float64)
    rho_true = 2.5
    for g_chk in (0.99, 1.0):
        R_syn = rho_true + (X_syn - g_chk * Y_syn) @ w_true
        sol = solve_lstd_fp64(X_syn, Y_syn, R_syn, gamma=g_chk, rel_ridge=1e-9)
        w_err = float((sol["w"] - w_true).abs().max().item())
        r_err = abs(sol["rho"] - (rho_true + (1.0 - g_chk) * float((X_syn.mean(0) @ w_true).item())))
        assert w_err < 1e-5 and r_err < 1e-5, f"UT1b LSTD fail g={g_chk}: w_err={w_err} r_err={r_err}"
    print(f"  UT1 PASS: exact-FP32 BatchedWorthNet max_diff={max_diff_fp32:.2e}; FP64 LSTD (g=.99 & 1.0) err < 1e-5", flush=True)

    # UT2: Actor weight bisection & match_plain_eta exact target_rms=0.03
    torch.manual_seed(7)
    act0 = ActorNet(17, 6, 64).to(dev)
    q0 = WorthNet(17, 6, 64).to(dev)
    with torch.no_grad():
        q0.net[-1].weight.normal_(0.0, 0.2)
    X_s = torch.randn((512, 17), device=dev)
    act1, ach_rms, alpha = step_actor_weights(act0, q0, X_s, X_s, 0.1, target_rms=0.03, n_adam=25, seed=5)
    assert abs(ach_rms - 0.03) < 5e-4, f"UT2 actor rms={ach_rms}"
    with torch.no_grad():
        m0 = act0.net(X_s).clamp(-1, 1)
        m1 = act1.net(X_s).clamp(-1, 1)
        q_gain = float((q0.net(torch.cat([X_s, m1], -1))[..., 0] - q0.net(torch.cat([X_s, m0], -1))[..., 0]).mean().item())
    assert q_gain > 0.0, f"UT2 actor step decreased Q: {q_gain}"
    b0 = q_slope_at(q0, X_s, m0)
    eta0 = match_plain_eta(m0, b0, 0.03)
    p_rms = float(((m0 + eta0 * b0).clamp(-1, 1) - m0).square().mean().sqrt().item())
    assert abs(p_rms - 0.03) < 5e-4, f"UT2 match_plain_eta rms={p_rms}"
    print(f"  UT2 PASS: actor_rms={ach_rms:.5f} (alpha={alpha:.2f}, q_gain={q_gain:+.4f}), plain_rms={p_rms:.5f}", flush=True)

    # UT3: Directly test eval_control_variate_L with BatchedWorthNet(K=2: trained accurate Q + random wrong Q)
    # + MuJoCo paired determinism & E=32 vs E=16 CRN exact slice parity!
    H_syn, E_syn = 20, 400
    torch.manual_seed(11)
    d_r = torch.randn(6, device=dev) * 0.5
    # Fixed deterministic base state/mean schedule across episodes so 100% of Var(G_u) is act noise z_u
    S_u = torch.randn((1, H_syn, 17), device=dev).expand(E_syn, -1, -1).contiguous()
    M_u = (torch.randn((1, H_syn, 6), device=dev) * 0.6).clamp(-1.0, 1.0).expand(E_syn, -1, -1).contiguous()
    z_u = torch.randn((E_syn, H_syn, 6), device=dev) * 0.1
    A_u = (M_u + z_u).clamp(-1.0, 1.0)
    R_u = A_u @ d_r
    G_u = R_u.sum(dim=1).double().cpu().numpy()

    # Fit WorthNet #0 tightly to r(s,a)=d_r'a on INDEPENDENT random (s,a) (strictly held-out from S_u, A_u!)
    q_good = WorthNet(17, 6, 64).to(dev)
    opt_g = torch.optim.Adam(q_good.parameters(), lr=5e-3)
    s_tr = torch.randn((4096, 17), device=dev)
    a_tr = torch.rand((4096, 6), device=dev) * 2.0 - 1.0
    sa_tr = torch.cat([s_tr, a_tr], dim=-1)
    r_tr = a_tr @ d_r
    for _ in range(500):
        opt_g.zero_grad(set_to_none=True)
        loss = (q_good.net(sa_tr)[..., 0] - r_tr).square().mean()
        loss.backward()
        opt_g.step()
    q_bad = WorthNet(17, 6, 64).to(dev)
    with torch.no_grad():
        q_bad.net[-1].weight.normal_(0.0, 2.0)
    f_b2 = BatchedWorthNet.from_worth_nets([q_good, q_bad])
    f_b2.requires_grad_(False)
    z_mc_h = torch.randn((E_syn, H_syn, 32, 6), device=dev)
    om0, os0 = torch.zeros(17, device=dev), torch.ones(17, device=dev)
    L_out = eval_control_variate_L(
        S_u.reshape(-1, 17), A_u.reshape(-1, 6), M_u.reshape(-1, 6),
        G_u, f_b2, om0, os0, 0.1, z_mc_h, ep_len=H_syn,
    )
    sd_G = float(G_u.std(ddof=1))
    sd_Lg = float(L_out[0].std(ddof=1))
    diff_b = L_out[1] - G_u
    t_bad = abs(float(diff_b.mean())) / (float(diff_b.std(ddof=1)) / math.sqrt(E_syn))
    assert sd_Lg < 0.10 * sd_G, f"UT3 eval_control_variate_L good-Q failed SD cut: {sd_Lg} vs {sd_G}"
    assert t_bad < 3.0, f"UT3 eval_control_variate_L wrong-Q biased: mean={diff_b.mean():.4f} t={t_bad:.2f}"

    # UT3b: MuJoCo paired determinism & E=4 vs E=2 exact CRN slice alignment
    env4 = make_mujoco_vector_env("HalfCheetah-v4", 4, num_threads=2)
    env2 = make_mujoco_vector_env("HalfCheetah-v4", 2, num_threads=2)
    z_chk = torch.randn((4, 1000, 6), generator=torch.Generator(device=dev).manual_seed(GRADE_NOISE_SEED), device=dev)
    m_cb = lambda s: act0(s, om0, os0)
    _, _, _, _, _, g4 = rollout_batched_policy(env4, GRADE_SEEDS_32[:4], m_cb, 0.1, z_chk, dev)
    _, _, _, _, _, g2 = rollout_batched_policy(env2, GRADE_SEEDS_32[:2], m_cb, 0.1, z_chk, dev)
    env4.close()
    env2.close()
    assert np.allclose(g4[:2], g2, atol=1e-7), f"UT3b CRN E=4 vs E=2 mismatch: {g4[:2]} vs {g2}"
    print(f"  UT3 PASS: eval_control_variate_L sd {sd_G:.3f}->{sd_Lg:.4f} ({100*(1-sd_Lg/sd_G):.1f}% cut), wrong-Q |t|={t_bad:.2f}, CRN E4==E2 exact", flush=True)

    # UT4: Exact fitted-visits adjoint gradient check against FP64 autodiff (including ridge!)
    torch.manual_seed(33)
    N4, S4, A4, D4 = 160, 4, 2, 10
    s_t = torch.randn((N4, S4), device=dev, dtype=torch.float64)
    a_t = torch.randn((N4, A4), device=dev, dtype=torch.float64)
    sn_t = torch.randn((N4, S4), device=dev, dtype=torch.float64)
    r_t = torch.randn(N4, device=dev, dtype=torch.float64)
    s0_t = s_t[::10]
    B_feat = torch.randn((S4 + A4, D4), device=dev, dtype=torch.float64) * 0.5
    th_a = (torch.randn((S4, A4), device=dev, dtype=torch.float64) * 0.3).requires_grad_(True)
    g4_vis, lam4 = 0.95, 0.002 * N4
    phi_fn = lambda s, a: torch.tanh(torch.cat([s, a], dim=-1) @ B_feat)
    X_raw = phi_fn(s_t, a_t)
    xm4 = X_raw.mean(0, keepdim=True)
    ones4 = torch.ones((N4, 1), device=dev, dtype=torch.float64)
    X4 = torch.cat([ones4, X_raw - xm4], dim=1)
    reg4 = torch.diag(torch.tensor([0.0] + [lam4] * D4, device=dev, dtype=torch.float64))

    def J_hat_autodiff(th):
        y_raw = phi_fn(sn_t, sn_t @ th)
        Y4 = torch.cat([ones4, y_raw - xm4], dim=1)
        c0_raw = phi_fn(s0_t, s0_t @ th).mean(0)
        c0_4 = torch.cat([torch.ones(1, device=dev, dtype=torch.float64), c0_raw - xm4[0]])
        A_m = X4.T @ (X4 - g4_vis * Y4) + reg4
        w_m = torch.linalg.solve(A_m, X4.T @ r_t)
        return c0_4 @ w_m

    g_ad = torch.autograd.grad(J_hat_autodiff(th_a), th_a)[0]
    with torch.no_grad():
        Y4_0 = torch.cat([ones4, phi_fn(sn_t, sn_t @ th_a) - xm4], dim=1)
        c0_0 = torch.cat([torch.ones(1, device=dev, dtype=torch.float64), phi_fn(s0_t, s0_t @ th_a).mean(0) - xm4[0]])
        A_0 = X4.T @ (X4 - g4_vis * Y4_0) + reg4
        w_0 = torch.linalg.solve(A_0, X4.T @ r_t)
        j_0 = torch.linalg.solve(A_0.T, c0_0)
        L_0 = X4 @ j_0
    def vis_obj(th):
        q0 = (torch.cat([torch.ones((len(s0_t), 1), device=dev, dtype=torch.float64), phi_fn(s0_t, s0_t @ th) - xm4], dim=1) @ w_0).mean()
        qn = torch.cat([ones4, phi_fn(sn_t, sn_t @ th) - xm4], dim=1) @ w_0
        return q0 + g4_vis * (L_0 @ qn)
    g_vis_ad = torch.autograd.grad(vis_obj(th_a), th_a)[0]
    rel_ut4 = float((g_vis_ad - g_ad).norm().item() / g_ad.norm().item())
    assert rel_ut4 < 1e-9, f"UT4 fitted-visits adjoint gradient mismatch: {rel_ut4}"
    print(f"  UT4 PASS: fitted-visits adjoint gradient vs autodiff (with ridge) rel_err={rel_ut4:.2e} ({time.perf_counter()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Life discovery & per-(life, ckpt) measurement
# ---------------------------------------------------------------------------
def resolve_life_dirs() -> dict[str, str]:
    found = {}
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        bn = os.path.basename(os.path.dirname(p))
        if any(k in bn for k in SKIP_SUBSTR):
            continue
        nm = short_life_name(bn)
        found[nm] = os.path.dirname(p)
    return found


def gait_fracs(S_np: np.ndarray) -> dict:
    th = S_np[:, 1]
    return dict(
        lvl=float((np.abs(th) < math.pi / 3.0).mean()),
        tilt=float(((th >= math.pi / 3.0) & (th < math.pi / 2.0)).mean()),
        back=float((np.abs(th) >= math.pi / 2.0).mean()),
    )


def run_checkpoint(ckpt_ep: int, dev: torch.device):
    t_all = time.perf_counter()
    os.makedirs(SAVE_DIR, exist_ok=True)
    life_dirs = resolve_life_dirs()
    env32 = make_mujoco_vector_env("HalfCheetah-v4", 32, num_threads=2)
    env16 = make_mujoco_vector_env("HalfCheetah-v4", 16, num_threads=2)

    # Pre-draw explicit CRN noise tensors ONCE (guarantees exact E=32 vs E=16 pairing + exact pre-clip z saving!)
    Z_train = torch.randn((32, 1000, 6), generator=torch.Generator(device=dev).manual_seed(TRAIN_NOISE_SEED), device=dev)
    Z_grade = torch.randn((32, 1000, 6), generator=torch.Generator(device=dev).manual_seed(GRADE_NOISE_SEED), device=dev)
    Z_mc_half = torch.randn((32, 1000, 32, 6), generator=torch.Generator(device=dev).manual_seed(CV_MC_SEED), device=dev)

    prev_map = {10: 5, 29: 19, 49: 39}
    next_map = {10: 15, 29: 39, 49: None}

    results = []
    saved_rollouts = []
    for idx_life, (cfg, life_nm, gait_tag) in enumerate(CANONICAL_LIVES):
        t0 = time.perf_counter()
        d = life_dirs[life_nm]
        ckpt_path = os.path.join(d, f"ckpt_ep{ckpt_ep:02d}.pt")
        C = torch.load(ckpt_path, map_location=dev, weights_only=False)
        a_args = C["args"]
        gamma = float(a_args.get("gamma", 1.0))
        g_vis = gamma if gamma < 0.999 else 0.99  # Lead 9f4c1e5f: .99 for g=1 settings, marked
        act_std = float(a_args.get("act_std", ACT_STD_DEFAULT))
        q_width = int(a_args["q_width"])
        act_width = int(a_args["act_width"])
        n_rows = int(C["step"])
        om = C["obs_mean"].to(dev).float()
        os_ = C["obs_std"].to(dev).float()
        rho_saved = float(C["rho"])

        q_saved = WorthNet(17, 6, q_width).to(dev)
        q_saved.load_state_dict(C["worth"])
        q_saved.requires_grad_(False)
        actor_0 = ActorNet(17, 6, act_width).to(dev)
        actor_0.load_state_dict(C["actor"])
        actor_0.requires_grad_(False)

        rows_data = torch.load(os.path.join(d, "life_rows.pt"), map_location="cpu", weights_only=False, mmap=True)
        ep_rets = np.asarray(rows_data["ep_returns"], dtype=np.float64)
        S_all_cpu = np.asarray(rows_data["S"][:n_rows], dtype=np.float32)
        A_all_cpu = np.asarray(rows_data["A"][:n_rows], dtype=np.float32)
        R_all_cpu = np.asarray(rows_data["R"][:n_rows], dtype=np.float32)
        Sn_all_cpu = np.asarray(rows_data["Sn"][:n_rows], dtype=np.float32)

        gait_local = gait_fracs(S_all_cpu[max(0, n_rows - 4000):n_rows])
        gait_final = gait_fracs(np.asarray(rows_data["S"][-20000:], dtype=np.float32))

        lo_w, hi_w = max(0, ckpt_ep - 5), min(len(ep_rets), ckpt_ep + 6)
        xw = np.arange(lo_w, hi_w, dtype=np.float64)
        dR_ols = float(np.polyfit(xw, ep_rets[lo_w:hi_w], 1)[0])
        fwd_hi = min(len(ep_rets), ckpt_ep + 11)
        bwd_lo = max(0, ckpt_ep - 4)
        dR_fwd10 = float((ep_rets[ckpt_ep + 1:fwd_hi].mean() - ep_rets[bwd_lo:ckpt_ep + 1].mean()) / 7.5)

        S_all = torch.from_numpy(S_all_cpu.copy()).to(dev)
        A_all = torch.from_numpy(A_all_cpu.copy()).to(dev)
        R_all = torch.from_numpy(R_all_cpu.copy()).to(dev)
        Sn_all = torch.from_numpy(Sn_all_cpu.copy()).to(dev)
        S_all_n = ((S_all - om) / os_).clamp(-10.0, 10.0)
        Sn_all_n = ((Sn_all - om) / os_).clamp(-10.0, 10.0)
        S0_tape_n = S_all_n[0::1000].contiguous()  # Exact episode starts on the SAME tape

        m0_fn = lambda s_raw: actor_0(s_raw, om, os_)

        # 1. Fresh on-policy training & calibration rollout (32 eps, STRICTLY seeds 1000..1031)
        #    Used to fit Q_fresh_4k/32k AND calibrate eta/alpha (100% disjoint from GRADE_SEEDS_32!)
        S_fr, A_fr, M_fr, R_fr, Sn_fr, G_train32 = rollout_batched_policy(env32, TRAIN_SEEDS, m0_fn, act_std, Z_train, dev)
        S_fr_n = ((S_fr - om) / os_).clamp(-10.0, 10.0)
        Sn_fr_n = ((Sn_fr - om) / os_).clamp(-10.0, 10.0)

        # 2. Disjoint grading baseline rollouts (STRICTLY seeds 2000..2031)
        X_ref, U_ref, M_ref, P_ref, Y_ref, G_r0 = rollout_batched_policy(env32, GRADE_SEEDS_32, m0_fn, act_std, Z_grade, dev)
        X_ref_n = ((X_ref - om) / os_).clamp(-10.0, 10.0)
        Y_ref_n = ((Y_ref - om) / os_).clamp(-10.0, 10.0)
        with torch.no_grad():
            M_y_ref = actor_0.net(Y_ref_n).clamp(-1.0, 1.0)
            M_sn_all = actor_0.net(Sn_all_n).clamp(-1.0, 1.0)
            M_sn_fr = actor_0.net(Sn_fr_n).clamp(-1.0, 1.0)
            M_s0_tape = actor_0.net(S0_tape_n).clamp(-1.0, 1.0)

        _, _, _, _, _, G_det = rollout_batched_policy(env32, GRADE_SEEDS_32, m0_fn, 0.0, None, dev)

        def ckpt_actor_rms(other_ep: int | None) -> tuple[float | None, int | None]:
            if other_ep is None:
                return None, None
            p_oth = os.path.join(d, f"ckpt_ep{other_ep:02d}.pt")
            if not os.path.exists(p_oth):
                return None, None
            Co = torch.load(p_oth, map_location=dev, weights_only=False)
            ao = ActorNet(17, 6, int(Co["args"]["act_width"])).to(dev)
            ao.load_state_dict(Co["actor"])
            ao.requires_grad_(False)
            with torch.no_grad():
                mo = ao(S_fr, Co["obs_mean"].to(dev).float(), Co["obs_std"].to(dev).float())
                rms_d = float((M_fr - mo).square().mean().sqrt().item())
            return rms_d, abs(ckpt_ep - other_ep)

        rms_prev, dep_prev = ckpt_actor_rms(prev_map[ckpt_ep])
        rms_next, dep_next = ckpt_actor_rms(next_map[ckpt_ep])

        # 3. Initial K=4 batched critic refit (Q_all_re, Q_rec_4k, Q_fresh_4k, Q_fresh_32k)
        #    Keep X_f, Y_f ONLY for head 0 (Q_all_re -> same_W_visits s1) and head 3 (Q_fresh_32k -> alt_gamma)!
        n_rec = min(4000, n_rows)
        ds_init = [
            (S_all_n, A_all, R_all, Sn_all_n, M_sn_all),
            (S_all_n[-n_rec:], A_all[-n_rec:], R_all[-n_rec:], Sn_all_n[-n_rec:], M_sn_all[-n_rec:]),
            (S_fr_n[:4000], A_fr[:4000], R_fr[:4000], Sn_fr_n[:4000], M_sn_fr[:4000]),
            (S_fr_n, A_fr, R_fr, Sn_fr_n, M_sn_fr),
        ]
        eval_ref_tuple = (X_ref_n, U_ref, P_ref, Y_ref_n, M_y_ref)
        fits = fit_batched_critics(
            ds_init, [gamma] * 4, act_std, q_width, dev,
            n_steps=N_UPD_FULL, eval_half_on=eval_ref_tuple,
            return_xy_mask=[True, False, False, True], seed=101 + idx_life,
        )
        q_all_re, q_rec_4k, q_fr_4k, q_fr_32k = [f["q"] for f in fits]
        e_saved_held = eval_held_td_rms(q_saved, rho_saved, gamma, *eval_ref_tuple, act_std, seed=6001)

        # Solve fitted-visits adjoint L on Q_all_re's frozen trunk (Step 1 of same_W_visits!)
        vis_s1 = solve_visits_weights_fp64(
            q_all_re.net[:-1], fits[0]["X_f"], fits[0]["Y_f"], R_all.double(),
            S0_tape_n, M_s0_tape, act_std, g_vis=g_vis, rel_ridge=0.002, seed=901 + idx_life,
        )
        q_vis_s1 = copy.deepcopy(q_all_re)
        with torch.no_grad():
            q_vis_s1.net[-1].weight[0].copy_(vis_s1["w_feat"].float())
            q_vis_s1.net[-1].bias[0].copy_((vis_s1["w0"] - float((vis_s1["w_feat"] @ vis_s1["xm"]).item())))
        q_vis_s1.requires_grad_(False)
        fits[0]["X_f"] = None
        fits[0]["Y_f"] = None

        # Free opposite-gamma LSTD head on Q_fresh_32k's frozen trunk
        alt_gamma = 1.0 if gamma < 0.999 else 0.99
        lstd_alt = solve_lstd_fp64(fits[3]["X_f"], fits[3]["Y_f"], R_fr.double(), gamma=alt_gamma, rel_ridge=0.002)
        q_fr_32k_altg = copy.deepcopy(q_fr_32k)
        with torch.no_grad():
            q_fr_32k_altg.net[-1].weight[0].copy_(lstd_alt["w"].float())
            q_fr_32k_altg.net[-1].bias[0].copy_(-(lstd_alt["w"] @ lstd_alt["xm"]).float())
        q_fr_32k_altg.requires_grad_(False)
        fits[3]["X_f"] = None
        fits[3]["Y_f"] = None

        # Fixed critics [Q_saved, Q_all_re, Q_fresh_32k] for exact control-variate L grading on EVERY pass
        cv_critics = BatchedWorthNet.from_worth_nets([q_saved, q_all_re, q_fr_32k])
        cv_critics.requires_grad_(False)

        L_r0 = eval_control_variate_L(X_ref, U_ref, M_ref, G_r0, cv_critics, om, os_, act_std, Z_mc_half)

        def grade_policy(mean_fn, n_eps: int) -> dict:
            env_use = env32 if n_eps == 32 else env16
            seeds_use = GRADE_SEEDS_32 if n_eps == 32 else GRADE_SEEDS_16
            Sf, Af, Mf, _, _, G_ep = rollout_batched_policy(env_use, seeds_use, mean_fn, act_std, Z_grade, dev)
            L_ep = eval_control_variate_L(Sf, Af, Mf, G_ep, cv_critics, om, os_, act_std, Z_mc_half)
            return dict(G=G_ep, L=L_ep, n_eps=n_eps)

        # 4. Slopes calibrated on DISJOINT S_fr_n/M_fr (zero grading leak!), advice diagnostics on X_ref
        critics_dict = {
            "Q_saved":      (q_saved, rho_saved, gamma),
            "Q_all_re":     (q_all_re, fits[0]["rho"], gamma),
            "Q_rec_4k":     (q_rec_4k, fits[1]["rho"], gamma),
            "Q_fresh_4k":   (q_fr_4k, fits[2]["rho"], gamma),
            "Q_fresh_32k":  (q_fr_32k, fits[3]["rho"], gamma),
            "Q_fresh_altg": (q_fr_32k_altg, lstd_alt["rho"], alt_gamma),
        }
        b_32k_ref = q_slope_at(q_fr_32k, X_ref_n, M_ref)
        advice_map = {}
        eta03_map = {}
        for cname, (q_c, rho_c, g_c) in critics_dict.items():
            b_cal = q_slope_at(q_c, S_fr_n, M_fr)
            eta03 = match_plain_eta(M_fr, b_cal, RMS_BASE)
            eta03_map[cname] = (b_cal, eta03)
            b_ref_c = b_32k_ref if cname == "Q_fresh_32k" else q_slope_at(q_c, X_ref_n, M_ref)
            advice_map[cname] = advice_diagnostics(
                q_c, rho_c, g_c, X_ref_n, U_ref, M_ref, P_ref, Y_ref_n, M_y_ref,
                act_std, eta03, b_ref_c, b_32k_ref, seed=400 + idx_life,
            )

        arms = {}
        arms["r0"] = dict(G=G_r0, L=L_r0, n_eps=32)
        arms["r0_det"] = dict(G=G_det, L=None, n_eps=32)

        # Deciding 32-ep single-step pointwise passes
        for cname in ("Q_saved", "Q_all_re", "Q_fresh_32k"):
            q_c = critics_dict[cname][0]
            _, eta03 = eta03_map[cname]
            arms[f"{cname}_p03"] = grade_policy(make_pointwise_chain_fn(actor_0, om, os_, [(q_c, +eta03)]), 32)
            arms[f"{cname}_m03"] = grade_policy(make_pointwise_chain_fn(actor_0, om, os_, [(q_c, -eta03)]), 32)
        b32_cal, _ = eta03_map["Q_fresh_32k"]
        arms["Q_fresh_32k_p06"] = grade_policy(make_pointwise_chain_fn(actor_0, om, os_, [(q_fr_32k, match_plain_eta(M_fr, b32_cal, 0.06))]), 32)
        arms["Q_fresh_32k_p12"] = grade_policy(make_pointwise_chain_fn(actor_0, om, os_, [(q_fr_32k, match_plain_eta(M_fr, b32_cal, 0.12))]), 16)

        # Secondary 16-ep passes
        bsav_cal, _ = eta03_map["Q_saved"]
        arms["Q_saved_p06"] = grade_policy(make_pointwise_chain_fn(actor_0, om, os_, [(q_saved, match_plain_eta(M_fr, bsav_cal, 0.06))]), 16)
        arms["Q_saved_p12"] = grade_policy(make_pointwise_chain_fn(actor_0, om, os_, [(q_saved, match_plain_eta(M_fr, bsav_cal, 0.12))]), 16)

        act_sav_all, rms_sav_all, alp_sav_all = step_actor_weights(actor_0, q_saved, S_all_n, S_fr_n, act_std, RMS_BASE, seed=201 + idx_life)
        act_sav_rec, rms_sav_rec, alp_sav_rec = step_actor_weights(actor_0, q_saved, S_all_n[-n_rec:], S_fr_n, act_std, RMS_BASE, seed=202 + idx_life)
        arms["Q_saved_act_all"] = grade_policy(lambda s, a=act_sav_all: a(s, om, os_), 16)
        arms["Q_saved_act_rec"] = grade_policy(lambda s, a=act_sav_rec: a(s, om, os_), 16)

        for cname in ("Q_rec_4k", "Q_fresh_4k", "Q_fresh_altg"):
            q_c = critics_dict[cname][0]
            _, eta03 = eta03_map[cname]
            arms[f"{cname}_p03"] = grade_policy(make_pointwise_chain_fn(actor_0, om, os_, [(q_c, +eta03)]), 16)
            arms[f"{cname}_m03"] = grade_policy(make_pointwise_chain_fn(actor_0, om, os_, [(q_c, -eta03)]), 16)

        # 5. Item 1: 4 iterative refit-and-step rounds of rms=0.03 with NO NEW ROWS (6 chains, graded s1, s2, s4 on 32 eps!)
        chain_names = ("same_W_all", "same_W_rec", "same_W_visits", "same_place", "fresh32k_W", "fresh32k_place")
        item1_rms_cum = {cn: {} for cn in chain_names}
        item1_rms_step = {cn: {} for cn in chain_names}
        item1_alpha = {cn: {} for cn in chain_names}
        item1_cond_A = {cn: {} for cn in chain_names}
        visits_diag = {1: {k: v for k, v in vis_s1.items() if k not in ("w_feat", "xm", "L")}}

        # Step 1 (reuses Q_all_re, q_vis_s1, and Q_fresh_32k)
        a_sw_all, r_swa, alp_swa = step_actor_weights(actor_0, q_all_re, S_all_n, S_fr_n, act_std, RMS_BASE, seed=301 + idx_life)
        a_sw_rec, r_swr, alp_swr = step_actor_weights(actor_0, q_all_re, S_all_n[-n_rec:], S_fr_n, act_std, RMS_BASE, seed=302 + idx_life)
        a_sw_vis, r_swv, alp_swv = step_actor_weights_visits(actor_0, q_vis_s1, S0_tape_n, Sn_all_n, vis_s1["L"], g_vis, S_fr_n, act_std, RMS_BASE, seed=304 + idx_life)
        a_fw, r_fw, alp_fw = step_actor_weights(actor_0, q_fr_32k, S_fr_n, S_fr_n, act_std, RMS_BASE, seed=303 + idx_life)
        del vis_s1

        actors_cur = {
            "same_W_all": a_sw_all,
            "same_W_rec": a_sw_rec,
            "same_W_visits": a_sw_vis,
            "fresh32k_W": a_fw,
        }
        pl_cur = {
            "same_place": [(q_all_re, eta03_map["Q_all_re"][1])],
            "fresh32k_place": [(q_fr_32k, eta03_map["Q_fresh_32k"][1])],
        }

        def chain_mean_fn(cn: str):
            if cn in actors_cur:
                a_obj = actors_cur[cn]
                return lambda s, a=a_obj: a(s, om, os_)
            return make_pointwise_chain_fn(actor_0, om, os_, list(pl_cur[cn]))

        arms["it1_same_W_all_s1"] = grade_policy(chain_mean_fn("same_W_all"), 32)
        arms["it1_same_W_rec_s1"] = grade_policy(chain_mean_fn("same_W_rec"), 32)
        arms["it1_same_W_visits_s1"] = grade_policy(chain_mean_fn("same_W_visits"), 32)
        arms["it1_same_place_s1"] = arms["Q_all_re_p03"]
        arms["it1_fresh32k_W_s1"] = grade_policy(chain_mean_fn("fresh32k_W"), 32)
        arms["it1_fresh32k_place_s1"] = arms["Q_fresh_32k_p03"]
        for cn, r_st, alp_st in zip(chain_names, (r_swa, r_swr, r_swv, RMS_BASE, r_fw, RMS_BASE), (alp_swa, alp_swr, alp_swv, eta03_map["Q_all_re"][1], alp_fw, eta03_map["Q_fresh_32k"][1])):
            item1_rms_step[cn][1] = r_st
            item1_alpha[cn][1] = alp_st
            m_now = chain_mean_fn(cn)(S_fr).detach()
            item1_rms_cum[cn][1] = float((m_now - M_fr).square().mean().sqrt().item())

        # Steps 2, 3, 4: ONE BatchedWorthNet(K=6) per step, keeping X_f/Y_f ONLY for head 2 (same_W_visits)!
        for st_idx in (2, 3, 4):
            ds_6 = []
            for cn in chain_names:
                mf = chain_mean_fn(cn)
                if cn.startswith("same"):
                    m_sn_c = mf(Sn_all).detach()
                    ds_6.append((S_all_n, A_all, R_all, Sn_all_n, m_sn_c))
                else:
                    m_sn_c = mf(Sn_fr).detach()
                    ds_6.append((S_fr_n, A_fr, R_fr, Sn_fr_n, m_sn_c))
            fits_6 = fit_batched_critics(
                ds_6, [gamma] * 6, act_std, q_width, dev,
                n_steps=N_UPD_FULL, eval_half_on=None,
                return_xy_mask=[False, False, True, False, False, False],
                seed=500 + 20 * st_idx + idx_life,
            )
            for k_c, cn in enumerate(chain_names):
                q_k = fits_6[k_c]["q"]
                item1_cond_A[cn][st_idx] = fits_6[k_c]["cond_A"]
                if cn == "same_W_all":
                    actors_cur[cn], r_st, alp_st = step_actor_weights(actors_cur[cn], q_k, S_all_n, S_fr_n, act_std, RMS_BASE, seed=600 + 10 * st_idx + idx_life)
                elif cn == "same_W_rec":
                    actors_cur[cn], r_st, alp_st = step_actor_weights(actors_cur[cn], q_k, S_all_n[-n_rec:], S_fr_n, act_std, RMS_BASE, seed=601 + 10 * st_idx + idx_life)
                elif cn == "same_W_visits":
                    with torch.no_grad():
                        m_s0_cur = actors_cur[cn].net(S0_tape_n).clamp(-1.0, 1.0)
                    vis_k = solve_visits_weights_fp64(
                        q_k.net[:-1], fits_6[k_c]["X_f"], fits_6[k_c]["Y_f"], R_all.double(),
                        S0_tape_n, m_s0_cur, act_std, g_vis=g_vis, rel_ridge=0.002, seed=910 + 10 * st_idx + idx_life,
                    )
                    q_vis_k = copy.deepcopy(q_k)
                    with torch.no_grad():
                        q_vis_k.net[-1].weight[0].copy_(vis_k["w_feat"].float())
                        q_vis_k.net[-1].bias[0].copy_((vis_k["w0"] - float((vis_k["w_feat"] @ vis_k["xm"]).item())))
                    q_vis_k.requires_grad_(False)
                    visits_diag[st_idx] = {kk: vv for kk, vv in vis_k.items() if kk not in ("w_feat", "xm", "L")}
                    actors_cur[cn], r_st, alp_st = step_actor_weights_visits(actors_cur[cn], q_vis_k, S0_tape_n, Sn_all_n, vis_k["L"], g_vis, S_fr_n, act_std, RMS_BASE, seed=604 + 10 * st_idx + idx_life)
                    fits_6[k_c]["X_f"] = None
                    fits_6[k_c]["Y_f"] = None
                    del vis_k
                elif cn == "fresh32k_W":
                    actors_cur[cn], r_st, alp_st = step_actor_weights(actors_cur[cn], q_k, S_fr_n, S_fr_n, act_std, RMS_BASE, seed=602 + 10 * st_idx + idx_life)
                else:
                    m_prev_cal = chain_mean_fn(cn)(S_fr).detach()
                    b_k = q_slope_at(q_k, S_fr_n, m_prev_cal)
                    eta_k = match_plain_eta(m_prev_cal, b_k, RMS_BASE)
                    pl_cur[cn].append((q_k, eta_k))
                    r_st = float(((m_prev_cal + eta_k * b_k).clamp(-1.0, 1.0) - m_prev_cal).square().mean().sqrt().item())
                    alp_st = eta_k
                item1_rms_step[cn][st_idx] = r_st
                item1_alpha[cn][st_idx] = alp_st
                m_now = chain_mean_fn(cn)(S_fr).detach()
                item1_rms_cum[cn][st_idx] = float((m_now - M_fr).square().mean().sqrt().item())
            del fits_6

            if st_idx in (2, 4):
                for cn in chain_names:
                    arms[f"it1_{cn}_s{st_idx}"] = grade_policy(chain_mean_fn(cn), 32)

        # Save held-rule grading rollout (s, a, z, r, m, sn) + Q_fresh_32k & Q_all_re weights for Lead 9dc80452 (zero new sim!)
        saved_rollouts.append(dict(
            cfg=cfg, life=life_nm, ckpt_ep=ckpt_ep, ckpt_path=ckpt_path, gamma=gamma, act_std=act_std,
            om=om.cpu(), os_=os_.cpu(), eta_saved_03=eta03_map["Q_saved"][1],
            S=X_ref.view(32, 1000, 17).cpu(),
            A=U_ref.view(32, 1000, 6).cpu(),
            Z=Z_grade.cpu(),
            R=P_ref.view(32, 1000).cpu(),
            M=M_ref.view(32, 1000, 6).cpu(),
            Sn=Y_ref.view(32, 1000, 17).cpu(),
            G_r0=G_r0, G_saved_p03=arms["Q_saved_p03"]["G"], G_saved_m03=arms["Q_saved_m03"]["G"],
            Q_fresh_32k_state={k: v.cpu() for k, v in q_fr_32k.state_dict().items()},
            rho_fresh_32k=fits[3]["rho"],
            Q_all_re_state={k: v.cpu() for k, v in q_all_re.state_dict().items()},
            rho_all_re=fits[0]["rho"],
        ))

        fit_diag = {}
        for k_f, nm_f in enumerate(("Q_all_re", "Q_rec_4k", "Q_fresh_4k", "Q_fresh_32k")):
            fk = fits[k_f]
            fit_diag[nm_f] = {kk: fk[kk] for kk in (
                "rho", "rho_td", "e_rms_train", "e_rms_td_held", "e_rms_lstd_held",
                "half_e_rms_lstd_held", "half_e_rms_td_held", "rel_change_half_to_full",
                "w_norm", "cond_A", "half_cond_A",
            )}
        fit_diag["Q_saved"] = dict(rho=rho_saved, e_rms_lstd_held=e_saved_held)
        fit_diag["Q_fresh_altg"] = dict(rho=lstd_alt["rho"], gamma=alt_gamma, w_norm=lstd_alt["w_norm"], cond_A=lstd_alt["cond_A"])

        rec = dict(
            cfg=cfg, life=life_nm, gait_tag=gait_tag, ckpt_ep=ckpt_ep, n_rows=n_rows,
            gamma=gamma, g_vis=g_vis, alt_gamma=alt_gamma, act_std=act_std,
            ep_ret_at_ckpt=float(ep_rets[ckpt_ep]),
            ep_ret_last20=float(ep_rets[-20:].mean()),
            dR_ols=dR_ols, dR_fwd10=dR_fwd10,
            gait_local=gait_local, gait_final=gait_final,
            rms_prev=rms_prev, dep_prev=dep_prev, rms_next=rms_next, dep_next=dep_next,
            rms_sav_all=rms_sav_all, rms_sav_rec=rms_sav_rec,
            alp_sav_all=alp_sav_all, alp_sav_rec=alp_sav_rec,
            G_train32_mean=float(G_train32.mean()),
            fit_diag=fit_diag, advice=advice_map, arms=arms,
            visits_diag=visits_diag,
            item1_rms_step=item1_rms_step, item1_rms_cum=item1_rms_cum,
            item1_alpha=item1_alpha, item1_cond_A=item1_cond_A,
            wall_s=time.perf_counter() - t0,
        )
        results.append(rec)

        r0m = float(G_r0.mean())
        t_sav = float(0.5 * (arms["Q_saved_p03"]["G"] - arms["Q_saved_m03"]["G"]).mean())
        t_all = float(0.5 * (arms["Q_all_re_p03"]["G"] - arms["Q_all_re_m03"]["G"]).mean())
        t_32k = float(0.5 * (arms["Q_fresh_32k_p03"]["G"] - arms["Q_fresh_32k_m03"]["G"]).mean())
        g_s4_all = float((arms["it1_same_W_all_s4"]["G"] - G_r0).mean())
        g_s4_rec = float((arms["it1_same_W_rec_s4"]["G"] - G_r0).mean())
        g_s4_vis = float((arms["it1_same_W_visits_s4"]["G"] - G_r0).mean())
        g_f4_w = float((arms["it1_fresh32k_W_s4"]["G"] - G_r0).mean())
        tax = float((G_det - G_r0).mean())
        sdG = float(G_r0.std(ddof=1))
        sdL0, sdL2 = float(L_r0[0].std(ddof=1)), float(L_r0[2].std(ddof=1))
        rel_max = max(abs(fit_diag[k]["rel_change_half_to_full"]) for k in ("Q_all_re", "Q_rec_4k", "Q_fresh_4k", "Q_fresh_32k"))
        vd1 = visits_diag[1]
        print(
            f"[ep{ckpt_ep:02d} {idx_life+1}/8] {cfg:12s} ({gait_tag[:4]} lvl={gait_local['lvl']:.2f} g={gamma:<5g}) "
            f"r0={r0m:5.0f} dR={dR_ols:+5.1f} | true(s/a/32)={t_sav:+4.0f}/{t_all:+4.0f}/{t_32k:+4.0f} | "
            f"s4(all/rec/vis/frW)={g_s4_all:+4.0f}/{g_s4_rec:+4.0f}/{g_s4_vis:+4.0f}/{g_f4_w:+4.0f} | "
            f"vis(neg={vd1['neg_frac']*100:.0f}% sp={vd1['spearman_age']:+.2f}) | tax={tax:+4.0f} | "
            f"sd(G/s/32)={sdG:3.0f}/{sdL0:3.0f}/{sdL2:3.0f} | h->f={rel_max*100:.1f}% ({rec['wall_s']:.1f}s)",
            flush=True,
        )

    env32.close()
    env16.close()
    out_path = os.path.join(SAVE_DIR, f"ckpt_{ckpt_ep:02d}.pt")
    roll_path = os.path.join(SAVE_DIR, f"rollouts_ep{ckpt_ep:02d}.pt")
    torch.save(dict(ckpt_ep=ckpt_ep, results=results, wall_total=time.perf_counter() - t_all), out_path)
    torch.save(dict(ckpt_ep=ckpt_ep, rollouts=saved_rollouts), roll_path)
    print(f"Saved {out_path} + {roll_path} in {time.perf_counter() - t_all:.1f}s", flush=True)

    w = SummaryWriter(f"runs/HalfCheetah-v4__climb_limits_ep{ckpt_ep:02d}__1__{int(time.time())}")
    w.add_scalar("climb/true_Q_saved_mean", float(np.mean([0.5 * (r["arms"]["Q_saved_p03"]["G"] - r["arms"]["Q_saved_m03"]["G"]).mean() for r in results])), ckpt_ep)
    w.add_scalar("climb/true_Q_32k_mean", float(np.mean([0.5 * (r["arms"]["Q_fresh_32k_p03"]["G"] - r["arms"]["Q_fresh_32k_m03"]["G"]).mean() for r in results])), ckpt_ep)
    w.add_scalar("climb/it1_same_W_rec_s4_mean", float(np.mean([(r["arms"]["it1_same_W_rec_s4"]["G"] - r["arms"]["r0"]["G"]).mean() for r in results])), ckpt_ep)
    w.add_scalar("climb/it1_same_W_visits_s4_mean", float(np.mean([(r["arms"]["it1_same_W_visits_s4"]["G"] - r["arms"]["r0"]["G"]).mean() for r in results])), ckpt_ep)
    w.close()


# ---------------------------------------------------------------------------
# Pooling, MDEs, consistent "not told apart" verdicts, Control-Variate L, Visits, & Full Guess Scorecard
# ---------------------------------------------------------------------------
def mean_se_mde(x: np.ndarray) -> tuple[float, float, float]:
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(len(x)))
    return m, se, Z_80_2SIDED * se


def fmt_ms(m: float, se: float, dec: int = 0) -> str:
    return f"{m:+.{dec}f}±{se:.{dec}f}"


def is_underpowered_gt(mean_diff: float, se_diff: float, passed: bool, z_req: float = 0.0) -> bool:
    """Consistent underpowered check for rule `mean_diff > z_req * se_diff` (i.e. true delta > 0):
    not passed AND cannot reject true delta > 0 at 80%-power MDE / 2-SE margin (upper bound > 0)."""
    if passed:
        return False
    # If estimate is clearly negative (below -2 SE), it's a clean rejection, not underpowered!
    return (mean_diff + Z_80_2SIDED * se_diff) > 0.0 and (mean_diff > -2.0 * se_diff)


def pool_and_report():
    data = {}
    for ep in (10, 29, 49):
        p = os.path.join(SAVE_DIR, f"ckpt_{ep:02d}.pt")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing {p}")
        data[ep] = torch.load(p, map_location="cpu", weights_only=False)["results"]

    print("=" * 124)
    print("POOLED REPORT — WHAT LIMITS GAIN PER TURN ON RISEN SAVED LIVES? (8 settings x 3 checkpoints = 24 cases)")
    print("=" * 124)

    # 0. Settledness check across ALL 24 cases (Edit 5)
    print("\n--- 0. CRITIC CONVERGENCE / SETTLEDNESS (Half 4,000 vs Full 8,000 steps + FP64 LSTD on disjoint 32-ep rollout) ---")
    for nm in ("Q_all_re", "Q_rec_4k", "Q_fresh_4k", "Q_fresh_32k"):
        rels, e_h_all, e_f_all, conds = [], [], [], []
        for ep in (10, 29, 49):
            for r in data[ep]:
                fd = r["fit_diag"][nm]
                rels.append(fd["rel_change_half_to_full"])
                e_h_all.append(fd["half_e_rms_lstd_held"])
                e_f_all.append(fd["e_rms_lstd_held"])
                conds.append(fd["cond_A"])
        rels = np.array(rels)
        print(
            f"  {nm:12s} (24 cases): e_rms half={np.mean(e_h_all):.3f} -> full={np.mean(e_f_all):.3f} | "
            f"rel delta mean={rels.mean()*100:+.2f}%, med={np.median(rels)*100:+.2f}%, max|delta|={np.abs(rels).max()*100:.2f}% | "
            f"cond_A med={np.median(conds):.0f} max={np.max(conds):.0f}"
        )
    e_sav = [r["fit_diag"]["Q_saved"]["e_rms_lstd_held"] for ep in (10, 29, 49) for r in data[ep]]
    print(f"  {'Q_saved':12s} (24 cases): e_rms held mean={np.mean(e_sav):.3f}, med={np.median(e_sav):.3f}, max={np.max(e_sav):.3f}")

    for ep in (49, 29, 10):
        recs = data[ep]
        print(f"\n{'='*124}\nCHECKPOINT ep={ep:02d} (n_rows={recs[0]['n_rows']}; returns in per-episode units; MDE = 2.80*SE)\n{'='*124}")

        # Table 1: Single-step critic comparison
        print("Table 1: 1-step true = (up-dn)/2 at rms=0.03 [return/ep], advice told & c(32), cos(b, b_32k), share of Q_fresh_32k")
        print(f"{'setting':12s} {'gait':5s} {'g':5s} {'r0':5s} {'dR/ep':6s} | {'Q_saved':11s} {'Q_all_re':11s} {'Q_rec_4k':11s} {'Q_fr_4k':11s} {'Q_fr_32k':11s} {'Q_alt_g':11s} | {'sav/32k':7s} {'cos_s':5s} {'told_s':6s} {'c32_s':6s}")
        for r in recs:
            a = r["arms"]
            def tr(k):
                return mean_se_mde(0.5 * (a[f"{k}_p03"]["G"] - a[f"{k}_m03"]["G"]))
            m_s, se_s, _ = tr("Q_saved")
            m_a, se_a, _ = tr("Q_all_re")
            m_r, se_r, _ = tr("Q_rec_4k")
            m_4, se_4, _ = tr("Q_fresh_4k")
            m_32, se_32, _ = tr("Q_fresh_32k")
            m_ag, se_ag, _ = tr("Q_fresh_altg")
            sh = m_s / m_32 if abs(m_32) > 1e-6 else float("nan")
            adv_s = r["advice"]["Q_saved"]
            gtag = f"{'T' if r['gait_tag']!='level' else 'L'}:{r['gait_local']['lvl']:.1f}"
            print(
                f"{r['cfg']:12s} {gtag:5s} {r['gamma']:<5g} {a['r0']['G'].mean():5.0f} {r['dR_ols']:+6.1f} | "
                f"{fmt_ms(m_s,se_s):11s} {fmt_ms(m_a,se_a):11s} {fmt_ms(m_r,se_r):11s} {fmt_ms(m_4,se_4):11s} {fmt_ms(m_32,se_32):11s} {fmt_ms(m_ag,se_ag):11s} | "
                f"{sh:+6.2f}  {adv_s['cos_32k']:+.2f} {adv_s['told']*1000:+6.0f} {adv_s['c32'][0]*1000:+6.0f}"
            )

        # Table 2: Step-size sweep, actor-weight replay drag, noise tax, live drift
        print("\nTable 2: Forward gain up-r0 [return/ep]: Q_saved sweep (.03/.06/.12 + bend), actor-weight (all vs rec), Q_32k sweep, noise tax, live drift")
        print(f"{'setting':12s} | {'sav+.03':10s} {'sav+.06':10s} {'sav+.12':10s} {'bend_s':9s} | {'act_all':10s} {'act_rec':10s} | {'32k+.03':10s} {'32k+.06':10s} {'32k+.12':10s} | {'tax(0-.1)':10s} {'rms/ep':6s}")
        for r in recs:
            a = r["arms"]; g0 = a["r0"]["G"]
            def up(k):
                g = a[k]["G"]
                return mean_se_mde(g - g0[:len(g)])
            u_s3, u_s6, u_s12 = up("Q_saved_p03"), up("Q_saved_p06"), up("Q_saved_p12")
            bd_s = mean_se_mde(0.5 * (a["Q_saved_p03"]["G"] + a["Q_saved_m03"]["G"]) - g0)
            u_aa, u_ar = up("Q_saved_act_all"), up("Q_saved_act_rec")
            u_33, u_36, u_312 = up("Q_fresh_32k_p03"), up("Q_fresh_32k_p06"), up("Q_fresh_32k_p12")
            tx = mean_se_mde(a["r0_det"]["G"] - g0)
            rpe = r["rms_prev"] / r["dep_prev"] if r["rms_prev"] is not None else float("nan")
            print(
                f"{r['cfg']:12s} | {fmt_ms(u_s3[0],u_s3[1]):10s} {fmt_ms(u_s6[0],u_s6[1]):10s} {fmt_ms(u_s12[0],u_s12[1]):10s} {fmt_ms(bd_s[0],bd_s[1]):9s} | "
                f"{fmt_ms(u_aa[0],u_aa[1]):10s} {fmt_ms(u_ar[0],u_ar[1]):10s} | "
                f"{fmt_ms(u_33[0],u_33[1]):10s} {fmt_ms(u_36[0],u_36[1]):10s} {fmt_ms(u_312[0],u_312[1]):10s} | "
                f"{fmt_ms(tx[0],tx[1]):10s} {rpe:.4f}"
            )

        # Table 3: Item 1 (NO NEW ROWS, 4 steps x rms=0.03) — all 6 chains including same_W_visits!
        print("\nTable 3: ITEM 1 (NO NEW ROWS, 4 steps x rms=0.03) total gain G_s - G_r0 [return/ep] at s1/s2/s4 (±SE_s4), 32 paired eps")
        print(f"{'setting':12s} {'dR/ep':6s} | {'same_W_all':23s} | {'same_W_rec':23s} | {'same_W_visits':23s} | {'same_place':23s} | {'fresh32k_W':23s} | {'fresh32k_pl':23s}")
        for r in recs:
            a = r["arms"]; g0 = a["r0"]["G"]
            def f3(cn):
                vs = [mean_se_mde(a[f"it1_{cn}_s{s}"]["G"] - g0) for s in (1, 2, 4)]
                return f"{vs[0][0]:+4.0f}/{vs[1][0]:+4.0f}/{vs[2][0]:+4.0f} (±{vs[2][1]:2.0f})"
            mk = "*" if r["gamma"] >= 0.999 else " "
            print(
                f"{r['cfg']:11s}{mk} {r['dR_ols']:+6.1f} | {f3('same_W_all'):23s} | {f3('same_W_rec'):23s} | {f3('same_W_visits'):23s} | "
                f"{f3('same_place'):23s} | {f3('fresh32k_W'):23s} | {f3('fresh32k_place'):23s}"
            )

        # Table 3b: Fitted-Visits L Diagnostics (Lead 9f4c1e5f) at step 1
        print("\nTable 3b: FITTED-VISITS L DIAGNOSTICS (Lead 9f4c1e5f, step 1; * = g=1 life using g_vis=.99)")
        print(f"{'setting':12s} {'g_vis':5s} | {'neg%':5s} {'n_eff_s':7s} {'n_eff_|L|':9s} {'|L|/sum':7s} | {'sp_age':6s} {'rec4k_sh':8s} {'rec4k_|L|':9s} {'unif':5s} {'rec/old':7s} | {'vis-all(s1)':11s} {'vis-all(s4)':11s} {'vis-rec(s4)':11s}")
        for r in recs:
            a = r["arms"]; vd = r["visits_diag"][1]
            mk = "*" if r["gamma"] >= 0.999 else " "
            d1 = mean_se_mde(a["it1_same_W_visits_s1"]["G"] - a["it1_same_W_all_s1"]["G"])
            d4 = mean_se_mde(a["it1_same_W_visits_s4"]["G"] - a["it1_same_W_all_s4"]["G"])
            dr4 = mean_se_mde(a["it1_same_W_visits_s4"]["G"] - a["it1_same_W_rec_s4"]["G"])
            print(
                f"{r['cfg']:11s}{mk} {r['g_vis']:<5g} | {vd['neg_frac']*100:4.1f}% {vd['n_eff_signed']:7.0f} {vd['n_eff_abs']:9.0f} {vd['l1_over_sum']:7.2f} | "
                f"{vd['spearman_age']:+6.2f} {vd['rec4k_signed_share']*100:7.1f}% {vd['rec4k_abs_share']*100:8.1f}% {vd['unif_rec4k_share']*100:4.1f}% {vd['rec_over_old_mean']:+7.2f} | "
                f"{fmt_ms(d1[0],d1[1]):11s} {fmt_ms(d4[0],d4[1]):11s} {fmt_ms(dr4[0],dr4[1]):11s}"
            )

        # Table 4: Control-Variate Grading L (Lead e8ee3102)
        print("\nTable 4: CONTROL-VARIATE L GRADING (Lead e8ee3102, 64 mirrored draws, 32 eps) — base r0 & paired diff (Q_32k+.03 - r0)")
        print(f"{'setting':12s} | {'sd(G)':5s} {'sd(Lsav)':8s} {'cut%':5s} {'sd(Lall)':8s} {'cut%':5s} {'sd(L32k)':8s} {'cut%':5s} | {'n55_unp(G/s/32)':15s} | {'sd(dG)':6s} {'sd(dLs)':7s} {'sd(dL32)':8s} {'n55_p(G/32)':11s} | {'max|t(L-G)|':11s}")
        for r in recs:
            a = r["arms"]
            G0, L0 = a["r0"]["G"], a["r0"]["L"]
            G1, L1 = a["Q_fresh_32k_p03"]["G"], a["Q_fresh_32k_p03"]["L"]
            sdG = float(G0.std(ddof=1))
            sdLs = [float(L0[i].std(ddof=1)) for i in range(3)]
            cuts = [100.0 * (1.0 - s / max(sdG, 1e-9)) for s in sdLs]
            n_unp = lambda sd: int(math.ceil(2.0 * (Z_80_2SIDED ** 2) * (sd ** 2) / (55.0 ** 2)))
            n_prd = lambda sd: int(math.ceil((Z_80_2SIDED ** 2) * (sd ** 2) / (55.0 ** 2)))
            dG, dL = G1 - G0, L1 - L0
            sd_dG, sd_dLs, sd_dL32 = float(dG.std(ddof=1)), float(dL[0].std(ddof=1)), float(dL[2].std(ddof=1))
            max_t = 0.0
            for k_arm, v_arm in a.items():
                if v_arm["L"] is None or k_arm in ("it1_same_place_s1", "it1_fresh32k_place_s1"):
                    continue
                for i in range(3):
                    df = v_arm["L"][i] - v_arm["G"]
                    se_df = float(df.std(ddof=1) / math.sqrt(len(df)))
                    if se_df > 1e-9:
                        max_t = max(max_t, abs(float(df.mean())) / se_df)
            print(
                f"{r['cfg']:12s} | {sdG:5.0f} {sdLs[0]:8.0f} {cuts[0]:+4.0f}% {sdLs[1]:8.0f} {cuts[1]:+4.0f}% {sdLs[2]:8.0f} {cuts[2]:+4.0f}% | "
                f"{n_unp(sdG):4d}/{n_unp(sdLs[0]):4d}/{n_unp(sdLs[2]):4d} | "
                f"{sd_dG:6.0f} {sd_dLs:7.0f} {sd_dL32:8.0f} {n_prd(sd_dG):4d}/{n_prd(sd_dL32):4d}  | {max_t:8.2f}"
            )

    # Global unbiasedness check of L
    print(f"\n{'='*124}\nGLOBAL CONTROL-VARIATE L UNBIASEDNESS CHECK (all 24 cases x distinct std=0.1 arms x 3 critics)\n{'='*124}")
    t_vals = []
    diffs_by_critic = {0: [], 1: [], 2: []}
    for ep in (10, 29, 49):
        for r in data[ep]:
            for k_arm, v_arm in r["arms"].items():
                if v_arm["L"] is None or k_arm in ("it1_same_place_s1", "it1_fresh32k_place_s1"):
                    continue
                for i in range(3):
                    df = v_arm["L"][i] - v_arm["G"]
                    se_df = float(df.std(ddof=1) / math.sqrt(len(df)))
                    diffs_by_critic[i].append(float(df.mean()))
                    if se_df > 1e-9:
                        t_vals.append(float(df.mean()) / se_df)
    t_arr = np.array(t_vals)
    print(
        f"  Total checks = {len(t_arr)}: mean(t)={t_arr.mean():+.3f}, sd(t)={t_arr.std():.3f}, "
        f"frac(|t|>2)={(np.abs(t_arr)>2).mean()*100:.1f}% (~5% under exact null), frac(|t|>3)={(np.abs(t_arr)>3).mean()*100:.1f}%"
    )
    for i, nm in enumerate(("Q_saved", "Q_all_re", "Q_fresh_32k")):
        da = np.array(diffs_by_critic[i])
        print(f"  {nm:12s}: mean(L - G) across all arms = {da.mean():+.2f} (sd across arms={da.std(ddof=1):.2f}; arms share CRN seeds)")

    # -----------------------------------------------------------------------
    # Pre-Registered Rule Verdicts at ep=49 (FIXED consistent MDE / "not told apart" logic!)
    # -----------------------------------------------------------------------
    print(f"\n{'='*124}\nPRE-REGISTERED RULE VERDICTS AT ep=49 (with MDE, share of Q_fresh_32k, and consistent 'not told apart' check)\n{'='*124}")
    r49, r10 = data[49], data[10]

    def rule_report(code: str, desc: str, passed: list[bool], underp: list[bool], need: int, summary_str: str):
        n_p, n_u = sum(passed), sum(underp)
        if n_p >= need:
            v = f"CONFIRMED ({n_p}/8 >= {need}/8)"
        elif n_p + n_u >= need:
            v = f"NOT TOLD APART ({n_p}/8 pass, {n_u}/8 underpowered)"
        else:
            v = f"REJECTED ({n_p}/8 pass, {n_u}/8 underpowered)"
        print(f"  [{code:12s}] {v:48s} | {desc}\n               {summary_str}")

    # Item 1: gain_4step(same_W_rec OR same_W_all) >= 3*dR_ols (and >2 SE) in >= 5/8
    it1_p, it1_u, it1_rec_v, it1_all_v, it1_vis_v, it1_fw_v, it1_sh = [], [], [], [], [], [], []
    for r in r49:
        a = r["arms"]; g0 = a["r0"]["G"]
        m_wr, se_wr, _ = mean_se_mde(a["it1_same_W_rec_s4"]["G"] - g0)
        m_wa, se_wa, _ = mean_se_mde(a["it1_same_W_all_s4"]["G"] - g0)
        m_wv, se_wv, _ = mean_se_mde(a["it1_same_W_visits_s4"]["G"] - g0)
        m_fw, _, _ = mean_se_mde(a["it1_fresh32k_W_s4"]["G"] - g0)
        thr = 3.0 * max(r["dR_ols"], 0.0)
        best_m, best_se = (m_wr, se_wr) if m_wr >= m_wa else (m_wa, se_wa)
        p = (best_m >= thr) and (best_m > 2.0 * best_se)
        it1_p.append(p)
        it1_u.append(is_underpowered_gt(best_m - thr, best_se, p))
        it1_rec_v.append(m_wr); it1_all_v.append(m_wa); it1_vis_v.append(m_wv); it1_fw_v.append(m_fw)
        if abs(m_fw) > 1e-6:
            it1_sh.append(m_wr / m_fw)
    rule_report(
        "Item 1", "4-step same_W_{rec|all} >= 3*dR/ep & >2SE (need >=5/8)", it1_p, it1_u, 5,
        f"mean rec={np.mean(it1_rec_v):+.0f}, all={np.mean(it1_all_v):+.0f}, visits={np.mean(it1_vis_v):+.0f}, fr32k_W={np.mean(it1_fw_v):+.0f} | rec/frW={np.mean(it1_sh):.2f}, 3*dR={np.mean([3*max(r['dR_ols'],0) for r in r49]):+.0f}",
    )

    # Visits rule (Lead 9f4c1e5f): same_W_visits beats same_W_all by >2SE pooled AND in >=5/8 (check both s1 and s4!)
    for step_tag in ("s1", "s4"):
        vp, vu, vdiffs, v_ep_all = [], [], [], []
        for r in r49:
            d = r["arms"][f"it1_same_W_visits_{step_tag}"]["G"] - r["arms"][f"it1_same_W_all_{step_tag}"]["G"]
            md, sed, _ = mean_se_mde(d)
            vdiffs.append(md); v_ep_all.append(d)
            p = md > 2.0 * sed
            vp.append(p); vu.append(is_underpowered_gt(md, sed, p))
        pooled = np.concatenate(v_ep_all)
        pm, pse, _ = mean_se_mde(pooled)
        rule_report(
            f"Visits({step_tag})", f"same_W_visits > same_W_all >2SE pooled & >=5/8", vp, vu, 5,
            f"pooled={pm:+.1f}±{pse:.1f} (t={pm/max(pse,1e-9):+.2f}), raw vis>all in {sum(x>0 for x in vdiffs)}/8, >2SE in {sum(vp)}/8",
        )

    # (a) Slope wrong: true(Q_saved) <= 0 OR < 0.5*true(Q_fresh_32k) in >=6/8
    a_p, a_u, a_sh = [], [], []
    for r in r49:
        a = r["arms"]
        ts = 0.5 * (a["Q_saved_p03"]["G"] - a["Q_saved_m03"]["G"])
        t32 = 0.5 * (a["Q_fresh_32k_p03"]["G"] - a["Q_fresh_32k_m03"]["G"])
        ms, ses, _ = mean_se_mde(ts)
        m32, _, _ = mean_se_mde(t32)
        md, sed, _ = mean_se_mde(0.5 * t32 - ts)
        p = (ms <= 0.0) or (md > 0.0)
        a_p.append(p)
        a_u.append(is_underpowered_gt(md, sed, p) or is_underpowered_gt(-ms, ses, p))
        if abs(m32) > 1e-6:
            a_sh.append(ms / m32)
    rule_report(
        "(a) Slope", "true(Q_saved)<=0 or <0.5*true(Q_32k) (need >=6/8)", a_p, a_u, 6,
        f"mean share sav/32k={np.mean(a_sh):.2f} (med={np.median(a_sh):.2f}), cos_32k mean={np.mean([r['advice']['Q_saved']['cos_32k'] for r in r49]):+.2f}",
    )

    # (b) Step size/freq: Q_saved passes (a) AND G_peak(Q_saved) >= 3*dR_ols in >=6/8
    b_p, b_u, b_peaks = [], [], []
    for i, r in enumerate(r49):
        a = r["arms"]; g0 = a["r0"]["G"]
        cands = [mean_se_mde(a[k]["G"] - g0[:len(a[k]["G"])]) for k in ("Q_saved_p03", "Q_saved_p06", "Q_saved_p12")]
        best = max(cands, key=lambda x: x[0])
        b_peaks.append(best[0])
        thr = 3.0 * max(r["dR_ols"], 0.0)
        p = (not a_p[i]) and (best[0] >= thr) and (best[0] > 2.0 * best[1])
        b_p.append(p)
        b_u.append((not a_p[i]) and is_underpowered_gt(best[0] - thr, best[1], p))
    rule_report(
        "(b) StepSize", "Q_saved good & G_peak(sav) >= 3*dR/ep (need >=6/8)", b_p, b_u, 6,
        f"mean G_peak(sav)={np.mean(b_peaks):+.0f}, mean 3*dR={np.mean([3*max(r['dR_ols'],0) for r in r49]):+.0f}",
    )

    # (c) 4k rows too few: true(Q_fresh_4k) < 0.6*true(Q_fresh_32k) (>2SE) in >=6/8
    c_p, c_u, c_sh = [], [], []
    for r in r49:
        a = r["arms"]
        t4 = 0.5 * (a["Q_fresh_4k_p03"]["G"] - a["Q_fresh_4k_m03"]["G"])
        t32 = 0.5 * (a["Q_fresh_32k_p03"]["G"][:16] - a["Q_fresh_32k_m03"]["G"][:16])
        md, sed, _ = mean_se_mde(0.6 * t32 - t4)
        p = md > 2.0 * sed
        c_p.append(p); c_u.append(is_underpowered_gt(md, sed, p))
        if abs(float(t32.mean())) > 1e-6:
            c_sh.append(float(t4.mean()) / float(t32.mean()))
    rule_report(
        "(c) 4kRows", "true(Q_fr_4k) < 0.6*true(Q_fr_32k) >2SE (need >=6/8)", c_p, c_u, 6,
        f"mean share fr4k/fr32k={np.mean(c_sh):.2f} (med={np.median(c_sh):.2f})",
    )

    # (d) Drift misleads
    dl_p, dl_u, ds_p, ds_u, dl_m, ds_m = [], [], [], [], [], []
    for r in r49:
        a = r["arms"]
        ta = 0.5 * (a["Q_all_re_p03"]["G"][:16] - a["Q_all_re_m03"]["G"][:16])
        tr = 0.5 * (a["Q_rec_4k_p03"]["G"] - a["Q_rec_4k_m03"]["G"])
        tf = 0.5 * (a["Q_fresh_4k_p03"]["G"] - a["Q_fresh_4k_m03"]["G"])
        ml, sel, _ = mean_se_mde(tr - ta)
        ms, ses, _ = mean_se_mde(tf - tr)
        dl_m.append(ml); ds_m.append(ms)
        pl = ml > 2.0 * sel; ps = ms > 2.0 * ses
        dl_p.append(pl); dl_u.append(is_underpowered_gt(ml, sel, pl))
        ds_p.append(ps); ds_u.append(is_underpowered_gt(ms, ses, ps))
    rule_report("(d1) LongDrft", "Q_rec_4k > Q_all_re >2SE (need >=6/8)", dl_p, dl_u, 6, f"mean(rec4k - all_re)={np.mean(dl_m):+.0f}, raw>0 in {sum(x>0 for x in dl_m)}/8")
    rule_report("(d2) ShrtDrft", "Q_fresh_4k > Q_rec_4k >2SE (need >=6/8)", ds_p, ds_u, 6, f"mean(fr4k - rec4k)={np.mean(ds_m):+.0f}, raw>0 in {sum(x>0 for x in ds_m)}/8")

    # (e) Actor replay drag (fixed: guards gp > 0 and checks SE of both inequalities!)
    e_p, e_u, e_dr, e_all_v, e_rec_v, e_pt_v = [], [], [], [], [], []
    for r in r49:
        a = r["arms"]; g0 = a["r0"]["G"][:16]
        ga = a["Q_saved_act_all"]["G"] - g0
        gr = a["Q_saved_act_rec"]["G"] - g0
        gp = a["Q_saved_p03"]["G"][:16] - g0
        m_ra, se_ra, _ = mean_se_mde(gr - ga)
        m_pa, se_pa, _ = mean_se_mde(0.5 * gp - ga)
        e_all_v.append(float(ga.mean())); e_rec_v.append(float(gr.mean())); e_pt_v.append(float(gp.mean()))
        e_dr.append(m_ra)
        p = (m_ra > 0.0) and (gp.mean() > 0.0) and (m_pa > 0.0)
        e_p.append(p)
        e_u.append((not p) and (gp.mean() > 0.0) and (m_ra + Z_80_2SIDED * se_ra > 0.0) and (m_pa + Z_80_2SIDED * se_pa > 0.0) and (m_ra > -2.0 * se_ra) and (m_pa > -2.0 * se_pa))
    rule_report(
        "(e) ActDrag", "act_all < act_rec & <0.5*ptwise (need >=6/8)", e_p, e_u, 6,
        f"mean act_all={np.mean(e_all_v):+.0f}, act_rec={np.mean(e_rec_v):+.0f}, ptwise={np.mean(e_pt_v):+.0f}, rec>all in {sum(x>0 for x in e_dr)}/8",
    )

    # (f) Curvature/headroom: G_peak(Q_fresh_32k) drops >= 2x from ep10 to ep49 in >=6/8 (print ALL 8!)
    f_p, f_u, f_ratios = [], [], []
    for r1, r4 in zip(r10, r49):
        def peak32(r):
            a = r["arms"]; g0 = a["r0"]["G"]
            return max(mean_se_mde(a[k]["G"] - g0[:len(a[k]["G"])]) for k in ("Q_fresh_32k_p03", "Q_fresh_32k_p06", "Q_fresh_32k_p12"))
        p10, p49 = peak32(r1), peak32(r4)
        ratio = p10[0] / max(p49[0], 1.0)
        f_ratios.append((r4["cfg"], p10[0], p49[0], ratio))
        diff_f = p10[0] - 2.0 * p49[0]
        se_f = math.sqrt(p10[1] ** 2 + (2.0 * p49[1]) ** 2)
        p = (diff_f >= 0.0) and (p10[0] > 0.0)
        f_p.append(p); f_u.append(is_underpowered_gt(diff_f, se_f, p))
    rule_report(
        "(f) Headroom", "G_peak(32k) drops >=2x ep10->ep49 (need >=6/8)", f_p, f_u, 6,
        " | ".join(f"{c}:{p1:.0f}->{p4:.0f}({rt:.1f}x)" for c, p1, p4, rt in f_ratios),
    )

    # (g) Noise 0.1 tax >= +200/ep at ep49 in >=6/8
    g_p, g_u, g_vals, g_rise = [], [], [], []
    for r1, r4 in zip(r10, r49):
        tx4 = mean_se_mde(r4["arms"]["r0_det"]["G"] - r4["arms"]["r0"]["G"])
        tx1 = mean_se_mde(r1["arms"]["r0_det"]["G"] - r1["arms"]["r0"]["G"])
        g_vals.append(tx4[0]); g_rise.append(tx4[0] > tx1[0])
        p = tx4[0] >= 200.0
        g_p.append(p); g_u.append(is_underpowered_gt(tx4[0] - 200.0, tx4[1], p))
    rule_report(
        "(g) NoiseTax", "pay(std=0)-pay(std=.1) >= +200/ep at ep49 (need >=6/8)", g_p, g_u, 6,
        f"mean tax ep49={np.mean(g_vals):+.0f} (min={np.min(g_vals):+.0f}, max={np.max(g_vals):+.0f}), rises ep10->49 in {sum(g_rise)}/8",
    )

    # (h) Online lag (FIXED sign-inversion guard when ts < 0!) & Gamma=1 vs Gamma<1
    h1_p, h1_u, h2_p, h2_u, h1_d, h2_d = [], [], [], [], [], []
    for r in r49:
        a = r["arms"]
        ts = 0.5 * (a["Q_saved_p03"]["G"] - a["Q_saved_m03"]["G"])
        ta = 0.5 * (a["Q_all_re_p03"]["G"] - a["Q_all_re_m03"]["G"])
        h1_d.append(float((ta - ts).mean()))
        if float(ts.mean()) > 0.0:
            m1, se1, _ = mean_se_mde(ta - 1.5 * ts)
        else:
            # When Q_saved <= 0, require Q_all_re > 0 AND Q_all_re > Q_saved (>2 SE)
            m1, se1, _ = mean_se_mde(ta)
        p1 = (float(ta.mean()) > 0.0) and (float(ta.mean()) > float(ts.mean())) and (m1 > 2.0 * se1)
        h1_p.append(p1); h1_u.append(is_underpowered_gt(m1, se1, p1))
        t_nat = 0.5 * (a["Q_fresh_32k_p03"]["G"][:16] - a["Q_fresh_32k_m03"]["G"][:16])
        t_alt = 0.5 * (a["Q_fresh_altg_p03"]["G"] - a["Q_fresh_altg_m03"]["G"])
        diff_g1 = (t_nat - t_alt) if r["gamma"] >= 0.999 else (t_alt - t_nat)
        m2, se2, _ = mean_se_mde(diff_g1)
        h2_d.append(m2)
        p2 = m2 > 2.0 * se2
        h2_p.append(p2); h2_u.append(is_underpowered_gt(m2, se2, p2))
    rule_report("(h1) SGD Lag", "true(Q_all_re) > 1.5*true(Q_saved) >2SE (need >=6/8)", h1_p, h1_u, 6, f"mean(all_re - sav)={np.mean(h1_d):+.0f}")
    rule_report("(h2) Gamma=1", "true(g=1) > true(g<1) >2SE on 32k trunk (need >=6/8)", h2_p, h2_u, 6, f"mean(g=1 - g<1)={np.mean(h2_d):+.0f}")

    # -----------------------------------------------------------------------
    # Complete Blind Guess Scorecard (Lead 1-8 + Neon G1-G8)
    # -----------------------------------------------------------------------
    print(f"\n{'='*124}\nBLIND GUESS SCORECARD AT ep=49 (Fixed in prereg_climb_limit.md before running)\n{'='*124}")
    sd_cut_sav = [1.0 - r["arms"]["r0"]["L"][0].std(ddof=1) / max(r["arms"]["r0"]["G"].std(ddof=1), 1e-9) for r in r49]
    sd_cut_all = [1.0 - r["arms"]["r0"]["L"][1].std(ddof=1) / max(r["arms"]["r0"]["G"].std(ddof=1), 1e-9) for r in r49]
    sd_cut_32k = [1.0 - r["arms"]["r0"]["L"][2].std(ddof=1) / max(r["arms"]["r0"]["G"].std(ddof=1), 1e-9) for r in r49]
    sd_L32_vals = [float(r["arms"]["r0"]["L"][2].std(ddof=1)) for r in r49]
    sd_d_cut_32k = [1.0 - (r["arms"]["Q_fresh_32k_p03"]["L"][2] - r["arms"]["r0"]["L"][2]).std(ddof=1) / max((r["arms"]["Q_fresh_32k_p03"]["G"] - r["arms"]["r0"]["G"]).std(ddof=1), 1e-9) for r in r49]

    def count_it1_ge3dr(cn):
        c = 0
        for r in r49:
            m, se, _ = mean_se_mde(r["arms"][f"it1_{cn}_s4"]["G"] - r["arms"]["r0"]["G"])
            if m >= 3.0 * max(r["dR_ols"], 0.0) and m > 2.0 * se:
                c += 1
        return c

    all_gt_sav_2se = sum(
        mean_se_mde(0.5 * (r["arms"]["Q_all_re_p03"]["G"] - r["arms"]["Q_all_re_m03"]["G"]) - 0.5 * (r["arms"]["Q_saved_p03"]["G"] - r["arms"]["Q_saved_m03"]["G"]))[0]
        > 2.0 * mean_se_mde(0.5 * (r["arms"]["Q_all_re_p03"]["G"] - r["arms"]["Q_all_re_m03"]["G"]) - 0.5 * (r["arms"]["Q_saved_p03"]["G"] - r["arms"]["Q_saved_m03"]["G"]))[1]
        for r in r49
    )
    print(f"  Lead 1 (60%): 4-step same_W >= 3*dR/ep in >=5/8              -> rec={count_it1_ge3dr('same_W_rec')}/8, all={count_it1_ge3dr('same_W_all')}/8, vis={count_it1_ge3dr('same_W_visits')}/8")
    print(f"  Lead 2 (65%): weight step on all worse than recent           -> Q_saved: {sum(x>0 for x in e_dr)}/8; Item1 s4: {sum((r['arms']['it1_same_W_rec_s4']['G']-r['arms']['it1_same_W_all_s4']['G']).mean()>0 for r in r49)}/8")
    print(f"  Lead 3 (60%): noise tax >= +200/ep                           -> {sum(g_p)}/8 (mean {np.mean(g_vals):+.0f})")
    print(f"  Lead 4 (55%): Q_all_re not clearly better than Q_saved       -> Q_all_re > Q_saved (>2SE) in {all_gt_sav_2se}/8")
    print(f"  Lead 5 (65%): L sd cut <30% w/ Q_saved in >=6/8              -> {sum(c < 0.30 for c in sd_cut_sav)}/8 (mean {np.mean(sd_cut_sav)*100:+.1f}%)")
    print(f"  Lead 6 (70%): L sd cut >=30% w/ Q_fresh_32k                  -> {sum(c >= 0.30 for c in sd_cut_32k)}/8 (mean {np.mean(sd_cut_32k)*100:+.1f}%)")
    print(f"  Lead 7 (55%): same_W_visits beats same_W_all (>2SE & >=5/8)  -> s1: {sum(mean_se_mde(r['arms']['it1_same_W_visits_s1']['G']-r['arms']['it1_same_W_all_s1']['G'])[0]>2*mean_se_mde(r['arms']['it1_same_W_visits_s1']['G']-r['arms']['it1_same_W_all_s1']['G'])[1] for r in r49)}/8, s4: {sum(mean_se_mde(r['arms']['it1_same_W_visits_s4']['G']-r['arms']['it1_same_W_all_s4']['G'])[0]>2*mean_se_mde(r['arms']['it1_same_W_visits_s4']['G']-r['arms']['it1_same_W_all_s4']['G'])[1] for r in r49)}/8")
    print(f"  Lead 8 (60%): same_W_visits no better than same_W_rec        -> vis > rec (s4) in {sum((r['arms']['it1_same_W_visits_s4']['G']-r['arms']['it1_same_W_rec_s4']['G']).mean()>0 for r in r49)}/8")
    print(f"  Neon G1(65/70/80/65%): rec>=3dR {count_it1_ge3dr('same_W_rec')}/8 | rec>all {sum((r['arms']['it1_same_W_rec_s4']['G']-r['arms']['it1_same_W_all_s4']['G']).mean()>0 for r in r49)}/8 | place>rec {sum((r['arms']['it1_same_place_s4']['G']-r['arms']['it1_same_W_rec_s4']['G']).mean()>0 for r in r49)}/8 | rec/frW mean={np.mean(it1_sh):.2f}")
    print(f"  Neon G2(70/65/70/75%): sav>0 {sum((r['arms']['Q_saved_p03']['G']-r['arms']['Q_saved_m03']['G']).mean()>0 for r in r49)}/8 | sav<.6*32k {sum(s<0.6 for s in a_sh)}/8 | rec4k>all_re {sum(x>0 for x in dl_m)}/8 | act_rec>act_all {sum(x>0 for x in e_dr)}/8")
    print(f"  Neon G3(60%): fr4k >= 0.6*fr32k in >=5/8                     -> {sum(s>=0.6 for s in c_sh)}/8 (mean share {np.mean(c_sh):.2f})")
    print(f"  Neon G4(80/75%): sav+.12 < 0 in {sum((r['arms']['Q_saved_p12']['G']-r['arms']['r0']['G'][:16]).mean()<0 for r in r49)}/8 | bend<0 in {sum((0.5*(r['arms']['Q_saved_p03']['G']+r['arms']['Q_saved_m03']['G'])-r['arms']['r0']['G']).mean()<0 for r in r49)}/8 | headroom >=2x drop in {sum(f_p)}/8")
    print(f"  Neon G5(75%): tax>=150 {sum(v>=150 for v in g_vals)}/8, rises ep10->49 in {sum(g_rise)}/8")
    print(f"  Neon G6(55%): true(Q_all_re) > true(Q_saved) in >=5/8        -> {sum(x>0 for x in h1_d)}/8")
    print(f"  Neon G7(65/60/65/70/75%): L cut<30% sav={sum(c<0.3 for c in sd_cut_sav)}/8 all={sum(c<0.3 for c in sd_cut_all)}/8 | 32k>=30%={sum(c>=0.3 for c in sd_cut_32k)}/8 | sd(L32k)>150 {sum(v>150 for v in sd_L32_vals)}/8 (<=90: {sum(v<=90 for v in sd_L32_vals)}/8) | paired dL32 cut mean={np.mean(sd_d_cut_32k)*100:+.1f}%")
    sp_pos = sum(r["visits_diag"][1]["spearman_age"] > 0 and r["visits_diag"][1]["rec4k_signed_share"] > r["visits_diag"][1]["unif_rec4k_share"] for r in r49)
    neg_in = sum(0.10 <= r["visits_diag"][1]["neg_frac"] <= 0.45 for r in r49)
    print(f"  Neon G8(85/60/65/75%): L falls w/ age {sp_pos}/8 | neg in [10,45]% {neg_in}/8 (vals: {[round(r['visits_diag'][1]['neg_frac']*100) for r in r49]}%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--ckpt", type=int, choices=(10, 29, 49), default=None)
    parser.add_argument("--pool", action="store_true")
    args = parser.parse_args()

    if args.pool:
        pool_and_report()
        return

    configure_runtime()
    dev = torch.device("cuda")
    run_unit_tests(dev)
    if args.test_only:
        return
    if args.ckpt is None:
        raise ValueError("Specify --test-only, --ckpt {10,29,49}, or --pool")
    run_checkpoint(args.ckpt, dev)


if __name__ == "__main__":
    main()
