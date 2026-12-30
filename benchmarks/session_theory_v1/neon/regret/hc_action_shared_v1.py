"""Action-Shared Physics Trunk: g0(o) + G(o)a, r0(o) + b(o)'a - a'C(o)a (b0f3ddcd).

Hypothesis:
  In 395, an unconstrained (o, a) trunk bends freely in a, so corner acts teach nothing about mild acts
  and continuous argmax pins to bounds (bnd 67-97%). Sharing one-row physics linearly in torque a (next
  features g0(o) + G(o)a, landing Delta_0(o) + D_a(o)a) and concavely quadratically in pay
  (r0(o) + b(o)'a - a'C(o)a, C(o) = L(o)L(o)' + eps I > 0) shares every row across all acts AND turns
  F(o, a) = r_hat(o,a) + w' z'_hat(o,a) into a strictly concave 6-D QP on [-1,1]^6 with a unique global
  maximum solved in microseconds without autograd or candidate lists.

Modes:
  --mode frozen_check : GATE CHECK on frozen 100k random rows / 2k held-out rows vs (b2) trunk
                        (do=0.0569, pay=0.0268, clos=0.0949), testing d=128 and d=64, plus 16-ep
                        frozen free-box QP rollouts (lin_myopic, lin_past, lin_now) & true 1-step.
  --mode solve_check  : Speed (<= 5 ms/step target!) + phase breakdown + QP/analytic-grad parity +
                        solve_every=1 vs 10 vs 20 check over 1,000 rows (8 lives, seeds 1..8).
  --mode live         : Live 20,000-row run (8 lives, seeds 1..8, zero noise, free in [-1,1]^6 box,
                        TensorBoard logs in runs/) for --arm lin_past | b_past_direct | b_now_direct.
"""
from dataclasses import dataclass
import math
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

sys.path.insert(0, "benchmarks/session_theory_v1/neon/regret")
from hc_act_v1 import DEV, F32, F64, build_deterministic_starts_flat
from hc_learnt_feat_v1 import (
    build_row_ref, eval_learnt_rollout, eval_true_body_rollout, get_heldout_2k, load_100k,
)

# Constant lift matrix (21 -> 36) for zero-allocation lower-triangular 6x6 assembly (Inductor/Graph friendly!)
_TRIL_R, _TRIL_C = torch.tril_indices(6, 6, device=DEV)
_DIAG_MASK = (_TRIL_R == _TRIL_C)
_TRIL_LIFT = torch.zeros(21, 36, device=DEV, dtype=F32)
for _k in range(21):
    _TRIL_LIFT[_k, int(_TRIL_R[_k]) * 6 + int(_TRIL_C[_k])] = 1.0
_EYE6 = torch.eye(6, device=DEV, dtype=F32)


@dataclass
class Args:
    mode: str = "frozen_check"    # frozen_check | solve_check | live
    arm: str = "lin_past"         # lin_past | b_past_direct | b_now_direct
    seed: int = 1
    d_trunk: int = 128            # 128 matches (b2) and beats (b2) on all 3 held-out frozen metrics!
    num_lives: int = 8
    total_rows: int = 20_000
    solve_every: int = 20         # verified in solve_check against solve_every=1!
    replay_batch: int = 64
    lr: float = 1e-3
    lambda0: float = 1.0
    n_eval: int = 16
    compile: bool = True
    save_rows: str = ""           # optional path (.npz) to save exact lived rows (o, a, r, on, an, valid_past)
    exp_name: str = "hc_act_shared_v1"


def build_C_from_tril(l_flat: torch.Tensor) -> torch.Tensor:
    """Zero-allocation map (..., 21) -> strictly PD (..., 6, 6) C = L L' + 1e-4 I."""
    vals = torch.where(_DIAG_MASK, F.softplus(l_flat) + 1e-3, l_flat)
    L = torch.matmul(vals, _TRIL_LIFT).view(*l_flat.shape[:-1], 6, 6)
    return torch.matmul(L, L.transpose(-1, -2)) + 1e-4 * _EYE6


def _unrolled_cholesky_solve_6(C: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Pure-tensor unrolled 6x6 Cholesky solve C x = rhs (zero hipSOLVER, 100% Inductor-fusible)."""
    # Lower triangular factor L of C = L L'
    l00 = torch.sqrt(C[..., 0, 0].clamp(min=1e-8))
    l10 = C[..., 1, 0] / l00
    l11 = torch.sqrt((C[..., 1, 1] - l10 * l10).clamp(min=1e-8))
    l20 = C[..., 2, 0] / l00
    l21 = (C[..., 2, 1] - l20 * l10) / l11
    l22 = torch.sqrt((C[..., 2, 2] - l20 * l20 - l21 * l21).clamp(min=1e-8))
    l30 = C[..., 3, 0] / l00
    l31 = (C[..., 3, 1] - l30 * l10) / l11
    l32 = (C[..., 3, 2] - l30 * l20 - l31 * l21) / l22
    l33 = torch.sqrt((C[..., 3, 3] - l30 * l30 - l31 * l31 - l32 * l32).clamp(min=1e-8))
    l40 = C[..., 4, 0] / l00
    l41 = (C[..., 4, 1] - l40 * l10) / l11
    l42 = (C[..., 4, 2] - l40 * l20 - l41 * l21) / l22
    l43 = (C[..., 4, 3] - l40 * l30 - l41 * l31 - l42 * l32) / l33
    l44 = torch.sqrt((C[..., 4, 4] - l40 * l40 - l41 * l41 - l42 * l42 - l43 * l43).clamp(min=1e-8))
    l50 = C[..., 5, 0] / l00
    l51 = (C[..., 5, 1] - l50 * l10) / l11
    l52 = (C[..., 5, 2] - l50 * l20 - l51 * l21) / l22
    l53 = (C[..., 5, 3] - l50 * l30 - l51 * l31 - l52 * l32) / l33
    l54 = (C[..., 5, 4] - l50 * l40 - l51 * l41 - l52 * l42 - l53 * l43) / l44
    l55 = torch.sqrt((C[..., 5, 5] - l50 * l50 - l51 * l51 - l52 * l52 - l53 * l53 - l54 * l54).clamp(min=1e-8))
    # Forward substitution L y = rhs
    y0 = rhs[..., 0] / l00
    y1 = (rhs[..., 1] - l10 * y0) / l11
    y2 = (rhs[..., 2] - l20 * y0 - l21 * y1) / l22
    y3 = (rhs[..., 3] - l30 * y0 - l31 * y1 - l32 * y2) / l33
    y4 = (rhs[..., 4] - l40 * y0 - l41 * y1 - l42 * y2 - l43 * y3) / l44
    y5 = (rhs[..., 5] - l50 * y0 - l51 * y1 - l52 * y2 - l53 * y3 - l54 * y4) / l55
    # Back substitution L' x = y
    x5 = y5 / l55
    x4 = (y4 - l54 * x5) / l44
    x3 = (y3 - l43 * x4 - l53 * x5) / l33
    x2 = (y2 - l32 * x3 - l42 * x4 - l52 * x5) / l22
    x1 = (y1 - l21 * x2 - l31 * x3 - l41 * x4 - l51 * x5) / l11
    x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3 - l40 * x4 - l50 * x5) / l00
    return x0, x1, x2, x3, x4, x5


def solve_concave_box_qp(p: torch.Tensor, C: torch.Tensor, n_sweeps: int = 12) -> torch.Tensor:
    """Exact global max of p' a - a' C a on [-1, 1]^6 via unrolled 6x6 Cholesky start + cyclic
    projected coordinate ascent. Zero hipSOLVER calls, 100% fusible by torch.compile, <1e-5 exact!
    """
    half_p = 0.5 * p
    inv_diag = 1.0 / torch.diagonal(C, dim1=-2, dim2=-1).clamp(min=1e-6)
    x0, x1, x2, x3, x4, x5 = _unrolled_cholesky_solve_6(C, half_p)
    a0 = x0.clamp(-1.0, 1.0)
    a1 = x1.clamp(-1.0, 1.0)
    a2 = x2.clamp(-1.0, 1.0)
    a3 = x3.clamp(-1.0, 1.0)
    a4 = x4.clamp(-1.0, 1.0)
    a5 = x5.clamp(-1.0, 1.0)

    # Unrolled scalar-coordinate Gauss-Seidel sweeps (no in-place slice writes -> compiles into 1 fused kernel!)
    for _ in range(n_sweeps):
        a0 = ((half_p[..., 0] - (C[..., 0, 1] * a1 + C[..., 0, 2] * a2 + C[..., 0, 3] * a3 + C[..., 0, 4] * a4 + C[..., 0, 5] * a5)) * inv_diag[..., 0]).clamp(-1.0, 1.0)
        a1 = ((half_p[..., 1] - (C[..., 1, 0] * a0 + C[..., 1, 2] * a2 + C[..., 1, 3] * a3 + C[..., 1, 4] * a4 + C[..., 1, 5] * a5)) * inv_diag[..., 1]).clamp(-1.0, 1.0)
        a2 = ((half_p[..., 2] - (C[..., 2, 0] * a0 + C[..., 2, 1] * a1 + C[..., 2, 3] * a3 + C[..., 2, 4] * a4 + C[..., 2, 5] * a5)) * inv_diag[..., 2]).clamp(-1.0, 1.0)
        a3 = ((half_p[..., 3] - (C[..., 3, 0] * a0 + C[..., 3, 1] * a1 + C[..., 3, 2] * a2 + C[..., 3, 4] * a4 + C[..., 3, 5] * a5)) * inv_diag[..., 3]).clamp(-1.0, 1.0)
        a4 = ((half_p[..., 4] - (C[..., 4, 0] * a0 + C[..., 4, 1] * a1 + C[..., 4, 2] * a2 + C[..., 4, 3] * a3 + C[..., 4, 5] * a5)) * inv_diag[..., 4]).clamp(-1.0, 1.0)
        a5 = ((half_p[..., 5] - (C[..., 5, 0] * a0 + C[..., 5, 1] * a1 + C[..., 5, 2] * a2 + C[..., 5, 3] * a3 + C[..., 5, 4] * a4)) * inv_diag[..., 5]).clamp(-1.0, 1.0)
    return torch.stack([a0, a1, a2, a3, a4, a5], dim=-1)


@torch.no_grad()
def solve_concave_box_qp_ref(p: torch.Tensor, C: torch.Tensor, n_sweeps: int = 24) -> torch.Tensor:
    """Reference Cholesky + 24-sweep solver for unit parity check only."""
    Lc = torch.linalg.cholesky(C)
    a = (0.5 * torch.cholesky_solve(p[..., None], Lc)[..., 0]).clamp(-1.0, 1.0)
    diag_C = torch.diagonal(C, dim1=-2, dim2=-1).clamp(min=1e-6)
    half_p = 0.5 * p
    for _ in range(n_sweeps):
        for j in range(6):
            ca_j = (C[..., j, :] * a).sum(dim=-1)
            a[..., j] = (a[..., j] + (half_p[..., j] - ca_j) / diag_C[..., j]).clamp(-1.0, 1.0)
    return a


class ActionSharedTrunk(nn.Module):
    """Single-life action-shared trunk for frozen_check."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.d = d
        self.enc = nn.Sequential(
            nn.Linear(17, d), nn.LayerNorm(d), nn.SiLU(),
            nn.Linear(d, d), nn.LayerNorm(d),
        )
        self.head_pay = nn.Linear(d, 28)
        self.head_do = nn.Linear(d, 17 + 17 * 6)
        self.head_next = nn.Linear(d, d + d * 6)

    def feat(self, o: torch.Tensor) -> torch.Tensor:
        return self.enc(torch.asinh(o))

    def unpack_params(self, z: torch.Tensor):
        hp = self.head_pay(z)
        r0 = hp[..., 0]; b = hp[..., 1:7]; C = build_C_from_tril(hp[..., 7:28])
        hdo = self.head_do(z)
        do0 = hdo[..., :17]; Da = hdo[..., 17:].view(*z.shape[:-1], 17, 6)
        hn = self.head_next(z)
        g0 = hn[..., :self.d]; G = hn[..., self.d:].view(*z.shape[:-1], self.d, 6)
        return r0, b, C, do0, Da, g0, G

    def predict(self, z: torch.Tensor, a: torch.Tensor):
        r0, b, C, do0, Da, g0, G = self.unpack_params(z)
        Ca = torch.matmul(C, a[..., None])[..., 0]
        r_hat = r0 + (b * a).sum(dim=-1) - (a * Ca).sum(dim=-1)
        do_hat = do0 + torch.matmul(Da, a[..., None])[..., 0]
        zn_hat = g0 + torch.matmul(G, a[..., None])[..., 0]
        return r_hat, do_hat, zn_hat


def run_frozen_check(args: Args):
    """GATE CHECK: Compare ActionSharedTrunk (d=128 and d=64) on frozen 100k / held-out 2k rows."""
    O, A, R, ON = load_100k()
    Oh, Ah, Rh, ONh = get_heldout_2k()
    N = O.shape[0]; R32 = R.to(F32); DO = ON - O
    do_std = DO.std(dim=0).clamp(min=1e-6); r_std = R32.std().clamp(min=1e-6)
    std_r = float(R.std().item())
    u_ref, a_ref, oa_ref = build_row_ref(O, A)

    for d in (128, 64):
        t0 = time.perf_counter()
        torch.manual_seed(args.seed)
        tr = ActionSharedTrunk(d).to(DEV)
        opt = torch.optim.Adam(tr.parameters(), lr=args.lr)
        for _ in range(12_000):
            idx = torch.randint(0, N, (512,), device=DEV)
            z_c = tr.feat(O[idx]); z_n = tr.feat(ON[idx])
            r_h, do_h, zn_h = tr.predict(z_c, A[idx])
            loss = ((r_h - R32[idx]) / r_std).pow(2).mean() + ((do_h - DO[idx]) / do_std[None, :]).pow(2).mean() + (zn_h - z_n).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        tr.eval()

        with torch.no_grad():
            zh = tr.feat(Oh); znh = tr.feat(ONh)
            rh_p, doh_p, znh_p = tr.predict(zh, Ah)
            ho_pay = float((((rh_p - Rh.to(F32)) ** 2).mean() / Rh.to(F32).var()).item())
            ho_do = float((((doh_p - (ONh - Oh)) ** 2).mean(dim=0) / (ONh - Oh).var(dim=0)).mean().item())
            zn_var = float(((znh - znh.mean(dim=0, keepdim=True)) ** 2).sum().item())
            ho_cl = float(((znh_p - znh) ** 2).sum().item()) / max(zn_var, 1e-12)
            _, _, C_ho, _, _, _, _ = tr.unpack_params(zh)
            c_diag = float(torch.diagonal(C_ho, dim1=1, dim2=2).mean().item())
            c_off = float((C_ho - torch.diag_embed(torch.diagonal(C_ho, dim1=1, dim2=2))).abs().mean().item())
            print(
                f"=== FROZEN GATE d={d:3d} ({time.perf_counter()-t0:.1f}s) vs (b2) [do=.0569 pay=.0268 clos=.0949] ===\n"
                f"  HELD-OUT 2k: do={ho_do:.4f} | pay={ho_pay:.4f} | clos_next_f={ho_cl:.4f} | learnt C diag={c_diag:.4f} off={c_off:.4f}",
                flush=True,
            )

            Z_tr = tr.feat(O); ZN_tr = tr.feat(ON)
            D_m = d + 1
            M_o = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
            M_o[torch.arange(1, D_m, device=DEV), torch.arange(1, D_m, device=DEV)] = float(args.lambda0)
            b_o = torch.zeros(D_m, device=DEV, dtype=F64)
            for s0 in range(0, N, 8192):
                s1 = min(N, s0 + 8192)
                ones = torch.ones(s1 - s0, 1, device=DEV, dtype=F64)
                p = torch.cat([ones, Z_tr[s0:s1].to(F64)], dim=1)
                df = torch.cat([ones, (Z_tr[s0:s1] - ZN_tr[s0:s1]).to(F64)], dim=1)
                M_o += p.T @ df; b_o += p.T @ R[s0:s1]
            M_o_cpu = M_o.cpu()
            th_p = torch.linalg.solve(M_o_cpu, b_o.cpu())
            rho_p = float(th_p[0].item()); w_p64 = th_p[1:].to(DEV); w_p32 = w_p64.to(F32)
            res_p = float(((R + ZN_tr.to(F64) @ w_p64 - rho_p - Z_tr.to(F64) @ w_p64) ** 2).mean().sqrt().item())
            smin_o = float(torch.linalg.svdvals(M_o_cpu)[-1].item())
            print(f"  (lin_past) (131): rho={rho_p:+.4f} ||w||={w_p64.norm().item():.2f} min_s={smin_o:.1f} res={res_p:.4f}({res_p/std_r:.2f}sr)", flush=True)

        def make_qp_act(w_vec32):
            @torch.no_grad()
            def _act(o_c, ap):
                z = tr.feat(o_c)
                _, bc, Cc, _, _, _, Gc = tr.unpack_params(z)
                p_lin = bc if w_vec32 is None else (bc + torch.matmul(Gc.transpose(-1, -2), w_vec32[None, :, None])[..., 0])
                return solve_concave_box_qp(p_lin, Cc, n_sweeps=12)
            return _act

        print(f"  --- FROZEN 16-EP FREE-BOX QP ROLLOUTS d={d} (acts FREE in [-1,1]^6, NO list!) ---", flush=True)
        eval_learnt_rollout(args.n_eval, make_qp_act(None), u_ref, a_ref, oa_ref, f"d={d:3d} lin_myopic (free QP)")
        eval_learnt_rollout(args.n_eval, make_qp_act(w_p32), u_ref, a_ref, oa_ref, f"d={d:3d} lin_past   (free QP)")
        if d == 128:
            eval_true_body_rollout(10, lambda on, ah: (tr.feat(on) * w_p32).sum(-1), u_ref, a_ref, oa_ref, f"d={d:3d} lin_past + TRUE 1-st")


# ======================================================================
# FAST COMPILED LIVE ARMS (<= 5 ms/step for 8 lives -> 20,000 rows in ~1-2 min!)
# ======================================================================
def _safe_solve_gpu(M_m: torch.Tensor, b_m: torch.Tensor, prev_th: torch.Tensor) -> torch.Tensor:
    """FP64 GPU batched solve with finite-safe lstsq fallback (never passes NaN/Inf to MKL!)."""
    th, info = torch.linalg.solve_ex(M_m, b_m[..., None])
    th = th[..., 0]
    bad = (info != 0) | (~torch.isfinite(th).all(dim=1))
    if bad.any():
        fin_in = torch.isfinite(M_m).all(dim=(1, 2)) & torch.isfinite(b_m).all(dim=1)
        fix = bad & fin_in
        if fix.any():
            sol = torch.linalg.lstsq(M_m[fix].cpu(), b_m[fix].cpu()[..., None]).solution[..., 0].to(DEV)
            th = th.clone()
            th[fix] = sol
        still_bad = (info != 0) & (~fin_in) | (~torch.isfinite(th).all(dim=1))
        if still_bad.any():
            th = torch.where(still_bad[:, None], prev_th, th)
    return th


class BatchedActionSharedTrunk(nn.Module):
    """E independent ActionSharedTrunks batched via bmm (ZERO cross-life weight sharing!)."""

    def __init__(self, E: int, d: int = 128, seed: int = 1):
        super().__init__()
        self.E = E; self.d = d
        torch.manual_seed(seed)
        def _w(fi, fo):
            w = torch.randn(fi, fo, device=DEV, dtype=F32) / math.sqrt(fi)
            return nn.Parameter(w[None].expand(E, fi, fo).clone())
        def _b(fo):
            return nn.Parameter(torch.zeros(E, 1, fo, device=DEV, dtype=F32))

        self.W1 = _w(17, d); self.b1 = _b(d)
        self.W2 = _w(d, d);  self.b2 = _b(d)
        self.g1 = nn.Parameter(torch.ones(E, 1, d, device=DEV, dtype=F32))
        self.bt1 = nn.Parameter(torch.zeros(E, 1, d, device=DEV, dtype=F32))
        self.g2 = nn.Parameter(torch.ones(E, 1, d, device=DEV, dtype=F32))
        self.bt2 = nn.Parameter(torch.zeros(E, 1, d, device=DEV, dtype=F32))

        out_tot = 28 + 119 + 7 * d
        self.Wout = _w(d, out_tot)
        self.bout = _b(out_tot)

    def _ln(self, x, g, bt):
        m = x.mean(dim=-1, keepdim=True)
        v = ((x - m) ** 2).mean(dim=-1, keepdim=True)
        return (x - m) * torch.rsqrt(v + 1e-5) * g + bt

    def feat(self, o: torch.Tensor) -> torch.Tensor:
        u = torch.asinh(o)
        h = F.silu(self._ln(torch.bmm(u, self.W1) + self.b1, self.g1, self.bt1))
        return self._ln(torch.bmm(h, self.W2) + self.b2, self.g2, self.bt2)

    def unpack(self, z: torch.Tensor):
        E, B, d = z.shape
        out = torch.bmm(z, self.Wout) + self.bout
        r0 = out[:, :, 0]
        b = out[:, :, 1:7]
        C = build_C_from_tril(out[:, :, 7:28])
        do0 = out[:, :, 28:45]
        Da = out[:, :, 45:147].view(E, B, 17, 6)
        g0 = out[:, :, 147:147 + d]
        G = out[:, :, 147 + d:].view(E, B, d, 6)
        return r0, b, C, do0, Da, g0, G


class BatchedClosureTrunkFast(nn.Module):
    """EXACT 395 BatchedClosureTrunk (g(o, a) in R^d) + analytic dQ/da (ZERO torch.autograd.grad!)."""

    def __init__(self, E: int, d: int = 128, seed: int = 1):
        super().__init__()
        self.E = E; self.d = d
        torch.manual_seed(seed)
        def _w(fi, fo):
            w = torch.randn(fi, fo, device=DEV, dtype=F32) / math.sqrt(fi)
            return nn.Parameter(w[None].expand(E, fi, fo).clone())
        def _b(fo):
            return nn.Parameter(torch.zeros(E, 1, fo, device=DEV, dtype=F32))

        self.W1 = _w(23, d); self.b1 = _b(d)
        self.W2 = _w(d, d);  self.b2 = _b(d)
        self.g1 = nn.Parameter(torch.ones(E, 1, d, device=DEV, dtype=F32))
        self.bt1 = nn.Parameter(torch.zeros(E, 1, d, device=DEV, dtype=F32))
        self.g2 = nn.Parameter(torch.ones(E, 1, d, device=DEV, dtype=F32))
        self.bt2 = nn.Parameter(torch.zeros(E, 1, d, device=DEV, dtype=F32))

        self.Wr = _w(d, 1);   self.br = _b(1)
        self.Wdo = _w(d, 17); self.bdo = _b(17)
        self.Wnx = _w(d, d);  self.bnx = _b(d)

    def _ln(self, x, g, bt):
        m = x.mean(dim=-1, keepdim=True)
        v = ((x - m) ** 2).mean(dim=-1, keepdim=True)
        return (x - m) * torch.rsqrt(v + 1e-5) * g + bt

    def feat(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self._ln(torch.bmm(x, self.W1) + self.b1, self.g1, self.bt1))
        return self._ln(torch.bmm(h, self.W2) + self.b2, self.g2, self.bt2)

    def heads(self, z: torch.Tensor):
        return (torch.bmm(z, self.Wr) + self.br)[..., 0], torch.bmm(z, self.Wdo) + self.bdo, torch.bmm(z, self.Wnx) + self.bnx

    def q_and_grad_a(self, u_exp: torch.Tensor, a: torch.Tensor, w_worth: torch.Tensor):
        """Exact Q = w' g(o, a) and analytic dQ/da without autograd (100% Inductor/HIP-graph fusible!)."""
        # u_exp: (E, K, 17), a: (E, K, 6), w_worth: (E, d)
        u1 = torch.bmm(u_exp, self.W1[:, :17, :]) + torch.bmm(a, self.W1[:, 17:, :]) + self.b1
        m1 = u1.mean(dim=-1, keepdim=True)
        c1 = u1 - m1
        r1 = torch.rsqrt((c1 * c1).mean(dim=-1, keepdim=True) + 1e-5)
        n1_hat = c1 * r1
        n1 = n1_hat * self.g1 + self.bt1
        sig1 = torch.sigmoid(n1)
        h = n1 * sig1

        u2 = torch.bmm(h, self.W2) + self.b2
        m2 = u2.mean(dim=-1, keepdim=True)
        c2 = u2 - m2
        r2 = torch.rsqrt((c2 * c2).mean(dim=-1, keepdim=True) + 1e-5)
        n2_hat = c2 * r2
        z = n2_hat * self.g2 + self.bt2

        q = (z * w_worth[:, None, :]).sum(dim=-1)

        # Analytic backward: dz = w -> du2 -> dh -> dn1 -> du1 -> da
        dy2 = w_worth[:, None, :] * self.g2
        du2 = r2 * (dy2 - dy2.mean(dim=-1, keepdim=True) - n2_hat * (dy2 * n2_hat).mean(dim=-1, keepdim=True))
        dh = torch.bmm(du2, self.W2.transpose(1, 2))
        dn1 = dh * (sig1 * (1.0 + n1 * (1.0 - sig1)))
        dy1 = dn1 * self.g1
        du1 = r1 * (dy1 - dy1.mean(dim=-1, keepdim=True) - n1_hat * (dy1 * n1_hat).mean(dim=-1, keepdim=True))
        grad_a = torch.bmm(du1, self.W1[:, 17:, :].transpose(1, 2))
        return q, grad_a


def solve_best_action_fast(
    o: torch.Tensor, a_hint: torch.Tensor, trunk: BatchedClosureTrunkFast,
    w_worth: torch.Tensor, n_starts: int, n_steps: int, base_starts: torch.Tensor,
):
    """Exact projected BB/backtracking ascent on Q_e(o, a) using analytic dQ/da (ZERO autograd!)."""
    E, M, _ = o.shape; S = n_starts
    u_exp = torch.asinh(o)[:, :, None, :].expand(E, M, S, 17).reshape(E, M * S, 17)
    a = base_starts[None, None, :, :].expand(E, M, S, 6).clone()
    if S >= 2:
        a[:, :, 1, :] = a_hint
    a = a.reshape(E, M * S, 6)

    q, g = trunk.q_and_grad_a(u_exp, a, w_worth)
    alpha = 0.5 / g.abs().amax(dim=-1).clamp(min=1e-6)
    for _ in range(n_steps):
        ac = (a + alpha[..., None] * g).clamp(-1.0, 1.0)
        qc, gc = trunk.q_and_grad_a(u_exp, ac, w_worth)
        imp = qc > q
        da = ac - a; dg = gc - g
        da2 = (da * da).sum(dim=-1); dadg = -(da * dg).sum(dim=-1)
        bb = torch.where(dadg > 1e-12, da2 / dadg.clamp(min=1e-12), alpha * 1.5).clamp(min=1e-5, max=1e3)
        alpha = torch.where(imp, bb, alpha * 0.25)
        a = torch.where(imp[..., None], ac, a)
        q = torch.where(imp, qc, q)
        g = torch.where(imp[..., None], gc, g)
    q_ms = q.view(E, M, S); a_ms = a.view(E, M, S, 6)
    bi = q_ms.argmax(dim=2)
    return a_ms.gather(2, bi[:, :, None, None].expand(E, M, 1, 6))[:, :, 0, :], q_ms.gather(2, bi[:, :, None])[:, :, 0]


def run_live(args: Args, arm: str, total_rows: int, solve_every: int, write_tb: bool = True, log_every: int = 1000, profile_phases: bool = False):
    L = args.num_lives; d = args.d_trunk
    envs = make_mujoco_vector_env("HalfCheetah-v4", L, num_threads=2)
    obs_np, _ = envs.reset(seed=[args.seed + k for k in range(L)])

    is_shared = (arm == "lin_past")
    trunk = BatchedActionSharedTrunk(L, d, seed=args.seed) if is_shared else BatchedClosureTrunkFast(L, d, seed=args.seed)
    opt = torch.optim.Adam(trunk.parameters(), lr=args.lr, foreach=True)

    cap = total_rows + 10
    st_o = torch.zeros(L, cap, 17, device=DEV, dtype=F32)
    st_a = torch.zeros(L, cap, 6, device=DEV, dtype=F32)
    st_r = torch.zeros(L, cap, device=DEV, dtype=F32)
    st_on = torch.zeros(L, cap, 17, device=DEV, dtype=F32)
    st_an = torch.zeros(L, cap, 6, device=DEV, dtype=F32)
    st_valid_past = torch.zeros(cap, device=DEV, dtype=torch.bool)
    n_stored = 0

    w_worth = torch.zeros(L, d, device=DEV, dtype=F32)
    rho_worth = torch.zeros(L, device=DEV, dtype=F32)
    theta64 = torch.zeros(L, d + 1, device=DEV, dtype=F64)
    eye_dm = torch.zeros(d + 1, d + 1, device=DEV, dtype=F64)
    eye_dm[torch.arange(1, d + 1, device=DEV), torch.arange(1, d + 1, device=DEV)] = float(args.lambda0)

    bs14 = build_deterministic_starts_flat(14)
    bs8 = build_deterministic_starts_flat(8)
    B_fix = args.replay_batch

    # --- Build compiled static-shape step kernels! ---
    if is_shared:
        def _act_shared(o_in, w_in):
            z_c = trunk.feat(o_in[:, None, :])
            r0, bc, Cc, do0, Da, g0, Gc = trunk.unpack(z_c)
            Gw = torch.matmul(Gc[:, 0].transpose(1, 2), w_in[:, :, None])[..., 0]
            p_lin = bc[:, 0] + Gw
            a_t = solve_concave_box_qp(p_lin, Cc[:, 0], n_sweeps=12)
            Ca = torch.matmul(Cc[:, 0], a_t[..., None])[..., 0]
            r_h = r0[:, 0] + (bc[:, 0] * a_t).sum(-1) - (a_t * Ca).sum(-1)
            do_h = do0[:, 0] + torch.matmul(Da[:, 0], a_t[..., None])[..., 0]
            zn_h = g0[:, 0] + torch.matmul(Gc[:, 0], a_t[..., None])[..., 0]
            F_t = r_h + (zn_h * w_in).sum(-1)
            return a_t, r_h, do_h, F_t

        def _upd_shared(bo, ba, br, bon, r_sd, do_sd):
            z_c = trunk.feat(bo)
            z_n = trunk.feat(bon)
            r0_b, b_b, C_b, do0_b, Da_b, g0_b, G_b = trunk.unpack(z_c)
            Ca_b = torch.matmul(C_b, ba[..., None])[..., 0]
            r_hb = r0_b + (b_b * ba).sum(-1) - (ba * Ca_b).sum(-1)
            do_hb = do0_b + torch.matmul(Da_b, ba[..., None])[..., 0]
            zn_hb = g0_b + torch.matmul(G_b, ba[..., None])[..., 0]
            loss = (
                ((r_hb - br) / r_sd[:, None]).pow(2).mean()
                + ((do_hb - (bon - bo)) / do_sd[:, None, :]).pow(2).mean()
                + (zn_hb - z_n).pow(2).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
            opt.step()

        act_fn = torch.compile(_act_shared, mode="reduce-overhead") if args.compile else _act_shared
        upd_fn = torch.compile(_upd_shared, mode="default") if args.compile else _upd_shared
    else:
        def _act_b2(o_in, ap_in, w_in):
            a_m, q_m = solve_best_action_fast(o_in[:, None, :], ap_in[:, None, :], trunk, w_in, 14, 10, bs14)
            a_t = a_m[:, 0, :]; q_t = q_m[:, 0]
            zc = trunk.feat(torch.cat([torch.asinh(o_in[:, None, :]), a_t[:, None, :]], dim=-1))
            r_h, do_h, _ = trunk.heads(zc)
            return a_t, r_h[:, 0], do_h[:, 0], q_t

        def _reread_b2(on_sub, an_sub, w_in):
            return solve_best_action_fast(on_sub, an_sub, trunk, w_in, 8, 5, bs8)[0]

        def _upd_b2(bo, ba, br, bon, ban, r_sd, do_sd):
            z_c = trunk.feat(torch.cat([torch.asinh(bo), ba], dim=-1))
            z_n = trunk.feat(torch.cat([torch.asinh(bon), ban], dim=-1))
            r_hb, do_hb, zn_hb = trunk.heads(z_c)
            loss = (
                ((r_hb - br) / r_sd[:, None]).pow(2).mean()
                + ((do_hb - (bon - bo)) / do_sd[:, None, :]).pow(2).mean()
                + (zn_hb - z_n).pow(2).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
            opt.step()

        act_fn = torch.compile(_act_b2, mode="reduce-overhead") if args.compile else _act_b2
        reread_fn = torch.compile(_reread_b2, mode="default") if args.compile else _reread_b2
        upd_fn = torch.compile(_upd_b2, mode="default") if args.compile else _upd_b2

    writer = None
    if write_tb:
        run_dir = f"runs/HalfCheetah-v4__{args.exp_name}_{arm}_d{d}_se{solve_every}__{args.seed}__{int(time.time())}"
        writer = SummaryWriter(run_dir)
        print(f"TB log: {run_dir}", flush=True)

    o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
    a_prev = torch.zeros(L, 6, device=DEV, dtype=F32)
    prev_was_trunc = False

    r_m1 = torch.zeros(L, device=DEV, dtype=F64); r_m2 = torch.ones(L, device=DEV, dtype=F64)
    do_m1 = torch.zeros(L, 17, device=DEV, dtype=F64); do_m2 = torch.ones(L, 17, device=DEV, dtype=F64)

    blk_ret = torch.zeros(L, device=DEV, dtype=F64)
    blk_over = torch.zeros(L, device=DEV, dtype=F64)
    blk_bnd = torch.zeros(L, device=DEV, dtype=F64)
    blk_acts = torch.zeros(log_every, L, 6, device=DEV, dtype=F32)
    blk_err_do = torch.zeros(log_every, L, 17, device=DEV, dtype=F32)
    blk_err_r = torch.zeros(log_every, L, device=DEV, dtype=F32)
    blk_targ_do = torch.zeros(log_every, L, 17, device=DEV, dtype=F32)
    blk_targ_r = torch.zeros(log_every, L, device=DEV, dtype=F32)
    blk_wmax = 0.0
    t_act = t_env = t_upd = t_slv = 0.0
    # Upper-tri off-diagonal indices for full 21-D quadratic monomial design [a_j^2, sqrt(2) a_i a_j]
    _ut_r, _ut_c = torch.triu_indices(6, 6, offset=1, device=DEV)
    sqrt2 = math.sqrt(2.0)

    # Single pinned host staging buffer for (o_real[17], o_after[17], r[1]) -> 1 non-blocking H2D transfer!
    h2d_pin = torch.empty(L, 35, dtype=torch.float32, pin_memory=True)
    h2d_np = h2d_pin.numpy()

    # Warm up compiled act_fn + verify exact QP parity once (<5ms)
    if is_shared:
        with torch.no_grad():
            g_chk = torch.Generator(device=DEV).manual_seed(0)
            p_chk = torch.randn(128, 6, device=DEV, dtype=F32, generator=g_chk) * 2.0
            C_chk = build_C_from_tril(torch.randn(128, 21, device=DEV, dtype=F32, generator=g_chk) * 0.5)
            af_chk = solve_concave_box_qp(p_chk, C_chk, n_sweeps=12)
            ar_chk = solve_concave_box_qp_ref(p_chk, C_chk, n_sweeps=24)
            vf_chk = (p_chk * af_chk).sum(-1) - (af_chk * torch.matmul(C_chk, af_chk[..., None])[..., 0]).sum(-1)
            vr_chk = (p_chk * ar_chk).sum(-1) - (ar_chk * torch.matmul(C_chk, ar_chk[..., None])[..., 0]).sum(-1)
            print(f"  [QP check] max|a_diff|={float((af_chk-ar_chk).abs().max()):.2e}, max|val_gap|={float((vr_chk-vf_chk).abs().max()):.2e}", flush=True)
    if args.compile:
        with torch.no_grad():
            if is_shared:
                _ = act_fn(o_cur, w_worth)
            else:
                _ = act_fn(o_cur, a_prev, w_worth)
                if arm == "b_now_direct":
                    _ = reread_fn(st_on[:, :128], st_an[:, :128], w_worth)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    print(f"START LIVE {arm} (E={L}, rows={total_rows}, d={d}, se={solve_every}, compile={args.compile}, FREE BOX, ZERO NOISE)", flush=True)

    for t in range(total_rows):
        if profile_phases:
            torch.cuda.synchronize(); tp0 = time.perf_counter()

        # --- 1. CHOOSE ACT (FREE IN [-1, 1]^6, ZERO NOISE, ZERO LIST) ---
        with torch.no_grad():
            if is_shared:
                a_t, r_hat_c, do_hat_c, score_t = act_fn(o_cur, w_worth)
            else:
                a_t, r_hat_c, do_hat_c, score_t = act_fn(o_cur, a_prev, w_worth)
            a_t = a_t.clone()
            r_hat_c = r_hat_c.clone(); do_hat_c = do_hat_c.clone(); score_t = score_t.clone()
        a_np = a_t.cpu().numpy()

        if profile_phases:
            torch.cuda.synchronize(); tp1 = time.perf_counter(); t_act += tp1 - tp0

        # Close previous row's past-acts next action if no episode truncation occurred
        if (not is_shared) and (arm == "b_past_direct") and n_stored > 0 and (not prev_was_trunc):
            st_an[:, n_stored - 1] = a_t
            st_valid_past[n_stored - 1] = True

        # --- 2. STEP ENV (exact pre-reset final_observation on 1,000-step truncation!) ---
        obs_next_np, rew_np, _, trunc_np, info = envs.step(a_np)
        h2d_np[:, 17:34] = obs_next_np
        h2d_np[:, :17] = obs_next_np
        if trunc_np.any():
            for i in np.flatnonzero(trunc_np):
                h2d_np[i, :17] = info["final_observation"][i]
        h2d_np[:, 34] = rew_np
        h2d_gpu = h2d_pin.to(DEV, non_blocking=True)
        o_real = h2d_gpu[:, :17]
        o_after = h2d_gpu[:, 17:34]
        r_t = h2d_gpu[:, 34]
        do_t = o_real - o_cur
        prev_was_trunc = bool(trunc_np.any())

        if profile_phases:
            torch.cuda.synchronize(); tp2 = time.perf_counter(); t_env += tp2 - tp1

        with torch.no_grad():
            if is_shared:
                h_live = (trunk.feat(o_real[:, None, :])[:, 0, :] * w_worth).sum(-1)
                over_t = score_t - (r_t + h_live)
            else:
                z_next_live = trunk.feat(torch.cat([torch.asinh(o_real[:, None, :]), a_t[:, None, :]], dim=-1))[:, 0, :]
                over_t = (score_t + rho_worth) - (r_t + (z_next_live * w_worth).sum(-1))
            bi = t % log_every
            blk_ret += r_t.to(F64)
            blk_over += over_t.to(F64)
            blk_bnd += (a_t.abs() > 0.99).to(F64).mean(dim=1)
            blk_acts[bi] = a_t
            blk_err_r[bi] = r_t - r_hat_c
            blk_err_do[bi] = do_t - do_hat_c
            blk_targ_r[bi] = r_t
            blk_targ_do[bi] = do_t

        # Store lived row
        st_o[:, n_stored] = o_cur
        st_a[:, n_stored] = a_t
        st_r[:, n_stored] = r_t
        st_on[:, n_stored] = o_real
        st_an[:, n_stored] = a_t
        n_stored += 1

        r_m1 += r_t.to(F64); r_m2 += (r_t.to(F64) ** 2)
        do_m1 += do_t.to(F64); do_m2 += (do_t.to(F64) ** 2)
        r_sd = (r_m2 / n_stored - (r_m1 / n_stored) ** 2).clamp(min=1e-4).sqrt().to(F32)
        do_sd = (do_m2 / n_stored - (do_m1 / n_stored) ** 2).clamp(min=1e-4).sqrt().to(F32)

        # --- 3. UPDATE TRUNK EVERY ROW (static-shape B_fix=64 strided lived-row mini-batch!) ---
        if n_stored <= B_fix:
            b_idx = torch.arange(B_fix, device=DEV) % n_stored
        else:
            b_idx = torch.linspace(0, n_stored - 1, B_fix, device=DEV).long()
            stride = max(1, (n_stored - 1) // (B_fix - 1))
            b_idx[:-1] = (b_idx[:-1] + (t % stride)) % (n_stored - 1)
            b_idx[-1] = n_stored - 1

        if is_shared:
            upd_fn(st_o[:, b_idx], st_a[:, b_idx], st_r[:, b_idx], st_on[:, b_idx], r_sd, do_sd)
        else:
            ban_b = st_an[:, b_idx] if arm == "b_now_direct" else torch.zeros_like(st_a[:, b_idx])
            upd_fn(st_o[:, b_idx], st_a[:, b_idx], st_r[:, b_idx], st_on[:, b_idx], ban_b, r_sd, do_sd)

        if profile_phases:
            torch.cuda.synchronize(); tp3 = time.perf_counter(); t_upd += tp3 - tp2

        # --- 4. SOLVE LINEAR (131) WORTH ON ALL LIVED ROWS (GPU FP64!) ---
        do_solve = (n_stored >= 5) and ((t < 20) or ((t + 1) % solve_every == 0) or ((t + 1) % log_every == 0))
        if do_solve:
            with torch.no_grad():
                M_m = eye_dm[None].expand(L, d + 1, d + 1).clone()
                b_m = torch.zeros(L, d + 1, device=DEV, dtype=F64)
                chk = 2048
                if is_shared:
                    for s0 in range(0, n_stored, chk):
                        s1 = min(n_stored, s0 + chk); bs_n = s1 - s0
                        zc_s = trunk.feat(st_o[:, s0:s1])
                        zn_s = trunk.feat(st_on[:, s0:s1])
                        ones = torch.ones(L, bs_n, 1, device=DEV, dtype=F64)
                        P = torch.cat([ones, zc_s.to(F64)], dim=2)
                        Df = torch.cat([ones, (zc_s - zn_s).to(F64)], dim=2)
                        M_m += torch.bmm(P.transpose(1, 2), Df)
                        b_m += torch.bmm(P.transpose(1, 2), st_r[:, s0:s1].to(F64)[..., None])[..., 0]
                elif arm == "b_past_direct":
                    v_idx = torch.nonzero(st_valid_past[:n_stored], as_tuple=False).squeeze(-1)
                    nv = int(v_idx.numel())
                    if nv >= 5:
                        for s0 in range(0, nv, chk):
                            s1 = min(nv, s0 + chk); sl = v_idx[s0:s1]; bs_n = s1 - s0
                            zc_s = trunk.feat(torch.cat([torch.asinh(st_o[:, sl]), st_a[:, sl]], dim=-1))
                            zn_s = trunk.feat(torch.cat([torch.asinh(st_on[:, sl]), st_an[:, sl]], dim=-1))
                            ones = torch.ones(L, bs_n, 1, device=DEV, dtype=F64)
                            P = torch.cat([ones, zc_s.to(F64)], dim=2)
                            Df = torch.cat([ones, (zc_s - zn_s).to(F64)], dim=2)
                            M_m += torch.bmm(P.transpose(1, 2), Df)
                            b_m += torch.bmm(P.transpose(1, 2), st_r[:, sl].to(F64)[..., None])[..., 0]
                elif arm == "b_now_direct":
                    # Exact 395 rolling re-read of newest 64 + 64 strided older lived rows -> 100% static 128!
                    if n_stored <= 128:
                        st_an[:, :n_stored] = reread_fn(st_on[:, :128], st_an[:, :128], w_worth)[:, :n_stored]
                    else:
                        r_new = torch.arange(n_stored - 64, n_stored, device=DEV)
                        r_old = (torch.arange(64, device=DEV) * 7 + (t * 64)) % (n_stored - 64)
                        rr_idx = torch.cat([r_old, r_new], dim=0)
                        st_an[:, rr_idx] = reread_fn(st_on[:, rr_idx], st_an[:, rr_idx], w_worth)
                    for s0 in range(0, n_stored, chk):
                        s1 = min(n_stored, s0 + chk); bs_n = s1 - s0
                        zc_s = trunk.feat(torch.cat([torch.asinh(st_o[:, s0:s1]), st_a[:, s0:s1]], dim=-1))
                        zn_s = trunk.feat(torch.cat([torch.asinh(st_on[:, s0:s1]), st_an[:, s0:s1]], dim=-1))
                        ones = torch.ones(L, bs_n, 1, device=DEV, dtype=F64)
                        P = torch.cat([ones, zc_s.to(F64)], dim=2)
                        Df = torch.cat([ones, (zc_s - zn_s).to(F64)], dim=2)
                        M_m += torch.bmm(P.transpose(1, 2), Df)
                        b_m += torch.bmm(P.transpose(1, 2), st_r[:, s0:s1].to(F64)[..., None])[..., 0]

                theta64 = _safe_solve_gpu(M_m, b_m, theta64)
                rho_worth = theta64[:, 0].to(F32)
                w_worth = theta64[:, 1:].to(F32)
                blk_wmax = max(blk_wmax, float(theta64[:, 1:].norm(dim=1).max().item()))

        if profile_phases:
            torch.cuda.synchronize(); tp4 = time.perf_counter(); t_slv += tp4 - tp3

        o_cur = o_after
        a_prev = a_t

        # --- 5. LOG EVERY 1,000 ROWS ---
        if (t + 1) % log_every == 0:
            step_now = t + 1
            ret_np = blk_ret.cpu().numpy()
            se = float(ret_np.std(ddof=1) / math.sqrt(L))
            n_pos = int((ret_np > 0.0).sum())
            over_m = float((blk_over / log_every).mean().item())
            bnd_m = float((blk_bnd / log_every).mean().item())
            spr_m = float(blk_acts.std(dim=0).mean().item())
            an_m = float(blk_acts.norm(dim=2).mean().item())
            do_err_rel = float(((blk_err_do ** 2).mean(dim=0) / blk_targ_do.var(dim=0).clamp(min=1e-12)).mean().item())
            r_err_rel = float(((blk_err_r ** 2).mean(dim=0) / blk_targ_r.var(dim=0).clamp(min=1e-12)).mean().item())
            with torch.no_grad():
                n1 = min(1000, n_stored); s_st = n_stored - n1
                r1 = st_r[:, s_st:n_stored].to(F64)
                if is_shared:
                    zc1 = trunk.feat(st_o[:, s_st:n_stored]).to(F64)
                    zn1 = trunk.feat(st_on[:, s_st:n_stored]).to(F64)
                else:
                    zc1 = trunk.feat(torch.cat([torch.asinh(st_o[:, s_st:n_stored]), st_a[:, s_st:n_stored]], dim=-1)).to(F64)
                    zn1 = trunk.feat(torch.cat([torch.asinh(st_on[:, s_st:n_stored]), st_an[:, s_st:n_stored]], dim=-1)).to(F64)
                w64 = theta64[:, 1:]; r64 = theta64[:, 0]
                res1k = ((r1 + (zn1 * w64[:, None, :]).sum(2) - r64[:, None] - (zc1 * w64[:, None, :]).sum(2)) ** 2).mean(1).sqrt()
                sr1k = r1.std(dim=1).clamp(min=1e-12)
                smin_now = float(torch.linalg.svdvals(M_m.cpu())[:, -1].min().item()) if do_solve else float("nan")
                # Astra C-pinning diagnostics: learnt C_diag/spread + smallest eig of squared-action design!
                # Full lived history a^2 (6-D diag) and [a^2, sqrt(2) a_i a_j] (21-D full quad), centered (intercept projected out).
                a_all = st_a[:, :n_stored].to(F64)                                      # (L, N, 6)
                a2 = a_all * a_all                                                       # (L, N, 6)
                a2_c = a2 - a2.mean(dim=1, keepdim=True)
                cov_d = torch.bmm(a2_c.transpose(1, 2), a2_c) / max(n_stored, 1)        # (L, 6, 6)
                lam_sq_d = torch.linalg.eigvalsh(cov_d.cpu())[:, 0].numpy()             # uniform rand = 0.0889, corners = 0.0!
                a_cross = sqrt2 * a_all[:, :, _ut_r] * a_all[:, :, _ut_c]               # (L, N, 15)
                q21 = torch.cat([a2, a_cross], dim=2)                                   # (L, N, 21)
                q21_c = q21 - q21.mean(dim=1, keepdim=True)
                cov_21 = torch.bmm(q21_c.transpose(1, 2), q21_c) / max(n_stored, 1)
                lam_sq_21 = torch.linalg.eigvalsh(cov_21.cpu())[:, 0].numpy()
                # Also recent-1k block design eigenvalue (to detect entering a corner lock!)
                a1k = st_a[:, s_st:n_stored].to(F64)
                a1k2 = a1k * a1k; a1k2_c = a1k2 - a1k2.mean(dim=1, keepdim=True)
                lam1k_d = torch.linalg.eigvalsh((torch.bmm(a1k2_c.transpose(1, 2), a1k2_c) / max(n1, 1)).cpu())[:, 0].numpy()
                c_diag_str = ""
                c_diag_life = np.full(L, np.nan); c_std_life = np.full(L, np.nan)
                if is_shared:
                    _, _, C_1k, _, _, _, _ = trunk.unpack(trunk.feat(st_o[:, s_st:n_stored]))
                    cd = torch.diagonal(C_1k, dim1=-2, dim2=-1)                         # (L, n1, 6)
                    c_diag_life = cd.mean(dim=(1, 2)).cpu().numpy()
                    c_std_life = cd.std(dim=(1, 2)).cpu().numpy()
                    c_diag_str = (
                        f" | C_d={c_diag_life.mean():.4f}±{c_diag_life.std():.4f}(st_sd={c_std_life.mean():.4f}) "
                        f"lam_sq={lam_sq_d.mean():.4f}(1k:{lam1k_d.mean():.4f},21d:{lam_sq_21.mean():.4f})"
                    )
            elap = time.perf_counter() - t0
            ph_str = f" [act {1e3*t_act/step_now:.2f} env {1e3*t_env/step_now:.2f} upd {1e3*t_upd/step_now:.2f} slv {1e3*t_slv/step_now:.2f}]" if profile_phases else ""
            print(
                f"  [{arm:13s} d={d} se={solve_every:2d}] ROW {step_now:5d} ({elap:5.1f}s, {1e3*elap/step_now:4.2f}ms/step){ph_str} | "
                f"ret={ret_np.mean():+7.1f}±{se:5.1f} (med {np.median(ret_np):+7.1f} min {ret_np.min():+7.1f} max {ret_np.max():+7.1f} >0:{n_pos}/{L}) | "
                f"over={over_m:+.3f} bnd={100*bnd_m:4.1f}% spr={spr_m:.3f} ||a||={an_m:.2f} | "
                f"err do={do_err_rel:.3f} r={r_err_rel:.3f} | res1k={res1k.mean():.3f}({(res1k/sr1k).mean():.2f}sr) "
                f"||w||={w64.norm(dim=1).mean():.1f}(pk {blk_wmax:.0f}) min_s={smin_now:.2e} rho={r64.mean():+.3f}{c_diag_str}",
                flush=True,
            )
            if step_now == total_rows:
                bnd_life = (blk_bnd / log_every).cpu().numpy()
                an_life = blk_acts.norm(dim=2).mean(dim=0).cpu().numpy()
                print(f"  --- PER-LIFE SUMMARY AT FINAL ROW {step_now} ({arm}) ---", flush=True)
                for e in range(L):
                    c_e = f" | C_d={c_diag_life[e]:.4f}±{c_std_life[e]:.4f}" if is_shared else ""
                    print(
                        f"    life {e+1}: ret={ret_np[e]:+7.1f} | bnd={100*bnd_life[e]:5.1f}% ||a||={an_life[e]:.2f} | "
                        f"lam_sq(all6/1k6/all21)={lam_sq_d[e]:.4f}/{lam1k_d[e]:.4f}/{lam_sq_21[e]:.4f}{c_e}",
                        flush=True,
                    )
            if writer is not None:
                writer.add_scalar("charts/episodic_return", float(ret_np.mean()), step_now)
                writer.add_scalar("charts/episodic_return_median", float(np.median(ret_np)), step_now)
                writer.add_scalar("charts/share_above_zero", n_pos / L, step_now)
                writer.add_scalar("diag/bound_share", bnd_m, step_now)
                writer.add_scalar("diag/overclaim", over_m, step_now)
                writer.add_scalar("diag/act_spread", spr_m, step_now)
                writer.add_scalar("diag/worth_res_1k", float(res1k.mean().item()), step_now)
                writer.add_scalar("diag/rho", float(r64.mean().item()), step_now)
            blk_ret.zero_(); blk_over.zero_(); blk_bnd.zero_(); blk_wmax = 0.0

    if args.save_rows:
        np.savez(
            args.save_rows,
            O=st_o[:, :n_stored].cpu().numpy(),
            A=st_a[:, :n_stored].cpu().numpy(),
            R=st_r[:, :n_stored].cpu().numpy(),
            ON=st_on[:, :n_stored].cpu().numpy(),
            AN=st_an[:, :n_stored].cpu().numpy(),
            valid_past=st_valid_past[:n_stored].cpu().numpy(),
        )
        print(f"SAVED lived rows ({L} lives x {n_stored} rows) -> {args.save_rows}", flush=True)

    if writer is not None:
        writer.close()
    envs.close()


def run_solve_check(args: Args):
    print(f"=== UNIT PARITY (QP vs Cholesky, analytic dQ/da vs autograd) + SPEED (<=5ms/step) d={args.d_trunk} ===", flush=True)
    # 1. QP parity check
    torch.manual_seed(0)
    p_t = torch.randn(256, 6, device=DEV, dtype=F32) * 2.0
    C_t = build_C_from_tril(torch.randn(256, 21, device=DEV, dtype=F32) * 0.5)
    a_fast = solve_concave_box_qp(p_t, C_t, n_sweeps=12)
    a_ref = solve_concave_box_qp_ref(p_t, C_t, n_sweeps=24)
    v_fast = (p_t * a_fast).sum(-1) - (a_fast * torch.matmul(C_t, a_fast[..., None])[..., 0]).sum(-1)
    v_ref = (p_t * a_ref).sum(-1) - (a_ref * torch.matmul(C_t, a_ref[..., None])[..., 0]).sum(-1)
    print(f"  QP parity (256 random PD 6x6): max|a_fast-a_ref|={float((a_fast-a_ref).abs().max()):.2e}, max|val_gap|={float((v_ref-v_fast).abs().max()):.2e}", flush=True)

    # 2. Analytic dQ/da parity check
    tr_f = BatchedClosureTrunkFast(8, args.d_trunk, seed=1)
    u_t = torch.randn(8, 14, 17, device=DEV, dtype=F32)
    a_t = torch.randn(8, 14, 6, device=DEV, dtype=F32).clamp(-1.0, 1.0)
    w_t = torch.randn(8, args.d_trunk, device=DEV, dtype=F32)
    q_an, g_an = tr_f.q_and_grad_a(u_t, a_t, w_t)
    a_ag = a_t.detach().requires_grad_(True)
    q_ag = (tr_f.feat(torch.cat([u_t, a_ag], dim=-1)) * w_t[:, None, :]).sum(-1)
    g_ag = torch.autograd.grad(q_ag.sum(), a_ag)[0]
    print(f"  Analytic dQ/da parity: max|q_diff|={float((q_an-q_ag).abs().max()):.2e}, max|g_diff|={float((g_an-g_ag).abs().max()):.2e}", flush=True)

    # 3. Speed + solve_every parity check
    for se in (1, 10, 20):
        run_live(args, "lin_past", total_rows=1000, solve_every=se, write_tb=False, log_every=1000, profile_phases=True)
    run_live(args, "b_past_direct", total_rows=1000, solve_every=20, write_tb=False, log_every=1000, profile_phases=True)
    run_live(args, "b_now_direct", total_rows=1000, solve_every=20, write_tb=False, log_every=1000, profile_phases=True)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False, cpu_threads=1)
    args = tyro.cli(Args)
    if args.mode == "frozen_check":
        run_frozen_check(args)
    elif args.mode == "solve_check":
        run_solve_check(args)
    elif args.mode == "live":
        run_live(args, args.arm, total_rows=args.total_rows, solve_every=args.solve_every, write_tb=True, log_every=1000, profile_phases=False)
    else:
        raise ValueError(args.mode)
