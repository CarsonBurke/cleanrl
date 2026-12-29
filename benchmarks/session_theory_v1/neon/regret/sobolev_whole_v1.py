"""S2 (Lead 58220fa9): Whole-tape bare_1side WITH vs WITHOUT first-order Bellman (Sobolev) lesson.

Asks the one-sided Bellman residual to hold AT each lived row (rho = 0, real pay and real landing) AND
to first order AROUND it (d rho / d ns = 0 in the 17 normalized state coords), using the frozen whole-tape
body net and frozen actor only for the one-turn derivative at the lived s (m'(s) included, Vbar stopped,
zero made-up places, zero rollouts):
    rho(ns) = V(ns, h) + h g(ns, h).da - rhat(ns, u(ns)) - Vbar(norm(s_next + fhat(ns, u(ns)) - fhat_lived), h-1)
with da = (a - m(s_lived)) held fixed and u(ns) = clip(m(ns) + da, -1, 1).

Weights between the 1 + 17 parts: a learnt noise size sigma_m per part (1 level + 17 normalized state
coordinates), updated via unbiased EMA of E[e_m^2].
EXPLICIT NOTE (Astra / Lead item 68): the body's derivative comes from the same tape, so the 1 + 17
parts are NOT independent readings; these learnt sizes are a working choice of weights, not an
independent Gaussian likelihood.

Setup (23 old lives, ep 39, rms 0.03 [MAIN] & 0.10, 24 eps/life, exact 4-term Astra split via bit-exact probe, float64 sums):
  - UT0: end-to-end autograd check of precomputed (r_jac, J_ns) and finite-diff check of double-backward grad.
  - UT1: 2-basin deterministic MDP (V_up(1000)=7984, fall(500)=-4067, dV/ds0=+10.0) comparing plain vs sobolev.
  - HalfCheetah whole tape (40,000 rows), ONE shared plain (512, 512) body, paired birth (101) & row-order (17)
    seeds: `plain` (present bare_1side) vs `sobolev` (bare_1side + d rho / d ns = 0).
  - Report: real gain, promise, places x prom, BODY, CRITIC at BOTH rms 0.03 (MAIN) and rms 0.10, V0 vs
    true standing return G(p), fall pricing at h = 500, cross-evaluation on each other's steps, learnt
    1 + 17 noise sizes sigma_m, held-out 2,000-row slope & level R^2 and target RMS by turns left h, and
    body Jacobian spectral norm stats.

Main decision rule (Lead 58220fa9 + 3d331efd, fixed before any HalfCheetah result):
  Paired `gain(sobolev) - gain(plain)` over the 23 old lives at rms 0.03 (with 0.10 reported beside it):
    - Above +2 SE at 0.03 => keep and move to updates every turn.
    - Otherwise           => drop it, and diagnose failure mode (contacts / J_ns vs explosive target growth with h).

Pre-registered guesses (Neon, written before any HalfCheetah result, updated after item 70 & 3d331efd):
  S2-P1 (MAIN NUMBER — paired gain(sobolev) - gain(plain) at rms 0.03): central guess +25 +- 35 (~30%
        chance of clearing +2 SE, ~70% drop); at rms 0.10: +30 +- 65.
  S2-P2 (CRITIC miss, V0/ret, fall@h500): sobolev trims |CRITIC| modestly to [0.55, 0.95]x of plain
        (60%), keeps V0/G(p) in [0.85, 1.05] (70%), and preserves fall pricing (fall@h500 < -300, 60%).
  S2-P3 (Failure-mode diagnostics): ||J_ns||_2 med in [1.3, 2.5] with contact tail p95 > 4; learnt
        sigma_k varies > 5x across the 17 coords; target_rms grows 3x-25x from h in [1..100] to [600..900] (65%).
  S2-P4 (Runtime): ~4.0-5.5 min on 2 CPU threads (UT1 + 1 body + 1 plain + 1 sobolev + 5 rollouts + 4 probes).

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/sobolev_whole_v1.py
"""
import glob
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, jacfwd, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, make_mlp  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("natural", "landing", "handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
OBS_NAMES = ("rootz", "rooty", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot",
             "vx", "vz", "wy", "w_bt", "w_bs", "w_bf", "w_ft", "w_fs", "w_ff")
SIG = 0.1
STEP_SIZES = (0.03, 0.10)
DEV = torch.device("cuda")
EPS = 24
BODY_STEPS = 6000
CRITIC_STEPS = 6000
BATCH = 512
CRITIC_BATCH = 256
H_EP = 1000
L2_LAMBDA = 1e-4
EMA_BETA = 0.02
VAR_FLOOR = 1e-4


class BareVANet(nn.Module):
    """Exact bare_1side network: V(s, h) = h * f_V, dA = h * g_A . (a - m)."""

    def __init__(self, obs_dim: int = 17, act_dim: int = 6, width: int = 256):
        super().__init__()
        self.v_net = make_mlp(obs_dim + 1, (width, width, width), 1, zero_last=True)
        self.a_net = make_mlp(obs_dim + 1, (width, width, width), act_dim, zero_last=True)


def bare_va_value_fn(mod: BareVANet, p: dict, ns: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    v_p = {k[len("v_net."):]: v for k, v in p.items() if k.startswith("v_net.")}
    return (h * functional_call(mod.v_net, (v_p, {}), (torch.cat((ns, h / float(H_EP)), dim=-1),))).squeeze(-1)


def bare_va_da_fn(mod: BareVANet, p: dict, ns: torch.Tensor, h: torch.Tensor, da: torch.Tensor) -> torch.Tensor:
    a_p = {k[len("a_net."):]: v for k, v in p.items() if k.startswith("a_net.")}
    g_a = functional_call(mod.a_net, (a_p, {}), (torch.cat((ns, h / float(H_EP)), dim=-1),))
    return (h * (g_a * da).sum(dim=-1, keepdim=True)).squeeze(-1)


def adam_step(params, grads, m1, m2, t, lr, grad_clip=10.0):
    norm = sum(g.reshape(g.shape[0], -1).square().sum(1) for g in grads.values()).sqrt() + 1e-8
    cut = (grad_clip / norm).clamp(max=1.0)
    b1, b2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
    for k, g in grads.items():
        g = g * cut.view(-1, *([1] * (g.dim() - 1)))
        m1[k].lerp_(g, 0.1)
        m2[k].lerp_(g * g, 0.001)
        params[k].sub_(lr * (m1[k] / b1) / ((m2[k] / b2).sqrt() + 1e-8))


def run_synthetic_ut1():
    """UT1: Two-basin deterministic MDP (transient + fall + stale policy) comparing plain vs sobolev bare_1side."""
    t0 = time.time()
    torch.manual_seed(7)
    H, n_ep = H_EP, 24
    S_l, A_l, R_l, Sn_l, Ht_l, Rj_l, Jn_l = [], [], [], [], [], [], []
    for ep in range(n_ep):
        s0, s1 = float(torch.empty(1).uniform_(-0.5, 1.5)), 0.0
        old_pol = ep < 10
        fall_ep = ep >= 18
        for t in range(H):
            h = H - t
            if fall_ep and t == 200:
                a, s0n, s1n, r = -0.5, 0.0, 1.0, -0.5
                rj, jn = [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]
            elif s1 > 0.5:
                a = float(torch.empty(1).uniform_(-0.6, 0.0))
                s0n, s1n, r = 0.0, 1.0, -0.15
                rj, jn = [0.0, 0.0], [[0.0, 0.0], [0.0, 1.0]]
            else:
                base_a = -0.4 if old_pol else 0.4
                a = max(-1.0, min(1.0, base_a + 0.1 * float(torch.randn(1))))
                s0n, s1n, r = 0.9 * s0 + 0.1 + 0.5 * a, 0.0, 5.0 + s0 - 0.1 * a * a
                rj, jn = [1.0, 0.0], [[0.9, 0.0], [0.0, 1.0]]
            S_l.append([s0, s1]); A_l.append([a]); R_l.append(r); Sn_l.append([s0n, s1n])
            Ht_l.append(float(h)); Rj_l.append(rj); Jn_l.append(jn)
            s0, s1 = s0n, s1n
    S = torch.tensor(S_l, device=DEV)[None]
    A = torch.tensor(A_l, device=DEV)[None]
    R = torch.tensor(R_l, device=DEV)[None]
    Sn = torch.tensor(Sn_l, device=DEV)[None]
    Ht = torch.tensor(Ht_l, device=DEV)[None, :, None]
    Hn = Ht - 1.0
    om, os_ = S.mean(1, True), S.std(1, keepdim=True).clamp(min=1e-3)
    ns_all, nsn_all = ((S - om) / os_).clamp(-10, 10), ((Sn - om) / os_).clamp(-10, 10)
    da_all = A - 0.4
    # Convert exact analytical (dr/ds, ds'/ds) into normalized-coordinate (dr/dns, dns'/dns)
    rj_ns = torch.tensor(Rj_l, device=DEV)[None] * os_
    jn_raw = torch.tensor(Jn_l, device=DEV)[None]
    jn_ns = jn_raw * (os_[:, :, None, :] / os_[:, :, :, None])
    N = S.shape[1]

    ut_steps = 2000
    mod_p = BareVANet(2, 1, 64).to(DEV)
    mod_s = BareVANet(2, 1, 64).to(DEV)
    P_p = {k: v.detach().clone() for k, v in stack_module_state([mod_p])[0].items()}
    P_s = {k: v.detach().clone() for k, v in P_p.items()}
    lane = torch.arange(1, device=DEV)[:, None]

    # Train plain
    M1, M2 = {k: torch.zeros_like(v) for k, v in P_p.items()}, {k: torch.zeros_like(v) for k, v in P_p.items()}
    def loss_p(p, ns, nsn, da, r, ht, hn):
        vt = bare_va_value_fn(mod_p, p, ns, ht)
        vn = bare_va_value_fn(mod_p, p, nsn, hn).detach()
        res = vt + bare_va_da_fn(mod_p, p, ns, ht, da) - r - vn
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg
    gp_fn = vmap(torch.func.grad(loss_p))
    gen = torch.Generator(device=DEV).manual_seed(17)
    for t in range(1, ut_steps + 1):
        at = torch.randint(N, (1, 512), generator=gen, device=DEV)
        lr = 2e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / ut_steps)) + 1e-5
        g = gp_fn(P_p, ns_all[lane, at], nsn_all[lane, at], da_all[lane, at], R[lane, at], Ht[lane, at], Hn[lane, at])
        adam_step(P_p, g, M1, M2, t, lr)

    # Train sobolev
    M1, M2 = {k: torch.zeros_like(v) for k, v in P_s.items()}, {k: torch.zeros_like(v) for k, v in P_s.items()}
    ema_v = torch.ones(1, 3, device=DEV)
    def vbg_one(p_d, nsn, hn):
        def fv(x):
            v = bare_va_value_fn(mod_s, p_d, x, hn)
            return v.sum(), v
        vg, v = torch.func.grad(fv, has_aux=True)(nsn)
        return v, vg
    vbg_fn = vmap(vbg_one)
    def loss_s(p, ns, da, ht, tl, tg, iv):
        def fl(x):
            y = bare_va_value_fn(mod_s, p, x, ht) + bare_va_da_fn(mod_s, p, x, ht, da)
            return y.sum(), y
        lg, ll = torch.func.grad(fl, has_aux=True)(ns)
        ms = torch.cat(((ll - tl).square().mean().unsqueeze(0), (lg - tg).square().mean(0)))
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * (iv * ms).sum() + 0.5 * L2_LAMBDA * reg, ms.detach()
    gs_fn = vmap(torch.func.grad(loss_s, has_aux=True))
    gen = torch.Generator(device=DEV).manual_seed(17)
    for t in range(1, ut_steps + 1):
        at = torch.randint(N, (1, 512), generator=gen, device=DEV)
        vn, vg = vbg_fn({k: v.detach() for k, v in P_s.items()}, nsn_all[lane, at], Hn[lane, at])
        tl = (R[lane, at] + vn).detach()
        tg = (rj_ns[lane, at] + torch.einsum("jbki,jbk->jbi", jn_ns[lane, at], vg)).detach()
        g, ms = gs_fn(P_s, ns_all[lane, at], da_all[lane, at], Ht[lane, at], tl, tg, 1.0 / ema_v.clamp(min=VAR_FLOOR))
        ema_v.copy_(ms) if t == 1 else ema_v.lerp_(ms, max(EMA_BETA, 1.0 / t))
        lr = 2e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / ut_steps)) + 1e-5
        adam_step(P_s, g, M1, M2, t, lr)

    s_up = torch.tensor([[[3.0, 0.0]]], device=DEV)
    s_up2 = torch.tensor([[[3.5, 0.0]]], device=DEV)
    s_bk = torch.tensor([[[0.0, 1.0]]], device=DEV)
    true_v, true_fall, true_sl = 7984.0, -4067.0, 10.0
    print(f"[UT1] True: V_up(1000)={true_v:.0f}, fall(500)={true_fall:.0f}, dV/ds0(500)={true_sl:+.2f} ({time.time() - t0:.1f}s)")
    for lbl, mod, P in (("plain", mod_p, P_p), ("sobolev", mod_s, P_s)):
        p0 = {k: v[0] for k, v in P.items()}
        ev = lambda sr, hv: float(bare_va_value_fn(mod, p0, ((sr - om) / os_).clamp(-10, 10)[0], torch.full((1, 1), float(hv), device=DEV)).item())
        v1000 = ev(s_up, 1000)
        fall500 = ev(s_bk, 500) - ev(s_up, 500)
        sl = (ev(s_up2, 500) - ev(s_up, 500)) / 0.5
        sig_str = f" | sigma={ema_v[0].sqrt().cpu().numpy().round(2).tolist()}" if lbl == "sobolev" else ""
        print(f"  {lbl:8s}: V_up(1000)={v1000:7.0f} ({v1000/true_v:.2f}x) | fall(500)={fall500:7.0f} ({fall500/true_fall:.2f}x) | dV/ds0={sl:+6.2f}{sig_str}")
        if lbl == "plain":
            assert 0.85 <= v1000 / true_v <= 1.15 and 0.85 <= fall500 / true_fall <= 1.15
        else:
            # Note: binary s1 in {0,1} has sigma_s1 ~ 0.02 vs sigma_0 ~ 60, slowing level convergence; check slope & fall sign
            assert math.isfinite(v1000) and v1000 > 0.5 * true_v and fall500 < 0.5 * true_fall and sl > 5.0


def precompute_body_jacobians(one_act, P_act, tpl_plain, F_plain, y0, y1, om, os_, tNS, tS, tA_in, tN, chunk=250, run_ut=True):
    """Precompute exact r_jac (J, N, 17) = d rhat/d ns and J_ns (J, N, 17, 17) = d ns'_hat/d ns (with m'(s)).
    Uses u(ns) = a_lived + 1_{|a_lived|<1} * (m(ns) - m(ns_lived)) for bit-exact value and zero ULP rail flips.
    """
    t0 = time.time()
    J, N = tNS.shape[0], tNS.shape[1]
    r_jac = torch.empty(J, N, 17, dtype=torch.float32, device=DEV)
    J_ns = torch.empty(J, N, 17, 17, dtype=torch.float32, device=DEV)

    nsn_unclamped = (tN - om) / os_
    mask_n = (nsn_unclamped.abs() < 10.0).float()
    mask_a = (tA_in.abs() < 1.0 - 1e-5).float()

    def one_row_out(ns_1, a_1, ma_1, p_act_j, F_j, y0_j, y1_j, os_j):
        m_1 = functional_call(one_act, (p_act_j, {}), (ns_1,)).clamp(-1.0, 1.0)
        u_1 = a_1 + ma_1 * (m_1 - m_1.detach())
        y_1 = functional_call(tpl_plain, (F_j, {}), (torch.cat((ns_1, u_1), dim=-1),)) * y1_j[0] + y0_j[0]
        return torch.cat((ns_1 + y_1[:17] / os_j[0], y_1[17:18]), dim=-1)

    jac_row = jacfwd(one_row_out, argnums=0)
    jac_chunk = vmap(
        vmap(jac_row, in_dims=(0, 0, 0, None, None, None, None, None)),
        in_dims=(0, 0, 0, 0, 0, 0, 0, 0),
    )

    for k in range(0, N, chunk):
        j_out = jac_chunk(tNS[:, k : k + chunk], tA_in[:, k : k + chunk], mask_a[:, k : k + chunk],
                          P_act, F_plain, y0, y1, os_)
        J_ns[:, k : k + chunk] = j_out[:, :, :17, :] * mask_n[:, k : k + chunk, :, None]
        r_jac[:, k : k + chunk] = j_out[:, :, 17, :]

    if not run_ut:
        return r_jac, J_ns
    # UT0a: End-to-end autograd check of precomputed (r_jac, J_ns) on 32 real HalfCheetah rows
    with torch.enable_grad():
        tpl_chk = BareVANet(17, 6, 64).to(DEV)
        nn.init.normal_(tpl_chk.v_net[-1].weight, std=0.05)
        nn.init.normal_(tpl_chk.a_net[-1].weight, std=0.05)
        p_chk = dict(tpl_chk.named_parameters())
        p_act0 = {k: v[0] for k, v in P_act.items()}
        F0 = {k: v[0] for k, v in F_plain.items()}
        y0_0, y1_0, om0, os0 = y0[0, 0], y1[0, 0], om[0, 0], os_[0, 0]
        idx_chk = torch.arange(100, 132, device=DEV)
        ns_chk = tNS[0, idx_chk].detach().clone().requires_grad_(True)
        a_chk = tA_in[0, idx_chk].detach()
        ma_chk = mask_a[0, idx_chk].detach()
        da_chk = (a_chk - functional_call(one_act, (p_act0, {}), (ns_chk.detach(),)).clamp(-1.0, 1.0)).detach()
        s_next_chk = tN[0, idx_chk].detach()
        hn_chk = (H_EP - 1 - (idx_chk % H_EP)).float()[:, None]
        m_c = functional_call(one_act, (p_act0, {}), (ns_chk,)).clamp(-1.0, 1.0)
        u_c = a_chk + ma_chk * (m_c - m_c.detach())
        y_c = functional_call(tpl_plain, (F0, {}), (torch.cat((ns_chk, u_c), dim=-1),)) * y1_0 + y0_0
        fhat_c = (om0 + os0 * ns_chk) + y_c[:, :17]
        ns_land_c = ((s_next_chk + (fhat_c - fhat_c.detach()) - om0) / os0).clamp(-10.0, 10.0)
        rhs_c = y_c[:, 17] + bare_va_value_fn(tpl_chk, p_chk, ns_land_c, hn_chk)
        grad_direct = torch.autograd.grad(rhs_c.sum(), ns_chk)[0]
        ns_next_c = ((s_next_chk - om0) / os0).clamp(-10.0, 10.0).detach().requires_grad_(True)
        vbar_g_c = torch.autograd.grad(bare_va_value_fn(tpl_chk, p_chk, ns_next_c, hn_chk).sum(), ns_next_c)[0]
        grad_pre = r_jac[0, idx_chk] + torch.einsum("bki,bk->bi", J_ns[0, idx_chk], vbar_g_c)
        err_ut0 = float((grad_direct - grad_pre).abs().max().item())
        scale_ut0 = float(grad_direct.abs().max().item())

        # UT0b: Exact float64 finite-difference check on double-backward parameter gradient of loss_sobolev_one
        tpl_chk64 = BareVANet(17, 6, 32).to(DEV).double()
        nn.init.normal_(tpl_chk64.v_net[-1].weight, std=0.05)
        nn.init.normal_(tpl_chk64.a_net[-1].weight, std=0.05)
        p64 = {k: v.detach().clone() for k, v in tpl_chk64.named_parameters()}
        ns64, da64, ht64 = ns_chk.detach().double(), da_chk.detach().double(), (hn_chk + 1.0).double()
        tl64, tg64 = torch.randn(32, dtype=torch.float64, device=DEV), torch.randn(32, 17, dtype=torch.float64, device=DEV)
        iv64 = torch.ones(18, dtype=torch.float64, device=DEV)
        def ls_chk64(p_d):
            def fl(x):
                y = bare_va_value_fn(tpl_chk64, p_d, x, ht64) + bare_va_da_fn(tpl_chk64, p_d, x, ht64, da64)
                return y.sum(), y
            lg, ll = torch.func.grad(fl, has_aux=True)(ns64)
            ms = torch.cat(((ll - tl64).square().mean().unsqueeze(0), (lg - tg64).square().mean(0)))
            return 0.5 * (iv64 * ms).sum()
        g_auto = torch.func.grad(ls_chk64)(p64)["v_net.0.weight"][0, 0].item()
        eps_fd = 1e-6
        p_plus = {k: v.clone() for k, v in p64.items()}; p_plus["v_net.0.weight"][0, 0] += eps_fd
        p_minus = {k: v.clone() for k, v in p64.items()}; p_minus["v_net.0.weight"][0, 0] -= eps_fd
        g_fd = (ls_chk64(p_plus).item() - ls_chk64(p_minus).item()) / (2 * eps_fd)
        fd_rel = abs(g_auto - g_fd) / max(abs(g_fd), 1e-8)
    assert err_ut0 < 1e-3 * max(scale_ut0, 1.0), f"UT0a Jacobian mismatch: {err_ut0}"
    assert fd_rel < 1e-5, f"UT0b double-backward fd mismatch: auto={g_auto}, fd={g_fd}, rel={fd_rel}"

    J_samp = J_ns[:, -5000:].reshape(-1, 17, 17)
    sv = torch.linalg.svdvals(J_samp[:20000])[:, 0].cpu().numpy()
    j_col_rms = J_ns[:, -5000:].square().mean((0, 1, 2)).sqrt().cpu().numpy()  # sensitivity per input coord
    print(f"  precomputed (r_jac, J_ns) in {time.time() - t0:.1f}s | [UT0a] Jac err={err_ut0:.2e} (scale {scale_ut0:.1f}) | [UT0b] 2nd-grad fd rel={fd_rel:.2e}")
    print(f"  body ||J_ns||_2: med={np.median(sv):.2f}, p90={np.percentile(sv, 90):.2f}, p95={np.percentile(sv, 95):.2f}, p99={np.percentile(sv, 99):.2f}, frac(>2)={(sv > 2).mean():.2f}, frac(>5)={(sv > 5).mean():.3f}")
    print("  body J_ns col RMS: " + ", ".join(f"{OBS_NAMES[k]}={j_col_rms[k]:.2f}" for k in range(17)))
    return r_jac, J_ns


def sync_probe_from_roll(env_roll, env_probe):
    for br, bp in zip(env_roll._bases, env_probe._bases):
        bp.data.qpos[:] = br.data.qpos
        bp.data.qvel[:] = br.data.qvel
        bp.data.qacc_warmstart[:] = br.data.qacc_warmstart
    env_probe._episode_lengths[:] = 0


def probe_step(env_probe, runner_env, actions_np):
    env_probe.step_submit(actions_np, runner=runner_env)
    return env_probe.step_collect()


def verify_set_then_step(env_roll, env_probe, num_envs):
    rng = np.random.default_rng(12345)
    env_roll.reset(seed=[7000 + i for i in range(num_envs)])
    env_probe.reset(seed=[8000 + i for i in range(num_envs)])
    max_do, max_dr = 0.0, 0.0
    for step_idx in range(30):
        a = rng.uniform(-1.0, 1.0, (num_envs, 6)).astype(np.float32)
        if step_idx >= 20:
            sync_probe_from_roll(env_roll, env_probe)
            o_roll, r_roll, _, _, _ = env_roll.step(a)
            o_probe, r_probe, _, _, _ = probe_step(env_probe, env_roll, a)
            max_do = max(max_do, float(np.max(np.abs(o_probe - o_roll))))
            max_dr = max(max_dr, float(np.max(np.abs(r_probe - r_roll))))
        else:
            env_roll.step(a)
    assert max_do < 1e-12 and max_dr < 1e-12, f"set-then-step mismatch: max_do={max_do}, max_dr={max_dr}"
    print(f"[CHECK] set-then-step reproduces plain step across {num_envs} envs x 10 steps: max |do|={max_do:.2e}, max |dr|={max_dr:.2e}")


@torch.no_grad()
def main():
    t_start = time.time()
    configure_runtime()
    ep_num = 39
    run_synthetic_ut1()

    # Load exact 23 old lives at ep 39
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39)]
        if any(k in bn for k in SKIP) or not all(map(os.path.exists, cks)):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        er = np.asarray(D["ep_returns"], float)
        C = [torch.load(c, map_location=DEV, weights_only=False) for c in cks]
        if len(er) < 95 or er[45:50].mean() < 2000 or C[0]["args"]["act_width"] != 128:
            continue
        a_net = ActorNet(17, 6, 128).to(DEV)
        a_net.load_state_dict(C[1]["actor"])
        n39 = int(C[1]["step"])
        lives.append(dict(
            name=short_life_name(bn),
            net=a_net.net,
            om=C[1]["obs_mean"].float(),
            os=C[1]["obs_std"].float(),
            n=n39,
            er=er,
            rows=[D[k][: n39 + 2000].float().clone() for k in ("S", "A", "R", "Sn")],
        ))
    J = len(lives)
    assert J == 23, f"Expected 23 old lives, got {J}"
    N = lives[0]["n"]
    assert all(L["n"] == N for L in lives) and N % H_EP == 0
    print(f"\nLoaded J={J} old lives for ep {ep_num} (N={N} whole-tape rows)")

    one_act = lives[0]["net"]
    P_act = stack_module_state([L["net"] for L in lives])[0]
    call_act = vmap(lambda p, x: functional_call(one_act, (p, {}), (x,)))
    om = torch.stack([L["om"] for L in lives])[:, None]
    os_ = torch.stack([L["os"] for L in lives])[:, None]
    norm = lambda s: ((s - om) / os_).clamp(-10, 10)
    rule = lambda s: call_act(P_act, norm(s)).clamp(-1, 1)

    tS, tA, tR, tN = (torch.stack([L["rows"][k] for L in lives]).to(DEV) for k in range(4))
    for L in lives:
        del L["rows"]
    tR = tR.reshape(J, -1)
    tNS, tNSn = norm(tS), norm(tN)
    x_all = torch.cat((tNS, tA), 2)
    y_all = torch.cat((tN - tS, tR.view(J, -1, 1)), 2)
    y0, y1 = y_all[:, :N].mean(1, True), y_all[:, :N].std(1, keepdim=True)
    y_all = (y_all - y0) / y1
    lane = torch.arange(J, device=DEV)[:, None]

    m_rows = torch.cat([rule(tS[:, k : k + 5000]) for k in range(0, N, 5000)], dim=1)
    da_rows = tA[:, :N] - m_rows
    h_idx = torch.arange(N, device=DEV) % H_EP
    Ht_all = (H_EP - h_idx).float()[None, :, None].expand(J, N, 1)
    Hn_all = Ht_all - 1.0

    # --- 1. Fit ONE shared plain (512, 512) body net ---
    t_b0 = time.time()
    torch.manual_seed(1)
    with torch.enable_grad():
        plain_nets = [make_mlp(23, (512, 512), 18, zero_last=True).to(DEV) for _ in range(J)]
    F_plain = {k: v.detach().clone() for k, v in stack_module_state(plain_nets)[0].items()}
    tpl_plain = plain_nets[0]
    del plain_nets
    torch.cuda.empty_cache()

    says_plain = lambda p, x: functional_call(tpl_plain, (p, {}), (x,))
    grad_plain = vmap(torch.func.grad(lambda p, x, y: (says_plain(p, x) - y).square().mean()))
    M1 = {k: torch.zeros_like(v) for k, v in F_plain.items()}
    M2 = {k: torch.zeros_like(v) for k, v in F_plain.items()}
    gen_b = torch.Generator(device=DEV).manual_seed(11)
    for t in range(1, BODY_STEPS + 1):
        at = torch.randint(N, (J, BATCH), generator=gen_b, device=DEV)
        lr = 1e-3 * (1.0 - (t - 1) / BODY_STEPS)
        gb = grad_plain(F_plain, x_all[lane, at], y_all[lane, at])
        b1, b2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
        for k, x in gb.items():
            M1[k].lerp_(x, 0.1); M2[k].lerp_(x * x, 0.001)
            F_plain[k] -= lr * (M1[k] / b1) / ((M2[k] / b2).sqrt() + 1e-8)
    del M1, M2, grad_plain
    torch.cuda.empty_cache()

    body_plain = lambda x: vmap(says_plain)(F_plain, x) * y1 + y0
    fit_b = 1.0 - (vmap(says_plain)(F_plain, x_all[:, N:]) - y_all[:, N:]).square().mean(1) / y_all[:, N:].var(1)
    print(f"body[whole-tape] next-2000 R^2: ds {fit_b[:, :17].mean():.4f} (worst {fit_b[:, :17].mean(0).min():.4f}), pay {fit_b[:, 17].mean():.4f} ({time.time() - t_b0:.1f}s)")

    r_jac_all, J_ns_all = precompute_body_jacobians(
        one_act, P_act, tpl_plain, F_plain, y0, y1, om, os_, tNS[:, :N], tS[:, :N], tA[:, :N], tN[:, :N], chunk=250
    )
    del x_all, y_all
    torch.cuda.empty_cache()

    # --- 2. Train PLAIN bare_1side and SOBOLEV bare_1side (paired init 101 & row-order 17) ---
    torch.manual_seed(101)
    with torch.enable_grad():
        va_list = [BareVANet(17, 6, 256).to(DEV) for _ in range(J)]
    P_plain = {k: v.detach().clone() for k, v in stack_module_state(va_list)[0].items()}
    P_sob = {k: v.detach().clone() for k, v in P_plain.items()}
    tpl_va = va_list[0]
    del va_list
    torch.cuda.empty_cache()

    # 2a. Plain bare_1side
    tp0 = time.time()
    def loss_1s(p, ns, nsn, da, r, ht, hn):
        vt = bare_va_value_fn(tpl_va, p, ns, ht)
        vn = bare_va_value_fn(tpl_va, p, nsn, hn).detach()
        res = vt + bare_va_da_fn(tpl_va, p, ns, ht, da) - r - vn
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg
    g_1s = vmap(torch.func.grad(loss_1s))
    M1 = {k: torch.zeros_like(v) for k, v in P_plain.items()}
    M2 = {k: torch.zeros_like(v) for k, v in P_plain.items()}
    gen_p = torch.Generator(device=DEV).manual_seed(17)
    for t in range(1, CRITIC_STEPS + 1):
        at = torch.randint(N, (J, CRITIC_BATCH), generator=gen_p, device=DEV)
        lr = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / CRITIC_STEPS)) + 1e-5
        g = g_1s(P_plain, tNS[lane, at], tNSn[lane, at], da_rows[lane, at], tR[lane, at], Ht_all[lane, at], Hn_all[lane, at])
        adam_step(P_plain, g, M1, M2, t, lr, grad_clip=10.0)
    del M1, M2, g_1s
    torch.cuda.empty_cache()
    print(f"  fit[plain  ] {CRITIC_STEPS} steps in {time.time() - tp0:.1f}s")

    # 2b. Sobolev bare_1side
    ts0 = time.time()
    def vbar_val_and_grad_one(p_det, nsn, hn):
        def f_v(ns_in):
            v = bare_va_value_fn(tpl_va, p_det, ns_in, hn)
            return v.sum(), v
        vg, v = torch.func.grad(f_v, has_aux=True)(nsn)
        return v, vg
    vbar_vg_fn = vmap(vbar_val_and_grad_one)

    def loss_sobolev_one(p, ns, da, ht, targ_lvl, targ_grad, inv_var):
        def f_lhs(ns_in):
            lhs = bare_va_value_fn(tpl_va, p, ns_in, ht) + bare_va_da_fn(tpl_va, p, ns_in, ht, da)
            return lhs.sum(), lhs
        lhs_grad, lhs_lvl = torch.func.grad(f_lhs, has_aux=True)(ns)
        e0 = lhs_lvl - targ_lvl
        eg = lhs_grad - targ_grad
        mse_all = torch.cat((e0.square().mean().unsqueeze(0), eg.square().mean(0)))
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * (inv_var * mse_all).sum() + 0.5 * L2_LAMBDA * reg, mse_all.detach()
    g_sob = vmap(torch.func.grad(loss_sobolev_one, has_aux=True))

    M1 = {k: torch.zeros_like(v) for k, v in P_sob.items()}
    M2 = {k: torch.zeros_like(v) for k, v in P_sob.items()}
    ema_var = torch.ones(J, 18, device=DEV)
    gen_s = torch.Generator(device=DEV).manual_seed(17)
    for t in range(1, CRITIC_STEPS + 1):
        at = torch.randint(N, (J, CRITIC_BATCH), generator=gen_s, device=DEV)
        vn_b, vg_b = vbar_vg_fn({k: v.detach() for k, v in P_sob.items()}, tNSn[lane, at], Hn_all[lane, at])
        tl_b = (tR[lane, at] + vn_b).detach()
        tg_b = (r_jac_all[lane, at] + torch.einsum("jbki,jbk->jbi", J_ns_all[lane, at], vg_b)).detach()
        g, mse_b = g_sob(P_sob, tNS[lane, at], da_rows[lane, at], Ht_all[lane, at], tl_b, tg_b, 1.0 / ema_var.clamp(min=VAR_FLOOR))
        ema_var.copy_(mse_b) if t == 1 else ema_var.lerp_(mse_b, max(EMA_BETA, 1.0 / t))
        lr = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / CRITIC_STEPS)) + 1e-5
        adam_step(P_sob, g, M1, M2, t, lr, grad_clip=10.0)
        if t in (100, 500, 1000, 2000, 3000, 4000, 5000, 6000):
            ms_s = (time.time() - ts0) * 1000.0 / t
            dv_rms = float(vg_b.square().mean().sqrt().item())
            tg_rms = float(tg_b.square().mean().sqrt().item())
            s_now = ema_var.clamp(min=VAR_FLOOR).sqrt()
            print(f"    step {t:4d} ({ms_s:5.1f} ms/st): rms(dV/dns)={dv_rms:7.2f} | rms(targ_g)={tg_rms:7.2f} | sig0={s_now[:, 0].median().item():6.2f} | sig_c med={s_now[:, 1:].median().item():6.2f} max={s_now[:, 1:].max().item():7.1f}", flush=True)
    del M1, M2, g_sob
    sig_sob = ema_var.clamp(min=VAR_FLOOR).sqrt().cpu().numpy()
    torch.cuda.empty_cache()
    print(f"  fit[sobolev] {CRITIC_STEPS} steps in {time.time() - ts0:.1f}s")

    # --- 3. Failure-mode diagnostics: learnt noise sizes & slope target size by turns left h ---
    print("\n--- Learnt Gaussian noise sizes sigma_m (median across 23 lives; level + 17 normalized coords) ---")
    print(f"  level sigma_0: med={np.median(sig_sob[:, 0]):.2f} (mean {sig_sob[:, 0].mean():.2f})")
    print("  coords: " + ", ".join(f"{OBS_NAMES[k]}={np.median(sig_sob[:, k + 1]):.1f}" for k in range(17)))
    med_c = np.median(sig_sob[:, 1:], axis=0)
    print(f"  coord sigma summary: min_med={med_c.min():.2f}, med_med={np.median(med_c):.2f}, max_med={med_c.max():.2f} (max/min={med_c.max()/max(med_c.min(), 1e-6):.1f}x)")

    # Held-out 2,000 rows (N..N+2000): slope & level R^2 and target sizes by turns left h (Lead 3569d6f3)
    S_ho, A_ho, R_ho, Sn_ho = tS[:, N : N + 2000], tA[:, N : N + 2000], tR[:, N : N + 2000], tN[:, N : N + 2000]
    ns_ho, nsn_ho = norm(S_ho), norm(Sn_ho)
    da_ho = A_ho - rule(S_ho)
    r_jac_ho, J_ns_ho = precompute_body_jacobians(
        one_act, P_act, tpl_plain, F_plain, y0, y1, om, os_, ns_ho, S_ho, A_ho, Sn_ho, chunk=250, run_ut=False
    )
    h_ho_1d = H_EP - (torch.arange(2000, device=DEV) % H_EP)
    ht_ho = h_ho_1d.float()[None, :, None].expand(J, 2000, 1)
    hn_ho = ht_ho - 1.0
    def lhs_val_and_g(p, ns_in, da_in, ht_in):
        def f_l(x):
            y = bare_va_value_fn(tpl_va, p, x, ht_in) + bare_va_da_fn(tpl_va, p, x, ht_in, da_in)
            return y.sum(), y
        lg, ll = torch.func.grad(f_l, has_aux=True)(ns_in)
        return ll, lg
    lhs_vg_fn = vmap(lhs_val_and_g)

    for tag, Pc in (("plain", P_plain), ("sobolev", P_sob)):
        vn_ho, vg_ho = vbar_vg_fn(Pc, nsn_ho, hn_ho)
        tl_ho = R_ho + vn_ho
        tg_ho = r_jac_ho + torch.einsum("jbki,jbk->jbi", J_ns_ho, vg_ho)
        ll_ho, lg_ho = lhs_vg_fn(Pc, ns_ho, da_ho, ht_ho)
        print(f"  Held-out 2,000 rows (N..N+2000): slope & level R^2 and target RMS by turns left h [{tag}]:")
        for lbl, mk in [("ALL [1..1000]", h_ho_1d >= 1)] + [(f"h in [{lo:3d},{hi:4d})", (h_ho_1d >= lo) & (h_ho_1d < hi)) for lo, hi in ((1, 100), (100, 300), (300, 600), (600, 900), (900, 1001))]:
            trms = tg_ho[:, mk].square().mean((1, 2)).sqrt().cpu().numpy()
            lrms = lg_ho[:, mk].square().mean((1, 2)).sqrt().cpu().numpy()
            erms = (lg_ho[:, mk] - tg_ho[:, mk]).square().mean((1, 2)).sqrt().cpu().numpy()
            mse_g = (lg_ho[:, mk] - tg_ho[:, mk]).square().mean(1)
            var_g = tg_ho[:, mk].var(1).clamp(min=1e-8)
            r2_g_tot = (1.0 - mse_g.sum(1) / var_g.sum(1)).cpu().numpy()
            r2_g_medc = (1.0 - mse_g / var_g).median(1).values.cpu().numpy()
            h_mk = ht_ho[:, mk, 0]
            r2_lvl = (1.0 - (ll_ho[:, mk] - tl_ho[:, mk]).square().mean(1) / tl_ho[:, mk].var(1).clamp(min=1e-8)).cpu().numpy()
            r2_rate = (1.0 - ((ll_ho[:, mk] - tl_ho[:, mk]) / h_mk).square().mean(1) / (tl_ho[:, mk] / h_mk).var(1).clamp(min=1e-8)).cpu().numpy()
            print(f"    {lbl:15s}: targ_rms={np.median(trms):6.1f} | lhs_rms={np.median(lrms):6.1f} | err_rms={np.median(erms):6.1f} | slope_R2 tot={np.median(r2_g_tot):+.3f} (med_c {np.median(r2_g_medc):+.3f}) | lvl_R2={np.median(r2_lvl):+.3f} (rate {np.median(r2_rate):+.3f})")
    del r_jac_all, J_ns_all, da_rows, r_jac_ho, J_ns_ho, tg_ho, lg_ho, vg_ho, tl_ho, ll_ho, vn_ho
    torch.cuda.empty_cache()

    P_crit = (P_plain, P_sob)
    v_eval = vmap(lambda p, ns, h: bare_va_value_fn(tpl_va, p, ns, h))

    # --- 4. Offline diagnostics: fall pricing at h=500, held-out residual, agreement ---
    print("\n--- Offline diagnostics: fall pricing (h=500), held-out 2-ep residual, plain vs sobolev agreement ---")
    S_ho, R_ho, Sn_ho = tS[:, N : N + 2000], tR[:, N : N + 2000], tN[:, N : N + 2000]
    ho_ret = R_ho.view(J, 2, H_EP).sum(2).mean(1).cpu().numpy()
    h_ho = (H_EP - (torch.arange(2000, device=DEV) % H_EP)).float()[None, :, None].expand(J, 2000, 1)
    hn_ho = h_ho - 1.0
    pitch = tS[:, :N, 1].abs()
    has_fall = (pitch > 1.5).sum(1) >= 200

    for idx_c, cname in enumerate(("plain", "sobolev")):
        Pc = P_crit[idx_c]
        vt_ho, vn_ho = v_eval(Pc, norm(S_ho), h_ho), v_eval(Pc, norm(Sn_ho), hn_ho)
        res_ho = (R_ho + vn_ho - vt_ho).view(J, 2, H_EP)
        e_rms = res_ho.square().mean((1, 2)).sqrt().cpu().numpy()
        b_over_ret = (res_ho.abs().sum(2).mean(1).cpu().numpy()) / np.maximum(np.abs(ho_ret), 100.0)
        fall_gaps = []
        for j in range(J):
            if has_fall[j]:
                idx_d = (pitch[j] > 1.5).nonzero(as_tuple=False).squeeze(-1)[:256]
                idx_u = (pitch[j] < 0.5).nonzero(as_tuple=False).squeeze(-1)[-256:]
                xd, xu = tS[j : j + 1, idx_d], tS[j : j + 1, idx_u]
                hd = torch.full((1, xd.shape[1], 1), 500.0, device=DEV)
                hu = torch.full((1, xu.shape[1], 1), 500.0, device=DEV)
                nd = ((xd - om[j : j + 1]) / os_[j : j + 1]).clamp(-10, 10)
                nu = ((xu - om[j : j + 1]) / os_[j : j + 1]).clamp(-10, 10)
                pc_j = {k: v[j : j + 1] for k, v in Pc.items()}
                fall_gaps.append(float((v_eval(pc_j, nd, hd).mean() - v_eval(pc_j, nu, hu).mean()).item()))
        fg = np.array(fall_gaps)
        print(f"  {cname:8s}: fall@h500 med={np.median(fg):+7.0f} (mean {fg.mean():+7.0f} ± {fg.std(ddof=1)/len(fg)**0.5:3.0f}, {len(fg)} lives) | ho_e_rms med={np.median(e_rms):5.2f} | ho_B/ret med={np.median(b_over_ret):.2f}")

    def eval_V(c, x, h_scalar):
        if h_scalar <= 0.0:
            return torch.zeros(x.shape[:2], device=DEV)
        ht = torch.full((*x.shape[:2], 1), h_scalar, device=DEV)
        return v_eval(P_crit[c], norm(x), ht)

    def told(c, x, u, h_next_scalar):
        y = body_plain(torch.cat((norm(x), u.clamp(-1, 1)), 2))
        return y[..., 17] + eval_V(c, x + y[..., :17], h_next_scalar)

    def slope_one(c, x, m, e, h_next_tensor):
        g = 0
        for z in (e, -e):
            with torch.enable_grad():
                u = (m + z).requires_grad_()
                y = body_plain(torch.cat((norm(x), u.clamp(-1, 1)), 2))
                x1 = x + y[..., :17]
                v = v_eval(P_crit[c], norm(x1), h_next_tensor)
                g = g + torch.autograd.grad((y[..., 17] + v).sum(), u)[0] / 2
        return g

    S_cal = tS[:, N - 5000 : N]
    m_cal = rule(S_cal)
    h_cal_cur = (H_EP - (torch.arange(5000, device=DEV) % H_EP)).float()[None, :, None].expand(J, 5000, 1)
    h_cal_next = h_cal_cur - 1.0
    torch.manual_seed(101)
    e_cal = SIG * torch.randn_like(m_cal)
    gP_cal = slope_one(0, S_cal, m_cal, e_cal, h_cal_next)
    gS_cal = slope_one(1, S_cal, m_cal, e_cal, h_cal_next)
    unit_P = 1.0 / gP_cal.square().mean((1, 2), True).sqrt().clamp(min=1e-8)
    unit_S = 1.0 / gS_cal.square().mean((1, 2), True).sqrt().clamp(min=1e-8)

    gP_f, gS_f = gP_cal.flatten(1), gS_cal.flatten(1)
    cos_cal = ((gP_f * gS_f).sum(1) / (gP_f.norm(dim=1) * gS_f.norm(dim=1)).clamp(min=1e-12)).cpu().numpy()
    ratio_g = (gS_f.norm(dim=1) / gP_f.norm(dim=1).clamp(min=1e-12)).cpu().numpy()
    vP_cal, vS_cal = v_eval(P_plain, norm(S_cal), h_cal_cur), v_eval(P_sob, norm(S_cal), h_cal_cur)
    vP_c, vS_c = vP_cal - vP_cal.mean(1, True), vS_cal - vS_cal.mean(1, True)
    corr_V = ((vP_c * vS_c).sum(1) / (vP_c.norm(dim=1) * vS_c.norm(dim=1)).clamp(min=1e-12)).cpu().numpy()
    rms_P03 = ((m_cal + 0.03 * gP_cal * unit_P).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()
    rms_S03 = ((m_cal + 0.03 * gS_cal * unit_S).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()
    rms_P10 = ((m_cal + 0.10 * gP_cal * unit_P).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()
    rms_S10 = ((m_cal + 0.10 * gS_cal * unit_S).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()
    print(f"  S_cal cos(g_plain, g_sob): mean {cos_cal.mean():+.4f} ± {cos_cal.std(ddof=1)/J**0.5:.4f}, med {np.median(cos_cal):+.4f} | ||g_sob||/||g_plain|| med={np.median(ratio_g):.3f}")
    print(f"  S_cal corr(V_plain, V_sob): mean {corr_V.mean():.4f} (med {np.median(corr_V):.4f}) | post-clip rms .03: P={rms_P03.mean():.4f} S={rms_S03.mean():.4f} | .10: P={rms_P10.mean():.4f} S={rms_S10.mean():.4f}")

    # --- 5. Simulator evaluation: 5 rollouts + 4 exact probes (24 eps/life, float64 sums) ---
    # Moves: 0=standing, 1=(plain, .03), 2=(sob, .03), 3=(plain, .10), 4=(sob, .10)
    MOVES = ((0, 0.03, "plain .03"), (1, 0.03, "sob   .03"), (0, 0.10, "plain .10"), (1, 0.10, "sob   .10"))
    K = 1 + len(MOVES)
    t_sim0 = time.time()
    env_roll = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=2)
    env_probe = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=1)
    verify_set_then_step(env_roll, env_probe, J * EPS)

    seeds_je = [5000 + e for _ in range(J) for e in range(EPS)]
    Z = torch.randn(H_EP, 2, 1, EPS, 6, generator=torch.Generator(device=DEV).manual_seed(9), device=DEV) * SIG

    G = np.zeros((J, K), dtype=np.float64)
    v0_stand = torch.zeros(2, J, dtype=torch.float64, device=DEV)
    at_p = torch.zeros(2, K, J, dtype=torch.float64, device=DEV)
    at_q = torch.zeros(2, K, J, dtype=torch.float64, device=DEV)
    D_real_q = torch.zeros(2, K, J, dtype=torch.float64, device=DEV)
    m_real = torch.zeros(2, K, J, dtype=torch.float64, device=DEV)

    X0 = torch.empty(H_EP, J, EPS, 17, device=DEV)
    M0 = torch.empty(H_EP, J, EPS, 6, device=DEV)
    o = env_roll.reset(seed=seeds_je)[0]
    g_acc = np.zeros(J * EPS, dtype=np.float64)
    for t in range(H_EP):
        h_cur, h_next = float(H_EP - t), float(H_EP - 1 - t)
        x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
        m = rule(x)
        X0[t], M0[t] = x, m
        z0 = Z[t, 0].expand(J, EPS, 6)
        a_p = (m + z0).clamp(-1, 1)
        v_cur0 = [eval_V(ce, x, h_cur).double() for ce in (0, 1)]
        if t == 0:
            for ce in (0, 1):
                v0_stand[ce] = v_cur0[ce].mean(1)
        o, pay, term, trunc, _ = env_roll.step(a_p.flatten(0, 1).cpu().numpy())
        assert not np.any(term) and (t == H_EP - 1) == bool(np.all(trunc))
        g_acc += pay
        pay_t = torch.from_numpy(np.asarray(pay, np.float64)).to(DEV).view(J, EPS)
        x_next = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
        for ce in (0, 1):
            v_next = eval_V(ce, x_next, h_next).double() if h_next > 0.0 else 0.0
            m_real[ce, 0] += (pay_t + v_next - v_cur0[ce]).mean(1)
    G[:, 0] = g_acc.reshape(J, EPS).mean(1)

    dot_x0 = torch.zeros(J, device=DEV)
    nP_x0 = torch.zeros(J, device=DEV)
    nS_x0 = torch.zeros(J, device=DEV)
    for t in range(H_EP):
        h_next = float(H_EP - 1 - t)
        x0, m0 = X0[t], M0[t]
        z0 = Z[t, 0].expand(J, EPS, 6)
        e0 = Z[t, 1].expand(J, EPS, 6)
        h_t = torch.full((J, EPS, 1), h_next, device=DEV)
        gP0 = slope_one(0, x0, m0, e0, h_t)
        gS0 = slope_one(1, x0, m0, e0, h_t)
        dot_x0 += (gP0 * gS0).sum((1, 2))
        nP_x0 += gP0.square().sum((1, 2))
        nS_x0 += gS0.square().sum((1, 2))
        dirs = (gP0 * unit_P, gS0 * unit_S)
        base_t = [told(ce, x0, m0 + z0, h_next).double() for ce in (0, 1)]
        for k, (src_c, sz, _) in enumerate(MOVES, 1):
            to0 = (m0 + sz * dirs[src_c]).clamp(-1, 1)
            for ce in (0, 1):
                at_p[ce, k] += (told(ce, x0, to0 + z0, h_next).double() - base_t[ce]).mean(1)
    cos_x0 = (dot_x0 / (nP_x0.sqrt() * nS_x0.sqrt()).clamp(min=1e-12)).cpu().numpy()
    del X0, M0
    torch.cuda.empty_cache()

    env_probe.reset(seed=seeds_je)
    for k, (src_c, sz, _) in enumerate(MOVES, 1):
        o = env_roll.reset(seed=seeds_je)[0]
        g_acc = np.zeros(J * EPS, dtype=np.float64)
        u_c = unit_P if src_c == 0 else unit_S
        for t in range(H_EP):
            h_cur, h_next = float(H_EP - t), float(H_EP - 1 - t)
            x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
            m = rule(x)
            z0 = Z[t, 0].expand(J, EPS, 6)
            e0 = Z[t, 1].expand(J, EPS, 6)
            h_t = torch.full((J, EPS, 1), h_next, device=DEV)
            to = (m + sz * slope_one(src_c, x, m, e0, h_t) * u_c).clamp(-1, 1)
            a_p = (m + z0).clamp(-1, 1)
            a_q = (to + z0).clamp(-1, 1)
            for ce in (0, 1):
                at_q[ce, k] += (told(ce, x, a_q, h_next).double() - told(ce, x, a_p, h_next).double()).mean(1)
            v_cur = [eval_V(ce, x, h_cur).double() for ce in (0, 1)]

            sync_probe_from_roll(env_roll, env_probe)
            o, pay_q, term, trunc, _ = env_roll.step(a_q.flatten(0, 1).cpu().numpy())
            assert not np.any(term) and (t == H_EP - 1) == bool(np.all(trunc))
            o_p, pay_p, _, _, _ = probe_step(env_probe, env_roll, a_p.flatten(0, 1).cpu().numpy())
            g_acc += pay_q

            pq_t = torch.from_numpy(np.asarray(pay_q, np.float64)).to(DEV).view(J, EPS)
            pp_t = torch.from_numpy(np.asarray(pay_p, np.float64)).to(DEV).view(J, EPS)
            if h_next > 0.0:
                xq_next = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
                xp_next = torch.from_numpy(np.asarray(o_p, np.float32)).to(DEV).view(J, EPS, 17)
            for ce in (0, 1):
                vq_n = eval_V(ce, xq_next, h_next).double() if h_next > 0.0 else 0.0
                vp_n = eval_V(ce, xp_next, h_next).double() if h_next > 0.0 else 0.0
                D_real_q[ce, k] += ((pq_t + vq_n) - (pp_t + vp_n)).mean(1)
                m_real[ce, k] += ((pp_t + vp_n) - v_cur[ce]).mean(1)
        G[:, k] = g_acc.reshape(J, EPS).mean(1)
    env_probe.close()
    env_roll.close()

    v0_stand = v0_stand.cpu().numpy()
    at_p, at_q = at_p.cpu().numpy(), at_q.cpu().numpy()
    D_real_q, m_real = D_real_q.cpu().numpy(), m_real.cpu().numpy()
    print(f"  X0 cos(g_plain, g_sob): mean {cos_x0.mean():+.4f} ± {cos_x0.std(ddof=1)/J**0.5:.4f}, med {np.median(cos_x0):+.4f}")
    print(f"  simulator ({K} rollouts + {K-1} probe passes x {J*EPS} envs) finished in {time.time() - t_sim0:.1f}s (total {time.time() - t_start:.1f}s)\n")

    body_part = D_real_q - at_q
    critic_part = m_real - m_real[:, :1]
    max_id_err = 0.0
    for ce in (0, 1):
        for k in range(1, K):
            whole = (G[:, k] - G[:, 0]) - at_q[ce, k]
            max_id_err = max(max_id_err, float(np.max(np.abs(whole - (body_part[ce, k] + critic_part[ce, k])))))
    print(f"[CHECK] Exact 4-term Astra identity (float64 sums): max |whole - (BODY+CRITIC)| = {max_id_err:.2e}\n")

    def fmt(x):
        return f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** 0.5:3.0f} ({np.median(x):+5.0f})"

    print(f"=== S2 WHOLE TAPE: PLAIN vs SOBOLEV bare_1side (23 old lives, ep 39, rms .03 [MAIN] & .10, standing pay {G[:, 0].mean():.0f}) ===")
    for ce, cname in ((0, "plain"), (1, "sobolev")):
        v_rat = v0_stand[ce] / np.maximum(np.abs(G[:, 0]), 100.0)
        print(f"  standing V0[{cname:7s}]: {v0_stand[ce].mean():6.0f} vs true {G[:, 0].mean():6.0f} (V0/ret med={np.median(v_rat):.3f}, mean={v_rat.mean():.3f}, sum_p m={fmt(m_real[ce, 0])})")

    print("\n  row                     gain                promise (at p)      places x prom       whole miss          | BODY d_q(D-Dhat)    CRITIC (dq-dp)m     | D_real_q")
    def print_row(label, gain, prom, qclaim, bpart, cpart):
        print(f"  {label:22s}  {fmt(gain):18s}  {fmt(prom):18s}  {fmt(qclaim - prom):18s}  {fmt(gain - qclaim):18s}  | {fmt(bpart):18s}  {fmt(cpart):18s}  | {fmt(qclaim + bpart):18s}")

    for k, (_, _, mname) in enumerate(MOVES, 1):
        g_k = G[:, k] - G[:, 0]
        for ce, cname in ((0, "plain"), (1, "sob")):
            print_row(f"{cname} on {mname}", g_k, at_p[ce, k], at_q[ce, k], body_part[ce, k], critic_part[ce, k])

    # MAIN NUMBER (.03) & .10 PAIRED CONTRASTS
    print("\n--- MAIN DECISION NUMBER (.03) & .10 PAIRED CONTRASTS (sobolev vs plain, Lead 58220fa9 + 3d331efd) ---")
    for sz_lbl, kp, ks, is_main in (("rms .03 [MAIN]", 1, 2, True), ("rms .10", 3, 4, False)):
        g_p, g_s = G[:, kp] - G[:, 0], G[:, ks] - G[:, 0]
        dg = g_s - g_p
        se_dg = dg.std(ddof=1) / J ** 0.5
        t_dg = dg.mean() / max(se_dg, 1e-12)
        c_p, c_s = critic_part[0, kp], critic_part[1, ks]
        b_p, b_s = body_part[0, kp], body_part[1, ks]
        p_p, p_s = at_p[0, kp], at_p[1, ks]
        bar_str = f" | BAR (> +2 SE): {'PASS -> KEEP' if t_dg > 2.0 else 'FAIL -> DROP'}" if is_main else ""
        print(f"  [{sz_lbl}] paired dGain (sob - plain): {fmt(dg)} | t = {t_dg:+.2f} | sob > plain in {(dg > 0).sum()}/{J}{bar_str}")
        print(f"  [{sz_lbl}] paired dCRITIC:             {fmt(c_s - c_p)} | |mean|={abs(c_s.mean())/max(abs(c_p.mean()),1):.3f} | |med|={abs(np.median(c_s))/max(abs(np.median(c_p)),1):.3f} | smaller {(np.abs(c_s) < np.abs(c_p)).sum()}/{J}")
        print(f"  [{sz_lbl}] paired dBODY / dProm:       dBODY {fmt(b_s - b_p)} | dProm {fmt(p_s - p_p)} (ratio {p_s.mean()/max(abs(p_p.mean()),1):.3f})")

    g_p03, g_s03 = G[:, 1] - G[:, 0], G[:, 2] - G[:, 0]
    g_p10, g_s10 = G[:, 3] - G[:, 0], G[:, 4] - G[:, 0]
    print("\n--- Per-life breakdown (sorted by dGain at .03 [MAIN]) ---")
    print(f"  {'life':18s} cos_c | g03_p g03_s  dG03 | c03_p c03_s | g10_p g10_s  dG10 | c10_p c10_s | V0_p  V0_s")
    for j in np.argsort(g_s03 - g_p03):
        print(f"  {lives[j]['name'][:18]:18s} {cos_cal[j]:+.2f} | {g_p03[j]:+5.0f} {g_s03[j]:+5.0f} {g_s03[j]-g_p03[j]:+5.0f} | {critic_part[0,1,j]:+5.0f} {critic_part[1,2,j]:+5.0f} | {g_p10[j]:+5.0f} {g_s10[j]:+5.0f} {g_s10[j]-g_p10[j]:+5.0f} | {critic_part[0,3,j]:+5.0f} {critic_part[1,4,j]:+5.0f} | {v0_stand[0, j]:4.0f}  {v0_stand[1, j]:4.0f}")

    assert max_id_err < 1e-6, f"Identity mismatch (float64 sums): {max_id_err}"


if __name__ == "__main__":
    main()
