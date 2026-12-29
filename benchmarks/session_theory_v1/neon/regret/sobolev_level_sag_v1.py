"""Level-sag diagnosis (Lead 9a57316e #2): why does Sobolev V0 sag (0.78 on UT1, 0.81 on HalfCheetah)?

An offset in level has no slope, so only the 1 level row (out of 1 + d) sees it. Two hypotheses:
  (i)  Slow fit / preconditioning: level converges slower under 1/(1+d) weight share + grad_clip =>
       ratio climbs towards 1.00 as fit steps increase 1x -> 2x -> 4x.
  (ii) Slope vs level disagreement (or L2 shrinkage against 1/sigma_0^2): ratio stays low even at 4x.

Tests (all fast, no simulator rollouts):
  Part A — Synthetic UT1 (exact 2-basin MDP: V_up(1000)=7984, fall(500)=-4067, dV/ds0=+10.0):
    plain 1x (2k) vs sobolev at 1x (2k), 2x (4k), 4x (8k) steps (L2=1e-4), sobolev 4x (L2=0),
    PLUS Astra/Lead item 76 contrast (7a84b60d): sobolev 1x (2k) and 4x (8k) with level sigma_0 held
    at plain's measured final level residual rms (slope sigma_k still learnt).
  Part B — Real HalfCheetah ep 39 (first 5 qualifying old lives):
    plain 1x (6k) vs sobolev at 1x (6k), 2x (12k), 4x (24k) steps (L2=1e-4), sobolev 4x (L2=0),
    PLUS the same item-76 contrast (sigma_0 held at plain's measured final level residual rms).

Pre-registered guesses (Neon, written before running):
  SAG-P1 (UT1 1x -> 2x -> 4x): V_up/true climbs strongly (0.78 -> ~0.91 -> ~0.97) and fall climbs
         (0.72 -> ~0.88 -> ~0.96) => slow fit / preconditioning (80%), L2=0 adds < 0.02.
  SAG-P2 (HalfCheetah 5 lives 1x -> 2x -> 4x): V0/ret climbs moderately from ~0.81 toward ~0.86-0.89
         (65% slow fit; 35% stalls < 0.85 from genuine slope/level disagreement); L2=0 adds < 0.03.
  SAG-P3 (Item 76 contrast sig0=plain_res_rms): on UT1, snaps V_up and fall straight to [0.97, 1.02]
         even at 1x (80%) without worsening dV/ds0 (stays within 0.5 of +10.0); on HalfCheetah, lifts
         V0/ret to ~0.88-0.93 with a modest ho_slope_R2 dip of ~0.01-0.05 if net capacity binds (60%).

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/sobolev_level_sag_v1.py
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
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("natural", "landing", "handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
DEV = torch.device("cuda")
H_EP = 1000
EMA_BETA = 0.02
VAR_FLOOR = 1e-4


class BareVANet(nn.Module):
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


@torch.no_grad()
def part_a_ut1():
    t0 = time.time()
    torch.manual_seed(7)
    H, n_ep = H_EP, 24
    S_l, A_l, R_l, Sn_l, Ht_l, Rj_l, Jn_l = [], [], [], [], [], [], []
    for ep in range(n_ep):
        s0, s1 = float(torch.empty(1).uniform_(-0.5, 1.5)), 0.0
        old_pol, fall_ep = ep < 10, ep >= 18
        for t in range(H):
            h = H - t
            if fall_ep and t == 200:
                a, s0n, s1n, r, rj, jn = -0.5, 0.0, 1.0, -0.5, [0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]
            elif s1 > 0.5:
                a = float(torch.empty(1).uniform_(-0.6, 0.0))
                s0n, s1n, r, rj, jn = 0.0, 1.0, -0.15, [0.0, 0.0], [[0.0, 0.0], [0.0, 1.0]]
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
    rj_ns = torch.tensor(Rj_l, device=DEV)[None] * os_
    jn_ns = torch.tensor(Jn_l, device=DEV)[None] * (os_[:, :, None, :] / os_[:, :, :, None])
    N = S.shape[1]
    lane = torch.arange(1, device=DEV)[:, None]

    torch.manual_seed(11)
    with torch.enable_grad():
        tpl = BareVANet(2, 1, 64).to(DEV)
    P_init = {k: v.detach().clone() for k, v in stack_module_state([tpl])[0].items()}

    def vbg_one(p_d, nsn, hn):
        def fv(x):
            v = bare_va_value_fn(tpl, p_d, x, hn)
            return v.sum(), v
        vg, v = torch.func.grad(fv, has_aux=True)(nsn)
        return v, vg
    vbg_fn = vmap(vbg_one)

    s_up = torch.tensor([[[3.0, 0.0]]], device=DEV)
    s_up2 = torch.tensor([[[3.5, 0.0]]], device=DEV)
    s_bk = torch.tensor([[[0.0, 1.0]]], device=DEV)
    true_v, true_fall, true_sl = 7984.0, -4067.0, 10.0

    print(f"=== PART A: Synthetic UT1 (True: V_up(1000)={true_v:.0f}, fall(500)={true_fall:.0f}, dV/ds0={true_sl:+.2f}) ===")
    plain_lvl_var = None
    for label, kind, steps, l2, hold_lvl in (
        ("plain   1x (2k)",             "plain", 2000, 1e-4, False),
        ("sobolev 1x (2k)",             "sob",   2000, 1e-4, False),
        ("sobolev 2x (4k)",             "sob",   4000, 1e-4, False),
        ("sobolev 4x (8k)",             "sob",   8000, 1e-4, False),
        ("sobolev 4x (8k, L2=0)",       "sob",   8000, 0.0,  False),
        ("sobolev 1x (sig0=plain_res)", "sob",   2000, 1e-4, True),
        ("sobolev 4x (sig0=plain_res)", "sob",   8000, 1e-4, True),
    ):
        ts = time.time()
        P = {k: v.clone() for k, v in P_init.items()}
        M1 = {k: torch.zeros_like(v) for k, v in P.items()}
        M2 = {k: torch.zeros_like(v) for k, v in P.items()}
        gen = torch.Generator(device=DEV).manual_seed(17)
        if kind == "plain":
            def loss_p(p, ns, nsn, da, r, ht, hn):
                vt = bare_va_value_fn(tpl, p, ns, ht)
                vn = bare_va_value_fn(tpl, p, nsn, hn).detach()
                res = vt + bare_va_da_fn(tpl, p, ns, ht, da) - r - vn
                reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
                return 0.5 * res.square().mean() + 0.5 * l2 * reg
            g_fn = vmap(torch.func.grad(loss_p))
            for t in range(1, steps + 1):
                at = torch.randint(N, (1, 512), generator=gen, device=DEV)
                lr = 2e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / steps)) + 1e-5
                g = g_fn(P, ns_all[lane, at], nsn_all[lane, at], da_all[lane, at], R[lane, at], Ht[lane, at], Hn[lane, at])
                adam_step(P, g, M1, M2, t, lr)
            # Measure plain's own full-tape level residual variance (not chosen by hand!)
            p0_m = {k: v[0] for k, v in P.items()}
            res_full = (bare_va_value_fn(tpl, p0_m, ns_all[0], Ht[0])
                        + bare_va_da_fn(tpl, p0_m, ns_all[0], Ht[0], da_all[0])
                        - R[0] - bare_va_value_fn(tpl, p0_m, nsn_all[0], Hn[0]))
            plain_lvl_var = res_full.square().mean().view(1, 1).clamp(min=VAR_FLOOR)
            sig_s = f" | plain_res_rms={plain_lvl_var.sqrt().item():.2f}"
        else:
            ema_v = torch.ones(1, 3, device=DEV)
            def loss_s(p, ns, da, ht, tl, tg, iv):
                def fl(x):
                    y = bare_va_value_fn(tpl, p, x, ht) + bare_va_da_fn(tpl, p, x, ht, da)
                    return y.sum(), y
                lg, ll = torch.func.grad(fl, has_aux=True)(ns)
                ms = torch.cat(((ll - tl).square().mean().unsqueeze(0), (lg - tg).square().mean(0)))
                reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
                return 0.5 * (iv * ms).sum() + 0.5 * l2 * reg, ms.detach()
            g_fn = vmap(torch.func.grad(loss_s, has_aux=True))
            for t in range(1, steps + 1):
                at = torch.randint(N, (1, 512), generator=gen, device=DEV)
                vn, vg = vbg_fn({k: v.detach() for k, v in P.items()}, nsn_all[lane, at], Hn[lane, at])
                tl = (R[lane, at] + vn).detach()
                tg = (rj_ns[lane, at] + torch.einsum("jbki,jbk->jbi", jn_ns[lane, at], vg)).detach()
                var_use = ema_v.clamp(min=VAR_FLOOR).clone()
                if hold_lvl:
                    var_use[:, :1] = plain_lvl_var
                g, ms = g_fn(P, ns_all[lane, at], da_all[lane, at], Ht[lane, at], tl, tg, 1.0 / var_use)
                ema_v.copy_(ms) if t == 1 else ema_v.lerp_(ms, max(EMA_BETA, 1.0 / t))
                lr = 2e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / steps)) + 1e-5
                adam_step(P, g, M1, M2, t, lr)
            sig_s = f" | sigma_ema={np.round(ema_v[0].sqrt().cpu().numpy(), 2).tolist()}"

        p0 = {k: v[0] for k, v in P.items()}
        ev = lambda sr, hv: float(bare_va_value_fn(tpl, p0, ((sr - om) / os_).clamp(-10, 10)[0], torch.full((1, 1), float(hv), device=DEV)).item())
        v1000 = ev(s_up, 1000)
        fall500 = ev(s_bk, 500) - ev(s_up, 500)
        sl = (ev(s_up2, 500) - ev(s_up, 500)) / 0.5
        # Grid slope RMSE across upright s0 in [0.0, 4.0] at h=500 (true dV/ds0 = 10*(1 - 0.9^500) = 10.0)
        s_grid = torch.stack([torch.linspace(0.0, 4.0, 41, device=DEV), torch.zeros(41, device=DEV)], dim=-1)
        ns_grid = ((s_grid - om[0]) / os_[0]).clamp(-10, 10)
        h_grid = torch.full((41, 1), 500.0, device=DEV)
        def fv_g(x):
            return bare_va_value_fn(tpl, p0, x, h_grid).sum()
        g_grid = torch.func.grad(fv_g)(ns_grid)[:, 0] / os_[0, 0, 0]
        sl_rmse = float((g_grid - true_sl).square().mean().sqrt().item())
        res_ev = (bare_va_value_fn(tpl, p0, ns_all[0], Ht[0])
                  + bare_va_da_fn(tpl, p0, ns_all[0], Ht[0], da_all[0])
                  - R[0] - bare_va_value_fn(tpl, p0, nsn_all[0], Hn[0]))
        res_rms = float(res_ev.square().mean().sqrt().item())
        print(f"  {label:28s}: V_up(1000)={v1000:7.0f} ({v1000/true_v:.3f}x) | fall(500)={fall500:7.0f} ({fall500/true_fall:.3f}x) | dV/ds0={sl:+6.2f} (grid_rmse={sl_rmse:4.2f}) | res_rms={res_rms:5.2f}{sig_s} ({time.time()-ts:.1f}s)")
    print(f"  Part A finished in {time.time() - t0:.1f}s\n")


@torch.no_grad()
def part_b_halfcheetah():
    t0 = time.time()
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
            name=short_life_name(bn), net=a_net.net,
            om=C[1]["obs_mean"].float(), os=C[1]["obs_std"].float(), n=n39, er=er,
            rows=[D[k][: n39 + 2000].float().clone() for k in ("S", "A", "R", "Sn")],
        ))
        if len(lives) == 5:
            break
    J, N = len(lives), lives[0]["n"]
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

    # Fit shared body on the 5 lives
    torch.manual_seed(1)
    with torch.enable_grad():
        plain_nets = [make_mlp(23, (512, 512), 18, zero_last=True).to(DEV) for _ in range(J)]
    F_plain = {k: v.detach().clone() for k, v in stack_module_state(plain_nets)[0].items()}
    tpl_plain = plain_nets[0]
    del plain_nets
    says_plain = lambda p, x: functional_call(tpl_plain, (p, {}), (x,))
    grad_plain = vmap(torch.func.grad(lambda p, x, y: (says_plain(p, x) - y).square().mean()))
    M1 = {k: torch.zeros_like(v) for k, v in F_plain.items()}
    M2 = {k: torch.zeros_like(v) for k, v in F_plain.items()}
    gen_b = torch.Generator(device=DEV).manual_seed(11)
    for t in range(1, 6001):
        at = torch.randint(N, (J, 512), generator=gen_b, device=DEV)
        gb = grad_plain(F_plain, x_all[lane, at], y_all[lane, at])
        lr = 1e-3 * (1.0 - (t - 1) / 6000)
        b1, b2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
        for k, x in gb.items():
            M1[k].lerp_(x, 0.1); M2[k].lerp_(x * x, 0.001)
            F_plain[k] -= lr * (M1[k] / b1) / ((M2[k] / b2).sqrt() + 1e-8)
    del M1, M2, grad_plain, x_all, y_all

    # Precompute body Jacobians on 0..N+2000
    def precomp(ns_in, a_in, sn_in):
        M_tot = ns_in.shape[1]
        rj = torch.empty(J, M_tot, 17, device=DEV)
        jn = torch.empty(J, M_tot, 17, 17, device=DEV)
        mn = (((sn_in - om) / os_).abs() < 10.0).float()
        ma = (a_in.abs() < 1.0 - 1e-5).float()
        def row_f(ns_1, a_1, ma_1, p_act_j, F_j, y0_j, y1_j, os_j):
            m_1 = functional_call(one_act, (p_act_j, {}), (ns_1,)).clamp(-1.0, 1.0)
            u_1 = a_1 + ma_1 * (m_1 - m_1.detach())
            y_1 = functional_call(tpl_plain, (F_j, {}), (torch.cat((ns_1, u_1), -1),)) * y1_j[0] + y0_j[0]
            return torch.cat((ns_1 + y_1[:17] / os_j[0], y_1[17:18]), -1)
        jc = vmap(vmap(jacfwd(row_f, argnums=0), in_dims=(0, 0, 0, None, None, None, None, None)), in_dims=(0, 0, 0, 0, 0, 0, 0, 0))
        for k in range(0, M_tot, 500):
            jo = jc(ns_in[:, k : k + 500], a_in[:, k : k + 500], ma[:, k : k + 500], P_act, F_plain, y0, y1, os_)
            jn[:, k : k + 500] = jo[:, :, :17, :] * mn[:, k : k + 500, :, None]
            rj[:, k : k + 500] = jo[:, :, 17, :]
        return rj, jn

    rj_all, jn_all = precomp(tNS[:, :N], tA[:, :N], tN[:, :N])
    rj_ho, jn_ho = precomp(tNS[:, N:], tA[:, N:], tN[:, N:])
    da_rows = tA[:, :N] - torch.cat([rule(tS[:, k : k + 5000]) for k in range(0, N, 5000)], dim=1)
    da_ho = tA[:, N:] - rule(tS[:, N:])
    Ht = (H_EP - (torch.arange(N, device=DEV) % H_EP)).float()[None, :, None].expand(J, N, 1)
    Hn = Ht - 1.0

    torch.manual_seed(101)
    with torch.enable_grad():
        va_list = [BareVANet(17, 6, 256).to(DEV) for _ in range(J)]
    P_init = {k: v.detach().clone() for k, v in stack_module_state(va_list)[0].items()}
    tpl_va = va_list[0]
    del va_list

    v_eval = vmap(lambda p, ns, h: bare_va_value_fn(tpl_va, p, ns, h))
    def vbg_one(p_d, nsn, hn):
        def fv(x):
            v = bare_va_value_fn(tpl_va, p_d, x, hn)
            return v.sum(), v
        vg, v = torch.func.grad(fv, has_aux=True)(nsn)
        return v, vg
    vbg_fn = vmap(vbg_one)
    def lhs_vg_one(p, ns_in, da_in, ht_in):
        def fl(x):
            y = bare_va_value_fn(tpl_va, p, x, ht_in) + bare_va_da_fn(tpl_va, p, x, ht_in, da_in)
            return y.sum(), y
        lg, ll = torch.func.grad(fl, has_aux=True)(ns_in)
        return ll, lg
    lhs_vg_fn = vmap(lhs_vg_one)

    s0_last5 = tS[:, N - 5000 : N : H_EP]
    ret_last5 = np.array([L["er"][35:40].mean() for L in lives])
    h1000 = torch.full((J, 5, 1), float(H_EP), device=DEV)
    ht_ho = (H_EP - (torch.arange(2000, device=DEV) % H_EP)).float()[None, :, None].expand(J, 2000, 1)
    hn_ho = ht_ho - 1.0
    pitch = tS[:, :N, 1].abs()
    has_fall = (pitch > 1.5).sum(1) >= 200

    print(f"=== PART B: Real HalfCheetah ep 39 ({J} lives: {[L['name'] for L in lives]}) ===")
    da_eval = vmap(lambda p, ns, h, da: bare_va_da_fn(tpl_va, p, ns, h, da))
    plain_lvl_var_hc = None
    for label, kind, steps, l2, hold_lvl in (
        ("plain   1x (6k)",             "plain",  6000, 1e-4, False),
        ("sobolev 1x (6k)",             "sob",    6000, 1e-4, False),
        ("sobolev 2x (12k)",            "sob",   12000, 1e-4, False),
        ("sobolev 4x (24k)",            "sob",   24000, 1e-4, False),
        ("sobolev 4x (24k, L2=0)",      "sob",   24000, 0.0,  False),
        ("sobolev 1x (sig0=plain_res)", "sob",    6000, 1e-4, True),
        ("sobolev 4x (sig0=plain_res)", "sob",   24000, 1e-4, True),
    ):
        ts = time.time()
        P = {k: v.clone() for k, v in P_init.items()}
        M1 = {k: torch.zeros_like(v) for k, v in P.items()}
        M2 = {k: torch.zeros_like(v) for k, v in P.items()}
        gen = torch.Generator(device=DEV).manual_seed(17)
        if kind == "plain":
            def loss_p(p, ns, nsn, da, r, ht, hn):
                vt = bare_va_value_fn(tpl_va, p, ns, ht)
                vn = bare_va_value_fn(tpl_va, p, nsn, hn).detach()
                res = vt + bare_va_da_fn(tpl_va, p, ns, ht, da) - r - vn
                reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
                return 0.5 * res.square().mean() + 0.5 * l2 * reg
            g_fn = vmap(torch.func.grad(loss_p))
            for t in range(1, steps + 1):
                at = torch.randint(N, (J, 256), generator=gen, device=DEV)
                lr = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / steps)) + 1e-5
                g = g_fn(P, tNS[lane, at], tNSn[lane, at], da_rows[lane, at], tR[lane, at], Ht[lane, at], Hn[lane, at])
                adam_step(P, g, M1, M2, t, lr)
            # Measure plain's own full-tape level residual variance per life
            res_sq = torch.zeros(J, device=DEV)
            for ck in range(0, N, 5000):
                rc = (v_eval(P, tNS[:, ck:ck+5000], Ht[:, ck:ck+5000])
                      + da_eval(P, tNS[:, ck:ck+5000], Ht[:, ck:ck+5000], da_rows[:, ck:ck+5000])
                      - tR[:, ck:ck+5000] - v_eval(P, tNSn[:, ck:ck+5000], Hn[:, ck:ck+5000]))
                res_sq += rc.square().sum(1)
            plain_lvl_var_hc = (res_sq / N)[:, None].clamp(min=VAR_FLOOR)
            s0_str = f" | plain_res_rms med={np.median(plain_lvl_var_hc.sqrt().cpu().numpy()):.2f}"
        else:
            ema_v = torch.ones(J, 18, device=DEV)
            def loss_s(p, ns, da, ht, tl, tg, iv):
                def fl(x):
                    y = bare_va_value_fn(tpl_va, p, x, ht) + bare_va_da_fn(tpl_va, p, x, ht, da)
                    return y.sum(), y
                lg, ll = torch.func.grad(fl, has_aux=True)(ns)
                ms = torch.cat(((ll - tl).square().mean().unsqueeze(0), (lg - tg).square().mean(0)))
                reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
                return 0.5 * (iv * ms).sum() + 0.5 * l2 * reg, ms.detach()
            g_fn = vmap(torch.func.grad(loss_s, has_aux=True))
            for t in range(1, steps + 1):
                at = torch.randint(N, (J, 256), generator=gen, device=DEV)
                vn, vg = vbg_fn({k: v.detach() for k, v in P.items()}, tNSn[lane, at], Hn[lane, at])
                tl = (tR[lane, at] + vn).detach()
                tg = (rj_all[lane, at] + torch.einsum("jbki,jbk->jbi", jn_all[lane, at], vg)).detach()
                var_use = ema_v.clamp(min=VAR_FLOOR).clone()
                if hold_lvl:
                    var_use[:, :1] = plain_lvl_var_hc
                g, ms = g_fn(P, tNS[lane, at], da_rows[lane, at], Ht[lane, at], tl, tg, 1.0 / var_use)
                ema_v.copy_(ms) if t == 1 else ema_v.lerp_(ms, max(EMA_BETA, 1.0 / t))
                lr = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / steps)) + 1e-5
                adam_step(P, g, M1, M2, t, lr)
            s0_str = f" | sig0_ema={np.median(ema_v[:, 0].sqrt().cpu().numpy()):.2f}"

        v0 = v_eval(P, norm(s0_last5), h1000).mean(1).cpu().numpy()
        vn_ho, vg_ho = vbg_fn(P, tNSn[:, N:], hn_ho)
        tg_ho = rj_ho + torch.einsum("jbki,jbk->jbi", jn_ho, vg_ho)
        ll_ho, lg_ho = lhs_vg_fn(P, tNS[:, N:], da_ho, ht_ho)
        e_rms = (tR[:, N:] + vn_ho - v_eval(P, tNS[:, N:], ht_ho)).square().mean(1).sqrt().cpu().numpy()
        res_ho_rms = (ll_ho - tR[:, N:] - vn_ho).square().mean(1).sqrt().cpu().numpy()
        mse_g = (lg_ho - tg_ho).square().mean(1)
        var_g = tg_ho.var(1).clamp(min=1e-8)
        r2_medc = (1.0 - mse_g / var_g).median(1).values.cpu().numpy()
        fgs = []
        for j in range(J):
            if has_fall[j]:
                idx_d = (pitch[j] > 1.5).nonzero(as_tuple=False).squeeze(-1)[:256]
                idx_u = (pitch[j] < 0.5).nonzero(as_tuple=False).squeeze(-1)[-256:]
                xd, xu = tS[j : j + 1, idx_d], tS[j : j + 1, idx_u]
                nd = ((xd - om[j : j + 1]) / os_[j : j + 1]).clamp(-10, 10)
                nu = ((xu - om[j : j + 1]) / os_[j : j + 1]).clamp(-10, 10)
                pj = {k: v[j : j + 1] for k, v in P.items()}
                fgs.append(float((v_eval(pj, nd, torch.full((1, xd.shape[1], 1), 500.0, device=DEV)).mean()
                                  - v_eval(pj, nu, torch.full((1, xu.shape[1], 1), 500.0, device=DEV)).mean()).item()))
        print(f"  {label:28s}: V0/ret med={np.median(v0/ret_last5):.3f} (mean {np.mean(v0/ret_last5):.3f}) | fall@h500 med={np.median(fgs):+6.0f} | ho_res={np.median(res_ho_rms):4.2f} (noA {np.median(e_rms):4.2f}) | ho_slope_R2 med_c={np.median(r2_medc):+.3f}{s0_str} ({time.time()-ts:.1f}s)")
    print(f"  Part B finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    configure_runtime()
    part_a_ut1()
    part_b_halfcheetah()
