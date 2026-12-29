"""UT1 contrasts (a) and (b) for Sobolev level sag (Lead 6c59ee7a, emergence check 7f2ae0af).

Exact same synthetic 2-basin MDP (UT1: V_up(1000)=7984, fall(500)=-4067, dV/ds0=+10.0), same seed=7
tape, same seed=11 BareVANet(2, 1, 64) init, same seed=17 minibatch stream, L2=1e-4, cosine lr
2e-3 -> 1e-5, grad_clip=10.0 as sobolev_level_sag_v1.py (job 50056).

Contrasts (1x = 2k steps, 4x = 8k steps):
  - Reference: learnt 1 + 2 working sizes (exact replay of 50056).
  - (a) cov C (NO learnt sizes): loss = 0.5 * mean(e^2 + g' C g) + 0.5 * L2 * ||w||^2, where e is
        the level miss, g is the slope miss in normalized inputs ns, and C = Cov(ns) is the
        covariance (correlation) matrix of the normalized rows.
        SET BY HAND (not derived from a belief, per 7f2ae0af): C = spread of the rows.
  - (b) tenth_sig0 (diagnosis only): learnt slope sizes ema_v[1:], level size held at a tenth of
        the learnt one (sig0_use = 0.1 * sig0_ema, i.e. var0_use = 0.01 * ema_v[0]).

Fixed reading rule (Lead 6c59ee7a, before running):
  - (a) gives V_up(1000) and fall(500) within [0.95, 1.05] of true with slope error (grid_rmse)
    no worse than learnt sizes => run (a) on ep 39 at .03 against both lessons (bar as before).
  - If (a) fails on fall(500) only => it is the jump and not the learnt sizes.
  - Lead's guess for (a): start value 0.97, fall 0.85.

Pre-registered guesses (Neon, before running):
  COV-P1 ((a) cov C): V_up(1000) in [0.97, 1.02] at both 1x and 4x (85%); fall(500) in [0.95, 1.02]
         at 1x and 4x (75%) because removing the 1/0.01^2 blow-up on the flat binary coordinate s1
         stops the jump from being ironed out; grid_rmse <= learnt (<= 0.76 at 1x, <= 0.35 at 4x) (70%).
  COV-P2 ((b) tenth_sig0): lifts V_up(1000) to [0.96, 1.02] at 1x/4x (85%) and lifts fall(500) at 1x
         to [0.88, 0.99], but at 4x fall(500) still erodes (< 0.90) if sig2 collapses near 0.01 (65%).

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/sobolev_ut1_cov_v1.py
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from cleanrl.one_life_neural_v5_lives import make_mlp  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

DEV = torch.device("cuda")
H_EP = 1000
EMA_BETA = 0.02
VAR_FLOOR = 1e-4
L2_LAMBDA = 1e-4


class BareVANet(nn.Module):
    def __init__(self, obs_dim: int = 2, act_dim: int = 1, width: int = 64):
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
def main():
    t0 = time.time()
    configure_runtime()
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

    # Exact row covariance C = Cov(ns) in normalized inputs (correlation matrix; set by hand per 7f2ae0af)
    ns_c = ns_all[0] - ns_all[0].mean(0, keepdim=True)
    C_cov = (ns_c.T @ ns_c) / float(N)
    print(f"UT1 row covariance C = Cov(ns) (SET BY HAND, N={N}):")
    print(f"  [[{C_cov[0,0].item():+.4f}, {C_cov[0,1].item():+.4f}], [{C_cov[1,0].item():+.4f}, {C_cov[1,1].item():+.4f}]]")

    # Unit check: coordinate-invariance of g' C g under random invertible linear map M
    M = torch.tensor([[1.7, -0.6], [0.4, 2.3]], device=DEV, dtype=torch.float64)
    g_chk = torch.tensor([3.2, -1.9], device=DEV, dtype=torch.float64)
    C64 = C_cov.double()
    q_orig = float(g_chk @ C64 @ g_chk)
    g_rot = torch.linalg.solve(M.T, g_chk)
    C_rot = M @ C64 @ M.T
    q_rot = float(g_rot @ C_rot @ g_rot)
    assert abs(q_orig - q_rot) < 1e-12 * max(abs(q_orig), 1.0), f"Invariance check failed: {q_orig} vs {q_rot}"
    print(f"[CHECK] Linear-coordinate invariance of g'Cg: |orig - rot| = {abs(q_orig - q_rot):.2e}")

    torch.manual_seed(11)
    with torch.enable_grad():
        tpl = BareVANet(2, 1, 64).to(DEV)
    P_init1 = {k: v.detach().clone() for k, v in stack_module_state([tpl])[0].items()}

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
    s_grid = torch.stack([torch.linspace(0.0, 4.0, 41, device=DEV), torch.zeros(41, device=DEV)], dim=-1)
    ns_grid = ((s_grid - om[0]) / os_[0]).clamp(-10, 10)
    h_grid = torch.full((41, 1), 500.0, device=DEV)
    true_v, true_fall, true_sl = 7984.0, -4067.0, 10.0

    def eval_arm(p0, label, extra, elapsed):
        ev = lambda sr, hv: float(bare_va_value_fn(tpl, p0, ((sr - om) / os_).clamp(-10, 10)[0], torch.full((1, 1), float(hv), device=DEV)).item())
        v1000 = ev(s_up, 1000)
        fall500 = ev(s_bk, 500) - ev(s_up, 500)
        sl = (ev(s_up2, 500) - ev(s_up, 500)) / 0.5
        def fv_g(x):
            return bare_va_value_fn(tpl, p0, x, h_grid).sum()
        g_grid = torch.func.grad(fv_g)(ns_grid)[:, 0] / os_[0, 0, 0]
        sl_rmse = float((g_grid - true_sl).square().mean().sqrt().item())
        res_ev = (bare_va_value_fn(tpl, p0, ns_all[0], Ht[0])
                  + bare_va_da_fn(tpl, p0, ns_all[0], Ht[0], da_all[0])
                  - R[0] - bare_va_value_fn(tpl, p0, nsn_all[0], Hn[0]))
        res_rms = float(res_ev.square().mean().sqrt().item())
        print(f"  {label:28s}: V_up(1000)={v1000:7.0f} ({v1000/true_v:.3f}x) | fall(500)={fall500:7.0f} ({fall500/true_fall:.3f}x) | dV/ds0={sl:+6.2f} (grid_rmse={sl_rmse:4.2f}) | res_rms={res_rms:5.2f}{extra} ({elapsed:.1f}s)")
        return dict(v_rat=v1000 / true_v, f_rat=fall500 / true_fall, sl_rmse=sl_rmse, res_rms=res_rms)

    print(f"\n=== UT1 CONTRASTS (a) & (b) (True: V_up(1000)={true_v:.0f}, fall(500)={true_fall:.0f}, dV/ds0={true_sl:+.2f}) ===")
    results = {}

    # 1. Run learnt + (b) tenth_sig0 paired in J=2 vmap (exact same seed=17 draws as J=1!)
    def loss_weighted(p, ns, da, ht, tl, tg, iv):
        def fl(x):
            y = bare_va_value_fn(tpl, p, x, ht) + bare_va_da_fn(tpl, p, x, ht, da)
            return y.sum(), y
        lg, ll = torch.func.grad(fl, has_aux=True)(ns)
        ms = torch.cat(((ll - tl).square().mean().unsqueeze(0), (lg - tg).square().mean(0)))
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * (iv * ms).sum() + 0.5 * L2_LAMBDA * reg, ms.detach()
    g_weighted = vmap(torch.func.grad(loss_weighted, has_aux=True))

    def loss_cov(p, ns, da, ht, tl, tg):
        def fl(x):
            y = bare_va_value_fn(tpl, p, x, ht) + bare_va_da_fn(tpl, p, x, ht, da)
            return y.sum(), y
        lg, ll = torch.func.grad(fl, has_aux=True)(ns)
        e = ll - tl
        dg = lg - tg
        quad = ((dg @ C_cov) * dg).sum(-1)
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * (e.square() + quad).mean() + 0.5 * L2_LAMBDA * reg, torch.stack((e.square().mean(), quad.mean())).detach()
    g_cov = vmap(torch.func.grad(loss_cov, has_aux=True))

    for tag, steps in (("1x (2k)", 2000), ("4x (8k)", 8000)):
        # Paired J=2: lane 0 = learnt, lane 1 = (b) tenth_sig0 (var0_use = 0.01 * ema_v[0])
        ts = time.time()
        P = {k: v.expand(2, *v.shape[1:]).clone() for k, v in P_init1.items()}
        M1 = {k: torch.zeros_like(v) for k, v in P.items()}
        M2 = {k: torch.zeros_like(v) for k, v in P.items()}
        ema_v = torch.ones(2, 3, device=DEV)
        gen = torch.Generator(device=DEV).manual_seed(17)
        for t in range(1, steps + 1):
            at1 = torch.randint(N, (1, 512), generator=gen, device=DEV)
            at2 = at1.expand(2, 512)
            ns_b, nsn_b = ns_all[0, at2], nsn_all[0, at2]
            da_b, r_b = da_all[0, at2], R[0, at2]
            ht_b, hn_b = Ht[0, at2], Hn[0, at2]
            vn, vg = vbg_fn({k: v.detach() for k, v in P.items()}, nsn_b, hn_b)
            tl = (r_b + vn).detach()
            tg = (rj_ns[0, at2] + torch.einsum("jbki,jbk->jbi", jn_ns[0, at2], vg)).detach()
            var_use = ema_v.clamp(min=VAR_FLOOR).clone()
            var_use[1, 0] = (0.01 * ema_v[1, 0]).clamp(min=VAR_FLOOR)  # (b): sig0_use = 0.1 * learnt sig0
            g, ms = g_weighted(P, ns_b, da_b, ht_b, tl, tg, 1.0 / var_use)
            ema_v.copy_(ms) if t == 1 else ema_v.lerp_(ms, max(EMA_BETA, 1.0 / t))
            lr = 2e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / steps)) + 1e-5
            adam_step(P, g, M1, M2, t, lr)
        dt = time.time() - ts
        results[f"learnt_{tag}"] = eval_arm(
            {k: v[0] for k, v in P.items()}, f"learnt     {tag}",
            f" | sig={np.round(ema_v[0].sqrt().cpu().numpy(), 3).tolist()}", dt,
        )
        results[f"tenth_{tag}"] = eval_arm(
            {k: v[1] for k, v in P.items()}, f"(b) 0.1*s0 {tag}",
            f" | sig={np.round(ema_v[1].sqrt().cpu().numpy(), 3).tolist()}", dt,
        )

        # (a) cov C: NO learnt sizes
        ts = time.time()
        Pc = {k: v.clone() for k, v in P_init1.items()}
        M1c = {k: torch.zeros_like(v) for k, v in Pc.items()}
        M2c = {k: torch.zeros_like(v) for k, v in Pc.items()}
        gen = torch.Generator(device=DEV).manual_seed(17)
        last_parts = None
        for t in range(1, steps + 1):
            at1 = torch.randint(N, (1, 512), generator=gen, device=DEV)
            ns_b, nsn_b = ns_all[0, at1], nsn_all[0, at1]
            da_b, r_b = da_all[0, at1], R[0, at1]
            ht_b, hn_b = Ht[0, at1], Hn[0, at1]
            vn, vg = vbg_fn({k: v.detach() for k, v in Pc.items()}, nsn_b, hn_b)
            tl = (r_b + vn).detach()
            tg = (rj_ns[0, at1] + torch.einsum("jbki,jbk->jbi", jn_ns[0, at1], vg)).detach()
            g, parts = g_cov(Pc, ns_b, da_b, ht_b, tl, tg)
            last_parts = parts[0]
            lr = 2e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / steps)) + 1e-5
            adam_step(Pc, g, M1c, M2c, t, lr)
        dt = time.time() - ts
        results[f"cov_{tag}"] = eval_arm(
            {k: v[0] for k, v in Pc.items()}, f"(a) cov C  {tag}",
            f" | e2={last_parts[0].item():.1f} gCg={last_parts[1].item():.1f}", dt,
        )

    print("\n--- Fixed Reading Check (Lead 6c59ee7a) ---")
    for tag in ("1x (2k)", "4x (8k)"):
        rc, rl = results[f"cov_{tag}"], results[f"learnt_{tag}"]
        ok_v = 0.95 <= rc["v_rat"] <= 1.05
        ok_f = 0.95 <= rc["f_rat"] <= 1.05
        ok_s = rc["sl_rmse"] <= rl["sl_rmse"]
        verdict = "PASS -> run (a) on ep39" if (ok_v and ok_f and ok_s) else (
            "FAIL ON FALL ONLY (jump, not sizes)" if (ok_v and not ok_f and ok_s) else "FAIL"
        )
        print(f"  {tag}: V_up={rc['v_rat']:.3f} ({'OK' if ok_v else 'NO'}), fall={rc['f_rat']:.3f} ({'OK' if ok_f else 'NO'}), grid_rmse={rc['sl_rmse']:.2f} vs learnt {rl['sl_rmse']:.2f} ({'OK' if ok_s else 'NO'}) => {verdict}")
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
