"""S1 (Lead 58220fa9): Separate even/odd halves with first-order Bellman (Sobolev) bare_1side.

Asks the one-sided Bellman residual to hold not only AT each lived row (rho = 0, using real pay and
real landing) but also to first order AROUND it (d rho / d ns = 0 in the 17 normalized state coords),
using the frozen whole-tape body net and frozen actor only for the one-turn derivative at the lived s
(m'(s) included, Vbar stopped, zero made-up places, zero rollouts):
    rho(ns) = V(ns, h) + h g(ns, h).da - rhat(ns, u(ns)) - Vbar(norm(s_next + fhat(ns, u(ns)) - fhat_lived), h-1)
with da = (a - m(s_lived)) held fixed and u(ns) = clip(m(ns) + da, -1, 1).

Weights between the 1 + 17 parts: a learnt noise size sigma_m per part (1 level + 17 normalized state
coordinates), updated via unbiased EMA of E[e_m^2].
EXPLICIT NOTE (Astra / Lead item 68): the body's derivative comes from the same tape, so the 1 + 17
parts are NOT independent readings; these learnt sizes are a working choice of weights, not an
independent Gaussian likelihood.

Setup (exact T1 harness, job 50044, for direct comparison):
  - 23 old lives at ep 39 (N = 40,000 causal rows = 20 even + 20 odd eps), whole-tape (512, 512) body.
  - Sobolev A_even trains on the 20 even eps; Sobolev B_odd trains on the 20 odd eps (fused J=46 vmap
    for fast double-backward; independent birth seeds 101 vs 202 and row-order seeds 17 vs 29).
  - Exact 4-term Astra split via bit-exact MuJoCo state-copy probe (measurement only; 24 eps/life,
    float64 sums, tables printed before assertions).

Pre-registered guesses (Neon, written before running):
  S1-P1 (Halves slope cosine on S_cal): rises from T1 plain's 0.404 into [0.52, 0.72] (65%);
        corr(V_A, V_B) > 0.96 (80%).
  S1-P2 (TWIN/OWN CRITIC ratio & OWN magnitude): TWIN/OWN |mean| rises from 0.300 (|med| 0.461) into
        [0.45, 0.75] (60%) as row luck falls, and OWN CRITIC median shrinks >= 20% vs T1's -595 (55%).
  S1-P3 (Failure-mode diagnostics): learnt sigma_k varies > 5x across the 17 coords (highest on
        contact-coupled velocities/pitch); slope target RMS grows 3x-25x from h in [1..100] to [600..900] (65%).
  S1-P4 (Runtime): ~3.5-5.5 min on 2 CPU threads (fused J=46 Sobolev double-backward + 24 eps/life sim).

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/sobolev_halves_v1.py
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
STEP_SIZE = 0.1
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


def precompute_body_jacobians(one_act, P_act, tpl_plain, F_plain, y0, y1, om, os_, tNS, tS, tA_in, tN, chunk=250, run_ut=True):
    """Precompute exact r_jac (J, N, 17) = d rhat/d ns and J_ns (J, N, 17, 17) = d ns'_hat/d ns (with m'(s)).
    Uses u(ns) = a_lived + 1_{|a_lived|<1} * (m(ns) - m(ns_lived)) so value at ns_lived is bit-exact a_lived
    and derivative is exact m'(s) on interior acts and 0 on rail-clipped acts (zero ULP knife-edge flips).
    """
    t0 = time.time()
    J, N = tNS.shape[0], tNS.shape[1]
    r_jac = torch.empty(J, N, 17, dtype=torch.float32, device=DEV)
    J_ns = torch.empty(J, N, 17, 17, dtype=torch.float32, device=DEV)

    nsn_unclamped = (tN - om) / os_
    mask_n = (nsn_unclamped.abs() < 10.0).float()  # (J, N, 17)
    mask_a = (tA_in.abs() < 1.0 - 1e-5).float()    # (J, N, 6)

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
    # UT0: Verify precomputed (r_jac, J_ns) against direct end-to-end autograd on 32 real rows of life 0!
    with torch.enable_grad():
        tpl_chk = BareVANet(17, 6, 64).to(DEV)
        nn.init.normal_(tpl_chk.v_net[-1].weight, std=0.05)
        p_chk = dict(tpl_chk.named_parameters())
        p_act0 = {k: v[0] for k, v in P_act.items()}
        F0 = {k: v[0] for k, v in F_plain.items()}
        y0_0, y1_0, om0, os0 = y0[0, 0], y1[0, 0], om[0, 0], os_[0, 0]
        idx_chk = torch.arange(100, 132, device=DEV)
        ns_chk = tNS[0, idx_chk].detach().clone().requires_grad_(True)
        a_chk = tA_in[0, idx_chk].detach()
        ma_chk = mask_a[0, idx_chk].detach()
        s_next_chk = tN[0, idx_chk].detach()
        hn_chk = (H_EP - 1 - (idx_chk % H_EP)).float()[:, None]
        m_c = functional_call(one_act, (p_act0, {}), (ns_chk,)).clamp(-1.0, 1.0)
        u_c = a_chk + ma_chk * (m_c - m_c.detach())
        y_c = functional_call(tpl_plain, (F0, {}), (torch.cat((ns_chk, u_c), dim=-1),)) * y1_0 + y0_0
        fhat_c = (om0 + os0 * ns_chk) + y_c[:, :17]
        s_land_c = s_next_chk + (fhat_c - fhat_c.detach())
        ns_land_c = ((s_land_c - om0) / os0).clamp(-10.0, 10.0)
        rhs_c = y_c[:, 17] + bare_va_value_fn(tpl_chk, p_chk, ns_land_c, hn_chk)
        grad_direct = torch.autograd.grad(rhs_c.sum(), ns_chk)[0]
        ns_next_c = ((s_next_chk - om0) / os0).clamp(-10.0, 10.0).detach().requires_grad_(True)
        vbar_g_c = torch.autograd.grad(bare_va_value_fn(tpl_chk, p_chk, ns_next_c, hn_chk).sum(), ns_next_c)[0]
        grad_pre = r_jac[0, idx_chk] + torch.einsum("bki,bk->bi", J_ns[0, idx_chk], vbar_g_c)
        err_ut0 = float((grad_direct - grad_pre).abs().max().item())
        scale_ut0 = float(grad_direct.abs().max().item())
    assert err_ut0 < 1e-3 * max(scale_ut0, 1.0), f"UT0 Jacobian mismatch: err={err_ut0}, scale={scale_ut0}"
    # Body Jacobian norms diagnostic (sample 5,000 recent rows across all lives)
    J_samp = J_ns[:, -5000:].reshape(-1, 17, 17)
    sv = torch.linalg.svdvals(J_samp[:20000])[:, 0].cpu().numpy()
    print(f"  precomputed (r_jac, J_ns) for {J}x{N} rows in {time.time() - t0:.1f}s | [UT0] end-to-end autograd err={err_ut0:.2e} (scale {scale_ut0:.1f})")
    print(f"  body ||J_ns||_2 (spectral norm): med={np.median(sv):.2f}, p90={np.percentile(sv, 90):.2f}, p99={np.percentile(sv, 99):.2f}, frac(>2)={(sv > 2).mean():.2f}, frac(>5)={(sv > 5).mean():.3f}")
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
    n_eps = N // H_EP
    assert all(L["n"] == N for L in lives) and N % H_EP == 0 and n_eps % 2 == 0
    print(f"Loaded J={J} old lives for ep {ep_num} (N={N} rows = {n_eps} eps -> {n_eps // 2} even + {n_eps // 2} odd)")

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

    ep_ids = torch.arange(N, device=DEV) // H_EP
    idx_even = (ep_ids % 2 == 0).nonzero(as_tuple=False).squeeze(-1)
    idx_odd = (ep_ids % 2 == 1).nonzero(as_tuple=False).squeeze(-1)
    assert idx_even.numel() == idx_odd.numel() == N // 2 and torch.isin(idx_even, idx_odd).sum().item() == 0

    # --- 1. Fit ONE whole-tape plain (512, 512) body net on ALL 0..N-1 ---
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

    # --- 2. Precompute exact body+actor Jacobians (r_jac, J_ns) ONCE ---
    r_jac_all, J_ns_all = precompute_body_jacobians(
        one_act, P_act, tpl_plain, F_plain, y0, y1, om, os_, tNS[:, :N], tS[:, :N], tA[:, :N], tN[:, :N], chunk=250
    )
    del x_all, y_all
    torch.cuda.empty_cache()

    # --- 3. Train Sobolev A_even (even eps) and B_odd (odd eps) in ONE fused J=46 vmap ---
    t_c0 = time.time()
    torch.manual_seed(101)
    with torch.enable_grad():
        va_A_list = [BareVANet(17, 6, 256).to(DEV) for _ in range(J)]
    P_A_init = {k: v.detach().clone() for k, v in stack_module_state(va_A_list)[0].items()}
    tpl_va = va_A_list[0]
    del va_A_list

    torch.manual_seed(202)
    with torch.enable_grad():
        va_B_list = [BareVANet(17, 6, 256).to(DEV) for _ in range(J)]
    P_B_init = {k: v.detach().clone() for k, v in stack_module_state(va_B_list)[0].items()}
    del va_B_list

    w0_A, w0_B = P_A_init["v_net.0.weight"].flatten(1), P_B_init["v_net.0.weight"].flatten(1)
    init_cos = (w0_A * w0_B).sum(1) / (w0_A.norm(dim=1) * w0_B.norm(dim=1))
    assert float(init_cos.abs().max().item()) < 0.15
    print(f"  init check: mean cos(v_net.0.weight A, B) = {init_cos.mean():+.4f} (max |cos| = {init_cos.abs().max():.4f})")

    # Fuse A (0..J-1) and B (J..2J-1) into J2 = 46 batch for full GPU occupancy during double-backward!
    P_both = {k: torch.cat((P_A_init[k], P_B_init[k]), dim=0).contiguous() for k in P_A_init}
    del P_A_init, P_B_init
    torch.cuda.empty_cache()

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

    grad_sob_fn = vmap(torch.func.grad(loss_sobolev_one, has_aux=True))

    M1 = {k: torch.zeros_like(v) for k, v in P_both.items()}
    M2 = {k: torch.zeros_like(v) for k, v in P_both.items()}
    ema_var = torch.ones(2 * J, 18, device=DEV)
    gen_A = torch.Generator(device=DEV).manual_seed(17)
    gen_B = torch.Generator(device=DEV).manual_seed(29)
    n_half = idx_even.numel()
    lane2 = torch.cat((lane, lane), dim=0)  # maps 0..J-1 -> 0..J-1 and J..2J-1 -> 0..J-1

    t_loop0 = time.time()
    for t in range(1, CRITIC_STEPS + 1):
        at_A = idx_even[torch.randint(n_half, (J, CRITIC_BATCH), generator=gen_A, device=DEV)]
        at_B = idx_odd[torch.randint(n_half, (J, CRITIC_BATCH), generator=gen_B, device=DEV)]
        at = torch.cat((at_A, at_B), dim=0)  # (2J, B)

        ns_b = tNS[lane2, at]
        nsn_b = tNSn[lane2, at]
        da_b = da_rows[lane2, at]
        r_b = tR[lane2, at]
        ht_b = Ht_all[lane2, at]
        hn_b = Hn_all[lane2, at]
        rj_b = r_jac_all[lane2, at]
        jn_b = J_ns_all[lane2, at]

        # Stopped target level and stopped target slope
        P_det = {k: v.detach() for k, v in P_both.items()}
        vn_b, vg_b = vbar_vg_fn(P_det, nsn_b, hn_b)
        targ_lvl = (r_b + vn_b).detach()
        targ_grad = (rj_b + torch.einsum("jbki,jbk->jbi", jn_b, vg_b)).detach()

        inv_var = 1.0 / ema_var.clamp(min=VAR_FLOOR)
        g, mse_b = grad_sob_fn(P_both, ns_b, da_b, ht_b, targ_lvl, targ_grad, inv_var)
        # Update unbiased EMA of per-part residual variance (exact profile MLE fixed point)
        beta = max(EMA_BETA, 1.0 / t)
        if t == 1:
            ema_var.copy_(mse_b)
        else:
            ema_var.lerp_(mse_b, beta)

        lr = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / CRITIC_STEPS)) + 1e-5
        adam_step(P_both, g, M1, M2, t, lr, grad_clip=10.0)
        if t in (100, 500, 1000, 2000, 3000, 4000, 5000, 6000):
            ms_step = (time.time() - t_loop0) * 1000.0 / t
            dv_rms = float(vg_b.square().mean().sqrt().item())
            tg_rms = float(targ_grad.square().mean().sqrt().item())
            s_now = ema_var.clamp(min=VAR_FLOOR).sqrt()
            print(f"    step {t:4d} ({ms_step:5.1f} ms/st): rms(dV/dns)={dv_rms:7.2f} | rms(targ_g)={tg_rms:7.2f} | sig0={s_now[:, 0].median().item():6.2f} | sig_c med={s_now[:, 1:].median().item():6.2f} max={s_now[:, 1:].max().item():7.1f}", flush=True)

    del M1, M2, grad_sob_fn
    P_A = {k: v[:J].detach().clone() for k, v in P_both.items()}
    P_B = {k: v[J:].detach().clone() for k, v in P_both.items()}
    sig_A = ema_var[:J].clamp(min=VAR_FLOOR).sqrt().cpu().numpy()  # (J, 18)
    sig_B = ema_var[J:].clamp(min=VAR_FLOOR).sqrt().cpu().numpy()
    del P_both
    torch.cuda.empty_cache()
    print(f"  both half-tape Sobolev critics trained (fused) in {time.time() - t_c0:.1f}s")

    # Print learnt noise sizes (1 + 17) and slope target sizes by turns left h!
    sig_pool = 0.5 * (sig_A + sig_B)
    print("\n--- Learnt Gaussian noise sizes sigma_m (median across 23 lives; level + 17 normalized coords) ---")
    print(f"  level sigma_0: med={np.median(sig_pool[:, 0]):.2f} (mean {sig_pool[:, 0].mean():.2f})")
    coord_s = "  coords: " + ", ".join(f"{OBS_NAMES[k]}={np.median(sig_pool[:, k + 1]):.1f}" for k in range(17))
    print(coord_s)
    print(f"  coord sigma summary: min_med={np.median(sig_pool[:, 1:], 0).min():.2f}, med_med={np.median(np.median(sig_pool[:, 1:], 0)):.2f}, max_med={np.median(sig_pool[:, 1:], 0).max():.2f} (max/min={np.median(sig_pool[:, 1:], 0).max()/max(np.median(sig_pool[:, 1:], 0).min(), 1e-6):.1f}x)")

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

    vn_ho, vg_ho = vbar_vg_fn(P_A, nsn_ho, hn_ho)
    tl_ho = R_ho + vn_ho
    tg_ho = r_jac_ho + torch.einsum("jbki,jbk->jbi", J_ns_ho, vg_ho)
    ll_ho, lg_ho = lhs_vg_fn(P_A, ns_ho, da_ho, ht_ho)
    print("  Held-out 2,000 rows (N..N+2000): slope & level R^2 and target RMS by turns left h [sob A_even]:")
    for lbl, mk in [("ALL [1..1000]", h_ho_1d >= 1)] + [(f"h in [{lo:3d},{hi:4d})", (h_ho_1d >= lo) & (h_ho_1d < hi)) for lo, hi in ((1, 100), (100, 300), (300, 600), (600, 900), (900, 1001))]:
        trms = tg_ho[:, mk].square().mean((1, 2)).sqrt().cpu().numpy()
        lrms = lg_ho[:, mk].square().mean((1, 2)).sqrt().cpu().numpy()
        erms = (lg_ho[:, mk] - tg_ho[:, mk]).square().mean((1, 2)).sqrt().cpu().numpy()
        # Total slope R^2 = 1 - sum_k MSE_k / sum_k Var_k(tg) and median across 17 coords of per-coord R^2_k
        mse_g = (lg_ho[:, mk] - tg_ho[:, mk]).square().mean(1)  # (J, 17)
        var_g = tg_ho[:, mk].var(1).clamp(min=1e-8)             # (J, 17)
        r2_g_tot = (1.0 - mse_g.sum(1) / var_g.sum(1)).cpu().numpy()
        r2_g_medc = (1.0 - mse_g / var_g).median(1).values.cpu().numpy()
        # Level R^2 (raw target and h-normalized rate target ll/h vs tl/h so h-ramp doesn't inflate R^2)
        h_mk = ht_ho[:, mk, 0]
        r2_lvl = (1.0 - (ll_ho[:, mk] - tl_ho[:, mk]).square().mean(1) / tl_ho[:, mk].var(1).clamp(min=1e-8)).cpu().numpy()
        r2_rate = (1.0 - ((ll_ho[:, mk] - tl_ho[:, mk]) / h_mk).square().mean(1) / (tl_ho[:, mk] / h_mk).var(1).clamp(min=1e-8)).cpu().numpy()
        print(f"    {lbl:15s}: targ_rms={np.median(trms):6.1f} | lhs_rms={np.median(lrms):6.1f} | err_rms={np.median(erms):6.1f} | slope_R2 tot={np.median(r2_g_tot):+.3f} (med_c {np.median(r2_g_medc):+.3f}) | lvl_R2={np.median(r2_lvl):+.3f} (rate {np.median(r2_rate):+.3f})")
    del r_jac_all, J_ns_all, da_rows, r_jac_ho, J_ns_ho, tg_ho, lg_ho, vg_ho, tl_ho, ll_ho, vn_ho
    torch.cuda.empty_cache()

    P_crit = (P_A, P_B)
    v_eval = vmap(lambda p, ns, h: bare_va_value_fn(tpl_va, p, ns, h))

    # --- 4. Offline diagnostics & agreement ---
    print("\n--- Offline diagnostics & Sobolev A_even / B_odd agreement ---")
    s0_last5 = tS[:, N - 5000 : N : H_EP]
    ret_last5 = np.array([L["er"][ep_num - 4 : ep_num + 1].mean() for L in lives])
    h1000 = torch.full((J, 5, 1), float(H_EP), device=DEV)
    S_ho, R_ho, Sn_ho = tS[:, N : N + 2000], tR[:, N : N + 2000], tN[:, N : N + 2000]
    ho_ret = R_ho.view(J, 2, H_EP).sum(2).mean(1).cpu().numpy()
    h_ho = (H_EP - (torch.arange(2000, device=DEV) % H_EP)).float()[None, :, None].expand(J, 2000, 1)
    hn_ho = h_ho - 1.0

    for idx_c, cname in enumerate(("A_even", "B_odd")):
        Pc = P_crit[idx_c]
        v0 = v_eval(Pc, norm(s0_last5), h1000).mean(1).cpu().numpy()
        vt_ho = v_eval(Pc, norm(S_ho), h_ho)
        vn_ho = v_eval(Pc, norm(Sn_ho), hn_ho)
        res_ho = (R_ho + vn_ho - vt_ho).view(J, 2, H_EP)
        e_rms = res_ho.square().mean((1, 2)).sqrt().cpu().numpy()
        b_over_ret = (res_ho.abs().sum(2).mean(1).cpu().numpy()) / np.maximum(np.abs(ho_ret), 100.0)
        print(f"  sob {cname:6s}: V0/ret med={np.median(v0/ret_last5):.2f} (mean {np.mean(v0/ret_last5):.2f}) | ho_e_rms med={np.median(e_rms):5.2f} | ho_B/ret med={np.median(b_over_ret):.2f}")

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
    gA_cal = slope_one(0, S_cal, m_cal, e_cal, h_cal_next)
    gB_cal = slope_one(1, S_cal, m_cal, e_cal, h_cal_next)
    unit_A = 1.0 / gA_cal.square().mean((1, 2), True).sqrt().clamp(min=1e-8)
    unit_B = 1.0 / gB_cal.square().mean((1, 2), True).sqrt().clamp(min=1e-8)

    gA_flat, gB_flat = gA_cal.flatten(1), gB_cal.flatten(1)
    cos_cal = ((gA_flat * gB_flat).sum(1) / (gA_flat.norm(dim=1) * gB_flat.norm(dim=1)).clamp(min=1e-12)).cpu().numpy()
    ratio_g = (gA_flat.norm(dim=1) / gB_flat.norm(dim=1).clamp(min=1e-12)).cpu().numpy()
    vA_cal, vB_cal = v_eval(P_A, norm(S_cal), h_cal_cur), v_eval(P_B, norm(S_cal), h_cal_cur)
    vA_c, vB_c = vA_cal - vA_cal.mean(1, True), vB_cal - vB_cal.mean(1, True)
    corr_V = ((vA_c * vB_c).sum(1) / (vA_c.norm(dim=1) * vB_c.norm(dim=1)).clamp(min=1e-12)).cpu().numpy()
    rms_A_eff = ((m_cal + STEP_SIZE * gA_cal * unit_A).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()
    rms_B_eff = ((m_cal + STEP_SIZE * gB_cal * unit_B).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()

    print(f"  S_cal cos(g_A, g_B): mean {cos_cal.mean():+.4f} ± {cos_cal.std(ddof=1)/J**0.5:.4f}, med {np.median(cos_cal):+.4f} (min {cos_cal.min():+.3f}, max {cos_cal.max():+.3f})")
    print(f"  S_cal ||g_A||/||g_B||: med {np.median(ratio_g):.3f} | corr(V_A, V_B): mean {corr_V.mean():.4f} (med {np.median(corr_V):.4f}) | post-clip rms: A={rms_A_eff.mean():.4f}, B={rms_B_eff.mean():.4f}")

    # --- 5. Simulator evaluation: 3 rollouts + 2 exact probe passes (24 eps/life, float64 sums) ---
    K = 3
    t_sim0 = time.time()
    env_roll = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=2)
    env_probe = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=1)
    verify_set_then_step(env_roll, env_probe, J * EPS)

    seeds_je = [5000 + e for _ in range(J) for e in range(EPS)]
    Z = torch.randn(H_EP, 2, 1, EPS, 6, generator=torch.Generator(device=DEV).manual_seed(9), device=DEV) * SIG

    G = np.zeros((J, K), dtype=np.float64)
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
    nA_x0 = torch.zeros(J, device=DEV)
    nB_x0 = torch.zeros(J, device=DEV)
    for t in range(H_EP):
        h_next = float(H_EP - 1 - t)
        x0, m0 = X0[t], M0[t]
        z0 = Z[t, 0].expand(J, EPS, 6)
        e0 = Z[t, 1].expand(J, EPS, 6)
        h_t = torch.full((J, EPS, 1), h_next, device=DEV)
        gA0 = slope_one(0, x0, m0, e0, h_t)
        gB0 = slope_one(1, x0, m0, e0, h_t)
        dot_x0 += (gA0 * gB0).sum((1, 2))
        nA_x0 += gA0.square().sum((1, 2))
        nB_x0 += gB0.square().sum((1, 2))
        tos = (
            (m0 + STEP_SIZE * gA0 * unit_A).clamp(-1, 1),
            (m0 + STEP_SIZE * gB0 * unit_B).clamp(-1, 1),
        )
        base_t = [told(ce, x0, m0 + z0, h_next).double() for ce in (0, 1)]
        for k, to0 in enumerate(tos, 1):
            for ce in (0, 1):
                at_p[ce, k] += (told(ce, x0, to0 + z0, h_next).double() - base_t[ce]).mean(1)
    cos_x0 = (dot_x0 / (nA_x0.sqrt() * nB_x0.sqrt()).clamp(min=1e-12)).cpu().numpy()
    del X0, M0
    torch.cuda.empty_cache()

    env_probe.reset(seed=seeds_je)
    for k in (1, 2):
        o = env_roll.reset(seed=seeds_je)[0]
        g_acc = np.zeros(J * EPS, dtype=np.float64)
        for t in range(H_EP):
            h_cur, h_next = float(H_EP - t), float(H_EP - 1 - t)
            x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
            m = rule(x)
            z0 = Z[t, 0].expand(J, EPS, 6)
            e0 = Z[t, 1].expand(J, EPS, 6)
            h_t = torch.full((J, EPS, 1), h_next, device=DEV)
            u_c = unit_A if k == 1 else unit_B
            to = (m + STEP_SIZE * slope_one(k - 1, x, m, e0, h_t) * u_c).clamp(-1, 1)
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

    at_p, at_q = at_p.cpu().numpy(), at_q.cpu().numpy()
    D_real_q, m_real = D_real_q.cpu().numpy(), m_real.cpu().numpy()
    print(f"  X0 cos(g_A, g_B): mean {cos_x0.mean():+.4f} ± {cos_x0.std(ddof=1)/J**0.5:.4f}, med {np.median(cos_x0):+.4f}")
    print(f"  simulator (3 rollouts + 2 probe passes x {J*EPS} envs) finished in {time.time() - t_sim0:.1f}s (total {time.time() - t_start:.1f}s)\n")

    body_part = D_real_q - at_q
    critic_part = m_real - m_real[:, :1]
    max_id_err = 0.0
    for ce in (0, 1):
        for k in (1, 2):
            whole = (G[:, k] - G[:, 0]) - at_q[ce, k]
            max_id_err = max(max_id_err, float(np.max(np.abs(whole - (body_part[ce, k] + critic_part[ce, k])))))
    print(f"[CHECK] Exact 4-term Astra identity (float64 sums): max |whole - (BODY+CRITIC)| = {max_id_err:.2e}\n")

    def fmt(x):
        return f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** 0.5:3.0f} ({np.median(x):+5.0f})"

    print(f"=== S1 SOBOLEV SEPARATE HALVES (A=even 20 eps, B=odd 20 eps, whole-tape body; 23 old lives, ep 39, rms 0.10, standing {G[:, 0].mean():.0f}) ===")
    print("  row                     gain                promise (at p)      places x prom       whole miss          | BODY d_q(D-Dhat)    CRITIC (dq-dp)m     | D_real_q")
    def print_row(label, gain, prom, qclaim, bpart, cpart):
        print(f"  {label:22s}  {fmt(gain):18s}  {fmt(prom):18s}  {fmt(qclaim - prom):18s}  {fmt(gain - qclaim):18s}  | {fmt(bpart):18s}  {fmt(cpart):18s}  | {fmt(qclaim + bpart):18s}")

    for k, mname in ((1, "step_A_even"), (2, "step_B_odd")):
        g_k = G[:, k] - G[:, 0]
        for ce, cname in ((0, "A_even"), (1, "B_odd")):
            print_row(f"{cname} on {mname}", g_k, at_p[ce, k], at_q[ce, k], body_part[ce, k], critic_part[ce, k])

    print("\n--- Pooled symmetric summaries (per-life averages, honest SE over J=23 lives) ---")
    g_own = 0.5 * ((G[:, 1] - G[:, 0]) + (G[:, 2] - G[:, 0]))
    p_own = 0.5 * (at_p[0, 1] + at_p[1, 2])
    q_own = 0.5 * (at_q[0, 1] + at_q[1, 2])
    b_own = 0.5 * (body_part[0, 1] + body_part[1, 2])
    c_own = 0.5 * (critic_part[0, 1] + critic_part[1, 2])
    w_own = g_own - q_own

    p_twn = 0.5 * (at_p[1, 1] + at_p[0, 2])
    q_twn = 0.5 * (at_q[1, 1] + at_q[0, 2])
    b_twn = 0.5 * (body_part[1, 1] + body_part[0, 2])
    c_twn = 0.5 * (critic_part[1, 1] + critic_part[0, 2])
    w_twn = g_own - q_twn

    print_row("OWN  (A->A, B->B)", g_own, p_own, q_own, b_own, c_own)
    print_row("TWIN (B->A, A->B)", g_own, p_twn, q_twn, b_twn, c_twn)

    print("\n--- Paired contrasts & comparison to T1 plain (job 50044: cos 0.404, |mean| 0.300, |med| 0.461) ---")
    def contrast_line(name, x_twn, x_own):
        d = x_twn - x_own
        da = np.abs(x_twn) - np.abs(x_own)
        rm = abs(x_twn.mean()) / max(abs(x_own.mean()), 1.0)
        rmed = abs(np.median(x_twn)) / max(abs(np.median(x_own)), 1.0)
        ra = np.abs(x_twn).mean() / max(np.abs(x_own).mean(), 1.0)
        sm = int((np.abs(x_twn) < np.abs(x_own)).sum())
        hv = int((np.abs(x_twn) < 0.5 * np.abs(x_own)).sum())
        print(f"  {name:14s}: TWIN-OWN {fmt(d)} | |mean|={rm:.3f} | |med|={rmed:.3f} | mean(|.|)={ra:.3f} | d|.| {fmt(da)} (smaller {sm}/{J}, halved {hv}/{J})")

    contrast_line("CRITIC part", c_twn, c_own)
    contrast_line("BODY part", b_twn, b_own)
    contrast_line("whole miss", w_twn, w_own)
    contrast_line("promise at p", p_twn, p_own)
    contrast_line("D_real_q", q_twn + b_twn, q_own + b_own)
    print(f"  Share of whole miss: OWN  BODY={b_own.mean()/w_own.mean():+.2%}, CRITIC={c_own.mean()/w_own.mean():+.2%} (|BODY|/|CRITIC|={abs(b_own.mean())/max(abs(c_own.mean()),1):.2f})")
    print(f"                       TWIN BODY={b_twn.mean()/w_twn.mean():+.2%}, CRITIC={c_twn.mean()/w_twn.mean():+.2%} (|BODY|/|CRITIC|={abs(b_twn.mean())/max(abs(c_twn.mean()),1):.2f})")

    print("\n--- Per-life breakdown (sorted by cos_cal) ---")
    print(f"  {'life':18s} cos_c  g_own  p_own  b_own  c_own |  p_twn  b_twn  c_twn")
    for j in np.argsort(cos_cal):
        print(f"  {lives[j]['name'][:18]:18s} {cos_cal[j]:+.2f}  {g_own[j]:+5.0f}  {p_own[j]:+5.0f}  {b_own[j]:+5.0f}  {c_own[j]:+5.0f} |  {p_twn[j]:+5.0f}  {b_twn[j]:+5.0f}  {c_twn[j]:+5.0f}")

    assert max_id_err < 1e-6, f"Identity mismatch (float64 sums): {max_id_err}"


if __name__ == "__main__":
    main()
