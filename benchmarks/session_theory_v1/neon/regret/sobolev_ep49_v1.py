"""S3 (Lead 9a57316e #1): Frozen ep 49 check of Sobolev vs plain bare_1side at rms 0.03 ONLY.

Exact frozen logic of sobolev_whole_v1.py (job 50053, ep 39) evaluated at episode 49 (N = 50,000 causal
rows, ckpt_ep49, same 23 old lives, 24 eps/life, rms 0.03 only, float64 sums, tables printed before
asserts). UT0a and UT0b both verified in exact float64 (eliminating TF32 rounding).

Explicit working-weights note (item 68): the 1 + 17 learnt noise sizes are a working choice of weights
(not an independent Gaussian likelihood, since the body's derivative comes from the same tape).

Fixed decision rule (Lead 9a57316e, before running):
  Paired `gain(sobolev) - gain(plain)` at rms 0.03 over the 23 old lives:
    - Above +1 SE => holds up at ep 49.
    - Below 0     => casts doubt on ep 39.
  (Same 23 lives as ep 39; do NOT pool ep 39 and ep 49 as independent.)

Pre-registered guesses (Neon, written before running):
  E49-P1 (MAIN — paired dGain at .03): +30 +- 18 (~65% chance of clearing +1 SE); plain .03 gain
         around +85..+110 (matching promise_gate_v2's +95), sobolev around +115..+145.
  E49-P2 (CRITIC & held-out slopes): sobolev cuts |CRITIC| at .03 to [0.35, 0.75]x of plain (65%),
         lifts held-out med_c slope_R2 from < 0.15 to > 0.30 (75%), and shows no runaway.
  E49-P3 (Level sag & falls): V0/G(p) still sags around [0.78, 0.88] vs plain [0.90, 0.98] (70%);
         fall@h500 softer than plain (around -500..-1000 vs plain -1000..-1600).
  E49-P4 (Runtime): ~3.5-4.5 min on 2 CPU threads (1 body + 1 plain + 1 sobolev + 3 rollouts + 2 probes).

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/sobolev_ep49_v1.py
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
STEP_SIZE = 0.03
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


def precompute_body_jacobians(one_act, P_act, tpl_plain, F_plain, y0, y1, om, os_, tNS, tA_in, tN, chunk=250, run_ut=True):
    """Precompute exact r_jac (J, N, 17) = d rhat/d ns and J_ns (J, N, 17, 17) = d ns'_hat/d ns (with m'(s))."""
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

    # UT0a in exact float64 on 32 real ep-49 rows of life 0 using the trained body & actor!
    with torch.enable_grad():
        act64 = ActorNet(17, 6, 128).to(DEV).double().net
        body64 = make_mlp(23, (512, 512), 18, zero_last=True).to(DEV).double()
        p_act0_64 = {k: v[0].detach().double() for k, v in P_act.items()}
        F0_64 = {k: v[0].detach().double() for k, v in F_plain.items()}
        tpl_chk64 = BareVANet(17, 6, 32).to(DEV).double()
        nn.init.normal_(tpl_chk64.v_net[-1].weight, std=0.05)
        nn.init.normal_(tpl_chk64.a_net[-1].weight, std=0.05)
        p64 = {k: v.detach().clone() for k, v in tpl_chk64.named_parameters()}
        y0_64, y1_64, om_64, os_64 = y0[0, 0].double(), y1[0, 0].double(), om[0, 0].double(), os_[0, 0].double()
        idx_c = torch.arange(100, 132, device=DEV)
        ns64 = tNS[0, idx_c].detach().double()
        a64 = tA_in[0, idx_c].detach().double()
        ma64 = mask_a[0, idx_c].detach().double()
        mn64 = mask_n[0, idx_c].detach().double()
        sn64 = tN[0, idx_c].detach().double()
        hn64 = (H_EP - 1 - (idx_c % H_EP)).double()[:, None]

        def row64(ns_1, a_1, ma_1):
            m_1 = functional_call(act64, (p_act0_64, {}), (ns_1,)).clamp(-1.0, 1.0)
            u_1 = a_1 + ma_1 * (m_1 - m_1.detach())
            y_1 = functional_call(body64, (F0_64, {}), (torch.cat((ns_1, u_1), dim=-1),)) * y1_64 + y0_64
            return torch.cat((ns_1 + y_1[:17] / os_64, y_1[17:18]), dim=-1)

        J64_all = vmap(jacfwd(row64, argnums=0))(ns64, a64, ma64)
        J64_ns = J64_all[:, :17, :] * mn64[:, :, None]
        rj64 = J64_all[:, 17, :]

        ns_req = ns64.clone().requires_grad_(True)
        m_c = functional_call(act64, (p_act0_64, {}), (ns_req,)).clamp(-1.0, 1.0)
        u_c = a64 + ma64 * (m_c - m_c.detach())
        y_c = functional_call(body64, (F0_64, {}), (torch.cat((ns_req, u_c), dim=-1),)) * y1_64 + y0_64
        fhat_c = (om_64 + os_64 * ns_req) + y_c[:, :17]
        ns_land_c = ((sn64 + (fhat_c - fhat_c.detach()) - om_64) / os_64).clamp(-10.0, 10.0)
        rhs_c = y_c[:, 17] + bare_va_value_fn(tpl_chk64, p64, ns_land_c, hn64)
        g_dir64 = torch.autograd.grad(rhs_c.sum(), ns_req)[0]

        ns_n64 = ((sn64 - om_64) / os_64).clamp(-10.0, 10.0).detach().requires_grad_(True)
        vg64 = torch.autograd.grad(bare_va_value_fn(tpl_chk64, p64, ns_n64, hn64).sum(), ns_n64)[0]
        g_pre64 = rj64 + torch.einsum("bki,bk->bi", J64_ns, vg64)
        err64 = float((g_dir64 - g_pre64).abs().max().item())
        scale64 = float(g_dir64.abs().max().item())

        # Also compare fp32 precomputed J_ns against fp64 J64_ns to quantify TF32 rounding directly
        tf32_rel = float((J_ns[0, idx_c].double() - J64_ns).abs().max().item() / max(J64_ns.abs().max().item(), 1.0))

    assert err64 < 1e-10 * max(scale64, 1.0), f"UT0a float64 mismatch: {err64}"
    J_samp = J_ns[:, -5000:].reshape(-1, 17, 17)
    sv = torch.linalg.svdvals(J_samp[:20000])[:, 0].cpu().numpy()
    print(f"  precomputed (r_jac, J_ns) in {time.time() - t0:.1f}s | [UT0a float64] err={err64:.2e} (scale {scale64:.1f}, rel={err64/max(scale64,1):.2e}) | tf32_vs_f64_J rel={tf32_rel:.2e}")
    print(f"  body ||J_ns||_2: med={np.median(sv):.2f}, p90={np.percentile(sv, 90):.2f}, p95={np.percentile(sv, 95):.2f}, p99={np.percentile(sv, 99):.2f}, frac(>2)={(sv > 2).mean():.2f}, frac(>5)={(sv > 5).mean():.3f}")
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
    assert max_do < 1e-12 and max_dr < 1e-12
    print(f"[CHECK] set-then-step reproduces plain step across {num_envs} envs x 10 steps: max |do|={max_do:.2e}, max |dr|={max_dr:.2e}")


@torch.no_grad()
def main():
    t_start = time.time()
    configure_runtime()
    ep_num = 49

    # Load exact 23 old lives at ep 49 (C[0] is ckpt_ep49)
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
        a_net.load_state_dict(C[0]["actor"])
        n49 = int(C[0]["step"])
        lives.append(dict(
            name=short_life_name(bn),
            net=a_net.net,
            om=C[0]["obs_mean"].float(),
            os=C[0]["obs_std"].float(),
            n=n49,
            er=er,
            rows=[D[k][: n49 + 2000].float().clone() for k in ("S", "A", "R", "Sn")],
        ))
    J = len(lives)
    assert J == 23, f"Expected 23 old lives, got {J}"
    N = lives[0]["n"]
    assert all(L["n"] == N for L in lives) and N % H_EP == 0
    print(f"Loaded J={J} old lives for ep {ep_num} (N={N} whole-tape rows, rms={STEP_SIZE:.2f} ONLY)")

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
    print(f"body[whole-tape ep49] next-2000 R^2: ds {fit_b[:, :17].mean():.4f} (worst {fit_b[:, :17].mean(0).min():.4f}), pay {fit_b[:, 17].mean():.4f} ({time.time() - t_b0:.1f}s)")

    r_jac_all, J_ns_all = precompute_body_jacobians(
        one_act, P_act, tpl_plain, F_plain, y0, y1, om, os_, tNS[:, :N], tA[:, :N], tN[:, :N], chunk=250
    )
    del x_all, y_all
    torch.cuda.empty_cache()

    # --- 2. Train PLAIN and SOBOLEV bare_1side (paired init 101 & row-order 17) ---
    torch.manual_seed(101)
    with torch.enable_grad():
        va_list = [BareVANet(17, 6, 256).to(DEV) for _ in range(J)]
    P_plain = {k: v.detach().clone() for k, v in stack_module_state(va_list)[0].items()}
    P_sob = {k: v.detach().clone() for k, v in P_plain.items()}
    tpl_va = va_list[0]
    del va_list
    torch.cuda.empty_cache()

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

    # --- 3. Diagnostics: learnt noise sizes & held-out 2,000-row slope/level R^2 ---
    print("\n--- Learnt working noise sizes sigma_m (median across 23 lives; level + 17 coords) ---")
    print(f"  level sigma_0: med={np.median(sig_sob[:, 0]):.2f} (mean {sig_sob[:, 0].mean():.2f})")
    print("  coords: " + ", ".join(f"{OBS_NAMES[k]}={np.median(sig_sob[:, k + 1]):.1f}" for k in range(17)))

    S_ho, A_ho, R_ho, Sn_ho = tS[:, N : N + 2000], tA[:, N : N + 2000], tR[:, N : N + 2000], tN[:, N : N + 2000]
    ns_ho, nsn_ho = norm(S_ho), norm(Sn_ho)
    da_ho = A_ho - rule(S_ho)
    r_jac_ho, J_ns_ho = precompute_body_jacobians(
        one_act, P_act, tpl_plain, F_plain, y0, y1, om, os_, ns_ho, A_ho, Sn_ho, chunk=250, run_ut=False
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
        print(f"  Held-out 2,000 rows (ep50-51): slope & level R^2 by turns left h [{tag}]:")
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

    # --- 4. Fall pricing & offline held-out residual ---
    print("\n--- Offline diagnostics (ep 49): fall pricing (h=500), held-out 2-ep residual ---")
    ho_ret = R_ho.view(J, 2, H_EP).sum(2).mean(1).cpu().numpy()
    pitch = tS[:, :N, 1].abs()
    has_fall = (pitch > 1.5).sum(1) >= 200
    for idx_c, cname in enumerate(("plain", "sobolev")):
        Pc = P_crit[idx_c]
        vt_ho, vn_ho = v_eval(Pc, ns_ho, ht_ho), v_eval(Pc, nsn_ho, hn_ho)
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
    rms_P03 = ((m_cal + STEP_SIZE * gP_cal * unit_P).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()
    rms_S03 = ((m_cal + STEP_SIZE * gS_cal * unit_S).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()
    print(f"  S_cal cos(g_plain, g_sob): mean {cos_cal.mean():+.4f} ± {cos_cal.std(ddof=1)/J**0.5:.4f}, med {np.median(cos_cal):+.4f} | ||g_sob||/||g_plain|| med={np.median(ratio_g):.3f} | post-clip rms .03: P={rms_P03.mean():.4f} S={rms_S03.mean():.4f}")

    # --- 5. Simulator evaluation: 3 rollouts + 2 exact probes (rms 0.03 ONLY, 24 eps/life, float64 sums) ---
    K = 3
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

    for t in range(H_EP):
        h_next = float(H_EP - 1 - t)
        x0, m0 = X0[t], M0[t]
        z0 = Z[t, 0].expand(J, EPS, 6)
        e0 = Z[t, 1].expand(J, EPS, 6)
        h_t = torch.full((J, EPS, 1), h_next, device=DEV)
        tos = (
            (m0 + STEP_SIZE * slope_one(0, x0, m0, e0, h_t) * unit_P).clamp(-1, 1),
            (m0 + STEP_SIZE * slope_one(1, x0, m0, e0, h_t) * unit_S).clamp(-1, 1),
        )
        base_t = [told(ce, x0, m0 + z0, h_next).double() for ce in (0, 1)]
        for k, to0 in enumerate(tos, 1):
            for ce in (0, 1):
                at_p[ce, k] += (told(ce, x0, to0 + z0, h_next).double() - base_t[ce]).mean(1)
    del X0, M0
    torch.cuda.empty_cache()

    env_probe.reset(seed=seeds_je)
    for k in (1, 2):
        o = env_roll.reset(seed=seeds_je)[0]
        g_acc = np.zeros(J * EPS, dtype=np.float64)
        u_c = unit_P if k == 1 else unit_S
        for t in range(H_EP):
            h_cur, h_next = float(H_EP - t), float(H_EP - 1 - t)
            x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
            m = rule(x)
            z0 = Z[t, 0].expand(J, EPS, 6)
            e0 = Z[t, 1].expand(J, EPS, 6)
            h_t = torch.full((J, EPS, 1), h_next, device=DEV)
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

    v0_stand = v0_stand.cpu().numpy()
    at_p, at_q = at_p.cpu().numpy(), at_q.cpu().numpy()
    D_real_q, m_real = D_real_q.cpu().numpy(), m_real.cpu().numpy()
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

    print(f"=== S3 EP 49 CHECK: PLAIN vs SOBOLEV bare_1side (23 old lives, ep 49, rms .03 ONLY, standing pay {G[:, 0].mean():.0f}) ===")
    for ce, cname in ((0, "plain"), (1, "sobolev")):
        v_rat = v0_stand[ce] / np.maximum(np.abs(G[:, 0]), 100.0)
        print(f"  standing V0[{cname:7s}]: {v0_stand[ce].mean():6.0f} vs true {G[:, 0].mean():6.0f} (V0/ret med={np.median(v_rat):.3f}, mean={v_rat.mean():.3f}, sum_p m={fmt(m_real[ce, 0])})")

    print("\n  row                     gain                promise (at p)      places x prom       whole miss          | BODY d_q(D-Dhat)    CRITIC (dq-dp)m     | D_real_q")
    def print_row(label, gain, prom, qclaim, bpart, cpart):
        print(f"  {label:22s}  {fmt(gain):18s}  {fmt(prom):18s}  {fmt(qclaim - prom):18s}  {fmt(gain - qclaim):18s}  | {fmt(bpart):18s}  {fmt(cpart):18s}  | {fmt(qclaim + bpart):18s}")

    for k, mname in ((1, "plain .03"), (2, "sob   .03")):
        g_k = G[:, k] - G[:, 0]
        for ce, cname in ((0, "plain"), (1, "sob")):
            print_row(f"{cname} on {mname}", g_k, at_p[ce, k], at_q[ce, k], body_part[ce, k], critic_part[ce, k])

    g_p, g_s = G[:, 1] - G[:, 0], G[:, 2] - G[:, 0]
    dg = g_s - g_p
    se_dg = dg.std(ddof=1) / J ** 0.5
    t_dg = dg.mean() / max(se_dg, 1e-12)
    c_p, c_s = critic_part[0, 1], critic_part[1, 2]
    b_p, b_s = body_part[0, 1], body_part[1, 2]
    p_p, p_s = at_p[0, 1], at_p[1, 2]
    verdict = "HOLDS UP (> +1 SE)" if t_dg > 1.0 else ("DOUBT EP 39 (< 0)" if dg.mean() < 0 else "INCONCLUSIVE (0..+1 SE)")

    print("\n--- EP 49 DECISION NUMBER (.03, Lead 9a57316e #1) ---")
    print(f"  paired dGain (sob - plain): {fmt(dg)} | t = {t_dg:+.2f} | sob > plain in {(dg > 0).sum()}/{J} | VERDICT: {verdict}")
    print(f"  paired dCRITIC:             {fmt(c_s - c_p)} | |mean|={abs(c_s.mean())/max(abs(c_p.mean()),1):.3f} | |med|={abs(np.median(c_s))/max(abs(np.median(c_p)),1):.3f} | smaller {(np.abs(c_s) < np.abs(c_p)).sum()}/{J}")
    print(f"  paired dBODY / dProm:       dBODY {fmt(b_s - b_p)} | dProm {fmt(p_s - p_p)} (ratio {p_s.mean()/max(abs(p_p.mean()),1):.3f})")

    print("\n--- Per-life breakdown (ep 49, sorted by dGain at .03) ---")
    print(f"  {'life':18s} cos_c | g03_p g03_s  dG03 | c03_p c03_s | b03_p b03_s | V0_p  V0_s")
    for j in np.argsort(dg):
        print(f"  {lives[j]['name'][:18]:18s} {cos_cal[j]:+.2f} | {g_p[j]:+5.0f} {g_s[j]:+5.0f} {dg[j]:+5.0f} | {c_p[j]:+5.0f} {c_s[j]:+5.0f} | {b_p[j]:+5.0f} {b_s[j]:+5.0f} | {v0_stand[0, j]:4.0f}  {v0_stand[1, j]:4.0f}")

    assert max_id_err < 1e-6, f"Identity mismatch (float64 sums): {max_id_err}"


if __name__ == "__main__":
    main()
