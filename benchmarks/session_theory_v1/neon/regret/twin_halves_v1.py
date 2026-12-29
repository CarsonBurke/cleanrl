"""T1 (Lead ac2dc2c6): Separate even/odd episode halves on bare_1side (ep 39, 23 old lives, rms 0.1).

Tests whether the ~74% twin-shared CRITIC miss in item 59 (job 50036) comes from:
  (a) luck of these specific rows (finite-sample tape noise), vs
  (b)/(c) coverage gap or net+lesson lean shared across disjoint samples of the same life.

Setup (exact item 59 harness, dropping the random arm):
  - Same 23 old lives at ep 39 (N = 40,000 causal rows = 40 episodes: 20 even, 20 odd).
  - ONE whole-tape plain (512, 512) body net trained on ALL N rows (0..N-1) shared by A and B.
  - Critic A (bare_1side): trained ONLY on the 20 even episodes (20,000 rows), 6,000 steps (B=256).
  - Critic B (bare_1side): trained ONLY on the 20 odd episodes  (20,000 rows), 6,000 steps (B=256).
  - Independent birth seeds (101 vs 202) and minibatch row-order seeds (17 vs 29).
  - Exact 4-term Astra split via bit-exact MuJoCo state-copy probe (measurement only; 24 eps/life):
        gain = promise (at p) + (d_q - d_p).Dhat + BODY d_q.(D - Dhat) + CRITIC (d_q - d_p).m.

Decision rule (Lead ac2dc2c6, comparing TWIN/OWN CRITIC ratio against item 59's 0.743):
  - TWIN/OWN well under 0.74 => luck of the rows is a real part.
  - TWIN/OWN about 0.74      => luck of the rows is not.
  (Both halves have half the rows, so compare the ratio rather than raw magnitude.)

Pre-registered guesses (Neon, written before running):
  T1-P1 (Agreement on S_cal): mean cos(g_A, g_B) in [0.52, 0.74] (65%, down from 0.809 in item 59);
        corr(V_A, V_B) > 0.95 (80%).
  T1-P2 (Primary verdict — TWIN/OWN CRITIC |mean| ratio): in [0.42, 0.65] (65%, central ~0.53) —
        meaningfully below item 59's 0.743 (row luck is a real ~20-30% component), while ~half of
        the critic miss still survives across completely disjoint episodes.
  T1-P3 (OWN magnitude & BODY vs CRITIC share): OWN CRITIC in [-1050, -600] (slightly larger than
        item 59's -600 due to half rows), CRITIC still dominates BODY (|BODY|/|CRITIC| < 0.35, 75%).
  T1-P4 (Runtime): ~2.5-4.0 min on 2 CPU threads (24 eps/life, 3 rollouts + 2 probe passes).

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/twin_halves_v1.py
"""
import glob
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, make_mlp  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("natural", "landing", "handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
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
    assert all(L["n"] == N for L in lives)
    n_eps = N // H_EP
    assert N % H_EP == 0 and n_eps % 2 == 0, f"Expected even number of 1000-step episodes, got N={N}"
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
    assert tR.shape == (J, N + 2000)
    tNS, tNSn = norm(tS), norm(tN)
    x_all = torch.cat((tNS, tA), 2)
    y_all = torch.cat((tN - tS, tR.view(J, -1, 1)), 2)
    y0, y1 = y_all[:, :N].mean(1, True), y_all[:, :N].std(1, keepdim=True)
    y_all = (y_all - y0) / y1
    lane = torch.arange(J, device=DEV)[:, None]

    m_rows = torch.cat([rule(tS[:, k : k + 5000]) for k in range(0, N, 5000)], dim=1)
    h_idx = torch.arange(N, device=DEV) % H_EP
    Ht_all = (H_EP - h_idx).float()[None, :, None].expand(J, N, 1)
    Hn_all = Ht_all - 1.0

    # Exact disjoint even / odd episode row indices
    ep_ids = torch.arange(N, device=DEV) // H_EP
    idx_even = (ep_ids % 2 == 0).nonzero(as_tuple=False).squeeze(-1)
    idx_odd = (ep_ids % 2 == 1).nonzero(as_tuple=False).squeeze(-1)
    assert idx_even.numel() == idx_odd.numel() == N // 2
    assert torch.isin(idx_even, idx_odd).sum().item() == 0
    print(f"  halves verified: even={idx_even.numel()} rows ({n_eps // 2} eps), odd={idx_odd.numel()} rows ({n_eps // 2} eps), overlap=0")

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
    miss_b = (vmap(says_plain)(F_plain, x_all[:, N:]) - y_all[:, N:]).square().mean(1)
    fit_b = 1.0 - miss_b / y_all[:, N:].var(1)
    print(f"body[whole-tape] next-2000 R^2: ds {fit_b[:, :17].mean():.4f} (worst {fit_b[:, :17].mean(0).min():.4f}), pay {fit_b[:, 17].mean():.4f} ({time.time() - t_b0:.1f}s)")

    # --- 2. Fit critic A on EVEN episodes only, critic B on ODD episodes only ---
    t_c0 = time.time()
    torch.manual_seed(101)
    with torch.enable_grad():
        va_A_list = [BareVANet(17, 6, 256).to(DEV) for _ in range(J)]
    P_A = {k: v.detach().clone() for k, v in stack_module_state(va_A_list)[0].items()}
    tpl_va = va_A_list[0]
    del va_A_list

    torch.manual_seed(202)
    with torch.enable_grad():
        va_B_list = [BareVANet(17, 6, 256).to(DEV) for _ in range(J)]
    P_B = {k: v.detach().clone() for k, v in stack_module_state(va_B_list)[0].items()}
    del va_B_list
    torch.cuda.empty_cache()

    w0_A = P_A["v_net.0.weight"].flatten(1)
    w0_B = P_B["v_net.0.weight"].flatten(1)
    init_cos = (w0_A * w0_B).sum(1) / (w0_A.norm(dim=1) * w0_B.norm(dim=1))
    assert float(init_cos.abs().max().item()) < 0.15
    print(f"  init check: mean cos(v_net.0.weight A, B) = {init_cos.mean():+.4f} (max |cos| = {init_cos.abs().max():.4f})")

    def loss_1s(p, ns, nsn, a, mc, r, ht, hn):
        vt = bare_va_value_fn(tpl_va, p, ns, ht)
        vn = bare_va_value_fn(tpl_va, p, nsn, hn).detach()
        da = bare_va_da_fn(tpl_va, p, ns, ht, a - mc)
        res = vt + da - r - vn
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg

    def fit_half(name, P_dict, pool_idx, order_seed):
        tc = time.time()
        n_pool = pool_idx.numel()
        g_fn = vmap(torch.func.grad(loss_1s))
        M1 = {k: torch.zeros_like(v) for k, v in P_dict.items()}
        M2 = {k: torch.zeros_like(v) for k, v in P_dict.items()}
        gen = torch.Generator(device=DEV).manual_seed(order_seed)
        for t in range(1, CRITIC_STEPS + 1):
            at = pool_idx[torch.randint(n_pool, (J, CRITIC_BATCH), generator=gen, device=DEV)]
            lr = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / CRITIC_STEPS)) + 1e-5
            g = g_fn(P_dict, tNS[lane, at], tNSn[lane, at], tA[lane, at], m_rows[lane, at],
                     tR[lane, at], Ht_all[lane, at], Hn_all[lane, at])
            adam_step(P_dict, g, M1, M2, t, lr, grad_clip=10.0)
        del M1, M2, g_fn
        torch.cuda.empty_cache()
        print(f"    fit[{name}] {CRITIC_STEPS} steps on {n_pool} rows (B={CRITIC_BATCH}, order_seed={order_seed}) in {time.time() - tc:.1f}s")

    fit_half("A_even", P_A, idx_even, order_seed=17)
    fit_half("B_odd", P_B, idx_odd, order_seed=29)
    print(f"  both half-tape critics trained in {time.time() - t_c0:.1f}s")

    P_crit = (P_A, P_B)
    v_eval = vmap(lambda p, ns, h: bare_va_value_fn(tpl_va, p, ns, h))

    # --- 3. Offline diagnostics & agreement ---
    print("\n--- Offline diagnostics & A_even / B_odd agreement ---")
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
        print(f"  critic {cname:6s}: V0/ret med={np.median(v0/ret_last5):.2f} (mean {np.mean(v0/ret_last5):.2f}) | ho_e_rms med={np.median(e_rms):5.2f} | ho_B/ret med={np.median(b_over_ret):.2f}")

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
    vA_cal = v_eval(P_A, norm(S_cal), h_cal_cur)
    vB_cal = v_eval(P_B, norm(S_cal), h_cal_cur)
    vA_c, vB_c = vA_cal - vA_cal.mean(1, True), vB_cal - vB_cal.mean(1, True)
    corr_V = ((vA_c * vB_c).sum(1) / (vA_c.norm(dim=1) * vB_c.norm(dim=1)).clamp(min=1e-12)).cpu().numpy()
    v_rms_diff = (vA_cal - vB_cal).square().mean(1).sqrt().cpu().numpy()
    v_sd_mean = (0.5 * (vA_cal.std(1) + vB_cal.std(1))).cpu().numpy()
    rms_A_eff = ((m_cal + STEP_SIZE * gA_cal * unit_A).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()
    rms_B_eff = ((m_cal + STEP_SIZE * gB_cal * unit_B).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()

    print(f"  S_cal cos(g_A, g_B): mean {cos_cal.mean():+.4f} ± {cos_cal.std(ddof=1)/J**0.5:.4f}, med {np.median(cos_cal):+.4f} (min {cos_cal.min():+.3f}, max {cos_cal.max():+.3f})")
    print(f"  S_cal ||g_A||/||g_B||: med {np.median(ratio_g):.3f} | corr(V_A, V_B): mean {corr_V.mean():.4f} (med {np.median(corr_V):.4f}) | rms(V_A-V_B)/sd(V): med {np.median(v_rms_diff/v_sd_mean):.4f}")
    print(f"  S_cal post-clip step rms: A_even={rms_A_eff.mean():.4f}, B_odd={rms_B_eff.mean():.4f}")

    # --- 4. Simulator evaluation: 3 rollouts + 2 exact probe passes (24 eps/life, no random arm) ---
    MOVES = ("standing", "step_A", "step_B")
    K = len(MOVES)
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

    # Pass 0: standing rule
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

    # Exact at_p + X0 slope cosine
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

    # Passes k = 1 (step_A), 2 (step_B) with exact 1-turn real probe for a_p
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

    print(f"=== T1 SEPARATE HALVES (A=even 20 eps, B=odd 20 eps, whole-tape body; 23 old lives, ep 39, rms 0.10, standing {G[:, 0].mean():.0f}) ===")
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

    print("\n--- Paired contrasts & comparison to item 59 (same-tape TWIN/OWN CRITIC ratio = 0.743) ---")
    def contrast_line(name, x_twn, x_own):
        d = x_twn - x_own
        da = np.abs(x_twn) - np.abs(x_own)
        rm = abs(x_twn.mean()) / max(abs(x_own.mean()), 1.0)
        ra = np.abs(x_twn).mean() / max(np.abs(x_own).mean(), 1.0)
        sm = int((np.abs(x_twn) < np.abs(x_own)).sum())
        hv = int((np.abs(x_twn) < 0.5 * np.abs(x_own)).sum())
        print(f"  {name:14s}: TWIN-OWN {fmt(d)} | |mean| ratio={rm:.3f} | mean(|.|) ratio={ra:.3f} | d|.| {fmt(da)} (smaller {sm}/{J}, halved {hv}/{J})")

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
