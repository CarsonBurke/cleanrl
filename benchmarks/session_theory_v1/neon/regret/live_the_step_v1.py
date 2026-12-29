"""T2 (Lead ac2dc2c6): Does living A's step for n=10 episodes mend the critic miss, or does it move on?

From the standing rule p at ep 39 (23 old lives, bare_1side, rms 0.1, exact BODY vs CRITIC split):
  BASE: train body F_0 and bare_1side critic A_0 on the causal tape (N = 40,000 rows). Define q as A_0's
        deterministic landing-slope step of rms 0.1 from p (using a fixed symmetric +-0.1 stencil so q(x, h)
        is a clean stationary-in-(x,h) rule independent of grading noise).
  LIVE: live n = 10 ordinary episodes of q (its own noise & starts, strictly disjoint from grading!),
        append those 10,000 rows to the tape (50,000 total), re-teach body F_LIVE and bare_1side critic
        C_LIVE from birth (with consistency term dA centered on the new standing rule q), then take the
        NEXT own step q -> q_next of rms 0.1 from q.
  STAY: live n = 10 ordinary episodes of p (same disjoint live seeds & noise), append those 10,000 rows
        to the tape (50,000 total), re-teach body F_STAY and bare_1side critic C_STAY from birth (dA
        centered on p), then take the own step p -> p_next of rms 0.1 from p.

Grading (16 fresh episodes/life on completely separate start seeds 5000..5015 and noise seed 9; bit-exact
MuJoCo state-copy probe used for measurement ONLY, never by any method):
  - Report for BASE (p->q), STAY (p->p_next), and LIVE (q->q_next):
      gain, promise (at stand), places x prom, whole miss, BODY d_q(D - Dhat), CRITIC (d_q - d_p)m,
      D_real_q, and V0(s_0, 1000) against true return of the rule it stands on.
  - Report for LIVE on fresh episodes of q: signed sum_q m_LIVE (= G(q) - V0_LIVE), sum_q |m_LIVE|, and
    rms(m_LIVE) against BASE A_0 on those same fresh episodes of q and against STAY on fresh episodes of p.

Decision rule (Lead ac2dc2c6):
  - LIVE's CRITIC part much smaller than STAY's => living mends it.
  - LIVE's CRITIC part about equal to STAY's while m_LIVE on q's own walk is near nought => the error
    moves on to the next choice.

Pre-registered guesses (Neon, written before running):
  T2-P1 (Pricing of q's own fresh walk): C_LIVE prices q accurately — median V0_LIVE / G(q) in
        [0.88, 1.05] (75%), |mean sum_q m_LIVE| < 250 (70%), far smaller than A_0's miss on q.
  T2-P2 (Primary verdict — LIVE vs STAY CRITIC part on next step): |CRITIC_LIVE| / |CRITIC_STAY| in
        [0.75, 1.25] (70%) — living 10 eps of q fixes q's own walk, and the off-path critic miss moves
        right on to q_next.
  T2-P3 (STAY vs BASE & BODY share): |CRITIC_STAY| / |CRITIC_BASE| in [0.70, 1.05] (65%); CRITIC
        dominates BODY (|BODY|/|CRITIC| < 0.35) across BASE, STAY, and LIVE.
  T2-P4 (Next-step gain vs promise): gain(q->q_next) and gain(p->p_next) both small/mixed in
        [-150, +250] (65%) while promises remain large (+1000..+1900).
  T2-P5 (Runtime): ~4-6 min on 2 CPU threads (3 bodies + 3 critics + 2x10 lived eps + 4x16 grading eps).

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/live_the_step_v1.py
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
N_LIVE_EPS = 10
EPS_GRADE = 16
BODY_STEPS = 6000
CRITIC_STEPS = 6000
BATCH = 512
CRITIC_BATCH = 256
H_EP = 1000
L2_LAMBDA = 1e-4


class BareVANet(nn.Module):
    """Exact bare_1side network: V(s, h) = h * f_V, dA = h * g_A . (a - rule_stand)."""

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
    assert all(L["n"] == N for L in lives) and N % H_EP == 0
    print(f"Loaded J={J} old lives for ep {ep_num} (N={N} base rows, +n={N_LIVE_EPS} lived eps = {N + N_LIVE_EPS*H_EP} rows, grade EPS={EPS_GRADE})")

    one_act = lives[0]["net"]
    P_act = stack_module_state([L["net"] for L in lives])[0]
    call_act = vmap(lambda p, x: functional_call(one_act, (p, {}), (x,)))
    om = torch.stack([L["om"] for L in lives])[:, None]
    os_ = torch.stack([L["os"] for L in lives])[:, None]
    norm = lambda s: ((s - om) / os_).clamp(-10, 10)
    rule_p = lambda s: call_act(P_act, norm(s)).clamp(-1, 1)

    tS0, tA0, tR0, tN0 = (torch.stack([L["rows"][k] for L in lives]).to(DEV) for k in range(4))
    for L in lives:
        del L["rows"]
    tR0 = tR0.reshape(J, -1)
    assert tR0.shape == (J, N + 2000)
    # Keep causal base tape 0..N-1 + held-out 2k for base body R^2 sanity check
    S_base, A_base, R_base, Sn_base = tS0[:, :N], tA0[:, :N], tR0[:, :N], tN0[:, :N]
    S_ho, A_ho, R_ho, Sn_ho = tS0[:, N:], tA0[:, N:], tR0[:, N:], tN0[:, N:]
    del tS0, tA0, tR0, tN0
    lane = torch.arange(J, device=DEV)[:, None]

    # Templates & pure functional helpers
    tpl_plain = make_mlp(23, (512, 512), 18, zero_last=True).to(DEV)
    tpl_va = BareVANet(17, 6, 256).to(DEV)
    says_plain = lambda p, x: functional_call(tpl_plain, (p, {}), (x,))
    v_eval = vmap(lambda p, ns, h: bare_va_value_fn(tpl_va, p, ns, h))

    def loss_1s(p, ns, nsn, a, mc, r, ht, hn):
        vt = bare_va_value_fn(tpl_va, p, ns, ht)
        vn = bare_va_value_fn(tpl_va, p, nsn, hn).detach()
        da = bare_va_da_fn(tpl_va, p, ns, ht, a - mc)
        res = vt + da - r - vn
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg

    def fit_body(label, S, A, R, Sn, init_seed, order_seed):
        tb = time.time()
        M_rows = S.shape[1]
        x_in = torch.cat((norm(S), A), 2)
        y_raw = torch.cat((Sn - S, R.view(J, M_rows, 1)), 2)
        y0, y1 = y_raw.mean(1, True), y_raw.std(1, keepdim=True).clamp(min=1e-6)
        y_n = (y_raw - y0) / y1
        torch.manual_seed(init_seed)
        with torch.enable_grad():
            nets = [make_mlp(23, (512, 512), 18, zero_last=True).to(DEV) for _ in range(J)]
        F_p = {k: v.detach().clone() for k, v in stack_module_state(nets)[0].items()}
        del nets
        g_fn = vmap(torch.func.grad(lambda p, x, y: (says_plain(p, x) - y).square().mean()))
        M1 = {k: torch.zeros_like(v) for k, v in F_p.items()}
        M2 = {k: torch.zeros_like(v) for k, v in F_p.items()}
        gen = torch.Generator(device=DEV).manual_seed(order_seed)
        for t in range(1, BODY_STEPS + 1):
            at = torch.randint(M_rows, (J, BATCH), generator=gen, device=DEV)
            lr = 1e-3 * (1.0 - (t - 1) / BODY_STEPS)
            gb = g_fn(F_p, x_in[lane, at], y_n[lane, at])
            b1, b2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
            for k, x in gb.items():
                M1[k].lerp_(x, 0.1); M2[k].lerp_(x * x, 0.001)
                F_p[k] -= lr * (M1[k] / b1) / ((M2[k] / b2).sqrt() + 1e-8)
        del M1, M2, g_fn, x_in, y_raw, y_n
        torch.cuda.empty_cache()
        # Evaluate held-out R^2 on next-2000 rows from ep 40-41 as quick sanity metric
        x_ho = torch.cat((norm(S_ho), A_ho), 2)
        y_ho = (torch.cat((Sn_ho - S_ho, R_ho.view(J, -1, 1)), 2) - y0) / y1
        fit_r2 = 1.0 - (vmap(says_plain)(F_p, x_ho) - y_ho).square().mean(1) / y_ho.var(1)
        print(f"  body[{label:4s}] ({M_rows} rows) ep40-41 R^2: ds {fit_r2[:, :17].mean():.4f}, pay {fit_r2[:, 17].mean():.4f} ({time.time() - tb:.1f}s)")
        return F_p, y0, y1

    def fit_critic(label, S, A, R, Sn, stand_acts, init_seed, order_seed):
        tc = time.time()
        M_rows = S.shape[1]
        ns_t, nsn_t = norm(S), norm(Sn)
        h_idx = torch.arange(M_rows, device=DEV) % H_EP
        Ht = (H_EP - h_idx).float()[None, :, None].expand(J, M_rows, 1)
        Hn = Ht - 1.0
        torch.manual_seed(init_seed)
        with torch.enable_grad():
            nets = [BareVANet(17, 6, 256).to(DEV) for _ in range(J)]
        P_c = {k: v.detach().clone() for k, v in stack_module_state(nets)[0].items()}
        del nets
        g_fn = vmap(torch.func.grad(loss_1s))
        M1 = {k: torch.zeros_like(v) for k, v in P_c.items()}
        M2 = {k: torch.zeros_like(v) for k, v in P_c.items()}
        gen = torch.Generator(device=DEV).manual_seed(order_seed)
        for t in range(1, CRITIC_STEPS + 1):
            at = torch.randint(M_rows, (J, CRITIC_BATCH), generator=gen, device=DEV)
            lr = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / CRITIC_STEPS)) + 1e-5
            g = g_fn(P_c, ns_t[lane, at], nsn_t[lane, at], A[lane, at], stand_acts[lane, at],
                     R[lane, at], Ht[lane, at], Hn[lane, at])
            adam_step(P_c, g, M1, M2, t, lr, grad_clip=10.0)
        del M1, M2, g_fn, ns_t, nsn_t, Ht, Hn
        torch.cuda.empty_cache()
        print(f"  critic[{label:4s}] ({M_rows} rows, {CRITIC_STEPS} steps) in {time.time() - tc:.1f}s")
        return P_c

    # Fixed symmetric 2-pair stencil (4 points, zero-mean, exact per-joint rms = SIG = 0.1) so q(x, h) is deterministic
    gen_st = torch.Generator(device=DEV).manual_seed(314)
    e_raw = torch.randn((2, 6), generator=gen_st, device=DEV)
    e_raw = e_raw / e_raw.square().mean(0, keepdim=True).sqrt() * SIG
    STENCIL = torch.cat((e_raw, -e_raw), dim=0)  # (4, 6), mean=0, std=0.1 per dim

    def make_body_fn(F_p, y0, y1):
        return lambda x: vmap(says_plain)(F_p, x) * y1 + y0

    def eval_V(P_c, x, h_scalar):
        if h_scalar <= 0.0:
            return torch.zeros(x.shape[:2], device=DEV)
        ht = torch.full((*x.shape[:2], 1), h_scalar, device=DEV)
        return v_eval(P_c, norm(x), ht)

    def told(P_c, body_fn, x, u, h_next_scalar):
        y = body_fn(torch.cat((norm(x), u.clamp(-1, 1)), 2))
        return y[..., 17] + eval_V(P_c, x + y[..., :17], h_next_scalar)

    def slope_det(P_c, body_fn, x, m_base, h_next_tensor):
        g = 0
        for z in STENCIL:
            with torch.enable_grad():
                u = (m_base + z).requires_grad_()
                y = body_fn(torch.cat((norm(x), u.clamp(-1, 1)), 2))
                x1 = x + y[..., :17]
                v = v_eval(P_c, norm(x1), h_next_tensor)
                g = g + torch.autograd.grad((y[..., 17] + v).sum(), u)[0] / STENCIL.shape[0]
        return g

    # --- 1. Train BASE (F_0, A_0) on 0..N-1 and define deterministic step q ---
    print("--- Phase 1: Train BASE (ep 39 tape, 40k rows) and define q ---")
    F_0, y0_0, y1_0 = fit_body("BASE", S_base, A_base, R_base, Sn_base, init_seed=1, order_seed=11)
    body_0 = make_body_fn(F_0, y0_0, y1_0)
    m_p_base = torch.cat([rule_p(S_base[:, k : k + 5000]) for k in range(0, N, 5000)], dim=1)
    A_0 = fit_critic("BASE", S_base, A_base, R_base, Sn_base, m_p_base, init_seed=101, order_seed=17)

    S_cal_0 = S_base[:, N - 5000 : N]
    m_cal_0 = rule_p(S_cal_0)
    h_cal_next_5k = (H_EP - 1 - (torch.arange(5000, device=DEV) % H_EP)).float()[None, :, None].expand(J, 5000, 1)
    g0_cal = slope_det(A_0, body_0, S_cal_0, m_cal_0, h_cal_next_5k)
    unit_0 = 1.0 / g0_cal.square().mean((1, 2), True).sqrt().clamp(min=1e-8)

    # Sanity check: deterministic stencil slope matches stochastic antithetic slope_one (> 0.99)
    torch.manual_seed(101)
    e_chk = SIG * torch.randn_like(m_cal_0)
    g0_stoch = 0
    for z in (e_chk, -e_chk):
        with torch.enable_grad():
            u = (m_cal_0 + z).requires_grad_()
            y = body_0(torch.cat((norm(S_cal_0), u.clamp(-1, 1)), 2))
            v = v_eval(A_0, norm(S_cal_0 + y[..., :17]), h_cal_next_5k)
            g0_stoch = g0_stoch + torch.autograd.grad((y[..., 17] + v).sum(), u)[0] / 2
    cos_st = ((g0_cal.flatten(1) * g0_stoch.flatten(1)).sum(1) /
              (g0_cal.flatten(1).norm(dim=1) * g0_stoch.flatten(1).norm(dim=1)).clamp(min=1e-12)).cpu().numpy()
    print(f"  [CHECK] deterministic stencil vs stochastic slope_one on S_cal: mean cos={cos_st.mean():.4f} (min {cos_st.min():.4f})")

    def rule_q(x, h_next_tensor):
        mp = rule_p(x)
        return (mp + STEP_SIZE * slope_det(A_0, body_0, x, mp, h_next_tensor) * unit_0).clamp(-1, 1)

    # --- 2. Collect n=10 ordinary lived episodes of q (LIVE) and p (STAY) with DISJOINT seeds & noise ---
    print(f"\n--- Phase 2: Collect n={N_LIVE_EPS} lived episodes of q (LIVE) and p (STAY) (disjoint seeds/noise) ---")
    t_l0 = time.time()
    env_live = make_mujoco_vector_env("HalfCheetah-v4", J * N_LIVE_EPS, num_threads=2)
    live_seeds = [10000 + e for _ in range(J) for e in range(N_LIVE_EPS)]
    Z_live = torch.randn(H_EP, J, N_LIVE_EPS, 6, generator=torch.Generator(device=DEV).manual_seed(777), device=DEV) * SIG

    def collect_episodes(act_fn, label):
        S_buf = torch.empty(J, N_LIVE_EPS, H_EP, 17, device=DEV)
        A_buf = torch.empty(J, N_LIVE_EPS, H_EP, 6, device=DEV)
        R_buf = torch.empty(J, N_LIVE_EPS, H_EP, device=DEV)
        Sn_buf = torch.empty(J, N_LIVE_EPS, H_EP, 17, device=DEV)
        o = env_live.reset(seed=live_seeds)[0]
        for t in range(H_EP):
            h_next = float(H_EP - 1 - t)
            x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, N_LIVE_EPS, 17)
            h_t = torch.full((J, N_LIVE_EPS, 1), h_next, device=DEV)
            mu = act_fn(x, h_t)
            a = (mu + Z_live[t]).clamp(-1, 1)
            o, pay, term, trunc, info = env_live.step(a.flatten(0, 1).cpu().numpy())
            assert not np.any(term) and (t == H_EP - 1) == bool(np.all(trunc))
            if t == H_EP - 1:
                o_true_next = np.stack(info["final_observation"]).astype(np.float32)
            else:
                o_true_next = np.asarray(o, np.float32)
            S_buf[:, :, t] = x
            A_buf[:, :, t] = a
            R_buf[:, :, t] = torch.from_numpy(np.asarray(pay, np.float32)).to(DEV).view(J, N_LIVE_EPS)
            Sn_buf[:, :, t] = torch.from_numpy(o_true_next).to(DEV).view(J, N_LIVE_EPS, 17)
        # Verify final-step Sn has no auto-reset jump!
        ds_998 = (Sn_buf[:, :, 998] - S_buf[:, :, 998]).abs().mean().item()
        ds_999 = (Sn_buf[:, :, 999] - S_buf[:, :, 999]).abs().mean().item()
        assert ds_999 < 3.0 * ds_998 + 1.0, f"Auto-reset leak at t=999: ds_998={ds_998:.3f}, ds_999={ds_999:.3f}"
        ret_ep = R_buf.sum(2).mean(1).cpu().numpy()
        print(f"  lived[{label:4s}]: {N_LIVE_EPS} eps/life, mean return {ret_ep.mean():.0f} ± {ret_ep.std(ddof=1)/J**0.5:.0f} (med {np.median(ret_ep):.0f}) | ds_998={ds_998:.3f}, ds_999={ds_999:.3f}")
        return (
            S_buf.reshape(J, N_LIVE_EPS * H_EP, 17),
            A_buf.reshape(J, N_LIVE_EPS * H_EP, 6),
            R_buf.reshape(J, N_LIVE_EPS * H_EP),
            Sn_buf.reshape(J, N_LIVE_EPS * H_EP, 17),
        )

    Sq_new, Aq_new, Rq_new, Snq_new = collect_episodes(rule_q, "LIVE")
    Sp_new, Ap_new, Rp_new, Snp_new = collect_episodes(lambda x, h: rule_p(x), "STAY")
    env_live.close()
    del Z_live
    print(f"  lived collection finished in {time.time() - t_l0:.1f}s")

    # Augment tapes (N + 10,000 rows each)
    S_live = torch.cat((S_base, Sq_new), dim=1)
    A_live = torch.cat((A_base, Aq_new), dim=1)
    R_live = torch.cat((R_base, Rq_new), dim=1)
    Sn_live = torch.cat((Sn_base, Snq_new), dim=1)

    S_stay = torch.cat((S_base, Sp_new), dim=1)
    A_stay = torch.cat((A_base, Ap_new), dim=1)
    R_stay = torch.cat((R_base, Rp_new), dim=1)
    Sn_stay = torch.cat((Sn_base, Snp_new), dim=1)
    del S_base, A_base, R_base, Sn_base, Sq_new, Aq_new, Rq_new, Snq_new, Sp_new, Ap_new, Rp_new, Snp_new, m_p_base
    torch.cuda.empty_cache()
    N_aug = S_live.shape[1]
    assert N_aug == N + N_LIVE_EPS * H_EP

    # --- 3. Re-teach body & bare_1side critic FROM BIRTH on STAY (standing on p) and LIVE (standing on q) ---
    print(f"\n--- Phase 3: Re-teach STAY (50k rows, stand=p) and LIVE (50k rows, stand=q) from birth ---")
    # Paired fresh birth seeds (different from BASE's 1/101) so STAY vs LIVE share identical init & order luck!
    F_stay, y0_s, y1_s = fit_body("STAY", S_stay, A_stay, R_stay, Sn_stay, init_seed=2, order_seed=22)
    body_stay = make_body_fn(F_stay, y0_s, y1_s)
    stand_stay_rows = torch.cat([rule_p(S_stay[:, k : k + 5000]) for k in range(0, N_aug, 5000)], dim=1)
    C_stay = fit_critic("STAY", S_stay, A_stay, R_stay, Sn_stay, stand_stay_rows, init_seed=303, order_seed=37)
    del stand_stay_rows
    S_cal_stay = S_stay[:, N_aug - 5000 : N_aug].clone()
    del S_stay, A_stay, R_stay, Sn_stay
    torch.cuda.empty_cache()

    F_live, y0_l, y1_l = fit_body("LIVE", S_live, A_live, R_live, Sn_live, init_seed=2, order_seed=22)
    body_live = make_body_fn(F_live, y0_l, y1_l)
    # Center LIVE's consistency term dA on the NEW standing rule q(s, h - 1)!
    stand_live_chunks = []
    for k in range(0, N_aug, 2500):
        sk = S_live[:, k : k + 2500]
        hk_next = (H_EP - 1 - (torch.arange(k, k + sk.shape[1], device=DEV) % H_EP)).float()[None, :, None].expand(J, sk.shape[1], 1)
        stand_live_chunks.append(rule_q(sk, hk_next))
    stand_live_rows = torch.cat(stand_live_chunks, dim=1)
    del stand_live_chunks
    C_live = fit_critic("LIVE", S_live, A_live, R_live, Sn_live, stand_live_rows, init_seed=303, order_seed=37)
    del stand_live_rows
    S_cal_live = S_live[:, N_aug - 5000 : N_aug].clone()
    del S_live, A_live, R_live, Sn_live
    torch.cuda.empty_cache()

    # Calibrate rms-0.1 next steps on each arm's own last 5,000 lived places
    m_cal_stay = rule_p(S_cal_stay)
    g_stay_cal = slope_det(C_stay, body_stay, S_cal_stay, m_cal_stay, h_cal_next_5k)
    unit_stay = 1.0 / g_stay_cal.square().mean((1, 2), True).sqrt().clamp(min=1e-8)

    m_cal_live = rule_q(S_cal_live, h_cal_next_5k)
    g_live_cal = slope_det(C_live, body_live, S_cal_live, m_cal_live, h_cal_next_5k)
    unit_live = 1.0 / g_live_cal.square().mean((1, 2), True).sqrt().clamp(min=1e-8)

    rms_0_eff = ((m_cal_0 + STEP_SIZE * g0_cal * unit_0).clamp(-1, 1) - m_cal_0).square().mean((1, 2)).sqrt().cpu().numpy()
    rms_s_eff = ((m_cal_stay + STEP_SIZE * g_stay_cal * unit_stay).clamp(-1, 1) - m_cal_stay).square().mean((1, 2)).sqrt().cpu().numpy()
    rms_l_eff = ((m_cal_live + STEP_SIZE * g_live_cal * unit_live).clamp(-1, 1) - m_cal_live).square().mean((1, 2)).sqrt().cpu().numpy()
    print(f"  post-clip step rms on own last-5k places: BASE={rms_0_eff.mean():.4f}, STAY={rms_s_eff.mean():.4f}, LIVE={rms_l_eff.mean():.4f}")

    def step_from_base(P_c, body_fn, unit_c):
        return lambda x, mu_s, h_t: (mu_s + STEP_SIZE * slope_det(P_c, body_fn, x, mu_s, h_t) * unit_c).clamp(-1, 1)

    step_base_fn = step_from_base(A_0, body_0, unit_0)
    step_stay_fn = step_from_base(C_stay, body_stay, unit_stay)
    step_live_fn = step_from_base(C_live, body_live, unit_live)

    # --- 4. Fresh-seed Grading with exact BODY vs CRITIC split (EPS_GRADE = 16, seeds 5000..5015, Z seed 9) ---
    print(f"\n--- Phase 4: Fresh grading ({EPS_GRADE} eps/life, seeds 5000..{5000+EPS_GRADE-1}, Z seed 9) ---")
    t_sim0 = time.time()
    env_roll = make_mujoco_vector_env("HalfCheetah-v4", J * EPS_GRADE, num_threads=2)
    env_probe = make_mujoco_vector_env("HalfCheetah-v4", J * EPS_GRADE, num_threads=1)
    verify_set_then_step(env_roll, env_probe, J * EPS_GRADE)

    grade_seeds = [5000 + e for _ in range(J) for e in range(EPS_GRADE)]
    Z_grade = torch.randn(H_EP, 1, EPS_GRADE, 6, generator=torch.Generator(device=DEV).manual_seed(9), device=DEV) * SIG

    def rollout_standing(stand_fn, critics_info):
        """Roll out standing rule; record X, M, G, V0, and per-critic m_signed / m_abs / m_sq."""
        X_rec = torch.empty(H_EP, J, EPS_GRADE, 17, device=DEV)
        M_rec = torch.empty(H_EP, J, EPS_GRADE, 6, device=DEV)
        nc = len(critics_info)
        m_sum = torch.zeros(nc, J, device=DEV)
        m_abs = torch.zeros(nc, J, device=DEV)
        m_sq = torch.zeros(nc, J, device=DEV)
        v0_out = torch.zeros(nc, J, device=DEV)
        o = env_roll.reset(seed=grade_seeds)[0]
        g_acc = np.zeros(J * EPS_GRADE, dtype=np.float64)
        for t in range(H_EP):
            h_cur, h_next = float(H_EP - t), float(H_EP - 1 - t)
            x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS_GRADE, 17)
            h_t = torch.full((J, EPS_GRADE, 1), h_next, device=DEV)
            mu = stand_fn(x, h_t)
            X_rec[t], M_rec[t] = x, mu
            z0 = Z_grade[t].expand(J, EPS_GRADE, 6)
            a_p = (mu + z0).clamp(-1, 1)
            v_curs = [eval_V(Pc, x, h_cur) for Pc in critics_info]
            if t == 0:
                for ci in range(nc):
                    v0_out[ci] = v_curs[ci].mean(1)
            o, pay, term, trunc, _ = env_roll.step(a_p.flatten(0, 1).cpu().numpy())
            assert not np.any(term) and (t == H_EP - 1) == bool(np.all(trunc))
            g_acc += pay
            pay_t = torch.from_numpy(np.asarray(pay, np.float32)).to(DEV).view(J, EPS_GRADE)
            x_next = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS_GRADE, 17)
            for ci, Pc in enumerate(critics_info):
                v_next = eval_V(Pc, x_next, h_next) if h_next > 0.0 else 0.0
                mt = pay_t + v_next - v_curs[ci]
                m_sum[ci] += mt.mean(1)
                m_abs[ci] += mt.abs().mean(1)
                m_sq[ci] += mt.square().mean(1)
        G_out = g_acc.reshape(J, EPS_GRADE).mean(1)
        return (X_rec, M_rec, G_out, v0_out.cpu().numpy(),
                m_sum.cpu().numpy(), m_abs.cpu().numpy(), (m_sq / H_EP).sqrt().cpu().numpy())

    def compute_at_p(X_rec, M_rec, step_fn, Pc, body_fn):
        ap = torch.zeros(J, device=DEV)
        for t in range(H_EP):
            h_next = float(H_EP - 1 - t)
            x0, m0 = X_rec[t], M_rec[t]
            z0 = Z_grade[t].expand(J, EPS_GRADE, 6)
            h_t = torch.full((J, EPS_GRADE, 1), h_next, device=DEV)
            to0 = step_fn(x0, m0, h_t)
            ap += (told(Pc, body_fn, x0, to0 + z0, h_next) - told(Pc, body_fn, x0, m0 + z0, h_next)).mean(1)
        return ap.cpu().numpy()

    def rollout_moved_with_probe(stand_fn, step_fn, Pc, body_fn, extra_stand_critics=()):
        """Roll out moved_fn + probe stand_fn at every visited place -> exact D_real_q, at_q, m_real."""
        env_probe.reset(seed=grade_seeds)
        o = env_roll.reset(seed=grade_seeds)[0]
        g_acc = np.zeros(J * EPS_GRADE, dtype=np.float64)
        at_q = torch.zeros(J, device=DEV)
        D_real_q = torch.zeros(J, device=DEV)
        m_real_q = torch.zeros(J, device=DEV)
        # Optionally also record X_q, M_q and standing m for extra_stand_critics (used on roll_q!)
        rec_extra = len(extra_stand_critics) > 0
        if rec_extra:
            X_rec = torch.empty(H_EP, J, EPS_GRADE, 17, device=DEV)
            M_rec = torch.empty(H_EP, J, EPS_GRADE, 6, device=DEV)
            ne = len(extra_stand_critics)
            ex_v0 = torch.zeros(ne, J, device=DEV)
            ex_msum = torch.zeros(ne, J, device=DEV)
            ex_mabs = torch.zeros(ne, J, device=DEV)
            ex_msq = torch.zeros(ne, J, device=DEV)

        for t in range(H_EP):
            h_cur, h_next = float(H_EP - t), float(H_EP - 1 - t)
            x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS_GRADE, 17)
            h_t = torch.full((J, EPS_GRADE, 1), h_next, device=DEV)
            mu_s = stand_fn(x, h_t)
            mu_m = step_fn(x, mu_s, h_t)
            if rec_extra:
                X_rec[t], M_rec[t] = x, mu_m
            z0 = Z_grade[t].expand(J, EPS_GRADE, 6)
            a_s = (mu_s + z0).clamp(-1, 1)
            a_m = (mu_m + z0).clamp(-1, 1)

            at_q += (told(Pc, body_fn, x, a_m, h_next) - told(Pc, body_fn, x, a_s, h_next)).mean(1)
            v_cur = eval_V(Pc, x, h_cur)
            if rec_extra:
                ex_vcur = [eval_V(Pex, x, h_cur) for Pex in extra_stand_critics]
                if t == 0:
                    for ei in range(ne):
                        ex_v0[ei] = ex_vcur[ei].mean(1)

            sync_probe_from_roll(env_roll, env_probe)
            o, pay_m, term, trunc, _ = env_roll.step(a_m.flatten(0, 1).cpu().numpy())
            assert not np.any(term) and (t == H_EP - 1) == bool(np.all(trunc))
            o_s, pay_s, _, _, _ = probe_step(env_probe, env_roll, a_s.flatten(0, 1).cpu().numpy())
            g_acc += pay_m

            pm_t = torch.from_numpy(np.asarray(pay_m, np.float32)).to(DEV).view(J, EPS_GRADE)
            ps_t = torch.from_numpy(np.asarray(pay_s, np.float32)).to(DEV).view(J, EPS_GRADE)
            if h_next > 0.0:
                xm_next = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS_GRADE, 17)
                xs_next = torch.from_numpy(np.asarray(o_s, np.float32)).to(DEV).view(J, EPS_GRADE, 17)
            vm_n = eval_V(Pc, xm_next, h_next) if h_next > 0.0 else 0.0
            vs_n = eval_V(Pc, xs_next, h_next) if h_next > 0.0 else 0.0
            D_real_q += ((pm_t + vm_n) - (ps_t + vs_n)).mean(1)
            m_real_q += ((ps_t + vs_n) - v_cur).mean(1)

            if rec_extra:
                for ei, Pex in enumerate(extra_stand_critics):
                    vex_n = eval_V(Pex, xm_next, h_next) if h_next > 0.0 else 0.0
                    mt_ex = pm_t + vex_n - ex_vcur[ei]
                    ex_msum[ei] += mt_ex.mean(1)
                    ex_mabs[ei] += mt_ex.abs().mean(1)
                    ex_msq[ei] += mt_ex.square().mean(1)

        G_m = g_acc.reshape(J, EPS_GRADE).mean(1)
        out = (G_m, at_q.cpu().numpy(), D_real_q.cpu().numpy(), m_real_q.cpu().numpy())
        if rec_extra:
            return out + (X_rec, M_rec, ex_v0.cpu().numpy(), ex_msum.cpu().numpy(), ex_mabs.cpu().numpy(), (ex_msq / H_EP).sqrt().cpu().numpy())
        return out

    # Rollout 1: standing p (evaluate A_0 and C_stay on p's own walk)
    X_p, M_p, G_p, v0_p, msum_p, mabs_p, mrms_p = rollout_standing(lambda x, h: rule_p(x), (A_0, C_stay))
    at_p_base = compute_at_p(X_p, M_p, step_base_fn, A_0, body_0)
    at_p_stay = compute_at_p(X_p, M_p, step_stay_fn, C_stay, body_stay)
    del X_p, M_p
    torch.cuda.empty_cache()

    # Rollout 2: rule q (simultaneously grades BASE step p->q via probe a_p AND serves as standing walk for LIVE!)
    (G_q, at_q_base, D_real_base, m_real_base_q,
     X_q, M_q, v0_q, msum_q, mabs_q, mrms_q) = rollout_moved_with_probe(
        lambda x, h: rule_p(x), step_base_fn, A_0, body_0, extra_stand_critics=(C_live,)
    )
    at_p_live = compute_at_p(X_q, M_q, step_live_fn, C_live, body_live)
    del X_q, M_q
    torch.cuda.empty_cache()

    # Rollout 3: STAY next step p_next (standing=p, moved=p_next, critic=C_stay)
    G_pnext, at_q_stay, D_real_stay, m_real_stay_q = rollout_moved_with_probe(
        lambda x, h: rule_p(x), step_stay_fn, C_stay, body_stay
    )

    # Rollout 4: LIVE next step q_next (standing=q, moved=q_next, critic=C_live)
    G_qnext, at_q_live, D_real_live, m_real_live_q = rollout_moved_with_probe(
        rule_q, step_live_fn, C_live, body_live
    )

    env_probe.close()
    env_roll.close()
    print(f"  grading (4 rollouts + 3 probe passes x {J*EPS_GRADE} envs) finished in {time.time() - t_sim0:.1f}s (total {time.time() - t_start:.1f}s)\n")

    # Verify ALL telescoping & 4-term exact identities!
    # 1) On standing walks: sum m == G - V0
    err_tel_p0 = float(np.max(np.abs(msum_p[0] - (G_p - v0_p[0]))))
    err_tel_ps = float(np.max(np.abs(msum_p[1] - (G_p - v0_p[1]))))
    err_tel_ql = float(np.max(np.abs(msum_q[0] - (G_q - v0_q[0]))))
    assert max(err_tel_p0, err_tel_ps, err_tel_ql) < 2e-2

    # 2) On all three steps (BASE, STAY, LIVE): whole_miss == BODY + CRITIC
    arms = [
        ("BASE (p->q, 40k)",      G_p, G_q,     at_p_base, at_q_base, D_real_base, m_real_base_q - msum_p[0], v0_p[0]),
        ("STAY (p->p_next, 50k)", G_p, G_pnext, at_p_stay, at_q_stay, D_real_stay, m_real_stay_q - msum_p[1], v0_p[1]),
        ("LIVE (q->q_next, 50k)", G_q, G_qnext, at_p_live, at_q_live, D_real_live, m_real_live_q - msum_q[0], v0_q[0]),
    ]
    max_id_err = 0.0
    for name, G_st, G_mv, ap, aq, dreal, cpart, _ in arms:
        bpart = dreal - aq
        whole = (G_mv - G_st) - aq
        max_id_err = max(max_id_err, float(np.max(np.abs(whole - (bpart + cpart)))))
    assert max_id_err < 2e-2, f"4-term identity mismatch: {max_id_err}"
    print(f"[CHECK] Standing telescoping max err = {max(err_tel_p0, err_tel_ps, err_tel_ql):.2e} | 4-term Astra identity max err = {max_id_err:.2e}\n")

    # --- 5. Reporting ---
    def fmt(x):
        return f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** 0.5:3.0f} ({np.median(x):+5.0f})"

    print(f"=== T2 DOES LIVING THE STEP MEND IT? (23 old lives, ep 39, n={N_LIVE_EPS} lived eps, EPS_grade={EPS_GRADE}, rms 0.10) ===")
    print("  arm                     stand_ret     V0_stand      V0/ret | gain                promise (at stand)  places x prom       whole miss          | BODY d_q(D-Dhat)    CRITIC (dq-dp)m     | D_real_q")
    res_map = {}
    for name, G_st, G_mv, ap, aq, dreal, cpart, v0_s in arms:
        gain = G_mv - G_st
        pxp = aq - ap
        whole = gain - aq
        bpart = dreal - aq
        v0_rat = v0_s / np.maximum(np.abs(G_st), 100.0)
        res_map[name[:4]] = dict(gain=gain, ap=ap, aq=aq, bpart=bpart, cpart=cpart, whole=whole, dreal=dreal, G_st=G_st, v0=v0_s)
        print(f"  {name:22s}  {G_st.mean():6.0f}        {v0_s.mean():6.0f}        {np.median(v0_rat):.2f}   | {fmt(gain):18s}  {fmt(ap):18s}  {fmt(pxp):18s}  {fmt(whole):18s}  | {fmt(bpart):18s}  {fmt(cpart):18s}  | {fmt(dreal):18s}")

    print("\n--- Standing-walk accuracy: is C_LIVE right where it has now lived (fresh episodes of q)? ---")
    print("  critic on fresh walk       true_ret      V0(s0,1000)   sum m               sum |m|             rms(m)")
    for lbl, g_w, v0_w, ms_w, ma_w, mr_w in (
        ("BASE A_0 on p (old, 40k)",   G_p, v0_p[0], msum_p[0], mabs_p[0], mrms_p[0]),
        ("STAY C_s on p (+10 p)",      G_p, v0_p[1], msum_p[1], mabs_p[1], mrms_p[1]),
        ("LIVE C_l on q (+10 q)",      G_q, v0_q[0], msum_q[0], mabs_q[0], mrms_q[0]),
    ):
        print(f"  {lbl:26s} {g_w.mean():6.0f}        {v0_w.mean():6.0f}        {fmt(ms_w):18s}  {fmt(ma_w):18s}  {mr_w.mean():5.2f} ± {mr_w.std(ddof=1)/J**0.5:4.2f} (med {np.median(mr_w):5.2f})")
    print(f"  BASE A_0 old-rule m at q's places (before living q): sum_q m_A0 = {fmt(m_real_base_q)} (vs sum_p m_A0 = {fmt(msum_p[0])}, diff = CRITIC_BASE)")

    # Key paired comparisons (LIVE vs STAY, STAY vs BASE, LIVE vs BASE)
    print("\n--- Paired contrasts & decision ratios (Lead ac2dc2c6) ---")
    L, S, B = res_map["LIVE"], res_map["STAY"], res_map["BASE"]
    def pair_report(tag, x_num, x_den):
        d = x_num - x_den
        da = np.abs(x_num) - np.abs(x_den)
        rm = abs(x_num.mean()) / max(abs(x_den.mean()), 1.0)
        ra = np.abs(x_num).mean() / max(np.abs(x_den).mean(), 1.0)
        sm = int((np.abs(x_num) < np.abs(x_den)).sum())
        hv = int((np.abs(x_num) < 0.5 * np.abs(x_den)).sum())
        print(f"  {tag:24s}: diff {fmt(d)} | |mean| ratio={rm:.3f} | mean(|.|) ratio={ra:.3f} | d|.| {fmt(da)} (smaller {sm}/{J}, halved {hv}/{J})")

    pair_report("LIVE vs STAY CRITIC", L["cpart"], S["cpart"])
    pair_report("LIVE vs STAY BODY",   L["bpart"], S["bpart"])
    pair_report("LIVE vs STAY whole",  L["whole"], S["whole"])
    pair_report("LIVE vs STAY promise",L["ap"],    S["ap"])
    pair_report("LIVE vs STAY gain",   L["gain"],  S["gain"])
    pair_report("STAY vs BASE CRITIC", S["cpart"], B["cpart"])
    pair_report("LIVE vs BASE CRITIC", L["cpart"], B["cpart"])
    pair_report("C_l vs A_0 sum_q m",  msum_q[0],  m_real_base_q)

    for tag, d in (("BASE", B), ("STAY", S), ("LIVE", L)):
        print(f"  Share of whole miss ({tag}): BODY={d['bpart'].mean()/d['whole'].mean():+.2%}, CRITIC={d['cpart'].mean()/d['whole'].mean():+.2%} (|BODY|/|CRITIC|={abs(d['bpart'].mean())/max(abs(d['cpart'].mean()),1):.2f})")

    print("\n--- Per-life breakdown (BASE / STAY / LIVE) ---")
    print(f"  {'life':18s} G_p   G_q   | B_cr  S_cr  L_cr  | B_bd  S_bd  L_bd  | m_q(A0) m_q(Cl) | g_S   g_L")
    for j in range(J):
        print(f"  {lives[j]['name'][:18]:18s} {G_p[j]:4.0f}  {G_q[j]:4.0f}  | {B['cpart'][j]:+5.0f} {S['cpart'][j]:+5.0f} {L['cpart'][j]:+5.0f} | {B['bpart'][j]:+5.0f} {S['bpart'][j]:+5.0f} {L['bpart'][j]:+5.0f} | {m_real_base_q[j]:+7.0f} {msum_q[0][j]:+7.0f} | {S['gain'][j]:+5.0f} {L['gain'][j]:+5.0f}")


if __name__ == "__main__":
    main()
