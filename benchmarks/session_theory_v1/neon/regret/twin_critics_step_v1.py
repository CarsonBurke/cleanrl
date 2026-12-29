"""Two-seed bare_1side twin test with exact BODY vs CRITIC split of `places x old miss`.

Lead 37f2053a + 68ddcbc6 + e51bd759 (Astra's two catches, checked by Lead):
  On the 23 old lives (exact does_settling_keep_promises cohort), rms 0.1 only, episode 39 first
  (49 only if 39 leaves it open): train ONE shared plain (512, 512) body net and TWO independent
  bare_1side critics A and B (same BareVANet, same causal tape 0..N-1, same one-sided semi-gradient
  lesson and L2, differing ONLY in birth initialization seed and minibatch row-order seed).
  Step along A's landing slope (rms 0.1), along B's landing slope (rms 0.1), and along a paired
  random smooth step +-rand of the same rms 0.1 in the actor's outputs (newborn ActorNet per life,
  exact along_the_ridge.py convention).

Exact 4-term finite-horizon Astra identity (V(., 0) == 0 => dh == 0 identically):
    gain = promise (at p) + (d_q - d_p) . Dhat + d_q . (D - Dhat) + (d_q - d_p) . m
where:
  - Dhat(x, t) = [r_hat(x, a_q) + V(s'_hat(x, a_q), h-1)] - [r_hat(x, a_p) + V(s'_hat(x, a_p), h-1)]
    is the one-turn contrast through the learnt body (`told`),
  - D(x, t)    = [r_true(x, a_q) + V(s'_true(x, a_q), h-1)] - [r_true(x, a_p) + V(s'_true(x, a_p), h-1)]
    is the REAL one-turn contrast under the same critic V (measured by setting a probe simulator to the
    exact MuJoCo state of each place visited by q and taking one real turn with a_p under the same noise z;
    never used by any method, measurement only),
  - m(x, t)    = r_true(x, a_p) + V(s'_true(x, a_p), h-1) - V(x, h) is the critic's REAL old one-turn miss.
Thus the old whole miss term `gain - at_q` splits EXACTLY into:
  1. BODY part   = d_q . (D - Dhat)    (0 identically if the learnt body is exact),
  2. CRITIC part = (d_q - d_p) . m     (0 in expectation if V is the exact worth V^p of the standing rule).

Decision rule (Lead e51bd759):
  - First compare BODY part vs CRITIC part: if BODY part is the larger one, the learnt body (not the
    critic) is what is wrong off-path and the question changes.
  - Judge "luck of one net" vs "common to the tape" on the CRITIC part:
      * A large and B small on A's step (pooled symmetrically over A/B) => luck of one net.
      * B about equal to A => common to the tape (no re-teaching without new rows will cure it).
  - Random-step control (+-rand, rms 0.1): guards against a critic that merely claims ~0 on any foreign
    step; report true gain, promise, places x prom, BODY part, and CRITIC part on +-rand too.

Scope note: measurement only; NOT a plan to act on several critics (one model, no sampled critics).

Pre-registered guesses (Neon, written before running ep 39):
  P1  (Slope & value agreement on S_cal): mean cos(g_A, g_B) in [0.45, 0.72] (65%);
      mean corr(V_A, V_B) > 0.95 (85%).
  P2a (BODY vs CRITIC split on pooled OWN step, whole miss in [-850, -600]):
      both parts materially negative, with CRITIC larger than BODY (~55-80% CRITIC, 20-45% BODY):
      CRITIC part in [-650, -300], BODY part in [-350, -80] (60%; ~30% chance BODY is the larger one).
  P2b (Primary verdict on CRITIC part — pooled OWN vs TWIN):
      TWIN CRITIC drops substantially: |twin_critic|/|own_critic| in [0.20, 0.60] (60%), paired
      twin_critic - own_critic > +200 (> 3 SE, 70%) — major one-net luck plus a tape-common residual.
      BODY part also drops from OWN to TWIN, by a smaller share: |twin_body|/|own_body| in [0.40, 0.85] (55%).
  P3  (Pooled OWN vs TWIN promise at p):
      own promise in [+1400, +1900]; twin promise drops 35-65% to [+550, +1150] (60%).
  P4  (Random control +-rand true gain): strongly negative in [-900, -350] (70%), worse than A/B step
      by > 400 (> 4 SE).
  P5  (Random control +-rand promise, BODY, CRITIC):
      pooled promise on +-rand in [-250, +50] (65%, far below twin promise on A/B step);
      BODY part small-to-moderate in [-200, +50] (65%); CRITIC part carries most of the random-step
      miss in [-500, -150] (60%).
  P6  (Wall-clock runtime, all 24 episodes/life): ~2-4 min on 4 CPU threads (1 body + 2 critics +
      5 rollouts + 4 exact probe passes on 552 envs).

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/twin_critics_step_v1.py 39|49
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
    """Exact bare_1side network from promise_gate_v2.py: V(s, h) = h * f_V, dA = h * g_A . (a - m)."""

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
    """Copy exact MuJoCo state (qpos, qvel, qacc_warmstart) from env_roll to env_probe."""
    for br, bp in zip(env_roll._bases, env_probe._bases):
        bp.data.qpos[:] = br.data.qpos
        bp.data.qvel[:] = br.data.qvel
        bp.data.qacc_warmstart[:] = br.data.qacc_warmstart
    env_probe._episode_lengths[:] = 0


def probe_step(env_probe, runner_env, actions_np):
    """Take one real step on env_probe using runner_env's C thread pool."""
    env_probe.step_submit(actions_np, runner=runner_env)
    return env_probe.step_collect()


def verify_set_then_step(env_roll, env_probe, num_envs):
    """Verify bit-exact reproduction of a plain rollout step via sync_probe_from_roll + probe_step."""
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
    age_str = sys.argv[1] if len(sys.argv) > 1 else "39"
    assert age_str in ("39", "49"), f"Expected arg 39 or 49, got {age_str}"
    ep_num = int(age_str)
    i_age = {"39": 1, "49": 0}[age_str]

    # Load exact 23 old lives (does_settling_keep_promises cohort)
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
        a_net.load_state_dict(C[i_age]["actor"])
        lives.append(dict(
            name=short_life_name(bn),
            net=a_net.net,
            om=C[i_age]["obs_mean"].float(),
            os=C[i_age]["obs_std"].float(),
            n=int(C[i_age]["step"]),
            er=er,
            rows=[D[k].float() for k in ("S", "A", "R", "Sn")],
        ))
    J = len(lives)
    assert J == 23, f"Expected 23 old lives, got {J}"
    print(f"Loaded J={J} old lives for ep {age_str}")

    one_act = lives[0]["net"]
    P_act = stack_module_state([L["net"] for L in lives])[0]
    call_act = vmap(lambda p, x: functional_call(one_act, (p, {}), (x,)))
    om = torch.stack([L["om"] for L in lives])[:, None]
    os_ = torch.stack([L["os"] for L in lives])[:, None]
    norm = lambda s: ((s - om) / os_).clamp(-10, 10)
    rule = lambda s: call_act(P_act, norm(s)).clamp(-1, 1)

    N = lives[0]["n"]
    assert all(L["n"] == N for L in lives)
    tS, tA, tR, tN = (torch.stack([L["rows"][k][: N + 2000] for L in lives]).to(DEV) for k in range(4))
    tR = tR.reshape(J, -1)
    assert tR.shape == (J, N + 2000)
    tNS, tNSn = norm(tS), norm(tN)
    x_all = torch.cat((tNS, tA), 2)
    y_all = torch.cat((tN - tS, tR.view(J, -1, 1)), 2)
    y0, y1 = y_all[:, :N].mean(1, True), y_all[:, :N].std(1, keepdim=True)
    y_all = (y_all - y0) / y1
    lane = torch.arange(J, device=DEV)[:, None]

    # Standing rule action on all causal rows 0..N-1
    m_rows = torch.cat([rule(tS[:, k : k + 5000]) for k in range(0, N, 5000)], dim=1)
    h_idx = torch.arange(N, device=DEV) % H_EP
    Ht_all = (H_EP - h_idx).float()[None, :, None].expand(J, N, 1)
    Hn_all = Ht_all - 1.0

    # --- 1. Fit ONE shared plain (512, 512) body net on causal rows 0..N-1 ---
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
    print(f"body[plain] next-2000 R^2: ds {fit_b[:, :17].mean():.4f} (worst {fit_b[:, :17].mean(0).min():.4f}), pay {fit_b[:, 17].mean():.4f} ({time.time() - t_b0:.1f}s)")

    # --- 2. Fit TWO independent bare_1side critics A and B (different birth seeds + row-order seeds) ---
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
    assert float(init_cos.abs().max().item()) < 0.15, f"Init weights unexpectedly correlated: {init_cos.abs().max()}"
    print(f"  init check: mean cos(v_net.0.weight A, B) = {init_cos.mean():+.4f} (max |cos| = {init_cos.abs().max():.4f})")

    def loss_1s(p, ns, nsn, a, mc, r, ht, hn):
        vt = bare_va_value_fn(tpl_va, p, ns, ht)
        vn = bare_va_value_fn(tpl_va, p, nsn, hn).detach()
        da = bare_va_da_fn(tpl_va, p, ns, ht, a - mc)
        res = vt + da - r - vn
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg

    def fit_twin(name, P_dict, order_seed):
        tc = time.time()
        g_fn = vmap(torch.func.grad(loss_1s))
        M1 = {k: torch.zeros_like(v) for k, v in P_dict.items()}
        M2 = {k: torch.zeros_like(v) for k, v in P_dict.items()}
        gen = torch.Generator(device=DEV).manual_seed(order_seed)
        for t in range(1, CRITIC_STEPS + 1):
            at = torch.randint(N, (J, CRITIC_BATCH), generator=gen, device=DEV)
            lr = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / CRITIC_STEPS)) + 1e-5
            g = g_fn(P_dict, tNS[lane, at], tNSn[lane, at], tA[lane, at], m_rows[lane, at],
                     tR[lane, at], Ht_all[lane, at], Hn_all[lane, at])
            adam_step(P_dict, g, M1, M2, t, lr, grad_clip=10.0)
        del M1, M2, g_fn
        torch.cuda.empty_cache()
        print(f"    fit[{name}] {CRITIC_STEPS} steps (B={CRITIC_BATCH}, order_seed={order_seed}) in {time.time() - tc:.1f}s")

    fit_twin("A", P_A, order_seed=17)
    fit_twin("B", P_B, order_seed=29)
    print(f"  both critics trained in {time.time() - t_c0:.1f}s")

    P_crit = (P_A, P_B)
    v_eval = vmap(lambda p, ns, h: bare_va_value_fn(tpl_va, p, ns, h))

    # --- 3. Offline calibration & agreement diagnostics on A vs B ---
    print("\n--- Offline diagnostics & A/B agreement ---")
    s0_last5 = tS[:, N - 5000 : N : H_EP]
    ret_last5 = np.array([L["er"][ep_num - 4 : ep_num + 1].mean() for L in lives])
    h1000 = torch.full((J, 5, 1), float(H_EP), device=DEV)
    S_ho, R_ho, Sn_ho = tS[:, N : N + 2000], tR[:, N : N + 2000], tN[:, N : N + 2000]
    ho_ret = R_ho.view(J, 2, H_EP).sum(2).mean(1).cpu().numpy()
    h_ho = (H_EP - (torch.arange(2000, device=DEV) % H_EP)).float()[None, :, None].expand(J, 2000, 1)
    hn_ho = h_ho - 1.0
    pitch = tS[:, :N, 1].abs()
    has_fall = (pitch > 1.5).sum(1) >= 200

    for idx_c, cname in enumerate(("A", "B")):
        Pc = P_crit[idx_c]
        v0 = v_eval(Pc, norm(s0_last5), h1000).mean(1).cpu().numpy()
        vt_ho = v_eval(Pc, norm(S_ho), h_ho)
        vn_ho = v_eval(Pc, norm(Sn_ho), hn_ho)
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
        fg = np.array(fall_gaps) if fall_gaps else np.array([np.nan])
        print(f"  critic {cname}: V0/ret med={np.median(v0/ret_last5):.2f} (mean {np.mean(v0/ret_last5):.2f}) | fall@h500 med={np.median(fg):+7.0f} ({len(fall_gaps)} lives) | ho_e_rms med={np.median(e_rms):5.2f} | ho_B/ret med={np.median(b_over_ret):.2f}")

    # --- 4. Slopes, slope cosine on S_cal, value correlation on S_cal, and newborn-net random step ---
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

    # Newborn ActorNet random smooth direction per life (exact along_the_ridge.py convention)
    torch.manual_seed(77)
    born = [ActorNet(17, 6, 128).to(DEV).net for _ in range(J)]
    P_rnd = stack_module_state(born)[0]
    one_rnd = born[0]
    del born
    call_rnd = vmap(lambda p, x: functional_call(one_rnd, (p, {}), (x,)))
    rnd_cal = call_rnd(P_rnd, norm(S_cal))
    unit_rnd = 1.0 / rnd_cal.square().mean((1, 2), True).sqrt().clamp(min=1e-8)

    # Agreement stats on S_cal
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
    rms_rp_eff = ((m_cal + STEP_SIZE * rnd_cal * unit_rnd).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()
    rms_rm_eff = ((m_cal - STEP_SIZE * rnd_cal * unit_rnd).clamp(-1, 1) - m_cal).square().mean((1, 2)).sqrt().cpu().numpy()

    print(f"  S_cal cos(g_A, g_B): mean {cos_cal.mean():+.4f} ± {cos_cal.std(ddof=1)/J**0.5:.4f}, med {np.median(cos_cal):+.4f} (min {cos_cal.min():+.3f}, max {cos_cal.max():+.3f})")
    print(f"  S_cal ||g_A||/||g_B||: med {np.median(ratio_g):.3f} | corr(V_A, V_B): mean {corr_V.mean():.4f} (med {np.median(corr_V):.4f}) | rms(V_A-V_B)/sd(V): med {np.median(v_rms_diff/v_sd_mean):.4f}")
    print(f"  S_cal post-clip step rms: A={rms_A_eff.mean():.4f}, B={rms_B_eff.mean():.4f}, rand+={rms_rp_eff.mean():.4f}, rand-={rms_rm_eff.mean():.4f}")

    # --- 5. Simulator evaluation with exact BODY vs CRITIC split (all 24 episodes/life) ---
    # Moves: 0=standing, 1=step_A, 2=step_B, 3=rand+, 4=rand-
    MOVES = ("standing", "step_A", "step_B", "rand+", "rand-")
    K = len(MOVES)
    t_sim0 = time.time()
    env_roll = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=4)
    env_probe = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=1)
    verify_set_then_step(env_roll, env_probe, J * EPS)

    seeds_je = [5000 + e for _ in range(J) for e in range(EPS)]
    Z = torch.randn(H_EP, 2, 1, EPS, 6, generator=torch.Generator(device=DEV).manual_seed(9), device=DEV) * SIG

    G = np.zeros((J, K), dtype=np.float64)
    at_p = torch.zeros(2, K, J, device=DEV)          # E_p [sum Dhat]
    at_q = torch.zeros(2, K, J, device=DEV)          # E_q [sum Dhat]
    D_real_q = torch.zeros(2, K, J, device=DEV)      # E_q [sum D_true]
    m_real = torch.zeros(2, K, J, device=DEV)        # E_k [sum m_true(x, a_p)] (real old one-turn miss)

    # Pass 0: standing rule (record X0, M0 for exact at_p and cos_X0; accumulate m_real[:, 0])
    X0 = torch.empty(H_EP, J, EPS, 17, device=DEV)
    M0 = torch.empty(H_EP, J, EPS, 6, device=DEV)
    o = env_roll.reset(seed=seeds_je)[0]
    g_acc = np.zeros(J * EPS, dtype=np.float64)
    for t in range(H_EP):
        h_cur = float(H_EP - t)
        h_next = float(H_EP - 1 - t)
        x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
        m = rule(x)
        X0[t], M0[t] = x, m
        z0 = Z[t, 0].expand(J, EPS, 6)
        a_p = (m + z0).clamp(-1, 1)
        v_cur0 = [eval_V(ce, x, h_cur) for ce in (0, 1)]
        o, pay, term, trunc, _ = env_roll.step(a_p.flatten(0, 1).cpu().numpy())
        assert not np.any(term)
        assert (t == H_EP - 1) == bool(np.all(trunc))
        g_acc += pay
        pay_t = torch.from_numpy(np.asarray(pay, np.float32)).to(DEV).view(J, EPS)
        x_next = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
        for ce in (0, 1):
            v_next = eval_V(ce, x_next, h_next) if h_next > 0.0 else 0.0
            m_real[ce, 0] += (pay_t + v_next - v_cur0[ce]).mean(1)
    G[:, 0] = g_acc.reshape(J, EPS).mean(1)

    # Compute exact at_p (Dhat summed over standing places X0) + cos(g_A, g_B) on X0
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
        r0 = call_rnd(P_rnd, norm(x0)) * unit_rnd
        tos = (
            (m0 + STEP_SIZE * gA0 * unit_A).clamp(-1, 1),
            (m0 + STEP_SIZE * gB0 * unit_B).clamp(-1, 1),
            (m0 + STEP_SIZE * r0).clamp(-1, 1),
            (m0 - STEP_SIZE * r0).clamp(-1, 1),
        )
        base_t = [told(ce, x0, m0 + z0, h_next) for ce in (0, 1)]
        for k, to0 in enumerate(tos, 1):
            for ce in (0, 1):
                at_p[ce, k] += (told(ce, x0, to0 + z0, h_next) - base_t[ce]).mean(1)
    cos_x0 = (dot_x0 / (nA_x0.sqrt() * nB_x0.sqrt()).clamp(min=1e-12)).cpu().numpy()
    del X0, M0
    torch.cuda.empty_cache()

    # Passes k = 1..4: step_A, step_B, rand+, rand-, with exact 1-turn real probe for a_p at every place visited!
    env_probe.reset(seed=seeds_je)
    for k in range(1, K):
        o = env_roll.reset(seed=seeds_je)[0]
        g_acc = np.zeros(J * EPS, dtype=np.float64)
        for t in range(H_EP):
            h_cur = float(H_EP - t)
            h_next = float(H_EP - 1 - t)
            x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
            m = rule(x)
            z0 = Z[t, 0].expand(J, EPS, 6)
            e0 = Z[t, 1].expand(J, EPS, 6)
            h_t = torch.full((J, EPS, 1), h_next, device=DEV)
            if k == 1:
                to = (m + STEP_SIZE * slope_one(0, x, m, e0, h_t) * unit_A).clamp(-1, 1)
            elif k == 2:
                to = (m + STEP_SIZE * slope_one(1, x, m, e0, h_t) * unit_B).clamp(-1, 1)
            elif k == 3:
                to = (m + STEP_SIZE * call_rnd(P_rnd, norm(x)) * unit_rnd).clamp(-1, 1)
            else:
                to = (m - STEP_SIZE * call_rnd(P_rnd, norm(x)) * unit_rnd).clamp(-1, 1)
            a_p = (m + z0).clamp(-1, 1)
            a_q = (to + z0).clamp(-1, 1)

            # Learnt-body contrast Dhat at current place x
            for ce in (0, 1):
                at_q[ce, k] += (told(ce, x, a_q, h_next) - told(ce, x, a_p, h_next)).mean(1)
            v_cur = [eval_V(ce, x, h_cur) for ce in (0, 1)]

            # Snapshot exact MuJoCo state BEFORE stepping env_roll, then take BOTH real 1-turn steps:
            #   1) env_roll advances with a_q -> (r_true_q, x_next_q)
            #   2) env_probe takes 1 real step from the exact same state with a_p -> (r_true_p, x_next_p)
            sync_probe_from_roll(env_roll, env_probe)
            o, pay_q, term, trunc, _ = env_roll.step(a_q.flatten(0, 1).cpu().numpy())
            assert not np.any(term)
            assert (t == H_EP - 1) == bool(np.all(trunc))
            o_p, pay_p, _, _, _ = probe_step(env_probe, env_roll, a_p.flatten(0, 1).cpu().numpy())
            g_acc += pay_q

            pq_t = torch.from_numpy(np.asarray(pay_q, np.float32)).to(DEV).view(J, EPS)
            pp_t = torch.from_numpy(np.asarray(pay_p, np.float32)).to(DEV).view(J, EPS)
            if h_next > 0.0:
                xq_next = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
                xp_next = torch.from_numpy(np.asarray(o_p, np.float32)).to(DEV).view(J, EPS, 17)
            for ce in (0, 1):
                vq_n = eval_V(ce, xq_next, h_next) if h_next > 0.0 else 0.0
                vp_n = eval_V(ce, xp_next, h_next) if h_next > 0.0 else 0.0
                t_true_q = pq_t + vq_n
                t_true_p = pp_t + vp_n
                D_real_q[ce, k] += (t_true_q - t_true_p).mean(1)
                m_real[ce, k] += (t_true_p - v_cur[ce]).mean(1)
        G[:, k] = g_acc.reshape(J, EPS).mean(1)
    env_probe.close()
    env_roll.close()

    at_p = at_p.cpu().numpy()
    at_q = at_q.cpu().numpy()
    D_real_q = D_real_q.cpu().numpy()
    m_real = m_real.cpu().numpy()
    print(f"  X0 cos(g_A, g_B): mean {cos_x0.mean():+.4f} ± {cos_x0.std(ddof=1)/J**0.5:.4f}, med {np.median(cos_x0):+.4f}")
    print(f"  simulator ({K} rollouts + {K-1} exact probe passes x {J*EPS} envs x 1000 steps) finished in {time.time() - t_sim0:.1f}s (total {time.time() - t_start:.1f}s)\n")

    # Verify exact 4-term Astra identity across EVERY (critic, move, life):
    #   whole_miss = gain - at_q == body_part + critic_part
    #   body_part   = D_real_q - at_q     = d_q . (D - Dhat)
    #   critic_part = m_real_q - m_real_p = (d_q - d_p) . m
    body_part = D_real_q - at_q
    critic_part = m_real - m_real[:, :1]
    max_id_err = 0.0
    for ce in (0, 1):
        for k in range(1, K):
            gain = G[:, k] - G[:, 0]
            whole = gain - at_q[ce, k]
            err = float(np.max(np.abs(whole - (body_part[ce, k] + critic_part[ce, k]))))
            max_id_err = max(max_id_err, err)
    assert max_id_err < 2e-2, f"Exact BODY+CRITIC identity mismatch: {max_id_err}"
    print(f"[CHECK] Exact 4-term Astra identity verified across all (critic, move, life): max |whole - (BODY+CRITIC)| = {max_id_err:.2e}\n")

    # --- 6. Reporting ---
    def fmt(x):
        return f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** 0.5:3.0f} ({np.median(x):+5.0f})"

    print(f"=== TWIN CRITICS BODY vs CRITIC SPLIT (bare_1side, 23 old lives, ep {age_str}, rms {STEP_SIZE:.2f}, standing pay {G[:, 0].mean():.0f}) ===")
    print("  row                     gain                promise (at p)      places x prom       whole miss          | BODY d_q(D-Dhat)    CRITIC (dq-dp)m     | D_real_q")
    def print_row(label, gain, prom, qclaim, bpart, cpart):
        pxp = qclaim - prom
        whole = gain - qclaim
        dreal = qclaim + bpart
        print(f"  {label:22s}  {fmt(gain):18s}  {fmt(prom):18s}  {fmt(pxp):18s}  {fmt(whole):18s}  | {fmt(bpart):18s}  {fmt(cpart):18s}  | {fmt(dreal):18s}")

    for k, mname in ((1, "step_A"), (2, "step_B"), (3, "rand+"), (4, "rand-")):
        g_k = G[:, k] - G[:, 0]
        for ce, cname in ((0, "A"), (1, "B")):
            print_row(f"{cname} on {mname}", g_k, at_p[ce, k], at_q[ce, k], body_part[ce, k], critic_part[ce, k])

    # Pooled symmetric summaries (per-life averages -> honest SE across J=23 independent lives)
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

    g_rnd = 0.5 * ((G[:, 3] - G[:, 0]) + (G[:, 4] - G[:, 0]))
    p_rnd = 0.25 * (at_p[0, 3] + at_p[1, 3] + at_p[0, 4] + at_p[1, 4])
    q_rnd = 0.25 * (at_q[0, 3] + at_q[1, 3] + at_q[0, 4] + at_q[1, 4])
    b_rnd = 0.25 * (body_part[0, 3] + body_part[1, 3] + body_part[0, 4] + body_part[1, 4])
    c_rnd = 0.25 * (critic_part[0, 3] + critic_part[1, 3] + critic_part[0, 4] + critic_part[1, 4])
    w_rnd = g_rnd - q_rnd

    print_row("OWN  (A->A, B->B)", g_own, p_own, q_own, b_own, c_own)
    print_row("TWIN (B->A, A->B)", g_own, p_twn, q_twn, b_twn, c_twn)
    print_row("RAND (+-rand, A&B)", g_rnd, p_rnd, q_rnd, b_rnd, c_rnd)

    # Paired contrasts & decision ratios
    print("\n--- Paired contrasts & decision metrics (Lead e51bd759) ---")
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

    own_body_share = b_own.mean() / w_own.mean() if abs(w_own.mean()) > 1e-6 else float("nan")
    own_crit_share = c_own.mean() / w_own.mean() if abs(w_own.mean()) > 1e-6 else float("nan")
    twn_body_share = b_twn.mean() / w_twn.mean() if abs(w_twn.mean()) > 1e-6 else float("nan")
    twn_crit_share = c_twn.mean() / w_twn.mean() if abs(w_twn.mean()) > 1e-6 else float("nan")
    print(f"  Share of whole miss: OWN  BODY={own_body_share:+.2%}, CRITIC={own_crit_share:+.2%} (|BODY|/|CRITIC|={abs(b_own.mean())/max(abs(c_own.mean()),1):.2f})")
    print(f"                       TWIN BODY={twn_body_share:+.2%}, CRITIC={twn_crit_share:+.2%} (|BODY|/|CRITIC|={abs(b_twn.mean())/max(abs(c_twn.mean()),1):.2f})")
    print(f"  TWIN vs RAND:  dGain {fmt(g_own - g_rnd)} | dProm {fmt(p_twn - p_rnd)} | dD_real_q {fmt((q_twn + b_twn) - (q_rnd + b_rnd))}")

    # Random-step linear half-diff vs symmetric bend
    g_lin = 0.5 * ((G[:, 3] - G[:, 0]) - (G[:, 4] - G[:, 0]))
    p_lin = 0.5 * (0.5 * (at_p[0, 3] + at_p[1, 3]) - 0.5 * (at_p[0, 4] + at_p[1, 4]))
    dr_lin = 0.5 * (0.5 * (D_real_q[0, 3] + D_real_q[1, 3]) - 0.5 * (D_real_q[0, 4] + D_real_q[1, 4]))
    corr_lin_p = float(np.corrcoef(p_lin, g_lin)[0, 1])
    corr_lin_dr = float(np.corrcoef(dr_lin, g_lin)[0, 1])
    sign_lin_p = int((np.sign(p_lin) == np.sign(g_lin)).sum())
    print(f"  RAND linear half-diff: sd(gain)={g_lin.std(ddof=1):.0f}, sd(prom)={p_lin.std(ddof=1):.0f}, corr(prom, gain)={corr_lin_p:+.3f} (sign {sign_lin_p}/{J}), corr(D_real_q, gain)={corr_lin_dr:+.3f}")
    print(f"  RAND symmetric bend  : gain={g_rnd.mean():+.0f}±{g_rnd.std(ddof=1)/J**0.5:.0f}, prom={p_rnd.mean():+.0f}±{p_rnd.std(ddof=1)/J**0.5:.0f}, D_real_q={(q_rnd+b_rnd).mean():+.0f}±{(q_rnd+b_rnd).std(ddof=1)/J**0.5:.0f}, BODY={b_rnd.mean():+.0f}±{b_rnd.std(ddof=1)/J**0.5:.0f}, CRITIC={c_rnd.mean():+.0f}±{c_rnd.std(ddof=1)/J**0.5:.0f}")

    # Per-life compact table for auditability
    print("\n--- Per-life breakdown (pooled OWN vs TWIN vs RAND, sorted by cos_cal) ---")
    print(f"  {'life':18s} cos_c  g_own  p_own  b_own  c_own |  p_twn  b_twn  c_twn |  g_rnd  p_rnd  b_rnd  c_rnd")
    for j in np.argsort(cos_cal):
        print(f"  {lives[j]['name'][:18]:18s} {cos_cal[j]:+.2f}  {g_own[j]:+5.0f}  {p_own[j]:+5.0f}  {b_own[j]:+5.0f}  {c_own[j]:+5.0f} |  {p_twn[j]:+5.0f}  {b_twn[j]:+5.0f}  {c_twn[j]:+5.0f} |  {g_rnd[j]:+5.0f}  {p_rnd[j]:+5.0f}  {b_rnd[j]:+5.0f}  {c_rnd[j]:+5.0f}")


if __name__ == "__main__":
    main()
