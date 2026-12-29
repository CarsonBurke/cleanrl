"""Multi-step real-pay critics (reaches 30 & 100; n = all, 10, 1; budgets 100k & 900k) + Part (2) all-turns k=100 ruler (Lead 1a05eb42).

Part (1): Trains 12 shared 3x256 LayerNorm+SiLU critics (V = h * f(s, feat(h)), V(.,0)=0) in ONE batched
compiled graph (D = 12 * 4 = 48 lanes, B = 256, U = 60,000, cosine LR 6e-4 -> 3e-5, Polyak avg final quarter)
on exact CRN batches from the saved frozen-actor cache:
  Budgets: 100k (100 eps -> 90k valid rows, ~1 real life) and 900k (900 eps -> 810k valid rows, 10x life).
  Reaches & n-step targets (h uniform in 1..H_max; all rows t in 0..899 so t + h <= 1000 strictly inside ep):
    - r30_all  : H_max=30,  real pay of all h turns  sum_{j<h} r_{t+j}
    - r30_n10  : H_max=30,  real pay for min(h,10) turns + own V_{h-10}(s_{t+10}) beyond
    - r30_n1   : H_max=30,  real pay for 1 turn + own V_{h-1}(s_{t+1}) beyond
    - r100_all : H_max=100, real pay of all h turns  sum_{j<h} r_{t+j}
    - r100_n10 : H_max=100, real pay for min(h,10) turns + own V_{h-10}(s_{t+10}) beyond
    - r100_n1  : H_max=100, real pay for 1 turn + own V_{h-1}(s_{t+1}) beyond
  Graded with write_grade_mid_v1.py's exact antithetic mid-life steering ruler (40 x 512 = 20,480 states/life,
  real simulator, truth at k = 10 and k = 30; r30_* queried at h=29; r100_* queried at BOTH h=99 and h=29).

Part (2): Tests the zero-bias all-turns Rao-Blackwellized clipped-Gaussian score ruler on the 1,000 ALREADY-SAVED
episodes (1M env steps/life, ZERO extra sim steps) using cross-fitted V_A(s_t, k) as state-only baseline:
  - Verifies exact agreement with write_grade_mid |g|^2 at k = 10 and k = 30;
  - Measures exact |g|^2 +- SE at k = 100 (jackknife over episodes) and implied env steps for 20% relative SE!
  - If k=100 |g|^2 > 2 SE, also reports pooled cos & mends of all 12 critics at k = 100!

SET BY HAND (not derived, explicitly labelled):
  - act noise sigma = 0.1, reaches H_max in {30, 100}, n in {1, 10, all}, B = 256, U = 60,000, cosine LR
    6e-4 -> 3e-5, max_grad_norm = 10.0, Polyak window [45k..60k].

Pre-registered guesses (Neon, fixed BEFORE running):
  - 900k r30 (h=29, truth at k=30):
      r30_all  best: cos in [0.65, 0.85], mends in [0.50, 0.78] (75% beats r30_n1 & 50125 V29 .48/.34).
      r30_n10  close 2nd: cos in [0.58, 0.80], mends in [0.42, 0.70] (within +-0.10 of r30_all, 70%).
      r30_n1   worst: cos in [0.40, 0.62], mends in [0.25, 0.50].
  - 100k r30 (h=29, truth at k=30):
      r30_all  cos in [0.45, 0.68], mends in [0.25, 0.55].
      r30_n10  cos in [0.48, 0.72], mends in [0.30, 0.58] (60% ties/beats r30_all at 100k).
      r30_n1   cos in [0.32, 0.55], mends in [0.15, 0.42].
  - r100 at h=99 (truth at k=30): r100_all 900k cos in [0.30, 0.60], mends in [-0.30, +0.35] (much better than
      life -2.7); at 100k r100_all overfits (mends < 0, 70%), while r100_n10 stays cleaner; r100_n10 900k at
      h=29 gets cos in [0.50, 0.75], mends in [0.35, 0.65].
  - Part (2) all-turns ruler on 1,000 saved eps (1M steps/life): matches write_grade_mid |g|^2 at k=10,30 within
      1-2 SE; cuts k=100 env-step cost 20x-65x -> relative SE(|g|^2) at k=100 in [0.25, 0.70] on 1M steps/life
      (2M-15M steps/life for 20%).

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/mid_reach_critic_v1.py
"""
import math
import os
import sys
import time

import mujoco
import numpy as np
import torch
import torch._dynamo

torch._dynamo.config.trace_autograd_ops = True

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import frozen_actor_abc_v1 as fa  # noqa: E402
import one_step_miss_v1 as miss  # noqa: E402
import short_horizon_td_v1 as sh  # noqa: E402

DEV = fa.DEV
L = fa.L_N
LAY_V = sh.LAY_V
B = 256
U = 60000
T_VALID = 900  # t in [0, 900) -> t + h <= 1000 strictly inside episode for all h <= 100!

# 12 arms grouped as [8 bootstrap arms (lanes 0..31), 4 pure real-pay arms (lanes 32..47)] for zero-copy slicing:
# (name, n_eps, H_max, n_step)  [n_step = 0 means n = all]
ARM_SPECS = [
    ("900k_r30_n10",  900,  30, 10),
    ("900k_r30_n1",   900,  30,  1),
    ("900k_r100_n10", 900, 100, 10),
    ("900k_r100_n1",  900, 100,  1),
    ("100k_r30_n10",  100,  30, 10),
    ("100k_r30_n1",   100,  30,  1),
    ("100k_r100_n10", 100, 100, 10),
    ("100k_r100_n1",  100, 100,  1),
    ("900k_r30_all",  900,  30,  0),
    ("900k_r100_all", 900, 100,  0),
    ("100k_r30_all",  100,  30,  0),
    ("100k_r100_all", 100, 100,  0),
]
N_ARMS = len(ARM_SPECS)
N_BOOT = 8 * L   # 32 contiguous bootstrap lanes
N_ALL = 4 * L    # 16 contiguous pure-MC lanes
D = N_ARMS * L


def feat_h(h: torch.Tensor, hmax: float) -> torch.Tensor:
    hp = h.clamp(min=1.0)
    return torch.cat((h / hmax, torch.log(hp) / math.log(hmax), 1.0 / hp), dim=-1)


def clipped_gauss_rb_score(a: torch.Tensor, mu: torch.Tensor, sig: float) -> torch.Tensor:
    """Exact Rao-Blackwellized score E[z / sig | a, mu] = d log p(a | mu) / d mu for a = clip(mu + sig*z, -1, 1)."""
    inv_s = 1.0 / sig
    z_int = (a - mu) * inv_s
    # Upper rail a >= 1 - 1e-6: E[z | z >= u] = phi(u) / (1 - Phi(u))
    u = (1.0 - mu) * inv_s
    # Lower rail a <= -1 + 1e-6: E[z | z <= l] = -phi(l) / Phi(l)
    l = (-1.0 - mu) * inv_s
    inv_sqrt2 = 0.7071067811865475
    inv_sqrt2pi = 0.3989422804014327
    # Stable Mills ratio: phi(x)/(1-Phi(x)) = exp(-0.5 x^2)/sqrt(2pi) / (0.5 * erfc(x/sqrt(2)))
    phi_u = inv_sqrt2pi * torch.exp(-0.5 * u.square())
    sf_u = (0.5 * torch.erfc(u * inv_sqrt2)).clamp(min=1e-12)
    z_hi = torch.where(u > 6.0, u + 1.0 / u.clamp(min=1.0), phi_u / sf_u)

    phi_l = inv_sqrt2pi * torch.exp(-0.5 * l.square())
    cdf_l = (0.5 * torch.erfc(-l * inv_sqrt2)).clamp(min=1e-12)
    z_lo = torch.where(l < -6.0, l + 1.0 / l.clamp(max=-1.0), -phi_l / cdf_l)

    z_rb = torch.where(a >= 1.0 - 1e-6, z_hi, torch.where(a <= -1.0 + 1e-6, z_lo, z_int))
    return z_rb * inv_s


def ut_rb_score():
    """Verify exact Stein identity E[s_RB(a, mu) * f(a)] == d/dmu E[f(clip(mu + sig*z, -1, 1))] including rail clipping."""
    g = torch.Generator().manual_seed(156)
    mus = torch.tensor([-0.98, -0.85, 0.0, 0.88, 0.99], dtype=torch.float64)
    sig = 0.1
    z = torch.randn(200000, 5, generator=g, dtype=torch.float64)
    z = torch.cat((z, -z), dim=0)  # antithetic 400k samples
    f = lambda a: 1.5 * a + 0.7 * a.square() - 0.4 * a.pow(3)
    a = (mus[None, :] + sig * z).clamp(-1.0, 1.0)
    s_rb = clipped_gauss_rb_score(a, mus[None, :].expand_as(a), sig)
    # 1. Exact zero mean
    m_err = float(s_rb.mean(dim=0).abs().max().item())
    # 2. Exact derivative vs finite diff
    eps = 1e-5
    fd = (f((mus[None, :] + eps + sig * z).clamp(-1.0, 1.0)).mean(0) - f((mus[None, :] - eps + sig * z).clamp(-1.0, 1.0)).mean(0)) / (2 * eps)
    est = (s_rb * f(a)).mean(0)
    d_err = float((est - fd).abs().max().item())
    assert m_err < 5e-2 and d_err < 2e-2, f"UT RB score failed: mean={m_err}, derr={d_err}"
    print(f"[CHECK] Clipped-Gaussian Rao-Blackwellized score UT passed: max|mean|={m_err:.4f}, max|est-fd|={d_err:.4f}", flush=True)


def main():
    t0 = time.time()
    fa.configure_runtime()
    ut_rb_score()

    live = miss.live
    act_lay = live["act_lay"]
    data_full = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False)["data"]
    S_cpu = data_full["S"]  # (4, 1000, 1000, 17)
    A_cpu = data_full["A"]  # (4, 1000, 1000, 6)
    R_cpu = data_full["R"]  # (4, 1000, 1000)

    # Load 900 train episodes onto GPU + O(1) prefix sums P_R (L, 900, 1001)
    S_tr_ep = miss.norm(S_cpu[:, :900].to(DEV).reshape(L, 900 * fa.H_EP, fa.O_DIM)).clamp(-10.0, 10.0).reshape(L, 900, fa.H_EP, fa.O_DIM)
    R_tr_ep = R_cpu[:, :900].to(DEV)  # (L, 900, 1000)
    P_R = torch.zeros(L, 900, fa.H_EP + 1, device=DEV, dtype=torch.float32)
    P_R[:, :, 1:] = torch.cumsum(R_tr_ep.double(), dim=-1).float()

    # Build static per-lane constants for all D = 48 lanes
    hmax_vec = torch.tensor([spec[2] for spec in ARM_SPECS for _ in range(L)], device=DEV, dtype=torch.float32)[:, None, None]
    log_hmax_vec = torch.log(hmax_vec)
    nstep_vec = torch.tensor([spec[3] for spec in ARM_SPECS for _ in range(L)], device=DEV, dtype=torch.long)[:, None]  # 0 = all
    is_boot = (nstep_vec > 0).float()  # (D, 1)
    l_idx_d = torch.arange(L, device=DEV).repeat(N_ARMS)[:, None]  # (D, 1)
    ep_hi_vec = torch.tensor([spec[1] for spec in ARM_SPECS for _ in range(L)], device=DEV, dtype=torch.long)[:, None]

    # Same birth weights per life across all 12 arms
    seeds = [500300 + i for i in range(L)] * N_ARMS
    P = fa.make_flat_mlp_params(D, fa.O_DIM + 3, (fa.W_DIM,) * 3, 1, seeds)[1].detach().clone().requires_grad_(True)
    m1, m2, avg = (torch.zeros_like(P).detach() for _ in range(3))
    pw, na, lr = torch.ones(2, device=DEV), torch.zeros((), device=DEV), torch.zeros((), device=DEV)

    hmax_b = hmax_vec[:N_BOOT]
    log_hmax_b = log_hmax_vec[:N_BOOT]

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def step_12(P, m1, m2, pw, avg, na, ep_ix, t_ix, h_int, lr):
        # Exact CRN indexing: ep_ix in [0, 900) for 900k arms, ep_ix % 100 for 100k arms
        ep_use = ep_ix % ep_hi_vec                                                # (D, B)
        s0 = S_tr_ep[l_idx_d, ep_use, t_ix]                                       # (D, B, 17)
        h_f = h_int.float().unsqueeze(-1)                                         # (D, B, 1)

        # Effective real-pay span m_span = h (if n=all) else min(h, n_step)
        m_span = torch.where(nstep_vec == 0, h_int, torch.minimum(h_int, nstep_vec))
        t_end = t_ix + m_span                                                     # <= 1000 strictly!
        rew_sum = P_R[l_idx_d, ep_use, t_end] - P_R[l_idx_d, ep_use, t_ix]        # (D, B)

        with torch.no_grad():
            # Evaluate bootstrap V_{h - n}(s_{t + n}) ONLY on contiguous lanes [:N_BOOT]!
            h_rem_b = (h_int[:N_BOOT] - m_span[:N_BOOT]).clamp(min=0)             # (32, B)
            t_b = (t_ix[:N_BOOT] + m_span[:N_BOOT]).clamp(max=fa.H_EP - 1)        # safe index (masked to 0 when h_rem==0)
            s_b = S_tr_ep[l_idx_d[:N_BOOT], ep_use[:N_BOOT], t_b]                 # (32, B, 17)
            hr_f = h_rem_b.float().unsqueeze(-1)
            hr_p = hr_f.clamp(min=1.0)
            fb = torch.cat((hr_f / hmax_b, torch.log(hr_p) / log_hmax_b, 1.0 / hr_p), dim=-1)
            v_b = (hr_f * fa.mlp_fwd_only(*LAY_V.unpack(P[:N_BOOT]), torch.cat((s_b, fb), dim=-1))).squeeze(-1)
            targ = rew_sum + torch.cat((v_b, torch.zeros(N_ALL, B, device=DEV, dtype=torch.float32)), dim=0)

        hp = h_f.clamp(min=1.0)
        f0 = torch.cat((h_f / hmax_vec, torch.log(hp) / log_hmax_vec, 1.0 / hp), dim=-1)
        pred = (h_f * fa.mlp_fwd_only(*LAY_V.unpack(P), torch.cat((s0, f0), dim=-1))).squeeze(-1)
        err = pred - targ
        loss = 0.5 * err.square().mean(dim=1).sum()
        (g,) = torch.autograd.grad(loss, (P,))
        with torch.no_grad():
            g = g * (10.0 / (g.norm(dim=-1, keepdim=True) + 1e-8)).clamp(max=1.0)
            pw[0].mul_(0.9)
            pw[1].mul_(0.999)
            m1.lerp_(g, 0.1)
            m2.lerp_(g * g, 0.001)
            P.sub_(lr / (1.0 - pw[0]) * m1 / ((m2 / (1.0 - pw[1])).sqrt() + 1e-8))
            na.add_(1)
            avg.lerp_(P, 1.0 / na)

    gen = torch.Generator(device=DEV).manual_seed(156)
    t_tr = time.time()
    for i in range(1, U + 1):
        if i == (3 * U) // 4 + 1:
            na.zero_()
        lr.fill_(3e-5 + 0.5 * (6e-4 - 3e-5) * (1.0 + math.cos(math.pi * i / float(U))))
        # Exact CRN across all 12 arms per life (h scaled cleanly to 1..30 or 1..100 from same U(0,1)!)
        ep0 = torch.randint(0, 900, (L, B), generator=gen, device=DEV).repeat(N_ARMS, 1)
        t0_i = torch.randint(0, T_VALID, (L, B), generator=gen, device=DEV).repeat(N_ARMS, 1)
        u_h = torch.rand(L, B, generator=gen, device=DEV).repeat(N_ARMS, 1)
        h_i = (u_h * hmax_vec.squeeze(-1)).long().clamp(min=0) + 1
        h_i = torch.minimum(h_i, hmax_vec.squeeze(-1).long())
        step_12(P, m1, m2, pw, avg, na, ep0, t0_i, h_i, lr)
        if i in (15000, 30000, 45000, U):
            print(f"  [train] step {i:5d}/{U} ({time.time()-t_tr:.1f}s)", flush=True)
    torch.cuda.synchronize()
    print(f"[PART 1] Trained all 12 arms (D=48, U={U}, B={B}) in {time.time()-t_tr:.1f}s", flush=True)

    # Free training tensors before simulator grading
    del S_tr_ep, R_tr_ep, P_R, m1, m2
    torch.cuda.empty_cache()

    # Build critic query map: body + all 12 arms (r30_* at h=29; r100_* at BOTH h=99 and h=29!)
    blay = fa.LAY_BODY.unpack(torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=DEV, weights_only=False)["body_fresh"].to(DEV))

    def make_q(P_arm, h_q: float, hmax: float):
        lay = LAY_V.unpack(P_arm.contiguous())
        return lambda s: (h_q * fa.mlp_fwd_only(*lay, torch.cat((miss.norm(s), feat_h(torch.full((*s.shape[:2], 1), h_q, device=DEV), hmax)), -1))).squeeze(-1)

    crit = {"body": lambda s: 0.0}
    for ai, (nm, _, hmax, _) in enumerate(ARM_SPECS):
        Pa = avg[ai * L : (ai + 1) * L].detach()
        if hmax == 30:
            crit[f"{nm}@29"] = make_q(Pa, 29.0, 30.0)
        else:
            crit[f"{nm}@99"] = make_q(Pa, 99.0, 100.0)
            crit[f"{nm}@29"] = make_q(Pa, 29.0, 100.0)

    # === PART (1) GRADING: Exact write_grade_mid_v1.py antithetic mid-life steering ruler (truth at k=10 & k=30!) ===
    t_gr = time.time()
    M, NB, KS = 512, 40, (10, 30)
    R = 2 * M
    env = fa.make_mujoco_vector_env("HalfCheetah-v4", L * R, num_threads=8)
    env.reset(seed=list(range(L * R)))
    gen_g, rng_g = torch.Generator(device=DEV).manual_seed(142), np.random.default_rng(142)
    theta = live["act_P"].detach().clone().requires_grad_(True)

    def mean_act(P_act, s):
        return fa.mlp_fwd_only(*act_lay.unpack(P_act), miss.norm(s)).clamp(-1.0, 1.0)

    def run_mid_batch():
        ep, t = rng_g.integers(0, 1000, (L, M)), rng_g.integers(0, 900, (L, M))
        st = S_cpu[torch.arange(L)[:, None], torch.from_numpy(ep), torch.from_numpy(t)].numpy().astype(np.float64)
        obs = np.concatenate((st, st), 1).reshape(L * R, -1)
        for i_b, b_ in enumerate(env._bases):
            b_.data.qpos[0] = 0.0
            b_.data.qpos[1:], b_.data.qvel[:] = obs[i_b, :8], obs[i_b, 8:]
            mujoco.mj_forward(b_.model, b_.data)
        env._episode_lengths[:] = 0
        G, vals = np.zeros(L * R), []
        for j in range(max(KS)):
            s = torch.from_numpy(obs.astype(np.float32)).to(DEV).view(L, R, -1)
            z = torch.randn(L, M, 6, generator=gen_g, device=DEV)
            with torch.no_grad():
                a = (mean_act(theta, s) + fa.SIG * torch.cat((z, -z if j == 0 else z), 1)).clamp(-1.0, 1.0)
                if j == 0:
                    s0, z0 = s, z
                    y = fa.mlp_fwd_only(*blay, torch.cat((miss.norm(s), a), -1)) * live["ys"] + live["ym"]
                    claims = [y[..., fa.O_DIM] + c(s + y[..., : fa.O_DIM]) for c in crit.values()]
            obs, r, *_ = env.step(a.reshape(L * R, 6).cpu().numpy())
            G += r
            if j + 1 in KS:
                vals.append(torch.from_numpy(G.copy()).to(DEV).view(L, R).float())
        mu = mean_act(theta, s0[:, :M])
        out = []
        for v in vals + claims:
            w = z0 / fa.SIG * ((v[:, :M] - v[:, M:]) / 2.0).unsqueeze(-1)
            out.append(torch.stack([torch.autograd.grad((mu[:, c] * w[:, c]).sum(), theta, retain_graph=True)[0] for c in (slice(0, M // 2), slice(M // 2, M))]))
        return torch.stack(out).double() / (M // 2)

    ip = lambda u, v: ((u[0] * v[1]).sum(-1) + (u[1] * v[0]).sum(-1)) / 2.0

    def stats(x, k_i):
        g, h = x[k_i], x[len(KS)]
        out = []
        for q in x[len(KS) :]:
            gq, gg, qq = ip(g, q), ip(g, g), ip(q, q)
            c = lambda f: f(gq) / (f(gg).clamp(min=1e-9) * f(qq).clamp(min=1e-9)).sqrt()
            out.append(torch.cat((
                c(lambda v: v), c(lambda v: v.sum(0, keepdim=True)),
                (qq.sum() / gg.sum().clamp(min=1e-9)).clamp(min=0).sqrt()[None],
                ((2 * ip(g - h, q - h) - ip(q - h, q - h)).sum() / ip(g - h, g - h).sum())[None],
            )))
        return torch.stack(out)

    batches = torch.stack([run_mid_batch() for _ in range(NB)])
    env.close()
    tot = batches.sum(0)
    print(f"\n=== PART (1): MID-LIFE STEERING GRADE (write_grade_mid exact, {NB*M} states/life, {time.time()-t_gr:.1f}s) ===", flush=True)
    part1_res = {}
    for ki, kh in enumerate(KS):
        v = stats(tot / NB, ki)
        jk = torch.stack([stats((tot - x) / (NB - 1), ki) for x in batches])
        se = ((NB - 1) / NB * (jk - jk.mean(0)).square().sum(0)).sqrt()
        g_cur = tot[ki] / NB
        g2 = ip(g_cur, g_cur)
        g2_jk = torch.stack([ip((tot[ki] - x[ki]) / (NB - 1), (tot[ki] - x[ki]) / (NB - 1)) for x in batches])
        g2_se = ((NB - 1) / NB * (g2_jk - g2_jk.mean(0)).square().sum(0)).sqrt()
        part1_res[kh] = dict(v=v.cpu(), se=se.cpu(), g2=g2.cpu(), g2_se=g2_se.cpu(), names=list(crit.keys()))
        print(f"\nTrue effect over {kh} turns | |g|^2 = " + " ".join(f"{a:.2f}±{b:.2f}" for a, b in zip(g2.tolist(), g2_se.tolist())) + f" (sum {g2.sum():.2f})", flush=True)
        for nm, x, e in zip(crit.keys(), v.tolist(), se.tolist()):
            print(f"  {nm:18s} cos [" + " ".join(f"{c:+.2f}" for c in x[:4]) + f"] | pooled {x[4]:+.3f} ± {e[4]:.3f} | size {x[5]:.2f} | mends {x[6]:+.3f} ± {e[6]:.3f}", flush=True)

    # === PART (2): ZERO-BIAS ALL-TURNS RAO-BLACKWELLIZED RULER ON 1,000 SAVED EPISODES (ZERO NEW SIM STEPS!) ===
    t_p2 = time.time()
    print(f"\n=== PART (2): ALL-TURNS RAO-BLACKWELLIZED RULER ON 1,000 SAVED EPISODES (1M env steps/life, ZERO new sim steps) ===", flush=True)
    # Cross-fitted V_A(avg) baseline from 50112 (vA_f0 trained on 0..449, vA_f1 on 450..899 -> strictly out-of-fold!)
    clv = torch.load(f"{fa.SAVE_ROOT}/frozen_c_level_inv_h2_1M.pt", map_location=DEV, weights_only=False)
    vA0_u = fa.LAY_VA.unpack(clv["vA_f0"].to(DEV))
    vA1_u = fa.LAY_VA.unpack(clv["vA_f1"].to(DEV))
    # Also compute per-episode gradient blocks (NB_ep = 20 blocks of 50 eps = 1,000 eps total) for exact jackknife SE!
    N_BLK, EP_BLK = 20, 50
    KS_P2 = (10, 30, 100)
    # Store per-block gradients for: truths (clk & V_A_oof) at k=10,30,100 + claims of body & all 18 critic queries on same states!
    # Split each 50-ep block into 2 halves (25 eps + 25 eps) for exact unbiased inner products ip(g, q)!
    blk_truth_clk = torch.zeros(N_BLK, len(KS_P2), 2, L, theta.shape[1], dtype=torch.float64)
    blk_truth_va = torch.zeros(N_BLK, len(KS_P2), 2, L, theta.shape[1], dtype=torch.float64)
    blk_claims = torch.zeros(N_BLK, len(crit), 2, L, theta.shape[1], dtype=torch.float64)
    var_y_clk = {k: [] for k in KS_P2}
    var_y_va = {k: [] for k in KS_P2}

    c_hat_all = R_cpu[:, :900].mean(dim=(1, 2)).to(DEV)  # (L,)
    for bi_e in range(N_BLK):
        e0 = bi_e * EP_BLK
        e1 = e0 + EP_BLK
        s_ep = S_cpu[:, e0:e1].to(DEV)        # (L, 50, 1000, 17)
        a_ep = A_cpu[:, e0:e1].to(DEV)        # (L, 50, 1000, 6)
        r_ep = R_cpu[:, e0:e1].to(DEV)        # (L, 50, 1000)
        pr_ep = torch.zeros(L, EP_BLK, fa.H_EP + 1, device=DEV, dtype=torch.float64)
        pr_ep[:, :, 1:] = torch.cumsum(r_ep.double(), dim=-1)

        # Evaluate on all t in 0..899 (900 valid turns/ep x 50 eps = 45,000 turns/life per block!)
        s_v = s_ep[:, :, :T_VALID].reshape(L, EP_BLK * T_VALID, fa.O_DIM)
        a_v = a_ep[:, :, :T_VALID].reshape(L, EP_BLK * T_VALID, fa.A_DIM)
        ns_v = miss.norm(s_v)

        with torch.no_grad():
            mu_det = mean_act(theta, s_v)
            s_rb = clipped_gauss_rb_score(a_v, mu_det, fa.SIG)  # (L, 45k, 6) exact zero-mean score!
            # Cross-fitted V_A_oof baseline at fixed reach h=k for each k in (10, 30, 100)
            y_clk_list, y_va_list = [], []
            for kh in KS_P2:
                g_k = (pr_ep[:, :, kh : T_VALID + kh] - pr_ep[:, :, :T_VALID]).float().reshape(L, EP_BLK * T_VALID)
                b_clk = c_hat_all[:, None] * float(kh)
                # Strictly out-of-fold V_A: e0 < 450 -> vA1; 450 <= e0 < 900 -> vA0; e0 >= 900 -> avg
                hk_f = torch.full((L, EP_BLK * T_VALID, 1), float(kh) / float(fa.H_EP), device=DEV)
                x_va = torch.cat((ns_v, hk_f), dim=-1)
                if e0 < 450:
                    b_va = float(kh) * fa.mlp_fwd_only(*vA1_u, x_va).squeeze(-1)
                elif e0 < 900:
                    b_va = float(kh) * fa.mlp_fwd_only(*vA0_u, x_va).squeeze(-1)
                else:
                    b_va = 0.5 * float(kh) * (fa.mlp_fwd_only(*vA0_u, x_va).squeeze(-1) + fa.mlp_fwd_only(*vA1_u, x_va).squeeze(-1))
                yc = g_k - b_clk
                yv = g_k - b_va
                var_y_clk[kh].append(yc.double().var(dim=1).cpu().numpy())
                var_y_va[kh].append(yv.double().var(dim=1).cpu().numpy())
                y_clk_list.append(yc)
                y_va_list.append(yv)

            # Evaluate body + critic claims on the EXACT same (s_v, a_v) for zero-sim-step k=100 grading!
            yb = fa.mlp_fwd_only(*blay, torch.cat((ns_v, a_v), -1)) * live["ys"] + live["ym"]
            sn_b = s_v + yb[..., : fa.O_DIM]
            rb_b = yb[..., fa.O_DIM]
            # Subtract state-only baseline c_fn(s_v) (strictly zero-bias since s_v precedes a_v; cuts claim grad variance ~1000x!)
            q_list = []
            for c_fn in crit.values():
                qv = (rb_b + c_fn(sn_b)) - c_fn(s_v)
                q_list.append(qv - qv.mean(dim=1, keepdim=True))

        # Backprop through mu(theta, s_v) for the two 25-ep halves (22,500 turns each)
        half_n = (EP_BLK // 2) * T_VALID
        for hi, sl in enumerate((slice(0, half_n), slice(half_n, EP_BLK * T_VALID))):
            mu_h = mean_act(theta, s_v[:, sl])
            srb_h = s_rb[:, sl]
            for ki in range(len(KS_P2)):
                wc = srb_h * y_clk_list[ki][:, sl].unsqueeze(-1)
                wv = srb_h * y_va_list[ki][:, sl].unsqueeze(-1)
                blk_truth_clk[bi_e, ki, hi] = torch.autograd.grad((mu_h * wc).sum(), theta, retain_graph=True)[0].detach().double().cpu() / half_n
                blk_truth_va[bi_e, ki, hi] = torch.autograd.grad((mu_h * wv).sum(), theta, retain_graph=True)[0].detach().double().cpu() / half_n
            for ci in range(len(crit)):
                wq = srb_h * q_list[ci][:, sl].unsqueeze(-1)
                blk_claims[bi_e, ci, hi] = torch.autograd.grad((mu_h * wq).sum(), theta, retain_graph=(ci < len(crit) - 1))[0].detach().double().cpu() / half_n

    # Summarize Part (2) |g|^2 +- SE & exact env-step budget for 20% relative SE!
    print(f"Computed all-turns RB ruler on 1,000 saved eps (900k turns/life, 1M env steps/life) in {time.time()-t_p2:.1f}s:", flush=True)
    part2_res = {}
    for ki, kh in enumerate(KS_P2):
        vc = float(np.median(np.mean(var_y_clk[kh], axis=0)))
        vv = float(np.median(np.mean(var_y_va[kh], axis=0)))
        for b_lbl, blk_t in (("clk", blk_truth_clk[:, ki]), ("V_A_oof", blk_truth_va[:, ki])):
            t_sum = blk_t.sum(0)
            g_mean = t_sum / N_BLK
            g2 = ip(g_mean, g_mean)
            jk_g2 = torch.stack([ip((t_sum - x) / (N_BLK - 1), (t_sum - x) / (N_BLK - 1)) for x in blk_t])
            se_g2 = ((N_BLK - 1) / N_BLK * (jk_g2 - jk_g2.mean(0)).square().sum(0)).sqrt()
            # Pooled sum |g|^2 across 4 lives
            g2_pool = float(g2.sum().item())
            se_pool = float((((N_BLK - 1) / N_BLK) * (jk_g2.sum(1) - jk_g2.sum(1).mean()).square().sum()).sqrt().item())
            rel_se = se_pool / max(abs(g2_pool), 1e-9)
            steps_20pct_M = 1.0 * (rel_se / 0.20) ** 2  # linear scaling of Var(g2) with 1/N (upper bound when quad term dominates!)
            part2_res[(kh, b_lbl)] = dict(g2=g2, se_g2=se_g2, g2_pool=g2_pool, se_pool=se_pool, rel_se=rel_se, steps_20pct_M=steps_20pct_M)
            print(
                f"  k={kh:3d} [{b_lbl:7s}, Var(Y)={vc if b_lbl=='clk' else vv:7.1f}]: |g|^2 = "
                + " ".join(f"{a:.2f}±{b:.2f}" for a, b in zip(g2.tolist(), se_g2.tolist()))
                + f" | pooled={g2_pool:.2f}±{se_pool:.2f} (relSE={100*rel_se:.1f}% -> ~{steps_20pct_M:.1f}M steps/life for 20%)",
                flush=True,
            )

    # Also print critic steering grades against the V_A_oof all-turns ruler at k = 30 and k = 100!
    blk_all = torch.cat((blk_truth_va, blk_claims), dim=1)  # (N_BLK, 3 + len(crit), 2, L, W)
    tot_all = blk_all.sum(0)
    for ki, kh in ((1, 30), (2, 100)):
        def stats_p2(x):
            g, h = x[ki], x[len(KS_P2)]
            out = []
            for q in x[len(KS_P2) :]:
                gq, gg, qq = ip(g, q), ip(g, g), ip(q, q)
                c = lambda f: f(gq) / (f(gg).clamp(min=1e-9) * f(qq).clamp(min=1e-9)).sqrt()
                out.append(torch.cat((
                    c(lambda v: v), c(lambda v: v.sum(0, keepdim=True)),
                    (qq.sum() / gg.sum().clamp(min=1e-9)).clamp(min=0).sqrt()[None],
                    ((2 * ip(g - h, q - h) - ip(q - h, q - h)).sum() / ip(g - h, g - h).sum())[None],
                )))
            return torch.stack(out)

        v = stats_p2(tot_all / N_BLK)
        jk = torch.stack([stats_p2((tot_all - x) / (N_BLK - 1)) for x in blk_all])
        se = ((N_BLK - 1) / N_BLK * (jk - jk.mean(0)).square().sum(0)).sqrt()
        print(f"\n  [ALL-TURNS V_A_oof RULER on 1,000 saved eps] k={kh}:", flush=True)
        for nm, x, e in zip(crit.keys(), v.tolist(), se.tolist()):
            print(f"    {nm:18s} cos [" + " ".join(f"{c:+.2f}" for c in x[:4]) + f"] | pooled {x[4]:+.3f} ± {e[4]:.3f} | size {x[5]:.2f} | mends {x[6]:+.3f} ± {e[6]:.3f}", flush=True)

    out_p = f"{fa.SAVE_ROOT}/mid_reach_critic_v1.pt"
    torch.save(dict(avg=avg.cpu(), arm_specs=ARM_SPECS, part1=part1_res, part2=part2_res), out_p)
    print(f"\nSaved {out_p} | total wall time {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
