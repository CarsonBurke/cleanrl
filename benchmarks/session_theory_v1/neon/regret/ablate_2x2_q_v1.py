"""2x2 ablation of Item 175: separate finished nets (Q_1..Q_30) vs 1 shared moving net x M_NEXT in {1, 8} (Lead 37cb8fd2).

Orthogonal 2x2 factorial design on BOTH 50 old and 50 fresh episodes (exact course & seeds of old_rows_q_v1.py,
repeats 1-3, direct Q_30(s, a) query, graded cleanly against 1,536 brand-new fresh episodes' saved truth from
50136 using Lead's direct_q_check_v1.py zero-overlap protocol):
  Factor A (schedule/nets):
    - sep : 30 separate finished nets Q_1 -> ... -> Q_30 (warm-started from Q_{h-1}^{avg} + mean-residual shift,
            U_1 = 2,400, U_{2..30} = 1,200 -> 37,200 total updates, Polyak final 25% per stage)
    - shr : 1 shared net Q(s, a, feat_h(h)) learning h in 1..30 simultaneously off its own moving weights
            (same 37,200 total updates, same cosine LR 6e-4 -> 3e-5, Polyak final 25%)
  Factor B (next-action expectation at s' under today's actor pi_now):
    - m1  : 1 fresh random draw a' = clip(NOW + SIG*z, -1, 1) per mini-batch transition
    - m8  : mean over 8 fresh draws (4 antithetic pairs NOW +- SIG*z, clipped) per mini-batch transition
All 4 cells x {old, fresh} = 8 arms trained in compiled graphs with exact same episodes, birth seeds, update
budget (37,200), B = 256, cosine LR 6e-4 -> 3e-5, max_grad_norm = 10.0. Strictly lived rows only.

SET BY HAND (explicitly labelled):
  sigma = 0.1, E = 50, H = 30, width = 3x256 LayerNorm+SiLU, B = 256, U_tot = 37,200, LR 6e-4 -> 3e-5.

Fixed reading rule (3-repeat equal-life mean direct Q_30(s,a) cosine & mends against 50136 fresh k=30 truth):
  - Compute the two factorial main effects across repeats 1-3 (separately for old and fresh):
      E_sep = 0.5 * ((sep_m8 - shr_m8) + (sep_m1 - shr_m1))   [separate finished nets effect]
      E_m8  = 0.5 * ((sep_m8 - sep_m1) + (shr_m8 - shr_m1))   [8-act mean effect]
  - Separate finished nets are the main driver iff E_sep > 2 SE of repeats (positive in >=3/4 lives) and
    E_sep > 2 * max(E_m8, 0); likewise for E_m8; otherwise both contribute.

Pre-registered guesses (Neon, fixed BEFORE running, 3-repeat equal-life direct cos / mends):
  - sep_m8: old .75 / +.60, fresh .89 / +.83 (reproduces Item 175, 90%).
  - sep_m1: within 0.00..0.06 cos of sep_m8 (old .69..76, fresh .84..90, 75%).
  - shr_m8: modestly above shr_m1 (old .48..62, fresh .40..60, 70%), still far behind sep_*.
  - shr_m1: reproduces 50144 (old ~.44 / -.07, fresh ~.28 / -.08, 80%).
  - E_sep accounts for >= 70% of total (sep_m8 - shr_m1) gain (80%).
  - Wall time: ~60-90s per repeat (3 repeats in parallel).

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/ablate_2x2_q_v1.py 1
"""
import math
import os
import sys
import time

import torch
import torch._dynamo

torch._dynamo.config.trace_autograd_ops = True

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
import mid_reach_critic_v1 as mr  # noqa: E402
import one_step_miss_v1 as miss  # noqa: E402

fa, DEV, L = mr.fa, mr.DEV, mr.L
E, H, B, T_TR = 50, 30, 256, 971
U_FIRST, U_STAGE = 2400, 1200
U_TOT = U_FIRST + (H - 1) * U_STAGE  # 37,200 exact match across sep & shr!
LR_MAX, LR_MIN, MAX_GN = 6e-4, 3e-5, 10.0

LAY_SEP = FlatLayout(fa.O_DIM + fa.A_DIM, (fa.W_DIM,) * 3, 1)       # 23 inputs (dedicated Q_h)
LAY_SHR = FlatLayout(fa.O_DIM + 3 + fa.A_DIM, (fa.W_DIM,) * 3, 1)   # 26 inputs (shared Q(s, feat_h, a))


@torch.no_grad()
def eval_sep_chunked(P: torch.Tensor, X: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    W_, b_, lw_, lb_ = LAY_SEP.unpack(P)
    N = X.shape[1]
    out = torch.empty(P.shape[0], N, device=DEV, dtype=torch.float32)
    for k in range(0, N, chunk):
        out[:, k : k + chunk] = mlp_fwd_only(W_, b_, lw_, lb_, X[:, k : k + chunk]).squeeze(-1)
    return out


def main():
    REP = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    t0 = time.time()
    fa.configure_runtime()

    live, act = miss.live, miss.live["act_lay"]
    P1 = live["act_P"].detach()
    P0 = torch.load(f"{fa.CKPT_DIR}/ckpt_ep049.pt", map_location=DEV, weights_only=False)["act_P"][list(fa.LIVES_IDX)].to(DEV).float()
    place = torch.arange(1, E + 1, device=DEV) / E

    # --- 1. Live exact same episodes as old_rows_q_v1.py & finished_q_old_rows_v1.py ---
    f = torch.cat((place, torch.ones(E, device=DEV)))
    PA = (P0[:, None] + f[None, :, None] * (P1 - P0)[:, None]).reshape(L * 2 * E, -1).contiguous()
    n_env = L * 2 * E
    env = fa.make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=4)
    obs = env.reset(seed=[172000 + 1000 * REP + i for i in range(n_env)])[0]
    gen = torch.Generator(device=DEV).manual_seed(172 + 1000 * REP)
    A = torch.empty(L, 2 * E, 1000, 6, device=DEV)
    S = torch.empty(L, 2 * E, 1000, 17, device=DEV)
    R = torch.empty(L, 2 * E, 1000, device=DEV)
    lay_pa = act.unpack(PA)
    with torch.no_grad():
        for t in range(1000):
            s = torch.from_numpy(obs.astype("float32")).to(DEV).view(L, 2 * E, 17)
            mu = fa.mlp_fwd_only(*lay_pa, miss.norm(s).reshape(n_env, 1, 17)).clamp(-1, 1).view(L, 2 * E, 6)
            a = (mu + fa.SIG * torch.randn(mu.shape, generator=gen, device=DEV)).clamp(-1, 1)
            A[:, :, t], S[:, :, t] = a, s
            obs, r, *_ = env.step(a.view(n_env, 6).cpu().numpy())
            R[:, :, t] = torch.from_numpy(r.astype("float32")).to(DEV).view(L, 2 * E)
    env.close()

    NS = miss.norm(S.view(L, -1, 17)).clamp(-10, 10).view(L, 2 * E, 1000, 17)
    with torch.no_grad():
        NOW = fa.mlp_fwd_only(*act.unpack(P1), NS.view(L, -1, 17)).clamp(-1, 1).view(L, 2 * E, 1000, 6)

    # Pack transitions (t in 0..970) into 2 datasets: idx 0 = old (0..49), idx 1 = fresh (50..99)
    N_ROW = E * T_TR
    # 4 arms per family (m1_old, m1_fresh, m8_old, m8_fresh) -> D = 16 lanes!
    X_2 = torch.cat((
        torch.cat((NS[:, :E, :T_TR], A[:, :E, :T_TR]), -1).reshape(L, N_ROW, -1),
        torch.cat((NS[:, E:, :T_TR], A[:, E:, :T_TR]), -1).reshape(L, N_ROW, -1),
    ), dim=0).contiguous()  # (8, N_ROW, 23)
    NS_nx2 = torch.cat((
        NS[:, :E, 1 : T_TR + 1].reshape(L, N_ROW, fa.O_DIM),
        NS[:, E:, 1 : T_TR + 1].reshape(L, N_ROW, fa.O_DIM),
    ), dim=0).contiguous()  # (8, N_ROW, 17)
    MU_nx2 = torch.cat((
        NOW[:, :E, 1 : T_TR + 1].reshape(L, N_ROW, fa.A_DIM),
        NOW[:, E:, 1 : T_TR + 1].reshape(L, N_ROW, fa.A_DIM),
    ), dim=0).contiguous()  # (8, N_ROW, 6)
    R_2 = torch.cat((
        R[:, :E, :T_TR].reshape(L, N_ROW),
        R[:, E:, :T_TR].reshape(L, N_ROW),
    ), dim=0).contiguous()  # (8, N_ROW)

    D4 = 4 * L  # 16 lanes: [0..3]=m1_old, [4..7]=m1_fresh, [8..11]=m8_old, [12..15]=m8_fresh
    ds_idx = torch.arange(2 * L, device=DEV).repeat(2)[:, None]  # maps lane 0..15 -> dataset lane 0..7
    seeds_4 = [500300 + 100 * REP + i for i in range(L)] * 4

    # === 2A. SEPARATE FINISHED NETS (sep_m1 & sep_m8, old & fresh, D = 16 lanes in ONE graph!) ===
    t_sep = time.time()
    _, P_sep = fa.make_flat_mlp_params(D4, fa.O_DIM + fa.A_DIM, (fa.W_DIM,) * 3, 1, seeds_4)
    P_sep = P_sep.detach().clone().requires_grad_(True)
    m1_s, m2_s, avg_s = (torch.zeros_like(P_sep).detach() for _ in range(3))
    pw_s, na_s, lr_s = torch.ones(2, device=DEV), torch.zeros((), device=DEV), torch.zeros((), device=DEV)
    Q_prev = torch.zeros_like(P_sep).detach()
    has_prev = torch.zeros((), device=DEV)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def sep_step(P, Qp, m1, m2, pw, avg, na, ix, z1, z4, lr, use_prev):
        x = X_2[ds_idx, ix]    # (16, B, 23)
        r = R_2[ds_idx, ix]    # (16, B)
        with torch.no_grad():
            ns_n = NS_nx2[ds_idx, ix]  # (16, B, 17)
            mu_n = MU_nx2[ds_idx, ix]  # (16, B, 6)
            # Lanes 0..7 (m1): 1 fresh draw a'
            a1 = (mu_n[: 2 * L] + fa.SIG * z1).clamp(-1.0, 1.0)
            q1 = mlp_fwd_only(*LAY_SEP.unpack(Qp[: 2 * L]), torch.cat((ns_n[: 2 * L], a1), -1)).squeeze(-1)
            # Lanes 8..15 (m8): 4 antithetic pairs = 8 fresh draws averaged!
            mu8 = mu_n[2 * L :]
            ns8 = ns_n[2 * L :].unsqueeze(2).expand(2 * L, B, 8, fa.O_DIM).reshape(2 * L, 8 * B, fa.O_DIM)
            z8 = torch.cat((z4, -z4), dim=2)  # (8, B, 8, 6)
            a8 = (mu8.unsqueeze(2) + fa.SIG * z8).clamp(-1.0, 1.0).reshape(2 * L, 8 * B, fa.A_DIM)
            q8 = mlp_fwd_only(*LAY_SEP.unpack(Qp[2 * L :]), torch.cat((ns8, a8), -1)).squeeze(-1).reshape(2 * L, B, 8).mean(-1)
            y = r + use_prev * torch.cat((q1, q8), dim=0)
        pred = mlp_fwd_only(*LAY_SEP.unpack(P), x).squeeze(-1)
        loss = 0.5 * (pred - y).square().mean(dim=1).sum()
        (g,) = torch.autograd.grad(loss, (P,))
        with torch.no_grad():
            g = g * (MAX_GN / (g.norm(dim=-1, keepdim=True) + 1e-8)).clamp(max=1.0)
            pw[0].mul_(0.9); pw[1].mul_(0.999)
            m1.lerp_(g, 0.1); m2.lerp_(g * g, 0.001)
            P.sub_(lr / (1.0 - pw[0]) * m1 / ((m2 / (1.0 - pw[1])).sqrt() + 1e-8))
            na.add_(1)
            avg.lerp_(P, 1.0 / na)

    gen_s = torch.Generator(device=DEV).manual_seed(17500 + 100 * REP)
    for h in range(1, H + 1):
        with torch.no_grad():
            if h == 1:
                has_prev.zero_()
            else:
                has_prev.fill_(1.0)
                P_sep.copy_(Q_prev)
                # Shift final bias by mean 1-step reward offset (~mean target shift)
                # Compute quick 8k-row mean shift so stage h starts near zero bias
                sub_ix = torch.arange(0, N_ROW, 6, device=DEV)[None, :].expand(2 * L, -1)
                p_init = eval_sep_chunked(P_sep, X_2[ds_idx[:, 0], :][:, ::6])
                q_nx = eval_sep_chunked(Q_prev, torch.cat((NS_nx2, MU_nx2), -1)[ds_idx[:, 0], :][:, ::6])
                shift = (R_2[ds_idx[:, 0], :][:, ::6] + q_nx - p_init).mean(dim=1, keepdim=True)
                LAY_SEP.unpack(P_sep)[1][-1].add_(shift.unsqueeze(-1))
            m1_s.zero_(); m2_s.zero_(); pw_s.fill_(1.0); avg_s.zero_(); na_s.zero_()

        U_h = U_FIRST if h == 1 else U_STAGE
        p_st = (3 * U_h) // 4 + 1
        for st in range(1, U_h + 1):
            if st == p_st:
                na_s.zero_()
            lr_s.fill_(LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * st / float(U_h))))
            ix = torch.randint(0, N_ROW, (L, B), generator=gen_s, device=DEV).repeat(4, 1)
            z1 = torch.randn(L, B, fa.A_DIM, generator=gen_s, device=DEV).repeat(2, 1, 1)
            z4 = torch.randn(L, B, 4, fa.A_DIM, generator=gen_s, device=DEV).repeat(2, 1, 1, 1)
            sep_step(P_sep, Q_prev, m1_s, m2_s, pw_s, avg_s, na_s, ix, z1, z4, lr_s, has_prev)
        Q_prev.copy_(avg_s.detach())
    Q30_sep = Q_prev.clone()
    torch.cuda.synchronize()
    print(f"[REP {REP}] Trained sep_m1 & sep_m8 (old+fresh, D=16, 30 stages, {U_TOT} steps) in {time.time() - t_sep:.1f}s", flush=True)

    # === 2B. SHARED MOVING NET (shr_m1 & shr_m8, old & fresh, D = 16 lanes in ONE graph, same U_TOT=37,200!) ===
    t_shr = time.time()
    _, P_shr = fa.make_flat_mlp_params(D4, fa.O_DIM + 3 + fa.A_DIM, (fa.W_DIM,) * 3, 1, seeds_4)
    P_shr = P_shr.detach().clone().requires_grad_(True)
    m1_h, m2_h, avg_h = (torch.zeros_like(P_shr).detach() for _ in range(3))
    pw_h, na_h, lr_h = torch.ones(2, device=DEV), torch.zeros((), device=DEV), torch.zeros((), device=DEV)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def shr_step(P, m1, m2, pw, avg, na, ix, h_i, z1, z4, lr):
        x_sa = X_2[ds_idx, ix]    # (16, B, 23)
        ns_0, a_0 = x_sa[..., : fa.O_DIM], x_sa[..., fa.O_DIM :]
        r = R_2[ds_idx, ix]
        hf = h_i.float().unsqueeze(-1)
        hn = hf - 1.0
        with torch.no_grad():
            ns_n = NS_nx2[ds_idx, ix]
            mu_n = MU_nx2[ds_idx, ix]
            fh_n = mr.feat_h(hn, float(H))
            # m1 lanes (0..7)
            a1 = (mu_n[: 2 * L] + fa.SIG * z1).clamp(-1.0, 1.0)
            x1 = torch.cat((ns_n[: 2 * L], fh_n[: 2 * L], a1), -1)
            q1 = (hn[: 2 * L] * mlp_fwd_only(*LAY_SHR.unpack(P[: 2 * L]), x1)).squeeze(-1)
            # m8 lanes (8..15): 4 antithetic pairs
            mu8 = mu_n[2 * L :]
            ns8 = ns_n[2 * L :].unsqueeze(2).expand(2 * L, B, 8, fa.O_DIM).reshape(2 * L, 8 * B, fa.O_DIM)
            fh8 = fh_n[2 * L :].unsqueeze(2).expand(2 * L, B, 8, 3).reshape(2 * L, 8 * B, 3)
            z8 = torch.cat((z4, -z4), dim=2)
            a8 = (mu8.unsqueeze(2) + fa.SIG * z8).clamp(-1.0, 1.0).reshape(2 * L, 8 * B, fa.A_DIM)
            q8 = (hn[2 * L :] * mlp_fwd_only(*LAY_SHR.unpack(P[2 * L :]), torch.cat((ns8, fh8, a8), -1)).reshape(2 * L, B, 8).mean(-1, keepdim=True)).squeeze(-1)
            y = r + torch.cat((q1, q8), dim=0)
        x_in = torch.cat((ns_0, mr.feat_h(hf, float(H)), a_0), -1)
        pred = (hf * mlp_fwd_only(*LAY_SHR.unpack(P), x_in)).squeeze(-1)
        loss = 0.5 * (pred - y).square().mean(dim=1).sum()
        (g,) = torch.autograd.grad(loss, (P,))
        with torch.no_grad():
            g = g * (MAX_GN / (g.norm(dim=-1, keepdim=True) + 1e-8)).clamp(max=1.0)
            pw[0].mul_(0.9); pw[1].mul_(0.999)
            m1.lerp_(g, 0.1); m2.lerp_(g * g, 0.001)
            P.sub_(lr / (1.0 - pw[0]) * m1 / ((m2 / (1.0 - pw[1])).sqrt() + 1e-8))
            na.add_(1)
            avg.lerp_(P, 1.0 / na)

    gen_h = torch.Generator(device=DEV).manual_seed(17600 + 100 * REP)
    p_st_h = (3 * U_TOT) // 4 + 1
    for st in range(1, U_TOT + 1):
        if st == p_st_h:
            na_h.zero_()
        lr_h.fill_(LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * st / float(U_TOT))))
        ix = torch.randint(0, N_ROW, (L, B), generator=gen_h, device=DEV).repeat(4, 1)
        h_i = torch.randint(1, H + 1, (L, B), generator=gen_h, device=DEV).repeat(4, 1)
        z1 = torch.randn(L, B, fa.A_DIM, generator=gen_h, device=DEV).repeat(2, 1, 1)
        z4 = torch.randn(L, B, 4, fa.A_DIM, generator=gen_h, device=DEV).repeat(2, 1, 1, 1)
        shr_step(P_shr, m1_h, m2_h, pw_h, avg_h, na_h, ix, h_i, z1, z4, lr_h)
    Q_shr = avg_h.detach().clone()
    torch.cuda.synchronize()
    print(f"[REP {REP}] Trained shr_m1 & shr_m8 (old+fresh, D=16, {U_TOT} steps) in {time.time() - t_shr:.1f}s", flush=True)

    # === 3. Grade direct Q_30(s,a) cleanly against 50136's 1,536 fresh episodes' saved truth (Lead direct_q_check_v1 protocol!) ===
    t_gr = time.time()
    theta = P1.clone().requires_grad_(True)
    mean_act = lambda s: fa.mlp_fwd_only(*act.unpack(theta), miss.norm(s)).clamp(-1, 1)
    blay = fa.LAY_BODY.unpack(torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=DEV, weights_only=False)["body_fresh"].to(DEV))
    fr = torch.load(f"{fa.SAVE_ROOT}/fresh_k100_ruler_v1.pt", map_location="cpu", weights_only=False, mmap=True)
    T_fresh = fr["blk_truth_va"][:, 1].double().mean(0)  # (2, L, W_act) exact k=30 truth from 1,536 brand-new eps!
    data = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]

    ARM_NAMES = (
        "body",
        "sep_m1_old", "sep_m1_fresh", "sep_m8_old", "sep_m8_fresh",
        "shr_m1_old", "shr_m1_fresh", "shr_m8_old", "shr_m8_fresh",
    )
    n_a = len(ARM_NAMES)
    G = torch.zeros(n_a, 2, L, theta.shape[1], dtype=torch.float64)
    q_sep_u = [LAY_SEP.unpack(Q30_sep[i * L : (i + 1) * L].contiguous()) for i in range(4)]
    q_shr_u = [LAY_SHR.unpack(Q_shr[i * L : (i + 1) * L].contiguous()) for i in range(4)]

    for b in range(8):  # 200 saved eps (eps 100..299, 100% disjoint from 50136's 1,536 fresh truth eps!)
        S_e, A_e = (data[k][:, 100 + 25 * b : 125 + 25 * b].to(DEV) for k in "SA")
        s = S_e[:, :, :900].reshape(L, -1, 17)
        a = A_e[:, :, :900].reshape(L, -1, 6)
        ns = miss.norm(s).clamp(-10, 10)
        mu = mean_act(s)
        with torch.no_grad():
            sc = mr.clipped_gauss_rb_score(a, mu, fa.SIG)
            rb = (fa.mlp_fwd_only(*blay, torch.cat((miss.norm(s), a), -1)) * live["ys"] + live["ym"])[..., 17]
            h30 = torch.full((L, s.shape[1], 1), 30.0, device=DEV)
            fh30 = mr.feat_h(h30, float(H))
            claims = [rb]
            for i in range(4):
                claims.append(mlp_fwd_only(*q_sep_u[i], torch.cat((ns, a), -1)).squeeze(-1) - mlp_fwd_only(*q_sep_u[i], torch.cat((ns, mu), -1)).squeeze(-1))
            for i in range(4):
                qa = 30.0 * mlp_fwd_only(*q_shr_u[i], torch.cat((ns, fh30, a), -1)).squeeze(-1)
                qm = 30.0 * mlp_fwd_only(*q_shr_u[i], torch.cat((ns, fh30, mu), -1)).squeeze(-1)
                claims.append(qa - qm)
            claims = [v - v.mean(1, keepdim=True) for v in claims]
        for j, v in enumerate(claims):
            G[j, b % 2] += torch.autograd.grad((mu * sc * v[..., None]).sum(), theta, retain_graph=j + 1 < n_a)[0].detach().double().cpu() / (4 * s.shape[1])

    ip = lambda u, v: 0.5 * ((u[0] * v[1]).sum(-1) + (u[1] * v[0]).sum(-1))
    full = lambda u, v: (u.mean(0) * v.mean(0)).sum(-1)
    g, h = T_fresh, G[0]
    gg = ip(g, g)
    gh = full(g, h)
    hh = ip(h, h)
    dgdg = (gg - 2 * gh + hh).clamp(min=1e-9)

    res = torch.zeros(n_a, 10, dtype=torch.float64)
    print(f"\n[REP {REP}] Direct Q_30(s,a) vs 50136 fresh k=30 truth (grade {time.time() - t_gr:.1f}s, total {time.time() - t0:.1f}s):", flush=True)
    for j, nm in enumerate(ARM_NAMES):
        x = G[j]
        c = full(g, x) / (gg.clamp(min=1e-9) * ip(x, x).clamp(min=1e-9)).sqrt()
        m = (2 * (full(g, x) - gh - ip(h, x) + hh) - ip(x - h, x - h)) / dgdg
        res[j, :4], res[j, 4], res[j, 5:9], res[j, 9] = c, c.mean(), m, m.mean()
        print(f"  {nm:13s} cos [" + " ".join(f"{z:+.2f}" for z in c.tolist()) + f"] eq={c.mean():+.3f} | mends [" + " ".join(f"{z:+.2f}" for z in m.tolist()) + f"] eq={m.mean():+.3f}", flush=True)

    out_p = f"{fa.SAVE_ROOT}/ablate_2x2_q_v1_r{REP}.pt"
    torch.save(dict(rep=REP, names=ARM_NAMES, res=res, G=G.float()), out_p)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
