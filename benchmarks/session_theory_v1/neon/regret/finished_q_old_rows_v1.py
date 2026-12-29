"""Finished-lesson backward induction Q_1 -> ... -> Q_30 on 50 old vs 50 fresh episodes (Lead 954e5063; items 141, 172, 173).

Tests whether removing moving-target bootstrapping (item 147) lets Q_h(s, a) = r + E_{a'~pi_now}[Q_{h-1}(s', a')]
use old rows from changing actors effectively, or whether compounding off-policy extrapolation over 30 sequential
fits remains the blocker (especially on life 3 / p2 whose actor changed most in item 171).

Exact parity with Lead's old_rows_q_v1.py / told_actor_critic_v1.py:
  - Same supplied 50-actor straight-line course P0 -> P1 + 50 fresh episodes of P1, same env seeds
    172000 + 1000*REP + i and torch seed 172 + 1000*REP, same valid training rows t in 0..970 (48,550 rows/arm),
    same 3x256 LayerNorm+SiLU net width, same 1,000-episode all-turns RB steering ruler at k = 30.
  - 2 arms trained in one batched compiled graph (D = 8 lanes = 2 arms x 4 lives):
      qf_path  : dedicated Q_1..Q_30 fit reach by reach on the 50 old episodes (e in 0..49)
      qf_fresh : dedicated Q_1..Q_30 fit reach by reach on the 50 fresh episodes of today's actor (e in 50..99)
  - Stage h uses FROZEN Polyak-averaged Q_{h-1}^{avg} to precompute exact Expected-SARSA targets once per stage:
      Y_h(s_t, a_t) = r_t + (1/M_NEXT) sum_{m=1}^{M_NEXT} Q_{h-1}^{avg}(s_{t+1}, a'_m),
    with M_NEXT = 8 (4 antithetic pairs a' = clip(NOW + SIG*z, -1, 1)) canceling linear next-act variance on lived
    transitions (s_t, a_t, r_t, s_{t+1}) only (zero simulator or model rollouts in training).
  - Warm-started from Q_{h-1}^{avg} with final bias shifted by exact mean residual mean(Y_h - Q_{h-1}(s,a)), fresh
    Adam, cosine LR 6e-4 -> 3e-5, U_1 = 2,400 (~12.6 ep) and U_{2..30} = 1,200 (~6.3 ep/stage; total 37,200 steps
    vs old_rows_q_v1's 30,000), Polyak average over final 25%.
  - Primary query matches old_rows_q_v1.py identically: rb + Q_29(s2, mean_act(P1, s2)) - Q_29(s, mean_act(P1, s)).
    Secondary diagnostics: rb + E_{a'~pi_1}[Q_29(s2, a')] (qf_*_E) and body-free direct Q_30(s, a) (qf_*_dir).
  - Tracks per-stage error growth (train RMSE, held-out Bellman RMSE, held-out true-return RMSE, bias drift, std)
    at h = 1..30 with lives 1,2,4 mean AND life 3 (p2) printed separately (diagnostic only, never used for training).

SET BY HAND (not derived, explicitly labelled):
  - act noise sigma = 0.1, E = 50, H = 30, net width 3x256 LayerNorm+SiLU, M_NEXT = 8 (4 antithetic pairs),
    B = 256, U_FIRST = 2,400, U_STAGE = 1,200, cosine LR 6e-4 -> 3e-5, max_grad_norm = 10.0, Polyak final 25%.

Fixed reading rule (across repeats 1-3, equal-life mean at k = 30, primary query rb + Q_29(s2, mu_1(s2))):
  - qf_path passes as the way to use old rows iff its 3-repeat mean gain in equal-life cosine beats BOTH told_age
    AND q1_path (loaded from /var/tmp/oab/lead/old_rows_q_v1_r{1,2,3}.pt on the same episodes & ruler) by > 2 SE
    of the 3 repeats (SE = sd/sqrt(3)), AND the 3-repeat mean per-life gain is positive in >= 3 of 4 lives for each.
    Same check reported secondarily for equal-life mends.
  - Attribution check: if qf_fresh closes >= 60% of q1_fresh (.58/.43) -> fresh (.72/.58), moving lessons caused
    most of q1_fresh's drop; if qf_path still trails qf_fresh with growing h=1..30 val error on life 3, off-policy
    extrapolation compounding over 30 fits is the blocker.

Pre-registered guesses (Neon, fixed BEFORE running, 3-repeat equal-life means at k = 30):
  - G1 (qf_fresh): cos in [0.65, 0.75], mends in [0.50, 0.64]; closes >= 60% of gap to fresh and turns life 3 p2
       mends positive into [+0.15, +0.45] (75%).
  - G2 (qf_path): rescues lives 1,2,4 (cos [0.65..0.80, 0.55..0.72, 0.68..0.82], mends [0.50..0.72]), while life 3
       (p2, KL=31) suffers compounding off-policy error over 30 fits (cos [0.05, 0.35], mends [-0.80, +0.10], 65%).
       Overall equal-life mean cos in [0.54, 0.66], mends in [0.25, 0.48] (beats q1_path clearly; ~50% chance of
       passing > 2 SE over told_age across 3 repeats given told_age repeat spread).
  - G3 (queries): rb + Q_29(s2, mu_1) beats direct Q_30(s, a) by +0.05..+0.18 cos (75%); qf_*_E within +-0.02 (80%).
  - G4 (wall time): 35-65s per repeat.

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/finished_q_old_rows_v1.py 1
"""
import math
import os
import sys
import time

import torch
import torch._dynamo

torch._dynamo.config.trace_autograd_ops = True

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import FlatLayout, adam_flat_1, mlp_fwd_only  # noqa: E402
import mid_reach_critic_v1 as mr  # noqa: E402
import one_step_miss_v1 as miss  # noqa: E402

fa, DEV, L = mr.fa, mr.DEV, mr.L
E, H, B, KH = 50, 30, 256, 30
T_TR = 971          # t in 0..970 -> exact same 48,550 training rows/arm as old_rows_q_v1.py!
M_NEXT = 8          # 4 antithetic pairs for exact E_{a'~pi_now}[Q_{h-1}(s', a')] (SET BY HAND)
U_FIRST = 2400      # ~12.6 epochs from random birth for stage h=1 (SET BY HAND)
U_STAGE = 1200      # ~6.3 epochs warm-started for stages h=2..30 -> 37,200 total steps (SET BY HAND)
LR_MAX, LR_MIN, MAX_GN = 6e-4, 3e-5, 10.0

ARMS = ("qf_path", "qf_fresh")
D = len(ARMS) * L
LAY_Q = FlatLayout(fa.O_DIM + fa.A_DIM, (fa.W_DIM,) * 3, 1)


def ut_offpolicy_bi_q():
    """Verify off-policy finished-Q backward induction recovers Q_5^{pi_now} from rows collected by pi_old != pi_now."""
    g = torch.Generator(device=DEV).manual_seed(1740)
    ds, da, kt = 4, 2, 5
    Bm = torch.tensor([[0.6, -0.3], [0.2, 0.5], [-0.4, 0.4], [0.3, 0.6]], device=DEV)
    cv = torch.tensor([1.1, -0.7, 0.5, 0.8], device=DEV)
    dv = torch.tensor([0.6, -0.5], device=DEV)

    def step_toy(s, a):
        r = (s * cv).sum(-1) + (a * dv).sum(-1) - 0.2 * s[..., 0].square() - 0.15 * a[..., 0].square()
        sn = 0.72 * s + a @ Bm.T + 0.1 * torch.tanh(s)
        return sn, r

    pi_old = lambda s: (-0.35 * torch.tanh(s[..., :2]) + 0.2).clamp(-0.8, 0.8)
    pi_now = lambda s: (+0.45 * torch.tanh(s[..., :2]) - 0.1).clamp(-0.8, 0.8)

    # Collect off-policy rows from pi_old (broader noise 0.35 so pi_now is in support)
    N = 16000
    s_tr = torch.randn(1, N, ds, generator=g, device=DEV)
    a_tr = (pi_old(s_tr) + 0.35 * torch.randn(1, N, da, generator=g, device=DEV)).clamp(-1.0, 1.0)
    sn_tr, r_tr = step_toy(s_tr, a_tr)
    x_tr = torch.cat((s_tr, a_tr), -1)
    mu_sn = pi_now(sn_tr)

    # Fit Q_1..Q_5 off-policy for pi_now (sigma_now = 0.15)
    sig_n = 0.15
    lay = FlatLayout(ds + da, (64, 64), 1)
    Qs = {}
    for h in range(1, kt + 1):
        with torch.no_grad():
            if h == 1:
                yt = r_tr
            else:
                W_, b_, lw_, lb_ = lay.unpack(Qs[h - 1])
                q_acc = torch.zeros_like(r_tr)
                for _ in range(4):
                    z = torch.randn(1, N, da, generator=g, device=DEV)
                    for sgn in (1.0, -1.0):
                        an = (mu_sn + (sgn * sig_n) * z).clamp(-1.0, 1.0)
                        q_acc += mlp_fwd_only(W_, b_, lw_, lb_, torch.cat((sn_tr, an), -1)).squeeze(-1)
                yt = r_tr + q_acc / 8.0
        if h == 1:
            _, Pt = fa.make_flat_mlp_params(1, ds + da, (64, 64), 1, [1741], last_gain=0.1)
        else:
            Pt = Qs[h - 1].detach().clone().requires_grad_(True)
        m1, m2, pw = torch.zeros_like(Pt), torch.zeros_like(Pt), torch.ones(2, device=DEV)
        avg = torch.zeros_like(Pt).detach()
        na = 0
        for st in range(1, 1201):
            ix = torch.randint(0, N, (1, 256), generator=g, device=DEV)
            pr = mlp_fwd_only(*lay.unpack(Pt), x_tr[:, ix[0]]).squeeze(-1)
            loss = 0.5 * (pr - yt[:, ix[0]]).square().mean()
            (gp,) = torch.autograd.grad(loss, (Pt,))
            with torch.no_grad():
                pw[0].mul_(0.9); pw[1].mul_(0.999)
                adam_flat_1(Pt, gp, m1, m2, 1.0 / (1.0 - pw[0]), torch.rsqrt(1.0 - pw[1]), 2e-3, 10.0)
                if st >= 900:
                    na += 1; avg.lerp_(Pt.detach(), 1.0 / na)
        Qs[h] = avg

    # Exact Monte Carlo truth of Q_5^{pi_now}(s, a) vs Q_5^{pi_old}(s, a) on 256 test (s, a)
    with torch.no_grad():
        st_te = torch.randn(1, 256, ds, generator=g, device=DEV)
        at_te = (pi_now(st_te) + sig_n * torch.randn(1, 256, da, generator=g, device=DEV)).clamp(-1.0, 1.0)
        q_pred = mlp_fwd_only(*lay.unpack(Qs[kt]), torch.cat((st_te, at_te), -1)).squeeze(-1)

        def mc_q(pi_fn, sig_p):
            R_m = 256
            sc = st_te[:, :, None, :].expand(1, 256, R_m, ds).clone()
            ac = at_te[:, :, None, :].expand(1, 256, R_m, da).clone()
            sc, G = step_toy(sc, ac)
            for _ in range(kt - 1):
                ac = (pi_fn(sc) + sig_p * torch.randn(sc.shape[:-1] + (da,), generator=g, device=DEV)).clamp(-1.0, 1.0)
                sc, rc = step_toy(sc, ac)
                G = G + rc
            return G.mean(-1)

        q_true_now = mc_q(pi_now, sig_n)
        q_true_old = mc_q(pi_old, 0.35)
        err_now = float((q_pred - q_true_now).square().mean().sqrt() / q_true_now.std())
        err_old = float((q_pred - q_true_old).square().mean().sqrt() / q_true_now.std())
        assert err_now < 0.06 and err_now < 0.25 * err_old, f"Off-policy Q UT failed: now={err_now:.4f}, old={err_old:.4f}"
    print(f"[CHECK] Off-policy finished-Q K=5 UT passed: relRMSE vs pi_now={err_now:.4f} (vs pi_old={err_old:.4f})", flush=True)


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def _stage_step(P, m1, m2, pw, avg, na, X_tr, Y_tr, d_idx, idx, lr_t):
    x = X_tr[d_idx, idx]
    y = Y_tr[d_idx, idx]
    pred = mlp_fwd_only(*LAY_Q.unpack(P), x).squeeze(-1)
    loss = 0.5 * (pred - y).square().mean(dim=1).sum()
    (g,) = torch.autograd.grad(loss, (P,))
    with torch.no_grad():
        g = g * (MAX_GN / (g.norm(dim=-1, keepdim=True) + 1e-8)).clamp(max=1.0)
        pw[0].mul_(0.9)
        pw[1].mul_(0.999)
        m1.lerp_(g, 0.1)
        m2.lerp_(g * g, 0.001)
        P.sub_(lr_t / (1.0 - pw[0]) * m1 / ((m2 / (1.0 - pw[1])).sqrt() + 1e-8))
        na.add_(1)
        avg.lerp_(P, 1.0 / na)


@torch.no_grad()
def eval_q_chunked(P: torch.Tensor, X: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    W_, b_, lw_, lb_ = LAY_Q.unpack(P)
    N = X.shape[1]
    out = torch.empty(P.shape[0], N, device=DEV, dtype=torch.float32)
    for k in range(0, N, chunk):
        out[:, k : k + chunk] = mlp_fwd_only(W_, b_, lw_, lb_, X[:, k : k + chunk]).squeeze(-1)
    return out


def main():
    REP = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    t0 = time.time()
    fa.configure_runtime()
    ut_offpolicy_bi_q()

    live, act = miss.live, miss.live["act_lay"]
    P1 = live["act_P"].detach()
    P0 = torch.load(f"{fa.CKPT_DIR}/ckpt_ep049.pt", map_location=DEV, weights_only=False)["act_P"][list(fa.LIVES_IDX)].to(DEV).float()
    place = torch.arange(1, E + 1, device=DEV) / E

    # --- 1. Live episodes: BIT-EXACT match to old_rows_q_v1.py (seeds 172000 + 1000*REP + i, gen 172 + 1000*REP) ---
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
    ret = R.sum(-1)
    print(
        f"[REP {REP}] lived {n_env} eps in {time.time() - t0:.1f}s | return per life, first 10 / last 10 / today's: "
        + str([f"{a:.0f}/{b:.0f}/{c:.0f}" for a, b, c in zip(ret[:, :10].mean(1), ret[:, 40:50].mean(1), ret[:, 50:].mean(1))]),
        flush=True,
    )

    NS = miss.norm(S.view(L, -1, 17)).clamp(-10, 10).view(L, 2 * E, 1000, 17)
    with torch.no_grad():
        NOW = fa.mlp_fwd_only(*act.unpack(P1), NS.view(L, -1, 17)).clamp(-1, 1).view(L, 2 * E, 1000, 6)

    # Pack training transitions t in 0..970 into D=8 lanes: [:4]=qf_path (eps 0..49), [4:]=qf_fresh (eps 50..99)
    N_ROW = E * T_TR  # 48,550 rows per lane
    X_tr = torch.cat((
        torch.cat((NS[:, :E, :T_TR], A[:, :E, :T_TR]), -1).reshape(L, N_ROW, -1),
        torch.cat((NS[:, E:, :T_TR], A[:, E:, :T_TR]), -1).reshape(L, N_ROW, -1),
    ), dim=0).contiguous()   # (8, 48550, 23)
    NS_nx = torch.cat((
        NS[:, :E, 1 : T_TR + 1].reshape(L, N_ROW, fa.O_DIM),
        NS[:, E:, 1 : T_TR + 1].reshape(L, N_ROW, fa.O_DIM),
    ), dim=0).contiguous()   # (8, 48550, 17)
    MU_nx = torch.cat((
        NOW[:, :E, 1 : T_TR + 1].reshape(L, N_ROW, fa.A_DIM),
        NOW[:, E:, 1 : T_TR + 1].reshape(L, N_ROW, fa.A_DIM),
    ), dim=0).contiguous()   # (8, 48550, 6)
    R_tr = torch.cat((
        R[:, :E, :T_TR].reshape(L, N_ROW),
        R[:, E:, :T_TR].reshape(L, N_ROW),
    ), dim=0).contiguous()   # (8, 48550)

    # Load 1,000 saved episodes of today's actor (ruler + 5-episode diagnostic slice NEVER seen in training!)
    data = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]
    E_VAL = 5
    S_val = data["S"][:, :E_VAL].to(DEV)
    A_val = data["A"][:, :E_VAL].to(DEV)
    R_val = data["R"][:, :E_VAL].to(DEV)
    PR_val = torch.zeros(L, E_VAL, 1001, device=DEV, dtype=torch.float64)
    PR_val[:, :, 1:] = R_val.double().cumsum(-1)
    NS_val = miss.norm(S_val.reshape(L, -1, 17)).clamp(-10, 10).reshape(L, E_VAL, 1000, 17)
    with torch.no_grad():
        NOW_val = fa.mlp_fwd_only(*act.unpack(P1), NS_val.reshape(L, -1, 17)).clamp(-1, 1).reshape(L, E_VAL, 1000, 6)
    N_VAL = E_VAL * T_TR
    X_val = torch.cat((NS_val[:, :, :T_TR], A_val[:, :, :T_TR]), -1).reshape(L, N_VAL, -1).repeat(2, 1, 1).contiguous()
    NS_val_nx = NS_val[:, :, 1 : T_TR + 1].reshape(L, N_VAL, fa.O_DIM).repeat(2, 1, 1).contiguous()
    MU_val_nx = NOW_val[:, :, 1 : T_TR + 1].reshape(L, N_VAL, fa.A_DIM).repeat(2, 1, 1).contiguous()
    R_val_0 = R_val[:, :, :T_TR].reshape(L, N_VAL).repeat(2, 1).contiguous()

    # Pre-draw fixed antithetic noise for Expected-SARSA target expectation (shared CRN across both arms!)
    gen_tr = torch.Generator(device=DEV).manual_seed(17400 + 100 * REP)
    d_idx = torch.arange(D, device=DEV)[:, None]

    # --- 2. Finished-lesson backward induction Q_1 -> Q_2 -> ... -> Q_30 ---
    t_tr = time.time()
    _, P = fa.make_flat_mlp_params(D, fa.O_DIM + fa.A_DIM, (fa.W_DIM,) * 3, 1, [500300 + 100 * REP + i for i in range(L)] * len(ARMS))
    P = P.detach().clone().requires_grad_(True)
    m1, m2, avg = (torch.zeros_like(P).detach() for _ in range(3))
    pw, na, lr_t = torch.ones(2, device=DEV), torch.zeros((), device=DEV), torch.zeros((), device=DEV)

    Q_prev = None
    Q_29, Q_30 = None, None
    stage_logs = []

    print(
        "\n=== PER-STAGE ERROR GROWTH h=1..30 (lives 1,2,4 mean vs LIFE 3 [p2] separately; diagnostic val = 5 today's eps) ===",
        flush=True,
    )
    print(
        "  h  | path trRMSE [124|p2]  | path valBell[124|p2] | path valTrue[124|p2] | path bias [124|p2]   | fresh valTrue[124|p2] | fresh bias [124|p2]",
        flush=True,
    )

    for h in range(1, H + 1):
        with torch.no_grad():
            if h == 1:
                Y_tr = R_tr.clone()
                Y_val_bell = R_val_0.clone()
            else:
                # Exact Expected-SARSA target using FROZEN Q_{h-1}^{avg} with M_NEXT=8 antithetic draws of a' ~ pi_now!
                q_tr_acc = torch.zeros(D, N_ROW, device=DEV, dtype=torch.float32)
                q_va_acc = torch.zeros(D, N_VAL, device=DEV, dtype=torch.float32)
                for _ in range(M_NEXT // 2):
                    z_tr = torch.randn(L, N_ROW, fa.A_DIM, generator=gen_tr, device=DEV).repeat(2, 1, 1)
                    z_va = torch.randn(L, N_VAL, fa.A_DIM, generator=gen_tr, device=DEV).repeat(2, 1, 1)
                    for sgn in (1.0, -1.0):
                        an_tr = (MU_nx + (sgn * fa.SIG) * z_tr).clamp(-1.0, 1.0)
                        q_tr_acc.add_(eval_q_chunked(Q_prev, torch.cat((NS_nx, an_tr), -1)))
                        an_va = (MU_val_nx + (sgn * fa.SIG) * z_va).clamp(-1.0, 1.0)
                        q_va_acc.add_(eval_q_chunked(Q_prev, torch.cat((NS_val_nx, an_va), -1)))
                Y_tr = R_tr + q_tr_acc / float(M_NEXT)
                Y_val_bell = R_val_0 + q_va_acc / float(M_NEXT)

                # Warm-start P from Q_{h-1}^{avg} + shift output bias by exact mean residual mean(Y_tr - Q_{h-1}(s,a))
                P.copy_(Q_prev)
                pred_init = eval_q_chunked(P, X_tr)
                shift = (Y_tr - pred_init).mean(dim=1, keepdim=True)
                LAY_Q.unpack(P)[1][-1].add_(shift.unsqueeze(-1))

            # Reset Adam & Polyak accumulators cleanly for stage h
            m1.zero_(); m2.zero_(); pw.fill_(1.0); avg.zero_(); na.zero_()

        U_h = U_FIRST if h == 1 else U_STAGE
        polyak_start = (3 * U_h) // 4 + 1
        mid_step = U_h // 2
        tr_mid = None
        for st in range(1, U_h + 1):
            if st == polyak_start:
                na.zero_()
            lr_t.fill_(LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * st / float(U_h))))
            ix = torch.randint(0, N_ROW, (L, B), generator=gen_tr, device=DEV).repeat(2, 1)
            _stage_step(P, m1, m2, pw, avg, na, X_tr, Y_tr, d_idx, ix, lr_t)
            if st == mid_step and h in (1, 10, 20, 30):
                with torch.no_grad():
                    tr_mid = (eval_q_chunked(P, X_tr) - Y_tr).double().square().mean(1).sqrt().cpu()

        Q_cur = avg.detach().clone()
        Q_prev = Q_cur
        if h == H - 1:
            Q_29 = Q_cur.clone()
        if h == H:
            Q_30 = Q_cur.clone()

        # Diagnostic evaluation on train + 5 held-out today's episodes (NEVER used in training!)
        with torch.no_grad():
            tr_rmse = (eval_q_chunked(Q_cur, X_tr) - Y_tr).double().square().mean(1).sqrt().cpu()
            qv = eval_q_chunked(Q_cur, X_val).double()
            val_bell = (qv - Y_val_bell.double()).square().mean(1).sqrt().cpu()
            G_true = (PR_val[:, :, h : T_TR + h] - PR_val[:, :, :T_TR]).reshape(L, N_VAL).repeat(2, 1)
            val_true = (qv - G_true).square().mean(1).sqrt().cpu()
            val_bias = (qv - G_true).mean(1).cpu()
            val_std = qv.std(1).cpu()
            stage_logs.append(dict(h=h, tr_rmse=tr_rmse, val_bell=val_bell, val_true=val_true, val_bias=val_bias, val_std=val_std, tr_mid=tr_mid))

        if h in (1, 2, 3, 5, 10, 15, 20, 25, 29, 30):
            m124 = lambda t, o: float((t[o + 0] + t[o + 1] + t[o + 3]) / 3.0)
            print(
                f"  {h:2d} | {m124(tr_rmse,0):6.2f} | {tr_rmse[2]:6.2f}    | {m124(val_bell,0):6.2f} | {val_bell[2]:6.2f}    | "
                f"{m124(val_true,0):6.2f} | {val_true[2]:6.2f}    | {m124(val_bias,0):+6.2f} | {val_bias[2]:+6.2f}   | "
                f"{m124(val_true,4):6.2f} | {val_true[6]:6.2f}     | {m124(val_bias,4):+6.2f} | {val_bias[6]:+6.2f}",
                flush=True,
            )

    torch.cuda.synchronize()
    print(f"Taught 30 finished Q stages (D={D}, {U_FIRST + 29*U_STAGE} steps) in {time.time() - t_tr:.1f}s", flush=True)
    # Print U/2 -> avg train convergence check at h = 1, 10, 20, 30
    for sl in stage_logs:
        if sl["tr_mid"] is not None:
            print(
                f"  [conv h={sl['h']:2d}] path trRMSE U/2->avg: {[round(float(a),2) for a in sl['tr_mid'][:4]]} -> {[round(float(a),2) for a in sl['tr_rmse'][:4]]} | "
                f"fresh: {[round(float(a),2) for a in sl['tr_mid'][4:]]} -> {[round(float(a),2) for a in sl['tr_rmse'][4:]]}",
                flush=True,
            )

    # --- 3. Grade on the EXACT same 1,000 saved episodes ruler as old_rows_q_v1.py (k = 30) ---
    t_gr = time.time()
    theta = P1.clone().requires_grad_(True)
    mean_act = lambda th, s: fa.mlp_fwd_only(*act.unpack(th), miss.norm(s)).clamp(-1, 1)
    blay = fa.LAY_BODY.unpack(torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=DEV, weights_only=False)["body_fresh"].to(DEV))
    cl = torch.load(f"{fa.SAVE_ROOT}/frozen_c_level_inv_h2_1M.pt", map_location=DEV, weights_only=False)
    va = [fa.LAY_VA.unpack(cl[k].to(DEV)) for k in ("vA_f0", "vA_f1")]

    lay_q29 = [LAY_Q.unpack(Q_29[i * L : (i + 1) * L].contiguous()) for i in range(2)]
    lay_q30 = [LAY_Q.unpack(Q_30[i * L : (i + 1) * L].contiguous()) for i in range(2)]
    gen_ev = torch.Generator(device=DEV).manual_seed(17499 + REP)

    def q29_mu(ai: int, s: torch.Tensor) -> torch.Tensor:
        ns = miss.norm(s).clamp(-10, 10)
        return fa.mlp_fwd_only(*lay_q29[ai], torch.cat((ns, mean_act(P1, s)), -1)).squeeze(-1)

    def q29_exp(ai: int, s: torch.Tensor) -> torch.Tensor:
        ns = miss.norm(s).clamp(-10, 10)
        mu = mean_act(P1, s)
        acc = torch.zeros(L, s.shape[1], device=DEV, dtype=torch.float32)
        for _ in range(4):
            z = torch.randn(L, s.shape[1], fa.A_DIM, generator=gen_ev, device=DEV)
            for sgn in (1.0, -1.0):
                acc.add_(fa.mlp_fwd_only(*lay_q29[ai], torch.cat((ns, (mu + (sgn * fa.SIG) * z).clamp(-1, 1)), -1)).squeeze(-1))
        return acc / 8.0

    def q30_act(ai: int, s: torch.Tensor, a_in: torch.Tensor) -> torch.Tensor:
        return fa.mlp_fwd_only(*lay_q30[ai], torch.cat((miss.norm(s).clamp(-10, 10), a_in), -1)).squeeze(-1)

    QUERY_NAMES = ("body", "qf_path", "qf_fresh", "qf_path_E", "qf_fresh_E", "qf_path_dir", "qf_fresh_dir")
    NB, EB, T = 20, 50, 900
    blk = torch.zeros(NB, 1 + len(QUERY_NAMES), 2, L, theta.shape[1], dtype=torch.float64)
    for b in range(NB):
        s_e, a_e, r_e = (data[k][:, b * EB : (b + 1) * EB].to(DEV) for k in "SAR")
        pr = torch.zeros(L, EB, 1001, device=DEV, dtype=torch.float64)
        pr[:, :, 1:] = r_e.double().cumsum(-1)
        s, a = s_e[:, :, :T].reshape(L, EB * T, 17), a_e[:, :, :T].reshape(L, EB * T, 6)
        with torch.no_grad():
            mu_s = mean_act(theta, s)
            sc = mr.clipped_gauss_rb_score(a, mu_s, fa.SIG)
            x = torch.cat((miss.norm(s), torch.full((L, EB * T, 1), KH / 1000.0, device=DEV)), -1)
            base = [KH * fa.mlp_fwd_only(*v, x).squeeze(-1) for v in va]
            b0 = base[1] if (b + 1) * EB <= 450 else base[0] if (b + 1) * EB <= 900 else (base[0] + base[1]) / 2
            body = fa.mlp_fwd_only(*blay, torch.cat((miss.norm(s), a), -1)) * live["ys"] + live["ym"]
            s2, rb = s + body[..., :17], body[..., 17]
            vals = [
                (pr[:, :, KH : T + KH] - pr[:, :, :T]).float().reshape(L, -1) - b0,
                rb,
                rb + q29_mu(0, s2) - q29_mu(0, s),
                rb + q29_mu(1, s2) - q29_mu(1, s),
                rb + q29_exp(0, s2) - q29_exp(0, s),
                rb + q29_exp(1, s2) - q29_exp(1, s),
                q30_act(0, s, a) - q30_act(0, s, mu_s),
                q30_act(1, s, a) - q30_act(1, s, mu_s),
            ]
            vals = [vals[0]] + [v - v.mean(1, keepdim=True) for v in vals[1:]]
        for hf, sl in enumerate((slice(0, EB * T // 2), slice(EB * T // 2, EB * T))):
            mu = mean_act(theta, s[:, sl])
            for j, v in enumerate(vals):
                w = sc[:, sl] * v[:, sl, None]
                blk[b, j, hf] = torch.autograd.grad((mu * w).sum(), theta, retain_graph=j + 1 < len(vals))[0].double().cpu() / (EB * T // 2)

    ip = lambda u, v: 0.5 * ((u[0] * v[1]).sum(-1) + (u[1] * v[0]).sum(-1))

    def stats(x):
        g, h, out = x[0], x[1], []
        for q in x[1:]:
            c = ip(g, q) / (ip(g, g).clamp(min=1e-9) * ip(q, q).clamp(min=1e-9)).sqrt()
            m = (2 * ip(g - h, q - h) - ip(q - h, q - h)) / ip(g - h, g - h)
            out.append(torch.cat((c, c.mean()[None], m, m.mean()[None])))
        return torch.stack(out)

    tot = blk.sum(0)
    v, jk = stats(tot / NB), torch.stack([stats((tot - x) / (NB - 1)) for x in blk])
    se = lambda j: ((NB - 1) / NB * (j - j.mean(0)).square().sum(0)).sqrt()
    e = se(jk)

    print(f"\n[REP {REP}] Steering at k={KH}, today's actor (grade {time.time() - t_gr:.1f}s, total {time.time() - t0:.1f}s):", flush=True)
    for i, nm in enumerate(QUERY_NAMES):
        print(
            f"  {nm:13s} cos [" + " ".join(f"{c:+.2f}" for c in v[i, :4]) + f"] mean {v[i, 4]:+.3f} ± {e[i, 4]:.3f} | "
            f"mends [" + " ".join(f"{c:+.2f}" for c in v[i, 5:9]) + f"] mean {v[i, 9]:+.3f} ± {e[i, 9]:.3f}",
            flush=True,
        )

    # Exact paired comparison against Lead's saved old_rows_q_v1_r{REP}.pt (same episodes, same ruler blocks!)
    lead_pt = f"/var/tmp/oab/lead/old_rows_q_v1_r{REP}.pt"
    lead_diffs = {}
    if os.path.exists(lead_pt):
        ld = torch.load(lead_pt, map_location="cpu", weights_only=False)
        l_names = list(ld["names"])
        l_blk = ld["blk"].double()
        # Sanity check exact ruler match: truth block 0 must match to <1e-5!
        t_diff = float((blk[:, 0] - l_blk[:, 0]).abs().max().item())
        print(f"  [paired vs {lead_pt} | max|truth_diff|={t_diff:.2e}]:", flush=True)
        # Compute paired diffs on the same 20 ruler blocks
        l_tot = l_blk.sum(0)
        l_v, l_jk = stats(l_tot / NB), torch.stack([stats((l_tot - x) / (NB - 1)) for x in l_blk])
        for a_nm in ("qf_path", "qf_fresh"):
            ia = QUERY_NAMES.index(a_nm)
            for b_nm in ("told_age", "q1_path", "q1_fresh", "fresh", "untold"):
                ib = l_names.index(b_nm)
                dv = v[ia] - l_v[ib]
                ds = se(jk[:, ia] - l_jk[:, ib])
                lead_diffs[(a_nm, b_nm)] = dict(d=dv, se=ds)
                print(
                    f"    {a_nm:8s} - {b_nm:8s}: cos [" + " ".join(f"{x:+.2f}" for x in dv[:4]) + f"] eq={dv[4]:+.3f}±{ds[4]:.3f} | "
                    f"mends [" + " ".join(f"{x:+.2f}" for x in dv[5:9]) + f"] eq={dv[9]:+.3f}±{ds[9]:.3f}",
                    flush=True,
                )

    out_p = f"{fa.SAVE_ROOT}/finished_q_old_rows_v1_r{REP}.pt"
    torch.save(dict(rep=REP, Q_29=Q_29.cpu(), Q_30=Q_30.cpu(), v=v, se=e, names=QUERY_NAMES, stage_logs=stage_logs, lead_diffs=lead_diffs, blk=blk.float()), out_p)
    print(f"Saved {out_p} | total wall time {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
