"""Profile per-turn GPU speed of batched Direct-Q (H=30 and H=100) + Plain paired live agent & measure eta_turn (Lead 37cb8fd2, ee34c5c2).

Measures on the actual RTX 5090 inside captured CUDA graphs (zero guessing):
  1. Per-turn wall time (ms/turn and projected 100k-turn life duration in minutes) for:
       - Plain (Dh=8) + Direct-Q H=30 (Dh=8 -> 240 Q lanes), u_q=4, u_act=2, B=256, W=256
       - M_NEXT in {1, 2 (1 antithetic pair), 8 (4 antithetic pairs)}
       - FP32 (TF32 Tensor Cores) vs BF16-GEMM (fp32 master params, LN, targets, Adam)
       - Adding H=100 as a 3rd arm (800 extra Q lanes -> 1,040 total Q lanes)
  2. Empirical single-head learning share eta_turn (for Astra's Item 177 lowest-head age formula
     (j+1)(1-eta)/eta + j/alpha turns) by measuring how many turns (u_q=4 Adam steps/turn, lr=3e-4, B=256)
     a 3x256 LN+SiLU Q-head takes to track a step change in target on real HalfCheetah rows (50093).

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/profile_direct_q_turn.py
"""
import os
import sys
import time

import torch
import torch._dynamo

torch._dynamo.config.trace_autograd_ops = True

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v1 import BatchMLP, Box  # noqa: E402
from cleanrl.one_life_sobolev_v2 import FlatLayout, adam_flat_1, mlp_fwd_and_bwd_input, mlp_fwd_only  # noqa: E402
from cleanrl.shared.graph_step import capture_steps  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

DEV = torch.device("cuda")
O, A, W, AW, B = 17, 6, 256, 128, 256
Dh = 8


def mlp_fwd_bf16(Ws, bs, lws, lbs, x: torch.Tensor) -> torch.Tensor:
    """BF16 bmm GEMMs with FP32 LayerNorm & output for 2x Tensor Core throughput on RTX 5090."""
    h = x
    for l in range(len(lws)):
        u = torch.bmm(h.to(torch.bfloat16), Ws[l].to(torch.bfloat16)).float() + bs[l]
        xc = u - u.mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
        g = (xc * inv) * lws[l] + lbs[l]
        h = g * torch.sigmoid(g)
    return torch.bmm(h.to(torch.bfloat16), Ws[-1].to(torch.bfloat16)).float() + bs[-1]


def bench_direct_q(H: int, m_next: int, use_bf16: bool, u_q: int = 4, u_act: int = 2, n_iters: int = 300):
    """Benchmark ONE full turn of Plain (Dh=8) + Direct-Q (Dh*H lanes) in a single captured CUDA graph."""
    torch.cuda.empty_cache()
    Dq = Dh * H
    q_lay = FlatLayout(O + A, (W, W, W), 1)
    body_lay = FlatLayout(O + A, (W, W, W), O + 1)
    v_lay = FlatLayout(O + 1, (W, W, W), 1)
    a_lay = FlatLayout(O + 1, (W, W, W), A)
    act_lay = FlatLayout(O, (AW, AW), A)

    # Allocate realistic tensors
    q_P = torch.randn(Dq, q_lay.total, device=DEV) * 0.02
    q_P.requires_grad_(True)
    q_targ = q_P.detach().clone()
    q_m1, q_m2 = torch.zeros_like(q_P), torch.zeros_like(q_P)

    body_P = (torch.randn(Dh, body_lay.total, device=DEV) * 0.02).requires_grad_(True)
    bm1, bm2 = torch.zeros_like(body_P), torch.zeros_like(body_P)
    cv_P = (torch.randn(Dh, v_lay.total, device=DEV) * 0.02).requires_grad_(True)
    ca_P = (torch.randn(Dh, a_lay.total, device=DEV) * 0.02).requires_grad_(True)
    cvm1, cvm2 = torch.zeros_like(cv_P), torch.zeros_like(cv_P)
    cam1, cam2 = torch.zeros_like(ca_P), torch.zeros_like(ca_P)

    act_P = torch.randn(2 * Dh, act_lay.total, device=DEV) * 0.02
    sc_P = act_P.clone().requires_grad_(True)
    scm1, scm2 = torch.zeros_like(sc_P), torch.zeros_like(sc_P)
    pow_q, pow_a = torch.ones(2, device=DEV), torch.ones(2, device=DEV)

    # Synthetic replay slice (representative size: 20k rows)
    N_buf = 20000
    life_s = torch.randn(2 * Dh, N_buf, O, device=DEV)
    life_a = torch.randn(2 * Dh, N_buf, A, device=DEV).clamp(-1, 1)
    life_sn = torch.randn(2 * Dh, N_buf, O, device=DEV)
    life_r = torch.randn(2 * Dh, N_buf, device=DEV)
    idx_q_p = torch.randint(0, N_buf, (u_q, Dh, B), device=DEV)
    idx_q_d = torch.randint(0, N_buf, (u_q, Dh, H, B), device=DEV)  # independent draws per reach h=1..H (Lead 2ea0351d)!
    idx_a = torch.randint(0, N_buf, (u_act, 2 * Dh, B), device=DEV)
    z_nx = torch.randn(u_q, Dh, H - 1, B, max(1, m_next // 2) if m_next > 1 else 1, A, device=DEV)
    e_act = torch.randn(u_act, 2 * Dh, B, A, device=DEV) * 0.1
    l_p = torch.arange(Dh, device=DEV)[:, None]
    l_q3 = torch.arange(Dh, 2 * Dh, device=DEV)[:, None, None]
    fwd_q = mlp_fwd_bf16 if use_bf16 else mlp_fwd_only

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def one_q_step(ix_p, ix_q, zn):
        pow_q[0].mul_(0.9); pow_q[1].mul_(0.999)
        b1i = 1.0 / (1.0 - pow_q[0])
        b2is = torch.rsqrt(1.0 - pow_q[1])

        # 1. Plain body + V/A (Dh=8 lanes)
        sp, ap, snp, rp = life_s[l_p, ix_p], life_a[l_p, ix_p], life_sn[l_p, ix_p], life_r[l_p, ix_p]
        bp = mlp_fwd_only(*body_lay.unpack(body_P), torch.cat((sp, ap), -1))
        lb = 0.5 * (bp - torch.cat((snp - sp, rp.unsqueeze(-1)), -1)).square().mean((1, 2)).sum()
        (gb,) = torch.autograd.grad(lb, (body_P,))
        with torch.no_grad():
            adam_flat_1(body_P, gb, bm1, bm2, b1i, b2is, 3e-4, 0.5)
            h_f = torch.full((Dh, B, 1), 0.5, device=DEV)
            vn = 500.0 * mlp_fwd_only(*v_lay.unpack(cv_P.detach()), torch.cat((snp, h_f), -1)).squeeze(-1)
            mp = mlp_fwd_only(*act_lay.unpack(act_P[:Dh]), sp).clamp(-1, 1)
            dap = ap - mp
        xc = torch.cat((sp, h_f), -1)
        pred_c = 500.0 * (mlp_fwd_only(*v_lay.unpack(cv_P), xc).squeeze(-1) + (mlp_fwd_only(*a_lay.unpack(ca_P), xc) * dap).sum(-1))
        lc = 0.5 * (pred_c - (rp + vn)).square().mean(1).sum()
        gv, ga = torch.autograd.grad(lc, (cv_P, ca_P))
        with torch.no_grad():
            adam_flat_1(cv_P, gv, cvm1, cvm2, b1i, b2is, 3e-4, 10.0)
            adam_flat_1(ca_P, ga, cam1, cam2, b1i, b2is, 3e-4, 10.0)

        # 2. Direct-Q (Dq = Dh*H lanes with INDEPENDENT per-reach draws in ONE batched GEMM!)
        sq = life_s[l_q3, ix_q]    # (Dh, H, B, O)
        aq = life_a[l_q3, ix_q]    # (Dh, H, B, A)
        snq = life_sn[l_q3, ix_q[:, 1:]]  # (Dh, H-1, B, O) -- only reaches h=2..H need s'!
        rq = life_r[l_q3, ix_q]    # (Dh, H, B)
        with torch.no_grad():
            mu_n = mlp_fwd_only(*act_lay.unpack(act_P[Dh:]), snq.reshape(Dh, (H - 1) * B, O)).clamp(-1, 1).view(Dh, H - 1, B, A)
            qt_sub = q_targ.view(Dh, H, -1)[:, : H - 1].reshape(Dh * (H - 1), -1)
            if m_next == 1:
                an = (mu_n + 0.1 * zn.squeeze(3)).clamp(-1, 1)
                xn_q = torch.cat((snq, an), -1).reshape(Dh * (H - 1), B, O + A)
                qn = fwd_q(*q_lay.unpack(qt_sub), xn_q).view(Dh, H - 1, B)
            else:
                z_all = torch.cat((zn, -zn), dim=3)  # (Dh, H-1, B, m_next, 6)
                an = (mu_n.unsqueeze(3) + 0.1 * z_all).clamp(-1, 1)
                sn_e = snq.unsqueeze(3).expand(Dh, H - 1, B, m_next, O)
                xn_q = torch.cat((sn_e, an), -1).reshape(Dh * (H - 1), m_next * B, O + A)
                qn = fwd_q(*q_lay.unpack(qt_sub), xn_q).view(Dh, H - 1, B, m_next).mean(-1)
            yq = (rq + torch.cat((torch.zeros(Dh, 1, B, device=DEV), qn), dim=1)).reshape(Dq, B)

        xq = torch.cat((sq, aq), -1).reshape(Dq, B, O + A)
        pq = fwd_q(*q_lay.unpack(q_P), xq).squeeze(-1)
        lq = 0.5 * (pq - yq).square().mean(1).sum()
        (gq,) = torch.autograd.grad(lq, (q_P,))
        with torch.no_grad():
            adam_flat_1(q_P, gq, q_m1, q_m2, b1i, b2is, 3e-4, 10.0)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def one_a_step(ix_all, ea):
        pow_a[0].mul_(0.9); pow_a[1].mul_(0.999)
        b1i = 1.0 / (1.0 - pow_a[0])
        b2is = torch.rsqrt(1.0 - pow_a[1])
        s_a = life_s[torch.arange(2 * Dh, device=DEV)[:, None], ix_all]
        with torch.no_grad():
            m_a = mlp_fwd_only(*act_lay.unpack(act_P), s_a).clamp(-1, 1)
            u_raw = m_a + ea
            u_cl = u_raw.clamp(-1, 1)
            # Plain g_a via body + V
            yb = mlp_fwd_only(*body_lay.unpack(body_P.detach()), torch.cat((s_a[:Dh], u_cl[:Dh]), -1))
            sl = (s_a[:Dh] + yb[:, :, :O]).clamp(-10, 10)
            h_f = torch.full((Dh, B, 1), 0.5, device=DEV)
            _, dv = mlp_fwd_and_bwd_input(*v_lay.unpack(cv_P.detach()), torch.cat((sl, h_f), -1), torch.full((Dh, B, 1), 500.0, device=DEV))
            cb = torch.cat((dv[:, :, :O], torch.ones(Dh, B, 1, device=DEV)), -1)
            _, db = mlp_fwd_and_bwd_input(*body_lay.unpack(body_P.detach()), torch.cat((s_a[:Dh], u_cl[:Dh]), -1), cb)
            gp = db[:, :, O:] * (u_raw[:Dh].abs() < 1.0).float()
            # Direct-Q g_a directly via top reach Q_H_targ (NO body!)
            qH = q_targ.view(Dh, H, -1)[:, H - 1].contiguous()
            _, dq = mlp_fwd_and_bwd_input(*q_lay.unpack(qH), torch.cat((s_a[Dh:], u_cl[Dh:]), -1), torch.ones(Dh, B, 1, device=DEV))
            gq_a = dq[:, :, O:] * (u_raw[Dh:].abs() < 1.0).float()
            g_a = torch.cat((gp, gq_a), dim=0)
        sc = Box.apply(mlp_fwd_only(*act_lay.unpack(sc_P), s_a))
        d_a = sc - m_a
        ls = (0.5 * d_a.square() - 0.1 * g_a * d_a).sum(-1).mean(1).sum()
        (gsc,) = torch.autograd.grad(ls, (sc_P,))
        with torch.no_grad():
            adam_flat_1(sc_P, gsc, scm1, scm2, b1i, b2is, 3e-4, 0.5)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def tail_step():
        with torch.no_grad():
            q_targ.lerp_(q_P.detach(), 0.10)  # ONCE per turn!
            act_P.lerp_(sc_P.detach(), 0.01)

    def turn():
        for u in range(u_q):
            one_q_step(idx_q_p[u], idx_q_d[u], z_nx[u])
        for u in range(u_act):
            one_a_step(idx_a[u], e_act[u])
        tail_step()

    state = [q_P, q_targ, q_m1, q_m2, body_P, bm1, bm2, cv_P, ca_P, cvm1, cvm2, cam1, cam2, act_P, sc_P, scm1, scm2, pow_q, pow_a]
    g = capture_steps([turn], optimizers=[], state_tensors=state, warmup=3)[0]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        g.replay()
    torch.cuda.synchronize()
    ms = 1000.0 * (time.perf_counter() - t0) / n_iters
    vram_gb = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"  H={H:3d} M={m_next} {'BF16' if use_bf16 else 'TF32'} u_q={u_q}: {ms:5.2f} ms/turn "
        f"-> 100k turns = {ms * 100.0 / 60.0:5.2f} min ({1000.0 / ms:5.0f} t/s/life) | peak alloc {vram_gb:.2f} GB",
        flush=True,
    )
    return ms


def measure_eta_turn():
    """Measure single-head effective learning share eta_turn on real HalfCheetah rows (50093) under u_q=4, lr=3e-4, B=256."""
    data = torch.load("/var/tmp/oab/neon/one_life_sobolev_v2/frozen_actor_4lives_cache.pt", map_location="cpu", weights_only=False)["data"]
    # Take 50 episodes (50k rows) of life 0..3
    S = data["S"][:, :50].to(DEV).reshape(4, 50000, O)
    A_ = data["A"][:, :50].to(DEV).reshape(4, 50000, A)
    R = data["R"][:, :50].to(DEV).reshape(4, 50000)
    sm, ss = S.mean(1, keepdim=True), S.std(1, keepdim=True).clamp(min=1e-4)
    X = torch.cat((((S - sm) / ss).clamp(-10, 10), A_), -1).contiguous()

    lay = FlatLayout(O + A, (W, W, W), 1)
    m = BatchMLP(4, O + A, (W, W, W), 1, [101, 102, 103, 104], zero_last=True, device=DEV)
    P = lay.pack_from_batch_mlp(m).detach().clone().requires_grad_(True)
    m1, m2, pw = torch.zeros_like(P), torch.zeros_like(P), torch.ones(2, device=DEV)
    gen = torch.Generator(device=DEV).manual_seed(177)
    li = torch.arange(4, device=DEV)[:, None]

    # 1. Warm up on R for 2,000 updates (500 turns) so Adam m2 is in steady state
    for _ in range(2000):
        ix = torch.randint(0, 50000, (4, B), generator=gen, device=DEV)
        pr = mlp_fwd_only(*lay.unpack(P), X[li, ix]).squeeze(-1)
        (g,) = torch.autograd.grad(0.5 * (pr - R[li, ix]).square().mean(1).sum(), (P,))
        with torch.no_grad():
            pw[0].mul_(0.9); pw[1].mul_(0.999)
            adam_flat_1(P, g, m1, m2, 1.0 / (1.0 - pw[0]), torch.rsqrt(1.0 - pw[1]), 3e-4, 10.0)

    # 2. Inject BOTH a state-dependent shift (+1.0 * tanh(s_0)) AND a constant shift (+1.0) into target!
    #    State-dependent shift is the realistic actor-drift case (cannot be absorbed by final bias alone!).
    with torch.no_grad():
        base_pred = mlp_fwd_only(*lay.unpack(P), X[:, :4000]).squeeze(-1)
    shift_fn = torch.tanh(X[:, :, 0])  # state-dependent unit-scale shift (RMS ~ 0.65)
    Y_new = R + shift_fn
    init_err = shift_fn[:, :4000].square().mean(1).sqrt()

    print("\n=== EMPIRICAL SINGLE-HEAD TRACKING SHARE eta_turn (u_q=4, lr=3e-4, B=256, 50k real rows) ===", flush=True)
    tau_turns = None
    for turn in range(1, 201):
        for _ in range(4):
            ix = torch.randint(0, 50000, (4, B), generator=gen, device=DEV)
            pr = mlp_fwd_only(*lay.unpack(P), X[li, ix]).squeeze(-1)
            (g,) = torch.autograd.grad(0.5 * (pr - Y_new[li, ix]).square().mean(1).sum(), (P,))
            with torch.no_grad():
                pw[0].mul_(0.9); pw[1].mul_(0.999)
                adam_flat_1(P, g, m1, m2, 1.0 / (1.0 - pw[0]), torch.rsqrt(1.0 - pw[1]), 3e-4, 10.0)
        if turn in (5, 10, 20, 30, 50, 75, 100, 150, 200):
            with torch.no_grad():
                cur_pred = mlp_fwd_only(*lay.unpack(P), X[:, :4000]).squeeze(-1)
                rem = ((cur_pred - base_pred) - shift_fn[:, :4000]).square().mean(1).sqrt() / init_err
                med_rem = float(rem.median().item())
            print(f"  turn {turn:3d} ({4*turn:3d} upds): remaining shift fraction = {[round(float(x), 3) for x in rem]} (med {med_rem:.3f})", flush=True)
            if tau_turns is None and med_rem <= math.exp(-1.0):
                tau_turns = turn
    if tau_turns is not None:
        eta_t = 1.0 / float(tau_turns)
        print(f"  -> Measured 1/e relaxation tau_opt ≈ {tau_turns} turns (eta_turn ≈ {eta_t:.3f})", flush=True)
        for alpha_t in (0.04, 0.10, 0.20, 0.50, 1.00):
            age30 = 30.0 * (1.0 - eta_t) / eta_t + 29.0 / alpha_t
            print(f"     H=30, alpha_turn={alpha_t:.2f} (copy lag {29/alpha_t:6.0f}t) -> lowest-head mean age = {age30:6.0f} turns ({age30/1000:.2f} ep)", flush=True)


def main():
    import math as _m
    globals()["math"] = _m
    configure_runtime()
    print("=== GPU TURN-TIME PROFILE: Plain (Dh=8) + Direct-Q (Dh=8 x H) ===", flush=True)
    for H, m_next, bf16 in (
        (30, 1, False),
        (30, 2, False),
        (30, 8, False),
        (30, 1, True),
        (30, 2, True),
        (30, 8, True),
        (100, 2, True),
    ):
        bench_direct_q(H, m_next, bf16)
    measure_eta_turn()


if __name__ == "__main__":
    main()
