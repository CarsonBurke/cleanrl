"""Fast 30s per-component GPU profile + separate-tensor BF16/TF32 speedup + empirical eta_turn measurement (Lead 37cb8fd2, ee34c5c2).

Measures on RTX 5090:
  1. Per-component breakdown of H=30, M=1, Dh=8 (Plain + Direct-Q) so we know exact ms in Plain, Q target fwd,
     Q fwd+bwd, Q Adam, and Actor step.
  2. Separate-tensor Q parameters (zero 133MB FlatLayout concat/scatter copy per backward!) + persistent BF16
     target weights (updated once/turn) across u_q_dq in {1, 2, 4} (Plain always stays at u_q=4!).
  3. Empirical single-head tracking share eta_turn on 50k real HalfCheetah rows (50093) for (u_q_dq, lr) in
     {(4, 3e-4), (2, 3e-4), (1, 3e-4), (1, 6e-4)}, printing Astra's exact Item 177 lowest-head mean age
     Age_29 = 30*(1 - eta_turn)/eta_turn + 29/alpha_turn alongside Item 171 drift (1 ep = 1,000t).

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/profile_direct_q_v2.py
"""
import math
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
O, A, W, AW, B, Dh, H = 17, 6, 256, 128, 256, 8, 30
Dq = Dh * H


def make_sep_q_tensors(D_tot: int, dtype=torch.float32):
    """14 separate contiguous tensors (W0..W3, b0..b3, lw0..lw2, lb0..lb2) -- ZERO FlatLayout concat in backward!"""
    dims = (O + A, W, W, W, 1)
    Ws = [(torch.randn(D_tot, dims[l], dims[l + 1], device=DEV, dtype=dtype) * 0.05).requires_grad_(True) for l in range(4)]
    bs = [torch.zeros(D_tot, 1, dims[l + 1], device=DEV, dtype=dtype, requires_grad=True) for l in range(4)]
    lws = [torch.ones(D_tot, 1, W, device=DEV, dtype=dtype, requires_grad=True) for _ in range(3)]
    lbs = [torch.zeros(D_tot, 1, W, device=DEV, dtype=dtype, requires_grad=True) for _ in range(3)]
    return Ws, bs, lws, lbs


def fwd_sep(Ws, bs, lws, lbs, x: torch.Tensor, use_bf16: bool) -> torch.Tensor:
    h = x
    if use_bf16:
        for l in range(3):
            u = torch.bmm(h.to(torch.bfloat16), Ws[l].to(torch.bfloat16)).float() + bs[l]
            xc = u - u.mean(dim=-1, keepdim=True)
            inv = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
            g = (xc * inv) * lws[l] + lbs[l]
            h = g * torch.sigmoid(g)
        return torch.bmm(h.to(torch.bfloat16), Ws[3].to(torch.bfloat16)).float() + bs[3]
    for l in range(3):
        u = torch.bmm(h, Ws[l]) + bs[l]
        xc = u - u.mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
        g = (xc * inv) * lws[l] + lbs[l]
        h = g * torch.sigmoid(g)
    return torch.bmm(h, Ws[3]) + bs[3]


def fwd_targ_bf16(Ws_bf, bs, lws, lbs, x: torch.Tensor) -> torch.Tensor:
    """Persistent BF16 target weights -> ZERO weight cast during target forward!"""
    h = x.to(torch.bfloat16)
    for l in range(3):
        u = torch.bmm(h, Ws_bf[l]).float() + bs[l]
        xc = u - u.mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
        g = (xc * inv) * lws[l] + lbs[l]
        h = (g * torch.sigmoid(g)).to(torch.bfloat16)
    return torch.bmm(h, Ws_bf[3]).float() + bs[3]


def bench_sep_tensors(use_bf16: bool, u_q_dq: int, n_iters: int = 250):
    """Benchmark Plain (u_q=4) + Separate-Tensor Direct-Q (H=30, M=1, independent per-reach draws, u_q_dq)."""
    torch.cuda.empty_cache()
    Ws, bs, lws, lbs = make_sep_q_tensors(Dq)
    params = [*Ws, *bs, *lws, *lbs]
    m1s = [torch.zeros_like(p) for p in params]
    m2s = [torch.zeros_like(p) for p in params]
    tWs = [p.detach().clone() for p in Ws]
    tbs = [p.detach().clone() for p in bs]
    tlws = [p.detach().clone() for p in lws]
    tlbs = [p.detach().clone() for p in lbs]
    tWs_bf = [w.to(torch.bfloat16) for w in tWs]
    # Slice views for reaches 0..H-2 (Dh*(H-1) lanes) updated once per turn in tail_step
    tWs_sub = [w.view(Dh, H, *w.shape[1:])[:, : H - 1].reshape(Dh * (H - 1), *w.shape[1:]).contiguous() for w in (tWs_bf if use_bf16 else tWs)]
    tbs_sub = [b.view(Dh, H, *b.shape[1:])[:, : H - 1].reshape(Dh * (H - 1), *b.shape[1:]).contiguous() for b in tbs]
    tlws_sub = [lw.view(Dh, H, *lw.shape[1:])[:, : H - 1].reshape(Dh * (H - 1), *lw.shape[1:]).contiguous() for lw in tlws]
    tlbs_sub = [lb.view(Dh, H, *lb.shape[1:])[:, : H - 1].reshape(Dh * (H - 1), *lb.shape[1:]).contiguous() for lb in tlbs]
    # Top-reach Q_H views (Dh=8 lanes) for actor step
    qH_W = [w.view(Dh, H, *w.shape[1:])[:, H - 1].contiguous() for w in tWs]
    qH_b = [b.view(Dh, H, *b.shape[1:])[:, H - 1].contiguous() for b in tbs]
    qH_lw = [lw.view(Dh, H, *lw.shape[1:])[:, H - 1].contiguous() for lw in tlws]
    qH_lb = [lb.view(Dh, H, *lb.shape[1:])[:, H - 1].contiguous() for lb in tlbs]

    body_lay = FlatLayout(O + A, (W, W, W), O + 1)
    v_lay = FlatLayout(O + 1, (W, W, W), 1)
    a_lay = FlatLayout(O + 1, (W, W, W), A)
    act_lay = FlatLayout(O, (AW, AW), A)

    body_P = (torch.randn(Dh, body_lay.total, device=DEV) * 0.02).requires_grad_(True)
    bm1, bm2 = torch.zeros_like(body_P), torch.zeros_like(body_P)
    cv_P = (torch.randn(Dh, v_lay.total, device=DEV) * 0.02).requires_grad_(True)
    ca_P = (torch.randn(Dh, a_lay.total, device=DEV) * 0.02).requires_grad_(True)
    cvm1, cvm2, cam1, cam2 = torch.zeros_like(cv_P), torch.zeros_like(cv_P), torch.zeros_like(ca_P), torch.zeros_like(ca_P)
    act_P = torch.randn(2 * Dh, act_lay.total, device=DEV) * 0.02
    sc_P = act_P.clone().requires_grad_(True)
    scm1, scm2 = torch.zeros_like(sc_P), torch.zeros_like(sc_P)
    pow_p, pow_q, pow_a = torch.ones(2, device=DEV), torch.ones(2, device=DEV), torch.ones(2, device=DEV)

    N_buf = 20000
    life_s = torch.randn(2 * Dh, N_buf, O, device=DEV)
    life_a = torch.randn(2 * Dh, N_buf, A, device=DEV).clamp(-1, 1)
    life_sn = torch.randn(2 * Dh, N_buf, O, device=DEV)
    life_r = torch.randn(2 * Dh, N_buf, device=DEV)
    idx_p = torch.randint(0, N_buf, (4, Dh, B), device=DEV)
    idx_q = torch.randint(0, N_buf, (u_q_dq, Dh, H, B), device=DEV)
    idx_a = torch.randint(0, N_buf, (2, 2 * Dh, B), device=DEV)
    z_nx = torch.randn(u_q_dq, Dh, H - 1, B, A, device=DEV)
    e_act = torch.randn(2, 2 * Dh, B, A, device=DEV) * 0.1
    l_p = torch.arange(Dh, device=DEV)[:, None]
    l_q3 = torch.arange(Dh, 2 * Dh, device=DEV)[:, None, None]

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def plain_q_step(ix_p):
        pow_p[0].mul_(0.9); pow_p[1].mul_(0.999)
        b1i, b2is = 1.0 / (1.0 - pow_p[0]), torch.rsqrt(1.0 - pow_p[1])
        sp, ap, snp, rp = life_s[l_p, ix_p], life_a[l_p, ix_p], life_sn[l_p, ix_p], life_r[l_p, ix_p]
        bp = mlp_fwd_only(*body_lay.unpack(body_P), torch.cat((sp, ap), -1))
        (gb,) = torch.autograd.grad(0.5 * (bp - torch.cat((snp - sp, rp.unsqueeze(-1)), -1)).square().mean((1, 2)).sum(), (body_P,))
        with torch.no_grad():
            adam_flat_1(body_P, gb, bm1, bm2, b1i, b2is, 3e-4, 0.5)
            hf = torch.full((Dh, B, 1), 0.5, device=DEV)
            vn = 500.0 * mlp_fwd_only(*v_lay.unpack(cv_P.detach()), torch.cat((snp, hf), -1)).squeeze(-1)
            dap = ap - mlp_fwd_only(*act_lay.unpack(act_P[:Dh]), sp).clamp(-1, 1)
        xc = torch.cat((sp, hf), -1)
        pc = 500.0 * (mlp_fwd_only(*v_lay.unpack(cv_P), xc).squeeze(-1) + (mlp_fwd_only(*a_lay.unpack(ca_P), xc) * dap).sum(-1))
        gv, ga = torch.autograd.grad(0.5 * (pc - (rp + vn)).square().mean(1).sum(), (cv_P, ca_P))
        with torch.no_grad():
            adam_flat_1(cv_P, gv, cvm1, cvm2, b1i, b2is, 3e-4, 10.0)
            adam_flat_1(ca_P, ga, cam1, cam2, b1i, b2is, 3e-4, 10.0)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def dq_q_step(ix_q, zn):
        pow_q[0].mul_(0.9); pow_q[1].mul_(0.999)
        b1i, b2is = 1.0 / (1.0 - pow_q[0]), torch.rsqrt(1.0 - pow_q[1])
        sq = life_s[l_q3, ix_q]
        aq = life_a[l_q3, ix_q]
        snq = life_sn[l_q3, ix_q[:, 1:]]
        rq = life_r[l_q3, ix_q]
        with torch.no_grad():
            mu_n = mlp_fwd_only(*act_lay.unpack(act_P[Dh:]), snq.reshape(Dh, (H - 1) * B, O)).clamp(-1, 1).view(Dh, H - 1, B, A)
            an = (mu_n + 0.1 * zn).clamp(-1, 1)
            xn_q = torch.cat((snq, an), -1).reshape(Dh * (H - 1), B, O + A)
            if use_bf16:
                qn = fwd_targ_bf16(tWs_sub, tbs_sub, tlws_sub, tlbs_sub, xn_q).view(Dh, H - 1, B)
            else:
                qn = fwd_sep(tWs_sub, tbs_sub, tlws_sub, tlbs_sub, xn_q, False).view(Dh, H - 1, B)
            yq = (rq + torch.cat((torch.zeros(Dh, 1, B, device=DEV), qn), dim=1)).reshape(Dq, B)
        xq = torch.cat((sq, aq), -1).reshape(Dq, B, O + A)
        pq = fwd_sep(Ws, bs, lws, lbs, xq, use_bf16).squeeze(-1)
        gs = torch.autograd.grad(0.5 * (pq - yq).square().mean(1).sum(), params)
        with torch.no_grad():
            sq_n = torch.zeros(Dq, device=DEV)
            for g in gs:
                sq_n.add_(g.square().sum(dim=(1, 2)))
            sc = (10.0 / (sq_n.sqrt() + 1e-8)).clamp(max=1.0)[:, None, None]
            step_lr = 3e-4 * b1i
            for p, g, m1, m2 in zip(params, gs, m1s, m2s):
                gc = g * sc
                m1.lerp_(gc, 0.1)
                m2.lerp_(gc * gc, 0.001)
                p.sub_(step_lr * m1 / (m2.sqrt() * b2is + 1e-8))

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def actor_step(ix_all, ea):
        pow_a[0].mul_(0.9); pow_a[1].mul_(0.999)
        b1i, b2is = 1.0 / (1.0 - pow_a[0]), torch.rsqrt(1.0 - pow_a[1])
        s_a = life_s[torch.arange(2 * Dh, device=DEV)[:, None], ix_all]
        with torch.no_grad():
            m_a = mlp_fwd_only(*act_lay.unpack(act_P), s_a).clamp(-1, 1)
            u_raw = m_a + ea
            u_cl = u_raw.clamp(-1, 1)
            yb = mlp_fwd_only(*body_lay.unpack(body_P.detach()), torch.cat((s_a[:Dh], u_cl[:Dh]), -1))
            sl = (s_a[:Dh] + yb[:, :, :O]).clamp(-10, 10)
            hf = torch.full((Dh, B, 1), 0.5, device=DEV)
            _, dv = mlp_fwd_and_bwd_input(*v_lay.unpack(cv_P.detach()), torch.cat((sl, hf), -1), torch.full((Dh, B, 1), 500.0, device=DEV))
            _, db = mlp_fwd_and_bwd_input(*body_lay.unpack(body_P.detach()), torch.cat((s_a[:Dh], u_cl[:Dh]), -1), torch.cat((dv[:, :, :O], torch.ones(Dh, B, 1, device=DEV)), -1))
            gp = db[:, :, O:] * (u_raw[:Dh].abs() < 1.0).float()
            _, dq = mlp_fwd_and_bwd_input(qH_W, qH_b, qH_lw, qH_lb, torch.cat((s_a[Dh:], u_cl[Dh:]), -1), torch.ones(Dh, B, 1, device=DEV))
            gq_a = dq[:, :, O:] * (u_raw[Dh:].abs() < 1.0).float()
            g_a = torch.cat((gp, gq_a), dim=0)
        sc = Box.apply(mlp_fwd_only(*act_lay.unpack(sc_P), s_a))
        d_a = sc - m_a
        (gsc,) = torch.autograd.grad((0.5 * d_a.square() - 0.1 * g_a * d_a).sum(-1).mean(1).sum(), (sc_P,))
        with torch.no_grad():
            adam_flat_1(sc_P, gsc, scm1, scm2, b1i, b2is, 3e-4, 0.5)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def tail_step():
        with torch.no_grad():
            for p, tp in zip(params, [*tWs, *tbs, *tlws, *tlbs]):
                tp.lerp_(p.detach(), 0.10)
            for l in range(4):
                if use_bf16:
                    tWs_bf[l].copy_(tWs[l].to(torch.bfloat16))
                    tWs_sub[l].copy_(tWs_bf[l].view(Dh, H, *tWs[l].shape[1:])[:, : H - 1].reshape(Dh * (H - 1), *tWs[l].shape[1:]))
                else:
                    tWs_sub[l].copy_(tWs[l].view(Dh, H, *tWs[l].shape[1:])[:, : H - 1].reshape(Dh * (H - 1), *tWs[l].shape[1:]))
                tbs_sub[l].copy_(tbs[l].view(Dh, H, *tbs[l].shape[1:])[:, : H - 1].reshape(Dh * (H - 1), *tbs[l].shape[1:]))
                qH_W[l].copy_(tWs[l].view(Dh, H, *tWs[l].shape[1:])[:, H - 1])
                qH_b[l].copy_(tbs[l].view(Dh, H, *tbs[l].shape[1:])[:, H - 1])
            for l in range(3):
                tlws_sub[l].copy_(tlws[l].view(Dh, H, *tlws[l].shape[1:])[:, : H - 1].reshape(Dh * (H - 1), *tlws[l].shape[1:]))
                tlbs_sub[l].copy_(tlbs[l].view(Dh, H, *tlbs[l].shape[1:])[:, : H - 1].reshape(Dh * (H - 1), *tlbs[l].shape[1:]))
                qH_lw[l].copy_(tlws[l].view(Dh, H, *tlws[l].shape[1:])[:, H - 1])
                qH_lb[l].copy_(tlbs[l].view(Dh, H, *tlbs[l].shape[1:])[:, H - 1])
            act_P.lerp_(sc_P.detach(), 0.01)

    def turn():
        for u in range(4):
            plain_q_step(idx_p[u])
        for u in range(u_q_dq):
            dq_q_step(idx_q[u], z_nx[u])
        for u in range(2):
            actor_step(idx_a[u], e_act[u])
        tail_step()

    state = [*params, *m1s, *m2s, *tWs, *tbs, *tlws, *tlbs, *tWs_bf, *tWs_sub, *tbs_sub, *tlws_sub, *tlbs_sub,
             *qH_W, *qH_b, *qH_lw, *qH_lb, body_P, bm1, bm2, cv_P, ca_P, cvm1, cvm2, cam1, cam2, act_P, sc_P, scm1, scm2, pow_p, pow_q, pow_a]
    g_turn = capture_steps([turn], optimizers=[], state_tensors=state, warmup=3)[0]

    # Also capture individual sub-phases for exact attribution on u_q_dq == 1!
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        g_turn.replay()
    torch.cuda.synchronize()
    ms = 1000.0 * (time.perf_counter() - t0) / n_iters
    vram_gb = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"  [SEP-TENSOR] H=30 M=1 {'BF16' if use_bf16 else 'TF32'} u_q_dq={u_q_dq} (plain u_q=4): {ms:5.2f} ms/turn "
        f"-> 100k turns = {ms * 100.0 / 60.0:5.2f} min ({1000.0 / ms:5.0f} t/s/life) | peak {vram_gb:.2f} GB",
        flush=True,
    )
    if u_q_dq == 1 and use_bf16:
        for lbl, fn in (
            ("plain_q x4", lambda: [plain_q_step(idx_p[u]) for u in range(4)]),
            ("dq_q    x1", lambda: dq_q_step(idx_q[0], z_nx[0])),
            ("actor   x2", lambda: [actor_step(idx_a[u], e_act[u]) for u in range(2)]),
            ("tail    x1", tail_step),
        ):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for _ in range(100):
                fn()
            torch.cuda.synchronize()
            print(f"    breakdown {lbl}: {1000.0*(time.perf_counter()-ts)/100:.2f} ms/turn (eager-replay)", flush=True)


def measure_eta_grid():
    """Measure exact single-head tracking share eta_turn across (u_q_dq, lr) on 50k real HalfCheetah rows."""
    data = torch.load("/var/tmp/oab/neon/one_life_sobolev_v2/frozen_actor_4lives_cache.pt", map_location="cpu", weights_only=False)["data"]
    S = data["S"][:, :50].to(DEV).reshape(4, 50000, O)
    A_ = data["A"][:, :50].to(DEV).reshape(4, 50000, A)
    R = data["R"][:, :50].to(DEV).reshape(4, 50000)
    sm, ss = S.mean(1, keepdim=True), S.std(1, keepdim=True).clamp(min=1e-4)
    X = torch.cat((((S - sm) / ss).clamp(-10, 10), A_), -1).contiguous()
    lay = FlatLayout(O + A, (W, W, W), 1)
    li = torch.arange(4, device=DEV)[:, None]

    print("\n=== EMPIRICAL SINGLE-HEAD LEARNING SHARE eta_turn (50k real rows, state-dependent target shift tanh(s0)) ===", flush=True)
    for u_q_dq, lr in ((4, 3e-4), (2, 3e-4), (1, 3e-4), (1, 6e-4), (2, 6e-4)):
        m = BatchMLP(4, O + A, (W, W, W), 1, [101, 102, 103, 104], zero_last=True, device=DEV)
        P = lay.pack_from_batch_mlp(m).detach().clone().requires_grad_(True)
        m1, m2, pw = torch.zeros_like(P), torch.zeros_like(P), torch.ones(2, device=DEV)
        gen = torch.Generator(device=DEV).manual_seed(177)
        for _ in range(1500):
            ix = torch.randint(0, 50000, (4, B), generator=gen, device=DEV)
            pr = mlp_fwd_only(*lay.unpack(P), X[li, ix]).squeeze(-1)
            (g,) = torch.autograd.grad(0.5 * (pr - R[li, ix]).square().mean(1).sum(), (P,))
            with torch.no_grad():
                pw[0].mul_(0.9); pw[1].mul_(0.999)
                adam_flat_1(P, g, m1, m2, 1.0 / (1.0 - pw[0]), torch.rsqrt(1.0 - pw[1]), lr, 10.0)
        with torch.no_grad():
            base_pred = mlp_fwd_only(*lay.unpack(P), X[:, :4000]).squeeze(-1)
        shift_fn = torch.tanh(X[:, :, 0])
        Y_new = R + shift_fn
        init_err = shift_fn[:, :4000].square().mean(1).sqrt()
        tau_t = None
        rems = {}
        for turn in range(1, 201):
            for _ in range(u_q_dq):
                ix = torch.randint(0, 50000, (4, B), generator=gen, device=DEV)
                pr = mlp_fwd_only(*lay.unpack(P), X[li, ix]).squeeze(-1)
                (g,) = torch.autograd.grad(0.5 * (pr - Y_new[li, ix]).square().mean(1).sum(), (P,))
                with torch.no_grad():
                    pw[0].mul_(0.9); pw[1].mul_(0.999)
                    adam_flat_1(P, g, m1, m2, 1.0 / (1.0 - pw[0]), torch.rsqrt(1.0 - pw[1]), lr, 10.0)
            if turn in (5, 10, 20, 40, 80, 150, 200) or tau_t is None:
                with torch.no_grad():
                    cur = mlp_fwd_only(*lay.unpack(P), X[:, :4000]).squeeze(-1)
                    med_r = float((((cur - base_pred) - shift_fn[:, :4000]).square().mean(1).sqrt() / init_err).median().item())
                if turn in (10, 20, 40, 80, 150):
                    rems[turn] = round(med_r, 3)
                if tau_t is None and med_r <= math.exp(-1.0):
                    tau_t = turn
        eta_t = 1.0 / float(tau_t) if tau_t else 0.005
        head_age = 30.0 * (1.0 - eta_t) / eta_t
        print(
            f"  u_q_dq={u_q_dq} lr={lr:.0e}: rem={rems} -> tau_1/e={tau_t}t (eta={eta_t:.3f}, head_age={head_age:5.0f}t) | "
            f"total Age_29: a=0.05->{head_age+580:.0f}t, a=0.10->{head_age+290:.0f}t, a=0.20->{head_age+145:.0f}t, a=0.50->{head_age+58:.0f}t",
            flush=True,
        )


def main():
    configure_runtime()
    print("=== SEPARATE-TENSOR GPU TURN-TIME PROFILE (H=30, M=1, Dh=8 Plain + Dh=8 Direct-Q) ===", flush=True)
    for bf16, u_q_dq in ((False, 4), (True, 4), (False, 2), (True, 2), (False, 1), (True, 1)):
        bench_sep_tensors(bf16, u_q_dq)
    measure_eta_grid()


if __name__ == "__main__":
    main()
