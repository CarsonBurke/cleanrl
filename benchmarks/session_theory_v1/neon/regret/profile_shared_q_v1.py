"""Profile & live-regime constant-LR sanity check for ONE shared Q(s, a, h) live agent (Lead 064e1f7a).

Part A (Offline live-regime check on slow_copy_from_new_v1 REP=1 rows, H=30, alpha=0.1 = 1 - beta_1):
  slow_copy_from_new_v1 used cosine lr (6e-4 -> 3e-5) + 25% tail weight averaging. A live agent runs
  constant lr and reads the target copy C directly (no cosine decay, no end-of-life Polyak average).
  Tests constant lr=3e-4 vs 1e-4, B=256 vs B=512, grading C (alpha=0.1), P (live), and slow EMA (0.002)
  at U = 10,000, 20,000, and 37,200 updates against 50136's fresh k=30 truth.

Part B (Live CUDA-graph turn-time profile for Dh=8 lives: ONE shared 3x256 Q(s,a,h) + u_act=2 actor + env):
  Measures GPU graph ms/turn, real 8-env MuJoCo step ms/turn, projected 100k-turn minutes, and peak VRAM
  across (u_q, B) in [(4,256), (6,256), (8,256), (12,256), (4,512), (8,512)].

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/profile_shared_q_v1.py
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch._dynamo

torch._dynamo.config.trace_autograd_ops = True

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v1 import BatchMLP, Box  # noqa: E402
from cleanrl.one_life_sobolev_v2 import FlatLayout, adam_flat_1, mlp_fwd_and_bwd_input, mlp_fwd_only  # noqa: E402
from cleanrl.shared.graph_step import capture_steps  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
import mid_reach_critic_v1 as mr  # noqa: E402
import one_step_miss_v1 as miss  # noqa: E402

fa, DEV, L = mr.fa, mr.DEV, mr.L
E, H, T_TR = 50, 30, 971
MAX_GN = 10.0
LAY_SHR = FlatLayout(fa.O_DIM + 3 + fa.A_DIM, (fa.W_DIM,) * 3, 1)


def run_part_a():
    print("=== PART A: LIVE-REGIME CONSTANT-LR CHECK (slow_copy_from_new REP=1 rows, H=30) ===", flush=True)
    t0 = time.time()
    live, act = miss.live, miss.live["act_lay"]
    P1 = live["act_P"].detach()
    P0 = torch.load(f"{fa.CKPT_DIR}/ckpt_ep049.pt", map_location=DEV, weights_only=False)["act_P"][list(fa.LIVES_IDX)].to(DEV).float()
    place = torch.arange(1, E + 1, device=DEV) / E
    f = torch.cat((place, torch.ones(E, device=DEV)))
    PA = (P0[:, None] + f[None, :, None] * (P1 - P0)[:, None]).reshape(L * 2 * E, -1).contiguous()
    n_env = L * 2 * E
    env = fa.make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=4)
    obs = env.reset(seed=[172000 + 1000 * 1 + i for i in range(n_env)])[0]
    gen = torch.Generator(device=DEV).manual_seed(172 + 1000 * 1)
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

    N_ROW = E * T_TR
    X_2 = torch.cat((
        torch.cat((NS[:, :E, :T_TR], A[:, :E, :T_TR]), -1).reshape(L, N_ROW, -1),
        torch.cat((NS[:, E:, :T_TR], A[:, E:, :T_TR]), -1).reshape(L, N_ROW, -1),
    ), dim=0).contiguous()
    NS_nx2 = torch.cat((
        NS[:, :E, 1 : T_TR + 1].reshape(L, N_ROW, fa.O_DIM),
        NS[:, E:, 1 : T_TR + 1].reshape(L, N_ROW, fa.O_DIM),
    ), dim=0).contiguous()
    MU_nx2 = torch.cat((
        NOW[:, :E, 1 : T_TR + 1].reshape(L, N_ROW, fa.A_DIM),
        NOW[:, E:, 1 : T_TR + 1].reshape(L, N_ROW, fa.A_DIM),
    ), dim=0).contiguous()
    R_2 = torch.cat((
        R[:, :E, :T_TR].reshape(L, N_ROW),
        R[:, E:, :T_TR].reshape(L, N_ROW),
    ), dim=0).contiguous()

    # Load fresh k=30 truth & 200 grading eps (same as slow_copy_from_new_v1)
    theta = P1.clone().requires_grad_(True)
    mean_act = lambda s: fa.mlp_fwd_only(*act.unpack(theta), miss.norm(s)).clamp(-1, 1)
    blay = fa.LAY_BODY.unpack(torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=DEV, weights_only=False)["body_fresh"].to(DEV))
    fr = torch.load(f"{fa.SAVE_ROOT}/fresh_k100_ruler_v1.pt", map_location="cpu", weights_only=False, mmap=True)
    T_fresh = fr["blk_truth_va"][:, 1].double().mean(0)
    data = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]
    ip = lambda u, v: 0.5 * ((u[0] * v[1]).sum(-1) + (u[1] * v[0]).sum(-1))
    full = lambda u, v: (u.mean(0) * v.mean(0)).sum(-1)

    # Precompute 1-turn body anchor gradient G_body once
    G_body = torch.zeros(2, L, theta.shape[1], dtype=torch.float64)
    for b in range(8):
        S_e, A_e = (data[k][:, 100 + 25 * b : 125 + 25 * b].to(DEV) for k in "SA")
        s = S_e[:, :, :900].reshape(L, -1, 17)
        a = A_e[:, :, :900].reshape(L, -1, 6)
        mu = mean_act(s)
        with torch.no_grad():
            sc = mr.clipped_gauss_rb_score(a, mu, fa.SIG)
            rb = (fa.mlp_fwd_only(*blay, torch.cat((miss.norm(s), a), -1)) * live["ys"] + live["ym"])[..., 17]
            rb = rb - rb.mean(1, keepdim=True)
        G_body[b % 2] += torch.autograd.grad((mu * sc * rb[..., None]).sum(), theta)[0].detach().double().cpu() / (4 * s.shape[1])

    g, h_ref = T_fresh, G_body
    gg, gh, hh = ip(g, g), full(g, h_ref), ip(h_ref, h_ref)
    dgdg = (gg - 2 * gh + hh).clamp(min=1e-9)

    def value(P, ns, h, a):
        x = torch.cat((ns, mr.feat_h(h.float().unsqueeze(-1), float(H)), a), -1)
        return mlp_fwd_only(*LAY_SHR.unpack(P), x).squeeze(-1)

    def grade_pair(P_8):
        tops = [P_8[:L].contiguous(), P_8[L:].contiguous()]
        G = torch.zeros(2, 2, L, theta.shape[1], dtype=torch.float64)
        for b in range(8):
            S_e, A_e = (data[k][:, 100 + 25 * b : 125 + 25 * b].to(DEV) for k in "SA")
            s = S_e[:, :, :900].reshape(L, -1, 17)
            a = A_e[:, :, :900].reshape(L, -1, 6)
            ns = miss.norm(s).clamp(-10, 10)
            mu = mean_act(s)
            with torch.no_grad():
                sc = mr.clipped_gauss_rb_score(a, mu, fa.SIG)
                hh30 = torch.full(ns.shape[:2], H, device=DEV)
                claims = [value(u, ns, hh30, a) - value(u, ns, hh30, mu) for u in tops]
                claims = [v - v.mean(1, keepdim=True) for v in claims]
            for j, v in enumerate(claims):
                G[j, b % 2] += torch.autograd.grad((mu * sc * v[..., None]).sum(), theta, retain_graph=(j == 0))[0].detach().double().cpu() / (4 * s.shape[1])
        out = []
        for j in range(2):
            x = G[j]
            c = full(g, x) / (gg.clamp(min=1e-9) * ip(x, x).clamp(min=1e-9)).sqrt()
            m = (2 * (full(g, x) - gh - ip(h_ref, x) + hh) - ip(x - h_ref, x - h_ref)) / dgdg
            out.append((float(c.mean()), float(m.mean()), [round(float(z), 2) for z in c.tolist()]))
        return out  # [(old_cos, old_mends, old_list), (fresh_cos, fresh_mends, fresh_list)]

    D = 2 * L
    ds_idx = torch.arange(D, device=DEV)[:, None]

    def run_arm(name, lr_val, B, a_copy, beta1):
        @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        def step(P, C, E_sl, m1, m2, pw, ix, h, z):
            x = X_2[ds_idx, ix]
            with torch.no_grad():
                a_n = (MU_nx2[ds_idx, ix] + fa.SIG * z).clamp(-1.0, 1.0)
                q = value(C, NS_nx2[ds_idx, ix], h - 1, a_n)
                y = R_2[ds_idx, ix] + (h > 1).float() * q
            loss = 0.5 * (value(P, x[..., : fa.O_DIM], h, x[..., fa.O_DIM :]) - y).square().mean(dim=1).sum()
            (gr,) = torch.autograd.grad(loss, (P,))
            with torch.no_grad():
                gr = gr * (MAX_GN / (gr.norm(dim=-1, keepdim=True) + 1e-8)).clamp(max=1.0)
                pw[0].mul_(beta1); pw[1].mul_(0.999)
                m1.lerp_(gr, 1.0 - beta1); m2.lerp_(gr * gr, 0.001)
                P.sub_(lr_val / (1.0 - pw[0]) * m1 / ((m2 / (1.0 - pw[1])).sqrt() + 1e-8))
                C.lerp_(P, a_copy)
                E_sl.lerp_(P, 0.002)

        _, P = fa.make_flat_mlp_params(D, fa.O_DIM + 3 + fa.A_DIM, (fa.W_DIM,) * 3, 1, [701000 + i for i in range(D)])
        P = P.detach().clone()
        lw, lb = LAY_SHR.unpack(P)[0][-1], LAY_SHR.unpack(P)[1][-1]
        lw.zero_(); lb.zero_()
        C = P.clone()
        E_sl = P.clone()
        P.requires_grad_(True)
        m1, m2 = torch.zeros_like(P), torch.zeros_like(P)
        pw = torch.ones(2, device=DEV)
        gen_u = torch.Generator(device=DEV).manual_seed(17800)
        t_a = time.time()
        for st in range(1, 37201):
            ix = torch.randint(0, N_ROW, (D, B), generator=gen_u, device=DEV)
            h = torch.randint(1, H + 1, (D, B), generator=gen_u, device=DEV)
            z = torch.randn(D, B, fa.A_DIM, generator=gen_u, device=DEV)
            step(P, C, E_sl, m1, m2, pw, ix, h, z)
            if st in (10000, 20000, 37200):
                torch.cuda.synchronize()
                rC = grade_pair(C.detach())
                rP = grade_pair(P.detach()) if st == 37200 else None
                rE = grade_pair(E_sl.detach()) if st == 37200 else None
                msg = f"  {name:18s} U={st:5d} ({time.time()-t_a:4.1f}s) | C: old={rC[0][0]:+.3f}/{rC[0][1]:+.3f} fresh={rC[1][0]:+.3f}/{rC[1][1]:+.3f}"
                if rP is not None:
                    msg += f" | P: {rP[0][0]:+.3f}/{rP[1][0]:+.3f} | EMA002: {rE[0][0]:+.3f}/{rE[1][0]:+.3f}"
                print(msg, flush=True)

    run_arm("const_3e4_B256", 3e-4, 256, 0.1, 0.9)
    run_arm("const_1e4_B256", 1e-4, 256, 0.1, 0.9)
    run_arm("const_3e4_B512", 3e-4, 512, 0.1, 0.9)
    run_arm("const_3e4_B256_b0", 3e-4, 256, 1.0, 0.0)
    print(f"Part A finished in {time.time() - t0:.1f}s\n", flush=True)


def run_part_b():
    print("=== PART B: LIVE CUDA-GRAPH TURN-TIME PROFILE (Dh=8, ONE shared 3x256 Q(s,a,h) + u_act=2 + 8-env) ===", flush=True)
    Dh, O, A, W, AW = 8, 17, 6, 256, 128
    u_act = 2
    q_lay = FlatLayout(O + 3 + A, (W, W, W), 1)
    act_lay = FlatLayout(O, (AW, AW), A)
    row_dim = 2 * O + A + 1
    life = torch.randn(Dh, 50000, row_dim, device=DEV, dtype=torch.float32)
    l2 = torch.arange(Dh, device=DEV)[:, None]

    # Measure real 8-env MuJoCo step cost on 4 threads
    env = make_mujoco_vector_env("HalfCheetah-v4", Dh, num_threads=4)
    env.reset(seed=[1 + i for i in range(Dh)])
    acts = np.zeros((Dh, A), dtype=np.float32)
    for _ in range(50):
        env.step(acts)
    t_e0 = time.perf_counter()
    for _ in range(1000):
        env.step(acts)
    env_ms = (time.perf_counter() - t_e0) * 1000.0 / 1000.0
    env.close()
    print(f"  8-env MuJoCo step (4 threads): {env_ms:.3f} ms/turn", flush=True)

    for u_q, B in ((4, 256), (6, 256), (8, 256), (12, 256), (4, 512), (8, 512)):
        torch.cuda.reset_peak_memory_stats()
        q_m = BatchMLP(Dh, O + 3 + A, (W, W, W), 1, [100 + i for i in range(Dh)], zero_last=True, device=DEV)
        act_m = BatchMLP(Dh, O, (AW, AW), A, [200 + i for i in range(Dh)], zero_last=False, last_gain=0.05, device=DEV)
        q_P = q_lay.pack_from_batch_mlp(q_m).requires_grad_(True)
        q_C = q_P.detach().clone()
        act_P = act_lay.pack_from_batch_mlp(act_m)
        sc_P = act_P.clone().requires_grad_(True)
        q_m1, q_m2 = torch.zeros_like(q_P), torch.zeros_like(q_P)
        sc_m1, sc_m2 = torch.zeros_like(sc_P), torch.zeros_like(sc_P)
        pow_q, pow_a = torch.ones(2, device=DEV), torch.ones(2, device=DEV)
        slopes = torch.ones(Dh, 2, device=DEV)
        host_in = torch.zeros(Dh, row_dim + 3 * O + 1, pin_memory=True)
        dev_in = torch.zeros(Dh, row_dim + 3 * O + 1, device=DEV)
        host_out = torch.zeros(Dh, A, pin_memory=True)
        dev_out = torch.zeros(Dh, A, device=DEV)
        host_in[:, -1] = 10000.0
        host_in[:, row_dim + 2 * O : row_dim + 3 * O] = 1.0

        draws_q = torch.randint(0, 50000, (u_q, Dh, B), device=DEV, dtype=torch.int64)
        h_q = torch.randint(1, H + 1, (u_q, Dh, B), device=DEV, dtype=torch.int64)
        z_q = torch.randn(u_q, Dh, B, A, device=DEV)
        draws_a = torch.randint(0, 50000, (u_act, Dh, 256), device=DEV, dtype=torch.int64)
        e_a = 0.1 * torch.randn(u_act, Dh, 256, A, device=DEV)
        z_act = torch.randn(Dh, A, device=DEV)
        hf_H = mr.feat_h(torch.full((Dh, 256, 1), float(H), device=DEV), float(H))

        @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        def one_q(ix, h, z, sm, ss):
            b = life[l2, ix]
            ns = ((b[:, :, :O] - sm) / ss).clamp(-10.0, 10.0)
            a = b[:, :, O : O + A]
            nsn = ((b[:, :, O + A : 2 * O + A] - sm) / ss).clamp(-10.0, 10.0)
            r = b[:, :, 2 * O + A]
            pow_q[0].mul_(0.9); pow_q[1].mul_(0.999)
            b1i, b2is = 1.0 / (1.0 - pow_q[0]), torch.rsqrt(1.0 - pow_q[1])
            with torch.no_grad():
                mun = mlp_fwd_only(*act_lay.unpack(act_P), nsn).clamp(-1.0, 1.0)
                an = (mun + 0.1 * z).clamp(-1.0, 1.0)
                hfn = mr.feat_h((h - 1).float().unsqueeze(-1), float(H))
                qn = mlp_fwd_only(*q_lay.unpack(q_C), torch.cat((nsn, hfn, an), -1)).squeeze(-1)
                y = r + (h > 1).float() * qn
            hf = mr.feat_h(h.float().unsqueeze(-1), float(H))
            pq = mlp_fwd_only(*q_lay.unpack(q_P), torch.cat((ns, hf, a), -1)).squeeze(-1)
            loss = 0.5 * (pq - y).square().mean(dim=1).sum()
            (gq,) = torch.autograd.grad(loss, (q_P,))
            with torch.no_grad():
                adam_flat_1(q_P, gq, q_m1, q_m2, b1i, b2is, 3e-4, 10.0)
                q_C.lerp_(q_P.detach(), 0.1)

        @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        def one_a(ix, ea, step, sm, ss):
            ns = ((life[l2, ix][:, :, :O] - sm) / ss).clamp(-10.0, 10.0)
            pow_a[0].mul_(0.9); pow_a[1].mul_(0.999)
            b1i, b2is = 1.0 / (1.0 - pow_a[0]), torch.rsqrt(1.0 - pow_a[1])
            with torch.no_grad():
                ma = mlp_fwd_only(*act_lay.unpack(act_P), ns).clamp(-1.0, 1.0)
                ur = ma + ea
                uc = ur.clamp(-1.0, 1.0)
                _, dq = mlp_fwd_and_bwd_input(*q_lay.unpack(q_C), torch.cat((ns, hf_H, uc), -1), torch.ones(Dh, 256, 1, device=DEV))
                ga = dq[:, :, O + 3 :] * (ur.abs() < 1.0).float()
            sc_a = Box.apply(mlp_fwd_only(*act_lay.unpack(sc_P), ns))
            da = sc_a - ma
            loss_s = (0.5 * da.square() - step[:, None, None] * ga * da).sum(-1).mean(1).sum()
            (gs,) = torch.autograd.grad(loss_s, (sc_P,))
            with torch.no_grad():
                adam_flat_1(sc_P, gs, sc_m1, sc_m2, b1i, b2is, 3e-4, 0.5)
            return ga.square().mean(dim=(1, 2))

        def turn():
            dev_in.copy_(host_in, non_blocking=True)
            here = dev_in[:, row_dim : row_dim + O]
            sm = dev_in[:, row_dim + O : row_dim + 2 * O].unsqueeze(1)
            ss = dev_in[:, row_dim + 2 * O : row_dim + 3 * O].unsqueeze(1)
            for u in range(u_q):
                one_q(draws_q[u], h_q[u], z_q[u], sm, ss)
            step = torch.full((Dh,), 0.01, device=DEV)
            for u in range(u_act):
                one_a(draws_a[u], e_a[u], step, sm, ss)
            with torch.no_grad():
                act_P.lerp_(sc_P.detach(), 0.01)
                nsh = ((here.unsqueeze(1) - sm) / ss).clamp(-10.0, 10.0)
                mh = mlp_fwd_only(*act_lay.unpack(act_P), nsh).squeeze(1).clamp(-1.0, 1.0)
                dev_out.copy_((mh + 0.1 * z_act).clamp(-1.0, 1.0))
            host_out.copy_(dev_out, non_blocking=True)

        state = [q_P, q_C, act_P, sc_P, q_m1, q_m2, sc_m1, sc_m2, pow_q, pow_a, dev_in, dev_out, slopes]
        g_cap = capture_steps([turn], optimizers=[], state_tensors=state, warmup=3)[0]
        torch.cuda.synchronize()
        for _ in range(20):
            g_cap.replay()
        torch.cuda.synchronize()
        t_g0 = time.perf_counter()
        N_IT = 500
        for _ in range(N_IT):
            g_cap.replay()
            torch.cuda.current_stream(DEV).synchronize()
        gpu_ms = (time.perf_counter() - t_g0) * 1000.0 / N_IT
        tot_ms = gpu_ms + env_ms
        vram_gb = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"  u_q={u_q:2d}, B={B:3d} ({u_q*100:4d}k upd/life): gpu={gpu_ms:5.3f} ms + env={env_ms:5.3f} ms = {tot_ms:5.3f} ms/turn "
            f"| 100k turns = {tot_ms*100/60:4.2f} min | alloc={vram_gb:.2f} GB",
            flush=True,
        )


if __name__ == "__main__":
    fa.configure_runtime()
    run_part_a()
    run_part_b()
