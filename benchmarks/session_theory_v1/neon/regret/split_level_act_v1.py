"""Level and act effect as two parts of one forecast, the act part centred under today's actor (lead; idea Astra).

  Q_h(s,a) = B_h + c_h * ( u(s,h) + q(s,a,h) - mean of q over today's acts ).
The act part averages to 0 under today's actor, so the lesson is pay + LEVEL at the next place, with no sampled next
act, and an error in the act part never enters the chain. The old form must learn small act effects in the same
weights as a large level, and its lesson carries both. One square on the same lesson as before; no extra label.
The mean is taken over 8 fresh acts (4 mirrored pairs), which shrinks the act part by up to about 1/8.
Two nets of the old size (twice the weights), so a gain could also come from size.
Otherwise real_pay_unit_v1.py, UNIT 1: reaches 1..100, copy .1, same rows, batch, rate, averaging, grading.
Known there, old/fresh. U 37,200 (repeat 1): at 10 .42/.72, 30 .68/.87, 100 .63/.65.
                        U 124,000 (1-3):      at 10 .62/.80, 30 .80/.90, 100 .74/.77.

Rule fixed before running: at U 37,200, repeat 1, the mean of the six cosines (.66 known) up by > .07 = splitting
helps; within .03 = the leak from level to act effect was not what slowed learning; down by > .07 = harmful.
Guess: .74.

  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/split_level_act_v1.py REP HMAX U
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
U_TOT = 37200  # as the finished chain
LR_MAX, LR_MIN, MAX_GN = 6e-4, 3e-5, 10.0

LAY_SHR = FlatLayout(fa.O_DIM + 3 + fa.A_DIM, (fa.W_DIM,) * 3, 1)
LAY_SEP = FlatLayout(fa.O_DIM + fa.A_DIM, (fa.W_DIM,) * 3, 1)       # 23 inputs (dedicated Q_h)


def main():
    REP, HMAX, U = (int(v) for v in sys.argv[1:4])
    UNIT, K = 1, 8
    MODE, A_COPY = "shared", 0.1
    many = MODE == "many"
    assert MODE in ("many", "shared")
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
    MU_2 = torch.cat((NOW[:, :E, :T_TR].reshape(L, N_ROW, fa.A_DIM), NOW[:, E:, :T_TR].reshape(L, N_ROW, fa.A_DIM))).contiguous()
    R_2 = torch.cat((
        R[:, :E, :T_TR].reshape(L, N_ROW),
        R[:, E:, :T_TR].reshape(L, N_ROW),
    ), dim=0).contiguous()  # (8, N_ROW)

    D = 2 * L  # dataset lanes: old lives 0..3, fresh lives 4..7
    LAY = LAY_SEP if many else LAY_SHR
    N_NET = D * H if many else D  # many: net index = dataset * H + (h - 1)
    ds_idx = torch.arange(D, device=DEV).repeat_interleave(N_NET // D)[:, None]
    h_many = torch.arange(1, H + 1, device=DEV).repeat(D)[:, None].expand(-1, B)
    child = (torch.arange(N_NET, device=DEV) - 1).clamp(min=0)

    # Real pay over h turns on these rows (starts whose h turns all lie inside the episode), per dataset lane.
    cum = torch.nn.functional.pad(R.double().cumsum(-1), (1, 0))
    c_h, b_h = torch.ones(D, HMAX + 1, device=DEV), torch.zeros(D, HMAX + 1, device=DEV)
    for k in range(1, HMAX + 1):
        paid = cum[..., k:] - cum[..., :-k]
        for w in (0, 1):
            v = paid[:, w * E : (w + 1) * E].reshape(L, -1)
            c_h[w * L : (w + 1) * L, k], b_h[w * L : (w + 1) * L, k] = v.std(1).float(), v.mean(1).float()
    rises = (c_h[:, 2:] >= c_h[:, 1:-1]).float().mean(1)
    print("  spread of real pay at 1,10,30,%d (life 1 fresh): " % HMAX + " ".join(f"{c_h[L, k]:.2f}" for k in (1, 10, 30, HMAX)) + " | share of steps where it doesn't fall: " + " ".join(f"{v:.2f}" for v in rises.tolist()), flush=True)
    if UNIT == 1:
        out_c, out_b = c_h, b_h
    else:
        out_c, out_b = torch.ones_like(c_h), torch.zeros_like(b_h)

    LAY_U = FlatLayout(fa.O_DIM + 3, (fa.W_DIM,) * 3, 1)
    N_U = fa.make_flat_mlp_params(1, fa.O_DIM + 3, (fa.W_DIM,) * 3, 1, [0])[1].shape[1]

    def level(P, ns, h):
        return mlp_fwd_only(*LAY_U.unpack(P[:, :N_U]), torch.cat((ns, mr.feat_h(h.float().unsqueeze(-1), float(HMAX))), -1)).squeeze(-1)

    def act_part(P, ns, h, a):
        return mlp_fwd_only(*LAY.unpack(P[:, N_U:]), torch.cat((ns, mr.feat_h(h.float().unsqueeze(-1), float(HMAX)), a), -1)).squeeze(-1)

    def pay(v, h, lane):
        hh = h.clamp(min=0)
        return out_b[lane].gather(1, hh) + out_c[lane].gather(1, hh) * v

    lanes = torch.arange(D, device=DEV)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def step(P, C, ms, m1, m2, pw, avg, na, ix, h, z, lr):
        x = X_2[ds_idx, ix]
        with torch.no_grad():
            y = R_2[ds_idx, ix] + (h > 1).float() * pay(level(C, NS_nx2[ds_idx, ix], h - 1), h - 1, lanes)
            today = (MU_2[ds_idx, ix].unsqueeze(2) + fa.SIG * torch.cat((z, -z), 2)).clamp(-1.0, 1.0)  # (D, B, K, 6)
            wt = 1.0 / c_h.gather(1, h).square()
        ns = x[..., : fa.O_DIM]
        acts = torch.cat((x[..., fa.O_DIM :].unsqueeze(2), today), 2).reshape(D, B * (K + 1), fa.A_DIM)
        q = act_part(P, ns.repeat_interleave(K + 1, 1), h.repeat_interleave(K + 1, 1), acts).view(D, B, K + 1)
        miss2 = (pay(level(P, ns, h) + q[..., 0] - q[..., 1:].mean(-1), h, lanes) - y).square()
        loss = 0.5 * (wt * miss2).mean(dim=1).sum()
        (g,) = torch.autograd.grad(loss, (P,))
        with torch.no_grad():
            g = g * (MAX_GN / (g.norm(dim=-1, keepdim=True) + 1e-8)).clamp(max=1.0)
            pw[0].mul_(0.9); pw[1].mul_(0.999)
            m1.lerp_(g, 0.1); m2.lerp_(g * g, 0.001)
            P.sub_(lr / (1.0 - pw[0]) * m1 / ((m2 / (1.0 - pw[1])).sqrt() + 1e-8))
            na.add_(1)
            avg.lerp_(P, 1.0 / na)
            C.lerp_(P, A_COPY)
            ms.mul_(0.999)
            ms[0].scatter_add_(1, h, miss2.detach())
            ms[1].scatter_add_(1, h, torch.ones_like(miss2))

    t_u = time.time()
    seeds = [700000 + 1000 * REP + i for i in range(D)]
    P_u = fa.make_flat_mlp_params(D, fa.O_DIM + 3, (fa.W_DIM,) * 3, 1, [v + 500 for v in seeds])[1].detach().clone()
    P_a = fa.make_flat_mlp_params(D, X_2.shape[-1] + 3, (fa.W_DIM,) * 3, 1, seeds)[1].detach().clone()
    for lay, Pk in ((LAY_U, P_u), (LAY, P_a)):
        lay.unpack(Pk)[0][-1].zero_(); lay.unpack(Pk)[1][-1].zero_()
    P = torch.cat((P_u, P_a), 1).contiguous()
    probe = torch.full((D, B), H, device=DEV)
    assert level(P, X_2[:, :B, : fa.O_DIM], probe).abs().max() == 0 and act_part(P, X_2[:, :B, : fa.O_DIM], probe, X_2[:, :B, fa.O_DIM :]).abs().max() == 0
    C = P.clone()
    ms = torch.ones(2, D, HMAX + 1, device=DEV)  # summed square misses and counts per reach
    P.requires_grad_(True)
    m1, m2, avg = (torch.zeros_like(P).detach() for _ in range(3))
    pw, na, lr = torch.ones(2, device=DEV), torch.zeros((), device=DEV), torch.zeros((), device=DEV)
    gen_u = torch.Generator(device=DEV).manual_seed(17700 + 100 * REP)
    for st in range(1, U + 1):
        if st == (3 * U) // 4 + 1:
            na.zero_()
        lr.fill_(LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * st / float(U))))
        ix = torch.randint(0, N_ROW, (N_NET, B), generator=gen_u, device=DEV)
        h = h_many if many else torch.randint(1, HMAX + 1, (N_NET, B), generator=gen_u, device=DEV)
        step(P, C, ms, m1, m2, pw, avg, na, ix, h, torch.randn(N_NET, B, K // 2, fa.A_DIM, generator=gen_u, device=DEV), lr)
    print('  typical miss at reach 1,10,30,%d (life 1 fresh): ' % HMAX + ' '.join(f'{(ms[0, L, k] / ms[1, L, k]).sqrt():.3f}' for k in (1, 10, 30, HMAX)), flush=True)
    top = (avg.detach().view(D, H, -1)[:, -1] if many else avg.detach()).clone()
    torch.cuda.synchronize()
    print(f"[REP {REP}] {MODE}: {N_NET} nets, {U} updates each: {time.time() - t_u:.1f}s", flush=True)
    with torch.no_grad():
        far = torch.full((D, E * T_TR // 7 + 1), H, device=DEV)
        q = pay(level(top, X_2[:, ::7, : fa.O_DIM], far[:, : X_2[:, ::7].shape[1]]), far[:, : X_2[:, ::7].shape[1]], lanes)
        cs = torch.nn.functional.pad(R.double().cumsum(-1), (1, 0))
        mc = (cs[..., H : H + T_TR - 1 + 1] - cs[..., : T_TR])
        mc = torch.cat((mc[:, :E].reshape(L, N_ROW), mc[:, E:].reshape(L, N_ROW)))[:, ::7].float()
        ev = 1 - (mc - q).var(1) / mc.var(1)
    print("  level explained, old " + " ".join(f"{v:.2f}" for v in ev[:L].tolist()) + " | fresh " + " ".join(f"{v:.2f}" for v in ev[L:].tolist()), flush=True)
    tops = [top[:L].contiguous(), top[L:].contiguous()]

    # === 3. Grade direct Q_30(s,a) cleanly against 50136's 1,536 fresh episodes' saved truth (Lead direct_q_check_v1 protocol!) ===
    t_gr = time.time()
    theta = P1.clone().requires_grad_(True)
    mean_act = lambda s: fa.mlp_fwd_only(*act.unpack(theta), miss.norm(s)).clamp(-1, 1)
    blay = fa.LAY_BODY.unpack(torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=DEV, weights_only=False)["body_fresh"].to(DEV))
    fr = torch.load(f"{fa.SAVE_ROOT}/fresh_k100_ruler_v1.pt", map_location="cpu", weights_only=False, mmap=True)
    ASK = [k for k in (10, 30, 100) if k <= HMAX]
    T_all = {k: fr["blk_truth_va"][:, (10, 30, 100).index(k)].double().mean(0) for k in ASK}
    data = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]

    ARM_NAMES = ("body",) + tuple(f"{w}@{k}" for k in ASK for w in ("old", "fresh"))
    n_a = len(ARM_NAMES)
    G = torch.zeros(n_a, 2, L, theta.shape[1], dtype=torch.float64)
    for b in range(8):  # 200 saved eps (eps 100..299, 100% disjoint from 50136's 1,536 fresh truth eps!)
        S_e, A_e = (data[k][:, 100 + 25 * b : 125 + 25 * b].to(DEV) for k in "SA")
        s = S_e[:, :, :900].reshape(L, -1, 17)
        a = A_e[:, :, :900].reshape(L, -1, 6)
        ns = miss.norm(s).clamp(-10, 10)
        mu = mean_act(s)
        with torch.no_grad():
            sc = mr.clipped_gauss_rb_score(a, mu, fa.SIG)
            rb = (fa.mlp_fwd_only(*blay, torch.cat((miss.norm(s), a), -1)) * live["ys"] + live["ym"])[..., 17]
            hh = {k: torch.full(ns.shape[:2], k, device=DEV) for k in ASK}
            claims = [rb] + [c_h[w * L : (w + 1) * L, k, None] * (act_part(u, ns, hh[k], a) - act_part(u, ns, hh[k], mu)) for k in ASK for w, u in enumerate(tops)]
            claims = [v - v.mean(1, keepdim=True) for v in claims]
        for j, v in enumerate(claims):
            G[j, b % 2] += torch.autograd.grad((mu * sc * v[..., None]).sum(), theta, retain_graph=j + 1 < n_a)[0].detach().double().cpu() / (4 * s.shape[1])

    ip = lambda u, v: 0.5 * ((u[0] * v[1]).sum(-1) + (u[1] * v[0]).sum(-1))
    full = lambda u, v: (u.mean(0) * v.mean(0)).sum(-1)
    res = torch.zeros(n_a, 10, dtype=torch.float64)
    print(f"\n[REP {REP}] {MODE} U={U}: HMAX={HMAX} vs 50136 real slopes (grade {time.time() - t_gr:.1f}s, total {time.time() - t0:.1f}s):", flush=True)
    for j, nm in enumerate(ARM_NAMES):
        x = G[j]
        g, h = T_all[ASK[max(j - 1, 0) // 2]], G[0]
        gg, gh, hh_ = ip(g, g), full(g, h), ip(h, h)
        dgdg = (gg - 2 * gh + hh_).clamp(min=1e-9)
        c = full(g, x) / (gg.clamp(min=1e-9) * ip(x, x).clamp(min=1e-9)).sqrt()
        m = (2 * (full(g, x) - gh - ip(h, x) + hh_) - ip(x - h, x - h)) / dgdg
        res[j, :4], res[j, 4], res[j, 5:9], res[j, 9] = c, c.mean(), m, m.mean()
        print(f"  {nm:13s} cos [" + " ".join(f"{z:+.2f}" for z in c.tolist()) + f"] eq={c.mean():+.3f} | mends [" + " ".join(f"{z:+.2f}" for z in m.tolist()) + f"] eq={m.mean():+.3f}", flush=True)

    print(f"  mean of the six cosines: {res[1:, 4].mean():.3f}", flush=True)
    out_p = f"{fa.SAVE_ROOT}/split_level_act_v1_{HMAX}_{U}_r{REP}.pt"
    torch.save(dict(rep=REP, names=ARM_NAMES, res=res, G=G.float()), out_p)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
