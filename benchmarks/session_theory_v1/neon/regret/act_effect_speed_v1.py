"""How slowly is an act effect learnt, and do slow copies protect it? (lead; follows lose_act_effect_v1.py)

There: good heads that all go on at once lose the right part of the slope within 300 updates; a top head whose lesson
stays fixed keeps it. Suspicion: level is learnt in tens of updates, act effects in thousands. Then 177's age, worked
out from a level time of 13 updates, is far too young for act effects: after j heads it is about (j + 1) times the
act-effect time.
  MODE relearn : new heads 30 (last layer 0, constant 3e-4) taught by the finished head 29: at 300, 1,240, 4,960,
                 14,880 updates.
  MODE copy A  : all 30 good heads go on at once, constant 3e-4, lessons from slow copies (share A taken each update);
                 A = .1 is the live agent's (one_life_direct_q_v1.py): at 300, 1,240, 4,960.
Same chain, rows, repeats and grading (cosine .73 old / .91 fresh before going on).

Reading fixed before running: relearn below half of .73/.91 at 1,240 = act effects take thousands of updates.
copy A keeps > .7 of the start cosine at 4,960 on both row sets = that copy speed protects them.
Guesses old/fresh: relearn .05/.10 at 1,240, .35/.50 at 4,960, .55/.75 at 14,880; copy .1 lost (.1/.1);
copy .01 .45/.60.

  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/act_effect_speed_v1.py REP relearn|copy [A]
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

LAY_SEP = FlatLayout(fa.O_DIM + fa.A_DIM, (fa.W_DIM,) * 3, 1)       # 23 inputs (dedicated Q_h)


def main():
    REP, TEST, A_COPY = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    MODE = "warm"
    TAG = TEST + (f"{A_COPY:g}" if TEST == "copy" else "")
    assert TEST in ("relearn", "copy")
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
    R_2 = torch.cat((
        R[:, :E, :T_TR].reshape(L, N_ROW),
        R[:, E:, :T_TR].reshape(L, N_ROW),
    ), dim=0).contiguous()  # (8, N_ROW)

    D = 2 * L  # dataset lanes: old lives 0..3, fresh lives 4..7
    def value(P, ns, a):
        return mlp_fwd_only(*LAY_SEP.unpack(P), torch.cat((ns, a), -1)).squeeze(-1)

    def make_step(ds):
        @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        def step(P, C, has, m1, m2, pw, avg, na, ix, z, lr):
            x = X_2[ds, ix]
            with torch.no_grad():
                a_n = (MU_nx2[ds, ix] + fa.SIG * z).clamp(-1.0, 1.0)
                y = R_2[ds, ix] + has * value(C, NS_nx2[ds, ix], a_n)
            loss = 0.5 * (value(P, x[..., : fa.O_DIM], x[..., fa.O_DIM :]) - y).square().mean(dim=1).sum()
            (g,) = torch.autograd.grad(loss, (P,))
            with torch.no_grad():
                g = g * (MAX_GN / (g.norm(dim=-1, keepdim=True) + 1e-8)).clamp(max=1.0)
                pw[0].mul_(0.9); pw[1].mul_(0.999)
                m1.lerp_(g, 0.1); m2.lerp_(g * g, 0.001)
                P.sub_(lr / (1.0 - pw[0]) * m1 / ((m2 / (1.0 - pw[1])).sqrt() + 1e-8))
                na.add_(1)
                avg.lerp_(P, 1.0 / na)
        return step

    def fit(step, P, child_of, has, U, lr_of, gen, stops=()):
        """child_of(P) gives the heads that set the lesson; fixed ones for a finished lesson."""
        n = P.shape[0]
        P = P.detach().clone().requires_grad_(True)
        m1, m2, avg = (torch.zeros_like(P).detach() for _ in range(3))
        pw, na, lr = torch.ones(2, device=DEV), torch.zeros((), device=DEV), torch.zeros((), device=DEV)
        kept = {}
        for st in range(1, U + 1):
            if st == (3 * U) // 4 + 1:
                na.zero_()
            lr.fill_(lr_of(st / float(U)))
            ix = torch.randint(0, N_ROW, (n, B), generator=gen, device=DEV)
            step(P, child_of(P), has, m1, m2, pw, avg, na, ix, torch.randn(n, B, fa.A_DIM, generator=gen, device=DEV), lr)
            if st in stops:
                kept[st] = P.detach().clone()
        return kept if stops else avg.detach().clone()

    def born(h):
        _, P = fa.make_flat_mlp_params(D, fa.O_DIM + fa.A_DIM, (fa.W_DIM,) * 3, 1, [700000 + 1000 * REP + 10 * h + i for i in range(D)])
        P = P.detach().clone()
        LAY_SEP.unpack(P)[0][-1].zero_(); LAY_SEP.unpack(P)[1][-1].zero_()
        assert value(P, X_2[:, :B, : fa.O_DIM], X_2[:, :B, fa.O_DIM :]).abs().max() == 0
        return P

    t_u = time.time()
    gen_u = torch.Generator(device=DEV).manual_seed(17800 + 100 * REP)
    cosine = lambda f: LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * f))
    stage = make_step(torch.arange(D, device=DEV)[:, None])
    done = [torch.zeros_like(born(0))]
    for h in range(1, H + 1):
        Qp = done[-1]
        P = born(h) if MODE == "cold" or h == 1 else Qp.clone()
        if MODE == "warm" and h > 1:
            with torch.no_grad():
                x = X_2[:, ::12]
                gap = R_2[:, ::12] + value(Qp, NS_nx2[:, ::12], MU_nx2[:, ::12]) - value(P, x[..., : fa.O_DIM], x[..., fa.O_DIM :])
                LAY_SEP.unpack(P)[1][-1].add_(gap.mean(1).view(D, 1, 1).view_as(LAY_SEP.unpack(P)[1][-1]))
        done.append(fit(stage, P, lambda _: Qp, torch.full((D, 1), float(h > 1), device=DEV), 2400 if h == 1 else 1200, cosine, gen_u))
    finals = {f"{MODE}{h}": done[h] for h in (30,)}
    torch.cuda.synchronize()
    print(f"[REP {REP}] {MODE} chain: {time.time() - t_u:.1f}s", flush=True)
    if MODE == "warm":
        t_u = time.time()
        N_NET = D * H
        heads = torch.stack(done[1:], 1).reshape(N_NET, -1)  # dataset * H + (h - 1)
        child = (torch.arange(N_NET, device=DEV) - 1).clamp(min=0)
        has = (torch.arange(N_NET, device=DEV) % H > 0).float()[:, None]
        with torch.no_grad():  # wiring check: each head against its lesson, relative to the spread of the lesson
            ds = torch.arange(D, device=DEV).repeat_interleave(H)[:, None]
            pick = torch.arange(0, N_ROW, 97, device=DEV)[None].expand(N_NET, -1)
            x, a_n = X_2[ds, pick], MU_nx2[ds, pick]
            y = R_2[ds, pick] + has * value(heads[child], NS_nx2[ds, pick], a_n)
            off = ((value(heads, x[..., : fa.O_DIM], x[..., fa.O_DIM :]) - y).var(1) / y.var(1)).view(D, H).mean(0)
            print("  misfit share at the start, heads 1,2,3,5,10,20,30: " + " ".join(f"{off[h - 1]:.4f}" for h in (1, 2, 3, 5, 10, 20, 30)), flush=True)
        every = make_step(torch.arange(D, device=DEV).repeat_interleave(H)[:, None])
        if TEST == "copy":
            slow = heads.clone()

            def lesson(P):
                slow.lerp_(P.detach(), A_COPY)
                return slow[child]

            for u, P in fit(every, heads, lesson, has, 4960, lambda f: 3e-4, gen_u, (300, 1240, 4960)).items():
                finals[f"{TAG}_{u}"] = P.view(D, H, -1)[:, -1].contiguous()
        else:
            finals.update({f"relearn_{u}": P for u, P in fit(stage, born(77), lambda _: done[-2], torch.ones(D, 1, device=DEV), 14880, lambda f: 3e-4, gen_u, (300, 1240, 4960, 14880)).items()})
        torch.cuda.synchronize()
        print(f"[REP {REP}] {TAG}: {time.time() - t_u:.1f}s", flush=True)
    with torch.no_grad():
        cs = torch.nn.functional.pad(R.double().cumsum(-1), (1, 0))
        mc = cs[..., H : H + T_TR] - cs[..., : T_TR]
        mc = torch.cat((mc[:, :E].reshape(L, N_ROW), mc[:, E:].reshape(L, N_ROW)))[:, ::7].float()
        for k, top in finals.items():
            if any(c.isdigit() for c in k) and k.startswith(MODE) and k != f"{MODE}30":
                continue
            q = value(top, X_2[:, ::7, : fa.O_DIM], X_2[:, ::7, fa.O_DIM :])
            print(f"  {k} level explained, old | fresh " + " ".join(f"{v:.2f}" for v in (1 - (mc - q).var(1) / mc.var(1)).tolist()), flush=True)
    torch.save({k: v.cpu() for k, v in finals.items()}, f"{fa.SAVE_ROOT}/act_effect_speed_v1_nets_{TAG}_r{REP}.pt")
    tops = [t[k : k + L].contiguous() for t in finals.values() for k in (0, L)]

    # === 3. Grade direct Q_30(s,a) cleanly against 50136's 1,536 fresh episodes' saved truth (Lead direct_q_check_v1 protocol!) ===
    t_gr = time.time()
    theta = P1.clone().requires_grad_(True)
    mean_act = lambda s: fa.mlp_fwd_only(*act.unpack(theta), miss.norm(s)).clamp(-1, 1)
    blay = fa.LAY_BODY.unpack(torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=DEV, weights_only=False)["body_fresh"].to(DEV))
    fr = torch.load(f"{fa.SAVE_ROOT}/fresh_k100_ruler_v1.pt", map_location="cpu", weights_only=False, mmap=True)
    T_fresh = fr["blk_truth_va"][:, 1].double().mean(0)  # (2, L, W_act) exact k=30 truth from 1,536 brand-new eps!
    data = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]

    ARM_NAMES = ("body",) + tuple(f"{k}_{w}" for k in finals for w in ("old", "fresh"))
    n_a = len(ARM_NAMES)
    G = torch.zeros(n_a, 2, L, theta.shape[1], dtype=torch.float64)
    lev = torch.zeros(n_a, 5, L, dtype=torch.float64)  # sums for the unseen level
    for b in range(8):  # 200 saved eps (eps 100..299, 100% disjoint from 50136's 1,536 fresh truth eps!)
        S_e, A_e, R_e = (data[k][:, 100 + 25 * b : 125 + 25 * b].to(DEV) for k in "SAR")
        cs = torch.nn.functional.pad(R_e.double().cumsum(-1), (1, 0))
        real = (cs[:, :, H : H + 900] - cs[:, :, :900]).reshape(L, -1)
        s = S_e[:, :, :900].reshape(L, -1, 17)
        a = A_e[:, :, :900].reshape(L, -1, 6)
        ns = miss.norm(s).clamp(-10, 10)
        mu = mean_act(s)
        with torch.no_grad():
            sc = mr.clipped_gauss_rb_score(a, mu, fa.SIG)
            rb = (fa.mlp_fwd_only(*blay, torch.cat((miss.norm(s), a), -1)) * live["ys"] + live["ym"])[..., 17]
            claims = [rb] + [value(u, ns, a) - value(u, ns, mu) for u in tops]
            for j, u in enumerate(tops):
                q = value(u, ns, a).double()
                for m, v in enumerate((q, real, q * q, real * real, q * real)):
                    lev[j + 1, m] += v.mean(1).cpu() / 8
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

    unseen = 1 - (lev[:, 3] - lev[:, 1] ** 2 + lev[:, 2] - lev[:, 0] ** 2 - 2 * (lev[:, 4] - lev[:, 0] * lev[:, 1])) / (lev[:, 3] - lev[:, 1] ** 2)
    res = torch.zeros(n_a, 10, dtype=torch.float64)
    print(f"\n[REP {REP}] {MODE}: Direct Q_30(s,a) vs 50136 fresh k=30 truth (grade {time.time() - t_gr:.1f}s, total {time.time() - t0:.1f}s):", flush=True)
    for j, nm in enumerate(ARM_NAMES):
        x = G[j]
        c = full(g, x) / (gg.clamp(min=1e-9) * ip(x, x).clamp(min=1e-9)).sqrt()
        m = (2 * (full(g, x) - gh - ip(h, x) + hh) - ip(x - h, x - h)) / dgdg
        res[j, :4], res[j, 4], res[j, 5:9], res[j, 9] = c, c.mean(), m, m.mean()
        print(f"  {nm:13s} cos [" + " ".join(f"{z:+.2f}" for z in c.tolist()) + f"] eq={c.mean():+.3f} | mends [" + " ".join(f"{z:+.2f}" for z in m.tolist()) + f"] eq={m.mean():+.3f} | right/truth [" + " ".join(f"{z:+.2f}" for z in (full(g, x) / gg).tolist()) + "] | unseen level [" + " ".join(f"{z:.2f}" for z in unseen[j].tolist()) + "]", flush=True)

    out_p = f"{fa.SAVE_ROOT}/act_effect_speed_v1_{TAG}_r{REP}.pt"
    torch.save(dict(rep=REP, names=ARM_NAMES, res=res, G=G.float()), out_p)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
