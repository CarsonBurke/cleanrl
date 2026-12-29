"""Frozen actors, 1M rows: is the one-step critic blind because its misses are scored in raw units, or because
the last iterate jitters? Diagnostic for items 131-132; nothing here is meant for the agent as is.

Item 132's check: summed squared one-step misses are 7-11 times S at k=10 for the live critics (floor .1), so the
fit is coarse. True act effects are ~.26 a turn over the last 10 turns and ~10-34 over the whole life, yet all rows
share one squared loss. A proper score of the surprise, .5(d/s)^2 + log s with s(state, turns left) learnt,
weighs each row by its own noise.
  plain    one-step lesson of arm A (same net, form h*f(s,h/1000), centred act read, Adam 3e-4, 40k x 256 rows)
  scored   the same with the proper score
each read as its last iterate and as the mean of its weights over the last half of training.
Guesses before the run (C/S medians): scored <= .5 at k=3,10 (60%); scored >= .85 at k=1000 (65%); averaging
cuts m2/S at k=1000 by 3x or more (60%) and lowers C/S there by .1 or more (45%); plain last iterate as in 131.
Reading: scored good at k=3,10 = raw units were at fault near the end. Averaging good at 1000 = solver jitter.
Neither = the lesson, the class or the body's landings; 'landing' (Astra) prices the last: the share of S that
putting the REAL first landing in place of the body's takes off the first act's error (>0: the body hurts).
Turns left goes into s(.) as in arm B: hand-set, diagnostic only.
"""
import time

import torch

import frozen_actor_abc_v1 as fa
import one_step_miss_v1 as miss

D, L, U, B = 2 * fa.L_N, fa.L_N, fa.U_CRIT, 1024 // 4
LAY_S = fa.FlatLayout(fa.O_DIM + 3, (64, 64), 1)
t0 = time.time()
live = miss.live
sm, ss = live["sm"].repeat(2, 1, 1), live["ss"].repeat(2, 1, 1)
scored = torch.tensor([0.0] * L + [1.0] * L, device=fa.DEV)[:, None]


def step(P, m1, m2, pw, s, sn, da, r, h):
    V, Fa, Sg = P.split((fa.LAY_VA.total, fa.LAY_FAA.total, LAY_S.total), -1)
    V, Fa, Sg = fa.LAY_VA.unpack(V), fa.LAY_FAA.unpack(Fa), LAY_S.unpack(Sg)
    ns = ((s - sm) / ss).clamp(-10.0, 10.0)
    x = torch.cat((ns, h / fa.H_EP), -1)
    with torch.no_grad():
        xn = torch.cat((((sn - sm) / ss).clamp(-10.0, 10.0), (h - 1) / fa.H_EP), -1)
        y = r + ((h - 1) * fa.mlp_fwd_only(*V, xn)).squeeze(-1)
    d = (h * (fa.mlp_fwd_only(*V, x) + (fa.mlp_fwd_only(*Fa, x) * da).sum(-1, keepdim=True))).squeeze(-1) - y
    ls = fa.mlp_fwd_only(*Sg, torch.cat((ns, fa.phi_h_torch(h)), -1)).squeeze(-1)
    loss = (scored * (0.5 * d.square() * torch.exp(-2 * ls) + ls) + (1 - scored) * 0.5 * d.square()).mean(1).sum()
    (g,) = torch.autograd.grad(loss, (P,))
    with torch.no_grad():
        pw[0].mul_(0.9)
        pw[1].mul_(0.999)
        g = g * (fa.MAX_GN_TD / (g.square().sum(-1, keepdim=True).sqrt() + 1e-8)).clamp(max=1.0)
        m1.lerp_(g, 0.1)
        m2.lerp_(g * g, 0.001)
        P.sub_(fa.LR / (1 - pw[0]) * m1 / ((m2 / (1 - pw[1])).sqrt() + 1e-8))


@torch.no_grad()
def landing(P, body):
    out = {}
    lay = fa.LAY_BODY.unpack(body)
    for k in (3, 10, 100, 1000):
        g = miss.gb[k]
        S = torch.as_tensor(g["S"], device=fa.DEV)
        A = torch.as_tensor(g["A"], device=fa.DEV)
        s0, s1 = S[:, :, :, 0].reshape(L, -1, fa.O_DIM), S[:, :, :, 1].reshape(L, -1, fa.O_DIM)
        y = fa.mlp_fwd_only(*lay, torch.cat((miss.norm(s0), A[:, :, :, 0].reshape(L, -1, fa.A_DIM)), -1)) * live["ys"] + live["ym"]
        q = [y[..., fa.O_DIM] + miss.value("A", P, s, k - 1) for s in (s0 + y[..., : fa.O_DIM], s1)]
        z = torch.as_tensor(g["Z0"], device=fa.DEV).double()
        q = [(v.double().reshape(z.shape)) for v in q]
        c = lambda v: v - v.mean(2, keepdim=True)
        dif = c(q[1] - q[0]) * c(2 * z - q[1] - q[0])
        out[k] = (dif.sum(2) / (z.shape[2] - 1)).mean(1) / c(z).square().sum(2).div(z.shape[2] - 1).mean(1)
    return out


def main():
    data, _ = fa.load_cache(1000)
    n = 900 * fa.H_EP
    S, SN, A = (data[k][:, :900].reshape(L, n, -1) for k in ("S", "SN", "A"))
    R = data["R"][:, :900].reshape(L, n)
    with torch.no_grad():
        act = live["act_lay"].unpack(live["act_P"])
        DA = torch.cat([A[:, i:i + 20000] - fa.mlp_fwd_only(*act, miss.norm(S[:, i:i + 20000])).clamp(-1, 1) for i in range(0, n, 20000)], 1)
    seeds = [200300 + i for i in range(L)] * 2
    mk = fa.make_flat_mlp_params
    W3 = (fa.W_DIM,) * 3
    P = torch.cat([mk(D, fa.O_DIM + 1, W3, 1, seeds)[1], mk(D, fa.O_DIM + 1, W3, fa.A_DIM, seeds)[1],
                   mk(D, fa.O_DIM + 3, (64, 64), 1, seeds)[1]], -1).detach().clone().requires_grad_(True)
    m1, m2, pw = torch.zeros_like(P), torch.zeros_like(P), torch.ones(2, device=fa.DEV)
    avg, na = torch.zeros_like(P).detach(), 0
    fn = torch.compile(step, fullgraph=True)
    gen = torch.Generator(device=fa.DEV).manual_seed(1)
    lid = torch.arange(L, device=fa.DEV)[:, None]
    tt = time.time()
    for i in range(U):
        ix = torch.randint(0, n, (L, B), generator=gen, device=fa.DEV)
        h = (fa.H_EP - ix % fa.H_EP).float().unsqueeze(-1)
        fn(P, m1, m2, pw, *(v.repeat(2, 1, 1) for v in (S[lid, ix], SN[lid, ix], DA[lid, ix])), R[lid, ix].repeat(2, 1), h.repeat(2, 1, 1))
        if i >= U // 2 and i % 10 == 0:
            na += 1
            with torch.no_grad():
                avg.lerp_(P, 1.0 / na)
        if i == 2000 or i == U // 2:
            print(f"step {i}: {time.time() - tt:.1f}s", flush=True)
    torch.cuda.synchronize()
    print(f"trained {time.time() - tt:.1f}s", flush=True)
    sv = torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=fa.DEV, weights_only=False)
    body = sv["body_fresh"].to(fa.DEV)
    torch.save(dict(P=P.detach().cpu(), avg=avg.cpu()), f"{fa.SAVE_ROOT}/scored_td_v1.pt")
    pre = fa.precompute_grade_body_landings(live, body, miss.gb)
    nv = fa.LAY_VA.total
    for nm, w in (("scored last", P[L:, :nv]), ("scored avg", avg[L:, :nv]), ("plain last", P[:L, :nv]), ("plain avg", avg[:L, :nv])):
        w = w.detach().contiguous()
        g = fa.grade_v_net(fa.LAY_VA, w, "A", miss.gb, pre)
        ln = landing(w, body)
        print(f"\n=== {nm}: " + " | ".join(f"k={k} {float(torch.as_tensor(v['ratio']).median()):.3f}" for k, v in g.items()), flush=True)
        for k, v in ln.items():
            print(f"   landing k={k}: " + " ".join(f"{x:.3f}" for x in v.tolist()))
        miss.run(nm, "A", w, body, g)
    print(f"total {time.time() - t0:.1f}s")


main()
