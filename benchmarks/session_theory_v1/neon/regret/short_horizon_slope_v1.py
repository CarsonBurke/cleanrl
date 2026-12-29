"""Does a one-step critic see acts 10 turns ahead once it is also taught how value CHANGES between landings?

short_horizon_td_v1 (50108): with every lived row teaching h=1..30 the plain critic still leaves C/S .98 at k=10,
where .25-.37 is allowed (50106). Item 114: act error = roughness of V's error across one act's landings. So
teach that quantity itself. At a lived state s, let u = difference of two landings that two act draws from the
PREVIOUS lived state would give (/sqrt 2), read off the learnt body. The one-step equation differentiated along u:
  u.dV(s,h) = d_u[ r(s,a(s)) + V(s',h-1) ],  a(s) = actor + the lived act noise, V' and its slope at the REAL landing.
Both misses are in pay units, so they add with weight 1: nothing to tune. One-turn derivatives only, no rollouts.
  plain  level lesson alone       slope  level + slope lesson
Both: all lived rows, h 1..10, width 256, 20k x 512 rows, Adam 1e-3 falling to 0 by a cosine.
Guesses before the run (median C/S at k=10): plain .9 (65%); slope <= .65 (55%).
Reading: slope <= .6: fine structure is learnable from one-step lessons if asked for. slope >= .85: it is not, with this
net and body. In between: undecided. The ruler horizons are a diagnostic, not part of the agent.
"""
import math
import time

import torch

import frozen_actor_abc_v1 as fa
import one_step_miss_v1 as miss
import short_horizon_td_v1 as sh

L, D, B, HM, U, LR = fa.L_N, 2 * fa.L_N, 512, 10, 20000, 1e-3
LAY_V, LAY_F, live = sh.LAY_V, sh.LAY_F, miss.live
nrm = [live[k] for k in ("sm", "ss", "ym", "ys")]
sm, ss, ym, ys = nrm
t0 = time.time()


def jvp(net, x, dx):
    """Value and derivative along dx of the layer-normed SiLU net."""
    Ws, bs, lw, lb = net
    for i in range(len(lw)):
        x, dx = torch.bmm(x, Ws[i]) + bs[i], torch.bmm(dx, Ws[i])
        x, dx = x - x.mean(-1, keepdim=True), dx - dx.mean(-1, keepdim=True)
        inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        dx = (dx * inv - x * inv.pow(3) * (x * dx).mean(-1, keepdim=True)) * lw[i]
        x = x * inv * lw[i] + lb[i]
        g = torch.sigmoid(x)
        x, dx = x * g, dx * g * (1 + x * (1 - g))
    return torch.bmm(x, Ws[-1]) + bs[-1], torch.bmm(dx, Ws[-1])


def body(net, s, a):
    y = fa.mlp_fwd_only(*net, torch.cat(((s - sm) / ss, a), -1)) * ys + ym
    return y[..., : fa.O_DIM]


def step(P, m1, m2, pw, lr, act, bod, sp, z1, z2, s, sn, a, r, h):
    act, bod = live["act_lay"].unpack(act), fa.LAY_BODY.unpack(bod)
    with torch.no_grad():
        mp = fa.mlp_fwd_only(*act, (sp - sm) / ss).clamp(-1, 1)
        u = (body(bod, sp, (mp + fa.SIG * z1).clamp(-1, 1)) - body(bod, sp, (mp + fa.SIG * z2).clamp(-1, 1))) / math.sqrt(2)
        du = u / ss
        m, dm = jvp(act, (s - sm) / ss, du)
        da = dm * (m.abs() < 1) * (a.abs() < 1)
        dev = a - fa.clipped_normal_mean_torch(m.clamp(-1, 1), fa.SIG)
        dy = jvp(bod, torch.cat(((s - sm) / ss, a), -1), torch.cat((du, da), -1))[1] * ys
        two = lambda v: v.repeat(2, 1, 1)
        xn = torch.cat((((sn - sm) / ss), sh.feat(h - 1)), -1)
        dxn = torch.cat(((u + dy[..., : fa.O_DIM]) / ss, torch.zeros_like(h).expand(-1, -1, 3)), -1)
    V, F = P.split((LAY_V.total, LAY_F.total), -1)
    V, F = LAY_V.unpack(V), LAY_F.unpack(F)
    with torch.no_grad():
        vn, dvn = jvp(V, two(xn), two(dxn))
        y, ty = two(r) + two(h - 1) * vn, two(dy[..., fa.O_DIM :]) + two(h - 1) * dvn
    x = torch.cat(((s - sm) / ss, sh.feat(h)), -1)
    v, dv = jvp(V, two(x), two(torch.cat((du, torch.zeros_like(h).expand(-1, -1, 3)), -1)))
    lev = two(h) * (v + (fa.mlp_fwd_only(*F, two(x)) * two(dev)).sum(-1, keepdim=True)) - y
    slo = two(h) * dv - ty
    use = torch.cat((torch.zeros_like(s[:, :1, :1]), torch.ones_like(s[:, :1, :1])), 0)
    (g,) = torch.autograd.grad(0.5 * (lev.square() + use * slo.square()).mean((1, 2)).sum(), (P,))
    with torch.no_grad():
        pw[0].mul_(0.9)
        pw[1].mul_(0.999)
        m1.lerp_(g, 0.1)
        m2.lerp_(g * g, 0.001)
        P.sub_(lr / (1 - pw[0]) * m1 / ((m2 / (1 - pw[1])).sqrt() + 1e-8))
        return lev.square().mean((1, 2)), slo.square().mean((1, 2)), ty.square().mean((1, 2))


def main():
    data, _ = fa.load_cache(1000)
    n = 900 * fa.H_EP
    S, SN, A = (data[k][:, :900].reshape(L, n, -1) for k in ("S", "SN", "A"))
    R = data["R"][:, :900].reshape(L, n, 1)
    bod = torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=fa.DEV, weights_only=False)["body_fresh"].to(fa.DEV)
    pre = fa.precompute_grade_body_landings(live, bod, {k: miss.gb[k] for k in (1, 3, 10)})
    seeds = [400300 + i for i in range(L)] * 2
    P = torch.cat([fa.make_flat_mlp_params(D, fa.O_DIM + 3, (fa.W_DIM,) * 3, o, seeds)[1] for o in (1, fa.A_DIM)], -1).detach().clone().requires_grad_(True)
    gen = torch.Generator(device=fa.DEV).manual_seed(1)
    with torch.no_grad():  # the hand-written derivative against a finite difference
        net = [[w.double() for w in ws] for ws in LAY_V.unpack(P[:, : LAY_V.total])]
        x, dx = (torch.randn(D, 64, fa.O_DIM + 3, generator=gen, device=fa.DEV).double() for _ in range(2))
        fd = (jvp(net, x + 1e-5 * dx, dx)[0] - jvp(net, x - 1e-5 * dx, dx)[0]) / 2e-5
        v, dv = jvp(net, x, dx)
        assert (fd - dv).abs().max() < 1e-6 * dv.abs().max() + 1e-8 and (v - fa.mlp_fwd_only(*net, x)).abs().max() < 1e-9
    m1, m2, pw, lr = torch.zeros_like(P), torch.zeros_like(P), torch.ones(2, device=fa.DEV), torch.zeros((), device=fa.DEV)
    fn, lid = torch.compile(step, fullgraph=True), torch.arange(L, device=fa.DEV)[:, None]
    actP = live["act_P"].detach()
    for i in range(1, U + 1):
        lr.fill_(LR * 0.5 * (1 + math.cos(math.pi * i / U)))
        ix = torch.randint(0, 900, (L, B), generator=gen, device=fa.DEV) * fa.H_EP + torch.randint(1, fa.H_EP, (L, B), generator=gen, device=fa.DEV)
        h = torch.randint(1, HM + 1, (L, B, 1), generator=gen, device=fa.DEV).float()
        z = torch.randn(2, L, B, fa.A_DIM, generator=gen, device=fa.DEV)
        lo = fn(P, m1, m2, pw, lr, actP, bod, S[lid, ix - 1], z[0], z[1], S[lid, ix], SN[lid, ix], A[lid, ix], R[lid, ix], h)
        if i in (200, U // 4, U // 2, U):
            print(f"{i} level miss " + " ".join(f"{v:.3f}" for v in lo[0].tolist()) + " | slope miss/target " + " ".join(f"{v:.3f}" for v in (lo[1] / lo[2]).tolist()) + f" ({time.time() - t0:.0f}s)", flush=True)
            if i > 200:
                for nm, w in (("plain", P[:L]), ("slope", P[L:])):
                    g = sh.grade(w.detach(), pre)
                    print(f"   {nm} C/S " + " | ".join(f"k={k} {sorted(r)[1] / 2 + sorted(r)[2] / 2:.3f} [" + " ".join(f"{v:.2f}" for v in r) + "]" for k, r in zip((1, 3, 10), g)), flush=True)
    torch.save(P.detach().cpu(), f"{fa.SAVE_ROOT}/short_horizon_slope_v1.pt")


if __name__ == "__main__":
    main()
