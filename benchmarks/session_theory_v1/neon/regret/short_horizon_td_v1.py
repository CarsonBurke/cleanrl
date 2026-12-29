"""Were the critics blind 10 turns ahead only because few lived rows ever taught that question?

In 131 and 133 'k turns to go' was taught only by rows k turns before an episode's end: 900 rows for each k in the
1M set. Body and actor do not depend on age, so EVERY lived row can teach every short horizon:
V(s,h) = r + V(s',h-1), V(.,0)=0 (known as fixed-horizon TD). Lived rows and one-step lessons only.
  all    rows from the whole life, h drawn 1..30 for each row
  late   rows from the last 30 turns only, each with its true h (what 131 had)
Same net h*f(s,phi(h)), centred act read, Adam 3e-4, 40k x 256 rows, same grading as 131.
Reference (job 50106): a straight-line reader of true effects would leave about .37 at k=10, with bends .25; .45/.34 at 3.
Guesses before the run (medians at k=10): all .5 (range .35-.7); late >= .9. 65%.
Reading: all <= .6 and late >= .85: one-step learning and the net can do it, the question was starved of rows.
all >= .85: the levels stay too coarse even with rows in plenty. The horizons are a ruler, not a part of the agent.
"""
import time

import torch

import frozen_actor_abc_v1 as fa
import one_step_miss_v1 as miss

L, D, B, HM = fa.L_N, 2 * fa.L_N, 256, 30
LAY_V = fa.FlatLayout(fa.O_DIM + 3, (fa.W_DIM,) * 3, 1)
LAY_F = fa.FlatLayout(fa.O_DIM + 3, (fa.W_DIM,) * 3, fa.A_DIM)
live, t0 = miss.live, time.time()
sm, ss = live["sm"].repeat(2, 1, 1), live["ss"].repeat(2, 1, 1)


def feat(h):
    return torch.cat((h / HM, torch.log(h.clamp(min=1.0)) / 3.4, 1 / h.clamp(min=1.0)), -1)


def step(P, m1, m2, pw, s, sn, da, r, h):
    V, F = P.split((LAY_V.total, LAY_F.total), -1)
    V, F = LAY_V.unpack(V), LAY_F.unpack(F)
    x = torch.cat((((s - sm) / ss).clamp(-10, 10), feat(h)), -1)
    with torch.no_grad():
        xn = torch.cat((((sn - sm) / ss).clamp(-10, 10), feat(h - 1)), -1)
        y = r + ((h - 1) * fa.mlp_fwd_only(*V, xn)).squeeze(-1)
    d = (h * (fa.mlp_fwd_only(*V, x) + (fa.mlp_fwd_only(*F, x) * da).sum(-1, keepdim=True))).squeeze(-1) - y
    (g,) = torch.autograd.grad(0.5 * d.square().mean(1).sum(), (P,))
    with torch.no_grad():
        pw[0].mul_(0.9)
        pw[1].mul_(0.999)
        m1.lerp_(g, 0.1)
        m2.lerp_(g * g, 0.001)
        P.sub_(fa.LR / (1 - pw[0]) * m1 / ((m2 / (1 - pw[1])).sqrt() + 1e-8))


@torch.no_grad()
def grade(P, pre):
    lay, out = LAY_V.unpack(P[:, : LAY_V.total].contiguous()), []
    for k in (1, 3, 10):
        rh, ns = pre[k]
        q = rh.double().clone()
        for j in range(k - 1):
            h = float(k - 1 - j)
            z = ns[:, :, :, j].reshape(L, -1, fa.O_DIM)
            f = feat(torch.full((*z.shape[:2], 1), h, device=fa.DEV))
            q[:, :, :, j] += (h * fa.mlp_fwd_only(*lay, torch.cat((z, f), -1))).reshape(q[:, :, :, j].shape)
        X = (q[..., 0] - q[..., 1:].mean(-1)).sum(-1)
        out.append(fa.grade_rollout_stats(miss.gb[k]["Z0"], X.cpu().numpy())["ratio"])
    return out


def main():
    data, _ = fa.load_cache(1000)
    n = 900 * fa.H_EP
    S, SN, A = (data[k][:, :900].reshape(L, n, -1) for k in ("S", "SN", "A"))
    R = data["R"][:, :900].reshape(L, n)
    with torch.no_grad():
        act = live["act_lay"].unpack(live["act_P"])
        DA = torch.cat([A[:, i:i + 20000] - fa.clipped_normal_mean_torch(fa.mlp_fwd_only(*act, miss.norm(S[:, i:i + 20000])).clamp(-1, 1), fa.SIG) for i in range(0, n, 20000)], 1)
    body = torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=fa.DEV, weights_only=False)["body_fresh"].to(fa.DEV)
    pre = fa.precompute_grade_body_landings(live, body, {k: miss.gb[k] for k in (1, 3, 10)})
    seeds = [300300 + i for i in range(L)] * 2
    P = torch.cat([fa.make_flat_mlp_params(D, fa.O_DIM + 3, (fa.W_DIM,) * 3, o, seeds)[1] for o in (1, fa.A_DIM)], -1).detach().clone().requires_grad_(True)
    m1, m2, pw = torch.zeros_like(P), torch.zeros_like(P), torch.ones(2, device=fa.DEV)
    avg, na = torch.zeros_like(P).detach(), 0
    fn = torch.compile(step, fullgraph=True)
    gen = torch.Generator(device=fa.DEV).manual_seed(1)
    lid = torch.arange(L, device=fa.DEV)[:, None].repeat(2, 1)
    for i in range(1, fa.U_CRIT + 1):
        ix = torch.randint(0, n, (D, B), generator=gen, device=fa.DEV)
        h = torch.randint(1, HM + 1, (D, B), generator=gen, device=fa.DEV)
        ix[L:] = ix[L:] - ix[L:] % fa.H_EP + fa.H_EP - h[L:]  # late: the row that truly has h turns left
        fn(P, m1, m2, pw, S[lid, ix], SN[lid, ix], DA[lid, ix], R[lid, ix], h.float().unsqueeze(-1))
        if i > fa.U_CRIT // 2 and i % 10 == 0:
            na += 1
            with torch.no_grad():
                avg.lerp_(P, 1.0 / na)
        if i in (10000, 20000, 40000):
            for nm, w in (("all", P[:L]), ("late", P[L:])) + ((("all avg", avg[:L]), ("late avg", avg[L:])) if i == 40000 else ()):
                g = grade(w.detach(), pre)
                print(f"{i} {nm:8s} C/S " + " | ".join(f"k={k} {sorted(r)[1] / 2 + sorted(r)[2] / 2:.3f} [" + " ".join(f"{v:.2f}" for v in r) + "]" for k, r in zip((1, 3, 10), g)) + f"  ({time.time() - t0:.0f}s)", flush=True)
    torch.save(dict(P=P.detach().cpu(), avg=avg.cpu()), f"{fa.SAVE_ROOT}/short_horizon_td_v1.pt")


if __name__ == "__main__":
    main()
