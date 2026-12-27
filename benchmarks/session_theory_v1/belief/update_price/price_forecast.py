# Two questions about the price of a row, on kept lives with uncertainty over all critic weights.
# 1. Does it matter how later rows are forecast? all: mean of past episodes; last: the latest one; none: F = 0 (inside the bound of MANY_UNKNOWNS_BOUND.md).
#    Said by size, by likeness over rows (correlation) and by likeness of the slope an actor would climb at lived places (cosine).
# 2. How much does ONE episode change the price of the rows of the next? That is what an uncertainty read once an episode misses. ``held`` rows stand for a younger life with
#    these weights: the first so many episodes of a random order.
import numpy as np, torch
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_stack import NETS, actor_net, kind, layouts, views, zs_net, zsa_net
from cleanrl.shared.td7_tangent import tangent, spreads
from cleanrl.shared.td7_whole_life import clock, omega
configure_runtime(); dev, G, LIFE, D, PL = "cuda", .99, 400000, 4096, 256
tab = {n: t for n, (t, _) in layouts(17, 6, 18, 256, 256).items()}
eye = torch.eye(D, device=dev)
inverse = lambda A: torch.cholesky_inverse(torch.linalg.cholesky((eye + A).double())).float()
say = lambda x: "/".join(f"{y:.2f}" for y in x)
for n in (30000, 100000, 300000):
    kept = torch.load(f"/var/tmp/oab/leak/kept_{n}.pt", weights_only=False)
    net = {k: views(kept[k].to(dev), tab[kind(k)], 4 if kind(k) == "critic" else 2) for k in NETS}
    rows = kept["rows"].to(dev) if torch.is_tensor(kept["rows"]) else torch.stack([x.to(dev) for x in kept["rows"]])
    cr, en, ac = net["critic"], net["fixed_encoder"], net["actor"]; sp, T = spreads(cr), tangent(17, 6, 18, 256, 256, D)
    want = lambda s: eye[0, :18].expand(*s.shape[:2], -1)
    act = lambda s: actor_net(ac, s, zs_net(en, s), want(s))[0]
    f = lambda s, a, zs: T(cr, sp, s, a, zsa_net(en, zs, a), zs, want(s))
    dice = np.random.default_rng(7); last = n // 1000 - 1; episodes = [*dice.permutation(last)[:28], last]
    with torch.no_grad():
        def brings(e):
            r = rows[:, e * 1000 : e * 1000 + 1000]; s, a, s2 = r[..., :17], r[..., 17:23], r[..., 23:40]
            q, p = f(s, a, zs_net(en, s)); q2, p2 = f(s2, act(s2), zs_net(en, s2))
            return p - G * p2, r[..., -2] + G * q2 - q
        psi, miss = zip(*[brings(e) for e in episodes])
        push = torch.stack([(p * m[..., None]).sum(1) for p, m in zip(psi, miss)], 1); infos = [p.mT @ p for p in psi]
        size = sum((p * m[..., None]).square().sum(1) for p, m in zip(psi, miss)); each = sum(x.diagonal(dim1=1, dim2=2) for x in infos).clamp(min=1e-9); E = len(episodes)
        joint = (push.square().sum(1) - push.sum(1).square() / E) * E / (E - 1)
        hang = ((joint / each).sum(1) / (size / each).sum(1)).clamp(min=1); v = torch.stack(miss, 1).square().mean((1, 2)) * hang
        infos = [x / v[:, None, None] for x in infos]
        s = rows[:, torch.tensor(dice.integers(0, n, PL), device=dev), :17]; mu, zs = act(s), zs_net(en, s); q0, phi = f(s, mu, zs); J, m, b = [], [], []
        for e in torch.eye(6, device=dev):
            (qp, fp), (qm, fm) = f(s, mu + .03 * e, zs), f(s, mu - .03 * e, zs)
            J.append((fp - fm) / .06), m.append((qp - qm) / .06), b.append(-(qp + qm - 2 * q0) / .0009)
        J, m, b = (torch.stack(x, 2) for x in (J, m, b))
        def worth(N, before, ahead):
            """Omega and C after ``before`` (the information of N rows), rows ahead bringing ``ahead`` a turn"""
            mid, length = clock(N, LIFE - N); C = inverse(before)
            return omega(C, torch.stack([inverse(before + t * ahead) for t in mid]), torch.from_numpy(length), ahead, J, (1 - G) * phi, m, mu, b, v), C
        price = lambda p, OC: ((p @ OC[0]) * p).sum(-1) / (v[:, None] + ((p @ OC[1]) * p).sum(-1))
        mean = sum(infos) / (E * 1000)
    def slope(OC):
        a = mu.clone().requires_grad_(); g, = torch.autograd.grad(price(f(s, a, zs)[1] - G * phi, OC).sum(), a); return g.flatten(1)
    with torch.no_grad(): rules = dict(all=worth(n, n * mean, mean), last=worth(n, n * mean, infos[-1] / 1000), none=worth(n, n * mean, 0 * mean))
    lived = torch.cat(psi[::7], 1); P, S = {k: price(lived, x) for k, x in rules.items()}, {k: slope(x) for k, x in rules.items()}
    for k in ("last", "none"):
        like = [torch.corrcoef(torch.stack([P["all"][i], P[k][i]]))[0, 1].item() for i in range(2)]
        print(f"n {n} forecast {k} against all: size {say((P[k].mean(1) / P['all'].mean(1)).tolist())} rows alike {say(like)} slopes alike {say(torch.cosine_similarity(S['all'], S[k]).tolist())} slope size {say((S[k].norm(dim=1) / S['all'].norm(dim=1)).tolist())}", flush=True)
    for held in (1, 2, 4, 8, 16, 27):
        with torch.no_grad():
            sofar = sum(infos[:held]); a, c = worth(held * 1000, sofar, mean), worth(held * 1000 + 1000, sofar + infos[held], mean)
            seen, fresh = (tuple((price(p, c).sum(1) / price(p, a).sum(1)).tolist()) for p in (psi[held], psi[held + 1]))
            surprise = torch.stack([torch.corrcoef(torch.stack([price(psi[held + 1], a)[i], price(psi[held + 1], c)[i]]))[0, 1] for i in range(2)]).tolist()
        print(f"   {n} held {held} episodes, one more: price left of its own rows {say(seen)}, of the next episode's {say(fresh)}, next rows ranked alike {say(surprise)}, slopes alike {say(torch.cosine_similarity(slope(a), slope(c)).tolist())}", flush=True)
