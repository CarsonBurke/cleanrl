# After what_is_v.py: which v foretells rows of episodes to come? Past = 24 episodes drawn from all but the last 6 lived; "latest" = those 6; "next" = the 6 lived after the life was kept
# (features, actor held; exact kernels, birth prior; label e + psi.w). Score: mean log chance of a row's label, normal with the foretold spread; higher is better.
# If the v best on "latest" is also best on "next", an agent can choose v from what it has. Then slopes in the acts at lived places: how far they moved to the next kept network, how far by
# mere further training on held targets, and what C foretells of its own spread (j'Cj) for each v.
import sys, math, numpy as np, torch
argv, sys.argv = sys.argv, sys.argv[:1]
sys.path[:0] = [".", "benchmarks/session_theory_v1/belief/update_price"]
import exact_doubt as X
from cleanrl.shared.td7_stack import critic_net, zs_net, zsa_net
dev, G, dd = "cuda", .99, torch.double
say = lambda x: "/".join(f"{y:.3g}" for y in x)
n = int(argv[1]); later = {30000: 100000, 100000: 300000}.get(n)
following = torch.load(f"/var/tmp/oab/leak/kept_{later}.pt", weights_only=False)["rows"] if later else None
for life in range(2):
    kept, net, _ = X.load(n, life); rows = kept["rows"][life].to(dev).double(); critic = net["critic"]; dice = np.random.default_rng(7)
    sizes = [x.square().mean().sqrt().item() for x in critic]; sizes[7] = critic[7][..., :1].square().mean().sqrt().item()
    def flat(T):
        H, out = critic[1].shape[-1], 0
        for (xs, d), at in zip(T, X.PLACE):
            for x, k in zip(xs, at):
                W = critic[k][0][:, :H] if k in (0, 4) else critic[k][0][:, :1] if k >= 7 else critic[k][0]; out = out + ((x @ W) * d).sum(1)
        return out
    def answers(r):
        s, a, s2 = r[:, :17], r[:, 17:23], r[:, 23:40]
        with torch.no_grad(): a2 = X.acting(net, s2)
        q, _, A = X.layers(net, s, a); q2, _, B = X.layers(net, s2, a2); e = r[:, -2] + G * q2 - q
        return [(1., A), (-G, B)], e, e + flat(A) - G * flat(B)
    cut = lambda S, i: [(s, X.cut(T, i)) for s, T in S]
    kernel = lambda A, B, m: torch.cat([X.pairs(cut(A, i), B, sizes) for i in torch.arange(m, device=dev).split(1500)])
    diagonal = lambda A, m: torch.cat([X.pairs(cut(A, i), cut(A, i), sizes).diagonal() for i in torch.arange(m, device=dev).split(1000)])
    turns = lambda e: torch.tensor((np.asarray(e)[:, None] * 1000 + np.arange(0, 1000, 2)).ravel(), device=dev)
    past = answers(rows[turns(dice.permutation(n // 1000 - 6)[:24])]); tests = dict(latest=answers(rows[turns(np.arange(n // 1000 - 6, n // 1000))]))
    if later: tests["next"] = answers(following[life][n : n + 6000 : 2].to(dev).double())
    P = rows[torch.tensor(dice.integers(0, n, 256), device=dev), :17]
    with torch.no_grad(): mu = X.acting(net, P)
    many, acts, h = P.repeat_interleave(6, 0), mu.repeat_interleave(6, 0), .03; step = h * torch.eye(6, device=dev, dtype=dd).repeat(256, 1)
    J = [(1 / (2 * h), X.table(net, many, acts + step)), (-1 / (2 * h), X.table(net, many, acts - step))]
    slope = lambda net: X.layers(net, P, mu)[1]; m0 = slope(net); moved = {}
    if later: moved["to the next kept network"] = (slope(X.load(later, life)[1]) - m0).square().mean().item()
    # further training on a held target, all past rows
    p = [x.float().clone().requires_grad_() for x in critic]; opt = torch.optim.Adam(p, lr=3e-4, fused=True); g = torch.Generator(dev).manual_seed(1); W = X.want.float()
    with torch.no_grad():
        pool = []
        for r in rows.split(20000):
            s, a, s2 = r[:, :17].float()[None], r[:, 17:23].float()[None], r[:, 23:40].float()[None]; e, c = [x.float() for x in net["fixed_encoder"]], [x.float() for x in critic]; w = W.expand(1, len(r), -1)
            a2 = X.acting(net, r[:, 23:40]).float()[None]; zs, z2 = zs_net(e, s), zs_net(e, s2)
            pool.append((s[0], a[0], zsa_net(e, zs, a)[0], zs[0], (r[:, -2].float() + G * critic_net(c, s2, a2, zsa_net(e, z2, a2), z2, w)[0, :, :, 0]).T))
        pool = [torch.cat(x) for x in zip(*pool)]
    for t in range(1, 10001):
        i = torch.randint(0, n, (256,), device=dev, generator=g); loss = (critic_net(p, *(pool[j][i][None] for j in range(4)), W.expand(1, 256, -1))[0, :, :, 0] - pool[4][i].T).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if t in (1000, 10000): moved[f"by {t} more updates on a held target"] = (slope({**net, "critic": [x.detach().double() for x in p]}) - m0).square().mean().item()
    del pool, p
    print(f"{n} life {life}: mean square change of slopes " + ", ".join(f"{k} {x:.3g}" for k, x in moved.items()) + f"; of the slopes themselves {m0.square().mean():.3g}", flush=True)
    M = len(past[1]); K = kernel(past[0], past[0], M); cross = {k: kernel(x[0], past[0], len(x[1])) for k, x in tests.items()}; own = {k: diagonal(x[0], len(x[1])) for k, x in tests.items()}
    U, JJ = kernel(J, past[0], len(many)), diagonal(J, len(many)); eye = torch.eye(M, device=dev, dtype=dd); now = past[1].square().mean().item()
    each = (K * past[1][None] * past[1][:, None]).view(24, 500, 24, 500).sum((1, 3)); hang = ((each.trace() - each.sum() / 24) * 24 / 23 / (K.diagonal() * past[1] ** 2).sum()).item(); del each
    rules = [(f"v now x hang {hang:.1f} in C, v now beside it", now, now * hang)] + [(f"{x:g} v now", now * x, now * x) for x in (3, 1, .5, .25, .12, .06, .03, .01, .003)]
    for name, noise, count in rules:
        L = torch.linalg.cholesky(K + count * eye); alpha = torch.cholesky_solve(past[2][:, None], L)[:, 0]; line = []
        for k, x in tests.items():
            lev = (own[k] - torch.linalg.solve_triangular(L, cross[k].T, upper=False).square().sum(0)).clamp(min=0); miss = (x[2] - cross[k] @ alpha).square(); s = noise + lev
            score = lambda miss: (-.5 * (2 * math.pi * s).log() - .5 * miss / s).mean().item(); order = lev.argsort().chunk(10)
            line.append(f"{k}: score {score(miss):.3f} (kept critic's misses {score(x[1].square()):.3f}), miss^2 {miss.mean():.3g} foretold {s.mean():.3g}, tenths foretold {say([s[i].mean().item() for i in order])} met {say([miss[i].mean().item() for i in order])} kept critic {say([x[1].square()[i].mean().item() for i in order])}")
        spread = (JJ - torch.linalg.solve_triangular(L, U.T, upper=False).square().sum(0)).mean().item()
        print(f"   {name} ({noise:.3g}, {count:.3g}): slopes' own spread^2 {spread:.3g} | " + " | ".join(line), flush=True)
    del K, cross, U, eye, L; torch.cuda.empty_cache()
