# How far does a critic think its acts could climb if its doubt were resolved, with doubt over its last layer against doubt over all its weights?
# Rows and networks of two plain lives (keep_lives.py). Features of a row: dQ/dw of one head, each weight measured in its layer's own size (two readings: size
# of the weights, or how far they have moved since birth), squeezed by random signs into d numbers (inner products are kept on average; three d show the
# error). C = (sum psi psi' / v + 1)^-1, psi = f(s,a) - g f(s',mu(s')). Foreseen rise a turn = mean over lived places of Sum over joints
# E max(g z - K z^2/2) - max(m z - K z^2/2), g ~ N(m, j'(C - C_end)j), z inside the act limits, C_end after the rows still to come. A measurement only.
import sys, numpy as np, torch
sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_stack import NETS, actor_net, critic_net, layouts, views, zs_net, zsa_net, kind
configure_runtime(); dev, GAMMA, LIFE = "cuda", .99, 400000
torch.manual_seed(0); tables = {n: t for n, (t, _) in layouts(17, 6, 18, 256, 256).items()}
node, mass = np.polynomial.hermite_e.hermegauss(61); node, mass = torch.tensor(node, device=dev), torch.tensor(mass / mass.sum(), device=dev)

def rise(m, var, act, bend):
    lo, hi = -1 - act, 1 - act
    def best(g):
        inside = torch.minimum(torch.maximum(g / bend.clamp(min=1e-9), lo), hi)
        return torch.stack([g * z - bend * z * z / 2 for z in (lo, hi, torch.where(bend > 0, inside, lo))]).amax(0)
    return sum(w * best(m + var.clamp(min=0).sqrt() * x) for x, w in zip(node, mass)) - best(m)

for n in [int(x) for x in sys.argv[1:]]:
    kept = torch.load(f"/var/tmp/oab/leak/kept_{n}.pt", weights_only=False)
    for life in range(2):
        one = lambda flat, net: [x.view(2, -1, *x.shape[1:])[life].reshape(-1, *x.shape[1:]) for x in views(flat.to(dev), tables[kind(net)], 4 if kind(net) == "critic" else 2)]
        net, born = {k: one(kept[k], k) for k in NETS}, one(kept["born"]["critic"], "critic")
        enc, critic, rows = net["fixed_encoder"], [x.detach() for x in net["critic"]], kept["rows"][life].to(dev)
        want = torch.eye(18, device=dev)[0]; wide = lambda s: want.expand(1, len(s), -1)
        with torch.no_grad():
            code = lambda s: zs_net(enc, s[None])[0]
            acting = lambda s: actor_net(net["actor"], s[None], code(s)[None], wide(s))[0][0]
        def q(params, s, zs, a):  # one row, first twin
            s, zs, a = s[None, None], zs[None, None], a[None, None]
            return critic_net(params, s, a, zsa_net(enc, zs, a), zs, want[None, None])[0, 0, 0, 0]
        grads = torch.func.vmap(torch.func.grad(q), in_dims=(None, 0, 0, 0))
        slope = torch.func.vmap(torch.func.grad(q, 3), in_dims=(None, 0, 0, 0))
        dice = np.random.default_rng(7); eps = dice.permutation(n // 1000)[:30]; at = torch.tensor((eps[:, None] * 1000 + np.arange(0, 1000, 2)).ravel(), device=dev)
        S, A, S2, r = rows[at, :17], rows[at, 17:23], rows[at, 23:40], rows[at, -2]
        P = S[torch.tensor(dice.integers(0, len(S), 256), device=dev)]
        size = sum(x.numel() for x in critic)
        with torch.no_grad():
            m = slope(critic, P, code(P), acting(P)).double(); mu = acting(P); h = .03
            bend = -torch.stack([(slope(critic, P, code(P), mu + h * e) - slope(critic, P, code(P), mu - h * e))[:, j] / (2 * h) for j, e in enumerate(torch.eye(6, device=dev))], 1).double()
            batches = torch.arange(len(S), device=dev).split(250)
            Q1 = torch.cat([torch.func.vmap(q, in_dims=(None, 0, 0, 0))(critic, S[i], code(S[i]), A[i]) for i in batches])
            Q2 = torch.cat([torch.func.vmap(q, in_dims=(None, 0, 0, 0))(critic, S2[i], code(S2[i]), acting(S2[i])) for i in batches])
        e = (r + GAMMA * Q2 - Q1).double(); by = e.view(len(eps), -1); v = e.var()
        def features(scale, d):
            gen = torch.Generator(dev).manual_seed(d); bucket = torch.randint(0, d, (size,), device=dev, generator=gen); sign = torch.randint(0, 2, (size,), device=dev, generator=gen) * 2. - 1
            weight = torch.cat([(s_ * torch.ones_like(x)).reshape(-1) for s_, x in zip(scale, critic)]) * sign
            def f(s, a):
                with torch.no_grad():
                    g = torch.cat([x.flatten(1) for x in grads(critic, s, code(s), a)], 1) * weight
                    return torch.zeros(len(s), d, device=dev).index_add_(1, bucket, g).double()
            return f
        rms = lambda x: x.square().mean().sqrt()
        # biases and weights of a layer share its scale; the pay column of the last layer is the first of its 18
        sizes, moved = [rms(x) for x in critic], [rms(x - b) for x, b in zip(critic, born)]
        sizes[7], moved[7] = rms(critic[7][..., :1]), rms(critic[7][..., :1] - born[7][..., :1])
        last = [0.] * 7
        for name, scale, ds in (("last layer, by size", last + sizes[7:], (1024,)), ("last layer, by movement", last + moved[7:], (1024,)), ("all weights, by size", sizes, (1024, 2048, 4096)), ("all weights, by movement", moved, (1024, 2048, 4096))):
            for d in ds:
                f = features(scale, d); G = torch.zeros(d, d, device=dev, dtype=torch.float32); push = []
                for i in batches:
                    psi = f(S[i], A[i]) - GAMMA * f(S2[i], acting(S2[i])); G += psi.float().mT @ psi.float(); push.append(psi * e[i, None])
                push = torch.cat(push).view(len(eps), -1, d); joint = push.sum(1); hang = ((joint - joint.mean(0)).square().sum(0) * len(eps) / (len(eps) - 1) / G.diagonal().double().clamp(min=1e-9)).sum() / (push.square().sum((0, 1)) / G.diagonal().double().clamp(min=1e-9)).sum()
                J = torch.stack([(f(P, mu + h * x) - f(P, mu - h * x)) / (2 * h) for x in torch.eye(6, device=dev)], 1)
                out = []
                for noise in (v, v * hang.clamp(min=1)):
                    F = G.double() / len(S) / noise; eye = torch.eye(d, device=dev, dtype=torch.double)
                    held = [torch.einsum("pjd,pjd->pj", J, torch.linalg.solve(eye + t * F, J.reshape(-1, d).T).T.view(J.shape)) for t in (n, LIFE)]
                    out.append(f"rise {rise(m, held[0] - held[1], mu.double(), bend).sum(1).mean():.3g} (all resolved {rise(m, held[0], mu.double(), bend).sum(1).mean():.3g}), slope known/spread {(m.abs() / held[0].sqrt()).median():.2f}")
                print(f"{n} life {life} pay {kept['pay'][life] / 1000:.1f} | {name} d {d}: {out[0]} | hang {hang:.1f}: {out[1]} | prior share of slope doubt left {(held[0].sum() / J.square().sum()):.2g}", flush=True)
