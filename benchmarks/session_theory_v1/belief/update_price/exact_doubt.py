# The doubt of all critic weights with no sketch, and whether it foretells how far the slopes in the acts then move.
# dQ/dW of a layer is (what it reads) x (what it passes back), so an inner product of two rows' gradients is a product of two small ones, summed over layers
# (Astra). Rows psi = f(s,a) - g f(s',mu(s')) and slopes j = (f(mu+h) - f(mu-h))/2h are both signed pairs of evaluations, so psi.psi', psi.j and j.j are exact and
# j'(1 + t F)^-1 j = j.j - u'(v N/t + K)^-1 u, u = X j, K = X X', is solved outright. N lived rows stand for all t of them (two N show what that costs).
# Same places, rows and prior readings as all_weights_doubt.py. "moved / foretold": mean square change of the same slopes by the next kept network over
# j'(C_now - C_then)j. One would be a doubt of the right size. Changed targets and lagging fits also move them, so above one does not by itself convict the prior.
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_stack import NETS, actor_net, avg_l1_norm, critic_net, kind, layouts, views, zs_net, zsa_net
configure_runtime(); dev, GAMMA, LIFE, h = "cuda", .99, 400000, .03
torch.manual_seed(0); tables = {n: t for n, (t, _) in layouts(17, 6, 18, 256, 256).items()}
node, mass = np.polynomial.hermite_e.hermegauss(61); node, mass = torch.tensor(node, device=dev), torch.tensor(mass / mass.sum(), device=dev)
want = torch.eye(18, device=dev, dtype=torch.double)[0]

def rise(m, var, act, bend):
    lo, hi = -1 - act, 1 - act
    def best(g):
        inside = torch.minimum(torch.maximum(g / bend.clamp(min=1e-9), lo), hi)
        return torch.stack([g * z - bend * z * z / 2 for z in (lo, hi, torch.where(bend > 0, inside, lo))]).amax(0)
    return sum(w * best(m + var.clamp(min=0).sqrt() * x) for x, w in zip(node, mass)) - best(m)

def load(n, life):
    kept = torch.load(f"/var/tmp/oab/leak/kept_{n}.pt", weights_only=False)
    one = lambda flat, net: [x.view(2, -1, *x.shape[1:])[life].reshape(-1, *x.shape[1:]).double() for x in views(flat.to(dev), tables[kind(net)], 4 if kind(net) == "critic" else 2)]
    return kept, {k: one(kept[k], k) for k in NETS}, one(kept["born"]["critic"], "critic")

def acting(net, s):
    wide = want.expand(1, len(s), -1)
    return actor_net(net["actor"], s[None], zs_net(net["fixed_encoder"], s[None]), wide)[0][0]

def layers(net, s, a):  # value, slope in the act, and per layer (what it reads, what it passes back), of the first twin
    enc, p = net["fixed_encoder"], net["critic"]; a = a.detach().requires_grad_()
    zs = zs_net(enc, s[None])[0].detach(); zsa = zsa_net(enc, zs[None], a[None])[0]; w = want.expand(len(s), -1); H = p[1].shape[-1]
    x0 = torch.cat([s, a, w], 1); y0 = x0 @ p[0][0][:, :H] + p[1][0]
    k0 = avg_l1_norm(y0); x1 = torch.cat([zsa, zs, w], 1); y1 = k0 @ p[2][0] + x1 @ p[4][0][:, :H] + p[3][0]
    k1 = F.elu(y1); y2 = k1 @ p[5][0] + p[6][0]; k2 = F.elu(y2); q = k2 @ p[7][0][:, 0] + p[8][0][0, 0]
    d0, d1, d2, slope = torch.autograd.grad(q.sum(), (y0, y1, y2, a))
    one = torch.ones(len(s), 1, device=dev, dtype=torch.double)
    return q.detach(), slope, [([x0.detach(), one], d0), ([k0.detach(), one, x1.detach()], d1), ([k1.detach(), one], d2), ([k2.detach(), one], one)]

def table(net, s, a): return layers(net, s, a)[2]
PLACE = [(0, 1), (2, 3, 4), (5, 6), (7, 8)]
def inner(A, B, scale):  # exact products of scaled gradients, all of A with all of B
    out = 0.
    for (xs, d), (ys, e), at in zip(A, B, PLACE):
        if any(scale[k] > 0 for k in at): out = out + (d @ e.T) * sum(scale[k] ** 2 * (x @ y.T) for x, y, k in zip(xs, ys, at) if scale[k] > 0)
    return out
def pairs(A, B, scale):  # A and B are lists of (sign, table)
    return sum(s * t * inner(a, b, scale) for s, a in A for t, b in B)
cut = lambda T, i: [([x[i] for x in xs], d[i]) for xs, d in T]

ns = [int(x) for x in sys.argv[1:]]
for at_n, n in enumerate(ns):
    for life in range(2):
        kept, net, born = load(n, life); critic, rows = net["critic"], kept["rows"][life].to(dev).double()
        dice = np.random.default_rng(7); eps = dice.permutation(n // 1000)[:30]; at = torch.tensor((eps[:, None] * 1000 + np.arange(0, 1000, 2)).ravel(), device=dev)
        S, A, S2, r = rows[at, :17], rows[at, 17:23], rows[at, 23:40], rows[at, -2]
        P = S[torch.tensor(dice.integers(0, len(S), 256), device=dev)]
        with torch.no_grad(): mu, A2 = acting(net, P), acting(net, S2)
        q1, _, T1 = layers(net, S, A); q2, _, T2 = layers(net, S2, A2); e = r + GAMMA * q2 - q1; v = e.var()
        m = layers(net, P, mu)[1]; E = torch.eye(6, device=dev, dtype=torch.double)
        bend = -torch.stack([(layers(net, P, mu + h * x)[1] - layers(net, P, mu - h * x)[1])[:, j] / (2 * h) for j, x in enumerate(E)], 1)
        many, acts = P.repeat_interleave(6, 0), mu.repeat_interleave(6, 0); step = h * E.repeat(len(P), 1)
        JT = [(1 / (2 * h), table(net, many, acts + step)), (-1 / (2 * h), table(net, many, acts - step))]
        then = None
        if at_n + 1 < len(ns): then = layers(load(ns[at_n + 1], life)[1], P, mu)[1]
        rms = lambda x: x.square().mean().sqrt().item()
        sizes, moved = [rms(x) for x in critic], [rms(x - b) for x, b in zip(critic, born)]
        sizes[7], moved[7] = rms(critic[7][..., :1]), rms(critic[7][..., :1] - born[7][..., :1])
        for name, scale in (("last layer, by size", [0.] * 7 + sizes[7:]), ("all weights, by size", sizes), ("all weights, by movement", moved)):
            JJ = torch.cat([pairs([(s, cut(T, i)) for s, T in JT], [(s, cut(T, i)) for s, T in JT], scale).diagonal() for i in torch.arange(len(many), device=dev).split(6)])
            K, U = [], []
            for i in torch.arange(len(S), device=dev).split(1500):
                mine = [(1., cut(T1, i)), (-GAMMA, cut(T2, i))]
                K.append(pairs(mine, [(1., T1), (-GAMMA, T2)], scale)); U.append(pairs(mine, JT, scale))
            K, U = torch.cat(K), torch.cat(U)
            each = (K * e[None]).mul_(e[:, None]).view(len(eps), 500, len(eps), 500).sum((1, 3))
            hang = ((each.trace() - each.sum() / len(eps)) * len(eps) / (len(eps) - 1) / (K.diagonal() * e * e).sum()).item(); del each
            for thin in (1, 3):
                pick = torch.arange(0, len(S), thin, device=dev); k, u = K[pick][:, pick], U[pick]
                for tag, noise in (("", v), (f" hang {hang:.1f}", v * max(hang, 1.))):
                    if thin > 1 and tag: continue
                    def left(t):
                        L = torch.linalg.cholesky(k + noise * len(pick) / t * torch.eye(len(pick), device=dev, dtype=torch.double))
                        return (JJ - torch.linalg.solve_triangular(L, u, upper=False).square().sum(0)).view(-1, 6)
                    now, end = left(n), left(LIFE); say = ""
                    if then is not None:
                        told = now - left(ns[at_n + 1]); change = (then - m).square()
                        say = f" | moved/foretold {change.mean() / told.mean():.3g}, by joint-place median {(change / told).median():.3g}"
                    print(f"{n} life {life} pay {kept['pay'][life] / 1000:.1f} | {name}{tag} rows {len(pick)}: rise {rise(m, now - end, mu, bend).sum(1).mean():.3g} (all resolved {rise(m, now, mu, bend).sum(1).mean():.3g})"
                          f", known/spread {(m.abs() / now.sqrt()).median():.2f}, doubt left {now.sum() / JJ.sum():.2g}, news/doubt {(now - end).sum() / now.sum():.2g}{say}", flush=True)
            del K, U, k, u; torch.cuda.empty_cache()
