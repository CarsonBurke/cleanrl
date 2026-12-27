# What is v, the critic's mean squared miss, made of? HalfCheetah has no chance in it. Kept lives; actor, encoder and targets held. First twin throughout.
# TRAIN: the critic goes on learning y = r + g Q_kept(s', mu(s')) (batches of 256, Adam 3e-4), as it stands ("on", rows of 4/5 of the episodes) and from its birth weights ("anew", the
#   same rows). Mean squared miss on rows trained on, on whole episodes left out, and on the episodes the life lived NEXT, which the kept critic never saw (none at 300k).
#   "own" is the miss once the bootstrap too is the new critic's; "lag" the present miss against TD7's lagged target; hang as the agent reads it.
# GAUSS: rows r = psi.w + rest, w ~ N(0, size^2) over all critic weights at the kept features, exact kernels. Labels e + psi.w_kept, so the prior is the birth prior and the episodes
#   left out are unseen but for the features. For each v (and hang h: C = (1 + rows/(v h))^-1): miss left on unseen episodes, against foretold v + psi'C psi, by tenths of psi'C psi.
import sys, numpy as np, torch
argv, sys.argv = sys.argv, sys.argv[:1]
sys.path[:0] = [".", "benchmarks/session_theory_v1/belief/update_price"]
import exact_doubt as X
from cleanrl.shared.td7_stack import critic_net, zs_net, zsa_net, actor_net
dev, G, dd = "cuda", .99, torch.double
say = lambda x: "/".join(f"{y:.3g}" for y in x)

def hang_of(K, e, E):  # as the agent's: how much bigger the summed pushes of an episode are than unlinked ones
    each = (K * e[None] * e[:, None]).view(E, len(e) // E, E, len(e) // E).sum((1, 3))
    return (((each.trace() - each.sum() / E) * E / (E - 1)) / (K.diagonal() * e * e).sum()).clamp(min=1).item()

def flat_answer(T, critic):  # gradient . present weights
    H, out = critic[1].shape[-1], 0
    for (xs, d), at in zip(T, X.PLACE):
        for x, k in zip(xs, at):
            W = critic[k][0][:, :H] if k in (0, 4) else critic[k][0][:, :1] if k >= 7 else critic[k][0]
            out = out + ((x @ W) * d).sum(1)
    return out

n = int(argv[1]); later = {30000: 100000, 100000: 300000}.get(n)
following = torch.load(f"/var/tmp/oab/leak/kept_{later}.pt", weights_only=False)["rows"] if later else None
for life in range(2):
    kept, net, born = X.load(n, life); rows = kept["rows"][life].to(dev).double()
    dice = np.random.default_rng(7); eps = dice.permutation(n // 1000); some = eps[:30]
    out, into = eps[: len(eps) // 5], eps[len(eps) // 5 :]; out30, into30 = some[:6], some[6:]
    turns = lambda e, step: torch.tensor((np.asarray(e)[:, None] * 1000 + np.arange(0, 1000, step)).ravel(), device=dev)
    fresh = None if following is None else following[life][n : n + 6000].to(dev).double()
    if fresh is not None and life == 0: assert torch.equal(following[0][:1000].cpu().float(), kept["rows"][0][:1000].cpu().float()), "not the same life"

    # ---- TRAIN, in singles
    f32 = {k: [x.float() for x in net[k]] for k in net}; w1 = X.want.float()
    def prepare(r):
        parts = []
        with torch.no_grad():
            for r in r.float().split(20000):
                s, a, s2, rew = r[None, :, :17], r[None, :, 17:23], r[None, :, 23:40], r[:, -2]; W = w1.expand(1, len(r), -1); e = f32["fixed_encoder"]; et = f32["fixed_encoder_target"]
                zs, z2 = zs_net(e, s), zs_net(e, s2); m = actor_net(f32["actor"], s2, z2, W)[0]
                zt = zs_net(et, s2); mt = actor_net(f32["actor_target"], s2, zt, W)[0]
                lag = rew + G * critic_net(f32["critic_target"], s2, mt, zsa_net(et, zt, mt), zt, W)[0, :, :, 0].amin(0)
                parts.append((s[0], a[0], zsa_net(e, zs, a)[0], zs[0], s2[0], m[0], zsa_net(e, z2, m)[0], z2[0], rew, lag))
        return [torch.cat(x) for x in zip(*parts)]
    def value(p, x, first):  # (rows,) of twin one, or both twins
        return critic_net(p, *(y[None] for y in (x[0], x[1], x[2], x[3]) if True), w1.expand(1, len(x[0]), -1))[0, :, :, 0] if first else critic_net(p, x[4][None], x[5][None], x[6][None], x[7][None], w1.expand(1, len(x[0]), -1))[0, :, :, 0]
    chunked = lambda p, x, first: torch.cat([value(p, [y[i : i + 20000] for y in x], first) for i in range(0, len(x[0]), 20000)], 1)
    look = lambda e: rows[turns(e[: 30], 3)]
    sets = dict(trained=prepare(look(into)), left_out=prepare(look(out)))
    if fresh is not None: sets["next"] = prepare(fresh)
    base = {}
    with torch.no_grad():
        for k, x in sets.items():
            q, q2 = chunked(f32["critic"], x, True), chunked(f32["critic"], x, False); y = x[8] + G * q2
            base[k] = y; now = (y[0] - q[0]).square().mean().item(); lag = (x[9] - q[0]).square().mean().item()
            print(f"{n} life {life} {k}: miss^2 now {now:.3g} (mean miss {(y[0] - q[0]).mean():.2g}), against lagged target {lag:.3g}, the two targets differ by {(x[9] - y[0]).square().mean():.3g}; spread^2 of y {y[0].var():.3g}, of pay {x[8].var():.3g}", flush=True)
    pool = prepare(rows[turns(into, 1)])
    with torch.no_grad(): aim = pool[8] + G * chunked(f32["critic"], pool, False)
    generator = torch.Generator(dev).manual_seed(1); refit = {}
    for name, start in (("on", f32["critic"]), ("anew", [x.float() for x in born])):
        p = [x.clone().requires_grad_() for x in start]; opt = torch.optim.Adam(p, lr=3e-4, fused=True); W = w1.expand(1, 256, -1)
        marks = [1000, 4000, 16000, 40000]
        for t in range(1, marks[-1] + 1):
            i = torch.randint(0, len(pool[0]), (256,), device=dev, generator=generator)
            loss = (critic_net(p, *(pool[j][i][None] for j in range(4)), W)[0, :, :, 0] - aim[:, i]).square().mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if t in marks:
                with torch.no_grad():
                    line = []
                    for k, x in sets.items():
                        q, q2 = chunked(p, x, True), chunked(p, x, False)
                        line.append(f"{k} {(base[k][0] - q[0]).square().mean():.3g} own {(x[8] + G * q2[0] - q[0]).square().mean():.3g}")
                print(f"   {name} {t} updates: " + ", ".join(line), flush=True)
        refit[name] = [x.detach().double() for x in p]
    del pool, aim; torch.cuda.empty_cache()

    # ---- hang before and after, and GAUSS
    sizes = [x.square().mean().sqrt().item() for x in net["critic"]]; sizes[7] = net["critic"][7][..., :1].square().mean().sqrt().item()
    def answers(r, critic=None):
        here = net if critic is None else {**net, "critic": critic}; s, a, s2 = r[:, :17], r[:, 17:23], r[:, 23:40]
        with torch.no_grad(): a2 = X.acting(net, s2)
        q, _, T1 = X.layers(here, s, a); q2, _, T2 = X.layers(here, s2, a2)
        return T1, T2, r[:, -2] + G * q2 - q
    def kernel(A, B):
        out = []
        for i in torch.arange(len(A[2]), device=dev).split(1500):
            out.append(X.pairs([(1., X.cut(A[0], i)), (-G, X.cut(A[1], i))], [(1., B[0]), (-G, B[1])], sizes))
        return torch.cat(out)
    train = answers(rows[turns(into30, 2)]); tests = dict(left_out=answers(rows[turns(out30, 2)]))
    if fresh is not None: tests["next"] = answers(fresh[::2])
    K = kernel(train, train); E = len(into30)
    line = f"{n} life {life} hang, rows 24 episodes: now {hang_of(K, train[2], E):.1f}"
    for name, c in refit.items():  # misses of the refit critics against the held target, pushes at the kept features
        def missed(r):
            with torch.no_grad():
                x = prepare(r); y = x[8] + G * chunked(f32["critic"], x, False)[0]; return (y - chunked([z.float() for z in c], x, True)[0]).double()
        e = missed(rows[turns(into30, 2)]); line += f", {name} trained {hang_of(K, e, E):.1f}"
    Kt = {k: kernel(x, train) for k, x in tests.items()}
    diag = {k: torch.cat([X.pairs([(1., X.cut(x[0], i)), (-G, X.cut(x[1], i))], [(1., X.cut(x[0], i)), (-G, X.cut(x[1], i))], sizes).diagonal() for i in torch.arange(len(x[2]), device=dev).split(1500)]) for k, x in tests.items()}
    label = lambda x: x[2] + flat_answer(x[0], net["critic"]) - G * flat_answer(x[1], net["critic"])
    y, now = label(train), train[2].square().mean().item(); eye = torch.eye(len(y), device=dev, dtype=dd)
    print(line + f" | prior spread^2 of psi.w {K.diagonal().mean():.3g}, of labels {y.square().mean():.3g}", flush=True)
    def fit(v):
        L = torch.linalg.cholesky(K + v * eye); z = torch.linalg.solve_triangular(L, y[:, None], upper=False); alpha = torch.linalg.solve_triangular(L.T, z, upper=True)[:, 0]
        evidence = (-.5 * z.square().sum() - L.diagonal().log().sum()).item() / len(y); left = v * alpha  # residual on train rows
        res = {}
        for k, x in tests.items():
            lev = diag[k] - torch.linalg.solve_triangular(L, Kt[k].T, upper=False).square().sum(0); res[k] = (label(x) - Kt[k] @ alpha, lev.clamp(min=0), x[2])
        return evidence, left, res
    def tenths(miss2, lev, v):
        order = lev.argsort().chunk(10); return f"foretold {say([(v + lev[i].mean()).item() for i in order])} | met {say([miss2[i].mean().item() for i in order])}"
    best = None
    for v in [now * x for x in (30, 10, 3, 1, .3, .1, .03, .01, .001)]:
        ev, left, res = fit(v); h = hang_of(K, left, E)
        txt = "; ".join(f"{k}: miss^2 {m.square().mean():.3g} foretold {v + lev.mean():.3g} (psi'C psi {lev.mean():.3g}, corr {torch.corrcoef(torch.stack([m.square(), lev]))[0, 1]:.2f}), kept critic's miss^2 {e.square().mean():.3g}" for k, (m, lev, e) in res.items())
        print(f"   v {v:.3g} ({v / now:.3g} of now): evidence a row {ev:.4f}, left on trained {left.square().mean():.3g} hang {h:.1f}; {txt}", flush=True)
        if best is None or ev > best[0]: best = (ev, v, h, left.square().mean().item())
    ev, v, h, left = best; hnow = hang_of(K, train[2], E)
    for tag, noise, count in (("present: v now, C by v x hang", now, now * hnow), ("v now, no hang", now, now), ("evidence's v", v, v), ("evidence's v, C by v x its hang", v, v * h)):
        _, _, res = fit(count)
        for k, (m, lev, e) in res.items():
            print(f"   {tag} ({noise:.3g}, {count:.3g}) {k}: refit {tenths(m.square(), lev, noise)}", flush=True)
            print(f"        the kept critic's own misses there {say([e.square()[i].mean().item() for i in lev.argsort().chunk(10)])}", flush=True)
    del K, Kt, eye; torch.cuda.empty_cache()
