# Does raw's exact Matern belief, as it stands after 10,000 rows, know how sure it is of the difference between two acts at one place, f(x, a') - f(x, a), across the whole box of acts? Varied lives, moves_local.py's 4,000 turns and saved laws; the simulator only measures.
# a is the act taken; a' = a + r u clipped to the box, u a random unit direction, r = .05, .1, .3, 1; and 8 acts uniform on the box. Mean and variance of the difference from one posterior over both points.
# Bar, set before running. Build on it: squared error / foretold in [1/2, 2] over all turns and in every fifth of its own foretold variance, for r = .3, 1 and uniform, both lives, for the whole move (17 outputs in spreads) and for forward velocity. Otherwise not good enough as it stands.
# Forward velocity is the one at the end of the turn; the pay uses its mean over the turn, which the rows do not hold. +- is over episodes.
#   moves_box.py LIFE [read]
import sys, math, time, numpy as np, torch
FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; dd = torch.double; life = int(sys.argv[1]); FILE = f"/var/tmp/oab/leak/box_varied_{life}.pt"; say = lambda x: " ".join(f"{y:.2g}" for y in x); R, FREE, SPEED = (.05, .1, .3, 1.), 8, 8; n = 10000
o = torch.load(f"/var/tmp/oab/leak/local_varied_{life}_10000.pt", weights_only=False); at, L = o["at"], o["laws"]; N = len(at); NAMES = [f"r {r:g}" for r in R] + ["uniform"]; SIDES = [slice(i, i + 1) for i in range(4)] + [slice(4, 4 + FREE)]

def run():
    import gymnasium as gym, mujoco
    sys.path.insert(0, "."); from cleanrl.shared.runtime import configure_runtime; configure_runtime(); dev = "cuda"; source = open(FOLDER + "moves_matern.py").read(); exec(source[source.index("class Matern"):source.index("def ahead")], globals()); begun = time.time()
    rows = torch.load("/var/tmp/oab/leak/varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")["rows"][life].double(); change = lambda r: r[:, 23:40] - r[:, :17]; r = rows[:8000]; mx, sx, my, sy = r[:, :23].mean(0), r[:, :23].std(0), change(r).mean(0), change(r).std(0)
    x, y = ((rows[:n, :23] - mx) / sx).to(dev), ((change(rows[:n]) - my) / sy).to(dev); q = rows[at]; g = torch.Generator().manual_seed(7); u = torch.randn(N, 4, 6, generator=g, dtype=dd); u = u / u.norm(dim=2, keepdim=True)
    acts = torch.cat([q[:, None, 17:23], (q[:, None, 17:23] + torch.tensor(R, dtype=dd)[:, None] * u).clamp(-1, 1), 2 * torch.rand(N, FREE, 6, generator=g, dtype=dd) - 1], 1); P = acts.shape[1]
    env = gym.make("HalfCheetah-v4").unwrapped; env.reset(seed=0); m, d = env.model, env.data; true = np.zeros((N, P, 17))
    for i, s in enumerate(q.numpy()):
        for j, a in enumerate(acts[i].numpy()): mujoco.mj_resetData(m, d); d.qpos[1:], d.qvel[:], d.ctrl[:] = s[:8], s[8:17], a; mujoco.mj_step(m, d, 5); true[i, j] = np.concatenate([d.qpos[1:], d.qvel])
        if i % 500 == 0: log.add_scalar("progress/turns_simulated", i, i)
    print(f"   simulator lands within {np.abs(true[:, 0] - q[:, 23:40].numpy()).max(1).mean():.1e} of the rows; {time.time() - begun:.0f} s", flush=True); true = (torch.tensor(true) - q[:, None, :17] - my) / sy
    z = torch.cat([q[:, None, :17].expand(N, P, 17), acts], 2); z = ((z - mx) / sx).to(dev); mean, level, var = torch.zeros(N, P, 17, dtype=dd), torch.zeros(N, P, 17, dtype=dd), torch.zeros(N, P, 17, dtype=dd); ulp = lambda v: 2. ** (v.abs().clamp(min=1e-30).log2().floor() - 23); w = rows[:n]; e2 = ulp(w).square() / 12; rounding = ((e2[:, 23:40] + e2[:, :17]).mean(0) / sy ** 2 + (e2[:, :23].mean(0) / sx ** 2).sum()).tolist()
    for k in range(17):
        v, l, a0 = L[k]["index"], L[k]["lengths"].to(dev), L[k]["a0"]; X = x / l; K = Matern.apply(gap2(X, X), v); K.diagonal().add_(rounding[k] + L[k]["jitter"]); C = torch.linalg.cholesky(K); del K; out = torch.linalg.solve_triangular(C, y[:, k : k + 1], upper=False)[:, 0]
        for i in torch.arange(N).split(200):
            b = len(i); p = (z[i] / l); V = torch.linalg.solve_triangular(C, Matern.apply(gap2(X, p.flatten(0, 1)), v), upper=False).view(n, b, P); mean[i, :, k] = torch.einsum("nbp,n->bp", V, out).cpu(); level[i, :, k] = a0 * (1 - V.square().sum(0)).clamp(min=0).cpu()
            var[i, :, k] = a0 * (2 - 2 * Matern.apply((p - p[:, :1]).square().sum(2), v) - (V - V[:, :, :1]).square().sum(0)).clamp(min=0).cpu()
        del C; log.add_scalar("progress/outputs_done", k + 1, k)
    print(f"   its misses on the act taken match the saved ones within {((true[:, 0] - mean[:, 0]) - o['miss']).abs().max():.0e}, variances within {(level[:, 0] / (torch.tensor([s['a0'] for s in L]) * o['q']) - 1).abs().max():.0e}; {time.time() - begun:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    keep = dict(true=true, mean=mean, level=level, var=var, acts=acts); torch.save(keep, FILE); return keep

def read(d, log=None):
    ep = at // 1000; err, gap = [(q[:, 1:] - q[:, :1]) for q in (d["true"] - d["mean"], d["true"])]; var = d["var"][:, 1:]; far = (d["acts"][:, 1:] - d["acts"][:, :1]).norm(dim=2); verdict = {}
    def ratio(p, r, who):
        v = p.sum() / r.sum(); u = torch.stack([(p - v * r)[who == i].sum() for i in who.unique()]) / r.sum(); return v.item(), (u.square().sum() * len(u) / max(len(u) - 1, 1)).sqrt().item()
    pm = lambda p: f"{p[0]:.2f} +- {p[1]:.2g}"; print(f"== raw's differences between two acts, varied life {life}, {N} turns")
    for part, pick in (("whole move", slice(0, 17)), ("forward velocity", slice(SPEED, SPEED + 1))):
        print(f"   {part}: squared error / foretold: all turns | by fifths of its own foretold variance, least first | error^2 / true difference^2")
        for j, (name, s) in enumerate(zip(NAMES, SIDES)):
            e, f, t = [q[:, s][..., pick].sum(2).flatten() for q in (err.square(), var, gap.square())]; who = ep[:, None].expand(N, s.stop - s.start).flatten(); whole = ratio(e, f, who); fifths = [ratio(e[p], f[p], who[p]) for p in f.argsort().chunk(5)]; ok = all(.5 <= q[0] <= 2 for q in [whole, *fifths]); verdict[part, name] = ok
            print(f"      {name} (moved {far[:, s].mean():.2g}): {pm(whole)} | {'; '.join(pm(q) for q in fifths)} | {pm(ratio(e, t, who))} -> {'PASSES' if ok else 'fails'}; foretold by fifth {say([f[p].mean().item() for p in f.argsort().chunk(5)])}")
            if log: tag = part.replace(" ", "_"); log.add_scalar(f"{tag}/error_over_foretold", whole[0], j); log.add_scalar(f"{tag}/error_over_true_difference", ratio(e, t, who)[0], j); [log.add_scalar(f"{tag}_fifths_of_own_variance/{name.replace(' ', '_')}", q[0], i) for i, q in enumerate(fifths)]
    print("   shares of |error| over 2 and 3 foretold spreads (a Gaussian: .0455, .0027), whole move by output, then forward velocity; and after its overall size is put right")
    for name, s in zip(NAMES, SIDES):
        line = []
        for pick in (slice(0, 17), slice(SPEED, SPEED + 1)):
            z2 = err[:, s][..., pick].square() / var[:, s][..., pick].clamp(min=1e-300); fair = z2 / z2.mean((0, 1)); who = ep[:, None, None].expand_as(z2).flatten(); line.append(" ".join(f"{((a := (q > c * c).double().flatten()).mean()):.4f}+-{ratio(a, torch.ones_like(a), who)[1]:.1g}" for q in (z2, fair) for c in (2, 3)))
        print(f"      {name}: {line[0]} | {line[1]}")
    print("   spread (sd of the log) of foretold variance over the 8 uniform acts at one place | across places, of the acts' mean log; middle ratio of the surest act's variance to the least sure at a place")
    for title, v in (("whole move, of the landing", d["level"][:, 5:].sum(2)), ("whole move, of the difference", d["var"][:, 5:].sum(2)), ("forward velocity, of the landing", d["level"][:, 5:, SPEED]), ("forward velocity, of the difference", d["var"][:, 5:, SPEED])): g = v.log(); print(f"      {title}: {g.var(1).mean().sqrt():.2f} | {(g.mean(1).var() - g.var(1).mean() / FREE).clamp(min=0).sqrt():.2f}; {(v.amin(1) / v.amax(1)).median():.2f}; uniform acts' variance over the taken act's {(v.mean() / (d['level'][:, 0].sum(1) if 'whole' in title else d['level'][:, 0, SPEED]).mean()):.2f}")
    print("   by the simulator's sorting (description only), whole move, smooth near other: " + "; ".join(f"{name} " + " ".join(f"{(err[o['kind'] == i][:, s].square().sum() / var[o['kind'] == i][:, s].sum()):.2f}" for i in range(3)) for name, s in zip(NAMES, SIDES)))
    good = all(v for (_, name), v in verdict.items() if name in NAMES[2:]); print(f"   life {life}, r >= .3 and uniform, both parts, all turns and all fifths: {'PASSES' if good else 'fails (' + ', '.join(f'{p} {q}' for (p, q), v in verdict.items() if not v and q in NAMES[2:]) + ')'}", flush=True)

if "read" in sys.argv: read(torch.load(FILE, weights_only=False))
else:
    from torch.utils.tensorboard import SummaryWriter
    log = SummaryWriter(f"runs/HalfCheetah-v4__moves_box_life{life}__1__{int(time.time())}"); read(run(), log); log.close()
