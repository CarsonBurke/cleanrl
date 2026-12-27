# Does a belief over the weights of a model of MOVES foretell its own misses on episodes to come? (state, act) -> change of the 17 numbers seen, on lived rows, one step, nothing rolled out.
# Net 23-64-64-17 (ELU), numbers and changes in units of their spread over the fit rows. First n rows: the first 4/5 fit, the last 1/5 (whole episodes; at n = 1000 its last 200 turns) choose
# when to stop the net and, per output, the noise v by log score. Test: the 6 episodes lived after row n, touched by neither.
# Belief per output k: change_k = J_k w + noise, J_k the exact gradient in all weights that output reads (5,761), w ~ N(0, size^2 of the block) about nought; labels net + J_k w_net - ... as in what_is_v.py.
# Outputs are held apart: what one output says of shared weights isn't passed to another. "last": the readout alone, features taken as known.
# ratio = met / foretold squared miss; tenths by foretold variance within an output, then summed over the group. gain = log score over that of one spread per output (the mean miss on the held-out part).
# ahead: the belief at n, given the INPUTS of the rows up to the next n, foretells its miss there; met by the same features solved with those rows ("same"), or by the net refitted then ("refit").
# Contact is read by setting the simulator to each test row: measurement only.
import sys, math, copy, numpy as np, torch, torch.nn.functional as F, gymnasium as gym, mujoco
sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime
configure_runtime(); dev, dd = "cuda", torch.double
life, ns, W = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(",")], 64
rows = torch.load("/var/tmp/oab/leak/kept_300000.pt", weights_only=False, mmap=True, map_location="cpu")["rows"][life].double()
X, Y = rows[:, :23].to(dev), (rows[:, 23:40] - rows[:, :17]).to(dev); GROUPS = dict(positions=slice(0, 8), velocities=slice(8, 17)); GRID = [10 ** (-x / 2) for x in range(1, 15)]
say = lambda x: " ".join(f"{y:.2g}" for y in x)

def contacts(first, last):
    """0 none in the turn, 1 the same feet throughout, 2 touches or lets go; and how far the simulator so set lands from the row"""
    env = gym.make("HalfCheetah-v4").unwrapped; env.reset(seed=0); m, d, out, off = env.model, env.data, [], []
    for r in rows[first:last].numpy():
        mujoco.mj_resetData(m, d); d.qpos[1:], d.qvel[:] = r[:8], r[8:17]; d.ctrl[:] = r[17:23]; sets = []
        for _ in range(5):
            mujoco.mj_step(m, d); sets.append(frozenset((c.geom1, c.geom2) for c in d.contact))
        out.append(0 if not any(sets) else 1 if len(set(sets)) == 1 else 2); off.append(np.abs(np.concatenate([d.qpos[1:], d.qvel]) - r[23:40]).max())
    return torch.tensor(out, device=dev), np.median(off)

def net(p, x):
    h1 = F.elu(x @ p[0] + p[1]); h2 = F.elu(h1 @ p[2] + p[3]); return h2 @ p[4] + p[5], h1, h2

def train(x, y, xh, yh, width):
    g = torch.Generator(dev).manual_seed(1); lay = lambda a, b: torch.randn(a, b, device=dev, generator=g) / math.sqrt(a)
    p = [lay(23, width), torch.zeros(1, width, device=dev), lay(width, width), torch.zeros(1, width, device=dev), lay(width, 17), torch.zeros(1, 17, device=dev)]
    p = [z.requires_grad_() for z in p]; opt = torch.optim.Adam(p, lr=1e-3, fused=True); steps = 20000; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); best = (1e9, None)
    x, y, xh, yh = (z.float() for z in (x, y, xh, yh))
    for t in range(1, steps + 1):
        i = torch.randint(0, len(x), (256,), device=dev, generator=g); loss = (net(p, x[i])[0] - y[i]).square().mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if t % 1000 == 0:
            with torch.no_grad(): miss = (net(p, xh)[0] - yh).square().mean().item()
            if miss < best[0]: best = (miss, [z.detach().double().clone() for z in p], t)
    return best[1], best[2]

def slopes(p, size, x, k, last):
    """(rows, weights) gradient of output k in units of the prior, and the net's output"""
    out, h1, h2 = net(p, x); one = torch.ones_like(x[:, :1]); back = torch.cat([h2 * size[4], one * size[5]], 1)
    if last: return back, out[:, k]
    d2 = p[4][:, k] * torch.where(h2 > 0, 1., h2 + 1); d1 = (d2 @ p[2].T) * torch.where(h1 > 0, 1., h1 + 1)
    outer = lambda a, b: (a[:, :, None] * b[:, None]).flatten(1)
    return torch.cat([outer(torch.cat([x * size[0], one * size[1]], 1), d1), outer(torch.cat([h1 * size[2], one * size[3]], 1), d2), back], 1), out[:, k]

class Belief:
    def __init__(self, p, k, last):
        self.p, self.k, self.last, self.size = p, k, last, [z.square().mean().sqrt().clamp(min=1e-6) for z in p]
        s = self.size; unit = lambda a, i: (a / s[i]).flatten()
        whole = [torch.cat([p[0], p[1]]) / torch.cat([s[0].expand(23, 1), s[1].expand(1, 1)]), torch.cat([p[2], p[3]]) / torch.cat([s[2].expand(W, 1), s[3].expand(1, 1)])]
        read = torch.cat([unit(p[4][:, k], 4), unit(p[5][:, k], 5)]); self.w = read if last else torch.cat([whole[0].flatten(), whole[1].flatten(), read])
        self.A, self.b = 0., 0.
    def see(self, x, y):
        for a, b in zip(x.split(4000), y[:, self.k].split(4000)):
            J, q = slopes(self.p, self.size, a, self.k, self.last); self.A, self.b = self.A + J.T @ J, self.b + J.T @ (b - q + J @ self.w)
        return self
    def tell(self, x, y, v):
        L = torch.linalg.cholesky(self.A / v + torch.eye(len(self.b), device=dev, dtype=dd)); w = torch.cholesky_solve(self.b[:, None] / v, L)[:, 0]; miss, var = [], []
        for a, b in zip(x.split(3000), y[:, self.k].split(3000)):
            J, q = slopes(self.p, self.size, a, self.k, self.last); miss.append(b - q - J @ (w - self.w)); var.append(torch.linalg.solve_triangular(L, J.T, upper=False).square().sum(0))
        return torch.cat(miss), torch.cat(var)

score = lambda miss, s: -.5 * ((2 * math.pi * s).log() + miss.square() / s)
def report(name, miss, know, noise, flat, kinds):  # (rows, 17) each; noise, flat (17,)
    s = know + noise
    for g, at in GROUPS.items():
        m, f, k = miss[:, at].square(), s[:, at], know[:, at]; order = f.argsort(0); M, S = m.gather(0, order), f.gather(0, order); cut = lambda z: torch.stack([c.sum() for c in z.chunk(10)])
        z = (m / f).sqrt(); gain = score(miss[:, at], f).mean() - score(miss[:, at], flat[at].expand_as(f)).mean()
        by = " ".join(f"{t} {(kinds == i).double().mean():.2f}: {m[kinds == i].mean():.3g}/{f[kinds == i].mean():.3g} unsure {k[kinds == i].mean():.2g};" for i, t in enumerate(("free", "steady", "changing")) if (kinds == i).any())
        top = lambda q: (kinds[q.argsort(0)[-len(q) // 10 :]] == 2).double().mean()
        print(f"   {name} {g}: met {m.mean():.3g} foretold {f.mean():.3g} ratio {(m.mean() / f.mean()):.2f} (noise {noise[at].mean():.2g}, unsure {k.mean():.2g}) tenths {say((cut(M) / cut(S)).tolist())} | foretold top/bottom tenth {(cut(S)[-1] / cut(S)[0]):.3g}, met {(cut(M)[-1] / cut(M)[0]):.3g} | "
              f"within 1, 2 spreads {(z < 1).double().mean():.2f} {(z < 2).double().mean():.2f} | gain {gain:.2f} | contact {by} changing among the tenth most unsure {top(k):.2f}, most missed {top(m):.2f}", flush=True)

fits, foretold = {}, None
for j, n in enumerate(ns):
    cutat = 800 if n == 1000 else n - max(1000, n // 5 // 1000 * 1000); test = slice(n, n + 6000); kinds, off = contacts(n, n + 6000)
    mx, sx, my, sy = X[:cutat].mean(0), X[:cutat].std(0), Y[:cutat].mean(0), Y[:cutat].std(0); norm = lambda s, u=(mx, sx, my, sy): ((X[s] - u[0]) / u[1], (Y[s] - u[2]) / u[3])
    fit, hold, seen = norm(slice(0, cutat)), norm(slice(cutat, n)), norm(test); p, stop = train(*fit, *hold, W); wide, _ = train(*fit, *hold, 256)
    raw = lambda m: (m * sy).square()  # to compare ages: in units of the spread of changes over the whole life
    whole = Y.std(0); unit = (sy / whole).square(); per = lambda m2: "/".join(f"{(m2 * unit)[:, at].mean():.3g}" for at in GROUPS.values())
    e, ew, start = seen[1] - net(p, seen[0])[0], seen[1] - net(wide, seen[0])[0], seen[1]
    print(f"life {life} n {n}, fitted {cutat}, net stopped {stop}, simulator set to a row lands within {off:.2g}; unseen miss^2 positions/velocities in units of the whole life's changes: no model {per(start.square())}, net {per(e.square())}, net of 256 {per(ew.square())}; share of turns whose contact changes {(kinds == 2).double().mean():.2f}", flush=True)
    kept = {}
    for name in ("all weights", "last"):
        miss, know, noise, flat, B = [], [], [], [], []
        for k in range(17):
            b = Belief(p, k, name == "last").see(*fit); tried = [(score(m, u + v).mean().item(), v, m) for v in GRID for m, u in [b.tell(*hold, v)]]; _, v, m = max(tried, key=lambda t: t[0])
            a, u = b.tell(*seen, v); miss.append(a), know.append(u), noise.append(v), flat.append(m.square().mean()); B.append(b) if name == "all weights" else None
        noise, flat = torch.tensor(noise, device=dev, dtype=dd), torch.stack(flat); miss, know = torch.stack(miss, 1), torch.stack(know, 1); report(name, miss, know, noise, flat, kinds)
        print(f"      {name}: v by output {say(noise.tolist())}; in the whole life's units met {per(miss.square())} foretold {per(know + noise)}", flush=True)
        if name == "all weights": kept = dict(B=B, noise=noise, met=miss.square() * unit)
    if foretold is not None: print(f"      ahead from {ns[j - 1]}: foretold {foretold[0]}, met by the same features {foretold[1]}, by features refitted {per(miss.square() * 0 + kept['met'] / unit)}", flush=True)
    if j + 1 < len(ns):
        m2 = ns[j + 1]; cut2 = m2 - max(1000, m2 // 5 // 1000 * 1000); more, then = norm(slice(cutat, cut2)), norm(slice(m2, m2 + 6000)); a, u = zip(*[b.see(*more).tell(*then, v) for b, v in zip(kept["B"], kept["noise"].tolist())])
        foretold = (per(torch.stack(u, 1) + kept["noise"]), per(torch.stack(a, 1).square()))
    del kept; torch.cuda.empty_cache()
