# Does writing ONE lived row (x, a, x') teach the belief how the ACT changes the move there, and by as much as it foretells? Exact belief and 1,024 net of moves_rich.py, v per output as moves_power.py picked it.
# 2,000 unseen rows: 100 spread through each of the 20 episodes after n. One step only; the simulator is set to a row to measure the true slope and is never used by the belief.
# J = d(change)/d(act), 17 x 6, outputs and acts in units of their spread. Belief's move f(z) = net - J_w w_net + k(z, X) alpha; c(z, z0) = k(z, z0) - k_z' A k_z0; q = c(z0, z0); A = (K + v)^-1.
# The exact write of row z0 adds g(z) m, g(z) = c(z, z0) / (q + v), m its miss; the slope moves by g' m, g' = dg/da at z0. Met fall = |e|^2 - |e - g' m|^2, e the slope's error before.
# Foretold fall. plain: |dc/da|^2 / (q + v). noise-free: the ridge answer's true errors have covariance r(z, z') = c - v (A k_z).(A k_z'), so C [2 g'.dr/da - |g'|^2 r(z0, z0)],
#   C = mean of miss^2 / r(z, z) on the calibration episodes, one per output as in (d) of moves_power.py. Printed with C = 1 too.
# Control: the same write with the row's miss given a random sign (one sign per row). Nearby: the 10 nearest later rows of the episode, their one-step miss^2 before less after, the same formulas without the slopes.
# True J: central differences, act step 0.001 (kept inside [-1, 1]). near: a step of 0.05 in some act changes which feet touch in some of the 5 substeps. smooth: it doesn't, and slopes at 0.05 and 0.001 agree within 10 percent. other: the rest.
# Pass, set beforehand: on smooth rows in both lives the met fall is above nought by two standard errors (episodes as clusters), and met/foretold pooled is in [1/2, 2]; judged for each form, noise-free being the candidate.
#   moves_slope.py LIFE N [read]
import sys
sys.argv = [sys.argv[0], *sys.argv[1:3], "exact", *sys.argv[3:]]
exec(open("benchmarks/session_theory_v1/belief/update_price/moves_rich.py").read().split("\nfor n in ns:")[0])
n = ns[0]; FILE = f"/var/tmp/oab/leak/slope_{life}_{n}.pt"; EPISODES, EACH, NEAR = 20, 100, 10

def true_slopes(at):
    """(rows, 17, 6) at steps .001 and .05 in raw units, whether the feet that touch change at .05, and how far the unmoved simulator lands from the row"""
    env = gym.make("HalfCheetah-v4").unwrapped; env.reset(seed=0); m, d = env.model, env.data; J, flips, off = np.zeros((2, len(at), 17, 6)), np.zeros(len(at), bool), []
    def go(r, a):
        mujoco.mj_resetData(m, d); d.qpos[1:], d.qvel[:], d.ctrl[:] = r[:8], r[8:17], a; feet = []
        for _ in range(5): mujoco.mj_step(m, d); feet.append(frozenset((c.geom1, c.geom2) for c in d.contact))
        return np.concatenate([d.qpos[1:], d.qvel]), feet
    for i, r in enumerate(rows[at].numpy()):
        mid, feet = go(r, r[17:23]); off.append(np.abs(mid - r[23:40]).max())
        for h, step in enumerate((.001, .05)):
            for j in range(6):
                up, down = r[17:23].copy(), r[17:23].copy(); up[j], down[j] = min(1, up[j] + step), max(-1, down[j] - step)
                (a, fa), (b, fb) = go(r, up), go(r, down); J[h, i, :, j] = (a - b) / (up[j] - down[j]); flips[i] |= h == 1 and (fa != feet or fb != feet)
    return torch.tensor(J, device=dev), torch.tensor(flips), np.median(off)

class Slope(Exact):
    def pair(self, x, z):  # k(x_i, z_i)
        (a, b), k, s = (parts(self.p, x), parts(self.p, z)), self.k, self.s; da, db = back(self.p, a, k), back(self.p, b, k); dot = lambda u, w: (u * w).sum(1)
        return (dot(x, z) * s[0] + s[1]) * dot(da[0], db[0]) + (dot(a[1], b[1]) * s[2] + s[3]) * dot(da[1], db[1]) + dot(a[2], b[2]) * s[4] + s[5]
    def cross(self, x): t = parts(self.p, x); return self.kernel(x, t, back(self.p, t, self.k)), t
    def mean(self, x):
        K, t = self.cross(x); return t[0][:, self.k] - along(self.p, x, t, self.k) + K @ self.alpha
    def ready(self, v): assert self.solve(v); self.alpha = torch.linalg.solve_triangular(self.L.T, self.z, upper=True)[:, 0]; return self
    def slope(self, x, fn):  # d fn(x)_i / d act_i
        x = x.clone().requires_grad_(); return torch.autograd.grad(fn(x).sum(), x)[0][:, 17:23]

def fit_and_save():
    held = max(1000, n // 5 // 1000 * 1000); cutat, mid = n - held, n - held // 2000 * 1000
    mx, sx, my, sy = X[:cutat].mean(0), X[:cutat].std(0), Y[:cutat].mean(0), Y[:cutat].std(0); norm = lambda s: ((X[s] - mx) / sx, (Y[s] - my) / sy)
    fit, hold, cal = norm(slice(0, cutat)), norm(slice(cutat, mid)), norm(slice(max(mid, n - 6000), n)); p, stop = train(*fit, *hold, WIDTH)
    pick = torch.linspace(0, cutat - 1, min(MOST, cutat), device=dev).long(); fit = [z[pick] for z in fit]
    at = (n + 1000 * torch.arange(EPISODES)[:, None] + torch.linspace(5, 985, EACH).long()).flatten(); x0, y0 = norm(at.to(dev)); N = len(at)
    later = torch.stack([i + 1 + torch.cdist(x0[j : j + 1], norm(slice(i + 1, i // 1000 * 1000 + 1000))[0])[0].topk(NEAR, largest=False).indices.cpu() for j, i in enumerate(at.tolist())]); x1, y1 = norm(later.flatten().to(dev))
    J, flips, off = true_slopes(at); J = J * sx[17:23] / sy[:, None]; J, wide = J; rough = (wide - J).flatten(1).norm(dim=1) / J.flatten(1).norm(dim=1); kind = torch.where(flips, 1, torch.where(rough.cpu() > .1, 2, 0))
    print(f"life {life} n {n}: rows in the belief {len(pick)}, net stopped {stop}, simulator lands within {off:.2g}; smooth {(kind == 0).double().mean():.2f} near {(kind == 1).double().mean():.2f} other {(kind == 2).double().mean():.2f}", flush=True)
    vs = torch.load(f"/var/tmp/oab/leak/power_{life}_{n}.pt", weights_only=False)["noise"][0]; keep = {}
    def put(name, i, k, z): keep.setdefault(name, torch.zeros(N, 17, *z.shape[1:], dtype=dd))[i.cpu(), k] = z.cpu()
    sign = (torch.randint(0, 2, (N,), generator=torch.Generator().manual_seed(0)) * 2 - 1).double(); C = torch.zeros(17, dtype=dd)
    for k in range(17):
        v = vs[k].item(); b = Slope(p, *fit, k).ready(v)
        for i in torch.arange(N, device=dev).split(500):
            x, wide1 = x0[i], x1.view(N, NEAR, 23)[i]; K = b.cross(x)[0]; B = torch.cholesky_solve(K.T, b.L); D = torch.cholesky_solve(B, b.L)
            q = b.pair(x, x) - (K.T * B).sum(0); r = q - v * B.square().sum(0); m = y0[i, k] - b.mean(x)
            dk = b.slope(x, lambda z: b.pair(z, x) - (b.cross(z)[0].T * B).sum(0)); dr = dk - v * b.slope(x, lambda z: (b.cross(z)[0].T * D).sum(0)); before = b.slope(x, b.mean)
            for name, z in dict(q=q, r=r, miss=m, dc=dk, dr=dr, slope=before, net=b.slope(x, lambda z: net(p, z)[0][:, k])).items(): put(name, i, k, z)
            ahead = []
            for j in range(NEAR):
                z = wide1[:, j]; K1 = b.cross(z)[0]; c1 = b.pair(z, x) - (K1.T * B).sum(0); r1 = c1 - v * (K1.T * D).sum(0); m1 = y1.view(N, NEAR, 17)[i, j, k] - b.mean(z)
                ahead.append((c1, r1, m1))
            for name, z in zip(('c1', 'r1', 'm1'), zip(*ahead)): put(name, i, k, torch.stack(z, 1))
        ratio = []
        for i in pieces(len(cal[0]), 1000):
            K = b.cross(cal[0][i])[0]; B = torch.cholesky_solve(K.T, b.L); ratio.append((cal[1][i, k] - b.mean(cal[0][i])).square() / (b.pair(cal[0][i], cal[0][i]) - (K.T * B).sum(0) - v * B.square().sum(0)))
        C[k] = torch.cat(ratio).mean()
        if k == 0:  # the write by formula against solving again with the row added; the slope against differences
            z, h = x0[:1], 1e-5; e = torch.zeros(6, 23, device=dev, dtype=dd); e[range(6), range(17, 23)] = h; diff = (b.mean(z + e) - b.mean(z - e)) / (2 * h); was = keep["slope"][0, 0]
            by = keep["dc"][0, 0] / (keep["q"][0, 0] + v) * keep["miss"][0, 0]; del b, B, K; torch.cuda.empty_cache()
            b = Slope(p, torch.cat([fit[0], z]), torch.cat([fit[1], y0[:1]]), 0).ready(v); now = b.slope(z, b.mean)[0].cpu() - was
            print(f"   check: slope off differences by {(diff.cpu() - was).norm() / was.norm():.1e}, write off a full solve by {(now - by).norm() / by.norm():.1e}", flush=True)
        J_, e = J[:, k].cpu(), (J[:, k].cpu() - keep["slope"][:, k])
        print(f"   output {k}: v {v:.0e} C {C[k]:.3g}; slope error/size {(e.square().sum() / J_.square().sum()).sqrt():.2f}, the net's own {((J_ - keep['net'][:, k]).square().sum() / J_.square().sum()).sqrt():.2f}", flush=True)
        del b; torch.cuda.empty_cache()
    torch.save(dict(**keep, J=J.cpu(), kind=kind, rough=rough.cpu(), sign=sign, C=C, v=vs, at=at, later=later), FILE)

def read():
    d = torch.load(FILE, weights_only=False); q, r, m, v, C = d["q"], d["r"], d["miss"], d["v"], d["C"]; ep, sq = d["at"] // 1000, lambda z: z.square().sum(-1); e = d["J"] - d["slope"]; g = d["dc"] / (q + v)[..., None]; g1 = d["c1"] / (q + v)[..., None]
    fall = lambda m: sq(e) - sq(e - g * m[..., None]); fall1 = lambda m: (d["m1"].square() - (d["m1"] - g1 * m[..., None]).square()).mean(-1); flipped = m * d["sign"][:, None]
    free = 2 * (g * d["dr"]).sum(-1) - sq(g) * r; free1 = (2 * g1 * d["r1"] - g1.square() * r[..., None]).mean(-1)
    tables = dict(slope=(fall(m), fall(flipped), sq(d["dc"]) / (q + v), free * C, free), nearby=(fall1(m), fall1(flipped), (d["c1"].square() / (q + v)[..., None]).mean(-1), free1 * C, free1))
    print(f"== life {life} n {n}, sums over 17 outputs, means over rows; clusters {EPISODES} episodes")
    for name, side in (("smooth", d["kind"] == 0), ("near", d["kind"] == 1), ("other", d["kind"] == 2), ("smooth, first 6 episodes", (d["kind"] == 0) & (ep < ep[0] + 6))):
        if side.sum() < 100: print(f"   {name}: only {side.sum()} rows"); continue
        size, was = sq(d["J"])[side], sq(e)[side]; print(f"   {name} ({side.sum()} rows): slope error/size {(was.sum() / size.sum()).sqrt():.2f} (positions {(was[:, :8].sum() / size[:, :8].sum()).sqrt():.2f}, velocities {(was[:, 8:].sum() / size[:, 8:].sum()).sqrt():.2f}; the net's own {(sq(d['J'] - d['net'])[side].sum() / size.sum()).sqrt():.2f}); squared error before {was.sum(1).mean():.3g}")
        def tell(z):
            w = z[side].sum(1); one = torch.stack([w[ep[side] == i].sum() for i in ep[side].unique()]); c = len(one); mean = w.mean(); se = ((one - mean * torch.stack([(ep[side] == i).sum() for i in ep[side].unique()])).square().sum() * c / (c - 1)).sqrt() / len(w)
            return mean.item(), se.item()
        for what, (met, control, *told) in tables.items():
            a, s = tell(met); b, t = tell(control); print(f"      {what}: met fall {a:.3g} +- {s:.2g} ({a / s:.1f} se); random sign {b:.3g} +- {t:.2g} ({b / t:.1f} se)")
            for label, f in zip(("plain", "noise-free", "noise-free, C = 1"), told):
                w = tell(f)[0]; order = f[side].argsort(0); cut = lambda z: torch.stack([c.sum() for c in z[side].gather(0, order).chunk(10)])
                print(f"         {label}: foretold {w:.3g}, met/foretold {a / w:.2f}, tenths {say((cut(met) / cut(f)).tolist())} | share of all met by tenth {say((cut(met) / met[side].sum()).tolist())}" + (f" -> {'PASSES' if a > 2 * s and .5 <= a / w <= 2 else 'fails'}" if what == "slope" and name == "smooth" else ""), flush=True)
        met, f = tables["slope"][0][side], tables["slope"][3][side]; print(f"      slope by output, met/foretold noise-free: {say((met.sum(0) / f.sum(0)).tolist())}")

if "read" not in sys.argv: fit_and_save()
read()
