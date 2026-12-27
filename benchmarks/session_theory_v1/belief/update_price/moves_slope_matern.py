# Does writing ONE lived row (x, a, x') teach the exact no-noise belief of moves_matern.py ("raw, held") how the ACT changes the move there, and by as much as it foretells? One step, lived rows only.
# Belief: rows, units, repeats, lengths, index, amplitude a and rounding on the diagonal as in moves_matern.py; its first part and its climb are run again here (it doesn't save lengths).
# 2,000 unseen rows, 100 through each of the 20 episodes after n. The simulator, set to a row, measures the true slope only; the belief never uses it.
# J = d(change)/d(act), 17 x 6, in units of the spreads. Index over 1: the slope exists in mean square; analytic derivative of the kernel, against the simulator's central difference at an act step of .001.
# Index 1 or under: it doesn't exist, so J is the difference between the acts .05 above and below, over their distance, in belief and simulator alike. "all at .05" treats every output so. Acts stay inside [-1, 1].
# Any such J is linear in the move, so with c the belief's covariance (over a), rho the rounding, q = c(z0, z0): the write adds g m to J, g = c(J, z0) / (q + rho), m the row's miss.
#   met fall = |e|^2 - |e - g m|^2, e the slope's error before; foretold fall = a c(J, z0)^2 / (q + rho); foretold |e|^2 = a c(J, J).
# Control: the same write with the row's miss given a random sign (one a row). Nearby: the 10 nearest later rows of the episode, their one-step miss^2, before less after.
# near: a step of .05 in some act changes which feet touch in one of the 5 substeps. smooth: it doesn't, and J at .05 and at .001 agree within 10 percent (all 17 outputs together). other: the rest.
# Pass, set beforehand: on smooth rows, in both lives, met fall above nought by two standard errors (episodes as clusters), and met/foretold pooled in [1/2, 2].
#   moves_slope_matern.py LIFE N [read]
import sys
FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; FILE = f"/var/tmp/oab/leak/slope_matern_{sys.argv[1]}_{sys.argv[2]}.pt"; EPISODES, EACH, AFTER = 20, 100, 10

def true_slopes(at):
    """(2, rows, 17, 6) at steps .001 and .05 in raw units; whether a step of .05 changes the feet that touch; whether they change within the turn itself; how far the simulator lands from the row"""
    env = gym.make("HalfCheetah-v4").unwrapped; env.reset(seed=0); m, d = env.model, env.data; J, flips, turns, off = np.zeros((2, len(at), 17, 6)), np.zeros(len(at), bool), np.zeros(len(at), bool), []
    def go(r, a):
        mujoco.mj_resetData(m, d); d.qpos[1:], d.qvel[:], d.ctrl[:] = r[:8], r[8:17], a; feet = []
        for _ in range(5): mujoco.mj_step(m, d); feet.append(frozenset((c.geom1, c.geom2) for c in d.contact))
        return np.concatenate([d.qpos[1:], d.qvel]), feet
    for i, r in enumerate(rows[at].numpy()):
        mid, feet = go(r, r[17:23]); off.append(np.abs(mid - r[23:40]).max()); turns[i] = len(set(feet)) > 1
        for h, step in enumerate((.001, .05)):
            for j in range(6):
                up, down = r[17:23].copy(), r[17:23].copy(); up[j], down[j] = min(1, up[j] + step), max(-1, down[j] - step)
                (a, fa), (b, fb) = go(r, up), go(r, down); J[h, i, :, j] = (a - b) / (up[j] - down[j]); flips[i] |= h == 1 and (fa != feet or fb != feet)
    return torch.tensor(J), torch.tensor(flips), torch.tensor(turns), np.median(off)

def fit_and_save():
    exec(open(FOLDER + "moves_matern.py").read().split("\nfor k in range(17):")[0], globals()); base = turn
    at = (base + 1000 * torch.arange(EPISODES)[:, None] + torch.linspace(5, 985, EACH).long()).flatten(); N = len(at)
    norm = lambda s: (((r := rows[s].to(dev))[:, :23] - mx) / sx, (r[:, 23:40] - r[:, :17] - my) / sy)
    x0, y0 = norm(at); later = torch.stack([i + 1 + torch.cdist(x0[j : j + 1], norm(slice(i + 1, i // 1000 * 1000 + 1000))[0])[0].topk(AFTER, largest=False).indices.cpu() for j, i in enumerate(at.tolist())])
    x1, y1 = norm(later.flatten()); x1, y1 = x1.view(N, AFTER, 23), y1.view(N, AFTER, 17); acts = rows[at][:, 17:23].to(dev)
    J, flips, turns, off = true_slopes(at); J = J * (sx[17:23] / sy[:, None]).cpu(); rough = (J[1] - J[0]).flatten(1).norm(dim=1) / J[0].flatten(1).norm(dim=1); kind = torch.where(flips, 1, torch.where(rough > .1, 2, 0))
    up, down = x0[:, None].repeat(1, 6, 1), x0[:, None].repeat(1, 6, 1)
    for j in range(6): up[:, j, 17 + j], down[:, j, 17 + j] = [(z - mx[17 + j]) / sx[17 + j] for z in ((acts[:, j] + .05).clamp(max=1), (acts[:, j] - .05).clamp(min=-1))]
    apart = torch.stack([up[:, j, 17 + j] - down[:, j, 17 + j] for j in range(6)], 1); z = x0.clone().requires_grad_()
    nets_own = torch.stack([torch.autograd.grad(net(again, z)[0][:, k].sum(), z)[0][:, 17:23] for k in range(17)], 1).cpu()
    print(f"   {N} rows from {EPISODES} episodes, simulator lands within {off:.2g}; smooth {(kind == 0).double().mean():.2f} near {(kind == 1).double().mean():.2f} other {(kind == 2).double().mean():.2f}; contact changes within the turn {turns.double().mean():.2f}", flush=True)
    keep, index, size = {}, torch.zeros(17), torch.zeros(17, dtype=dd); edges = [0, half, mid, n]

    def look(R, out, seen, l, v, i):
        """for rows i: miss, q; J's belief, c(J, z0), c(J, J), analytic (index over 1) and at .05; nearby rows' miss and c(z1, z0); all over the amplitude"""
        corr = lambda a, b: Matern.apply(gap2(a, b), v); own = lambda d2: Matern.apply(d2, v); z, b = x0[i] / l, len(i); near, u, w = (x1[i] / l), up[i] / l, down[i] / l; flat = lambda q: q.reshape(-1, 23)
        right = [corr(seen, z), corr(seen, flat(near)), (corr(seen, flat(u)) - corr(seen, flat(w))) / apart[i].flatten()]
        if v > 1: g = -v / (v - 1) * Matern.apply(gap2(seen, z) * v / (v - 1), v - 1); right.append((g[:, :, None] * (z[None, :, 17:] - seen[:, None, 17:]) / l[17:]).flatten(1))  # d/d(distance^2) of Matern v is Matern v - 1
        B = torch.cat(right, 1); V = torch.zeros_like(B)
        for r in R: a = slice(r.shape[1] - len(r), r.shape[1]); V[a] = torch.linalg.solve_triangular(r[:, a], B[a] - r[:, : a.start] @ V[: a.start], upper=False)
        parts = V.split([q.shape[1] for q in right], 1); V0, said = parts[0], [(q * out[:, None]).sum(0) for q in parts]; square = lambda q: q.square().sum(-1)
        V1, VD = parts[1].view(-1, b, AFTER), [q.view(-1, b, 6) for q in parts[2:]]; with0 = lambda q: (q * V0[:, :, None]).sum(0)
        start = [(own(square(u - z[:, None])) - own(square(w - z[:, None]))) / apart[i], 0.]; var = [(2 - 2 * own(square(u - w))) / apart[i].square(), v / (v - 1) / l[17:].square() if v > 1 else 0.]
        r = dict(q=1 - V0.square().sum(0), said=said[0], said1=said[1].view(b, AFTER), c1=own(square(near - z[:, None])) - with0(V1))
        for name, s, D_, a, c in zip(("wide", "fine"), said[2:], VD, start, var): r |= {f"{name}_said": s.view(b, 6), f"{name}_c": a - with0(D_), f"{name}_var": c - D_.square().sum(0)}
        return r

    for k in range(17):
        base, t = time.time(), y[:n, k]; start = torch.full((23,), math.log(5.), device=dev, dtype=dd); raw = lambda w: x[:n] / w[:23].exp()
        ways = {1.5: climb(raw, start, t, half, n, 1.5, 200, False)}
        for v in INDEX:
            if v != 1.5: ways[v] = climb(raw, ways[1.5][0], t, half, n, v, 60, False)
        exact, best = {}, min(ways, key=lambda v: ways[v][1])
        with torch.no_grad():
            for v in sorted({best, .5, 1.5, 2.5}):
                R, out, jitter = solve(x[:n] / ways[v][0].exp(), t, v, rounding[k], edges); e, s = step_ahead(R, out, half, n); exact[v] = (cost(e, s).item(), e.square().mean().item()); del R
            v = min(exact, key=lambda v: exact[v][0]); index[k], size[k] = v, exact[v][1]; l = ways[v][0].exp(); seen = x[:n] / l; torch.cuda.empty_cache(); R, out, jitter = solve(seen, t, v, rounding[k], edges); rho = rounding[k] + jitter
            for i in torch.arange(N, device=dev).split(50):
                r = look(R, out, seen, l, v, i); r["miss"], r["miss1"] = y0[i, k] - r.pop("said"), y1[i, :, k] - r.pop("said1"); r["q"] = r["q"].clamp(min=0) + rho
                for name, q in r.items(): keep.setdefault(name, torch.zeros(N, 17, *q.shape[1:], dtype=dd))[i.cpu(), k] = q.cpu()
            if k == 0:  # the slope against differences of the belief's own move; the write by formula against solving again with the row in
                i = torch.arange(1, device=dev); name = "fine" if v > 1 else "wide"; was = keep[f"{name}_said"][0, 0]; by = keep[f"{name}_c"][0, 0] / keep["q"][0, 0] * keep["miss"][0, 0]
                e = torch.zeros(6, 23, device=dev, dtype=dd); e[range(6), range(17, 23)] = 1e-4; K = Matern.apply(gap2(torch.cat([x0[:1] + e, x0[:1] - e]) / l, seen), v); weights = out.clone()
                for r in reversed(R): a = slice(r.shape[1] - len(r), r.shape[1]); weights[a] = torch.linalg.solve_triangular(r[:, a].T, weights[a][:, None], upper=True)[:, 0]; weights[: a.start] -= r[:, : a.start].T @ weights[a]
                diff = ((K @ weights).view(2, 6).diff(dim=0)[0] / -2e-4).cpu(); del R, K; more = torch.cat([seen, x0[:1] / l]); R, out, _ = solve(more, torch.cat([t, y0[:1, 0]]), v, rho, [*edges, n + 1]); now = look(R, out, more, l, v, i)[f"{name}_said"][0].cpu() - was
                print(f"   check: slope off differences by {(diff - was).norm() / was.norm():.1e} (index {v:g}), write off a full solve by {(now - by).norm() / by.norm():.1e}", flush=True)
            del R; torch.cuda.empty_cache()
        which = "fine" if v > 1 else "wide"; T = J[0 if v > 1 else 1][:, k]
        print(f"   output {k}: index {v:g}, amplitude {size[k]:.3g}, jitter {jitter:.0e}; slope error/size {((T - keep[which + '_said'][:, k]).square().sum() / T.square().sum()).sqrt():.2f} | {time.time() - base:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
        if v <= 1:
            for q in ("said", "c", "var"): keep.setdefault("fine_" + q, torch.zeros(N, 17, 6, dtype=dd))[:, k] = keep["wide_" + q][:, k]
    sign = (torch.randint(0, 2, (N,), generator=torch.Generator().manual_seed(0)) * 2 - 1).double(); rough_index = index <= 1
    J_own = torch.where(rough_index[None, :, None], J[1], J[0]); torch.save(dict(**keep, J_own=J_own, J_wide=J[1], net=nets_own, index=index, size=size, kind=kind, turns=turns, rough=rough, sign=sign, at=at, later=later), FILE)

def read():
    d = torch.load(FILE, weights_only=False); q, m, a, ep, flipped = d["q"], d["miss"], d["size"], d["at"] // 1000, d["miss"] * d["sign"][:, None]; sq = lambda z: z.square().sum(-1); tables = {}
    for name, key, J in (("slope", "fine", d["J_own"]), ("slope, all at .05", "wide", d["J_wide"])):
        e, g = J - d[key + "_said"], d[key + "_c"] / q[..., None]; fall = lambda m: sq(e) - sq(e - g * m[..., None]); tables[name] = (fall(m), fall(flipped), a * sq(d[key + "_c"]) / q, sq(e), a * d[key + "_var"].sum(-1), sq(J), sq(J - d["net"]))
    e, g = d["miss1"], d["c1"] / q[..., None]; fall = lambda m: (e.square() - (e - g * m[..., None]).square()).mean(-1); tables["nearby miss"] = (fall(m), fall(flipped), a * d["c1"].square().mean(-1) / q, e.square().mean(-1), None, None, None)
    print(f"== life {sys.argv[1]} n {sys.argv[2]}; sums over outputs, means over rows, +- by episode; index by output {say(d['index'].tolist())}"); every = torch.ones(17, dtype=torch.bool)
    def tell(z, side):
        w, who = z[side].sum(1), ep[side]; mean = w.mean(); one = torch.stack([(w[who == i] - mean).sum() for i in who.unique()]); c = len(one); return mean.item(), (one.square().sum() * c / (c - 1)).sqrt().item() / len(w)
    smooth = d["kind"] == 0
    for name, side in (("smooth", smooth), ("near", d["kind"] == 1), ("other", d["kind"] == 2), ("smooth, contact changes within the turn", smooth & d["turns"]), ("smooth, first 6 episodes", smooth & (ep < ep[0] + 6))):
        if side.sum() < 100: print(f"   {name}: only {side.sum()} rows"); continue
        print(f"   {name} ({side.sum()} rows, {len(ep[side].unique())} episodes); one-step miss^2 met {m[side].square().mean():.3g} foretold {(a * q)[side].mean():.3g}")
        for what, (met, control, told, was, was_told, true, nets) in tables.items():
            for title, cols in (("", every), (" [index over 1]", d["index"] > 1), (" [index 1 or under]", d["index"] <= 1)):
                if not cols.any() or (title and (what != "slope" or cols.all())): continue
                x, s = tell(met[:, cols], side); y, t = tell(control[:, cols], side); w = tell(told[:, cols], side)[0]; before = was[side][:, cols]; f, h = told[side][:, cols], met[side][:, cols]; order = f.argsort(0); cut = lambda z: torch.stack([c.sum() for c in z.gather(0, order).chunk(10)])
                line = f"      {what}{title}: before {before.sum(1).mean():.3g}"
                if true is not None: line += f" (error/size {(before.sum() / true[side][:, cols].sum()).sqrt():.2f}, a net's {(nets[side][:, cols].sum() / true[side][:, cols].sum()).sqrt():.2f}; met/foretold {(before.sum() / was_told[side][:, cols].sum()):.2f})"
                verdict = f" -> {'PASSES' if x > 2 * s and .5 <= x / w <= 2 else 'fails'}" if what == "slope" and name == "smooth" and not title else ""
                print(line + f"; met fall {x:.3g} +- {s:.2g} ({x / s:.1f} se), foretold {w:.3g}, met/foretold {x / w:.2f}{verdict}; tenths {say((cut(h) / cut(f)).tolist())}; random sign {y:.3g} +- {t:.2g} ({y / t:.1f} se)", flush=True)

if "read" in sys.argv: import torch; dd = torch.double; say = lambda x: " ".join(f"{y:.2g}" for y in x)
else: fit_and_save()
read()
