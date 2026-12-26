"""Is the price right? Lives of the law itself follow the stopping rule that ExactPrice found: share of practice, kind of skill, moment of the start and all levels are drawn, one life at a
time, and only what is seen reaches the rule. They must be worth the index. Kinds of skill are lived in parts of their own and weighed by their chances, since what a skill nearly written
off is worth comes from one life in many thousands. Also: do the belief's own state() and the price read the same; how often would the level solved for, before the correction, have
named another skill; time and memory. States of the belief are made up by hand. usage: exact_check.py [LIVES] [STATES]"""
import os, sys, time; sys.path[:0] = [os.environ.get("DEV", "."), ".", "benchmarks/practice_law"]
import numpy as np, torch
from common_belief import CommonBelief
if "DEV" in os.environ: from exact_price import ExactPrice
else: from cleanrl.td7.one_rule.exact_price import ExactPrice
def state(i, seed=1):
    """35 skills: no practice at all (0); some practised 1 to 8 times (1 to 5); many silent ones with 3, 10, 30 (6 on). Every ninth moves, one of these pays."""
    rng = np.random.default_rng(i); b = CommonBelief(-280., 80., seed=seed); n = rng.choice([0, 0, 1, 2, 4, 8] if i < 6 else [0, 3, 10, 30], 35) if i else np.zeros(35, int); n[34] = [3, 1, 10, 40][i % 4]; c = np.zeros(35)
    for k in rng.permutation(np.repeat(np.arange(35), n)):
        c[k] += 1; b.record(k, np.nan if k == 34 else rng.standard_normal() + (8 * c[k] if k % 9 == 4 else 0), -280 + 80 * rng.standard_normal() + (400 * c[k] if k in (4, 34) else 0))
    return b
def draw(rows, g):  # one index per row of weights
    c = rows.cumsum(1); return torch.searchsorted(c, torch.rand(len(rows), 1, generator=g, device="cuda") * c[:, -1:]).clamp(max=rows.shape[1] - 1)[:, 0]
@torch.no_grad()
def live(X, h, kind, D, g, fall):
    """D lives of one kind (0 dead, 1 sinks, 2 pays): chance of the kind, mean and standard error of what they are worth, less the index for ever, and the part of life practised."""
    b, q = X.belief, X.told; k = q["first"][h]; T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device="cuda"); m = q["worth"][h].item(); p = q["chance"][h][:, kind]
    if p.sum() <= 0: return 0., 0., 0., 0.
    s = draw(T(p)[None].expand(D, -1), g); z, mv, on = torch.zeros(D, dtype=torch.long, device="cuda"), torch.zeros(D, dtype=torch.long, device="cuda"), torch.zeros(D, dtype=torch.bool, device="cuda"); A = b.started[k]
    if kind and A is not None:  # started already? when? where is it now?
        log = np.concatenate([A.with_pay if kind == 2 else A.without, np.full((1, len(b.s)), b.still[k]) - b.start * b.seen[k]]); w = draw(T(np.exp(log - log.max(0)))[:, s].T, g); on = w < len(log) - 1; i = torch.nonzero(on)[:, 0]
        z[i], mv[i] = draw(T(A.pays if kind == 2 else A.sinks)[w[i], s[i]], g), draw(T(A.moves)[w[i], s[i]], g)
    wait = -torch.log(torch.rand(D, generator=g, device="cuda", dtype=torch.float64)) / b.start; wait[on] = 0  # ticks from now to the start
    looks, beta = X.looks(900), 900 / 901; first = np.array([k]); clock = torch.tensor(b.seen[k], device="cuda"); alive = torch.ones(D, dtype=torch.bool, device="cuda"); total, idle, off = torch.zeros(D, device="cuda", dtype=torch.float64), torch.zeros(D, device="cuda", dtype=torch.float64), 1.; best, moved = torch.zeros(D, dtype=torch.long, device="cuda"), torch.full((D,), 0, device="cuda")
    for j, (a, e) in enumerate(zip(looks[:-1], looks[1:])):
        for n, mass in X.points(a, e, beta):
            t = torch.tensor(X.ticks(first, n)[0], device="cuda"); d = (t - clock).clamp(min=0)[s]; clock = t; run = (d - wait).clamp(min=0); wait = (wait - d).clamp(min=0); u = (run + torch.rand(D, generator=g, device="cuda")).long()
            if kind:
                for v in torch.unique(u):
                    if v == 0: continue
                    i = torch.nonzero(u == v)[:, 0]; z[i], mv[i] = draw((X.grow[v] if kind == 2 else fall(int(v)))[z[i]], g), draw(X.grow[v][mv[i]], g)
                total += alive * off * mass * X.level[z] * (1 if kind == 2 else -1)
        off *= beta ** (e - a); up = z if kind == 2 else z * 0; lost = (z > 0) if kind == 1 else torch.zeros_like(alive); best = torch.where(alive, torch.maximum(best, up), best); moved |= ((up > 0) | ((mv > 0) & bool(k != b.skills - 1))).long()
        go = q["go"][h, j][torch.where(up > 0, up + 1, moved), best] & ~lost if j < q["go"].shape[1] else torch.zeros_like(alive); leave = alive & ~go; idle += leave * off; total += leave * off * X.level[best].double().clamp(min=m); alive &= go
    total -= m; return p.sum(), total.mean().item(), total.std().item() / D**.5, 1 - idle.mean().item()
if __name__ == "__main__":
    D, N = (int(x) for x in (sys.argv[1:] + ["800000", "8"][len(sys.argv) - 1:])[:2]); b = state(0); t = time.time(); X = ExactPrice(b, check=True); torch.cuda.synchronize(); print(f"tables {time.time() - t:.2f} s"); step, cache = torch.tensor(b.step[b.FALLS][1][0], device="cuda"), {}
    fall = lambda u: cache.setdefault(u, torch.linalg.matrix_power(step, u).float()) if u not in cache else cache[u]
    g = torch.Generator("cuda").manual_seed(1); miss, same, times = [], [], []
    for i in range(N):
        b = X.belief = state(i); X.index(900); torch.cuda.synchronize(); t = time.time(); I = X.index(900); times.append(time.time() - t); q = X.told; W, M = q["worth"], q["solved"]; order = torch.argsort(-W).tolist(); same.append(int(W.argmax()) == int(M.argmax()))
        dead, wait, weight, level = X._read(q["first"], q["chance"])
        for h, k in enumerate(q["first"]):
            r = b.state(k); near = lambda x, y: np.abs(x.cpu().numpy() - y).max() < 1e-6; assert near(dead[h], r["dead"]) and near(wait[h], r["resting"]) and near(torch.einsum("ts,tsz->sz", weight[h, ..., 0], level[0, h]), r["sinking"]) and near(torch.einsum("ts,tsz->sz", weight[h, ..., 1], level[1, h]), r["paying"])
        print(f"state {i}: {times[-1]:.3f} s, {len(order)} histories; first {q['first'][order[0]]}, by the level solved for {q['first'][int(M.argmax())]}; second over first {(W[order[1]] / W[order[0]]).item():.2f}")
        for o in sorted({0, 1, len(order) // 2, 3 * len(order) // 4, len(order) - 1} & set(range(len(order)))) if D else ():
            h = order[o]; k, m = q["first"][h], W[h].item(); p, mean, se, used = map(np.array, zip(*(live(X, h, kind, D, g, fall) for kind in (0, 1, 2)))); used = p @ used; r, e = p @ mean / m / used, np.sqrt(((p * se) ** 2).sum()) / abs(m) / used; miss.append(r / e)
            print(f"   skill {k} (own practice {b.own[k]:.0f}, may pay {p[2]:.2g}): index {I[k]:.0f}; lived through, over the index {1 + r:.3f} +- {e:.3f} (practised {used:.4f} of life); level solved for, over the index {M[h].item() / m:.3f}")
    if miss: print("misses in standard errors:", np.round(miss, 1), "mean", np.mean(miss).round(2), "sd", np.std(miss).round(2))
    print(f"same first before the correction in {np.mean(same):.2f} of {N} states; {np.mean(times[1:]):.3f} s; at most {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
