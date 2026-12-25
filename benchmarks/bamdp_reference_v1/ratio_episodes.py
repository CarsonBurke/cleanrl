"""Exact loss(rule) / loss(Bayes) in random two-step episodic worlds with a finite prior.

Step 0: one state, actions 0/1, the outcome is the next state (0/1), its law depends on the world.
Step 1: actions 0/1, binary outcome, its law depends on the world. Pay depends on world, target and outcome.
Targets are the pairs (step+state, action): 2 + 4 = 6. All 8 episode policies are listed, so Bayes is the full optimum.
Rules: target = draw target j with chance 1/(predicted loss of s_j), s_j = argmin of the posterior mean of loss / chance of visiting j;
local = in each state draw actions with chance 1/(predicted gap); ts = Thompson sampling; greedy.
usage: ratio_episodes.py SEED SECONDS OUT [N] [WORLDS]
"""
import itertools, json, sys, time
import numpy as np

POL = [(a, b0, b1) for a in (0, 1) for b0 in (0, 1) for b1 in (0, 1)]
RULES = ["target", "local", "ts", "greedy"]


def sample(rng, B, M):
    lu = lambda lo, hi, s: np.exp(rng.uniform(np.log(lo), np.log(hi), s))
    prior = lu(1e-3, 1, (B, M))
    sharp = lu(1e-3, 3, (B, 1, 1))
    base = rng.normal(0, 1.5, (B, 1, 6))
    logit = base + rng.normal(0, 1, (B, M, 6)) * sharp * lu(0.05, 5, (B, 1, 6))
    pay = rng.normal(0, 1, (B, 1, 6)) * lu(1e-2, 3, (B, 1, 6)) + rng.normal(0, 1, (B, M, 6)) * lu(1e-3, 1, (B, 1, 6))
    return [prior, logit, pay]


def jiggle(rng, w, s):
    prior, logit, pay = w
    return [prior * np.exp(rng.normal(0, s, prior.shape)), logit + rng.normal(0, s, logit.shape) * (rng.random(logit.shape) < .4),
            pay * np.exp(rng.normal(0, s, pay.shape) * (rng.random(pay.shape) < .4)) + rng.normal(0, .1 * s, pay.shape) * (rng.random(pay.shape) < .2)]


def solve(w, N):
    prior, logit, pay = w
    B, M = prior.shape
    prior = prior / prior.sum(1, keepdims=True)
    q = np.clip(1 / (1 + np.exp(-logit)), 1e-6, 1 - 1e-6)  # chance of outcome 1 per target
    P = lambda j, y: q[..., j] if y else 1 - q[..., j]
    tid = lambda s, a: 2 + 2 * s + a
    Q1 = lambda s, a: pay[..., tid(s, a)]
    V1 = [np.maximum(Q1(s, 0), Q1(s, 1)) for s in (0, 1)]
    Q0 = [pay[..., a] + P(a, 0) * V1[0] + P(a, 1) * V1[1] for a in (0, 1)]
    V0 = np.maximum(*Q0)
    gap = np.stack([V0 - Q0[0], V0 - Q0[1]] + [V1[s] - Q1(s, a) for s in (0, 1) for a in (0, 1)], -1)
    L = np.stack([gap[..., a] + P(a, 0) * gap[..., tid(0, b0)] + P(a, 1) * gap[..., tid(1, b1)] for a, b0, b1 in POL], -1)  # B M 8
    R = np.zeros((B, M, 8, 6))
    for i, (a, b0, b1) in enumerate(POL):
        R[:, :, i, a] = 1; R[:, :, i, tid(0, b0)] = P(a, 0); R[:, :, i, tid(1, b1)] = P(a, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        X = np.where(R > 0, L[..., None] / R, np.where(L[..., None] > 0, 1e30, 0))
    best = np.argmin(np.where(np.arange(8) >= 0, -L, 0), -1) * 0 + np.argmin(L, -1)  # B M: optimal policy of each world
    traj = list(itertools.product((0, 1), repeat=4))  # a, s, b, y
    tp = np.stack([P(a, s) * P(tid(s, b), y) for a, s, b, y in traj], -1)
    ltp = np.log(tp)
    lp = np.log(prior)
    states = {0: [(0,) * 16]}
    for n in range(1, N):
        nxt = set()
        for c in states[n - 1]:
            for i in range(16):
                nxt.add(c[:i] + (c[i] + 1,) + c[i + 1:])
        states[n] = list(nxt)
    # trajectories with the same per-target counts give the same belief: merge
    mat = np.zeros((16, 12), int)
    for i, (a, s, b, y) in enumerate(traj):
        mat[i, 2 * a + s] += 1; mat[i, 2 * tid(s, b) + y] += 1
    keyed = {n: list({tuple(np.array(c) @ mat): c for c in states[n]}.items()) for n in states}
    tix = {t: i for i, t in enumerate(traj)}
    val = {}
    zero = np.zeros((B, 5))
    out = {}
    for n in range(N - 1, -1, -1):
        new = {}
        for key, c in keyed[n]:
            z = lp + ltp @ np.array(c, float)
            z = np.exp(z - z.max(1, keepdims=True)); z /= z.sum(1, keepdims=True)
            pt = np.einsum("bm,bmt->bt", z, tp)  # predicted chance of outcomes along each action pair
            nx = [zero if n == N - 1 else val[tuple(np.array(key) + mat[i])] for i in range(16)]
            l = np.einsum("bm,bmp->bp", z, L)
            cont = np.stack([sum(pt[:, tix[(a, s, (b0, b1)[s], y)], None] * nx[tix[(a, s, (b0, b1)[s], y)]] for s in (0, 1) for y in (0, 1)) for a, b0, b1 in POL], 1)  # B 8 5
            tot = l[..., None] + cont
            res = np.empty((B, 5))
            res[:, 0] = tot[:, :, 0].min(1)
            D = np.einsum("bm,bmpj->bpj", z, X)
            sj = D.argmin(1)  # B 6
            lj = np.take_along_axis(l, sj, 1)
            wj = 1 / np.maximum(lj, 1e-250); wj /= wj.sum(1, keepdims=True)
            res[:, 1] = (wj * np.take_along_axis(tot[:, :, 1], sj, 1)).sum(1)
            # local: gaps predicted with the memory at that moment, so after seeing the next state
            g0 = np.einsum("bm,bmj->bj", z, gap[..., :2]); w0 = 1 / np.maximum(g0, 1e-250); w0 /= w0.sum(1, keepdims=True)
            acc = np.zeros(B)
            for a in (0, 1):
                acc += w0[:, a] * g0[:, a]
                for s in (0, 1):
                    zs = z * P(a, s); ps = zs.sum(1); zs = zs / ps[:, None]
                    g1 = np.einsum("bm,bmj->bj", zs, gap[..., 2 + 2 * s:4 + 2 * s]); w1 = 1 / np.maximum(g1, 1e-250); w1 /= w1.sum(1, keepdims=True)
                    for b in (0, 1):
                        acc += w0[:, a] * w1[:, b] * (ps * g1[:, b] + sum(pt[:, tix[(a, s, b, y)]] * nx[tix[(a, s, b, y)]][:, 2] for y in (0, 1)))
            res[:, 2] = acc
            res[:, 3] = (z * np.take_along_axis(tot[:, :, 3], best, 1)).sum(1)
            res[:, 4] = np.take_along_axis(tot[:, :, 4], l.argmin(1)[:, None], 1)[:, 0]
            new[key] = res
        val = new
    return next(iter(val.values()))


if __name__ == "__main__":
    seed, secs, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    B = int(sys.argv[5]) if len(sys.argv) > 5 else 256
    rng = np.random.default_rng(seed)
    T, M = time.time() + secs, 3
    top = {r: (0, None) for r in RULES}
    count = 0
    while time.time() < T:
        w = sample(rng, B, M)
        if count and rng.random() < .8:
            r = RULES[rng.integers(2)] if rng.random() < .8 else RULES[rng.integers(4)]
            w = jiggle(rng, [np.repeat(x[None], B, 0) for x in top[r][1]], float(np.exp(rng.uniform(np.log(.02), 0))))
        v = solve(w, N); count += B
        ok = v[:, 0] > 1e-7
        for i, r in enumerate(RULES):
            ra = np.where(ok, v[:, 1 + i] / np.maximum(v[:, 0], 1e-300), 0); k = int(ra.argmax())
            if ra[k] > top[r][0]: top[r] = (float(ra[k]), [x[k] for x in w])
        json.dump({"N": N, "worlds": count, **{r: {"ratio": t[0], "prior": t[1][0].tolist(), "logit": t[1][1].tolist(), "pay": t[1][2].tolist()} for r, t in top.items() if t[1]}}, open(out, "w"))
