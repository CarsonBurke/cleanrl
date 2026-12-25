"""The price rule takes over a recorded life at time t (thousands of steps), with the belief that life had then. From there each want and the pay self stay at the
level of their last (up to) 3 practices, with their noise. World "pitch": +pitch shows its real further record, then stays. World "none": +pitch stays flat too.
All 35 selves compete, one practice = 1000 steps, until 1M. usage: price_from.py OUT.json"""
import sys, json, zlib, numpy as np, multiprocessing as mp
sys.path.insert(0, "/var/tmp/infogain/check"); from price_replay2 import *
def play(a):
    world, run, var, t = a; t = int(t); full, _ = records(run); full, kap = own_pay(full, None); R = cut(full, t * 1000); opt = {**VARIANTS[var], "kappa": 0.}; rng = np.random.default_rng(zlib.crc32(repr(a).encode())); nz = noises(R); S = [r.copy() for r in R]
    lev = np.array([(lambda q: (q[:, 1] * q[:, 2]).sum() / max(q[:, 1].sum(), 1e-9))(r[r[:, 0] > (r[-1, 0] if len(r) else 0) - 3]) for r in R]); F = full[1]; q = F[F[:, 0] > F[-1, 0] - 3]; top = (q[:, 1] * q[:, 2]).sum() / q[:, 1].sum(); g, picks, first = None, [], None
    for i in range(1000 - t):
        B = Belief(S, opt)
        if i % 20 == 0: g = np.array([B.index(k, 1000 - t - i, rng)[0] for k in range(35)])
        else: g[last] = B.index(last, 1000 - t - i, rng)[0]
        if first is None: first = g.tolist()
        k = last = int(np.argmax(g + 1e-9 * rng.random(35))); picks.append(k); n = S[k][-1, 0] if len(S[k]) else 0.
        if world == "pitch" and k == 1 and n + 1 <= F[-1, 0]: S[k] = np.r_[S[k], F[(F[:, 0] > n + 1e-9) & (F[:, 0] <= n + 1 + 1e-9)]] if ((F[:, 0] > n + 1e-9) & (F[:, 0] <= n + 1 + 1e-9)).any() else np.r_[S[k], F[F[:, 0] > n + 1e-9][:1]]
        else: y = (top if world == "pitch" and k == 1 else lev[k]) + rng.standard_normal() * nz[k] ** .5; S[k] = np.r_[S[k], [[n + 1, 1., y, 0., 0., y]]]
    return "|".join(map(str, a)), dict(picks=picks, level=lev.tolist(), top=float(top), first=first, own=[float(r[-1, 0]) if len(r) else 0. for r in R])
if __name__ == "__main__":
    jobs = [("pitch", r, v, t) for v in ("main", "q=.05", "sizes learned") for t in (100, 200, 300) for r in ("v3_full", "v5", "v7", "v8")] + [("none", r, v, t) for v in ("main", "q=.05", "sizes learned") for t in (100, 200, 300) for r in ("v1", "v4", "v5", "v7")]
    with mp.Pool(6) as p:
        res = {}
        for i, (k, o) in enumerate(p.imap_unordered(play, jobs)): res[k] = o; print(i + 1, "/", len(jobs), k, flush=True); json.dump(res, open(sys.argv[1], "w"))
