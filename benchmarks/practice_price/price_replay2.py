"""Replay of the price rule on recorded lives. Skills: 34 bare wants, and the pay self. One practice = 1000 own steps.
Course of a skill in its own practice n: f(n) = a + live * H * (1 - exp(-(n - T)+ / tau)), pay per step as lived.
  Variant "sizes learned": the size s of the move comes from a list from 1/32 to 2, or 0 (leads nowhere), with weights fitted to all 34 wants. It replaces q and s.
  a ~ N(0, Y^2); H ~ N(0, (s Y)^2), up and down alike; T, tau log-uniform on [1, 1000] practices (no known time scale); live with chance q, one q
  for all wants, itself fitted to the wants (uniform prior). Y: the best pay per step the pay self has lived so far. Noise falls as 1 / steps, size from
  neighbouring stretches of the same skill, shrunk to all skills with the weight of 10 stretches.
Price order = Gittins index of pay with discount N/(N+1), N = life left in practices. Stretch lengths stop at 1,2,4,.. practices; the stopping rule goes on
  while some fixed further stretch still beats the price in expectation (a lower bound of the exact index), the forecast updated on what it sees.
Carry-over: a stretch starts at the speed the last self left, and drifts to its own: pay of the stretch = f L + kappa (rate of the last stretch - f), rate 0 at
  the start of an episode. One kappa for all skills, fitted at each time to neighbouring stretches of the same skill. f is then what the skill itself pays.
usage: price_replay2.py OUT.json"""
import sys, json, glob, zlib, numpy as np, itertools, multiprocessing as mp
M = 256; G = np.geomspace(1, 1000, 13)
VARIANTS = {"main": {}, "q=.05": dict(q=.05), "q=.2": dict(q=.2), "q=.5": dict(q=.5), "size/2": dict(s=.5), "size*2": dict(s=2.), "no onset": dict(onset=False), "only up": dict(up=True),
            "times/10": dict(top=100.), "life/4": dict(N=.25), "sizes learned": dict(learn=True)}
LIVES = ("v1", "v3", "v3_full", "v4", "v5", "v7", "v8")
def records(run):
    d = glob.glob(f"runs/HalfCheetah-v4__td7_practice_value_{run}__1__*")[0]; R = [[] for _ in range(35)]; own = np.zeros(35); prev = 0.
    for l in map(json.loads, open(d + "/stretches.jsonl")):
        L = l["steps"] / 1000; before = 0. if (l["step"] - l["steps"]) % 1000 == 0 else prev; prev = l["pay"] / 1000 / L
        if l["ray"] is None or l["step"] > 500000: continue
        k = l["ray"] % 35; own[k] += L; R[k].append((own[k], L, l["pay"] / 1000 / L, l["step"], l["change"][l["ray"] % 17] * (1 if l["ray"] < 17 else -1) if k < 34 else l["change"][1], before))
    return [np.array(r).reshape(-1, 6) for r in R], [json.loads(l) for l in open(d + "/plan.jsonl")]
def own_pay(R, kappa=None):
    """Takes the carry-over out of column 2. Returns the records and kappa (practices)."""
    fit = kappa is None; kappa = 0. if fit else kappa; W = [np.convolve(r[:, 1], np.ones(9), "same") if len(r) >= 9 else np.full(len(r), r[:, 1].sum()) for r in R]
    for _ in range(4):
        out, num, den = [], 0., 1e-9
        for r, w in zip(R, W):
            f = r[:, 2].copy()
            for _ in range(3): y = r[:, 2] - kappa * (r[:, 5] - f) / r[:, 1]; f = np.convolve(y * r[:, 1], np.ones(9), "same") / w if len(r) >= 9 else np.full(len(r), (y * r[:, 1]).sum() / max(w[0], 1e-9) if len(r) else 0.)
            y = r[:, 2] - kappa * (r[:, 5] - f) / r[:, 1]; q = r.copy(); q[:, 2] = y; out.append(q)
            if len(r) > 1: x = (r[:, 5] - f) / r[:, 1]; dx, dy, h = np.diff(x), np.diff(r[:, 2]), 1 / (1 / r[1:, 1] + 1 / r[:-1, 1]); num += (h * dx * dy).sum(); den += (h * dx * dx).sum()
        if not fit: break
        kappa = float(np.clip(num / den, 0, .2))
    return out, kappa
def noises(R):
    ss, nn = np.zeros(35), np.zeros(35)
    for k, r in enumerate(R):
        if len(r) > 1: z = np.diff(r[:, 2]) ** 2 / (1 / r[1:, 1] + 1 / r[:-1, 1]); ss[k], nn[k] = z.sum(), len(z)
    pooled = ss[:34].sum() / max(nn[:34].sum(), 1) if nn[:34].sum() else 1.
    return (ss + 10 * pooled) / (nn + 10) + 1e-6
def merge(r):  # neighbouring stretches into blocks of at least 0.5 practices
    out, L, p = [], 0., 0.
    for n, l, y, *_ in r:
        L += l; p += l * y
        if L >= .5: out.append((n - L / 2, L, p / L)); L = p = 0.
    if L: out.append((r[-1][0] - L / 2, L, p / L))
    return np.array(out).reshape(-1, 3)
class Belief:
    def __init__(s_, R, opt):
        top = opt.get("top", 1000.); g = np.geomspace(1, top, 13); s_.cells = np.array(list(itertools.product(g if opt.get("onset", True) else [0.], g))); (s_.R, s_.kappa), s_.opt = own_pay(R, opt.get("kappa")), opt
        s_.v = noises(R); s_.Y = max(1., np.abs(merge(R[34])[:, 2]).max(initial=0.) if len(R[34]) else 1.); s_.fit = [s_._fit(k) for k in range(35)]; ev = np.array([f[0] for f in s_.fit[:34]]); S = ev.shape[1]
        w = np.full(S + 1, 1 / (S + 1)) if "q" not in opt else np.r_[1 - opt["q"], np.full(S, opt["q"] / S)]
        if "q" not in opt:
            for _ in range(200): r = w * np.c_[np.ones(34), ev]; r /= r.sum(1, keepdims=True); w = (1 + r.sum(0)) / (S + 1 + 34)
        s_.w, q = w, 1 - w[0]
        s_.q = q; s_.n = np.array([r[-1, 0] if len(r) else 0. for r in R])
    def curve(s_, n): return 1 - np.exp(-np.maximum(np.asarray(n)[None] - s_.cells[:, :1], 0) / s_.cells[:, 1:])
    def _one(s_, k, size):
        b = merge(s_.R[k]) / 1.; Y, S = s_.Y, size * s_.Y; P0 = np.diag([Y ** -2, S ** -2]); C = s_.curve(b[:, 0]); w = b[:, 1] / s_.v[k]
        A = np.zeros((len(C), 2, 2)); A[:, 0, 0] = w.sum(); A[:, 0, 1] = A[:, 1, 0] = C @ w; A[:, 1, 1] = C ** 2 @ w; A += P0
        r = np.stack([np.full(len(C), w @ b[:, 2]), C @ (w * b[:, 2])], 1); m = np.linalg.solve(A, r[..., None])[..., 0]
        le = .5 * (r * m).sum(1) - .5 * np.linalg.slogdet(A)[1] - np.log(Y * S); d = w.sum() + Y ** -2; m0 = w @ b[:, 2] / d; l0 = .5 * (w @ b[:, 2]) * m0 - .5 * np.log(d) - np.log(Y)
        cov = np.linalg.cholesky(np.linalg.inv(A)); lm = np.log(np.exp(le - le.max()).mean()) + le.max() - l0
        return np.exp(np.clip(lm, -50, 50)), np.exp(le - le.max()) / np.exp(le - le.max()).sum(), m, cov, m0, d ** -.5
    def _fit(s_, k):
        F = [s_._one(k, x) for x in ([2. ** -i for i in range(5, -2, -1)] if s_.opt.get("learn") else [s_.opt.get("s", 1.)])]
        return np.array([f[0] for f in F]), *(np.stack([f[i] for f in F]) for i in (1, 2, 3)), F[0][4], F[0][5]
    def draws(s_, k, edges, rng, M=M):
        """M courses from the posterior: mean pay in each block of further practice between ``edges``"""
        ev, pc, m, ch, m0, sd0 = s_.fit[k]; w = s_.w if k < 34 else np.full(len(ev) + 1, 1 / (len(ev) + 1)); r = w[1:] * ev; p = r.sum() / (w[0] + r.sum()); pc = (pc * (r / r.sum())[:, None]).ravel(); m, ch = m.reshape(-1, 2), ch.reshape(-1, 2, 2); u = (rng.permutation(M) + rng.random(M)) / M; live = u < p; z = rng.standard_normal((M, 2)); c = rng.choice(len(pc), M, p=pc)
        th = m[c] + np.einsum("mij,mj->mi", ch[c], z)
        if s_.opt.get("up"): th[:, 1] = np.abs(th[:, 1])
        a = np.where(live, th[:, 0], m0 + sd0 * z[:, 0]); H = np.where(live, th[:, 1], 0.); T, tau = s_.cells[c % len(s_.cells)].T
        I = lambda n: (lambda x: x - tau[:, None] * (1 - np.exp(-x / tau[:, None])))(np.maximum(n[None] - T[:, None], 0)); e = s_.n[k] + edges; return a[:, None] + H[:, None] * np.diff(I(e), axis=1) / np.diff(edges)[None], p
    def index(s_, k, N, rng):  # the same random numbers for every skill: equal beliefs get equal prices
        rng = np.random.default_rng(1); N = max(N * s_.opt.get("N", 1.), 2.); e = np.r_[0, 2. ** np.arange(0, 12)]; e = np.r_[e[e < .7 * N], N, 2 * N, 5 * N]; F, p = s_.draws(k, e, rng); b = N / (N + 1); W = (b ** e[:-1] - b ** e[1:]) / (1 - b); J = len(W); L = np.diff(e)
        X = F + rng.standard_normal(F.shape) * np.sqrt(s_.v[k] / L); lw = -.5 * (X[:, None] - F[None]) ** 2 * L / s_.v[k]; lw = np.cumsum(lw, 2); E = []  # E[j]: paths x future blocks, forecast after j blocks
        for j in range(1, J): w = np.exp(lw[:, :, j - 1] - lw[:, :, j - 1].max(1, keepdims=True)); E.append((w @ (F * W)) / w.sum(1, keepdims=True))
        def gain(x):
            go = np.ones(len(F), bool); tot = (F[:, 0] - x) * W[0]
            for j in range(1, J): go = go & (np.cumsum(E[j - 1][:, j:] - x * W[j:], 1).max(1) > 0); tot = tot + go * (F[:, j] - x) * W[j]
            return tot.mean()
        lo, hi = F.min() - 1, F.max() + 1
        for _ in range(16): x = (lo + hi) / 2; lo, hi = (x, hi) if gain(x) >= 0 else (lo, x)
        return lo, p
def cut(R, step): return [r[r[:, 3] <= step] for r in R]
def task(a):
    kind, run, var = a; R, plans = records(run); opt = VARIANTS[var]; rng = np.random.default_rng(zlib.crc32(repr(a).encode())); out = []
    end = min(500, int(max(r[-1, 3] for r in R if len(r)) // 1000))
    if kind == "time":  # belief as lived; whom does the rule pick at each time
        for t in range(30, end + 1, 15):
            B = Belief(cut(R, t * 1000), opt); g = np.array([B.index(k, 1000 - t, rng) for k in range(35)]); near = min(plans, key=lambda p: abs(p["step"] - t * 1000)); r = B.R
            rate = lambda k, c: (lambda q: (q[:, c] * (q[:, 1] if c == 2 else 1)).sum() / max(q[:, 1].sum(), 1e-9))(r[k][r[k][:, 0] > B.n[k] - 2]) if len(r[k]) else 0.
            out.append(dict(t=t, kappa=B.kappa, index=g[:, 0].tolist(), live=g[:, 1].tolist(), q=B.q, Y=B.Y, own=B.n.tolist(), lived=near["share"][1], pitch_pay=rate(1, 2), pay=rate(34, 2), pitch_change=rate(1, 4), pay_turn=rate(34, 4)))
    elif kind in ("own", "own+pay"):  # the rule chooses; the chosen skill shows its next recorded practice
        K = 35 if kind == "own+pay" else 34; n, picks, g = np.zeros(35), [], None; start = 1.0 if kind == "own" else 0.; full = [r[-1, 0] if len(r) else 0. for r in R]
        for i in range(400):
            S = [r[r[:, 0] <= n[k] + 1e-9] for k, r in enumerate(R)]
            if kind == "own": S[34] = R[34][R[34][:, 3] <= 26000 + 4000 * (i + 1)]  # pay runs beside: a bare practice step comes with four of life
            left = 975 - (4 * i if kind == "own" else i); B = Belief(S, opt)
            if g is None or i % 20 == 0: g = np.array([B.index(k, left, rng)[0] for k in range(K)])
            else: g[last] = B.index(last, left, rng)[0]
            k = int(np.argmax(g + 1e-9 * rng.random(K)))
            if n[k] + 1 > full[k]: out = dict(stop=f"record of {k} ends", picks=picks, end=[k, float(n[k])]); break
            r = R[k]; nxt = r[r[:, 0] > n[k] + 1][:1, 0]; n[k] = nxt[0] if len(nxt) else full[k]; picks.append(k); last = k
        else: out = dict(stop="400 practices", picks=picks, end=[-1, 0.])
        out["n"] = n.tolist()
    else:  # calibration: forecast the mean pay of the next practices of every want
        for t in range(30, end + 1, 20):
            B = Belief(cut(R, t * 1000), opt); D = Belief(cut(R, t * 1000), {**opt, "q": 1e-12, "kappa": B.kappa})
            H = own_pay(R, B.kappa)[0]
            for k in range(34):
                for d in (1., 3., 10.):
                    f = H[k][(H[k][:, 0] > B.n[k] + 1e-9) & (H[k][:, 0] <= B.n[k] + d)]
                    if B.n[k] < 1 or f[:, 1].sum() < .8 * d: continue
                    y = (f[:, 1] * f[:, 2]).sum() / f[:, 1].sum(); row = [t, k, d, B.n[k], y, rate_last(B.R[k])]
                    for Z in (B, D):
                        x, p = Z.draws(k, np.array([0., d]), rng, 1000); x = x[:, 0]; sd = np.sqrt(Z.v[k] / d); s = x + sd * rng.standard_normal(1000)
                        row += [float((s < y).mean()), float(np.median(s)), float(np.log(np.exp(-.5 * ((x - y) / sd) ** 2).mean() + 1e-12) - np.log(sd)), float(p), float(s.std())]
                    out.append(row)
    return "|".join(a), out
def rate_last(r): q = r[r[:, 0] > r[-1, 0] - 1]; return float((q[:, 1] * q[:, 2]).sum() / q[:, 1].sum())
if __name__ == "__main__":
    six = [r for r in LIVES if r != "v3"]  # v3 and v3_full are the same code; the first was stopped at 310k
    jobs = [(o, r, v) for v in ("main", "sizes learned") for o in ("time", "cal", "own", "own+pay") for r in (LIVES if o in ("time", "cal") else six)]
    jobs += [("time", r, v) for v in VARIANTS if v not in ("main", "sizes learned") for r in LIVES] + [("cal", r, "no onset") for r in LIVES] + [(o, r, v) for v in ("q=.05", "size*2") for o in ("own", "own+pay") for r in six]
    with mp.Pool(6) as p:
        res = {}
        for i, (k, o) in enumerate(p.imap_unordered(task, jobs)): res[k] = o; print(i + 1, "/", len(jobs), k, flush=True); json.dump(res, open(sys.argv[1], "w"))
