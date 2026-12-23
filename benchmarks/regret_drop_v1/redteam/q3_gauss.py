"""Many situations sharing hidden structure: r = w.x + offset + noise, w and the noise scales unknown to the learner.
A belief map turns (history h_t, query x) into a predicted payoff.  Every fit below is solved to its exact optimum or fixed point,
and its excess error over the true posterior mean is computed in closed form; only the drawn situations are random.
map 'right':  exact posterior form, unknown w and shrinkage.   map 'shared': one linear map over a bank of shrinkages, used at every t.
map 'free':   a separate linear map on the raw history at every t."""
import sys
import numpy as np
from scipy.optimize import minimize_scalar
kind, sig, tau, T, d, when = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
bank = np.array([1, 4, 16, 64.]); rho0 = sig**2 / tau**2; LAM = (.1, .3, .6)
g = np.random.default_rng(1)
pairs = [(t, j) for t in range(T) for j in range(t, T) if when == "now" or j == T - 1]      # self with t outcomes, query x_j
tt, jj = np.array(pairs).T; own = tt == jj; W = 1 / np.bincount(tt)[tt]


def draw(N):
    w = g.normal(size=d); w /= np.linalg.norm(w); x = g.normal(size=(N, T, d))
    r = x @ w + tau * g.normal(size=(N, 1)) + sig * g.normal(size=(N, T)); return w, x, r


def sums(x, r):
    z = lambda a: np.concatenate([np.zeros_like(a[:, :1]), a.cumsum(1)], 1); return z(x), z(r)


def risk(w, coef):
    """coef(t) -> (query weights, weight on sum of r, weights on sum of x)"""
    out = 0
    for t in range(T):
        q, a, b = coef(t); k = 1 / (t + rho0); out += ((q - w)**2).sum() + t * ((a * w + b)**2).sum() + (a - k)**2 * (t**2 * tau**2 + t * sig**2)
    return out / T


# ---------- shared linear map ----------
def feats(X, S, xq, t):
    k = 1 / (t[..., None] + bank); on = (t > 0)[..., None]; return np.concatenate([xq, S[..., None] * k, (X[..., None] * k[..., None, :]).reshape(*X.shape[:-1], -1)], -1)


def shared(x, r, w):
    X, S = sums(x, r); N = len(x); q = x[:, jj]; f = lambda t: feats(X[:, t], S[:, t], q, np.broadcast_to(t, (N, len(t)))).reshape(-1, d + 4 + 4 * d)
    F, Fl, Fn = f(tt), f(np.full_like(tt, T)), f(np.minimum(tt + 1, T)); y = r[:, jj].reshape(-1); o = np.tile(own, N); wt = np.tile(W, N); I = 1e-6 * N * np.eye(F.shape[1])
    if when == "end": Fl = f(np.full_like(tt, T - 1))
    A = (F * wt[:, None]).T @ F + I; By = (F * wt[:, None]).T @ y; res, rad = {}, {}
    a1 = F[o]; res["raw next"] = np.linalg.solve(a1.T @ a1 + I, a1.T @ y[o]); res["all later"] = np.linalg.solve(A, By)
    if when == "end": res["raw next"] = res["all later"]
    B = (F * wt[:, None]).T @ Fl
    for l in LAM: res[f"final self, {l} raw"] = np.linalg.solve(A - (1 - l) * B, l * By); rad[f"final self, {l} raw"] = abs(np.linalg.eigvals(np.linalg.solve(A, (1 - l) * B))).max()
    rad["final self, 0 raw"] = abs(np.linalg.eigvals(np.linalg.solve(A, B))).max()
    b = ~o; C = (F[b] * wt[b, None]).T @ Fn[b]; res["chained"] = np.linalg.solve(A - C, (F[o] * wt[o, None]).T @ y[o]); rad["chained"] = abs(np.linalg.eigvals(np.linalg.solve(A, C))).max()
    kk = 1 / (T + rho0); XT, ST = X[:, -1], S[:, -1]; exact = (q @ w + ((ST - XT @ w) * kk)[:, None]).reshape(-1); res["TRUE final self (cheat)"] = np.linalg.solve(A, (F * wt[:, None]).T @ exact)
    def coef(th): return lambda t: (th[:d], th[d:d + 4] @ (1 / (t + bank)), th[d + 4:].reshape(d, 4) @ (1 / (t + bank)))
    return {k: risk(w, coef(v)) for k, v in res.items()}, rad


# ---------- right functional form ----------
def fit_right(Xt, St, q, t, y, wt, start=None):
    def solve(lr):
        k = 1 / (t + np.exp(lr)); Z = q - k[:, None] * Xt; v = y - k * St; ZW = Z * wt[:, None]; w = np.linalg.solve(ZW.T @ Z, ZW.T @ v); return (wt * (v - Z @ w)**2).sum(), w
    o = minimize_scalar(lambda l: solve(l)[0], bounds=(-3, 7) if start is None else (max(-3, start - 1), min(7, start + 1)), method="bounded", options=dict(xatol=1e-4)); return o.x, solve(o.x)[1]


def right(x, r, w):
    X, S = sums(x, r); N = len(x); fl = lambda a: a.reshape(N * len(tt), *a.shape[2:]); q = fl(x[:, jj]); Xt, St = fl(X[:, tt]), fl(S[:, tt]); t = np.tile(tt, N).astype(float); y = r[:, jj].reshape(-1); o = np.tile(own, N); wt = np.tile(W, N); res = {}
    res["all later"] = fit_right(Xt, St, q, t, y, wt); res["raw next"] = fit_right(Xt[o], St[o], q[o], t[o], y[o], np.ones(o.sum())) if when == "now" else res["all later"]
    def nll(lr):                                         # marginal likelihood, sigma profiled out
        c = 1 / (T + np.exp(lr)); m = lambda a: a - (1 - np.sqrt(1 - T * c)) * a.mean(1, keepdims=True); Z, v = m(x).reshape(-1, d), m(r).reshape(-1); wh = np.linalg.lstsq(Z, v, rcond=None)[0]
        return N * T / 2 * np.log(((v - Z @ wh)**2).sum()) - N / 2 * np.log(1 - T * c), wh
    l = minimize_scalar(lambda a: nll(a)[0], bounds=(-3, 7), method="bounded", options=dict(xatol=1e-4)).x; res["full likelihood"] = (l, nll(l)[1])
    L = T if when == "now" else T - 1; XT, ST = fl(np.repeat(X[:, [L]], len(tt), 1)), fl(np.repeat(S[:, [L]], len(tt), 1)); n1 = np.minimum(tt + 1, T); Xn, Sn, tn = fl(X[:, n1]), fl(S[:, n1]), np.tile(n1, N)
    def belief(th, X_, S_, t_): k = 1 / (np.broadcast_to(t_, y.shape) + np.exp(th[0])); return (q - k[:, None] * X_) @ th[1] + k * S_
    for name, mk in [(f"final self, {l} raw", lambda th, l=l: l * y + (1 - l) * belief(th, XT, ST, L)) for l in LAM[::2]] + [("chained", lambda th: np.where(o, y, belief(th, Xn, Sn, tn)))]:
        th = res["all later"]
        for i in range(60):
            new = fit_right(Xt, St, q, t, mk(th), wt, th[0]); gap = abs(new[0] - th[0]) + abs(new[1] - th[1]).sum(); th = new
            if gap < 1e-3: break
        res[name] = th
    res["TRUE final self (cheat)"] = fit_right(Xt, St, q, t, belief((np.log(rho0), w), XT, ST, L), wt)
    return {k: risk(w, lambda t, v=v: (v[1], 1 / (t + np.exp(v[0])), -v[1] / (t + np.exp(v[0])))) for k, v in res.items()}, {}


# ---------- a separate free linear map per t ----------
def free(x, r, w):
    N = len(x); H = lambda t: np.concatenate([r[:, :t], x[:, :t].reshape(N, -1)], 1); th = {k: [None] * T for k in ("raw next", "all later", "chained", "last outcome", "chained to last outcome")}
    def rows(t, js): return np.concatenate([np.concatenate([x[:, j], H(t)], 1) for j in js])
    def ls(F, y): return np.linalg.solve(F.T @ F + 1e-8 * np.eye(F.shape[1]), F.T @ y)
    for t in reversed(range(T)):
        js = range(t, T); F = rows(t, js); th["raw next"][t] = ls(rows(t, [t]), r[:, t]); th["all later"][t] = ls(F, r[:, t:].T.reshape(-1))
        th["chained"][t] = ls(F, np.concatenate([r[:, t]] + [np.concatenate([x[:, j], H(t + 1)], 1) @ th["chained"][t + 1] for j in js if j > t]))
        F = rows(t, [T - 1]); th["last outcome"][t] = ls(F, r[:, -1]); th["chained to last outcome"][t] = ls(F, r[:, -1] if t == T - 1 else rows(t + 1, [T - 1]) @ th["chained to last outcome"][t + 1])
    def rk(v):
        out = 0
        for t in range(T):
            k = 1 / (t + rho0); D = v[t] - np.concatenate([w, np.full(t, k), np.tile(-k * w, t)]); q, a, b = D[:d], D[d:d + t], D[d + t:].reshape(t, d)
            out += (q**2).sum() + ((a[:, None] * w + b)**2).sum() + tau**2 * a.sum()**2 + sig**2 * (a**2).sum()
        return out / T
    return {k: rk(v) for k, v in th.items()}, {}


NS = {"right": (30, 100, 300), "shared": (30, 100, 300, 1000), "free": (60, 120, 300, 1000, 3000)}[kind]; fn = dict(right=right, shared=shared, free=free)[kind]; tab = {}
print(f"map={kind} noise={sig} offset={tau} T={T} d={d} payoff={when}   N*excess error, mean+-se")
for N in NS:
    reps = {30: 200, 60: 200, 100: 150, 120: 150, 300: 60, 1000: 40, 3000: 20}[N] // (3 if kind == "right" else 1); Q, RR = {}, {}
    for _ in range(reps):
        w, x, r = draw(N); a, b = fn(x, r, w)
        for k, v in a.items(): Q.setdefault(k, []).append(v)
        for k, v in b.items(): RR.setdefault(k, []).append(v)
    best = min(np.median(Q[k]) for k in ("raw next", "all later")); print(f"-- N={N}")
    for k, v in Q.items(): print(f"   {k:<26}{N*np.mean(v):10.2f} +-{N*np.std(v)/len(v)**.5:7.2f}   median ratio to best raw {np.median(v)/best:7.3f}" + (f"   echo factor {np.median(RR[k]):.3f}" if k in RR else ""), flush=True)
    for k in RR: 
        if k not in Q: print(f"   {k:<26} echo factor {np.median(RR[k]):.4f}")
