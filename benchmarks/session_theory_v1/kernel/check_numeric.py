"""Numeric checks of the kernel theory before formalising it (CPU, seconds)."""
import numpy as np

rng = np.random.default_rng(0)
def rate(p, R, F):  # d log p under softmax policy gradient with features F, K = F F^T
    A = R - p @ R
    return (F - p @ F) @ (F.T @ (p * A))
def kernel_rate(p, R, K):
    g = p * (R - p @ R); return K @ g - p @ K @ g
def rand(n=5, d=5):
    return rng.dirichlet(np.ones(n)), rng.normal(size=n), rng.normal(size=(n, d))

e = [0.0] * 5
for _ in range(2000):
    p, R, F = rand()
    r = rate(p, R, F); A = R - p @ R; s = R.argmax()
    e[0] = max(e[0], abs(r - kernel_rate(p, R, F @ F.T)).max())
    e[1] = max(e[1], abs((p * A) @ r - ((F.T @ (p * A)) ** 2).sum()))
    G = np.repeat(F[:1], 5, 0); G[s] = F[1]
    e[2] = max(e[2], -rate(p, R, G)[s])                      # non-best features identical: must rise
    D = max(np.linalg.norm(F[a] - F[b]) for a in range(5) for b in range(5))
    e[3] = max(e[3], r[s] - (1 - p[s]) ** 2 * np.ptp(R) * D**2)
    L = rng.normal(size=(5, 3)); w = rng.normal(size=3); RL = L @ w + 2
    C = L - p @ L; what = np.linalg.pinv(C.T @ (p[:, None] * C)) @ (L.T @ (p * (RL - p @ RL)))
    e[4] = max(e[4], abs(C @ what - (RL - p @ RL)).max())
print("max violations: kernel form, dJ=|v|^2, sufficiency, (1-p*)^2 bound, natural=A:", np.array(e))

p = np.array([1e-3, .6 * .999, .4 * .999]); R = np.array([1., .9, 0.])
print("identity kernel, best has p=.001: rate(best) =", rate(p, R, np.eye(3))[0])
hits = 0
for _ in range(500):  # explicit construction for arbitrary features
    F = rng.normal(size=(3, 3)); worst = 0
    for q in np.linspace(.02, .98, 49):
        for R in (np.array([2., 1, 0]), np.array([2., 0, 1])):
            worst = min(worst, rate(np.array([1e-6, q * (1 - 1e-6), (1 - q) * (1 - 1e-6)]), R, F)[0])
    hits += worst < 0
print("random kernels with a valley:", hits, "/ 500")

worst = 0  # discrete regret bound over long horizon
for _ in range(300):
    p, R, _F = rand(); eta = 10 ** rng.uniform(-2, 1.5); D = np.ptp(R); s = R.argmax(); p0 = p[s]; tot = 0
    for _ in range(3000):
        tot += R[s] - p @ R; p = p * np.exp(eta * (R - R[s])); p /= p.sum()
    worst = max(worst, tot / (D * np.log(1 / p0) / (1 - np.exp(-eta * D))))
print("max regret / bound:", worst)

def regret(natural, T, dt=.02):
    f = np.zeros(3); R = np.array([1., .5, 0.]); tot = 0; out = []
    for i in range(int(T / dt)):
        p = np.exp(f - f.max()); p /= p.sum(); A = R - p @ R; tot += dt * (1 - p @ R)
        f += dt * (A if natural else p * A)
        if i + 1 in (int(T / 100 / dt), int(T / 10 / dt), int(T / dt)): out.append(round(tot, 3))
    return out
print("lifetime regret at t=20,200,2000  fixed K=I:", regret(False, 2000), " natural:", regret(True, 2000), " log(1/p0)=", round(np.log(3), 3))

# misspecified natural gradient can still have a valley
bad = 0
for _ in range(2000):
    p, R, F = rand(5, 2); s = R.argmax(); C = F - p @ F
    w = np.linalg.solve(C.T @ (p[:, None] * C), F.T @ (p * (R - p @ R))); bad += (C @ w)[s] < 0
print("natural gradient, unrealisable R: valley fraction", bad / 2000)

# sampling: error of fitted advantage at best = sigma^2 * leverage / n
F = rng.normal(size=(200, 4)); w = rng.normal(size=4); R = F @ w; p = rng.dirichlet(np.ones(200)); s = R.argmax(); C = F - p @ F
lev = C[s] @ np.linalg.solve(C.T @ (p[:, None] * C), C[s]); n = 2000; err = []
for _ in range(2000):
    i = rng.choice(200, n, p=p); y = R[i] + rng.normal(size=n); X = F[i]; Xc = X - X.mean(0)
    b = np.linalg.lstsq(Xc, y - y.mean(), rcond=None)[0]; err.append((b - w) @ C[s])
print("leverage", round(lev, 2), " 1/p-1 =", round(1 / p[s] - 1, 1), " n*var/leverage =", round(n * np.var(err) / lev, 3))
