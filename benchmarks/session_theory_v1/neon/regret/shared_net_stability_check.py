"""Item 194: one net, lesson stopped, momentum beta, copy share a = 1 - beta. Numeric check on random linear cases.
x+ = ((1+b)I - G)x - b x_old + C y,  y = a x + (1-a) y_old.
(1) top(G) <= (1-b)^2 and |u*Cu| < u*Gu for all complex u  =>  spectral radius < 1.
(2) stationary rows and weights not rising with reach give that condition for any sharing.
(3) weights that rise with reach can break it."""
import numpy as np
r = np.random.default_rng(0)
def radius(G, C, b, a):
    n = len(G); I = np.eye(n); O = np.zeros((n, n))
    # state (x_t, x_{t-1}, y_{t-1}); y_t = a x_t + (1-a) y_{t-1}
    M = np.block([[(1 + b) * I - G + a * C, -b * I, (1 - a) * C], [I, O, O], [a * I, O, (1 - a) * I]])
    return abs(np.linalg.eigvals(M)).max()
def ratio(G, C):  # sup |u*Cu| / u*Gu, by the numerical radius
    L = np.linalg.inv(np.linalg.cholesky(G)); K = L @ C @ L.T
    return max(np.linalg.eigvalsh((np.exp(1j * t) * K + np.exp(-1j * t) * K.T) / 2)[-1] for t in np.linspace(0, 2 * np.pi, 181))
def case(rise, H=6, S=5, n=8):
    P = r.dirichlet(np.ones(S) * .5, S); w = np.linalg.matrix_power(P.T, 500) @ np.ones(S) / S
    f = r.normal(size=(H + 1, S, n)); f[0] = 0
    W = np.sort(r.lognormal(0, 1.5, H)); W = W if rise else W[::-1]
    G = sum(W[h - 1] * np.einsum('s,si,sj', w, f[h], f[h]) for h in range(1, H + 1))
    C = sum(W[h - 1] * np.einsum('s,sk,si,kj', w, P, f[h], f[h - 1]) for h in range(1, H + 1))
    return G, C
for rise in (False, True):
    out = []
    for _ in range(400):
        G, C = case(rise); b = r.uniform(.3, .95); t = (1 - b)**2 / np.linalg.eigvalsh(G)[-1] * r.uniform(.2, 1)
        out.append((ratio(G, C), radius(t * G, t * C, b, 1 - b), radius(t * G, t * C, b, 1.)))
    o = np.array(out); ok = o[:, 0] < 1
    print(f"weights {'rising' if rise else 'not rising'} with reach: condition holds {ok.mean():.3f} (largest ratio {o[:,0].max():.3f}, path bound {np.cos(np.pi/7):.3f});"
          f" unstable with copy: {(o[ok,1]>=1).sum()} of {ok.sum()} where it holds, {(o[~ok,1]>=1).sum()} of {(~ok).sum()} elsewhere; unstable with no copy {(o[:,2]>=1).sum()} of 400")
print("The cases above never go unstable, so alone they test little. Cases near the edge:")
# Astra's example: exact row balance, reaches share two features that turn with reach
H = 100; f = np.array([[0, 0]] + [[np.cos(2 * np.pi * h / 5), np.sin(2 * np.pi * h / 5)] for h in range(1, H + 1)])
G = .02 / H * f[1:].T @ f[1:]; C = .02 / H * f[1:].T @ f[:-1]
print(f"turning features: ratio {ratio(G, C):.4f}, no copy {radius(G, C, .9, 1.):.6f}, copy .1 {radius(G, C, .9, .1):.6f}, no momentum no copy {radius(G / .1, C / .1, 0., 1.):.6f}")
# direct search: C = c * G^(1/2) (scaled rotation) G^(1/2), numerical radius set exactly
bad = {True: [0, 0, 0], False: [0, 0, 0]}
for _ in range(4000):
    n = 4; b = r.uniform(.5, .97); Q = np.linalg.qr(r.normal(size=(n, n)))[0]; g = (1 - b)**2 * r.uniform(.05, 1, n); g[0] = (1 - b)**2
    G = Q @ np.diag(g) @ Q.T; K = np.linalg.qr(r.normal(size=(n, n)))[0]; want = r.uniform(.9, 1.1)
    root = Q @ np.diag(g**.5) @ Q.T; K = K * want / ratio(np.eye(n), K); C = root @ K @ root
    cnt = bad[want < .999]; cnt[2] += 1; cnt[0] += radius(G, C, b, 1.) >= 1; cnt[1] += radius(G, C, b, 1 - b) >= 1
for holds, (nc, c, m) in bad.items():
    print(f"condition {'holds' if holds else 'fails'} ({m} cases): unstable with no copy {nc}, with copy {c}")
