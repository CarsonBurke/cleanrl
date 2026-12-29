"""Item 42 in numbers. (a) Two turns: safe pays 0 and lands at y=0; other pays -c, lands at y=1; the last pay is theta*y.
Claims h1 = w y, h2 = (1-c) w, w in [0,1]. The middle claim never goes across. (b) The noisy fit: weighted forecast errors against the log-det bound."""
import numpy as np

for depth in (.5, .1, .01):
    c, lo, hi, T, d = 1 - depth / 2, 0., 1., 1000, 1e-3
    for th in (0, 1):
        lo, hi, loss, short = 0., 1., 0., 0.
        for e in range(T):
            w = hi - depth * (hi - lo); go = w > c                      # the highest claim of that depth
            loss += (1 - c) * th if not go else (0 if th else c); short += min((1 - c) * w, c * (1 - w))
            if go and th: lo = max(lo, 1 - d)                           # row at y=1: theta - w <= d
        print(f"depth {depth}: theta {th}, {T} episodes, loss {loss:.1f}, own shortfall {short:.1f}, claim held {w:.3f}")
rng, k, s, lam, ratios = np.random.default_rng(0), 5, .3, 1., []
for rep in range(400):
    A, b, th = lam * np.eye(k), np.zeros(k), rng.normal(size=k); f0, tot = lam * th @ th, 0.
    for t in range(300):
        K = rng.normal(size=(2, k)) * rng.uniform(0, 1); q = np.linalg.solve(A, b); u = K @ (th - q)
        tot += u @ np.linalg.solve(np.eye(2) + K @ np.linalg.solve(A, K.T), u); A += K.T @ K; b += K.T @ (K @ th + s * rng.normal(size=2))
    ratios.append((tot, f0 + s * s * (np.linalg.slogdet(A)[1] - k * np.log(lam))))
x = np.array(ratios).mean(0); print(f"noisy fit: mean weighted error {x[0]:.2f}, bound {x[1]:.2f}")
