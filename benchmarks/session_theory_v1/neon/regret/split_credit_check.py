"""Check of item 168: act X -> memory bit W = X Z (mean of Z is al) -> later pay Y = be W + leak X + noise."""
import numpy as np

r = np.random.default_rng(1)
n, al, be, reps = 400, .1, .1, 100000
for leak in (0., -.02):
    a, b, d = [], [], []
    for _ in range(reps // 5000):
        X = r.choice(np.array([-1, 1], np.int8), (5000, n)); Z = np.where(r.random((5000, n)) < (1 + al) / 2, 1, -1)
        W = X * Z; Y = be * W + leak * X + r.standard_normal((5000, n))
        a.append(Z.mean(1)); b.append((W * Y).mean(1)); d.append((X * Y).mean(1))
    a, b, d = map(np.concatenate, (a, b, d)); s = a * b; true = al * be + leak
    wrong = lambda v: float((np.sign(v) != np.sign(true)).mean() - .5 * (v == 0).mean())
    print(f"leak {leak:+.2f} true {true:+.3f} | split mean {s.mean():+.4f} var {s.var():.6f} wrong {wrong(s):.4f}"
          f" | direct mean {d.mean():+.4f} var {d.var():.6f} wrong {wrong(d):.4f}")
print("formula var split", (be**2 * (1 - al**2) + al**2) / n + (1 - al**2) / n**2, "direct", (be**2 * (1 - al**2) + 1) / n)
