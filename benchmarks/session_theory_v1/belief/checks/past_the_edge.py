"""Is a short step past the lived band priced by the band? Not even for one stationary field.

k(d) = eta exp(-al d)/(2 al) + rho eta (d - L)_+ exp(-al (d - L)), |rho| <= 1/2. On [0, L] all
rho agree. Yet Var[X(L+h) | X on [0, L]] = (1 - rho^2) eta (1 - exp(-2 al h))/(2 al), since the
new part is linked to the far end of the band. Compared with conditioning on finer grids.
"""
import numpy as np

L, al, eta = 1.0, 1.0, 1.0


def k(d, rho):
    d = np.abs(d)
    x = np.maximum(d - L, 0)
    return eta * np.exp(-al * d) / (2 * al) + rho * eta * x * np.exp(-al * x)


h = 0.05
for rho in (0.0, 0.25, 0.5, -0.5):
    out = []
    for n in (400, 800, 1600):
        x = np.linspace(0, L, n + 1)
        G, c = k(x[:, None] - x[None], rho), k(L + h - x, rho)
        w = np.linalg.solve(G, c)
        out.append(k(0.0, rho) - w @ c)
    line = np.linspace(0, 3, 300)
    low = np.linalg.eigvalsh(k(line[:, None] - line[None], rho)).min()
    exact = (1 - rho**2) * eta * (1 - np.exp(-2 * al * h)) / (2 * al)
    print(f"rho {rho:+.2f}: variance {out[0]:.5f} {out[1]:.5f} {out[2]:.5f} -> {exact:.5f}; lowest eigenvalue {low:.1e}")
    assert low > -1e-9 and abs(out[-1] - exact) < 2e-3 * exact + 2e-4
