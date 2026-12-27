# Astra's body where one flow earns and learns: place x, velocity u, hidden w ~ N(0, 1), pay dY = (w x - x^2/2 - u^2/2) dt + dB, nothing else seen.
# Rule: x' = m - x + d, F' = m - F (a slow mean of where it has been aiming), d = sqrt(C) sign(x + F): move off by the doubt, to the side already leant to.
# Claim: what is lost against knowing w grows as T^(1/4), and no learner does better in order. Against it: d = 0, and d = +-C^(1/2) with the side redrawn.
import sys, numpy as np
name, size = sys.argv[1], float(sys.argv[2]); rng = np.random.default_rng(0); N, dt = 6000, .05
w = rng.standard_normal(N); x, m, F, C, lost = np.zeros(N), np.zeros(N), np.zeros(N), np.ones(N), np.zeros(N); marks = [2**k for k in range(3, 12)]; out = []
side = np.ones(N)
for i in range(int(marks[-1] / dt) + 1):
    t = i * dt
    if marks and t >= marks[0] - 1e-9: marks.pop(0); out.append((t, lost.mean(), lost.std() / N**.5, C.mean()))
    if name == "lean": side = np.where(x + F >= 0, 1., -1.)
    elif name == "redrawn" and i % 20 == 0: side = rng.choice([-1., 1.], N)
    u = m - x + size * np.sqrt(C) * side
    lost += dt * ((w - x)**2 + u * u) / 2
    gain = C * x / (1 + C * x * x * dt)
    m, F, C, x = m + gain * ((w - m) * x * dt + dt**.5 * rng.standard_normal(N)), F + dt * (m - F), C / (1 + C * x * x * dt), x + dt * u
e = [np.log2(b[1] / a[1]) for a, b in zip(out, out[1:])]
print(f"{name} x{size:g}: lost " + " ".join(f"{t:.0f}:{l:.1f}+-{s:.1f}" for t, l, s, _ in out[::2]) + " | growth power over the last doublings " + " ".join(f"{p:.2f}" for p in e[-4:]) + f" | doubt left {out[-1][3]:.4f}")
