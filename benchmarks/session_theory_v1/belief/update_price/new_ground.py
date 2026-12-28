"""Exact sums for a chance of contact that lives on new ground, not on tries.

Contact points: a fixed Poisson field of unknown intensity lam. After t units of
ground without contact, p(t,e) = 1 - S(t+e)/S(t), S(t) = E exp(-lam t).
Illustrative numbers only: none is measured on HalfCheetah.
"""
import numpy as np

N, COST, GAIN, UNIT = 90_000, .61, 4.0 + 1 / 15, 1000
LAM = -np.log(.98)  # per 1,000 turns of equal new ground


def worth(log_s, turns, cost=COST):
    """Best stop: hit chance falls and remaining pay falls, so one-step rule."""
    t = np.arange(turns + 1) / UNIT
    s = np.exp(log_s(t))
    p = 1 - s[1:] / s[:-1]
    margin = p * GAIN * (turns - 1 - np.arange(turns)) - cost
    go = margin > 0
    stop = turns if go.all() else int(np.argmin(go))
    return (s[:stop] * margin[:stop]).sum(), stop, margin[0], p[0] * GAIN * (turns - 1)


sure = lambda t: -LAM * t
a, b, c = (worth(sure, n) for n in (N, N - 1, N))
print(f"sure: worth {a[0]:.1f}, after waiting a turn {b[0]:.1f}, difference {a[0]-b[0]:.2f}, "
      f"first margin {a[2]:.2f}, pG {a[3]:.2f}, stop at turn {a[1]}")
for shape in (10, 1, .1, .02):
    # Gamma birth law with the same mean intensity
    rate = shape / LAM
    w = worth(lambda t: -shape * np.log1p(t / rate), N)
    print(f"gamma shape {shape}: worth {w[0]:.1f}, stop at turn {w[1]}, first margin {w[2]:.2f}")
# rate of fall of the chance equals minus the variance (gamma shape 1)
t, d, rate = 3., 1e-4, 1 / LAM
h = lambda x: 1 / (rate + x)
print("h' ", (h(t + d) - h(t - d)) / (2 * d), " -Var ", -1 / (rate + t) ** 2)
