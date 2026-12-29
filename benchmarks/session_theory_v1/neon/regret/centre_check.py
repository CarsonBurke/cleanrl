"""Item 40 in one weight: the centre of the claims left by one-sided cuts on every own row, against the bound.
Start c; acts 0, 1, 2 land at y = 0, 1, 2 for fees 0, c, c + b (c < b); y w is paid; first worth 2w - c - b, right while w >= b.
Starts are picked to hurt: the held claim is put a hair under c, so that the miss is tiny and the loss is not."""
import math
import numpy as np

rng, R, T, worst = np.random.default_rng(0), 2., 400, (0, 0, 0)
q = 5 * (1 - 1 / math.e) / 4
for trial in range(4000):
    w, d = rng.uniform(.3, 1), 1 / T
    lo, hi, loss, over, n = 0., 1., 0., 0., 0
    style = trial % 3
    for t in range(T):
        m = (lo + hi) / 2
        c = {0: m + 10 ** rng.uniform(-9, -1), 1: rng.uniform(0, w), 2: m * rng.uniform(.9, 1.1)}[style]
        c = min(max(c, 0.), w); b = min(c + 10 ** rng.uniform(-9, -.5), w)
        fee, y = np.array([0, c, c + b]), np.arange(3.)
        x = int((y * m - fee).argmax()); real = y * w - fee
        g = real[2] - real[x]; M = y[x] * m - fee[x] - (2 * m - c - b); loss += g; over += max(-M, 0); n += 1
        # cut Z <= d on the acted row, Z(w) = (y_x - 2) w - fee_x + c + b
        if x < 2: lo = max(lo, (c + b - fee[x] - d) / (2 - y[x]))
    bound = R * math.log(max(2. / d, 1)) / math.log(1 / q) + 5 * (n * d + over)
    worst = max(worst, (loss / bound, loss, bound))
print("4000 lives of 400 episodes: largest loss/bound %.3f (loss %.2f, bound %.1f)" % worst)
