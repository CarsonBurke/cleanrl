"""A fixed level miss e_i(x), |e| <= M, inside sum z_i (e_i - e_next), z = s + W, W_i = E[earlier s | state_i] exactly, on a small chain of known law.
Claim (Astra): rms <= 2 M sqrt(I), I = sum E s^2, for any H and any mixing time. The same-turn sign and the full trace are shown beside it.
n states in a row with walls, always started at the left end (on a ring with an even start W is 0 and nothing is tested); act +-1 with chance 1/2 (s = +-1) pushes the walk with chance `move`, else stays. Small `move` = slow mixing. Worst case over e by age is
taken as e = M sign(.) fixed functions of state: a half-row step, and one alternating with age."""
import numpy as np
r = np.random.default_rng(0); n, N, M = 12, 20000, 1.
for move in (1., .1, .01):
    for H in (10, 100, 1000):
        # exact forward rule for W_i(x): mass p, G(x) = E[z_{i-1}; x_i = x]
        p = np.eye(n)[0]; W = np.zeros((H, n)); G = np.zeros(n)
        for i in range(H - 1):
            up, dn = (G + p) / 2, (G - p) / 2                       # E[(z_{i-1}+s_i); s=+1], [s=-1] with E[z_{i-1};x] = G
            R = lambda v: np.r_[0, v[:-2], v[-2] + v[-1]]; Lf = lambda v: np.r_[v[0] + v[1], v[2:], 0]
            G, p = (1 - move) * G + move * (R(up) + Lf(dn)), (1 - move) * p + move * (R(p) + Lf(p)) / 2; W[i + 1] = G / np.maximum(p, 1e-300)
        x = np.zeros(N, int); T = np.zeros(N); step, alt = np.zeros((3, N)), np.zeros((3, N)); half = np.where(np.arange(n) < n // 2, M, -M)
        for i in range(H):
            s = r.choice([-1., 1.], size=N); x2 = np.clip(x + (s * (r.random(N) < move)).astype(int), 0, n - 1); z = np.stack([s, T + s, s + W[i][x]])
            step += z * (half[x] - (i < H - 1) * half[x2]); alt += z * ((-1) ** i) * (half[x] + (i < H - 1) * half[x2]); T += s; x = x2
        f = lambda v: ' / '.join(f'{q:5.2f}' for q in np.sqrt((v ** 2).mean(1)) / (M * H ** .5)); g = lambda v: ' / '.join(f'{q:6.2f}' for q in v.mean(1) / H ** .5)
        print(f'move {move:4} H {H:4d}: rms/(M sqrt I), same turn / whole trace / faded: step {f(step)} | alternating {f(alt)} || mean: step {g(step)} | alternating {g(alt)} | max |W| {abs(W).max():.2f}')
        assert max(np.sqrt((v[2] ** 2).mean()) for v in (step, alt)) <= 2 * M * H ** .5 * 1.03
