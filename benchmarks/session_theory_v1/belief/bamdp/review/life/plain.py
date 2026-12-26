"""Try each of K wants T times, then settle on the best estimate or the earner. Coins, ripe at once (rho = 1). Worst ratio of the told agent, N max(m, e), to the rule's mean, over many worlds."""
import math
import numpy as np
K, a, e = 10, .5, .5
def bound(N):  # proved: loss <= K T M + 2 N sqrt(log(2K) / (2T)), M = max(m, e) >= e; needed: loss <= a / (1 + a) N M
    T = np.arange(1, N // K)
    return bool(((K * T / N + 2 * np.sqrt(math.log(2 * K) / (2 * T)) / e) <= a / (1 + a)).any())
lo, hi = 100, 10**8
while hi - lo > 1:
    mid = (lo + hi) // 2
    lo, hi = (lo, mid) if bound(mid) else (mid, hi)
print("N0 by the hand bound", hi)
T = np.arange(1, hi // K); best = int(T[np.argmin(K * T / hi + 2 * np.sqrt(math.log(2 * K) / (2 * T)) / e)])
print("T at that N0", best)
r = np.random.default_rng(1)
def ratio(N, T, th, n=4000):
    c = r.binomial(T, th, (n, K)) / T
    i = c.argmax(1); use = c[np.arange(n), i] > e
    late = np.where(use, th[i], e)
    return N * max(th.max(), e) / (T * th.sum() + (N - K * T) * late).mean() if K * T < N else np.inf
worlds = [np.zeros(K), np.ones(K)] + [np.r_[m, np.full(K - 1, o)] for m in np.linspace(0, 1, 41) for o in np.linspace(0, m, 9)] + list(r.random((300, K)))
for N, T in ((hi, best), (3000, 60), (1000, 25), (500, 14)):
    s = [ratio(N, T, w) for w in worlds]
    print(N, T, "worst told / plain", round(max(s), 3), "at", np.round(worlds[int(np.argmax(s))][:3], 2))
# N0 of the theorem as proved, S = 1, l = 1, b large, G = 0
def lost(N, room): 
    be = math.sqrt(K + room + 2 * math.log(N)); return math.sqrt(2 * N * math.log(N)) + 2 * be * math.sqrt(N * math.e * 2 * room)
for name, half in (("log", 1), ("half log", .5)):
    N = 1000
    while 1.5 * (2 + lost(N, half * K * math.log(1 + N / K))) > a * e * N: N = int(N * 1.02) + 1
    print("theorem's N0, room =", name, f"{N:.2e}")
