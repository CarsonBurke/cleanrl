"""34 silent skills, one good at place p of a fixed order, uniform learned share, a = .5. Least value of `main`'s bound, exact."""
import math
import numpy as np
K, a = 34, .5
def price(q, L, N):
    b = N / (N + 1); R, Q = (1 - b**L) / (1 - b), q * b ** (L - 1)
    return min((R - Q) / (R + Q * N), 1.0)
print("mean over the place of the good skill (worst place). go least: only what the rule itself meets; go plain: every skill that may still pay, whole building")
for N in (500, 1000):
    for L in (5, 20):
        ek = math.exp(L / N) / N
        true, least, plain, wait, after, found = [], [], [], [], [], 0
        for p in range(K):
            t = k = 0; loss = w = 0.0; f = False; w_after = 0.0
            go = 0.0
            while k < K and price(1 / (k + 2), L, N) < a and t < N:
                n = min(L, N - t); q = 1 / (k + 2)
                w += n * min(a, ek * (L - q) / q); t += n
                hit = k == p and n == L
                loss += n - hit; go += n - hit; k += 1
                if hit: f = True; break
            left = N - t
            if f: x = left * min(a, ek * (L - 1))
            else:
                loss += left * a; q = 1 / (k + 2); x = left * min(a, ek * (L - q) / q)
            w += x
            # skills never begun: met at their first history, worth it at the start -> their first practice is charged
            go += K - k
            assert a + N * a / 2 >= 1
            true.append(loss); least.append(go + w); plain.append(K * L - 1 + w); wait.append(w); after.append(x if f else 0); found += f
        m = lambda v: f"{np.mean(v):6.0f} ({np.max(v):5.0f})"
        low = N * min(a, ek * (L - 1))
        print(f"N {N:5} L {L:3}  found {found}/34  true {m(true)}  main, go least {m(least)}  main, go plain {m(plain)}  of it wait {m(wait)}, after it is found {np.mean(after):5.1f}, never_less {low:5.1f}   from_grain (w=1/35) {K*L*(1+35*math.exp(L/N)):.0f}  never practising {a*N:.0f}")
