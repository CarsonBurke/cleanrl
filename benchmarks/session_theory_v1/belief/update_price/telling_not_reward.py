# (1) If i is already the whole worth of a turn (P_a V - V), a critic that sums i over later turns loses the contrast between acts:
#     T(a) - T(a') = (1-g) (P_a - P_a') (I - gK)^-1 V      (Astra's identity), checked on random chains.
# (2) rest_of_climb.py's two-skill body again, with true slopes drawn from the doubt the memory starts with, not placed off it.
import numpy as np, sys
rng = np.random.default_rng(0)
if sys.argv[1] == "identity":
    for g in (.9, .99):
        N, L = 12, 60
        K, P, Q = (rng.dirichlet(np.ones(N) * .3, N) for _ in range(3)); J = rng.standard_normal(N)
        V, x = np.zeros(N), J.copy()
        for _ in range(L): V += x; x = K @ x
        i = K @ V - V
        later = np.zeros(N); x = i.copy(); w = 1.0
        for _ in range(int(40 / (1 - g))): later += w * x; x = K @ x; w *= g
        summed = (P @ V + g * P @ later) - (Q @ V + g * Q @ later)
        want = (P - Q) @ V
        form = (1 - g) * (P - Q) @ np.linalg.solve(np.eye(N) - g * K, V)
        print("g %.2f: error of identity %.1e | summed contrast over right contrast %.4f" % (g, abs(summed - form).max(), abs(summed).mean() / abs(want).mean()))
else:
    M, T, n0, v = 400000, 400, 20, 4.0
    gated = sys.argv[1] == "gated"
    g1 = .3 + np.sqrt(v / n0) * rng.standard_normal(M); g2 = np.sqrt(v / n0) * rng.standard_normal(M) * float(sys.argv[2])
    N2 = n0 / float(sys.argv[2]) ** 2
    gate = (lambda a: 1 / (1 + np.exp(-12 * (a - .7)))) if gated else np.ones_like
    w1, w2, n1, n2 = np.full(M, .3), np.zeros(M), np.full(M, float(n0)), np.full(M, N2)
    J = []
    for t in range(T + 1):
        q = gate(w1); J.append((g1*w1 - w1**2/2 + (g2*w2 - w2**2/2) * q))
        y1 = g1 + np.sqrt(v) * rng.standard_normal(M); y2 = g2*q + np.sqrt(v) * rng.standard_normal(M)
        k = q / (n2 + q*q); w1, w2, n1, n2 = w1 + (y1-w1)/(n1+1), w2 + k*(y2-q*w2), n1+1, n2+q*q
    # expected one-turn gain in today's pay, from the doubt itself (exact for the first skill; gate held for the second)
    q0 = gate(np.array(.3)); gain = v/n0/(n0+1)/2 + q0 * (v/N2) * q0**2/(N2+q0**2)/2
    d = J[T] - J[0]
    print("%s, second slope's spread x%s: rest of the climb %.3f +- %.3f | n x gain in today's pay %.3f" % (sys.argv[1], sys.argv[2], d.mean(), d.std()/M**.5, n0 * gain))
