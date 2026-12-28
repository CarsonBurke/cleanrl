"""The turns-left critic at the newest place of one life. Fixed way of acting, so each row's child is the next row.
Claim(h) there = weights on lived rows . [pay + claim(h-1) at their children], minimum-norm fit, plain pay (level 0).
Three memories read by the critic: nothing (constant), a slowly growing read of the memory (constant + age), and that
growing read without a constant. Pay on the tape: flat 1, or slowly improving as in a stuck life."""
import numpy as np

T, H = 200, 2000
age = np.arange(T + 1) / T
for pay, r in (("flat 1.0", np.ones(T)), ("rising .9 to 1.1", .9 + .2 * np.arange(T) / T)):
    for name, F in (("constant only", np.ones((T + 1, 1))), ("constant + memory", np.c_[np.ones(T + 1), age]), ("memory only", age[:, None])):
        X, Xn = F[:-1], F[1:]
        G = np.linalg.pinv(X); w = np.zeros(F.shape[1]); out = []
        rad = np.abs(np.linalg.eigvals(G @ Xn)).max()
        for h in range(1, H + 1):
            w = G @ (r + Xn @ w)
            if h in (10, 200, 2000): out.append(f"h={h}: {F[-1] @ w / h:8.3g}")
        print(f"pay {pay:17s} reads {name:18s} claim per turn left at the edge: {', '.join(out)}   growth factor {rad:.4f}")
