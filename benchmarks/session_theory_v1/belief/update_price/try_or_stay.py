"""Exact gap (try - stay) when hope sits only on leaving, and whether a many-turn try keeps going.
Closed forms are Astra's; here they are checked against plain backward induction."""
import numpy as np
from functools import lru_cache
b, H = 600/90, 90
laws = {"q=.02 sure": lambda j: .98**j,
        "Beta(1,49)": lambda j: 49/(49+j),
        "q=.05 with .4 else 0": lambda j: .4*.95**j+.6,
        "q=1 with .02 else 0": lambda j: 1. if j == 0 else .98}
worst = 0
for name, S in laws.items():
    p = lambda j: 1-S(j+1)/S(j)
    @lru_cache(None)
    def O(h, j): return 0. if h == 0 else max(stay(h, j), go(h, j))
    def stay(h, j): return O(h-1, j)
    def go(h, j): return -1+p(j)*b*h+(1-p(j))*O(h-1, j+1)
    for h in range(1, H+1):
        for j in range(H-h+1):
            c = sum(S(j+i)/S(j)*max(p(j+i)*b*(h-i)-1, 0) for i in range(h))
            worst = max(worst, abs(c-O(h, j)))
            assert (go(h, j) > stay(h, j)+1e-12) == (p(j)*b*h > 1+1e-12)
    j, h = 0, H
    while h and go(h, j) > stay(h, j): j, h = j+1, h-1
    print(f"{name:22s} gap at birth {go(90,0)-stay(90,0):9.5f}  after one failure {go(89,1)-stay(89,1):9.5f}  tries if all fail {j}")
print("closed form v backward induction, worst difference", worst)

# many-turn try: L acts, costs c_i, observed progress l, aborting loses progress; prize G per turn left at completion
rng = np.random.default_rng(1); slack = np.inf; entered = 0
for _ in range(3000):
    L, T = int(rng.integers(2, 7)), 30
    c, G, chance = rng.exponential(1, L), rng.exponential(1), rng.random()
    V = np.zeros((T+1, L)); Go = np.full((T+1, L), -np.inf)
    # one-off: failure (seen on completion) ends all hope, success pays G for each turn left
    for h in range(1, T+1):
        for l in range(L):
            Go[h, l] = -c[l]+(chance*G*(h-1) if l == L-1 else V[h-1, l+1])
            V[h, l] = max(Go[h, l], V[h-1, 0])
    for h in range(L, T+1):
        entry = Go[h, 0]-V[h-1, 0]
        if entry > 1e-9:
            entered += 1
            for l in range(1, L):
                slack = min(slack, Go[h-l, l]-V[h-l-1, 0]-entry-c[:l].sum())
print(f"many-turn tries entered {entered}; least (margin - entry gap - cost already paid) {slack:.2e}")
