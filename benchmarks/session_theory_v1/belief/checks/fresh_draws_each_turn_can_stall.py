"""Two bodies, exact belief, sure physics (Astra). Place 0: wait (0, stay) or advance (0, to 1). Place 1: return (-1/2, to 0) or finish (+1 in the good body,
-1 in the bad one, to 0). Good body has prior chance p. Greedy way of a draw: good -> advance, finish; bad -> wait, return. Only finishing tells the body.
Exact expected loss against the way that knows the body, over T turns: a draw renewed every turn, or renewed only at place 0 (a real reset)."""
import numpy as np
def loss(p, T, hold):
    q = lambda known, good: float(good) if known else p          # chance that the present draw is 'good'
    tot = 0.
    for good, w in ((1, p), (0, 1 - p)):
        m = {(0, 0): 1.}; pay = 0.                               # (place, body known): mass
        for _ in range(T):
            new = {}
            def add(k, v): new[k] = new.get(k, 0.) + v
            for (x, kn), v in m.items():
                if x == 0: a = q(kn, good); add((1, kn), v * a); add((0, kn), v * (1 - a))
                else:                                            # held draw: whoever came here drew 'good'
                    a = 1. if hold and not kn else q(kn, good); pay += v * (a * (1 if good else -1) - (1 - a) * .5); add((0, 1), v * a); add((0, kn), v * (1 - a))
            m = new
        tot += w * ((T / 2 if good else 0) - pay)
    return tot
print('   p       T | loss, fresh each turn | held until the reset | sqrt(T x prior entropy)')
for p in (.1, .03, .01, .003):
    T = int(1 / (4 * p * p)); h = -p * np.log(p) - (1 - p) * np.log(1 - p); a, b = loss(p, T, 0), loss(p, T, 1); print(f'{p:5} {T:7d} | {a:12.2f} | {b:12.2f} | {(T * h) ** .5:8.2f}'); assert a >= .75 * T * p * (1 - p) - 2
