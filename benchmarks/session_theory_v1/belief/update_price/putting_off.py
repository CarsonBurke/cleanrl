"""When does a critic that is wrong put a good try off for ever? One try (h turns, cost C, worth wqR a turn left after it); waiting pays 0 and changes nothing else."""
import numpy as np
w, q, R, C, h, N = .03, 1., 1., 1., 1, 400
n = np.arange(N + 1)
U = np.where(n > h, w * q * R * (n - h) - C, -C)
r = np.random.default_rng(0)

def life(Qtry, Qwait):
    """Turn at which the try is made, N if never."""
    for t in range(N):
        if Qtry[N - t] > Qwait[N - t]: return t
    return N

def carried_back(Qtry):
    V = np.zeros(N + 1); W = np.zeros(N + 1)
    for k in range(1, N + 1): W[k] = V[k - 1]; V[k] = max(Qtry[k], W[k])
    return W
true_wait = carried_back(U)
print("true surplus at birth", U[N], "| one turn's delay costs", w * q * R)
def tell(name, starts):
    s = np.array(starts); loss = U[N] - np.where(s < N, U[N - np.minimum(s, N - 1)], 0)
    print(f"{name}: tries after {np.median(s):.0f} turns (median), never in {(s == N).mean():.2f}; mean loss {loss.mean():.2f}")
tell("the try claimed .1 too low, waiting right          ", [life(U - .1, true_wait)])
tell("the try claimed 5 too low, waiting carried back from it", [life(U - 5, carried_back(U - 5))])
tell("the try claimed 5 too high, waiting carried back     ", [life(U + 5, carried_back(U + 5))])
tell("a fresh error of sd 1 on each claim, every turn   ", [life(U + r.normal(size=N + 1), true_wait + r.normal(size=N + 1)) for _ in range(2000)])
tell("claims fall with turns left, waiting carried back  ", [life(U[::-1] + 0 * U, carried_back(U[::-1]))])
for _ in range(2000):  # any claim that rises strictly with turns left: tried at once whenever claimed above 0
    c = np.sort(r.normal(size=N + 1)) * 5
    assert (c[1:] > carried_back(c)[1:]).tolist() == (c[1:] > 0).tolist() if c[0] <= 0 else True

# Astra's three ways in which carrying back is not enough.
def waits(T, d):  # one table kept for life, waiting claimed d too high on every turn
    V = np.zeros(N + 1); W = np.zeros(N + 1)
    for k in range(1, N + 1): W[k] = V[k - 1] + d; V[k] = max(T[k], W[k])
    return W
T = .01 * U
tell("claims squeezed to a hundredth, waiting .001 too high", [life(T, waits(T, .001))])
tell("claims not squeezed, waiting .001 too high          ", [life(U, waits(U, .001))])
M, los, sd = 4000, [], 0
for _ in range(4000):  # errors of mean 0 and vanishing size, kept in the table and carried back exactly
    j = np.arange(1, M + 1); spike = r.random(M) < 1 / M
    c = j / M + np.where(spike, 2, -2 / (M - 1)); s = np.flatnonzero(spike)
    los.append(1 - j[s[-1]] / M if len(s) else 0.)
print(f"rare kept errors of sd {2 * M**-.5:.3f}, mean 0: mean loss {np.mean(los):.3f} of 1; in the limit {1 - 2 / np.e:.3f}")
