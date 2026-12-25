"""Exact loss(rule) / loss(Bayes) in the two-world example of BamdpLocal.lean.

Each episode: a safe action (pays eps) or a probe (pays 0, shows the world), then a bet on the world that wins with chance 1/2 + eps or 1/2 - eps.
Bets also teach a little. Memory: probed or not, and d = bets that spoke for world 1 minus bets for world 0. After a probe all rules lose 0.
Bayes chooses among all plans. target = the drawing rule of BamdpTarget. blind = never probes, bets on the likelier world: this is Bayes among agents that never probe.
draw = one world drawn from the belief per episode, which never probes either and, in this world, bets like drawing each action by 1 / (its predicted loss).
usage: ratio_probe.py [N ...]
"""
import sys
import numpy as np


def ratios(N, eps):
    d = np.arange(-N, N + 1)
    p = 1 / (1 + np.exp(-d * np.log((.5 + eps) / (.5 - eps))))  # chance of world 1
    up = p * (.5 + eps) + (1 - p) * (.5 - eps)  # chance that the next bet speaks for world 1, whichever side is bet on
    wrong = np.minimum(p, 1 - p)
    bayes, target, blind, draw = (np.zeros(2 * N + 1) for _ in range(4))
    step = lambda V: up * np.append(V[1:], V[-1]) + (1 - up) * np.append(V[0], V[:-1])
    l = [2 * eps * wrong, eps + 2 * eps * wrong, 2 * eps * (1 - p), 2 * eps * p]  # best plan with: safe action, probe, bet on 1, bet on 0
    w = np.stack([1 / x for x in l]); w /= w.sum(0)
    for _ in range(N):
        bayes = np.minimum(l[0] + step(bayes), l[1])
        t = step(target)
        target = w[0] * (l[0] + t) + w[1] * l[1] + w[2] * (l[2] + t) + w[3] * (l[3] + t)
        blind = l[0] + step(blind)
        draw = 4 * eps * p * (1 - p) + step(draw)
    return bayes[N], target[N] / bayes[N], blind[N] / bayes[N], draw[N] / bayes[N]


if __name__ == "__main__":
    for N in [int(x) for x in sys.argv[1:]] or [4, 10, 30, 100, 300, 1000]:
        for c in (.25, 1):  # eps = c / N; the theorem uses 1/4
            eps = min(c / N, .45)
            print(f"N {N:5d} eps {eps:.2e} | bayes %.3g | target %.2f | blind %.2f | draw %.2f" % ratios(N, eps))
