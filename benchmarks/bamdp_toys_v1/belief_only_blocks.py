"""The rows of clues of ../bamdp_reference_v1/belief_only_run1.py (job 46677) with the block shares of BamdpBeliefOnlyRate: worst ratio to the Bayes loss over all
N up to 16,384. `cut`: scales k <= 14 only, as job 46677 did. `all k`: the shares of k > 14 are played as k = 14; `same` says that from k = 13 on, and at the best
undiscounted plan for N = 16,384, the first move is the same in every state, so nothing is lost by that."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bamdp_reference_v1"))
from belief_only_camp import KS, W_eq, W_pr, play, shares, solve

j = [int(np.log2(k + 1)) for k in KS]; block = np.array([1 / (2 ** i * (i + 1) * (i + 2)) for i in j]); tail = lambda w: np.append(w[:-1], w[-1] + 1 - w.sum())
for K in (1, 2, 4, 8, 16, 32):
    l, c = 0.01, 0.25; acts = lambda d: [(l if d else 0, d)] + ([(c, d - 1)] if d else []); order, V, first, plan = solve(K, acts); out = []
    for name, w in (("equal, told N < 2^15", W_eq), ("slow, cut", W_pr), ("slow, all k", tail(W_pr)), ("block, cut", block), ("block, all k", tail(block))): U = play(order, acts, shares(plan, acts, w))[K]; x = U[1:] / V[K][1:]; i = int(np.argmax(x)); out.append(f"{name} {x[i]:.3f} at N={i + 1}")
    print(f"clues {K:2d}: " + "; ".join(out) + f"; same {all(p[-1] == p[-2] == first[s][-1] for s, p in plan.items())}", flush=True)
