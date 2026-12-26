"""Paper check of the next rule, no training: practise the direction in which least was given up, smallest z'Lz, L = sum over practised episodes of
(pay of the best self - pay) z z'. Same made-up body as rule_check.py; every other episode is pay (v11's share). Practice of the hidden movement counts by
its squared share of the goal, with the right sign only. usage: python spend_check.py [draws] [felt size of a rad]"""
import sys
import numpy as np
own = [0, 3, 13, 20, 30, 40, 60]; pays = [0, 100, 700, 1400, 2200, 2700, 2900]; moves = [0, 1, 15, 25, 35, 41, 41]
FELT = float(sys.argv[2]) if len(sys.argv) > 2 else 55.0  # felt size of a rad in td7_one_rule_v1: 10 at 27k, 53 to 59 from 77k on
def life(stay, seed, T=500, whole=False, hold_pay_out=True):
    rng = np.random.default_rng(seed); j, sg = rng.integers(1, 18), rng.choice([-1, 1]); L = np.zeros((18, 18)); u = None; n0 = nb = 26 / 18; nb = 0.0
    aligned = changes = 0; first = best_n = None; spent = []; run_len = longest = 0; free = 0
    for t in range(26, T):
        best = 1150 * np.sqrt(n0)
        if t % 2: n0 += 1; roll_pay = np.interp(nb, own, pays) * np.sqrt(nb); first = first or (t if roll_pay > best else None); continue
        if u is None or not stay(L, u, spent):
            keep = np.arange(1 if hold_pay_out else 0, 18); w, V = np.linalg.eigh(L[np.ix_(keep, keep)]); null = V[:, w < w[0] + 1e-9 * (1 + w[-1])]
            u = np.zeros(18); v = null @ rng.standard_normal(null.shape[1]); u[keep] = v / np.linalg.norm(v)  # least spent; ties and the sign by lot, as the rule says nothing of them
            changes += 1; spent.append(0.0); run_len = 0
        a, b = u[0], sg * u[j]; n0 += a * a; nb += max(b, 0) ** 2
        roll, turn = np.interp(nb, own, pays) * np.sqrt(nb), np.interp(nb, own, moves) * np.sqrt(nb) * 4.4
        pay = roll if b > 0 and a * roll + b * turn * FELT > a * best else best * (abs(a) > .15) * (a > 0)
        c = max(best - pay, 0); free += c == 0; L += c * np.outer(u, u); spent[-1] += c; aligned += b > .7; run_len += 1; longest = max(longest, run_len)
        if t < 240: at240 = nb
    return changes, longest, at240, nb, first, free
rules = {"new goal every episode": lambda L, u, s: False,
         "stay until as much as the direction with most": lambda L, u, s: u @ L @ u < np.linalg.eigvalsh(L)[-1] - 1e-6,
         "stay until as much as all goals before": lambda L, u, s: s[-1] <= sum(s[:-1])}
for out in (False, True):
    for name, stay in rules.items():
        r = [life(stay, s, hold_pay_out=out) for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 200)]
        n240, n500, first = np.array([x[2] for x in r]), np.array([x[3] for x in r]), [x[4] for x in r]
        print(f"{'sensors only' if out else 'pay and sensors'} | {name}: goals {np.median([x[0] for x in r]):.0f}, longest stay {np.median([x[1] for x in r]):.0f}, practised at no cost {np.median([x[5] for x in r]):.0f} | own practice of the hidden movement at 240k {np.median(n240):.1f}"
              f" (90%: {np.quantile(n240, .9):.0f}), at 500k {np.median(n500):.1f} (90%: {np.quantile(n500, .9):.0f}) | outpays running by 240k {np.mean([f is not None and f <= 240 for f in first]):.2f}, by 500k {np.mean([f is not None for f in first]):.2f}")
