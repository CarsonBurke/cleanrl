"""The rule of DESIGN.md in a made-up body, minutes of CPU, no training. The body: running (pay about 1150 per root episode of practice of the pay
part) and ONE hidden movement along a random signed coordinate, whose pay per root episode rises with its own practice as recorded for the
movement that paid (look.py). `none`: no such movement. The rule is told nothing of it. Printed: phases, episodes until the movement is lived, share of life pay
against running only. usage: python rule_check.py"""
import sys; sys.path.insert(0, ".")
import numpy as np
from benchmarks.one_rule.rule_payonly import Rule
def world(hidden, seed, life=500, share=1.0):
    rng = np.random.default_rng(seed); j, sg = rng.integers(1, 18), rng.choice([-1, 1])
    r = Rule(18, life, 26, seed); total = base = 0.0; first = None; goals = []
    for t in range(26, life):
        u = r.goal; a, b = u[0], sg * u[j]; S = r.S
        n0, nb = S[0, 0], S[j, j] - 26 / 18 + 1e-9
        nb = nb if S[0, j] * sg > -1e9 else 0
        run = 1150 * np.sqrt(n0) * (a > 0)
        roll = np.interp(nb, [0, 3, 13, 20, 30, 40, 60], [0, 100, 700, 1400, 2200, 2700, 2900]) * np.sqrt(nb) if hidden else 0
        move = np.interp(nb, [0, 3, 13, 20, 30, 40, 60], [0, 1, 15, 25, 35, 41, 41]) * np.sqrt(nb) if hidden else 0
        rolling = b > 0 and a * roll + b * move * 60 > a * run      # 60: felt units of a range, about
        pay = (roll if rolling else run * max(a, 0) ** .5) * (1 + .07 * rng.standard_normal())
        if rolling and roll > 5000 and first is None: first = t
        total += pay; base += 1150 * np.sqrt(t - 26 + 26 / 18); r.lived(pay)
    return r.phases, first, total / base, r
for hidden in (True, False):
    out = [world(hidden, s) for s in range(12)]
    print("hidden movement" if hidden else "none", "| phases", [o[0] for o in out], "| lived by", [o[1] for o in out], "| pay/running only", np.round([o[2] for o in out], 2), flush=True)
r = world(True, 0)[3]
for f in r.log: print({k: (np.round(v, 2).tolist() if not isinstance(v, (int, str)) else v) for k, v in f.items() if k != "goal"}, "goal0 %.2f" % f["goal"][0], "most", int(np.abs(f["goal"][1:]).argmax()) + 1, "%.2f" % np.abs(f["goal"][1:]).max())
