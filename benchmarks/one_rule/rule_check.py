"""The rule in a made-up body, on the CPU, no training. After 26 random episodes, running pays 1150 per root episode of practice of the pay part, and practice of one
hidden signed coordinate brings what pitch paid per root own episode in v11 (look.py), or nothing (`none`). The rule isn't told which coordinate.
A mixture does whichever of the two its goal prefers. usage: python rule_check.py [draws] [life]"""
import sys; sys.path.insert(0, ".")
import numpy as np
from cleanrl.td7.one_rule.rule import Rule
own = [0, 3, 13, 20, 30, 40, 60]
def world(hidden, seed, life=500, trace=False):
    rng = np.random.default_rng(seed); j, sg = rng.integers(1, 18), rng.choice([-1, 1])
    r = Rule(17, life, seed); total = base = 0.0; first = None; r.random = list(-280 + 80 * rng.standard_normal(26)); r.begin(); turn_, last, moves = 0, r.goal, 0
    err, saved, again = [], 0, 0
    for t in range(26, life):
        u = r.goal; a, b = u[0], sg * u[j]; n0, nb = r.S[0, 0], r.S[j, j] - 26 / 18
        run = 1150 * np.sqrt(n0)
        roll = np.interp(nb, own, [0, 100, 700, 1400, 2200, 2700, 2900]) * np.sqrt(nb) * hidden
        turn = np.interp(nb, own, [0, 1, 15, 25, 35, 41, 41]) * np.sqrt(nb) * hidden * 4.4  # rad per episode
        rolling = b > 0 and turn > 0 and a * roll + b * turn * 13 > a * run  # 13: about the felt size of a rad
        clean = saved if r.again else (roll if rolling else run * max(a, 0))
        pay = clean * (1 + .07 * rng.standard_normal()) - 280 + 80 * rng.standard_normal()
        if rolling and roll > 5000 and first is None: first = t
        total += pay; base += 1150 * np.sqrt(t - 26 + 26 / 18) - 280
        f, better = r.lived(pay); again += f['b'] == 0; saved = clean if better else saved; err.append((f["paid"] - f["forecast"]) / f["spread"]); r.choose(); moves += (r.goal @ last) < .9; last = r.goal
        if trace and (t < 60 or t % 20 == 0): print(f"t {t} index {f['index']:.0f} b {f['b']} forecast {f['forecast']:.0f}+-{f['spread']:.0f} paid {pay:.0f} size {f['size']:.0e} q {f['q']:.0e} pay part {u[0]:.2f} hidden {b:.2f} most other {np.abs(np.delete(u, [0, j])).max():.2f}")
    return (moves, again), first, total / base, np.mean(np.abs(err) < 1)
if __name__ == "__main__":
    D = int(sys.argv[1]) if len(sys.argv) > 1 else 6; L = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    for hidden in (1, 0):
        out = [world(hidden, s, L, trace=(s == 0)) for s in range(D)]
        print("hidden movement" if hidden else "none", "| (changes of goal beyond 25 degrees, episodes lived by a saved self)", [o[0] for o in out], "| pays 5000 at", [o[1] for o in out], "| life pay / running only", np.round([o[2] for o in out], 2), "| within one width", np.round([o[3] for o in out], 2), flush=True)
