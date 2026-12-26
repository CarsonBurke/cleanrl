"""A made-up body for the rule of least price: 34 goals and pay, courses by own practice only, no training, no simulator. Written before the final belief was run in it; criteria: DESIGN.md.
    pay skill    1150 per root of its own practice
    paying       forward pitch's own course in v11 (look.py): movement and pay by own practice, nothing for the first 3, 2400 at 13, 6300 at 20, 17000 at 40, 22500 at 60
    useless      the same movement, never any pay
    six stop     movement comes up to 6 spreads of random acting within an episode or two and stays there; no pay
    the rest     dead
Which goal is which is drawn anew in every life. Worlds: `paying` has all of these; `useless` has no paying goal; `neither` has neither. An episode pays its level +- 7%, +- 80, less 280.
usage: price_body.py run OUT.json WORLD FIRST LAST FILE:CLASS   |   price_body.py read OUT.json..."""
import json, sys, time; sys.path.insert(0, ".")
import numpy as np
LIFE, STOP, START, FLOOR, SPREAD, PITCH = 1000, 500, 26, -280., 80., 1.56  # PITCH: spread of net pitch under random acting, rad per episode (unpractised.py)
OWN = [0, 3, 13, 20, 30, 40, 60]
running = lambda n: 1150 * np.sqrt(n)
rolling = lambda n: np.interp(n, OWN, [0, 100, 700, 1400, 2200, 2700, 2900]) * np.sqrt(n)
turning = lambda n: np.interp(n, OWN, [0, 1, 15, 25, 35, 41, 41]) * np.sqrt(n) * 4.4 / PITCH
def live(world, seed, make):
    from cleanrl.td7.one_rule.least_price import LeastPrice
    rng = np.random.default_rng([seed, 7]); kind = np.array(["paying", "useless"] + ["stops"] * 6 + ["dead"] * 26)
    if world != "paying": kind[0] = "dead"
    if world == "neither": kind[1] = "dead"
    kind = np.append(rng.permutation(kind), "pay"); own = np.zeros(35); rule = LeastPrice(make(FLOOR, SPREAD, seed=seed), seed); levels, log = [], []
    noise = rng.standard_normal((STOP, 3))  # the same luck by episode in every world
    for t in range(START, STOP):
        c = rule.choose(LIFE - t); k = c["skill"]
        if c["again"] is None:
            own[k] += 1; n = own[k]; level = running(n) if k == 34 else rolling(n) if kind[k] == "paying" else 0.
        else: level = levels[c["again"]]
        pay = level * (1 + .07 * noise[t, 0]) + FLOOR + SPREAD * noise[t, 1]
        if c["again"] is None:
            move = np.nan if k == 34 else dict(paying=turning(n), useless=turning(n), stops=6 * (1 - np.exp(-n)), dead=0.)[kind[k]] + noise[t, 2]
            levels.append(level); rule.practised(k, move, pay)
        else: rule.relived(c["again"], pay)
        log.append(dict(t=t, k=k, kind=str(kind[k]), again=c["again"], own=own[k], level=level, pay=pay, index=float(c["index"].max()), best=c["best"], common=[round(float(x), 3) for x in rule.belief.common()["mean"]]))
    return dict(world=world, seed=seed, kind=kind.tolist(), log=log)
def read(files):
    R = [r for f in files for r in json.load(open(f))]; life = lambda r: sum(e["pay"] for e in r["log"]) / 1e6; only = sum(running(t - START + 1) + FLOOR for t in range(START, STOP)) / 1e6
    print(f"running only from {START}k to {STOP}k: {only:.2f}M; a level of {running(240 - START):.0f} at 240k")
    for w in ("paying", "useless", "neither"):
        A = sorted((r for r in R if r["world"] == w), key=lambda r: r["seed"])
        if not A: continue
        spent = {k: np.mean([sum(e["kind"] == k and e["again"] is None for e in r["log"]) for r in A]) for k in ("pay", "paying", "useless", "stops", "dead")}
        print(f"{w}: {len(A)} lives, life pay {np.mean([life(r) for r in A]):.2f}M {np.round([life(r) for r in A], 2)}; practice {({k: round(float(v), 1) for k, v in spent.items()})}, saved states lived {np.mean([sum(e['again'] is not None for e in r['log']) for r in A]):.0f}; first pay practice at {[next((e['t'] for e in r['log'] if e['k'] == 34), None) for r in A]}")
        if w == "paying":
            own = np.array([max([e["own"] for e in r["log"] if e["kind"] == "paying" and e["t"] < 240], default=0) for r in A]); run = np.array([max([e["own"] for e in r["log"] if e["k"] == 34 and e["t"] < 240], default=0) for r in A])
            print(f"  by 240k: own practice of the paying goal {own}, of running {run}; PASS part 1 (rolling above {running(240 - START):.0f}, what running from the start would pay): {np.mean(rolling(own) > running(240 - START)):.2f} of lives, bar .50; above running as practised: {np.mean(rolling(own) > running(run)):.2f}")
    by = {(r["world"], r["seed"]): life(r) for r in R}; s = [k[1] for k in by if k[0] == "useless" and ("neither", k[1]) in by]
    if s: print(f"PASS part 2: life pay with the useless goal alone over neither: {sum(by['useless', i] for i in s) / sum(by['neither', i] for i in s):.2f}, bar .90; by life {np.round([by['useless', i] / by['neither', i] for i in s], 2)}")
if __name__ == "__main__":
    if sys.argv[1] == "read": read(sys.argv[2:])
    else:
        from cleanrl.td7.one_rule.least_price import load_belief
        out, world, a, z = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); make, res, t0 = load_belief(sys.argv[6]), [], time.time()
        for seed in range(a, z):
            res.append(live(world, seed, make)); json.dump(res, open(out, "w")); print(f"{world} {seed}: {sum(e['pay'] for e in res[-1]['log']) / 1e6:.2f}M, {time.time() - t0:.0f} s", flush=True)
        read([out])
