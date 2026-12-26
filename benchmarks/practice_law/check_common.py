"""Checks of CommonBelief on lives drawn from its own model and on made-up worlds that break it. Criteria in RESULTS.md.

mlq submit --name practice_law_common --max-parallel-runs 12 --cpus 4 --cwd "$PWD" -- .venv/bin/python benchmarks/practice_law/check_common.py [parts]
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
from common_belief import CommonBelief
from practice_law import DOWN, JUMP, RATE, RESOLUTION, START, UNIT, WOBBLE, PracticeLaw

SKILLS, LOOKS, LIFE = 35, (10, 30, 100, 300), 1000


class Course:
    """One path of the law in ln practice, at rest until `begin`. falls: losing jumps only."""

    def __init__(self, rng, falls=False, begin=0.0, longest=9.0):
        self.at = begin + np.sort(rng.uniform(0, longest, rng.poisson(RATE * (DOWN if falls else 1) * longest)))
        jump = JUMP * rng.exponential(size=len(self.at)) * (-1 if falls else np.where(rng.random(len(self.at)) < DOWN, -1, 1))
        x = np.concatenate([[0.0], np.cumsum(jump)])
        self.z = x if falls else x - np.minimum.accumulate(x)

    def __call__(self, practice):
        return UNIT * np.sinh(self.z[np.searchsorted(self.at, max(1 + np.log(max(practice, 1e-9)), 0.0), side="right")])


class World:
    """levels(k, own, total): true (movement, pay) of skill k. The default is the model."""

    def __init__(self, rng, a=None, b=None, s=None, payers=None):
        self.a, self.b, self.s = (rng.random() if v is None else v for v in (a, b, s))
        self.live = np.append(rng.random(SKILLS - 1) < self.a, True)
        self.pays = np.append(self.live[:-1] & (rng.random(SKILLS - 1) < self.b), True)
        if payers is not None:
            self.pays[:-1] = False
            self.pays[rng.choice(SKILLS - 1, payers, replace=False)] = True
            self.live |= self.pays
        self.begin = rng.exponential(1 / START, SKILLS)
        self.move = [Course(rng, begin=t) for t in self.begin]
        self.pay = [Course(rng, falls=not p, begin=t) for p, t in zip(self.pays, self.begin)]

    def practice(self, k, own, total):
        return own[k] + self.s * (total - own[k])

    def levels(self, k, own, total):
        n = self.practice(k, own, total)
        return (self.move[k](n), self.pay[k](n)) if self.live[k] else (0.0, 0.0)


class Recorded(World):
    """The model, but what pays follows recorded Hopper and Walker courses: a run is 1,000 episodes of practice."""

    def __init__(self, rng, **known):
        super().__init__(rng, **known)
        runs = np.load("/var/tmp/practice_law/curves.npz")
        for k in np.flatnonzero(self.pays):
            n, y = runs[runs.files[rng.integers(len(runs.files))]]
            gain = np.clip((y - y[:50].mean()) / y[:50].std(), 0, None)
            edges = np.searchsorted(n, np.linspace(0, n[-1], 201)[1:])
            mean = np.array([gain[a:b].mean() if b > a else 0 for a, b in zip(np.r_[0, edges], edges)])
            self.pay[k] = lambda practice, mean=mean: np.interp(practice, np.arange(201) * LIFE / 200, np.r_[0, mean])


class Lift(World):
    """The pay of every skill rises with all episodes alike. Nothing moves, no skill has progress of its own."""

    def __init__(self, rng):
        super().__init__(rng, a=0, b=0, s=1)
        self.common = Course(rng)

    def levels(self, k, own, total):
        return 0.0, self.common(total)


class LiftBoth(Lift):
    """As Lift, but movement rises too, by one course for all."""

    def __init__(self, rng):
        super().__init__(rng)
        self.moving = Course(rng)

    def levels(self, k, own, total):
        return self.moving(total), self.common(total)


class LiftOwn(Lift):
    """As LiftBoth, but every skill has its own course in the common practice: the model with a = b = s = 1."""

    def __init__(self, rng):
        World.__init__(self, rng, a=1, b=1, s=1)

    levels = World.levels


class Groups(World):
    """Practice is shared in full within groups of five and not beyond."""

    def practice(self, k, own, total):
        return own[k // 5 * 5 : k // 5 * 5 + 5].sum()


class Forgets(World):
    """No sharing; what is left alone is forgotten, by 1 / e in 100 episodes elsewhere."""

    def __init__(self, rng):
        super().__init__(rng, s=0.0)
        self.last = np.zeros(SKILLS)  # episodes elsewhere when last practised

    def practice(self, k, own, total):
        return own[k] * np.exp(-(total - own[k] - self.last[k]) / 100)


class Late(World):
    """No sharing; live skills show nothing for 20 own practices, then climb smoothly to 60 spreads."""

    def practice(self, k, own, total):
        return own[k]

    def levels(self, k, own, total):
        level = 60 * (1 - np.exp(-max(own[k] - 20, 0) / 100))
        return level * self.live[k], level * self.pays[k]


def see(rng, level, episodes=1.0):
    return level + WOBBLE * level * rng.standard_normal() + np.sqrt(1 / episodes + RESOLUTION**2) * rng.standard_normal()


def live(world, rng, beliefs, shares=None):
    """Practise by uneven shares and yield (episode, own) at the looks. Every belief sees the same."""
    own, total, k, left = np.zeros(SKILLS), 0, 0, 0
    shares = rng.dirichlet(np.full(SKILLS, 0.3)) if shares is None else shares
    while total < LOOKS[-1]:
        if left == 0:
            k, left = rng.choice(SKILLS, p=shares), rng.integers(1, 11)
        own[k], total, left = own[k] + 1, total + 1, left - 1
        move, pay = (see(rng, x) for x in world.levels(k, own, total))
        if hasattr(world, "last"):
            world.last[k] = total - own[k]
        for belief in beliefs:
            belief.record(k, move, pay)
        if total in LOOKS:
            yield total, own


def gain_later(world, k, own, total, more):
    ahead = own.copy()
    ahead[k] += more
    return world.levels(k, ahead, total + more)[1]


def place(draws, truth, rng):
    tie = np.abs(draws - truth) < 1e-6
    return ((draws < truth - 1e-6).sum() + rng.random() * (tie.sum() + 1)) / (len(draws) + 1)


def place_common(belief, world, rng):
    """Place of the true a, b, s in their posteriors, linear within the cells that the nodes' prior weights cut."""
    joint = belief._infer()
    n = int(np.sqrt(len(belief.a)))
    ab = joint.sum(0).reshape(n, n)
    prior = belief.w_ab.reshape(n, n).sum(1)
    out = []
    for post, w, truth in ((ab.sum(1), prior, world.a), (ab.sum(0), prior, world.b), (joint.sum(1), belief.w_s, world.s)):
        out.append(np.interp(truth, np.r_[0, np.cumsum(w)], np.r_[0, np.cumsum(post)]))
    return out


def one_calibration(args):
    kind, seed = args
    rng = np.random.default_rng([7, seed])
    world, belief = kind(rng), CommonBelief(0.0, 1.0, seed=seed)
    fine = CommonBelief(0.0, 1.0, seed=seed, share_nodes=80, start_times=20) if kind is World and seed < 40 else None
    rows = []
    for total, own in live(world, rng, [belief] + ([fine] if fine else [])):
        c = belief.common()
        places, bias = [], []
        for k in range(SKILLS):
            draws = belief.later(k, (10, 100, 700))
            truth = [gain_later(world, k, own, total, m) for m in (10, 100, 700)]
            places.append([place(d, t, rng) for d, t in zip(draws.T, truth)])
            bias.append(np.r_[draws.mean(0), truth])
        rows.append(dict(places=np.array(places), bias=np.array(bias), common=place_common(belief, world, rng), mean=c["mean"], sd=c["sd"], corr=c["corr"][[0, 0, 1], [1, 2, 2]],
                         truth=(world.a, world.b, world.s), moved=np.abs(fine.common()["mean"] - c["mean"]) if fine else np.full(3, np.nan)))
    return rows


def show_calibration(name, lives):
    print(f"\n== {name}: {len(lives)} lives. 50% / 90% intervals hold, mean place")
    for i, look in enumerate(LOOKS):
        r = [x[i] for x in lives]
        common, later = np.array([x["common"] for x in r]), np.array([x["places"] for x in r])
        held = lambda p, ax: np.stack([(np.abs(p - 0.5) < 0.25).mean(ax), (np.abs(p - 0.5) < 0.45).mean(ax), p.mean(ax)], -1).round(2)  # noqa: E731
        g = lambda key: np.array([x[key] for x in r])  # noqa: E731
        bias = np.array([x["bias"] for x in r]).sum(1)
        se = later.mean(1).std(0) / np.sqrt(len(r))
        print(f"{look:3d}: a {held(common[:, 0], 0)} b {held(common[:, 1], 0)} s {held(common[:, 2], 0)} | later +10 +100 +700:", " ".join(str(v) for v in held(later, (0, 1))), "se of mean place", se.round(3))
        print(f"     median sd a b s {np.median(g('sd'), 0).round(2)}; median corr ab as bs {np.median(g('corr'), 0).round(2)}, share beyond .7 {(np.abs(g('corr')) > 0.7).mean(0).round(2)};"
              f" mean abs error {np.abs(g('mean') - g('truth')).mean(0).round(2)}; posterior mean {g('mean').mean(0).round(2)}; forecast / truth of summed gain {(bias.mean(0)[:3] / np.maximum(bias.mean(0)[3:], 1e-9)).round(2)}")
        few = g("truth")[:, 0] < 0.2
        if few.any():
            print(f"     lives with a below .2 ({few.sum()}): median sd a b s {np.median(g('sd')[few], 0).round(2)}; 90th percentile of |corr| over all lives {np.quantile(np.abs(g('corr')), 0.9, 0).round(2)}")
        if np.isfinite(g("moved")).any():
            print("     twice the s nodes and 20 start times move the means by at most", np.nanmax(g("moved"), 0).round(3))


def one_trap(args):
    kind, seed = args
    rng = np.random.default_rng([8, seed])
    lifts = dict(lift=Lift, lift_moving=LiftBoth, lift_own_courses=LiftOwn)
    world = lifts[kind](rng) if kind in lifts else World(rng, a=0.5 + 0.5 * rng.random(), b=0.5 + 0.5 * rng.random(), s=0.5 + 0.5 * rng.random() if kind == "shared" else 0.0)
    beliefs = [CommonBelief(0.0, 1.0, seed=seed), CommonBelief(0.0, 1.0, seed=seed, sharing=0.0)]
    out = []
    for total, own in live(world, rng, beliefs):
        row = []
        for k in range(SKILLS - 1):
            ahead = own.copy()
            ahead[k] += 100
            row.append([world.levels(k, ahead, total + 100)[1] - world.levels(k, own, total + 100)[1]]
                       + [(b.later(k, [100.0]) - b.later(k, [0.0], elsewhere=100.0)).mean() for b in beliefs])
        joint = beliefs[0]._infer().sum(1)
        now = np.mean([world.levels(k, own, total)[1] for k in range(SKILLS - 1)])
        out.append(np.r_[np.mean(row, 0), now, beliefs[0].common()["mean"][2], joint[beliefs[0].s > 0.5].sum()])
    return out


def one_lean(args):
    kind, seed = args
    rng = np.random.default_rng([9, seed])
    world = (Recorded if kind == "recorded" else World)(rng, payers=1, b=0.0, s=0.0 if seed % 2 else None)
    belief, alone = CommonBelief(0.0, 1.0, seed=seed), PracticeLaw(0.0, 1.0, skills=SKILLS, seed=seed)
    count, out, more = np.zeros(SKILLS), [], np.linspace(0, 1, 25)[1:]

    class Alone:
        def record(self, k, move, pay):
            count[k] += 1
            alone.record(k, count[k], pay, 1.0)

    for total, own in live(world, rng, [belief, Alone()]):
        ahead = more * (LIFE - total)
        payer = np.flatnonzero(world.pays[:-1])[0]
        rows = [[np.mean([gain_later(world, k, own, total, m) for m in ahead]), alone.later(k, ahead).mean(), belief.later(k, ahead).mean()] for k in range(SKILLS - 1)]
        rows = np.array(rows)
        out.append(np.r_[rows.sum(0), rows[payer], np.delete(rows, payer, 0).sum(0), belief.common()["mean"][:2], belief.common()["sd"][1:], (world.live[:-1]).mean()])
    return out


def one_silence(args):
    kind, practices, seed = args
    rng = np.random.default_rng([10, seed])
    belief, out, more = CommonBelief(0.0, 1.0, seed=seed), [], np.linspace(0, 700, 25)[1:]
    course = [Course(rng, begin=rng.exponential(1 / START)) for _ in range(30)]
    price = lambda: (belief.common()["pays"][33], belief.later(33, more).mean(), belief.common()["pays"][0], belief.later(0, more).mean())  # noqa: E731
    out.append(price())
    for k in range(30):
        for n in range(1, practices + 1):
            belief.record(k, see(rng, course[k](n) if kind == "moving" else 0.0), see(rng, 0.0))
        if k + 1 in (5, 10, 30):
            out.append(price())
    return out


def one_starter(args):
    """Chance that the one paying skill still pays, and its price next to an untouched skill's, after 0, 5 or 15 others were given up."""
    late, given_up, practices, seed, start = args
    rng, more = np.random.default_rng([11, seed]), np.linspace(0, 700, 25)[1:]
    belief, out = CommonBelief(0.0, 1.0, seed=seed, start=start), []
    for k in range(given_up):
        for _ in range(practices):
            belief.record(k, see(rng, 0.0), see(rng, 0.0))
    for n in range(1, 21):
        level = 30 * (max(n - 10, 0) / 10 if late else n / 20)  # 30 spreads, built in 20 practices
        belief.record(20, see(rng, level), see(rng, level))
        if n in (5, 10, 12, 15, 20):
            pays = belief.common()["pays"]
            out.append([pays[20], pays[33], belief.later(20, more).mean(), belief.later(33, more).mean()])
    return out


def main():
    parts = sys.argv[1:] or ["time", "calibration", "trap", "lean", "silence", "broken", "starter"]
    began = time.time()
    if "time" in parts:
        rng, took = np.random.default_rng(0), []
        belief, world, more = CommonBelief(0.0, 1.0), World(rng, a=0.6, b=0.6, s=0.3), np.linspace(0, 700, 25)[1:]
        for t, _ in enumerate(live(world, rng, [belief])):
            for _ in range(5):
                a = time.perf_counter()
                belief.record(int(rng.integers(SKILLS)), 0.0, 0.0)
                b = time.perf_counter()
                belief._infer()
                c = time.perf_counter()
                for k in range(SKILLS):
                    belief.later(k, more).mean()
                took.append([1000 * (b - a), 1000 * (c - b), 1000 * (time.perf_counter() - c)])
        print("ms for record, inference, 35 x later at 24 times: median", np.median(took, 0).round(1), "worst sum", np.sum(took, 1).max().round(1))
    with Pool(4) as pool:
        if "calibration" in parts:
            show_calibration("the model", pool.map(one_calibration, [(World, i) for i in range(200)], 5))
        if "broken" in parts:
            for kind in (Groups, Forgets, Late):
                show_calibration(kind.__name__, pool.map(one_calibration, [(kind, i) for i in range(60)], 5))
        if "trap" in parts:
            for kind in ("lift", "lift_moving", "lift_own_courses", "shared"):
                lives = 240 if kind == "shared" else 40
                r = np.array(pool.map(one_trap, [(kind, i) for i in range(lives)], 5))
                print(f"\n== {kind}: gain credited to 100 own practices, mean over 34 skills and {lives} lives: truth, belief, belief with s = 0, present pay | mean s, chance s > .5")
                for i, look in enumerate(LOOKS):
                    print(f"{look:3d}: {r[:, i, :4].mean(0).round(1)} (se {(r[:, i, :4].std(0) / lives**0.5).round(1)}), medians {np.median(r[:, i, :4], 0).round(1)} | {r[:, i, 4:].mean(0).round(2)}")
        if "lean" in parts:
            for kind in ("law", "recorded"):
                r = np.array(pool.map(one_lean, [(kind, i) for i in range(200)], 5))
                print(f"\n== 1 of 34 pays, courses: {kind}. Mean gain over the rest of the life: truth, independent laws, common belief")
                for i, look in enumerate(LOOKS):
                    m, se = r[:, i].mean(0), r[:, i].std(0) / len(r) ** 0.5
                    print(f"{look:3d}: all 34 {m[:3].round(1)} (se {se[:3].round(1)}) = {(m[1:3] / m[0]).round(2)} times the truth; the payer {m[3:6].round(1)}; the 33 others {m[6:9].round(1)}; a {m[9]:.2f} b {m[10]:.2f} sd of b {m[11]:.2f}, of s {m[12]:.2f} (live in truth {m[13]:.2f})")
        if "silence" in parts:
            print("\n== price of a skill nobody practised, and of the first dud: chance to pay, mean gain over 700 own practices; after 0, 5, 10, 30 duds")
            for kind in ("still", "moving"):
                for practices in (1, 3, 10):
                    r = np.array(pool.map(one_silence, [(kind, practices, i) for i in range(40)], 5)).mean(0)
                    print(f"{kind:6s} {practices:2d} practices each: untouched {r[:, 0].round(3)} gain {r[:, 1].round(1)} | first dud {r[:, 2].round(3)} gain {r[:, 3].round(1)}")
        if "starter" in parts:
            print("\n== the one paying skill of 34, after 5, 10, 12, 15, 20 own practices: chance to pay (untouched skill) | gain forecast over 700 more, times an untouched skill's")
            for start in (START, 0.15):
                print(f"hazard {start}", "" if start == START else "(from the time at rest in the recorded runs; not the class)")
                for late in (True, False):
                    for practices in (3, 10):
                        for given_up in (0, 5, 15):
                            r = np.array(pool.map(one_starter, [(late, given_up, practices, i, start) for i in range(40)], 5))
                            m = r.mean(0)
                            print(f"{'silent for 10' if late else 'starts at once'}, {given_up:2d} given up after {practices:2d}: {m[:, 0].round(4)} ({m[:, 1].round(3)}) | {(m[:, 2] / m[:, 3]).round(3)}")
    print(f"\n{time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
