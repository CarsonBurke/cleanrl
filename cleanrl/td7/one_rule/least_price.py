"""The rule of least price over a life, for any belief that ExactPrice reads (benchmarks/one_rule/DESIGN.md, "v3").

LeastPrice is the rule; the replay and the made-up body run it as well. OneRule is all of td7_one_rule_v3 that isn't training: it is told every episode and says what the next one is
lived for. It holds no networks, so that any trainer can use it (its docstring says in which order).

Every episode: practise the skill of largest index, the largest sure pay worth giving up for practising it, as long as that beats the best saved state; else live by that state.
A saved state is what lived an episode of practice, before the training that followed. Its level is the belief's posterior right after that episode, and episodes it is lived again are
read by the belief's own likelihood. Being lived again is no practice: it isn't recorded for the skill.
Skills with equal histories have equal indices; the tie is broken at random, since the order of the list is not evidence."""
import importlib.util
import json
import os
import sys
import time

import numpy as np

from cleanrl.td7.one_rule.exact_price import ExactPrice


def load_belief(path):
    """path/to/file.py:Class"""
    file, name = path.split(":")
    sys.path.insert(0, os.path.dirname(os.path.abspath(file)))
    spec = importlib.util.spec_from_file_location(os.path.basename(file)[:-3], file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # ExactPrice looks the law's grid up there
    spec.loader.exec_module(module)
    return getattr(module, name)


class LeastPrice:
    def __init__(self, belief, seed):
        self.belief, self.price, self.rng = belief, ExactPrice(belief), np.random.default_rng([seed, 2])
        self.levels = np.concatenate([self.price.levels, -self.price.levels])  # in spreads above unpractised pay
        self.saved = []  # dict(skill, chance over levels, worth, lived)

    def told(self):
        """Chances of the level every skill had at its last look, (skill, level)."""
        b, out = self.belief, []
        for skill, chance in enumerate(b._chances()):
            down, up = (chance[:, kind] @ b._pay_level(skill, kind == 2) for kind in (1, 2))  # last entry: still resting
            up[0] += chance[:, 0].sum() + down[-1] + up[-1]  # the dead and the resting are at unpractised pay
            out.append(np.concatenate([up[:-1], down[:-1]]))
        return np.array(out)

    def worth(self, skill, chance):
        return float(self.belief.floor[skill] + self.belief.spread[skill] * (chance @ self.levels))

    def worths(self):
        """What the belief expects of an episode of every skill as it is now."""
        return self.belief.floor + self.belief.spread * (self.told() @ self.levels)

    def best(self):
        """The saved state of highest worth, or None."""
        return int(np.argmax([s["worth"] for s in self.saved])) if self.saved else None

    def choose(self, left):
        """left: episodes to come. Returns dict(skill, again: None or which saved state, index, best, ties)."""
        index = self.price.index(max(left, 1))
        state = self.best()
        best = self.saved[state]["worth"] if self.saved else None
        first = np.flatnonzero(index == index.max())
        again = best is not None and best >= index.max()
        skill = self.saved[state]["skill"] if again else int(self.rng.choice(first))
        return dict(skill=skill, again=state if again else None, index=index, best=best, ties=len(first))

    def practised(self, skill, movement, pay):
        """One episode of practice; movement in unpractised spreads along the skill, nan for pay itself. The state that lived it is saved."""
        self.belief.record(skill, movement, pay)
        chance = self.told()[skill]
        self.saved.append(dict(skill=skill, chance=chance, worth=self.worth(skill, chance), lived=1))

    def relived(self, state, pay):
        s, b = self.saved[state], self.belief
        fit = b._fit((pay - b.floor[s["skill"]]) / b.spread[s["skill"]], 1.0)
        s["chance"] = s["chance"] * np.concatenate([fit[1], fit[0]])
        s["chance"] /= s["chance"].sum()
        s["worth"], s["lived"] = self.worth(s["skill"], s["chance"]), s["lived"] + 1


def skills(sensors):
    """Up along every sensor, then down, then pay: unit wants over (pay, sensors), and names."""
    eye = np.eye(1 + sensors, dtype=np.float32)
    return np.concatenate([eye[1:], -eye[1:] + 0.0, eye[:1]]), [f"+{i}" for i in range(sensors)] + [f"-{i}" for i in range(sensors)] + ["pay"]


class OneRule:
    """What every episode is lived for. The trainer, at the end of every episode, in this order:

        if one.ended(step, steps, pay, change, broke): keep a copy of the weights that acted, as state len(one.rule.saved) - 1
        upload the episode
        one.choose(step)                             once random acting is over, also after its last episode; then one.want is lived next
        if one.again is None and life goes on: train on one.want, with as many updates as the episode just ended calls for, and act with the new weights
        else: act with the kept weights of state one.again, and train nothing

    So the training that belongs to a practice comes before it is lived, also for the first practice of a goal. Every practice has one burst, the first one after random acting
    included; the choice after the last episode has none.
    step: steps lived so far. pay, change: sum of rewards and raw net change of every sensor, up to the break if the episode broke.
    """

    def __init__(self, make_belief, sensors, total_steps, episode_steps, seed, folder):
        self.make_belief, self.sensors, self.total_steps, self.episode_steps, self.seed = make_belief, sensors, total_steps, episode_steps, seed
        self.wants, self.names = skills(sensors)
        self.PAY = 2 * sensors
        self.skill, self.again = None, None  # None: random acting
        self.rule, self.random = None, []  # random episodes: (pay, change)
        self.practice = np.zeros(len(self.wants))
        self.episodes, self.decisions = (open(os.path.join(folder, f"{name}.jsonl"), "a") for name in ("episodes", "decisions"))

    @property
    def want(self):
        return self.wants[self.PAY if self.skill is None else self.skill]

    def ended(self, step, steps, pay, change, broke):
        """Tells the belief. Returns whether the weights that lived the episode are a new saved state."""
        change, broke = np.asarray(change, dtype=np.float64), bool(broke)
        row = dict(step=step, skill=self.skill, again=self.again, steps=steps, broke=broke, pay=round(float(pay), 3), counted=round(float(pay) * (not broke), 3), change=np.round(change, 4).tolist())
        practised = False
        if self.skill is None:
            if not broke:  # a yardstick needs whole episodes
                self.random.append((float(pay), change))
        else:
            # A broken episode counts 0 in the life. That is more than unpractised pay, and a break must not look like a success.
            told = row["told"] = min(0.0, self.floor) if broke else float(pay)
            if self.again is not None:
                self.rule.relived(self.again, told)
            else:
                k, sign = self.skill % self.sensors, 1 if self.skill < self.sensors else -1
                moved = np.nan if self.skill == self.PAY else sign * (change[k] - self.move_floor[k]) / self.move_spread[k]
                self.rule.practised(self.skill, float(moved), told)
                self.practice[self.skill] += 1
                practised = True
        self.episodes.write(json.dumps(row) + "\n")
        self.episodes.flush()
        return practised

    def choose(self, step):
        """Sets skill, again and want for the next episode. Returns what to plot."""
        if self.rule is None:
            pay, change = np.array([p for p, _ in self.random]), np.array([c for _, c in self.random])
            self.floor, self.spread = float(pay.mean()), float(pay.std(ddof=1))
            self.move_floor, self.move_spread = change.mean(0), change.std(0, ddof=1)
            self.rule = LeastPrice(self.make_belief(self.floor, self.spread, skills=len(self.wants), seed=self.seed), self.seed)
            self.decisions.write(json.dumps(dict(floor=self.floor, spread=self.spread, move_floor=self.move_floor.tolist(), move_spread=self.move_spread.tolist())) + "\n")
        began = time.time()
        choice = self.rule.choose((self.total_steps - step) / self.episode_steps)
        took, self.skill, self.again, index = time.time() - began, choice["skill"], choice["again"], choice["index"]
        common = [round(float(x), 4) for x in self.rule.belief.common()["mean"]]
        self.decisions.write(json.dumps(dict(step=step, skill=self.skill, again=self.again, ties=choice["ties"], index=index.round(1).tolist(), best=choice["best"], best_state=self.rule.best(),
                                             own=self.practice.tolist(), told=self.rule.worths().round(1).tolist(), common=common, seconds=round(took, 3))) + "\n")
        self.decisions.flush()
        return dict(index=index.max(), index_pay=index[self.PAY], best_saved=self.floor if choice["best"] is None else choice["best"], lives_saved=self.again is not None, skill=self.skill,
                    skills_tried=(self.practice[: self.PAY] > 0).sum(), pay_practice=self.practice[self.PAY], seconds=took)

    def best(self):
        """(state, want) the rule holds best, or None."""
        state = self.rule.best() if self.rule else None
        return None if state is None else (state, self.wants[self.rule.saved[state]["skill"]])

    def close(self):
        self.episodes.close(), self.decisions.close()
