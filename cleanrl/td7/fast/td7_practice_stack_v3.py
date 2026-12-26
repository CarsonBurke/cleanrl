# TD7 PRACTICE STACK v3: commitment without a chooser (benchmarks/whole_life_v1/RECORDING.md). v2 with two new rules in place of one_rule_v3:
#
#   held_acts      td7_practice_control_v2, and to its acts is added f_w(state), a fixed smooth random function whose last layer w is held for a while.
#   held_practice  the networks and losses of td7_practice_value_v11, but the want is a random unit vector w over pay and the 17 changes.
#   Both           chance alone says how long a w is held, 1 / n for n units of 100 steps or more, and pay never. Half of the new w are variations of an
#                  earlier one. Between two holds the arm lives by plain pay for a length from the same law. The whole timetable is drawn when the random
#                  steps are over (holds.npz), so nothing that is lived can touch it.
#
#   Learning  cleanrl/shared/td7_stack.py: all arms' updates are one stacked batch and one captured CUDA graph.
#   Living    cleanrl/shared/hc_lives.c: an episode of every arm at once, one thread each, policy and physics in C.
#   Rules     control_v2 and value_v11 are the single trainers', whose own code is used here. What an arm draws comes from its own generators, so it
#             does not depend on what runs beside it.
#   Evaluation runs in a background thread on a copy of the weights: it has its own environments and feeds nothing back.
#   stream    seeds an arm's batches (rows, target noise, wants, actor noise) and its timetable of holds, and nothing else.
#   A part of an arm that fails, or weights that are no longer finite, end that arm (failed.txt in its folder), not the others; the job then still ends
#             with an error.
#
# Every arm writes its own runs/ folder with the single trainer's tags; time/* there are the whole stack's. Beside them:
#   steps.npy       every lived step (STEP below; rows with episode 0 were never lived). The last episode is missing if the end of life cut it short.
#   episodes.jsonl  and life/capped_pay: a broken episode counts 0, one above 26,000 counts 26,000 (L in benchmarks/one_rule/DESIGN.md).
#   holds.npz       the timetable, every w, and what turns w into acts or wants (Holds below).
# --arms is a JSON list (or a file with one); an arm is any field of Arm below. "rule" sets what differs between the trainers:
#   --arms '[{"rule": "control_v2"}, {"rule": "held_acts", "stream": 2}, {"rule": "held_practice", "stream": 3}]'
import copy
import functools
import json
import multiprocessing
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from typing import List, Optional

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.hc_lives import Bodies
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_stack import NETS, LearnerArm, StackedTD7
from cleanrl.shared.timing import PhaseTimer
from cleanrl.td7.selves import td7_practice_value_v11 as single

EPISODE = 1000
CAP = 26000  # an episode's pay counts up to here in life/capped_pay
RULES = dict(
    control_v2=dict(play=False, mean_target=False, target_update_rate=250),
    value_v11=dict(play=True, mean_target=True, target_update_rate=50, select_from=300000),
    held_acts=dict(play=False, mean_target=False, target_update_rate=250),
    held_practice=dict(play=True, mean_target=True, target_update_rate=50),
)
UNIT = 100  # steps between two chances to drop what is held
KIN = 0.9  # share of what is varied in a variation; the cosine of the two comes out near it
FEATURES = 256  # of the state, under the last layer of a held deviation; the networks' width
STEP = np.dtype([("obs", "<f4", 17), ("change", "<f4", 17), ("action", "<f4", 6), ("pay", "<f4"), ("hold", "<i4"), ("episode", "<i4"), ("place", "<i4"), ("broke", "?")])
# obs: raw, before the act; change: next raw obs less obs; hold: index into holds.npz, -1 none; episode: from 1; place: step within it


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment; arms append their own"""
    seed: int = 1
    """seed of every arm that names none"""
    arms: str = '[{"rule": "control_v2"}]'
    """JSON list of arms, or the path of a file holding one"""
    env_id: str = "HalfCheetah-v4"
    """the only environment hc_lives.c knows"""
    total_timesteps: int = 1000000
    """the plan of an arm counts the steps left of these"""
    stop_at: int = 500000
    """arms that name no other end stop here"""
    env_threads: int = 8
    """threads that live the arms' episodes, and as many for evaluation"""
    compile: bool = True
    """compile the update with Inductor before capturing it"""


@dataclass
class Arm:
    name: str = ""
    rule: str = "control_v2"
    seed: int = 1
    """of everything but the batches: first weights, body, action noise, the rule's own draws"""
    stream: Optional[int] = None
    """seed of the batches' random numbers and of the holds; the arm's seed if none is given"""
    play: bool = False
    """draw wants, in the life and in the batches; False makes every want the real pay"""
    plan: bool = True
    """allocate practice by forecast value; False keeps it uniform, or as given below"""
    become: bool = True
    mean_target: bool = False
    target_update_rate: int = 250
    encoder_update_rate: int = 250
    practise: float = 0.5
    """share of the batches' wants that are not pure pay"""
    lived_allocation: Optional[List[float]] = None
    """fixed shares of the 2 * coords signed wants (up, then down) in the life; needs plan = false"""
    batch_allocation: Optional[List[float]] = None
    """the same for the batches; by default they follow the life's"""
    updates_per_step: int = 2
    learning_starts: int = 25000
    stop_at: int = 500000
    physics_divide: int = 1
    """8 is the fine physics of the *_fine trainers"""
    start: str = ""
    """begin from this fork (written by fork_at here, or by benchmarks/practice_price/own_fork.py) instead of an empty life"""
    fork_at: List[int] = field(default_factory=list)
    """write a fork at the first episode end at or after these steps"""
    eval_freq: int = 10000
    eval_eps: int = 5
    sweep_freq: int = 100000
    save_freq: int = 25000
    """save the pay self every N steps"""
    select_from: int = 0
    """from this step on try the pay self on select_eps episodes every select_freq steps and keep the best that never broke; 0 never does"""
    select_freq: int = 25000
    select_eps: int = 50


def read_arms(args):
    text = open(args.arms).read() if os.path.exists(args.arms) else args.arms
    arms = []
    for i, given in enumerate(json.loads(text)):
        rule = given.get("rule", "control_v2")
        fine = dict(select_from=100000) if rule == "value_v11" and given.get("physics_divide", 1) > 1 else {}  # as td7_practice_value_v11_fine
        arm = Arm(**{"seed": args.seed, "stop_at": args.stop_at, "name": f"{i}_{rule}", **RULES[rule], **fine, **given})
        arm.stop_at = min(arm.stop_at, args.total_timesteps)  # the last step lived
        assert all(at <= arm.stop_at for at in arm.fork_at)
        assert arm.plan is False or not (arm.lived_allocation or arm.batch_allocation), "a planned arm sets its own allocations"
        assert not rule.startswith("held") or not (arm.start or arm.fork_at or arm.lived_allocation or arm.batch_allocation), "held arms neither fork nor take shares"
        arms.append(arm)
    assert len({arm.name for arm in arms}) == len(arms), "arms need different names"
    return arms


def initial_networks(seed, state_dim, action_dim, want_dim):
    """The seven networks as the single trainer initializes them for this seed."""
    torch.manual_seed(seed)
    actor, _ = (single.Actor(state_dim, action_dim, want_dim, state_dependent=True) for _ in range(2))
    critic, _ = (single.TwinCritic(state_dim, action_dim, want_dim) for _ in range(2))
    encoder = single.Encoder(state_dim, action_dim)
    source = dict(actor=actor.state_dict(), critic=critic.state_dict(), encoder=encoder.state_dict())
    return {net: source[net.replace("fixed_", "").replace("_target", "")] for net in NETS}


def plan(belief, steps_left):
    return belief.plan(steps_left)


def unit(x):
    return x / np.linalg.norm(x)


class Holds:
    """When which w is held: the timetable of a life from step ``begin`` to ``end``, a hold first, then base and holds in turn.

    After n units a hold is dropped with chance 1 / (n + 1), so it reaches n units with chance 1 / n: its length is floor(1 / u) units, u uniform on (0, 1].
    """

    def __init__(self, rng, size, begin, end):
        units = lambda: int(1 / (1 - rng.random()))  # noqa: E731
        w, start, stop, parent, root, line, at = [], [], [], [], [], [], begin
        while at < end:
            fresh = unit(rng.standard_normal(size))
            of = int(rng.integers(len(w))) if w and rng.random() < 0.5 else -1
            w.append(fresh if of < 0 else unit(KIN * w[of] + np.sqrt(1 - KIN**2) * fresh))
            parent.append(of), root.append(root[of] if of >= 0 else len(root))
            line.append(line[of] + stop[of] - start[of] if of >= 0 else 0)
            start.append(at), stop.append(at + UNIT * units())
            at = stop[-1] + UNIT * units()
        self.w, self.start, self.stop = np.array(w, np.float32), np.array(start), np.array(stop)
        cosine = np.array([w[i] @ w[of] if of >= 0 else 0.0 for i, of in enumerate(parent)])
        # A step s is in hold i if start[i] <= s < stop[i]; the last stop may lie past the end of life. parent: the hold it varies, -1 if it is fresh;
        # root: the fresh one its line began with; line: steps its ancestors were held before it began. begin: the first step after the random ones.
        self.table = dict(w=self.w, start=self.start, stop=self.stop, parent=np.array(parent), root=np.array(root), line=np.array(line), cosine=cosine, begin=begin, end=end)

    def at(self, steps):
        i = np.searchsorted(self.start, steps, side="right") - 1
        return np.where((i >= 0) & (steps < self.stop[i]), i, -1).astype(np.int32)


class Life:
    """What an arm is besides its learner: where it is in its life, what it logs. The single trainers' main loop, an episode at a time."""

    KEPT = ("step", "learns", "lived_breaks", "total_pay", "total_pay_steps", "capped_pay")

    def __init__(self, arm: Arm, k, args: Args, bodies: Bodies, coords, gamma=0.99):
        self.arm, self.k, self.args, self.coords, self.gamma = arm, k, args, coords, gamma
        self.run = f"runs/{args.env_id}__{args.exp_name}_{arm.name}__{arm.seed}__{int(time.time())}"
        self.writer = SummaryWriter(self.run)
        rows = {**vars(args), **{f"arm/{key}": value for key, value in vars(arm).items()}}
        self.writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in rows.items()))
        self.rng = np.random.default_rng(arm.seed)
        self.space = bodies.envs[k].action_space
        self.space.seed(arm.seed)
        self.step, self.learns, self.lived_breaks = 0, False, 0
        self.total_pay = self.total_pay_steps = self.capped_pay = 0.0
        self.born, self.born_step = time.time(), 0
        self.episodes, self.lives = open(f"{self.run}/episodes.jsonl", "a"), 0
        self.record = np.lib.format.open_memmap(f"{self.run}/steps.npy", mode="w+", dtype=STEP, shape=(arm.stop_at + 1,))
        self.holds: Optional[Holds] = None  # none before the random steps are over, or ever

    # -- what is held, for the held rules
    def hold(self, rng, size, **beside):
        """The random steps are over: draw the timetable of the rest of life, and save it with what is ``beside`` it."""
        self.holds = Holds(rng, size, self.step, self.arm.stop_at + 1)
        np.savez(f"{self.run}/holds.npz", **self.holds.table, **beside)
        self.say(f"{len(self.holds.w)} holds from step {self.step} on, {(self.holds.table['parent'] >= 0).sum()} of them variations")

    def hold_rng(self):
        return np.random.default_rng(self.arm.seed if self.arm.stream is None else self.arm.stream)

    def held(self, steps):
        """Which hold each of the next ``steps`` steps is in; -1 none."""
        return np.full(steps, -1, np.int32) if self.holds is None else self.holds.at(self.step + np.arange(steps))

    def habit(self, steps):
        """What is added to the policy's mean in the next episode, as Bodies.live takes it."""
        return None

    # -- living. A rule fills in: _wants(steps), _told(...), decide(learner), and what its evaluations are
    def acts(self, policy):
        """The weights that live the next episode; ``policy``: the arm's present ones."""
        return policy

    def _schedule(self, steps):
        """Everything the arm draws in an episode of ``steps`` steps, in the single trainer's order."""
        raise NotImplementedError

    def _act(self, t, noise, actions):
        if self.learns:
            noise[t] = self.rng.standard_normal((1, 6), dtype=np.float32)[0]
        else:
            actions[t] = self.space.sample()

    def draw(self, steps):
        """(wants, noise, actions) of the next episode; one of the last two is None."""
        self.before = copy.deepcopy((self.rng.bit_generator.state, self.space.np_random.bit_generator.state))
        wants, noise, actions = self._schedule(steps)
        return wants, noise if self.learns else None, None if self.learns else actions

    def lived(self, steps, planned, broke, raw, rewards, actions, policy):
        """Bookkeeping of the episode just lived: ``raw`` (steps + 1, coords), ``rewards`` (steps,), ``policy``: the weights that lived it."""
        if steps < planned:  # it broke early: take back the draws of the steps that never came
            self.rng.bit_generator.state, self.space.np_random.bit_generator.state = self.before
            self._schedule(steps)
        pay = float(sum(rewards[:steps].tolist()))
        self.lives += 1
        rows = self.record[self.step : self.step + steps]
        rows["obs"], rows["change"], rows["action"], rows["pay"] = raw[:steps], raw[1 : steps + 1] - raw[:steps], actions[:steps], rewards[:steps]
        rows["hold"], rows["episode"], rows["place"], rows["broke"][-1] = self.held(steps), self.lives, np.arange(steps), broke
        self.step, self.steps, self.lived_breaks = self.step + steps, steps, self.lived_breaks + broke
        self.total_pay, self.total_pay_steps = self.total_pay + pay * (not broke), self.total_pay_steps + pay
        self.capped_pay += min(pay, CAP) * (not broke)
        self.episodes.write(json.dumps(dict(step=self.step, steps=steps, broke=bool(broke), pay=round(pay, 3), counted=round(pay * (not broke), 3),
                                            change=np.round(raw[steps] - raw[0], 4).tolist())) + "\n")
        self.episodes.flush()
        self._told(steps, broke, raw, rewards, pay, policy)
        for name, x in (("life/mixed_return", pay), ("life/total_pay", self.total_pay), ("life/total_pay_steps", self.total_pay_steps), ("life/capped_pay", self.capped_pay),
                        ("breaks/episode", float(broke)), ("breaks/lived_episodes", self.lived_breaks), ("charts/episodic_length", steps),
                        ("charts/SPS", int((self.step - self.born_step) / (time.time() - self.born)))):
            self.writer.add_scalar(name, x, self.step - 1)

    def _told(self, steps, broke, raw, rewards, pay, policy):
        """What the rule makes of the episode."""
        raise NotImplementedError

    def ask(self, planners):
        """Start what is decided in another process."""

    def decide(self, learner):
        """What the next burst and the next episode are for. Returns how many updates the burst has."""
        raise NotImplementedError

    # -- evaluation: the main thread asks what is due and takes a snapshot, a background thread carries it out
    def due(self, step):
        arm = self.arm
        return dict(evaluate=step % arm.eval_freq == 0, sweep=arm.play and step and step % arm.sweep_freq == 0, save=step and step % arm.save_freq == 0,
                    select=arm.select_from and step >= arm.select_from and step % arm.select_freq == 0)

    def save(self, name, states, want):
        torch.save({**states, "want": want}, f"{self.run}/{name}.cleanrl_model")

    def say(self, text):
        print(f"[{self.arm.name}] {text}", flush=True)

    def close(self):
        self.writer.close(), self.episodes.close(), self.record.flush()


class PracticeLife(Life):
    """control_v2 and value_v11: selves take turns within an episode, practice is shared out by the plan."""

    KEPT = (*Life.KEPT, "belief", "allocation", "want", "ray")

    def __init__(self, arm, k, args, bodies, coords, gamma=0.99):
        super().__init__(arm, k, args, bodies, coords, gamma)
        self.stretches, self.plans = (open(f"{self.run}/{name}.jsonl", "a") for name in ("stretches", "plan"))
        self.belief = single.PracticeBelief(coords, arm.seed)
        self.allocation = np.full(2 * coords, 0.5 / coords)
        if arm.lived_allocation:
            self.allocation = np.array(arm.lived_allocation) / sum(arm.lived_allocation)
        self.want, self.ray = single.draw_want(self.rng, coords, arm.play, self.allocation)
        self.stretch_start, self.stretch_pay, self.stretch_change = 0, 0.0, np.zeros(coords)
        self.best_unbroken, self.plan = -np.inf, None
        self.wants, self.names = single.named_wants(coords)
        self.exam_bodies = max(arm.eval_eps, len(self.wants) if arm.play else 0)

    def dump(self):
        return copy.deepcopy({name: getattr(self, name) for name in self.KEPT})

    def load(self, saved):
        """From a fork. The arm goes on with its own random numbers; one of own_fork.py's holds no belief, so its arms need given allocations."""
        if "life" in saved:
            allocation = self.allocation
            for name, value in copy.deepcopy(saved["life"]).items():
                setattr(self, name, value)
            if not self.arm.plan:  # uniform or given, not the last plan of the life it forks from
                self.allocation = allocation
        else:
            assert not (self.arm.play and self.arm.plan), "this fork holds no belief to plan from"
            self.step, self.learns = len(saved["storage"]), True
        self.want, self.ray = single.draw_want(self.rng, self.coords, self.arm.play, self.allocation)
        self.stretch_start = self.born_step = self.step

    def _schedule(self, steps):
        want, ray = self.want, self.ray
        wants, noise, actions, self.turns = np.empty((EPISODE, 1 + self.coords), np.float32), np.zeros((EPISODE, 6), np.float32), np.zeros((EPISODE, 6), np.float32), []
        for t in range(steps):
            if self.rng.random() < 1 - self.gamma:
                want, ray = single.draw_want(self.rng, self.coords, self.arm.play, self.allocation)
                self.turns.append((t, want, ray))
            wants[t] = want
            self._act(t, noise, actions)
        return wants, noise, actions

    def _told(self, steps, broke, raw, rewards, pay, policy):
        start, at = self.step - steps, 0
        for t, want, ray in self.turns:
            self._live_on(raw, rewards, at, t)
            self._end_stretch(start + t)
            self.want, self.ray, at = want, ray, t
        self._live_on(raw, rewards, at, steps)
        self._end_stretch(self.step)
        if not self.learns:
            for x, reward in zip(raw[1 : steps + 1 - broke], rewards[: steps - broke]):
                self.belief.random_step(x, float(reward))
            self.belief.random_episode_end()

    def _live_on(self, raw, rewards, begin, end):
        self.stretch_change += raw[end] - raw[begin]
        self.stretch_pay += float(sum(rewards[begin:end].tolist()))

    def _end_stretch(self, step):
        steps, change, want, pay = step - self.stretch_start, self.stretch_change, self.want, self.stretch_pay
        if self.learns and steps:
            coord = int(np.abs(want[1:]).argmax())
            self.stretches.write(json.dumps({"step": step, "ray": self.ray, "want": [round(float(x), 3) for x in want[[0, 1 + coord]]], "coord": coord, "steps": steps,
                                             "pay": round(pay, 2), "change": np.round(change / np.maximum(self.belief.reach, 1e-12), 3).tolist()}) + "\n")
            if self.ray is not None:
                self.belief.record(self.ray, steps, change, pay)
        self.stretch_start, self.stretch_pay, self.stretch_change = step, 0.0, np.zeros(self.coords)

    def ask(self, planners):
        self.plan = None
        if self.learns and self.arm.play and self.arm.plan and self.belief.rows[-1]:
            self.plan = planners.submit(plan, self.belief, self.args.total_timesteps - self.step + 1)

    def decide(self, learner):
        arm, step = self.arm, self.step - 1
        if self.plan:
            self.allocation, why = self.plan.result()
            leader = int(self.allocation.argmax())
            for name, x in (("leader", leader), ("leader_share", self.allocation[leader]), ("leader_level", why["level"][leader]), ("leader_yield", why["yields"][leader]),
                            ("pay_level", why["pay"]), ("effective_wants", np.exp(-(self.allocation * np.log(self.allocation + 1e-12)).sum()))):
                self.writer.add_scalar(f"plan/{name}", x, step)
            self.plans.write(json.dumps({"step": step, "share": self.allocation.round(4).tolist(), **{name: np.round(x, 4).tolist() for name, x in why.items()}}) + "\n")
            self.plans.flush(), self.stretches.flush()
            learner.set_allocation(self.k, self.allocation)
        elif not self.learns and arm.plan:
            self.allocation = self.belief.free / self.belief.free.sum()
            learner.set_allocation(self.k, self.allocation)
        updates = arm.updates_per_step * self.steps * self.learns
        self.learns = self.learns or step >= arm.learning_starts
        return updates

    def snapshot(self, policy, acting):
        return dict(policy=policy.copy(), lived_breaks=self.lived_breaks, allocation=self.allocation.copy(), reach=self.belief.reach.copy())

    def examine(self, step, jobs, snap, states, live, select):
        arm, writer, wants, policy = self.arm, self.writer, self.wants, snap["policy"]
        if jobs["evaluate"]:
            pays, _, _, broke = live(range(arm.eval_eps), policy, np.repeat(wants[:1], arm.eval_eps, 0))
            writer.add_scalar("charts/episodic_return", pays.mean(), step)
            writer.add_scalar("breaks/eval_episodes", broke.sum(), step)
            if not broke.all():
                writer.add_scalar("breaks/eval_return_unbroken", pays[~broke].mean(), step)
            self.say(f"global_step={step}, pay_self={pays.mean():.1f} broke={broke.sum()}/{arm.eval_eps} lived breaks={snap['lived_breaks']}")
        if jobs["save"]:
            self.save(f"pay_{step}", states, wants[0])
        if jobs["sweep"]:
            allocation = snap["allocation"]
            pays, changes, speeds, broke = live(range(len(wants)), policy, wants)
            turns, ranges, leader = changes[:, single.PITCH] / (2 * np.pi), changes / snap["reach"], int(allocation.argmax())
            bare = 2 + 2 * leader
            own = np.array([(1 if j < self.coords else -1) * ranges[2 + 2 * j, j % self.coords] for j in range(2 * self.coords)])
            for name, x in (("leader_pay", pays[bare]), ("leader_own_change", own[leader]), ("leader_turns", turns[bare]), ("pay_turns", turns[0]),
                            ("most_own_change", own.max()), ("max_turns", np.abs(turns).max()), ("best_other_pay", pays[1:].max())):
                writer.add_scalar(f"selves/{name}", x, step)
            self.say(f"  selves: leader {self.names[bare]} share={allocation[leader]:.2f} own change={own[leader]:.1f} ranges turns={turns[bare]:.1f} pay={pays[bare]:.0f} | most own "
                     f"change {self.names[2 + 2 * int(own.argmax())]} {own.max():.1f} | pay self {pays[0]:.0f} turns={turns[0]:.1f} | best other {self.names[1 + int(pays[1:].argmax())]} {pays[1:].max():.0f}")
            with open(f"{self.run}/selves.jsonl", "a") as f:
                f.write(json.dumps({"step": step, "names": self.names, "pay": pays.round(1).tolist(), "turns": turns.round(2).tolist(), "own_change": own.round(2).tolist(),
                                    "joint_speed": speeds.round(1).tolist(), "broke": broke.tolist()}) + "\n")
            self.save(f"leader_{step}", states, wants[bare])
        if jobs["select"]:
            pays, _, _, broke = select(range(arm.select_eps), policy, np.repeat(wants[:1], arm.select_eps, 0))
            writer.add_scalar("select/broken", broke.sum(), step)
            kept = not broke.any() and pays.mean() > self.best_unbroken
            if not broke.any():
                writer.add_scalar("select/return_unbroken", pays.mean(), step)
            if kept:
                self.best_unbroken = pays.mean()
                self.save("best_unbroken", states, wants[0])
            self.say(f"  select: step={step} broke={broke.sum()}/{arm.select_eps} {'pay=%.0f' % pays.mean() if not broke.any() else 'not a score'}{' kept' if kept else ''}")

    def close(self):
        super().close()
        self.stretches.close(), self.plans.close()


class HeldActs(PracticeLife):
    """The control, with f_w(state) = c * sum_i sqrt(2) cos(a_i . normalised state + b_i) w_i added to its acts while a w is held.

    a_i is drawn once with variance 1 / 25 per number, so that f changes over the distance between two typical states. The mean square of such a sum over the
    draws is the same in every state, however far from the random ones: c makes it that of the usual noise.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.sense, self.random_states = single.make_sense(range(8)), []

    def _told(self, steps, broke, raw, rewards, pay, policy):
        super()._told(steps, broke, raw, rewards, pay, policy)
        if not self.learns:
            self.random_states.append(self.sense(raw[:steps]))

    def decide(self, learner):
        random, updates = not self.learns, super().decide(learner)
        if random and self.learns:
            seen = np.concatenate(self.random_states).astype(np.float64)
            mean, spread, size, rng = seen.mean(0), seen.std(0), seen.shape[1], self.hold_rng()
            a, b = rng.standard_normal((size, FEATURES)) / np.sqrt(size), rng.uniform(0, 2 * np.pi, FEATURES)
            scale = single.Args.target_sigma * np.sqrt(2 * 6)  # cos^2 is 1/2, and the 6 acts share the length of w
            self.hold(rng, FEATURES * 6, features_in=a, features_bias=b, scale=scale, state_mean=mean, state_spread=spread)
            a = a / spread[:, None]  # so that it reads the state as it is
            self.first_layer = np.concatenate([a.ravel(), b - mean @ a]).astype(np.float32)
            self.last_layers = np.concatenate([self.holds.w * np.float32(scale), np.zeros((len(self.holds.w), 6), np.float32)], 1)
            self.random_states.clear()
        return updates

    def habit(self, steps):
        return None if self.holds is None else (self.first_layer, self.last_layers, self.held(steps))


class HeldPractice(Life):
    """The held w is the want that acts, and the goal of the updates that belong to its steps."""

    def __init__(self, arm, k, args, bodies, coords, gamma=0.99):
        super().__init__(arm, k, args, bodies, coords, gamma)
        self.pay_want, self.exam_bodies = np.eye(1 + coords, dtype=np.float32)[0], 2 * arm.eval_eps
        self.random = []

    def wants(self, held):
        """(steps, 1 + coords): the want of each step, plain pay where nothing is held."""
        wants = np.repeat(self.pay_want[None], len(held), 0)
        if self.holds is not None:
            wants[held >= 0] = self.holds.w[held[held >= 0]]
        return wants

    def _schedule(self, steps):
        noise, actions = np.zeros((EPISODE, 6), np.float32), np.zeros((EPISODE, 6), np.float32)
        for t in range(steps):
            self._act(t, noise, actions)
        return self.wants(self.held(steps)), noise, actions

    def _told(self, steps, broke, raw, rewards, pay, policy):
        if not self.learns:
            self.random.append(np.c_[rewards[:steps], np.diff(raw[: steps + 1], axis=0)])

    def decide(self, learner):
        updates = self.arm.updates_per_step * self.steps * self.learns
        if self.learns:  # update i belongs to lived step i // updates_per_step of the episode just over
            learner.set_goals(self.k, self.wants(self.holds.at(self.step - self.steps + np.arange(updates) // self.arm.updates_per_step)))
        elif self.step - 1 >= self.arm.learning_starts:
            random, self.learns = np.concatenate(self.random), True
            learner.scale_rows[self.k] = self.step  # changes stay in the units of the random steps
            self.hold(self.hold_rng(), 1 + self.coords, pay_spread=random[:, 0].std(ddof=1), change_spread=np.sqrt((random[:, 1:] ** 2).mean(0)))
            self.random.clear()
        return updates

    def snapshot(self, policy, acting):
        return dict(policy=policy.copy(), lived_breaks=self.lived_breaks)

    def examine(self, step, jobs, snap, states, live, select):
        """The pay self, and beside it the want held at this step."""
        n, line = self.arm.eval_eps, f"global_step={step}"
        held = -1 if self.holds is None else int(self.holds.at(np.array([step]))[0])
        if jobs["evaluate"]:
            for i, (name, want) in enumerate([("pay", self.pay_want)] + ([("held", self.holds.w[held])] if held >= 0 else [])):
                pays, _, _, broke = live(range(i * n, (i + 1) * n), snap["policy"], np.repeat(want[None], n, 0))
                self.writer.add_scalar("charts/episodic_return" if name == "pay" else "selves/held_return", pays.mean(), step)
                self.writer.add_scalar("breaks/eval_episodes" if name == "pay" else "breaks/held_episodes", broke.sum(), step)
                line += f", {name}_self={pays.mean():.1f} broke={broke.sum()}/{n}"
            self.say(f"{line}, hold {held}, lived breaks={snap['lived_breaks']}")
        if jobs["save"]:
            self.save(f"pay_{step}", states, self.pay_want)


KINDS = dict(control_v2=PracticeLife, value_v11=PracticeLife, held_acts=HeldActs, held_practice=HeldPractice)


class Examiner:
    """The evaluations of all arms, one after another in one background thread, each on the weights of the step it belongs to."""

    def __init__(self, lives, threads):
        self.threads, self.thread, self.pending = threads, ThreadPoolExecutor(1), []
        make = lambda life, n, first: Bodies([life.arm.seed + first + i for i in range(n)], [life.arm.physics_divide] * n)
        self.bodies = [make(life, life.exam_bodies, 100) for life in lives]
        self.select = [make(life, life.arm.select_eps if life.arm.select_from else 0, 1000) for life in lives]

    def due(self, life, begin, end, policy, acting, states):
        """Queue what falls on the steps [begin, end). ``policy``: the arm's present acting weights, ``acting``: those that live these steps,
        ``states()``: its networks on the host."""
        for step in range(begin, end):
            jobs = life.due(step)
            if any(jobs.values()):
                kept = states() if jobs["sweep"] or jobs["save"] or jobs["select"] else None
                live, select = (functools.partial(self._live, bodies[life.k]) for bodies in (self.bodies, self.select))
                self.pending.append((life, self.thread.submit(life.examine, step, jobs, life.snapshot(policy, acting), kept, live, select)))

    def collect(self, wait=False):
        """[(life, what went wrong)] of the evaluations that are done."""
        wrong = []
        while self.pending and (wait or self.pending[0][1].done()):
            life, result = self.pending.pop(0)
            if result.exception():
                wrong.append((life, result.exception()))
        return wrong

    def _live(self, bodies, which, policy, wants):
        done, first, final = bodies.live(which, policy=[policy] * len(which), wants=list(wants), threads=self.threads)
        return np.array([x.pay for x in done]), final - first, np.array([x.speed for x in done]), np.array([x.broke for x in done], bool)


def main():
    args = tyro.cli(Args)
    assert args.env_id == "HalfCheetah-v4", "hc_lives.c steps HalfCheetah-v4 only"
    arms = read_arms(args)
    np.random.seed(args.seed)
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA is required"
    K, coords, state_dim, action_dim = len(arms), 17, 25, 6
    positions = list(range(8))

    bodies = Bodies([arm.seed for arm in arms], [arm.physics_divide for arm in arms], seeded_start=True)
    lives = [KINDS[arm.rule](arm, k, args, bodies, coords) for k, arm in enumerate(arms)]
    learner_arms = [LearnerArm(**{f.name: getattr(arm, f.name) for f in fields(LearnerArm) if hasattr(arm, f.name)} | {"seed": arm.seed if arm.stream is None else arm.stream}) for arm in arms]
    learner = StackedTD7(learner_arms, [initial_networks(arm.seed, state_dim, action_dim, 1 + coords) for arm in arms], state_dim, action_dim, 1 + coords,
                         capacity=max(arm.stop_at for arm in arms) + EPISODE, max_episode_steps=EPISODE, compile=args.compile)
    forks = {}
    for life in lives:
        path = life.arm.start
        if path:
            forks[path] = forks.get(path) or torch.load(path, map_location="cpu", weights_only=False)
            learner.load(life.k, forks[path], generator=False)
            life.load(forks[path])
        if life.arm.batch_allocation:
            learner.set_allocation(life.k, np.array(life.arm.batch_allocation) / sum(life.arm.batch_allocation))
        elif path or life.arm.lived_allocation:
            learner.set_allocation(life.k, life.allocation)
    forks.clear()
    examiner = Examiner(lives, args.env_threads)
    planners, planning = None, sum(arm.rule == "value_v11" and arm.play and arm.plan for arm in arms)
    if planning:  # 25-60 ms of NumPy per arm and episode, so in processes; the server imports torch once for all
        context = multiprocessing.get_context("forkserver")
        context.set_forkserver_preload(["cleanrl.td7.selves.td7_practice_value_v11"])
        planners = ProcessPoolExecutor(min(planning, args.env_threads), mp_context=context)

    def states(k):
        nets = {net: {name: x.cpu() for name, x in learner.state_dict(net, k).items()} for net in ("actor", "encoder", "fixed_encoder", "critic")}
        return {**nets, "change_scale": learner.S["change_scale"][k].cpu(), "positions": positions}

    raw, rewards = np.empty((K, EPISODE + 1, coords)), np.empty((K, EPISODE))
    living, failed, timer, next_timing_log, began, lived_before = list(range(K)), [], PhaseTimer(), 10000, time.time(), sum(life.step for life in lives)

    def fail(life, error):
        """An arm's own part went wrong: its life ends here, the others go on. What the arms share (episodes in C, the learner) is not caught."""
        text = "".join(traceback.format_exception(error))
        life.say(f"FAILED at step {life.step}, this arm ends here\n{text}")
        with open(f"{life.run}/failed.txt", "a") as f:
            f.write(f"step {life.step}\n{text}")
        failed.append(life.k)
        if life.k in living:
            living.remove(life.k)

    def each(ks, work):
        """{k: work(k)} of the arms among ``ks`` for which that went well."""
        out = {}
        for k in list(ks):
            if k in living:
                try:
                    out[k] = work(k)
                except Exception as error:
                    fail(lives[k], error)
        return out

    def end(k):
        """What is left when the last step is lived: its evaluations, on the weights the arm has now, and the final model."""
        life, policy = lives[k], learner.policy_np[k]
        examiner.due(life, life.step, arms[k].stop_at + 1, policy, life.acts(policy), lambda: states(k))
        life.save(arms[k].name, states(k), np.eye(1 + coords, dtype=np.float32)[0])
        for at in arms[k].fork_at:
            if at > life.step:
                life.say(f"no fork at {at}: no episode ended between it and the last step")
        living.remove(k)

    def conclude(k):
        life, policy = lives[k], lives[k].acts(learner.policy_np[k])
        examiner.due(life, life.step, life.step + done[k].lived, learner.policy_np[k], policy, lambda: states(k))
        life.lived(done[k].lived, planned[k], bool(done[k].broke), raw[k], rewards[k], learner.staging_np[k][:, state_dim : state_dim + action_dim], policy)
        life.ask(planners)

    def sound(k):
        if not np.isfinite(learner.policy_np[k]).all():
            raise FloatingPointError("the policy's weights are no longer finite")

    def fork(k):
        life = lives[k]
        for at in [at for at in arms[k].fork_at if life.step - counts[k] < at <= life.step]:
            torch.save({**learner.dump(k), "life": life.dump()}, f"{life.run}/fork_{at}.pt")

    while living:
        planned = {k: min(EPISODE, arms[k].stop_at + 1 - lives[k].step) for k in living}
        each([k for k in living if planned[k] == 0], end)
        with timer.span("rollout", use_cuda=False):
            drawn = each(living, lambda k: (lives[k].acts(learner.policy_np[k]), *lives[k].draw(planned[k]), lives[k].habit(planned[k])))
        if not living:
            break
        with timer.span("env", use_cuda=False):
            done = {}
            for steps in {planned[k] for k in living}:  # one group but for arms at their end
                group = [k for k in living if planned[k] == steps]
                pick = lambda i: [drawn[k][i] for k in group]
                bodies_lived, _, _ = bodies.live(group, policy=pick(0), wants=pick(1), noise=pick(2), actions=pick(3), habits=pick(4), rows=[learner.staging_np[k] for k in group],
                                                 raw=[raw[k] for k in group], rewards=[rewards[k] for k in group], steps=steps, threads=args.env_threads, stop_when_broken=True)
                done.update(zip(group, bodies_lived))
        each([k for k in living if planned[k] < EPISODE and not done[k].broke], end)  # cut short by the end, so never learnt from
        with timer.span("rollout", use_cuda=False):
            each(living, conclude)
        with timer.span("plan", use_cuda=False):  # waits for the plans asked for in conclude
            updates = each(living, lambda k: lives[k].decide(learner))
        with timer.span("update", use_cuda=False):  # refresh_policy ends it with a synchronization
            counts = [done[k].lived if k in living else 0 for k in range(K)]
            learner.append(counts)
            learner.train([updates[k] if k in living else 0 for k in range(K)])
            learner.refresh_policy()
        with timer.span("rollout", use_cuda=False):
            each(living, sound)
            for k, t, values in learner.pop_logs():
                for name, x in values.items():
                    if name.startswith("sigma") or name == "alpha":
                        if t % 1000 == 0:
                            lives[k].writer.add_scalar("losses/alpha" if name == "alpha" else f"charts/{name}", x, t)
                    else:
                        lives[k].writer.add_scalar(f"charts/{name}" if name.endswith("target") else f"losses/{name}", x, t)
            each(living, fork)
            for life, error in examiner.collect():
                fail(life, error)
        if max(life.step for life in lives) >= next_timing_log:
            next_timing_log += 10000
            for k in living:
                for name, stats in timer.summary().items():
                    lives[k].writer.add_scalar(f"time/{name}_s", stats["total_s"], lives[k].step - 1)
            if next_timing_log % 50000 == 0:
                spent = {name: round(stats["total_s"], 1) for name, stats in timer.summary().items()}
                steps = sum(life.step for life in lives) - lived_before
                print(f"{steps} steps of all arms in {time.time() - began:.0f}s = {steps / (time.time() - began):.0f}/s; last 10k: {spent}", flush=True)
            timer.reset()
    for life, error in examiner.collect(wait=True):
        fail(life, error)
    steps = sum(life.step for life in lives) - lived_before
    print(f"done: {K} arms, {steps} steps in {time.time() - began:.0f}s = {steps / (time.time() - began):.0f} arm-steps/s", flush=True)
    for life in lives:
        life.close()
    if planners:
        planners.shutdown()
    if failed:
        raise SystemExit(f"arms that failed: {[arms[k].name for k in dict.fromkeys(failed)]}")


if __name__ == "__main__":
    main()
