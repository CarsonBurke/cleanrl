# TD7 PRACTICE STACK v8: v7 on HalfCheetah-v4, Hopper-v4 and Walker2d-v4, and one rule for what to practise and for how much, ``beyond``.
#
# In lived_apart (v6) half of the pay self's life goes on wants C^-1 S_e, what one own past episode e did; S_e its net change, T_e its acts, C an act's second moment. In fine HalfCheetah
# that pays, but late in life the pay self does the movement itself and practice has nothing left to teach (benchmarks/whole_life_v1/PRINCIPLE_LEARNER.md).
#   beyond    want what e did beyond what the pay self does now:  g = S_e - T_e s, s the pay self's own mean change an act;  <a, b> = a.C^-1 b, so no units and no basis.
#             g is mended where it would undo the pay self (<g, s> < 0: that part of g is taken out). weight = min(<S_e, g>+, <S_e, g mended>+), want C^-1 g mended.
#             Share of life and batches for practice = half * sum of weights / sum of <S_e, S_e>. The half is v11's and a guess; there is no other number to set.
#   s         from the pay self's acts since a reset, as long as it alone has lived them: later stretches start with the momentum of the practised self and say it does
#             what it can't yet (47845: the share fell to a tenth and less in two lives that had not taken the movement over). The latest such pieces that make one episode of 1000 acts.
#             s is shrunk by its own doubt: times (1 - spread / <s, s>)+, spread the trace of C^-1 times the covariance of that mean, from how far the pieces lie apart.
#   Forecast, fixed before the run (three_bodies_arms.json), Hopper and Walker2d at the benchmark's step, 500k acts, three starts each:
#             lived_apart behind plain in life pay in at least 5 of 6 pairs .65, by 30% in the median (15 to 45% .6). beyond: its share is still above .2 of the .5 at 500k in at least
#             5 of 6 lives .7, since what those bodies do is fall and swing and none of it adds up; so it loses less than half of what lived_apart loses only with .3.
#             Fine HalfCheetah, beyond on streams 14, 16, 21, 22: ahead of lived_apart (v6) in life pay in at least 3 of 4 .65, by 1 to 6% in the median .55; share below .05 at 500k in all .7.
#   Falls     an episode ends when the body falls. The act that falls is paid and its change counts; nothing comes after it. The encoder doesn't learn from that row, as from a broken one.
#   Time      episodes now differ in length between arms, so an arm lives its next episode as soon as its own updates are done; the others go on learning meanwhile. An arm's random
#             numbers are drawn in blocks of its own (OwnDraws), so its life still doesn't depend on what runs beside it.
#   Rules of v4 to v7 (drawn_beside, drawn_apart, told, told_forward, lived_apart, practise_until) are as there.
#
#   Learning  cleanrl/shared/td7_stack.py: all arms' updates are one stacked batch and one captured CUDA graph.
#   Living    cleanrl/shared/body_lives.c: whole episodes, one thread each, policy and physics in C.
#   Rules     control_v2 and value_v11 are the single trainers', whose own code is used here. What an arm draws comes from its own generators, so it
#             does not depend on what runs beside it.
#   Evaluation runs in a background thread on a copy of the weights: it has its own environments and feeds nothing back.
#   stream    seeds an arm's batches (rows, target noise, wants, actor noise) and, without own_start, nothing else.
#   A part of an arm that fails, or weights that are no longer finite, end that arm (failed.txt in its folder), not the others; the job then still ends
#             with an error.
#
# Every arm writes its own runs/ folder with the single trainer's tags; time/* there are the whole stack's. Beside them:
#   steps.npy       every lived step (step_type below; rows with episode 0 were never lived). The last episode is missing if the end of life cut it short.
#   episodes.jsonl  and life/capped_pay: a broken episode counts 0, one above 26,000 counts 26,000 (L in benchmarks/one_rule/DESIGN.md).
#   stretches.jsonl of a drawn rule holds the whole want of every stretch; spread.jsonl what its wants were drawn from, a line an episode.
# --arms is a JSON list (or a file with one); an arm is any field of Arm below. "rule" sets what differs between the trainers:
#   --arms '[{"rule": "control_v2"}, {"rule": "drawn_beside", "stream": 2}, {"rule": "drawn_apart", "stream": 3}]'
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

from cleanrl.shared import body_lives
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_stack import CHUNK, NETS, LearnerArm, StackedTD7
from cleanrl.shared.timing import PhaseTimer
from cleanrl.td7.selves import td7_practice_value_v11 as single

EPISODE = 1000
CAP = 26000  # an episode's pay counts up to here in life/capped_pay
RULES = dict(
    control_v2=dict(play=False, mean_target=False, target_update_rate=250),
    value_v11=dict(play=True, mean_target=True, target_update_rate=50, select_from=300000),
    drawn_beside=dict(play=True, plan=False, bare=1.0, mean_target=True, target_update_rate=50, select_from=300000, sweep_freq=25000),
    drawn_apart=dict(play=True, plan=False, bare=0.5, mean_target=True, target_update_rate=50, select_from=300000, sweep_freq=25000),
    lived_apart=dict(play=True, plan=False, bare=0.5, mean_target=True, target_update_rate=50, select_from=300000, sweep_freq=25000),
    beyond=dict(play=True, plan=False, bare=0.5, mean_target=True, target_update_rate=50, select_from=300000, sweep_freq=25000),
    told_forward=dict(play=True, plan=False, bare=0.5, mean_target=True, target_update_rate=50, select_from=300000, sweep_freq=25000),
    told=dict(play=True, plan=False, bare=0.5, mean_target=True, target_update_rate=50, select_from=300000, sweep_freq=25000),
)
DRAWS = 4096  # wants the batches of one burst choose from


def step_type(kind):
    """obs: raw, before the act; change: next raw obs less obs; episode: from 1; place: step within it"""
    return np.dtype([("obs", "<f4", kind.obs), ("change", "<f4", kind.obs), ("action", "<f4", kind.act), ("pay", "<f4"), ("episode", "<i4"), ("place", "<i4"), ("broke", "?"), ("fell", "?")])




@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment; arms append their own"""
    seed: int = 1
    """seed of every arm that names none"""
    arms: str = '[{"rule": "control_v2"}]'
    """JSON list of arms, or the path of a file holding one"""
    env_id: str = "HalfCheetah-v4"
    """HalfCheetah-v4, Hopper-v4 or Walker2d-v4"""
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
    """seed of the batches' random numbers; the arm's seed if none is given"""
    own_start: bool = False
    """everything the arm draws comes from ``stream``: its first weights, random acts, timetable and action noise too. The body's start poses stay ``seed``'s"""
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
    bare: float = 0.5
    """of those, the share that is a want of the table as it stands; the others lie anywhere between it and pay. The drawn rules live by it too"""
    practise_until: int = 0
    """from the first episode that starts at or after this step on, life and batches are all for pay; 0: never. The rules that draw their wants only"""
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


def life_seed(arm):
    """Of what an arm draws besides its batches and its start poses."""
    return arm.stream if arm.own_start else arm.seed


def read_arms(args):
    text = open(args.arms).read() if os.path.exists(args.arms) else args.arms
    arms = []
    for i, given in enumerate(json.loads(text)):
        rule = given.get("rule", "control_v2")
        fine = dict(select_from=100000) if rule in ("value_v11", "drawn_beside", "drawn_apart", "lived_apart", "beyond", "told", "told_forward") and given.get("physics_divide", 1) > 1 else {}  # as td7_practice_value_v11_fine
        arm = Arm(**{"seed": args.seed, "stop_at": args.stop_at, "name": f"{i}_{rule}", **RULES[rule], **fine, **given})
        arm.stop_at = min(arm.stop_at, args.total_timesteps)  # the last step lived
        assert all(at <= arm.stop_at for at in arm.fork_at)
        assert arm.plan is False or not (arm.lived_allocation or arm.batch_allocation), "a planned arm sets its own allocations"
        assert not rule.startswith(("drawn", "lived", "beyond", "told")) or not (arm.start or arm.fork_at or arm.lived_allocation or arm.batch_allocation), "drawn arms neither fork nor take shares"
        assert not arm.own_start or arm.stream is not None, "an own start needs a stream"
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


class Life:
    """What an arm is besides its learner: where it is in its life, what it logs. The single trainers' main loop, an episode at a time."""

    KEPT = ("step", "learns", "lived_breaks", "total_pay", "total_pay_steps", "capped_pay")

    def __init__(self, arm: Arm, k, args: Args, bodies: body_lives.Bodies, coords, gamma=0.99):
        self.arm, self.k, self.args, self.coords, self.gamma = arm, k, args, coords, gamma
        self.run = f"runs/{args.env_id}__{args.exp_name}_{arm.name}__{arm.seed}__{int(time.time())}"
        self.writer = SummaryWriter(self.run)
        rows = {**vars(args), **{f"arm/{key}": value for key, value in vars(arm).items()}}
        self.writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in rows.items()))
        self.rng = np.random.default_rng(life_seed(arm))
        self.space, self.action_dim = bodies.envs[k].action_space, bodies.kind.act
        self.space.seed(life_seed(arm))
        self.step, self.learns, self.lived_breaks = 0, False, 0
        self.total_pay = self.total_pay_steps = self.capped_pay = 0.0
        self.born, self.born_step = time.time(), 0
        self.episodes, self.lives = open(f"{self.run}/episodes.jsonl", "a"), 0
        self.record = np.lib.format.open_memmap(f"{self.run}/steps.npy", mode="w+", dtype=step_type(bodies.kind), shape=(arm.stop_at + 1,))

    # -- living. A rule fills in: _wants(steps), _told(...), decide(learner), and what its evaluations are
    def acts(self, policy):
        """The weights that live the next episode; ``policy``: the arm's present ones."""
        return policy

    def _schedule(self, steps):
        """Everything the arm draws in an episode of ``steps`` steps, in the single trainer's order."""
        raise NotImplementedError

    def _act(self, t, noise, actions):
        if self.learns:
            noise[t] = self.rng.standard_normal((1, self.action_dim), dtype=np.float32)[0]
        else:
            actions[t] = self.space.sample()

    def draw(self, steps):
        """(wants, noise, actions) of the next episode; one of the last two is None."""
        self.before = copy.deepcopy((self.rng.bit_generator.state, self.space.np_random.bit_generator.state))
        wants, noise, actions = self._schedule(steps)
        return wants, noise if self.learns else None, None if self.learns else actions

    def lived(self, steps, planned, broke, fell, raw, rewards, actions, policy):
        """Bookkeeping of the episode just lived: ``raw`` (steps + 1, coords), ``rewards`` (steps,), ``policy``: the weights that lived it."""
        if steps < planned:  # it broke or fell: take back the draws of the steps that never came
            self.rng.bit_generator.state, self.space.np_random.bit_generator.state = self.before
            self._schedule(steps)
        pay = float(sum(rewards[:steps].tolist()))
        self.lives += 1
        rows = self.record[self.step : self.step + steps]
        rows["obs"], rows["change"], rows["action"], rows["pay"] = raw[:steps], raw[1 : steps + 1] - raw[:steps], actions[:steps], rewards[:steps]
        rows["episode"], rows["place"], rows["broke"][-1], rows["fell"][-1] = self.lives, np.arange(steps), broke, fell
        self.step, self.steps, self.lived_breaks = self.step + steps, steps, self.lived_breaks + broke
        self.total_pay, self.total_pay_steps = self.total_pay + pay * (not broke), self.total_pay_steps + pay
        self.capped_pay += min(pay, CAP) * (not broke)
        self.episodes.write(json.dumps(dict(step=self.step, steps=steps, broke=bool(broke), fell=bool(fell), pay=round(pay, 3), counted=round(pay * (not broke), 3),
                                            change=np.round(raw[steps] - raw[0], 4).tolist())) + "\n")
        self.episodes.flush()
        self._told(steps, broke, raw, rewards, pay, policy)
        for name, x in (("life/mixed_return", pay), ("life/total_pay", self.total_pay), ("life/total_pay_steps", self.total_pay_steps), ("life/capped_pay", self.capped_pay),
                        ("breaks/episode", float(broke)), ("breaks/lived_episodes", self.lived_breaks), ("life/fell", float(fell)), ("charts/episodic_length", steps),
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
        wants, noise, actions, self.turns = np.empty((EPISODE, 1 + self.coords), np.float32), np.zeros((EPISODE, self.action_dim), np.float32), np.zeros((EPISODE, self.action_dim), np.float32), []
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


class DrawnWants(PracticeLife):
    """drawn_beside, drawn_apart, lived_apart, beyond, told and told_forward: beside the pay self live wants drawn from how far the life's own changes have added up."""

    def __init__(self, arm, k, args, bodies, coords, gamma=0.99):
        self.beside = arm.rule == "drawn_beside"
        self.root = None  # (coords, coords): m = root @ standard normals, in the critic's units over pay's sd
        super().__init__(arm, k, args, bodies, coords, gamma)
        self.ended, self.share = False, arm.practise  # share: of the life and of the batches, for practice
        self.fresh = []  # (acts, net change) of the pay self's stretches in episodes it alone had lived until then
        self.pay_want = np.eye(1 + coords, dtype=np.float32)[0]
        self.want, self.ray = self.pay_want, -1
        self.batch_rng = np.random.default_rng([arm.seed if arm.stream is None else arm.stream, 1])
        self.acts_lived, self.pay_sums, self.square = 0, np.zeros(2), np.zeros(coords)  # of every act: the critic's units
        self.whole_acts, self.short, self.long = 0, np.zeros((coords, coords)), np.zeros((coords, coords))  # of every act that did not break
        self.sums, self.lengths, self.left = [], [], 1.0  # of every unbroken episode: its net change, its acts
        self.wants_lived, self.chances = None, None  # lived_apart, beyond: their wants, unit length; the chance to pick each
        self.spreads = open(f"{self.run}/spread.jsonl", "a")
        self.names, self.exam_bodies = ["pay", "+1sd", "-1sd", "+2sd", "-2sd", "+bare", "-bare"], 7 * arm.eval_eps

    def draw_table(self, rng, n):
        """n unit wants of the drawn part of practice, before any mixing with pay."""
        z = rng.standard_normal((n, self.coords))
        if self.arm.rule in ("lived_apart", "beyond"):  # the first number of each draw picks the episode, so that the generator goes on as under drawn_apart
            u = torch.special.ndtr(torch.from_numpy(z[:, 0])).numpy()
            return self.wants_lived[np.searchsorted(np.cumsum(self.chances), u, side="right").clip(max=len(self.chances) - 1)]
        if self.arm.rule == "told_forward":
            return np.repeat(np.eye(1 + self.coords, dtype=np.float32)[1 + single.PITCH][None], n, 0)
        m = z @ self.root.T
        w = np.concatenate([np.full((n, 1), float(self.beside)), m], 1)
        return (w / np.linalg.norm(w, axis=1, keepdims=True)).astype(np.float32)

    def draw_want(self):
        """(want, ray) of the self that lives next: ray -1 = pay, None = drawn."""
        if self.root is None or self.rng.random() >= self.share:
            return self.pay_want, -1
        want = self.draw_table(self.rng, 1)[0]
        mixed = self.rng.random()
        if mixed < 1 - self.arm.bare:
            angle = mixed / (1 - self.arm.bare) * np.pi / 2
            want = np.float32(np.cos(angle)) * self.pay_want + np.float32(np.sin(angle)) * want
        return (self.pay_want, -1) if self.ended else (want, None)  # drawn all the same, so that what comes after stays the same

    def _schedule(self, steps):
        want = self.want
        wants, noise, actions, self.turns = np.empty((EPISODE, 1 + self.coords), np.float32), np.zeros((EPISODE, self.action_dim), np.float32), np.zeros((EPISODE, self.action_dim), np.float32), []
        for t in range(steps):
            if self.rng.random() < 1 - self.gamma:
                want, ray = self.draw_want()
                self.turns.append((t, want, ray))
            wants[t] = want
            self._act(t, noise, actions)
        return wants, noise, actions

    def _told(self, steps, broke, raw, rewards, pay, policy):
        if self.ray == -1 and self.learns:  # as of the reset, before the turns of this episode
            begin = 0
            for end, _, ray in [*self.turns, (steps, None, None)]:  # in the pieces between draws, so that they also tell how far the pay self's own acts lie apart
                if end > begin:
                    self.fresh.append((end - begin, raw[end] - raw[begin]))
                if ray != -1:
                    break
                begin = end
        super()._told(steps, broke, raw, rewards, pay, policy)
        change, paid = np.diff(raw[: steps + 1], axis=0), rewards[:steps]
        self.acts_lived, self.pay_sums, self.square = self.acts_lived + steps, self.pay_sums + (paid.sum(), (paid**2).sum()), self.square + (change**2).sum(0)
        change = change[: steps - broke]
        total = change.sum(0)
        self.whole_acts, self.short, self.long = self.whole_acts + len(change), self.short + change.T @ change, self.long + np.outer(total, total)
        if not broke:
            self.sums.append(total)
            self.lengths.append(steps)

    def _end_stretch(self, step):
        steps, want = step - self.stretch_start, self.want
        if self.learns and steps:
            self.stretches.write(json.dumps({"step": step, "ray": self.ray, "want": np.round(want.astype(float), 4).tolist(), "steps": steps, "pay": round(self.stretch_pay, 2),
                                             "change": np.round(self.stretch_change, 3).tolist()}) + "\n")
        self.stretch_start, self.stretch_pay, self.stretch_change = step, 0.0, np.zeros(self.coords)

    def decide(self, learner):
        updates = self.arm.updates_per_step * self.steps * self.learns
        self.learns = self.learns or self.step - 1 >= self.arm.learning_starts
        if self.learns:
            self._spread()
            if self.arm.rule == "beyond" and not self.ended:
                self.share = self.arm.practise * self.left
                learner.practise[self.k] = self.share
            learner.set_wants(self.k, self.draw_table(self.batch_rng, DRAWS), np.full(DRAWS, 1 / DRAWS))
            if self.arm.practise_until and self.step >= self.arm.practise_until and not self.ended:
                self.ended, self.want, self.ray = True, self.pay_want, -1
                learner.practise[self.k] = 0.0
                self.say(f"practice ends at step {self.step}")
        return updates

    def _beyond(self, S, size, inverse):
        """(wants, weights, what to log) of all unbroken episodes, whose net changes S are in units of ``size``. Sets ``left``, the part of all they did that the pay self doesn't do."""
        T, s, doubt = np.array(self.lengths, float), np.zeros(self.coords), 1.0
        latest, acts = [], 0
        for piece in reversed(self.fresh):
            latest.append(piece)
            acts += piece[0]
            if acts >= EPISODE:
                break
        n, pull = len(latest), np.zeros(self.coords)
        if n > 1:
            t, d = np.array([x[0] for x in latest], float), np.array([x[1] for x in latest]) / size
            s = d.sum(0) / acts
            apart, length = d - t[:, None] * s, s @ inverse @ s
            doubt = min(1.0, np.einsum("ei,ij,ej->", apart, inverse, apart) / acts**2 * n / (n - 1) / max(length, 1e-300))
            s = s * (1 - doubt)
            pull = inverse @ s
        g, length = S - T[:, None] * s, s @ pull
        mended = g - np.minimum(0, g @ pull)[:, None] * s / length if length > 0 else g
        m = mended @ inverse
        read = S @ inverse
        whole, weight = (read * S).sum(1), np.minimum((read * g).sum(1).clip(0), (read * mended).sum(1).clip(0))
        self.left = float(weight.sum() / whole.sum())
        return m, weight, dict(left=self.left, share=self.share, doubt=doubt, pay_self=float(np.sqrt(max(length, 0))), size=float(np.sqrt(whole.mean() / T.mean())), pieces=n)

    def _spread(self):
        n, size = self.acts_lived, np.sqrt(self.square / self.acts_lived)  # an act's rms change; the critic reads changes over it, times pay's sd
        short, long = (x / self.whole_acts / np.outer(size, size) for x in (self.short, self.long))
        inverse = np.linalg.inv(short)
        value, vector = np.linalg.eigh(inverse @ long @ inverse)
        self.root = vector * np.sqrt(value.clip(0))
        if self.arm.rule in ("told", "told_forward"):
            self.root = np.zeros_like(short)
            self.root[single.PITCH, -1] = 1.0
        self.lead = lead = self.root[:, -1] * (1 if self.root[single.PITCH, -1] > 0 else -1)  # the sign serves the names of the examined selves only
        sums = np.array(self.sums) / size
        m, weight, beyond = self._beyond(sums, size, inverse)
        if self.arm.rule != "beyond":
            m = sums @ inverse
            weight = (m**2).sum(1)
        self.chances, lived = weight / weight.sum() if weight.any() else np.full(len(m), 1 / len(m)), m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
        self.wants_lived = np.c_[np.zeros(len(m)), lived].astype(np.float32)
        # What wants of the life's own episodes are like, whichever rule draws: how many episodes count, how many directions, how much is forward, and the
        # chance that the want is one of the last 50 episodes.
        moment = (lived * self.chances[:, None]).T @ lived
        own = dict(episodes=1 / (self.chances**2).sum(), directions=1 / (moment**2).sum(), forward=self.chances @ (lived[:, single.PITCH] > 0), pitch=moment[single.PITCH, single.PITCH],
                   recent=self.chances[-50:].sum(), joints=np.diag(moment)[2 : self.coords // 2].sum(), speeds=np.diag(moment)[self.coords // 2 :].sum(), short=self.chances @ (np.array(self.lengths) < EPISODE))
        for name, x in (own | beyond).items():
            self.writer.add_scalar(f"lived_wants/{name}", x, self.step - 1)
        half = np.linalg.inv(np.linalg.cholesky(short))
        ratio = np.linalg.eigvalsh(half @ long @ half.T)[::-1]
        pay_sd = float(np.sqrt(self.pay_sums[1] / n - (self.pay_sums[0] / n) ** 2))
        for name, x in (("first", ratio[0]), ("second", ratio[1]), ("pitch_sd", np.linalg.norm(self.root[single.PITCH])), ("all_sd", np.linalg.norm(self.root)), ("pay_sd", pay_sd)):
            self.writer.add_scalar(f"spread/{name}", x, self.step - 1)
        self.spreads.write(json.dumps({"step": self.step, "pay_sd": round(pay_sd, 4), "size": size.round(5).tolist(), "ratio": ratio[:4].round(4).tolist(), "lead": lead.round(4).tolist(), "own": {name: round(float(x), 4) for name, x in own.items()},
                                       "beyond": {name: round(float(x), 5) for name, x in beyond.items()}, "want": np.round(self.chances @ self.wants_lived[:, 1:], 3).tolist()}) + "\n")
        self.spreads.flush(), self.stretches.flush()

    def snapshot(self, policy, acting):
        return dict(policy=policy.copy(), lived_breaks=self.lived_breaks, lead=None if self.root is None else self.lead.copy())

    def examine(self, step, jobs, snap, states, live, select):
        """v11's, but the selves looked at are pay and the first direction of the spread: beside pay at 1 and 2 sd, and bare, both ways."""
        super().examine(step, {**jobs, "sweep": False}, snap, states, live, select)
        if jobs["sweep"] and snap["lead"] is not None:
            n, lead = self.arm.eval_eps, snap["lead"]
            wants = np.stack([self.pay_want] + [np.r_[pay, sign * lead * size] for pay, size in ((1, 1), (1, 2), (0, 1)) for sign in (1, -1)])
            wants = (wants / np.linalg.norm(wants, axis=1, keepdims=True)).astype(np.float32)
            pays, changes, speeds, broke = live(range(n * len(wants)), snap["policy"], np.repeat(wants, n, 0))
            pays, turns, broke = pays.reshape(-1, n), changes[:, single.PITCH].reshape(-1, n) / (2 * np.pi), broke.reshape(-1, n)
            for name, pay, turn in zip(self.names, pays.mean(1), turns.mean(1)):
                self.writer.add_scalar(f"selves/{name}_pay", pay, step), self.writer.add_scalar(f"selves/{name}_turns", turn, step)
            self.say(f"  selves at {step}: " + " | ".join(f"{name} {pay:.0f} ({turn:.0f} turns)" for name, pay, turn in zip(self.names, pays.mean(1), turns.mean(1))))
            with open(f"{self.run}/selves.jsonl", "a") as f:
                f.write(json.dumps({"step": step, "names": self.names, "wants": wants.round(4).tolist(), "pay": pays.round(1).tolist(), "turns": turns.round(2).tolist(),
                                    "broke": broke.tolist(), "joint_speed": speeds.round(1).tolist()}) + "\n")

    def close(self):
        super().close(), self.spreads.close()


class OwnDraws(StackedTD7):
    """The stacked learner for arms whose bursts begin and end at different times: an arm's random numbers come in blocks of CHUNK updates of its own, so they don't depend on
    where the others' bursts cut its own. For bursts of whole blocks the numbers are ``StackedTD7``'s."""

    def _more_state(self):
        self.block = {name: torch.zeros_like(self.S[name]) for name in ("u", "noise", "eps")}
        self.block["wants"] = torch.zeros(self.K, CHUNK, 3, 3, self.batch_size, device=self.device)
        self.used = [CHUNK] * self.K

    def _draw(self, active):
        u = torch.zeros_like(self.block["wants"])
        for k in active:
            at = 0
            while at < self.updates:
                if self.used[k] == CHUNK:
                    for name in ("u", "noise", "eps", "wants"):
                        x = self.block[name][k]
                        x.normal_(generator=self.rng[k]) if name in ("noise", "eps") else x.uniform_(generator=self.rng[k])
                    self.used[k] = 0
                n, begin = min(self.updates - at, CHUNK - self.used[k]), self.used[k]
                for name in ("u", "noise", "eps"):
                    self.S[name][k, at : at + n] = self.block[name][k, begin : begin + n]
                u[k, at : at + n] = self.block["wants"][k, begin : begin + n]
                at, self.used[k] = at + n, begin + n
        self.S["wants"].copy_(self.draw_wants(u))

    def learn(self, updates, arms):
        """The next ``updates`` updates, an even number, of each of ``arms``."""
        assert updates % 2 == 0
        for at in range(0, updates, CHUNK):
            self.updates = min(CHUNK, updates - at)
            self.train([self.updates if k in arms else 0 for k in range(self.K)])


KINDS = dict(control_v2=PracticeLife, value_v11=PracticeLife, drawn_beside=DrawnWants, drawn_apart=DrawnWants, lived_apart=DrawnWants, beyond=DrawnWants, told=DrawnWants, told_forward=DrawnWants)


class Examiner:
    """The evaluations of all arms, one after another in one background thread, each on the weights of the step it belongs to."""

    def __init__(self, env_id, lives, threads):
        self.threads, self.thread, self.pending = threads, ThreadPoolExecutor(1), []
        make = lambda life, n, first: body_lives.Bodies(env_id, [life.arm.seed + first + i for i in range(n)], [life.arm.physics_divide] * n)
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
    arms = read_arms(args)
    np.random.seed(args.seed)
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA is required"
    kind = body_lives.KINDS[args.env_id]
    K, coords, state_dim, action_dim, positions = len(arms), kind.obs, kind.obs + kind.positions, kind.act, list(range(kind.positions))

    bodies = body_lives.Bodies(args.env_id, [arm.seed for arm in arms], [arm.physics_divide for arm in arms], seeded_start=True)
    lives = [KINDS[arm.rule](arm, k, args, bodies, coords) for k, arm in enumerate(arms)]
    learner_arms = [LearnerArm(**{f.name: getattr(arm, f.name) for f in fields(LearnerArm) if hasattr(arm, f.name)} | {"seed": arm.seed if arm.stream is None else arm.stream}) for arm in arms]
    learner = OwnDraws(learner_arms, [initial_networks(life_seed(arm), state_dim, action_dim, 1 + coords) for arm in arms], state_dim, action_dim, 1 + coords,
                         capacity=max(arm.stop_at for arm in arms) + EPISODE, max_episode_steps=EPISODE, table_rows=DRAWS, compile=args.compile)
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
    examiner = Examiner(args.env_id, lives, args.env_threads)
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
        life.lived(done[k].lived, planned[k], bool(done[k].broke), bool(done[k].fell), raw[k], rewards[k], learner.staging_np[k][:, state_dim : state_dim + action_dim], policy)
        life.ask(planners)

    def sound(k):
        if not np.isfinite(learner.policy_np[k]).all():
            raise FloatingPointError("the policy's weights are no longer finite")

    def fork(k):
        life = lives[k]
        for at in [at for at in arms[k].fork_at if life.step - counts[k] < at <= life.step]:
            torch.save({**learner.dump(k), "life": life.dump()}, f"{life.run}/fork_{at}.pt")

    planned, done, counts, due = {}, {}, [0] * K, [0] * K  # due: updates an arm still has to learn before it lives on
    while living:
        ready = [k for k in living if not due[k]]
        for k in ready:
            planned[k] = min(EPISODE, arms[k].stop_at + 1 - lives[k].step)
        each([k for k in ready if planned[k] == 0], end)
        with timer.span("rollout", use_cuda=False):
            drawn = each([k for k in ready if k in living], lambda k: (lives[k].acts(learner.policy_np[k]), *lives[k].draw(planned[k])))
        if not living:
            break
        ready = [k for k in ready if k in living]
        with timer.span("env", use_cuda=False):
            for learns in {lives[k].learns for k in ready}:  # noise for some, given acts for others
                group = [k for k in ready if lives[k].learns == learns]
                pick = lambda i: [drawn[k][i] for k in group]
                bodies_lived, _, _ = bodies.live(group, policy=pick(0), wants=pick(1), noise=pick(2) if learns else None, actions=None if learns else pick(3),
                                                 rows=[learner.staging_np[k] for k in group], raw=[raw[k] for k in group], rewards=[rewards[k] for k in group],
                                                 steps=[planned[k] for k in group], threads=args.env_threads, stop_when_broken=True)
                done.update(zip(group, bodies_lived))
        each([k for k in ready if planned[k] < EPISODE and done[k].lived == planned[k] and not done[k].broke and not done[k].fell], end)  # cut short by the end, so never learnt from
        ready = [k for k in ready if k in living]
        with timer.span("rollout", use_cuda=False):
            each(ready, conclude)
        with timer.span("plan", use_cuda=False):  # waits for the plans asked for in conclude
            updates = each(ready, lambda k: lives[k].decide(learner))
        with timer.span("update", use_cuda=False):  # refresh_policy ends it with a synchronization
            counts = [done[k].lived if k in updates and k in living else 0 for k in range(K)]
            if any(counts):
                learner.append(counts)
            due = [updates.get(k, due[k]) if k in living else 0 for k in range(K)]
            if living and all(due[k] for k in living):  # else someone lives on first
                now = min(due[k] for k in living)
                learner.learn(now, living)
                due = [max(0, n - now) for n in due]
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
            each([k for k in ready if k in living], fork)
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
