# TD7 PRACTICE STACK v1: several arms of td7_practice_control_v2 / td7_practice_value_v11 in one process, side by side. A faster way to run them, not a method.
#
#   Learning  cleanrl/shared/td7_stack.py: all arms' updates are one stacked batch and one captured CUDA graph.
#   Living    cleanrl/shared/hc_lives.c: an episode of every arm at once, one thread each, policy and physics in C.
#   Rules     those of the two trainers, whose own code (PracticeBelief, draw_want, ...) is used here. What an arm draws comes from its own
#             generators, so it does not depend on what runs beside it. tests/test_td7_stack.py and tests/test_hc_lives.py pin the equality.
#   Evaluation runs in a background thread on a copy of the weights: it has its own environments and feeds nothing back.
#
# Every arm writes its own runs/ folder with the single trainer's tags. time/* there are the whole stack's.
# --arms is a JSON list (or a file with one); an arm is any field of Arm below. "rule" sets what differs between the two trainers:
#   --arms '[{"rule": "control_v2"}, {"rule": "value_v11"}, {"rule": "value_v11", "plan": false, "name": "uniform"}]'
import copy
import json
import multiprocessing
import os
import time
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
RULES = dict(
    control_v2=dict(play=False, mean_target=False, target_update_rate=250),
    value_v11=dict(play=True, mean_target=True, target_update_rate=50, select_from=300000),
)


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
    """What an arm is besides its learner: where it is in its life, what it wants, what it logs. The single trainer's main loop, an episode at a time."""

    def __init__(self, arm: Arm, k, args: Args, bodies: Bodies, coords, gamma=0.99):
        self.arm, self.k, self.args, self.coords, self.gamma = arm, k, args, coords, gamma
        self.run = f"runs/{args.env_id}__{args.exp_name}_{arm.name}__{arm.seed}__{int(time.time())}"
        self.writer = SummaryWriter(self.run)
        rows = {**vars(args), **{f"arm/{key}": value for key, value in vars(arm).items()}}
        self.writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in rows.items()))
        self.stretches, self.plans = open(f"{self.run}/stretches.jsonl", "a"), open(f"{self.run}/plan.jsonl", "a")
        self.rng = np.random.default_rng(arm.seed)
        self.space = bodies.envs[k].action_space
        self.space.seed(arm.seed)
        self.belief = single.PracticeBelief(coords, arm.seed)
        self.allocation = np.full(2 * coords, 0.5 / coords)
        if arm.lived_allocation:
            self.allocation = np.array(arm.lived_allocation) / sum(arm.lived_allocation)
        self.step, self.learns, self.lived_breaks = 0, False, 0
        self.total_pay = self.total_pay_steps = 0.0
        self.want, self.ray = single.draw_want(self.rng, coords, arm.play, self.allocation)
        self.stretch_start, self.stretch_pay, self.stretch_change = 0, 0.0, np.zeros(coords)
        self.born, self.born_step, self.best_unbroken = time.time(), 0, -np.inf

    KEPT = ("belief", "allocation", "step", "learns", "lived_breaks", "total_pay", "total_pay_steps", "want", "ray")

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

    def schedule(self, steps):
        """Everything the arm draws in an episode of ``steps`` steps, in the single trainer's order: wants, noise or random actions, changes of self."""
        want, ray = self.want, self.ray
        wants, noise, actions, turns = np.empty((EPISODE, 1 + self.coords), np.float32), np.zeros((EPISODE, 6), np.float32), np.zeros((EPISODE, 6), np.float32), []
        for t in range(steps):
            if self.rng.random() < 1 - self.gamma:
                want, ray = single.draw_want(self.rng, self.coords, self.arm.play, self.allocation)
                turns.append((t, want, ray))
            wants[t] = want
            if self.learns:
                noise[t] = self.rng.standard_normal((1, 6), dtype=np.float32)[0]
            else:
                actions[t] = self.space.sample()
        return wants, noise if self.learns else None, None if self.learns else actions, turns

    def draw(self, steps):
        self.before = copy.deepcopy((self.rng.bit_generator.state, self.space.np_random.bit_generator.state))
        self.drawn = self.schedule(steps)
        return self.drawn[:3]

    def lived(self, steps, planned, broke, raw, rewards):
        """Bookkeeping of the episode just lived: ``raw`` (steps + 1, coords), ``rewards`` (steps,)."""
        if steps < planned:  # it broke early: take back the draws of the steps that never came
            self.rng.bit_generator.state, self.space.np_random.bit_generator.state = self.before
            self.drawn = self.schedule(steps)
        start, turns = self.step, self.drawn[3]
        at = 0
        for t, want, ray in turns:
            self._live_on(raw, rewards, at, t)
            self._end_stretch(start + t)
            self.want, self.ray, at = want, ray, t
        self._live_on(raw, rewards, at, steps)
        self._end_stretch(start + steps)
        self.step = start + steps
        self.lived_breaks += broke
        pay = float(sum(rewards[:steps].tolist()))
        last = self.step - 1
        if not self.learns:
            for x, reward in zip(raw[1 : steps + 1 - broke], rewards[: steps - broke]):
                self.belief.random_step(x, float(reward))
            self.belief.random_episode_end()
            if self.arm.plan:
                self.allocation = self.belief.free / self.belief.free.sum()
        self.total_pay, self.total_pay_steps = self.total_pay + pay * (not broke), self.total_pay_steps + pay
        for name, x in (("life/mixed_return", pay), ("life/total_pay", self.total_pay), ("life/total_pay_steps", self.total_pay_steps), ("breaks/episode", float(broke)),
                        ("breaks/lived_episodes", self.lived_breaks), ("charts/episodic_length", steps),
                        ("charts/SPS", int((self.step - self.born_step) / (time.time() - self.born)))):
            self.writer.add_scalar(name, x, last)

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

    def planned(self, allocation, why):
        self.allocation, leader, step = allocation, int(allocation.argmax()), self.step - 1
        for name, x in (("leader", leader), ("leader_share", allocation[leader]), ("leader_level", why["level"][leader]), ("leader_yield", why["yields"][leader]),
                        ("pay_level", why["pay"]), ("effective_wants", np.exp(-(allocation * np.log(allocation + 1e-12)).sum()))):
            self.writer.add_scalar(f"plan/{name}", x, step)
        self.plans.write(json.dumps({"step": step, "share": allocation.round(4).tolist(), **{name: np.round(x, 4).tolist() for name, x in why.items()}}) + "\n")
        self.plans.flush(), self.stretches.flush()

    def say(self, text):
        print(f"[{self.arm.name}] {text}", flush=True)

    def close(self):
        self.stretches.close(), self.plans.close(), self.writer.close()


class Examiner:
    """The evaluations of all arms, one after another in one background thread, each on the weights of the step it belongs to."""

    def __init__(self, lives, threads, positions):
        self.lives, self.threads, self.positions = lives, threads, positions
        self.wants, self.names = single.named_wants(lives[0].coords)
        self.thread, self.pending = ThreadPoolExecutor(1), []
        many = lambda life: max(life.arm.eval_eps, len(self.wants) if life.arm.play else 0)
        make = lambda life, n, first: Bodies([life.arm.seed + first + i for i in range(n)], [life.arm.physics_divide] * n)
        self.bodies = [make(life, many(life), 100) for life in lives]
        self.select = [make(life, life.arm.select_eps if life.arm.select_from else 0, 1000) for life in lives]

    def due(self, life, begin, end, policy, states):
        """Queue what falls on the steps [begin, end); ``policy``: the arm's acting weights, ``states()``: its networks on the host."""
        arm = life.arm
        for step in range(begin, end):
            jobs = dict(evaluate=step % arm.eval_freq == 0, sweep=arm.play and step and step % arm.sweep_freq == 0, save=step and step % arm.save_freq == 0,
                        select=arm.select_from and step >= arm.select_from and step % arm.select_freq == 0)
            if any(jobs.values()):
                kept = states() if jobs["sweep"] or jobs["save"] or jobs["select"] else None
                self.pending.append(self.thread.submit(self._examine, life, step, jobs, policy.copy(), kept, life.lived_breaks, life.allocation.copy(), life.belief.reach.copy()))

    def collect(self, wait=False):
        """Raise what went wrong in the background."""
        while self.pending and (wait or self.pending[0].done()):
            self.pending.pop(0).result()

    def _run(self, bodies, n, policy, wants):
        done, first, final = bodies.live(range(n), policy=[policy] * n, wants=list(wants), threads=self.threads)
        return np.array([x.pay for x in done]), final - first, np.array([x.speed for x in done]), np.array([x.broke for x in done], bool)

    def _examine(self, life, step, jobs, policy, states, lived_breaks, allocation, reach):
        arm, writer, wants = life.arm, life.writer, self.wants

        def save(name, want):
            torch.save({**states, "positions": self.positions, "want": want}, f"{life.run}/{name}.cleanrl_model")

        if jobs["evaluate"]:
            pays, _, _, broke = self._run(self.bodies[life.k], arm.eval_eps, policy, np.repeat(wants[:1], arm.eval_eps, 0))
            writer.add_scalar("charts/episodic_return", pays.mean(), step)
            writer.add_scalar("breaks/eval_episodes", broke.sum(), step)
            if not broke.all():
                writer.add_scalar("breaks/eval_return_unbroken", pays[~broke].mean(), step)
            life.say(f"global_step={step}, pay_self={pays.mean():.1f} broke={broke.sum()}/{arm.eval_eps} lived breaks={lived_breaks}")
        if jobs["save"]:
            save(f"pay_{step}", wants[0])
        if jobs["sweep"]:
            pays, changes, speeds, broke = self._run(self.bodies[life.k], len(wants), policy, wants)
            turns, ranges, leader = changes[:, single.PITCH] / (2 * np.pi), changes / reach, int(allocation.argmax())
            bare = 2 + 2 * leader
            own = np.array([(1 if j < life.coords else -1) * ranges[2 + 2 * j, j % life.coords] for j in range(2 * life.coords)])
            for name, x in (("leader_pay", pays[bare]), ("leader_own_change", own[leader]), ("leader_turns", turns[bare]), ("pay_turns", turns[0]),
                            ("most_own_change", own.max()), ("max_turns", np.abs(turns).max()), ("best_other_pay", pays[1:].max())):
                writer.add_scalar(f"selves/{name}", x, step)
            life.say(f"  selves: leader {self.names[bare]} share={allocation[leader]:.2f} own change={own[leader]:.1f} ranges turns={turns[bare]:.1f} pay={pays[bare]:.0f} | most own "
                     f"change {self.names[2 + 2 * int(own.argmax())]} {own.max():.1f} | pay self {pays[0]:.0f} turns={turns[0]:.1f} | best other {self.names[1 + int(pays[1:].argmax())]} {pays[1:].max():.0f}")
            with open(f"{life.run}/selves.jsonl", "a") as f:
                f.write(json.dumps({"step": step, "names": self.names, "pay": pays.round(1).tolist(), "turns": turns.round(2).tolist(), "own_change": own.round(2).tolist(),
                                    "joint_speed": speeds.round(1).tolist(), "broke": broke.tolist()}) + "\n")
            save(f"leader_{step}", wants[bare])
        if jobs["select"]:
            pays, _, _, broke = self._run(self.select[life.k], arm.select_eps, policy, np.repeat(wants[:1], arm.select_eps, 0))
            writer.add_scalar("select/broken", broke.sum(), step)
            kept = not broke.any() and pays.mean() > life.best_unbroken
            if not broke.any():
                writer.add_scalar("select/return_unbroken", pays.mean(), step)
            if kept:
                life.best_unbroken = pays.mean()
                save("best_unbroken", wants[0])
            life.say(f"  select: step={step} broke={broke.sum()}/{arm.select_eps} {'pay=%.0f' % pays.mean() if not broke.any() else 'not a score'}{' kept' if kept else ''}")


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
    lives = [Life(arm, k, args, bodies, coords) for k, arm in enumerate(arms)]
    learner_arms = [LearnerArm(**{f.name: getattr(arm, f.name) for f in fields(LearnerArm) if hasattr(arm, f.name)}) for arm in arms]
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
    examiner = Examiner(lives, args.env_threads, positions)
    planners = None
    if any(arm.play and arm.plan for arm in arms):  # 25-60 ms of NumPy per arm and episode, so in processes; the server imports torch once for all
        context = multiprocessing.get_context("forkserver")
        context.set_forkserver_preload(["cleanrl.td7.selves.td7_practice_value_v11"])
        planners = ProcessPoolExecutor(min(sum(arm.play and arm.plan for arm in arms), args.env_threads), mp_context=context)

    def states(k):
        nets = {net: {name: x.cpu() for name, x in learner.state_dict(net, k).items()} for net in ("actor", "encoder", "fixed_encoder", "critic")}
        return {**nets, "change_scale": learner.S["change_scale"][k].cpu()}

    raw, rewards = np.empty((K, EPISODE + 1, coords)), np.empty((K, EPISODE))
    living, timer, next_timing_log, began, lived_before = list(range(K)), PhaseTimer(), 10000, time.time(), sum(life.step for life in lives)
    def end(k):
        """What is left when the last step is lived: its evaluations, on the weights the arm has now, and the final model."""
        examiner.due(lives[k], lives[k].step, arms[k].stop_at + 1, learner.policy_np[k], lambda: states(k))
        torch.save({**states(k), "positions": positions, "want": examiner.wants[0]}, f"{lives[k].run}/{arms[k].name}.cleanrl_model")
        for at in arms[k].fork_at:
            if at > lives[k].step:
                lives[k].say(f"no fork at {at}: no episode ended between it and the last step")
        living.remove(k)

    while living:
        planned = {k: min(EPISODE, arms[k].stop_at + 1 - lives[k].step) for k in living}
        for k in [k for k in living if planned[k] == 0]:
            end(k)
        if not living:
            break
        with timer.span("rollout", use_cuda=False):
            drawn = {k: lives[k].draw(planned[k]) for k in living}
        with timer.span("env", use_cuda=False):
            done = {}
            for steps in set(planned.values()):  # one group but for arms at their end
                group = [k for k in living if planned[k] == steps]
                pick = lambda i: [drawn[k][i] for k in group]
                bodies_lived, _, _ = bodies.live(group, policy=[learner.policy_np[k] for k in group], wants=pick(0), noise=pick(1), actions=pick(2), rows=[learner.staging_np[k] for k in group],
                                                 raw=[raw[k] for k in group], rewards=[rewards[k] for k in group], steps=steps, threads=args.env_threads, stop_when_broken=True)
                done.update(zip(group, bodies_lived))
        for k in [k for k in living if planned[k] < EPISODE and not done[k].broke]:  # cut short by the end, so never learnt from
            end(k)
            del done[k]
        with timer.span("rollout", use_cuda=False):
            counts, updates, plans = [0] * K, [0] * K, {}
            for k, body in done.items():
                life, arm = lives[k], arms[k]
                examiner.due(life, life.step, life.step + body.lived, learner.policy_np[k], lambda k=k: states(k))
                life.lived(body.lived, planned[k], bool(body.broke), raw[k], rewards[k])
                counts[k] = body.lived
                if life.learns:
                    updates[k] = arm.updates_per_step * body.lived
                    if arm.play and arm.plan and life.belief.rows[-1]:
                        plans[k] = planners.submit(plan, life.belief, args.total_timesteps - life.step + 1)
                elif arm.plan and not arm.batch_allocation:
                    learner.set_allocation(k, life.allocation)
                if life.step - 1 >= arm.learning_starts:
                    life.learns = True
        with timer.span("plan", use_cuda=False):
            for k, result in plans.items():
                lives[k].planned(*result.result())
                learner.set_allocation(k, lives[k].allocation)
        with timer.span("update", use_cuda=False):  # refresh_policy ends it with a synchronization
            learner.append(counts)
            learner.train(updates)
            learner.refresh_policy()
        with timer.span("rollout", use_cuda=False):
            for k, t, values in learner.pop_logs():
                for name, x in values.items():
                    if name.startswith("sigma") or name == "alpha":
                        if t % 1000 == 0:
                            lives[k].writer.add_scalar("losses/alpha" if name == "alpha" else f"charts/{name}", x, t)
                    else:
                        lives[k].writer.add_scalar(f"charts/{name}" if name.endswith("target") else f"losses/{name}", x, t)
            for k in living:
                life = lives[k]
                for at in [at for at in arms[k].fork_at if life.step - counts[k] < at <= life.step]:
                    torch.save({**learner.dump(k), "life": life.dump()}, f"{life.run}/fork_{at}.pt")
            examiner.collect()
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
    examiner.collect(wait=True)
    steps = sum(life.step for life in lives) - lived_before
    print(f"done: {K} arms, {steps} steps in {time.time() - began:.0f}s = {steps / (time.time() - began):.0f} arm-steps/s", flush=True)
    for life in lives:
        life.close()
    if planners:
        planners.shutdown()


if __name__ == "__main__":
    main()
