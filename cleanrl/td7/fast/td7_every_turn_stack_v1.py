# TD7 EVERY TURN STACK v1: what is it worth to learn between turns, not between episodes?
#
#   burst  TD7's way: a whole episode by frozen weights, then as many updates as it had turns
#   turn   two turns, each by the weights as they then are, then two updates that can already draw those rows
#
# Same learner, first weights, opening and count of updates (``turn`` has 1,000 fewer, as nothing is learnt before the opening is over), no act noise, and all lives
# in one stack. An agent that prices what its next rows teach needs those rows to reach its weights within the episode; this asks what that alone brings.
# Score: pay lived per turn over the whole life, and exams. Falsifier: ``turn`` has lived no more pay than ``burst`` by 100k and by the end, over the lives.
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.hc_lives import Bodies
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_every_turn import EveryTurn
from cleanrl.shared.td7_stack import LearnerArm
from cleanrl.shared.timing import PhaseTimer
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks

COORDS, STATE, ACT, EPISODE = 17, 17, 6, 1000


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment; arms append their own"""
    seed: int = 1
    """seed of the first weights, the bodies and the opening of every life"""
    lives: int = 6
    """lives of each of the two rules"""
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 400000
    env_threads: int = 4
    eval_freq: int = 10000
    eval_eps: int = 8
    compile: bool = True


def main():
    args = tyro.cli(Args)
    assert args.env_id == "HalfCheetah-v4" and args.total_timesteps % EPISODE == 0
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA is required"
    L, dice = args.lives, np.random.default_rng(args.seed)
    names, K = [(rule, i) for rule in ("turn", "burst") for i in range(L)], 2 * L
    writers = [SummaryWriter(f"runs/{args.env_id}__{args.exp_name}_{rule}_{i}__{args.seed}__{int(time.time())}") for rule, i in names]
    bodies, exam = Bodies([args.seed] * L, [1] * L, seeded_start=True), Bodies([args.seed + 100 + i for _ in names for i in range(args.eval_eps)], [1] * (K * args.eval_eps))
    envs = make_mujoco_vector_env(args.env_id, L, num_threads=args.env_threads, copy=False)
    start, _ = envs.reset(seed=[args.seed] * L)
    learner = EveryTurn([LearnerArm(seed=501 + i) for _, i in names], [initial_networks(args.seed, STATE, ACT, 1 + COORDS)] * K, STATE, ACT, 1 + COORDS,
                        capacity=args.total_timesteps, max_episode_steps=EPISODE, live=L, envs=envs, compile=args.compile)
    learner.begin(start)
    pay_want, earned, timer = np.eye(1 + COORDS, dtype=np.float32)[0], np.zeros(K), PhaseTimer()
    opening, began = np.repeat(dice.uniform(-1, 1, (1, EPISODE, ACT)).astype(np.float32), L, 0), time.time()
    for step in range(0, args.total_timesteps + 1, EPISODE):
        if step and step % args.eval_freq == 0:
            learner.refresh_policy()
            with timer.span("exam", use_cuda=False):
                lives, _, _ = exam.live(range(K * args.eval_eps), policy=[learner.policy_np[k] for k in range(K) for _ in range(args.eval_eps)], wants=[pay_want] * (K * args.eval_eps),
                                        threads=8, positions=0)
            pays, whole = np.array([x.pay for x in lives]).reshape(K, -1).mean(1), earned / step * EPISODE
            for writer, pay in zip(writers, pays):
                writer.add_scalar("eval/episodic_return", pay, step)
            say = lambda x: f"turn {x[:L].mean():.0f} {x[:L].round().astype(int).tolist()} burst {x[L:].mean():.0f} {x[L:].round().astype(int).tolist()}"
            print(f"global_step={step}, exam {say(pays)}, life_pay {say(whole)}, {step / (time.time() - began):.0f} turns/s, "
                  f"{({name: round(x['total_s']) for name, x in timer.summary().items()})}", flush=True)
        if step == args.total_timesteps:
            break
        before = earned.copy()
        with timer.span("burst_env", use_cuda=False):  # its weights are those the last updates left
            learner.refresh_policy()
            lives, _, _ = bodies.live(range(L), policy=[learner.policy_np[L + i] for i in range(L)], wants=[pay_want] * L, actions=opening if step == 0 else None,
                                      rows=[learner.staging_np[L + i] for i in range(L)], threads=args.env_threads, positions=0)
        earned[L:] += [x.pay for x in lives]
        if step == 0:
            for t in range(EPISODE):
                learner.step(learner.staging_np[:L, t], opening[:, t])
        with timer.span("learn", use_cuda=False):
            learner.append([EPISODE if step == 0 else 0] * L + [EPISODE] * L)
            learner.train([0 if step == 0 else EPISODE] * L + [EPISODE] * L)
            torch.cuda.synchronize()
        earned[:L] = learner.earned
        for writer, now, all_pay in zip(writers, earned - before, earned):
            writer.add_scalar("charts/episodic_return", now, step + EPISODE), writer.add_scalar("charts/life_pay", all_pay / (step + EPISODE) * EPISODE, step + EPISODE)
            writer.add_scalar("charts/SPS", (step + EPISODE) / (time.time() - began), step + EPISODE)
        for k, t, x in learner.pop_logs():
            for name in ("encoder_loss", "critic_loss", "q_values", "actor_loss"):
                writers[k].add_scalar(f"losses/{name}", x[name], t)
            assert np.isfinite(x["critic_loss"]), "a critic is no longer finite"
    print(f"done: {K} lives in {time.time() - began:.0f}s", flush=True)
    for writer in writers:
        writer.close()


if __name__ == "__main__":
    main()
