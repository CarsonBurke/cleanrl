# TD7 WHOLE LIFE STACK v2: one objective, pay over the life with the learner's own later writes in it; one captured graph for all arms, episodes in C.
#
#   pay    TD7's update with no act noise and no kept-back best copy, 1,000 random turns at birth: the whole rule less its telling, not TD7 as published
#   whole  the actor also climbs what this turn's row and the rows after it teach (cleanrl/shared/td7_whole_life.py)
#
# v1 (stopped at 180k): both ``whole`` lives fell to nought again and again. The critic of what later rows teach read the mean of its twins without a bound
# and the actor climbed its errors, R at some twelve times what the rows could add up to. Now it is read as pay is. Also mended: the price of a tie, which
# had no end; misfit of the critic counted as rows that hang together; the doubt read just after the encoder was changed under the critic.
# v1's ``now`` is dropped: at the actor's own act the stand-in is flat, so it was ``pay``.
# Lives of a rule differ in their batches only; two of ``pay`` lay 4,000 apart in v1, so only a large gap says anything.
# Falsifier: R * (1 - gamma) stays near ``row_teaches`` and ``whole`` lies among the lives of ``pay``: then this telling is too weak to matter here.
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.hc_lives import Bodies
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_whole_life import EPISODE, WholeArm, WholeLife
from cleanrl.shared.timing import PhaseTimer
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks

COORDS, STATE, ACT = 17, 17, 6
RULES = dict(pay=dict(tell=False, later=False), whole={})


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment; arms append their own"""
    seed: int = 1
    """seed of the first weights, the bodies and the opening of every life"""
    arms: str = ",".join(RULES)
    """rules, comma separated, each lived ``lives`` times"""
    lives: int = 3
    env_id: str = "HalfCheetah-v4"
    """the only environment hc_lives.c knows"""
    total_timesteps: int = 400000
    env_threads: int = 8
    eval_freq: int = 10000
    eval_eps: int = 8
    compile: bool = True


def main():
    args = tyro.cli(Args)
    assert args.env_id == "HalfCheetah-v4" and args.total_timesteps % EPISODE == 0
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA is required"
    names = [(rule, i) for rule in args.arms.split(",") for i in range(args.lives)]
    K, dice = len(names), np.random.default_rng(args.seed)
    writers = [SummaryWriter(f"runs/{args.env_id}__{args.exp_name}_{rule}_{i}__{args.seed}__{int(time.time())}") for rule, i in names]
    bodies, exam = Bodies([args.seed] * K, [1] * K, seeded_start=True), Bodies([args.seed + 100 + i for _ in names for i in range(args.eval_eps)], [1] * (K * args.eval_eps))
    learner = WholeLife([WholeArm(seed=501 + i, **RULES[rule]) for rule, i in names], [initial_networks(args.seed, STATE, ACT, 1 + COORDS)] * K, STATE, ACT, 1 + COORDS,
                        capacity=args.total_timesteps, max_episode_steps=EPISODE, life=args.total_timesteps, compile=args.compile)
    pay_want, rewards, timer = np.eye(1 + COORDS, dtype=np.float32)[0], np.empty((K, EPISODE)), PhaseTimer()
    opening, began = np.repeat(dice.uniform(-1, 1, (1, EPISODE, ACT)).astype(np.float32), K, 0), time.time()
    print("arms:", [f"{rule}_{i}" for rule, i in names], flush=True)
    for step in range(0, args.total_timesteps + 1, EPISODE):
        policies = [learner.policy_np[k] for k in range(K)]
        if step and step % args.eval_freq == 0:
            with timer.span("exam", use_cuda=False):
                lives, _, _ = exam.live(range(K * args.eval_eps), policy=[x for x in policies for _ in range(args.eval_eps)], wants=[pay_want] * (K * args.eval_eps),
                                        threads=args.env_threads, positions=0)
            pays = np.array([x.pay for x in lives]).reshape(K, -1).mean(1)
            for writer, pay in zip(writers, pays):
                writer.add_scalar("eval/episodic_return", pay, step)
            print(f"global_step={step}, eval_return={pays.round().astype(int).tolist()}, {step / (time.time() - began):.0f} turns/s, "
                  f"{({name: round(x['total_s']) for name, x in timer.summary().items()})}", flush=True)
        if step == args.total_timesteps:
            break
        with timer.span("env", use_cuda=False):
            lives, _, _ = bodies.live(range(K), policy=policies, wants=[pay_want] * K, actions=opening if step == 0 else None, rows=[learner.staging_np[k] for k in range(K)],
                                      rewards=list(rewards), threads=args.env_threads, positions=0)
        for writer, life in zip(writers, lives):
            writer.add_scalar("charts/episodic_return", life.pay, step + EPISODE)
            writer.add_scalar("charts/SPS", (step + EPISODE) / (time.time() - began), step + EPISODE)
        with timer.span("update", use_cuda=False):
            learner.append([EPISODE] * K)
            learner.train([EPISODE] * K)
            learner.refresh_policy()
            torch.cuda.synchronize()
        assert np.isfinite(learner.policy_np).all(), "a policy's weights are no longer finite"
        logs, facts = learner.pop_logs(), learner.pop_facts()
        for k, t, x in logs:
            for ours, theirs in dict(encoder_loss="encoder_loss", critic_loss="critic_loss", q_values="q_values", actor_loss="actor_loss", row_teaches="sigma_mean",
                                     b="sigma_min", R="sigma_max", later_loss="pay_became").items():
                writers[k].add_scalar(f"losses/{ours}", x[theirs], t)
        for k, n, x in facts:
            for name, y in x.items():
                writers[k].add_scalar(f"doubt/{name}", y, n)
        if facts:
            for k in range(0, K, args.lives):
                print(f"  {names[k][0]} at {facts[k][1]}: " + ", ".join(f"{name} {y:.3g}" for name, y in facts[k][2].items()), flush=True)
    torch.save({name: x.cpu() for name, x in learner.S.items() if name in ("actor", "critic", "later", "encoder", "fixed_encoder", "omega", "doubt", "miss")}, f"{writers[0].log_dir}/last.pt")
    print(f"done: {K} lives in {time.time() - began:.0f}s", flush=True)
    for writer in writers:
        writer.close()


if __name__ == "__main__":
    main()
