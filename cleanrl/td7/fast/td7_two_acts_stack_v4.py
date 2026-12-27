# TD7 TWO ACTS STACK v4: the whole-life rule with the doubt of ALL critic weights, and one actor to be judged, another to live.
#
#   pay   mu lives: TD7's update with no act noise and no kept-back best copy, 1,000 random turns at birth
#   tell  b lives: it climbs its own critic of pay plus what its rows go on to teach (cleanrl/shared/td7_two_acts_v4.py)
#
#   blind b lives on a price of the same size whose directions among the weights are shuffled: a control for going off as such
#
# After td7_whole_life_stack_v2, whose telling was too weak to steer. Two causes since found: the last layer holds a hundredth of the doubt or less, and one actor
# for both parts stands where its own price is flat. Both are gone here; no act noise, no bonus weight, no schedule.
# v1: one of three lives of ``tell`` stood at -600 for its first 60k turns and the other two began late, then lived better than their own mu for a while (7,442 against 4,011 at 50k).
# v2 was never run. v3 also takes what later rows will bring from what b's rows bring now (td7_two_acts_v3.py, gap_to_best.py).
# v3 (stopped at 25k, near nought where ``pay`` had 4,000): b was steered by summed errors of mu's critic. v4 gives b a critic of its own, taught by rewards.
# Score: pay lived per turn over the whole life (``life_pay``), the thing the rule is meant to climb, and exams of mu and of b.
# Falsifier: by the end mu of ``tell`` is no better than mu of ``pay`` in all three pairs of lives though b stood clearly apart from mu.
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.hc_lives import Bodies
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_two_acts_v4 import EPISODE, TwoActs, TwoActsArm
from cleanrl.shared.timing import PhaseTimer
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks

COORDS, STATE, ACT = 17, 17, 6
RULES = dict(pay=dict(tell=False), tell={}, blind=dict(blind=True))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment; arms append their own"""
    seed: int = 1
    """seed of the first weights, the bodies and the opening of every life"""
    arms: str = "pay,tell"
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
    bodies, exam = Bodies([args.seed] * K, [1] * K, seeded_start=True), Bodies([args.seed + 100 + i for _ in names * 2 for i in range(args.eval_eps)], [1] * (2 * K * args.eval_eps))
    learner = TwoActs([TwoActsArm(seed=501 + i, **RULES[rule]) for rule, i in names], [initial_networks(args.seed, STATE, ACT, 1 + COORDS)] * K, STATE, ACT, 1 + COORDS,
                      capacity=args.total_timesteps, max_episode_steps=EPISODE, life=args.total_timesteps, compile=args.compile)
    pay_want, rewards, timer = np.eye(1 + COORDS, dtype=np.float32)[0], np.empty((K, EPISODE)), PhaseTimer()
    earned = np.zeros(K)
    opening, began = np.repeat(dice.uniform(-1, 1, (1, EPISODE, ACT)).astype(np.float32), K, 0), time.time()
    print("arms:", [f"{rule}_{i}" for rule, i in names], flush=True)
    for step in range(0, args.total_timesteps + 1, EPISODE):
        policies = [learner.policy_np[k] for k in range(K)]
        if step and step % args.eval_freq == 0:
            with timer.span("exam", use_cuda=False):
                lives, _, _ = exam.live(range(2 * K * args.eval_eps), policy=[x for x in [*learner.pay_np, *policies] for _ in range(args.eval_eps)], wants=[pay_want] * (2 * K * args.eval_eps),
                                        threads=args.env_threads, positions=0)
            pays = np.array([x.pay for x in lives]).reshape(2 * K, -1).mean(1)
            pays, lived = pays[:K], pays[K:]
            for writer, pay, own in zip(writers, pays, lived):
                writer.add_scalar("eval/episodic_return", pay, step), writer.add_scalar("eval/lived_policy", own, step)
            print(f"global_step={step}, eval_return={pays.round().astype(int).tolist()}, lived {lived.round().astype(int).tolist()}, life_pay {(earned / step * EPISODE).round().astype(int).tolist()}, {step / (time.time() - began):.0f} turns/s, "
                  f"{({name: round(x['total_s']) for name, x in timer.summary().items()})}", flush=True)
        if step == args.total_timesteps:
            break
        with timer.span("env", use_cuda=False):
            lives, _, _ = bodies.live(range(K), policy=policies, wants=[pay_want] * K, actions=opening if step == 0 else None, rows=[learner.staging_np[k] for k in range(K)],
                                      rewards=list(rewards), threads=args.env_threads, positions=0)
        earned += [x.pay for x in lives]
        for writer, life, all_pay in zip(writers, lives, earned):
            writer.add_scalar("charts/life_pay", all_pay / (step + EPISODE) * EPISODE, step + EPISODE)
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
                                     b="sigma_min", at_limits="sigma_max", mu_better="pay_became", apart="pay_gain").items():
                writers[k].add_scalar(f"losses/{ours}", x[theirs], t)
        for k, n, x in facts:
            for name, y in x.items():
                writers[k].add_scalar(f"doubt/{name}", y, n)
        if facts:
            last = {k: x for k, _, x in logs}
            for k, n, x in facts:
                print(f"  {names[k][0]}_{names[k][1]} at {n}: " + ", ".join(f"{name} {y:.3g}" for name, y in x.items()) + f" | row {last[k]['sigma_mean']:.3g} b {last[k]['sigma_min']:.3g} at limits {last[k]['sigma_max']:.2f} mu better {last[k]['pay_became']:.2f} apart {last[k]['pay_gain']:.2f}", flush=True)
    torch.save({name: x.cpu() for name, x in learner.S.items() if name in ("actor", "doer", "critic", "later", "encoder", "fixed_encoder", "miss", "spread")}, f"{writers[0].log_dir}/last.pt")
    print(f"done: {K} lives in {time.time() - began:.0f}s", flush=True)
    for writer in writers:
        writer.close()


if __name__ == "__main__":
    main()
