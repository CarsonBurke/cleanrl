# TD7 RATE STACK v1: the one objective of benchmarks/session_theory_v1 (BamdpSecondHead), "rate - eta * errors on the record", by gradient on TD7's networks.
#
#   td7          td7_practice_control_v2 as it is: discount .99, the lower twin in the target
#   hope         td7 with the objective's other term: the claim at the act the actor would take now is raised, that at the act lived lowered, 1000 / rows
#   rate         no discount: q = r - rate + v(next), the rate read off the rows, the twins' mean in the target
#   rate_low     the same with the lower twin (what both twins take off everywhere goes into the rate)
#   rate_hope    rate and hope, 1000 / rows;  rate_hope10   10,000 / rows
#
# Hypothesis: lived acts pin the claim down and unlived ones rise, so what is unknown is tried without its uncertainty ever being computed, at the price of one
# more read of the critic; and without a discount what pays late counts in full. No guarantee: gradient steps stand in for the best claim of the theorem.
# Same first weights, body and random acts in every life (seed 1); lives of a rule differ in the random numbers of their batches (stream).
# Learner: cleanrl/shared/td7_rate.py. Living, logging and evaluation: td7_practice_stack_v3's control rule, used as it is.
#
# Forecast, before the run (pay of 10 evaluation episodes, mean of two lives, against td7's):
#   rate        within 15% either way at 100k .5, behind by more .4; no runaway .85      rate_low    nearer td7 than rate .55
#   hope        ahead at 200k .45, by more than the lives lie apart .2                    rate_hope   ahead of rate at 200k .5; ahead of td7 .35
#   rate_hope10 worst of all at 100k .6: lived acts no longer hold the claim
import os
import time
from dataclasses import dataclass, fields

import numpy as np
import torch
import tyro

from cleanrl.shared.hc_lives import Bodies
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_rate import RateArm, RateTD7
from cleanrl.shared.timing import PhaseTimer
from cleanrl.td7.fast import td7_practice_stack_v3 as lives_v3

EPISODE, COORDS, STATE, ACT = lives_v3.EPISODE, 17, 25, 6
RULES = dict(
    td7=dict(),
    hope=dict(hope=1000.0),
    rate=dict(rate=True, mean_target=True),
    rate_low=dict(rate=True),
    rate_hope=dict(rate=True, mean_target=True, hope=1000.0),
    rate_hope10=dict(rate=True, mean_target=True, hope=10000.0),
)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment; arms append their own"""
    seed: int = 1
    """seed of the weights, bodies and random acts of every life"""
    arms: str = ",".join(RULES)
    """rules, comma separated; each is lived ``lives`` times, or as often as given: td7:3"""
    lives: int = 2
    stream: int = 501
    """the first life's batches; the others count on. The same for every rule"""
    env_id: str = "HalfCheetah-v4"
    """the only environment hc_lives.c knows"""
    total_timesteps: int = 200000
    env_threads: int = 8
    eval_eps: int = 10
    compile: bool = True


@dataclass
class Arm(lives_v3.Arm):
    critic_repeat: int = 1
    rate: bool = False
    hope: float = 0.0


def main():
    args = tyro.cli(Args)
    assert args.env_id == "HalfCheetah-v4"
    np.random.seed(args.seed)
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA is required"
    arms = []
    for given in args.arms.split(","):
        rule, _, count = given.partition(":")
        arms += [Arm(name=f"{rule}_{args.stream + i}", rule="control_v2", seed=args.seed, stream=args.stream + i, stop_at=args.total_timesteps, eval_freq=20000,
                     eval_eps=args.eval_eps, plan=False, **RULES[rule]) for i in range(int(count or args.lives))]
    K = len(arms)
    bodies = Bodies([arm.seed for arm in arms], [1] * K, seeded_start=True)
    lives = [lives_v3.PracticeLife(arm, k, args, bodies, COORDS) for k, arm in enumerate(arms)]
    first = lives_v3.initial_networks(args.seed, STATE, ACT, 1 + COORDS)
    learner = RateTD7([RateArm(**{f.name: getattr(arm, f.name) for f in fields(RateArm) if hasattr(arm, f.name)} | {"seed": arm.stream}) for arm in arms], [first] * K,
                        STATE, ACT, 1 + COORDS, capacity=args.total_timesteps + EPISODE, max_episode_steps=EPISODE, compile=args.compile)
    examiner = lives_v3.Examiner(lives, args.env_threads)

    def states(k):
        nets = {net: {name: x.cpu() for name, x in learner.state_dict(net, k).items()} for net in ("actor", "encoder", "fixed_encoder", "critic")}
        return {**nets, "change_scale": learner.S["change_scale"][k].cpu(), "positions": list(range(8))}

    raw, rewards, timer, began = np.empty((K, EPISODE + 1, COORDS)), np.empty((K, EPISODE)), PhaseTimer(), time.time()
    living, updates_made = list(range(K)), 0
    while living:
        for k in [k for k in living if lives[k].step > args.total_timesteps]:
            examiner.due(lives[k], lives[k].step, args.total_timesteps + 1, learner.policy_np[k], learner.policy_np[k], lambda: states(k))
            living.remove(k)
        planned = {k: min(EPISODE, args.total_timesteps + 1 - lives[k].step) for k in living}
        done = {}
        with timer.span("env", use_cuda=False):
            drawn = {k: lives[k].draw(planned[k]) for k in living}
            for steps in {planned[k] for k in living}:
                group = [k for k in living if planned[k] == steps]
                pick = lambda i: [drawn[k][i] for k in group]  # noqa: E731
                lived, _, _ = bodies.live(group, policy=[learner.policy_np[k] for k in group], wants=pick(0), noise=pick(1), actions=pick(2), rows=[learner.staging_np[k] for k in group],
                                          raw=[raw[k] for k in group], rewards=[rewards[k] for k in group], steps=steps, threads=args.env_threads, stop_when_broken=True)
                done.update(zip(group, lived))
        with timer.span("rollout", use_cuda=False):
            for k in list(living):
                life, policy = lives[k], learner.policy_np[k]
                if planned[k] < EPISODE and not done[k].broke:  # cut short by the end of life: never learnt from, only the last evaluation is due
                    examiner.due(life, life.step, args.total_timesteps + 1, policy, policy, lambda: states(k))
                    living.remove(k)
                    continue
                examiner.due(life, life.step, life.step + done[k].lived, policy, policy, lambda: states(k))
                life.lived(done[k].lived, planned[k], bool(done[k].broke), raw[k], rewards[k], learner.staging_np[k][:, STATE : STATE + ACT], policy)
        with timer.span("update", use_cuda=False):
            counts = [lives[k].decide(learner) if k in living else 0 for k in range(K)]
            learner.append([done[k].lived if k in living else 0 for k in range(K)])
            learner.train(counts)
            learner.refresh_policy()
            updates_made += max(counts)
        assert np.isfinite(learner.policy_np).all(), "a policy's weights are no longer finite"
        for k, t, values in learner.pop_logs():
            for name in ("q_values", "critic_loss", "actor_loss", "sigma_mean", "max_target", "alpha"):
                lives[k].writer.add_scalar(f"losses/{name}", values[name], t)
            lives[k].writer.add_scalar("claim/rate", values["pay_became"], t), lives[k].writer.add_scalar("claim/gap", values["pay_gain"], t)
        for life, error in examiner.collect():
            raise error
        step = max(life.step for life in lives)
        if step % 10000 < EPISODE:
            print(f"{step} acts, {time.time() - began:.0f}s: {({name: round(x['total_s'], 1) for name, x in timer.summary().items()})}, "
                  f"{updates_made} updates of the stack", flush=True)
    for life, error in examiner.collect(wait=True):
        raise error
    print(f"done: {K} lives in {time.time() - began:.0f}s", flush=True)
    for life in lives:
        life.close()


if __name__ == "__main__":
    main()
