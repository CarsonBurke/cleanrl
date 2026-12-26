# TD7 SOLVED CLAIM STACK v1: is anything gained on the way to 100k acts by solving the claim instead of learning it by gradient?
# (benchmarks/whole_life_v1/PRINCIPLE.md, "What would kill it", 1; design and forecast in PRINCIPLE_LEARNER.md)
#
#   td7             td7_practice_control_v2 as it is: two updates an act
#   critic4         four times the critic's updates; encoder and actor take as many as in td7
#   all4            four times all updates
#   solved_today    td7, but the actor climbs the critic with its last layer solved over every row lived, the next act of each row read again from the
#                   policy of now. Redone every 250 updates (eight times an episode) from the raw rows, as keys and next acts are new each time.
#   solved_lived    the same with the next acts as they were lived
#
# Hypothesis under test: solving over the whole life learns faster than any number of gradient steps on batches of it. The critic that gives the keys,
# its targets, the discount and the actor's update are the same in all arms; every life starts from the same weights, body and random acts (seed 1), and
# differs in the random numbers of its batches (stream) and what follows from them.
# Learner: cleanrl/shared/td7_solved.py. Living, logging and evaluation: td7_practice_stack_v3's control rule, used as it is.
import json
import os
import time
from dataclasses import dataclass, fields

import numpy as np
import torch
import tyro

from cleanrl.shared.hc_lives import Bodies
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_solved import SolvedArm, SolvedTD7
from cleanrl.shared.timing import PhaseTimer
from cleanrl.td7.fast import td7_practice_stack_v3 as lives_v3

EPISODE, COORDS, STATE, ACT = lives_v3.EPISODE, 17, 25, 6
RULES = dict(
    td7=dict(),
    critic4=dict(updates_per_step=8, critic_repeat=4, encoder_update_rate=1000),
    all4=dict(updates_per_step=8),
    solved_today=dict(solve="today"),
    solved_lived=dict(solve="lived"),
)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment; arms append their own"""
    seed: int = 1
    """seed of the weights, bodies and random acts of every life"""
    arms: str = "td7,solved_today"
    """rules, comma separated; each is lived ``lives`` times, or as often as given: all4:3"""
    lives: int = 5
    stream: int = 401
    """the first life's batches; the others count on. The same for every rule"""
    env_id: str = "HalfCheetah-v4"
    """the only environment hc_lives.c knows"""
    total_timesteps: int = 100000
    env_threads: int = 4
    eval_eps: int = 10
    compile: bool = True


@dataclass
class Arm(lives_v3.Arm):
    critic_repeat: int = 1
    solve: str = ""


def main():
    args = tyro.cli(Args)
    assert args.env_id == "HalfCheetah-v4"
    np.random.seed(args.seed)
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA is required"
    arms = []
    for given in args.arms.split(","):
        rule, _, count = given.partition(":")
        arms += [Arm(name=f"{rule}_{args.stream + i}", rule="control_v2", seed=args.seed, stream=args.stream + i, stop_at=args.total_timesteps, eval_freq=25000,
                     eval_eps=args.eval_eps, plan=False, **RULES[rule]) for i in range(int(count or args.lives))]
    K = len(arms)
    bodies = Bodies([arm.seed for arm in arms], [1] * K, seeded_start=True)
    lives = [lives_v3.PracticeLife(arm, k, args, bodies, COORDS) for k, arm in enumerate(arms)]
    first = lives_v3.initial_networks(args.seed, STATE, ACT, 1 + COORDS)
    learner = SolvedTD7([SolvedArm(**{f.name: getattr(arm, f.name) for f in fields(SolvedArm) if hasattr(arm, f.name)} | {"seed": arm.stream}) for arm in arms], [first] * K,
                        STATE, ACT, 1 + COORDS, capacity=args.total_timesteps + EPISODE, max_episode_steps=EPISODE, compile=args.compile)
    examiner = lives_v3.Examiner(lives, args.env_threads)
    solves = [open(f"{life.run}/solves.jsonl", "a") for life in lives]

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
        for k, rows, (miss, miss_solved, claim, claim_solved, largest) in learner.pop_facts():
            solves[k].write(json.dumps(dict(rows=rows, miss=miss, miss_solved=miss_solved, claim=claim, claim_solved=claim_solved, largest=largest)) + "\n")
        for life, error in examiner.collect():
            raise error
        step = max(life.step for life in lives)
        if step % 10000 < EPISODE:
            print(f"{step} acts, {time.time() - began:.0f}s: {({name: round(x['total_s'], 1) for name, x in timer.summary().items()})}, {learner.solve_seconds:.1f}s of it solving, "
                  f"{updates_made} updates of the stack", flush=True)
    for life, error in examiner.collect(wait=True):
        raise error
    print(f"done: {K} lives in {time.time() - began:.0f}s", flush=True)
    for life, file in zip(lives, solves):
        life.close(), file.close()


if __name__ == "__main__":
    main()
