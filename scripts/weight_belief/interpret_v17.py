"""Probe the temporal structure of v17 or v18 and separate reward input pathways.

The second cohort runs on independent starts. Donor interventions replace W
before each action but keep the recipient's own state and previous action.
"""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v17 import WriterPopulation, episode_weights


@torch.no_grad()
def main(checkpoint: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    obj = torch.load(checkpoint, map_location="cuda", weights_only=False)
    assert obj["version"] in (17, 18, 20)
    n, horizon = 64, 64
    pop = WriterPopulation(n)
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    genomes = obj["selected"].expand(n, -1)
    seed = obj["args"]["seed"]
    starts = np.random.default_rng(seed).integers(2_000_000_000, 2_140_000_000, (5, n))
    independent = np.random.default_rng(seed).integers(2_140_000_000, 2_147_483_647, (5, n))
    inputs = np.empty((n, 18), np.float32)
    tape = pop.w.new_empty(5, horizon, *pop.w.shape)
    actions = np.empty((5, horizon, n, 6), np.float32)
    rng = np.random.default_rng(seed)
    shuffled = np.stack([rng.permutation(horizon) for _ in range(5)])
    metrics = {}
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=16,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)

        def run(name, *, source=None, reward=True, record=False, replay_action=False):
            pop.reset(genomes)
            scores = np.zeros((5, n))
            for i, seeds in enumerate(independent if record else starts):
                obs, _ = env.reset(seed=seeds.tolist())
                pop.boundary()
                inputs[:, :17], inputs[:, 17] = obs, 0
                for t in range(horizon):
                    if record:
                        tape[i, t].copy_(pop.w)
                    if source is not None:
                        pop.w.copy_(source(i, t))
                    action = actions[i, t] if replay_action else graph.step(inputs)
                    if record:
                        actions[i, t] = action
                    obs, r, term, trunc, _ = advance(action)
                    assert not (term.any() or trunc.any())
                    scores[i] += r
                    inputs[:, :17], inputs[:, 17] = obs, r if reward else 0
                graph.step(inputs)
            assert np.isfinite(scores).all()
            weighted = episode_weights() @ scores
            metrics[name] = scores
            print(name, scores.mean(1).round(2), round(weighted.mean(), 3),
                  'SE', round(weighted.std(ddof=1)/np.sqrt(n), 3))

        run("donor", record=True)
        w = tape.flatten(3)
        w = torch.nn.functional.normalize(w, dim=-1)
        def cosine(a, b):
            return (a*b).sum(-1).mean().item()
        for i in (0, 1, 4):
            print('episode', i+1, 'between lanes', cosine(w[i], w[i].roll(1, 1)),
                  'vs final episode', cosine(w[i], w[-1]))
        lags = np.array([cosine(w[1:, k:], w[1:, :-k]) for k in range(1, 33)])
        print("weight cosine lags 1-32", lags.round(4))
        a = actions[1:]
        print("action correlations", np.round([np.corrcoef(a[:, k:].ravel(), a[:, :-k].ravel())[0,1]
                                             for k in range(1, 17)], 3))
        period = int(lags.argmax()) + 1
        print("best lag", period)
        run("live")
        run("donor_w", source=lambda i,t: tape[i,t])
        run("donor_w_no_policy_reward", source=lambda i,t: tape[i,t], reward=False)
        run("shuffled", source=lambda i,t: tape[i,shuffled[i,t]])
        run("late_cycle", source=lambda i,t: tape[-1,t % period])
        run("late_fixed", source=lambda i,t: tape[-1,0])
        run("donor_actions", replay_action=True)
        run("no_reward_donor", record=True, reward=False)
        run("no_reward_donor_w", source=lambda i,t: tape[i,t])
    with SummaryWriter(str(checkpoint.parent)) as log:
        for key, scores in metrics.items():
            log.add_scalar(f"interpret_v{obj['version']}/" + key, (episode_weights() @ scores).mean(), obj["steps"])
    np.savez(checkpoint.with_suffix(".interpret.npz"), **metrics, lags=lags, starts=starts, independent=independent)


if __name__ == "__main__":
    tyro.cli(main)
