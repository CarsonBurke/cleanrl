"""Matched starts, independent draws. Test both action heads over five episodes."""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v2 import signed_reward
from cleanrl.weight_belief.evolved_writer_hc_v12 import Population


@torch.no_grad()
def evaluate(path, env, starts):
    obj = torch.load(path, weights_only=False, map_location="cuda")
    assert obj["version"] == 12
    args = obj["args"]
    torch.manual_seed(args["seed"])
    m = starts.shape[-1]
    n = 8*m
    pop = Population(n, action_head=args["action_head"], midpoint=args["midpoint"])
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    pop.reset(obj["center"].expand(n, -1))
    advance = make_rollout_step(env)
    signs = np.tile(np.repeat([1., -1.], m), 4)
    x = np.zeros((n, 18), dtype=np.float32)
    scores = np.zeros((5, 4, 2, m))
    ranks, alignment, cost = [], [], []
    for episode, seeds in enumerate(starts):
        obs, _ = env.reset(seed=seeds.tolist()*8)
        pop.boundary()
        if episode:
            pop.w[2*m:4*m].copy_(pop.initial[2*m:4*m])
        pop.enabled[4*m:6*m].zero_()
        x[:, :17] = obs
        x[:, 17] = 0
        effort = 0.
        for _ in range(1000):
            action = graph.step(x)
            if not np.isfinite(action).all():
                raise FloatingPointError("Nonfinite control")
            obs, raw, term, trunc, _ = advance(action)
            assert not term.any() and not trunc.any()
            r = signed_reward(raw, action, signs)
            scores[episode] += r.reshape(4, 2, m)
            effort += .1 * np.square(action[:2*m]).sum(1).mean()
            x[:, :17] = obs
            x[:, 17] = r
            x[-2*m:, 17] = 0
        graph.step(x)
        cost.append(effort)
        w = pop.w[:2*m]
        torch.testing.assert_close(w.flatten(1).norm(dim=1), pop.radius[:2*m, 0])
        gram = w.mT @ w
        ranks.append((gram.diagonal(dim1=-2, dim2=-1).sum(1).square() / gram.square().sum((1,2))).mean().item())
        alignment.append(torch.nn.functional.cosine_similarity(
            w.flatten(1), pop.initial[:2*m].flatten(1)).mean().item())
    torch.testing.assert_close(pop.w[4*m:6*m], pop.initial[4*m:6*m], rtol=0, atol=0)
    np.savez(path.with_suffix(".audit.npz"), scores=scores, ranks=ranks, alignment=alignment, cost=cost, starts=starts)
    print(path.parent.name, "live erase never_write blind", scores.mean((2,3)).round(2))
    print("live cost", np.round(cost, 2), "rank", np.round(ranks, 2), "cosine", np.round(alignment, 3))
    return scores


def main(beta: Path, tanh: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    starts = np.random.default_rng(1).integers(2_000_000_000, 2_140_000_000, (5, 32))
    with closing(make_mujoco_vector_env("HalfCheetah-v4", 256, num_threads=8, max_episode_steps=1001)) as env:
        diff = (evaluate(beta, env, starts) - evaluate(tanh, env, starts))[:, 0].mean((0,1))
    print("Beta minus tanh per episode", diff.mean(), "paired se", diff.std(ddof=1)/np.sqrt(len(diff)))


if __name__ == "__main__":
    tyro.cli(main)
