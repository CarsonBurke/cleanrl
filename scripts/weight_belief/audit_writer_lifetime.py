"""Continue beyond the selected horizon, comparing ongoing writes to a frozen clone."""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v2 import signed_reward
from cleanrl.weight_belief.evolved_writer_hc_v3 import Population
from cleanrl.weight_belief.evolved_writer_hc_v7 import GENES as SELF_GENES, Population as SelfPopulation
from cleanrl.weight_belief.evolved_writer_hc_v8 import Population as SpherePopulation
from cleanrl.weight_belief.evolved_writer_hc_v9 import Population as ProjectedPopulation


@torch.no_grad()
def main(checkpoint: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    obj = torch.load(checkpoint, weights_only=False, map_location="cuda")
    args = obj["args"]
    # Evaluate the monitored incumbent, the new winner, and both parents in each group.
    genomes = obj["center"][None]
    if "parents" in obj:
        survivors = obj["parents"].reshape(-1, genomes.shape[1])
        others = survivors[(survivors != obj["selected"]).any(1)]
        genomes = torch.cat((genomes, obj["selected"][None], others))
    k, m = len(genomes), 32
    n = 4*m*k
    cls = SelfPopulation if genomes.shape[1] == SELF_GENES else Population
    if obj.get("version") == 9:
        cls = ProjectedPopulation
    if obj.get("version") == 8:
        cls = SpherePopulation
    elif "v6_" in args["exp_name"]:
        raise ValueError("The unbounded v6 model requires its own audit")
    pop = cls(n)
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    pop.reset(genomes.repeat_interleave(2*m, dim=0).repeat(2, 1))
    x = np.zeros((n, 18), dtype=np.float32)
    signs = np.tile(np.repeat([1., -1.], m), 2*k)
    starts = np.random.default_rng(args["seed"]).integers(2_140_000_000, 2_147_000_000, (16, m))
    scores = np.zeros((16, 2, k, 2, m))
    norms = []
    ranks = []
    def record_rank():
        w = pop.w[:2*m].double()
        gram = w.mT @ w
        trace = gram.diagonal(dim1=-2, dim2=-1).sum(1)
        ranks.append((trace.square() / gram.square().sum((1, 2))).cpu().numpy())
    record_rank()
    with closing(make_mujoco_vector_env(args["env_id"], n, num_threads=args["env_threads"])) as env:
        advance = make_rollout_step(env)
        for i, seeds in enumerate(starts):
            if i == args["rollouts"]:
                pop.enabled[n//2:].zero_()
            obs, _ = env.reset(seed=seeds.tolist() * (4*k))
            pop.boundary()
            x[:, :17] = obs
            x[:, 17] = 0
            for _ in range(args["horizon"]):
                action = graph.step(x)
                obs, raw, term, trunc, _ = advance(action)
                if term.any() or trunc.any():
                    raise RuntimeError("Unexpected early reset")
                reward = signed_reward(raw, action, signs)
                scores[i] += reward.reshape(scores[i].shape)
                x[:, :17] = obs
                x[:, 17] = reward
            graph.step(x)
            record_rank()
            norms.append(pop.w.reshape(2, k, 2, m, -1).square().mean(-1).sqrt().cpu().numpy())
    np.testing.assert_allclose(scores[:4, 0], scores[:4, 1], atol=1e-6)
    np.testing.assert_allclose(np.diff(np.array(norms)[3:, 1], axis=0), 0, atol=1e-7)
    np.savez(checkpoint.with_suffix(".lifetime.npz"), scores=scores, rms=norms, starts=starts, participation=ranks)
    print("incumbent participation ratio 0,1,4,8,16", np.mean(ranks, axis=1)[[0, 1, 4, 8, 16]])
    for index in range(k):
        value = scores[:, :, index].mean((2, 3))
        rms = np.asarray(norms)[:, 0, index].mean((1, 2))
        print("index", index, "lifetime", round(value[:4, 0].sum(), 2),
              "rollouts 1/4/5/8/16", value[[0, 3, 4, 7, 15], 0].round(2),
              "late live/frozen", value[8:].mean(0).round(2), "RMS", rms[[0, 3, 7, 15]].round(2))


if __name__ == "__main__":
    tyro.cli(main)
