"""Five full episodes on matched physical resets, with cross-episode memory controls."""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v2 import signed_reward
from cleanrl.weight_belief.evolved_writer_hc_v7 import Population
from cleanrl.weight_belief.evolved_writer_hc_v9 import Population as Projected


@torch.no_grad()
def main(checkpoint: Path, selected: bool = False):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    obj = torch.load(checkpoint, weights_only=False, map_location="cuda")
    args = obj["args"]
    if obj.get("version") == 10:
        from cleanrl.weight_belief.evolved_writer_hc_v10 import Population as Model
    elif obj.get("version") == 9:
        Model = Projected
    elif "v7" in args["exp_name"].split("_"):
        Model = Population
    else:
        raise ValueError("Unsupported checkpoint")
    m = 32
    modes = ("live", "erase", "opposite", "freeze", "blind")
    n = 2*m*len(modes)
    pop = Model(n)
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    pop.reset(obj["selected" if selected else "center"].expand(n, -1))
    x = np.zeros((n, 18), dtype=np.float32)
    signs = np.tile(np.repeat([1., -1.], m), len(modes))
    starts = np.random.default_rng(args["seed"]).integers(2_000_000_000, 2_140_000_000, (5, m))
    scores = np.zeros((5, 10, len(modes), 2, m))
    saturation = np.zeros((5, 2, m))
    ranks = []
    with closing(make_mujoco_vector_env(args["env_id"], n, num_threads=args["env_threads"])) as env:
        advance = make_rollout_step(env)
        for i, seeds in enumerate(starts):
            obs, _ = env.reset(seed=seeds.tolist()*2*len(modes))
            np.testing.assert_array_equal(obs, np.tile(obs[:m], (2*len(modes), 1)))
            pop.boundary()
            if i:
                pop.w[2*m:4*m].copy_(pop.initial[2*m:4*m])
                pop.w[4*m:6*m].copy_(pop.w[:2*m].roll(m, 0))
                pop.enabled[6*m:8*m].zero_()
            x[:, :17] = obs
            x[:, 17] = 0
            for t in range(1000):
                action = graph.step(x)
                if not np.isfinite(action).all():
                    raise FloatingPointError("Nonfinite action")
                saturation[i] += (np.abs(action[:2*m]) > .99).mean(1).reshape(2, m) / 1000
                obs, raw, term, trunc, info = advance(action)
                if term.any() or (not trunc.all() if t == 999 else trunc.any()):
                    raise RuntimeError("Incorrect time limit")
                r = signed_reward(raw, action, signs)
                scores[i, t//100] += r.reshape(len(modes), 2, m)
                x[:, :17] = obs if t < 999 else np.stack(info["final_observation"])
                x[:, 17] = r
                x[-2*m:, 17] = 0
            graph.step(x)
            w = pop.w[:2*m].double()
            gram = w.mT @ w
            ranks.append((gram.diagonal(dim1=-2, dim2=-1).sum(1).square() / gram.square().sum((1, 2))).cpu().numpy())
            print(i+1, modes, scores[i].sum(0).mean((1,2)).round(2), flush=True)
    np.testing.assert_allclose(scores[0, :, 1:4], np.repeat(scores[0, :, :1], 3, axis=1), atol=1e-6)
    np.savez(checkpoint.with_suffix(".selected.full.npz" if selected else ".full.npz"), scores=scores, starts=starts, modes=modes, saturation=saturation, ranks=ranks)
    print("saturated fraction by direction", saturation.mean(2).round(3))
    print("participation ratio", np.mean(ranks, axis=1).round(3))
    totals = scores.sum(1)
    print("live per direction", totals[:, 0].mean(-1).round(2))
    diff = (totals[1:, 0] - totals[1:, 1]).mean((0,1))
    print("retention gain episodes 2-5", diff.mean(), "se", diff.std(ddof=1)/np.sqrt(m))


if __name__ == "__main__":
    tyro.cli(main)
