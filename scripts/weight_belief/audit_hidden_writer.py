"""Held-out paired starts for hidden-direction transfer, including a frozen-weight readout."""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v2 import Args, Population, signed_reward
from cleanrl.weight_belief.evolved_writer_hc_v3 import GENES as ADDITIVE_GENES, Population as AdditivePopulation
from cleanrl.weight_belief.evolved_writer_hc_v7 import GENES as SELF_GENES, Population as SelfPopulation
from cleanrl.weight_belief.evolved_writer_hc_v8 import Population as SpherePopulation
from cleanrl.weight_belief.evolved_writer_hc_v9 import Population as ProjectedPopulation

MODES = ("keep", "erase", "swap", "blind", "no_final_reward", "freeze", "freeze_swap", "context_reward_only", "local_reward_only")


def evaluate(checkpoint, env, graph, population, starts):
    obj = torch.load(checkpoint, weights_only=False, map_location="cuda")
    args = Args(**obj["args"])
    m = starts.shape[-1]
    modes = MODES if isinstance(population, AdditivePopulation) else MODES[:7]
    n = 2 * m * len(modes)
    advance = make_rollout_step(env)
    x = np.zeros((n, 18), dtype=np.float32)
    sign = np.tile(np.repeat([1., -1.], m), len(modes))
    scores = np.zeros((args.rollouts, len(modes), 2, m))
    population.reset(obj["center"].expand(n, -1))
    if isinstance(population, AdditivePopulation):
        # Remove only the direct reward times feature term, then only the
        # reward input to the shared context. Neither edit changes the reward scored.
        population.local[14*m:16*m, 3].zero_()
        population.read[16*m:18*m, -1].zero_()
    w = population.w.view(len(modes), 2, m, *population.w.shape[1:])
    for i, seeds in enumerate(starts):
        obs, _ = env.reset(seed=seeds.tolist() * (2 * len(modes)))
        np.testing.assert_array_equal(obs, np.tile(obs[:m], (2*len(modes), 1)))
        population.boundary()
        x[:, :17] = obs
        x[:, 17] = 0
        last = i == args.rollouts - 1
        if last:
            for j in (1, 2, 4, 5, 6):
                torch.testing.assert_close(w[0], w[j], atol=1e-6, rtol=0)
            w[1].copy_(population.initial[:2*m].view_as(w[1]))
            for j in (2, 6):
                w[j].copy_(w[0].flip(0))
            population.enabled[10*m:14*m].zero_()
        for _ in range(args.horizon):
            action = graph.step(x)
            np.testing.assert_array_equal(action[6*m:7*m], action[7*m:8*m])
            obs, raw, term, trunc, _ = advance(action)
            assert not term.any() and not trunc.any()
            reward = signed_reward(raw, action, sign)
            scores[i] += reward.reshape(len(modes), 2, m)
            x[:, :17] = obs
            x[:, 17] = reward
            x[6*m:(10 if last else 8)*m, 17] = 0
            if last and isinstance(population, (SelfPopulation, SpherePopulation, ProjectedPopulation)):
                # Remove any direct reward channel during frozen readout.
                x[10*m:14*m, 17] = 0
        if not last:
            graph.step(x)
    assert np.isfinite(scores).all()
    return scores


@torch.no_grad()
def main(checkpoint: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    cfg = torch.load(checkpoint, weights_only=False, map_location="cpu")
    args = Args(**cfg["args"])
    rng = np.random.default_rng(args.seed)
    starts = rng.integers(2_000_000_000, 2_140_000_000, size=(8, args.rollouts, 16))
    cls = {SELF_GENES: SelfPopulation, ADDITIVE_GENES: AdditivePopulation}.get(cfg["center"].numel(), Population)
    modes = MODES if cls is AdditivePopulation else MODES[:7]
    n = 2 * 16 * len(modes)
    if cfg.get("version") == 9:
        cls = ProjectedPopulation
    if cfg.get("version") == 8:
        cls = SpherePopulation
    elif "v6_" in args.exp_name:
        raise ValueError("The unbounded v6 model requires its own audit")
    population = cls(n)
    graph = RolloutStepGraph(population.step, 1, n, (18,), "cuda")
    with closing(make_mujoco_vector_env(args.env_id, n, num_threads=args.env_threads)) as env:
        scores = np.concatenate([evaluate(checkpoint, env, graph, population, s) for s in starts], axis=-1)
    np.savez(checkpoint.with_suffix(".npz"), starts=starts, scores=scores, modes=modes)
    step = cfg.get("steps", cfg["generation"] * args.rollouts * args.horizon * (args.pairs*4 + args.eval_pairs*8))
    print("rollout mean", scores[:, 0].mean((1, 2)), "lifetime", scores[:, 0].mean((1, 2)).sum())
    with SummaryWriter(str(checkpoint.parent)) as log:
        for mode, row in zip(modes, scores[-1]):
            gap = (scores[-1, 0] - row).mean(0)
            print(mode, "mean", row.mean(), "directions", row.mean(1),
                  "gap", gap.mean(), "paired_se", gap.std(ddof=1)/np.sqrt(len(gap)))
            log.add_scalar("transfer_test/" + mode, row.mean(), step)
        print("frozen correct minus wrong", (scores[-1, 5] - scores[-1, 6]).mean())


if __name__ == "__main__":
    tyro.cli(main)
