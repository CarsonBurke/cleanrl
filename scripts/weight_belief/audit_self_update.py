"""Isolate the effect of changing the rule used to compute future writes.

Replay the same two layers for actions in every lane. In one paired branch
the writer sees current weights as data but uses inherited layer parameters.
"""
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
from cleanrl.weight_belief.evolved_writer_hc_v8 import Population as SpherePopulation, project
from cleanrl.weight_belief.evolved_writer_hc_v9 import Population as ProjectedPopulation


class Intervention:
    def step(self, x):
        # Keep the original action path for all lanes. Replace only the
        # update for the middle third, starting from the same pre-write W.
        m = len(x) // 3
        region = slice(m, 2*m)
        e = torch.cat((x[region, :17] * self.units, self.previous[region],
                       x[region, 17:], torch.ones_like(x[region, :1])), 1)
        a, b = self.initial[region].chunk(2, dim=1)
        rows = torch.cat((e[:, None], self.w[region]), 1)
        z = torch.bmm(rows, a.mT)
        out = torch.bmm((z[:, 1:] + z[:, :1]).tanh(), b.mT)
        scale = (1 + b.square().sum(-1)).rsqrt()[:, None]
        result = super().step(x)
        if isinstance(self, (SpherePopulation, ProjectedPopulation)):
            strength = torch.bmm(z[:, :1].tanh(), b.mT)[:, :, 6:7]
            if isinstance(self, ProjectedPopulation):
                strength = .02
            w = self.w[region]
            w.copy_(project(w, w + strength * out, self.radius[region], torch.ones_like(self.enabled[region])))
        else:
            self.w[region].add_(out * scale, alpha=.01)
        return result


@torch.no_grad()
def main(checkpoint: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    cfg = torch.load(checkpoint, weights_only=False, map_location="cuda")
    args = cfg["args"]
    m = 64
    if "v6_" in args["exp_name"]:
        raise ValueError("The unbounded v6 model requires its own audit")
    base = SpherePopulation if cfg.get("version") == 8 else Population
    if cfg.get("version") == 9:
        base = ProjectedPopulation

    class PairedPopulation(Intervention, base):
        pass

    pop = PairedPopulation(6*m)
    graph = RolloutStepGraph(pop.step, 1, 6*m, (18,), "cuda")
    pop.reset(cfg["center"].expand(6*m, -1))
    pop.enabled[2*m:].zero_()
    x = np.zeros((6*m, 18), dtype=np.float32)
    starts = np.random.default_rng(args["seed"]).integers(2_000_000_000, 2_140_000_000, (16, m))
    scores = np.zeros((16, 3, 2, m))
    signs = np.tile(np.repeat([1., -1.], m), 3)
    with closing(make_mujoco_vector_env(args["env_id"], 6*m, num_threads=args["env_threads"])) as env:
        advance = make_rollout_step(env)
        for i, seeds in enumerate(starts):
            obs, _ = env.reset(seed=seeds.tolist()*6)
            x[:, :17] = obs
            x[:, 17] = 0
            pop.boundary()
            for t in range(args["horizon"]):
                action = graph.step(x)
                if i == 0 and t == 0:
                    np.testing.assert_array_equal(action, np.tile(action[:m], (6, 1)))
                    torch.testing.assert_close(pop.w[:2*m], pop.w[2*m:4*m])
                obs, raw, term, trunc, _ = advance(action)
                assert not term.any() and not trunc.any()
                r = signed_reward(raw, action, signs)
                scores[i] += r.reshape(3, 2, m)
                x[:, :17] = obs
                x[:, 17] = r
            graph.step(x)
    torch.testing.assert_close(pop.w[4*m:], pop.initial[4*m:])
    assert np.isfinite(scores).all()
    np.savez(checkpoint.with_suffix(".self.npz"), scores=scores, starts=starts)
    for label, s in (("selected horizon", scores[:4].sum(0)), ("late per rollout", scores[8:].mean(0))):
        delta = (s[0] - s[1]).mean(0)
        print(label, "self / inherited rule / no writes", s.mean((1, 2)),
              "paired gain", delta.mean(), "se", delta.std(ddof=1)/np.sqrt(m))


if __name__ == "__main__":
    tyro.cli(main)
