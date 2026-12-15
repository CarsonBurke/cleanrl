"""Time-localized causal interventions. Preserve random counters even when skipping a draw."""
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v35 import LocalPopulation
from cleanrl.weight_belief.evolved_writer_hc_v43 import PowerPopulation

N = 96
MODES = ("live", "omit_first", "omit_first10", "only_first10", "omit_large", "omit_small", "erase")


@torch.no_grad()
def evaluate(path):
    genome = torch.load(path, weights_only=True)["center"]
    n = N*len(MODES)
    p = PowerPopulation(n, native=True)
    time = torch.zeros(1, dtype=torch.long, device=p.w.device)
    buf = p.w.new_zeros(5005, N, 4)

    def step(x):
        a = LocalPopulation.step(p, x)["action"]
        center = p.w.clone()
        p.sample(n*128, x, p.w, a, p.head, p.radius, p.enabled, p.counter, p.spread, block_size=128)
        d = (p.w-center).flatten(1).norm(dim=1)/p.radius.flatten().clamp_min(1e-12)
        dot = (center[:N].flatten(1)*p.head[:N, 25:]).sum(1)
        buf.index_copy_(0, time, torch.stack((d[:N], x[:N,17], x[:N,8], dot), 1).unsqueeze(0))
        for j, mask in enumerate((time==0, time<10, time>=10, d>.1, d<=.1), 1):
            s = slice(j*N, (j+1)*N)
            use = mask[s] if mask.numel()>1 else mask
            p.w[s].copy_(torch.where(use[:, None, None], center[s], p.w[s]))
        time.add_(1).remainder_(5005)
        return {"action": a}

    graph = RolloutStepGraph(step, 1, n, (18,), "cuda")
    p.reset(genome.expand(n, -1))
    time.zero_()
    rng = np.random.default_rng([1, 43, 2])
    starts = rng.integers(2_140_000_000, 2_147_483_647, (5,N))
    keys = torch.as_tensor(rng.bit_generator.random_raw(N).view(np.int64), device=p.w.device)
    p.counter.copy_(keys.repeat(len(MODES)))
    returns = np.zeros((5,len(MODES),N))
    inputs = np.empty((n,18), np.float32)
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=12,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        for ep, seeds in enumerate(starts):
            obs, _ = env.reset(seed=seeds.tolist()*len(MODES))
            p.boundary()
            p.w[-N:].copy_(p.initial[-N:])
            inputs[:,:17], inputs[:,17] = obs, 0
            for t in range(1000):
                obs, r, term, trunc, _ = advance(graph.step(inputs))
                assert not (term.any() or trunc.any()) and np.isfinite(r).all()
                returns[ep] += r.reshape(-1,N)
                inputs[:,:17], inputs[:,17] = obs, r
            graph.step(inputs)
    np.testing.assert_array_equal(returns[0,0],returns[0,-1])
    trace = buf.cpu().numpy()
    for j, mode in enumerate(MODES):
        d = (returns[1:,0]-returns[1:,j]).mean(0)
        print(mode, returns[:,j].mean(1).round(1), "live minus, ep2:5", round(d.mean(),1), round(d.std(ddof=1)/N**.5,1))
    np.savez(path.parent/f"psd_timing_{path.stem}.npz", trace=trace, returns=returns, modes=MODES, starts=starts)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for f in sys.argv[1:]:
        evaluate(Path(f))
