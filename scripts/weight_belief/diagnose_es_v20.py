"""Separate ES hyperparameters from policy class on the short v20 objective.

Run four 108-D static centers with identical noise and start sequences. Use
the exact v20 paired estimate and optimizer. Held-out starts are shared
across conditions by restoring reset RNG state, never by reusing training
starts. Each arm receives the same 18 non-search lanes as v20.
"""
from contextlib import closing
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_short_rollouts import ShortRollouts
from cleanrl.weight_belief.evolved_writer_hc_v19 import StaticPopulation
from cleanrl.weight_belief.evolved_writer_hc_v20 import estimate, episode_weights, trial_fitness, mirrored

ARMS = ((.002, .006), (.035, .006), (.002, .06), (.035, .06))


@torch.no_grad()
def main():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    folder = Path(f"runs/HCNewton64-torch32__static_es_diagnostic__1__{int(time.time())}")
    initial = torch.randn(108, device="cuda") * .15
    centers = [initial.clone() for _ in ARMS]
    optimizers = [torch.optim.Adam([c], lr=lr, maximize=True, fused=True)
                  for c, (lr, sigma) in zip(centers, ARMS)]
    # Run each arm sequentially but restore identical reset seeds.
    outputs = []
    with closing(ShortRollouts(StaticPopulation(274), 128, 9, 1)) as env, SummaryWriter(str(folder)) as log:
        for gen in range(1, 126):
            noise = torch.randn(64, 108, device="cuda")
            reset_state = env.rng.bit_generator.state
            values = []
            for center, opt, (lr, sigma) in zip(centers, optimizers, ARMS):
                env.rng.bit_generator.state = reset_state
                scores = env.run(mirrored(center, noise, sigma, False), center)
                trials = trial_fitness(scores)
                plus, minus = torch.as_tensor(trials.mean(0), dtype=noise.dtype, device="cuda").chunk(2)
                delta = trials[:, :64] - trials[:, 64:]
                score = episode_weights() @ scores[:, 256:-2].mean(1)
                corr = np.corrcoef(delta)[0,1]
                grad = estimate(noise, plus, minus)
                key = f"lr{lr}_sigma{sigma}"
                log.add_scalar(f"fitness/{key}", score, gen*87680)
                log.add_scalar(f"contrast_correlation/{key}", corr, gen*87680)
                before = center.clone()
                center.grad = grad
                opt.step()
                values.append([score, corr, (center-before).square().mean().sqrt().item()])
            outputs.append(values)
            if gen in (1, 25, 50, 75, 100, 125):
                print(gen, np.round(np.array(values)[:,0], 2), flush=True)
                np.save(folder / "metrics.npy", outputs)
        print("mean paired score correlation gen1-75",np.round(np.array(outputs)[:75,:,1].mean(0),3))
        print("mean step rms gen1-75",np.round(np.array(outputs)[:75,:,2].mean(0),5))


if __name__ == "__main__":
    main()
