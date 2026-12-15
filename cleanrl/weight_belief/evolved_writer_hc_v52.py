"""V51 with increasing log weights on raw returns, as in V10.

Use the same normalized coefficient in selection and as the visible
scoring signal. Native charts still report the raw fifth episode return.
"""
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v51 import Args as BaseArgs, ScheduledPopulation, train


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem


@lru_cache
def log_weights(count):
    if count < 1:
        raise ValueError("Expected at least one episode")
    weights = -np.log1p(-np.arange(1, count+1)/(count+1))
    weights /= weights.sum()
    weights.flags.writeable = False
    return weights


class WeightedPopulation(ScheduledPopulation):
    def boundary(self):
        k = self.episode
        super().boundary()
        if k >= 0:
            self.timing[:,4].fill_(float(log_weights(len(self.lengths))[k]))


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.carry or args.env_id != "HalfCheetah-v4" or min(args.generations,args.lr,args.sigma)<=0:
        raise ValueError("Use fresh reset training on HalfCheetah-v4 with positive settings")
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    torch.manual_seed(args.seed)
    factory = partial(WeightedPopulation,adaptive=args.adaptive,visible=args.visible,seed=args.seed)
    run = f"HCNewtonVariable-torch32__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args,log,factory=factory,native_factory=partial(factory,native=True),
              version=52,weights_fn=log_weights)
