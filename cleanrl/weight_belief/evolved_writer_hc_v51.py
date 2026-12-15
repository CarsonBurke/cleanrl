"""V50 with three writable clock input rows and variable episode count.

All rows start identical across arms. Clock rows start at zero, participate in
the global sphere and receive ordinary updates. Final episode alone scores.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import time

import torch
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v37 import Args as BaseArgs, train
from cleanrl.weight_belief.evolved_writer_hc_v50 import AdaptivePopulation


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    adaptive: bool = True


class ScheduledPopulation(AdaptivePopulation):
    clock_start = 164

    def __init__(self, *args, **kwargs):
        super().__init__(*args, clocks=True, **kwargs)


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.carry or args.env_id != "HalfCheetah-v4" or min(args.generations,args.lr,args.sigma)<=0:
        raise ValueError("Use fresh reset training on HalfCheetah-v4 with positive settings")
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    torch.manual_seed(args.seed)
    factory = partial(ScheduledPopulation,adaptive=args.adaptive,visible=args.visible,seed=args.seed)
    run = f"HCNewtonVariable-torch32__{args.exp_name}__{args.seed}__{int(time.time())}"
    with SummaryWriter(f"runs/{run}") as log:
        train(args,log,factory=factory,native_factory=partial(factory,native=True),version=51)
