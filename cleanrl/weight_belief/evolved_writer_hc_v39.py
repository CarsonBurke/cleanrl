"""Give V35's shared nonlinear writer a persistent learned identity per weight.

Each edge contributes a 32-vector before the shared squared ReLU. These
vectors are inherited with the genome. Masking retains the exact same genome
shape, initialization, noise and reset streams. Neither arm sees a clock.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import tyro

from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts
from cleanrl.weight_belief.evolved_writer_hc_v35 import LocalPopulation


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    identity: bool = True


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.resume:
        raise ValueError("Start a fresh identity ablation")
    factory = partial(LocalPopulation, identity=args.identity)
    main(factory, VariableRollouts, args=args, native_population=factory, version=39)
