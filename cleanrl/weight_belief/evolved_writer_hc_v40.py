"""Combine the V35 shared local transform with V34's individual output weights.

With local inputs masked the global MLP is algebraically V34. Both arms
allocate and perturb the same 128 local coefficients before the readout.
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
    local_inputs: bool = True


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.resume:
        raise ValueError("Start a fresh local-input ablation")
    factory = partial(LocalPopulation, local_inputs=args.local_inputs)
    main(factory, VariableRollouts, args=args, native_population=factory, version=40)
