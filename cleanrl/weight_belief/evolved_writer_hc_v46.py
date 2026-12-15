"""V45 timescale ablations. Slow the learned displacement and/or PSD
diffusion to test whether the inherited algorithm survives to selection.
All 160 coefficients still read and rewrite themselves on every call.
"""
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import tyro

from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts
from cleanrl.weight_belief.evolved_writer_hc_v45 import SelfPopulation


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    write_scale: float = .001
    noise_rms: float = .01


class TimescalePopulation(SelfPopulation):
    def __init__(self, *args, write_scale=.001, noise_rms=.01, **kwargs):
        if not (0 < noise_rms < 1 and 0 < write_scale <= 1):
            raise ValueError("Invalid write or noise scale")
        odds = 2/noise_rms**2 - 1
        self.kernel_prefix = (f"#define WRITE_SCALE {write_scale:.10e}f\n"
                              f"#define LOG_ODDS {math.log(odds):.10e}f\n")
        super().__init__(*args, **kwargs)


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.carry or args.resume:
        raise ValueError("Fresh self-modifying training only")
    factory = partial(TimescalePopulation, write_scale=args.write_scale, noise_rms=args.noise_rms, seed=args.seed)
    main(factory, VariableRollouts, args=args, native_population=partial(factory, native=True), version=46)
