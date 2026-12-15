"""V50 adaptive alpha trained on V49's balanced random body schedule.

An unclocked 164-weight network rewrites all its own weights. Select on the
last of five episodes on a single body. Test carry versus erase per body.
"""
from dataclasses import dataclass
from pathlib import Path

import tyro

from cleanrl.weight_belief.evolved_writer_hc_v50 import AdaptivePopulation
from cleanrl.weight_belief.evolved_writer_mixed_v49 import Args as MixedArgs, main


@dataclass
class Args(MixedArgs):
    exp_name: str = Path(__file__).stem
    generations: int = 2000
    continue_from: str = ""
    """Previous completed run folder. Generations is the new cumulative target."""


if __name__ == "__main__":
    main(tyro.cli(Args), population=AdaptivePopulation, version=53)
