"""V37 clock ablation with exactly five episodes in every lifetime.

Use V34's reset and length streams. V37's writer sees both normalized
countdowns or matched zeros. Only the fifth return determines fitness.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import tyro

from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts
from cleanrl.weight_belief.evolved_writer_hc_v37 import ClockPopulation


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    visible: bool = True


class FixedCountRollouts(VariableRollouts):
    def _initial_states(self):
        # Lengths are sampled before the first decision of each lifetime.
        self.model.lengths = self.lengths
        return super()._initial_states()


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.resume:
        raise ValueError("Start a fresh fixed-count run")
    factory = partial(ClockPopulation, visible=args.visible)
    main(factory, FixedCountRollouts, args=args, native_population=factory, version=38)
