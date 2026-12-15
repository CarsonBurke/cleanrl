"""Can a V45 birth rule acquire motor identity from feedback on one task?

No inherited efference or motor rows. Shared motor addresses and an odd
write on signed rows make the rule equivariant under signed command
permutations. PSD noise breaks symmetry within a life. The control blanks
the same rows but leaves the original address and write functions intact.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import tyro

from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts
from cleanrl.weight_belief.evolved_writer_hc_v45 import SelfPopulation


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    symmetric: bool = True


class BlankMotors(SelfPopulation):
    genes = writable = split = 112

    def __init__(self, *args, symmetric=True, **kwargs):
        self.kernel_prefix = "#define ODD_MOTORS\n" if symmetric else ""
        super().__init__(*args, birth_rule=True, **kwargs)
        if symmetric:
            pos = self.position.view(40, 4, 4)
            for start in (17,32):
                pos[start:start+6].copy_(pos[start].clone().expand(6,-1,-1))

    def reset(self, genomes):
        rows = genomes.reshape(len(genomes),28,4)
        blank = rows.new_zeros(len(rows),6,4)
        full = torch.cat((rows[:,:17],blank,rows[:,17:26],blank,rows[:,26:]),1)
        super().reset(full.flatten(1))


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.carry or args.resume:
        raise ValueError("V47 uses fresh initialization")
    factory = partial(BlankMotors, symmetric=args.symmetric, seed=args.seed)
    main(factory, VariableRollouts, args=args, native_population=partial(factory,native=True), version=47)
