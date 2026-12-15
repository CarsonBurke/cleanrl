"""V40 with hidden lifetime motor gains and/or random initial policy directions.

Share each trial's draws across mirrored candidates. Preserve the inherited
sphere radius and the ES random stream. Native training charts use standard
HalfCheetah physics and the same initial directions at every checkpoint.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import tyro

from cleanrl.weight_belief.evolved_writer_hc_v20 import CANDIDATES, MONITORS
from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts
from cleanrl.weight_belief.evolved_writer_hc_v35 import LocalPopulation


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    random_weights: bool = True
    random_motors: bool = True


class BirthPopulation(LocalPopulation):
    def __init__(self, n, hidden, width, *, seed, random_weights, native=False):
        super().__init__(n, hidden, width, local_inputs=True)
        self.native = native
        self.random_weights = random_weights
        self.seed = seed
        self.stream = np.random.default_rng([seed, 41, 1])

    def reset(self, genomes):
        super().reset(genomes)
        if not self.random_weights:
            return
        if self.native:
            # Same sixteen held-out directions for each center and graph batch.
            rng = np.random.default_rng([self.seed, 41, 2])
            draws = rng.standard_normal((16, self.writable), dtype=np.float32)
            directions = np.tile(draws, (len(genomes)//16, 1))
        else:
            draws = self.stream.standard_normal((2 + MONITORS + 2, self.writable), dtype=np.float32)
            directions = np.concatenate((draws[:2].repeat(CANDIDATES, 0), draws[2:]))
        d = torch.as_tensor(directions, device=self.w.device)
        self.initial.copy_(torch.nn.functional.normalize(d, dim=1).view_as(self.w) * self.radius)
        self.w.copy_(self.initial)


def restore_command_cost(raw, command, applied):
    # The engine charges the damped action. Undo the discount on motor effort.
    return raw - .1 * (command.square() - applied.square()).sum(1)


class MotorRollouts(VariableRollouts):
    def __init__(self, model, candidates, eval_pairs, seed):
        self.gain = torch.ones_like(model.previous)
        self.gain_rng = np.random.default_rng([seed, 41, 3])
        super().__init__(model, candidates, eval_pairs, seed)

    def _initial_states(self):
        draws = self.gain_rng.uniform(.5, 1., (2 + 2*self.eval_pairs, 6)).astype(np.float32)
        self.gain.copy_(torch.as_tensor(draws, device=self.x.device).index_select(0, self.rows))
        return super()._initial_states()

    def _steps(self):
        for _ in range(self.chunk):
            command = self.model.step(self.x)["action"]
            applied = command * self.gain
            obs, raw, _, _ = self.env.step(applied)
            reward = restore_command_cost(raw, command, applied)
            self.total[0].add_(reward)
            self.total[1].add_(command.square().sum(1), alpha=.1)
            self.x[:, :17].copy_(obs)
            self.x[:, 17].copy_(reward)


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.resume or args.carry:
        raise ValueError("Use fresh reset training for the birth experiment")
    factory = partial(BirthPopulation, seed=args.seed, random_weights=args.random_weights)
    main(factory, MotorRollouts if args.random_motors else VariableRollouts, args=args,
         native_population=partial(factory, native=True), version=41)
