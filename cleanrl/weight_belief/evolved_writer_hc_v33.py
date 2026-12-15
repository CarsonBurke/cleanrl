"""Expose prior policy inputs and activations to the final-only writer.

Keep a single previous decision, not a history window. An optional countdown
changes only on physical resets so it cannot directly encode episode length.
The acting policy still sees precisely the original v31 inputs.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import torch
import tyro

from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.writer_short_rollouts import EPISODES
from cleanrl.weight_belief.evolved_writer_hc_v16 import retract
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation
from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    history: Literal["none", "compact", "full"] = "compact"
    countdown: bool = True


@graph_compile
def decision(w, encoder, readout, x, units, previous, radius, enabled, trace, remaining, full):
    inputs = torch.cat((x[:, :17] * units, previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
    hidden = (inputs[:, None] @ w[:, :25]).tanh()
    action = (hidden @ w[:, 25:].mT).squeeze(1).tanh()
    features = torch.cat((inputs, w.flatten(1), trace, remaining), 1)
    activated = (features[:, None] @ encoder).relu().square()
    delta = (activated @ readout).view_as(w)
    new = retract(w, delta * enabled, radius)
    # The constant bias is redundant. The current input already has the last action.
    decision_trace = torch.cat((inputs[:, :24], hidden.squeeze(1)), 1)
    if full:
        decision_trace = torch.cat((decision_trace, w.flatten(1)), 1)
    return action, new, decision_trace, (new - w).square().mean((1, 2)).sqrt()


class HistoryPopulation(SquaredPopulation):
    def __init__(self, n, hidden, width, *, history, countdown):
        super().__init__(n, hidden, width)
        self.full = history == "full"
        extra = 0 if history == "none" else 24 + hidden + self.full * self.writable
        self.trace = self.w.new_zeros(n, extra)
        self.remaining = self.w.new_zeros(n, int(countdown))
        self.features += extra + int(countdown)
        self.split = self.writable + self.features * width
        self.genes = self.split + width * self.writable
        self.encoder = self.w.new_zeros(n, self.features, width)
        self.episode = 0

    def reset(self, genomes):
        # Parent reset invokes boundary once before the first real episode.
        super().reset(genomes)
        self.episode = 0

    def boundary(self):
        super().boundary()
        self.trace.zero_()
        self.remaining.fill_(1 - self.episode / (EPISODES - 1))
        self.episode += 1

    @torch.no_grad()
    def step(self, x):
        action, new, trace, rms = decision(self.w, self.encoder, self.readout, x, self.units,
                                          self.previous, self.radius, self.enabled, self.trace,
                                          self.remaining, self.full)
        self.trace.copy_(trace[:, :self.trace.shape[1]])
        self.w.copy_(new)
        self.rms.copy_(rms)
        self.previous.copy_(action)
        return {"action": action}


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.resume:
        raise ValueError("Start a fresh history run")
    factory = partial(HistoryPopulation, history=args.history, countdown=args.countdown)
    main(population=factory, args=args, native_population=factory, version=33)
