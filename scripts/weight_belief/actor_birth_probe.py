"""Test whether V44 selects a useful actor direction or a small birth radius."""
from pathlib import Path
import sys

import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_native_eval import prepare_evaluator, evaluate_centers
from cleanrl.weight_belief.evolved_writer_hc_v44 import ActorBirth


class Probe(ActorBirth):
    def __init__(self, n, hidden, width):
        super().__init__(n, hidden, width, native=True)
        self.cost = self.w.new_zeros(n)

    def reset(self, genomes):
        super().reset(genomes)
        self.enabled.view(-1,4,16)[:,3].zero_()
        self.cost.zero_()

    def step(self, x):
        out = super().step(x)
        self.cost.add_(out["action"].square().mean(1))
        return out


@torch.no_grad()
def probe(folder):
    generations = [5, 25, 100, 200, 400]
    checkpoints = [torch.load(folder/f"center_{g}.pt", weights_only=True) for g in generations]
    actors = torch.stack([c["center"] for c in checkpoints])
    radii = actors.norm(dim=1, keepdim=True)
    bank = torch.stack([actors, actors.roll(37,1), actors/radii*radii[0], actors], 1).flatten(0,1)
    args = checkpoints[0]["args"]
    ev = prepare_evaluator(args, len(bank), Probe)
    _, scores = evaluate_centers(args, bank, ev)
    rms = (ev[0].cost.view(-1,4,16).mean(2)/5005).sqrt().cpu().numpy()
    for i, gen in enumerate(generations):
        values = scores[:, 4*i:4*i+4].mean(2)
        print(gen, "radius", radii[i].item(), "action rms", rms[i].round(4),
              "ep5 live permute restore_radius freeze", values[-1].round(2), "all", values.mean(0).round(2))


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    probe(Path(sys.argv[1]))
