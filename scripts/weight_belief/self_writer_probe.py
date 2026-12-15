"""Replay V45 snapshots with erased memory, static actions, or the birth rule."""
from pathlib import Path
import sys

import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_native_eval import prepare_evaluator, evaluate_centers
from cleanrl.weight_belief.evolved_writer_hc_v45 import SelfPopulation


class Probe(SelfPopulation):
    def __init__(self, n, hidden, width):
        super().__init__(n, hidden, width, native=True)
        self.stats = self.w.new_zeros(n, 4)
        self.rule = self.w.clone()
        self.read_birth = (torch.arange(n,device=self.w.device)//16 % 4 == 3)[:,None,None]

    def reset(self, genomes):
        super().reset(genomes)
        self.stats.zero_()
        self.enabled.view(-1,4,16)[:,2].zero_()

    def boundary(self):
        super().boundary()
        self.w.view(-1,4,16,40,4)[:,1].copy_(self.initial.view(-1,4,16,40,4)[:,1])

    def step(self, x):
        old = self.w.clone()
        self.rule.copy_(torch.where(self.read_birth, self.initial, self.w))
        self.launch(len(x)*256, x, self.w, self.rule, self.previous, self.radius, self.enabled,
                    self.delta, self.counter, self.spread, self.position, block_size=256)
        r = self.radius.flatten().clamp_min(1e-10)
        self.stats[:,0].add_(self.previous.square().mean(1))
        self.stats[:,1].add_((self.w-old).square().sum((1,2))/r.square())
        self.stats[:,2].add_((self.w*self.initial).sum((1,2))/r.square())
        self.stats[:,3].add_(self.w.mean((1,2)).square()*160/r.square())
        return {"action":self.previous}


@torch.no_grad()
def probe(folder):
    ckpts = [torch.load(folder/f"center_{g}.pt", weights_only=True) for g in (5,100,400)]
    bank = torch.stack([c["center"] for c in ckpts]).repeat_interleave(4,0)
    args = ckpts[0]["args"]
    ev = prepare_evaluator(args, len(bank), Probe)
    p = ev[0]
    _, scores = evaluate_centers(args, bank, ev)
    stats = p.stats.view(-1,4,16,4).mean(2)/5005
    stats[:,:,:2].sqrt_()
    for i,c in enumerate(ckpts):
        print(folder.name, c["generation"], "radius",bank[i*4].norm().item(),
              "ep5 self, erase, freeze, birth",scores[-1,4*i:4*i+4].mean(1).round(2),
              "action rms,write rms,cos birth,common power",stats[i,0].cpu().numpy().round(4))


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for arg in sys.argv[1:]:
        probe(Path(arg))
