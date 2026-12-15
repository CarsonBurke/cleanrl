"""Compare retention at successive checkpoints on common short-life schedules."""
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v37 import ClockRollouts
from cleanrl.weight_belief.evolved_writer_hc_v52 import WeightedPopulation, log_weights

MODES = ("live","erase","freeze","no_early_reward","constant_final_weight","no_weight","swap","repeat")
GENERATIONS = (100,200,300,400,500,600,700,800,900,1000,1200,1400,1600,1800,1900,2000)


class Probe(WeightedPopulation):
    def reset(self, genomes):
        self.reward_gate.fill_(1.)
        self.reward_gate[3:256:8].zero_()
        super().reset(genomes)

    def boundary(self):
        k = self.episode
        super().boundary()
        if k < 0:
            return
        self.enabled[2:256:8].zero_()
        self.timing[4:256:8,4].fill_(float(log_weights(len(self.lengths))[-1]))
        self.timing[5:256:8,4].zero_()
        if k == len(self.lengths)-1:
            self.w[1:256:8].copy_(self.initial[1:256:8])
            self.w[6:256:8].copy_(self.w[:256:8].roll(16,0))
            self.reward_gate.fill_(1.)

    def step(self,x):
        y = x.clone()
        y[:,17].mul_(self.reward_gate)
        return super().step(y)


@torch.no_grad()
def main(folder):
    checkpoints = [torch.load(folder/f"center_{g}.pt",weights_only=True) for g in GENERATIONS]
    assert all(c["version"]==52 and c["args"]["adaptive"] and c["args"]["visible"] for c in checkpoints)
    bank = torch.stack([c["center"] for c in checkpoints]).repeat_interleave(len(MODES),0)
    pop = Probe(274,visible=True)
    pop.reward_gate = pop.w.new_ones(274)
    results = []
    with closing(ClockRollouts(pop,128,9,5101)) as runner:
        for _ in range(64):
            scores = runner.run(bank,bank[0])
            rates = scores[:,:256].reshape(len(scores),2,16,8)/runner.lengths[:,None,None,None]
            np.testing.assert_array_equal(rates[...,0],rates[...,7])
            np.testing.assert_array_equal(rates[:-1,...,0],rates[:-1,...,1])
            results.append(rates[[0,-1]].mean(1))
    data = np.stack(results)
    np.savez(folder/"carry_by_generation.npz",rates=data,generations=GENERATIONS,modes=MODES)
    for i,g in enumerate(GENERATIONS):
        d = data[:,1,i,:1]-data[:,1,i,1:-1]
        print(g,"live first final",data[:,:,i,0].mean(0).round(3),
              "live minus",d.mean(0).round(3),"SE",(d.std(0,ddof=1)/8).round(3))


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    main(Path(sys.argv[1]))
