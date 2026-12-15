"""Matched short-life tests of score gating and retention on unseen starts."""
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v37 import ClockRollouts
from cleanrl.weight_belief.evolved_writer_hc_v51 import ScheduledPopulation

MODES = ("live","erase_final","always_scored","never_scored","freeze","erase_freeze","no_early_reward")


class Intervention(ScheduledPopulation):
    def boundary(self):
        k = self.episode
        super().boundary()
        if k<0:
            return
        for row in (0,128):
            self.timing[row+2,4] = 1.
            self.timing[row+3,4] = 0.
            self.enabled[row+4:row+6].zero_()
            if k==len(self.lengths)-1:
                self.w[row+1].copy_(self.initial[row+1])
                self.enabled[row+5].fill_(1.)
                self.feedback[row+6] = 1.

    def reset(self, genomes):
        self.feedback.fill_(1.)
        self.feedback[6]=self.feedback[134]=0.
        super().reset(genomes)

    def step(self,x):
        y = x.clone()
        y[:,17].mul_(self.feedback)
        return super().step(y)


@torch.no_grad()
def probe(folder):
    obj = torch.load(folder/"center_400.pt",weights_only=True)
    assert obj["version"]==51
    g = obj["center"]
    p = Intervention(274,visible=obj["args"]["visible"])
    p.feedback = p.w.new_ones(274)
    bank = g.repeat(128,1)
    results = []
    with closing(ClockRollouts(p,128,9,5101)) as runner:
        for _ in range(64):
            scores = runner.run(bank,g)
            pair = scores[:,:256].reshape(len(scores),2,128)
            np.testing.assert_array_equal(pair[:,:,0],pair[:,:,127])
            np.testing.assert_array_equal(pair[:-1,:,0],pair[:-1,:,1])
            np.testing.assert_array_equal(pair[-1,:,1],pair[-1,:,5])
            rates = pair[:,:,:len(MODES)]/runner.lengths[:,None,None]
            results.append(rates[[0,-1]].mean(1))
    data = np.stack(results)
    for i,mode in enumerate(MODES):
        d = data[:,1,0]-data[:,1,i]
        print(mode,"first and last reward/step",data[:,:,i].mean(0).round(3),
              "live minus last",round(d.mean(),3),"SE",round(d.std(ddof=1)/8,3))
    np.savez(folder/"short_carry_probe.npz",rates=data,modes=MODES)


if __name__=="__main__":
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    for f in sys.argv[1:]:
        probe(Path(f))
