"""Replay V52 under alternative score inputs, with fitness reporting unchanged."""
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_native_eval import prepare_evaluator, evaluate_centers
from cleanrl.weight_belief.evolved_writer_hc_v52 import WeightedPopulation, log_weights

MODES = ("weighted","always_one","always_final","final_only","erase","freeze","no_early_reward")
GENS = (400,1000,2000)


class Probe(WeightedPopulation):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,native=True,visible=True,**kwargs)
        self.reward_gate = self.w.new_ones(len(self.w))

    def reset(self,genomes):
        super().reset(genomes)
        self.enabled.view(-1,len(MODES),16)[:,5].zero_()

    def boundary(self):
        k = self.episode
        super().boundary()
        if k < 0:
            return
        stage = self.timing.view(-1,len(MODES),16,5)
        stage[:,1,:,4].fill_(1.)
        stage[:,2,:,4].fill_(float(log_weights(len(self.lengths))[-1]))
        stage[:,3,:,4].fill_(float(k==len(self.lengths)-1))
        w = self.w.view(-1,len(MODES),16,self.genes)
        w[:,4].copy_(self.initial.view_as(w)[:,4])
        self.reward_gate.view(-1,len(MODES),16)[:,6].fill_(float(k==len(self.lengths)-1))

    def step(self,x):
        y = x.clone()
        y[:,17].mul_(self.reward_gate)
        return super().step(y)


@torch.no_grad()
def main(folder):
    ckpts = [torch.load(folder/f"center_{g}.pt",weights_only=True) for g in GENS]
    args = ckpts[0]["args"]
    assert all(c["version"]==52 for c in ckpts) and args["visible"] and args["adaptive"]
    bank = torch.stack([c["center"] for c in ckpts]).repeat_interleave(len(MODES),0)
    ev = prepare_evaluator(args,len(bank),Probe)
    _,values = evaluate_centers(args,bank,ev)
    results = values.reshape(5,len(GENS),len(MODES),16)
    np.testing.assert_allclose(results[:,:,0],np.load(folder/"native_episodes.npz")["returns"][:,np.array(GENS)//5-1],atol=.001)
    for j,g in enumerate(GENS):
        for k,name in enumerate(MODES):
            d = results[-1,j,0]-results[-1,j,k]
            print(g,name,results[:,j,k].mean(1).round(1),"live minus final",round(d.mean(),1),round(d.std(ddof=1)/4,1))
    np.savez(folder/"score_inputs.npz",modes=MODES,returns=results,generations=GENS)


if __name__=="__main__":
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    main(Path(sys.argv[1]))
