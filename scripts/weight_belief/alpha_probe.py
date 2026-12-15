"""Compare policy-generated alpha with two constants using identical starts and noise."""
from functools import partial
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_native_eval import prepare_evaluator, evaluate_centers
from cleanrl.weight_belief.evolved_writer_hc_v50 import AdaptivePopulation


class Probe(AdaptivePopulation):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.t = self.counter.new_zeros(1)
        self.history = self.w.new_zeros(5005,len(self.w),2)

    def reset(self, genomes):
        super().reset(genomes)
        self.t.zero_()

    def step(self,x):
        out = super().step(x)
        write = self.delta.flatten(1).norm(dim=1)/self.radius.flatten().clamp_min(1e-12)
        self.history.index_copy_(0,self.t,torch.stack((self.stats[:,0],write),1).unsqueeze(0))
        self.t.add_(1).remainder_(5005)
        return out


@torch.no_grad()
def probe(folder):
    record = torch.load(folder/"center_400.pt",weights_only=True)
    args = record["args"]
    clocks = record["version"]==51
    visible = args.get("visible",False)
    factory = partial(Probe,native=True,clocks=clocks,visible=visible,seed=args["seed"])
    ev = prepare_evaluator(args,1,factory)
    p = ev[0]
    bank = record["center"][None]
    trials = {}
    for mode in ["live","mean","fixed"]+(["no_score","no_time","hidden"] if visible else []):
        p.mask[:3].fill_(float(visible))
        p.mask[3] = float(mode not in ("mean","fixed"))
        if mode=="mean":
            p.mask[4] = float(trials["live_trace"][:,:,0].mean())
        if mode=="fixed":
            p.mask[4] = .001
        if mode in ("no_time","hidden"):
            p.mask[:2].zero_()
        if mode in ("no_score","hidden"):
            p.mask[2]=0
        _,returns = evaluate_centers(args,bank,ev)
        trials[mode]=returns[:,0]
        if mode=="live":
            np.testing.assert_allclose(returns[:,0],np.load(folder/"native_episodes.npz")["returns"][:,-1],atol=.001)
        hist = p.history.cpu().numpy()
        trials[mode+"_trace"]=hist
        print(folder.name,mode,"scores",returns[:,0].mean(1).round(1),
              "alpha and raw relative write x1000",(hist.reshape(5,1001,16,2).mean((1,2))*1000).round(3).T)
    np.savez(folder/"alpha_probe.npz",**trials)


if __name__=="__main__":
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    for path in sys.argv[1:]:
        probe(Path(path))
