"""V46 with an endogenous positive step size for deterministic writes.

Row 40 is a self-modifiable alpha head. The masked control uses 0.001.
Noise retains V46's separate trainable Power Spherical concentration.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import tyro

from cleanrl.shared.hc_rtc_v1 import compile_kernel
from cleanrl.weight_belief.evolved_writer_hc_v31 import Args as BaseArgs, main
from cleanrl.weight_belief.evolved_writer_hc_v34 import VariableRollouts
from cleanrl.weight_belief.evolved_writer_hc_v45 import SelfPopulation


@dataclass
class Args(BaseArgs):
    exp_name: str = Path(__file__).stem
    adaptive: bool = True


class AdaptivePopulation(SelfPopulation):
    def __init__(self, n, hidden=4, width=32, *, adaptive=True, clocks=False, visible=False,
                 native=False, seed=1):
        super().__init__(n, hidden, width, native=native, seed=seed)
        rows = 44 if clocks else 41
        self.genes = self.split = self.writable = rows*4
        self.w = self.w.new_zeros(n,rows,4)
        self.initial = torch.zeros_like(self.w)
        self.delta = torch.zeros_like(self.w)
        j = torch.arange(self.genes,device=self.w.device)
        row = j//4
        phase = row*(2*torch.pi/rows)
        self.position = torch.stack((phase.sin(),phase.cos(),(j%4)/1.5-1,
                                     ((row>=32)&(row<41)).float()),1)
        self.mask = self.w.new_tensor([visible,visible,visible,adaptive,.001])
        self.stats = self.w.new_zeros(n,3)
        self.timing = self.w.new_tensor([0,1,0,1,0]).repeat(n,1)
        self.lengths = (1000,)*5
        self.clocks = clocks
        folder = Path(__file__).parents[1]/"shared"
        src = (folder/"writer_rng.h").read_text()+(folder/"writer_self_v50.cu").read_text()
        self.launch = compile_kernel(f"#define CLOCKS {int(clocks)}\n"+src,"step_size")

    def write_metrics(self, lengths):
        calls = int(sum(lengths))+len(lengths)
        moments = self.stats[-18:-2,1:].mean(0).cpu().numpy()/calls
        return {"writes/alpha_mean": moments[0], "writes/alpha_rms": moments[1]**.5,
                "writes/rms_noise_fraction": (self.spread[-18:-2].mean().item()/calls)**.5}

    def reset(self, genomes):
        self.episode = -1
        super().reset(genomes)
        self.stats.zero_()

    def boundary(self):
        super().boundary()
        if self.clocks and self.episode >= 0:
            k = self.episode
            # Exclude extra terminal feedback calls from elapsed time.
            self.timing[:,0].zero_()
            self.timing[:,1].fill_(float(self.lengths[k]-1))
            self.timing[:,2].fill_(float(sum(self.lengths[:k])))
            self.timing[:,3].fill_(float(sum(self.lengths)-1))
            self.timing[:,4].fill_(float(k==len(self.lengths)-1))
        self.episode += 1

    @torch.no_grad()
    def step(self, x):
        if x.shape != (len(self.w),18) or x.dtype != torch.float32:
            raise ValueError("Expected float32 policy inputs")
        self.launch(len(x)*256,x,self.w,self.previous,self.radius,self.enabled,self.delta,
                    self.counter,self.spread,self.position,self.timing,self.mask,self.stats,block_size=256)
        return {"action":self.previous}


if __name__=="__main__":
    args = tyro.cli(Args)
    if args.carry or args.resume:
        raise ValueError("Fresh initialization only")
    factory = partial(AdaptivePopulation, adaptive=args.adaptive, seed=args.seed)
    main(factory,VariableRollouts,args=args,native_population=partial(factory,native=True),version=50)
