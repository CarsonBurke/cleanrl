"""Control for genome and start while varying the speed of V46 writes."""
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_native_eval import prepare_evaluator, evaluate_centers
from cleanrl.weight_belief.evolved_writer_hc_v46 import TimescalePopulation


class SpeedProbe(TimescalePopulation):
    def __init__(self, n, hidden, width, **kwargs):
        super().__init__(n, hidden, width, native=True, **kwargs)
        self.t = torch.zeros(1, device=self.w.device, dtype=torch.long)
        self.trace = self.w.new_zeros(5005, n, 4)
        self.behavior = self.w.new_zeros(5005, 16, 10)
        self.freeze = (torch.arange(n,device=self.w.device)//16 % 3 == 2)
        self.erase = (torch.arange(n,device=self.w.device)//16 % 3 == 1)

    def reset(self, genomes):
        super().reset(genomes)
        self.t.zero_()
        self.enabled[self.freeze] = 0

    def boundary(self):
        super().boundary()
        self.w.copy_(torch.where(self.erase[:,None,None], self.initial, self.w))

    def step(self, x):
        old = self.w.clone()
        out = super().step(x)
        r2 = self.radius.flatten().square().clamp_min(1e-12)
        stats = torch.stack(((self.w*self.initial).sum((1,2))/r2,
                             self.w.mean((1,2)).square()*160/r2,
                             (self.w-old).square().sum((1,2))/r2,
                             self.previous.square().mean(1)), 1)
        behavior = torch.cat((self.previous[:16], x[:16,:2], x[:16,8:9], x[:16,17:]), dim=1)
        self.behavior.index_copy_(0, self.t, behavior.unsqueeze(0))
        self.trace.index_copy_(0, self.t, stats.unsqueeze(0))
        self.t.add_(1).remainder_(5005)
        return out


@torch.no_grad()
def probe(folder):
    obj = torch.load(folder/"center_400.pt", weights_only=True)
    args = obj["args"]
    bank = obj["center"].repeat(3,1)
    for name, scale, noise in (("train",args["write_scale"],args["noise_rms"]), ("slow_write",.00015,.01),
                               ("slow_noise",.001,.00387), ("both",.001,.01) if args["write_scale"] != .001 else ("slow_both",.00015,.00387)):
        def factory(*dims):
            return SpeedProbe(*dims, write_scale=scale, noise_rms=noise)
        ev = prepare_evaluator(args, len(bank), factory)
        _, scores = evaluate_centers(args, bank, ev)
        if name == "train":
            original = np.load(folder/"native_episodes.npz")["returns"][:,-1]
            np.testing.assert_allclose(scores[:,0], original, atol=.001)
        trace = ev[0].trace.cpu().numpy()
        stats = trace[:,:16].reshape(5,1001,16,4).mean((1,2))
        stats[:,2:] = np.sqrt(stats[:,2:])
        print(name, "live,erase,freeze",scores.mean(2).T.round(1), "cosine,common,step,action",stats.round(4))
        np.savez(folder/f"timescale_{name}.npz", scores=scores, trace=trace, behavior=ev[0].behavior.cpu().numpy())


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    probe(Path(sys.argv[1]))
