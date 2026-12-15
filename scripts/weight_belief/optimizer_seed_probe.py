"""Measure V48 optimizer sign causally at birth and on evolved checkpoints."""
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_native_eval import prepare_evaluator, evaluate_centers
from cleanrl.weight_belief.evolved_writer_hc_v48 import OptimizerBirth, founder


class Intervene(OptimizerBirth):
    def __init__(self, n, hidden=4, width=32):
        super().__init__(n, hidden, width, native=True)

    def reset(self, genomes):
        super().reset(genomes)
        self.rates.view(-1,3,16,4)[:,:,:,0].mul_(self.w.new_tensor([1.,0.,-1.])[None,:,None])


@torch.no_grad()
def motor_bandit():
    # Two hidden tasks share identical innovations, observations and births.
    # Only differences in the resulting reward stream can identify the task.
    n = 512
    pop = OptimizerBirth(6*n, native=True)
    pop.reset(founder(1, pop.w.device).expand(6*n,-1))
    stream = np.random.default_rng(1).bit_generator.random_raw(n).view(np.int64)
    pop.counter.copy_(torch.as_tensor(stream,device=pop.w.device).repeat(6))
    pop.rates[:,0].view(3,-1).mul_(pop.w.new_tensor([1.,0.,-1.])[:,None])
    sign = pop.w.new_tensor([1.,-1.]).repeat_interleave(n).repeat(3)
    x = pop.w.new_zeros(6*n,18)
    x[:,:8] = 1.
    for _ in range(1024):
        a = pop.step(x)["action"]
        x[:,17] = sign*a[:,0]
    pop.boundary()
    x[:,17].zero_()
    # Match all observable inputs and score the retained center without noise.
    basis = torch.cat((x[:,:17], pop.previous, x[:,17:], torch.ones_like(x[:,:1])),1)
    h = (basis[:,None] @ pop.w[:,:25]).tanh()
    action = (h @ pop.w[:,32:33].mT).flatten().tanh()
    retained = (sign*action).view(3,2,n).mean(1)
    print("signed motor reward, held-out center live/off/reversed",retained.mean(1).cpu().numpy(),
          "paired SE", (retained.std(1)/n**.5).cpu().numpy())
    assert retained[0].mean() > 5*retained[0].std()/n**.5
    assert retained[2].mean() < -5*retained[2].std()/n**.5


@torch.no_grad()
def native(folder):
    generations = [5,100,200,300,400]
    records = [torch.load(folder/f"center_{g}.pt",weights_only=True) for g in generations]
    bank = torch.stack([founder(1,"cuda")]+[obj["center"] for obj in records]).repeat_interleave(3,0)
    args = records[0]["args"]
    ev = prepare_evaluator(args,len(bank),Intervene)
    _, values = evaluate_centers(args,bank,ev)
    result = values.reshape(5,-1,3,16)
    rates = ev[0].rates[::48].cpu().numpy()
    saved = np.load(folder/"native_episodes.npz")["returns"]
    np.testing.assert_allclose(result[:,1:,0],saved[:,np.asarray(generations)//5-1],atol=.001)
    for j,generation in enumerate([0]+generations):
        gain = (result[1:,j,0]-result[1:,j,1]).mean(0)
        print(generation, "rates",rates[j], "live episodes",result[:,j,0].mean(1).round(1),
              "last live/off/reversed",result[-1,j].mean(1).round(1),
              "live-off ep2:5",round(gain.mean(),1),round(gain.std(ddof=1)/4,1))
    np.savez(folder/"optimizer_sign.npz",scores=result,rates=rates,generations=[0]+generations)


if __name__=="__main__":
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    native(Path(sys.argv[1]))
    motor_bandit()
