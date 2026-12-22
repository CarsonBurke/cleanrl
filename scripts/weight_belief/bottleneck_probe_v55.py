"""Could a V55 genome learn if it were handed a correct credit rule?

Adds eta * surprise * trace directly to the means, bypassing the four rule units.
weight: score of each weight draw. node: noise in each unit's input times its source,
which estimates the same gradient with 10 noise dimensions instead of 124.
Negative eta is the matched control: same update size, opposite direction.
"""
from contextlib import closing
from pathlib import Path
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_mixed_v49 import Lifetimes
from cleanrl.weight_belief.evolved_writer_mixed_v55 import Args, GaussianPopulation, factory

N, STEPS = 64, 5*149
PAIRS = torch.triu_indices(25, 25, device="cuda").unbind(0)
ETAS = tuple(float(e) for e in os.environ.get("ETAS", ".003,.01,.03,.1").split(","))
ARMS = [("none", 0.)] + [(k, s*e) for k in ("weight", "node") for e in ETAS for s in (1, -1)]


class Injected(GaussianPopulation):
    def __init__(self, n, **kwargs):
        super().__init__(n, **kwargs)
        col = lambda name: torch.tensor([e if k == name else 0. for k, e in ARMS], device="cuda").repeat_interleave(N)
        self.eta_weight, self.eta_node = col("weight").view(-1, 1, 1), col("node").view(-1, 1, 1)
        self.node = torch.zeros_like(self.w)
        self.index = torch.zeros(1, dtype=torch.long, device="cuda")
        # Per decision for the uninjected lanes: reward, observation, mean action, action noise.
        self.record = self.w.new_zeros(STEPS+8, N, 1+1+17+6+6)
        self.linear = self.w.new_zeros(STEPS+8, N, 4)
        # Optional state-dependent reward prediction, made one call earlier.
        self.critic = self.w.new_zeros(25+325)
        self.use_critic = self.w.new_zeros(())
        self.predicted = self.w.new_zeros(n)
        self.critic_gain = self.w.new_ones(())

    def reset(self, genomes):
        super().reset(genomes)
        keys = np.random.default_rng(57).integers(2**62, size=N)
        self.counter.copy_(torch.as_tensor(keys, device="cuda").repeat(len(ARMS)))
        self.index.zero_()

    def boundary(self):
        super().boundary()
        self.node.zero_()

    def step(self, x):
        m, rho, prev = self.w.clone(), self.rho.clone(), self.previous.clone()
        total, weight, valid = self.reward_state.clone().unbind(1)
        trace = self.trace[:, 0].clone().view_as(m)
        surprise = torch.where((valid > 0) & (weight > 0), x[:, 17]-total/weight.clamp_min(1e-12), 0.).view(-1, 1, 1)
        informed = torch.where(valid > 0, (x[:, 17]-self.predicted)*self.critic_gain, 0.).view(-1, 1, 1)
        surprise = torch.where(self.use_critic > 0, informed, surprise)
        out = super().step(x)
        on = self.enabled.view(-1, 1, 1)
        noise = self.radius/176**.5*F.softplus(rho)*self.draw.view_as(m)
        f = torch.cat((x[:, :8], .1*x[:, 8:17], prev, x[:, 17:], torch.ones_like(x[:, :1])), 1)
        z = torch.einsum("nk,nkj->nj", f, m[:, :25])
        dz = torch.einsum("nk,nkj->nj", f, noise[:, :25])
        h = (z+dz).tanh()
        dy = torch.einsum("nk,njk->nj", h, noise[:, 32:38])
        size = lambda src, s: (src.square()*s.square()).sum(-1).sqrt().clamp_min(1e-8)
        scale = self.radius[:, :, 0]/176**.5
        s = F.softplus(rho)*scale[..., None]
        score = torch.zeros_like(m)
        score[:, :25] = f[:, :, None]/f.norm(dim=1)[:, None, None]*(dz/size(f[:, None], s[:, :25].transpose(1, 2)))[:, None]
        score[:, 32:38] = h[:, None]/h.norm(dim=1).clamp_min(1e-8)[:, None, None]*(dy/size(h[:, None], s[:, 32:38]))[..., None]
        # Both rules move weights in units of the RMS weight, scaled by sigma.
        step = on*scale[..., None]*F.softplus(rho)*surprise*(self.eta_weight*trace+self.eta_node*self.node*5)
        moved = self.w+step
        self.w.copy_(torch.where(on > 0, moved*self.radius/moved.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12), self.w))
        lam = self.rates[:, :1, None]
        self.node.copy_(torch.where(on > 0, lam*self.node+(1-lam*lam).sqrt()*score, self.node))
        quiet = torch.einsum("nk,njk->nj", z.tanh(), m[:, 32:38]).tanh()
        self.predicted.copy_(features(torch.cat((x[:, 17:18], x[:, :17], quiet), 1))@self.critic)
        row = torch.cat((self.enabled.view(-1, 1), x[:, 17:18], x[:, :17], quiet, out["action"]-quiet), 1)[:N]
        self.record.index_copy_(0, self.index, row[None])
        # Mean linear gain of the four rule units over all acting input weights.
        own = torch.einsum("nij,nk->nijk", m, m[:, 25])
        own = own+torch.einsum("ijq,nqk->nijk", self.position.view(44, 4, 4), m[:, 28:32])
        own = own+torch.einsum("nij,nk->nijk", rho+2.2521685, m[:, 41])
        gate = 1-(own+z[:, None, None]).tanh().square()
        self.linear.index_copy_(0, self.index, gate[:N].mean((1, 2))[None])
        self.index.add_(1).remainder_(STEPS+8)
        return out


def features(state):
    base = torch.cat((state, torch.ones_like(state[:, :1])), 1)
    i, j = PAIRS
    return torch.cat((base, base.index_select(1, i)*base.index_select(1, j)), 1)


def fit_critic(record):
    """Fit on uninjected lives. Match the update scale of the running-average surprise."""
    now, after = record[:-1], record[1:]
    t = torch.arange(len(now), device="cuda")
    keep = ((t+1) % 149 != 0)[:, None] & (now[..., 0] > 0) & (after[..., 0] > 0)
    q, y = features(now[..., 1:25][keep].double()), after[..., 1][keep].double()
    scale = q.std(0).clamp_min(1e-9)
    q = q/scale
    fit = torch.linalg.solve(q.T@q+10*torch.eye(q.shape[1], device="cuda", dtype=q.dtype), q.T@y)
    return (fit/scale).float(), (y.std()/(y-q@fit).std()).float()


def explained(record):
    """Held-out share of reward variance from action noise beyond state and mean action."""
    now, after = record[:-1], record[1:]
    # Skip boundaries: the first call of each episode carries no reward.
    t = torch.arange(len(now), device="cuda")
    keep = ((t+1) % 149 != 0)[:, None] & (now[..., 0] > 0) & (after[..., 0] > 0)
    lane = torch.arange(N, device="cuda").expand_as(keep)[keep]
    a, y = now[keep].double(), after[..., 1][keep].double()
    base = torch.cat((a[:, 1:25], torch.ones_like(a[:, :1])), 1)
    i, j = torch.triu_indices(25, 25, device="cuda")
    base = torch.cat((base, base[:, i]*base[:, j]), 1)
    noise = a[:, 25:]
    extra = torch.cat((noise, noise.square(), (noise[:, :, None]*a[:, None, 2:25]).flatten(1)), 1)
    train = lane < N//2
    def r2(q):
        q = q/q[train].std(0).clamp_min(1e-9)
        gram = q[train].T@q[train]+10*torch.eye(q.shape[1], device="cuda", dtype=q.dtype)
        fit = torch.linalg.solve(gram, q[train].T@y[train])
        return 1-(y[~train]-q[~train]@fit).square().mean()/y[~train].var()
    low, high = r2(base).item(), r2(torch.cat((base, extra), 1)).item()
    return {"r2_state": round(low, 4), "r2_with_noise": round(high, 4),
            "noise_share_of_residual": round((high-low)/(1-low), 4)}


@torch.no_grad()
def main(run: Path, generation: int = 0, task: str = "HalfCheetah-v4", threads: int = 2, critic: bool = False):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    paths = {int(f.stem.split("_")[1]): f for f in run.glob("center_*.pt")}
    generation = generation or max(paths)
    saved = torch.load(paths[generation], weights_only=True)
    options = factory(Args(**saved["args"])).keywords
    runner = Lifetimes(len(ARMS)*N, 1, native=True, population=lambda n, **kw: Injected(n, **options, **kw))
    starts = np.random.default_rng(58).integers(2_000_000_000, 2_140_000_000, (5, N))
    with closing(make_mujoco_vector_env(task, len(ARMS)*N, num_threads=threads, max_episode_steps=1001, copy=False)) as env:
        go = lambda seeds: runner.run(env, saved["center"].expand(len(ARMS)*N, -1), np.tile(seeds, len(ARMS)), [148]*5)
        if critic:
            # Fit on different starts from those used to score the injection.
            go(starts+1)
            coef, gain = fit_critic(runner.pop.record[:STEPS])
            runner.pop.critic.copy_(coef)
            runner.pop.critic_gain.copy_(gain)
            runner.pop.use_critic.fill_(1)
            print("critic: reward std / residual std", round(gain.item(), 2))
        scores, ages = go(starts)
    s, p = scores.reshape(5, len(ARMS), N), runner.pop
    print(run.name, generation, task, "alive", round(float((ages == 148).mean()), 3))
    print("  no injection", s[:, 0].mean(1).round(1).tolist())
    for i, (kind, eta) in enumerate(ARMS):
        if i % 2:
            up, down = s[1:, i].mean(0), s[1:, i+1].mean(0)
            gap, base = up-down, up-s[1:, 0].mean(0)
            se = lambda v: v.std(ddof=1)/N**.5
            print(f"  {kind:6} eta {eta:<5} ep5 {s[-1, i].mean():7.1f}  vs none {base.mean():7.1f} ± {se(base):.1f}"
                  f"  vs reversed {gap.mean():7.1f} ± {se(gap):.1f}")
    # Terminal calls add one step per episode, so rows align only without falls.
    if (ages == 148).all():
        print("  reward", json.dumps(explained(p.record[:STEPS])))
    print("  rule unit linear gain (1 = unsaturated)", p.linear[:STEPS].mean((0, 1)).cpu().numpy().round(3).tolist())
    w0 = saved["center"][:176].view(44, 4)
    print("  birth: context norm per unit", w0[:25].norm(dim=0).cpu().numpy().round(2).tolist(),
          "credit weight", w0[42].cpu().numpy().round(3).tolist(), "mean readout", w0[38].cpu().numpy().round(3).tolist())


if __name__ == "__main__":
    tyro.cli(main)
