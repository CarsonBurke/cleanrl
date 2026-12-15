"""Replace ongoing writes after 150 commands with the agent's own preceding gait."""
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v45 import SelfPopulation


@torch.no_grad()
def evaluate(path):
    modes = ("live","hold","cycle2","cycle3","cycle4","cycle6","motor3","action3")
    lanes = 64
    n = lanes*len(modes)
    obj = torch.load(path,weights_only=True)
    assert obj["args"]["birth_rule"]
    p = SelfPopulation(n,native=True,birth_rule=True)
    history = p.w.new_zeros(6,lanes,40,4)
    cmd = p.w.new_zeros(6,lanes,6)
    t = torch.zeros(1,dtype=torch.long,device=p.w.device)

    def step(x):
        # Save the matrix that actually produced each command, before updating.
        old = p.w[:lanes].clone()
        live = t<150
        slot = t%6
        history.index_copy_(0,slot,torch.where(live,old[None],history.index_select(0,slot)))
        rows = p.w.view(len(modes),lanes,40,4)
        for j,period in enumerate((1,2,3,4,6,3),1):
            # At t=150 replay t=150-period. No future observations are read.
            k = (150-period+(t-150)%period)%6
            replay = history.index_select(0,k)[0]
            sel = slice(32,38) if j==6 else slice(None)
            target = rows[j,:,sel]
            target.copy_(torch.where(live,target,replay[:,sel]))
        a = p.step(x)["action"]
        cmd.index_copy_(0,slot,torch.where(live,a[:lanes][None],cmd.index_select(0,slot)))
        a[-lanes:].copy_(torch.where(live,a[-lanes:],cmd.index_select(0,3+t%3)[0]))
        t.add_(1).remainder_(1001)
        return {"action":a}

    graph = RolloutStepGraph(step,1,n,(18,),"cuda")
    p.reset(obj["center"].expand(n,-1))
    rng = np.random.default_rng([1,45,9])
    keys = torch.as_tensor(rng.bit_generator.random_raw(lanes).view(np.int64),device=p.w.device)
    p.counter.copy_(keys.repeat(len(modes)))
    starts = rng.integers(2_140_000_000,2_147_483_647,(5,lanes))
    inputs = np.empty((n,18),np.float32)
    scores = np.zeros((5,len(modes),lanes))
    t.zero_()
    with closing(make_mujoco_vector_env("HalfCheetah-v4",n,num_threads=12,max_episode_steps=1001,copy=False)) as env:
        advance = make_rollout_step(env)
        for ep,seeds in enumerate(starts):
            obs,_ = env.reset(seed=seeds.tolist()*len(modes))
            p.boundary()
            # Equalize all branches from the live prefix on each episode.
            p.w.view(-1,lanes,40,4)[1:].copy_(p.w[:lanes].clone())
            inputs[:,:17],inputs[:,17] = obs,0
            for i in range(1000):
                a = graph.step(inputs)
                if i == 149:
                    assert np.all(a.reshape(-1,lanes,6)==a[:lanes])
                obs,r,term,trunc,_ = advance(a)
                assert np.isfinite(r).all() and not term.any() and not trunc.any()
                if i>=150:
                    scores[ep] += r.reshape(-1,lanes)
                inputs[:,:17],inputs[:,17] = obs,r
            graph.step(inputs)
    for j,name in enumerate(modes):
        d = (scores[:,0]-scores[:,j]).mean(0)
        print(name, "post150 return",round(scores[:,j].mean(),1),"live minus",round(d.mean(),1),
              "SE",round(d.std(ddof=1)/np.sqrt(lanes),1))
    np.savez(path.parent/f"birth_cycle_{obj['generation']}.npz",scores=scores,modes=modes,starts=starts)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    evaluate(Path(sys.argv[1]))
