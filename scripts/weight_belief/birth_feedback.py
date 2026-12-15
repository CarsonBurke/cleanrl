"""Delay reward without changing fitness, and transplant between persistent motor settings."""
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v45 import SelfPopulation

N = 64
LAGS = (0,1,2,3,4,5,6)
MODES = [f"lag_{d}" for d in LAGS]+["live","erase","same","different","donor_a","donor_b"]


def group(name):
    i = MODES.index(name)
    return slice(i*N,(i+1)*N)


@torch.no_grad()
def evaluate(path):
    obj = torch.load(path,weights_only=True)
    assert obj["args"]["birth_rule"]
    n = len(MODES)*N
    pop = SelfPopulation(n,native=True,birth_rule=True)
    graph = RolloutStepGraph(pop.step,1,n,(18,),"cuda")
    pop.reset(obj["center"].expand(n,-1))
    rng = np.random.default_rng([1,45,8])
    settings = rng.uniform(.5,1,(2,N,6)).astype(np.float32)
    gains = np.ones((n,6),np.float32)
    gains[group("live").start:] = np.tile(settings[0],(6,1))
    gains[group("donor_b")] = settings[1]
    seeds = rng.integers(2_140_000_000,2_147_483_647,(5,2,N))
    keys = torch.as_tensor(rng.bit_generator.random_raw(2*N).view(np.int64),device=pop.w.device)
    pop.counter.copy_(keys[:N].repeat(len(MODES)))
    pop.counter[-2*N:].copy_(keys[N:].repeat(2))
    returns = np.zeros((5,len(MODES),N))
    early = np.zeros_like(returns)
    inputs = np.empty((n,18),np.float32)
    with closing(make_mujoco_vector_env("HalfCheetah-v4",n,num_threads=12,max_episode_steps=1001,copy=False)) as env:
        advance = make_rollout_step(env)
        for ep,(target,donor) in enumerate(seeds):
            obs,_ = env.reset(seed=target.tolist()*(len(MODES)-2)+donor.tolist()*2)
            pop.boundary()
            pop.w[group("erase")].copy_(pop.initial[:N])
            pop.w[group("same")].copy_(pop.w[group("donor_a")])
            pop.w[group("different")].copy_(pop.w[group("donor_b")])
            inputs[:,:17],inputs[:,17] = obs,0
            ring = np.zeros((7,len(LAGS),N),np.float32)
            for t in range(1000):
                command = graph.step(inputs)
                applied = command*gains
                obs,r,term,trunc,_ = advance(applied)
                assert np.isfinite(r).all() and not term.any() and not trunc.any()
                # Preserve control cost of the command on weakened actuators.
                r = r+.1*(np.square(applied).sum(1)-np.square(command).sum(1))
                returns[ep] += r.reshape(-1,N)
                if t<50:
                    early[ep] += r.reshape(-1,N)
                inputs[:,:17],inputs[:,17] = obs,r
                ring[t%7] = r[:len(LAGS)*N].reshape(-1,N)
                if t>=30:
                    for j in LAGS[1:]:
                        inputs[j*N:(j+1)*N,17] = ring[(t-j)%7,j]
            graph.step(inputs)
    for name in ("erase","same","different"):
        np.testing.assert_array_equal(returns[0,group("live").start//N],returns[0,MODES.index(name)])
    for i,m in enumerate(MODES):
        print(m, returns[:,i].mean(1).round(1))
    for a,b in [("same","different"),("live","erase"),("lag_3","lag_2"),("lag_3","lag_4"),("lag_6","lag_5")]:
        for data in (returns,early):
            d = (data[1:,MODES.index(a)]-data[1:,MODES.index(b)]).mean(0)
            print(a,b,"full" if data is returns else "first50",round(d.mean(),1),round(d.std(ddof=1)/N**.5,1))
    np.savez(path.parent/f"birth_feedback_{obj['generation']}.npz",returns=returns,early=early,
             modes=MODES,settings=settings,seeds=seeds)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    evaluate(Path(sys.argv[1]))
