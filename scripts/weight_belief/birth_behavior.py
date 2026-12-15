"""V45 birth-rule interventions on matched native starts, with independent draw streams per pair."""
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
MODES = ("live","erase","swap","peer_w","peer_a","static","freeze_after_one","zero_reward",
         "no_reward_row","no_local","no_obs_rows","reward_from_peer","warm_start")


def group(name):
    k = MODES.index(name)
    return slice(k*N,(k+1)*N)


@torch.no_grad()
def evaluate(path):
    state = torch.load(path, weights_only=True)
    assert state["args"]["birth_rule"]
    n = len(MODES)*N
    p = SelfPopulation(n, birth_rule=True, native=True)
    step_id = torch.zeros(1, device=p.w.device, dtype=torch.long)
    log = p.w.new_empty(5005,N,6)
    # Short weight traces around the beginning of each episode.
    sample = p.w.new_empty(5,129,N,160)
    def step(x):
        old = p.w[:N].clone()
        action = p.step(x)["action"]
        p.w[group("peer_w")].copy_(p.w[:N].roll(N//2,0))
        warm = group("warm_start")
        # First 128 updates of a peer in episode one, then resume on-policy.
        p.w[warm].copy_(torch.where(step_id<128, p.w[:N].roll(N//2,0), p.w[warm]))
        u = p.w[:N].flatten(1)/p.radius[:N].flatten()[:,None].clamp_min(1e-12)
        dist = (p.w[:N]-old).flatten(1).norm(dim=1)/p.radius[:N].flatten().clamp_min(1e-12)
        stats = torch.stack((dist, u.sum(1).square()/160, (u*u.roll(N//2,0)).sum(1),
                             x[:N,17], x[:N,8], action[:N].square().mean(1)),1)
        log.index_copy_(0,step_id,stats.unsqueeze(0))
        pos = (step_id//1001)*129+(step_id%1001).clamp_max(128)
        sample.view(-1,N,160).index_copy_(0,pos,u.unsqueeze(0))
        step_id.add_(1).remainder_(5005)
        return {"action":action}

    graph = RolloutStepGraph(step,1,n,(18,),"cuda")
    p.reset(state["center"].expand(n,-1))
    step_id.zero_()
    rng = np.random.default_rng([1,45,7])
    seeds = rng.integers(2_140_000_000,2_147_483_647,(5,N))
    keys = torch.as_tensor(rng.bit_generator.random_raw(N).view(np.int64),device=p.w.device)
    p.counter.copy_(keys.repeat(len(MODES)))
    p.enabled[group("static")].zero_()
    # initial is used only for the rule after reset. Live motor inputs
    # and local query source activations are left untouched.
    p.initial[group("no_reward_row"),23].zero_()
    p.initial[group("no_obs_rows"),:17].zero_()
    p.initial[group("no_local"),25:28].zero_()
    inputs = np.empty((n,18),np.float32)
    actions = np.empty((5,1000,N,6),np.float32)
    returns = np.zeros((5,len(MODES),N))
    with closing(make_mujoco_vector_env("HalfCheetah-v4",n,num_threads=12,max_episode_steps=1001,copy=False)) as env:
        advance = make_rollout_step(env)
        for ep, starts in enumerate(seeds):
            obs,_ = env.reset(seed=starts.tolist()*len(MODES))
            p.boundary()
            p.w[group("erase")].copy_(p.initial[:N])
            p.w[group("swap")].copy_(p.w[:N].roll(N//2,0))
            if ep:
                p.enabled[group("freeze_after_one")].zero_()
            inputs[:,:17],inputs[:,17] = obs,0
            for t in range(1000):
                a = graph.step(inputs)
                actions[ep,t] = a[:N]
                a[group("peer_a")] = np.roll(a[:N],N//2,axis=0)
                obs,r,term,trunc,_ = advance(a)
                assert np.isfinite(r).all() and not term.any() and not trunc.any()
                returns[ep] += r.reshape(-1,N)
                inputs[:,:17],inputs[:,17] = obs,r
                inputs[group("zero_reward"),17] = 0
                inputs[group("reward_from_peer"),17] = np.roll(r[:N],N//2)
            graph.step(inputs)
    for m in ("erase","swap","freeze_after_one"):
        np.testing.assert_array_equal(returns[0,0],returns[0,MODES.index(m)])
    print(path.name)
    for j, mode in enumerate(MODES):
        d = (returns[1:,0]-returns[1:,j]).mean(0)
        d = d.reshape(2,-1).mean(0)
        print(mode, returns[:,j].mean(1).round(1), "live minus ep2-5",round(d.mean(),1),round(d.std(ddof=1)/len(d)**.5,1))
    trace = log.cpu().numpy().reshape(5,1001,N,6)
    print("step,uniform,peer cosine,reward,velocity,action power",trace.mean((1,2)).round(4))
    np.savez(path.parent/f"birth_probe_{state['generation']}.npz",modes=MODES,starts=seeds,returns=returns,
             trace=trace,actions=actions,weights=sample.cpu().numpy())


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    for filename in sys.argv[1:]:
        evaluate(Path(filename))
