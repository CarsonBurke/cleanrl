"""Intervene on V34/V35 and their successors on identical unseen native starts.

Tie the four hidden columns only during action selection, preserving their
mean. In the action replay condition a peer supplies actions at the same
age. Other interventions affect only their own independent lane.
"""
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v32 import FusedPopulation
from cleanrl.weight_belief.evolved_writer_hc_v35 import LocalPopulation

N = 32
MODES = ("live", "erase", "no_reward", "peer_actions", "tie", "freeze", "no_local")


@torch.no_grad()
def evaluate(path):
    obj = torch.load(path, weights_only=True)
    version = obj["version"]
    opts = {k: obj["args"][k] for k in ("identity", "local_inputs") if k in obj["args"]}
    n = N*len(MODES)
    factory = FusedPopulation if version == 34 else LocalPopulation
    pop = factory(n, **opts)
    def group(name):
        j = MODES.index(name)
        return slice(j*N, (j+1)*N)

    def step(x):
        # Keep the writer's real internal state and real input, but override
        # the motor output for the tied control with the mean-column policy.
        s = group("tie")
        mean = pop.w[s].mean(2)
        inp = torch.cat((x[s, :17]*pop.units, pop.previous[s], x[s, 17:], torch.ones_like(x[s, :1])), 1)
        hidden = (inp*mean[:, :25]).sum(1, keepdim=True).tanh()
        motor = (4*hidden*mean[:, 25:]).tanh()
        action = pop.step(x)["action"]
        action[s].copy_(motor)
        return {"action": action}

    graph = RolloutStepGraph(step, 1, n, (18,), "cuda")
    pop.reset(obj["center"].expand(n, -1))
    pop.enabled[group("freeze")].zero_()
    if version != 34:
        pop.readout[group("no_local"), :4].zero_()
    inputs = np.empty((n, 18), np.float32)
    starts = np.random.default_rng(1).integers(2_140_000_000, 2_147_483_647, (5, N))
    returns = np.zeros((5, len(MODES), N))
    actions = np.empty((1000, N, 6), np.float32)
    body = np.empty((1000, N, 3), np.float32)
    controls = np.empty((n, 6), np.float32)
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=12,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        for ep, seeds in enumerate(starts):
            obs, _ = env.reset(seed=seeds.tolist()*len(MODES))
            pop.boundary()
            pop.w[group("erase")].copy_(pop.initial[group("erase")])
            inputs[:, :17], inputs[:, 17] = obs, 0
            for t in range(1000):
                controls[:] = graph.step(inputs)
                controls[group("peer_actions")] = np.roll(controls[:N], N//2, axis=0)
                if ep == 4:
                    actions[t] = controls[:N]
                obs, raw, term, trunc, _ = advance(controls)
                if term.any() or trunc.any() or not np.isfinite(raw).all():
                    raise RuntimeError("Invalid native trial")
                if ep == 4:
                    body[t] = obs[:N, [0, 1, 8]]  # z offset, torso pitch, forward velocity
                returns[ep] += raw.reshape(-1, N)
                inputs[:, :17], inputs[:, 17] = obs, raw
                inputs[group("no_reward"), 17] = 0
            graph.step(inputs)
    np.testing.assert_array_equal(returns[0, 0], returns[0, 1])
    if version == 34:
        np.testing.assert_array_equal(returns[:, 0], returns[:, -1])
    r = returns[-1]
    print(path.parent.name, "live", returns[:, 0].mean(1).round(1))
    for mode, values in zip(MODES, r, strict=True):
        diff = r[0]-values
        if mode == "peer_actions":
            diff = diff.reshape(2, -1).mean(0)
        print(mode, round(values.mean(), 1), "live-minus paired SE", round(diff.std(ddof=1)/len(diff)**.5, 1))
    a = actions[128:].astype(float)
    ac = a-a.mean(0)
    corr = np.array([np.corrcoef(ac[lag:].ravel(), ac[:-lag].ravel())[0,1] for lag in range(1, 33)])
    peaks = [i for i in range(1, 31) if corr[i-1] < corr[i] > corr[i+1]]
    print("lag peaks", [(i+1, round(corr[i], 3)) for i in peaks[:5]],
          "mean cost", round(.1*(a*a).sum(2).mean(), 3), "saturated", round((abs(a)>.99).mean(), 3),
          "effector spread", round(a.std(2).mean(), 3))
    print("body z offset, pitch, speed", body[128:].mean((0,1)).round(2),
          "inverted", round(float((np.cos(body[128:,:,1]) < 0).mean()), 3))
    np.savez(path.parent / f"behavior_{obj['generation']}.npz", returns=returns, starts=starts,
             modes=MODES, actions=actions, body=body, autocorrelation=corr)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for p in sys.argv[1:]:
        evaluate(Path(p))
