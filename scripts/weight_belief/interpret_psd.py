"""Paired native interventions and single-draw sensitivity of V43."""
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v35 import LocalPopulation
from cleanrl.weight_belief.evolved_writer_hc_v43 import PowerPopulation

N = 32
MODES = ("live", "erase", "swap", "skip_draw", "peer_spread", "no_reward", "no_reward_head",
         "freeze", "no_local", "fresh_draws")


def group(mode):
    i = MODES.index(mode)
    return slice(i*N, (i+1)*N)


def paired(d, paired_lanes=False):
    if paired_lanes:
        d = d.reshape(2, -1).mean(0)
    return np.round([d.mean(), d.std(ddof=1)/np.sqrt(len(d))], 2)


def pulse(genome, w, center, actions, x, keys):
    # Omit just one sampled deviation. Replay identical future observations,
    # rewards and random streams, letting each branch feed back its own actions.
    t = torch.arange(0, 936, 11, device=w.device)
    k = len(t)*N
    pop = PowerPopulation(2*k, native=True)
    pop.reset(genome.expand(2*k, -1))
    pop.w.copy_(torch.cat([w[t], center[t]]).reshape_as(pop.w))
    pop.previous.copy_(actions[t].reshape(k, -1).repeat(2, 1))
    pop.counter.copy_((keys + ((4004+t[:, None]+1) << 24)).flatten().repeat(2))
    for lag in range(1, 65):
        inp = x[t+lag].reshape(k, 18).repeat(2, 1)
        act = pop.step(inp)["action"]
        if lag in (1, 2, 4, 8, 16, 32, 64):
            torch.testing.assert_close(act[:k], actions[t+lag].reshape(k, 6), rtol=0, atol=0)
            diff = (act[:k]-act[k:]).square().mean(1).sqrt()
            print("omit one draw, lag", lag, "action RMS mean, median, p95",
                  np.round([diff.mean().item(), diff.median().item(), diff.quantile(.95).item()], 5))


@torch.no_grad()
def evaluate(path):
    obj = torch.load(path, weights_only=True)
    assert obj["version"] == 43 and obj["args"]["initial_cosine"] == .995
    genome = obj["center"]
    n = N*len(MODES)
    p = PowerPopulation(n, native=True)
    # Keep the last complete episode on device.
    w = p.w.new_empty(1001, N, 31, 4)
    center = torch.empty_like(w)
    terms = p.w.new_empty(1001, N, 5)
    idx = torch.zeros(1, device=p.w.device, dtype=torch.long)
    enabled = p.enabled.clone()
    enabled[group("skip_draw")].zero_()
    enabled[group("freeze")].zero_()

    def step(x):
        a = LocalPopulation.step(p, x)["action"]
        center.index_copy_(0, idx, p.w[:N].unsqueeze(0))
        h = p.head[:N]
        parts = torch.stack(((x[:N, :17]*p.units*h[:, :17]).sum(1),
                             (a[:N]*h[:, 17:23]).sum(1), x[:N, 17]*h[:, 23],
                             h[:, 24], (p.w[:N].flatten(1)*h[:, 25:]).sum(1)), 1)
        terms.index_copy_(0, idx, parts.unsqueeze(0))
        p.head[group("peer_spread"), 24].copy_(parts.sum(1).roll(N//2))
        p.sample(n*128, x, p.w, a, p.head, p.radius, enabled, p.counter, p.spread, block_size=128)
        w.index_copy_(0, idx, p.w[:N].unsqueeze(0))
        idx.add_(1).remainder_(1001)
        return {"action": a}

    graph = RolloutStepGraph(step, 1001, n, (18,), "cuda")
    p.reset(genome.expand(n, -1))
    idx.zero_()
    rng = np.random.default_rng(1)
    starts = rng.integers(2_140_000_000, 2_147_483_647, (5, N))
    keys = torch.as_tensor(rng.bit_generator.random_raw(2*N).view(np.int64), device=w.device)
    p.counter.copy_(keys[:N].repeat(len(MODES)))
    p.counter[group("fresh_draws")].copy_(keys[N:])
    p.enabled[group("freeze")].zero_()
    p.head[group("peer_spread")].zero_()
    p.head[group("no_reward_head"), 23].zero_()
    p.readout[group("no_local"), :4].zero_()
    inputs = np.empty((n, 18), np.float32)
    returns = np.zeros((5, len(MODES), N))
    actions = np.empty((1001, N, 6), np.float32)
    noise = []
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=12,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        for ep, seeds in enumerate(starts):
            obs, _ = env.reset(seed=seeds.tolist()*len(MODES))
            p.boundary()
            p.w[group("erase")].copy_(p.initial[:N])
            p.w[group("swap")].copy_(p.w[:N].roll(N//2, 0))
            inputs[:, :17], inputs[:, 17] = obs, 0
            for t in range(1001):
                controls = graph.step(inputs)
                actions[t] = controls[:N]
                if t == 1000:
                    break
                obs, raw, term, trunc, _ = advance(controls)
                if term.any() or trunc.any() or not np.isfinite(raw).all():
                    raise RuntimeError("Invalid native trial")
                returns[ep] += raw.reshape(-1, N)
                inputs[:, :17], inputs[:, 17] = obs, raw
                inputs[group("no_reward"), 17] = 0
            noise.append((2*torch.sigmoid(-terms.sum(-1)-np.log(199))).mean().sqrt().item())
    np.testing.assert_array_equal(returns[0, 0], returns[0, 1])
    np.testing.assert_array_equal(returns[0, 0], returns[0, 2])
    print(path, "live", returns[:, 0].mean(1).round(1), "spread", np.round(noise, 4))
    for j, mode in enumerate(MODES):
        d = returns[:, 0]-returns[:, j]
        print(mode, "ep5", round(returns[-1, j].mean(), 1), "live minus mean and SE, ep2-5",
              paired(d[1:].mean(0), mode in ("swap", "peer_spread")), "ep5",
              paired(d[-1], mode in ("swap", "peer_spread")))
    print("independent draw ep5 absolute difference", abs(returns[-1, 0]-returns[-1, -1]).mean())
    x = graph.observations[:, :N].contiguous()
    act = torch.as_tensor(actions, device=w.device)
    pulse(genome, w, center, act, x, keys[:N])
    rad = p.radius[0].item()
    chord = (w-center).flatten(2).norm(dim=2)/rad
    proposal = (center[1:]-w[:-1]).flatten(2).norm(dim=2)/rad
    print("radius", rad, "reward coefficient", p.head[0, 23].item())
    print("obs action reward bias W mean/std", terms.mean((0, 1)).cpu().numpy(), terms.std((0, 1)).cpu().numpy())
    print("noise and proposal chord percentiles", np.percentile(chord.cpu(), [50,90,99,100]),
          np.percentile(proposal.cpu(), [50,90,99,100]))
    print("noise by age", [round(chord[a:b].square().mean().sqrt().item(), 5)
                           for a,b in ((0,10),(10,100),(100,1000),(1000,1001))])
    ac = actions[128:1000] - actions[128:1000].mean(0)
    corr = np.array([np.corrcoef(ac[:-i].ravel(), ac[i:].ravel())[0, 1] for i in range(1, 65)])
    print("action lag peaks", [(i+1, round(corr[i], 3)) for i in range(1, 63) if corr[i-1]<corr[i]>corr[i+1]][:6])
    np.savez(path.parent/f"psd_probe_{obj['generation']}.npz", returns=returns, modes=MODES, starts=starts,
             actions=actions, terms=terms.cpu().numpy(), chord=chord.cpu().numpy(), proposal=proposal.cpu().numpy(),
             inputs=x.cpu().numpy())


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for filename in sys.argv[1:]:
        evaluate(Path(filename))
