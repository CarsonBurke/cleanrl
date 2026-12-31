"""Are the few states where the act matters near-falls, and does anything lived mark them beforehand?  Measurement only.

usage: cliffs.py CHECKPOINT
1,024 visited states, 32 runs each of 200 steps under the policy.  A state's stake = spread of return over its runs (all runs differ only by drawn acts).
collapse = a run whose last 50 steps earn under half the median run's pay.  Marks read before the runs: heads' spread, action spread, and the stake of
the 8 most similar other states (what experience of similar places would tell).  Rank correlations with the stake; half-to-half is the ceiling.
Guess: top 5% of states hold over 40% of squared stake; over half of their runs' worst tenth are collapses; similar states mark it (over .3), heads do not (under .15).
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from mujoco import rollout
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import FastEnsAgent, eval_heads_from_terms, precompute_ensemble_state_terms
from cleanrl.shared.runtime import configure_runtime

configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
torch.manual_seed(1)
torch.cuda.set_per_process_memory_fraction(.12)  # the card is shared
torch.set_grad_enabled(False)
ck = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
args = SimpleNamespace(**ck["args"])
envs = make_training_env(args, "concentration_truth")
agent = FastEnsAgent(envs, args).cuda()
agent.load_state_dict(ck["agent"])
model = envs._bases[0].model
S, C, H, THREADS = 1024, 32, 200, 4
norm = lambda raw, who: ((raw - ck["obs_means"][who]) / ck["obs_scales"][who]).clamp(-10, 10)
draw = lambda a, b, shape=(): 2 * Beta(a, b).sample(shape).clamp(1e-6, 1 - 1e-6) - 1
raw_all, who_all = ck["raw_observations"].float(), ck["env_ids"].flatten().long()


def heads(obs, actions):
    _, *terms = precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, obs, dtype=torch.float32)
    return eval_heads_from_terms(agent.fixed_encoder, agent.critic, actions, *terms, state_dim=17, zs_dim=args.zs_dim, dtype=torch.float32)


name = f"{ck['global_step'] / 1e6:.2f}M"
pick = torch.randperm(len(raw_all), device="cuda")[:S]
N = S * C
who = who_all[pick].repeat(C)
state = np.concatenate((np.zeros((N, 1)), raw_all[pick].repeat(C, 1).double().cpu().numpy()), 1)
data, shards = [mujoco.MjData(model) for _ in range(THREADS)], np.array_split(np.arange(N), THREADS)
warm, ret, dt = np.zeros((N, model.nv)), np.zeros(N), 5 * model.opt.timestep
W = 2 * S  # the first run of each act is read by the critic all along


def go(i, ctrl):
    k = shards[i]
    out, _ = rollout.rollout(model, data[i], state[k], np.repeat(ctrl[k, None], 5, 1), initial_time=np.zeros((len(k), 1)), initial_warmstart=warm[k])
    return k, out[:, -1]


late = np.zeros(N)
with ThreadPoolExecutor(THREADS) as pool:
    for t in range(H):
        obs = norm(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), who)
        a, b = agent.policy(obs)
        act = draw(a, b)
        if t == 0:
            x0 = obs[:S].double()
            spread = heads(x0.float(), draw(a[:S], b[:S], (16,))).mean(0).std(-1).double()
            loose = 1 / (a + b)[:S].mean(-1).double()
        u, before = act.double().cpu().numpy(), state[:, 0].copy()
        for k, out in pool.map(go, range(THREADS), [u] * THREADS):
            state[k] = out
        rew = (state[:, 0] - before) / dt - .1 * np.square(u).sum(1)
        ret += args.gamma ** t * rew
        late += rew * (t >= H - 50)
G, late = (torch.as_tensor(v, device="cuda").view(C, S) for v in (ret, late))
stake, s1, s2 = G.var(0), G[::2].var(0), G[1::2].var(0)
fell = late < .5 * late.median()
order = stake.argsort(descending=True)
top = order[:S // 20]
rank = lambda v: v.argsort().argsort().double()
rc = lambda u, v: torch.corrcoef(torch.stack((rank(u), rank(v))))[0, 1].item()
d = torch.cdist(x0, x0).fill_diagonal_(1e9)
near = stake[d.topk(8, largest=False).indices].mean(1)
worst = G <= G.quantile(.1, 0)
print(f"{name} return {G.mean():.0f}; stake (sd) median {stake.sqrt().median():.1f}, top 5% of states {stake[top].sqrt().median():.1f}; share of squared stake in top 1/5/20%: "
      + " ".join(f"{(stake[order[:S * p // 100]].sum() / stake.sum()):.2f}" for p in (1, 5, 20)))
print(f"{name} runs that collapse: all states {fell.double().mean():.3f}, top 5% {fell[:, top].double().mean():.3f}; of the worst tenth of runs there {fell[:, top][worst[:, top]].double().mean():.2f}; "
      f"share of squared stake left when collapsed runs are dropped {(torch.where(fell, torch.nan, G).nanmean(0) - torch.where(fell, torch.nan, G)).square().nanmean(0).nanmean() / stake.mean():.2f}")
print(f"{name} rank corr with stake: other half of the runs {rc(s1, s2):.2f}; similar states {rc(near, stake):.2f}; heads' spread {rc(spread, stake):.2f}; action spread {rc(loose, stake):.2f}")
hit = lambda m: (stake[m.argsort(descending=True)[:S // 20]].sum() / stake.sum()).item()
print(f"{name} squared stake caught by flagging 5% of states by: chance .05, similar states {hit(near):.2f}, heads {hit(spread):.2f}, action spread {hit(loose):.2f}, half the runs judged on the other {(s2[s1.argsort(descending=True)[:S // 20]].sum() / s2.sum()):.2f}")
