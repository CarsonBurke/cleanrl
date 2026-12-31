"""Are the critic's per-state peaks real?  Measurement only.

usage: peak_truth.py CHECKPOINT
At every state of the simulated run each action's mean moves the way the critic says is uphill (sign of g1 from concentration_truth.py, re-read at
each state), by a set number of the policy's own sds; concentration kept.  `agreed` moves only actions where all eight heads agree on the way.
Real peaks: uphill raises true return, downhill lowers it.  Critic error: both lower it alike.
Guess: uphill by half an sd helps at .5M and hurts by 7.5M; `agreed` does better than all.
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
MOVES = ((0, 0), (0, 0), (.25, 0), (.5, 0), (1, 0), (-.5, 0), (.5, 1), (-.5, 1))
S, H, D, THREADS = 512, 400, 48, 4
norm = lambda raw, who: ((raw - ck["obs_means"][who]) / ck["obs_scales"][who]).clamp(-10, 10)
draw = lambda a, b, shape=(): 2 * Beta(a, b).sample(shape).clamp(1e-6, 1 - 1e-6) - 1
raw_all, who_all = ck["raw_observations"].float(), ck["env_ids"].flatten().long()


def heads(obs, actions):
    _, *terms = precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, obs, dtype=torch.float32)
    return eval_heads_from_terms(agent.fixed_encoder, agent.critic, actions, *terms, state_dim=17, zs_dim=args.zs_dim, dtype=torch.float32)


name = f"{ck['global_step'] / 1e6:.2f}M"


def uphill(obs, a, b):
    mean, sd = 2 * a / (a + b) - 1, 2 * (a * b / ((a + b).square() * (a + b + 1))).sqrt()
    act = draw(a, b, (D,))
    z = (act - mean) / sd
    X = torch.cat((torch.ones_like(z[..., :1]), z, z.square() - 1), -1).transpose(0, 1)
    q = torch.cat([heads(o, u) for o, u in zip(obs.split(512), act.split(512, 1))], 1).transpose(0, 1).float()
    g = torch.linalg.solve(X.mT @ X, X.mT @ q)[:, 1:7]
    return mean, sd, g.mean(-1).sign(), g.sign().sum(-1).abs() == g.shape[-1]


pick = torch.randperm(len(raw_all), device="cuda")[:S]
R = len(MOVES)
N, who = R * S, who_all[pick].repeat(R)
c, only = (torch.tensor([m[j] for m in MOVES], device="cuda", dtype=torch.float32).repeat_interleave(S)[:, None] for j in (0, 1))
state = np.concatenate((np.zeros((N, 1)), raw_all[pick].repeat(R, 1).double().cpu().numpy()), 1)
data, shards = [mujoco.MjData(model) for _ in range(THREADS)], np.array_split(np.arange(N), THREADS)
warm, ret, dt = np.zeros((N, model.nv)), np.zeros(N), 5 * model.opt.timestep


def go(i, ctrl):
    k = shards[i]
    out, _ = rollout.rollout(model, data[i], state[k], np.repeat(ctrl[k, None], 5, 1), initial_time=np.zeros((len(k), 1)), initial_warmstart=warm[k])
    return k, out[:, -1]


with ThreadPoolExecutor(THREADS) as pool:
    for t in range(H):
        obs = norm(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), who)
        a, b = agent.policy(obs)
        mean, sd, way, sure = uphill(obs, a, b)
        mean = (mean + c * sd * way * torch.where(only > 0, sure.float(), 1.0)).clamp(-.999, .999)
        k = a + b
        act = draw((mean + 1) / 2 * k, (1 - mean) / 2 * k).double().cpu().numpy()
        before = state[:, 0].copy()
        for k, out in pool.map(go, range(THREADS), [act] * THREADS):
            state[k] = out
        ret += args.gamma ** t * ((state[:, 0] - before) / dt - .1 * np.square(act).sum(1))
ret = ret.reshape(R, S)
ref = ret[:2].mean(0)
print(f"{name} return {ref.mean():.0f}; " + ", ".join(f"{m:+g} sd{' agreed' if o else ''}: {(r - ref).mean():+.1f} +-{(r - ref).std() / S ** .5:.1f}"
                                                for (m, o), r in zip(MOVES[2:], ret[2:])) + f"; same again {(ret[0] - ret[1]).mean():+.1f}")
