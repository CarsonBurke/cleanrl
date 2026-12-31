"""How wrong is a critic, how wrong do its heads say it is, and does its lived leftover show it?  Measurement only.

usage: critic_error.py CHECKPOINT
Truth: 512 visited states, 2 acts each drawn from the policy, 16 runs per act (400 steps, critic's tail added).  Mean squares of the error come from
products of two halves of the runs, so run-to-run noise cancels.  level: Q(s, a).  choice: Q(s, a) - Q(s, a'), all that can steer an actor.
leftover = reward + gamma V(s') - Q(s, a), V averaged over next acts.  The body has no chance in it, so a right critic leaves 0 at every row.
Guess: heads' spread is under a third of the true level error, and of the choice error; leftovers are alike from one step to the next (above .3).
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
S, C, H, THREADS = 512, 16, 400, 4
norm = lambda raw, who: ((raw - ck["obs_means"][who]) / ck["obs_scales"][who]).clamp(-10, 10)
draw = lambda a, b, shape=(): 2 * Beta(a, b).sample(shape).clamp(1e-6, 1 - 1e-6) - 1
raw_all, who_all = ck["raw_observations"].float(), ck["env_ids"].flatten().long()


def heads(obs, actions):
    _, *terms = precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, obs, dtype=torch.float32)
    return eval_heads_from_terms(agent.fixed_encoder, agent.critic, actions, *terms, state_dim=17, zs_dim=args.zs_dim, dtype=torch.float32)


name = f"{ck['global_step'] / 1e6:.2f}M"
pick = torch.randperm(len(raw_all), device="cuda")[:S]
N = S * 2 * C
who = who_all[pick].repeat(2 * C)
state = np.concatenate((np.zeros((N, 1)), raw_all[pick].repeat(2 * C, 1).double().cpu().numpy()), 1)
data, shards = [mujoco.MjData(model) for _ in range(THREADS)], np.array_split(np.arange(N), THREADS)
warm, ret, dt = np.zeros((N, model.nv)), np.zeros(N), 5 * model.opt.timestep
W = 2 * S  # the first run of each act is read by the critic all along


def go(i, ctrl):
    k = shards[i]
    out, _ = rollout.rollout(model, data[i], state[k], np.repeat(ctrl[k, None], 5, 1), initial_time=np.zeros((len(k), 1)), initial_warmstart=warm[k])
    return k, out[:, -1]


Qs, Vs, Rs = [], [], []
with ThreadPoolExecutor(THREADS) as pool:
    for t in range(H):
        obs = norm(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), who)
        a, b = agent.policy(obs)
        act = draw(a, b)
        if t == 0:
            act = act[:W].repeat(C, 1)
            q0 = heads(obs[:W], act[None, :W])[0].double()
        Qs.append(heads(obs[:W], act[None, :W])[0].mean(-1))
        Vs.append(heads(obs[:W], draw(a[:W], b[:W], (32,))).mean((0, 2)))
        u, before = act.double().cpu().numpy(), state[:, 0].copy()
        for k, out in pool.map(go, range(THREADS), [u] * THREADS):
            state[k] = out
        rew = (state[:, 0] - before) / dt - .1 * np.square(u).sum(1)
        ret += args.gamma ** t * rew
        Rs.append(torch.as_tensor(rew[:W], device="cuda", dtype=torch.float32))
obs = norm(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), who)
a, b = agent.policy(obs)
end = torch.cat([heads(o, draw(x, y, (8,))).mean((0, 2)) for o, x, y in zip(obs.split(2048), a.split(2048), b.split(2048))])
G = (torch.as_tensor(ret, device="cuda") + args.gamma ** H * end.double()).view(C, 2, S)
q = q0.view(2, S, -1)
e1, e2 = (q.mean(-1) - G[k::2].mean(0) for k in (0, 1))
root = lambda x: x.mean().clamp_min(0).sqrt().item()
bias = ((e1 + e2) / 2).mean().item()
c1, c2, cq = e1[0] - e1[1], e2[0] - e2[1], q[0] - q[1]
g1, g2 = (G[k::2].mean(0)[0] - G[k::2].mean(0)[1] for k in (0, 1))
print(f"{name} level: true return {G.mean():.0f}, bias {bias:+.1f}, error {root(e1 * e2):.1f}, heads' spread {root(q.var(-1)):.1f}")
print(f"{name} choice: true size {root(g1 * g2):.1f}, critic's size {root(cq.mean(-1).square()):.1f}, error {root(c1 * c2):.1f}, heads' spread {root(cq.var(-1)):.1f}, "
      f"corr critic-truth (noisy truth) {torch.corrcoef(torch.stack((cq.mean(-1), (g1 + g2) / 2)))[0, 1]:.2f}, truth with its own other half {torch.corrcoef(torch.stack((g1, g2)))[0, 1]:.2f}")
Q, V, R = torch.stack(Qs), torch.stack(Vs), torch.stack(Rs)
d = (R + args.gamma * torch.cat((V[1:], end[None, :W].float())) - Q).double()
z = d - d.mean()
print(f"{name} leftover: mean {d.mean():+.2f} (reward a step {R.mean():.1f}), size {root(d.square()):.2f}; alike after 1, 5, 20 steps: "
      + " ".join(f"{((z[k:] * z[:-k]).mean() / z.square().mean()).item():.2f}" for k in (1, 5, 20)))
