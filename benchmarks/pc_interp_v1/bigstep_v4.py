"""Do larger steps along pc_v4's credit raise the episode return?  bigstep_v4.py TAG CHECKPOINT.pt SEED

Undiscounted 1000-step returns of the mean policy from simulator resets, the same resets for every candidate.
"""
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch

from cleanrl.perceptron_critic import ppo_continuous_action_perceptron_critic_v4 as pc
from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
from cleanrl.shared.runtime import configure_runtime

configure_runtime(cudnn_deterministic=False, matmul_precision="highest", allow_tf32=False)
MODEL = gym.make("HalfCheetah-v4").unwrapped.model
GAMMA, T, N, H = 0.99, 500, 1536, 64
tag, path, seed = sys.argv[1:]
torch.manual_seed(int(seed))
s = torch.load(path, map_location="cuda", weights_only=False)
actor = pc.PerceptronActor(17, 6).cuda()
actor.load_state_dict(s["actor"])
critic = pc.PlainPerceptronCritic(17, 134).cuda()
critic.load_state_dict(s["critic"])
for p in (*actor.parameters(), *critic.parameters()):
    p.requires_grad_(False)
mean, std = (torch.as_tensor(s[k], device="cuda").float() for k in ("obs_mean", "obs_std"))
mus, sigma, SL = [m.detach() for m in actor.mus], actor.sigma.detach(), actor.layer_slices
norm = lambda r: ((r - mean) / std).clamp(-10, 10)  # noqa: E731
aug = lambda h: torch.cat([h, torch.ones_like(h[..., :1])], -1)  # noqa: E731


def forward(W, raw):
    h, us = norm(raw), []
    for w in W:
        us.append(torch.bmm(w, aug(h)[:, :, None])[:, :, 0])
        h = torch.tanh(us[-1])
    return h, torch.cat(us, -1)


def simulate(W, raw0=None, steps=T, keep=0, marks=()):
    n = len(W[0])
    e = HalfCheetahVector(MODEL, n, torch.float64)
    if raw0 is None:
        obs = e.reset(1).clone().float()
    else:
        e.state.zero_()
        e.state[:, 1:18] = raw0.double()
        e.ages.zero_()
        obs = raw0.clone()
    partial = {}
    total, kept, undiscounted = torch.zeros(n, device="cuda", dtype=torch.float64), [], 0.0
    for t in range(steps):
        if keep and t % keep == 0:
            kept.append(obs.clone())
        o, r, _, _ = e.step(forward(W, obs)[0].contiguous())
        obs = o.clone().float()
        total += GAMMA**t * r
        undiscounted = undiscounted + r.mean()
        if t + 1 in marks:
            partial[t + 1] = total.clone()
    if marks:
        return partial
    return (total, torch.cat(kept), float(undiscounted)) if keep else total


def draw(n):
    e = [torch.randn(n // 2, *m.shape, device="cuda") for m in mus]
    return [torch.cat([a, -a]) * (sigma[L] / m.shape[1] ** 0.5)[None, :, None] for a, m, L in zip(e, mus, SL)]


def corr(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-12))


def stat(d):
    return [round(float(d.mean()), 2), round(float(d.std() / len(d) ** 0.5), 2)]


def q_of(W, raw):
    x, du, _, _ = actor.compute_local_perturbations(raw, forward(W, raw)[1], mean, std)
    return critic.q_value(x, du)


out = {"tag": tag, "step": s["global_step"], "sigma": [round(float(sigma[L].mean()), 4) for L in SL]}
_, raw_all, ret = simulate([m + d for m, d in zip(mus, draw(256))], steps=1000, keep=5)
out["episode_return"] = ret
raw_all = raw_all[torch.randperm(len(raw_all), device="cuda")]

E = 768
x = norm(raw_all[:8192])
g, _, _, mc, _ = pc.compute_detached_actor_gradients(actor, critic, x, actor_eval_pairs=8)


def direction(credit):
    i = pc.solve_joint_natural_step(mc["h_augs"], credit, torch.zeros_like(sigma), mc["var_u"], SL, mc["r_layers"], sigma, actor_kl_target=1.0)
    return [(e * d).float() for e, d in zip(i["etas"], i["d_mats"])]


def episodes(shifts):
    n = len(shifts) * E
    e = HalfCheetahVector(MODEL, n, torch.float64)
    first = e.reset(int(seed)).clone()[:E]
    e.state.zero_()
    e.state[:, 1:18] = first.repeat(len(shifts), 1)
    e.ages.zero_()
    obs = first.repeat(len(shifts), 1).float()
    W = [torch.stack([m + d[l] for d in shifts]) for l, m in enumerate(mus)]
    total = torch.zeros(n, device="cuda", dtype=torch.float64)
    for _ in range(1000):
        h = norm(obs).view(len(shifts), E, -1)
        for w in W:
            h = torch.tanh(torch.bmm(aug(h), w.transpose(1, 2)))
        o, r, _, _ = e.step(h.reshape(n, -1).contiguous())
        obs = o.clone().float()
        total += r
    return total.view(-1, E)


learned = direction(g)
rand = [direction(torch.randn_like(g) * g.std(0)) for _ in range(6)]
names, shifts = ["base"], [[torch.zeros_like(m) for m in mus]]
for kl in (0.09, 2, 8, 32):
    for sign in (1, -1):
        names.append(f"learned {'+' if sign > 0 else '-'} kl{kl}")
        shifts.append([sign * kl**0.5 * d for d in learned])
    for j, d in enumerate(rand[:3] if kl in (2, 8) else []):
        names.append(f"random{j} kl{kl}")
        shifts.append([kl**0.5 * v for v in d])
R = torch.cat([episodes(shifts[i : i + 8]) for i in range(0, len(shifts), 8)])
out["base mean, median, share below 80% of median"] = [round(float(R[0].mean())), round(float(R[0].median())), round(float((R[0] < 0.8 * R[0].median()).double().mean()), 3)]
for n, r in zip(names[1:], R[1:]):
    d = r - R[0]
    out[n] = [round(float(d.mean())), round(float(d.std() / E**0.5)), round(float(r.median() - R[0].median()))]
(Path(__file__).parent / "results" / f"big_{tag}_s{seed}.json").write_text(json.dumps(out))
