"""Does pc_v4's critic know how perceptrons combine?  interact_v4.py TAG CHECKPOINT.pt SEED

Interaction of groups A, B: J(A+B) - J(A) - J(B) + J(0), compared within a state across independent weight draws.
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

from torch.func import grad, hessian, vmap  # noqa: E402

B, P, MARKS = 256, 24, (5, 15, 50, 500)
raw = raw_all[:B].repeat(P, 1)
eps = [torch.randn(P * B, *m.shape, device="cuda") * (sigma[L] / m.shape[1] ** 0.5)[None, :, None] for m, L in zip(mus, SL)]
half = torch.rand(134, device="cuda") < 0.5
idx = torch.arange(134, device="cuda")
SPLITS = {"random halves": (half, ~half), "layer 1 vs 2": (idx < 64, (idx >= 64) & (idx < 128)), "hidden vs output": (idx < 128, idx >= 128)}
within = lambda z: (lambda o: o - o.mean(0))(z.view(P, B).double())  # noqa: E731


def boot(a, b):  # correlation with a standard error from resampling states
    pick = torch.randint(B, (200, B), device="cuda")
    return [round(corr(a, b), 3), round(float(torch.tensor([corr(a[:, i], b[:, i]) for i in pick]).std()), 3)]


def composed(W, r):  # the critic's output credit only, reached through the real actor
    x = norm(r)
    u0 = forward([m.expand(len(r), -1, -1) for m in mus], r)[1]
    u = forward(W, r)[1]
    return critic.q_value(x, torch.cat([torch.zeros_like(u[:, : 2 * H]), (u - u0)[:, 2 * H :]], -1))


def weights(mask, k):
    return [m + k * e * mask[L].float()[None, :, None] for m, e, L in zip(mus, eps, SL)]


for k in (1, 4):
    for name, (a, b) in SPLITS.items():
        Ws = [weights(m, k) for m in (a | b, a, b)]
        big = [torch.cat([w[l] for w in Ws]) for l in range(3)]
        rr = raw.repeat(3, 1)
        jitter = 1e-3 * std * torch.randn_like(raw_all[:B]).repeat(3 * P, 1)
        cross = lambda z: within((lambda c: c[0] - c[1] - c[2])(z.view(3, -1)))  # noqa: E731
        t1, t2 = simulate(big, rr, marks=MARKS), simulate(big, rr + jitter, marks=MARKS)
        q, c = cross(q_of(big, rr)), cross(composed(big, rr))
        whole = within(q_of(Ws[0], raw))
        out[f"x{k} {name}"] = {
            "critic vs truth": {h: boot(cross(v), q) for h, v in t1.items()},
            "output credit through actor vs truth": {h: boot(cross(v), c) for h, v in t1.items()},
            "repeat (ceiling)": {h: round(corr(cross(v), cross(t2[h])), 3) for h, v in t1.items()},
            "interaction share of variance: true15, critic": [round(float(cross(t1[15]).var() / within(t1[15].view(3, -1)[0]).var()), 3), round(float(q.var() / whole.var()), 3)]}

x = norm(raw_all[:96])
sc = actor.forward_mean_detached(x)["base_scale"]
Hs = torch.cat([vmap(hessian(lambda d, xx: critic.q_value(xx[None], d[None])[0]))(torch.zeros_like(a), b) for a, b in zip(sc.split(16), x.split(16))])
Hs = (Hs * sc[:, :, None] * sc[:, None, :]).double()
g1 = vmap(grad(lambda d, xx: critic.q_value(xx[None], d[None])[0]))(torch.zeros_like(sc), x) * sc
eye = torch.eye(134, device="cuda", dtype=torch.bool)
ev = torch.linalg.eigvalsh(Hs)
out["learned Hessian"] = {"offdiag energy": round(float(Hs[:, ~eye].square().sum() / Hs.square().sum()), 3),
                          "effective directions": round(float((ev.square().sum(-1) ** 2 / ev.pow(4).sum(-1)).mean()), 1),
                          "rms linear, quadratic effect of a draw": [round(float(g1.square().sum(-1).mean().sqrt()), 3), round(float((0.5 * Hs.square().sum((1, 2))).mean().sqrt()), 3)]}
(Path(__file__).parent / "results" / f"inter_{tag}_s{seed}.json").write_text(json.dumps(out, indent=1))
