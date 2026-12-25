"""Does critic disagreement know where the critic is wrong, and is it worth exploring? Eight critics on one frozen replay.

usage: disagree.py SNAPSHOT.pt du|a [prior]   (writes results/disagree/<snapshot>_<input>.json)

Heads have separate initialisations, targets and bootstrap weights over (environment, rollout) blocks, the unit that shares a
weight draw. With "prior", each head also adds its own frozen random critic, scaled to the snapshot's TD error. Every candidate direction is a persistent weight shift; its true gain is simulated, central difference at 4x size.
"""
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state, vmap

from cleanrl.perceptron_critic import ppo_continuous_action_perceptron_critic_v1 as pc
from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
from cleanrl.shared.runtime import configure_runtime

path, inputs = Path(sys.argv[1]), sys.argv[2]
form, use_prior = "mono", len(sys.argv) > 3
K, STEPS, BATCH, GAMMA, H = 8, 5000, 512, 0.99, 64
LAYERS = (slice(0, H), slice(H, 2 * H), slice(2 * H, 2 * H + 6))
configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
torch.manual_seed(1)
s = torch.load(path, map_location="cuda", weights_only=False)
actor = pc.PerceptronActor(17, 6).cuda()
actor.load_state_dict(s["actor"])
actor.requires_grad_(False)
mus, sigma, frame = [m.detach() for m in actor.mus], actor.sigma.detach(), (s["obs_mean"], s["obs_std"])
norm = lambda r: ((r - frame[0]) / frame[1]).clamp(-10, 10)  # noqa: E731
aug = lambda h: torch.cat([h, torch.ones_like(h[..., :1])], -1)  # noqa: E731


def act(x, du):
    """Real actor under local perturbations; differentiable in du."""
    h = torch.tanh(aug(x) @ mus[0].T + du[:, LAYERS[0]])
    h = torch.tanh(aug(h) @ mus[1].T + du[:, LAYERS[1]])
    return torch.tanh(aug(h) @ mus[2].T + du[:, LAYERS[2]])


def ctrl(a, du, scale):
    one = torch.ones_like(a)
    return {"du": (du, scale), "a": (a, one), "adu": (torch.cat([a, du], -1), torch.cat([one, scale], -1))}[inputs]


def value(net, x, c, sc):
    if form == "split":
        q, _, _, _, _, z = net.forward_full(x, c, sc)
        return q, z
    zs = net.encode_state(x)
    z = net.encode_perturbation(zs, c / sc)
    return net._q_nl_raw(x, c / sc, z, zs), z


r = {k: v.float() for k, v in s["replay"].items()}
with torch.no_grad():
    parts = []
    for raw, u in ((r["raw_obs"], r["u_exec"]), (r["raw_next"], r["u_next"])):
        x, du, sc, _ = actor.compute_local_perturbations(raw, u, *frame)
        parts.append((x, torch.tanh(u[:, LAYERS[2]]), du, sc))
(x, a, du, sc), (x2, a2, du2, sc2) = parts
c, csc = ctrl(a, du, sc)
c2, csc2 = ctrl(a2, du2, sc2)
fresh_scale = actor.forward_mean_detached(x2)["scale_u"]

nets = [pc.PerceptronAdvantageCritic(17, c.shape[1]).cuda() for _ in range(K)]
shell = nets[0]


class Head(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, c, sc, z2=None):
        if z2 is None:
            return value(self.net, x, c, sc)[0]
        q, z = value(self.net, x, c, sc)
        return q, *self.net.predict_aux(z, z2)


class Encode(Head):
    def forward(self, x):
        return self.net.encode_state(x)


params, _ = stack_module_state([Head(n) for n in nets])
params = {k: v.detach().requires_grad_() for k, v in params.items()}
tparams = {k: v.detach().clone() for k, v in params.items()}
head, enc = Head(shell), Encode(shell)
prior, _ = stack_module_state([Head(pc.PerceptronAdvantageCritic(17, c.shape[1]).cuda()) for _ in range(K)])
prior = {k: v.detach() for k, v in prior.items()}
centre, gain = torch.zeros(K, 1, device="cuda"), torch.zeros(K, 1, device="cuda")


def heads(p, *a):  # a[i] is (K, batch, ...); only the learned part has auxiliary outputs
    out = vmap(lambda q, *b: functional_call(head, q, b))(p, *a)
    extra = gain * (vmap(lambda q, *b: functional_call(head, q, b))(prior, *a[:3]) - centre)
    return (out[0] + extra, *out[1:]) if len(a) == 4 else out + extra


same = lambda p, *a: heads(p, *(v.expand(K, *v.shape) for v in a))  # noqa: E731
if use_prior:
    with torch.no_grad():
        j = torch.randint(len(x), (4096,), device="cuda")
        raw_prior = vmap(lambda q: functional_call(head, q, (x[j], c[j], csc[j])))(prior)
        centre, gain = raw_prior.mean(1, keepdim=True), s["sigma_td"] / raw_prior.std(1, keepdim=True)
opt = torch.optim.Adam(params.values(), lr=3e-4, eps=1e-5, fused=True)
block = torch.arange(len(x), device="cuda")
block = block // 8192 * 16 + block % 16
boot = torch.stack([torch.bincount(torch.randint(128, (128,), device="cuda"), minlength=128).float() for _ in range(K)])[:, block]
for _ in range(STEPS):
    j = torch.multinomial(boot, BATCH, replacement=True)  # (K, BATCH)
    with torch.no_grad():
        n2 = c2[j], csc2[j]
        if inputs == "a":
            d = (fresh_scale[j] * torch.randn(K, BATCH, 134, device="cuda")).flatten(0, 1)
            n2 = tuple(v.view(K, BATCH, -1) for v in ctrl(act(x2[j].flatten(0, 1), d), d, None))
        y = r["rew"][j] + GAMMA * (1 - r["term"][j]) * heads(tparams, x2[j], *n2)
        z2 = vmap(lambda q, b: functional_call(enc, q, (b,)))(params, x2[j])
    q, hz, hc = heads(params, x[j], c[j], csc[j], z2)
    loss = F.huber_loss(q, y) * K + F.mse_loss(hz, z2) * K + F.mse_loss(hc, c2[j] / csc2[j]) * K
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    torch._foreach_lerp_(list(tparams.values()), list(params.values()), 0.005)
params = {k: v.detach() for k, v in params.items()}

raw_all = s["raw_obs"].float()
X = norm(raw_all)
mc = actor.forward_mean_detached(X)
SC = mc["scale_u"]
q_heads = lambda b, d, sc: same(params, b, *ctrl(act(b, d), d, sc))  # noqa: E731
g = torch.zeros(K, *SC.shape, device="cuda")
for _ in range(8):
    z = torch.randn_like(SC)
    for sign in (1, -1):
        for i in torch.arange(len(X), device="cuda").split(768):
            d = (sign * SC[i] * z[i]).expand(K, -1, -1).clone().requires_grad_()
            many = lambda v: v.expand(K, *v.shape)  # noqa: E731
            cc = ctrl(act(many(X[i]).flatten(0, 1), d.flatten(0, 1)), d.flatten(0, 1), many(SC[i]).flatten(0, 1))
            qv = heads(params, many(X[i]), *(v.view(K, len(i), -1) for v in cc))
            g[:, i] += torch.autograd.grad(qv.sum(), d)[0] / 16


def natural(credit):
    D, eta, _, _ = pc.solve_layer_natural_steps(mc["h_augs"], credit, mc["var_u"], actor.layer_slices, r_layers=mc["r_layers"], sigma=mc["sigma"])
    return [(e * d).float() for e, d in zip(eta, D)]


gm, gs = g.mean(0), g.std(0)
cand = [natural(v) for v in g] + [natural(gm), natural(gm.pow(3) / (gm.square() + gs.square()))]
cand += [natural(torch.randn_like(gm) * gs) for _ in range(8)]
names = [f"head{k}" for k in range(K)] + ["mean", "agreement-weighted"] + [f"random{k}" for k in range(8)]

pred = torch.zeros(K, len(cand), device="cuda")
sub = torch.randperm(len(X), device="cuda")[:2048]
horizon = 1.0 if inputs == "du" else (1 - GAMMA**500) / (1 - GAMMA)  # Q(s, a) prices one step; the shift persists
for k, D in enumerate(cand):
    shift = torch.cat([h[sub] @ d.T for h, d in zip(mc["h_augs"], D)], -1)
    for z in torch.randn(4, 2048, 134, device="cuda"):
        up, down = (q_heads(X[sub], sign * 4 * shift + SC[sub] * z, SC[sub]) for sign in (1, -1))
        pred[:, k] += horizon * (up - down).mean(1) / 8
MODEL = gym.make("HalfCheetah-v4").unwrapped.model


def rollout(raw0, W, horizon=500):
    e = HalfCheetahVector(MODEL, len(raw0), torch.float64)
    e.state.zero_()
    e.state[:, 1:18] = raw0.double()
    e.ages.zero_()
    obs, total = raw0.clone(), torch.zeros(len(raw0), device="cuda", dtype=torch.float64)
    for t in range(horizon):
        h = norm(obs)
        for w in W:
            h = torch.tanh(torch.bmm(w, aug(h)[:, :, None])[:, :, 0])
        o, rew, _, _ = e.step(h.contiguous())
        obs = o.clone()
        total += GAMMA**t * rew
    return total



torch.manual_seed(2)
N = 1536
raw0 = raw_all[torch.randperm(len(raw_all), device="cuda")[:N]]
fan = (18, 65, 65)
half = [torch.randn(N // 2, *m.shape, device="cuda") * (sigma[L] / d**0.5)[None, :, None] for m, L, d in zip(mus, LAYERS, fan)]
noise = [torch.cat([w, -w]) for w in half]
true, se = [], []
for i in range(0, len(cand), 3):
    part = cand[i : i + 3]
    W = [torch.cat([m + sign * 4 * D[l] + noise[l] for D in part for sign in (1, -1)]) for l, m in enumerate(mus)]
    v = rollout(raw0.repeat(2 * len(part), 1), W).view(len(part), 2, N)
    diff = (v[:, 0] - v[:, 1]) / 2
    true += diff.mean(1).tolist()
    se += (diff.std(1) / N**0.5).tolist()
true, m, sd = torch.tensor(true).double(), pred.mean(0).cpu().double(), pred.std(0).cpu().double()
flat = torch.stack([torch.cat([d.flatten() / d.norm() for d in D]) for D in cand[:K]]) / 3**0.5
cosm = flat @ flat.T
off = ~torch.eye(K, dtype=torch.bool, device="cuda")
pear = lambda a, b: round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 3)  # noqa: E731
own = pred[:, :K].diagonal().cpu().double()
out = {"snapshot": path.stem, "input": inputs, "prior": use_prior, "se": round(sum(se) / len(se), 2),
       "true gain: heads mean, heads sd, mean credit, agreement-weighted, random mean, random sd":
           [round(float(v), 2) for v in (true[:K].mean(), true[:K].std(), true[K], true[K + 1], true[K + 2 :].mean(), true[K + 2 :].std())],
       "predicted: own head on own step, other heads on it, spread across heads": [round(float(v), 2) for v in (own.mean(), (pred[:, :K].cpu().sum(0) - own).mean() / (K - 1), sd[:K].mean())],
       "random steps: predicted spread": round(float(sd[K + 2 :].mean()), 3),
       "calibration rms((true - mean) / spread): heads, random": [round(float(((true - m) / sd)[i].square().mean().sqrt()), 2) for i in (slice(0, K), slice(K + 2, None))],
       "corr predicted mean vs true, all": pear(m, true), "cos between head steps": round(float(cosm[off].mean()), 3),
       "raw": {n: [round(float(a), 2), round(float(b), 2), round(float(d), 2)] for n, a, b, d in zip(names, true, m, sd)}}
dest = Path(__file__).parent / "results/disagree"
dest.mkdir(parents=True, exist_ok=True)
(dest / f"{path.stem}_{inputs}{'_prior' * use_prior}.json").write_text(json.dumps(out))
