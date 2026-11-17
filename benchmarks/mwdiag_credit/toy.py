"""Toy model of meta_writer_v9's meta-credit problem: a learned update rule trained across staggered lifetimes.

Inner learner (one "agent"): a Gaussian policy over a deceptive d-dim bandit. Parameters are the mean w and
the per-dim log action std rho (the toy's "concentration"). Each write: N rollout samples with weight-space
exploration noise (w~ = w + sigma_p * zeta, as v9 samples per-env weights) and action noise exp(rho) * xi;
REINFORCE-with-batch-baseline gradients for w and rho; an Adam-style step whose controls (log step,
log param noise, momentum) come from the rule. Reward per dim has a narrow local mode at the init (height 1)
and a wider global mode at +2.5 (height 2): finding it needs early param noise ~1; greedy play (low noise,
fast concentration) locks into the local mode. Lifetime objective J = mean executed reward over T writes.

Rule parameters theta:
  sched (3, NB): age-basis offsets for (log step, log sigma_p, momentum logit)  -- the "control head";
  trunk: MLP(features) -> per-block log gains for the w / rho steps            -- the "rest of the rule".
The trunk's gain on the rho block is a greedy channel (it can speed up concentration), standing in for the
rule's reader/backward pass whose delta sizes and directions also change the effective step.

Estimators (all on a population of P staggered workers; one meta-step = one rollout+write per worker):
  tbptt K:   v9's estimator: -A log pi on the next rollout through the last K writes (data fixed, chain
             cut at lifetime start), per-worker unit-normalized, averaged.
  nres:      antithetic pairs share seeds (CRN) and stage; one perturbation per lifetime (noise reuse),
             base theta frozen at lifetime start (exactly unbiased for the stale base), per-write
             contribution eps * (r+ - r-) / (2 sigma).  'online' variant uses current theta + eps.
  pes:       fresh eps each write, accumulated xi, base = current theta (Vicol et al. 2021).
  hybrid:    nres on sched, tbptt-K on trunk.
"""
import math

import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(int(__import__("os").environ.get("TOY_THREADS", "4")))
D, N, T, NB = 4, 32, 60, 4
LOCAL_W, GLOBAL_M, GLOBAL_W, GLOBAL_H = 0.5, 2.5, 0.7, 3.0
REWARD_NOISE = 0.5
BASE = (math.log(0.1), math.log(0.5), math.log(0.9 / 0.1))
RANGE = 2.0
RHO_MIN, RHO_MAX = math.log(0.02), math.log(2.0)
HID, FEAT = 16, 4
CENTERS = torch.linspace(0, 1, NB)
TRUNK_DIRECTION_ONLY = __import__("os").environ.get("TRUNK_DIRECTION_ONLY") == "1"


def reward(a):
    g = torch.exp(-a.square() / (2 * LOCAL_W**2)) + GLOBAL_H * torch.exp(-(a - GLOBAL_M).square() / (2 * GLOBAL_W**2))
    return g.sum(-1)


def init_theta(trunk=True, gen=None):
    th = {"sched": torch.zeros(3, NB)}
    if trunk:
        g = gen if gen is not None else torch.Generator().manual_seed(0)
        th["W1"] = torch.randn(FEAT, HID, generator=g) / math.sqrt(FEAT)
        th["b1"] = torch.zeros(HID)
        th["W2"] = torch.zeros(HID, 2)
        th["b2"] = torch.zeros(2)
    return th


def basis(age):
    phi = torch.exp(-(age[:, None] - CENTERS).square() / (2 * 0.2**2))
    return phi / phi.sum(-1, keepdim=True)


def bt(th, name, B):
    """Parameter `name` broadcast to a leading batch dim B (per-worker perturbed thetas carry it already)."""
    x = th[name]
    base_dims = {"sched": 2, "W1": 2, "b1": 1, "W2": 2, "b2": 1}[name]
    return x if x.dim() > base_dims else x.expand(B, *x.shape)


def controls(th, age):
    B = age.shape[0]
    c = torch.einsum("bkn,bn->bk", bt(th, "sched", B), basis(age))
    log_eta = BASE[0] + RANGE * torch.tanh(c[:, 0])
    log_sig = BASE[1] + RANGE * torch.tanh(c[:, 1])
    mom = torch.sigmoid(BASE[2] + c[:, 2])
    return log_eta, log_sig, mom


def trunk_gains(th, feats):
    if "W1" not in th:
        return torch.zeros(feats.shape[0], 2)
    B = feats.shape[0]
    h = torch.tanh(torch.einsum("bf,bfh->bh", feats, bt(th, "W1", B)) + bt(th, "b1", B))
    return torch.einsum("bh,bhk->bk", h, bt(th, "W2", B)) + bt(th, "b2", B)


def fresh_state(B, gen):
    z = torch.zeros(B, D)
    return {"w": 0.1 * torch.randn(B, D, generator=gen), "rho": torch.full((B, D), math.log(0.3)),
            "mw": z.clone(), "mr": z.clone(), "vw": z.clone(), "vr": z.clone(),
            "fm": torch.zeros(B), "sm": torch.zeros(B), "t": torch.zeros(B), "log_sig": torch.full((B,), BASE[1])}


def rollout(state, gen):
    """Executed rollout under the state's current policy; returns data with everything the write needs."""
    B = state["w"].shape[0]
    zeta = torch.randn(B, N, D, generator=gen)
    xi = torch.randn(B, N, D, generator=gen)
    wt = state["w"][:, None] + state["log_sig"].exp()[:, None, None] * zeta
    a = wt + state["rho"].exp()[:, None] * xi
    r = reward(a) + REWARD_NOISE * torch.randn(B, N, generator=gen)
    adv = r - r.mean(1, keepdim=True)
    return {"zeta": zeta, "a": a, "adv": adv, "r": r}


def logp(state, data):
    """log pi(a | w + sigma_p zeta, rho) recomputed under `state` (v9: logp under the recomputed sampled weights)."""
    wt = state["w"][:, None] + state["log_sig"].exp()[:, None, None] * data["zeta"]
    rho = state["rho"][:, None]
    return (-0.5 * ((data["a"] - wt) / rho.exp()).square() - rho).sum(-1)


def write(th, state, data):
    """One write of the rule: inner REINFORCE gradient from the rollout, then the controlled Adam step."""
    age = state["t"] / T
    wt = state["w"][:, None] + state["log_sig"].exp()[:, None, None] * data["zeta"]
    u = (data["a"] - wt) / state["rho"].exp()[:, None]
    gw = (data["adv"][..., None] * u / state["rho"].exp()[:, None]).mean(1)
    gr = (data["adv"][..., None] * (u.square() - 1)).mean(1)
    log_eta, log_sig, mom = controls(th, age)
    feats = torch.stack((age, gw.detach().abs().mean(1).add(1e-8).log() / 5, gr.detach().abs().mean(1).add(1e-8).log() / 5,
                         state["rho"].mean(1).detach()), -1)
    log_gains = trunk_gains(th, feats).clamp(-3, 3)
    if TRUNK_DIRECTION_ONLY:  # the trunk may reallocate the step between blocks but not change its size
        log_gains = log_gains - 0.5 * torch.logsumexp(2 * log_gains, -1, keepdim=True) + 0.5 * math.log(2)
    gains = log_gains.exp()
    m = mom[:, None]
    new = dict(state)
    new["sm"] = 0.99 * state["sm"] + 0.01
    new["fm"] = m[:, 0] * state["fm"] + (1 - m[:, 0])
    new["vw"] = 0.99 * state["vw"] + 0.01 * gw.detach().square()
    new["vr"] = 0.99 * state["vr"] + 0.01 * gr.detach().square()
    new["mw"] = m * state["mw"] + (1 - m) * gw
    new["mr"] = m * state["mr"] + (1 - m) * gr
    eta = log_eta.exp()[:, None]
    fm, sm = new["fm"][:, None], new["sm"][:, None]
    new["w"] = state["w"] + eta * gains[:, :1] * (new["mw"] / fm) / (new["vw"] / sm + 1e-12).sqrt()
    new["rho"] = (state["rho"] + eta * gains[:, 1:] * (new["mr"] / fm) / (new["vr"] / sm + 1e-12).sqrt()).clamp(RHO_MIN, RHO_MAX)
    new["log_sig"] = log_sig
    new["t"] = state["t"] + 1
    return new


def detach(state):
    return {k: v.detach() for k, v in state.items()}


@torch.no_grad()
def evaluate(th, M, seed, curve=False):
    """J(theta) over M fresh lifetimes with common random numbers given `seed`: lifetime mean and final reward."""
    gen = torch.Generator().manual_seed(seed)
    state = fresh_state(M, gen)
    total, rs = torch.zeros(M), []
    for _ in range(T):
        data = rollout(state, gen)
        total += data["r"].mean(1)
        rs.append(data["r"].mean(1).mean().item())
        state = write(th, state, data)
    out = (total / T, data["r"].mean(1))
    return (out, rs) if curve else out


def flat(th, keys):
    return torch.cat([th[k].reshape(-1) for k in keys])


def unflat(vec, like, keys):
    out, i = dict(like), 0
    for k in keys:
        n = like[k].numel()
        out[k] = vec[i:i + n].view_as(like[k])
        i += n
    return out


def true_gradient(th, keys, M=16384, h=0.05, seed=12345):
    """Central finite differences with CRN on every coordinate of `keys` (ground truth for the lifetime mean)."""
    base = flat(th, keys)
    g = torch.zeros_like(base)
    for i in range(base.numel()):
        e = torch.zeros_like(base); e[i] = h
        jp = evaluate(unflat(base + e, th, keys), M, seed)[0].mean()
        jm = evaluate(unflat(base - e, th, keys), M, seed)[0].mean()
        g[i] = (jp - jm) / (2 * h)
    return g
