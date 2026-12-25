"""Does critic uncertainty predict the critic's error against true physics?

usage: critic_trust.py CHECKPOINT [EXTRA_POLICY_CHECKPOINT ...]
Truth: discounted simulator returns of the checkpoint policy after one changed action.
Uncertainty: per-layer Kronecker (matrix-normal) Laplace posterior of the TwinQ weights,
twin disagreement, and the checkpoint's own epinet when it was trained.
"""
import sys

import gymnasium as gym
import torch

from cleanrl.epinet_belief import epinet_belief_v2 as eb
from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
from cleanrl.shared.runtime import configure_runtime

configure_runtime()
torch.manual_seed(1)
D, GAMMA, H, N, K, CHUNKS, MARK, STEP = "cuda", 0.99, 500, 1024, 16, 6, 50, 0.1
MODEL = gym.make("HalfCheetah-v4").unwrapped.model


def load(path):
    c = torch.load(path, map_location=D, weights_only=False)
    act = c["actor"]
    w = act["mu"] if "mu" in act and act["mu"] is not None else act["W_modes"][0]
    mean = torch.tensor(c["obs_norm"]["means"][0], dtype=torch.float32, device=D)
    std = torch.tensor(c["obs_norm"]["variances"][0] + 1e-8, dtype=torch.float32, device=D).sqrt()
    return c, w, mean, std


ck, W, MEAN, STD = load(sys.argv[1])
A = ck["args"]
assert A["obs_lift"] == "none" and abs(A["gamma"] - GAMMA) < 1e-9
LAY = eb.SiTUGLUActorLayout(17, 6, A["actor_hidden_dim"])
enc = eb.SALEEncoder(17, 6, A["zs_dim"], A["critic_hidden_dim"]).to(D)
enc.load_state_dict(ck["fixed_encoder"])
crit = eb.TwinQCritic(17, 6, A["zs_dim"], A["critic_hidden_dim"]).to(D)
crit.load_state_dict(ck["critic"])
epi = None
if ck["mode"] != "bp_ctrl" and ck["version"] == 2:
    epi = eb.BilinearEpinet(17, 6, A["critic_hidden_dim"], d_z=A["d_z"], hidden=A["epinet_hidden_dim"],
                            prior_hidden=A["epinet_prior_hidden_dim"], prior_gain=A["epinet_prior_gain"],
                            use_phi=A["epinet_use_phi"]).to(D)
    epi.load_state_dict(ck["epinet"])


def pi(obs, w=W, mean=MEAN, std=STD):
    return LAY.forward_single((obs - mean) / std, w, A["output_bound"])


@torch.no_grad()
def gather(w, mean, std, noise, lanes=256, steps=1000, keep=8):
    e = HalfCheetahVector(MODEL, lanes, torch.float64, seed=7)
    xs, us, st = [], [], []
    for t in range(steps - 1):
        a = (pi(e.obs, w, mean, std) if noise < 1 else 0) + noise * torch.randn(lanes, 6, device=D)
        a = a.clamp(-1, 1) if noise < 1 else torch.rand(lanes, 6, device=D) * 2 - 1
        if t % keep == 0 and t >= 100:
            xs.append(e.obs.clone()); us.append(a); st.append(e.state.clone())
        e.step(a.contiguous())
    return torch.cat(xs), torch.cat(us), torch.cat(st)


def layers(obs, a):
    """Per-sample twin Q, and each twin layer's input and output sensitivity."""
    x = (obs - MEAN) / STD
    with torch.no_grad():
        zs = enc.zs(x)
        zsa = enc.zsa(zs, a)
    one = torch.ones(len(x), 1, device=D)
    q, rows = [], []
    sa = torch.cat([x, a], -1)
    with torch.enable_grad():
        for k in range(2):
            s0 = (sa @ crit.q0.weight.T + crit.q0.bias)
            s0 = s0.view(len(x), 2, -1).detach().requires_grad_()
            # The two q0 halves share one normalisation in avg_l1_norm only within a half.
            h0 = eb.avg_l1_norm(s0)[:, k]
            i1 = torch.cat([h0, zsa, zs], -1)
            s1 = i1 @ crit.q1.weight[k] + crit.q1.bias[k]
            i2 = torch.nn.functional.elu(s1)
            s2 = i2 @ crit.q2.weight[k] + crit.q2.bias[k]
            i3 = torch.nn.functional.elu(s2)
            s3 = i3 @ crit.q3.weight[k] + crit.q3.bias[k]
            g0, g1, g2 = torch.autograd.grad(s3.sum(), (s0, s1, s2))
            q.append(s3.detach()[:, 0])
            rows += [(torch.cat([sa, one], -1), g0[:, k]), (torch.cat([i1, one], -1).detach(), g1),
                     (torch.cat([i2, one], -1).detach(), g2), (torch.cat([i3, one], -1).detach(), one)]
    return torch.stack(q, -1), rows


# ---- Kronecker posterior from replay-like data ----
data = [gather(W, MEAN, STD, 0.1), gather(W, MEAN, STD, 0.3, lanes=64), gather(W, MEAN, STD, 1.0, lanes=32)]
for p in sys.argv[2:]:
    _, w2, m2, s2 = load(p)
    data.append(gather(w2, m2, s2, 0.1, lanes=128))
X, U = torch.cat([d[0] for d in data]), torch.cat([d[1] for d in data])
facs = None
for i in range(0, len(X), 4096):
    _, rows = layers(X[i:i + 4096], U[i:i + 4096])
    new = [(h.T @ h, g.T @ g) for h, g in rows]
    facs = new if facs is None else [(a + c, b + d) for (a, b), (c, d) in zip(facs, new)]


def whitener(m, damp=1e-3):
    m = m.double() / len(X)
    m = m + damp * m.diagonal().mean() * torch.eye(len(m), device=D, dtype=torch.float64)
    return torch.linalg.inv(torch.linalg.cholesky(m)).float().T


WH = [(whitener(a), whitener(b)) for a, b in facs]


def white(obs, a):
    q, rows = layers(obs, a)
    return q, [(h @ wa, g @ wb) for (h, g), (wa, wb) in zip(rows, WH)]


def sd_value(r):
    return sum((h * h).sum(-1) * (g * g).sum(-1) for h, g in r).sqrt()


def var_diff(r, s):
    return sum((h * h).sum(-1) * (g * g).sum(-1) + (k * k).sum(-1) * (l * l).sum(-1)
               - 2 * (h * k).sum(-1) * (g * l).sum(-1) for (h, g), (k, l) in zip(r, s)).clamp_min(0)


@torch.no_grad()
def truth(state, obs, a0):
    """Discounted return after a0 +- STEP e_i, policy noise 0.1 shared inside each pair."""
    eye = torch.eye(6, device=D) * STEP
    a = torch.stack([a0[:, None] + eye, a0[:, None] - eye])  # 2,N,6,6
    a = a[:, None].expand(2, K, len(a0), 6, 6).reshape(-1, 6)
    s = state[None, None, :, None].expand(2, K, len(a0), 6, 27).reshape(-1, 27)
    e = HalfCheetahVector(MODEL, len(a), torch.float32)
    e.state.copy_(s); e.ages.zero_()
    tot, seen = torch.zeros(len(a), device=D), []
    for t in range(H):
        o, r, _, _ = e.step(a.contiguous())
        tot += GAMMA**t * r
        a = (pi(o) + 0.1 * torch.randn(len(a) // 2, 6, device=D).repeat(2, 1)).clamp(-1, 1)
        if t + 1 in (MARK, H):
            seen.append((tot + GAMMA ** (t + 1) * tail(o)).view(2, K, len(a0), 6))
    return seen


def tail(o):
    out = []
    for part in o.split(8192):
        x, u = (part - MEAN) / STD, pi(part)
        zs = enc.zs(x)
        out.append(crit.forward_with_feat(x, u, enc.zsa(zs, u), zs)[0].mean(-1))
    return torch.cat(out)


def rank(a, b):
    a, b = (v.argsort().argsort().float() for v in (a, b))
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def push(obs, g, w=None):
    """Actor-parameter gradient. g is already masked to unsaturated joints, so the box is linear."""
    p = W.detach().clone().requires_grad_()
    out = LAY.forward_single((obs - MEAN) / STD, p, A["output_bound"])
    g = g if w is None else g * w[:, None]
    return torch.autograd.grad((out * g).sum(), p)[0]


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0).item()



print("##", sys.argv[1].split("__")[1], ck["global_step"], "posterior rows", len(X))
ox, _, os_ = data[0]
pick = torch.randperm(len(ox), device=D)[:N]
ox, os_ = ox[pick], os_[pick]
eye = torch.eye(6, device=D) * STEP
for name in ("policy", "uniform"):
    raw = pi(ox).detach()
    mask = (raw.abs() < 1 - STEP).float() if name == "policy" else torch.ones(N, 6, device=D)
    a0 = (raw if name == "policy" else torch.rand(N, 6, device=D) * 2 - 1).clamp(-1 + STEP, 1 - STEP)
    runs = [truth(os_, ox, a0) for _ in range(CHUNKS)]
    gq, vg, ge = [], [], []
    for i in range(6):
        qp, rp = white(ox, a0 + eye[i]); qm, rm = white(ox, a0 - eye[i])
        gq.append((qp - qm) / (2 * STEP)); vg.append(var_diff(rp, rm) / (2 * STEP) ** 2)
        if epi is not None:
            x = (ox - MEAN) / STD
            with torch.no_grad():
                ge.append((epi(x, a0 + eye[i]) - epi(x, a0 - eye[i])) / (2 * STEP))
    gq = torch.stack(gq, 1) * mask[..., None]
    gc = gq.mean(-1)
    q, r0 = white(ox, a0)
    vt = torch.stack([r[1].mean((0, 1, 3)) for r in runs]).mean(0)
    verr = q.mean(-1) - vt
    U_ = {"kron value sd": sd_value(r0), "kron grad sd": (torch.stack(vg, 1) * mask).sum(1).sqrt(),
          "twin value gap": (q[:, 0] - q[:, 1]).abs(), "twin grad gap": (gq[..., 0] - gq[..., 1]).norm(dim=-1)}
    if epi is not None:
        with torch.no_grad():
            U_["epinet |g|"] = epi((ox - MEAN) / STD, a0).norm(dim=-1)
        U_["epinet |dg/da|"] = (torch.stack(ge, 1) * mask[..., None]).flatten(1).norm(dim=-1)
    print(f"[{name}] free joints={mask.mean():.2f} value bias={verr.mean():.1f} |centred err|={(verr - verr.mean()).abs().mean():.1f} "
          f"median={verr.median():.1f} | critic grad rms={gc.square().sum(-1).mean().sqrt():.1f}")
    for m, label in ((0, f"H={MARK}+critic tail"), (1, f"H={H} physics")):
        d = torch.stack([((r[m][0] - r[m][1]) / (2 * STEP)).mean(0) for r in runs]) * mask
        h1, h2, gt = d[::2].mean(0), d[1::2].mean(0), d.mean(0)
        err2 = ((gc - h1) * (gc - h2)).sum(-1)  # unbiased for squared gradient error
        dot, c2, t2 = (gc * gt).sum(-1), gc.square().sum(-1), (h1 * h2).sum(-1)
        rel = cos(push(ox, h1), push(ox, h2)); ceil = (2 * max(rel, 0) / (1 + max(rel, 0))) ** 0.5
        mt, base = push(ox, gt), cos(push(ox, gc), push(ox, gt))
        print(f"  truth {label}: true grad rms={t2.mean().clamp_min(0).sqrt():.1f} rms err={err2.mean().clamp_min(0).sqrt():.1f} "
              f"slope={(dot.sum() / c2.sum()):.2f} | actor-grad cos={base:.3f}, ceiling={ceil:.3f}")
        for k, u in U_.items():
            idx = u.argsort().chunk(4)
            w = [1 / (u.square().median() * f + u.square()) for f in (1.0, 0.1)]
            print(f"    {k:15s} corr value err={rank(u, (verr - verr.median()).abs()):+.2f} | quartiles low->high unc: "
                  f"sq err " + " ".join(f"{err2[j].mean():8.0f}" for j in idx) + "  slope " + " ".join(f"{(dot[j].sum() / c2[j].sum()):6.2f}" for j in idx)
                  + "  | weighted cos " + " ".join(f"{cos(push(ox, gc, v), mt):.3f}" for v in w), flush=True)
