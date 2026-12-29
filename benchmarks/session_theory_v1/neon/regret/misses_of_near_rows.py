"""Can the misses of near rows tell the size of the body's slope errors? (item 94)

The net's miss g(s, a) = net - body is a fixed function here. Two rows at distance r (all 23 inputs in units of their spread)
with misses g, g' give (g - g')^2 / r^2, which tends to the mean squared slope of g along a direction as r -> 0. If the tape
holds pairs near enough, the size of slope errors can be read from the tape alone. The net is fitted on a random half of the
rows; misses are taken on the other half, so they are not pressed down by the fit.
The truth: g's slope along the 23 inputs by moving the simulator +-.005 at 128 rows a life; "smooth" as in item 94.

Printed by distance between a held-out row and its nearest held-out row: how alike the misses are (1 = the same, 0 = strangers)
and the slope size they give; then the true slope size, all and smooth, a direction.
Guesses (lead, before the run): nearest rows about 1.5 apart; likeness .1 for the nearest tenth of pairs; the size read from the
tape a third of the true one on smooth slopes.
Read: likeness of the nearest tenth over .5 and size within a factor 1.5 of the true smooth size -> the tape can size slopes,
build the misfit in as a function; likeness under .2 -> rows are too far apart, the size must come from a starting belief.

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/misses_of_near_rows.py
"""
import glob
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, make_mlp  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from check_v5_rng_replay import replay_act_noise  # noqa: E402

SKIP = ("natural", "landing", "handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
SIG = 0.1
STEP_SIZE = 0.1
DEV = torch.device("cuda")
EPS = 24
BODY_STEPS = 6000
CRITIC_STEPS = 6000
BATCH = 512
CRITIC_BATCH = 256
H_EP = 1000
L2_LAMBDA = 1e-4


class BareVANet(nn.Module):
    """Exact bare_1side network from promise_gate_v2.py: V(s, h) = h * f_V, dA = h * g_A . (a - m)."""

    def __init__(self, obs_dim: int = 17, act_dim: int = 6, width: int = 256):
        super().__init__()
        self.v_net = make_mlp(obs_dim + 1, (width, width, width), 1, zero_last=True)
        self.a_net = make_mlp(obs_dim + 1, (width, width, width), act_dim, zero_last=True)


def bare_va_value_fn(mod: BareVANet, p: dict, ns: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    v_p = {k[len("v_net."):]: v for k, v in p.items() if k.startswith("v_net.")}
    return (h * functional_call(mod.v_net, (v_p, {}), (torch.cat((ns, h / float(H_EP)), dim=-1),))).squeeze(-1)


def bare_va_da_fn(mod: BareVANet, p: dict, ns: torch.Tensor, h: torch.Tensor, da: torch.Tensor) -> torch.Tensor:
    a_p = {k[len("a_net."):]: v for k, v in p.items() if k.startswith("a_net.")}
    g_a = functional_call(mod.a_net, (a_p, {}), (torch.cat((ns, h / float(H_EP)), dim=-1),))
    return (h * (g_a * da).sum(dim=-1, keepdim=True)).squeeze(-1)


def adam_step(params, grads, m1, m2, t, lr, grad_clip=10.0):
    norm = sum(g.reshape(g.shape[0], -1).square().sum(1) for g in grads.values()).sqrt() + 1e-8
    cut = (grad_clip / norm).clamp(max=1.0)
    b1, b2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
    for k, g in grads.items():
        g = g * cut.view(-1, *([1] * (g.dim() - 1)))
        m1[k].lerp_(g, 0.1)
        m2[k].lerp_(g * g, 0.001)
        params[k].sub_(lr * (m1[k] / b1) / ((m2[k] / b2).sqrt() + 1e-8))



@torch.no_grad()
def main():
    t_start = time.time()
    configure_runtime()
    age_str = sys.argv[1] if len(sys.argv) > 1 else "39"
    assert age_str in ("39", "49"), f"Expected arg 39 or 49, got {age_str}"
    ep_num = int(age_str)
    i_age = {"39": 1, "49": 0}[age_str]

    # Load exact 23 old lives (does_settling_keep_promises cohort)
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39)]
        if any(k in bn for k in SKIP) or not all(map(os.path.exists, cks)):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        er = np.asarray(D["ep_returns"], float)
        C = [torch.load(c, map_location=DEV, weights_only=False) for c in cks]
        if len(er) < 95 or er[45:50].mean() < 2000 or C[0]["args"]["act_width"] != 128:
            continue
        a_net = ActorNet(17, 6, 128).to(DEV)
        a_net.load_state_dict(C[i_age]["actor"])
        lives.append(dict(
            name=short_life_name(bn),
            net=a_net.net,
            om=C[i_age]["obs_mean"].float(),
            os=C[i_age]["obs_std"].float(),
            n=int(C[i_age]["step"]),
            er=er,
            seed=int(D["args"]["seed"]),
            std=float(D["args"]["act_std"]),
            rows=[D[k].float() for k in ("S", "A", "R", "Sn")],
        ))
    J = len(lives)
    assert J == 23, f"Expected 23 old lives, got {J}"
    print(f"Loaded J={J} old lives for ep {age_str}")

    one_act = lives[0]["net"]
    P_act = stack_module_state([L["net"] for L in lives])[0]
    call_act = vmap(lambda p, x: functional_call(one_act, (p, {}), (x,)))
    om = torch.stack([L["om"] for L in lives])[:, None]
    os_ = torch.stack([L["os"] for L in lives])[:, None]
    norm = lambda s: ((s - om) / os_).clamp(-10, 10)
    rule = lambda s: call_act(P_act, norm(s)).clamp(-1, 1)

    N = lives[0]["n"]
    assert all(L["n"] == N for L in lives)
    tS, tA, tR, tN = (torch.stack([L["rows"][k][: N + 2000] for L in lives]).to(DEV) for k in range(4))
    tR = tR.reshape(J, -1)
    assert tR.shape == (J, N + 2000)
    tNS, tNSn = norm(tS), norm(tN)
    x_all = torch.cat((tNS, tA), 2)
    y_all = torch.cat((tN - tS, tR.view(J, -1, 1)), 2)
    y0, y1 = y_all[:, :N].mean(1, True), y_all[:, :N].std(1, keepdim=True)
    y_all = (y_all - y0) / y1
    lane = torch.arange(J, device=DEV)[:, None]

    # Standing rule action on all causal rows 0..N-1
    m_rows = torch.cat([rule(tS[:, k : k + 5000]) for k in range(0, N, 5000)], dim=1)
    h_idx = torch.arange(N, device=DEV) % H_EP
    Ht_all = (H_EP - h_idx).float()[None, :, None].expand(J, N, 1)
    Hn_all = Ht_all - 1.0

    # --- 1. Fit ONE shared plain (512, 512) body net on causal rows 0..N-1 ---
    t_b0 = time.time()
    torch.manual_seed(1)
    with torch.enable_grad():
        plain_nets = [make_mlp(23, (512, 512), 18, zero_last=True).to(DEV) for _ in range(J)]
    F_plain = {k: v.detach().clone() for k, v in stack_module_state(plain_nets)[0].items()}
    tpl_plain = plain_nets[0]
    del plain_nets
    torch.cuda.empty_cache()

    says_plain = lambda p, x: functional_call(tpl_plain, (p, {}), (x,))
    grad_plain = vmap(torch.func.grad(lambda p, x, y: (says_plain(p, x) - y).square().mean()))
    M1 = {k: torch.zeros_like(v) for k, v in F_plain.items()}
    M2 = {k: torch.zeros_like(v) for k, v in F_plain.items()}
    gen_b = torch.Generator(device=DEV).manual_seed(11)
    mix = torch.randperm(N, generator=torch.Generator(device=DEV).manual_seed(5), device=DEV)
    half, rest = mix[: N // 2], mix[N // 2 :]
    for t in range(1, BODY_STEPS + 1):
        at = half[torch.randint(N // 2, (J, BATCH), generator=gen_b, device=DEV)]
        lr = 1e-3 * (1.0 - (t - 1) / BODY_STEPS)
        gb = grad_plain(F_plain, x_all[lane, at], y_all[lane, at])
        b1, b2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
        for k, x in gb.items():
            M1[k].lerp_(x, 0.1); M2[k].lerp_(x * x, 0.001)
            F_plain[k] -= lr * (M1[k] / b1) / ((M2[k] / b2).sqrt() + 1e-8)
    del M1, M2, grad_plain
    torch.cuda.empty_cache()

    body_plain = lambda x: vmap(says_plain)(F_plain, x) * y1 + y0
    miss_b = (vmap(says_plain)(F_plain, x_all[:, N:]) - y_all[:, N:]).square().mean(1)
    fit_b = 1.0 - miss_b / y_all[:, N:].var(1)
    print(f"body[plain] next-2000 R^2: ds {fit_b[:, :17].mean():.4f} (worst {fit_b[:, :17].mean(0).min():.4f}), pay {fit_b[:, 17].mean():.4f} ({time.time() - t_b0:.1f}s)")


    # --- 2. Misses of near rows ---
    wide = x_all[:, :N].std(1, keepdim=True)
    X = x_all[:, rest] / wide
    g = (vmap(says_plain)(F_plain, x_all[:, rest]) - y_all[:, rest])  # (J, n, 18), in units of each output's spread
    n = X.shape[1]
    near, who = torch.empty(J, n, device=DEV), torch.empty(J, n, dtype=torch.long, device=DEV)
    for c in range(0, n, 2000):
        d = torch.cdist(X[:, c : c + 2000], X)
        d.diagonal(offset=c, dim1=1, dim2=2).fill_(float("inf"))
        near[:, c : c + 2000], who[:, c : c + 2000] = d.min(2)
    g2 = torch.gather(g, 1, who[..., None].expand(-1, -1, 18))
    gg, diff = g.square().sum(2), (g - g2).square().sum(2)
    size = gg.mean(1).sqrt()
    order = near.argsort(1)
    q = lambda v: "med {:.3g} (10%..90% {:.3g}..{:.3g})".format(*np.quantile(np.asarray([float(z) for z in v]), (.5, .1, .9)))
    print(f"  size of the miss on rows held out {q(size)}; distance to the nearest row {q(near.median(1).values)}; between any two {q(torch.pdist(X[0, :2000]).median()[None])}")
    print("  nearest pairs, by distance | distance | likeness of misses | slope size a direction they give")
    for lo, hi in ((0, .01), (.01, .1), (.1, .3), (.3, .6), (.6, 1)):
        ix = order[:, int(lo * n) : int(hi * n)]
        t_ = lambda v: torch.gather(v, 1, ix)
        g2sq = g2.square().sum(2)
        like = 1 - t_(diff).mean(1) / (t_(gg) + t_(g2sq)).mean(1)
        read = (t_(diff).mean(1) / t_(near.square()).mean(1)).sqrt()
        print(f"    {lo:4.0%}..{hi:4.0%} | {q(t_(near).mean(1))} | {q(like)} | {q(read)}")

    # --- 3. The true slopes of the miss, simulator ---
    n_r = 128
    gen = torch.Generator(device=DEV).manual_seed(707)
    at = rest[torch.randint(n, (J, n_r), generator=gen, device=DEV)]
    s, a = tS[lane, at].double(), tA[lane, at].double()
    sd, omd, y0d, y1d = os_.double(), om.double(), y0.double(), y1.double()
    F64 = {k_: v.double() for k_, v in F_plain.items()}
    env = make_mujoco_vector_env("HalfCheetah-v4", J * n_r, num_threads=4)
    env.reset(seed=[0] * (J * n_r))

    def miss(q_, act):
        for b_, r_ in zip(env._bases, q_.reshape(-1, 17).cpu().numpy()):
            b_.data.qpos[0] = 0.0
            b_.data.qpos[1:] = r_[:8]
            b_.data.qvel[:] = r_[8:]
            b_.data.qacc_warmstart[:] = 0.0
        env._episode_lengths[:] = 0
        o, r, _, _, _ = env.step(act.flatten(0, 1).cpu().numpy())
        o = torch.from_numpy(np.asarray(o, np.float64).copy()).to(DEV).view(J, n_r, 17)
        r = torch.from_numpy(np.asarray(r, np.float64).copy()).to(DEV).view(J, n_r, 1)
        said = vmap(says_plain)(F64, torch.cat((((q_ - omd) / sd).clamp(-10, 10), act), 2))
        return said - (torch.cat((o - q_, r), 2) - y0d) / y1d

    grads = []
    for DEL in (0.02, 0.005):
        out = torch.zeros(J, n_r, 23, 18, device=DEV, dtype=torch.float64)
        for c in range(23):
            two = []
            for sg in (1.0, -1.0):
                q_, act = s.clone(), a.clone()
                if c < 17:
                    q_[..., c] += sg * DEL * sd[..., c] * wide[..., c]
                else:
                    act[..., c - 17] = act[..., c - 17].clamp(-1 + DEL, 1 - DEL) + sg * DEL * wide[..., c]
                two.append(miss(q_, act))
            out[:, :, c] = (two[0] - two[1]) / (2 * DEL)
        grads.append(out)
    env.close()
    sq = grads[1].square().sum(3)
    # smooth: the miss's slope hardly changes between the two steps
    sm = (grads[0] - grads[1]).square().sum(3).sqrt() < 0.1 * sq.sqrt().clamp(min=1e-9)
    print(f"  true slope size of the miss a direction: all {q(sq.mean((1, 2)).sqrt())} | median place and direction {q(sq.flatten(1).median(1).values.sqrt())}")
    print(f"     smooth ({float(sm.float().mean()):.2f} of them) {q([sq[j][sm[j]].mean().sqrt() for j in range(J)])}")
    print(f"  distance on which the miss changes, its size over its slope: all {q(size / sq.mean((1, 2)).sqrt())} | smooth {q([size[j] / sq[j][sm[j]].mean().sqrt() for j in range(J)])}")
    print(f"Done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
