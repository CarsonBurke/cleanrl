"""Does the learnt body carry an act's effect along the walk as the real body does? (item 70; targets of the slope lesson)

A slope lesson through the one-turn body hangs on the products J_L ... J_1 B u: the act's effect u carried down
the walk, the rule reacting (Astra's exact error form, item 69). Here both are read at real places of fresh walks:
  real   : two copies of the simulator set at the place, first act moved by +-.02 along a random u, then the
           standing rule with the same noise in all copies; half the difference over .02;
  fitted : the derivative of the learnt one-turn mean body and of the rule, multiplied along the REAL walk.
Measurement only; the learnt body is never rolled: each derivative is taken at a real place.
23 lives, ep 39, 24 walks a life, a new start every 64 turns (15 a walk).

Printed by turns L after the act: size of the effect (normalised coordinates), real and fitted; their cosine; and
for the pay summed over those L turns the correlation of fitted with real over starts, and the slope of real on fitted
(1 = right size, below 1 = fitted too steep).
Guesses, fixed before the run: real size at L = 16 about .2 of L = 1; median cosine .95 at 1, .6 at 8, .2 at 32;
pay correlation (median life) .7 at 8, .3 at 64.
Read: if the pay correlation at the turn where the real effect has faded is above about .7, the slope lesson has sound
targets and a null result blames the lesson; if it is below about .3 the targets are the fault.

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/carried_act.py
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
    for t in range(1, BODY_STEPS + 1):
        at = torch.randint(N, (J, BATCH), generator=gen_b, device=DEV)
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


    # --- 2. Carry the act's effect, real and fitted ---
    WIN, DEL, LS = 64, 0.02, (1, 2, 4, 8, 16, 32, 64)
    nW = H_EP // WIN
    envs = [make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=4) for _ in range(3)]
    o = envs[0].reset(seed=[70000 + k for k in range(J * EPS)])[0]
    for e in envs[1:]:
        e.reset(seed=[0] * (J * EPS))
    gen = torch.Generator(device=DEV).manual_seed(606)
    view = lambda q: torch.from_numpy(np.asarray(q, np.float64)).to(DEV).view(J, EPS, -1)
    sd = os_.double()
    R, F = (torch.zeros(len(LS), nW, J, EPS, 17, device=DEV) for _ in range(2))
    PR, PF = (torch.zeros(len(LS), nW, J, EPS, device=DEV, dtype=torch.float64) for _ in range(2))
    y1f, y0f = y1, y0

    def body(x, a):
        y = vmap(says_plain)(F_plain, torch.cat((norm(x), a), 2)) * y1f + y0f
        return x + y[..., :17], y[..., 17]

    t_s = time.time()
    x = view(o)
    for t in range(nW * WIN):
        w, l = divmod(t, WIN)
        z = SIG * torch.randn(J, EPS, 6, generator=gen, device=DEV)
        xf = x.float()
        a = rule(xf) + z
        if l == 0:
            for br, *bs in zip(envs[0]._bases, envs[1]._bases, envs[2]._bases):
                for b in bs:
                    b.data.qpos[:] = br.data.qpos
                    b.data.qvel[:] = br.data.qvel
                    b.data.qacc_warmstart[:] = br.data.qacc_warmstart
            for e in envs[1:]:
                e._episode_lengths[:] = 0
            u = torch.randn(J, EPS, 6, generator=gen, device=DEV)
            u = u / u.square().mean(2, True).sqrt()
            acts = [a + DEL * u, a - DEL * u]
            (_, _), (ds, dp) = torch.func.jvp(lambda q: body(xf, (a + q * u).clamp(-1, 1)), (torch.zeros(J, EPS, 1, device=DEV),), (torch.ones(J, EPS, 1, device=DEV),))
            pr = torch.zeros(J, EPS, device=DEV, dtype=torch.float64)
            pf = torch.zeros(J, EPS, device=DEV, dtype=torch.float64)
        else:
            acts = [rule(xs.float()) + z for xs in side]
            (_, _), (ds, dp) = torch.func.jvp(lambda q: body(q, (rule(q) + z).clamp(-1, 1)), (xf,), (ds,))
        pf += dp.double()
        o, _, _, _, _ = envs[0].step(a.clamp(-1, 1).flatten(0, 1).cpu().numpy())
        out = [e.step(b.clamp(-1, 1).flatten(0, 1).cpu().numpy()) for e, b in zip(envs[1:], acts)]
        x, side = view(o), [view(q[0]) for q in out]
        pr += (view(out[0][1]) - view(out[1][1]))[..., 0] / (2 * DEL)
        if l + 1 in LS:
            k = LS.index(l + 1)
            R[k, w] = ((side[0] - side[1]) / (2 * DEL) / sd).float()
            F[k, w] = ds / os_
            PR[k, w], PF[k, w] = pr, pf
    for e in envs:
        e.close()
    print(f"  walks in {time.time() - t_s:.0f}s (total {time.time() - t_start:.0f}s)")

    per = lambda q: q.permute(1, 0, 2).flatten(1)  # (W, J, E) -> (J, W*E)
    out = {}
    print("\n   L | size of effect, median start (rms over starts), median life: real, fitted | cosine, median start: median life (10%..90% of lives)"
          " | pay over L turns: corr fitted-real, median life (10%..90%); real on fitted; sd real, fitted")
    for k, L_ in enumerate(LS):
        nr, nf = per(R[k].norm(dim=3)), per(F[k].norm(dim=3))
        co = per((R[k] * F[k]).sum(3)) / (nr * nf).clamp(min=1e-12)
        a_, b_ = per(PR[k]), per(PF[k])
        ac, bc = a_ - a_.mean(1, True), b_ - b_.mean(1, True)
        cor = (ac * bc).sum(1) / (ac.norm(dim=1) * bc.norm(dim=1))
        reg = (ac * bc).sum(1) / bc.square().sum(1)
        q = lambda v: np.quantile(v.cpu().numpy(), (.5, .1, .9))
        c_, r_ = q(co.median(1).values), q(cor)
        print(f"  {L_:3d} | {float(nr.median(1).values.median()):7.2f} ({float(nr.square().mean(1).sqrt().median()):8.2f}), {float(nf.median(1).values.median()):7.2f} ({float(nf.square().mean(1).sqrt().median()):10.2f})"
              f" | {c_[0]:+.2f} ({c_[1]:+.2f}..{c_[2]:+.2f}) | {r_[0]:+.2f} ({r_[1]:+.2f}..{r_[2]:+.2f}); {float(reg.median()):+.2f}; {float(ac.std(1).median()):.2f}, {float(bc.std(1).median()):.2f}")
        ra = torch.stack([torch.stack((v.argsort(1).argsort(1).double(),))[0] for v in (a_, b_)])
        ra = ra - ra.mean(2, True)
        sp = (ra[0] * ra[1]).sum(1) / (ra[0].norm(dim=1) * ra[1].norm(dim=1))
        out[L_] = np.stack([cor.cpu().numpy(), sp.cpu().numpy(), reg.cpu().numpy(), co.median(1).values.cpu().numpy()])
    print("  rank correlation of the pay, median life: " + ", ".join(f"L={l}: {np.median(v[1]):+.2f}" for l, v in out.items()))
    np.savez("/var/tmp/oab/lead/carried_act.npz", names=[L["name"] for L in lives], **{f"L{l}": v for l, v in out.items()})
    print(f"Done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
