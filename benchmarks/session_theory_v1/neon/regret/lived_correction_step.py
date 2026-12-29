"""Does the lived correction make a better step? (item 65; the lesson of item 61 in its quietest form)

Item 62: the critic's misses follow the act noise that led to them. So the true slope is
    g(s) + k(s) / sigma,   where   E[later misses | s, z] = b(s) + k(s) . z,
g the critic's landing slope. Here k is learnt from lived rows and the step along g + k / sigma is really taken.
k is the posterior mean of a linear reading with features z, (place x z) and (g . z): three groups, each with its
own prior width, all widths and the noise fitted by the evidence of the rows, per life. So the rows say how much
to believe; no weight is set by hand. If they say nothing, k = 0 and the step is the critic's own.
The (g . z) weight is the share of the slope that is false; it alone would only shorten the step, and all steps are
put to the same size here (rms .1 before clipping), so a gain can only come from turning it.

Arms, all from the same critic A of job 50036: own slope; corrected with the tape's rows, L = 4 and L = 32 later
misses; corrected with 48 fresh walks of the standing rule, L = 4 and L = 32 (rows no agent would have for free: a
ceiling on what the present reading could do). Gains by 24 real episodes a life, same noise for every arm. L is a
probe of the measurement, not a part of a method. Nothing is rolled in the learnt body.

Read (fixed before the run): a corrected step is better if its paired gain over the own step is above 2 SE.
  tape better            : one tape is enough; build the lesson into the critic.
  only fresh better      : right correction, too few rows of the present rule in one life.
  neither better         : in this linear form the noise eats it; do not build it.
Guesses: share of the slope that is false, fresh L=32, about .4; gain over own: tape 0 +- 60, fresh +50.

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/lived_correction_step.py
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

    # --- 2. Fit TWO independent bare_1side critics A and B (different birth seeds + row-order seeds) ---
    t_c0 = time.time()
    torch.manual_seed(101)
    with torch.enable_grad():
        va_A_list = [BareVANet(17, 6, 256).to(DEV) for _ in range(J)]
    P_A = {k: v.detach().clone() for k, v in stack_module_state(va_A_list)[0].items()}
    tpl_va = va_A_list[0]
    del va_A_list

    torch.manual_seed(202)
    with torch.enable_grad():
        va_B_list = [BareVANet(17, 6, 256).to(DEV) for _ in range(J)]
    P_B = {k: v.detach().clone() for k, v in stack_module_state(va_B_list)[0].items()}
    del va_B_list
    torch.cuda.empty_cache()

    w0_A = P_A["v_net.0.weight"].flatten(1)
    w0_B = P_B["v_net.0.weight"].flatten(1)
    init_cos = (w0_A * w0_B).sum(1) / (w0_A.norm(dim=1) * w0_B.norm(dim=1))
    assert float(init_cos.abs().max().item()) < 0.15, f"Init weights unexpectedly correlated: {init_cos.abs().max()}"
    print(f"  init check: mean cos(v_net.0.weight A, B) = {init_cos.mean():+.4f} (max |cos| = {init_cos.abs().max():.4f})")

    def loss_1s(p, ns, nsn, a, mc, r, ht, hn):
        vt = bare_va_value_fn(tpl_va, p, ns, ht)
        vn = bare_va_value_fn(tpl_va, p, nsn, hn).detach()
        da = bare_va_da_fn(tpl_va, p, ns, ht, a - mc)
        res = vt + da - r - vn
        reg = sum(v.square().sum() for k, v in p.items() if k.endswith(".weight") and v.ndim >= 2)
        return 0.5 * res.square().mean() + 0.5 * L2_LAMBDA * reg

    def fit_twin(name, P_dict, order_seed):
        tc = time.time()
        g_fn = vmap(torch.func.grad(loss_1s))
        M1 = {k: torch.zeros_like(v) for k, v in P_dict.items()}
        M2 = {k: torch.zeros_like(v) for k, v in P_dict.items()}
        gen = torch.Generator(device=DEV).manual_seed(order_seed)
        for t in range(1, CRITIC_STEPS + 1):
            at = torch.randint(N, (J, CRITIC_BATCH), generator=gen, device=DEV)
            lr = 1e-3 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / CRITIC_STEPS)) + 1e-5
            g = g_fn(P_dict, tNS[lane, at], tNSn[lane, at], tA[lane, at], m_rows[lane, at],
                     tR[lane, at], Ht_all[lane, at], Hn_all[lane, at])
            adam_step(P_dict, g, M1, M2, t, lr, grad_clip=10.0)
        del M1, M2, g_fn
        torch.cuda.empty_cache()
        print(f"    fit[{name}] {CRITIC_STEPS} steps (B={CRITIC_BATCH}, order_seed={order_seed}) in {time.time() - tc:.1f}s")

    fit_twin("A", P_A, order_seed=17)
    print(f"  both critics trained in {time.time() - t_c0:.1f}s")

    P_crit = (P_A, P_B)
    v_eval = vmap(lambda p, ns, h: bare_va_value_fn(tpl_va, p, ns, h))

    # --- 4. Slopes, slope cosine on S_cal, value correlation on S_cal, and newborn-net random step ---
    def eval_V(c, x, h_scalar):
        if h_scalar <= 0.0:
            return torch.zeros(x.shape[:2], device=DEV)
        ht = torch.full((*x.shape[:2], 1), h_scalar, device=DEV)
        return v_eval(P_crit[c], norm(x), ht)

    def told(c, x, u, h_next_scalar):
        y = body_plain(torch.cat((norm(x), u.clamp(-1, 1)), 2))
        return y[..., 17] + eval_V(c, x + y[..., :17], h_next_scalar)

    def slope_one(c, x, m, e, h_next_tensor):
        g = 0
        for z in (e, -e):
            with torch.enable_grad():
                u = (m + z).requires_grad_()
                y = body_plain(torch.cat((norm(x), u.clamp(-1, 1)), 2))
                x1 = x + y[..., :17]
                v = v_eval(P_crit[c], norm(x1), h_next_tensor)
                g = g + torch.autograd.grad((y[..., 17] + v).sum(), u)[0] / 2
        return g

    S_cal = tS[:, N - 5000 : N]
    m_cal = rule(S_cal)
    h_cal_cur = (H_EP - (torch.arange(5000, device=DEV) % H_EP)).float()[None, :, None].expand(J, 5000, 1)
    h_cal_next = h_cal_cur - 1.0
    torch.manual_seed(101)
    e_cal = SIG * torch.randn_like(m_cal)
    gA_cal = slope_one(0, S_cal, m_cal, e_cal, h_cal_next)
    unit_A = 1.0 / gA_cal.square().mean((1, 2), True).sqrt().clamp(min=1e-8)

    # --- 5. Rows: slope, misses, noise ---
    LS = (4, 32)
    nE = N // H_EP
    z_tape = replay_act_noise(seed=1, u_q=8, u_act=4, batch_size=256, total_timesteps=100000, act_dim=6, device=DEV, D=4, d_idx=0)
    for L in lives:
        assert L["seed"] == 1 and L["std"] == SIG
    err = (rule(tS[:, N : N + 1])[:, 0] + SIG * z_tape[N]).clamp(-1, 1) - tA[:, N]
    assert err.abs().max() < 1e-4

    def misses(x, xn, a, m, r, ht):
        f = vmap(lambda p, ns, nsn, da, r_, h: r_ + bare_va_value_fn(tpl_va, p, nsn, h - 1) - bare_va_value_fn(tpl_va, p, ns, h)
                 - bare_va_da_fn(tpl_va, p, ns, h, da))
        return f(P_A, norm(x), norm(xn), a - m, r, ht)

    def later(M):  # (J, E, H) -> sums of the next L misses inside the episode
        c0 = torch.cat((torch.zeros_like(M[..., :1]), M.cumsum(2)), 2).double()
        c0[..., 1:] = M.double().cumsum(2)
        i = torch.arange(H_EP, device=DEV)
        return [(c0[..., (i + 1 + L_).clamp(max=H_EP)] - c0[..., i + 1]).flatten(1) for L_ in LS]

    torch.manual_seed(303)
    five = range(0, N, 5000)
    gT = torch.cat([slope_one(0, tS[:, k : k + 5000], rule(tS[:, k : k + 5000]), SIG * torch.randn(J, 5000, 6, device=DEV), Hn_all[:, k : k + 5000]) for k in five], 1)
    MT = torch.cat([misses(*(q[:, k : k + 5000] for q in (tS, tN, tA, m_rows, tR, Ht_all))) for k in five], 1).view(J, nE, H_EP)
    ZT = z_tape[:N].view(1, N, 6).expand(J, -1, -1)

    EPF = 48
    t_sim = time.time()
    env = make_mujoco_vector_env("HalfCheetah-v4", J * EPF, num_threads=4)
    o = env.reset(seed=[90000 + k for k in range(J * EPF)])[0]
    gen = torch.Generator(device=DEV).manual_seed(4242)
    ZF = torch.randn(J, EPF, H_EP, 6, generator=gen, device=DEV)
    SF, gF = torch.empty(J, EPF, H_EP, 17, device=DEV), torch.empty(J, EPF, H_EP, 6, device=DEV)
    MF = torch.empty(J, EPF, H_EP, device=DEV)
    x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPF, 17)
    for t in range(H_EP):
        ht = torch.full((J, EPF, 1), float(H_EP - t), device=DEV)
        m = rule(x)
        a = (m + SIG * ZF[:, :, t]).clamp(-1, 1)
        SF[:, :, t] = x
        gF[:, :, t] = slope_one(0, x, m, SIG * torch.randn(J, EPF, 6, generator=gen, device=DEV), ht - 1)
        o, pay, _, _, _ = env.step(a.flatten(0, 1).cpu().numpy())
        xn = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPF, 17)
        MF[:, :, t] = misses(x, xn, a, m, torch.from_numpy(np.asarray(pay, np.float32)).to(DEV).view(J, EPF), ht)
        x = xn
    env.close()
    print(f"  fresh walks in {time.time() - t_sim:.0f}s (total {time.time() - t_start:.0f}s)")

    # --- 6. The reading: posterior mean with widths set by the evidence ---
    g_rms = 1.0 / unit_A  # (J, 1, 1)

    def feats(x, g, z):
        ns = norm(x)
        return torch.cat((z, (ns[..., :, None] * z[..., None, :]).flatten(-2), (g / g_rms * z).sum(-1, keepdim=True)), -1).double()

    group = torch.tensor([0] * 6 + [1] * 102 + [2], device=DEV)
    ng = torch.bincount(group).double()

    def learn(x, g, z, ys):
        n = x.shape[1]
        A, C = torch.zeros(J, 109, 109, dtype=torch.float64, device=DEV), torch.zeros(J, 18, 18, dtype=torch.float64, device=DEV)
        base = lambda k: torch.cat((torch.ones(J, min(8000, n - k), 1, device=DEV), norm(x[:, k : k + 8000])), 2).double()
        for k in range(0, n, 8000):
            f, b_ = feats(x[:, k : k + 8000], g[:, k : k + 8000], z[:, k : k + 8000]), base(k)
            A += f.mT @ f
            C += b_.mT @ b_
        out = []
        for y in ys:
            by = sum(base(k).mT @ y[:, k : k + 8000, None] for k in range(0, n, 8000))
            w0 = torch.linalg.solve(C + 1e-6 * n * torch.eye(18, device=DEV, dtype=torch.float64), by)
            y = torch.cat([y[:, k : k + 8000] - (base(k) @ w0)[..., 0] for k in range(0, n, 8000)], 1)
            fy = sum(feats(x[:, k : k + 8000], g[:, k : k + 8000], z[:, k : k + 8000]).mT @ y[:, k : k + 8000, None] for k in range(0, n, 8000))[..., 0]
            yy = y.square().sum(1)
            s2 = yy / n
            tau = (s2[:, None] / n * 10).expand(J, 3).clone()          # prior variance of a weight, per group
            for _ in range(500):                                        # EM on the evidence
                P = A / s2[:, None, None] + torch.diag_embed(1.0 / tau[:, group])
                V = torch.linalg.inv(P)
                mu = (V @ (fy / s2[:, None])[..., None])[..., 0]
                e2 = mu.square() + V.diagonal(dim1=1, dim2=2)
                tau = torch.stack([(e2 * (group == q)).sum(1) / ng[q] for q in range(3)], 1).clamp(min=1e-12)
                res = yy - 2 * (mu * fy).sum(1) + (mu[:, None] @ A @ mu[..., None])[:, 0, 0] + (A * V).sum((1, 2))
                s2 = res / n
            out.append((mu, V.diagonal(dim1=1, dim2=2).sqrt()))
        return out

    t_l = time.time()
    fits = {}
    for nm, args in (("tape", (tS[:, :N], gT, ZT, later(MT))), ("fresh", (SF.flatten(1, 2), gF.flatten(1, 2), ZF.flatten(1, 2), later(MF)))):
        for L_, f in zip(LS, learn(*args)):
            fits[f"{nm} L={L_}"] = f
    print(f"  readings in {time.time() - t_l:.0f}s (total {time.time() - t_start:.0f}s)")

    def corrected(mu, x, g):  # g + k / sigma
        ns = torch.cat((torch.ones_like(x[..., :1]), norm(x)), -1)
        W = torch.cat((mu[:, :6].view(J, 1, 6), mu[:, 6:108].view(J, 17, 6)), 1).float()
        return g + (ns @ W + mu[:, 108].float()[:, None, None] * g / g_rms) / SIG

    arms = ["own"] + list(fits)
    dirs = {"own": lambda x, g: g} | {k: (lambda x, g, mu=v[0]: corrected(mu, x, g)) for k, v in fits.items()}
    units = {}
    for k in arms:
        d = dirs[k](S_cal, gA_cal)
        units[k] = 1.0 / d.square().mean((1, 2), True).sqrt()
        cs = (d * gA_cal).sum((1, 2)) / (d.norm(dim=(1, 2)) * gA_cal.norm(dim=(1, 2)))
        if k != "own":
            mu, sd = fits[k]
            share = -(mu[:, 108] / SIG / g_rms[:, 0, 0].double()).cpu().numpy()
            print(f"  {k:11s}: share of the slope read as false: mean {share.mean():+.2f} med {np.median(share):+.2f} | cos(corrected, own) med {float(cs.median()):+.2f} (min {float(cs.min()):+.2f})"
                  f" | size of corrected over own, med {float((units['own'] / units[k]).median()):.2f}")

    # --- 7. The real gain of each step ---
    env = make_mujoco_vector_env("HalfCheetah-v4", J * EPS, num_threads=4)
    Z = torch.randn(H_EP, 2, 1, EPS, 6, generator=torch.Generator(device=DEV).manual_seed(9), device=DEV) * SIG
    G = {}
    for k in ["standing"] + arms:
        o = env.reset(seed=[5000 + e for _ in range(J) for e in range(EPS)])[0]
        acc = np.zeros(J * EPS)
        for t in range(H_EP):
            x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPS, 17)
            m = rule(x)
            if k != "standing":
                g = slope_one(0, x, m, Z[t, 1].expand(J, EPS, 6), torch.full((J, EPS, 1), float(H_EP - 1 - t), device=DEV))
                m = (m + STEP_SIZE * dirs[k](x, g) * units[k]).clamp(-1, 1)
            o, pay, _, _, _ = env.step((m + Z[t, 0]).clamp(-1, 1).flatten(0, 1).cpu().numpy())
            acc += pay
        G[k] = acc.reshape(J, EPS).mean(1)
    env.close()
    say = lambda v: f"{v.mean():+6.0f} +- {v.std(ddof=1) / J ** .5:4.0f} ({np.median(v):+6.0f})"
    print(f"\nReal gain an episode of each .1 step, 23 lives; standing pay {G['standing'].mean():.0f}  (job 50036 had own = +129 +- 65)")
    for k in arms:
        d = G[k] - G["own"]
        print(f"  {k:11s} gain {say(G[k] - G['standing'])}" + ("" if k == "own" else f" | over own {say(d)} | better in {(d > 0).sum()}/{J}"))
    np.savez("/var/tmp/oab/lead/lived_correction_step.npz", names=[L["name"] for L in lives], **{k.replace(" ", "_").replace("=", ""): v for k, v in G.items()})
    print(f"Done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
