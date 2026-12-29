"""Do the critic's own misses already know of its error? (item 60; act-noise test of the twin critics of item 59)

With e = (true held worth) - V and p, q the old and new rule, the critic part of item 59 telescopes exactly:
    (d_q - d_p) . m = sum over q's places of [e(landing of q's act) - e(landing of p's act)].
Only the slope of e across landings an act makes counts, not its level. The rule's own act noise z makes such
landings every turn. To first order in the step D (mean change of act), at the places of the walk,
    critic part ~ E sum_i (z_i . D_i / sigma) * [m_{i+1} + ... + m_{i+L}],   L to the end,
which is the same as asking the miss m_k to be free of the trace of the act noise that led to its place.
The one-turn lesson never asks that. Here it is read, for the SAME critics as job 50036, from
    tape   : the rows the critic was taught on (all 40 episodes, and the last 10), exact noise replayed;
    fresh  : new walks of the same rule, never taught on (48 a life, noise drawn apart for each life).
m = r + V(next) - V(place) - (act term), the row miss the lesson itself uses. Read only: nothing is acted on.

How it will be read (fixed before the run; L = 32 is the main row, since a single act fades from the body by ~16):
  tape and fresh alike and well below nought : the tape holds the error, the lesson does not ask for it.
  fresh below nought, tape near nought       : the fit hides it on its own rows; it takes rows not taught on.
  both near nought with a tight spread       : not a first-order fault; it lives at the new places (or the bend).
Guesses: fresh OWN at L=32 about -400 (59 has -600 for the finite step); tape OWN about -150; TWIN about .75 of OWN.
"OWN plain" (Astra, added before the run; not the grade): the later misses without the act term, r + V' - V. The act
term has a mean of its own where acts are clipped, and on the tape it also holds the drift of the rule. The fresh plain
row is the clean read of the critic part. On the tape the rule was another and the step was picked from this same noise,
so tape against fresh alone cannot tell "hidden by the fit" from "another rule".
Null: the same sums with the noise of another episode (all lives share one noise stream, so lives are not
independent on the tape; the null's spread includes that).

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/misses_know_the_slope.py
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
    fit_twin("B", P_B, order_seed=29)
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
    gB_cal = slope_one(1, S_cal, m_cal, e_cal, h_cal_next)
    unit_A = 1.0 / gA_cal.square().mean((1, 2), True).sqrt().clamp(min=1e-8)
    unit_B = 1.0 / gB_cal.square().mean((1, 2), True).sqrt().clamp(min=1e-8)

    # --- 5. Read the misses against the act noise ---
    LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 1000)
    units = (unit_A, unit_B)

    def step_of(c, x, e, hn):
        m = rule(x)
        return (m + STEP_SIZE * slope_one(c, x, m, e, hn) * units[c]).clamp(-1, 1) - m

    def read(D, M, Zu, Ml=None):
        """D (J,E,H,6) step, M (J,E,H) misses, Zu (J,E,H,6) unit noise -> per life, per episode sums (J,E,1+len(LAGS))."""
        w = (D * Zu).sum(3).double() / SIG
        M = M.double()
        c0 = torch.cat((torch.zeros_like(M[..., :1]), M.cumsum(2)), 2)  # c0[k] = sum of M[:k]
        i = torch.arange(H_EP, device=DEV)
        out = [(w * (M if Ml is None else Ml.double())).sum(2)]
        for L_ in LAGS:
            out.append((w * (c0[..., (i + 1 + L_).clamp(max=H_EP)] - c0[..., i + 1])).sum(2))
        return torch.stack(out, 2)

    # tape: steps, misses and exact noise
    nE = N // H_EP
    assert nE * H_EP == N
    z_tape = replay_act_noise(seed=1, u_q=8, u_act=4, batch_size=256, total_timesteps=100000, act_dim=6, device=DEV, D=4, d_idx=0)
    for L in lives:
        assert L["seed"] == 1 and L["std"] == SIG
    # the noise is the right one: from the saved actor, the next act is mean + sigma z
    err = (rule(tS[:, N : N + 1])[:, 0] + SIG * z_tape[N]).clamp(-1, 1) - tA[:, N]
    print(f"[CHECK] replayed noise gives the act after the checkpoint: max |err| = {err.abs().max():.1e}")
    assert err.abs().max() < 1e-4
    torch.manual_seed(303)
    DT = [torch.cat([step_of(c, tS[:, k : k + 5000], SIG * torch.randn(J, 5000, 6, device=DEV), Hn_all[:, k : k + 5000])
                     for k in range(0, N, 5000)], 1).view(J, nE, H_EP, 6) for c in (0, 1)]

    def misses(c, x, xn, a, m, r, ht):
        P = P_crit[c]
        f = vmap(lambda p, ns, nsn, da, r_, h: r_ + bare_va_value_fn(tpl_va, p, nsn, h - 1) - bare_va_value_fn(tpl_va, p, ns, h)
                 - bare_va_da_fn(tpl_va, p, ns, h, da))
        return f(P, norm(x), norm(xn), a - m, r, ht)

    def landed(c, xn, r, ht):
        return r + vmap(lambda p, ns, h: bare_va_value_fn(tpl_va, p, ns, h))(P_crit[c], norm(xn), ht - 1)

    MT = [torch.cat([misses(c, *(q[:, k : k + 5000] for q in (tS, tN, tA, m_rows, tR, Ht_all))) for k in range(0, N, 5000)], 1).view(J, nE, H_EP) for c in (0, 1)]

    def told_pay(c, x, xn, r, ht):  # own-turn term: pay and V at the landing, less V at the place (a level that the noise is free of)
        return landed(c, xn, r, ht) - v_eval(P_crit[c], norm(x), ht)

    OT = [torch.cat([told_pay(c, *(q[:, k : k + 5000] for q in (tS, tN, tR, Ht_all))) for k in range(0, N, 5000)], 1).view(J, nE, H_EP) for c in (0, 1)]
    ZT = z_tape[:N].view(1, nE, H_EP, 6).expand(J, -1, -1, -1)

    # fresh walks of the standing rule
    EPF = 48
    t_sim = time.time()
    env = make_mujoco_vector_env("HalfCheetah-v4", J * EPF, num_threads=4)
    o = env.reset(seed=[90000 + k for k in range(J * EPF)])[0]
    gen = torch.Generator(device=DEV).manual_seed(4242)
    ZF = torch.randn(J, EPF, H_EP, 6, generator=gen, device=DEV)
    DF = [torch.empty(J, EPF, H_EP, 6, device=DEV) for _ in (0, 1)]
    MF = [torch.empty(J, EPF, H_EP, device=DEV) for _ in (0, 1)]
    OF = [torch.empty(J, EPF, H_EP, device=DEV) for _ in (0, 1)]
    GF = torch.zeros(J, EPF, device=DEV)
    x = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPF, 17)
    for t in range(H_EP):
        ht = torch.full((J, EPF, 1), float(H_EP - t), device=DEV)
        m = rule(x)
        a = (m + SIG * ZF[:, :, t]).clamp(-1, 1)
        e = SIG * torch.randn(J, EPF, 6, generator=gen, device=DEV)
        o, pay, _, trunc, info = env.step(a.flatten(0, 1).cpu().numpy())
        if t == H_EP - 1:
            assert np.all(trunc)  # V(., 0) = 0, so the last landing is never read
        xn = torch.from_numpy(np.asarray(o, np.float32)).to(DEV).view(J, EPF, 17)
        r = torch.from_numpy(np.asarray(pay, np.float32)).to(DEV).view(J, EPF)
        GF += r
        for c in (0, 1):
            DF[c][:, :, t] = step_of(c, x, e, ht - 1)
            MF[c][:, :, t] = misses(c, x, xn, a, m, r, ht)
            OF[c][:, :, t] = told_pay(c, x, xn, r, ht)
        x = xn
    env.close()
    print(f"  fresh walks: {EPF} a life in {time.time() - t_sim:.0f}s, standing pay {GF.mean():.0f} (total {time.time() - t_start:.0f}s)")
    for nm, M in (("tape", MT), ("fresh", MF)):
        print(f"  row miss [{nm}]: rms " + ", ".join(f"{float(M[c].square().mean((1, 2)).sqrt().median()):.2f}" for c in (0, 1))
              + " | sum an episode, median life " + ", ".join(f"{float(M[c].sum(2).mean(1).median()):+.0f}" for c in (0, 1)))

    log = open(sorted(glob.glob("/home/marvin/.local/state/mlqueue/attempts/43213/*stdout*") or glob.glob("/home/marvin/.local/state/mlqueue/attempts/43213/*"))[0], errors="ignore").read()
    c59 = {}
    for l in log.split("--- Per-life breakdown")[-1].splitlines():
        f = l.replace("|", " ").split()
        if len(f) == 13 and f[0] in {L["name"] for L in lives}:
            c59[f[0]] = float(f[5])
    ref = np.array([c59.get(L["name"], np.nan) for L in lives])
    print(f"  item 59's critic part (OWN) read back for {np.isfinite(ref).sum()} lives, mean {np.nanmean(ref):+.0f}")

    keep = {}
    print("\nSums an episode for the .1 step, first order. 'own turn' = the critic's promise read off real landings; L = later misses. mean +- SE over lives (median)")
    for nm, D, M, O, Zu, eps in (("tape all 40", DT, MT, OT, ZT, slice(0, nE)), ("tape last 10", DT, MT, OT, ZT, slice(nE - 10, nE)), ("fresh 48", DF, MF, OF, ZF, slice(0, EPF))):
        for who in ("OWN", "TWIN", "OWN plain"):
            def both(Zq):
                return sum(read(D[c][:, eps], (O if who == "OWN plain" else M)[1 - c if who == "TWIN" else c][:, eps], Zq[:, eps], O[1 - c if who == "TWIN" else c][:, eps]) for c in (0, 1)) / 2
            v = both(Zu)
            per = v.mean(1).cpu().numpy()                                       # (J, 1+L)
            within = (v.std(1) / v.shape[1] ** .5).cpu().numpy()
            nul = np.stack([both(Zu.roll(s, 1)).mean(1).cpu().numpy() for s in range(1, 10)])
            keep[f"{nm}|{who}"] = per
            print(f"\n  {nm:12s} {who}")
            for k, lab in enumerate(["own turn"] + [f"L={l}" for l in LAGS]):
                q = per[:, k]
                ok = np.isfinite(ref)
                cr = np.corrcoef(q[ok], ref[ok])[0, 1]
                print(f"    {lab:9s} {q.mean():+7.0f} +- {q.std(ddof=1) / J ** .5:4.0f} ({np.median(q):+6.0f}) | below 0 in {(q < 0).sum():2d}/{J} | one life's own SE, median {np.median(within[:, k]):5.0f}"
                      f" | null mean {nul[:, :, k].mean():+5.0f}, sd of its 23-life mean {nul[:, :, k].mean(1).std(ddof=1):4.0f} | corr with 59 {cr:+.2f}")
    np.savez("/var/tmp/oab/lead/misses_know_the_slope.npz", names=[L["name"] for L in lives], ref=ref, **{k.replace(" ", "_").replace("|", "_"): v for k, v in keep.items()})
    print(f"\nDone in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
