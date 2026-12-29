"""Why is the body's evidence ten times too sure of its slopes? (item 86; same set-up as body_slope_evidence.py)

Three suspects. (1) Kinks: at a contact the slope jumps and no smooth belief allows for it. Rows are split by whether the
simulator's slope at +-.02 and at +-.005 agree within a tenth ("smooth") or not. (2) Rows lived one after another share one
error of the net, so 40,000 rows count for fewer; then the LEVEL is too sure as well: foretold spread of the net's miss on
the next 2,000 rows (noise + evidence) against the real miss. (3) What is left on smooth rows, with levels right: the
features move with training and the belief holds them fixed. No act is chosen by any of this.

Guesses (lead, before the run): true / foretold slope error 6 on smooth rows, 15 on the others; smooth rows are 60% of all;
real / foretold miss on the next rows 1.5.
Read: smooth ratio under 3 -> kinks are the cause; smooth ratio 6 or more and level ratio under 2 -> the fixed features are
the main suspect, try all weights next; level ratio over 3 -> the rows are counted too high, mend that first.

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/body_evidence_size.py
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


    # --- 2. What the last layer has seen ---
    t_s = time.time()
    last = [m for m in F_plain if m.endswith(".weight")][-1].rsplit(".", 1)[0]
    trunk = nn.Sequential(*list(tpl_plain.children())[: int(last)])
    P_tr = {n: v for n, v in F_plain.items() if not n.startswith(last + ".")}
    feat1 = lambda p, x: torch.cat((functional_call(trunk, (p, {}), (x,)), torch.ones_like(x[..., :1])), -1)
    f0 = vmap(feat1)(P_tr, x_all[:, :512])
    W = torch.cat((F_plain[last + ".weight"], F_plain[last + ".bias"][..., None]), 2)
    whole = vmap(says_plain)(F_plain, x_all[:, :512])
    assert (torch.einsum("jok,jnk->jno", W, f0) - whole).abs().max() < 1e-3, "features do not give the net back"
    K = f0.shape[2]
    G = torch.zeros(J, K, K, device=DEV, dtype=torch.float64)
    FY = torch.zeros(J, K, 18, device=DEV, dtype=torch.float64)
    YY = torch.zeros(J, 18, device=DEV, dtype=torch.float64)
    for c in range(0, N, 4000):
        f = vmap(feat1)(P_tr, x_all[:, c : c + 4000][:, : N - c]).double()
        y = y_all[:, c : c + 4000][:, : N - c].double()
        G += f.transpose(1, 2) @ f
        FY += f.transpose(1, 2) @ y
        YY += y.square().sum(1)
    lam, Q = torch.linalg.eigh(G)
    lam = lam.clamp(min=0.0)  # (J, K)
    b = Q.transpose(1, 2) @ FY  # (J, K, 18)
    al = torch.ones(J, 1, 18, device=DEV, dtype=torch.float64)
    be = 1.0 / y_all[:, :N].double().sub(vmap(says_plain)(F_plain, x_all[:, :N]).double()).square().mean(1, True)
    for it in range(200):  # MacKay's fixed point for the largest evidence
        old = al.clone(), be.clone()
        post = be * lam[..., None] + al
        w = be * b / post
        eff = (be * lam[..., None] / post).sum(1, True)
        miss = (YY[:, None] - 2 * (w * b).sum(1, True) + (lam[..., None] * w.square()).sum(1, True)).clamp(min=1e-9)
        al, be = eff / w.square().sum(1, True), (N - eff) / miss
    drift = max(float((al / old[0]).log().abs().max()), float((be / old[1]).log().abs().max()))
    cov = 1.0 / (be * lam[..., None] + al)  # (J, K, 18) in the eigenbasis
    print(f"  evidence: weights in use, median {float(eff.median()):.0f} of {K}; noise sd (normalised), median {float(be.pow(-.5).median()):.4f}; last change {drift:.1e} ({time.time() - t_s:.0f}s)")

    # --- 3. Slopes at rows of the tape: foretold sizes, fitted slopes ---
    n_r, DELS = 128, (0.02, 0.005)
    gen = torch.Generator(device=DEV).manual_seed(707)
    at = torch.randint(N, (J, n_r), generator=gen, device=DEV)
    s, a = tS[lane, at], tA[lane, at]
    ns, m0 = norm(s), rule(s)
    free = (a.abs() < 1).float()
    f_all = lambda q: torch.cat((vmap(feat1)(P_tr, torch.cat((q, a + free * (call_act(P_act, q).clamp(-1, 1) - m0)), 2)),
                                 vmap(says_plain)(F_plain, torch.cat((q, a + free * (call_act(P_act, q).clamp(-1, 1) - m0)), 2))), 2)
    var, fit, tru, tru2 = (torch.zeros(J, n_r, 17, 18, device=DEV, dtype=torch.float64) for _ in range(4))
    steep_f = torch.zeros(J, n_r, 17, device=DEV, dtype=torch.float64)
    for c in range(17):
        e_c = torch.zeros_like(ns); e_c[..., c] = 1.0
        d = torch.func.jvp(f_all, (ns,), (e_c,))[1].double()
        var[:, :, c] = (d[..., :K] @ Q).square() @ cov
        fit[:, :, c] = d[..., K:]
        steep_f[:, :, c] = d[..., :K].norm(dim=2)

    # --- 4. The same slopes in the simulator ---
    env = make_mujoco_vector_env("HalfCheetah-v4", J * n_r, num_threads=4)
    env.reset(seed=[0] * (J * n_r))
    y0d, y1d, sd = y0.double(), y1.double(), os_.double()

    def real(q, act):
        flat = q.reshape(-1, 17).cpu().numpy()
        for b_, r_ in zip(env._bases, flat):
            b_.data.qpos[0] = 0.0
            b_.data.qpos[1:] = r_[:8]
            b_.data.qvel[:] = r_[8:]
            b_.data.qacc_warmstart[:] = 0.0
        env._episode_lengths[:] = 0
        o, r, _, _, _ = env.step(act.flatten(0, 1).cpu().numpy())
        o = torch.from_numpy(np.asarray(o, np.float64).copy()).to(DEV).view(J, n_r, 17)
        r = torch.from_numpy(np.asarray(r, np.float64).copy()).to(DEV).view(J, n_r, 1)
        return torch.cat((o, r), 2)

    land = real(s.double(), a)
    gap = (land - torch.cat((tN[lane, at], tR[lane, at][..., None]), 2).double()).abs()
    print(f"  simulator set at the rows gives the row back: median gap {float(gap.median()):.1e}, 99% {float(gap.flatten()[::7].quantile(.99)):.1e}")
    for DEL, store in zip(DELS, (tru, tru2)):
        for c in range(17):
            out = []
            for sg in (1.0, -1.0):
                q = s.double().clone()
                q[..., c] += sg * DEL * sd[..., c]
                act = (a + free * (call_act(P_act, ((q - om.double()) / sd).clamp(-10, 10).float()).clamp(-1, 1) - m0)).clamp(-1, 1)
                out.append((real(q, act), q))
            (p_, qp), (m_, qm) = out
            d = (p_ - m_) / (2 * DEL)
            d[..., :17] -= (qp - qm) / (2 * DEL)
            store[:, :, c] = d / y1d
    env.close()

    # --- 5. Read ---
    # level: the evidence read of the next 2,000 rows (posterior mean of the last layer), against its foretold spread
    fx = vmap(feat1)(P_tr, x_all[:, N:]).double() @ Q
    w = be * b / (be * lam[..., None] + al)
    lev = (fx @ w - y_all[:, N:].double()).square()
    said = 1 / be + fx.square() @ cov
    noise_only = (1 / be).expand_as(said)
    err, say = (fit - tru2).square().sum(3), var.sum(3)
    e20 = (fit - tru).square().sum(3)
    gap = (tru - tru2).square().sum(3).sqrt() / tru2.square().sum(3).sqrt().clamp(min=1e-9)
    sm = gap < 0.1
    q = lambda v: "med {:+.2f} (10%..90% {:+.2f}..{:+.2f})".format(*np.quantile(np.asarray([float(z) for z in v]), (.5, .1, .9)))
    pick = lambda v, m: [v[j][m[j]].median() for j in range(J)]
    print(f"\n  smooth slopes (the two step sizes agree within .1): {float(sm.float().mean()):.2f} of all")
    for nm, m in (("all", torch.ones_like(sm)), ("smooth", sm), ("not smooth", ~sm)):
        big = [((err[j][m[j]].mean() / say[j][m[j]].mean()) ** .5) for j in range(J)]
        rel = [1 - (fit - tru2)[j][m[j]].square().sum() / tru2[j][m[j]].square().sum() for j in range(J)]
        print(f"  {nm:11s}: true / foretold slope error, median slope {q(pick((err / say).sqrt(), m))} | by mean squares {q(big)} | slopes explained {q(rel)}")
    print(f"  share of the whole squared slope error on not-smooth slopes: {q([(err[j] * (~sm[j])).sum() / err[j].sum() for j in range(J)])}")
    print(f"  level, next 2,000 rows: real / foretold miss by mean squares {q((lev.mean((1, 2)) / said.mean((1, 2))).sqrt())} | evidence's part of the foretold {q(1 - noise_only.mean((1, 2)) / said.mean((1, 2)))}")
    print(f"  level, own rows: rms miss of the net {q((vmap(says_plain)(F_plain, x_all[:, :N]).sub(y_all[:, :N])).square().mean((1, 2)).sqrt())}")
    # how alike are the misses of rows that follow one another?
    mis = (vmap(says_plain)(F_plain, x_all[:, :N]) - y_all[:, :N])
    ac = [((mis[:, l:] * mis[:, :-l]).mean((1, 2)) / mis.square().mean((1, 2))) for l in (1, 2, 5, 20)]
    print("  likeness of misses 1, 2, 5, 20 turns apart: " + ", ".join(f"{float(v.median()):+.2f}" for v in ac))
    print(f"Done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
