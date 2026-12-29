"""How much of the rule's own act noise does it take to bring two near walks together again? (item 73)

One act of the standing rule is moved by one sigma a joint (random direction u). Over the next k turns shifts c_i of
the acts are to close the gap. To first order along the real walk the gap follows D <- A D - B c, A the one-turn
derivative with the rule reacting, B that in the act, both of the learnt one-turn body at REAL places. The least
I = sum |c_i|^2 / sigma^2 that closes it is a least-norm solve. A second figure: the part of the gap left if only
I = 1 may be spent. Checked in the simulator: act moved by .2 sigma, the solved shifts added to the rule's acts, same noise.
Measurement of a distance between places; it picks no act for any agent.

23 lives, ep 39, 24 walks, 15 starts a walk. Guesses, fixed before the run: median I to close: 100 at k = 4, 15 at k = 8;
gap left with I = 1: .6 at k = 8; in the simulator the k = 4 shifts leave .4 of the unshifted gap.
Read, for a shift of one sigma: median I at the best k below 4 -> the bound of item 73 bites, go on to a lesson with it;
above 100 -> empty as it stands, drop exact merging; between -> only small shifts are tied, say how small.

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/merge_cost.py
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



    # --- 2. Base walks, with the simulator's state kept at every start ---
    WIN, KS, K = 64, (3, 4, 6, 8, 12), 12
    nW, nE = H_EP // WIN, J * EPS
    base = make_mujoco_vector_env("HalfCheetah-v4", nE, num_threads=4)
    o = base.reset(seed=[70000 + k for k in range(nE)])[0]
    gen = torch.Generator(device=DEV).manual_seed(606)
    ten = lambda q: torch.from_numpy(np.asarray(q, np.float64)).to(DEV).view(J, EPS, -1)
    X, Zs, saved = {}, {}, {}
    for t in range((nW - 1) * WIN + K + 1):
        w, l = divmod(t, WIN)
        z = SIG * torch.randn(J, EPS, 6, generator=gen, device=DEV)
        x = ten(o)
        if l == 0:
            saved[w] = [(e.data.qpos.copy(), e.data.qvel.copy(), e.data.qacc_warmstart.copy()) for e in base._bases]
        if l <= K:
            X[w, l], Zs[w, l] = x, z
        o = base.step((rule(x.float()) + z).clamp(-1, 1).flatten(0, 1).cpu().numpy())[0]
    print(f"  base walks (total {time.time() - t_start:.0f}s)")

    # --- 3. One-turn derivatives at the real places, normalised coordinates ---
    def turn(x, da, z):  # normalised next place
        a = (rule(x) + z + da).clamp(-1, 1)
        y = vmap(says_plain)(F_plain, torch.cat((norm(x), a), 2)) * y1 + y0
        return (x + y[..., :17]) / os_

    def derivs(x, z):
        x = x.float()
        zero = torch.zeros(J, EPS, 6, device=DEV)
        A = [torch.func.jvp(lambda q: turn(q, zero, z), (x,), ((torch.eye(17, device=DEV)[i] * os_).expand_as(x),))[1] for i in range(17)]
        B = [torch.func.jvp(lambda q: turn(x, q, z), (zero,), (torch.eye(6, device=DEV)[i].expand_as(zero),))[1] for i in range(6)]
        return torch.stack(A, 3).double(), torch.stack(B, 3).double()  # (J, E, 17, 17), (J, E, 17, 6)

    u = torch.randn(nW, J, EPS, 6, generator=gen, device=DEV).double()
    u = u / u.square().mean(3, True).sqrt()
    cost = torch.full((len(KS), nW, J, EPS), float("nan"), device=DEV, dtype=torch.float64)
    left, unsh = torch.zeros_like(cost), torch.zeros_like(cost)
    shifts = {}
    for w in range(nW):
        AB = [derivs(X[w, l], Zs[w, l]) for l in range(K + 1)]
        D = SIG * (AB[0][1] @ u[w][..., None])                 # the gap after the moved act
        M = torch.zeros(J, EPS, 17, 0, device=DEV, dtype=torch.float64)
        for k in range(1, K + 1):
            A, B = AB[k]
            D, M = A @ D, torch.cat((A @ M, B), 3)
            if k in KS:
                q = KS.index(k)
                U, S, Vh = torch.linalg.svd(M, full_matrices=False)
                r = (U.mT @ D)[..., 0]
                ok = S > 1e-9 * S[..., :1]
                c = Vh.mT @ torch.where(ok, r / S.clamp(min=1e-300), torch.zeros_like(r))[..., None]
                cost[q, w] = c.square().sum((2, 3)) / SIG ** 2
                lo, hi = torch.full_like(cost[q, w], -40.0), torch.full_like(cost[q, w], 40.0)
                for _ in range(60):                             # ridge at which the spend is I = 1
                    mid = (lo + hi) / 2
                    sp = (r * S / (S ** 2 + mid.exp()[..., None])).square().sum(2) / SIG ** 2
                    lo, hi = torch.where(sp > 1, mid, lo), torch.where(sp > 1, hi, mid)
                lam = hi.exp()[..., None]
                rest = ((r * lam / (S ** 2 + lam)).square().sum(2) + (D[..., 0].square().sum(2) - r.square().sum(2)).clamp(min=0)).sqrt()
                unsh[q, w] = D[..., 0].norm(dim=2)
                left[q, w] = torch.where(cost[q, w] <= 1, torch.zeros_like(rest), rest / unsh[q, w])
                shifts[w, k] = c.view(J, EPS, k, 6)
    print(f"  solves (total {time.time() - t_start:.0f}s)")

    # --- 4. In the simulator: moved act .2 sigma, with and without the shifts ---
    FR, CK = .2, (4, 8)
    side = make_mujoco_vector_env("HalfCheetah-v4", nE, num_threads=4)
    side.reset(seed=[0] * nE)

    def run(w, k, shift):
        for e, (qp, qv, wa) in zip(side._bases, saved[w]):
            e.data.qpos[:], e.data.qvel[:], e.data.qacc_warmstart[:] = qp, qv, wa
        side._episode_lengths[:] = 0
        a = rule(X[w, 0].float()) + Zs[w, 0] + (FR * SIG * u[w]).float()
        for l in range(k + 1):
            y = ten(side.step(a.clamp(-1, 1).flatten(0, 1).cpu().numpy())[0])
            if l < k:
                a = rule(y.float()) + Zs[w, l + 1] - ((FR * shifts[w, k][:, :, l]).float() if shift else 0)
        return ((y - (X[w, k + 1] if k + 1 <= K else None)) / os_).norm(dim=2)

    real = {(k, sh): torch.stack([run(w, k, sh) for w in range(nW)]) for k in CK for sh in (False, True)}
    side.close(); base.close()

    per = lambda q: q.permute(1, 0, 2).flatten(1).cpu().numpy()   # (J, starts)
    print("\n  k | I to close a one-sigma move: median start, median life (10%..90% of lives); quarter of starts below; share of starts with I < 4 | part of the gap left with I = 1")
    for q, k in enumerate(KS):
        cst, lf = per(cost[q]), per(left[q])
        m = np.median(cst, 1)
        print(f"  {k:2d} | {np.median(m):9.1f} ({np.quantile(m, .1):.1f}..{np.quantile(m, .9):.1f}); {np.median(np.quantile(cst, .25, 1)):9.1f}; {np.mean(cst < 4):.2f} | {np.median(np.median(lf, 1)):.2f}")
    bst = per(cost.min(0).values)
    print(f"  best k at each start: median {np.median(np.median(bst, 1)):.1f}, share below 4: {np.mean(bst < 4):.2f}")
    for k in CK:
        n0, n1 = per(real[k, False]), per(real[k, True])
        print(f"  simulator, k = {k}: gap unshifted {np.median(n0):.3f}, shifted {np.median(n1):.3f}; ratio, median start {np.median(n1 / n0):.2f}; smaller in {np.mean(n1 < n0):.2f} of starts")
    np.savez("/var/tmp/oab/lead/merge_cost.npz", cost=cost.cpu().numpy(), left=left.cpu().numpy(), KS=KS)
    print(f"Done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
