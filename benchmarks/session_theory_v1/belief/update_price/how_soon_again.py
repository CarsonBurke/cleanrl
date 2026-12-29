"""How soon can the next step be trusted?  Rounds of: step along the critic's slope, live a little, teach the critic on.

In old lives one change of rms .03 by the saved critic gains some +170 an episode, and is worth what is claimed for it
(own_or_many.py, update_graded_by_pay.py); ten episodes of the life's own moves, .25 of rms, gained some 435.  So the late
lives may just learn too slowly for what their critics know.  From the saved rule and critic of 49, ROUNDS times over:
  1. the rule is taught to move its commands by the critic's landing slope, rms MOVE, on the last 10,000 lived rows;
  2. k episodes are lived by the new rule with the usual act noise and join the tape;
  3. the critic gets SETTLE one-turn lessons at the rule as it now stands, half of them from the last 10,000 rows.
k = 0 (nothing new is lived), 1 or 3.  After each round the simulator tells the pay over EPS other episodes.  The
learnt body is held.  Everything taught is taught on lived rows; the pay of the grading episodes is never used.
MOVE, SETTLE and the halves are set by hand here: it is a measurement of what a speed is worth, not a rule for it.
Guesses fixed before running (lead, 28 Dec): old lives, k = 1, over +500 after all rounds (50%); k = 0 gains less than
half of what k = 3 does (60%); gain a lived episode, k = 1 over k = 3 (65%); natural lives, k = 1, over +300 (35%).
The lives themselves gained 15 to 30 an episode from here.  Argument: natural or old.
"""
import glob
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet, make_mlp  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("landing", "handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
SIG, dev = .1, torch.device("cuda")
EPS, TURNS, BATCH = 24, 6000, 512
KS, ROUNDS, MOVE, SETTLE, NEAR = (0, 1, 3), 8, .03, 2000, 10000
BORN = ("one_life_natural_v1_natural_v1_w", "one_life_natural_v2_natural_v2_birth", "one_life_natural_v5_natural_v5_w")


@torch.no_grad()
def main():
    configure_runtime()
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39)]
        if not (bn.startswith(BORN) if sys.argv[1] == "natural" else "natural" not in bn and not any(k in bn for k in SKIP)) or not all(map(os.path.exists, cks)):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        er = np.asarray(D["ep_returns"], float)
        C = [torch.load(c, map_location=dev, weights_only=False) for c in cks]
        if len(er) < 95 or er[45:50].mean() < 2000 or C[0]["args"]["act_width"] != 128:
            continue
        nets = []
        for c in C:
            a = ActorNet(17, 6, 128).to(dev)
            a.load_state_dict(c["actor"])
            nets.append(a.net)
        qs = []
        for c in C:
            q = WorthNet(17, 6, c["args"]["q_width"]).to(dev)
            q.load_state_dict(c["worth"])
            qs.append(q.requires_grad_(False))
        n = [int(c["step"]) for c in C]
        lives.append(dict(name=bn, nets=nets, om=[c["obs_mean"].float() for c in C], os=[c["obs_std"].float() for c in C],
                          q=qs, n=n, g=C[0]["args"].get("gamma") or 1.0, rows=[D[k].float() for k in ("S", "A", "R", "Sn")]))
    J = len(lives)
    one = lives[0]["nets"][0]
    P = [stack_module_state([L["nets"][i] for L in lives])[0] for i in (0, 1)]
    call = vmap(lambda p, x: functional_call(one, (p, {}), (x,)))
    om = [torch.stack([L["om"][i] for L in lives])[:, None] for i in (0, 1)]
    os_ = [torch.stack([L["os"][i] for L in lives])[:, None] for i in (0, 1)]
    norm = lambda s, i: ((s - om[i]) / os_[i]).clamp(-10, 10)
    rule = lambda s, i: call(P[i], norm(s, i)).clamp(-1, 1)

    i = 0  # the rule of 49; 1 is the rule of 39
    oneq = lives[0]["q"][i].net
    Q0 = stack_module_state([L["q"][i].net for L in lives])[0]
    Q0 = {k: v.detach() for k, v in Q0.items()}
    worth = vmap(lambda p, x: functional_call(oneq, (p, {}), (x,)))
    disc = torch.tensor([L["g"] for L in lives], device=dev)[:, None]

    # The body, as the life's rows so far tell it: (s, a) -> change of s in its own spread, and pay.
    N = lives[0]["n"][i]
    assert all(L["n"][i] == N for L in lives)
    tS, tA, tR, tN = (torch.stack([L["rows"][k][: N + 10000] for L in lives]).to(dev) for k in range(4))
    x_all, y_all = torch.cat((norm(tS, i), tA), 2), torch.cat((tN - tS, tR.view(J, -1, 1)), 2)
    y0, y1 = y_all[:, :N].mean(1, True), y_all[:, :N].std(1, keepdim=True)
    y_all = (y_all - y0) / y1
    torch.manual_seed(1)
    with torch.enable_grad():
        nets = [make_mlp(23, (512, 512), 18, zero_last=True).to(dev) for _ in range(J)]
    F = {k: v.detach().clone() for k, v in stack_module_state(nets)[0].items()}
    says = lambda p, x: functional_call(nets[0], (p, {}), (x,))
    slope = vmap(torch.func.grad(lambda p, x, y: (says(p, x) - y).square().mean()))
    M1, M2 = ({k: torch.zeros_like(v) for k, v in F.items()} for _ in range(2))
    lane = torch.arange(J, device=dev)[:, None]
    for t in range(1, TURNS + 1):
        at = torch.randint(N, (J, BATCH), device=dev)
        g, lr = slope(F, x_all[lane, at], y_all[lane, at]), 1e-3 * (1 - (t - 1) / TURNS)
        for k, x in g.items():
            M1[k].lerp_(x, .1)
            M2[k].lerp_(x * x, .001)
            F[k] -= lr * (M1[k] / (1 - .9 ** t)) / ((M2[k] / (1 - .999 ** t)).sqrt() + 1e-8)
    miss = (vmap(says)(F, x_all[:, N:]) - y_all[:, N:]).square().mean(1)
    fit = 1 - miss / y_all[:, N:].var(1)
    print(f"body on the next 10,000 rows, share of the spread told: change of s {fit[:, :17].mean():.3f} (worst reading {fit[:, :17].mean(0).min():.3f}), pay {fit[:, 17].mean():.3f}")

    sn_all = norm(tN, i)
    lesson = vmap(torch.func.grad(lambda p, x, y: 0.5 * (functional_call(oneq, (p, {}), (x,))[:, 0] - y).square().mean()))
    far = vmap(torch.func.grad(lambda p, x, y: (functional_call(one, (p, {}), (x,)) - y).square().sum(1).mean()))

    # a lane is one life at one k
    C = len(KS)
    L = J * C
    wide = lambda y: y.repeat_interleave(C, 0)
    W, A_, F_ = ({k: wide(v).clone() for k, v in d.items()} for d in (Q0, P[0], F))
    om_, sd_, y0_, y1_, disc_ = map(wide, (om[0], os_[0], y0, y1, disc))
    norm_ = lambda x: ((x - om_) / sd_).clamp(-10, 10)
    rule_ = lambda x: call(A_, x).clamp(-1, 1)
    room = N + 1000 * max(KS) * ROUNDS
    X, R, Xn = (torch.zeros(L, room, d, device=dev) for d in (23, 1, 17))
    X[:, :N], R[:, :N], Xn[:, :N] = wide(x_all[:, :N]), wide(tR.reshape(J, -1, 1)[:, :N]), wide(sn_all[:, :N])
    much, lane = torch.full((L, 1), N, device=dev), torch.arange(L, device=dev)[:, None]
    rho = R[:, :N].mean(1)

    def adam(P_, M, g, t, lr):
        for k, y in g.items():
            M[0][k].lerp_(y, .1)
            M[1][k].lerp_(y * y, .001)
            P_[k] -= lr * (M[0][k] / (1 - .9 ** t)) / ((M[1][k] / (1 - .999 ** t)).sqrt() + 1e-8)

    blank = lambda P_: [{k: torch.zeros_like(v) for k, v in P_.items()} for _ in range(2)]
    MQ, count = blank(W), 0

    def slope_at(n0, z):
        """Slope in the command of pay + worth of the landing, by the learnt body, mean over z and -z."""
        e1 = z.roll(1, 1)
        with torch.enable_grad():
            u, to = rule_(n0).detach().requires_grad_(), 0
            for w in (1, -1):
                y = vmap(says)(F_, torch.cat((n0, (u + w * z).clamp(-1, 1)), 2)) * y1_ + y0_
                n1 = norm_(n0 * sd_ + om_ + y[..., :17])
                m1 = rule_(n1)
                to = to + y[..., 17] + disc_ * sum(worth(W, torch.cat((n1, (m1 + q).clamp(-1, 1)), 2))[..., 0] for q in (e1, -e1)) / 2
            return torch.autograd.grad(to.sum() / 2, u)[0]

    def live(eps, seed, keep):
        """eps episodes a lane; keep: the lanes' first k of them join the tape."""
        env = make_mujoco_vector_env("HalfCheetah-v4", L * eps, num_threads=8)
        o = env.reset(seed=[seed + e for _ in range(L) for e in range(eps)])[0]
        gen = torch.Generator(device=dev).manual_seed(seed)
        G, lived = np.zeros(L * eps), []
        for _ in range(1000):
            n0 = norm_(torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(L, eps, 17))
            a = (rule_(n0) + SIG * torch.randn(1, eps, 6, device=dev, generator=gen)).clamp(-1, 1)
            o, pay, _, _, _ = env.step(a.flatten(0, 1).cpu().numpy())
            G += pay
            if keep:
                lived.append((torch.cat((n0, a), 2), torch.from_numpy(np.asarray(pay, np.float32)).to(dev).view(L, eps, 1)))
        env.close()
        if keep:
            x, r = (torch.stack([q[i] for q in lived], 2) for i in (0, 1))  # lane, episode, turn
            for c, k in enumerate(KS):
                if k:
                    at = int(much[c])
                    j = torch.arange(c, L, C, device=dev)
                    X[j, at : at + 999 * k] = x[j, :k, :-1].flatten(1, 2)
                    R[j, at : at + 999 * k] = r[j, :k, :-1].flatten(1, 2)
                    Xn[j, at : at + 999 * k] = x[j, :k, 1:, :17].flatten(1, 2)
                    much[j] += 999 * k
        return G.reshape(J, C, eps).mean(2)

    pay, told, size = [live(EPS, 60000, False)], [], []
    for turn in range(ROUNDS):
        at = much - 1 - torch.arange(NEAR, device=dev)[None]
        n0 = X[lane, at][..., :17]
        g = torch.cat([sum(slope_at(x, SIG * torch.randn(L, x.shape[1], 6, device=dev)) for _ in range(4)) / 4 for x in n0.split(500, 1)], 1)
        c = MOVE / g.square().mean((1, 2), True).sqrt()
        was = rule_(n0)
        for _ in range(12):
            c = c * MOVE / ((was + c * g).clamp(-1, 1) - was).square().mean((1, 2), True).sqrt()
        aim = call(A_, n0) + (was + c * g).clamp(-1, 1) - was
        MA = blank(A_)
        for t in range(1, 1501):
            j = torch.randint(NEAR, (L, BATCH), device=dev)
            adam(A_, MA, far(A_, n0[lane, j], aim[lane, j]), t, 1e-4 * (1 - (t - 1) / 1500))
        size.append((rule_(n0) - was).square().mean((1, 2)).sqrt().median().item())
        live(max(KS), 70000 + 100 * turn, True)
        for _ in range(SETTLE):
            count += 1
            j = (torch.rand(L, BATCH, device=dev) * much).long()
            j[:, ::2] = much - 1 - torch.randint(NEAR, (L, BATCH // 2), device=dev)
            x, sn = X[lane, j], Xn[lane, j]
            an = (rule_(sn) + SIG * torch.randn(L, BATCH, 6, device=dev)).clamp(-1, 1)
            q, v = worth(W, torch.cat((x, torch.cat((sn, an), 2)), 1))[..., 0].chunk(2, 1)
            off = R[lane, j][..., 0] + disc_ * v - rho - q
            rho = rho + 3e-3 * off.mean(1, True)
            d = lesson(W, x, q + off - q.mean(1, True))
            cut = (0.5 / (sum(y.flatten(1).square().sum(1) for y in d.values()).sqrt() + 1e-6)).clamp(max=1)
            adam(W, MQ, {k: y * cut.view(-1, *[1] * (y.dim() - 1)) for k, y in d.items()}, count, 3e-4)
        pay.append(live(EPS, 60000, False))
        d = pay[-1] - pay[0]
        print(f"round {turn + 1}: moved {size[-1]:.3f} | " + " | ".join(f"k={k}: {d[:, i].mean():+5.0f} ± {d[:, i].std(ddof=1) / J ** .5:3.0f} (median {np.median(d[:, i]):+5.0f}, up {(d[:, i] > 0).sum()}/{J})" for i, k in enumerate(KS)), flush=True)
    print(f"{sys.argv[1]}, {J} lives, pay at the start {pay[0].mean():.0f}; gains at the last round life by life, k = {KS}")
    print(np.round(pay[-1] - pay[0]).astype(int).tolist())
    print("gain a lived episode at the last round:", " ".join(f"k={k}: {(pay[-1] - pay[0])[:, i].mean() / (k * ROUNDS):+.0f}" for i, k in enumerate(KS) if k))


if __name__ == "__main__":
    main()
