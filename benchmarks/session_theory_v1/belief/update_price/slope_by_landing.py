"""Does the slope through where an act lands beat the critic's own slope in the act?

One critic, two ways to read it at the act u = m(s) + act noise:
    act:      d/du Q(s, u)
    landing:  d/du [ r(s, u) + g V(s + f(s, u)) ],   V(x) = E Q(x, m(x) + noise)
f and r are one net a life, taught on the life's own rows so far to say the mean change of the body and the
pay of one turn.  For a true Q the two are the same slope.  "Both" is the mean of the two in units of pay.
Why it may differ: critic + first miss leaves r + g V(s') - V(s), Q(s, u) falls out (Neon), and that had the
true slope's sign in 22 and 18 of 23 lives where the critic's own claim had it in 19 and 5.
Each direction is scaled to rms .03 over the life's last 5,000 places and tried as + and -; 24 common
episodes a rule, act noise .1; the simulator only measures.  Argument: 39 or 49.

Guesses fixed before running (lead, 28 Dec): landing's half difference is above 1.25 times act's (50%); the
forward step of landing gains more than that of act at both ends (40%).
If landing is no better, what the misses showed was news from fresh landings, not a better standing slope.
"""
import glob
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet, make_mlp  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
SIG, dev = .1, torch.device("cuda")
EPS, STEP, TURNS, BATCH = 24, .03, 6000, 512
CRITICS = ("act", "landing", "both")


@torch.no_grad()
def main():
    configure_runtime()
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39)]
        if any(k in bn for k in SKIP) or not all(map(os.path.exists, cks)):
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
        lives.append(dict(name=short_life_name(bn), nets=nets, om=[c["obs_mean"].float() for c in C], os=[c["obs_std"].float() for c in C],
                          q=qs, n=n, g=C[0]["args"].get("gamma") or 1.0, rows=[D[k].float() for k in ("S", "A", "R", "Sn")]))
    J = len(lives)
    one = lives[0]["nets"][0]
    P = [stack_module_state([L["nets"][i] for L in lives])[0] for i in (0, 1)]
    call = vmap(lambda p, x: functional_call(one, (p, {}), (x,)))
    om = [torch.stack([L["om"][i] for L in lives])[:, None] for i in (0, 1)]
    os_ = [torch.stack([L["os"][i] for L in lives])[:, None] for i in (0, 1)]
    norm = lambda s, i: ((s - om[i]) / os_[i]).clamp(-10, 10)
    rule = lambda s, i: call(P[i], norm(s, i)).clamp(-1, 1)

    i = {"39": 1, "49": 0}[sys.argv[1]]
    oneq = lives[0]["q"][i].net
    Q0 = stack_module_state([L["q"][i].net for L in lives])[0]
    Q0 = {k: v.detach() for k, v in Q0.items()}
    worth = vmap(lambda p, x: functional_call(oneq, (p, {}), (x,)))
    disc = torch.tensor([L["g"] for L in lives], device=dev)[:, None]

    # The body, as the life's rows so far tell it: (s, a) -> change of s in its own spread, and pay.
    N = lives[0]["n"][i]
    assert all(L["n"][i] == N for L in lives)
    tS, tA, tR, tN = (torch.stack([L["rows"][k][: N + 2000] for L in lives]).to(dev) for k in range(4))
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
    body = lambda x: vmap(says)(F, x) * y1 + y0
    miss = (vmap(says)(F, x_all[:, N:]) - y_all[:, N:]).square().mean(1)
    fit = 1 - miss / y_all[:, N:].var(1)
    print(f"body on the next 2,000 rows, share of the spread told: change of s {fit[:, :17].mean():.3f} (worst reading {fit[:, :17].mean(0).min():.3f}), pay {fit[:, 17].mean():.3f}")

    def slopes(x, m, e):
        """The slope in the acts by each way at places (lives, rows, 17)."""
        nx, act, land = norm(x, i), 0, 0
        for z in (e, -e):
            with torch.enable_grad():
                u = (m + z).requires_grad_()
                act = act + torch.autograd.grad(worth(Q0, torch.cat((nx, u.clamp(-1, 1)), 2)).sum(), u)[0] / 2
                u = (m + z).requires_grad_()
                y = body(torch.cat((nx, u.clamp(-1, 1)), 2))
                x1 = x + y[..., :17]
                m1, n1, e1 = rule(x1, i), norm(x1, i), e.roll(1, 1)
                v = sum(worth(Q0, torch.cat((n1, (m1 + z1).clamp(-1, 1)), 2))[..., 0] for z1 in (e1, -e1)) / 2
                land = land + torch.autograd.grad((y[..., 17] + disc * v).sum(), u)[0] / 2
        return torch.stack((act, land, (act + land) / 2))

    S = torch.stack([L["rows"][0][L["n"][i] - 5000 : L["n"][i]] for L in lives]).to(dev)
    m = rule(S, i)
    g = slopes(S, m, SIG * torch.randn_like(m))
    print("rms slope, " + ", ".join(f"{c} {x:.2f}" for c, x in zip(CRITICS, g.square().mean((1, 2, 3)).sqrt().tolist())))
    size = STEP / g.square().mean((2, 3), True).sqrt()
    flat = (g * size).flatten(2)
    alike = [((flat[a] * flat[b]).sum(1) / flat[a].norm(dim=1) / flat[b].norm(dim=1)).mean().item() for a, b in ((0, 1), (0, 2), (1, 2))]
    K = 1 + 2 * len(CRITICS)
    env = make_mujoco_vector_env("HalfCheetah-v4", J * K * EPS, num_threads=8)
    o = env.reset(seed=[5000 + e for _ in range(J * K) for e in range(EPS)])[0]
    Z = torch.randn(1000, 2, 1, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(9), device=dev) * SIG
    G = np.zeros(J * K * EPS)
    signs = torch.tensor([0] + [1, -1] * len(CRITICS), device=dev).view(1, K, 1, 1)
    of = torch.tensor([0] + [c for c in range(len(CRITICS)) for _ in (0, 1)], device=dev)
    for t in range(1000):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, K * EPS, 17)
        m = rule(x, i)
        e = Z[t, 1].expand(J, K, EPS, 6)
        g = (slopes(x, m, e.flatten(1, 2)) * size).view(len(CRITICS), J, K, EPS, 6)
        g = g[of, :, torch.arange(K, device=dev)].transpose(0, 1)
        a = ((m.view(J, K, EPS, 6) + signs * g).clamp(-1, 1) + Z[t, 0]).clamp(-1, 1)
        o, pay, _, _, _ = env.step(a.flatten(0, 2).cpu().numpy())
        G += pay
    G = G.reshape(J, K, EPS).mean(2)
    say = lambda x: f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** .5:3.0f} (median {np.median(x):+5.0f}, up {(x > 0).sum():2d}/{J})"
    print(f"rule of {sys.argv[1]}, standing pay {G[:, 0].mean():.0f}; likeness of directions act/landing {alike[0]:+.2f}")
    half = []
    for c, name in enumerate(CRITICS):
        f, b = G[:, 1 + 2 * c] - G[:, 0], G[:, 2 + 2 * c] - G[:, 0]
        half.append((f - b) / 2)
        print(f"   {name:16s} forward {say(f)} | half difference {say(half[-1])} | bend {say((f + b) / 2)}")
    for c in (1, 2):
        print(f"   {CRITICS[c]} less act, half difference {say(half[c] - half[0])}; forward {say(G[:, 1 + 2 * c] - G[:, 1])}")


if __name__ == "__main__":
    main()
