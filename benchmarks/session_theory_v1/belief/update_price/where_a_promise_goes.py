"""Where does the promise of a move go?  Promise, gain, and the two terms between them.

p the saved rule, q the rule moved along a slope, h = g V, pay d of a one-turn change h: miss = r + h(s') - h(s).
With D(x) = E_q[r + h(s')] - E_p[r + h(s')] at x (the landing contrast, read from the learnt body) and m(x) =
E_p[miss at x], Astra's identity for walks from common starts:
    gain + change of h at the end = D over p's places + (q's places less p's) D + (q's places less p's) m.
The first is the promise the actor sees; the second the promise as places change; the third the critic's old
misses met at new places.  D is read at common act noise; the third is what is left, so the body's own error is
in it.  Moves of rms .03, .1 and .2 along the landing slope and along q's own act slope; 24 common episodes a
rule; simulator only measures.  Argument: 39 or 49.

Guesses fixed before running (lead, 28 Dec): at .03 along the landing slope the promise is over twice the gain
(65%), and at .1 the third term is a larger loss than the second (65%).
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
EPS, TURNS, BATCH, SIZES = 24, 6000, 512, (.03, .1, .2)
CRITICS = ("landing", "act")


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
        return torch.stack((land, act))

    def told(x, m, e, e1):
        """r + h at the landing, by the learnt body, after act m + e."""
        u = (m + e).clamp(-1, 1)
        y = body(torch.cat((norm(x, i), u), 2))
        return y[..., 17] + high(x + y[..., :17], e1)

    def high(x, e1):
        m1, n1 = rule(x, i), norm(x, i)
        return disc * sum(worth(Q0, torch.cat((n1, (m1 + z).clamp(-1, 1)), 2))[..., 0] for z in (e1, -e1)) / 2

    S = torch.stack([L["rows"][0][L["n"][i] - 5000 : L["n"][i]] for L in lives]).to(dev)
    m = rule(S, i)
    g = slopes(S, m, SIG * torch.randn_like(m))
    unit = 1 / g.square().mean((2, 3), True).sqrt()
    moves = [(c, size) for c in range(2) for size in SIZES]
    K = 1 + len(moves)
    of = torch.tensor([0] + [c for c, _ in moves], device=dev)
    much = torch.tensor([0.0] + [x for _, x in moves], device=dev).view(1, K, 1, 1)
    env = make_mujoco_vector_env("HalfCheetah-v4", J * K * EPS, num_threads=8)
    o = env.reset(seed=[5000 + e for _ in range(J * K) for e in range(EPS)])[0]
    Z = torch.randn(1000, 3, 1, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(9), device=dev) * SIG
    G, at_p, at_q = np.zeros(J * K * EPS), torch.zeros(J, K, device=dev), torch.zeros(J, K, device=dev)
    for t in range(1000):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, K * EPS, 17)
        m = rule(x, i)
        z, e, e1 = (Z[t, k].expand(J, K, EPS, 6).flatten(1, 2) for k in range(3))
        g = (slopes(x, m, e) * unit).view(2, J, K, EPS, 6)
        own = g[of, :, torch.arange(K, device=dev)].transpose(0, 1)
        to = (m.view(J, K, EPS, 6) + much * own).clamp(-1, 1)
        at_q += (told(x, to.flatten(1, 2), z, e1) - told(x, m, z, e1)).view(J, K, EPS).mean(2)
        # every move again at the places of the standing rule
        x0, m0 = x[:, :EPS], m[:, :EPS]
        all_to = (m0[:, None] + much * g[of, :, 0].transpose(0, 1)).clamp(-1, 1).flatten(1, 2)
        far = lambda y: y[:, None].expand(-1, K, *y.shape[1:]).flatten(1, 2)
        at_p += (told(far(x0), all_to, z, e1) - told(far(x0), far(m0), z, e1)).view(J, K, EPS).mean(2)
        a = (to.flatten(1, 2) + z).clamp(-1, 1)
        o, pay, _, _, info = env.step(a.flatten(0, 1).cpu().numpy())
        G += pay
    last = np.stack(info["final_observation"]) if "final_observation" in info else o
    end = high(torch.from_numpy(np.asarray(last, np.float32)).to(dev).view(J, K * EPS, 17), e1).view(J, K, EPS).mean(2).cpu().numpy()
    G, at_p, at_q = G.reshape(J, K, EPS).mean(2), at_p.cpu().numpy(), at_q.cpu().numpy()
    say = lambda x: f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** .5:3.0f} ({np.median(x):+5.0f})"
    print(f"rule of {sys.argv[1]}, standing pay {G[:, 0].mean():.0f}; mean ± error over {J} lives (median)")
    for k, (c, size) in enumerate(moves, 1):
        gain, dh = G[:, k] - G[:, 0], end[:, k] - end[:, 0]
        print(f"   {CRITICS[c]:8s} {size:.2f}: gain {say(gain)} | promise {say(at_p[:, k])} | places x promise {say(at_q[:, k] - at_p[:, k])} | places x old miss {say(gain + dh - at_q[:, k])} | h at the end {say(dh)}")


if __name__ == "__main__":
    main()
