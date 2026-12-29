"""Is there a paying direction left that the critic does not see, or does the rule stand on a true local top?

Lives that move by the priced step gain nothing from their own landing slope at episode 49, nor from that of a critic
taught on with their own rows.  Here the simulator is asked (a measurement, not a method): the last layer of the rule
is shaken by PAIRS opposite pairs of random changes, each a change of acts of rms .02 at the last 5,000 places, the
same start and act noise within a round, ROUNDS rounds.  The pay's true slope in those 774 numbers is estimated from
the pairs and then lived on fresh starts, 48 episodes a rule, beside the critic's landing slope seen by the same layer.
found: along the estimated true slope (back: against it); claimed: along the critic's.  bend: what a random change of
rms .02 costs.  Arguments: 39 or 49; natural (the eight lives of v5) or old (their controls, windows_v3).

Guesses fixed before running (lead, 28 Dec), natural at 49: found at .03 gains over 150 (55%); claimed at .03 gains
less than half of that (65%).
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

KEEP = {"natural": ("one_life_natural_v5_natural_v5_w",), "old": ("one_life_windows_v3_windows_v3_w1_g1_", "one_life_windows_v3_windows_v3_w8_g1_")}
PAIRS, ROUNDS, SHAKE = 256, 3, .02
SIG, dev = .1, torch.device("cuda")
EPS, TURNS, BATCH, SIZES = 48, 6000, 512, (.03, .1, .2)
LAST = 5000


@torch.no_grad()
def main():
    configure_runtime()
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39)]
        if not bn.startswith(KEEP[sys.argv[2]]) or not all(map(os.path.exists, cks)):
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
        lives.append(dict(name=bn[-28:-len("_s1_std0.1")], nets=nets, om=[c["obs_mean"].float() for c in C], os=[c["obs_std"].float() for c in C],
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

    def told(x, u, e1):
        """r + h at the landing, by the learnt body, after act u; the standing rule from there on."""
        y = body(torch.cat((norm(x, i), u.clamp(-1, 1)), 2))
        x = x + y[..., :17]
        m1, n1 = rule(x, i), norm(x, i)
        return y[..., 17] + disc * sum(worth(Q0, torch.cat((n1, (m1 + z).clamp(-1, 1)), 2))[..., 0] for z in (e1, -e1)) / 2

    def slopes(x, m, e):
        with torch.enable_grad():
            u = m.detach().requires_grad_()
            return torch.autograd.grad(sum(told(x, u + z, e.roll(1, 1)).sum() for z in (e, -e)) / 2, u)[0]

    noise = lambda m: SIG * torch.randn_like(m)
    near = tS[:, N - LAST : N]
    m_near = rule(near, i)
    field = sum(slopes(near, m_near, noise(m_near)) for _ in range(8)) / 8
    trunk, last = one[:-1], str(len(one) - 1)
    under = {k: v for k, v in P[i].items() if not k.startswith(last + ".")}
    seen = vmap(lambda p, x: functional_call(trunk, (p, {}), (x,)))
    feel = lambda x: torch.cat((seen(under, norm(x, i)), torch.ones(*x.shape[:2], 1, device=dev)), 2)  # what the last layer reads
    f = feel(near)
    cov = f.mT @ f / LAST
    val, vec = torch.linalg.eigh(cov)
    white = vec / (val + 1e-3 * val.mean(1, True)).sqrt()[:, None]  # reads of mean square 1 at most
    read = lambda x: feel(x) @ white
    F_ = read(near)
    C = F_.shape[2]

    def sized(d, size):
        """d (lives, ways, C, 6), scaled to a change of the clipped acts of this rms at the last places."""
        c = size / torch.einsum("jnc,jkca->jkna", F_, d).square().mean((2, 3)).sqrt()
        for _ in range(4):
            now = ((m_near[:, None] + torch.einsum("jnc,jkca->jkna", F_, c[..., None, None] * d)).clamp(-1, 1) - m_near[:, None]).square().mean((2, 3)).sqrt()
            c = c * size / now
        return c[..., None, None] * d

    def live(ways, eps, seed, draw):
        """Mean pay of each way (lives, ways, C, 6) of changing the last layer; every way meets the same starts and noise."""
        K = ways.shape[1]
        env = make_mujoco_vector_env("HalfCheetah-v4", J * K * eps, num_threads=8)
        o = env.reset(seed=[seed + e for _ in range(J * K) for e in range(eps)])[0]
        gen, G = torch.Generator(device=dev).manual_seed(draw), np.zeros(J * K * eps)
        for _ in range(1000):
            x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, K * eps, 17)
            push = torch.einsum("jkec,jkca->jkea", read(x).view(J, K, eps, C), ways)
            m = rule(x, i).view(J, K, eps, 6)
            z = SIG * torch.randn(1, 1, eps, 6, device=dev, generator=gen)
            o, pay, _, _, _ = env.step(((m + push).clamp(-1, 1) + z).clamp(-1, 1).view(-1, 6).cpu().numpy())
            G += pay
        env.close()
        return torch.from_numpy(G.reshape(J, K, eps).mean(2)).float().to(dev)

    grads, bends = [], []
    for t in range(ROUNDS):
        d = torch.randn(J, PAIRS, C, 6, device=dev)
        d = SHAKE * d / torch.einsum("jnc,jkca->jkna", F_[:, ::10], d).square().mean((2, 3)).sqrt()[..., None, None]
        G = live(torch.cat((torch.zeros(J, 1, C, 6, device=dev), d, -d), 1), 1, 9000 + t, 50 + t)
        up, down = G[:, 1:].chunk(2, 1)
        grads.append(torch.einsum("jk,jkca->jca", up - down, d))
        bends.append((up + down).mean(1) / 2 - G[:, 0])
    halves = torch.stack(grads).flatten(2)
    alike = torch.stack([torch.cosine_similarity(halves[a], halves[b], dim=1) for a, b in ((0, 1), (0, 2), (1, 2))]).mean(0)
    true, said = torch.stack(grads).sum(0), torch.einsum("jnc,jna->jca", F_, field)
    close = torch.cosine_similarity(true.flatten(1), said.flatten(1), dim=1)
    moves = [("found", .015), ("found", .03), ("found", .06), ("found", .1), ("back", .03), ("claimed", .03), ("claimed", .1)]
    way = {"found": true, "back": -true, "claimed": said}
    ways = torch.cat([torch.zeros(J, 1, C, 6, device=dev)] + [sized(way[w][:, None], size) for w, size in moves], 1)
    G = live(ways, EPS, 5000, 9).cpu().numpy()
    say = lambda x: f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** .5:3.0f} ({np.median(x):+5.0f})"
    print(f"{sys.argv[2]} lives, rule of {sys.argv[1]}, standing pay {G[:, 0].mean():.0f}; mean ± error over {J} lives (median)")
    print(f"   bend: a random change of rms {SHAKE} costs {say(torch.stack(bends).mean(0).cpu().numpy())} | cosine of two rounds' slopes {alike.mean():+.3f} | of the estimated slope with the critic's {close.mean():+.3f}")
    for k, (w, size) in enumerate(moves, 1):
        gain = G[:, k] - G[:, 0]
        print(f"   {w:8s} {size:.3f}: gain {say(gain)}, up {(gain > 0).sum()}/{J}")
    for j, L in enumerate(lives):
        print(f"      {L['name']:20s} stands at {G[j, 0]:5.0f} | alike {alike[j]:+.3f} with critic {close[j]:+.3f} | " + " ".join(f"{w} {z:.3f} {G[j, k] - G[j, 0]:+5.0f}" for k, (w, z) in enumerate(moves, 1)))


if __name__ == "__main__":
    main()
