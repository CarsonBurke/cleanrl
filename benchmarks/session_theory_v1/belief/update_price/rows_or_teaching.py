"""Late in life the critic's slope pays nothing though a paying one exists: is it the rows or the way it is taught?

is_it_a_top.py: at episode 49 the pay still has a slope (found less back at rms .03: +241 and +238 a side, 15 of 15
lives) and the critic's own does not follow it.  Here the simulator gives each standing rule FRESH new episodes of its
own, with its own act noise (a measurement, not a method): five times the tape, none of it from an older rule.  The
saved critic is taught on by SETTLE updates, the rule still, in three ways:
  tape         one-turn lessons on the life's whole tape (control)
  fresh turns  the same one-turn lessons on the fresh rows
  fresh sums   the pay really lived from each fresh row to its episode's end, less the mean of that turn of the clock
Each critic's landing slope, through the same body learnt from the tape, is then lived forward and back at rms .03, so
the slope part (forward less back, halved) stands apart from the bend part (their mean), and forward at .1.
Fresh turns pay: the rows were at fault.  Only fresh sums pay: the one-turn lesson was.  Neither: the net, the body's
slopes or the size of the sample.  Arguments: 39 or 49; natural (lives of one_life_natural from birth) or old.

Guesses fixed before running (lead, 28 Dec), natural lives at 49, slope part at .03 over 150: fresh turns 40%, fresh
sums 60%.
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
EPS, TURNS, BATCH, SIZES = 24, 6000, 512, (.03, -.03, .1)
CRITICS, SETTLE, FRESH = ("saved", "tape", "fresh turns", "fresh sums"), 10000, 256
BORN = ("one_life_natural_v1_natural_v1_w", "one_life_natural_v2_natural_v2_birth", "one_life_natural_v5_natural_v5_w")


@torch.no_grad()
def main():
    configure_runtime()
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39)]
        if not (bn.startswith(BORN) if sys.argv[2] == "natural" else "natural" not in bn and not any(k in bn for k in SKIP)) or not all(map(os.path.exists, cks)):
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

    sn_all = norm(tN, i)
    lesson = vmap(torch.func.grad(lambda p, x, y: 0.5 * (functional_call(oneq, (p, {}), (x,))[:, 0] - y).square().mean()))

    def fresh():
        """FRESH episodes of each standing rule: x = (reading, act), pay, next reading, centred pay to the end."""
        env = make_mujoco_vector_env("HalfCheetah-v4", J * FRESH, num_threads=8)
        o = env.reset(seed=[20000 + e for _ in range(J) for e in range(FRESH)])[0]
        gen = torch.Generator(device=dev).manual_seed(77)
        X, pays = torch.empty(1000, J, FRESH, 23, device=dev), torch.empty(1000, J, FRESH, device=dev)
        for t in range(1000):
            x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, FRESH, 17)
            a = (rule(x, i) + SIG * torch.randn(J, FRESH, 6, device=dev, generator=gen)).clamp(-1, 1)
            o, pay, _, _, _ = env.step(a.flatten(0, 1).cpu().numpy())
            X[t], pays[t] = torch.cat((norm(x, i), a), 2), torch.from_numpy(np.asarray(pay, np.float32)).to(dev).view(J, FRESH)
        env.close()
        left = pays.flip(0).cumsum(0).flip(0)
        left = left - left.mean(2, True)
        flat = lambda y: y[:-1].transpose(0, 1).flatten(1, 2)  # the last turn has no next reading here
        return flat(X), flat(pays), X[1:, ..., :17].transpose(0, 1).flatten(1, 2), flat(left)

    def taught(x_, r_, sn_, left=None):
        """The saved critic taught on, the rule still: by one-turn lessons of these rows, or by the pay left to the end."""
        W, n = {k: v.clone() for k, v in Q0.items()}, x_.shape[1]
        rho = r_.mean(1, True)
        M1, M2 = ({k: torch.zeros_like(v) for k, v in W.items()} for _ in range(2))
        for t in range(1, SETTLE + 1):
            at = torch.randint(n, (J, BATCH), device=dev)
            x = x_[lane, at]
            if left is None:
                sn = sn_[lane, at]
                an = (call(P[i], sn).clamp(-1, 1) + SIG * torch.randn(J, BATCH, 6, device=dev)).clamp(-1, 1)
                q, v = worth(W, torch.cat((x, torch.cat((sn, an), 2)), 1))[..., 0].chunk(2, 1)
                off = r_[lane, at] + disc * v - rho - q
                rho = rho + 3e-3 * off.mean(1, True)
                goal = q + off - q.mean(1, True)
            else:
                goal = left[lane, at]
            g = lesson(W, x, goal)
            cut = (0.5 / (sum(y.flatten(1).square().sum(1) for y in g.values()).sqrt() + 1e-6)).clamp(max=1)
            for k, y in g.items():
                y = y * cut.view(-1, *[1] * (y.dim() - 1))
                M1[k].lerp_(y, .1)
                M2[k].lerp_(y * y, .001)
                W[k] -= 3e-4 * (M1[k] / (1 - .9 ** t)) / ((M2[k] / (1 - .999 ** t)).sqrt() + 1e-8)
        return W

    fx, fr, fsn, fleft = fresh()
    minds = (Q0, taught(x_all[:, :N], tR[:, :N].reshape(J, -1), sn_all[:, :N]), taught(fx, fr, fsn), taught(fx, fr, fsn, fleft))
    # how much of the pay left each critic tells, turn of the clock taken out, on the fresh rows
    some = torch.randint(fx.shape[1], (J, 20000), device=dev)
    for c, W in enumerate(minds):
        q, y = worth(W, fx[lane, some])[..., 0], fleft[lane, some]
        r = torch.stack([torch.corrcoef(torch.stack((q[j], y[j])))[0, 1] for j in range(J)])
        print(f"   {CRITICS[c]:11s} spread {q.std(1).median():6.1f} (median) | correlation with the pay left {r.mean():+.3f} (lowest {r.min():+.3f}); spread of the pay left {y.std(1).median():.0f}")

    def high(c, x, e1):
        m1, n1 = rule(x, i), norm(x, i)
        return disc * sum(worth(minds[c], torch.cat((n1, (m1 + z).clamp(-1, 1)), 2))[..., 0] for z in (e1, -e1)) / 2

    def told(c, x, u, e1):
        """r + h at the landing, by the learnt body, after act u."""
        y = body(torch.cat((norm(x, i), u.clamp(-1, 1)), 2))
        return y[..., 17] + high(c, x + y[..., :17], e1)

    def slopes(x, m, e):
        out = []
        for c in range(len(CRITICS)):
            g = 0
            for z in (e, -e):
                with torch.enable_grad():
                    u = (m + z).requires_grad_()
                    g = g + torch.autograd.grad(told(c, x, u, e.roll(1, 1)).sum(), u)[0] / 2
            out.append(g)
        return torch.stack(out)

    S = torch.stack([L["rows"][0][L["n"][i] - 5000 : L["n"][i]] for L in lives]).to(dev)
    m = rule(S, i)
    g = slopes(S, m, SIG * torch.randn_like(m))
    unit = 1 / g.square().mean((2, 3), True).sqrt()
    moves = [(c, size) for c in range(len(CRITICS)) for size in SIZES]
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
        g = (slopes(x, m, e) * unit).view(len(CRITICS), J, K, EPS, 6)
        own = g[of, :, torch.arange(K, device=dev)].transpose(0, 1)
        to = (m.view(J, K, EPS, 6) + much * own).clamp(-1, 1)
        by = lambda both: torch.stack(both).view(len(CRITICS), J, K, EPS)[of, :, torch.arange(K, device=dev)].mean(2).T
        at_q += by([told(c, x, to.flatten(1, 2) + z, e1) - told(c, x, m + z, e1) for c in range(len(CRITICS))])
        # every move again at the places of the standing rule
        x0, m0 = x[:, :EPS], m[:, :EPS]
        all_to = (m0[:, None] + much * g[of, :, 0].transpose(0, 1)).clamp(-1, 1).flatten(1, 2)
        far = lambda y: y[:, None].expand(-1, K, *y.shape[1:]).flatten(1, 2)
        at_p += by([told(c, far(x0), all_to + z, e1) - told(c, far(x0), far(m0) + z, e1) for c in range(len(CRITICS))])
        a = (to.flatten(1, 2) + z).clamp(-1, 1)
        o, pay, _, _, info = env.step(a.flatten(0, 1).cpu().numpy())
        G += pay
    last = np.stack(info["final_observation"]) if "final_observation" in info else o
    ends = [high(c, torch.from_numpy(np.asarray(last, np.float32)).to(dev).view(J, K * EPS, 17), e1).view(J, K, EPS).mean(2).cpu().numpy() for c in range(len(CRITICS))]
    G, at_p, at_q = G.reshape(J, K, EPS).mean(2), at_p.cpu().numpy(), at_q.cpu().numpy()
    say = lambda x: f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** .5:3.0f} ({np.median(x):+5.0f})"
    print(f"{sys.argv[2]} lives, rule of {sys.argv[1]}, standing pay {G[:, 0].mean():.0f}; mean ± error over {J} lives (median)")
    for k, (c, size) in enumerate(moves, 1):
        gain, dh = G[:, k] - G[:, 0], ends[c][:, k] - ends[c][:, 0]
        print(f"   {CRITICS[c]:11s} {size:+.2f}: gain {say(gain)} | promise {say(at_p[:, k])} | places x promise {say(at_q[:, k] - at_p[:, k])} | places x old miss {say(gain + dh - at_q[:, k])} | h at the end {say(dh)}")

    part = {}
    for c, name in enumerate(CRITICS):
        fore, back = (G[:, c * len(SIZES) + n] - G[:, 0] for n in (1, 2))
        part[c] = (fore - back) / 2
        print(f"   {name:11s} at .03: slope part {say(part[c])}, up {(part[c] > 0).sum()}/{J} | bend part {say((fore + back) / 2)}")
    for a, b in ((2, 1), (3, 1), (3, 2)):
        d = part[a] - part[b]
        print(f"   {CRITICS[a]} less {CRITICS[b]}, slope part: {say(d)}, up {(d > 0).sum()}/{J}")


if __name__ == "__main__":
    main()
