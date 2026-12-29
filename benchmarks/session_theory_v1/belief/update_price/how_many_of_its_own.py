"""How many episodes of its own does the late critic need, and are the life's last ten as good as ten of its own?

own_or_many.py: the same one-turn lessons on 50 fresh episodes of the standing rule beat the tape's 50 (gain at .03
+197 +- 72 more, 15 of 16 natural lives), and 256 beat 50 by nothing told.  A life lives few episodes by nearly one
rule.  Critics here: the saved one taught on by SETTLE updates, the rule still, on the whole tape | the tape's last ten
episodes | 10, 25 or 50 fresh ones of the standing rule (the simulator measures; not a method).
Only forward moves are lived, sized by the acts really changed: Astra showed that at a motor's limit an outward push
moves nothing forward and all of it back, which alone feigns a bend.  faces: the share of the claimed first-order gain
g'(shift asked for) that the box takes away forward, at the last places.
Guesses fixed before running (lead, 28 Dec), natural lives at 49, gain at .03: ten fresh less the tape is over half of
fifty fresh less the tape (40%); ten fresh gain more than the tape's last ten (75%).
Arguments: 39 or 49; natural (lives of one_life_natural from birth) or old.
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
WAYS = (0.0, .015, .03, .06)
CRITICS, SETTLE, FRESH = ("tape", "last 10", "fresh 10", "fresh 25", "fresh 50"), 10000, 50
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
    order = lambda y: y.view(J, 999, FRESH, *y.shape[2:]).transpose(1, 2).flatten(1, 2)  # episode after episode
    fx, fr, fsn, fleft = map(order, (fx, fr, fsn, fleft))
    some_of = lambda low, y: y[:, low:N]
    tape = (x_all, tR.view(J, -1), sn_all)
    minds = [taught(*(some_of(low, y) for y in tape)) for low in (0, N - 10000)] + [taught(*(y[:, : k * 999] for y in (fx, fr, fsn))) for k in (10, 25, 50)]
    # how much of the pay left each critic tells, turn of the clock taken out, on the fresh rows
    some = torch.randint(fx.shape[1], (J, 20000), device=dev)
    for c, W in enumerate(minds):
        q, y = worth(W, fx[lane, some])[..., 0], fleft[lane, some]
        r = torch.stack([torch.corrcoef(torch.stack((q[j], y[j])))[0, 1] for j in range(J)])
        print(f"   {CRITICS[c]:11s} spread {q.std(1).median():6.1f} (median) | correlation with the pay left {r.mean():+.3f} (lowest {r.min():+.3f}); spread of the pay left {y.std(1).median():.0f}")

    # from here a lane is one life with one critic; its envs are (way, episode)
    C, K = len(CRITICS), len(WAYS)
    W = {k: torch.stack([w[k] for w in minds], 1).flatten(0, 1) for k in Q0}
    wide = lambda y: y.repeat_interleave(C, 0)
    P_, F_ = ({k: wide(v) for k, v in d.items()} for d in (P[i], F))
    om_, os__, y0_, y1_, disc_ = map(wide, (om[i], os_[i], y0, y1, disc))
    norm_ = lambda x: ((x - om_) / os__).clamp(-10, 10)
    rule_ = lambda n: call(P_, n).clamp(-1, 1)

    def told(x, u, e1):
        """r + h at the landing, by the learnt body, after act u."""
        y = vmap(says)(F_, torch.cat((norm_(x), u.clamp(-1, 1)), 2)) * y1_ + y0_
        n1 = norm_(x + y[..., :17])
        m1 = rule_(n1)
        return y[..., 17] + disc_ * sum(worth(W, torch.cat((n1, (m1 + z).clamp(-1, 1)), 2))[..., 0] for z in (e1, -e1)) / 2

    def slope_at(x, u, e1):
        with torch.enable_grad():
            u = u.detach().requires_grad_()
            return torch.autograd.grad(told(x, u, e1).sum(), u)[0]

    plain = lambda x, m, e: (slope_at(x, m + e, e.roll(1, 1)) + slope_at(x, m - e, e.roll(1, 1))) / 2
    S = wide(torch.stack([L["rows"][0][L["n"][i] - 5000 : L["n"][i] : 2] for L in lives]).to(dev))
    m = rule_(norm_(S))
    e = SIG * torch.randn_like(m)
    g = torch.cat([plain(*p) for p in zip(*(y.split(250, 1) for y in (S, m, e)))], 1)
    much = []
    for z in WAYS:
        c = z / g.square().mean((1, 2), True).sqrt()
        for _ in range(12 if z else 0):
            c = c * z / ((m + c * g).clamp(-1, 1) - m).square().mean((1, 2), True).sqrt()
        much.append(c)
    much = torch.stack(much, 1)  # lanes, ways, 1, 1
    c = much[:, 2]
    asked, had = (g * c * g).sum((1, 2)), (((m + c * g).clamp(-1, 1) - m) * g).sum((1, 2))
    faces, edge = (1 - had / asked).view(J, C).mean(0), (m.abs() >= 1).float().mean((1, 2)).view(J, C)[:, 0].mean()
    env = make_mujoco_vector_env("HalfCheetah-v4", J * C * K * EPS, num_threads=8)
    o = env.reset(seed=[5000 + e for _ in range(J * C * K) for e in range(EPS)])[0]
    Z = torch.randn(1000, 2, 1, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(9), device=dev) * SIG
    G = np.zeros(J * C * K * EPS)
    for t in range(1000):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J * C, K * EPS, 17)
        m = rule_(norm_(x))
        z, e = (Z[t, k].expand(J * C, K, EPS, 6).flatten(1, 2) for k in range(2))
        d = (much * plain(x, m, e).view(J * C, K, EPS, 6)).flatten(1, 2)
        a = ((m + d).clamp(-1, 1) + z).clamp(-1, 1)
        o, pay, _, _, _ = env.step(a.flatten(0, 1).cpu().numpy())
        G += pay
    env.close()
    E = G.reshape(J, C, K, EPS)
    G = E.mean(3)
    say = lambda x: f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** .5:3.0f} ({np.median(x):+5.0f})"
    print(f"{sys.argv[2]} lives, rule of {sys.argv[1]}, standing pay {G[:, 0, 0].mean():.0f}, a tenth of its episodes under {np.quantile(E[:, 0, 0] / np.median(E[:, 0, 0], 1, keepdims=True), .1):.2f} of the life's middle one; mean ± error over {J} lives (median)")
    print(f"   commands at a motor's limit: {edge:.2f}")
    gain = G[:, :, 1:] - G[:, :, :1]
    for c, name in enumerate(CRITICS):
        print(f"   {name:8s}: faces {faces[c]:.2f} | " + " | ".join(f"{z:.3f}: {say(gain[:, c, k])}, up {(gain[:, c, k] > 0).sum()}/{J}" for k, z in enumerate(WAYS[1:])))
    for a, b in ((1, 0), (2, 0), (3, 0), (4, 0), (2, 1), (4, 2)):
        d = gain[:, a] - gain[:, b]
        print(f"   {CRITICS[a]} less {CRITICS[b]}: " + " | ".join(f"{z:.3f}: {say(d[:, k])}, up {(d[:, k] > 0).sum()}/{J}" for k, z in enumerate(WAYS[1:])))


if __name__ == "__main__":
    main()
