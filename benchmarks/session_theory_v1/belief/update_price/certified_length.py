"""Is the length that the act noise itself certifies the right length of a step?

Astra: at a place let Y = r + h(landing) under the rule's own noise, v the direction of its slope, Z the noise along v
in units of sigma, a = E[Z Y], s^2 = Var(Y) - a^2.  Then a move of t sigma along v changes the claim by at least
a t - sqrt2 s (exp(t^2 / 2) - 1), largest at t = sqrt(W(a^2 / (2 s^2))), W Lambert's.  No radius, price or rate: a
bend shows as s, and for a quadratic of small slope the length is slope over bend.  It bounds the critic's CLAIM only.
Here Y is read through the body learnt from the tape, noise across v averaged over one opposite pair, Z by nine-point
quadrature.  Lived in the simulator (a measurement), acts moved directly: the certified move, back by as much, half and
twice it, and the plain slope at the same rms.  Critics as in own_or_many.py: taught on the tape, on 50 or 256 fresh
episodes of the standing rule.
Guesses fixed before running (lead, 28 Dec), natural lives at 49, tape's critic: the certified move gains over 100
(45%); more than plain at its rms (60%); twice it gains less than once (65%).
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
WAYS = (("sure", 0.0), ("sure", 1.0), ("sure", -1.0), ("sure", .5), ("sure", 2.0), ("plain", 1.0))
CRITICS, SETTLE, FRESH = ("tape", "fresh 50", "fresh 256"), 10000, 256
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
    few = 50 * 999
    order = lambda y: y.view(J, 999, FRESH, *y.shape[2:]).transpose(1, 2).flatten(1, 2)  # episode after episode
    fx, fr, fsn, fleft = map(order, (fx, fr, fsn, fleft))
    minds = (taught(x_all[:, :N], tR[:, :N].reshape(J, -1), sn_all[:, :N]), taught(fx[:, :few], fr[:, :few], fsn[:, :few]), taught(fx, fr, fsn))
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
    z9, w9 = np.polynomial.hermite_e.hermegauss(9)
    z9, w9 = (torch.tensor(y, device=dev, dtype=torch.float32) for y in (z9, w9 / w9.sum()))

    def sure(x, m, e, g):
        """The certified move of the command at each place, and its length in sigmas."""
        n = x.shape[1]
        v = g / (g.norm(dim=-1, keepdim=True) + 1e-12)
        side = e - (e * v).sum(-1, keepdim=True) * v
        rep = lambda y: y[:, None].expand(-1, 9, *y.shape[1:]).flatten(1, 2)
        on = (m[:, None] + SIG * z9.view(1, 9, 1, 1) * v[:, None]).flatten(1, 2)
        e1 = rep(e.roll(1, 1))
        Y = sum(told(rep(x), on + z, e1) for z in (rep(side), -rep(side))).view(-1, 9, n).double() / 2
        w = w9.double().view(1, 9, 1)
        Y = Y - (w * Y).sum(1, True)
        a = (w * z9.double().view(1, 9, 1) * Y).sum(1).clamp(min=0)
        s2 = ((w * Y * Y).sum(1) - a * a).clamp(min=1e-12)
        q = a * a / (2 * s2)
        W_ = torch.log1p(q)
        for _ in range(8):
            W_ = W_ - (W_ * W_.exp() - q) / (W_.exp() * (W_ + 1))
        t = W_.clamp(min=0).sqrt().float()
        return SIG * t[..., None] * v, t

    S = wide(torch.stack([L["rows"][0][L["n"][i] - 5000 : L["n"][i] : 2] for L in lives]).to(dev))
    m = rule_(norm_(S))
    e = SIG * torch.randn_like(m)
    parts = [y.split(250, 1) for y in (S, m, e)]
    g = torch.cat([plain(*p) for p in zip(*parts)], 1)
    d, t = (torch.cat(y, 1) for y in zip(*(sure(*p) for p in zip(*parts, g.split(250, 1)))))
    rms = d.square().mean((1, 2)).sqrt()
    unit = (rms / g.square().mean((1, 2)).sqrt()).view(-1, 1, 1)
    alike = torch.cosine_similarity(g.flatten(1), d.flatten(1), dim=1).view(J, C).mean(0)
    rms, spans = rms.view(J, C), t.view(J, C, -1)
    size = torch.tensor([z for _, z in WAYS], device=dev).view(1, K, 1, 1)
    first = K - 1
    env = make_mujoco_vector_env("HalfCheetah-v4", J * C * K * EPS, num_threads=8)
    o = env.reset(seed=[5000 + e for _ in range(J * C * K) for e in range(EPS)])[0]
    Z = torch.randn(1000, 2, 1, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(9), device=dev) * SIG
    G = np.zeros(J * C * K * EPS)
    for t in range(1000):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J * C, K * EPS, 17)
        m = rule_(norm_(x))
        z, e = (Z[t, k].expand(J * C, K, EPS, 6).flatten(1, 2) for k in range(2))
        g, f = plain(x, m, e), first * EPS
        d = torch.cat((sure(x[:, :f], m[:, :f], e[:, :f], g[:, :f])[0], g[:, f:] * unit), 1)
        a = ((m + (size * d.view(J * C, K, EPS, 6)).flatten(1, 2)).clamp(-1, 1) + z).clamp(-1, 1)
        o, pay, _, _, _ = env.step(a.flatten(0, 1).cpu().numpy())
        G += pay
    env.close()
    E = G.reshape(J, C, K, EPS)
    G = E.mean(3)
    say = lambda x: f"{x.mean():+6.0f} ± {x.std(ddof=1) / J ** .5:3.0f} ({np.median(x):+5.0f})"
    print(f"{sys.argv[2]} lives, rule of {sys.argv[1]}, standing pay {G[:, 0, 0].mean():.0f}, a tenth of its episodes under {np.quantile(E[:, 0, 0] / np.median(E[:, 0, 0], 1, keepdims=True), .1):.2f} of the life's middle one; mean ± error over {J} lives (median)")
    for c, name in enumerate(CRITICS):
        gain = G[:, c, 1:] - G[:, c, :1]
        print(f"   {name}: rms of the certified move {rms[:, c].mean():.3f} ({rms[:, c].min():.3f} to {rms[:, c].max():.3f}); its length in sigmas, tenth, middle and ninth tenth of places {' '.join(f'{torch.quantile(spans[:, c].flatten()[::3], p):.2f}' for p in (.1, .5, .9))}; cosine with plain {alike[c]:+.2f}")
        for k, (w, z) in enumerate(WAYS[1:]):
            print(f"      {w:5s} x {z:+.1f}: gain {say(gain[:, k])}, up {(gain[:, k] > 0).sum()}/{J}")
        for text, d in (("slope part of certified", (gain[:, 0] - gain[:, 1]) / 2), ("bend part of certified", (gain[:, 0] + gain[:, 1]) / 2), ("certified less plain", gain[:, 0] - gain[:, 4]), ("twice less once", gain[:, 3] - gain[:, 0]), ("half less once", gain[:, 2] - gain[:, 0])):
            print(f"      {text}: {say(d)}, up {(d > 0).sum()}/{J}")


if __name__ == "__main__":
    main()
