"""Where TD7's own networks close a ring on frozen data, and where not. Worlds, readings and forecast in LOOP_LEARNER.md (test 2). usage (repo root): python benchmarks/whole_life_v1/loop_critic.py [long]

Many learners side by side: parameters carry a first axis over learners, the networks and the update are those of cleanrl/td7_continuous_action.py.
"""

import math
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad_and_value, stack_module_state, vmap

sys.path.insert(0, ".")
from cleanrl.td7_continuous_action import Actor, Critic, Encoder, lap_huber  # noqa: E402

D, TURN, GAMMA, UPDATES, INITS = "cuda", 0.15, 0.99, 20000, 2
TOP = TURN / (1 - GAMMA)  # going round for ever at full speed
HALF = math.pi


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def data(kind, width, rng):
    """Steps (angle, act, pay, next angle). The gap, the wall or the door sits at angle pi."""
    n = 40000 if kind.startswith("door") else 20000
    s = rng.uniform(-math.pi, math.pi, 3 * n)
    if kind.startswith("door"):
        near = rng.random(3 * n) < 0.25
        s = np.where(near, math.pi - rng.uniform(0, TURN, 3 * n), s)
    a = rng.uniform(-1, 1, (3 * n, 2))
    raw = s + TURN * a[:, 0]
    over = np.abs(raw) > math.pi
    z = wrap(raw)
    keep = np.ones(3 * n, bool)
    if kind == "gap":
        half = width * TURN / 2
        dist = lambda x: math.pi - np.abs(wrap(x))  # noqa: E731
        keep = (dist(s) >= half) & (dist(z) >= half) & (~over | (width == 0))
    elif kind == "wall":
        z = np.where(over, s, raw)
        keep = ~over | (rng.random(3 * n) < width)
    else:  # door: through it only forwards, with the second act within the window; else thrown back half a ring. Backwards it is shut
        through = np.abs(a[:, 1]) < width / 2
        z = np.where(raw > math.pi, np.where(through, wrap(raw), wrap(raw) - HALF), np.where(raw < -math.pi, s, raw))
    i = np.flatnonzero(keep)[:n]
    pay = np.where((kind == "wall") & over, 0.0, TURN * a[:, 0])
    if kind.startswith("door"):  # what is thrown back is paid back
        pay = np.where((raw > math.pi) & ~through, TURN * a[:, 0] - HALF, np.where(raw < -math.pi, 0.0, TURN * a[:, 0]))
    i = np.resize(i, 40000)
    return s[i], a[i], pay[i], z[i]


def see(x):
    return torch.stack([x.cos(), x.sin()], -1)


def main():
    cases = [("gap", w) for w in (0, 1, 2, 4, 8, 16)] + [("wall", w) for w in (1.0, 0.1, 0.01, 0.0)] + [(k, w) for k in ("door", "door, no noise") for w in (0.8, 0.4, 0.2, 0.1)]
    if "long" in sys.argv:  # after the first table: 80 target updates carry a value only 80 steps on, so even the closed ring stood at half
        cases = [("gap", w) for w in (0, 4, 8, 16)] + [("wall", w) for w in (1.0, 0.1)] + [(k, w) for k in ("door", "door, no noise") for w in (0.4, 0.2)]
    updates = 60000 if "long" in sys.argv else UPDATES
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    sets = [data(k, w, rng) for k, w in cases for _ in range(INITS)]
    N = len(sets)
    s, a, r, z = (torch.tensor(np.stack(x), dtype=torch.float32, device=D) for x in zip(*sets))
    noise = torch.tensor([0.0 if "no noise" in k else 0.2 for k, _ in cases for _ in range(INITS)], device=D)[:, None, None]
    s_, z_, r = see(s), see(z), r[..., None]

    make = dict(actor=lambda: Actor(2, 2), critic=lambda: Critic(2, 2), encoder=lambda: Encoder(2, 2))
    base = {k: f().to(D) for k, f in make.items()}
    P = {k: {n: p.detach().clone().requires_grad_() for n, p in stack_module_state([f().to(D) for _ in range(N)])[0].items()} for k, f in make.items()}
    copy = lambda p: {n: x.detach().clone() for n, x in p.items()}  # noqa: E731
    fixed, fixed_target, actor_target, critic_target = copy(P["encoder"]), copy(P["encoder"]), copy(P["actor"]), copy(P["critic"])
    opt = {k: torch.optim.Adam(P[k].values(), lr=3e-4, fused=True) for k in P}

    class Codes(torch.nn.Module):
        def __init__(self, e):
            super().__init__()
            self.e = e

        def forward(self, s, a=None, zs=None):
            zs = self.e.zs(s) if zs is None else zs
            return zs, (None if a is None else self.e.zsa(zs, a))

    codes = Codes(base["encoder"])
    enc = lambda p, *x: functional_call(codes, {"e." + n: v for n, v in p.items()}, x)  # noqa: E731
    act = lambda p, *x: functional_call(base["actor"], p, x)  # noqa: E731
    crit = lambda p, *x: functional_call(base["critic"], p, x)  # noqa: E731

    def encoder_loss(p, s, a, z):
        zs, zsa = enc(p, s, a)
        return F.mse_loss(zsa, enc(p, z)[0].detach())

    def target(pf, pa, pc, z, r, eps, low, high):
        zs = enc(pf, z)[0]
        a = (act(pa, z, zs) + eps).clamp(-1, 1)
        zsa = enc(pf, z, a, zs)[1]
        return r + GAMMA * crit(pc, z, a, zsa, zs).min(1, keepdim=True)[0].clamp(low, high)

    def critic_loss(p, pf, s, a, y):
        zs, zsa = enc(pf, s, a)
        td = (crit(p, s, a, zsa, zs) - y).abs()
        return lap_huber(td), td.max(1)[0]

    def actor_loss(p, pf, pc, s):
        zs = enc(pf, s)[0]
        a = act(p, s, zs)
        return -crit(pc, s, a, enc(pf, s, a, zs)[1], zs).mean()

    g_enc, g_act = vmap(grad_and_value(encoder_loss)), vmap(grad_and_value(actor_loss))
    g_crit, v_target = vmap(grad_and_value(critic_loss, has_aux=True)), vmap(target)

    def step(name, grads):
        for n, p in P[name].items():
            p.grad = grads[n]
        opt[name].step()

    size = s.shape[1]
    priority = torch.ones(N, size, device=D)
    low, high = torch.zeros(N, device=D), torch.zeros(N, device=D)
    least, most = torch.full((N,), 1e8, device=D), torch.full((N,), -1e8, device=D)
    row = torch.arange(N, device=D)[:, None]
    tight = {k: {n: p.detach() for n, p in P[k].items()} for k in P}  # views that follow the updates in place
    for t in range(1, updates + 1):
        i = torch.searchsorted(priority.cumsum(1), torch.rand(N, 256, device=D) * priority.sum(1, keepdim=True)).clamp(max=size - 1)
        bs, ba, br, bz = s_[row, i], a[row, i], r[row, i], z_[row, i]
        step("encoder", g_enc(tight["encoder"], bs, ba, bz)[0])
        with torch.no_grad():
            eps = (torch.randn_like(ba) * noise).clamp(-0.5, 0.5)
            y = v_target(fixed_target, actor_target, critic_target, bz, br, eps, low, high)
            least, most = torch.minimum(least, y.amin((1, 2))), torch.maximum(most, y.amax((1, 2)))
        grads, (_, td) = g_crit(tight["critic"], fixed, bs, ba, y)
        step("critic", grads)
        priority[row, i] = td.clamp(min=1).pow(0.4)
        if t % 2 == 0:
            step("actor", g_act(tight["actor"], fixed, tight["critic"], bs)[0])
        if t % 250 == 0:
            actor_target, critic_target, fixed_target = copy(P["actor"]), copy(P["critic"]), fixed
            fixed = copy(P["encoder"])
            low, high = least.clone(), most.clone()

        if t in (updates // 4, updates // 2, updates):
            with torch.no_grad():
                edge = torch.tensor([math.pi - (w * TURN / 2 if k == "gap" else 0) for k, w in cases for _ in range(INITS)], device=D)
                x = see(edge - 5 * TURN)[:, None]
                zs = vmap(lambda p, x: enc(p, x)[0])(fixed, x)
                u = vmap(act)(tight["actor"], x, zs)
                q = vmap(crit)(tight["critic"], x, u, vmap(enc)(fixed, x, u, zs)[1], zs).amin((1, 2))
                ends = TURN * (1 - GAMMA**5) / (1 - GAMMA)
                claim = ((q - ends) / (TOP - ends)).reshape(-1, INITS)
                print(f"after {t} updates: claim, 0 = value ends at the gap, 1 = round for ever at full speed (two first weights)")
                for (k, w), c in zip(cases, claim.tolist()):
                    print(f"  {k:15s} {w:5.2f}  " + " ".join(f"{v:6.2f}" for v in c), flush=True)

    print("the sketch on the same data: greatest over recorded steps near the state reached, a join costs its width in time")
    for (k, w), (x, _, pay, y) in list(zip(cases, sets[::INITS]))[:14]:
        order = np.argsort(x)
        x, pay, y = (torch.tensor(v[order], device=D) for v in (x, pay, y))
        near = lambda q: (torch.searchsorted(x, q)[:, None] + torch.arange(-64, 64, device=D)) % len(x)  # noqa: E731
        to = near(y)
        fade = GAMMA ** (wrap(x[to] - y[:, None]).abs() / TURN)
        Q = torch.zeros(len(x), device=D, dtype=torch.float64)
        for _ in range(1500):
            Q = pay + GAMMA * (fade * Q[to]).amax(1)
        at = torch.tensor([math.pi - (w * TURN / 2 if k == "gap" else 0) - 5 * TURN], device=D, dtype=torch.float64)
        ends = TURN * (1 - GAMMA**5) / (1 - GAMMA)
        print(f"  {k:15s} {w:5.2f}  {((Q[near(at)].max().item() - ends) / (TOP - ends)):6.2f}")

    print("by hand, doors: the best claim if each pass has the chance that the noise stays within the window, and refusing is allowed")
    e = np.clip(np.random.default_rng(0).normal(0, 0.2, 400000), -0.5, 0.5)
    n, back, ends = round(2 * math.pi / TURN), round(HALF / TURN), TURN * (1 - GAMMA**5) / (1 - GAMMA)
    for w in (0.8, 0.4, 0.2, 0.1):
        chance, before = (np.abs(e) < w / 2).mean(), 0.0  # before: worth of standing at the door
        for _ in range(3000):
            after, thrown = (TOP * (1 - GAMMA**k) + GAMMA**k * before for k in (n, back))
            before = max(0.0, chance * after + (1 - chance) * (thrown - HALF))
        print(f"  window {w:.1f}: chance per pass {chance:.2f}, claim {GAMMA**5 * before / (TOP - ends):.2f}")


if __name__ == "__main__":
    main()
