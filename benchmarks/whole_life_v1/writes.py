"""The learners of WRITES.md on recorded lives, many arms at once. No acting, no simulator.
usage (repo root): python benchmarks/whole_life_v1/writes.py KIND OUT LIVES 'JSON'
KIND: plain | whole | cut | kda. LIVES: comma list. JSON: settings; a list of settings gives one arm per life and setting (rates, half-lives), other keys hold for the job."""

import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [".", "benchmarks/whole_life_v1"]
from loops import life  # noqa: E402

BLOCK, LOOK, OUT, END, FAR = 500, 100, 18, 200_000, (60_000, 200_000)
FAR_AT = [2500, 5000, 7500, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 50000, 60000, 70000, 80000, 100000, 120000, 140000, 160000, 180000, 200000]
SHARED = dict(width=512, d=256, blocks=2, vwidth=256, vd=128, rows=1000, starts=32, updates=50, slots=64, vstep=50, marks=[25000, 50000, 100000], pairs="all", size=False, seg=10, past=0, later=False)
OWN = dict(lr=1e-3, wd=0.0, ema=0.995, half=10000.0, vhalf=5000.0, recent=1e9, vrecent=10000.0, old=0.0, roll=1.0, gain=1.5, vgain=1.5, deep=0.0)
dev = "cuda"
torch._dynamo.config.recompile_limit = 64  # one compiled step serves many shapes


def graph_compile(fn):
    return torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})


# -- the lives
class Lives:
    def __init__(self, names):
        xs = [life("tape" if n == "tape" else f"whole_life_rec_v1_{n}") for n in names]
        n = FAR[1] + 21_000
        put = lambda f: torch.from_numpy(np.stack([f(x) for x in xs])).to(dev)  # noqa: E731
        self.s = put(lambda x: x["s"][:n].astype(np.float32))
        self.act = put(lambda x: x["act"][:n].astype(np.float32))

        def change(x):
            d = x["z"][:n].astype(np.float64) - x["s"][:n]
            d[:, 1] = (d[:, 1] + np.pi) % (2 * np.pi) - np.pi
            return np.c_[d, x["pay"][:n]]

        y = put(change)
        self.y = y.float()
        self.sum = F.pad(y.cumsum(1), (0, 0, 1, 0))  # double: sums over any stretch by one difference
        pay = y[:, :, 17].view(len(names), -1, 1000)
        self.rest = pay.flip(2).cumsum(2).flip(2).flatten(1).float()  # pay from here to the end of the episode
        self.x = torch.cat([self.s[..., :1], self.s[..., 1:2].sin(), self.s[..., 1:2].cos(), self.s[..., 2:]], -1)
        h = END
        ends = torch.arange(1000, device=dev).repeat(h // 1000)
        self.var1 = self.y[:, :h].var(1)
        self.varh = {}
        for k in (10, 100):
            i = torch.arange(h, device=dev)[ends <= 1000 - k]
            self.varh[k] = torch.cat([(self.sum[:, i + k] - self.sum[:, i])[..., :17].var(1), ((self.sum[:, i + k] - self.sum[:, i])[..., 17:] / k).var(1)], -1).float()
        self.varrest = self.rest[:, :h].var(1)


def scan(q, k, v, beta, log_decay, state, chunk=32, block=512):
    """`kda_scan` of ppo_continuous_action_session_belief_v2, which also returns the state before every block."""
    from cleanrl.ppo_continuous_action_lifetime_q_v1 import unit_lower_inverse

    q, k, v, beta, log_decay = (t.unflatten(2, (-1, chunk)) for t in (q, k, v, beta, log_decay))
    total = log_decay.cumsum(-2)
    causal = torch.ones(chunk, chunk, device=q.device, dtype=torch.bool).tril()[..., None]
    gap = (total[..., :, None, :] - total[..., None, :, :]).masked_fill(~causal, 0.0)
    keys = gap.exp() * k[..., None, :, :] * causal
    lower = beta[..., None] * (keys @ k[..., None]).squeeze(-1)
    solve = unit_lower_inverse(lower.tril(-1)) * beta[..., None, :]
    from_start = total.exp()
    w, u = solve @ (from_start * k), solve @ v
    last = keys[..., -1, :, :].mT
    p, r = torch.diag_embed(from_start[..., -1, :]) - last @ w, last @ u
    span, count = 1, p.shape[2]
    while span < count:
        head_p, tail_p = p[:, :, :span], p[:, :, span:]
        r = torch.cat((r[:, :, :span], tail_p @ r[:, :, :-span] + r[:, :, span:]), 2)
        p = torch.cat((head_p, tail_p @ p[:, :, :-span]), 2)
        span *= 2
    after = p @ state[:, :, None] + r
    before = torch.cat((state[:, :, None], after[:, :, :-1]), 2)
    writes = u - w @ before
    read = (keys @ q[..., None]).squeeze(-1)
    return ((from_start * q) @ before + read @ writes).flatten(2, 3), after[:, :, -1], before[:, :, :: block // chunk]


# -- networks: every weight has the arm in front
def init(A, cfg, g):
    w, d, v, e = cfg["width"], cfg["d"], cfg["vwidth"], cfg["vd"]
    extra = 128 if cfg["kind"] == "kda" else 0

    def lin(i, o, scale=1.0):
        return (torch.randn(A, i, o, device=dev, generator=g) * scale / math.sqrt(i), torch.zeros(A, 1, o, device=dev))

    p = {}
    p["in.w"], p["in.b"] = lin(24 + extra, w)
    for k in range(cfg["blocks"]):
        p[f"up{k}.w"], p[f"up{k}.b"] = lin(w, w)
        p[f"down{k}.w"], p[f"down{k}.b"] = lin(w, w, 0.1)
    p["f.w"], p["f.b"] = lin(w, d)
    p["gain"], p["map"] = cfg["gain"].view(A, 1, 1).clone(), torch.zeros(A, d, OUT, device=dev)
    if cfg["size"]:
        p["size.w"], p["size.b"] = torch.zeros(A, d + 1, 1, device=dev), torch.zeros(A, 1, 1, device=dev)
    p["v.in.w"], p["v.in.b"] = lin(20 + extra, v)
    p["v.up.w"], p["v.up.b"] = lin(v, v)
    p["v.down.w"], p["v.down.b"] = lin(v, v, 0.1)
    p["v.f.w"], p["v.f.b"] = lin(v, e)
    p["v.gain"], p["v.map"] = cfg["vgain"].view(A, 1, 1).clone(), torch.zeros(A, e, 1, device=dev)
    return p


def lin(p, name, x):
    return torch.baddbmm(p[name + ".b"], x, p[name + ".w"])


def norm(x):
    return F.layer_norm(x, x.shape[-1:])


def unit(f, gain):
    return f * (f.square().sum(-1, keepdim=True) + 1e-6).rsqrt() * gain.exp()


def features(p, blocks, z):
    """z: (arm, rows, normalised body and act)."""
    u = lin(p, "in", z)
    for k in range(blocks):
        u = u + lin(p, f"down{k}", F.silu(lin(p, f"up{k}", norm(u))))
    return unit(F.silu(lin(p, "f", norm(u))), p["gain"])


def worth_features(p, z, place):
    """The claim is of pay per step left, so what is left multiplies it."""
    left = 1 - place / 1000
    u = lin(p, "v.in", torch.cat([z, left, left.square()], -1))
    u = u + lin(p, "v.down", F.silu(lin(p, "v.up", norm(u))))
    return unit(F.silu(lin(p, "v.f", norm(u))), p["v.gain"]) * left


def body(s, mean, sd):
    return (torch.cat([s[..., :1], s[..., 1:2].sin(), s[..., 1:2].cos(), s[..., 2:]], -1) - mean) / sd


class Learner:
    def __init__(self, kind, lives, settings, seed=1):
        shared = {k: v for k, v in settings[0].items() if k in SHARED}
        self.names = [(n, i) for i in range(len(settings)) for n in lives]
        A = self.A = len(self.names)
        cfg = self.cfg = {**SHARED, **shared, "kind": kind}
        for k, v in OWN.items():
            cfg[k] = torch.tensor([float(settings[i].get(k, v)) for _, i in self.names], device=dev)
        self.kind, self.memory = kind, kind in ("whole", "cut")
        self.lives = Lives(lives)
        self.of = torch.tensor([lives.index(n) for n, _ in self.names], device=dev)
        g = torch.Generator(dev).manual_seed(seed)
        self.p = init(A, cfg, g)
        if kind == "kda":
            self.kda_init(seed)
        self.p = {k: v.contiguous().requires_grad_() for k, v in self.p.items()}
        self.avg = {k: v.detach().clone() for k, v in self.p.items()}
        self.m1, self.m2 = ({k: torch.zeros_like(v) for k, v in self.p.items()} for _ in range(2))
        self.count = torch.zeros((), device=dev)
        z = lambda *s: torch.zeros(A, *s, device=dev)  # noqa: E731
        self.mean, self.sd, self.unit, self.vunit = z(1, OUT), z(1, OUT) + 1, z(1, OUT) + 1, z(1, 1) + 1
        self.look_unit, self.low, self.high = z(1, LOOK, OUT) + 1, z(1, 17) - 1e6, z(1, 17) + 1e6
        self.now = torch.zeros((), device=dev)
        S, d, e = cfg["slots"], cfg["d"], cfg["vd"]
        if self.memory:
            self.bound, self.vbound = z(S), z(S)
            self.D0, self.P0 = z(S, d, OUT), z(S, d, d)
            self.vD0, self.vP0 = z(S, e, 1), z(S, e, e)
        if kind == "kda":
            self.bound = z(S)
            self.kept = [(z(S, 8, 32, 32), z(S, 3, 768)) for _ in range(2)]
            self.reader = torch.compile(self.kda_run)
        self.loss = z(4)
        self.look_weight = (1 / torch.arange(1, LOOK + 1, device=dev)).view(1, 1, LOOK, 1)
        self.look_weight = self.look_weight / self.look_weight.sum()
        self.cell = graph_compile(self._cell)
        self.deep, self.held = self.memory and bool((cfg["deep"] > 0).any()), None
        self.graph = None

    # -- data of each arm's life
    def take(self, data, i):
        return data[self.of.view(-1, *[1] * (i.dim() - 1)), i]

    def z(self, i, act=True):
        x = (self.take(self.lives.x, i) - self.mean) / self.sd
        return torch.cat([x, self.take(self.lives.act, i)], -1) if act else x

    def rescale(self, t):
        """Scales of all that was seen before t. Weights are changed so that the forecasts stay what they were."""
        L, of = self.lives, self.of
        x, y = L.x[:, :t], L.y[:, :t]
        mean, sd = x.mean(1)[of][:, None], x.std(1)[of][:, None].clamp(min=1e-2)
        unit = y.square().mean(1).sqrt()[of][:, None]
        done = max(t // 1000 * 1000, 1)
        vunit = L.rest[:, :done].square().mean(1).sqrt()[of][:, None, None].clamp(min=1.0) if t >= 1000 else self.vunit.clone()
        for p in (self.p, self.avg):
            with torch.no_grad():
                for w, b in (("in.w", "in.b"), ("v.in.w", "v.in.b")):
                    p[b] += ((mean - self.mean) / self.sd) @ p[w][:, :OUT]
                    p[w][:, :OUT] *= (sd / self.sd).mT
                p["map"] *= self.unit / unit
                p["v.map"] *= self.vunit / vunit
        self.mean.copy_(mean), self.sd.copy_(sd), self.unit.copy_(unit), self.vunit.copy_(vunit)
        i = torch.randint(0, max(t - LOOK, 1), (4000,), device=dev)
        i = i[i % 1000 <= 1000 - LOOK]
        steps = i[:, None] + torch.arange(1, LOOK + 1, device=dev)
        self.look_unit.copy_((L.sum[:, steps] - L.sum[:, i][:, :, None]).square().mean(1).sqrt().float()[of][:, None])
        lo, hi = L.s[:, :t].amin(1), L.s[:, :t].amax(1)
        lo[:, 1], hi[:, 1] = -1e6, 1e6
        room = 0.2 * (hi - lo)
        self.low.copy_((lo - room)[of][:, None]), self.high.copy_((hi + room)[of][:, None])
        self.now.fill_(float(t))

    # -- foresight applied again and again
    def _cell(self, p, s, act, M, own, extra, mean, sd, unit, low, high):
        z = [body(s, mean, sd), act] + ([extra] if extra is not None else [])
        f = features(p, self.cfg["blocks"], torch.cat(z, -1))
        y = f @ p["map"]
        if own:
            y = y + (f[:, :, None] @ M)[:, :, 0]
        elif M is not None:
            y = y + f @ M
        y = y * unit
        return torch.minimum(torch.maximum(s + y[..., :17], low), high), y

    def look(self, p, s, acts, M=None, extra=None, steps=LOOK):
        """Sums of foretold change and pay after 1..steps acts. M: (arm, d, out) one state for all, or (arm, rows, d, out) one for each."""
        small = {k: v for k, v in p.items() if not k.startswith(("v.", "kda."))}
        start, pay, out = s, 0.0, []
        for i in range(steps):
            s, y = self.cell(small, s, acts[:, :, i], M, M is not None and M.dim() == 4, extra, self.mean, self.sd, self.unit, self.low, self.high)
            pay = pay + y[..., 17:]
            out.append(torch.cat([s - start, pay], -1))
        return torch.stack(out, 2)

    def look_truth(self, i):
        """i: (arm, rows) starts. Sums after 1..LOOK acts and whether the episode still ran."""
        steps = i[..., None] + torch.arange(1, LOOK + 1, device=dev)
        truth = (self.take(self.lives.sum, steps.flatten(1)).view(*steps.shape, OUT) - self.take(self.lives.sum, i)[:, :, None]).float()
        inside = (i % 1000)[..., None] + torch.arange(1, LOOK + 1, device=dev) <= 1000
        acts = self.take(self.lives.act, (steps - 1).flatten(1)).view(*steps.shape, 6)
        return truth, inside[..., None].float(), acts

    def look_loss(self, p, i, M=None, extra=None):
        """The gradient runs through `seg` steps at a time. So the way is walked once without it, and then all its pieces at once with it."""
        A, R, g = self.A, i.shape[1], self.cfg["seg"]
        n = LOOK // g
        truth, inside, acts = self.look_truth(i)
        s = self.take(self.lives.s, i)
        with torch.no_grad():
            way = self.look({k: v.detach() for k, v in p.items()}, s, acts, None if M is None else M.detach(), None if extra is None else extra.detach(), LOOK - g)
            gone = F.pad(way[:, :, g - 1 :: g], (0, 0, 1, 0))  # (arm, start, piece, 18): what was foretold up to each piece
        each = lambda x: None if x is None else x[:, :, None].expand(A, R, n, *x.shape[2:]).flatten(1, 2)  # noqa: E731
        ahead = self.look(p, (s[:, :, None] + gone[..., :17]).flatten(1, 2), acts.view(A, R, n, g, 6).flatten(1, 2), each(M), each(extra), g)
        e = ((ahead.view(A, R, n, g, OUT) + gone[:, :, :, None]).flatten(2, 3) - truth) / self.look_unit
        return (e.square() * inside * self.look_weight).sum((1, 2, 3)) / (OUT * i.shape[1])

    def worth_rows(self, p, i, extra=None):
        """Rows for the memory of worth: claim now less claim `vstep` steps on, against the pay between. After the end there is no claim."""
        j = i + self.cfg["vstep"]
        inside = (i % 1000) + self.cfg["vstep"] < 1000
        j = torch.where(inside, j, i)
        end = torch.where(inside, j, (i // 1000 + 1) * 1000)
        f = worth_features(p, self.z(torch.cat([i, j], 1), False), (torch.cat([i, j], 1) % 1000)[..., None].float())
        fi, fj = f.chunk(2, 1)
        y = (self.take(self.lives.sum, end) - self.take(self.lives.sum, i))[..., 17:].float() / self.vunit
        return fi - fj * inside[..., None], y, fi

    # -- losses, one number per arm
    def _recent(self, u, half):
        """A step before now, drawn with a weight that halves every `half` steps back."""
        t, r = self.now, math.log(2) / half.view(-1, 1)
        back = -torch.log1p(u * torch.expm1(-r * t)) / r
        return (t - back).clamp(min=0)

    def plain_loss(self, p):
        cfg, A = self.cfg, self.A
        i = self._recent(torch.rand(A, cfg["rows"], device=dev), cfg["recent"]).long()
        i = torch.minimum(i, (self.now - 1).long())
        f = self.features(p, self.z(i))
        one = (f @ p["map"] - self.take(self.lives.y, i) / self.unit).square().mean((1, 2))
        j = self._recent(torch.rand(A, cfg["starts"], device=dev), cfg["recent"])
        look = self.look_loss(p, torch.minimum(j, self.now - LOOK).long())
        done = (self.now / 1000).floor() * 1000
        k = (torch.rand(A, 256, device=dev) * 1000 + 1000 * torch.floor(self._recent(torch.rand(A, 256, device=dev), cfg["vrecent"]) / 1000)).long()
        known = (k < done).float()
        claim = worth_features(p, self.z(k, False), (k % 1000)[..., None].float()) @ p["v.map"]
        worth = ((claim - self.take(self.lives.rest, k)[..., None] / self.vunit).square()[..., 0] * known).sum(1) / known.sum(1).clamp(min=1)
        return one, look, worth

    def features(self, p, z):
        return self._features({k: v for k, v in p.items() if not k.startswith(("v.", "kda."))}, z)

    def size(self, p, f, r):
        """Learnt weight of a row in the memory, from its key and from how wrong the slow map was there: known when the row is written."""
        if not self.cfg["size"]:
            return torch.ones_like(r[..., :1])
        shape = r.shape[:-1]
        k = torch.cat([f * (-p["gain"]).exp().view(-1, *[1] * (f.dim() - 1)) * 4, r.square().mean(-1, keepdim=True).add(1e-6).log() / 3], -1).flatten(1, -2)
        return (torch.baddbmm(p["size.b"], k, p["size.w"]) / 2).clamp(-6, 6).exp().view(*shape, 1)

    def stretch(self, f, y, D, P):
        """One Cholesky factor holds the error at every step as foretold from every earlier state."""
        miss = y - f @ D
        fP = f @ P
        L = torch.linalg.cholesky_ex(fP @ f.mT + torch.eye(f.shape[-2], device=dev, dtype=f.dtype))[0]
        white = torch.linalg.solve_triangular(L, torch.cat([miss, fP], -1), upper=False)
        return miss, L, white[..., : y.shape[-1]], white[..., y.shape[-1] :]

    def pair_loss(self, miss, L, w):
        """Mean over states i and later steps j of the squared error at j foretold from the state after i writes."""
        T = L.shape[-1]
        if self.cfg["pairs"] == "next":
            return (w * L.diagonal(dim1=-2, dim2=-1)[..., None]).square().mean((-1, -2))
        e = miss[..., :, None, :] - F.pad((L[..., None] * w[..., None, :, :]).cumsum(-2), (0, 0, 1, 0))[..., :-1, :]  # step j, after i writes
        seen = torch.ones(T, T, device=dev).tril()[..., None]
        if self.cfg["pairs"] == "octaves":
            gap = (torch.arange(T, device=dev)[:, None] - torch.arange(T, device=dev) + 1).clamp(min=1)
            seen = seen / gap[..., None]
        seen = seen / seen.sum()
        return (e.square() * seen).sum((-1, -2, -3)) / miss.shape[-1]

    def later_loss(self, p):
        """States drawn along the life, each asked for steps drawn from all of the life after it, near and far alike by the
        logarithm of the distance. Nothing is written in between, so every later error corrects the one state it was foretold from."""
        cfg, A, B = self.cfg, self.A, 2
        n, m = cfg["rows"] // B, cfg["starts"] // B
        b = torch.floor(torch.rand(A, B, device=dev) * (self.now - LOOK).clamp(min=1))
        D, _ = self.past_state(p, b)
        ahead = lambda k, end: (b[..., None] + torch.exp(torch.rand(A, B, k, device=dev) * (end - b).clamp(min=1).log()[..., None]) - 1).long()  # noqa: E731
        i = torch.minimum(ahead(n, self.now), (self.now - 1).long())
        f = self.features(p, self.z(i.flatten(1))).view(A, B, n, -1)
        y = self.take(self.lives.y, i.flatten(1)).view(A, B, n, OUT) / self.unit[:, None]
        one = (y - f @ (p["map"][:, None] + D)).square().mean((1, 2, 3))
        k = torch.minimum(ahead(m, self.now - LOOK), (self.now - LOOK).long())
        return one, self.look_loss(p, k.flatten(1), D[:, :, None].expand(A, B, m, *D.shape[2:]).flatten(1, 2))

    def stretch_loss(self, p, arm):
        cfg, A = self.cfg, self.A
        T, B = 250, cfg["rows"] // 250
        slot = (torch.rand(A, B, device=dev) * cfg["slots"]).long()
        b = self.bound[arm, slot]
        if cfg["past"]:
            b = torch.floor(torch.rand(A, B // 2, device=dev) * (self.now - T + 1).clamp(min=1)).repeat(1, 2)
        near = b + torch.floor(torch.rand(A, B, device=dev) * 251)
        far = b + torch.floor(torch.rand(A, B, device=dev) * (self.now - T + 1 - b).clamp(min=1))
        start = torch.where(torch.rand(A, B, device=dev) < cfg["old"].view(-1, 1), far, near)
        start = torch.minimum(start, self.now - T).clamp(min=0).long()
        i = start[..., None] + torch.arange(T, device=dev)
        f = self.features(p, self.z(i.flatten(1))).view(A, B, T, -1)
        y = self.take(self.lives.y, i.flatten(1)).view(A, B, T, OUT) / self.unit[:, None]
        D, P = [t.repeat(1, 2, 1, 1) for t in self.past_state(p, b[:, : B // 2])] if cfg["past"] else (self.D0[arm, slot], self.P0[arm, slot])
        if self.deep:
            D, P = D.requires_grad_(), P.requires_grad_()
            self.held = D, P, b
        res = y - (f.flatten(1, 2) @ p["map"]).view_as(y)
        by = self.size(p, f, res)
        miss, L, w, u = self.stretch(f * by, res * by, D, P)
        one = self.pair_loss(miss / by, L / by, w).mean(1)
        R = cfg["starts"] // B
        c = (torch.rand(A, B, R, device=dev) * T).long()
        before = (torch.arange(T, device=dev) < c[..., None]).float()  # writes made before the look
        M = D[:, :, None] + torch.einsum("abrt,abtd,abto->abrdo", before, u, w)
        look = self.look_loss(p, torch.minimum((start[..., None] + c).flatten(1), (self.now - LOOK).long()), M.flatten(1, 2))
        return one, look

    def state_loss(self, p):
        cfg, A = self.cfg, self.A
        arm = torch.arange(A, device=dev)[:, None]
        one, look = self.later_loss(p) if cfg["later"] else self.stretch_loss(p, arm)
        # worth: chains of rows through 8 episodes, asked for the pay that came
        n, E = cfg["vstep"], 8
        vslot = (torch.rand(A, 2, device=dev) * cfg["slots"]).long()
        first = torch.minimum(self.vbound[arm, vslot], (self.now / 1000).floor() - E).clamp(min=0)
        gap = min(n, 50)
        chain = torch.arange(E * 1000 // gap, device=dev) * gap
        k = (first[..., None] * 1000 + torch.floor(torch.rand(A, 2, 1, device=dev) * gap) + chain).long()
        weight = math.sqrt(gap / n)
        known = (k // 1000 < (self.now / 1000).floor()).float()[..., None]
        if self.kind == "cut":
            E1 = 1000 // gap
            k = k.reshape(A, 2 * E, E1)
            row, vy, q = (t.reshape(A, 2 * E, E1, -1) for t in self.worth_rows(p, k.flatten(1)))
            known, truth = known.reshape(A, 2 * E, E1, 1), self.take(self.lives.rest, k.flatten(1)).reshape(A, 2 * E, E1, 1) / self.vunit[:, None]
            vD, vP = torch.zeros(A, 2 * E, cfg["vd"], 1, device=dev), torch.eye(cfg["vd"], device=dev).expand(A, 2 * E, -1, -1)
        else:
            row, vy, q = (t.reshape(A, 2, len(chain), -1) for t in self.worth_rows(p, k.flatten(1)))
            truth = self.take(self.lives.rest, k.flatten(1)).view_as(known) / self.vunit[:, None]
            vD, vP = self.vD0[arm, vslot], self.vP0[arm, vslot]
        slow = lambda t: (t.flatten(1, 2) @ p["v.map"]).view(*t.shape[:-1], 1)  # noqa: E731
        _, _, vw, vu = self.stretch(row * known * weight, (vy - slow(row)) * known * weight, vD, vP)
        reach = F.pad(((q @ vu.mT)[..., None] * vw[..., None, :, :]).cumsum(-2), (0, 0, 1, 0))[..., :-1, :]
        ve = truth[..., :, None, :] - slow(q)[..., :, None, :] - (q @ vD)[..., :, None, :] - reach
        told = torch.minimum(k + n, (k // 1000 + 1) * 1000)  # when a row is known
        seen = (F.pad(told, (1, 0))[..., None, :-1] <= k[..., None]).float()[..., None] * known[..., None, :]
        worth = (ve.square() * seen).sum((1, 2, 3, 4)) / seen.sum((1, 2, 3, 4)).clamp(min=1)
        return one, look, worth

    def drawn(self, b, R):
        """R steps before each b, drawn as they weigh in the state there, and how many of its steps each stands for."""
        first = torch.floor(b / 1000) * 1000 * (self.kind == "cut")
        span, r = (b - first)[..., None], math.log(2) / self.cfg["half"].view(-1, 1, 1)
        back = -torch.log1p(torch.rand(*b.shape, R, device=dev) * torch.expm1(-r * span)) / r
        i = torch.minimum((b[..., None] - back).clamp(min=0), self.now - 1).long()
        return i, (-torch.expm1(-r * span) / r / R)[..., None]

    def past_state(self, p, b):
        """The state at b under the very weights being trained, made of `past` steps that stand for the whole life before it.
        The gradient of all later errors runs through it to the keys of every one of them."""
        A, B, R = self.A, b.shape[1], self.cfg["past"]
        i, weigh = self.drawn(b, R)
        f = self.features(p, self.z(i.flatten(1))).view(A, B, R, -1)
        miss = self.take(self.lives.y, i.flatten(1)).view(A, B, R, OUT) / self.unit[:, None] - f @ p["map"][:, None]
        f, miss = (f * weigh.sqrt()).double(), (miss * weigh.sqrt()).double()
        eye = torch.eye(f.shape[-1], device=dev, dtype=torch.double)
        L = torch.linalg.cholesky_ex(f.mT @ f + eye)[0]
        half = torch.linalg.solve_triangular(L, torch.cat([f.mT @ miss, eye.expand_as(L)], -1), upper=False)
        a, inv = half[..., :OUT], half[..., OUT:]
        return (inv.mT @ a).float(), (inv.mT @ inv).float()

    def past_loss(self, p, D, P, b, gD, gP):
        """The later errors go on to every write that made the state they were given. D = P (B - G S), P = (G + I)^-1, with
        G, B sums over all earlier steps: their gradients are had in closed form, and steps drawn from the whole past, as
        they weigh in the state, stand for the sums. S is the slow map. The value means nothing, its gradient is the rest of the true one."""
        A, B, R = self.A, b.shape[1], self.cfg["rows"] // b.shape[1]
        slow = p["map"][:, None]
        gB = P @ gD
        gG = -P @ (gP + gP.mT) @ P / 2 - gB @ (slow.detach() + D).mT
        i, weigh = self.drawn(b, R)
        f = self.features(p, self.z(i.flatten(1))).view(A, B, R, -1)
        y = self.take(self.lives.y, i.flatten(1)).view(A, B, R, OUT) / self.unit[:, None]
        rows = ((f @ gG) * f).sum(-1, keepdim=True) + ((f @ gB) * y).sum(-1, keepdim=True)
        return (rows * weigh).sum((1, 2, 3)) - ((gD - gB) * slow).sum((1, 2, 3))

    # -- one update, held in one CUDA graph
    def update(self):
        names = list(self.p)
        one, look, worth = {"plain": self.plain_loss, "whole": self.state_loss, "cut": self.state_loss, "kda": self.kda_loss}[self.kind](self.p)
        total = (one + self.cfg["roll"] * look + worth).sum()
        if self.deep:
            D, P, b = self.held
            *grads, gD, gP = torch.autograd.grad(total, [self.p[k] for k in names] + [D, P])
            past = (self.past_loss(self.p, D.detach(), P.detach(), b, gD, gP) * self.cfg["deep"]).sum()
            more = torch.autograd.grad(past, [self.p[k] for k in names], allow_unused=True)
            grads = [g if m is None else g + m for g, m in zip(grads, more)]
        else:
            grads = torch.autograd.grad(total, [self.p[k] for k in names])
        with torch.no_grad():
            grads = [torch.nan_to_num(g, 0.0, 0.0, 0.0) for g in grads]
            for part in (True, False):  # body and worth are clipped apart, as they share nothing
                at = [n for n, k in enumerate(names) if k.startswith("v.") == part]
                size = torch.stack([grads[n].flatten(1).square().sum(1) for n in at]).sum(0).sqrt()
                for n in at:
                    grads[n] = grads[n] * (1 / size.clamp(min=1)).view(-1, *[1] * (grads[n].dim() - 1))
            self.count += 1
            fix1, fix2 = 1 - 0.9**self.count, 1 - 0.999**self.count
            hold = torch.minimum(self.cfg["ema"], self.count / (self.count + 10))
            for g, k in zip(grads, names):
                w = [-1] + [1] * (g.dim() - 1)
                self.m1[k].lerp_(g, 0.1)
                self.m2[k].lerp_(g.square(), 0.001)
                if k.endswith(".w"):
                    self.p[k].mul_(1 - (self.cfg["lr"] * self.cfg["wd"]).view(w))
                self.p[k].sub_(self.cfg["lr"].view(w) * (self.m1[k] / fix1) / ((self.m2[k] / fix2).sqrt() + 1e-8))
                self.avg[k].lerp_(self.p[k], (1 - hold).view(w))
            self.loss.copy_(torch.stack([one, look, worth, size], 1))

    def capture(self):
        self._features = graph_compile(lambda p, z: features(p, self.cfg["blocks"], z))
        if self.kind == "kda":
            self._kda_run = graph_compile(self.kda_run)
        keep = [self.count, *self.p.values(), *self.avg.values(), *self.m1.values(), *self.m2.values()]
        saved = [t.detach().clone() for t in keep]
        for _ in range(3):
            self.update()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.update()
        with torch.no_grad():
            for t, s in zip(keep, saved):
                t.copy_(s)

    # -- reading the life again under given weights
    @torch.no_grad()
    def read(self, p, t):
        """Sums of keys and values of each block of 500 steps, and of the rows of worth known by the end of each block."""
        cfg, A, n = self.cfg, self.A, t // BLOCK
        G, B, vG, vB = [], [], [], []
        for a in range(0, n, 40):
            m = min(a + 40, n) - a
            i = torch.arange(a * BLOCK, (a + m) * BLOCK, device=dev).expand(A, -1)
            f = features(p, cfg["blocks"], self.z(i)).view(A, m, BLOCK, -1)
            y = (self.take(self.lives.y, i) / self.unit).view(A, m, BLOCK, OUT)
            by = self.size(p, f, y - (f.flatten(1, 2) @ p["map"]).view_as(y))
            G.append((f * by).mT @ (f * by)), B.append((f * by).mT @ (y * by))
            k = torch.arange(a * BLOCK, (a + m) * BLOCK, 10, device=dev)
            row, vy, _ = self.worth_rows(p, k.expand(A, -1))
            row, vy = row.view(A, m, -1, cfg["vd"]), vy.view(A, m, -1, 1)
            late = (k % 1000 + cfg["vstep"] > 500).view(m, -1, 1) & (k % 1000 < 500).view(m, -1, 1)  # known only in the next block
            w = 10 / cfg["vstep"]
            vG.append(torch.stack([(row * ~late).mT @ row, (row * late).mT @ row], 2) * w), vB.append(torch.stack([(row * ~late).mT @ vy, (row * late).mT @ vy], 2) * w)
        G, B, vG, vB = torch.cat(G, 1), torch.cat(B, 1), torch.cat(vG, 1), torch.cat(vB, 1)
        shift = lambda q: q[:, :, 0] + F.pad(q[:, :, 1], (0, 0, 0, 0, 1, 0))[:, :-1]  # noqa: E731
        return G, B, shift(vG), shift(vB)

    @torch.no_grad()
    def states(self, p, sums, at, vat):
        """The memory at the starts of blocks `at`, and of worth at `vat`: (arm, slots) block numbers."""
        n = sums[0].shape[1]
        out = []
        for S, V, b, half, slow in ((sums[0], sums[1], at, self.cfg["half"], p["map"]), (sums[2], sums[3], vat, self.cfg["vhalf"], p["v.map"])):
            age = (b[..., None] - 1 - torch.arange(n, device=dev)).float()
            w = torch.where(age >= 0, 0.5 ** (age.clamp(min=0) * BLOCK / half.view(-1, 1, 1)), 0.0)
            if self.kind == "cut":
                w = w * (torch.arange(n, device=dev) // 2 == b[..., None] // 2)
            D, P = [], []  # single precision loses the directions met least
            for wk in w.double().split(16, 1):
                gk, vk = (sum(a @ c.flatten(2).double() for a, c in zip(wk.split(80, 2), x.split(80, 1))).unflatten(2, (slow.shape[1], -1)) for x in (S, V))
                L = torch.linalg.cholesky(gk + torch.eye(slow.shape[1], device=dev, dtype=torch.double))
                D.append(torch.cholesky_solve(vk - gk @ slow[:, None].double(), L).float()), P.append(torch.cholesky_inverse(L).float())
            out += [torch.cat(D, 1), torch.cat(P, 1)]
        return out

    def reread(self, t):
        """States for the next round of training, under the weights being trained."""
        n, S = t // BLOCK, self.cfg["slots"]
        at = torch.floor(torch.rand(self.A, S, device=dev) * n).long()
        if self.kind == "kda":
            return self.kda_keep(self.kda_read(self.p, t, at)[1], at)
        vat = 2 * torch.floor(torch.rand(self.A, S, device=dev) * max(n // 2 - 7, 1)).long()
        p = {k: v.detach() for k, v in self.p.items()}
        D, P, vD, vP = self.states(p, self.read(p, t), at, vat)
        self.bound.copy_(at * BLOCK), self.vbound.copy_(vat // 2)
        self.D0.copy_(D), self.P0.copy_(P), self.vD0.copy_(vD), self.vP0.copy_(vP)

    # -- scoring
    @torch.no_grad()
    def foretell(self, p, t, mem, write=True, extra=None):
        """Forecasts for the block after t. mem: (D, P, vD, vP) at t, or None. Errors in raw units, truth less forecast."""
        cfg, A = self.cfg, self.A
        i = torch.arange(t, t + BLOCK, device=dev).expand(A, -1)
        j = i[:, ::10]
        z = self.z(i)
        f = features(p, cfg["blocks"], z if extra is None else torch.cat([z, extra], -1))
        y = self.take(self.lives.y, i) / self.unit
        slow = f @ p["map"]
        out = dict(doubt=torch.zeros(A, BLOCK, device=dev), size=torch.zeros(A, BLOCK, device=dev))
        M = None
        if mem is None:
            e = y - slow
        else:
            by = self.size(p, f, y - slow)
            miss, L, w, u = self.stretch(f * by, (y - slow) * by, mem[0], mem[1])
            diag = L.diagonal(dim1=-2, dim2=-1)
            e = (w * diag[..., None] if write else miss) / by
            out["doubt"] = diag.square() - 1
            out["size"] = 1 - 1 / diag.square()  # share of its own error that a write mends
            if write:
                gone = u.unflatten(1, (50, 10)), w.unflatten(1, (50, 10))
                M = mem[0][:, None] + F.pad((gone[0].mT @ gone[1]).cumsum(1), (0, 0, 0, 0, 1, 0))[:, :-1]
            else:
                M = mem[0]
        out["one"] = (e * self.unit).half()
        out["said"] = ((y - e) * self.unit).half()
        truth, inside, acts = self.look_truth(j)
        ahead = self.look(p, self.take(self.lives.s, j), acts, M, None if extra is None else extra[:, ::10])
        miss = torch.where(inside.bool(), truth - ahead, torch.nan)
        for h in (10, 100):
            out[f"look{h}"] = torch.cat([miss[:, :, h - 1, :17], miss[:, :, h - 1, 17:] / h], -1)
        # worth
        n = cfg["vstep"]
        q = torch.cat([j, j + 10], 1).clamp(max=t // 1000 * 1000 + 999)
        vz = self.z(q, False)
        if extra is not None:
            vz = torch.cat([vz, extra[:, ::10].repeat(1, 2, 1)], -1)
        vf = worth_features(p, vz, (q % 1000)[..., None].float())
        claim = vf @ p["v.map"]
        if mem is not None:
            claim = claim + vf @ mem[2]
            if write:  # rows that became known within the block
                r = t - n + 10 * torch.arange(1, 50, device=dev)
                ok = ((r >= t // 1000 * 1000) & (r % 1000 + n < 1000)).float()[None, :, None]
                row, vy, _ = self.worth_rows(p, r.clamp(min=0).expand(A, -1))
                w = math.sqrt(10 / n)
                _, _, vw, vu = self.stretch(row * ok * w, (vy - row @ p["v.map"]) * ok * w, mem[2], mem[3])
                reach = F.pad(((vf @ vu.mT)[..., None] * vw[:, None]).cumsum(2), (0, 0, 1, 0))  # question, after c rows
                at = torch.arange(50, device=dev).repeat(2)
                claim = claim + reach[:, torch.arange(100, device=dev), at]
        a, b = (claim * self.vunit)[..., 0].chunk(2, 1)
        out["rest"] = self.take(self.lives.rest, j) - a
        ten = (self.take(self.lives.sum, j + 10) - self.take(self.lives.sum, j))[..., 17].float()
        out["ten"] = torch.where(j % 1000 + 10 < 1000, ten - (a - b), torch.nan)
        return out

    @torch.no_grad()
    def far(self, p, start, D=None, state=None):
        """Share of the spread left unexplained on steps not yet come to, by one held state. (arm, 3 looks, 18)"""
        i = torch.arange(start, start + (20_000 if start == FAR[1] else 10_000), 10, device=dev).expand(self.A, -1)
        z, extra = self.z(i), None
        if state is not None:  # the state answers the steps to come and takes nothing in
            small = {k: v for k, v in p.items() if k.startswith("kda.")}
            extra = []
            for a in range(int(i[0, 0]), int(i[0, 0]) + 10 * i.shape[1], 500):
                h, state, _ = self.kda_run(small, self.token(torch.arange(a, a + 500, device=dev).expand(self.A, -1))[:, None], state, hold=True)
                extra.append(h[:, 0, ::10])
            extra = torch.cat(extra, 1)
            z = torch.cat([z, extra], -1)
        f = features(p, self.cfg["blocks"], z)
        y = f @ (p["map"] if D is None else p["map"] + D) * self.unit
        out = [(self.take(self.lives.y, i) - y).square().mean(1) / self.lives.var1[self.of]]
        j = i[:, ::5]
        ok = j[0] % 1000 <= 900
        j = j[:, ok]
        truth, _, acts = self.look_truth(j)
        e = truth - self.look(p, self.take(self.lives.s, j), acts, D, None if extra is None else extra[:, ::5][:, ok])
        for h in (10, 100):
            m = torch.cat([e[:, :, h - 1, :17], e[:, :, h - 1, 17:] / h], -1)
            out.append(m.square().mean(1) / self.lives.varh[h][self.of])
        return torch.stack(out, 1)

    @torch.no_grad()
    def split(self, p, t, mem, state=None):
        """The next 10k steps under the weights of t: error of the state held; of the state writing on; and of the best map on these keys, fitted on every other block of these very steps. (arm, 3, body | pay)"""
        A, n = self.A, 20
        i = torch.arange(t, t + n * BLOCK, device=dev).expand(A, -1)
        z = self.z(i)
        if state is not None:
            small, extra = {k: v for k, v in p.items() if k.startswith("kda.")}, []
            for a in range(n):
                h, state, _ = self.reader(small, self.token(i[:, a * BLOCK : (a + 1) * BLOCK])[:, None], state)
                extra.append(h[:, 0])
            z = torch.cat([z, torch.cat(extra, 1)], -1)
        f = features(p, self.cfg["blocks"], z)
        r = self.take(self.lives.y, i) / self.unit - f @ p["map"]
        if mem is not None:
            D, P, on = mem[0], mem[1], []
            for a in range(n):
                g, q = f[:, a * BLOCK : (a + 1) * BLOCK], r[:, a * BLOCK : (a + 1) * BLOCK]
                by = self.size(p, g, q)
                _, L, w, u = self.stretch(g * by, q * by, D, P)
                on.append(w * L.diagonal(dim1=-2, dim2=-1)[..., None] / by)
                D, P = D + u.mT @ w, P - u.mT @ u
            on, r = torch.cat(on, 1), r - f @ mem[0]
        spread = (self.lives.var1[self.of] / self.unit[:, 0].square())[:, None]
        share = lambda e: torch.stack([(e.square() / spread)[..., :17].mean((1, 2)), (e.square() / spread)[..., 17].mean(1)], -1)  # noqa: E731
        fold, best = torch.arange(n * BLOCK, device=dev) // BLOCK % 2, share(r)
        held = best
        for lam in (0.03, 0.3, 3.0, 30.0, 300.0):
            left = torch.zeros_like(r)
            for k in (0, 1):
                a, b = f[:, fold == k].double(), r[:, fold == k].double()
                M = torch.linalg.solve(a.mT @ a + lam * torch.eye(a.shape[-1], device=dev, dtype=torch.double), a.mT @ b).float()
                left[:, fold != k] = r[:, fold != k] - f[:, fold != k] @ M
            best = torch.minimum(best, share(left))
        return torch.stack([held, share(on) if mem is not None else held, best], 1)

    def shares(self, out):
        """Unexplained shares of one block: body and pay, for each look; worth; its change over ten acts."""
        L, of = self.lives, self.of
        rows = []
        for name, var in (("one", L.var1), ("look10", L.varh[10]), ("look100", L.varh[100])):
            s = out[name].float().square().nanmean(1) / var[of]
            rows += [s[:, :17].mean(1), s[:, 17]]
        rows += [out["rest"].square().mean(1) / L.varrest[of], out["ten"].square().nanmean(1) / (100 * L.varh[10][of, 17])]
        return torch.stack(rows, 1)

    # -- the usual KDA
    def kda_init(self, seed):
        from cleanrl.ppo_continuous_action_lifetime_q_v1 import KimiDeltaLayer

        torch.manual_seed(seed)
        self._kda_run = self.kda_run
        self.layers = [KimiDeltaLayer(128, 8, 32).to(dev) for _ in range(2)]
        for n, layer in enumerate(self.layers):
            for k, v in layer.named_parameters():
                self.p[f"kda.{n}.{k}"] = v.detach().expand(self.A, *v.shape).clone()
        g = torch.Generator(dev).manual_seed(seed + 1)
        r = lambda i, o, s=1.0: torch.randn(self.A, i, o, device=dev, generator=g) * s / math.sqrt(i)  # noqa: E731
        self.p["kda.in.w"], self.p["kda.in.b"] = r(26, 128), torch.zeros(self.A, 1, 128, device=dev)
        for n in range(2):
            self.p[f"kda.up{n}.w"], self.p[f"kda.up{n}.b"] = r(128, 256), torch.zeros(self.A, 1, 256, device=dev)
            self.p[f"kda.down{n}.w"], self.p[f"kda.down{n}.b"] = r(256, 128, 0.1), torch.zeros(self.A, 1, 128, device=dev)

    def token(self, i):
        last = (i - 1).clamp(min=0)
        fresh = (i % 1000 == 0).float()[..., None]
        pay = self.take(self.lives.y, last)[..., 17:] / self.unit[..., 17:]
        return torch.cat([self.z(i, False), self.take(self.lives.act, last) * (1 - fresh), pay * (1 - fresh), fresh], -1)

    def kda_run(self, p, x, state, hold=False):
        """x: (arm, batch, blocks * 500, 26). Blocks are filled up to 512 with steps that write and fade nothing. Returns what is read, the state after, and the states before every block."""
        A, B, T, _ = x.shape
        h = torch.baddbmm(p["kda.in.b"], x.flatten(1, 2), p["kda.in.w"]).view(A, B, T, 128)
        after, starts = [], []
        for n, layer in enumerate(self.layers):
            memory, lag = state[n]
            u = F.rms_norm(h, (128,), eps=1e-5)
            q = {k: p[f"kda.{n}.{k}"] for k, _ in layer.named_parameters()}
            mul = lambda t, w: (t.flatten(1, 2) @ w.mT).view(A, B, T, -1)  # noqa: E731
            frames = torch.cat([lag, mul(u, q["qkv.weight"])], 2)
            mixed = sum(frames[:, :, k : k + T] * q["conv"][:, None, None, :, 0, k] for k in range(4))
            qs, ks, vs = F.silu(mixed).unflatten(-1, (3, 8, 32)).unbind(-3)
            qs, ks = F.normalize(qs, dim=-1, eps=1e-6), F.normalize(ks, dim=-1, eps=1e-6)
            beta = (mul(u, q["rate.weight"]) + q["rate.bias"][:, None, None]).sigmoid()
            fade = -F.softplus(mul(mul(u, q["forget.0.weight"]), q["forget.1.weight"]) + q["forget.1.bias"][:, None, None]).unflatten(-1, (8, 32))
            if hold:
                beta, fade = beta * 0, fade * 0
            fill = lambda t: F.pad(t.unflatten(2, (T // 500, 500)), (0, 0) * (t.dim() - 3) + (0, 12)).flatten(2, 3).flatten(0, 1).transpose(1, 2)  # noqa: E731
            got, last, before = scan(fill(qs), fill(ks), fill(vs), fill(beta), fill(fade), memory.flatten(0, 1))
            got = got.transpose(1, 2).unflatten(1, (T // 500, 512))[:, :, :500].flatten(1, 2).unflatten(0, (A, B))
            got = got * got.square().mean(-1, keepdim=True).add(1e-5).rsqrt() * q["norm_scale"][:, None, None, None]
            gate = mul(mul(u, q["gate.0.weight"]), q["gate.1.weight"]).sigmoid()
            h = h + mul(got.flatten(-2) * gate, q["out.weight"])
            r = F.rms_norm(h, (128,), eps=1e-5).flatten(1, 2)
            h = h + torch.baddbmm(p[f"kda.down{n}.b"], F.silu(torch.baddbmm(p[f"kda.up{n}.b"], r, p[f"kda.up{n}.w"])), p[f"kda.down{n}.w"]).view_as(h)
            after.append((last.unflatten(0, (A, B)), frames[:, :, -3:]))
            starts.append((before.unflatten(0, (A, B)).transpose(2, 3), frames[:, :, torch.arange(0, T, 500, device=dev)[:, None] + torch.arange(3, device=dev)]))
        return F.rms_norm(h, (128,), eps=1e-5), after, starts

    def kda_blank(self, B):
        return [(torch.zeros(self.A, B, 8, 32, 32, device=dev), torch.zeros(self.A, B, 3, 768, device=dev)) for _ in self.layers]

    def kda_keep(self, kept, at):
        for (a, b), (c, d) in zip(self.kept, kept):
            a.copy_(c), b.copy_(d)
        self.bound.copy_(at * BLOCK)

    @torch.no_grad()
    def kda_read(self, p, t, slots=None):
        """The whole life read in order. The state at t, and those before the blocks `slots` (arm, slots)."""
        p = {k: v.detach() for k, v in p.items() if k.startswith("kda.")}
        state, n, kept = self.kda_blank(1), t // BLOCK, None
        if slots is not None:
            kept = [(torch.zeros(self.A, slots.shape[1], 8, 32, 32, device=dev), torch.zeros(self.A, slots.shape[1], 3, 768, device=dev)) for _ in self.layers]
        a, arm = 0, torch.arange(self.A, device=dev)[:, None]
        while a < n:
            m = 8 if n - a >= 8 else 1
            i = torch.arange(a * BLOCK, (a + m) * BLOCK, device=dev).expand(self.A, -1)
            _, state, starts = self.reader(p, self.token(i)[:, None], state)
            if slots is not None:
                here = ((slots >= a) & (slots < a + m)).float()
                at = (slots - a).clamp(0, m - 1)
                for (M, g), (km, kg) in zip(starts, kept):
                    km += M[arm, 0, at] * here[..., None, None, None]
                    kg += g[arm, 0, at] * here[..., None, None]
            a += m
        if slots is not None:  # the state at t itself
            here = (slots == n).float()
            for (M, g), (km, kg) in zip(state, kept):
                km += M * here[..., None, None, None]
                kg += g * here[..., None, None]
        return state, kept

    def kda_loss(self, p):
        cfg, A, B = self.cfg, self.A, self.cfg["rows"] // 500
        arm = torch.arange(A, device=dev)[:, None]
        slot = (torch.rand(A, B, device=dev) * cfg["slots"]).long()
        i = (self.bound[arm, slot][..., None] + torch.arange(500, device=dev)).long()
        state = [(m[arm, slot], l[arm, slot]) for m, l in self.kept]
        small = {k: v for k, v in p.items() if k.startswith("kda.")}
        h, _, _ = self._kda_run(small, self.token(i.flatten(1)).view(A, B, 500, -1), state)
        i, h = i.flatten(1), h.flatten(1, 2)
        f = self.features(p, torch.cat([self.z(i), h], -1))
        one = (f @ p["map"] - self.take(self.lives.y, i) / self.unit).square().mean((1, 2))
        c = (torch.rand(A, cfg["starts"], device=dev) * i.shape[1]).long()
        look = self.look_loss(p, torch.minimum(i[arm, c], (self.now - LOOK).long()), extra=h[arm, c])
        c = (torch.rand(A, 256, device=dev) * i.shape[1]).long()
        k = i[arm, c]
        known = (k // 1000 < (self.now / 1000).floor()).float()
        claim = worth_features(p, torch.cat([self.z(k, False), h[arm, c]], -1), (k % 1000)[..., None].float()) @ p["v.map"]
        worth = ((claim - self.take(self.lives.rest, k)[..., None] / self.vunit).square()[..., 0] * known).sum(1) / known.sum(1).clamp(min=1)
        return one, look, worth


# -- one life
def check():
    """The one-pass form used here against memory_write.write_step, row by row."""
    from memory_write import write_step

    g = torch.Generator(dev).manual_seed(1)
    draw = lambda *n: torch.randn(*n, device=dev, dtype=torch.double, generator=g)  # noqa: E731
    f, y, M, B = draw(2, 40, 16), draw(2, 40, 3), draw(2, 16, 3), draw(2, 16, 16)
    P = B @ B.mT / 16
    self = type("", (), {})()
    miss, L, w, u = Learner.stretch(self, f, y, M, P)
    ahead = miss[:, :, None] - F.pad((L[..., None] * w[:, None]).cumsum(-2), (0, 0, 1, 0))
    end, worst, m, q = (M + u.mT @ w, P - u.mT @ u), 0.0, M, P
    for i in range(41):
        worst = max(worst, ((y - f @ m) - ahead[:, :, i])[:, i:].abs().max().item() if i < 40 else 0.0)
        if i < 40:
            m, q, _ = write_step(m, q, f[:, i], y[:, i], 1.0)
    # the closed form of `past_loss` against autograd through the whole past
    F0, Y, S = draw(1, 60, 16).requires_grad_(), draw(1, 60, 3), draw(1, 16, 3).requires_grad_()
    goal = draw(1, 16, 3), draw(1, 16, 16)
    P1 = torch.linalg.inv(F0.mT @ F0 + torch.eye(16, device=dev, dtype=torch.double))
    D1 = P1 @ (F0.mT @ Y - F0.mT @ F0 @ S)
    true = torch.autograd.grad((D1 * goal[0]).sum() + (P1 * goal[1]).sum(), [F0, S])
    p1, d1, s1 = P1.detach(), D1.detach(), S.detach()
    gB = p1 @ goal[0]
    gG = -p1 @ (goal[1] + goal[1].mT) @ p1 / 2 - gB @ (s1 + d1).mT
    mine = torch.autograd.grad(((F0 @ gG) * F0).sum() + ((F0 @ gB) * Y).sum() - ((goal[0] - gB) * S).sum(), [F0, S])
    print("closed form of the past's gradient against autograd", max((a - b).abs().max().item() for a, b in zip(true, mine)), flush=True)
    print("one pass against row by row: greatest difference", worst, max((a - b).abs().max().item() for a, b in zip(end, (m, q))), flush=True)


def run(kind, out, lives, settings, bench=0, cap=9.0):
    torch.manual_seed(1)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(cap / 31.8)  # what the allocator keeps grows with the life otherwise
    me = Learner(kind, lives, settings)
    cfg, A = me.cfg, me.A
    kinds = {"plain": ["plain", "added"], "whole": ["whole", "held"], "cut": ["cut"], "kda": ["kda"]}[kind]
    keep = {k: {n: [] for n in ("one", "said", "doubt", "size", "look10", "look100", "rest", "ten")} for k in kinds}
    shares, far, saved, split = {k: [] for k in kinds}, {k: {} for k in kinds}, {}, {k: {} for k in kinds}
    spent = dict(train=0.0, read=0.0, score=0.0)
    began = time.time()

    def clock(name, t0):
        torch.cuda.synchronize()
        spent[name] += time.perf_counter() - t0
        return time.perf_counter()

    for t in range(BLOCK, END + 1, BLOCK):
        t0 = time.perf_counter()
        if torch.cuda.memory_reserved() > 6 * 2**30:
            torch.cuda.empty_cache()
        me.rescale(t)
        if me.memory or t == BLOCK and kind == "kda":
            me.reread(t)
        if me.graph is None:
            me.capture()
        t0 = clock("read", t0)
        for _ in range(cfg["updates"]):
            me.graph.replay()
        t0 = clock("train", t0)
        p, mem = me.avg, None
        if me.memory or kind == "plain":
            b = torch.full((A, 1), t // BLOCK, device=dev)
            mem = [m[:, 0] for m in me.states(p, me.read(p, t), b, b)]
        extra = held = None
        if kind == "kda":
            small = {k: v for k, v in p.items() if k.startswith("kda.")}
            at = torch.floor(torch.rand(A, cfg["slots"], device=dev) * (t // BLOCK + 1)).long()
            state, states = me.kda_read(p, t, at)  # one reading, under the averaged weights, serves the forecasts and the next training
            me.kda_keep(states, at)
            i = torch.arange(t, t + BLOCK, device=dev).expand(A, -1)
            extra = me.reader(small, me.token(i)[:, None], state)[0][:, 0] if t < END else None
        t0 = clock("read", t0)
        ways = {"plain": (None, True), "added": (mem, True), "whole": (mem, True), "held": (mem, False), "cut": (mem, True), "kda": (None, True)}
        for k in kinds:
            if t < END:
                o = me.foretell(p, t, ways[k][0], ways[k][1], extra)
                shares[k].append(me.shares(o))
                for n, v in o.items():
                    keep[k][n].append(v.half() if n != "rest" else v)
            if t % 10000 == 0 and t < END and k != "held":
                split[k][t] = me.split(p, t, ways[k][0], state if kind == "kda" else None).cpu()
            if t in FAR_AT and k != "held":
                D = ways[k][0][0] if ways[k][0] is not None else None
                far[k][t] = torch.stack([me.far(p, s, D, state if kind == "kda" else None) if t <= s else torch.full((A, 3, OUT), torch.nan, device=dev) for s in FAR], 1).cpu()
        if t in cfg["marks"]:
            saved[t] = dict(p={k: v.clone() for k, v in p.items()}, scale=[x.clone() for x in (me.mean, me.sd, me.unit, me.vunit, me.low, me.high)], mem=mem)
        clock("score", t0)
        if t % 20000 == 0 or t == 5000:
            line = " ".join(f"{k}: " + " ".join(f"{x:.4f}" for x in torch.stack(shares[k][-min(20, len(shares[k])) :]).mean(0).mean(0)) for k in kinds)
            print(f"{t:6d} {time.time() - began:5.0f}s ({' '.join(f'{k} {v:.0f}' for k, v in spent.items())}) loss {' '.join(f'{x:.4f}' for x in me.loss.mean(0))} | {line}", flush=True)
        if bench and t >= bench:
            break
    result = dict(kind=kind, names=me.names, settings=settings, far=far, split=split, shares={k: torch.stack(v, 1).cpu() for k, v in shares.items()}, spent=spent, updates=int(me.count))
    result["steps"] = {k: {n: torch.cat(v, 1).cpu() for n, v in keep[k].items()} for k in kinds}
    result["saved"] = {t: dict(p={k: v.cpu() for k, v in s["p"].items()}, scale=[x.cpu() for x in s["scale"]], mem=None if s["mem"] is None else [m.cpu() for m in s["mem"]]) for t, s in saved.items()}
    torch.save(result, out)
    print("seconds", {k: round(v) for k, v in spent.items()}, "peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True)
    return me, result


if __name__ == "__main__":
    kind, out, lives, settings = sys.argv[1], sys.argv[2], sys.argv[3].split(","), json.loads(sys.argv[4])
    check()
    settings = settings if isinstance(settings, list) else [settings]
    run(kind, out, lives, settings, int(sys.argv[5]) if len(sys.argv) > 5 else 0)
