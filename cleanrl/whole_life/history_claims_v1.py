"""HISTORY CLAIMS v1: one memory over the whole life; the claim is of the pay of the life that is left, and it reads the body and the memory.

    claim(h_t, a_t) - claim(h_{t+1}, own next act) = pay_t        h_t: the memory as it stood at t, h_{t+1}: with act t written in

Memory   M, P over keys f(state, act): what comes next (17 changes of the body, pay) and its doubt, written along the doubt, never reset. A reading z at a
         key k is (k M, sqrt(k P k)).
Claim    q = (h(state, act, z, acts left) - h(state, act, z, 0)) w: with no acts left it is 0, whatever the network. No discount.
Learnt   f by how well the memory foretells, h by how well the claims foretell the pay that came: both by the likelihood of their rows, the last layers
         and the noise integrated out in closed form. The noise sits on the claims, so sums of pay over a stretch are what counts.
         The policy goes up the claim, through its reading of the memory.
Rebuild  every STRETCH acts all readings of the life are made anew from the raw rows under today's weights, and w is solved over all of them.
Arms     what the two sides of a link read: "a" the memory before and after that act; "b" before it on both; "c" today's on both.
Every tensor has a leading axis for the lives of the stack. This file is the learner; nothing here draws or restores a world.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

STRETCH = 250
STATE, ACT, SEEN = 25, 6, 18
Z = SEEN + 1


@dataclass
class Config:
    arms: tuple = ("a",)
    """one for each life of the stack"""
    seeds: tuple = (1,)
    """of the weights and batches"""
    life: int = 200_000
    next_act: str = "own"
    """the act on the next side: "own", what today's policy does with the memory of that moment, or "lived\""""
    keys: int = 128
    claim_keys: int = 256
    wide: int = 256
    stretches: int = 16
    lr: float = 3e-4
    scale_lr: float = 1e-2


def net(p, x):
    for i in range(0, len(p), 2):
        x = torch.bmm(x, p[i]) + p[i + 1]
        x = F.elu(x) if i + 2 < len(p) else x
    return x


def evidence(x, y):
    """x (E, B, S, d) rows, y (E, B, S, c): minus the log likelihood of y a row, weights ~ N(0, noise) and each column's noise integrated out."""
    E, B, S, d = x.shape
    x, y = x.flatten(0, 1), y.flatten(0, 1)
    A = (x.mT @ x).view(E, B, d, d).sum(1, dtype=torch.float64) + torch.eye(d, device=x.device, dtype=torch.float64)
    b = (x.mT @ y).view(E, B, d, -1).sum(1, dtype=torch.float64)
    R = torch.linalg.cholesky(A)
    white = torch.linalg.solve_triangular(R, b, upper=False)
    left = y.double().square().view(E, -1, y.shape[-1]).sum(1) - white.square().sum(1)
    return 0.5 * (left / (B * S)).clamp(min=1e-12).log().sum(1) + y.shape[-1] * R.diagonal(dim1=1, dim2=2).log().sum(1) / (B * S)


def reader(k, y, M, P):
    """Readings within stretches that begin with (M, P). k (C, S, D), y (C, S, 18). -> read(q, after): q (C, S, D), what the memory says at key q_i before
    row i is written, or after it."""
    S = k.shape[1]
    kP = k @ P
    L = torch.linalg.cholesky(kP @ k.mT + torch.eye(S, device=k.device))
    white = torch.linalg.solve_triangular(L, y - k @ M, upper=False)
    half = torch.linalg.solve_triangular(L, kP, upper=False)

    def read(q, after=False):
        x = (q @ half.mT).tril(0 if after else -1)  # row i of the reading, column l of what was written
        return torch.cat([q @ M + x @ white, ((q @ P * q).sum(-1, keepdim=True) - x.square().sum(-1, keepdim=True)).clamp(min=1e-10).sqrt()], -1)

    return read


class Learner:
    def __init__(self, c: Config, device="cuda"):
        self.c, self.device, self.E = c, device, len(c.arms)
        sizes = dict(f=(STATE + ACT, c.wide, c.wide, c.keys), h=(STATE + ACT + Z + 1, c.wide, c.wide, c.claim_keys), pi=(STATE + Z + 1, c.wide, c.wide, ACT))
        self.p, self.rng = {}, [torch.Generator(device).manual_seed(s) for s in c.seeds]
        for name, size in sizes.items():
            self.p[name] = []
            for i, o in zip(size, size[1:]):
                w = torch.stack([torch.empty(i, o, device=device).normal_(generator=g) * i**-0.5 for g in self.rng])
                last = name == "pi" and o == ACT
                self.p[name] += [w * (0.01 if last else 1.0), torch.zeros(self.E, 1, o, device=device)]
        self.p["scale"] = [torch.tensor([1.0, 5.0], device=device).repeat(self.E, 1)]  # log size of the first weights of the memory and of the claim
        flat = [x.requires_grad_() for part in self.p.values() for x in part]
        self.opt = torch.optim.Adam([dict(params=flat[:-1], lr=c.lr), dict(params=flat[-1:], lr=c.scale_lr)], fused=True, betas=(0.9, 0.999))
        H = torch.eye(STRETCH, STRETCH + 1, dtype=torch.float64) - torch.eye(STRETCH + 1, dtype=torch.float64)[1:]
        self.whiten = torch.linalg.inv(torch.linalg.cholesky(H @ H.mT)).float().to(device)  # one unit of noise on every claim
        T = c.life
        zeros = lambda *s: torch.zeros(self.E, *s, device=device)
        self.s, self.a, self.y, self.pay = zeros(T + 1, STATE), zeros(T, ACT), zeros(T, SEEN), zeros(T, 1)
        self.z, self.z2, self.zpi, self.a2 = zeros(T, Z), zeros(T, Z), zeros(T, Z), zeros(T, ACT)
        self.M0, self.P0 = zeros(T // STRETCH + 1, c.keys, SEEN), zeros(T // STRETCH + 1, c.keys, c.keys)
        self.w, self.T = zeros(c.claim_keys, 1), 0

    # ---- what is read --------------------------------------------------------------------------------------------------------------------
    def key(self, p, s, a):
        return F.normalize(net(p["f"], torch.cat([s, a], 2)), dim=2) * p["scale"][0][:, :1, None].exp()

    def left(self, i):
        return ((self.c.life - i) / self.c.life)[..., None].float()

    def claim_key(self, p, s, a, z, n):
        x = torch.cat([s, a, z], 2)
        x = torch.cat([torch.cat([x, n], 2), torch.cat([x, 0 * n], 2)], 1)
        now, none = F.normalize(net(p["h"], x), dim=2).chunk(2, 1)
        return (now - none) * p["scale"][0][:, 1:, None].exp()

    def act(self, p, s, z, n):
        return net(p["pi"], torch.cat([s, z, n], 2)).tanh()

    # ---- everything lived, read again under today's weights --------------------------------------------------------------------------------
    @torch.no_grad()
    def rebuild(self, fit=None):
        """``fit``: solve the claims on the first so many rows only."""
        self.judge = {n: [x.detach().clone() for x in part] for n, part in self.p.items()}
        T, C, S = self.T, self.T // STRETCH, STRETCH
        eye = torch.eye(self.c.keys, device=self.device, dtype=torch.float64)
        for e in range(self.E):  # one life at a time: 200k rows of keys and readings
            p, arm = {n: [x[e : e + 1] for x in part] for n, part in self.judge.items()}, self.c.arms[e]
            get = lambda x: x[e : e + 1, :T]  # noqa: E731
            cut = lambda x: x.view(C, S, -1)  # noqa: E731
            s, s2, a, y = get(self.s), self.s[e : e + 1, 1 : T + 1], get(self.a), cut(get(self.y))
            i = torch.arange(T, device=self.device)[None]
            k = cut(self.key(p, s, a))
            G, b = (torch.cat([torch.zeros_like(x[:1]), x.double()]).cumsum(0) for x in (k.mT @ k, k.mT @ y))
            R = torch.linalg.cholesky(G + eye)
            P, M = torch.cholesky_inverse(R).float(), torch.cholesky_solve(b, R).float()
            self.P0[e, : C + 1], self.M0[e, : C + 1] = P, M
            then = reader(k, y, M[:-1], P[:-1])
            if arm == "c":
                read = lambda q, after=False: torch.cat([q @ M[-1], (q @ P[-1] * q).sum(-1, keepdim=True).clamp(min=1e-10).sqrt()], -1)  # noqa: E731
            else:
                read = lambda q, after=False: then(q, after and arm == "a")  # noqa: E731
            still = torch.zeros_like(a)
            zpi, z = read(cut(self.key(p, s, still))), read(k)
            zpi2 = read(cut(self.key(p, s2, still)), True).view(1, T, Z)
            own = self.act(p, s2, zpi2, self.left(i + 1))
            a2 = own if self.c.next_act == "own" else torch.cat([a[:, 1:], own[:, -1:]], 1)
            z2 = read(cut(self.key(p, s2, a2)), True)
            self.zpi[e, :T], self.z[e, :T], self.a2[e, :T], self.z2[e, :T] = zpi.view(T, Z), z.view(T, Z), a2[0], z2.view(T, Z)
            row = self.claim_key(p, s, a, self.z[e : e + 1, :T], self.left(i)) - self.claim_key(p, s2, a2, self.z2[e : e + 1, :T], self.left(i + 1))
            row, pay = row[0], self.pay[e, :T].clone()
            row[-1], pay[-1] = 0, 0  # nothing followed the last act yet
            row, pay = self.whiten @ cut(row), self.whiten @ cut(pay)
            keep = slice(0, (fit or T) // S)
            A = (row[keep].mT @ row[keep]).sum(0, dtype=torch.float64) + torch.eye(self.c.claim_keys, device=self.device, dtype=torch.float64)
            self.w[e] = torch.cholesky_solve((row[keep].mT @ pay[keep]).sum(0, dtype=torch.float64), torch.linalg.cholesky(A)).float()

    # ---- the update ------------------------------------------------------------------------------------------------------------------------
    def update(self, climb=True, rows=None):
        c, p, S = self.c, self.p, STRETCH
        at = torch.stack([torch.randint((rows or self.T) // S, (c.stretches,), device=self.device, generator=g) for g in self.rng])  # stretches of the life
        i = (at[..., None] * S + torch.arange(S, device=self.device)).flatten(1)
        pick = lambda x, j=i: x.gather(1, j[..., None].expand(-1, -1, x.shape[2]))  # noqa: E731
        cut = lambda x: x.view(self.E, c.stretches, S, -1)  # noqa: E731
        s, a, z, s2, a2, z2, y = pick(self.s), pick(self.a), pick(self.z), pick(self.s, i + 1), pick(self.a2), pick(self.z2), pick(self.y)
        # the memory foretells
        loss = evidence(cut(self.key(p, s, a)), cut(y))
        # claim here - claim next = pay
        lived = (i < self.T - 1)[..., None]
        row = (self.claim_key(p, s, a, z, self.left(i)) - self.claim_key(p, s2, a2, z2, self.left(i + 1))) * lived
        loss = loss + evidence(self.whiten @ cut(row), self.whiten @ cut(pick(self.pay) * lived))
        # the policy goes up the claim, with the memory of that moment
        if climb:
            q = self.claim(s, self.act(p, s, pick(self.zpi), self.left(i)), i, at)
            loss = loss - q.mean((1, 2)) / q.detach().std((1, 2)).clamp(min=1e-6)
        self.opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        self.opt.step()
        return loss.detach()

    def claim(self, s, a, i, at):
        """The solved claim of acts ``a`` at rows ``i``, whole stretches ``at``, read from the memory as it stood then (arm c: as it is now)."""
        j, n, flat = self.judge, self.left(i), lambda x: x.reshape(-1, STRETCH, x.shape[-1])
        k = flat(self.key(j, s, a))
        e = torch.arange(self.E, device=self.device)[:, None]
        with torch.no_grad():
            take = lambda x: x.gather(1, i[..., None].expand(-1, -1, x.shape[2]))  # noqa: E731
            then = reader(flat(self.key(j, take(self.s), take(self.a))), flat(take(self.y)), self.M0[e, at].flatten(0, 1), self.P0[e, at].flatten(0, 1))
        z = then(k).view(self.E, -1, Z)
        if "c" in self.c.arms:
            last = self.T // STRETCH
            k = k.view(self.E, -1, k.shape[-1])
            now = torch.cat([k @ self.M0[:, last], (k @ self.P0[:, last] * k).sum(-1, keepdim=True).clamp(min=1e-10).sqrt()], -1)
            z = torch.where(torch.tensor([arm == "c" for arm in self.c.arms], device=self.device)[:, None, None], now, z)
        return self.claim_key(j, s, a, z, n) @ self.w
