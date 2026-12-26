"""Closing a loop with gaps, solved exactly over place, knowledge and time. The world, the rules and the forecast are in LOOP_LEARNER.md. usage (repo root): python benchmarks/whole_life_v1/loop_test.py [later]"""

import itertools
import sys

import torch

HOME, PAY, DARK, ARC, OUT, BACK, GAMMA, EPS = 1.0, 2.0, 3.0, 4, 5, 5, 0.99, 0.1
D = "cuda"
NEVER = -1e9


class World:
    """Knowledge b = (failed tries at each gap, or closed; failed tries at the dark place, or found). Place s: 0 home, 1..OUT way to the hub (last one is the hub), then the arcs with their gaps, the dark place, the treasure, the way back.
    loops: for each its gaps, the acts at each, the chance that one of them closes it. close: the dark place lies beside home, three steps there and back. An act has a wanted outcome (chance p) and another: (knowledge, place) after each."""

    def __init__(self, loops, M, dark, close=False):
        gaps = [(i, k, m, B, q) for i, (m, B, q) in enumerate(loops) for k in range(m)]
        self.group, self.m = torch.tensor([g[0] for g in gaps], device=D), len(gaps)
        self.B, self.q, m = torch.tensor([g[3] for g in gaps], device=D), torch.tensor([g[4] for g in gaps], device=D, dtype=torch.float64), len(gaps)
        self.tried = torch.tensor(list(itertools.product(*[range(g[3] + 2) for g in gaps])), device=D)  # B + 1 means closed
        K, L = len(self.tried), M + 2  # M + 1 means found
        self.tried = self.tried.repeat_interleave(L, 0)
        self.dark = torch.arange(L, device=D).repeat(K)
        self.nb = K * L
        hub, arc = OUT, OUT + 1
        gap = lambda k: arc + k * (ARC + 1) + ARC  # noqa: E731
        Y = arc + m * (ARC + 1)
        T, F = Y + 1, Y + 2
        self.hub, self.gaps, self.Y, self.T, self.F, self.S = hub, [gap(k) for k in range(m)], Y, T, F, F + BACK
        A = m + 2  # home needs three
        b0 = torch.arange(self.nb, device=D)
        shape = (self.nb, self.S, A)
        self.ok = torch.zeros(shape, dtype=torch.bool, device=D)
        self.p, self.r = torch.ones(shape, device=D), torch.zeros(shape, device=D)
        self.yes = (b0[:, None, None] * self.S).expand(shape).clone()  # flat index knowledge * S + place
        self.no = self.yes.clone()
        self.weight = torch.ones(shape, device=D)  # how many acts stand behind it, for random acting
        self.trying = torch.zeros(shape, dtype=torch.bool, device=D)
        self.hope = torch.zeros(self.S, dtype=torch.long, device=D)  # where an untried act is hoped to lead

        def act(s, a, to, pay=0.0, where=slice(None)):
            self.ok[where, s, a] = True
            self.r[where, s, a] = pay
            self.yes[where, s, a] = b0[where] * self.S + to
            self.no[where, s, a] = b0[where] * self.S + to

        act(0, 0, 0, HOME)
        act(0, 1, 1)
        for s in range(1, OUT):
            act(s, 0, s + 1)
        for k in range(m):
            act(hub, k, arc + k * (ARC + 1))
            for i in range(ARC):
                act(arc + k * (ARC + 1) + i, 0, arc + k * (ARC + 1) + i + 1, PAY)
        act(0 if close else hub, 2 if close else m, Y)
        for s in range(F, F + BACK):
            act(s, 0, s + 1 if s + 1 < F + BACK else 0)
        act(T, 0, T, DARK)
        size = [g[3] + 2 for g in gaps]
        for k, (_, at, long, B, q) in enumerate(gaps):
            step = L * int(torch.tensor(size[k + 1 :]).prod()) if k + 1 < m else L
            n, g, into = self.tried[:, k], self.gaps[k], arc + (k - at + (at + 1) % long) * (ARC + 1)
            act(g, 0, F)
            self.weight[:, g, 0] = 1 + n.clamp(max=B)
            shut = n == B + 1
            act(g, 1, into, PAY, shut)
            left = n < B
            act(g, 1, F, 0.0, left)
            self.weight[left, g, 1] = (B - n[left]).float()
            self.trying[left, g, 1] = True
            self.p[left, g, 1] = q / (B - q * n[left])
            self.yes[left, g, 1] = (b0 + (B + 1 - n) * step)[left] * self.S + into
            self.no[left, g, 1] = (b0 + step)[left] * self.S + F
            self.r[left, g, 1] = 0.0
            self.hope[g] = into
        n, near = self.dark, F + BACK - 1 if close else F
        act(Y, 0, near)
        act(Y, 1, T, 0.0, n == M + 1)
        left = n < M
        act(Y, 1, near, 0.0, left)
        self.weight[left, Y, 1] = (M - n[left]).float()
        self.trying[left, Y, 1] = True
        self.p[left, Y, 1] = dark / (M - dark * n[left]) if M else 0.0
        self.yes[left, Y, 1] = (b0 + M + 1 - n)[left] * self.S + T
        self.no[left, Y, 1] = (b0 + 1)[left] * self.S + near
        self.hope[Y] = near

    def life(self, steps, choose=None, random=0.0):
        """Expected pay of a life from home with nothing tried. choose: None (the best possible), a fixed choice (knowledge, place), or a function of the steps left."""
        V = torch.zeros(self.nb * self.S, dtype=torch.float64, device=D)
        p, r = self.p.double(), self.r.double()
        w = self.weight * self.ok
        w = (w / w.sum(2, keepdim=True)).double()
        for left in range(1, steps + 1):
            Q = r + p * V[self.yes] + (1 - p) * V[self.no]
            if choose is None:
                V = Q.masked_fill(~self.ok, NEVER).amax(2)
            else:
                a = choose(left) if callable(choose) else choose
                V = Q.gather(2, a[:, :, None])[:, :, 0]
                if random:
                    V = (1 - random) * V + random * (w * Q).sum(2)
            V = V.reshape(-1)
        return V[0].item()

    def believe(self, rule, c=0.0, gamma=GAMMA):
        """Choice from converged discounted values, knowledge taken as it stands."""
        b = torch.arange(self.nb, device=D)[:, None, None] * self.S
        same = b + self.yes % self.S
        fall = b + self.no % self.S
        r, p, yes, no, ok = self.r.clone(), torch.ones_like(self.p), torch.where(self.trying, b + self.hope[None, :, None], same), same, self.ok.clone()
        fixed = None
        if rule == "ordinary":
            ok &= ~self.trying
        elif rule == "bonus":
            r, yes = torch.where(self.trying, c, r), torch.where(self.trying, fall, yes)
        elif rule == "best pay seen":
            fixed = c / (1 - gamma)
        elif rule == "crossing":  # c per crossing of an open gap, and a hoped crossing
            gap = torch.zeros(self.S, dtype=torch.bool, device=D)
            gap[self.gaps] = True
            r = torch.where(self.trying & gap[None, :, None], PAY + c, r)
        elif rule == "chance":  # the true chance, asked anew each time
            p, no = torch.where(self.trying, self.p, p), torch.where(self.trying, fall, same)
            p[:, self.Y] = torch.where(self.trying[:, self.Y], 0.0, p[:, self.Y])
            r = torch.where(self.trying, PAY * p, r)
        V = torch.zeros(self.nb * self.S, dtype=torch.float64, device=D)
        for _ in range(int(20 / (1 - gamma))):
            Q = r + gamma * (p * V[yes] + (1 - p) * V[no])
            if fixed is not None:
                Q = torch.where(self.trying, fixed, Q)
            Q = Q.masked_fill(~ok, NEVER)
            V = Q.amax(2).reshape(-1)
        return (Q + 1e-6 * (torch.arange(Q.shape[2], device=D) == 0)).argmax(2)  # ties: stay, give up

    def once(self, law="free"):
        """Tries the loop whose worth, life left x gain x chance that all its gaps close less the cost of the tries, is greatest, while that is above 0. law "free": j / (n + 1 + j) for j more tries after n; "told": the true prior."""
        n = self.tried.double()
        open_, shut = self.tried < self.B, self.tried == self.B + 1
        length = OUT + (ARC + 1) + BACK + 1.0  # steps of one try, from home to home
        cost = length * HOME - ARC * PAY
        j = torch.tensor([2.0**k for k in range(11)], device=D, dtype=torch.float64)[:, None, None]
        jj = torch.minimum(j, (self.B - n).clamp(min=0))
        if law == "free":
            each = jj / (n + 1 + jj)
            mean = (n + 1) * torch.log((n + 1 + jj) / (n + 1))  # tries until it closes or j are done, about
        else:
            each = self.q * jj / (self.B - self.q * n)
            mean = jj - each * (jj - 1) / 2
        groups = range(int(self.group.max()) + 1)
        chance = torch.stack([torch.where(shut, 1.0, each)[..., self.group == i].prod(2) for i in groups], 2)  # a gap with all acts tried has chance 0
        tries = torch.stack([(mean * open_)[..., self.group == i].sum(2) for i in groups], 2)
        done = torch.stack([shut[:, self.group == i].all(1) for i in groups], 1)
        rank = torch.where(open_, n, -1.0)  # the most doubtful first
        first = torch.stack([torch.where(self.group == i, rank, -2.0).argmax(1) for i in groups], 1)
        base = torch.zeros(self.nb, self.S, dtype=torch.long, device=D)
        for k, g in enumerate(self.gaps):
            base[:, g] = shut[:, k].long()

        def choose(left):
            worth = (chance * (left - tries * length).clamp(min=0) * (PAY - HOME) - tries * cost).amax(0)
            worth = torch.where(done, float(max(left - 60, 0)), worth)
            most, which = worth.max(1)
            most = torch.where(done.any(1), torch.where(done.gather(1, which[:, None])[:, 0], most, 0 * most), most)
            go = most > 0
            target = first.gather(1, which[:, None])[:, 0]
            a = base.clone()
            a[:, 0], a[:, self.hub] = go.long(), target
            for k, g in enumerate(self.gaps):
                a[:, g] = torch.where(open_[:, k], (go & (target == k)).long(), a[:, g])
            return a

        return choose


def later():
    """Added after the first table was read: untried acts beside home, as a body has them at every step, and E3 told a top pay of 3 where 2 is the most it sees."""
    names = ["e-greedy", "bonus3", "bonus10", "bonus30", "E3 seen 2", "E3 told 3", "free", "once"]
    print("untried acts beside home, three steps each\n" + f"{'loops (gaps, acts, chance)':32s} nowhere dark  life   Bayes/home | " + " ".join(f"{x:>9s}" for x in names))
    for loops, M, chance, steps in [([(1, 4, 0.9)], 100, 0.0, 5000), ([(1, 4, 0.9)], 1000, 0.0, 5000), ([(2, 4, 0.9)], 1000, 0.0, 5000), ([(3, 4, 0.9)], 100, 0.0, 5000), ([(2, 4, 0.05)], 100, 0.9, 5000)]:
        w = World(loops, M, chance, close=True)
        home, best = HOME * steps, w.life(steps)
        plans = [(w.believe("ordinary"), EPS)] + [(w.believe("bonus", b), 0) for b in (3, 10, 30)] + [(w.believe("best pay seen", c), 0) for c in (PAY, DARK)] + [(w.believe("crossing"), 0), (w.once(), 0)]
        scores = [(w.life(steps, a, e) - home) / (best - home if best - home > 1e-3 * home else home) for a, e in plans]
        print(f"{str(loops)[1:-1]:32s} {M:7d} {chance:.1f} {steps:6d} {best / home:8.2f}    | " + " ".join(f"{x:9.2f}" for x in scores), flush=True)


def main():
    plain = [([(m, 4, 0.9)], M, 0.0, 5000) for m in (1, 2, 3) for M in (0, 10, 100)] + [([(3, 4, 0.9)], 100, 0.0, 1000), ([(3, 4, 0.9)], 10, 0.0, 50000)]
    false = [([(3, 4, 0.9), (1, B, 0.0)], 0, 0.0, 5000) for B in (4, 16, 64)] + [([(1, 64, 0.9)], 10, 0.0, 5000), ([(2, 32, 0.9)], 10, 0.0, 5000), ([(2, 32, 0.3)], 10, 0.0, 5000), ([(1, 64, 0.1)], 10, 0.0, 1000), ([(1, 256, 0.0)], 0, 0.0, 5000)]
    dark = [([(2, 4, 0.05)], 30, 0.9, 5000), ([(2, 4, 0.9)], 30, 0.9, 5000)]
    betas = (1, 3, 10, 30, 100)
    names = ["ordinary", "e-greedy"] + [f"bonus{b}" for b in betas] + ["E3", "priced", "hoped+5", "each pass", "free", "once", "told"]
    print("score = (pay - staying home) / (Bayes - staying home); where Bayes stays home: loss in shares of the life")
    print(f"{'loops (gaps, acts, chance)':32s} nowhere dark  life   Bayes/home | " + " ".join(f"{x:>9s}" for x in names))
    for loops, M, chance, steps in plain + false + dark:
        w = World(loops, M, chance)
        home, best = HOME * steps, w.life(steps)
        plans = [(w.believe("ordinary"), 0), (w.believe("ordinary"), EPS)] + [(w.believe("bonus", b), 0) for b in betas]
        plans += [(w.believe("best pay seen", PAY), 0), (w.believe("crossing", -5.0), 0), (w.believe("crossing", 5.0), 0), (w.believe("chance"), 0), (w.believe("crossing"), 0), (w.once(), 0), (w.once("told"), 0)]
        scores = [(w.life(steps, a, e) - home) / (best - home if best - home > 1e-3 * home else home) for a, e in plans]
        print(f"{str(loops)[1:-1]:32s} {M:7d} {chance:.1f} {steps:6d} {best / home:8.2f}    | " + " ".join(f"{x:9.2f}" for x in scores), flush=True)


if __name__ == "__main__":
    later() if "later" in sys.argv else main()
