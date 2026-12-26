"""The rule of least price solved backwards on the grid of the jump law, without draws or regression (benchmarks/one_rule/DESIGN.md, "v3").

`ExactPrice(belief).index(left)` reads a CommonBelief (benchmarks/practice_law/common_belief.py): per skill the largest sure pay per episode that a stretch of it is worth giving up, if
the stretch may stop after 1, 2, 4, ... practices and then lives by the best level it saw. By the law a skill is dead; or live and not started; or started, with movement and pay at levels
of their own, and pays or never does. What is seen of it at a look, besides the best level so far:
    resting and never moved     resting, has moved or paid     paying at level z     fallen: never pays, always stops
Two steps. First a stopping rule is solved for backwards that acts on what is seen. It takes the unknowns (share of practice s, kind, started or not) as they are among all courses that
look alike, also those it would have left before, and so promises up to an eighth too much. Then what this rule is worth is computed forwards with nothing forgotten; that is the index.
One thing stays simplified: a look shows the level itself, without noise.
Skills go through CUDA in batches of one size, so that the allocator's cache doesn't grow; skills with equal histories are solved once; prices on one law share its tables."""
from sys import modules

import numpy as np
import torch

SINKS, PAYS = 0, 1


class ExactPrice:
    PER = 4  # points of the course between two looks
    TICKS = 1400  # of ln(practice); 1 + ln(5e5)
    BATCH = 12  # skills solved at once
    _tables = {}

    def __init__(self, belief, device="cuda", halvings=22, check=False):
        self.belief, self.device, self.halvings, self.check = belief, device, halvings, check
        law = next(modules[c.__module__] for c in type(belief).__mro__ if hasattr(modules[c.__module__], "LEVEL"))
        self.clock, self.levels, self.unit = law.clock, np.asarray(law.LEVEL), law.UNIT
        steps = [np.asarray(belief.step[kind][1][0], dtype=np.float64) for kind in (belief.FALLS, belief.GROWS)]
        key = b"".join(x.tobytes() for x in (*steps, self.levels, np.float64(belief.start))), str(device)
        if key not in self._tables:
            self._tables[key] = self._law(*(torch.tensor(x, device=device) for x in steps), belief.start)
        vars(self).update(self._tables[key])
        self.level = torch.tensor(self.levels, dtype=torch.float32, device=device)
        i = torch.arange(len(self.levels), device=device)
        self.best = torch.maximum(i[:, None], i[None])  # (level now, best before) -> best

    def _law(self, fall, grow, start):
        """Everything the law does in 0, 1, 2, ... ticks."""
        n, T = len(fall), self.TICKS
        level = torch.tensor(self.levels, device=self.device)
        table = lambda *shape: torch.zeros(T, *shape, dtype=torch.float32, device=self.device)  # noqa: E731
        # Started, from level to level; and where one that has not started is by now: any movement, or movement still at rest.
        out = dict(grow=table(n, n), grow_mean=table(n), fall_rest=table(n), fall_mean=table(n), rests=table(2), mean=table(2), new=table(n), new_rests=table(2), new_still=table(2), new_mean=table(2), waits=table())
        g = f = torch.eye(n, dtype=torch.float64, device=self.device)
        hazard, stay = -np.expm1(-start), np.exp(-start)
        sign = torch.tensor([-1.0, 1.0], dtype=torch.float64, device=self.device)
        new = torch.zeros(2, n, dtype=torch.float64, device=self.device)  # (sinks or pays, level)
        still = torch.zeros(2, dtype=torch.float64, device=self.device)
        for t in range(T):
            young = torch.stack([f[0], g[0]])  # started t ticks ago
            out["grow"][t], out["grow_mean"][t], out["rests"][t], out["mean"][t] = g, g @ level, young[:, 0], sign * (young @ level)
            out["fall_rest"][t], out["fall_mean"][t] = f[:, 0], -(f @ level)
            out["new"][t], out["new_rests"][t], out["new_still"][t], out["new_mean"][t], out["waits"][t] = new[PAYS], new[:, 0], still, sign * (new @ level), stay**t
            g, f = g @ grow, f @ fall
            older = torch.stack([f[0], g[0]])
            new = stay * new + hazard * (young + older) / 2  # started somewhere within the first of the ticks
            still = stay * still + hazard * (young[:, 0] * young[PAYS, 0] + older[:, 0] * older[PAYS, 0]) / 2
        return out

    def _histories(self):
        """Skills with equal histories, one of each, and what the belief says of these: see _read."""
        b, seen, first, same = self.belief, {}, [], []
        chance = b._chances()
        for k in range(b.skills):
            started = b.started[k]
            parts = [b.own[k], b.seen[k], b.still[k], chance[k], b.floor[k], b.spread[k], k == b.skills - 1] + ([] if started is None else [getattr(started, name) for name in started.__slots__])
            key = b"".join(np.ascontiguousarray(x).tobytes() for x in parts)
            if key not in seen:
                seen[key] = len(first)
                first.append(k)
            same.append(seen[key])
        return np.array(first), np.array(same), chance[first]

    def _read(self, first, chance):
        """Dead (skill, s); live and not started (skill, s, sinks or pays); started: weights (skill, time, s, sinks or pays) and, by start time, levels of pay if it sinks, if it pays, of movement."""
        b, (K, S, Z) = self.belief, (len(first), len(self.belief.s), len(self.levels))
        waiting, weight, level = np.zeros((K, S, 2)), np.zeros((K, b.start_times, S, 2)), np.zeros((3, K, b.start_times, S, Z))
        for i, k in enumerate(first):
            rest, started = b.still[k] - b.start * b.seen[k], b.started[k]
            if started is None:
                waiting[i] = chance[i, :, 1:]
                continue
            times = len(started.without)
            for kind, log in ((SINKS, started.without), (PAYS, started.with_pay)):
                top = np.maximum(log.max(0), rest)
                x, r = np.exp(log - top), np.exp(rest - top)
                part = chance[i, :, 1 + kind] / (x.sum(0) + r)
                weight[i, :times, :, kind], waiting[i, :, kind] = x * part, r * part
            for j, name in enumerate(("sinks", "pays", "moves")):
                level[j, i, :times] = getattr(started, name)
        return [torch.tensor(x, dtype=torch.float32, device=self.device) for x in (chance[:, :, 0], waiting, weight, level)]

    def index(self, left):
        first, same, chance = self._histories()
        parts = []
        for i in range(0, len(first), self.BATCH):
            rows = np.arange(i, i + self.BATCH).clip(max=len(first) - 1)
            parts.append([x[: len(first) - i] for x in self._solve(first[rows], chance[rows], left)])
        worth, solved, go = (torch.cat(x) for x in zip(*parts))
        if self.check:  # what exact_check.py lives through
            self.told = dict(first=first, chance=chance, worth=worth, solved=solved, go=go)
        return (self.belief.floor[first] + self.belief.spread[first] * worth.double().cpu().numpy())[same]

    def looks(self, left):
        return np.concatenate([[0.0], 2.0 ** np.arange(int(np.ceil(np.log2(2 * left))) + 1)])

    def points(self, a, z, beta):
        """Trapezoid over the course from look a to look z: (practices from now, weight in a life that is worth 1 in all)."""
        n = np.linspace(a, z, 3) if a == 0 else a * 2 ** (np.arange(self.PER + 1) / self.PER)
        mass = (beta ** (n[:-1] - a) - beta ** (n[1:] - a)) / 2
        return zip(n, np.concatenate([mass, [0]]) + np.concatenate([[0], mass]))

    def ticks(self, first, n):
        """Clock (skill, s) after n more practices."""
        b = self.belief
        return self.clock(b.own[first][:, None] + n + b.s[None] * (b.total - b.own[first])[:, None])

    @torch.no_grad()
    def _solve(self, first, chance, left):
        """For each skill what the rule found is worth, in levels; the level it was solved for; and where it goes on, (skill, look, seen, best)."""
        b, K, V, looks, beta = self.belief, len(first), len(self.levels) - 1, self.looks(left), left / (left + 1)
        S, tiny, top = len(b.s), 1e-30, torch.arange(V + 1, device=self.device)
        silent = torch.as_tensor(first == b.skills - 1, device=self.device)[:, None, None]  # pay itself has no movement to look at
        dead, waiting, weight, (sinks, pays, moves) = self._read(first, chance)

        def over(t, table):
            """`table` after t (skill, s) ticks, between two whole ones in proportion."""
            t = np.clip(t, 0, self.TICKS - 1.001)
            whole, part = (torch.as_tensor(x, device=self.device) for x in (t.astype(int), (t % 1).astype(np.float32)))
            part = part.reshape(*t.shape, *[1] * (table.dim() - 1))
            return table[whole].mul_(1 - part).add_(table[whole + 1].mul_(part))

        def course(a, z):
            """From look a to look z: pay on the way from each level and from the three ways to rest, (skill, s, level) and (skill, s, sinks or pays), and the transitions."""
            here = self.ticks(first, a) if a else b.seen[first]
            earned, rested, fresh = 0.0, 0.0, 0.0
            for n, mass in self.points(a, z, beta):
                t = self.ticks(first, n) - here
                earned, rested, fresh = earned + mass * over(t, self.grow_mean), rested + mass * over(t, self.mean), fresh + mass * over(t, self.new_mean)
            t = self.ticks(first, z) - here
            G, waits, rests, new, new_rests, new_still = (over(t, x) for x in (self.grow, self.waits, self.rests, self.new, self.new_rests, self.new_still))
            still = torch.where(silent[:, 0], 1.0, G[:, :, 0, 0])  # movement of one that has started stays at rest
            return earned, rested, fresh, G, waits[..., None], rests, new, new_rests, torch.where(silent, new_rests, new_still), still[..., None]

        # From now to the first look: movement and pay are still distributions, for each start time.
        # Afterwards: dead (skill, s); waiting, calm = started, never moved nor paid, and known = rests, but has moved or paid, (skill, s, sinks or pays); paying (skill, s, level from 1).
        t = b.seen[first]
        earned, rested, fresh, G, waits, rests, new, new_rests, new_still, still = course(0.0, 1.0)
        start = torch.einsum("kts,ktsz,ksz->k", weight[..., PAYS], pays, earned) + (waiting * fresh).sum((1, 2))
        fell = 0.0
        for n, mass in self.points(0.0, 1.0, beta):
            fell = fell + mass * over(self.ticks(first, n) - t, self.fall_mean)
        start += torch.einsum("kts,ktsz,ksz->k", weight[..., SINKS], sinks, fell)
        grown = torch.einsum("ktsz,kszy->ktsy", pays, G) * weight[..., PAYS, None]
        rest = torch.stack([(sinks * over(self.ticks(first, 1.0) - t, self.fall_rest)[:, None]).sum(-1) * weight[..., SINKS], grown[..., 0]], -1)  # (skill, time, s, sinks or pays)
        unmoved = torch.where(silent, 1.0, torch.einsum("ktsz,ksz->kts", moves, G[..., 0]))[..., None]
        calm, known = (rest * unmoved).sum(1) + waiting * new_still, (rest * (1 - unmoved)).sum(1) + waiting * (new_rests - new_still)
        paying, waiting = grown[..., 1:].sum(1) + waiting[..., PAYS, None] * new[..., 1:], waiting * waits
        begin = dead, waiting, calm, known, paying

        def seen(dead, waiting, calm, known, paying):
            """Chances of the V + 2 things a look can show, but for `fallen`."""
            return torch.cat([(dead + (waiting + calm).sum(2)).sum(1)[:, None], known.sum((1, 2))[:, None], paying.sum(1)], 1)

        arrive = seen(*begin)
        fallen = (1 - arrive.sum(1)).clamp(min=0)

        # Solve for the rule: transitions between what is seen, backwards.
        steps = []
        for a, z in zip(looks[1:-1], looks[2:]):
            earned, rested, fresh, G, waits, rests, new, new_rests, new_still, still = course(a, z)
            total = seen(dead, waiting, calm, known, paying) + tiny
            move, pay = torch.zeros(K, V + 2, V + 2, device=self.device), torch.zeros(K, V + 2, device=self.device)
            calm_on = waiting * new_still + calm * still * rests
            known_on = waiting * (new_rests - new_still) + calm * (1 - still) * rests  # out of rest unseen
            move[:, 0, 0] = (dead + (waiting * waits + calm_on).sum(2)).sum(1)
            move[:, 0, 1], move[:, 1, 1] = known_on.sum((1, 2)), (known * rests).sum((1, 2))
            move[:, 0, 2:] = (waiting[..., PAYS, None] * new[..., 1:] + calm[..., PAYS, None] * G[:, :, 0, 1:]).sum(1)
            move[:, 1, 2:] = (known[..., PAYS, None] * G[:, :, 0, 1:]).sum(1)
            move[:, 2:, 1] = (paying * G[:, :, 1:, 0]).sum(1)
            move[:, 2:, 2:] = torch.einsum("ksz,kszy->kzy", paying, G[:, :, 1:, 1:])
            pay[:, 0], pay[:, 1], pay[:, 2:] = (waiting * fresh + calm * rested).sum((1, 2)), (known * rested).sum((1, 2)), (paying * earned[..., 1:]).sum(1)
            move /= total[..., None]
            steps.append((move, (1 - move.sum(2)).clamp(min=0), pay / total, beta ** (z - a)))
            back = (paying * G[:, :, 1:, 0]).sum(2)
            paying = torch.einsum("ksz,kszy->ksy", paying, G[:, :, 1:, 1:]) + waiting[..., PAYS, None] * new[..., 1:] + (calm + known)[..., PAYS, None] * G[:, :, 0, 1:]
            known = known * rests + known_on
            known[..., PAYS] += back
            waiting, calm = waiting * waits, calm_on

        shows = torch.cat([top[:1], top])  # what is seen -> level
        best = self.best[shows]  # (seen, best before) -> best

        def solve(m, kept=None):
            stop = torch.maximum(self.level[None], m[:, None])  # (skill, best)
            worth = stop[:, None].expand(-1, V + 2, -1)
            for move, lost, pay, beta_n in reversed(steps):
                then = worth.gather(2, best[None].expand(K, -1, -1))
                go = pay[..., None] + beta_n * (torch.bmm(move, then) + lost[..., None] * stop[:, None])
                worth = torch.maximum(stop[:, None], go)
                if kept is not None:
                    kept.append(go > stop[:, None])
            at_first = worth.gather(2, shows[None, :, None].expand(K, -1, 1))[..., 0]
            return start + beta * ((arrive * at_first).sum(1) + fallen * stop[:, 0])

        solved, kept = self._root(lambda m: solve(m.float()), K, self.halvings).float(), []
        solve(solved, kept)
        kept = torch.stack(kept[::-1], 1)

        # What this rule is worth: carry forward only courses it hasn't left. Those at rest that never moved nor paid have no best level yet; the others carry it as a last axis.
        dead, waiting, calm, known, paying = begin
        dead = dead.sum(1)
        level = torch.zeros(K, S, V, V + 1, device=self.device)
        level[:, :, top[1:] - 1, top[1:]] = paying
        known, paying = torch.cat([known[..., None], torch.zeros(K, S, 2, V, device=self.device)], 3), level
        leave, off, gained = torch.zeros(K, V + 1, device=self.device), beta, start.clone()  # leave: weight of life lived by each best level
        leave[:, 0] = beta * fallen
        for j, (a, z) in enumerate(zip(looks[1:-1], looks[2:])):
            go = kept[:, j].float()  # (skill, seen, best)
            stay, on = go[:, 0, 0], go[:, 1:]
            leave[:, 0] += off * (1 - stay) * (dead + (waiting + calm).sum((1, 2)))
            leave += off * ((1 - on[:, 0]) * known.sum((1, 2)) + ((1 - on[:, 1:]) * paying.sum(1)).sum(1))
            dead, waiting, calm = dead * stay, waiting * stay[:, None, None], calm * stay[:, None, None]
            known, paying = known * on[:, None, None, 0], paying * on[:, None, 1:]
            earned, rested, fresh, G, waits, rests, new, new_rests, new_still, still = course(a, z)
            by = known.sum(3)
            gained += off * ((waiting * fresh + (calm + by) * rested).sum((1, 2)) + (paying.sum(3) * earned[..., 1:]).sum((1, 2)))
            before = dead + (waiting + calm + by).sum((1, 2)) + paying.sum((1, 2, 3))
            off *= beta ** (z - a)
            come = torch.matmul(G[:, :, 1:].transpose(2, 3), paying)  # (skill, s, level now, best before)
            back, come = come[:, :, 0], come[:, :, 1:] + G[:, :, 0, 1:, None] * known[:, :, PAYS, None]
            come[..., 0] += waiting[..., PAYS, None] * new[..., 1:] + calm[..., PAYS, None] * G[:, :, 0, 1:]
            paying = torch.where(top > top[1:, None], come, 0.0)
            paying[:, :, top[1:] - 1, top[1:]] = come.cumsum(3)[:, :, top[1:] - 1, top[1:]]  # best is at least the level now
            known = known * rests[..., None]
            known[:, :, PAYS] += back
            known[..., 0] += waiting * (new_rests - new_still) + calm * (1 - still) * rests
            waiting, calm = waiting * waits, waiting * new_still + calm * still * rests
            leave[:, 0] += off * (before - dead - (waiting + calm + known.sum(3)).sum((1, 2)) - paying.sum((1, 2, 3))).clamp(min=0)  # fallen
        leave += off * (known.sum((1, 2)) + paying.sum((1, 2)))
        leave[:, 0] += off * (dead + (waiting + calm).sum((1, 2)))
        gained, leave, shown = gained.double(), leave.double(), self.level.double()
        worth = self._root(lambda m: gained + (leave * torch.maximum(shown, m[:, None])).sum(1), K, 2 * self.halvings)
        return worth, solved, kept

    def _root(self, value, K, halvings):
        """The level m at which value(m) = m, for each skill."""
        low, high = torch.full((K,), -3.0, dtype=torch.float64, device=self.device), torch.full((K,), float(np.arcsinh(self.levels[-1] / self.unit)), dtype=torch.float64, device=self.device)
        for _ in range(halvings):
            mid = (low + high) / 2
            m = self.unit * torch.sinh(mid)
            more = value(m) >= m
            low, high = torch.where(more, mid, low), torch.where(more, high, mid)
        return self.unit * torch.sinh(low)
