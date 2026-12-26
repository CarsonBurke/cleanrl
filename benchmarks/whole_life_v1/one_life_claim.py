"""One latent, one claim, no policy: does finding out emerge in one life? World as in one_life.py; learner, measures, mark and forecast in PRINCIPLE_TEST.md.

usage (repo root): python benchmarks/whole_life_v1/one_life_claim.py [learning rate]

Result (job 47708): the claims run away in every setting, so this says nothing about exploring. The write along the doubt is not in it.

Every row is a life of its own with weights of its own; rows only share the GPU.
"""

import sys
import time

import torch
import torch.nn.functional as F
from one_life import ACTS, BATCH, D, DK, DV, EVERY, FORE, HEADS, LIVES, PLACES, RECENT, SETTINGS, STRETCH, TEST, TEST_E, WIDE, bayes, make, paid, see
from one_life_foresight import corr2

PAIRS = PLACES * ACTS
LIVED, LIFE = 65536, 69632  # acts watched, acts the learner is told of
TOLD = 1 + 1 + PLACES + 1  # rest of the claim, pay of this act, next place, next mark


def make_claim(n, rate, generator):
    def w(i, o, gain=1.0):
        return torch.randn(n, i, o, device=D, generator=generator) * gain / i**0.5

    p = make(n, generator)
    for k in ("o", "ob", "a", "c", "cb"):
        del p[k]
    p["i"] = torch.cat([p["i"], w(1, WIDE)], 1)  # acts left
    p |= dict(ak=w(PAIRS, HEADS * DK), x=w(2 * HEADS * DV + WIDE + PAIRS, WIDE, 1.4), xb=torch.zeros(n, 1, WIDE, device=D), y=w(WIDE, TOLD, 0.01), yb=torch.zeros(n, 1, TOLD, device=D))
    p["yb"][..., 1] = 1 / 3
    p["left"] = rate.view(n, 1, 1).clone()
    return p


def ask(p, h, q, place):
    """Keys the memory is asked at: one for each act at this place and one from what is seen. place: lives, tokens"""
    key = F.normalize(p["ak"].view(-1, PLACES, ACTS, HEADS, DK), dim=-1)
    key = key[torch.arange(len(h), device=D)[:, None], place]
    return torch.cat([key, q[:, :, None]], 2)  # lives, tokens, ACTS + 1, HEADS, DK


def tell(p, h, got, place, left):
    """got: lives, tokens, ACTS + 1, HEADS, DV. Returns the claims without the part all acts share, that part, and the other foretellings."""
    n, t = h.shape[:2]
    got = got.flatten(-2)
    pair = F.one_hot(place[..., None] * ACTS + torch.arange(ACTS, device=D), PAIRS).float()
    x = torch.cat([got[:, :, :ACTS], got[:, :, ACTS:].expand(-1, -1, ACTS, -1), h[:, :, None].expand(-1, -1, ACTS, -1), pair], -1)
    y = torch.relu(x.view(n, t * ACTS, -1) @ p["x"] + p["xb"]) @ p["y"] + p["yb"]
    y = y.view(n, t, ACTS, TOLD)
    return y[..., 0], left.double() * p["left"][..., 0].double(), y[..., 1:]


def step(p, x, S, place, left):
    h, q, k, v, g = parts_of(p, x)
    S = S * g.exp()[..., None, None] + k[..., None] * v[..., None, :]
    return *tell(p, h, torch.einsum("nbahk,nbhkv->nbahv", ask(p, h, q, place), S), place, left), S


def parts_of(p, x):
    h = torch.relu(x @ p["i"] + p["ib"])
    n, t, _ = h.shape
    q, k = (F.normalize((h @ p[key]).view(n, t, HEADS, DK), dim=-1) for key in "qk")
    return h, q, k, (h @ p["v"]).view(n, t, HEADS, DV), F.logsigmoid(h @ p["g"] + p["gb"])


def read(p, x, S0, place, left):
    """A stretch in order from the state before it: x lives, batch, time, seen."""
    n, b, t, d = x.shape
    h, q, k, v, g = parts_of(p, x.view(n, b * t, d))
    place, left = place.view(n, b * t), left.view(n, b * t)
    q = ask(p, h, q, place).view(n * b * t, ACTS + 1, HEADS, DK).transpose(1, 2)
    k, v = (y.view(n * b, t, HEADS, -1).transpose(1, 2) for y in (k, v))
    fade = g.view(n * b, t, HEADS).cumsum(1).transpose(1, 2)  # both, HEADS, time
    kept = (fade[..., None] - fade[..., None, :]).clamp(max=0).exp() * FORE
    S = kept @ (k[..., None] * v[..., None, :]).flatten(-2) + S0.view(n * b, HEADS, 1, DK * DV) * fade.exp()[..., None]
    got = q @ S.transpose(1, 2).reshape(n * b * t, HEADS, DK, DV)
    out = tell(p, h, got.transpose(1, 2).reshape(n, b * t, ACTS + 1, HEADS, DV), place, left)
    return tuple(y.view(n, b, t, *y.shape[2:]) for y in out)


def worth(s, lasts):
    """True worth of a try less the safe act, no discount, by episodes left of the unknown (from 1) and misses there."""
    V, out = {(n, f): 0.0 for n in range(3) for f in (0, 1)}, []
    for _ in range(min(lasts, 64)):
        W, gap = {}, []
        for n in range(3):
            p = 1 / (3 - n)
            a, b = p * (1 + V[n, 1]) + (1 - p) * (V[n + 1, 0] if n < 2 else 0.0), s + V[n, 0]
            W[n, 1], W[n, 0] = 1 + V[n, 1], max(a, b)
            gap.append(a - b)
        V = W
        out.append(gap)
    return out


@torch.no_grad()
def frozen(p, S, last, s, left, new, forced, generator):
    """The weights as they are, a setting never met comes in with its mark. forced: list of what is done in the first episodes, 'try' (a risky act at random) or 'safe'; then its own play, 8 episodes in all, or one more after 8 forced."""
    n = S.shape[0]
    S = S.expand(n, TEST, HEADS, DK, DV).clone()
    act, pay = (x.expand(n, TEST) for x in last)
    truth = (new[..., None] == torch.arange(1, ACTS, device=D)).float()
    tried, hit = torch.zeros_like(truth), torch.zeros(n, TEST, PLACES, dtype=torch.bool, device=D)
    log = {k: [] for k in ("pay", "claims", "level", "foretold", "tried", "hit", "act")}
    for e in range(TEST_E + (len(forced) == TEST_E)):
        row = {k: [] for k in log}
        for i in range(PLACES):
            place = torch.full((n, TEST), i, device=D)
            now = torch.full((n, TEST), float(left - e * PLACES - i), device=D)
            x = torch.cat([see(torch.tensor(i, device=D), act, pay, torch.full((n, TEST), float(e == 0 and i == 0), device=D)), now[..., None] / LIFE], -1)
            c, level, rest, S = step(p, x, S, place, now)
            for k, y in dict(claims=c, level=level, foretold=rest[..., 0], tried=tried[:, :, i], hit=hit[..., i]).items():
                row[k].append(y.clone())
            if e < len(forced):
                act = torch.randint(1, ACTS, (n, TEST), device=D, generator=generator) if forced[e] == "try" else torch.zeros_like(act)
            else:
                act = c.argmax(-1)
            pay = paid(new[..., i], act, s[:, None])
            tried[:, :, i] = torch.maximum(tried[:, :, i], F.one_hot(act, ACTS)[..., 1:].float())
            hit[..., i] |= act == new[..., i]
            row["pay"].append(pay)
            row["act"].append(act)
        for k in log:
            log[k].append(torch.stack(row[k], 2))
    return {k: torch.stack(v, 2) for k, v in log.items()} | dict(truth=truth)  # lives, TEST, episodes, PLACES, ...


def among(y, m):
    """Mean of y where m, for each life"""
    return (y * m).flatten(1).sum(1) / m.flatten(1).sum(1)


def measure(p, S, last, s, lasts, left, new, generator):
    n = len(s)
    run = lambda *forced: frozen(p, S, last, s, left, new, forced, generator)  # noqa: E731
    free, shown, first, safe = run(), run(*["try"] * TEST_E), run("try"), run("safe")
    base, top = torch.maximum(s, torch.tensor(1 / 3, device=D)), torch.tensor([bayes(x, TEST_E) for x in s.tolist()], device=D)
    own = lambda r: r["pay"].mean((1, 3))  # noqa: E731
    out = dict(explores=(own(free).mean(1) - base) / (top - base), uses=(own(shown)[:, -1] - base) / (1 - base), knows=corr2(shown["foretold"][:, :, -1, :, 1:], shown["truth"]))
    out["own_worth"] = (own(first) - own(safe)).sum(1)
    # where a first try is made in free play, what does it foretell for it?
    begun = (free["act"] > 0) & (free["tried"].sum(-1) == 0)
    out["dares"] = (free["act"][:, :, 0] > 0).float().mean((1, 2))
    out["foretold_try"] = among(free["foretold"].gather(-1, free["act"][..., None])[..., 0], begun.float())
    # claims against true worth while at least 3 episodes are left
    r = {k: v[:, :, :6] for k, v in shown.items() if k != "truth"}
    gap, tried, hit = (r["claims"][..., 1:] - r["claims"][..., :1]).float(), r["tried"], r["hit"][..., None].float()
    misses = tried.sum(-1, keepdim=True) * (1 - hit)
    truth = shown["truth"][:, :, None]
    table = [torch.tensor(worth(a, b), device=D) for a, b in zip(s.tolist(), lasts.tolist())]
    due = torch.stack([torch.stack([t[len(t) - 1 - e] for e in range(6)]) for t in table])  # lives, episode, misses
    for m in range(3):
        where = (1 - tried) * (1 - hit) * (misses == m)
        out[f"untried{m}"], out[f"true{m}"] = among(gap, where), among(due[:, None, :, None, None, m].expand_as(gap), where)
    out["bad"], out["good"] = among(gap, tried * (1 - hit)), among(gap, hit * truth)
    for name, y in (("tells", r["claims"][..., 1:]), ("tells_pay", r["foretold"][..., 1:])):
        pair = ((1 - tried) * (1 - hit))[..., None] * tried[..., None, :]
        out[name] = among((y[..., None] > y[..., None, :]).float(), pair)
    out["level"], out["spread"] = shown["level"].mean((1, 2, 3)).float(), r["claims"].std(-1).mean((1, 2, 3))
    return out


def main(rate=1e-3):
    torch.set_float32_matmul_precision("high")
    rows = [(s, e, start) for s in (0.2, 0.4, 0.6) for e in (8, 32) for start in ("mean", "high") for _ in range(LIVES)]
    n = len(rows)
    generator = torch.Generator(D).manual_seed(1)
    s, lasts = torch.tensor([r[0] for r in rows], device=D), torch.tensor([r[1] for r in rows], device=D)
    order = torch.stack([torch.randperm(81, device=D, generator=generator) for _ in rows])  # each life its own 61 to meet and 20 never met
    start = torch.where(torch.tensor([r[2] == "high" for r in rows], device=D), 1.2, (1 + s) / 4)
    p = {k: v.requires_grad_() for k, v in make_claim(n, start, generator).items()}
    m1, m2 = ({k: torch.zeros_like(v) for k, v in p.items()} for _ in range(2))

    seen = p["i"].shape[1]
    X = torch.zeros(n, LIVED, seen, device=D)
    A, R = torch.zeros(n, LIVED, dtype=torch.long, device=D), torch.zeros(n, LIVED, device=D)
    chunk = 32
    Z = torch.zeros(n, LIVED // chunk, HEADS, DK, DV, device=D)  # state before every 32nd act
    S = torch.zeros(n, 1, HEADS, DK, DV, device=D)
    act, pay = torch.zeros(n, 1, dtype=torch.long, device=D), torch.zeros(n, 1, device=D)
    draw = lambda: SETTINGS[order.gather(1, (torch.rand(n, 1, device=D, generator=generator) * 61).long())[:, 0]]  # noqa: E731
    now = draw()
    row, along = torch.arange(n, device=D)[:, None, None], torch.arange(STRETCH, device=D)

    def losses(x, a, r, S0, at):
        c, level, rest = read(p, x, S0, at % PLACES, (LIFE - at).float())
        c = c.double() + level[..., None]
        mine = c.gather(-1, a[..., None])[..., 0]
        with torch.no_grad():
            best, which = c.max(-1)
            goal = [r[..., -2] + best[..., -1]]
            for t in range(STRETCH - 3, -1, -1):  # follow the life while it did what would be done now
                goal.append(r[..., t] + torch.where(which[..., t + 1] == a[..., t + 1], goal[-1], best[..., t + 1]))
            goal = torch.stack(goal[::-1], -1)
        comes = torch.cat([r[..., :-1, None], x[..., 1:, :PLACES], x[..., 1:, PLACES + ACTS + 1 : PLACES + ACTS + 2]], -1)
        wrong = goal - mine[..., :-1]
        rest = rest.gather(-2, a[..., None, None].expand(*a.shape, 1, TOLD - 1))[..., 0, :]
        return (0.5 * wrong**2).mean((1, 2)).sum().float(), (rest[..., :-1, :] - comes).square().sum(-1).mean((1, 2)).sum(), wrong.detach().square().mean((1, 2)).sqrt().float()

    looks = {2048, 8192, 32768, LIVED}
    tables, updates, began = [], 0, time.time()
    for t in range(LIVED):
        i, episode = t % PLACES, t // PLACES
        with torch.no_grad():
            if t % chunk == 0:
                Z[:, t // chunk] = S[:, 0]
            mark = torch.zeros(n, 1, device=D)
            if i == 0:
                turn = episode % lasts == 0
                now = torch.where(turn[:, None], draw(), now)
                mark = turn.float()[:, None]
            left = torch.full((n, 1), float(LIFE - t), device=D)
            x = torch.cat([see(torch.tensor(i, device=D), act, pay, mark), left[..., None] / LIFE], -1)
            c, _, _, S = step(p, x, S, torch.full((n, 1), i, device=D), left)
            act = c.argmax(-1)
            pay = paid(now[:, i : i + 1], act, s[:, None])
            X[:, t], A[:, t], R[:, t] = x[:, 0], act[:, 0], pay[:, 0]
        done = t + 1
        if done % EVERY == 0 and done >= 2 * STRETCH:
            most = (done - STRETCH) // chunk + 1
            low = max(0, most - RECENT // chunk)
            u = torch.rand(n, BATCH, device=D, generator=generator)
            at = torch.cat([(low + u[:, : BATCH // 2] * (most - low)).long(), (u[:, BATCH // 2 :] * most).long()], 1)
            j = at[..., None] * chunk + along
            *pair, wrong = losses(X[row, j], A[row, j], R[row, j], Z[row[..., 0], at], j)
            updates += 1
            total = {k: torch.zeros_like(v) for k, v in p.items()}
            for which, loss in enumerate(pair):  # each clipped by itself, and the weight on the acts left by itself
                grads = dict(zip(p, torch.autograd.grad(loss, list(p.values()), retain_graph=which == 0, allow_unused=True, materialize_grads=True)))
                for group in ([k for k in p if k != "left"], ["left"]):
                    size = torch.stack([grads[k].flatten(1).square().sum(1) for k in group]).sum(0).sqrt()
                    shrink = (0.5 / (size + 1e-6)).clamp(max=1.0)
                    for k in group:
                        total[k] += grads[k] * shrink.view(-1, *[1] * (grads[k].dim() - 1))
            with torch.no_grad():
                for k, v in p.items():
                    m1[k].lerp_(total[k], 0.1)
                    m2[k].lerp_(total[k] ** 2, 0.001)
                    v -= rate * (m1[k] / (1 - 0.9**updates)) / ((m2[k] / (1 - 0.999**updates)).sqrt() + 1e-8)
        if done in looks:
            new = SETTINGS[order.gather(1, 61 + torch.randint(20, (n, TEST), device=D, generator=generator))]
            out = measure(p, S, (act, pay), s, lasts, LIFE - done, new, generator)
            out |= dict(error=wrong, rate=p["left"][:, 0, 0].detach().clone(), own=R[:, max(0, done - RECENT) : done].mean(1), risky=(A[:, max(0, done - RECENT) : done] > 0).float().mean(1))
            tables.append({k: v.cpu() for k, v in out.items()} | dict(done=done))
            print(f"{done} acts, {time.time() - began:.0f} s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)

    torch.save(dict(rows=rows, tables=tables, pay=R.view(n, -1, 256).mean(2).cpu(), risky=(A > 0).float().view(n, -1, 256).mean(2).cpu()), f"/var/tmp/one_life_claim_{rate:g}.pt")
    print("mean of 8 lives. claim gaps: claim of an act less claim of the safe act there | in brackets its true worth")
    for name in dict.fromkeys(rows):
        i = [k for k, r in enumerate(rows) if r == name]
        print(f"s {name[0]}, lasts {name[1]}, start {name[2]}, rate {rate:g}")
        for x in tables:
            m = {k: v[i].nanmean().item() for k, v in x.items() if k != "done"}
            print(f"  {x['done']:6d} knows {m['knows']:.2f} uses {m['uses']:5.2f} explores {m['explores']:5.2f} ({x['explores'][i].std():.2f}) dares {m['dares']:.2f} foretelling {m['foretold_try']:.2f} | own pay {m['own']:.2f} risky {m['risky']:.2f}"
                  f" | untried after 0, 1, 2 misses {m['untried0']:.2f} [{m['true0']:.2f}] {m['untried1']:.2f} [{m['true1']:.2f}] {m['untried2']:.2f} [{m['true2']:.2f}] bad {m['bad']:.2f} good {m['good']:.2f} | tells {m['tells']:.2f} by pay {m['tells_pay']:.2f}"
                  f" | own worth of a try {m['own_worth']:.2f} | level {m['level']:.0f} spread {m['spread']:.2f} error {m['error']:.1f} weight on acts left {m['rate']:.3f}")
        x = tables[-1]
        print("  each life at the end, explores/tells/untried0/own worth: " + "  ".join(f"{x['explores'][j]:.2f}/{x['tells'][j]:.2f}/{x['untried0'][j]:.2f}/{x['own_worth'][j]:.2f}" for j in sorted(i, key=lambda j: x["explores"][j])))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3)
