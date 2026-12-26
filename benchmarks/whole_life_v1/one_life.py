"""Does finding out emerge from pay alone, within one life, in the state of a sequence model? World, learner, twins and forecast in PRINCIPLE_TEST.md. usage (repo root): python benchmarks/whole_life_v1/one_life.py

Every row is a life of its own with weights of its own; rows only share the GPU.
"""

import itertools
import sys
import time

import torch
import torch.nn.functional as F

D = "cuda"
PLACES, ACTS, HEADS, DK, DV, WIDE = 4, 4, 4, 8, 16, 64
STRETCH, BATCH, EVERY, RECENT, GAMMA = 128, 8, 8, 4096, 0.97
SEE = PLACES + ACTS + 3  # place, last act, last pay, episode start is place 0, mark, one
LIVES, TEST, TEST_E = 8, 64, 8

SETTINGS = torch.tensor(list(itertools.product((1, 2, 3), repeat=PLACES)), device=D)


# -- Bayes
def bayes(s, episodes):
    """Mean pay per act of the best possible, over ``episodes`` with one unknown."""
    V = {(n, f): 0.0 for n in range(3) for f in (0, 1)}  # n failed, f found
    for _ in range(episodes):
        W = {}
        for n in range(3):
            W[n, 1] = 1.0 + V[n, 1]
            p = 1 / (3 - n)
            miss = V[n + 1, 0] if n < 2 else 0.0
            W[n, 0] = max(s + V[n, 0], p * (1 + V[n, 1]) + (1 - p) * miss)
        V = W
    return V[0, 0] / episodes


# -- the model; every weight has a first axis over lives
def make(n, generator):
    def w(i, o, gain=1.0):
        return torch.randn(n, i, o, device=D, generator=generator) * gain / i**0.5

    return dict(
        i=w(SEE, WIDE, 1.4), ib=torch.zeros(n, 1, WIDE, device=D), q=w(WIDE, HEADS * DK), k=w(WIDE, HEADS * DK), v=w(WIDE, HEADS * DV),
        g=w(WIDE, HEADS, 0.1), gb=torch.tensor([1.0, 2.0, 3.0, 4.0], device=D).expand(n, 1, HEADS).clone(),
        o=w(HEADS * DV + WIDE, WIDE, 1.4), ob=torch.zeros(n, 1, WIDE, device=D), a=w(WIDE, ACTS, 0.01), c=w(WIDE, 1, 0.01), cb=torch.zeros(n, 1, 1, device=D),
    )


def parts(p, x):
    """x: lives, tokens, SEE"""
    h = torch.relu(x @ p["i"] + p["ib"])
    n, t, _ = h.shape
    q, k = (F.normalize((h @ p[key]).view(n, t, HEADS, DK), dim=-1) for key in "qk")
    return h, q, k, (h @ p["v"]).view(n, t, HEADS, DV), F.logsigmoid(h @ p["g"] + p["gb"])


def heads(p, h, read):
    y = torch.relu(torch.cat([read.flatten(-2), h], -1) @ p["o"] + p["ob"])
    return y @ p["a"], (y @ p["c"] + p["cb"])[..., 0]


def step(p, x, S, keep):
    """One token for each of several branches: x lives, branches, SEE; S lives, branches, HEADS, DK, DV. The state fades, takes in the token, and is read."""
    h, q, k, v, g = parts(p, x)
    S = (S * g.exp()[..., None, None] + k[..., None] * v[..., None, :]) * keep
    logits, c = heads(p, h, torch.einsum("nbhk,nbhkv->nbhv", q, S))
    return logits, c, S


def read(p, x, S0, cut, none):
    """A stretch in order, from the state S0 before it: x lives, batch, time, SEE."""
    n, b, t, _ = x.shape
    h, q, k, v, g = parts(p, x.view(n, b * t, SEE))
    q, k, v, g = (y.view(n, b, t, *y.shape[2:]) for y in (q, k, v, g))
    fade = g.cumsum(2).permute(0, 1, 3, 2)  # lives, batch, heads, time
    mix = torch.einsum("nbthk,nbihk->nbhti", q, k) * (fade[..., None] - fade[..., None, :]).clamp(max=0).exp()
    seen = SAME_EPISODE * cut[:, None, None] + FORE * (~cut & ~none)[:, None, None] + torch.eye(t, device=D) * none[:, None, None]
    out = torch.einsum("nbhti,nbihv->nbthv", mix * seen[:, None, None], v)
    start = torch.einsum("nbthk,nbhkv->nbthv", q, S0) * fade.permute(0, 1, 3, 2).exp()[..., None]
    out = out + start * (~cut & ~none)[:, None, None, None, None]
    logits, c = heads(p, h, out.reshape(n, b * t, HEADS, DV))
    return logits.view(n, b, t, ACTS), c.view(n, b, t)


FORE = torch.ones(STRETCH, STRETCH, device=D).tril()
E_ID = torch.arange(STRETCH, device=D) // PLACES
SAME_EPISODE = FORE * (E_ID[:, None] == E_ID)


def see(place, act, pay, mark):
    one = torch.ones_like(pay)[..., None]
    return torch.cat([F.one_hot(place, PLACES).float().expand(*pay.shape, PLACES), F.one_hot(act, ACTS).float(), pay[..., None], mark[..., None], one], -1)


def paid(good, act, s):
    return torch.where(act == 0, s, (act == good).float())


@torch.no_grad()
def frozen(p, S, last, s, cut, none, new, marked, shuffled, generator):
    """The weights as they are, a setting never met comes in. new: lives, TEST, PLACES. Returns pay by episode, and chances to repeat a risky act at the same place after it paid 1 or 0."""
    n = S.shape[0]
    S = S.expand(n, TEST, HEADS, DK, DV).clone()
    act, pay = (x.expand(n, TEST) for x in last)
    keep_token = ~none[:, None, None, None, None]
    before, got = torch.zeros(n, TEST, PLACES, dtype=torch.long, device=D), torch.zeros(n, TEST, PLACES, device=D)
    curve, again, count = [], torch.zeros(n, 2, device=D), torch.zeros(n, 2, device=D)
    for e in range(TEST_E):
        total = 0
        if shuffled and e:
            S = S.roll(1, 1)
        for i in range(PLACES):
            if i == 0:
                S = S * (~cut)[:, None, None, None, None]
            mark = torch.full((n, TEST), float(marked and e == 0 and i == 0), device=D)
            logits, _, S = step(p, see(torch.tensor(i, device=D), act, pay, mark), S * keep_token, 1.0)
            act = torch.multinomial(logits.softmax(-1).view(-1, ACTS), 1, generator=generator).view(n, TEST)
            pay = paid(new[..., i], act, s[:, None])
            if e:
                for j, y in enumerate((1.0, 0.0)):
                    was = (before[..., i] > 0) & (got[..., i] == y)
                    again[:, j] += (was & (act == before[..., i])).sum(1)
                    count[:, j] += was.sum(1)
            before[..., i], got[..., i] = act, pay
            total = total + pay.mean(1) / PLACES
        curve.append(total)
    return torch.stack(curve, 1), again / count.clamp(min=1), count


def main(acts=65536):
    torch.set_float32_matmul_precision("high")
    kinds = {  # safe pay, settings to draw from, episodes an unknown lasts
        "a  s .2": (0.2, 61, 8), "a  s .4": (0.4, 61, 8), "1 kind": (0.2, 1, 8), "4 kinds": (0.2, 4, 8), "16 kinds": (0.2, 16, 8),
        "lasts 32": (0.2, 61, 32), "lasts 128": (0.2, 61, 128), "b  one unknown": (0.4, 61, 10**9),
    }
    rows = [(k, m, lr) for k in kinds for m in ("whole", "cut", "none") if m != "none" or k.startswith("a") for lr in (1e-3, 3e-3) for _ in range(LIVES)]
    n = len(rows)
    generator = torch.Generator(D).manual_seed(1)
    s = torch.tensor([kinds[k][0] for k, _, _ in rows], device=D)
    pool = torch.tensor([kinds[k][1] for k, _, _ in rows], device=D)
    lasts = torch.tensor([kinds[k][2] for k, _, _ in rows], device=D)
    cut, none = (torch.tensor([m == x for _, m, _ in rows], device=D) for x in ("cut", "none"))
    rate = torch.tensor([lr for _, _, lr in rows], device=D)
    order = torch.stack([torch.randperm(81, device=D, generator=generator) for _ in rows])  # each life its own 61 to meet and 20 never met
    p = {k: v.requires_grad_() for k, v in make(n, generator).items()}
    m1, m2 = ({k: torch.zeros_like(v) for k, v in p.items()} for _ in range(2))
    scale = {k: rate.view(-1, *[1] * (v.dim() - 1)) for k, v in p.items()}

    X = torch.zeros(n, acts, SEE, device=D)
    A, R, L = torch.zeros(n, acts, dtype=torch.long, device=D), torch.zeros(n, acts, device=D), torch.zeros(n, acts, device=D)
    chunk = 32
    Z = torch.zeros(n, acts // chunk, HEADS, DK, DV, device=D)  # state before every 32nd act
    S = torch.zeros(n, 1, HEADS, DK, DV, device=D)
    act, pay = torch.zeros(n, 1, dtype=torch.long, device=D), torch.zeros(n, 1, device=D)
    draw = lambda: SETTINGS[order.gather(1, (torch.rand(n, 1, device=D, generator=generator) * pool[:, None]).long())[:, 0]]  # noqa: E731
    now = draw()
    keep_token, uncut = (~none)[:, None, None, None, None], (~cut)[:, None, None, None, None]
    row = torch.arange(n, device=D)[:, None, None]
    along = torch.arange(STRETCH, device=D)

    def loss_of(p, x, a, r, l, S0):
        logits, c = read(p, x, S0, cut, none)
        logp = logits.log_softmax(-1).gather(-1, a[..., None])[..., 0]
        with torch.no_grad():
            rho = (logp - l).exp().clamp(max=1.0)
            nxt = torch.cat([c[..., 1:], c[..., -1:]], -1)
            delta = rho * (r + GAMMA * nxt - c)
            out, acc = [], torch.zeros_like(c[..., 0])
            for t in range(STRETCH - 2, -1, -1):  # the last act has no next claim
                acc = delta[..., t] + GAMMA * rho[..., t] * acc
                out.append(acc)
            more = torch.stack(out[::-1], -1)
            goal = c[..., :-1] + more
            ahead = torch.cat([goal[..., 1:], c[..., -1:]], -1)
            gain = rho[..., :-1] * (r[..., :-1] + GAMMA * ahead - c[..., :-1])
        return (-(gain * logp[..., :-1]) + 0.5 * (goal - c[..., :-1]) ** 2).mean((1, 2)).sum()

    looks = {8 * PLACES * c for c in (16, 64, 256, 1024)} | {acts}
    base = torch.maximum(s, torch.tensor(1 / 3, device=D))
    top = torch.tensor([bayes(x, TEST_E) for x in s.tolist()], device=D)
    names = list(dict.fromkeys(rows))
    tables, updates, began = [], 0, time.time()
    for t in range(acts):
        i, episode = t % PLACES, t // PLACES
        with torch.no_grad():
            mark = torch.zeros(n, 1, device=D)
            if i == 0:
                turn = episode % lasts == 0
                now = torch.where(turn[:, None], draw(), now)
                mark = turn.float()[:, None]
            if t % chunk == 0:
                Z[:, t // chunk] = S[:, 0]
            if i == 0:
                S = S * uncut
            x = see(torch.tensor(i, device=D), act, pay, mark)
            logits, _, S = step(p, x, S * keep_token, 1.0)
            logp = logits.log_softmax(-1)
            act = torch.multinomial(logp[:, 0].exp(), 1, generator=generator)
            pay = paid(now[:, i : i + 1], act, s[:, None])
            X[:, t], A[:, t], R[:, t], L[:, t] = x[:, 0], act[:, 0], pay[:, 0], logp[:, 0].gather(1, act)[:, 0]
        done = t + 1
        if done % EVERY == 0 and done >= 2 * STRETCH:
            most = (done - STRETCH) // chunk + 1
            low = max(0, most - RECENT // chunk)
            u = torch.rand(n, BATCH, device=D, generator=generator)
            at = torch.cat([(low + u[:, : BATCH // 2] * (most - low)).long(), (u[:, BATCH // 2 :] * most).long()], 1)
            j = at[..., None] * chunk + along
            loss = loss_of(p, X[row, j], A[row, j], R[row, j], L[row, j], Z[row[..., 0], at])
            grads = torch.autograd.grad(loss, list(p.values()))
            updates += 1
            with torch.no_grad():
                size = torch.stack([g.flatten(1).square().sum(1) for g in grads]).sum(0).sqrt()
                shrink = (0.5 / (size + 1e-6)).clamp(max=1.0)
                for (k, v), g in zip(p.items(), grads):
                    g = g * shrink.view(-1, *[1] * (g.dim() - 1))
                    m1[k].lerp_(g, 0.1)
                    m2[k].lerp_(g * g, 0.001)
                    v -= scale[k] * (m1[k] / (1 - 0.9**updates)) / ((m2[k] / (1 - 0.999**updates)).sqrt() + 1e-8)
        if done in looks:
            new = SETTINGS[order.gather(1, 61 + torch.randint(20, (n, TEST), device=D, generator=generator))]
            test = {}
            for name, marked, shuffled in (("new", True, False), ("shuffled", True, True), ("no mark", False, False)):
                test[name] = frozen(p, S.clone(), (act, pay), s, cut, none, new, marked, shuffled, generator)
            tables.append((done, test, R[:, max(0, done - 4096) : done].mean(1)))
            print(f"{done} acts, {updates} updates, {time.time() - began:.0f} s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)

    where = {name: [k for k, r in enumerate(rows) if r == name] for name in names}
    score = lambda c: (c.mean(1) - base) / (top - base)  # noqa: E731
    print("frozen test on settings never met: score, mean of 8 lives (sd between lives); then the lives' own pay over the last 4096 acts")
    for name in names:
        i = where[name]
        line = f"{name[0]:15s} {name[1]:5s} {name[2]:.0e} "
        for done, test, own in tables:
            x = score(test["new"][0])[i]
            line += f"| {x.mean():5.2f} ({x.std():.2f}) {own[i].mean():.2f} "
        print(line)
    print(f"Bayes over 8 episodes: s .2 {bayes(0.2, 8):.3f}, s .4 {bayes(0.4, 8):.3f}")
    print("at the end of life: score new, shuffled, no mark | pay by episode | repeats after 1, after 0 | the same, shuffled | each life's score")
    done, test, own = tables[-1]
    for name in names:
        i = where[name]
        line = f"{name[0]:15s} {name[1]:5s} {name[2]:.0e} " + " ".join(f"{score(test[k][0])[i].mean():5.2f}" for k in ("new", "shuffled", "no mark"))
        line += " | " + " ".join(f"{x:.2f}" for x in test["new"][0][i].mean(0).tolist())
        for k in ("new", "shuffled"):
            _, again, count = test[k]
            total = (again * count)[i].sum(0) / count[i].sum(0).clamp(min=1)
            line += f" | {total[0]:.2f} {total[1]:.2f}"
        print(line + " | " + " ".join(f"{x:.2f}" for x in sorted(score(test["new"][0])[i].tolist())))
    torch.save(dict(rows=rows, tables=tables, pay=R.view(n, -1, 256).mean(2).cpu()), "/var/tmp/one_life.pt")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 65536)
