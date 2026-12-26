"""Weights of a one-life sequence model trained by foresight, against weights trained by pay. World as in one_life.py; learners, measures and forecast in PRINCIPLE_TEST.md.

usage (repo root): python benchmarks/whole_life_v1/one_life_foresight.py {free,rare,third,dear}

Every row is a life of its own with weights of its own; rows only share the GPU.
"""

import sys
import time

import torch
import torch.nn.functional as F
from one_life import (
    ACTS, BATCH, D, DK, DV, EVERY, FORE, GAMMA, HEADS, LIVES, PLACES, RECENT, SAME_EPISODE, SEE, SETTINGS, STRETCH, TEST, TEST_E, WIDE,
    bayes, heads, make, paid, parts, see, step,
)

PAIRS = PLACES * ACTS
STARTS = torch.arange(0, STRETCH, PLACES, device=D)
KINDS = {  # safe pay, settings to draw from, episodes an unknown lasts
    "free": {"s .2": (0.2, 61, 8), "s .4": (0.4, 61, 8), "4 kinds": (0.2, 4, 8), "16 kinds": (0.2, 16, 8)},
    "rare": {"lasts 32": (0.2, 61, 32), "lasts 128": (0.2, 61, 128), "s .4 lasts 32": (0.4, 61, 32), "b  one unknown": (0.4, 61, 10**9)},
    "third": {"s .2": (0.2, 61, 8), "s .4": (0.4, 61, 8), "lasts 32": (0.2, 61, 32), "lasts 128": (0.2, 61, 128), "s .4 lasts 32": (0.4, 61, 32)},
    "dear": {"s .4": (0.4, 61, 8), "s .6": (0.6, 61, 8), "s .4 lasts 32": (0.4, 61, 32), "s .6 lasts 32": (0.6, 61, 32)},
}


def make_belief(n, generator):
    def w(i, o, gain=1.0):
        return torch.randn(n, i, o, device=D, generator=generator) * gain / i**0.5

    zeros = lambda o: torch.zeros(n, 1, o, device=D)  # noqa: E731
    return dict(bk=torch.randn(n, PAIRS, HEADS * DK, device=D, generator=generator), bi=w(HEADS * DV + PAIRS, WIDE, 1.4), bib=zeros(WIDE), bo=w(WIDE, 1, 0.01), bob=zeros(1) + 1 / 3)


def belief(p, S):
    """What each pair of place and act will pay in the coming episode. S: lives, any, HEADS, DK, DV"""
    n, b = S.shape[:2]
    key = F.normalize(p["bk"].view(n, PAIRS, HEADS, DK), dim=-1)
    got = torch.einsum("nqhk,nbhkv->nbqhv", key, S).flatten(-2)
    which = torch.eye(PAIRS, device=D).expand(n, b, PAIRS, PAIRS)
    y = torch.relu(torch.cat([got, which], -1).view(n, b * PAIRS, -1) @ p["bi"] + p["bib"])
    return (y @ p["bo"] + p["bob"]).view(n, b, PAIRS)


def read(p, x, S0, cut, by_pay, by_foresight):
    """A stretch in order. Returns policy, worth, and the belief at each episode start. Weights of the state take gradient from what they are trained by."""
    n, b, t, _ = x.shape
    h, q, k, v, g = parts(p, x.view(n, b * t, SEE))
    stop = lambda y, who: torch.where(who.view(-1, *[1] * (y.dim() - 1)), y.detach(), y)  # noqa: E731
    # q hangs on h, so for the foresight learner it is made again from h without gradient
    ha = stop(h, by_foresight)
    qa = F.normalize((ha @ p["q"]).view(n, b * t, HEADS, DK), dim=-1).view(n, b, t, HEADS, DK)
    k, v, g = (y.view(n, b, t, *y.shape[2:]) for y in (k, v, g))
    seen = (SAME_EPISODE * cut[:, None, None] + FORE * (~cut)[:, None, None])[:, None, None]
    whole = (~cut)[:, None, None, None, None]

    ka, va, ga = (stop(y, by_foresight) for y in (k, v, g))
    fade = ga.cumsum(2).permute(0, 1, 3, 2)
    mix = torch.einsum("nbthk,nbihk->nbhti", qa, ka) * (fade[..., None] - fade[..., None, :]).clamp(max=0).exp() * seen
    out = torch.einsum("nbhti,nbihv->nbthv", mix, va)
    out = out + torch.einsum("nbthk,nbhkv->nbthv", qa, S0) * fade.permute(0, 1, 3, 2).exp()[..., None] * whole
    logits, c = heads(p, ha, out.reshape(n, b * t, HEADS, DV))

    kf, vf, gf = (stop(y, by_pay) for y in (k, v, g))
    fade = gf.cumsum(2).permute(0, 1, 3, 2)
    kept = (fade[:, :, :, STARTS, None] - fade[..., None, :]).clamp(max=0).exp() * seen[..., STARTS, :]
    put = (kf[..., None] * vf[..., None, :]).flatten(-2).transpose(2, 3)
    S = (kept @ put).view(n, b, HEADS, len(STARTS), DK, DV).transpose(2, 3)
    S = S + S0[:, :, None] * fade[..., STARTS].exp().transpose(2, 3)[..., None, None] * whole[..., None]
    return logits.view(n, b, t, ACTS), c.view(n, b, t), belief(p, S.reshape(n, -1, HEADS, DK, DV)).view(n, b, len(STARTS), PAIRS)


def corr2(x, y):
    """Squared correlation per life"""
    x, y = x.flatten(1), y.flatten(1)
    x, y = x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
    return (x * y).sum(1).square() / (x.square().sum(1) * y.square().sum(1)).clamp(min=1e-12)


@torch.no_grad()
def frozen(p, S, last, s, cut, old, new, forced, by_belief, generator):
    """The weights as they are, a setting never met comes in with its mark. forced: 8 episodes of risky acts drawn at random, then one of its own. by_belief: its own act is the one believed to pay most in the episode, else drawn from the policy."""
    n = S.shape[0]
    S = S.expand(n, TEST, HEADS, DK, DV).clone()
    act, pay = (x.expand(n, TEST) for x in last)
    truth = (new[..., None] == torch.arange(1, ACTS, device=D)).float()  # lives, TEST, PLACES, 3
    tried = torch.zeros_like(truth)
    hit = torch.zeros(n, TEST, PLACES, dtype=torch.bool, device=D)
    curve, knows, ideal, risky, beliefs = [], [], [], [], []
    for e in range(TEST_E + forced):
        total = dared = 0
        for i in range(PLACES):
            if i == 0:
                S = S * (~cut)[:, None, None, None, None]
            mark = torch.full((n, TEST), float(e == 0 and i == 0), device=D)
            logits, _, S = step(p, see(torch.tensor(i, device=D), act, pay, mark), S, 1.0)
            if i == 0:
                b = belief(p, S)
                beliefs.append(b)
            if i == 0 and forced:
                right = torch.where(hit[..., None], truth, (1 - tried) / (1 - tried).sum(-1, keepdim=True).clamp(min=1))
                knows.append(corr2(b.view(n, TEST, PLACES, ACTS)[..., 1:], truth))
                ideal.append(corr2(right, truth))
            if forced and e < TEST_E:
                act = torch.randint(1, ACTS, (n, TEST), device=D, generator=generator)
            elif by_belief:
                act = b.view(n, TEST, PLACES, ACTS)[:, :, i].argmax(-1)
            else:
                act = torch.multinomial(logits.softmax(-1).view(-1, ACTS), 1, generator=generator).view(n, TEST)
            pay = paid(new[..., i], act, s[:, None])
            tried[:, :, i] = torch.maximum(tried[:, :, i], F.one_hot(act, ACTS)[..., 1:].float())
            hit[..., i] |= act == new[..., i]
            total = total + pay.mean(1) / PLACES
            dared = dared + (act > 0).float().mean(1) / PLACES
        curve.append(total)
        risky.append(dared)
    first = beliefs[0].view(n, TEST, PLACES, ACTS)
    hope, which = first[..., 1:].max(-1)
    dare = (hope > first[..., 0]).float()
    share = lambda y: (y * dare).sum((1, 2)) / dare.sum((1, 2))  # noqa: E731
    out = dict(first=torch.stack([dare.mean((1, 2)), share(hope), share((which + 1 == old[:, None]).float())], 1))
    out |= dict(pay=torch.stack(curve, 1), risky=torch.stack(risky, 1), found=hit.float().mean((1, 2)))
    if forced:
        out |= dict(knows=torch.stack(knows, 1), ideal=torch.stack(ideal, 1), foreseen=foreseeable_frozen(torch.stack(beliefs, 2)))
    return out


@torch.no_grad()
def foreseeable(b, turn):
    """Share of the variance of the writes of the belief a linear fit on the belief foresees out of sample, and their mean square. b: lives, episodes, PAIRS; turn: the unknown changed at that episode."""
    x, w, ok = b[:, :-1].double(), (b[:, 1:] - b[:, :-1]).double(), (~turn[:, 1:]).double()[..., None]
    x = torch.cat([x, torch.ones_like(x[..., :1])], -1)
    half = x.shape[1] // 2
    x1, w1, ok1, x2, w2, ok2 = x[:, :half], w[:, :half], ok[:, :half], x[:, half:], w[:, half:], ok[:, half:]
    gram = x1.mT @ (x1 * ok1)
    ridge = 1e-4 * gram.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] + 1e-9
    fit = torch.linalg.solve(gram + ridge * torch.eye(x.shape[-1], device=D, dtype=x.dtype), x1.mT @ (w1 * ok1))
    middle = (w1 * ok1).sum(1, keepdim=True) / ok1.sum(1, keepdim=True)
    left, all_ = ((w2 - x2 @ fit).square() * ok2).sum((1, 2)), ((w2 - middle).square() * ok2).sum((1, 2))
    return (1 - left / all_.clamp(min=1e-12)).float(), ((w.square() * ok).sum((1, 2)) / ok.sum((1, 2)) / PAIRS).float()


def foreseeable_frozen(b):
    """The same with the weights fixed: writes over the forced episodes, fit on half the branches, tested on the other. b: lives, TEST, episodes, PAIRS"""
    x, w = b[:, :, :-1].double(), (b[:, :, 1:] - b[:, :, :-1]).double()
    x, w = torch.cat([x, torch.ones_like(x[..., :1])], -1).flatten(1, 2), w.flatten(1, 2)
    half = x.shape[1] // 2
    gram = x[:, :half].mT @ x[:, :half]
    ridge = 1e-4 * gram.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] + 1e-9
    fit = torch.linalg.solve(gram + ridge * torch.eye(x.shape[-1], device=D, dtype=x.dtype), x[:, :half].mT @ w[:, :half])
    left, all_ = (w[:, half:] - x[:, half:] @ fit).square().sum((1, 2)), (w[:, half:] - w[:, :half].mean(1, keepdim=True)).square().sum((1, 2))
    return (1 - left / all_.clamp(min=1e-12)).float()


def main(which, acts=65536):
    torch.set_float32_matmul_precision("high")
    kinds = KINDS[which]
    learners = ("pay", "both", "foresight") if which in ("third", "dear") else ("pay", "both", "foresight", "both, cut")
    rows = [(k, m, lr) for k in kinds for m in learners for lr in ((1e-3,) if which in ("third", "dear") else (1e-3, 3e-3)) for _ in range(LIVES)]
    n = len(rows)
    generator = torch.Generator(D).manual_seed(1)
    s, pool, lasts = (torch.tensor([kinds[k][j] for k, _, _ in rows], device=D) for j in range(3))
    cut, by_pay, by_foresight = (torch.tensor([m == x for _, m, _ in rows], device=D) for x in ("both, cut", "pay", "foresight"))
    rate = torch.tensor([lr for _, _, lr in rows], device=D)
    order = torch.stack([torch.randperm(81, device=D, generator=generator) for _ in rows])  # each life its own 61 to meet and 20 never met
    p = {k: v.requires_grad_() for k, v in (make(n, generator) | make_belief(n, generator)).items()}
    m1, m2 = ({k: torch.zeros_like(v) for k, v in p.items()} for _ in range(2))
    shape = lambda x, v: x.view(-1, *[1] * (v.dim() - 1))  # noqa: E731

    X = torch.zeros(n, acts, SEE, device=D)
    A, R, L = torch.zeros(n, acts, dtype=torch.long, device=D), torch.zeros(n, acts, device=D), torch.zeros(n, acts, device=D)
    B, turns = torch.zeros(n, acts // PLACES, PAIRS, device=D), torch.zeros(n, acts // PLACES, dtype=torch.bool, device=D)
    chunk = 32
    Z = torch.zeros(n, acts // chunk, HEADS, DK, DV, device=D)  # state before every 32nd act
    S = torch.zeros(n, 1, HEADS, DK, DV, device=D)
    act, pay = torch.zeros(n, 1, dtype=torch.long, device=D), torch.zeros(n, 1, device=D)
    draw = lambda: SETTINGS[order.gather(1, (torch.rand(n, 1, device=D, generator=generator) * pool[:, None]).long())[:, 0]]  # noqa: E731
    now = draw()
    uncut = (~cut)[:, None, None, None, None]
    row = torch.arange(n, device=D)[:, None, None]
    along = torch.arange(STRETCH, device=D)

    def losses(x, a, r, l, S0):
        logits, c, b = read(p, x, S0, cut, by_pay, by_foresight)
        logp = logits.log_softmax(-1).gather(-1, a[..., None])[..., 0]
        with torch.no_grad():
            rho = (logp - l).exp().clamp(max=1.0)
            nxt = torch.cat([c[..., 1:], c[..., -1:]], -1)
            delta = rho * (r + GAMMA * nxt - c)
            out, acc = [], torch.zeros_like(c[..., 0])
            for t in range(STRETCH - 2, -1, -1):  # the last act has no next claim
                acc = delta[..., t] + GAMMA * rho[..., t] * acc
                out.append(acc)
            goal = c[..., :-1] + torch.stack(out[::-1], -1)
            ahead = torch.cat([goal[..., 1:], c[..., -1:]], -1)
            gain = rho[..., :-1] * (r[..., :-1] + GAMMA * ahead - c[..., :-1])
        by_acts = (-(gain * logp[..., :-1]) + 0.5 * (goal - c[..., :-1]) ** 2).mean((1, 2)).sum()
        done = (a + ACTS * (along % PLACES)).view(*a.shape[:2], -1, PLACES)
        return by_acts, (b.gather(-1, done) - r.view_as(done)).square().mean((1, 2, 3)).sum()

    looks = {512, 2048, 8192, 32768, acts}
    base = torch.maximum(s, torch.tensor(1 / 3, device=D))
    top = torch.tensor([bayes(x, TEST_E) for x in s.tolist()], device=D)
    names = list(dict.fromkeys(rows))
    tables, updates, began = [], 0, time.time()
    for t in range(acts):
        i, episode = t % PLACES, t // PLACES
        with torch.no_grad():
            mark = torch.zeros(n, 1, device=D)
            if t % chunk == 0:
                Z[:, t // chunk] = S[:, 0]
            if i == 0:
                turn = episode % lasts == 0
                turns[:, episode] = turn
                now = torch.where(turn[:, None], draw(), now)
                mark = turn.float()[:, None]
                S = S * uncut
            x = see(torch.tensor(i, device=D), act, pay, mark)
            logits, _, S = step(p, x, S, 1.0)
            if i == 0:
                B[:, episode] = belief(p, S)[:, 0]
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
            pair = losses(X[row, j], A[row, j], R[row, j], L[row, j], Z[row[..., 0], at])
            updates += 1
            total = [torch.zeros_like(v) for v in p.values()]
            for which_loss, loss in enumerate(pair):  # each clipped by itself
                grads = torch.autograd.grad(loss, list(p.values()), retain_graph=which_loss == 0, allow_unused=True, materialize_grads=True)
                size = torch.stack([g.flatten(1).square().sum(1) for g in grads]).sum(0).sqrt()
                shrink = (0.5 / (size + 1e-6)).clamp(max=1.0)
                total = [y + g * shape(shrink, g) for y, g in zip(total, grads)]
            with torch.no_grad():
                for (k, v), g in zip(p.items(), total):
                    m1[k].lerp_(g, 0.1)
                    m2[k].lerp_(g * g, 0.001)
                    v -= shape(rate, v) * (m1[k] / (1 - 0.9**updates)) / ((m2[k] / (1 - 0.999**updates)).sqrt() + 1e-8)
        if done in looks:
            new = SETTINGS[order.gather(1, 61 + torch.randint(20, (n, TEST), device=D, generator=generator))]
            (free, forced), (free_b, forced_b) = ([frozen(p, S.clone(), (act, pay), s, cut, now, new, f, by_b, generator) for f in (False, True)] for by_b in (False, True))
            first = max(0, done // PLACES - RECENT // PLACES)
            share, moved = foreseeable(B[:, first : done // PLACES], turns[:, first : done // PLACES])
            tables.append({k: v.cpu() for k, v in dict(
                explores=(free["pay"].mean(1) - base) / (top - base), found=free["found"], dares=free["risky"][:, 0], curve=free["pay"],
                knows2=forced["knows"][:, 2], ideal2=forced["ideal"][:, 2], knows8=forced["knows"][:, 8], ideal8=forced["ideal"][:, 8],
                explores_b=(free_b["pay"].mean(1) - base) / (top - base), uses_b=(forced_b["pay"][:, 8] - base) / (1 - base), frozen_foreseen=forced["foreseen"], first=forced["first"],
                uses=(forced["pay"][:, 8] - base) / (1 - base), foreseen=share, moved=moved, own=R[:, max(0, done - RECENT) : done].mean(1),
            ).items()} | dict(done=done))
            print(f"{done} acts, {time.time() - began:.0f} s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)

    where = {name: [k for k, r in enumerate(rows) if r == name] for name in names}
    print("Bayes knows after 2 and 8 forced episodes:", *(f"{tables[-1][k].mean():.2f}" for k in ("ideal2", "ideal8")))
    print("mean of 8 lives at", *(x["done"] for x in tables), "acts")
    print("knows2 knows8 uses | explores (sd) found dares | foreseeable (median) size of writes | own pay | acts by belief: uses, explores (sd) | foreseeable, weights frozen (median) | in the episode of the mark the belief dares, believing, an old find")
    for name in names:
        i = where[name]
        print(f"{name[0]}, {name[1]}, {name[2]:.0e}")
        for x in tables:
            m = {k: v[i].mean() for k, v in x.items() if k not in ("done", "first")}
            print(f"  {x['done']:6d}  {m['knows2']:.2f} {m['knows8']:.2f} {m['uses']:5.2f} | {m['explores']:5.2f} ({x['explores'][i].std():.2f}) {m['found']:.2f} {m['dares']:.2f} | {x['foreseen'][i].median():5.2f} {m['moved']:.4f} | {m['own']:.2f} | {m['uses_b']:5.2f} {m['explores_b']:5.2f} ({x['explores_b'][i].std():.2f}) | {x['frozen_foreseen'][i].median():5.2f} | " + " ".join(f"{y:.2f}" for y in x["first"][i].nanmean(0).tolist()))
        x = tables[-1]
        print("  each life at the end, knows8/uses/explores/foreseeable: " + "  ".join(f"{x['knows8'][j]:.2f}/{x['uses'][j]:.2f}/{x['explores'][j]:.2f}/{x['foreseen'][j]:.2f}" for j in sorted(i, key=lambda j: x["explores"][j])))
    torch.save(dict(rows=rows, tables=tables, pay=R.view(n, -1, 256).mean(2).cpu()), f"/var/tmp/one_life_foresight_{which}.pt")


if __name__ == "__main__":
    main(sys.argv[1])
