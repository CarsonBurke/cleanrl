"""The suite: four kinds of world, and three ways the belief handed to the agent can be wrong. See README.md for why each is here.

Every member is 8 instances whose layout and numbers are drawn from ranges, so no result can rest on one layout. The order of the actions is
shuffled in every instance, so no result can rest on how ties are broken. Rewards are measured from the best an agent can do without
learning: 0% is never learning, 100% is the exact Bayes-adaptive optimum.

An agent is one function: act(o) -> one action per life. It is called at every step with
  o.q [B, I]   belief over the hypotheses, already updated        o.s [B]  state        o.h  step in the episode    o.left  episodes left, with this one
  o.w          the world model: P[i, s, a, s'], R[i, s, a], H, N  o.mem    a dict that lasts one life              o.gen   random generator
  o.history    list of (state, action, reward, next state), for agents that prefer to build their own belief"""
import itertools
from types import SimpleNamespace
import torch
from solver import World, solve, look, dev, D

INSTANCES = 8


def climb(g, k=0, N=10, H=6, side=4, drop=1.0, mid=0.45, lean=(0.3, 0.4), off=0.3):
    """Improve a behaviour. Positions on a line, the pay of a position is dense and known only once tried, neighbours pay alike.
    Each step outwards changes the pay by a known size and an unknown sign; how often signs are good is itself unknown and differs per life."""
    u = lambda a, b: a + (b - a) * torch.rand(1, generator=g).item(); B, S = 2 * side, 2 * side + 1; I = 2 ** B
    bits = torch.tensor(list(itertools.product((0, 1), repeat=B)), dtype=D); size = torch.tensor([u(0.5, 1.5) for _ in range(B)], dtype=D); step = (2 * bits - 1) * size
    pay = torch.zeros(I, S, dtype=D); lean = u(*lean)
    for x in range(1, side + 1): pay[:, 2 * x - 1], pay[:, 2 * x] = step[:, :x].sum(1), step[:, side:side + x].sum(1)  # states: 0 centre, then left 1, right 1, left 2, ...
    pay[:, 1:] -= drop
    P = torch.zeros(I, S, 3, S, dtype=D); move = torch.randperm(3, generator=g).tolist(); place = lambda x: 0 if x == 0 else 2 * abs(x) - (x < 0)
    for x in range(-side, side + 1):
        for a in range(3): P[:, place(x), a, place(max(-side, min(side, x + move[a] - 1)))] = 1
    rate = lambda p: (p ** bits * (1 - p) ** (1 - bits)).prod(1)
    # the misinformed agent takes the rate for known, and too low in even instances, too high in odd ones
    return World(P, pay.round(decimals=9)[..., None].expand(I, S, 3).clone(), (rate(mid - lean) + rate(mid) + rate(mid + lean)) / 3, H, N, wrong=rate(mid + (off if k % 2 else -off)))


def route(w):
    """Fewest steps from the start that show one, two and all three relevant clues in the world where all bits are good."""
    P = w.P[-1].argmax(-1).tolist(); front, seen, out = {(0, 0)}, set(), {}
    for t in range(1, 25):
        front = {(P[s][a], m | (1 << P[s][a] - 16 if 16 <= P[s][a] < 19 else 0)) for s, m in front for a in range(w.A)} - seen; seen |= front
        for _, m in front: out.setdefault(bin(m).count("1"), t)
    return [out.get(k) for k in (1, 2, 3)]


def clues(g, k=0, N=10, H=7, idle=3, good=(0.5, 0.6), fall=(15, 25), far=False):
    """Combine evidence. A 4x4 room. Home pays 0, being anywhere else costs a little, and one cell pays well only if three hidden bits are all
    good, else it ends the episode with a fall. Three cells show one bit each. No single good clue makes the leap worth it. `idle` more
    cells show bits that do not matter. `far` keeps only layouts where the three clues cannot all be seen in one episode."""
    u = lambda a, b: a + (b - a) * torch.rand(1, generator=g).item(); L, B = 4, 3 + idle; I = 2 ** B; cells = torch.randperm(L * L, generator=g).tolist(); home, leap, show = cells[0], cells[1], cells[2:2 + B]
    label = {c: k for k, c in enumerate([home] + [c for c in range(L * L) if c != home])}; S = L * L + B + 1; down = S - 1; good = u(*good); cost, fall = u(0.05, 0.15), u(*fall)
    bits = torch.tensor(list(itertools.product((0, 1), repeat=B))); w = (good ** bits.double() * (1 - good) ** (1 - bits.double())).prod(1); P, R = torch.zeros(I, S, 5, S, dtype=D), torch.full((I, S, 5), -cost, dtype=D)
    move = [((0, 1), (0, -1), (1, 0), (-1, 0), (0, 0))[k] for k in torch.randperm(5, generator=g).tolist()]; win = bits[:, :3].all(1)
    for s in range(S):
        c = {v: k for k, v in label.items()}.get(s) if s < L * L else show[s - L * L] if s < down else None  # states 16.. : a clue cell whose bit reads good
        for a, (dx, dy) in enumerate(move):
            if c is None: P[:, s, a, down] = 1; continue
            t = min(max(c // L + dx, 0), L - 1) * L + min(max(c % L + dy, 0), L - 1)
            if t in show: k = show.index(t); P[:, s, a, label[t]] = 1.0 - bits[:, k].double(); P[:, s, a, L * L + k] = bits[:, k].double()
            else: P[:, s, a, label[t]] = 1
            if c == home: R[:, s, a] = 0
            if c == leap: R[:, s, a] = torch.where(win, 1.0, -fall).double(); P[:, s, a] = torch.where(win[:, None], P[:, s, a], torch.eye(S, dtype=D)[down])
    out = World(P, R, w, H, N); return clues(g, k, N, H, idle, (good, good), (fall, fall), True) if far and route(out)[2] <= H else out


def luck(g, k=0, N=20, H=6):
    """Repeat before you judge. Three behaviours, one with a known even record. An episode under a behaviour goes well or badly as a whole, by
    chance, and then pays the same at every step, so its many rewards are one piece of evidence. One success is not enough to switch."""
    u = lambda a, b: a + (b - a) * torch.rand(1, generator=g).item(); hi, lo, prior = u(0.75, 0.9), u(0.2, 0.35), u(0.15, 0.25); prior = min(prior, 0.9 * (0.5 - lo) / (hi - lo))
    bits = torch.tensor(list(itertools.product((0, 1), repeat=2))).double(); order = torch.randperm(3, generator=g).tolist(); P, R = torch.zeros(4, 4, 3, 4, dtype=D), torch.zeros(4, 4, 3, dtype=D)
    for a, k in enumerate(order):  # states: start, went well, went badly, the known behaviour
        if k == 2: P[:, 0, a, 3] = 1
        else: p = lo + (hi - lo) * bits[:, k]; P[:, 0, a, 1], P[:, 0, a, 2] = p, 1 - p
    for s in (1, 2, 3): P[:, s, :, s] = 1
    R[:, 1], R[:, 2] = 0.5, -0.5; return World(P, R, (prior ** bits * (1 - prior) ** (1 - bits)).prod(1), H, N)



def practice(g, k=0, N=30, skills=4, kind="plain", odds=3.0, signs=None):
    """Practise before it pays. One skill per episode, H = 1, and what was practised stays practised. The safe choice pays 0. A skill costs 1 per practice; with a
    known chance it is one that leads somewhere, which shows from practice m on (it then costs 0.5), and from practice M on it pays more than the safe choice.
    Otherwise it costs 1 for ever. m, M, the chance and the pay differ per skill and are known; which skills lead somewhere is not.
    linked: a drill that costs little moves two of the skills on by one practice each, though never to M, and shows nothing.
    probe: one episode of a test shows the first skill that leads somewhere, for a cost between one and two practices.
    `signs` puts every m at one number, all else equal, to see what a rule does when the sign comes sooner or later.
    The numbers are drawn again while learning is worth less than one practice to the optimum. That looks at the optimum only.
    A misinformed agent holds odds that are `odds` times too low in even instances, too high in odd ones."""
    u = lambda a, b: a + (b - a) * torch.rand(1, generator=g).item(); show = torch.randint(2, 5, (skills,), generator=g).tolist(); full = [int(torch.randint(m + 1, 6, (1,), generator=g)) if m < 4 else 5 for m in show]
    lead, gain = torch.tensor([u(0.1, 0.3) for _ in range(skills)], dtype=D), [round(u(0.5, 1.5), 6) for _ in range(skills)]; fee = round(u(0.2, 0.4), 6); test = round(u(1, 2), 6)
    if signs: show, full = [signs] * skills, [max(M, signs + 1) for M in full]
    bits = torch.tensor(list(itertools.product((0, 1), repeat=skills))); size = [M + 1 for M in full]; states = list(itertools.product(*map(range, size))); at = {c: i for i, c in enumerate(states)}; order = torch.randperm(skills + 1 + (kind != "plain"), generator=g).tolist()
    S, A = len(states), len(order); P, R = torch.zeros(1, S, A, S, dtype=D), torch.zeros(len(bits), S, A, dtype=D)
    for c, s in at.items():
        for a, what in enumerate(order):
            n = list(c)
            if what < skills: now = c[what] + 1; n[what] = min(now, full[what]); R[:, s, a] = torch.where(bits[:, what] == 1, gain[what] if now >= full[what] else -0.5 if now >= show[what] else -1.0, -1.0).double()
            elif what == skills + 1 and kind == "linked": n[:2] = [max(c[b], min(c[b] + 1, full[b] - 1)) for b in (0, 1)]; R[:, s, a] = -fee
            elif what == skills + 1: R[:, s, a] = -test + 0.001 * torch.where(bits.any(1), bits.argmax(1) + 1, 0).double()
            P[0, s, a, at[tuple(n)]] = 1
    prior = lambda p: (p ** bits * (1 - p) ** (1 - bits)).prod(1); ratio = lead / (1 - lead) * (odds if k % 2 else 1 / odds); w = World(P, R, prior(lead), 1, N, wrong=prior(ratio / (1 + ratio)), start=torch.arange(S))
    w.top = (bits * torch.tensor(gain, dtype=D)).amax(1).to(dev); w.info = dict(show=show, full=full, lead=[round(x, 2) for x in lead.tolist()], gain=[round(x, 2) for x in gain], order=order)  # `top`: the best an episode can ever pay, by hypothesis
    if N > 1 and solve(w, w.w[None], torch.zeros(1, dtype=torch.long, device=dev))[0].item() < 1: return practice(g, k, N, skills, kind, odds, signs)
    return w


MEMBERS = {  # name: (world, its arguments, belief handed to the agent)
    "climb": (climb, {}, "exact"), "clues": (clues, {}, "exact"), "luck": (luck, {}, "exact"), "clues_far": (clues, {"far": True}, "exact"),
    "climb_wrong_prior": (climb, {}, "wrong_prior"), "climb_ensemble": (climb, {}, "ensemble"), "luck_overcount": (luck, {}, "overcount"),
    "practice": (practice, {}, "exact"), "practice_linked": (practice, {"kind": "linked"}, "exact"), "practice_probe": (practice, {"kind": "probe"}, "exact"), "practice_wrong_prior": (practice, {}, "wrong_prior")}


def build(name, draw=0, **change):
    """`draw` picks another set of 8 instances."""
    make, args, belief = MEMBERS[name]; seed = [climb, clues, luck, practice].index(make) * 100 + 1000 * draw
    return [make(torch.Generator().manual_seed(seed + k), k, **{**args, **change}) for k in range(INSTANCES)], belief


def live(w, act, belief, seed, reps):
    """Reward of `act` in every hypothesis, `reps` lives each. Chance comes from numbers fixed in advance, so agents are compared on the same luck."""
    true = torch.arange(w.I, device=dev).repeat(reps); B = len(true); row = torch.arange(B, device=dev); g = torch.Generator(dev).manual_seed(seed); luck_ = torch.rand(B, w.N * w.H, device=dev, dtype=D, generator=g)
    exact = w.w.expand(B, -1).clone(); q = (w.wrong if belief == "wrong_prior" else w.w).expand(B, -1).clone(); E = 10
    count = lambda m: torch.zeros(B, w.I, device=dev, dtype=D).scatter_add(1, m, torch.full_like(m, 1 / E, dtype=D))
    if belief == "ensemble": team = torch.multinomial(exact, E, replacement=True, generator=g); q = count(team)
    o = SimpleNamespace(w=w, mem={}, gen=torch.Generator(dev).manual_seed(seed + 1), history=[]); total = torch.zeros(B, device=dev, dtype=D)
    for t in range(w.N * w.H):
        if t % w.H == 0: s = w.start[s] if t else torch.zeros(B, dtype=torch.long, device=dev)
        o.q, o.s, o.h, o.left, o.t = q, s, t % w.H, w.N - t // w.H, t
        a = act(o) if act is not optimal else optimal(o, exact); r = w.R[true, s, a]
        s2 = (w.P[true, s, a].cumsum(1) < luck_[:, t, None] * (1 - 1e-12)).sum(1); lik = w.P[:, s, a, s2].T * (w.R[:, s, a].T == r[:, None]); total += r; o.history.append((s, a, r, s2))
        exact = exact * lik; exact /= exact.sum(1, keepdim=True)
        if belief == "ensemble":  # ten guesses that all fit the data so far: a guess that is contradicted is replaced by a fresh one
            team = torch.where(lik.gather(1, team) > 0, team, torch.multinomial(exact, E, replacement=True, generator=g)); q = count(team)
        elif belief == "overcount": q = q * lik ** (w.H - 1); q = q / q.sum(1, keepdim=True)  # every reward of the episode taken as separate evidence
        else: q = q * lik; q = q / q.sum(1, keepdim=True)
        s = s2
    return (total * w.w[true]).view(reps, w.I).sum(1).mean().item()


def optimal(o, exact):
    w = o.w
    if "policy" not in w.cache: v, _, w.cache["policy"] = solve(w, w.w[None], torch.zeros(1, dtype=torch.long, device=dev)); w.cache["value"] = v.item()
    return look(w, w.cache["policy"], o.t, exact, o.s)


def score(act, name, seed=1, **change):
    """Percent of the exact optimum, its standard error over instances, and the loss per instance against the optimal policy on the same lives."""
    worlds, belief = build(name, **change) if isinstance(name, str) else name; reps = {4: 1024, 64: 4}.get(worlds[0].I, 1); lost, best = [], []
    for k, w in enumerate(worlds):
        key = ("lived", seed, reps); w.cache.setdefault(key, None)
        if w.cache[key] is None: w.cache[key] = live(w, optimal, "exact", seed + 1000 * k, reps); w.cache.pop("policy")  # large, and not for agents to see
        lost.append(w.cache[key] - live(w, act, belief, seed + 1000 * k, reps)); best.append(w.cache["value"])
    lost, best = torch.tensor(lost), torch.tensor(best); share = 1 - lost.sum() / best.sum()
    return 100 * share.item(), 100 * ((lost - (1 - share) * best).std() / best.mean() / len(best) ** 0.5).item(), lost / best.mean()

