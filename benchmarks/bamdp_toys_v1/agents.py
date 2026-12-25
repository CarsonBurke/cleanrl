"""Existing agents, each written as one function of (belief, state, time). None has a constant tuned on this suite."""
import torch, torch.nn.functional as F
from solver import World, solve, unique, dev, D


def distinct(f):
    """Plan once per distinct (belief, state)."""
    def act(o):
        _, first, inv = unique(o.w.key(o.q, o.s)); return f(o, o.q[first], o.s[first])[inv]
    return act


def best_response(w, P, R, h=0):
    """Best policy [B, H, S] of each MDP in a batch, from step h of the episode on."""
    v = torch.zeros(R.shape[:2], device=dev, dtype=D); pi = [torch.zeros(R.shape[:2], dtype=torch.long, device=dev)] * w.H
    for t in reversed(range(h, w.H)): v, pi[t] = (R + (P * v[:, None, None]).sum(-1) if P.dim() == 4 else R + v @ P).max(-1)
    return torch.stack(pi, 1)


def facts(w):
    """Things that follow from the world model alone: what each hypothesis would do, and what that earns if another one is true."""
    if "J" in w.cache: return w.cache
    c = w.cache; pi = best_response(w, w.P, w.R); J, seen = follow(w, pi[None].expand(1, -1, -1, -1), torch.zeros(1, dtype=torch.long, device=dev), 0); J = J[0]
    O = w.lik.permute(2, 0, 1).clamp_min(1e-9); k = torch.zeros(w.I, w.I, w.S, w.A, device=dev, dtype=D)  # evidence for i against j from one try of (s, a)
    for a in range(w.A): use = (w.act == a) & (w.lik.sum(-1) > 0); k[..., a] = torch.einsum("isk,ijsk->ijs", w.lik.permute(2, 0, 1) * use, O.log()[:, None] - O.log()[None])
    _, keep, _ = unique(((J.T * 1e8).round().long() * w.code[:w.I]).sum(1)); c.update(pi=pi, J=J, regret=(J.diagonal()[:, None] - J).clamp_min(0), kl=k.clamp(0, 20), tell=1 - torch.exp(-k.clamp(0, 20)), few=pi[keep]); return c


def follow(w, pi, s, h):
    """Return [B, I, K] and visits [B, I, K, S, A] of policies pi [B, K, H, S] in every hypothesis, from state s at step h."""
    B, K = pi.shape[:2]; d = F.one_hot(s, w.S).to(D)[:, None, None].expand(B, w.I, K, w.S); v = 0
    for t in range(h, w.H): da = d[..., None] * F.one_hot(pi[:, :, t], w.A).to(D)[:, None]; v = v + da; d = torch.einsum("biksa,isat->bikt", da, w.P)
    return torch.einsum("biksa,isa->bik", v, w.R), v


def average(w, q, extra=0.0, h=0):
    """Plan in the average world, as if each step were drawn afresh."""
    P, R = torch.einsum("bi,isat->bsat", q, w.P), torch.einsum("bi,isa->bsa", q, w.R) + extra; v = torch.zeros(len(q), w.S, device=dev, dtype=D)
    for t in reversed(range(h, w.H)): v, a = (R + torch.einsum("bsat,bt->bsa", P, v)).max(-1)
    return a


@distinct
def greedy(o, q, s): return average(o.w, q, h=o.h)[torch.arange(len(s), device=dev), s]


def bonus(scale, relevant=True):
    """Reward plus a price on evidence: weighted by what confusing two hypotheses costs, or plain curiosity."""
    @distinct
    def act(o, q, s):
        c = facts(o.w); X = c["tell"] * (c["regret"][..., None, None] if relevant else 1.0)
        return average(o.w, q, scale * o.left * torch.einsum("bi,ijsa,bj->bsa", q, X, q), o.h)[torch.arange(len(s), device=dev), s]
    return act


def thompson(o):
    if o.h == 0: o.mem["i"] = torch.multinomial(o.q, 1, generator=o.gen)[:, 0]
    return facts(o.w)["pi"][o.mem["i"], o.h, o.s]


def optimist(o):
    """Believe the most promising hypothesis that is at least a tenth as likely as the likeliest."""
    c = facts(o.w); i = torch.where(o.q >= 0.1 * o.q.amax(1, keepdim=True), c["J"].diagonal()[None], -torch.inf).argmax(1); return c["pi"][i, o.h, o.s]


def planned(o, whole, leaf=None, episodes=1):
    """Plan exactly over beliefs, once at the start of the life or episode, then read the plan off. A belief the plan did not foresee is planned afresh."""
    if o.t == 0 or (o.h == 0 and not whole): _, first, _ = unique(o.w.key(o.q, o.s)); o.mem["plan"] = solve(o.w, o.q[first], o.s[first], o.t, leaf, episodes)[2]
    keys, a = o.mem["plan"][o.t]; k = o.w.key(o.q, o.s); i = torch.searchsorted(keys, k).clamp_max(len(keys) - 1); a, miss = a[i], keys[i] != k
    if miss.any(): _, first, inv = unique(k[miss]); a[miss] = solve(o.w, o.q[miss][first], o.s[miss][first], o.t, leaf, episodes)[1][inv]
    return a


def ahead(leaf, episodes=1):
    """Exact belief planning to the end of this episode, or `episodes` of them; what follows is priced by `leaf`. Planned afresh every episode."""
    return lambda o: planned(o, False, leaf, episodes)


def perfect_planner(o):
    """Plans the whole life exactly, but from the belief it is handed: whatever it loses is the belief's fault, not the planner's."""
    return planned(o, True)


none = lambda w, q: torch.zeros(len(q), device=dev, dtype=D)
settle = lambda w, q: (q @ facts(w)["J"]).amax(1)
draw = lambda w, q: ((q @ facts(w)["J"]) * q).sum(1)


@distinct
def aim(o, q, s):
    """Value whole behaviours: do one for m episodes, then settle on the best under the belief expected by then. Candidates: what each
    hypothesis would do, and for the 16 likeliest hypotheses the policy that best tells it from those it is costly to confuse it with."""
    w, c, n = o.w, facts(o.w), o.left; out = []; f = lambda x: x.float()
    if "kl32" not in c: c["kl32"] = f(c["kl"]); c["info"] = f(c["regret"][..., None, None] * c["tell"])
    for q_, s_ in zip(q.split(16), s.split(16)):
        B = len(q_); i = q_.topk(min(16, w.I), 1).indices; info = torch.einsum("bj,bkjsa->bksa", f(q_), c["info"][i]).flatten(0, 1).to(D); own = best_response(w, w.P[i.flatten()], w.R[i.flatten()] + n * info).view(B, -1, w.H, w.S)
        pi = torch.cat([c["few"].expand(B, -1, -1, -1), own], 1); J1, v1 = follow(w, pi, s_, o.h); J, v = follow(w, pi, torch.zeros_like(s_), 0); val = None
        E1, E = (torch.einsum("biksa,ijsa->bikj", f(x), c["kl32"]) for x in (v1, v)); J1, J, lq = f(J1), f(J), f(q_).clamp_min(1e-30).log()[:, None, None]
        for m in (1, 2, 4, 8, 16):
            if m > n: break
            after = J.gather(2, (torch.softmax(lq - E1 - (m - 1) * E, -1) @ J[:, None]).argmax(-1)); x = torch.einsum("bi,bik->bk", f(q_), J1 + (m - 1) * J + (n - m) * after); val = x if val is None else torch.maximum(val, x)
        out.append(pi[torch.arange(B, device=dev), val.argmax(1), o.h, s_])
    return torch.cat(out)


import toys
ALL = {"optimal": toys.optimal, "perfect_planner": perfect_planner, "greedy": greedy, "thompson": thompson, "optimist": optimist, "curiosity": bonus(1.0, False), "priced_evidence": bonus(1.0), "one_episode": ahead(none), "one_ep_settle": ahead(settle), "one_ep_draw": ahead(draw), "aim": aim}


@distinct
def priced_to_ceiling(o, q, s):
    """priced_evidence with its price scaled down so that all of it, summed along its own plan, is at most what knowing the world could add later."""
    w, c, n, row = o.w, facts(o.w), o.left, torch.arange(len(s), device=dev); x = n * torch.einsum("bi,ijsa,bj->bsa", q, c["tell"] * c["regret"][..., None, None], q); P, R = torch.einsum("bi,isat->bsat", q, w.P), torch.einsum("bi,isa->bsa", q, w.R)
    v = got = torch.zeros(len(q), w.S, device=dev, dtype=D)
    for _ in range(o.h, w.H): a = (R + x + torch.einsum("bsat,bt->bsa", P, v)).argmax(-1, keepdim=True); v, got = ((y + torch.einsum("bsat,bt->bsa", P, z)).gather(2, a)[..., 0] for y, z in ((R + x, v), (x, got)))
    ceiling = (n - 1) * (q @ c["J"].diagonal() - (q @ c["J"]).amax(1)); return average(w, q, x * (ceiling / got[row, s].clamp_min(1e-12)).clamp(max=1)[:, None, None], o.h)[row, s]


# Written after the first scores were seen, so to be judged on instances those scores do not cover (draw=2 or later). Left out of the default table.
# Criterion set before draw=2 was run: one rule avoids both known failures if climb >= 85, clues_far >= 85 and luck >= 80 on fresh instances.
LATER = {"one_ep_either": ahead(lambda w, q: torch.maximum(settle(w, q), draw(w, q))), "two_ep_settle": ahead(settle, 2), "two_ep_draw": ahead(draw, 2), "three_ep_settle": ahead(settle, 3), "priced_to_ceiling": priced_to_ceiling}
