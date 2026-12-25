"""Worlds with a finite set of hypotheses, and their exact Bayes-adaptive optimum.

A world is P[i, s, a, s'] and a deterministic, always observed reward R[i, s, a] for each hypothesis i, a prior w[i], episodes of H steps that
start in state 0 (or, with `start`, in state start[s] if the last one ended in s: what practice has built up stays), and a life of N episodes. The hypothesis is drawn once per life. `solve` walks forward through every (belief, state) that any
policy can reach, merging equal ones, then takes the maximum backwards. Nothing is sampled or approximated. With `leaf`, the plan reaches
only to the end of the current episode (or `ahead` episodes, counting it) and prices the belief it ends with at (episodes left) * leaf(belief)."""
import torch
dev = "cuda"
D = torch.float64


class World:
    def __init__(self, P, R, w, H, N, wrong=None, start=None):
        P, R = P.cpu().double(), R.cpu().double()  # building goes entry by entry; one layer of P serves all hypotheses if they share their moves
        self.w, self.H, self.N = (w / w.sum()).to(dev, D), H, N
        self.wrong = None if wrong is None else (wrong / wrong.sum()).to(dev, D)  # the prior a misinformed agent holds
        self.I, self.S, self.A = R.shape; I, S, A = R.shape
        out = []  # per (s, a): the distinct (next state, reward) pairs and the probability each hypothesis gives them
        for s in range(S):
            for a in range(A):
                for r in torch.unique(R[:, s, a]):
                    hit = P[:, s, a] * (R[:, s, a] == r)[:, None]
                    out += [(s, a, t.item(), hit[:, t]) for t in hit.sum(0).nonzero()[:, 0]]
        K = max(sum(o[0] == s for o in out) for s in range(S)); self.lik = torch.zeros(S, K, I, dtype=D)
        self.act, self.nxt = torch.zeros(S, K, dtype=torch.long), torch.zeros(S, K, dtype=torch.long); at = [0] * S
        for s, a, t, l in out: k = at[s]; at[s] += 1; self.lik[s, k], self.act[s, k], self.nxt[s, k] = l, a, t
        self.lik, self.act, self.nxt, self.P, self.R = self.lik.to(dev), self.act.to(dev), self.nxt.to(dev), P.to(dev).expand(I, -1, -1, -1), R.to(dev); self.start = torch.zeros(S, dtype=torch.long, device=dev) if start is None else start.to(dev)
        g = torch.Generator(dev).manual_seed(0); self.code = torch.randint(-2 ** 40, 2 ** 40, (I + 1,), device=dev, generator=g) * 2 + 1
        self.cache = {}

    def key(self, q, s): return ((q * 1e8 + 0.3183).round().long() * self.code[:-1]).sum(-1) + s * self.code[-1]


CHUNK = 2 ** 23


def step(w, q, s):
    """Everything that can follow from each (belief, state): row it came from, action, chance, next belief, next state."""
    pr = torch.einsum("ni,nki->nk", q, w.lik[s]); n, k = (pr > 1e-13).nonzero(as_tuple=True); p = pr[n, k]; return n, w.act[s[n], k], p, q[n] * w.lik[s[n], k] / p[:, None], w.nxt[s[n], k]


def unique(key):
    """Sorted distinct keys, the position of one example of each, and where every entry went."""
    keys, inv = torch.unique(key, return_inverse=True)
    return keys, torch.full((len(keys),), len(key), device=dev).scatter_reduce(0, inv, torch.arange(len(key), device=dev), "amin"), inv


def solve(w, q, s, t0=0, leaf=None, ahead=1, values=None):
    """Value and best action of each root (belief q[b], state s[b]) at step t0 of the life; and the policy as {step: (keys, actions)}.
    A dict given as `values` is filled with {step: (keys, values)}."""
    end = w.N * w.H if leaf is None else min(w.N, t0 // w.H + ahead) * w.H; layers = []; back = None
    for t in range(t0, end):
        key, first, inv = unique(w.key(q, s)); q, s = q[first], s[first]; back = inv if back is None else back
        if layers: layers[-1][3] = inv
        src, act, p, q2, s2 = [], [], [], [], []
        for rows in torch.arange(len(q), device=dev).split(CHUNK // w.I): src_, act_, p_, q_, s_ = step(w, q[rows], s[rows]); src.append(rows[src_]); act.append(act_); p.append(p_); q2.append(q_); s2.append(s_)
        src, act, p = torch.cat(src), torch.cat(act), torch.cat(p); layers.append([key, torch.einsum("ni,nia->na", q, w.R[:, s].transpose(0, 1)), src * w.A + act, None, p])
        q, s = torch.cat(q2), torch.cat(s2)
        if (t + 1) % w.H == 0: s = w.start[s]
    v = torch.zeros(len(q), device=dev, dtype=D) if leaf is None else (w.N - end // w.H) * leaf(w, q); policy = {}
    for t in reversed(range(t0, end)):
        key, r, at, inv, p = layers[t - t0]; v = v if inv is None else v[inv]
        Q = r.flatten().index_add(0, at, p * v).view_as(r); v, a = Q.max(1); policy[t] = (key, a)
        if values is not None: values[t] = (key, v)
    return v[back], policy[t0][1][back], policy


def look(w, policy, t, q, s):
    """The policy's action. A belief whose rounding fell on the other side of a boundary is not in the table and is solved afresh."""
    keys, a = policy[t]; k = w.key(q, s); i = torch.searchsorted(keys, k).clamp_max(len(keys) - 1); a, miss = a[i], keys[i] != k
    if miss.any(): a[miss] = solve(w, q[miss], s[miss], t)[1]
    return a
