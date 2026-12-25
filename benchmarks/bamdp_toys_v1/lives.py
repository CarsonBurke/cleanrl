"""Why an agent loses: `lives.py AGENT MEMBER [draw]`. The loss of every single decision against the exact optimum (they add up to the whole loss), by episode,
and the costliest life of the first two instances next to the optimal life in the same world."""
import sys
import torch, torch.nn.functional as F
import agents, toys
from solver import solve, dev, D
from toys import route
torch.cuda.set_per_process_memory_fraction(0.25)
name, member, draw = sys.argv[1], sys.argv[2], int((sys.argv + ["0"])[3]); agent = {**agents.ALL, **agents.LATER}[name]


def find(table, w, q, s):
    keys, x = table; k = w.key(q, s); i = torch.searchsorted(keys, k).clamp_max(len(keys) - 1); assert (keys[i] == k).float().mean() > 0.99; return x[i]


def after(w, values, t, q, s, a):
    """Optimal value of taking `a` now and acting optimally from then on."""
    out = (q * w.R[:, s, a].T).sum(1)
    if t + 1 == w.N * w.H: return out
    for k in range(w.lik.shape[1]):
        p = (q * w.lik[s, k]).sum(1); ok = (w.act[s, k] == a) & (p > 1e-13)
        if ok.any(): q2 = q[ok] * w.lik[s[ok], k] / p[ok, None]; out[ok] += p[ok] * find(values[t + 1], w, q2, w.nxt[s[ok], k] if (t + 1) % w.H else torch.zeros_like(s[ok]))
    return out


def lives(w, act, values):
    """States [life, step], loss of each decision, and the belief before each step."""
    keep = []; toys.live(w, lambda o: (lambda a: keep.append((o.q.clone(), o.s.clone(), a.clone())) or a)(act(o)), "exact", 1, 1); loss = torch.stack([find(values[t], w, q, s) - after(w, values, t, q, s, a) for t, (q, s, a) in enumerate(keep)], 1)
    return torch.stack([x[1] for x in keep], 1), loss, [x[0] for x in keep]


def price(w, q, s, t):
    """What priced_evidence promises itself at one belief: the evidence price summed along its own plan for this episode; the price of telling every
    pair apart exactly once; and the most that knowing the world could add to all later episodes. The last is a true ceiling."""
    c = agents.facts(w); n = w.N - t // w.H; h = t % w.H; q = q[None]; x = n * torch.einsum("bi,ijsa,bj->bsa", q, c["tell"] * c["regret"][..., None, None], q); P = torch.einsum("bi,isat->bsat", q, w.P)[0]; R = (q @ w.R.flatten(1)).view(w.S, w.A); v = got = torch.zeros(w.S, device=dev, dtype=D)
    for _ in range(h, w.H): a = (R + x[0] + P @ v).argmax(-1, keepdim=True); v, got = ((y + P @ z).gather(1, a)[:, 0] for y, z in ((R + x[0], v), (x[0], got)))
    J = c["J"]; return got[s].item(), n * (q @ c["regret"] @ q.T).item(), n * ((q[0] * J.diagonal()).sum() - (q @ J).max()).item()


def later(w, q):
    """What the episodes after the first are worth if nothing more is learned in the first, by the two end-of-episode prices and in truth."""
    n = w.N - 1; q = q[None]; return n * agents.draw(w, q).item(), n * agents.settle(w, q).item(), solve(w, q, torch.zeros(1, dtype=torch.long, device=dev), w.H)[0].item()


lost = best = 0; print(f"{name} on {member}, draw {draw}")
for k, w in enumerate(toys.build(member, draw)[0]):
    values = {}; v, _, policy = solve(w, w.w[None], torch.zeros(1, dtype=torch.long, device=dev), values=values); top = v.item(); st, loss, qs = lives(w, agent, values); so, _, _ = lives(w, lambda o: find(policy[o.t], w, o.q, o.s), values)
    seen = lambda x: (F.one_hot(x, w.S).amax(1)[:, 1:].sum(1) * w.w).sum().item(); new = lambda x: [round(((F.one_hot(x[:, :(e + 1) * w.H], w.S).amax(1).sum(1) - 1) * w.w).sum().item(), 1) for e in range(w.N)]; by = (w.w[:, None] * loss).sum(0).view(w.N, w.H).sum(1); lost += by.sum().item(); best += top
    print(f"{k}: optimum {top:.2f}, lost {by.sum():.2f} ({100 - 100 * by.sum() / top:.0f}%); by episode {' '.join(f'{x:.2f}' for x in by.tolist())}\n   states seen by the end of each episode: agent {new(st)} optimum {new(so)}" + (f"\n   steps to see 1, 2, 3 relevant clues {route(w)}, an episode has {w.H}" if member == "clues" else ""), flush=True)
    if k < 2:
        i = (w.w * loss.sum(1)).argmax().item(); show = lambda x: " | ".join(" ".join(f"{y}" for y in x[i, e * w.H:(e + 1) * w.H].tolist()) for e in range(w.N)); r = w.R[i, :, 0].tolist()
        print(f"   costliest world {i}, probability {w.w[i]:.4f}, loss by episode {' '.join(f'{x:.2f}' for x in loss[i].view(w.N, w.H).sum(1).tolist())}\n      agent   {show(st)}\n      optimum {show(so)}" + (f"\n      pay of the states {' '.join(f'{x:.2f}' for x in r)}" if member.startswith("climb") else f"\n      bits {[(i >> 5 - b) & 1 for b in range(6)]}, the first three matter"))
        if name == "priced_evidence": print("      first episode of that life, price along the plan / each pair once / ceiling: " + " | ".join("{:.1f} / {:.1f} / {:.1f}".format(*price(w, qs[t][i], st[i, t], t)) for t in range(w.H)))
        if name.startswith("one_ep"): print("      first episode of that life, all later episodes as valued by draw / settle / the optimum: " + " | ".join("{:.1f} / {:.1f} / {:.1f}".format(*later(w, qs[t][i])) for t in range(w.H)))
print(f"all: {100 - 100 * lost / best:.1f}%")
