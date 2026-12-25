"""What one decision at the start of life costs, by rule: the number of (belief and state, action) pairs that have to be looked at, equal beliefs merged. The mean of the first four
instances of draw 4. `whole life` is also what the scales, the blocks and the full campaigns need. Settling costs one look per fixed behaviour at each belief where a plan may settle, and is counted."""
import torch
import agents, toys
from rules import Table, dev
torch.cuda.set_per_process_memory_fraction(0.3)


def spread(x, e, M, act=None):
    """Where the marked nodes [node, column] of episode e lead, and the pairs looked at: every action, or action act[h][node, column]."""
    H, A, work = x.w.H, x.w.A, 0
    for t in range(e * H, (e + 1) * H):
        _, r, at, inv, p, _ = x.lay[t]; work += int(M.sum()) * (A if act is None else 1); src, a = at // A, at % A; out = torch.zeros(len(x.lay[t + 1][1]) if t + 1 < len(x.lay) else int(inv.max()) + 1, M.shape[1], dtype=torch.int8, device=dev)
        for c in range(0, M.shape[1], 16):
            go = M[src, c:c + 16] & ((act[t % H][src, c:c + 16] == a[:, None]) if act is not None else True); out[:, c:c + 16].index_reduce_(0, inv, go.to(torch.int8), "amax")
        M = out.bool()
    return M, work


for m in ("climb", "clues_far", "luck", "practice", "practice_linked", "practice_probe"):
    total = {}
    for w in toys.build(m, 4)[0][:4]:
        z = torch.zeros(1, dtype=torch.long, device=dev); x = Table(w, w.w[None], z, 0, w.N); N, H = w.N, w.H; plain = hasattr(w, "top"); pi = None if plain else torch.unique(agents.facts(w)["pi"].flatten(1), dim=0).view(-1, H, w.S); n = w.A if plain else len(pi)
        fixed = lambda e: [(torch.arange(n, device=dev) if plain else pi[:, h][:, x.lay[e * H + h][5]].T).expand(len(x.lay[e * H + h][5]), -1) for h in range(H)]
        size = lambda e: len(x.at[e]["key"]); add = lambda k, v: total.__setitem__(k, total.get(k, 0) + v / 4); root = torch.ones(1, 1, dtype=torch.bool, device=dev)
        add("whole life", sum(len(y[1]) * w.A for y in x.lay))
        for d in (1, 2, 3):
            M, work = root, 0
            for e in range(d): M, c = spread(x, e, M); work += c
            add(f"{d} episodes", work + int(M.sum()) * n)
        for J in (1, 2):
            zero = lambda e, k: torch.zeros(size(e), k, dtype=torch.bool, device=dev); X = [zero(0, 1) for _ in range(J)] + [root]; Y = [zero(0, n) for _ in range(J + 1)]; work = 0
            for e in range(N):
                nX, nY = [zero(e + 1, 1) for _ in range(J + 1)], [zero(e + 1, n) for _ in range(J + 1)]
                for j in range(J, 0, -1): X[j - 1] |= X[j] | Y[j].any(1, keepdim=True)
                work += int(X[0].sum()) * n
                for j in range(1, J + 1): F, c = spread(x, e, X[j]); nX[j - 1] |= F; work += c; F, c = spread(x, e, X[j] | Y[j], fixed(e)); nY[j] |= F; work += c
                X, Y = nX, nY
            add(f"runs{J}", work)
        w.cache.clear(); torch.cuda.empty_cache()
    print(f"{m}: " + "  ".join(f"{k} {v:,.0f}" for k, v in total.items()), flush=True)
