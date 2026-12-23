"""Can a learner foresee how it will change its mind? Reads the life saved by live.py.
Everything about one state is compared after subtracting the mean over its 8 candidate actions: only that part decides behaviour.
At moment T the forecaster has trained only on changes already finished by T; it is scored on states it never saw, from T to T+AHEAD."""
import sys, torch, torch.nn.functional as F
torch.manual_seed(1); torch.set_float32_matmul_precision("high")
dev = "cuda"; AHEAD = int(sys.argv[2]) if len(sys.argv) > 2 else 8
BACK = [0, 1, 2, 4, 8]; N, C = 4096, 8
L = torch.load(sys.argv[1]); P = [p.to(dev).float() for p in L["critics"]]; S, U = L["S"].to(dev), L["U"].to(dev)
print("score by update:", " ".join(f"{u//1000}k:{s:.0f}" for u, s in L["scores"][::2]))


@torch.no_grad()
def opinions(ids, noise):
    """[snapshot, learner, state, candidate] = mean of the learner's two critics."""
    s, a = S[ids], U[ids]
    c = torch.cat([a[:, None], (a[:, None] + .3 * noise[:, 1:4]).clamp(-1, 1), noise[:, 4:].clamp(-1, 1)], 1)
    x = torch.cat([s[:, None].expand(-1, C, -1), c], -1).view(1, -1, S.shape[1] + 6).expand(4, -1, -1); out = []
    for k in range(P[0].shape[0]):
        h = x
        for i in range(0, len(P), 2):
            h = torch.baddbmm(P[i + 1][k], h, P[i][k])
            if i < len(P) - 2: h = F.relu(h)
        out.append(h.view(2, 2, len(ids), C).mean(1))
    return torch.stack(out), torch.cat([s[:, None].expand(-1, C, -1), c], -1)


def table(Q, x, t, who, use):
    """inputs seen at snapshot t (own opinions now and earlier), in units of today's spread."""
    A = Q - Q.mean(-1, keepdim=True); unit = A[t, who].std()
    past = torch.stack([A[t, who]] + [A[t, who] - A[t - b, who] for b in BACK[1:]], -1) / unit
    lvl = torch.stack([(Q[t, who] - Q[t - b, who]).mean(-1, keepdim=True).expand(-1, C) for b in BACK[1:]], -1) / unit
    parts = dict(past=torch.cat([past, lvl], -1), place=x)
    return torch.cat([parts[u] for u in use], -1), unit, A


def fit(X, Y, steps=1500):
    mu, sd = X.mean((0, 1)), X.std((0, 1)) + 1e-6; w = X.shape[-1]
    net = torch.nn.Sequential(torch.nn.Linear(w, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 2)).to(dev)
    torch.nn.init.zeros_(net[-1].weight); torch.nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, fused=True, weight_decay=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    def f(Z):
        o = net((Z - mu) / sd); m = o[..., 0]; return m - m.mean(-1, keepdim=True), o[..., 1]
    for _ in range(steps):
        i = torch.randint(len(X), (512,), device=dev); m, lv = f(X[i])
        loss = ((Y[i] - m) ** 2 * torch.exp(-lv) + lv).mean() + ((Y[i] - m) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return f


rank = lambda v: v.flatten().argsort().argsort().float()
corr = lambda a, b: torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
print(f"looking {AHEAD}k updates ahead | explained = share of the coming change foreseen (0 none, 1 all; negative = worse than expecting no change)")
for T in (40, 60, 80, 100 - AHEAD):
    t = T - 1; seen = L["sizes"][t]                      # only states met by now
    ids = torch.randperm(seen, device=dev)[:2 * N]; Q, x = opinions(ids, torch.randn(2 * N, C, 6, device=dev).mul(.6))
    tr, te = slice(0, N), slice(N, None); A = Q - Q.mean(-1, keepdim=True)
    d = [(A[t + AHEAD, w, te] - A[t, w, te]) for w in (0, 1)]
    print(f"\nT={T}k  change size / today's spread {d[0].std()/A[t,0,te].std():.2f} | two learners' changes agree {corr(d[0], d[1]):+.2f} | their opinions agree {corr(A[t,0,te], A[t,1,te]):.2f}")
    later, best = A[t + AHEAD, 0, te], A[t + AHEAD, 0, te].amax(-1)
    lost = lambda choice, judge: ((judge.amax(-1) - judge.gather(-1, choice[:, None])[:, 0]).mean() / judge.std()).item()
    other = A[t + AHEAD, 1, te]
    print(f"   {'today, unchanged':26s} explained  0.00 | regret by later self {lost(A[t,0,te].argmax(-1), later):.3f}, by later twin {lost(A[t,0,te].argmax(-1), other):.3f}")
    for name, use in (("own past opinions", ["past"]), ("place only", ["place"]), ("both", ["past", "place"])):
        Xs, Ys = [], []
        for u in range(max(8, t - AHEAD - 24), t - AHEAD + 1, 2):
            for w in (0, 1):
                X, unit, _ = table(Q[:, :, tr], x[tr], u, w, use); Xs.append(X); Ys.append((A[u + AHEAD, w, tr] - A[u, w, tr]) / unit)
        f = fit(torch.cat(Xs), torch.cat(Ys))
        with torch.no_grad():
            X, _, _ = table(Q[:, :, te], x[te], t, 0, use); unit = A[t, 0, te].std(); m, lv = f(X); m = m * unit
        now = A[t, 0, te]; err = d[0] - m; new = now + m
        ex = 1 - (err ** 2).mean() / (d[0] ** 2).mean(); tw = 1 - ((other - new) ** 2).mean() / ((other - now) ** 2).mean()
        print(f"   {name:26s} explained {ex:+.2f} | regret by later self {lost(new.argmax(-1), later):.3f}, by later twin {lost(new.argmax(-1), other):.3f}"
              f" | closer to later twin {tw:+.2f} | knows when it is unsure {corr(rank(lv), rank(err.abs())):+.2f}")
