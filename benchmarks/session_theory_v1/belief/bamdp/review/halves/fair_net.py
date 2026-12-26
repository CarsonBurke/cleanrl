"""Halves against single links with a network, one thing changed at a time. /var/tmp/far/halves.py and halves16.py change three at once: the cut, the unit of the claim (mean, or total / M) and which lengths are drawn (11 or 17 powers of two, log-uniform, uniform).
Here cut x unit x lengths, all eight, both cuts at all lengths 1..M (halves of an odd length: the longer part first). Body, record, network, updates and loss as there; 4 first weights each.
lost: share of the acts chosen wrongly, weighted by what the choice is worth (50% is chance). level: miss of the mean pay an act; beside it what the claim 0 would miss, as the mean pay of this body is 0.
Forecast before running: in the same unit and lengths halves are no worse than links at M = 1024 (halves lost less as means, within 5 points as totals), and at 65,536 halves are better as means; the unit makes more of a difference than the cut."""
import math, torch
dev = "cuda"; torch.manual_seed(1); L, E, U = 64, 4, 20000
x = torch.arange(L, device=dev); th = 2 * math.pi * x / L
pay = torch.stack([torch.sin(th) + .5 * torch.cos(3 * th), torch.sin(th) + .5 * torch.cos(3 * th) + .3 * torch.cos(2 * th)], 1).double(); nxt = torch.stack([(x + 1) % L, (x + 3) % L], 1)
def net():
    W = []
    for i, o in ((9, 256), (256, 256), (256, 1)): W += [((torch.rand(E, i, o, device=dev) * 2 - 1) / math.sqrt(i)).requires_grad_(), ((torch.rand(E, 1, o, device=dev) * 2 - 1) / math.sqrt(i)).requires_grad_()]
    return W
def run(W, k): h = torch.nn.functional.silu(torch.baddbmm(W[1], k, W[0])); h = torch.nn.functional.silu(torch.baddbmm(W[3], h, W[2])); return torch.baddbmm(W[5], h, W[4]).squeeze(-1)
for K in (10, 16):
    M = 2 ** K; N = 200000 + 3 * M; T = torch.zeros(L, 2, device=dev, dtype=torch.float64); tr = {}; show = (16, 128, M) if K == 10 else (16, 1024, M)
    for m in range(1, M + 1):
        T = pay + T.mean(1)[nxt]
        if m in show: tr[m] = T.clone()
    a = torch.randint(0, 2, (N,), device=dev); s = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), (1 + 2 * a[:-1]).cumsum(0)]) % L; r = pay[s, a].float(); t = 2 * math.pi * s / L
    base = lambda t, a: torch.stack([t.sin(), t.cos(), (2 * t).sin(), (2 * t).cos(), (3 * t).sin(), (3 * t).cos(), a.float() * 2 - 1], -1)
    B = base(t, a); key = lambda b, m: torch.cat([b, (m.log2() / (K / 2) - 1)[..., None], (m / M * 2 - 1)[..., None]], -1)
    print(f"M {M}; level the claim 0 would miss: " + ", ".join(f"{m}: {tr[m].pow(2).mean().sqrt().item() / m:.6f}" for m in show), flush=True)
    for unit in ("mean", "total"):
        for lengths in ("log", "even"):
            for cut in ("halves", "links"):
                torch.manual_seed(7); f = net(); g = [w.detach().clone() for w in f]; opt = torch.optim.Adam(f, 1e-3, fused=True); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, U, 1e-5)
                for u in range(U):
                    i = torch.randint(0, N - M, (E, 2048), device=dev)
                    with torch.no_grad():
                        m = (2 ** (torch.rand(E, 2048, device=dev) * K)).round().clamp(1, M) if lengths == "log" else torch.randint(1, M + 1, (E, 2048), device=dev).float()
                        h = torch.ceil(m / 2) if cut == "halves" else torch.ones_like(m); l = (m - h).clamp(min=1); sc = (h, l) if unit == "mean" else (M, M)
                        first = torch.where(h == 1, r[i], sc[0] * run(g, key(B[i], h))) if cut == "halves" else r[i]
                        y = first + sc[1] * run(g, key(B[i + h.long()], l)); y = torch.where(m == 1, r[i], y) / (m if unit == "mean" else M)
                    loss = ((run(f, key(B[i], m)) - y) ** 2).mean(1).sum(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
                    with torch.no_grad(): torch._foreach_lerp_(g, f, .01)
                out = []
                with torch.no_grad():
                    for m in show:
                        q = torch.stack([run(f, key(base(th, torch.full_like(x, b)), torch.full((L,), float(m), device=dev)).expand(E, L, 9).contiguous()) for b in (0, 1)], -1).double() * (m if unit == "mean" else M); A = tr[m][:, 1] - tr[m][:, 0]; d = q[..., 1] - q[..., 0]
                        lost = 50 * (1 - (torch.where(d > 0, A, -A).sum(1) / A.abs().sum())); out.append(f"{m}: lost {lost.mean().item():4.1f}% ({' '.join(f'{v:.0f}' for v in lost.tolist())}) level {(q - tr[m]).pow(2).mean().sqrt().item() / m:.5f}")
                print(f"  {unit:5s} lengths {lengths:4s} {cut:6s} | " + " | ".join(out), flush=True)
