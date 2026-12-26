"""Halves against links with one number a cell, as in halves.py, on bodies made to differ in what decides between them. 200 records of 5,000 acts, M = 1,024. No luck in the pay.
ring        their body; the chance of act 1 is p
jumps w     each act leads to one of w places, each as likely, drawn for each place and act (each record its own body): the luck after one act grows with w
            (first run had one place each: many closed loops and places never seen, no use; mended after it, as was scoring only places where both acts were seen)
hidden H    a ring of 64 places: at place 0 the act sets a mark; it isn't read before place H, from there on it is read and pays 1 an act until place 0. The choice at place 0 is all that counts (chance 50%)
links 8     8 pays that came, then the claim
lost as in halves.py. data: the square of the ratio of the misses of the act difference, halves to links: how many times the data.
Forecast before running: ring p .5 near 150; with p .02 less than a third of that; jumps under 20; hidden 9: links at chance, halves under 10%, links 8 at chance, and at hidden 8 links 8 finds it."""
import math, torch
dev = "cuda"; torch.manual_seed(1); L, K, B, N = 64, 10, 200, 5000; M = 2 ** K; D = torch.float64
def solve(c, r, C, form):
    def mean(k, y): z = torch.zeros(B, C, device=dev, dtype=D); n = z.clone(); z.scatter_add_(1, k, y); n.scatter_add_(1, k, torch.ones_like(y)); return z / n.clamp(min=1)
    if form == "halves":
        Q = mean(c, r); m = 1
        while m < M: Q = Q + mean(c[:, :N - m], Q.gather(1, c[:, m:])); m *= 2
        return Q
    if form == "sums": R = torch.cat([torch.zeros(B, 1, device=dev, dtype=D), r.cumsum(1)], 1); return mean(c[:, :N - M + 1], R[:, M:] - R[:, :N - M + 1])
    n = int(form.split()[1]); R = torch.cat([torch.zeros(B, 1, device=dev, dtype=D), r.cumsum(1)], 1); Q = torch.zeros(B, C, device=dev, dtype=D); y = R[:, n:N] - R[:, :N - n]
    for _ in range(M // n): Q = mean(c[:, :N - n], y + Q.gather(1, c[:, n:]))
    return Q
def report(name, c, r, C, A, at=None):
    miss = {}; out = []; n = torch.zeros(B, C, device=dev, dtype=D).scatter_add_(1, c[:, :N - M], torch.ones(B, N - M, device=dev, dtype=D)); ok = (n[:, 1::2] > 0) & (n[:, 0::2] > 0); ok = ok[:, at:at + 1] if at is not None else ok; A = A.expand(B, -1)
    for f in ("halves", "links 1", "links 8", "sums"):
        Q = solve(c, r, C, f); d = Q[:, 1::2] - Q[:, 0::2]
        if at is not None: d = d[:, at:at + 1]
        miss[f] = (d - A)[ok].pow(2).mean().sqrt().item(); out.append(f"{f}: off {miss[f]:.3f} lost {50 * (1 - (torch.where(d > 0, A, -A)[ok].sum() / A[ok].abs().sum()).item()):.1f}%")
    print(f"{name:14s} spread {A[ok].pow(2).mean().sqrt().item():.3f}, seen {ok.double().mean().item():.2f} | " + " | ".join(out) + f" | data x{(miss['halves'] / miss['links 1']) ** 2:.0f}", flush=True)
x = torch.arange(L, device=dev); th = 2 * math.pi * x / L; pay = torch.stack([torch.sin(th) + .5 * torch.cos(3 * th), torch.sin(th) + .5 * torch.cos(3 * th) + .3 * torch.cos(2 * th)], 1).to(D)
for body, w in (("ring", 1), ("jumps", 2), ("jumps", 4), ("jumps", 16)):
    for p in (.5, .1, .02):
        nx = torch.stack([(x + 1) % L, (x + 3) % L], 1).reshape(1, -1, 1).expand(B, -1, -1) if body == "ring" else torch.randint(0, L, (B, 2 * L, w), device=dev); py = pay.reshape(1, -1).expand(B, -1)
        T = torch.zeros(B, 2 * L, device=dev, dtype=D)
        for _ in range(M): T = py + ((1 - p) * T[:, 0::2] + p * T[:, 1::2]).gather(1, nx.reshape(B, -1)).reshape(B, 2 * L, w).mean(-1)
        a = (torch.rand(B, N, device=dev) < p).long(); c = torch.zeros(B, N, dtype=torch.long, device=dev); s = torch.randint(0, L, (B,), device=dev)
        for t in range(N): c[:, t] = 2 * s + a[:, t]; s = nx[torch.arange(B, device=dev), c[:, t], torch.randint(0, w, (B,), device=dev)]
        report(f"{body} {w} p {p}", c, py.gather(1, c), 2 * L, T[:, 1::2] - T[:, 0::2])
for H in (2, 8, 9, 17, 33):
    t0 = torch.randint(0, L, (B, 1), device=dev); t = t0 + torch.arange(N, device=dev); s = t % L; a = torch.randint(0, 2, (B, N), device=dev); lap = t // L
    marks = torch.randint(0, 2, (B, N // L + 3), device=dev); marks.scatter_(1, lap, torch.where(s == 0, a, marks.gather(1, lap)))   # an unseen start keeps its own mark
    marks0 = marks; first = (s == 0); lapmark = torch.zeros_like(marks0).scatter_reduce_(1, lap, a * first, "amax"); lapmark[:, 0] = torch.where(t0[:, 0] == 0, lapmark[:, 0], marks0[:, 0]); f = lapmark.gather(1, lap); shown = (s >= H).long() * f
    report(f"hidden {H}", 2 * (2 * s + shown) + a, ((s >= H) * f).to(D), 4 * L, torch.full((1, 1), float(L - H), device=dev, dtype=D), at=0)
