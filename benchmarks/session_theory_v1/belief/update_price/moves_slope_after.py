# Does the belief take back, on later lived rows, what each write said about acts? No simulator in the statistic. After /var/tmp/oab/bodyproof/slope/AstraSlopeAfter.md, eqs (1), (3); that note is under review.
# "raw, held" of moves_matern.py at 10,000 rows (index, lengths, amplitude a, rounding frozen), then every later row of the next 10 episodes is written, repeats within 1e-5 spreads left out.
# Write i moves the belief's own act slope at its own place by u_i. Running query: A = sum_i u_i . d_a f(z_i). W = sum |u_i|^2 is what the belief says A is, less what it said before each write.
# Later row j moves the belief's estimate of A by b_j eps_j, eps_j its miss over its foretold spread. T = sum b eps, Q = sum b^2. If the belief is right T averages 0 with variance Q, whatever chose the rows.
# Implied multiplier = 1 + T / W: 1 = as written, 1/2 = a full step has taught nothing. V = what is left unknown of A at the end. By the belief's own law, were the true multiplier 1/2, T would average
# about -W/2 Q/(Q + V) (writes' own cross terms ignored). Blind, set beforehand: that is under 2 sqrt(Q). Then T near 0 is no agreement. Outputs pooled by plain sums in units of the spreads.
# Index over 1: d_a is the derivative. Index 1 or under: none exists in mean square, so the difference between acts .05 above and below (inside [-1, 1]) over their distance.
# same / past: T split into rows of the write's own episode and rows of later ones. Check only, from the simulator's saved slopes: sum u . (true - said before) / sum |u|^2 over the same writes, where measured.
#   moves_slope_after.py kept|varied LIFE
import sys, math
F = "benchmarks/session_theory_v1/belief/update_price/"; EPISODES, GROUP = 10, 400
# --- the reads
def reads(Matern, gap2, seen, z, l, v, up, down, apart):
    """prior covariance (over a) of every seen row's value with the 6 act slopes at each z: seen x (z, 6); all already over l"""
    if v > 1: r = v / (v - 1); g = -r * Matern.apply(gap2(seen, z) * r, v - 1); return (g[:, :, None] * (z[None, :, 17:] - seen[:, None, 17:]) / l[17:]).flatten(1)
    flat = lambda q: q.reshape(-1, 23); return (Matern.apply(gap2(seen, flat(up)), v) - Matern.apply(gap2(seen, flat(down)), v)) / apart.flatten()
def own(Matern, gap2, torch, z, l, v, up, down, apart, u, size=3000):
    """prior variance (over a) of sum_i u_i . slope at z_i"""
    total = 0.
    if v > 1:
        r = v / (v - 1); p = torch.zeros_like(z); p[:, 17:] = u / l[17:]
        for i in range(0, len(z), size):
            for j in range(i, len(z), size):
                a, b, pa, pb = z[i : i + size], z[j : j + size], p[i : i + size], p[j : j + size]
                with torch.enable_grad(): q = (gap2(a, b) * r).requires_grad_(); m = Matern.apply(q, v - 1); dm = torch.autograd.grad(m.sum(), q)[0]
                da, db = (a * pa).sum(1)[:, None] - pa @ b.T, a @ pb.T - (b * pb).sum(1)[None]; total += (1 if i == j else 2) * (r * m.detach() * (pa @ pb.T) + 2 * r * r * dm * da * db).sum().item()
        return total
    pts, w = torch.cat([up.reshape(-1, 23), down.reshape(-1, 23)]), torch.cat([(u / apart).flatten(), -(u / apart).flatten()]); on = w != 0; pts, w = pts[on], w[on]
    for i in range(0, len(pts), size):
        for j in range(i, len(pts), size): total += (1 if i == j else 2) * (w[i : i + size] @ Matern.apply(gap2(pts[i : i + size], pts[j : j + size]), v) @ w[j : j + size]).item()
    return total
def audit(torch, Matern, gap2, R, out, all_, z, l, v, up, down, apart, n, episode):
    """steps u, slope said before each write, b by row (same episode, later ones), and what is left unknown of the whole read, all over a"""
    N, m = len(all_), len(z); u, said, b, whole = torch.zeros(m, 6, dtype=z.dtype, device=z.device), torch.zeros(m, 6, dtype=z.dtype, device=z.device), torch.zeros(2, N, dtype=z.dtype, device=z.device), torch.zeros(N, dtype=z.dtype, device=z.device); line = torch.arange(N, device=z.device)
    for i in torch.arange(m, device=z.device).split(GROUP):
        B = reads(Matern, gap2, all_, z[i], l, v, up[i], down[i], apart[i])
        for r in R: a = slice(r.shape[1] - len(r), r.shape[1]); B[a] = torch.linalg.solve_triangular(r[:, a], B[a] - r[:, : a.start] @ B[: a.start], upper=False)
        H = B.view(N, len(i), 6); at = n + i; u[i] = H[at, torch.arange(len(i), device=z.device)] * out[at, None]; before = (line[:, None] < at[None]).to(z.dtype); said[i] = torch.einsum("lcd,lc,l->cd", H, before, out)
        c = (H * u[i]).sum(2); whole += c.sum(1); after = line[:, None] > at[None]; ep = torch.full((N,), -1, device=z.device); ep[n:] = episode; same = ep[:, None] == episode[i][None]; b[0] += (c * (after & same)).sum(1); b[1] += (c * (after & ~same)).sum(1)
    return u, said, b[:, n:], own(Matern, gap2, torch, z, l, v, up, down, apart, u) - whole.square().sum().item()
# --- the lives
if __name__ == "__main__":
    kind, life = sys.argv[1], int(sys.argv[2]); import time, numpy as np, torch
    KEPT, VARIED = "/var/tmp/oab/leak/kept_300000.pt", "/var/tmp/oab/leak/varied_lives_50000.pt"; sys.argv = [sys.argv[0], str(life), "10000", "tilt"]; belief = open(F + "moves_belief.py").read(); assert belief.count(KEPT) == 1
    source = open(F + "moves_matern.py").read().split("\nif again_only:")[0]
    if kind == "varied": a = 'moves_belief.py").read()'; assert source.count(a) == 1; source = source.replace(a, a + f'.replace("{KEPT}", "{VARIED}")')
    exec(source, globals()); old = torch.load(f"/var/tmp/oab/leak/slope_{'matern' if kind == 'kept' else 'varied'}_{life}_10000.pt", weights_only=False); logs = torch.load(FORECASTS, weights_only=False)["tilt"]["logs"] if kind == "kept" else None
    r = rows[10000 : 10000 + 1000 * EPISODES].to(dev); Z, Y = (r[:, :23] - mx) / sx, (r[:, 23:40] - r[:, :17] - my) / sy; acts = r[:, 17:23]; keepers = torch.ones(len(Z), dtype=torch.bool, device=dev); whole = torch.cat([x[:n], Z])
    for a in range(0, len(Z), 1000): keepers[a : a + 1000] = ~(gap2(Z[a : a + 1000], whole[: n + a + 1000]) <= 1e-10).tril(n + a - 1).any(1)
    kept = keepers.nonzero()[:, 0]; Z, Y, acts, episode = Z[kept], Y[kept], acts[kept], kept // 1000; m = len(Z); up, down = Z[:, None].repeat(1, 6, 1), Z[:, None].repeat(1, 6, 1); every = torch.cat([x[:n], Z])
    for j in range(6): up[:, j, 17 + j], down[:, j, 17 + j] = [(q - mx[17 + j]) / sx[17 + j] for q in ((acts[:, j] + .05).clamp(max=1), (acts[:, j] - .05).clamp(min=-1))]
    apart = torch.stack([up[:, j, 17 + j] - down[:, j, 17 + j] for j in range(6)], 1); where = {int(t) - 10000: s for s, t in enumerate(old["at"])}; pairs = [(w, where[t]) for w, t in enumerate(kept.tolist()) if t in where]; mine, his = map(list, zip(*pairs))
    print(f"{kind} life {life}: {m} writes of {len(keepers)} rows after 10,000 ({EPISODES} episodes); {len(mine)} of them have the simulator's slope", flush=True); got = {q: [] for q in ("T", "Q", "W", "V", "sim", "sim_smooth", "tW")}; steps, eps = [], []
    for k in range(17):
        t0, v, t = time.time(), old["index"][k].item(), torch.cat([y[:n, k], Y[:, k]])
        if logs is not None: w = logs[:, k].to(dev)
        else:
            raw = lambda w: x[:n] / w[:23].exp(); w = climb(raw, torch.full((23,), math.log(5.), device=dev, dtype=dd), y[:n, k], half, n, 1.5, 200, False)[0]
            if v != 1.5: w = climb(raw, w, y[:n, k], half, n, v, 60, False)[0]
        l = w.exp(); R, out, jitter = solve(every / l, t, v, rounding[k], [0, half, n, n + m]); a = out[half:n].square().mean().item(); assert abs(a / old["size"][k].item() - 1) < 1e-3, (a, old["size"][k])  # the belief misfit measured
        u, said, b, V = audit(torch, Matern, gap2, R, out, every / l, Z / l, l, v, up / l, down / l, apart, n, episode); del R; torch.cuda.empty_cache(); e = out[n:]
        by = lambda q: torch.zeros(EPISODES, device=dev, dtype=dd).index_add_(0, episode, q).cpu(); TT, W = torch.stack([by(b[0] * e), by(b[1] * e)]), by(u.square().sum(1)); Q = a * by(b.sum(0).square()); V *= a
        J = old["J_own"][his, k].to(dev); smooth = (old["kind"][his] == 0).to(dev); g = (u[mine] * (J - said[mine])).sum(1); s = u[mine].square().sum(1); got["sim"].append([g.sum().item(), s.sum().item()]); got["sim_smooth"].append([g[smooth].sum().item(), s[smooth].sum().item()])
        for name, q in (("T", TT), ("Q", Q), ("W", W), ("V", V)): got[name].append(q)
        TT, Q, W = TT.sum().item(), Q.sum().item(), W.sum().item(); pull = W / 2 * Q / (Q + V)
        print(f"   output {k}: index {v:g}{'' if v > 1 else ' (difference at .05)'}; sum b eps {TT:.3g}, sqrt sum b^2 {Q ** .5:.3g} ({TT / Q ** .5:.1f}), sum |u|^2 {W:.3g}, left unknown sqrt V {max(V, 0) ** .5:.3g}; multiplier {1 + TT / W:.2f}, simulator's {got['sim'][-1][0] / got['sim'][-1][1]:.2f}; were it 1/2: {-pull / Q ** .5:.1f} expected{', blind' if pull < 2 * Q ** .5 else ''}; jitter {jitter:.0e} | {time.time() - t0:.0f} s", flush=True)
    TT, Q, W, V = torch.stack(got["T"]), torch.stack(got["Q"]), torch.stack(got["W"]), torch.tensor(got["V"], dtype=dd); torch.save(dict(T=TT, Q=Q, W=W, V=V, sim=got["sim"], smooth=got["sim_smooth"], index=old["index"]), f"/var/tmp/oab/leak/slope_after_{kind}_{life}.pt"); high = old["index"] > 1; say = lambda q: " ".join(f"{c:.2g}" for c in q)
    for name, on in (("all outputs", high | ~high), ("index over 1", high), ("index 1 or under", ~high)):
        t, q, w, c = TT[on].sum(0), Q[on].sum(0), W[on].sum(0), V[on].sum().item(); total, sq, ws = t.sum().item(), q.sum().item(), w.sum().item(); each = t.sum(0); sd = (EPISODES * each.var()).sqrt().item(); pull = ws / 2 * sq / (sq + c); sim, smooth = (torch.tensor(got[z], dtype=dd)[on].sum(0) for z in ("sim", "sim_smooth"))
        print(f"   {name} ({int(on.sum())}): T = {total:.3g} (same episode {t[0].sum():.3g}, later ones {t[1].sum():.3g}) +- {sd:.2g} by episode; sum b^2 {sq:.3g}, its root {sq ** .5:.3g}, T over it {total / sq ** .5:.1f}; sum |u|^2 {ws:.3g}; root over W {sq ** .5 / ws:.3f}; V {c:.3g}, share resolved {sq / (sq + c):.3f}"
              f"\n      implied multiplier {1 + total / ws:.3f} +- {sd / ws:.3f}; simulator's on the same writes {sim[0] / sim[1]:.2f}, smooth rows {smooth[0] / smooth[1]:.2f}; were the truth 1/2, T/root would average {-pull / sq ** .5:.1f}: {'BLIND' if pull < 2 * sq ** .5 else 'can judge'}"
              f"\n      by episode: T {say(each.tolist())}; sum b^2 {say(q.tolist())}; sum |u|^2 {say(w.tolist())}", flush=True)
