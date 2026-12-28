# Raw's exact Matern belief with a covariance that mixes lengths: a sum of Matern parts of one index sharing 23 relative lengths, each part with its own overall length and share. Read as moves_box.py reads raw: same life, 4,000 turns, acts and truth.
# Bar, set before running: moves_box.py's own (squared error / foretold in [1/2, 2] over all turns and every fifth of its own variance at r = .3, 1 and uniform, whole move and forward velocity). Also the next ten episodes' one-step evidence over raw.
# Parts are added one at a time, each output on its own, from raw's saved law: a shorter part, a longer one, or a shorter one with index 2.5, against the same parts climbed as long. All by one-step-ahead evidence of lived rows: climbed on the 64 nearest rows, judged by the exact solve on rows 5,000 to 10,000.
#   A part stays if it lifts that evidence by more than its 2 numbers (nats in all). Raw is always among the choices.
# Can the life see the short part? Printed: evidence lost when its length alone is made 4 and 2 times shorter and 2 times longer; how far the nearest earlier row is in its lengths, and how far a step of .05, .3, 1 is.
#   moves_mix.py LIFE [read]
import sys, math, time, torch
FOLDER = "benchmarks/session_theory_v1/belief/update_price/"; life = int(sys.argv[1]); box = open(FOLDER + "moves_box.py").read(); reading = "read" in sys.argv
exec(box[box.index("import sys"):box.index("def run():")]); exec(box[box.index("def read("):box.index('if "read" in')].replace("== raw's differences", "== mixed lengths: differences"))
BOX = torch.load(FILE, weights_only=False); FILE = FILE.replace("box_", "mix_")

def show(d, log=None):
    laws = d["laws"]; print(f"   parts by output {[len(q['s']) for q in laws]}; lived evidence over raw, nats a row, all outputs {sum(q['won'] for q in laws):.3g}"); g = d["gains"].sum(1).view(10, -1).mean(1); se = (g.std() / 10 ** .5).item()
    print(f"   next 10 episodes, nats a row over raw, 17 outputs summed: {g.mean():.3g} +- {se:.2g} -> {'PASSES' if g.mean() > 2 * se else 'fails'}; by episode {say(g.tolist())}"); read(d, log); err = lambda q: (q["true"] - q["mean"])[:, 1:] - (q["true"] - q["mean"])[:, :1]; a, b = err(d).square(), err(BOX).square()
    print("   squared error over raw's: " + "; ".join(f"{n_} {(a[:, s].sum() / b[:, s].sum()):.3f}, velocity {(a[:, s, SPEED].sum() / b[:, s, SPEED].sum()):.3f}" for n_, s in zip(NAMES, SIDES)) + "; foretold over raw's: " + "; ".join(f"{n_} {(d['var'][:, 1:][:, s].sum() / BOX['var'][:, 1:][:, s].sum()):.2f}, velocity {(d['var'][:, 1:][:, s, SPEED].sum() / BOX['var'][:, 1:][:, s, SPEED].sum()):.2f}" for n_, s in zip(NAMES, SIDES)), flush=True)
    if log: log.add_scalar("evidence/next_ten_episodes_over_raw", g.mean().item(), 0)

def run(log):
    sys.path.insert(0, "."); from cleanrl.shared.runtime import configure_runtime; configure_runtime(); dev = "cuda"; source = open(FOLDER + "moves_matern.py").read(); env = globals(); env["NEAR"] = 64
    exec(source[source.index("class Matern"):source.index("def climb")], env); Plain = env["Matern"]
    class Mix:  # v = (index, lengths of the parts, their shares)
        @staticmethod
        def apply(d2, v): return sum(a * Plain.apply(d2 / s ** 2, v[0]) for s, a in zip(v[1], v[2]))
    env["Matern"] = Mix; ahead, cost = env["ahead"], env["cost"]
    rows = torch.load("/var/tmp/oab/leak/varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")["rows"][life].double(); change = lambda r: r[:, 23:40] - r[:, :17]; r = rows[:8000]; mx, sx, my, sy = r[:, :23].mean(0), r[:, :23].std(0), change(r).mean(0), change(r).std(0)
    x, y = ((rows[: 2 * n, :23] - mx) / sx).to(dev), ((change(rows[: 2 * n]) - my) / sy).to(dev); q = rows[at]; P = BOX["acts"].shape[1]; z = ((torch.cat([q[:, None, :17].expand(N, P, 17), BOX["acts"]], 2) - mx) / sx).to(dev)
    ulp = lambda v: 2. ** (v.abs().clamp(min=1e-30).log2().floor() - 23); w = rows[:n]; e2 = ulp(w).square() / 12; rounding = ((e2[:, 23:40] + e2[:, :17]).mean(0) / sy ** 2 + (e2[:, :23].mean(0) / sx ** 2).sum()).tolist(); half = n // 2
    jitters = []
    def parts(w): p = (len(w) - 23) // 2; one = w.new_zeros(1); return torch.cat([one, w[23 : 23 + p]]).exp(), torch.cat([one, w[23 + p :]]).softmax(0)
    def factor(l, v, noise, last):  # lower factor of the first `last` rows, built in strips
        X = x[:last] / l; K = torch.empty(last, last, device=dev, dtype=dd)
        for jitter in (0., *[10. ** e for e in range(-12, -3)]):  # the least that factorises, as in moves_matern.py
            for a in range(0, last, 1000): K[a : a + 1000] = Mix.apply(gap2(X[a : a + 1000], X), v)
            K.diagonal().add_(noise + jitter); _, bad = torch.linalg.cholesky_ex(K, out=(K, torch.empty(0, dtype=torch.int32, device=dev)))
            if not bad: jitters.append(jitter); return K
        raise RuntimeError("no jitter up to 1e-4 factorises")
    def ahead_exact(C, k, first): out = torch.linalg.solve_triangular(C, y[: len(C), k : k + 1], upper=False)[:, 0]; return out, out[first:], C.diagonal()[first:].square()
    def lived(w, index, k, noise):
        with torch.no_grad(): _, e, s = ahead_exact(factor(w[:23].exp(), (index, *parts(w)), noise, n), k, half); return -cost(e, s).item() * half, e.square().mean().item()
    def climb(start, index, k, noise, steps=80):
        w = start.clone().requires_grad_(); opt = torch.optim.Adam([w], lr=.05, betas=(.9, .99)); g = torch.Generator(dev).manual_seed(1); p = (len(w) - 23) // 2
        for i in range(steps):
            opt.param_groups[0]["lr"] = .05 * min(1, 2 * (1 - i / steps)); e, s = ahead(x[:n] / w[:23].exp(), y[:n, k], torch.randint(half, n, (256,), device=dev, generator=g), (index, *parts(w)), noise); opt.zero_grad(); cost(e, s).backward(); opt.step()
            with torch.no_grad(): w[:23].clamp_(-3, 7); w[23 : 23 + p].clamp_(-6, 4); w[23 + p :].clamp_(-12, 8)
        return w.detach()
    def add(w, length, share): p = (len(w) - 23) // 2; new = lambda v: torch.tensor([v], device=dev, dtype=dd); s = parts(w)[0]; return torch.cat([w[: 23 + p], new(length + (s.min() if length < 0 else s.max()).log().item()), w[23 + p :], new(math.log(share / (1 - share)) + torch.cat([w.new_zeros(1), w[23 + p :]]).logsumexp(0).item())])
    mean, level, var = [torch.zeros(N, P, 17, dtype=dd) for _ in range(3)]; gains = torch.zeros(n, 17, dtype=dd); laws, begun = [], time.time(); PART = FILE.replace('.pt', '_part.pt'); import os
    if os.path.exists(PART): old = torch.load(PART, weights_only=False); laws, gains, mean, level, var = [old[q] for q in ('laws', 'gains', 'mean', 'level', 'var')]; print(f'   goes on after output {len(laws) - 1}', flush=True)
    gauss = lambda e, s, a: -.5 * ((2 * math.pi * a * s).log() + e.square() / a)
    def forecast(C, out, l, v, a0, turns):
        X = x[:n] / l
        for i in turns.split(200):
            b = len(i); p = z[i.to(dev)] / l; V = torch.linalg.solve_triangular(C, Mix.apply(gap2(X, p.flatten(0, 1)), v), upper=False).view(n, b, P); yield i, torch.einsum("nbp,n->bp", V, out).cpu(), a0 * (1 - V.square().sum(0)).clamp(min=0).cpu(), a0 * (2 - 2 * Mix.apply((p - p[:, :1]).square().sum(2), v) - (V - V[:, :, :1]).square().sum(0)).clamp(min=0).cpu()
    for k in range(len(laws), 17):
        t0 = time.time(); noise = rounding[k] + L[k]["jitter"]; index, w = L[k]["index"], L[k]["lengths"].to(dev).log(); base, a0 = lived(w, index, k, noise); best, trail = base, []; rawlaw = (w, index, a0)
        for stage in range(1, 6):
            ways = {"same": (climb(w, index, k, noise), index), "shorter": (climb(add(w, math.log(.3), .1), index, k, noise), index), "longer": (climb(add(w, math.log(3), .3), index, k, noise), index)}
            if stage == 1 and index != 2.5: ways["shorter, 2.5"] = (climb(add(w, math.log(.3), .1), 2.5, k, noise), 2.5)
            told = {q: lived(*v, k, noise) for q, v in ways.items()}; trail.append(" ".join(f"{q} {v[0] - base:+.0f}" for q, v in told.items())); more = max((q for q in told if q != "same"), key=lambda q: told[q][0])
            if told[more][0] > max(best, told["same"][0]) + 2: (w, index), (best, a0) = ways[more], told[more]
            else:
                if told["same"][0] > best: (w, index), (best, a0) = ways["same"], told["same"]
                break
        with torch.no_grad():
            s, share = parts(w); l = w[:23].exp(); v = (index, s, share); C = factor(l, v, noise, 2 * n); out, e, d = ahead_exact(C, k, n); gains[:, k] = gauss(e, d, a0).cpu(); front = C[:n, :n].clone(); del C
            C0 = factor(rawlaw[0].exp(), (rawlaw[1], *parts(rawlaw[0])), noise, 2 * n); o0, e, d = ahead_exact(C0, k, n); gains[:, k] -= gauss(e, d, rawlaw[2]).cpu()
            if k == 0: *_, (i, m0, _, v0) = forecast(C0[:n, :n], o0[:n], rawlaw[0].exp(), (rawlaw[1], *parts(rawlaw[0])), rawlaw[2], torch.arange(200)); print(f"   raw through this code against moves_box.py's: means within {(m0 - BOX['mean'][i, :, 0]).abs().max():.0e}, variances within {(v0 / BOX['var'][i, :, 0] - 1)[:, 1:].abs().max():.0e}", flush=True)
            del C0; torch.cuda.empty_cache()
            for i, a, b, c in forecast(front, out[:n], l, v, a0, torch.arange(N)): mean[i, :, k], level[i, :, k], var[i, :, k] = a, b, c
            del front; j = s.argmin().item(); used = jitters[-2]; see = ""
            if len(s) > 1:
                lost = []
                for f in (.25, .5, 2.): s2 = s.clone(); s2[j] *= f; _, e, d = ahead_exact(factor(l, (index, s2, share), noise, n), k, half); lost.append(-cost(e, d).item() * half - best)
                X = x[:n] / l / s[j]; near = torch.cat([torch.cdist(X[a : a + 500], X[: a + 500]).masked_fill(torch.arange(a + 500, device=dev)[None] >= torch.arange(a, a + 500, device=dev)[:, None], torch.inf).min(1).values for a in range(half, n, 500)]); step = [((z[:, c] - z[:, 0]) / l / s[j]).norm(dim=1).median().item() for c in (1, 3, 4)]
                see = f" | shortest part: evidence with its length x .25, .5, 2: {' '.join(f'{q:+.0f}' for q in lost)}; nearest earlier row, 1, 10, 50%: {say(near.quantile(torch.tensor([.01, .1, .5], device=dev, dtype=dd)).tolist())} of its lengths, steps of .05, .3, 1: {say(step)}"
        laws.append(dict(index=index, lengths=l.cpu(), s=s.cpu(), share=share.cpu(), a0=a0, won=(best - base) / half)); torch.save(dict(laws=laws, gains=gains, mean=mean, level=level, var=var), PART); log.add_scalar("evidence/lived_over_raw_by_output", laws[-1]["won"], k); log.add_scalar("evidence/next_ten_episodes_over_raw_by_output", gains[:, k].mean().item(), k); log.add_scalar("parts_by_output", len(s), k); log.flush()
        print(f"   output {k}: index {index:g} (raw {L[k]['index']:g}), lengths {say(s.tolist())}, shares {say(share.tolist())}, amplitude {a0:.3g} (raw {rawlaw[2]:.3g}) | lived nats over raw by stage: {' / '.join(trail)} | next 10 episodes {gains[:, k].mean():+.3f} a row{see} | jitter {used:.0e} | {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    keep = dict(true=BOX["true"], acts=BOX["acts"], mean=mean, level=level, var=var, laws=laws, gains=gains); torch.save(keep, FILE); return keep

if reading: show(torch.load(FILE, weights_only=False))
else:
    from torch.utils.tensorboard import SummaryWriter
    log = SummaryWriter(f"runs/HalfCheetah-v4__moves_mix_life{life}__1__{int(time.time())}"); show(run(log), log); log.close()
