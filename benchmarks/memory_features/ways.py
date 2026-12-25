"""Four ways to keep one linear memory on features that move, on the same recorded steps in order. See RESULTS.md.

usage (repo root): python benchmarks/memory_features/ways.py OUT.json DATA [later]     DATA: tape_step tape_ahead v7 v8 relived v7_long v8_long
"""

import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "benchmarks/memory_features")
from common import DEVICE, LAYERS, TAPE, Net, join, lived, raw_input, relived, saved_networks, single, take, tape, windows  # noqa: E402

GRID = 10.0 ** np.arange(-6, 5)
CHUNK = 50000


def load(name):
    """(networks, stretches): stretch 0 is what the memory starts with, stretch i + 1 is forecast by network i, which was trained before it."""
    if name.startswith("tape"):
        s = tape()
        s = single(s) if name == "tape_step" else windows(s)
        stretches = [take(s, s["episode"] // 100 == i) for i in range(10)]
        return [Net(TAPE / f"step_{i}00000.cleanrl_model", False) for i in range(1, 10)], stretches
    if name == "relived":
        s = windows(relived())
        part = np.searchsorted([26, 50, 75], s["episode"], side="right")
        return [Net(f"/var/tmp/infogain/own/past_{i}.pt", True) for i in (50, 75)], [take(s, part == i) for i in (1, 2, 3)]
    run = name[:2]
    steps = [100000, 200000, 300000, 325000, 350000] + (list(range(375000, 750001, 25000)) if "long" in name else [])
    paths = saved_networks(f"practice_value_{run}")
    return [Net(paths[s], True) for s in steps[1:]], [windows(lived(run, s)) for s in steps]


class Learned:
    """Layers of the network in use, each at root mean square length 1, a constant added; projected if ``d`` is given."""

    moves = True

    def __init__(self, layers, d=None, how=None):
        self.layers, self.d, self.how = layers, d, how

    def use(self, net, sample):
        self.net = net
        h = net(sample, self.layers).double()
        self.scale = torch.stack([p.square().sum(1).mean().rsqrt() for p in h.split(256, 1)]).repeat_interleave(256)
        if self.d:
            if self.how == "random":
                draw = torch.randn(h.shape[1], self.d, generator=torch.Generator().manual_seed(1)).to(DEVICE).double()
                self.turn = torch.linalg.qr(draw)[0]
            else:
                h = h * self.scale
                self.turn = torch.linalg.eigh(h.T @ h)[1][:, -self.d :]
            self.scale = self.scale[:, None] * self.turn
            self.scale = self.scale / (net(sample, self.layers).double() @ self.scale).square().sum(1).mean().sqrt()

    def __call__(self, steps):
        h = self.net(steps, self.layers).double()
        h = h @ self.scale if self.d else h * self.scale
        return torch.cat([h, torch.ones(len(h), 1, device=DEVICE).double()], 1)


class Random:
    moves = False

    def __init__(self, d, width, wants, start):
        x = raw_input(start, wants).double()
        self.mean, self.sd, self.wants = x.mean(0), x.std(0).clamp(min=1e-3), wants
        g = torch.Generator().manual_seed(1)
        self.w = torch.randn(x.shape[1], d, generator=g).to(DEVICE).double() / width
        self.b = 2 * math.pi * torch.rand(d, generator=g).to(DEVICE).double()

    def __call__(self, steps):
        x = (raw_input(steps, self.wants).double() - self.mean) / self.sd
        h = torch.cos(x @ self.w + self.b) * (2 / len(self.b)) ** 0.5
        return torch.cat([h, torch.ones(len(h), 1, device=DEVICE).double()], 1)


def gram(phi, steps, y):
    G = c = 0
    for i in range(0, len(y), CHUNK):
        x = phi(take(steps, slice(i, i + CHUNK)))
        G, c = G + x.T @ x, c + x.T @ y[i : i + CHUNK]
    return G, c


def evidence(G, c, y):
    """log evidence over GRID of lambda, each outcome with its own noise level taken out."""
    e, U = torch.linalg.eigh(G)
    e, t, yy = e.clamp(min=0), (U.T @ c).square(), y.square().sum(0)
    return [float(-0.5 * (y.shape[1] * torch.log1p(e / lam).sum() + len(y) * torch.log((yy - (t / (e + lam)[:, None]).sum(0)) / len(y)).sum())) for lam in GRID]


def even(steps, n, seed):
    """n of the rows, drawn evenly."""
    total = len(steps["y"])
    return take(steps, np.sort(np.random.default_rng(seed).permutation(total)[: min(n, total)]))


def carry(phi_old, phi_new, sample, L, c, lam, N, how):
    """The memory (L, c), precision and precision times readout, taken from the old features to the new ones by a map fitted on ``sample``."""
    x, z = phi_old(sample), phi_new(sample)
    eye = torch.eye(x.shape[1], device=DEVICE).double()
    fit = lambda a, b: torch.linalg.solve(a.T @ a + 1e-6 * len(a) / len(eye) * eye, a.T @ b)  # noqa: E731   b ~ a @ fit
    if how == "literal":
        B = fit(z, x)
        rho = float((x - z @ B).square().sum(1).mean()) / lam
        P = B @ torch.linalg.solve(L, B.T) + rho * eye
        new = torch.linalg.inv((P + P.T) / 2)
        return new, new @ (B @ torch.linalg.solve(L, c)), rho * lam
    A = fit(x, z)
    r = z - x @ A
    left = float(r.square().sum(1).mean()) * len(x) / max(len(x) - len(eye), 1)
    G, c = A.T @ (L - lam * eye) @ A, A.T @ c
    kappa = N / len(x) * left / lam if how == "wider" else 0.0
    return (G + G.T) / 2 / (1 + kappa) + lam * eye, c / (1 + kappa), left


def follow(phi, nets, stretches, lam, swap, wants, sample_size=2000):
    """Rows of scores, one per stretch. ``swap``: rebuild | tenth | recent (the last stretch only) | first | nothing | bare | wider | literal | all."""
    past = stretches[0]
    if phi.moves:
        phi.use(nets[0], even(past, 20000, 0))
    y = past["Y"]
    G, c = gram(phi, past, y)
    eye = torch.eye(len(G), device=DEVICE).double()
    L, rows, left, grow = G + lam * eye, [], None, None
    # noise of the first stretch: the last fifth of the start, forecast from the rest
    cut = int(0.8 * len(y))
    G0, c0 = gram(phi, take(past, slice(0, cut)), y[:cut])
    e = y[cut:] - phi(take(past, slice(cut, None))) @ torch.linalg.solve(G0 + lam * eye, c0)
    noise = e.square().mean(0)
    for i, now in enumerate(stretches[1:]):
        if i and not phi.moves and swap == "tenth":
            kept = even(past, len(past["y"]) // 10, i)
            G, c = gram(phi, kept, kept["Y"])
            L = G + lam * eye
        if i and phi.moves and swap != "first":
            if swap in ("rebuild", "tenth", "recent"):
                kept = past if swap == "rebuild" else stretches[i] if swap == "recent" else even(past, len(past["y"]) // 10, i)
                phi.use(nets[i], even(past, 20000, 0))
                G, c = gram(phi, kept, kept["Y"])
                L = G + lam * eye
            else:
                old = Learned(phi.layers)
                old.net, old.scale = phi.net, phi.scale
                phi.use(nets[i], even(past, 20000, 0))
                if swap != "nothing":
                    sample = past if swap == "all" else even(past, sample_size, i)
                    if swap == "all" and len(past["y"]) > 200000:
                        sample = even(past, 200000, i)
                    L, c, left = carry(old, phi, sample, L, c, lam, len(past["y"]), swap)
        x_all, y_all, ep = phi(now), now["Y"], now["episode"]
        cuts = np.r_[np.flatnonzero(np.r_[True, np.diff(ep) != 0]), len(ep)]
        squares, own, plain = [], [], []
        tally = torch.zeros(9, y_all.shape[1], device=DEVICE).double()
        means = 0
        for a, b in zip(cuts, cuts[1:]):
            x, y = x_all[a:b], y_all[a:b]
            R = torch.linalg.cholesky(L)
            e = y - x @ torch.cholesky_solve(c, R)
            q = torch.linalg.solve_triangular(R, x.T, upper=False).square().sum(0)[:, None]
            v = noise * (1 + q)
            m = x.mean(0, keepdim=True)
            seen = torch.linalg.solve_triangular(R, m.T, upper=False).square().sum()
            z = e.mean(0).abs() / (noise * (1 / (b - a) + seen)).sqrt()
            squares.append(e.mean(0).square() / noise)
            own.append(seen)
            plain.append(1.0 / (b - a))
            tally += torch.stack([e.square().sum(0), (e.square() <= v).double().sum(0), (e.square() <= 4 * v).double().sum(0), (e.square() / (1 + q)).sum(0), (0.5 * torch.log(2 * math.pi * v) + e.square() / (2 * v)).sum(0),
                                  (z <= 1).double(), (z <= 2).double(), y.sum(0), y.square().sum(0)])
            means += 1
            L, c = L + x.T @ x, c + x.T @ y
        n = len(y_all)
        var = tally[8] / n - (tally[7] / n) ** 2
        rows.append(dict(error=(tally[0] / n / var).tolist(), one=(tally[1] / n).tolist(), two=(tally[2] / n).tolist(), loss=(tally[4] / n).tolist(), mean_one=(tally[5] / means).tolist(), mean_two=(tally[6] / means).tolist(), n=n, left=left))
        # after the fact: P times one number per outcome, so that the episode means of the stretch before had the right size
        squares, own, plain = torch.stack(squares), torch.stack(own)[:, None], torch.tensor(plain, device=DEVICE).double()[:, None]
        if grow is not None:
            z = (squares / (plain + grow * own)).sqrt()
            rows[-1] |= dict(grown_one=(z <= 1).double().mean(0).tolist(), grown_two=(z <= 2).double().mean(0).tolist(), grow=grow.tolist())
        rate = noise / (tally[3] / n)  # in units of the new noise
        grow = ((squares * rate - plain) / own).mean(0).clamp(min=1)
        noise = tally[3] / n
        past = join_y(past, now)
    return rows


def join_y(a, b):
    Y = torch.cat([a["Y"], b["Y"]])
    out = join([{k: v for k, v in p.items() if k != "Y"} for p in (a, b)])
    return out | {"Y": Y}


def planted(nets, stretches, lam, layer):
    """Truth: a readout of the last network drawn from the prior, noise 1. Error of the memory in its own units per direction (1 is right), and the largest claim error over 5000 later rows in widths, after all swaps."""
    out, last = {}, Learned([layer])
    everything = stretches[0]
    for s in stretches[1:-1]:
        everything = join_y(everything, s)
    last.use(nets[-1], even(everything, 20000, 0))
    d, g = 257, torch.Generator(device=DEVICE).manual_seed(2)
    theta = torch.randn(d, 20, generator=g, device=DEVICE).double() / lam**0.5
    draws = [torch.cat([last(take(s, slice(i, i + CHUNK))) @ theta for i in range(0, len(s["y"]), CHUNK)]) for s in stretches[:-1]]
    draws = [y + torch.randn(y.shape, generator=g, device=DEVICE).double() for y in draws]
    test = last(even(stretches[-1], 5000, 0))
    for swap in ("rebuild", "tenth", "all", "bare", "wider", "literal", "nothing"):
        phi = Learned([layer])
        past = stretches[0] | {"Y": draws[0]}
        phi.use(nets[0], even(past, 20000, 0))
        G, c = gram(phi, past, past["Y"])
        eye = torch.eye(d, device=DEVICE).double()
        L = G + lam * eye
        for i in range(1, len(nets)):
            now = stretches[i] | {"Y": draws[i]}
            G, c1 = gram(phi, now, now["Y"])
            L, c = L + G, c + c1
            past = join_y(past, now)
            old = Learned([layer])
            old.net, old.scale = phi.net, phi.scale
            phi.use(nets[i], even(everything, 20000, 0) if i == len(nets) - 1 else even(past, 20000, 0))
            if swap in ("rebuild", "tenth"):
                kept = past if swap == "rebuild" else even(past, len(past["y"]) // 10, i)
                G, c = gram(phi, kept, kept["Y"])
                L = G + lam * eye
            elif swap != "nothing":
                sample = even(past, 200000 if swap == "all" else 2000, i)
                L, c, _ = carry(old, phi, sample, L, c, lam, len(past["y"]), swap)
        off = torch.linalg.solve(L, c) - theta
        width = (test @ torch.linalg.inv(L) * test).sum(1).sqrt()[:, None]
        z = (test @ off).abs() / width
        out[swap] = dict(energy=float((off * (L @ off)).sum(0).mean() / d), share_one=float((z <= 1).double().mean()), worst=float(z.max()), error=float((test @ off).square().mean().sqrt()), width=float(width.median()))
    return out


if __name__ == "__main__":
    out, name = sys.argv[1], sys.argv[2]
    nets, stretches = load(name)
    wants = "want" in stretches[0]
    start = stretches[0]["y"]
    mean, sd = start.mean(0), start.std(0) + 1e-9
    for s in stretches:
        s["Y"] = torch.from_numpy((s["y"] - mean) / sd).to(DEVICE).double()
    print(name, [len(s["y"]) for s in stretches], flush=True)

    def tuned(phi):
        if phi.moves:
            phi.use(nets[0], even(stretches[0], 20000, 0))
        G, c = gram(phi, stretches[0], stretches[0]["Y"])
        e = evidence(G, c, stretches[0]["Y"])
        return max(e), GRID[int(np.argmax(e))]

    ways = {}
    critic, action = Learned(["critic 1"]), Learned(["zsa"])
    lam = {"critic": tuned(critic)[1], "zsa": tuned(action)[1]}
    for d in (256, 1024):
        best = max(((*tuned(Random(d, w, wants, stretches[0])), w) for w in (1, 2, 4, 8, 16)), key=lambda t: t[0])
        ways[f"a random {d}"] = Random(d, best[2], wants, stretches[0]), best[1], "first"
        print("random", d, "lambda", best[1], "bandwidth", best[2], flush=True)
    for label, phi in (("critic", critic), ("zsa", action)):
        ways[f"b {label} rebuilt"] = phi, lam[label], "rebuild"
        ways[f"b {label} rebuilt from a tenth"] = phi, lam[label], "tenth"
        for swap, text in (("all", "map from all steps"), ("bare", "map from 2000"), ("wider", "map from 2000, wider"), ("literal", "back map plus rest")):
            ways[f"c {label} {text}"] = phi, lam[label], swap
        ways[f"- {label} first network"] = phi, lam[label], "first"
        ways[f"- {label} nothing done"] = phi, lam[label], "nothing"
    for how in ("random", "main"):
        for d in (32, 64, 128, 256):
            phi = Learned(LAYERS, d, how)
            ways[f"d all layers, {how} {d}"] = phi, tuned(phi)[1], "rebuild"
    phi = Learned(LAYERS)
    ways["d all layers, 1024"] = phi, tuned(phi)[1], "rebuild"
    if len(sys.argv) > 3:  # added after the first results
        ways = {k: v for k, v in ways.items() if k in ("b critic rebuilt", "a random 1024", "d all layers, main 256")}
        ways["b critic rebuilt from the last stretch"] = critic, lam["critic"], "recent"
        ways["d all layers, main 256, from a tenth"] = ways["d all layers, main 256"][0], ways["d all layers, main 256"][1], "tenth"
        ways["d all layers, main 256, from the last"] = ways["d all layers, main 256"][0], ways["d all layers, main 256"][1], "recent"
        ways["a random 1024, from a tenth"] = ways["a random 1024"][0], ways["a random 1024"][1], "tenth"
        best = max(((*tuned(Random(1024, w, wants, stretches[0])), w) for w in (16, 32, 64, 128)), key=lambda t: t[0])
        ways["a random 1024, wider bandwidths"] = Random(1024, best[2], wants, stretches[0]), best[1], "first"
        print("random 1024 again: lambda", best[1], "bandwidth", best[2], flush=True)
    results = {}
    for label, (phi, l, swap) in ways.items():
        rows = follow(phi, nets, stretches, l, swap, wants)
        results[label] = dict(lam=l, rows=rows)
        r = rows[1:]
        score = lambda k, j=slice(None): np.mean([np.mean(np.array(x[k])[j]) for x in r])  # noqa: E731
        print(f"{label:36s} lambda {l:7.4g} | error {score('error'):.4f} pay {score('error', slice(0, 1)):.4f} | within {score('one'):.2f} {score('two'):.2f} pay {score('one', slice(0, 1)):.2f} {score('two', slice(0, 1)):.2f} | episode means {score('mean_one'):.2f} {score('mean_two'):.2f} | loss {score('loss'):.3f}"
              + (f" | rest {np.mean([x['left'] for x in r]):.4f}" if r and r[0]["left"] is not None else "")
              + (f" | grown {score('grown_one'):.2f} {score('grown_two'):.2f} by {np.median([x['grow'] for x in r]):.1f}" if r and "grow" in r[0] else ""), flush=True)
    results["planted"] = {}
    if len(nets) > 1 and len(sys.argv) < 4:
        for label, layer in (("critic", "critic 1"), ("zsa", "zsa")):
            results["planted"][label] = p = planted(nets, stretches, max(lam[label], 0.01), layer)
            for k, v in p.items():
                print("planted", label, k, {a: round(b, 3) for a, b in v.items()}, flush=True)
    json.dump(results, open(out, "w"))
