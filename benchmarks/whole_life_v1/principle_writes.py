"""How large a write to a memory should be, on a recorded life, and what the learner of PRINCIPLE_LEARNER.md would cost. No weights are trained but in the timing, on noise. usage (repo root): python benchmarks/whole_life_v1/principle_writes.py writes|change|trace|rate|pieces|claims|split|life|slow|left|tried|hope|reread|cost|design"""

import sys
import time

import numpy as np
import torch
from torch import nn

from memory_write import after, check, claim_noise, errors_foretold, stretch

LIFE = "runs/HalfCheetah-v4__whole_life_rec_v1_control_301__1__1798243425/steps.npy"
D, T, dev = 256, 1000, "cuda"
BLOCKS = {"26-100k": (26, 100), "100-200k": (100, 200), "200-500k": (200, 500)}


def stream(ways=False):
    x = np.load(LIFE)[:500_000]
    assert (np.diff(x["episode"].reshape(-1, T), axis=1) == 0).all()
    obs, act, change, pay = (torch.from_numpy(x[n].copy()).to(dev).double() for n in ("obs", "action", "change", "pay"))
    state = torch.cat([obs[:, :8].sin(), obs[:, :8].cos(), obs[:, 8:]], 1)
    seen = torch.cat([change[:, 8:], pay[:, None]], 1)
    seen = (seen - seen[:25000].mean(0)) / seen[:25000].std(0)
    ahead = pay.view(-1, T).clone()
    for t in range(T - 2, -1, -1):
        ahead[:, t] += 0.99 * ahead[:, t + 1]
    z = torch.cat([state, act], 1)
    if ways:  # what was done in the episode before, in every key
        last = torch.stack([pay.view(-1, T).mean(1) / 5, act.view(-1, T, 6).square().mean((1, 2)) * 2], 1).roll(1, 0)
        last[0] = last[1]
        last = last.repeat_interleave(T, 0)
    z = (z - z[:25000].mean(0)) / z[:25000].std(0).clamp(min=1e-3)
    if ways:
        z = torch.cat([z, 2 * last], 1)
    g = torch.Generator(dev).manual_seed(1)
    W = torch.randn(z.shape[1], D, device=dev, generator=g, dtype=torch.float32).double() / z.shape[1] ** 0.5
    k = nn.functional.elu(1.5 * z @ W + 2 * torch.rand(D, device=dev, generator=g).double() - 1)
    return nn.functional.normalize(k, dim=1).view(-1, T, D), seen.view(-1, T, 10), ahead[..., None] / 100


def score(e, y, block):
    """Unexplained share of the spread, mean over columns."""
    lo, hi = BLOCKS[block]
    return (e[lo:hi].square().mean((0, 1)) / y[lo:hi].flatten(0, 1).var(0)).mean().item()


def repeat(e, lag):
    return ((e[:, lag:] * e[:, :-lag]).sum((0, 1)) / (e[:, lag:].square().sum((0, 1)) * e[:, :-lag].square().sum((0, 1))).sqrt()).mean().item()


def live(k, y, rule, size, half=None):
    """Errors, each foretold from all steps before it; the share of its own error each write mends; the memory at each episode's start."""
    E, eye = len(k), torch.eye(T, device=dev, dtype=torch.float64)
    M, P = torch.zeros(D, y.shape[-1], device=dev, dtype=torch.float64), torch.eye(D, device=dev, dtype=torch.float64)
    errors, own, starts = torch.zeros_like(y), torch.zeros(E, T, device=dev, dtype=torch.float64), []
    fade = 0.5 ** (1 / half) if half else 1.0
    for e in range(E):
        starts.append(M)
        q, miss = k[e], y[e] - k[e] @ M
        if rule == "key":  # e_j = miss_j - sum_{l<j} size (k_j k_l) e_l
            errors[e] = torch.linalg.solve_triangular(eye + size * (q @ q.T).tril(-1), miss, upper=False, unitriangular=True)
            own[e] = size
            M = M + size * q.T @ errors[e]
        else:  # exact: one Cholesky holds every foresight from every step
            if half:  # old steps count for less, the prior stays
                P = torch.cholesky_inverse(torch.linalg.cholesky(fade * torch.cholesky_inverse(torch.linalg.cholesky(P)) + (1 - fade) * torch.eye(D, device=dev, dtype=torch.float64)))
            qP = q @ P
            L = torch.linalg.cholesky(qP @ q.T + size * eye)
            white = torch.linalg.solve_triangular(L, torch.cat([miss, qP], 1), upper=False)
            d = L.diagonal()
            errors[e] = white[:, :-D] * d[:, None]
            own[e] = 1 - size / d.square()
            M = M + white[:, -D:].T @ white[:, :-D]
            P = P - white[:, -D:].T @ white[:, -D:]
            P = (P + P.T) / 2
    return errors, own, torch.stack(starts)


def show(name, k, y, out):
    e, own, M = out
    line = f"{name:28}"
    for b, (lo, hi) in BLOCKS.items():
        line += f" | {score(e, y, b):.4f} {own[lo:hi].median():.1e} {repeat(e[lo:hi], 1):+.2f} {repeat(e[lo:hi], 10):+.2f}"
    print(line, flush=True)


def gaps(name, k, y, M):
    """An episode foretold from the state some episodes before its start, with nothing written since."""
    line = f"{name:28}"
    for b, (lo, hi) in BLOCKS.items():
        at = torch.arange(lo, hi, device=dev)
        line += " |" + "".join(f" {((y[at] - k[at] @ M[at - g]).square().mean((0, 1)) / y[at].flatten(0, 1).var(0)).mean():.4f}" for g in (0, 1, 10, 25))
    print(line, flush=True)


def writes():
    k, y, worth = stream()
    print("each error foretold from all steps before it. per block: unexplained share, median share of its own error a write mends, correlation with the next error and the 10th", *BLOCKS)
    kept = {}
    for beta in (1.0, 0.3, 0.1, 0.03, 0.01, 1e-3):
        show(f"along the key, size {beta:g}", k, y, live(k, y, "key", beta))
    for noise in (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        out = live(k, y, "exact", noise)
        kept[f"exact, noise {noise:g}"] = out[2]
        show(f"exact, noise {noise:g}", k, y, out)
    for noise in (1e-2, 1e-3, 1e-4):
        for half in (100, 30, 10, 3, 1):
            out = live(k, y, "exact", noise, half)
            kept[f"noise {noise:g}, half-life {half}"] = out[2]
            show(f"noise {noise:g}, half-life {half}", k, y, out)
    print("whole episode foretold from the state at its start, and from those 1, 10, 25 episodes older")
    for name, M in kept.items():
        gaps(name, k, y, M)
    print("worth: pay to come within the episode at discount .99, first 700 steps of each, known at the episode's end; from the state at the start, and 1, 10, 25 older")
    for noise in (1.0, 1e-1, 1e-2, 1e-3):
        for half in (None, 100, 30, 10, 3, 1):
            # written at the end of the episode, so only the starting states are used
            gaps(f"worth, noise {noise:g}, half {half}", k[:, :700], worth[:, :700], live_short(k[:, :700], worth[:, :700], noise, half))


def live_short(k, y, noise, half):
    fade, M = 0.5 ** (1 / half) if half else 1.0, []
    A, b = torch.zeros(D, D, device=dev, dtype=torch.float64), torch.zeros(D, 1, device=dev, dtype=torch.float64)
    eye = torch.eye(D, device=dev, dtype=torch.float64)
    for q, t in zip(k, y):
        M.append(torch.linalg.solve(A + noise * eye, b))
        A, b = fade * A + q.T @ q, fade * b + q.T @ t
    return torch.stack(M)


def change():
    """Worth fitted by its change over a step: the row's key is k_j - .99 k_{j+1}, what is seen is the pay."""
    k, _, worth = stream()
    pay = torch.from_numpy(np.load(LIFE)["pay"][:500_000].copy()).to(dev).double().view(-1, T, 1) / 100
    level = pay[:26].mean() / 0.01  # the claim where nothing is known
    d = k[:, :-1] - 0.99 * k[:, 1:]
    print("worth from the state at the start, and 1, 10, 25 episodes older; blocks", *BLOCKS)
    for noise in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        for half in (None, 100, 30, 10, 3, 1):
            gaps(f"change, noise {noise:g}, half {half}", k[:, :700], worth[:, :700] - level, live_short(d, pay[:, :-1] - 0.01 * level, noise, half))


def trace():
    """The same change, solved with the key as instrument and the error written along a fading trace of keys (LSTD)."""
    k, _, worth = stream()
    pay = torch.from_numpy(np.load(LIFE)["pay"][:500_000].copy()).to(dev).double().view(-1, T, 1) / 100
    level, eye = pay[:26].mean() / 0.01, torch.eye(D, device=dev, dtype=torch.float64)
    d, r = k[:, :-1] - 0.99 * k[:, 1:], pay[:, :-1] - 0.01 * level
    print("worth from the state at the start, and 1, 10, 25 episodes older; blocks", *BLOCKS)
    for lam in (0.0, 0.9, 0.97, 0.99, 1.0):
        z = k[:, :-1].clone()
        for t in range(1, z.shape[1]):
            z[:, t] += 0.99 * lam * z[:, t - 1]
        for noise in (1e-1, 1e-3):
            for half in (None, 10, 3):
                keep, M, A, b = 0.5 ** (1 / half) if half else 1.0, [], 0 * eye, 0 * eye[:, :1]
                for zz, dd, rr in zip(z, d, r):
                    M.append(torch.linalg.solve(A + noise * eye, b))
                    A, b = keep * A + zz.T @ dd, keep * b + zz.T @ rr
                gaps(f"lam {lam:g}, noise {noise:g}, half {half}", k[:, :700], worth[:, :700] - level, torch.stack(M))


def rate():
    """What `acts left x change of the believed rate` looks like beside pay, on the ten recorded lives of 500k steps."""
    import glob

    lives = [np.load(f, mmap_mode="r")["pay"][:500_000].reshape(-1, T) for f in sorted(glob.glob(LIFE.replace("control_301", "*").rsplit("__", 1)[0] + "*/steps.npy"))]
    print(len(lives), "lives. In units of the pay of the episode: sd of the jitter, mean of the true rise. Per act: sd of the same with a write each act, over the sd of pay within the episode. Median life, episodes 80-120 | 180-220 | 380-420")
    for half in (1, 3, 10, 30, 100, None):
        rows = []
        for pay in lives:
            p, m, was = pay.mean(1), 0.0, []
            for e, x in enumerate(p):
                was.append(m)
                m += (1 / (e + 1) if half is None else max(1 / (e + 1), 1 - 0.5 ** (1 / half))) * (x - m)
            step = np.diff(np.array(was + [m]))  # the change of the rate by each episode
            smooth = np.convolve(step, np.ones(21) / 21, "same")
            row = []
            for at in (100, 200, 400):
                s, left = slice(at - 20, at + 20), 500 - at
                size = 1 / (at * T) if half is None else 1 - 0.5 ** (1 / half / T)
                row += [left * (step - smooth)[s].std() / p[s].mean(), left * smooth[s].mean() / p[s].mean(), left * T * size]
            rows.append(row)
        r = np.median(np.array(rows), 0).reshape(3, 3)
        print(f"half-life {half} episodes: " + " | ".join(f"jitter {a:6.2f}, rise {b:+5.2f}, per act {c:6.1f}" for a, b, c in r))


def pieces():
    """claim = acts left x rate + rest, no discount. Living: pay - rate + rest(o') - rest(o) at held knowledge. Learning: what the write of that error adds to the claim at o'."""
    k, _, _ = stream()
    pay = torch.from_numpy(np.load(LIFE)["pay"][:500_000].copy()).to(dev).double().view(-1, T, 1)
    one = torch.ones_like(pay[:, :-1])
    d, r, eye = torch.cat([k[:, :-1] - k[:, 1:], one], 2), pay[:, :-1], torch.eye(D + 1, device=dev, dtype=torch.float64)
    togo = pay.flip(1).cumsum(1).flip(1)
    print("blocks", *BLOCKS, "\nunexplained share: rest against pay to the end of the episode less rate (first 700 steps); the same over the next 100 steps, both ends read. sd over that of pay within the episode: living; learning of rest; learning of rate x acts left")
    for lam in (0.0, 0.97, 0.99):
        z = torch.cat([k[:, :-1], one], 2)
        for t in range(1, T - 1):
            z[:, t, :-1] += lam * z[:, t - 1, :-1]
        for noise in (1e-1, 1e-3):
            for half in (None, 10, 3):
                keep, A, b, rows = 0.5 ** (1 / half) if half else 1.0, 0 * eye, 0 * eye[:, :1], []
                for e in range(len(k)):
                    if e >= 26:
                        w = torch.linalg.solve(A + noise * eye, b)
                        P = torch.linalg.inv(A + noise * eye)
                        rest, rho = k[e] @ w[:-1], w[-1]
                        truth = togo[e, :700] - rho * torch.arange(T, T - 700, -1, device=dev)[:, None]
                        said = rest[:700] - rest[-1]
                        over = togo[e, :-100] - togo[e, 100:] - 100 * rho
                        live_ = r[e] - rho + rest[1:] - rest[:-1]
                        g = z[e] @ P.T / (1 + ((d[e] @ P) * z[e]).sum(1, keepdim=True)).clamp(min=0.5)
                        rows.append(torch.stack([(truth - said).square().mean(), truth.var(0).mean(), (over - rest[:-100] + rest[100:]).square().mean(), over.var(0).mean(),
                                                 live_.std(), ((k[e, 1:] * g[:, :-1]).sum(1, keepdim=True) * live_).std(), (500 - e) * T * (g[:, -1:] * live_).std(), pay[e].std()]))
                    A, b = keep * A + z[e].T @ d[e], keep * b + z[e].T @ r[e]
                x, line = torch.stack(rows).cpu().numpy(), f"lam {lam:g}, noise {noise:g}, half {half}"
                for lo, hi in BLOCKS.values():
                    m = np.median(x[lo - 26 : hi - 26], 0)
                    line += f" | {m[0] / m[1]:.2f} {m[2] / m[3]:.2f}  {m[4] / m[7]:.2f} {m[5] / m[7]:.1e} {m[6] / m[7]:.1f}"
                print(line, flush=True)


def claims():
    """Worth as one more thing foretold: key k - gamma k', seen the pay, written along the doubt, the noise on each claim. At gamma 1 the key also holds a 1, for the acts left that the step used up."""
    k, _, worth = stream()
    pay = torch.from_numpy(np.load(LIFE)["pay"][:500_000].copy()).to(dev).double().view(-1, T, 1)
    togo = pay.flip(1).cumsum(1).flip(1)
    print("per block", *BLOCKS, "\nunexplained share of the pay to come, from the state at the episode's start (first 700 steps); sd over that of pay within the episode: error written; what the write adds to the claim at the next place; the same through the acts left; correlation of the last with pay")
    for gamma in (0.99, 1.0):
        d = k[:, :-1] - gamma * k[:, 1:]
        if gamma == 1:
            d = torch.cat([d, torch.ones_like(pay[:, :-1])], 2)
        n = d.shape[-1]
        r, eye, shape = pay[:, :-1], torch.eye(n, device=dev, dtype=torch.float64), claim_noise(T - 1, gamma, pay)
        solved = torch.cholesky_solve(torch.cat([d, r], 2), torch.linalg.cholesky(shape))
        for noise in (1e-1, 1e-3):
            for half in (None, 30, 10, 3):
                keep, A, b, rows = 0.5 ** (1 / half) if half else 1.0, 0 * eye, 0 * eye[:, :1], []
                for e in range(len(k)):
                    if e >= 26:
                        P = noise * torch.cholesky_inverse(torch.linalg.cholesky(A + noise * eye))
                        M = P @ b / noise
                        said = k[e] @ M[:D]
                        if gamma == 1:
                            truth = togo[e, :700] - M[-1] * torch.arange(T, T - 700, -1, device=dev)[:, None]
                            said = said - said[-1]
                        else:
                            truth = worth[e, :700] * 100
                        L, white, error = stretch(M, P, d[e], r[e], noise, shape)
                        move = torch.linalg.solve_triangular(L, d[e] @ P, upper=False) * white
                        here = (k[e, 1:] * move[:, :D]).sum(1)
                        left = ((500 - e) * T - torch.arange(1, T, device=dev)) * move[:, -1] if gamma == 1 else here * 0
                        together = torch.corrcoef(torch.stack([left, r[e, :, 0]]))[0, 1] if gamma == 1 else here[0] * 0
                        rows.append(torch.stack([(truth - said[:700]).square().mean(), truth.var(0).mean(), error.std(), here.std(), left.std(), pay[e].std(), together]))
                    A, b = keep * A + d[e].T @ solved[e, :, :-1], keep * b + d[e].T @ solved[e, :, -1:]
                    A = (A + A.T) / 2
                x, line = torch.stack(rows).cpu().numpy(), f"gamma {gamma:g}, noise {noise:g}, half {half}"
                for lo, hi in BLOCKS.values():
                    m, q = np.median(x[lo - 26 : hi - 26], 0), x[lo - 26 : hi - 26].mean(0)
                    line += f" | {q[0] / q[1]:.3f} ({m[0] / m[1]:.3f})  {m[2] / m[5]:.2f} {m[3] / m[5]:.1e} {m[4] / m[5]:.1f} {m[6]:+.2f}"
                print(line, flush=True)


def split():
    """Why the difference of keys fails: chance in the next key, or rows from older policies. One measure for all: unexplained share against the spread of a whole block, and (in brackets) inside episodes, level taken off."""
    print("discount .99; blocks", *BLOCKS)
    pay = torch.from_numpy(np.load(LIFE)["pay"][:500_000].copy()).to(dev).double().view(-1, T, 1) / 100
    level, eye = pay[:26].mean() / 0.01, torch.eye(D, device=dev, dtype=torch.float64)
    for ways in (False, True):
        k, _, worth = stream(ways)
        d, r = k[:, :-1] - 0.99 * k[:, 1:], pay[:, :-1] - 0.01 * level
        shape = torch.linalg.cholesky(claim_noise(T - 1, 0.99, pay))
        solved = torch.cholesky_solve(torch.cat([d, r], 2), shape)
        forms = {"noise on the pay": (d, d, r), "noise on the claim": (d, solved[..., :-1], solved[..., -1:]), "worth itself": (k[:, :700], k[:, :700], worth[:, :700] - level)}
        for name, (x, z, y) in forms.items():
            for half in (None, 10, 3):
                keep, A, b, M = 0.5 ** (1 / half) if half else 1.0, 0 * eye, 0 * eye[:, :1], []
                for e in range(len(k)):
                    M.append(torch.linalg.solve(A + 1e-3 * eye, b))
                    if name == "noise on the claim":
                        A, b = keep * A + x[e].T @ z[e], keep * b + x[e].T @ solved[e, :, -1:]
                    else:
                        A, b = keep * A + x[e].T @ x[e], keep * b + x[e].T @ y[e]
                left = worth[:, :700] - level - k[:, :700] @ torch.stack(M)
                line = f"{'keys with the last episode' if ways else 'fixed keys':27}{name:19} half {half!s:5}"
                for lo, hi in BLOCKS.values():
                    t = worth[lo:hi, :700]
                    line += f" | {left[lo:hi].square().mean() / t.var():7.3f} ({(left[lo:hi] - left[lo:hi].mean(1, keepdim=True)).square().mean() / (t - t.mean(1, keepdim=True)).square().mean():.3f})"
                print(line, flush=True)


def life(slow=False):
    """One claim to the end of the life: the key holds the acts left, so a row's key is [k - k', 1] and the reset is one more thing seen (here: rows inside episodes)."""
    pay = torch.from_numpy(np.load(LIFE)["pay"][:500_000].copy()).to(dev).double().view(-1, T, 1)
    togo, left = pay.flip(1).cumsum(1).flip(1)[:, :700], torch.arange(T, T - 700, -1, device=dev)[:, None].double()
    one = torch.ones(len(pay), 1, device=dev, dtype=torch.float64)
    if slow:  # what was done in the episode before
        act = torch.from_numpy(np.load(LIFE)["action"][:500_000].copy()).to(dev).double().view(-1, T, 6)
        last = torch.stack([pay.mean((1, 2)) / 5, act.square().mean((1, 2)) * 2], 1).roll(1, 0)
        last[0], g = last[1], torch.Generator(dev).manual_seed(3)
        W, c = torch.randn(2, 32, device=dev, generator=g).double() * 2, 4 * torch.rand(32, device=dev, generator=g).double() - 2
        one = torch.cat([one, nn.functional.elu(last @ W + c) / 32**0.5], 1)
    eye = torch.eye(D + one.shape[1], device=dev, dtype=torch.float64)
    before = pay.mean(1).roll(1, 0)[:, None] * left

    def line(name, said):
        out = f"{name:60}"
        for lo, hi in BLOCKS.values():
            t, x = togo[lo:hi], (togo - said)[lo:hi]
            out += f" | {x.square().mean() / t.var():8.3f} ({(x - x.mean(1, keepdim=True)).square().mean() / (t - t.mean(1, keepdim=True)).square().mean():.4f})"
        print(out, flush=True)

    print("unexplained share of the pay to the episode's end, against the spread of the block, and (inside episodes, level off); blocks", *BLOCKS)
    line("steps left x mean pay of the episode before", before)
    for ways in (False,) if slow else (False, True):
        k = stream(ways)[0]
        d = torch.cat([k[:, :-1] - k[:, 1:], one[:, None].expand(-1, T - 1, -1)], 2)
        for name, shape in (("pay", torch.eye(T - 1, device=dev, dtype=torch.float64)), ("claim", claim_noise(T - 1, 1.0, pay))):
            solved = torch.cholesky_solve(torch.cat([d, pay[:, :-1]], 2), torch.linalg.cholesky(shape))
            for half in (None, 3):
                keep, A, b, M = 0.5 ** (1 / half) if half else 1.0, 0 * eye, 0 * eye[:, :1], []
                for e in range(len(k)):
                    M.append(torch.linalg.solve(A + 1e-3 * eye, b))
                    A, b = keep * A + d[e].T @ solved[e, :, :-1], keep * b + d[e].T @ solved[e, :, -1:]
                M = torch.stack(M)
                rest = k @ M[:, :D]
                line(f"{'with the last episode' if ways else 'fixed keys'}, noise on the {name}, half {half}", rest[:, :700] - rest[:, -1:] + (one[:, None] @ M[:, D:]) * left)


def left():
    """The acts left as one more input of the keys, the product left to come about by itself. All rows counted, noise on the claims."""
    x = np.load(LIFE)[:500_000]
    pay = torch.from_numpy(x["pay"].copy()).to(dev).double().view(-1, T, 1)
    togo, steps = pay.flip(1).cumsum(1).flip(1)[:, :700], torch.arange(T, T - 700, -1, device=dev)[:, None].double()
    shape = torch.linalg.cholesky(claim_noise(T - 1, 1.0, pay))
    base = stream()[0].flatten(0, 1)
    n = torch.arange(500_000, 0, -1, device=dev).double()[:, None] / 500_000
    g = torch.Generator(dev).manual_seed(5)
    W = torch.randn(D + 1, D, device=dev, generator=g, dtype=torch.float32).double()
    c = 2 * torch.rand(D, device=dev, generator=g).double() - 1
    print("unexplained share of the pay to the episode's end, block's spread (inside episodes); blocks", *BLOCKS)
    for name, made in (("double precision", lambda n: nn.functional.elu(torch.cat([base * 3, 3 * n], 1) @ W + c) / D**0.5), ("rounded to single", lambda n: (nn.functional.elu(torch.cat([base * 3, 3 * n], 1) @ W + c) / D**0.5).float().double())):
        k = made(n).view(-1, T, D)
        d = k[:, :-1] - k[:, 1:]
        solved = torch.cholesky_solve(torch.cat([d, pay[:, :-1]], 2), shape)
        for ridge in (1e-3, 1e-7, 1e-11):
            A, b, M = torch.zeros(D, D, device=dev, dtype=torch.float64), torch.zeros(D, 1, device=dev, dtype=torch.float64), []
            for e in range(len(k)):
                M.append(torch.linalg.solve(A + ridge * torch.eye(D, device=dev, dtype=torch.float64), b))
                A, b = A + d[e].T @ solved[e, :, :-1], b + d[e].T @ solved[e, :, -1:]
            claim = k @ torch.stack(M)
            said = (claim[:, :700] - claim[:, -1:]) * steps / (steps - 1)
            line = f"{name}, first doubt 1/{ridge:g}"
            for lo, hi in BLOCKS.values():
                t, miss = togo[lo:hi], (togo - said)[lo:hi]
                line += f" | {miss.square().mean() / t.var():9.3f} ({(miss - miss.mean(1, keepdim=True)).square().mean() / (t - t.mean(1, keepdim=True)).square().mean():.4f})"
            print(line, flush=True)


def tried():
    """At one body state: how sure the memory is of the act that was lived and of others, and how that changes as the life goes on."""
    x = np.load(LIFE)[:500_000]
    obs, act = (torch.from_numpy(x[n].copy()).to(dev).double() for n in ("obs", "action"))
    z = torch.cat([obs[:, :8].sin(), obs[:, :8].cos(), obs[:, 8:], act], 1)
    mean, sd = z[:25000].mean(0), z[:25000].std(0).clamp(min=1e-3)
    g = torch.Generator(dev).manual_seed(1)
    W = torch.randn(z.shape[1], D, device=dev, generator=g, dtype=torch.float32).double() / z.shape[1] ** 0.5
    c = 2 * torch.rand(D, device=dev, generator=g).double() - 1
    make = lambda z: nn.functional.normalize(nn.functional.elu(1.5 * ((z - mean) / sd) @ W + c), dim=1)  # noqa: E731
    k = make(z)
    print("median doubt k'Pk at the next episode's states: the act that will be lived | turned round | random; share of states where the random one is the more doubtful; and the lived ones seen from the state at 26k")
    first = None
    for e in (26, 50, 100, 200, 400):
        P = torch.linalg.inv(k[: e * T].T @ k[: e * T] + torch.eye(D, device=dev, dtype=torch.float64))
        first = P if first is None else first
        s = z[e * T : (e + 1) * T]
        q = [k[e * T : (e + 1) * T], make(torch.cat([s[:, :-6], -s[:, -6:]], 1)), make(torch.cat([s[:, :-6], 2 * torch.rand(T, 6, device=dev, dtype=torch.float64) - 1], 1))]
        w = [((v @ P) * v).sum(1) for v in q]
        print(f"{e:4}k  " + " | ".join(f"{v.median():.2e}" for v in w) + f"   {(w[2] > w[0]).double().mean():.2f}   {((q[0] @ first) * q[0]).sum(1).median():.2e}")


def hope():
    """What is left of the claim at birth: k' P w0 / k' w0, whatever was paid since. w0 claims the same at every state and act of the random steps."""
    x = np.load(LIFE)[:500_000]
    obs, act = (torch.from_numpy(x[n].copy()).to(dev).double() for n in ("obs", "action"))
    z = torch.cat([obs[:, :8].sin(), obs[:, :8].cos(), obs[:, 8:], act], 1)
    mean, sd = z[:25000].mean(0), z[:25000].std(0).clamp(min=1e-3)
    eye, shape = torch.eye(D, device=dev, dtype=torch.float64), torch.linalg.cholesky(claim_noise(T - 1, 1.0, z))
    for wide in (1.5, 4.0):  # how finely the keys tell states and acts apart
        g = torch.Generator(dev).manual_seed(1)
        W = torch.randn(z.shape[1], D, device=dev, generator=g, dtype=torch.float32).double() / z.shape[1] ** 0.5
        c = 2 * torch.rand(D, device=dev, generator=g).double() - 1
        make = lambda z: nn.functional.normalize(nn.functional.elu(wide * ((z - mean) / sd) @ W + c), dim=1)  # noqa: E731
        k = make(z)
        w0 = torch.linalg.solve(k[:25000].T @ k[:25000] + 1e-3 * eye, k[:25000].sum(0))[:, None]
        d = (k.view(-1, T, D)[:, :-1] - k.view(-1, T, D)[:, 1:])
        d = torch.linalg.solve_triangular(shape, d, upper=False)
        for rows in ("the claim itself", "differences, no discount"):
            for noise in (1.0, 100.0):
                line = f"keys x{wide:g}, {rows:25} noise {noise:5g}"
                for e in (25, 100, 200):
                    s = z[e * T : (e + 1) * T]
                    q = [k[e * T : (e + 1) * T], make(torch.cat([s[:, :-6], 2 * torch.rand(T, 6, device=dev, dtype=torch.float64) - 1], 1))]
                    R = k[: e * T] if rows == "the claim itself" else d[:e].flatten(0, 1)
                    P = torch.linalg.inv(R.T @ R / noise + eye)
                    gap = q[1] - q[0]
                    line += f" | {e:3}k " + " ".join(f"{((v @ P @ w0) / (v @ w0)).median():+.3f}" for v in q) + f"  {((q[1] @ P) * q[1]).sum(1).median().sqrt():.3f} {(((gap @ P) * gap).sum(1) / gap.square().sum(1)).median().sqrt():.3f}"
                print(line, flush=True)
    print("each block: share of the birth claim left at lived acts, at random acts; doubt (1 at birth, as a spread) at random acts, and of the difference between the random and the lived act")


def reread():
    """All links counted alike, the act at the next place read again from today's policy (the run's own saved weights), against the acts as lived."""
    x = np.load(LIFE)[:500_000]
    obs, act, pay = (torch.from_numpy(x[n].copy()).to(dev) for n in ("obs", "action", "pay"))
    state, pay = torch.cat([obs[:, :8].sin(), obs[:, :8].cos(), obs[:, 8:]], 1), pay.double().view(-1, T, 1)
    togo, left_ = pay.flip(1).cumsum(1).flip(1)[:, :700], torch.arange(T, T - 700, -1, device=dev)[:, None].double()
    z0 = torch.cat([state, act], 1)[:25000]
    mean, sd = z0.mean(0), z0.std(0).clamp(min=1e-3)
    elu, l1 = nn.functional.elu, lambda v: v / v.abs().mean(-1, keepdim=True).clamp(min=1e-8)
    line = lambda p, n, v: v @ p[n + ".weight"].T + p[n + ".bias"]  # noqa: E731

    def body(p, s):
        return l1(line(p, "zs3", elu(line(p, "zs2", elu(line(p, "zs1", s))))))

    def random_keys(width):
        g = torch.Generator(dev).manual_seed(1)
        W, c = torch.randn(31, width, device=dev, generator=g) / 31**0.5, 2 * torch.rand(width, device=dev, generator=g) - 1
        return lambda saved, s, a: nn.functional.normalize(elu(1.5 * ((torch.cat([s, a], 1) - mean) / sd) @ W + c).double(), dim=1)

    def trained(saved, s, a):
        p = saved["fixed_encoder"]
        return nn.functional.normalize(line(p, "zsa3", elu(line(p, "zsa2", elu(line(p, "zsa1", torch.cat([body(p, s), a], 1)))))).double(), dim=1)

    def policy(saved, s):
        p, want = saved["actor"], saved["want"].expand(len(s), -1)
        a = l1(line(p, "l0", torch.cat([s, want], 1)))
        a = line(p, "l1", torch.cat([a, body(saved["fixed_encoder"], s), want], 1)).relu()
        return line(p, "l3", line(p, "l2", a).relu()).tanh()

    moments = range(50, 500, 25)
    saves = {}
    for c in moments:
        m = torch.load(LIFE.replace("steps.npy", f"pay_{c * T}.cleanrl_model"), map_location=dev, weights_only=False)
        saves[c] = {k: ({n: v.to(dev).float() for n, v in m[k].items()} if isinstance(m[k], dict) else torch.as_tensor(m[k], device=dev).float()) for k in ("actor", "fixed_encoder", "want")}
    today = {c: policy(saves[c], state[: (c + 5) * T]) for c in moments}
    print("check: rms of lived act less the saved policy's, in the 1000 steps after it was saved:", " ".join(f"{(today[c][c * T : (c + 1) * T] - act[c * T : (c + 1) * T]).square().mean().sqrt():.2f}" for c in moments))
    groups = {"50, 75k": (50, 75), "100-175k": range(100, 200, 25), "200-475k": range(200, 500, 25)}
    shared = torch.linalg.cholesky(claim_noise(T - 1, 1.0, pay))
    print("unexplained share of the pay to the episode's end over the five episodes after each moment, against their spread (inside episodes)", *groups)

    ahead = pay.clone()
    for t in range(T - 2, -1, -1):
        ahead[:, t] += 0.99 * ahead[:, t + 1]
    level = pay[:26].mean() / 0.01

    def score(name, said, togo=togo):
        out = f"{name:66}"
        for at in groups.values():
            e = torch.tensor([c + i for c in at for i in range(5)], device=dev)
            t, miss = togo[e], togo[e] - torch.cat([said[c] for c in at])
            out += f" | {miss.square().mean() / t.var():7.3f} ({(miss - miss.mean(1, keepdim=True)).square().mean() / (t - t.mean(1, keepdim=True)).square().mean():.4f})"
        print(out, flush=True)

    score("steps left x mean pay of the episode before", {c: torch.stack([pay[e - 1].mean() * left_ for e in range(c, c + 5)]) for c in moments})
    facts = {}
    for keys_name, make, width in (("256 random", random_keys(256), 256), ("1024 random", random_keys(1024), 1024), ("TD7's", trained, 256)):
        eye = torch.eye(width + 1, device=dev, dtype=torch.float64)
        forms = [(again, noise, half) for again in (False, True) for noise in ("pay", "claim") for half in (None, 3)]
        forms99 = [(again, how, half) for again in (False, True) for how in ("least error", "instrument") for half in (None, 3)]
        said, said99, facts[keys_name] = {f: {} for f in forms}, {f: {} for f in forms99}, []
        for c in moments:
            sums = {f: [0 * eye, 0 * eye[:, :1]] for f in forms}
            plain, apart, moved, apart_now = torch.eye(width, device=dev, dtype=torch.float64), 0.0, 0.0, None
            disc = {g: [0 * eye[:-1, :-1], 0 * eye[:-1, :1]] for g in forms99}
            for lo in range(0, c, 25):
                s = slice(lo * T, (lo + 25) * T)
                k, new = make(saves[c], state[s], act[s]).view(25, T, width), make(saves[c], state[s], today[c][s]).view(25, T, width)
                plain += (k.mT @ k).sum(0)
                apart_now = ((k[:, 1:] - new[:, 1:]).square().sum() / (k[:, 1:] - k[:, :-1]).square().sum()).item()
                apart = apart_now if lo == 0 else apart
                for again in (False, True):
                    rows = torch.cat([k[:, :-1] - (new if again else k)[:, 1:], torch.ones(25, T - 1, 1, device=dev, dtype=torch.float64), pay[lo : lo + 25, :-1]], 2)
                    for noise in ("pay", "claim"):
                        r = torch.linalg.solve_triangular(shared, rows, upper=False) if noise == "claim" else rows
                        for half in (None, 3):
                            weight = 0.5 ** ((c - 1 - torch.arange(lo, lo + 25, device=dev)) / (2 * half)) if half else torch.ones(25, device=dev)
                            q = (r * weight[:, None, None]).flatten(0, 1)
                            sums[again, noise, half][0] += q[:, :-1].T @ q[:, :-1]
                            sums[again, noise, half][1] += q[:, :-1].T @ q[:, -1:]
                for again, how, half in forms99:
                    d = (k[:, :-1] - 0.99 * (new if again else k)[:, 1:]).flatten(0, 1)
                    weight = (0.5 ** ((c - 1 - torch.arange(lo, lo + 25, device=dev)) / half) if half else torch.ones(25, device=dev)).repeat_interleave(T - 1)[:, None]
                    z = (d if how == "least error" else k[:, :-1].flatten(0, 1)) * weight
                    disc[again, how, half][0] += z.T @ d
                    disc[again, how, half][1] += z.T @ (pay[lo : lo + 25, :-1].flatten(0, 1) - 0.01 * level)
            s = slice(c * T, (c + 5) * T)
            k = make(saves[c], state[s], act[s])
            for f, (A, b) in sums.items():
                w = torch.linalg.solve(A + 1e-3 * eye, b)
                rest = (k @ w[:-1]).view(5, T, 1)
                said[f][c] = rest[:, :700] - rest[:, -1:] + w[-1] * left_
            for g, (A, b) in disc.items():
                said99[g][c] = level + (k @ torch.linalg.solve(A + 1e-3 * eye[:-1, :-1], b)).view(5, T, 1)[:, :700]
            P = torch.linalg.inv(plain)
            other = make(saves[c], state[s], 2 * torch.rand(5 * T, 6, device=dev) - 1)
            facts[keys_name].append((c, apart, apart_now, ((k @ P) * k).sum(1).median().item(), ((other @ P) * other).sum(1).median().item()))
        for f in forms:
            score(f"{keys_name} keys, next act {'of today' if f[0] else 'as lived'}, noise on the {f[1]}, half {f[2]}", said[f])
        for f in forms99:
            score(f"  discount .99: {keys_name}, {'of today' if f[0] else 'as lived'}, {f[1]}, half {f[2]}", said99[f], ahead[:, :700])
    print("next key less the one today's policy would give, over the step of the key, in squares: first 25 episodes, last 25; doubt at lived acts, at random acts")
    for name, rows in facts.items():
        for c, a, b, u, v in rows:
            if c in (50, 100, 200, 400):
                print(f"{name:12} {c}k  {a:.2f} {b:.2f}   {u:.1e} {v:.1e}  ratio {v / u:.1f}")


class Net(nn.Module):
    def __init__(self, inp, out, wide=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inp, wide), nn.ELU(), nn.Linear(wide, wide), nn.ELU(), nn.Linear(wide, out))

    def forward(self, x):
        return self.body(x)


def key(net, state, act):
    return nn.functional.normalize(net(torch.cat([state, act], -1)), dim=-1)


GAMMA, NOISE = 0.99, 1e-2


def update(keys, policy, state, act, seen, pay, M, P, W, Q):
    """Both halves of a stretch: body (key k_j, 17 changes) and worth (key k_j - gamma k'_j+1, pay), each foretold from every earlier state; and the policy's climb."""
    B, S = act.shape[:2]
    k = key(keys, state[:, :-1], act)
    following = key(keys, state[:, 1:], policy(state[:, 1:]).tanh().detach())
    later = torch.ones(S, S, device=dev).tril(-1)[..., None] / (B * S * (S - 1) / 2)
    loss = 0.0
    for q, y, m, p in ((k, seen, M, P), (k - GAMMA * following, pay, W, Q)):
        L, white, _ = stretch(m, p, q, y, NOISE)
        loss = loss + (errors_foretold(m, q, y, L, white).square().mean(-1, keepdim=True) * later).sum()
        if y is pay:
            w = after(m, p, q, L, white)[0].detach()
    frozen = {n: v.detach() for n, v in keys.named_parameters()}
    a = policy(state[:, :-1]).tanh()
    climb = nn.functional.normalize(torch.func.functional_call(keys, frozen, torch.cat([state[:, :-1], a], -1)), dim=-1) @ w
    return loss - climb.mean()


def cost():
    check()
    print(torch.cuda.get_device_name())
    for B, S in ((16, 256), (16, 512), (8, 1000), (32, 512)):
        keys, policy = Net(31, D).to(dev), Net(25, 6).to(dev)
        opt = torch.optim.Adam([*keys.parameters(), *policy.parameters()], lr=3e-4, fused=True)
        state, act = torch.randn(B, S + 1, 25, device=dev), torch.rand(B, S, 6, device=dev) * 2 - 1
        seen, pay = torch.randn(B, S, 17, device=dev), torch.randn(B, S, 1, device=dev)
        M, W, P = torch.zeros(B, D, 17, device=dev), torch.zeros(B, D, 1, device=dev), torch.eye(D, device=dev).expand(B, D, D).contiguous()
        torch.cuda.reset_peak_memory_stats()
        for i in range(120):
            if i == 20:
                torch.cuda.synchronize()
                t = time.perf_counter()
            update(keys, policy, state, act, seen, pay, M, P, W, P).backward()
            opt.step()
            opt.zero_grad(set_to_none=False)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 10
        print(f"update, {B} stretches of {S}, not compiled: {ms:.2f} ms, {1e3 * ms / B / S:.2f} us a step read, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    keys, policy = Net(31, D).to(dev), Net(25, 6).to(dev)
    state, act, seen, pay = (torch.randn(500, T, n, device=dev) for n in (25, 6, 17, 1))
    for _ in range(4):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            A, b, C, c = (torch.empty(500, D, n, device=dev) for n in (D, 17, D, 1))
            for e in range(0, 500, 50):
                s = slice(e, e + 50)
                k, n = key(keys, state[s], act[s]), key(keys, state[s], policy(state[s]).tanh())
                d = k[:, :-1] - GAMMA * n[:, 1:]
                A[s], b[s], C[s], c[s] = k.mT @ k, k.mT @ seen[s], d.mT @ d, d.mT @ pay[s, :-1]
            for x in (A, b, C, c):  # each episode's sum fades into the next
                for e in range(1, 500):
                    x[e] += 0.93 * x[e - 1]
            eye = NOISE * torch.eye(D, device=dev)
            for G, h in ((A, b), (C, c)):
                L = torch.linalg.cholesky(G + eye)
                torch.cholesky_solve(h, L), torch.cholesky_inverse(L)
        torch.cuda.synchronize()
        print(f"states at the starts of 500 episodes rebuilt from the whole life: {1e3 * (time.perf_counter() - t):.0f} ms", flush=True)
    k, P = np.random.randn(D).astype(np.float32) / D**0.5, np.eye(D, dtype=np.float32)
    t = time.perf_counter()
    for _ in range(20000):
        g = P @ k
        g /= 1e-2 + k @ g
        P -= np.outer(g, k @ P) * 1e-6
    print(f"one write while living, on the processor: {(time.perf_counter() - t) / 20000 * 1e6:.0f} us")


def two_layers(net, policy, state, act, seen, pay, M, P, W, Q, shape):
    """Layer 1 foretells what is seen next. Layer 2 is asked with body, act, acts left and layer 1's answer with its doubt, and foretells the pay to come. Each from every earlier state of the stretch."""
    first, second = net
    B, S = act.shape[:2]
    k = nn.functional.normalize(first(torch.cat([state, act], -1)), dim=-1)
    L, white, _ = stretch(M, P, k, seen, NOISE)
    later = torch.ones(S - 1, S - 1, device=dev).tril(-1)[..., None] / (B * (S - 1) * (S - 2) / 2)
    loss = (errors_foretold(M, k, seen, L, white).square().mean(-1, keepdim=True)[:, 1:, 1:] * later).sum()
    kP = k @ P
    said = k @ M + L.tril(-1) @ white  # the answer at step j, and P k there, from the rows before j
    doubt = kP - L.tril(-1) @ torch.linalg.solve_triangular(L, kP, upper=False)
    q = second(torch.cat([state, act, said, doubt], -1))
    d, pay = q[:, :1] - q[:, 1:], pay[:, :-1].cumsum(1)  # all that was paid since the stretch began is what the claim fell by
    L, white, _ = stretch(W, Q, d, pay, NOISE, shape)
    loss = loss + (errors_foretold(W, d, pay, L, white).square() * later).sum()
    w = after(W, Q, d, L, white)[0].detach()
    held = [{n: v.detach() for n, v in part.named_parameters()} for part in net]
    a = policy(torch.cat([state, said.detach(), doubt.detach()], -1)).tanh()
    k = nn.functional.normalize(torch.func.functional_call(first, held[0], torch.cat([state, a], -1)), dim=-1)
    q = torch.func.functional_call(second, held[1], torch.cat([state, a, k @ M, k @ P], -1))
    return loss - (q @ w).mean()


def design():
    print(torch.cuda.get_device_name())
    for B, S in ((16, 256), (8, 512)):
        net, policy = (Net(32, D).to(dev), Net(32 + 19 + D, D).to(dev)), Net(26 + 19 + D, 6).to(dev)
        opt = torch.optim.Adam([p for part in (*net, policy) for p in part.parameters()], lr=3e-4, fused=True)
        state, act = torch.randn(B, S, 26, device=dev), torch.rand(B, S, 6, device=dev) * 2 - 1
        seen, pay = torch.randn(B, S, 19, device=dev), torch.randn(B, S, 1, device=dev)
        M, W, P = torch.zeros(B, D, 19, device=dev), torch.zeros(B, D, 1, device=dev), torch.eye(D, device=dev).expand(B, D, D).contiguous()
        shape = torch.eye(S - 1, device=dev) + 1
        torch.cuda.reset_peak_memory_stats()
        for i in range(120):
            if i == 20:
                torch.cuda.synchronize()
                t = time.perf_counter()
            two_layers(net, policy, state, act, seen, pay, M, P, W, P, shape).backward()
            opt.step()
            opt.zero_grad(set_to_none=False)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 10
        print(f"update, two layers, {B} stretches of {S}, not compiled: {ms:.2f} ms, {1e3 * ms / B / S:.2f} us a step read, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    state, act, seen, pay = (torch.randn(500, T, n, device=dev) for n in (26, 6, 19, 1))
    eye, shape = NOISE * torch.eye(D, device=dev), torch.linalg.cholesky(torch.eye(T - 1, device=dev) + 1)
    for _ in range(4):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            k = nn.functional.normalize(net[0](torch.cat([state, act], -1)), dim=-1)
            A, b = (k.mT @ k).cumsum(0), (k.mT @ seen).cumsum(0)
            L = torch.linalg.cholesky(A.roll(1, 0).index_fill(0, torch.zeros(1, dtype=torch.long, device=dev), 0) + eye)
            P, M = NOISE * torch.cholesky_inverse(L), torch.cholesky_solve(b.roll(1, 0).index_fill(0, torch.zeros(1, dtype=torch.long, device=dev), 0), L)
            G, c = [], []
            for e in range(0, 500, 50):
                s = slice(e, e + 50)
                l, white, _ = stretch(M[s], P[s], k[s], seen[s], NOISE)
                kP = k[s] @ P[s]
                q = net[1](torch.cat([state[s], act[s], k[s] @ M[s] + l.tril(-1) @ white, kP - l.tril(-1) @ torch.linalg.solve_triangular(l, kP, upper=False)], -1))
                d = torch.linalg.solve_triangular(shape, torch.cat([q[:, :1] - q[:, 1:], pay[s, :-1].cumsum(1)], -1), upper=False)
                G.append(d[..., :-1].mT @ d[..., :-1])
                c.append(d[..., :-1].mT @ d[..., -1:])
            L = torch.linalg.cholesky(torch.cat(G).cumsum(0) + eye)
            torch.cholesky_solve(torch.cat(c).cumsum(0), L), torch.cholesky_inverse(L)
        torch.cuda.synchronize()
        print(f"two layers rebuilt over 500 episodes, every read as it was at its step: {1e3 * (time.perf_counter() - t):.0f} ms", flush=True)


if __name__ == "__main__":
    {"writes": writes, "change": change, "trace": trace, "rate": rate, "pieces": pieces, "claims": claims, "split": split, "life": life, "slow": lambda: life(True), "left": left, "tried": tried, "hope": hope, "reread": reread, "cost": cost, "design": design}[sys.argv[1]]()
