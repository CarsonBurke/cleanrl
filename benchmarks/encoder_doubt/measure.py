"""How much doubt comes back when TD7 changes its encoder?

Reads a tape written by cleanrl/td7/encoderdoubt/td7_encoder_tape_v1.py. phi = last hidden layer of the fixed encoder plus a constant,
G = sum of phi phi' over the stored life, room = log det(I + c T G T') = how far log det P has fallen from the prior. T is a linear map
that fixes the scale of an encoder's features; it is computed at the encoder's own change, from the life stored by then, and kept.

  fall     room gained by new data under an unchanged encoder
  rise     room lost at an encoder change on the same stored life (this is what `swell` charges)
  drop     room gained at an encoder change on the same stored life (never credited)

The same three are measured for the doubt log(1 + phi' P phi / v) at single state-action pairs: taken ones, uniformly random actions and
random corners of the action box, on states drawn from the life so far. Thresholds: RESULTS.md, written before the run.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

C = 100.0  # p / v in normalized features; the info/snr of td7_infogain_v1_control at mid life
SCALES = ("mean_c100", "mean_c10", "mean_c1000", "centred", "random_steps", "fixed_once", "refit_noise", "unit_rows")
EVERY = (1, 2, 5, 10, 20, 50, 100)  # episodes between encoder changes
STATES, ACTIONS, CHUNK = 2048, 8, 65536
SETTLED = 0.05  # leverage above which the proof's bonus alone reaches the cap on an episode's pay


class Networks:
    def __init__(self, folder, device):
        meta = json.loads((folder / "tape.json").read_text())
        self.layout, self.device = meta["layout"], device
        self.state_dim, self.action_dim = meta["state_dim"], meta["action_dim"]
        self.size = sum(int(np.prod(shape)) for _, shape in self.layout)
        self.flat = np.memmap(folder / "encoders.f32", dtype=np.float32, mode="r").reshape(-1, self.size)
        self.life = torch.from_numpy(np.fromfile(folder / "life.f32", dtype=np.float32).reshape(-1, meta["row_dim"])).to(device)
        self.swaps = np.fromfile(folder / "swaps.i64", dtype=np.int64).reshape(-1, 2)

    def load(self, k):
        flat, out, at = torch.from_numpy(self.flat[k].copy()).to(self.device), {}, 0
        for name, shape in self.layout:
            n = int(np.prod(shape))
            out[name], at = flat[at : at + n].view(shape), at + n
        return out

    def zs(self, w, state):
        h = F.elu(F.linear(state, w["zs1.weight"], w["zs1.bias"]))
        h = F.linear(F.elu(F.linear(h, w["zs2.weight"], w["zs2.bias"])), w["zs3.weight"], w["zs3.bias"])
        return h / h.abs().mean(-1, keepdim=True).clamp(min=1e-8)

    def phi(self, w, state, action):
        h = F.elu(F.linear(torch.cat([self.zs(w, state), action], 1), w["zsa1.weight"], w["zsa1.bias"]))
        return F.pad(F.elu(F.linear(h, w["zsa2.weight"], w["zsa2.bias"])), (0, 1), value=1.0)

    def grams(self, w, lo, hi):
        """(2, d, d): sums of phi phi' over rows lo..hi, plain and with every phi at length one. Double precision."""
        out = 0
        for rows in self.life[lo:hi].split(CHUNK):
            phi = self.phi(w, rows[:, : self.state_dim], rows[:, self.state_dim : self.state_dim + self.action_dim])
            both = torch.stack([phi, F.normalize(phi, dim=1)]).double()
            out = out + both.mT @ both
        return out

    def snr(self, w, lo, hi):
        """Spread of the next embedding over the error of its prediction on rows the encoder has not trained on."""
        rows, s, a = self.life[lo:hi], self.state_dim, self.action_dim
        hidden = self.phi(w, rows[:, :s], rows[:, s : s + a])[:, :-1]
        error = F.linear(hidden, w["zsa3.weight"], w["zsa3.bias"]) - self.zs(w, rows[:, s + a : 2 * s + a])
        sample = self.life[: lo : max(lo // 16384, 1)]
        return (self.zs(w, sample[:, s + a : 2 * s + a]).var(0).mean() / error.square().mean()).item()


def maps(gram, start, n, n0, first, noise):
    """(len(SCALES), d, d): T with room = log det(I + T G T'). ``start`` is the gram of the random first steps under the same encoder."""
    d = gram.shape[-1]
    eye = torch.eye(d, dtype=gram.dtype, device=gram.device)
    scale = gram.trace() / n
    mean = gram[:, -1] / n
    centred = eye.clone()
    centred[:-1, -1] = -mean[:-1]
    spread = (centred @ gram @ centred.T).diagonal()[:-1].sum() / n
    centred[:-1] /= spread.sqrt()
    second = start / n0
    white = torch.linalg.solve_triangular(torch.linalg.cholesky(second + 1e-4 * second.trace() / d * eye), eye, upper=False) / d**0.5
    unit = eye / scale.sqrt()
    return torch.stack([C**0.5 * unit, (C / 10) ** 0.5 * unit, (C * 10) ** 0.5 * unit, C**0.5 * centred, C**0.5 * white,
                        (C / first) ** 0.5 * eye, noise**0.5 * unit, C**0.5 * eye])


def spread_grams(gram):
    return torch.cat([gram[:1].expand(len(SCALES) - 1, -1, -1), gram[1:]])


def factor(T, gram):
    A = T @ spread_grams(gram) @ T.mT
    return torch.linalg.cholesky(A + torch.eye(A.shape[-1], dtype=A.dtype, device=A.device))


def room(chol):
    return 2 * chol.diagonal(dim1=1, dim2=2).log().sum(1)


def leverage(chol, T, phi):
    """phi' P phi / v under the primary scale."""
    return torch.linalg.solve_triangular(chol[0], T[0] @ phi.double().T, upper=False).square().sum(0)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "doubt.npz")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    nets = Networks(args.run, device)
    lived, count = nets.swaps[:, 0], len(nets.swaps)
    ends = [k for k in range(count) if k + 1 == count or lived[k + 1] != lived[k]]  # the encoder each episode is lived with
    n0 = 25000  # uniformly random actions
    print(f"{count} encoders, {len(ends)} episodes after the first change, {len(nets.life)} steps, {nets.size} weights", flush=True)

    # Every encoder on the life stored at its own change.
    grams, Ts, own, noises = [], [], np.zeros((count, len(SCALES))), []
    per_swap = np.zeros((count, 2, len(SCALES)))  # room under the previous encoder and under the new one, same stored life
    last, first, at_end = None, None, set(ends)
    for k in range(count):
        w, n = nets.load(k), int(lived[k])
        start = nets.grams(w, 0, n0)
        gram = start + nets.grams(w, n0, n)
        first = first or (gram[0].trace() / n).item()
        # Only known after an episode has been lived with an encoder; the first change borrows the episode that follows it.
        noise = float(np.median(noises[-5:])) if noises else nets.snr(w, n, n + 1000)
        T = maps(gram[0], start[0], n, n0, first, noise)
        own[k] = room(factor(T, gram)).cpu()
        if last is not None:
            before, G, T_old, n_old = last
            if n > n_old:
                G = G + nets.grams(before, n_old, n)
            per_swap[k] = np.stack([room(factor(T_old, G)).cpu(), own[k]])
        last = (w, gram, T, n)
        if k in at_end:
            grams.append(gram)
            Ts.append(T)
            if n < len(nets.life):
                noises.append(nets.snr(w, n, min(n + 1000, len(nets.life))))
        if k % 400 == 0:
            print(f"encoder {k}: {n} steps, room {own[k, 0]:.1f}", flush=True)

    out = dict(lived=lived[ends], per_swap=per_swap, own=own, snr=np.array(noises), scales=np.array(SCALES), every=np.array(EVERY))
    d = grams[0].shape[-1]
    out["bound"] = d * np.log1p(C * lived[ends] / d)
    generator = torch.Generator(device).manual_seed(1)
    s, a = nets.state_dim, nets.action_dim
    for every in EVERY:
        rooms, points = [], []
        for e in range(every, len(ends), every):
            old, new = nets.load(ends[e - every]), nets.load(ends[e])
            n_old, n = int(lived[ends[e - every]]), int(lived[ends[e]])
            chol0 = factor(Ts[e - every], grams[e - every])
            chol1 = factor(Ts[e - every], grams[e - every] + nets.grams(old, n_old, n))
            chol2 = factor(Ts[e], grams[e])
            rooms.append(torch.stack([room(chol0), room(chol1), room(chol2)]).cpu().numpy())
            rows = nets.life[torch.randint(n, (STATES,), generator=generator, device=device)]
            many = rows[:, :s].repeat_interleave(ACTIONS, 0)
            uniform = torch.rand(len(many), a, generator=generator, device=device) * 2 - 1
            stats = []
            for state, action in ((rows[:, :s], rows[:, s : s + a]), (many, uniform), (many, uniform.sign())):
                f_old, f_new = nets.phi(old, state, action), nets.phi(new, state, action)
                l0, l1 = leverage(chol0, Ts[e - every], f_old), leverage(chol1, Ts[e - every], f_old)
                l2 = leverage(chol2, Ts[e], f_new)
                prior = (Ts[e][0] @ f_new.double().T).square().sum(0).log1p()
                change = l2.log1p() - l1.log1p()
                settled = l1 < SETTLED
                stats.append(torch.stack([
                    (l0.log1p() - l1.log1p()).mean(), change.clamp(min=0).mean(), (-change).clamp(min=0).mean(), l1.log1p().mean(),
                    l2.log1p().mean(), prior.mean(), settled.double().mean(), (settled & (l2 >= SETTLED)).double().mean(),
                    (l2 >= 2 * l1).double().mean(), l1.median(), l2.median(), l1.quantile(0.99), l2.quantile(0.99)]))
            points.append(torch.stack(stats).cpu().numpy())
        out[f"rooms_{every}"], out[f"points_{every}"] = np.array(rooms), np.array(points)
        print(f"change every {every} episodes: done", flush=True)
    np.savez(args.out, **out)
    report(out)


def account(before, data, after):
    fall, change = data - before, after - data
    return fall, np.maximum(-change, 0), np.maximum(change, 0)


def report(out):
    bound = out["bound"][-1]
    print(f"\nroom an entire life can hold, primary scale: {bound:.0f} nats; held-out snr quartiles {np.quantile(out['snr'], [0.25, 0.5, 0.75]).round(1)}")
    print("\nlog det P. R = summed rises / total fall; late = second half of the life; back = rises / fall by data")
    print(f"{'scale':>14} {'every':>5} {'total':>7} {'data':>8} {'rises':>8} {'drops':>8} {'R':>7} {'back':>7} {'late data':>9} {'late rises':>10} {'late back':>9}")
    for i, name in enumerate(SCALES):
        for every in out["every"]:
            r = out[f"rooms_{every}"][:, :, i]
            fall, rise, drop = account(r[:, 0], r[:, 1], r[:, 2])
            h = len(r) // 2
            total = r[-1, 2]  # at the last change of this row; a few episodes before the end for long intervals
            print(f"{name:>14} {every:>5} {total:7.0f} {fall.sum():8.1f} {rise.sum():8.1f} {drop.sum():8.1f} {rise.sum() / total:7.3f} {rise.sum() / fall.sum():7.2f} "
                  f"{fall[h:].sum():9.2f} {rise[h:].sum():10.2f} {rise[h:].sum() / fall[h:].sum():9.2f}")
        p = out["per_swap"][1:, :, i]
        rise = np.maximum(p[:, 0] - p[:, 1], 0).sum()
        print(f"{name:>14}  each {p[-1, 1]:7.0f} {'':8} {rise:8.1f} {np.maximum(p[:, 1] - p[:, 0], 0).sum():8.1f} {rise / p[-1, 1]:7.3f}   (every 250 updates)")
    r = out["rooms_1"][:, :, 0]
    fall, rise, drop = account(r[:, 0], r[:, 1], r[:, 2])
    print("\nprimary scale over the life, a change after every episode")
    print(f"{'steps':>8} {'total':>7} {'data':>8} {'rises':>8} {'drops':>8} {'R so far':>8}")
    for q in np.linspace(0, len(r) - 1, 11).astype(int)[1:]:
        print(f"{out['lived'][q + 1]:8d} {r[q, 2]:7.0f} {fall[:q + 1].sum():8.1f} {rise[:q + 1].sum():8.1f} {drop[:q + 1].sum():8.1f} {rise[:q + 1].sum() / r[q, 2]:8.3f}")
    print("\ndoubt at single pairs, in nats, primary scale. R = summed mean rises / (prior doubt - final doubt)")
    print(f"{'pairs':>8} {'every':>5} {'data':>9} {'rises':>9} {'drops':>9} {'R':>7} {'back':>8} {'late back':>9} {'settled':>8} {'reopened':>9} {'doubled':>8} {'med old':>9} {'med new':>9} {'p99 old':>9} {'p99 new':>9}")
    for j, name in enumerate(("taken", "uniform", "corners")):
        for every in out["every"]:
            p = out[f"points_{every}"][:, j]
            h = len(p) // 2
            late = p[h:].mean(0)
            print(f"{name:>8} {every:>5} {p[:, 0].sum():9.4f} {p[:, 1].sum():9.4f} {p[:, 2].sum():9.4f} {p[:, 1].sum() / (p[-1, 5] - p[-1, 4]):7.3f} "
                  f"{p[:, 1].sum() / p[:, 0].sum():8.2f} {p[h:, 1].sum() / p[h:, 0].sum():9.2f} {late[6]:8.4f} {late[7]:9.2e} {late[8]:8.4f} "
                  f"{late[9]:9.2e} {late[10]:9.2e} {late[11]:9.2e} {late[12]:9.2e}")


if __name__ == "__main__":
    main()
