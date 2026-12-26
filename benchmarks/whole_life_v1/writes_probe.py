"""How much of the coming writes can be foreseen? See WRITES.md, "The foreseeable part".
usage (repo root): python benchmarks/whole_life_v1/writes_probe.py OUT.pt RUN.pt ..."""

import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [".", "benchmarks/whole_life_v1"]
from writes import Lives, dev  # noqa: E402

FIRST, FIT, READ, LAST = 500, 10_000, 2_000, 8
STARTS = list(range(20_000, 200_000, 10_000))


def share(left, e):
    """Both (arm, rows, 18), in units of each number's own spread."""
    return (1 - left.square().sum((1, 2)) / e.square().sum((1, 2))).cpu()


def net_probe(x, y, steps=600):
    """One small network for each arm, stopped where the last fifth of the fit is told best. x: (arm, FIT + READ, inputs)"""
    A, _, n = x.shape
    g = torch.Generator(dev).manual_seed(1)
    sizes = [n, 256, 256, y.shape[-1]]
    w = [(torch.randn(A, i, o, device=dev, generator=g) / i**0.5 * (0.0 if o == sizes[-1] else 1.0)).requires_grad_() for i, o in zip(sizes, sizes[1:])]
    b = [torch.zeros(A, 1, o, device=dev, requires_grad=True) for o in sizes[1:]]
    opt = torch.optim.AdamW(w + b, lr=1e-3, weight_decay=1e-2, fused=True)

    def out(x):
        x = F.silu(torch.baddbmm(b[0], x, w[0]))
        x = F.silu(torch.baddbmm(b[1], x, w[1]))
        return torch.baddbmm(b[2], x, w[2])

    cut = FIT * 4 // 5
    best, kept = torch.full((A,), torch.inf, device=dev), torch.zeros(A, READ, y.shape[-1], device=dev)
    for s in range(steps + 1):
        if s % 25 == 0:
            with torch.no_grad():
                v = (out(x[:, cut:FIT]) - y[:, cut:FIT]).square().mean((1, 2))
                better = v < best
                best = torch.where(better, v, best)
                kept = torch.where(better[:, None, None], out(x[:, FIT:]), kept)
        at = torch.randint(0, cut, (512,), device=dev, generator=g)
        loss = (out(x[:, at]) - y[:, at]).square().mean((1, 2)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return kept


def ridge_probe(x, y):
    cut = FIT * 4 // 5
    x, y = F.pad(x, (0, 1), value=1.0).double(), y.double()
    G, B = x[:, :cut].mT @ x[:, :cut], x[:, :cut].mT @ y[:, :cut]
    H, C = x[:, :FIT].mT @ x[:, :FIT], x[:, :FIT].mT @ y[:, :FIT]
    eye = torch.eye(x.shape[-1], device=dev, dtype=torch.double)
    best, kept = None, None
    for lam in (10.0, 100.0, 1e3, 1e4, 1e5, 1e6):
        v = (x[:, cut:FIT] @ torch.linalg.solve(G + lam * eye, B) - y[:, cut:FIT]).square().mean((1, 2))
        said = x[:, FIT:] @ torch.linalg.solve(H + lam * eye, C)
        if best is None:
            best, kept = v, said
        else:
            kept = torch.where((v < best)[:, None, None], said, kept)
            best = torch.minimum(v, best)
    return kept.float()


def lasting(z, e):
    """The correction of one block of 500 steps, told from that of the block before. z: (arm, steps, inputs)"""
    A, T, n = z.shape
    g = torch.Generator(dev).manual_seed(2)
    f = 2**0.5 * torch.cos(z @ torch.randn(n, 256, device=dev, generator=g) / n**0.5 * 1.5 + 2 * np.pi * torch.rand(256, device=dev, generator=g)) / 16
    f, e = f.view(A, T // 500, 500, 256), e.reshape(A, T // 500, 500, -1)
    said = []
    for lam in (0.3, 3.0, 30.0, 300.0):
        M = torch.linalg.solve(f.mT @ f + lam * torch.eye(256, device=dev), f.mT @ e)
        said.append(f[:, 1:] @ M[:, :-1])
    said, e = torch.stack(said, 2), e[:, 1:]  # (arm, block, size, 500, 18)
    top, low = (said * e[:, :, None]).sum((3, 4)), said.square().sum((3, 4))
    out = []
    for b in range(20, e.shape[1]):  # factor and size from the 20 blocks before
        c = (top[:, b - 20 : b].sum(1) / low[:, b - 20 : b].sum(1)).clamp(min=0)
        gain = 2 * c * top[:, b - 20 : b].sum(1) - c.square() * low[:, b - 20 : b].sum(1)
        k = gain.argmax(1)
        arm = torch.arange(A, device=dev)
        left = e[:, b] - c[arm, k][:, None, None] * said[arm, b, k]
        out.append(torch.stack([left.square().sum((1, 2)), e[:, b].square().sum((1, 2))], -1))
    return torch.stack(out, 1).cpu()  # (arm, block from 21 on, left | whole)


def main(out, files):
    table = {}
    for name in files:
        x = torch.load(name, map_location="cpu", weights_only=False)
        lives = Lives([n for n, _ in x["names"]])
        for k in x["steps"]:
            s = x["steps"][k]
            T = s["one"].shape[1]
            i = torch.arange(FIRST, FIRST + T, device=dev)
            sd = lives.var1.sqrt()[:, None]
            e, said = s["one"].to(dev).float() / sd, s["said"].to(dev).float() / sd
            doubt = s["doubt"].to(dev).float().clamp(min=1e-6).log()[..., None]
            body = (lives.x[:, i] - lives.x[:, i].mean(1, keepdim=True)) / lives.x[:, i].std(1, keepdim=True).clamp(min=1e-3)
            past = torch.cat([F.pad(e, (0, 0, n, 0))[:, :T] for n in range(1, LAST + 1)], -1)
            z = torch.cat([body, lives.act[:, i]], -1)
            inputs = torch.cat([z, said, doubt, past], -1)
            near, line, size = [], [], []
            for w in STARTS:
                at = slice(w - FIRST - FIT, w - FIRST + READ)
                u, y = inputs[:, at], e[:, at]
                m, d = u[:, :FIT].mean(1, keepdim=True), u[:, :FIT].std(1, keepdim=True).clamp(min=1e-3)
                u, big = ((u - m) / d).clamp(-10, 10), y[:, :FIT].square().mean((1, 2), keepdim=True).sqrt()
                near.append(share(y[:, FIT:] - net_probe(u, y / big) * big, y[:, FIT:]))
                line.append(share(y[:, FIT:] - ridge_probe(u, y / big) * big, y[:, FIT:]))
                size.append(y[:, FIT:].square().mean((1, 2)).cpu())
            keep = T // 500 * 500
            table[name.split("/")[-1][:-3], k] = dict(names=x["names"], net=torch.stack(near, 1), ridge=torch.stack(line, 1), error=torch.stack(size, 1), lasting=lasting(z[:, :keep], e[:, :keep]))
            r = table[name.split("/")[-1][:-3], k]
            print(f"{name.split('/')[-1]:20s} {k:8s} net {r['net'].mean():+.3f} ridge {r['ridge'].mean():+.3f} lasting {1 - (r['lasting'][..., 0].sum(1) / r['lasting'][..., 1].sum(1)).mean():+.3f} error {r['error'].mean():.4f}", flush=True)
    torch.save(table, out)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main(sys.argv[1], sys.argv[2:])
