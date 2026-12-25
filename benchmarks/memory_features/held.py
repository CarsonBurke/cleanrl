"""Added after the first results: why a map fitted on every stored step still made the memory too sure after eight swaps. See RESULTS.md.
Planted truth as in ways.py. Three ways to go on at a swap: rebuild; carry by a map fitted from the old network's features; carry by a map fitted from the features the memory holds, which after the first swap are no longer those of any network.
Also what each swap gives back in log det P.

usage (repo root): python benchmarks/memory_features/held.py OUT.json DATA
"""

import json
import sys

import torch

sys.path.insert(0, "benchmarks/memory_features")
from common import DEVICE, take  # noqa: E402
from ways import CHUNK, Learned, even, load  # noqa: E402


def features(phi, s):
    return torch.cat([phi(take(s, slice(i, i + CHUNK))) for i in range(0, len(s["y"]), CHUNK)])


if __name__ == "__main__":
    out, name = sys.argv[1], sys.argv[2]
    nets, stretches = load(name)
    stretches = stretches[: len(nets)]
    g, results = torch.Generator(device=DEVICE).manual_seed(2), {}
    for layer in ("critic 1", "zsa"):
        lam, d = 0.01, 257
        eye = torch.eye(d, device=DEVICE).double()
        x = []  # x[j]: features of network j on all steps up to the end of its stretch
        for j, net in enumerate(nets):
            phi = Learned([layer])
            phi.use(net, even(stretches[j], 20000, 0))
            x.append(torch.cat([features(phi, s) for s in stretches[: j + 1]]))
        ends = [len(p) for p in x]
        theta = torch.randn(d, 20, generator=g, device=DEVICE).double() / lam**0.5
        xi = torch.randn(ends[-1], 20, generator=g, device=DEVICE).double()
        y = x[-1] @ theta + xi

        # log det of the evidence: gained within the stretches, given back at the swaps
        det = lambda p: float(torch.linalg.slogdet(p.T @ p + lam * eye)[1])  # noqa: E731
        gained = [det(x[0]) - det(x[0][:0])] + [det(x[j]) - det(x[j][: ends[j - 1]]) for j in range(1, len(x))]
        given = [det(x[j - 1]) - det(x[j][: ends[j - 1]]) for j in range(1, len(x))]
        print(f"{layer}: log det gained {[round(v) for v in gained]}, given back at swaps {[round(v) for v in given]}, one memory of the last network {det(x[-1]) - det(x[-1][:0]):.0f}", flush=True)

        results[layer] = dict(gained=gained, given=given)
        for how in ("rebuild", "from the old network", "from what is held"):
            held, rests = x[0], []
            for j in range(1, len(x)):
                n = ends[j - 1]
                if how == "rebuild":
                    held = x[j]
                    continue
                a, b = (x[j - 1] if "network" in how else held), x[j][:n]
                A = torch.linalg.solve(a.T @ a + 1e-9 * n / d * eye, a.T @ b)
                rests.append(float((b - a @ A).square().sum(1).mean()))
                held = torch.cat([held @ A, x[j][n:]])
            L = held.T @ held + lam * eye
            size = lambda z: float((z * torch.linalg.solve(L, z)).sum(0).mean())  # noqa: E731, B023   largest squared claim error in units of the width, over all directions
            miss = (x[-1] - held) @ theta
            C = held.T @ (x[-1] - held)
            table = C.T @ torch.linalg.solve(L, C)  # the amount for a readout of known length but unknown direction: trace and largest eigenvalue
            r = dict(allowance=size(held.T @ y - L @ theta), noise=size(held.T @ xi), prior=size(lam * theta), miss=size(held.T @ miss), whole=float(miss.square().sum(0).mean()), table=float((theta.square().sum(0).mean()) * table.trace()), worst=float(theta.square().sum(0).mean() * torch.linalg.eigvalsh(table)[-1]), rests=rests)
            results[layer][how] = r
            print(f"{layer} | {how:22s} | " + " | ".join(f"{k} {v:.4g}" for k, v in r.items() if k != "rests"), flush=True)
        del x
    json.dump(results, open(out, "w"))
