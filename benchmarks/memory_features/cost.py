"""What each way costs on the GPU: one write, reading 256 claims with widths, one swap. See RESULTS.md. Other jobs share the card.

usage (repo root): python benchmarks/memory_features/cost.py
"""

import sys
import time

import numpy as np
import torch

sys.path.insert(0, "benchmarks/memory_features")
from common import DEVICE, LAYERS, TAPE, Net, tape  # noqa: E402


class Took(tuple):
    def __format__(self, spec):
        return f"{self[0]:{spec}} (least {self[1]:{spec}})"


def clock(f, n):
    """median milliseconds, and the least: other jobs take turns on the card, so the least is nearer to a free one"""
    f(), torch.cuda.synchronize()
    took = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        took.append(1000 * (time.perf_counter() - t))
    return Took((np.median(took), min(took)))


if __name__ == "__main__":
    for d in (32, 64, 128, 256, 1024):
        for kind in (torch.float32, torch.float64):
            P, W = torch.eye(d, device=DEVICE, dtype=kind), torch.zeros(d, 18, device=DEVICE, dtype=kind)
            x, y = torch.randn(d, device=DEVICE, dtype=kind) / d**0.5, torch.randn(18, device=DEVICE, dtype=kind)
            many, ym, eye = torch.randn(1000, d, device=DEVICE, dtype=kind) / d**0.5, torch.randn(1000, 18, device=DEVICE, dtype=kind), torch.eye(1000, device=DEVICE, dtype=kind)

            def one():
                h = P @ x
                g = h / (1 + x @ h)
                W.addr_(g, y - x @ W)
                P.addr_(g, h, alpha=-1)

            def block():
                h = P @ many.T
                R = torch.linalg.cholesky(eye + many @ h)
                k = torch.linalg.solve_triangular(R, h.T, upper=False)
                W.add_(k.T @ torch.linalg.solve_triangular(R, ym - many @ W, upper=False))
                P.sub_(k.T @ k)

            batch = many[:256]
            read = lambda: (batch @ W, ((batch @ P) * batch).sum(1).sqrt())  # noqa: E731, B023
            print(f"d={d:4d} {str(kind)[6:]}: one write {clock(one, 200):.3f} ms, 1000 steps at once {clock(block, 20):.2f} ms, 256 claims with widths {clock(read, 200):.3f} ms", flush=True)
    steps, net = tape(), Net(TAPE / "step_1000000.cleanrl_model", False)
    old = Net(TAPE / "step_900000.cleanrl_model", False)
    state, action, y = (torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE) for a in (steps["state"], steps["action"], steps["pay"][:, None]))

    @torch.no_grad()
    def layers(net, s, a, only):
        zs = net.encoder.zs(s)
        zsa = net.encoder.zsa(zs, a)
        h = torch.cat([net.critic.q0(torch.cat([s, a], 1)).view(len(s), 2, 256).transpose(0, 1), torch.cat([zsa, zs], 1).expand(2, -1, -1)], 2)
        h = torch.nn.functional.elu(net.critic.q2(torch.nn.functional.elu(net.critic.q1(h))))
        return h[0] if only else torch.cat([zs, zsa, h[0], h[1]], 1)

    turn = torch.linalg.qr(torch.randn(1024, 256, device=DEVICE))[0]

    def rebuild(n, how):
        G = c = 0
        d = 1024 if how == "all" else 256
        for i in range(0, n, 50000):
            h = layers(net, state[i : min(i + 50000, n)], action[i : min(i + 50000, n)], how == "critic")
            if how == "projected":
                h = h @ turn
            h, t = h.double(), y[i : min(i + 50000, n)].double()
            G, c = G + h.T @ h, c + h.T @ t
        P = torch.cholesky_inverse(torch.linalg.cholesky(G + torch.eye(d, device=DEVICE).double()))
        return P, P @ c

    def carry(n):
        a, b = layers(old, state[:n], action[:n], True).double(), layers(net, state[:n], action[:n], True).double()
        eye = torch.eye(256, device=DEVICE).double()
        A = torch.linalg.solve(a.T @ a + 1e-6 * eye, a.T @ b)
        P = torch.cholesky_inverse(torch.linalg.cholesky(A.T @ eye @ A + eye))
        return P

    for n in (10000, 100000, 1000000):
        print(f"rebuild from {n} steps: critic layer {clock(lambda: rebuild(n, 'critic'), 3):.0f} ms, all layers to 256 {clock(lambda: rebuild(n, 'projected'), 3):.0f} ms, all 1024 {clock(lambda: rebuild(n, 'all'), 3):.0f} ms", flush=True)  # noqa: B023
    for n in (2000, 100000):
        print(f"carry by a map from {n} steps: {clock(lambda: carry(n), 5):.0f} ms", flush=True)  # noqa: B023
