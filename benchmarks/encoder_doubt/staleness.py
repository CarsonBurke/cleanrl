"""Does an encoder that is some episodes old fit worse than the newest one?

Changing the belief's encoder less often cuts the doubt that comes back (measure.py), but its features are then older than the data. Here a
ridge readout is fitted on the whole stored life with the encoder of L episodes ago, and predicts the change of the state and the
reward in the next episode, which neither the readout nor the encoder has seen. Error is relative to the newest encoder's.

Written before the run: age L is harmless if the error grows by at most 5% on both, in the mean of the log ratio.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from measure import C, CHUNK, Networks

AGES = (0, 1, 2, 5, 10, 20, 50, 100)
STRIDE = 10  # episodes between tests


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "staleness.npz")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    nets = Networks(args.run, torch.device("cuda"))
    lived, count = nets.swaps[:, 0], len(nets.swaps)
    ends = [k for k in range(count) if k + 1 == count or lived[k + 1] != lived[k]]
    s, a = nets.state_dim, nets.action_dim

    def pairs(w, rows):
        phi = nets.phi(w, rows[:, :s], rows[:, s : s + a]).double()
        return phi, torch.cat([rows[:, s + a : 2 * s + a] - rows[:, :s], rows[:, -2:-1]], 1).double()

    table, steps = [], []
    for e in range(max(AGES), len(ends) - 1, STRIDE):
        n, end = int(lived[ends[e]]), int(lived[ends[e + 1]])
        errors = []
        for age in AGES:
            w = nets.load(ends[e - age])
            G = B = 0
            for rows in nets.life[:n].split(CHUNK):
                phi, y = pairs(w, rows)
                G, B = G + phi.T @ phi, B + phi.T @ y
            ridge = G.trace() / n / C
            readout = torch.linalg.solve(G + ridge * torch.eye(len(G), dtype=G.dtype, device=G.device), B)
            phi, y = pairs(w, nets.life[n:end])
            miss = (phi @ readout - y).square().mean(0)
            spread = y.var(0)
            errors.append(torch.stack([(miss[:-1] / spread[:-1]).mean(), miss[-1] / spread[-1]]))
        table.append(torch.stack(errors).cpu().numpy())
        steps.append(n)
    table = np.array(table)
    np.savez(args.out, errors=table, steps=np.array(steps), ages=np.array(AGES))
    ratio = np.log(table / table[:, :1])
    print(f"{len(table)} tests; unexplained share with the newest encoder: state change {np.median(table[:, 0, 0]):.4f}, reward {np.median(table[:, 0, 1]):.4f}")
    print("error over the newest encoder's: geometric mean (second half of the life), standard error of the log ratio")
    half = len(ratio) // 2
    for i, age in enumerate(AGES):
        cells = [f"{np.exp(ratio[:, i, j].mean()):6.3f} ({np.exp(ratio[half:, i, j].mean()):6.3f}) +- {ratio[:, i, j].std() / len(ratio) ** 0.5:.3f}" for j in range(2)]
        print(f"age {age:>3}   state {cells[0]}   reward {cells[1]}")


if __name__ == "__main__":
    main()
