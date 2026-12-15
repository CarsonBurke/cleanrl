"""Measure the writable fraction of the fixed-input policy action Jacobian.

This is an optimistic subspace bound. It ignores coefficient nonnegativity
and credit assignment, and is not a measurement of the return gradient.
"""
from contextlib import closing
from pathlib import Path
import sys

import torch
from torch.func import jacrev, vmap

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_fast_rollouts import FastRollouts
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation


class Trace(SquaredPopulation):
    def __init__(self):
        super().__init__(18)
        self.trace = self.w.new_empty(325, 18, self.features + 6)
        self.cursor = torch.zeros(1, device="cuda", dtype=torch.long)

    def step(self, x):
        inputs = torch.cat((x[:, :17] * self.units, self.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
        features = torch.cat((inputs, self.w.flatten(1)), 1)
        result = super().step(x)
        row = torch.cat((features, result["action"]), 1)
        self.trace.index_copy_(0, self.cursor, row.unsqueeze(0))
        self.cursor.add_(1).remainder_(325)
        return result


def action(w, x):
    a = w.view(31, 4)
    return ((x @ a[:25]).tanh() @ a[25:].T).tanh()


def analyze(pop, path):
    center = torch.load(path, weights_only=True)["center"]
    with closing(FastRollouts(pop, 1, 8, 1)) as runner:
        pop.cursor.zero_()
        runner.run(center[None], center)
    # Discard terminal writes and the two common training starts.
    rows = pop.trace.view(5, 65, 18, -1)[:, :64, 2:].reshape(-1, 155)
    x, w, a = rows.split((25, 124, 6), 1)
    torch.testing.assert_close(vmap(action)(w, x), a, atol=1e-4, rtol=1e-4)
    jac = vmap(jacrev(action))(w.double(), x.double())
    unit = torch.nn.functional.normalize(w.double(), dim=1)
    tangent = jac - (jac * unit[:, None]).sum(-1, keepdim=True) * unit[:, None]
    # Every normalized state lies in span(initial weights, readout rows).
    span = torch.cat((center[None, :124], pop.readout[0]), 0).double()
    basis = torch.linalg.qr(span.T).Q
    projected = tangent @ basis
    full = tangent.square().sum()
    residual = (unit - (unit @ basis) @ basis.T).norm(dim=1)
    print(Path(path).stem, "states", len(w), "rank", int(torch.linalg.matrix_rank(span)),
          "max_off_span", float(residual.max()), "tangent_energy_retained", float(projected.square().sum()/full),
          "fraction_saturated", float((a.abs() > .99).float().mean()),
          "median_action_rank", float(torch.linalg.matrix_rank(projected, rtol=1e-5).median()))


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    pop = Trace()
    for checkpoint in sys.argv[1:]:
        analyze(pop, checkpoint)
