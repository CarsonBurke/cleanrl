"""Compare variation of realized writes and policy weights in the global and local writers."""
from contextlib import closing
from pathlib import Path
import sys

import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_fast_rollouts import FastRollouts
from cleanrl.weight_belief.evolved_writer_hc_v32 import FusedPopulation
from cleanrl.weight_belief.evolved_writer_hc_v35 import LocalPopulation


def describe(x):
    # Remove per-lifetime scale before measuring variation in direction.
    x = torch.nn.functional.normalize(x.double(), dim=-1)
    flat = x.flatten(0, 1)
    centered = flat - flat.mean(0)
    eig = torch.linalg.eigvalsh(centered.T @ centered).flip(0).clamp_min(0)
    share = eig / eig.sum()
    # Fraction of squared direction norm left after tying the four hidden
    # units together within each input and motor row.
    rows = flat.view(-1, 31, 4)
    disagreement = (rows - rows.mean(-1, keepdim=True)).square().sum((1, 2)).mean()
    return dict(column_disagreement=round(float(disagreement), 7),
                uniform_share=round(float(flat.mean(1).square().mean()*124), 7),
                rank_at_99=int((share.cumsum(0)<.99).sum()+1),
                top3=round(float(share[:3].sum()),5), beyond32=round(float(share[32:].sum()),7),
                variation=round(float(eig.sum()/len(flat)),6),
                peer_cos=round(float((x*x.roll(8, dims=1)).sum(-1).mean()),6))


@torch.no_grad()
def analyze(path):
    obj = torch.load(path, weights_only=True)
    base = {34: FusedPopulation, 35: LocalPopulation, 39: LocalPopulation, 40: LocalPopulation}[obj["version"]]
    options = {k: obj["args"][k] for k in ("identity", "local_inputs") if k in obj["args"]}

    class Trace(base):
        def step(self, x):
            result = super().step(x)
            row = torch.stack((self.w.flatten(1), self.delta.flatten(1)), 1)
            self.trace.index_copy_(0, self.cursor, row.unsqueeze(0))
            self.cursor.add_(1).remainder_(325)
            return result

    pop = Trace(18, **options)
    pop.trace = pop.w.new_empty(325, 18, 2, 124)
    pop.cursor = torch.zeros(1, dtype=torch.long, device="cuda")
    center = obj["center"]
    with closing(FastRollouts(pop, 1, 8, 1)) as runner:
        pop.cursor.zero_()
        runner.run(center[None], center)
    w, d = pop.trace[:, 2:].unbind(2)
    ratio = d.norm(dim=-1)/w.norm(dim=-1)
    print(obj["version"], options, path.stem, "write_ratio", round(float(ratio.median()), 2),
          "w", describe(w), "delta", describe(d))


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for name in sys.argv[1:]:
        analyze(Path(name))
