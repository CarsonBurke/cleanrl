"""ExactPrice at several batch sizes on the same made-up lives: time per choice, and how far the 35 indices and the choice differ from BATCH = 12's.
usage: python -m benchmarks.td7_fast.price_batches"""

import time

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.td7.one_rule.exact_price import ExactPrice
from cleanrl.td7.one_rule.least_price import LeastPrice, load_belief

configure_runtime()
make, sizes = load_belief("benchmarks/practice_law/common_belief.py:CommonBelief"), (12, 18, 36)
spent, gaps, other, share = {b: [] for b in sizes}, {b: 0.0 for b in sizes}, {b: 0 for b in sizes}, []
for seed in range(3):
    rule, rng = LeastPrice(make(-300.0, 80.0, skills=35, seed=seed), seed), np.random.default_rng(seed)
    for episode in range(160):
        left, index = 975 - 3 * episode, {}
        if episode % 8 == 7:
            for b in sizes:
                ExactPrice.BATCH = b
                torch.cuda.synchronize()
                began = time.perf_counter()
                index[b] = rule.price.index(left)
                spent[b].append(time.perf_counter() - began)
                gaps[b] = max(gaps[b], np.abs(index[b] / index[12] - 1).max())
                other[b] += index[b].argmax() != index[12].argmax()
        skill = episode if episode < 35 else int(rng.choice([34, 1, *rng.integers(0, 35, 2)]))
        n = rule.belief.own[skill]
        rule.practised(skill, np.nan if skill == 34 else float((n if skill < 9 else 0) + rng.standard_normal()), -300 + (60 * n**1.2 if skill in (34, 1) else 0) + 80 * rng.standard_normal())
for b in sizes:
    late = np.array(spent[b]).reshape(3, -1)[:, 5:]
    print(f"BATCH {b}: {np.median(late) * 1e3:.0f} ms per choice from episode 40 on; largest relative gap of an index {gaps[b]:.1e}; other first choice in {other[b]} of {len(spent[b])}")
print(f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
