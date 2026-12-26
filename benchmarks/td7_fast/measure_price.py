"""What the end of an episode costs an arm of td7_one_rule_v3, with several arms at once: in turn, in threads. Lives are made up; only the time is read.
usage: python -m benchmarks.td7_fast.measure_price [ARMS]"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from cleanrl.td7.one_rule.least_price import LeastPrice, load_belief

arms, skills = int(sys.argv[1]) if len(sys.argv) > 1 else 4, 35
make = load_belief("benchmarks/practice_law/common_belief.py:CommonBelief")
rules = [LeastPrice(make(-300.0, 80.0, skills=skills, seed=1), 1) for _ in range(arms)]
rngs = [np.random.default_rng(k) for k in range(arms)]
torch.cuda.synchronize()
print(f"memory {torch.cuda.memory_allocated() / 1e6:.0f} MB for {arms} rules")
spent = {}


def told(k, choice):
    rng, skill = rngs[k], choice["skill"]
    n = rules[k].belief.own[skill]
    pay = -300 + (60 * n**1.2 if skill in (34, 1) else 0) + 80 * rng.standard_normal()
    if choice["again"] is not None:
        rules[k].relived(choice["again"], pay)
    else:
        rules[k].practised(skill, np.nan if skill == 34 else float((n if skill < 9 else 0) + rng.standard_normal()), pay)


def end(k, choice, left):
    parts = [time.perf_counter()]
    if choice:
        told(k, choice)
    parts.append(time.perf_counter())
    first, _, _ = rules[k].price._histories()
    parts.append(time.perf_counter())
    choice = rules[k].choose(left)
    parts.append(time.perf_counter())
    rules[k].worths(), rules[k].belief.common()
    parts.append(time.perf_counter())
    return choice, np.diff(parts), len(first)


pool = ThreadPoolExecutor(arms)
choices = [None] * arms
print("episode  histories solved | ms per arm: telling, histories, choose, worths+common | all arms in turn, in threads (ms)")
for episode in range(240):
    left, threads = 975 - episode, episode % 2 == 1
    began = time.perf_counter()
    run = pool.map if threads else map
    out = list(run(end, range(arms), choices, [left] * arms))
    whole = time.perf_counter() - began
    choices = [x[0] for x in out]
    spent.setdefault((episode // 40, threads), []).append((whole, *np.mean([x[1] for x in out], 0), np.mean([x[2] for x in out])))
    if episode % 40 == 39:
        a, b = (np.median(spent[episode // 40, t], 0) for t in (False, True))
        print(f"{episode - 39:3d}-{episode:3d} {a[5]:6.1f} | {' '.join(f'{x * 1e3:7.1f}' for x in a[1:5])} | {a[0] * 1e3:7.1f} {b[0] * 1e3:7.1f}", flush=True)
print(f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
