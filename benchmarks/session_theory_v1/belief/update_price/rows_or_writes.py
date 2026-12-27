# Is the climb still to come waiting for rows or for writes? Three lives of TD7 without act noise (the ``pay`` arm of td7_whole_life_stack_v1), each split in
# four at SPLIT turns, the four alike to the bit until then. From there on, per 1,000 turns of the first:
#   both     1,000 new rows, 1,000 updates (the life goes on)
#   writes   no new rows,    1,000 updates
#   more     1,000 new rows, 3,000 updates
#   more_w   no new rows,    3,000 updates
# Telescoping says a turn of learning is worth the rest of the climb; this says how much of that a row can claim. ``writes`` may also fall from learning on
# rows its own acts no longer make, which is a want of rows too. Evaluation episodes only read; nothing here is part of a method.
import sys, time
from dataclasses import dataclass
import numpy as np, torch, tyro
sys.path.insert(0, ".")
from cleanrl.shared.hc_lives import Bodies
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_whole_life import EPISODE, WholeArm, WholeLife
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks


@dataclass
class Args:
    split: int = 100000
    beyond: int = 60000
    lives: int = 3
    exams: int = 8
    env_threads: int = 8


a = tyro.cli(Args); configure_runtime()
WAYS = dict(both=(1, 1), writes=(0, 1), more=(1, 3), more_w=(0, 3))
names = [(i, way) for i in range(a.lives) for way in WAYS]; K, end = len(names), a.split + a.beyond
g = WholeLife([WholeArm(seed=501 + i, tell=False, later=False) for i, _ in names], [initial_networks(1, 17, 6, 18)] * K, 17, 6, 18, capacity=end, max_episode_steps=EPISODE, life=end)
bodies, exam = Bodies([1] * K, [1] * K, seeded_start=True), Bodies([101 + j for _ in names for j in range(a.exams)], [1] * (K * a.exams))
pay, opening, began = np.eye(18, dtype=np.float32)[0], np.random.default_rng(1).uniform(-1, 1, (1, EPISODE, 6)).astype(np.float32), time.time()
def examine(step):
    lives, _, _ = exam.live(range(K * a.exams), policy=[g.policy_np[k] for k in range(K) for _ in range(a.exams)], wants=[pay] * (K * a.exams), threads=a.env_threads, positions=0)
    x = np.array([l.pay for l in lives]).reshape(a.lives, len(WAYS), a.exams).mean(2)
    print(f"{step}: " + " | ".join(f"{way} {x[:, j].mean():.0f} {x[:, j].round().astype(int).tolist()}" for j, way in enumerate(WAYS)) + f"  ({time.time() - began:.0f}s)", flush=True)
for step in range(0, end, EPISODE):
    if step and (step % 20000 == 0 and step < a.split or step >= a.split and step % 5000 == 0): examine(step)
    if step == a.split: print("alike until the split:", all((g.policy_np[k] == g.policy_np[k - k % len(WAYS)]).all() for k in range(K)), flush=True)
    lives = [k for k, (_, way) in enumerate(names) if step < a.split or WAYS[way][0]]
    bodies.live(lives, policy=[g.policy_np[k] for k in lives], wants=[pay] * len(lives), actions=np.repeat(opening, K, 0) if step == 0 else None,
                rows=[g.staging_np[k] for k in lives], threads=a.env_threads, positions=0)
    g.append([EPISODE if k in lives else 0 for k in range(K)])
    g.train([EPISODE * (WAYS[way][1] if step >= a.split else 1) for _, way in names]); g.refresh_policy(); g.pop_logs(); torch.cuda.synchronize()
    assert np.isfinite(g.policy_np).all()
examine(end)
