# Two lives of the plain rule (the ``pay`` arm of td7_whole_life_stack_v2), their rows and networks kept at 30k, 100k and 300k turns for measurements that
# need no further life. Written to /var/tmp/oab/leak/kept_{n}.pt.
import sys, os, time
import numpy as np, torch
sys.path.insert(0, ".")
from cleanrl.shared.hc_lives import Bodies
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_stack import NETS
from cleanrl.shared.td7_whole_life import EPISODE, WholeArm, WholeLife
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks
configure_runtime(); K, end, keep = 2, 300000, (30000, 100000, 300000)
g = WholeLife([WholeArm(seed=501 + i, tell=False, later=False) for i in range(K)], [initial_networks(1, 17, 6, 18)] * K, 17, 6, 18, capacity=end, max_episode_steps=EPISODE, life=end)
bodies, exam = Bodies([1] * K, [1] * K, seeded_start=True), Bodies([101 + j for _ in range(K) for j in range(8)], [1] * (8 * K))
pay, began = np.eye(18, dtype=np.float32)[0], time.time(); born = {n: g.S[n].cpu().clone() for n in NETS}
opening = np.repeat(np.random.default_rng(1).uniform(-1, 1, (1, EPISODE, 6)).astype(np.float32), K, 0)
for step in range(0, end, EPISODE):
    bodies.live(range(K), policy=list(g.policy_np), wants=[pay] * K, actions=opening if step == 0 else None, rows=list(g.staging_np), threads=8, positions=0)
    g.append([EPISODE] * K); g.train([EPISODE] * K); g.refresh_policy(); g.pop_logs(); torch.cuda.synchronize(); n = step + EPISODE
    if n in keep:
        lives, _, _ = exam.live(range(8 * K), policy=[g.policy_np[k] for k in range(K) for _ in range(8)], wants=[pay] * (8 * K), threads=8, positions=0)
        pays, path = np.array([l.pay for l in lives]).reshape(K, 8).mean(1), f"/var/tmp/oab/leak/kept_{n}.pt"
        assert not os.path.exists(path)
        torch.save(dict(n=n, pay=pays, rows=g.rows[:, :n].cpu(), born=born, **{x: g.S[x].cpu() for x in NETS}), path)
        print(n, pays.round(), f"{time.time() - began:.0f}s", flush=True)
