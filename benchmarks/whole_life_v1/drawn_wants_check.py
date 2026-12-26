"""The trainer's own draws (td7_practice_stack_v4.DrawnWants) fed a recorded life, against want_spread.py's numbers for it: control_301 at 25k and 100k acts."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.getcwd())
from cleanrl.shared.hc_lives import Bodies  # noqa: E402
from cleanrl.td7.fast import td7_practice_stack_v4 as v4  # noqa: E402

rows = np.load("runs/HalfCheetah-v4__whole_life_rec_v1_control_301__1__1798243425/steps.npy", mmap_mode="r")[:100000]
os.chdir(tempfile.mkdtemp(dir="/var/tmp"))
args = v4.Args(arms='[{"rule": "drawn_beside", "name": "b", "stream": 1}, {"rule": "drawn_apart", "name": "a", "stream": 2}]')
arms = v4.read_arms(args)
bodies = Bodies([1, 1], [1, 1], seeded_start=True)


class Learner:
    def set_wants(self, k, table, share):
        self.table = table
        assert np.allclose(np.linalg.norm(table, axis=1), 1, atol=1e-5) and abs(share.sum() - 1) < 1e-9


learner = Learner()
lives = [v4.DrawnWants(arm, k, args, bodies, 17) for k, arm in enumerate(arms)]
for e in range(rows["episode"][-1]):
    part = rows[rows["episode"] == e + 1]
    n, broke = len(part), bool(part["broke"][-1])
    raw = np.concatenate([part["obs"], (part["obs"][-1] + part["change"][-1])[None]]).astype(np.float64)
    for life in lives:
        wants, noise, actions = life.draw(n)
        assert (noise is None) != (actions is None) and np.allclose(np.linalg.norm(wants[:n], axis=1), 1, atol=1e-5)
        life.lived(n, n, broke, raw, part["pay"].astype(np.float64), part["action"], None)
        life.decide(learner)
        if e + 1 in (26, 50, 100):
            t = learner.table
            print(life.arm.name, life.step, "pitch sd %.2f all %.2f" % (np.linalg.norm(life.root[1]), np.linalg.norm(life.root)), "table: pay<45 %.2f, forward %.2f, bare %.2f" %
                  ((t[:, 0] > np.cos(np.pi / 4)).mean(), (t[:, 1 + 1] > 0).mean(), (t[:, 0] == 0).mean()))
for life in lives:
    life.close()
    s = [__import__("json").loads(line) for line in open(f"{life.run}/stretches.jsonl")]
    pay = np.array([x["ray"] == -1 for x in s])
    print(life.arm.name, len(s), "stretches; share of steps for pay %.2f; bare among drawn %.2f" %
          (np.average(pay, weights=[x["steps"] for x in s]), np.mean([x["want"][0] == 0 for x in s if x["ray"] != -1])), "| all steps", sum(x["steps"] for x in s))
