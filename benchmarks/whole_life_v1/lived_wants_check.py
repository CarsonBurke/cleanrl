"""Before the v6 run. The v5 life apart_fine_1 (stream 14), episode by episode, through v5's and v6's own code: drawn_apart must draw the same acts' noise, wants, tables
and first weights in both, and the wants the life really lived. lived_apart must keep that timetable and noise, and draw what its definition says."""
import glob
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.getcwd())
from cleanrl.shared.hc_lives import Bodies  # noqa: E402
from cleanrl.td7.fast import td7_practice_stack_v5 as v5  # noqa: E402
from cleanrl.td7.fast import td7_practice_stack_v6 as v6  # noqa: E402

run = os.path.abspath(glob.glob("runs/HalfCheetah-v4__td7_practice_stack_v5_apart_fine_1__1__*")[0])
rows = np.load(f"{run}/steps.npy", mmap_mode="r")
os.chdir(tempfile.mkdtemp(dir="/var/tmp"))


class Learner:
    def set_wants(self, k, table, share):
        self.table, self.share = table, share


def life(module, rule, name):
    arm = module.read_arms(module.Args(exp_name=name, arms=json.dumps([dict(rule=rule, name="x", stream=14, own_start=True, physics_divide=8)])))[0]
    return module.KINDS[rule](arm, 0, module.Args(exp_name=name), Bodies([1], [8], seeded_start=True), 17), Learner()


(a, la), (b, lb), (c, lc) = life(v5, "drawn_apart", "v5"), life(v6, "drawn_apart", "v6"), life(v6, "lived_apart", "lived")
for one, two in zip(v5.initial_networks(14, 25, 6, 18).values(), v6.initial_networks(v6.life_seed(b.arm), 25, 6, 18).values()):
    assert all((one[name] == two[name]).all() for name in one)
episode, close, same_time, picked = rows["episode"], [], True, 0
for e in range(1, int(episode.max()) + 1):
    part = rows[a.step : a.step + 1000]
    n = len(part)
    if n < 1000:
        break
    assert (part["episode"] == e).all() and not part["broke"].any()
    raw = np.concatenate([part["obs"], (part["obs"][-1] + part["change"][-1])[None]]).astype(np.float64)
    drawn = [x.draw(n) for x in (a, b, c)]
    for i in range(3):
        assert (drawn[0][i] is None) == (drawn[1][i] is None) == (drawn[2][i] is None)
        assert drawn[0][i] is None or np.array_equal(drawn[0][i][:n], drawn[1][i][:n])
        assert i == 0 or drawn[0][i] is None or np.array_equal(drawn[0][i], drawn[2][i])
    if drawn[0][2] is not None:
        assert np.array_equal(drawn[0][2][:n], part["action"])  # the recorded random acts
    same_time &= np.array_equal([(t, ray) for t, _, ray in a.turns if ray], [(t, ray) for t, _, ray in c.turns if ray]) and [t for t, *_ in a.turns] == [t for t, *_ in c.turns]
    for x, learner in ((a, la), (b, lb), (c, lc)):
        x.lived(n, n, False, raw, part["pay"].astype(np.float64), part["action"], None)
        x.decide(learner)
    if a.learns:
        assert np.array_equal(la.table, lb.table) and np.array_equal(la.share, lb.share)
        if e in (30, 100, 300, 499):
            X = rows[: a.step]["change"].astype(np.float64)
            size = np.sqrt((X**2).mean(0))
            m = np.linalg.solve(X.T @ X / len(X) / np.outer(size, size), (X.reshape(-1, 1000, 17).sum(1) / size).T).T
            p = (m**2).sum(1) / (m**2).sum()
            u = m / np.linalg.norm(m, axis=1, keepdims=True)
            near = (lc.table[:, 1:] @ u.T).argmax(1)
            G, moment = c.root @ c.root.T, (u * p[:, None]).T @ u
            print(f"episode {e}: table rows off their episode {np.abs(lc.table[:, 1:] - u[near]).max():.1e}; share of draws less p, largest {np.abs(np.bincount(near, minlength=len(p)) / len(near) - p).max():.3f}"
                  f" (largest p {p.max():.3f}); second moment less G / trace {np.abs(G / np.trace(G) - moment).max():.1e}")
for x in (a, b, c):
    x.close()
lived = [json.loads(line) for line in open(f"{run}/stretches.jsonl")]
again = [json.loads(line) for line in open(f"{b.run}/stretches.jsonl")]
gap = [np.abs(np.array(p["want"]) - q["want"]).max() for p, q in zip(lived, again)]
print(f"v6 against v5's code: equal in all {a.step // 1000} episodes. Against the wants v5 lived: {len(again)} stretches, ends equal {[p['step'] for p in lived][: len(again)] == [q['step'] for q in again]}, "
      f"largest gap {max(gap):.4f}, median {np.median(gap):.4f}. lived_apart has the same timetable: {same_time}")
