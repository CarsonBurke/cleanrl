# How good a policy do the first 30,000 turns of a life support, if learning from them may cost anything? A measurement, not a method: exams use the real body.
# Two kept lives. Fresh learners (three dice each) get those rows and no others, and up to 20 updates a row. Told: exams along the way, beside the policy the life itself had at that age.
# ``best`` is picked by exams the agent couldn't have, so it is generous. Not a ceiling on the rows: another learner might draw more from them. If the learners collapse, that says
# our learner can't be left alone with a fixed memory, not that the rows are poor.
import sys, time, numpy as np, torch
sys.path.insert(0, ".")
from cleanrl.shared.hc_lives import Bodies
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_every_turn import EveryTurn
from cleanrl.shared.td7_stack import LearnerArm, kind, layouts, views
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks
N, DICE, EXAMS, UPDATES, EVERY = 30000, 3, 8, 600000, 30000
configure_runtime()
kept = torch.load(f"/var/tmp/oab/leak/kept_{N}.pt", weights_only=False)
rows = kept["rows"] if torch.is_tensor(kept["rows"]) else torch.stack(list(kept["rows"]))
rows = rows[:, :N].cuda(); K = 2 * DICE; print("rows", tuple(rows.shape), "pay an episode", (rows[..., -2].sum(1) / N * 1000).tolist(), "last five", (rows[:, -5000:, -2].sum(1) / 5).tolist(), flush=True)
tables = {n: t for n, (t, _) in layouts(17, 6, 18, 256, 256).items()}
own = torch.cat([x.flatten(1) for x in views(kept["fixed_encoder"].cuda(), tables["encoder"], 2)[:6] + views(kept["actor"].cuda(), tables["actor"], 2)], 1).cpu().numpy().copy()
exam = Bodies([101 + i for _ in range(K + 2) for i in range(EXAMS)], [1] * ((K + 2) * EXAMS)); want = np.eye(18, dtype=np.float32)[0]
def judge(policies):
    n = len(policies) * EXAMS
    lives, _, _ = exam.live(range(n), policy=[p for p in policies for _ in range(EXAMS)], wants=[want] * n, threads=4, positions=0)
    return np.array([x.pay for x in lives]).reshape(len(policies), EXAMS).mean(1)
print("the lives' own policies at this age", judge(list(own)).round().tolist(), flush=True)
learner = EveryTurn([LearnerArm(seed=501 + i % DICE) for i in range(K)], [initial_networks(1, 17, 6, 18)] * K, 17, 6, 18, capacity=N, max_episode_steps=1000, live=0, envs=None)
learner.rows[:, :N] = rows.repeat_interleave(DICE, 0); learner.leaf[:, :N] = 1.0; learner.size = [N] * K; learner._replant()
began, best = time.time(), np.full(K, -np.inf)
for done in range(EVERY, UPDATES + 1, EVERY):
    learner.train([EVERY] * K); learner.refresh_policy()
    got = judge([learner.policy_np[k].copy() for k in range(K)]); best = np.maximum(best, got); q = learner.pop_logs()[-K:]
    say = lambda x: " / ".join(str(x[i * DICE : i * DICE + DICE].round().astype(int).tolist()) for i in range(2))
    print(f"updates {done} ({done / N:.0f} a row): exams {say(got)} best {say(best)} Q {[round(x['q_values']) for _, _, x in q]} {time.time() - began:.0f}s", flush=True)
