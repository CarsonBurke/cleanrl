"""The parts of td7_one_rule_v3 that a run would hide: what a batch trains on, whether a saved state acts as it did when saved, and the bookkeeping of the rule. usage: parts_check.py"""
import sys; sys.path.insert(0, ".")
from types import SimpleNamespace
import numpy as np, torch
from cleanrl.td7.one_rule import td7_one_rule_v3 as T
from cleanrl.td7.one_rule.least_price import LeastPrice, OneRule, load_belief, skills
wants, names = skills(17); assert len(wants) == 35 and names[34] == "pay" and wants[34, 0] == 1 and wants[17 + 4, 5] == -1 and np.allclose(np.linalg.norm(wants, axis=1), 1)
torch.manual_seed(1); n = 200000
for k in (3, 21, 34):
    w = T.TD7Agent._draw_wants(SimpleNamespace(device="cuda", goal=torch.tensor(wants[k], device="cuda")), n).cpu().numpy(); pay, bare = (w[:, 0] == 1).mean(), (w[:, 0] == 0).mean(); assert np.allclose(np.linalg.norm(w, axis=1), 1, atol=1e-5); print(f"batch when practising {names[k]}: pay {pay:.3f}, bare {bare:.3f}, between {1 - pay - bare:.3f}")
    assert k == 34 or np.allclose(np.delete(w, [0, 1 + k % 17], 1), 0) and np.sign(w[:, 1 + k % 17].sum()) == wants[k].sum()
E, A = T.Encoder(25, 6).cuda(), T.Actor(25, 6, 18, state_dependent=True).cuda(); P = T.HostPolicy(E, A); P.refresh(); F = P.frozen(); x = np.random.default_rng(1).standard_normal((64, 25)).astype(np.float32); w = wants[np.arange(64) % 35]; was = P(x, w)
with torch.no_grad():
    for p in [*E.parameters(), *A.parameters()]: p.add_(torch.randn_like(p) * .1)
P.refresh(); assert not np.allclose(P(x, w)[0], was[0]) and all(np.array_equal(a, b) for a, b in zip(F(x, w), was))
S = F.state_dicts(E, A); E.load_state_dict(S["fixed_encoder"]); A.load_state_dict(S["actor"]); P.refresh(); assert all(np.array_equal(a, b) for a, b in zip(P(x, w), was)); print("a saved state acts as when saved, also from its file")
make = load_belief("benchmarks/practice_law/common_belief.py:CommonBelief"); R = LeastPrice(make(-280., 80., skills=35, seed=1), 1); first = R.choose(974); print("before any practice: ties", first["ties"], "of 35, chosen", names[first["skill"]])
assert np.ptp(first["index"][:34]) == 0; real = R.price.index; R.price.index = lambda left: first["index"] * (np.arange(35) < 34) - 1e9 * (np.arange(35) == 34); picks = [R.choose(974)["skill"] for _ in range(400)]; R.price.index = real; assert len(set(picks)) == 34; print("equal goals: each chosen", np.bincount(picks).min(), "to", np.bincount(picks).max(), "times of 400")
R.practised(5, .3, -250.); assert abs(R.told().sum(1) - 1).max() < 1e-9 and abs(R.worths()[5] - R.saved[0]["worth"]) < 1e-6; R.practised(34, np.nan, 5000.); R.practised(34, np.nan, 4000.); was = [round(s["worth"]) for s in R.saved]; b = R.best(); own = R.belief.own.copy()
for _ in range(20): R.relived(b, 3000.)
assert (R.belief.own == own).all(); print("worth of saved states", was, "; the best one after paying 3000 twenty times", round(R.saved[b]["worth"]), "; next best", R.best())
c = R.choose(1); print("one episode left: lives by a saved state" if c["again"] is not None else f"one episode left: practises {names[c['skill']]}", round(c["index"].max()), round(c["best"]))
# OneRule as a trainer would use it, 26 random episodes and 60 more, every seventh broken after 300 steps; the pay of a practice is made up.
import json, tempfile
rng = np.random.default_rng(3); d = tempfile.mkdtemp(dir="/var/tmp"); O = OneRule(make, 17, 1000000, 1000, 1, d); step = bursts = lived = states = 0; stop = 86000; trained = None
while step < stop:
    random = O.skill is None; broke = not random and lived % 7 == 6; steps = 300 if broke else 1000; assert random or O.again is not None or trained == O.skill, "a practice was lived before its training"
    step += steps; lived += not random; states += O.ended(step, steps, 9000. if broke else -280 + 80 * rng.standard_normal() + 300 * O.practice[34] * (O.skill == 34), rng.standard_normal(17), broke); assert states == (len(O.rule.saved) if O.rule else 0)
    if step >= 26000:
        O.choose(step)
        if O.again is None and step < stop: bursts += 1; trained = O.skill
rows = [json.loads(l) for l in open(d + "/episodes.jsonl")]; O.close(); assert len(rows) == 26 + lived and all(r["told"] == O.floor and r["counted"] == 0 for r in rows if r["broke"]); assert bursts == sum(r["skill"] is not None and r["again"] is None for r in rows)
print(f"through OneRule: {lived} episodes after random acting, {states} of them practice, {bursts} bursts, each before its practice; broken ones told as {O.floor:.0f}; practised {[(names[k], int(n)) for k, n in enumerate(O.practice) if n]}")
