# The rules that lived the varied lives' first 11,000 turns were not kept. Lives them again with keep_lives_varied.py's own code, seeds and learner, keeps the acting weights before every episode and all nets after 10,000 rows, and says whether the rows come back bit for bit.
# If they do, these are the rules that lived those rows, and the critic is the one fitted to those rows alone. Writes /var/tmp/oab/leak/varied_rules_11000.pt only.
import time, torch
from torch.utils.tensorboard import SummaryWriter
log = SummaryWriter(f"runs/HalfCheetah-v4__keep_rules_varied__1__{int(time.time())}"); source = open("benchmarks/session_theory_v1/belief/update_price/keep_lives_varied.py").read(); OUT = "/var/tmp/oab/leak/varied_rules_11000.pt"; rules, nets = [], {}
for a, b in (("for step in range(0, end, EPISODE):\n", "for step in range(0, 11000, EPISODE):\n    rules.append([g.policy_np[k].copy() for k in range(K)]); log.add_scalar('progress/turns_lived', step, step)\n    if step == 10000: nets.update({x: g.S[x].cpu().clone() for x in NETS})\n"), ('path = f"/var/tmp/oab/leak/varied_lives_{end}.pt"; assert not os.path.exists(path)', 'path = OUT; assert not os.path.exists(path)')):
    assert source.count(a) == 1, a; source = source.replace(a, b)
cut = "rows = g.rows[:, :end].cpu(); torch.save("; assert source.count(cut) == 1; exec(source[: source.index(cut)])
rows, old = g.rows[:, :11000].cpu(), torch.load("/var/tmp/oab/leak/varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu"); same = {}
for k in range(K):
    d = (rows[k] != old["rows"][k, :11000]).any(1); first = d.nonzero()[0].item() if d.any() else None; same[k] = first; upto = 11000 if first is None else first; log.add_scalar("rows_equal_up_to", upto, k)
    print(f"life {k}: rows equal bit for bit {'throughout' if first is None else f'up to row {first}'}; largest difference by 1,000 turns {' '.join(f'{(rows[k, i : i + 1000] - old[chr(114) + chr(111) + chr(119) + chr(115)][k, i : i + 1000]).abs().max():.1e}' for i in range(0, 11000, 1000))}; mean acts off by {(means[k, 1000:11000] - old['means'][k, 1000:11000]).abs().max():.1e}")
print("pay at 10,000 now", pays[10000], "then", old["pay"][10000]); torch.save(dict(rules=rules, nets=nets, rows=rows, same=same, pay=pays), OUT); log.close()
