"""Print compact tables from results.json: one line per (run, step), erank/pr/k99/dead/cos per rep."""
import json
import sys

res = json.load(open(sys.argv[1]))
reps = sys.argv[2].split(",") if len(sys.argv) > 2 else [
    "obs", "encoder/zs_hidden2", "encoder/zs3_pre_norm", "encoder/zs", "fixed_encoder/zsa",
    "fixed_encoder/critic_feat_q1", "fixed_encoder/critic_feat_q2"]


def fmt(s):
    d = "-" if s["dead_frac"] is None else f"{s['dead_frac']:.2f}"
    return f"{s['erank']:5.1f}/{s['pr']:4.1f}/{s['k99']:3d}/{d}/{s['abs_cos']:.2f}"


for run, rows in res.items():
    print(f"\n{run}  [erank/PR/k99/dead/|cos|]")
    print("step     " + " | ".join(r.split("/")[-1][:20].ljust(22) for r in reps))
    for step, row in rows.items():
        print(f"{int(step)/1e6:4.1f}M    " + " | ".join(fmt(row[r]).ljust(22) if r in row else "n/a".ljust(22) for r in reps))
