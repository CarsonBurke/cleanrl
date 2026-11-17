"""Summarize probe JSONL: per-iteration log-scale gradient decomposition, and mean scan curves over windows."""
import json, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
print("iter  dLds   common  aligned  rest  | rms common aligned rest | g_cos_adv")
for r in rows[:: max(1, len(rows) // 12)]:
    print(f"{r['iter']:4d} {r['dLds']:+.2e} {r['dLds_common']:+.2e} {r['dLds_aligned']:+.2e} {r['dLds_rest']:+.2e} | "
          f"{r['rms']['common']:.3f} {r['rms']['aligned']:.3f} {r['rms']['rest']:.3f} | {r['g_cos_adv']:+.3f}")
for k in ("dLds", "dLds_common", "dLds_aligned", "dLds_rest"):
    v = np.array([r[k] for r in rows]); print(f"{k:14s} mean {v.mean():+.2e}  sem {v.std() / np.sqrt(len(v)):.1e}  frac>0 {np.mean(v > 0):.2f}")
windows = [(0, len(rows) // 2), (len(rows) // 2, len(rows))]
for a, b in windows:
    print(f"--- iters {rows[a]['iter']}..{rows[b - 1]['iter']} (n={b - a}); per log-scale: held_clip - held_clip(ls=0) x1e4, kl, distil_red_frac, train_unclip x1e4")
    for name in rows[0]["scans"]:
        ls = [c["ls"] for c in rows[0]["scans"][name]]
        hc = np.array([[c["held_clip"] for c in r["scans"][name]] for r in rows[a:b]])
        base = np.array([[c["held_clip"] for c in r["scans"]["full"]][3] for r in rows[a:b]])[:, None]
        hc = (hc - base) * 1e4
        tr = np.array([[c["train_unclip"] for c in r["scans"][name]] for r in rows[a:b]]) * 1e4
        kl = np.array([[c["kl"] for c in r["scans"][name]] for r in rows[a:b]])
        red = np.array([[c["distil_red_frac"] for c in r["scans"][name]] for r in rows[a:b]])
        print(f"  {name:11s} held " + " ".join(f"{x:+7.2f}" for x in hc.mean(0)) + "  (sem " + " ".join(f"{x:.1f}" for x in hc.std(0) / np.sqrt(len(hc))) + ")")
        print(f"  {'':11s} trn  " + " ".join(f"{x:+7.2f}" for x in tr.mean(0)))
        print(f"  {'':11s} kl   " + " ".join(f"{x:7.4f}" for x in kl.mean(0)) + "  red " + " ".join(f"{x:+.2f}" for x in red.mean(0)))
