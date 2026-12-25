"""DIAGNOSTIC. How far ahead can a break be seen? On the recorded episodes of lives.py: AUC of single graded signals for "breaks within k steps",
among steps of the same policy, and their ranking of policies. Usage: break_signal.py. CPU."""
import glob, re, numpy as np
from scipy.stats import rankdata, spearmanr
def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg])); return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
files = sorted(glob.glob("/var/tmp/practice/lives/v[78]_*.npz"), key=lambda f: (f.split("/")[-1][:2], int(re.search(r"_(\d+)\.", f).group(1))))
K, rows, table = (1, 2, 5, 10, 25, 100), {}, []
for f in files:
    d = np.load(f); o, ratio, dep, br, rew = (d["truth_" + k] for k in ("obs", "ratio", "depth", "broke", "rew")); H, n = br.shape
    hit = br.any(0); at = np.where(hit, br.argmax(0), H); t = np.arange(H)[:, None]; alive = t <= at; before = t < at
    ahead = np.where(hit, at - t, 10**6)  # the break is this many steps on; 0 is the step that breaks
    prev = np.vstack([np.zeros((1, n)), ratio[:-1]])  # what has been felt when the action is chosen
    roll = np.copy(prev)
    for s in range(1, 100): roll[s:] = np.maximum(roll[s:], prev[:-s])
    sig = dict(joint_speed=np.abs(o[:, :, 11:]).max(2), body_speed=np.abs(o[:, :, 8]), pitch_rate=np.abs(o[:, :, 10]), height=np.abs(o[:, :, 0]), vertical=np.abs(o[:, :, 9]), made_last=prev, made_max100=roll, time=np.broadcast_to(t, br.shape).astype(float), depth=np.vstack([np.zeros((1, n)), -dep[:-1]]))
    h = hit.sum() / before.sum(); g = (rew * before).sum() / before.sum()
    table.append((f.split("/")[-1][:-4], hit.mean(), h, g, rew.sum(0)[~hit].mean() if (~hit).any() else np.nan, d["life_broke"].sum()) + tuple(np.mean(s[before]) for s in sig.values()) + tuple(np.quantile(s[before], .999) for s in sig.values()))
    if hit.sum() >= 20:
        for name, s in sig.items():
            for k in K:
                p = (ahead < k) & alive; q = alive & ~p & (ahead > 200 if False else True)
                rows.setdefault((name, k), []).append(auc(s[p], s[q]))
print("policy            broken  h e-4  pay/step  unbroken  g*S(1000)  lived/25k")
for r in table: print(f"{r[0]:14s} {r[1]:7.3f} {r[2]*1e4:6.2f} {r[3]:8.1f} {r[4]:9.0f} {1000*r[3]*np.exp(-1000*r[2]):9.0f} {r[5]:5d}")
print("\nAUC within a policy (mean over policies with 20+ broken episodes; min..max), break within k steps"); print("signal        " + "".join(f"{'k='+str(k):>18s}" for k in K))
names = list(sig)
for name in names: print(f"{name:14s}" + "".join(f"  {np.mean(rows[name,k]):.2f} ({min(rows[name,k]):.2f}..{max(rows[name,k]):.2f})" for k in K))
h = np.array([r[2] for r in table]); print("\nrank correlation with the true break chance, over policies: mean of the signal | its 99.9%")
for i, name in enumerate(names): print(f"{name:14s} {spearmanr([r[6+i] for r in table], h)[0]:.2f} | {spearmanr([r[6+len(names)+i] for r in table], h)[0]:.2f}")
