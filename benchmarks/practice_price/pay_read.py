"""Readings of the pay forks as fixed in RESULTS.md, third part. usage: pay_read.py"""
import glob, os, re, json, numpy as np
O = "/var/tmp/infogain/pay/"; K = (10, 20, 30, 40, 50, 60); DEG = (0, 15, 30, 45, 60, 75, 90); R = {}
def view(z):
    ok = ~z["broke"][0] & (z["pay"][0] <= 26000); counted = np.where(ok, z["pay"][0], 0).mean(1); u = int(counted.argmax())
    return dict(u=u, counted=counted, plain=z["pay"][0].mean(1), best_plain=z["pay"][0].mean(1).max(), fine=z["pay"][1].mean(1), pitch=z["pitch"][0].mean(1), pitch_fine=z["pitch"][1].mean(1), bad=(~ok).sum(1), broke_fine=z["broke"][1].sum(1))
for f in glob.glob(O + "*_*_*.npz"):
    m = re.match(r"([a-z]+)_(\d)_(\d+)\.npz", os.path.basename(f))
    if m: R.setdefault((m[1], int(m[2])), {})[int(m[3])] = view(np.load(f))
start = {a: view(np.load(f"{O}start_{a}.npz")) for a in ("b1", "e")}
for (a, r), v in sorted(R.items()):
    s = start["e" if a == "control" else "b1"]; life = json.load(open(f"{O}{a}_{r}_life.json")); c = lambda f: "  ".join(f"{f(w):>7}" for w in [s, *[v[k] for k in K if k in v]])
    print(f"\n{a} run {r}: life pay 60k {sum(life['pays']) / 1e6:.2f}M, lived breaks {life['broke']}   (columns: start, 10k .. 60k)")
    for n, f in (("used self, degrees", lambda w: DEG[w["u"]]), ("  counted pay", lambda w: int(w["counted"][w["u"]])), ("  pay at step / 8", lambda w: int(w["fine"][w["u"]])), ("  pitch, ranges", lambda w: int(w["pitch"][w["u"]])), ("  not counted of 10", lambda w: int(w["bad"][w["u"]])), ("best plain pay", lambda w: int(w["best_plain"])),
                 ("pay self", lambda w: int(w["counted"][0])), ("  step / 8", lambda w: int(w["fine"][0])), ("  pitch", lambda w: int(w["pitch"][0])), ("45 degrees", lambda w: int(w["counted"][3])), ("  step / 8", lambda w: int(w["fine"][3])), ("  pitch", lambda w: int(w["pitch"][3])), ("+pitch", lambda w: int(w["counted"][6])), ("  step / 8", lambda w: int(w["fine"][6])), ("  pitch", lambda w: int(w["pitch"][6]))): print(f"  {n:20s}{c(f)}")
last = lambda v, f: np.mean([f(v[k]) for k in (50, 60)]); full = {k: v for k, v in R.items() if 60 in v}; arms = dict.fromkeys(a for a, _ in full); Q = {"counted": lambda w: w["counted"][w["u"]], "fine": lambda w: w["fine"][w["u"]], "plain": lambda w: w["best_plain"]}; P = {"counted": lambda w: w["counted"][0], "fine": lambda w: w["fine"][0], "plain": lambda w: w["plain"][0]}
val = {(a, q): [last(v, (P if a == "control" else Q)[q]) for (b, _), v in full.items() if b == a] for a in arms for q in Q}; sd = {q: np.sqrt(np.mean([np.var(val[a, q], ddof=1) for a in arms if len(val[a, q]) > 1])) for q in Q}
print("\nmean of 50k and 60k, minus the control's pay self; noise", {q: round(float(x)) for q, x in sd.items()})
for a in arms:
    if a != "control": print(f"  {a:6s} runs {len(val[a, 'fine'])}", {q: round(float(np.mean(val[a, q]) - np.mean(val["control", q]))) for q in Q}, "pitch of the used self", [round(last(v, lambda w: w["pitch"][w["u"]])) for (b, _), v in full.items() if b == a])
print("  control", {q: [round(float(x)) for x in val["control", q]] for q in Q})
