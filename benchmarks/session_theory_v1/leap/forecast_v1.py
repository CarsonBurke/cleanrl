"""P3 on existing practice logs. From the first two evaluations with > 10 turns, extrapolate turns linearly and pay as a power of
turns, and forecast when rolling passes the ordinary level. Retrospective. Also: is turning the other way learned alike?"""
import json, glob, numpy as np
RUN = 17000.0
for f in sorted(glob.glob("runs/HalfCheetah-v4__td7_selves_v2_pitch_*/selves.jsonl") + glob.glob("runs/HalfCheetah-v4__td7_selves_v4b_sincos_oracle*/selves.jsonl")):
    rows = [json.loads(l) for l in open(f)]
    S = np.array([r["step"] for r in rows]) / 1e3; T = np.array([r["turns"] for r in rows]); P = np.array([r["pay"] for r in rows])
    i = np.abs(T).argmax(1); w = np.abs(T)[range(len(S)), i]; p = P[range(len(S)), i]
    print(f.split("/")[1][20:], "names", rows[0]["names"])
    print("  signed turns, most negative/positive per eval:", [(round(a), round(b)) for a, b in zip(T.min(1), T.max(1))])
    k = np.flatnonzero(w > 10)[:2]
    if len(k) < 2: continue
    b = np.log(p[k[1]] / p[k[0]]) / np.log(w[k[1]] / w[k[0]]); need = w[k[1]] * (RUN / p[k[1]]) ** (1 / b)
    rate = (w[k[1]] - w[k[0]]) / (S[k[1]] - S[k[0]]); when = S[k[1]] + (need - w[k[1]]) / rate
    hit = S[p >= RUN]
    print(f"  from {S[k]}k: exponent {b:.2f}, needs {need:.0f} turns, forecast {when:.0f}k, observed first eval >= 17k: {hit[0] if len(hit) else 'not within run, ends %d' % S[-1]}k")
