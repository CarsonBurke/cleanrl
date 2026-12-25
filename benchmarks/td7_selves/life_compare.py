"""Life pay of a practising run against its control, from their logs: totals with broken episodes as 0, the lead, evaluations, breaks. usage: python life_compare.py RUN CONTROL"""
import sys, glob, json, numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as E
M = (100, 150, 200, 250, 300, 350, 400, 450, 500); tot = []
for r in sys.argv[1:3]:
    d = glob.glob(f"runs/HalfCheetah-v4__{r}__1__*")[-1]; e = E(d, size_guidance={"scalars": 0}); e.Reload(); G = lambda t: np.array([(x.step, x.value) for x in e.Scalars(t)])
    L, br, ev = G("life/total_pay"), G("breaks/episode"), G("charts/episodic_return"); R = G("life/mixed_return"); end = L[-1, 0] + 1
    t = np.array([L[L[:, 0] <= m * 1000, 1][-1] / 1e6 if end >= m * 1000 - 1000 else np.nan for m in M]); tot.append(t)
    print(f"{r}: to {end/1e3:.0f}k, lived breaks {int(br[:, 1].sum())}{' first ' + str(int(br[br[:, 1] > 0][0, 0])) if br[:, 1].any() else ''}, highest episode {R[:, 1].max():.0f}, SPS {G('charts/SPS')[-1, 1]:.0f}")
    print("  life pay, M ", " ".join(f"{m}k {x:.2f}" for m, x in zip(M, t))); print("  pay self, k ", " ".join(f"{int(s/1e3)}k {v/1e3:.1f}" for s, v in ev if s and s % 50000 == 0))
    if "select/broken" in e.Tags()["scalars"]: print("  selection: broken of 50 ", G("select/broken")[:, 1].astype(int).tolist(), "return k", (G("select/return_unbroken")[:, 1] / 1e3).round(1).tolist())
    P = [json.loads(l) for l in open(d + "/plan.jsonl")]
    for p in [min(P, key=lambda p: abs(p["step"] - m * 1000)) for m in M if P and P[-1]["step"] >= m * 1000 - 2000]: k = int(np.argmax(p["share"])); print(f"  plan {p['step']/1e3:4.0f}k leader want {k} share {p['share'][k]:.2f} chance {p['sustained'][k]:.2f} level {p['level'][k]:.1f} pays {p['yields'][k]/1e3:.1f}k | +pitch level {p['level'][1]:.1f} chance {p['sustained'][1]:.2f} pays {p['yields'][1]/1e3:.1f}k own {p['own'][1]:.1f} | -pitch level {p['level'][18]:.1f} pays {p['yields'][18]/1e3:.1f}k | pay self {p['pay']/1e3:.1f}k")
print("lead in M:", " ".join(f"{m}k {x:+.2f} ({100*x/c:+.0f}%)" for m, x, c in zip(M, tot[0] - tot[1], tot[1])))
