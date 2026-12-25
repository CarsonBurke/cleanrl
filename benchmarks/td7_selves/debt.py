"""Where the debt of practice comes from, from the logs of finished runs. usage: python debt.py [END_K, default 200] [CONTROL RUN... , default td7_practice_control_v1 and v7, v8]
Debt = what the control earned less what the run earned, from the end of the random phase (25k) to END. In windows of 10k steps it splits exactly into
  practice     steps of practice x (the run's own pay stretches' pay per step - what the practice earned): the price of not working then
  pay self     steps x (the control's noiseless evaluation - the run's own): the pay self learned less
  living       the rest: the run's pay stretches fall further below its own evaluation than the control's life does below its (they are short and start where practice left the body).
               Counted over ALL steps: practice above is priced at the pay stretches' depressed rate, so this holds the rest of its price too. recover.py splits it
Practice is grouped by coordinate and sign, and into bare wants and mixtures with pay. The belief at the time, from plan.jsonl:
  known        practice of a want whose chance of being sustained was then below 0.1: practised although the belief had all but ruled it out
  open         0.1 to 0.95;  sure: above 0.95
Then, over all runs: own practice of the want that took off, at take-off, against the step, to see which of the two is the more constant."""
import sys, glob, json, numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA
END = int(sys.argv[1]) if len(sys.argv) > 1 else 200; W = 10
CONTROL, RUNS = (sys.argv[2], sys.argv[3:]) if len(sys.argv) > 3 else ("td7_practice_control_v1", ["td7_practice_value_v7", "td7_practice_value_v8"])
def folder(r): return glob.glob(f"runs/HalfCheetah-v4__{r}__1__*")[0]
def scalars(d):
    e = EA(d, size_guidance={"scalars": 0}); e.Reload(); return lambda t: np.array([(x.step, x.value) for x in e.Scalars(t)])
edges = np.arange(20, END, W) * 1000.0; mid = lambda x: np.interp((edges + W * 500), x[:, 0], x[:, 1])
c = scalars(folder(CONTROL)); ce = mid(c("charts/episodic_return")) / 1e3; L = c("life/mixed_return")
start = np.r_[0, L[:-1, 0] + 1]; clive = np.array([(L[(L[:, 0] >= a) & (L[:, 0] < a + W * 1e3), 1]).sum() / (W * 1e3) for a in edges])
NAMES = {0: "height", 1: "pitch"}
def group(coord, sign): return ("+" if sign > 0 else "-") + NAMES[coord] if coord in NAMES else ("joint angles" if coord < 8 else "velocities")
for run in RUNS:
    d = folder(run); S = [json.loads(l) for l in open(d + "/stretches.jsonl")]; P = [json.loads(l) for l in open(d + "/plan.jsonl")]; pt = np.array([p["step"] for p in P]); s = scalars(d); oe = mid(s("charts/episodic_return")) / 1e3
    S = [x for x in S if 25000 <= x["step"] < END * 1000]; w = np.array([int((x["step"] - 1 - edges[0]) // (W * 1e3)) for x in S]); n = np.array([x["steps"] for x in S], float); pay = np.array([x["pay"] for x in S]); isp = np.array([x["ray"] == -1 for x in S]); K = len(edges)
    B = lambda v, m=slice(None): np.bincount(w[m], v[m], minlength=K)
    own = B(pay, isp) / np.maximum(B(n, isp), 1); steps = B(n); part_practice = (own[w] * n - pay) * ~isp; practice = part_practice.sum(); self_ = (steps * (ce - oe)).sum(); total = (steps * clive).sum() - pay.sum(); living = total - practice - self_
    print(f"\n{run}, 25k-{END}k: lived {steps.sum()/1e3:.0f}k steps, {n[~isp].sum()/steps.sum():.2f} of them practice. Earned {pay.sum()/1e6:.2f}M, control {(steps*clive).sum()/1e6:.2f}M: debt {total/1e6:.2f}M = practice {practice/1e6:.2f} + pay self {self_/1e6:+.2f} + living {living/1e6:+.2f}")
    G = {}
    for x, g, a in zip(S, part_practice, n):
        if x["ray"] == -1: continue
        sign = 1 if x["want"][1] > 0 else -1; k = x["coord"] + (0 if sign > 0 else 17); p = P[max(np.searchsorted(pt, x["step"] - x["steps"], "right") - 1, 0)]; su = p["sustained"][k]
        q = G.setdefault(group(x["coord"], sign), np.zeros(7)); q += [a, g, a * (x["ray"] is not None), g * (x["ray"] is not None), g * (su < .1), g * (.1 <= su <= .95), g * (su > .95)]
        z = G.setdefault("all", np.zeros(7)); z += [a, g, a * (x["ray"] is not None), g * (x["ray"] is not None), g * (su < .1), g * (.1 <= su <= .95), g * (su > .95)]
    print(f"{'group':14s}{'steps k':>9s}{'cost k':>8s}{'per step':>9s} | {'bare: k':>8s}{'cost k':>8s} | cost by belief then: known  open   sure")
    for name, q in sorted(G.items(), key=lambda i: -i[1][1]): print(f"{name:14s}{q[0]/1e3:9.1f}{q[1]/1e3:8.0f}{q[1]/q[0]:9.1f} | {q[2]/1e3:8.1f}{q[3]/1e3:8.0f} | {q[4]/1e3:26.0f}{q[5]/1e3:6.0f}{q[6]/1e3:7.0f}")
    print("cost of practice per 10k window, k:", np.round(B(part_practice) / 1e3).astype(int).tolist()); print("pay per step: own eval", oe.round(1).tolist(), "\n              control eval", ce.round(1).tolist(), "\n              own pay stretches", own.round(1).tolist(), "\n              control life", clive.round(1).tolist())
print("\nown bare practice (1000 steps) of the want that took off, when its level first stays above L ranges for 10 plans; all other wants' in brackets; updates = steps - 25k")
for d in sorted(glob.glob("runs/HalfCheetah-v4__td7_practice_*__1__*")):
    try: P = [json.loads(l) for l in open(d + "/plan.jsonl")]
    except FileNotFoundError: continue
    if not P or "level" not in P[0] or P[-1]["step"] < 2e5: continue
    row = []
    for lim in (10, 30):
        best = None
        for k in range(34):
            ok = np.convolve([p["level"][k] > lim for p in P], np.ones(10), "valid") == 10
            if ok.any() and (best is None or np.argmax(ok) < best[1]): best = (k, int(np.argmax(ok)))
        if best: p = P[best[1]]; row.append(f"L={lim}: want {best[0]:2d} at {p['step']/1e3:4.0f}k, own {p['own'][best[0]]:5.1f} ({sum(p['own'][:34]) - p['own'][best[0]]:5.1f})")
        else: row.append(f"L={lim}: never")
    print(f"{d.split('td7_practice_')[1].split('__1__')[0]:22s}", " | ".join(row))
print("\nwhy ruled-out wants were practised: value = chance now x gain + (chance it may still take off) x worth of a fresh want")
NM = lambda k: ("+" if k < 17 else "-") + NAMES.get(k % 17, f"c{k % 17}")
for run in RUNS:
    P = [json.loads(l) for l in open(folder(run) + "/plan.jsonl")]; A = {f: np.array([p[f] for p in P]) for f in ("share", "sustained", "level", "own", "value")}; st = np.array([p["step"] for p in P]); free = np.array(P[0]["free"]); ahead = (1e6 - st)[:, None] / 4e3
    later = np.maximum(free - A["sustained"], 0) * ahead / (ahead + A["own"] + 1e-9) * np.array([p["fresh"] for p in P])[:, None]; m = st < END * 1e3; low = (A["sustained"] < .1) & m[:, None]
    print(f"{run}: share of practice for wants with chance < 0.1: {(A['share']*low)[m].sum(1).mean():.2f}, spread over {low[m].sum(1).mean():.0f} wants; of it from 'may still take off' {np.sum(A['share']*low*later/np.maximum(A['value'],1e-9))/np.sum(A['share']*low):.2f}; from the 0.001 floor wants {(A['share']*low*(free<.002))[m].sum()/(A['share']*low)[m].sum():.2f}")
    t95 = [NM(k) for k in range(34) if (np.convolve(A["sustained"][:, k] > .95, np.ones(10), "valid") == 10).any()]; print("  ever above 0.95 for 10 plans, whole run:", t95, "| highest level after 300k of the others:", {NM(k): round(float(A['level'][st > 3e5, k].max()), 1) for k in np.argsort(-A['level'][st > 3e5].max(0))[:5]})
    for k in (1, 18, 0, 17):
        hi, lo = A["sustained"][:, k] > .95, A["sustained"][:, k] < .2; f = lambda b: st[np.flatnonzero(~b)[-1] + 1] / 1e3 if not b.all() and np.flatnonzero(~b)[-1] + 1 < len(st) else None
        g = f(hi) or f(lo); own_then = A["own"][np.searchsorted(st, (g or 0) * 1e3), k]; print(f"  {NM(k):8s} settled {'above 0.95' if f(hi) else 'below 0.2' if f(lo) else 'never'}{f' from {g:.0f}k, after {own_then:.1f}k own bare steps' if g else ''}")
