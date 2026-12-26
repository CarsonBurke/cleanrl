"""Recorded lives, no training: is pay linear in root practice? Per block of life, pay per 1000 steps of each kind of stretch against own practice."""
import json, glob, sys
import numpy as np
for name in ["td7_practice_control_v2", "td7_practice_value_v11", "td7_practice_value_v8", "td7_practice_value_v7", "td7_practice_value_v5"]:
    d = glob.glob(f"runs/HalfCheetah-v4__{name}__1__*")[0]
    rows = [json.loads(l) for l in open(d + "/stretches.jsonl")]
    rows = [r for r in rows if r["step"] < 260000]
    U = np.zeros((len(rows), 18))
    for k, r in enumerate(rows):
        U[k, 0] = r["want"][0]; U[k, 1 + r["coord"]] = r["want"][1]
    L = np.array([r["steps"] for r in rows]) / 1000; pay = np.array([r["pay"] for r in rows]) / L
    step = np.array([r["step"] for r in rows])
    S = np.eye(18) * 26 / 18; n = np.zeros(len(rows))
    for k in range(len(rows)):
        S += L[k] * np.outer(U[k], U[k]); n[k] = U[k] @ S @ U[k]
    ispay = U[:, 0] > .999
    out = []
    for a in range(26000, 260000, 26000):
        m = ispay & (step >= a) & (step < a + 26000)
        nn = (n[m] * L[m]).sum() / L[m].sum(); p = (pay[m] * L[m]).sum() / L[m].sum()
        out.append(f"{nn:.0f}:{p:.0f}({p/nn**.5:.0f})")
    print(name, "pay self n:pay(pay/root n)", *out)
    if ispay.all(): continue
    out = []
    for a in range(26000, 260000, 26000):
        m = (U[:, 2] > .999) & (step >= a) & (step < a + 26000)
        if m.sum() < 3: out.append("-"); continue
        nn = (n[m] * L[m]).sum() / L[m].sum(); p = (pay[m] * L[m]).sum() / L[m].sum()
        x = sum(r["change"][1] for r, q in zip(rows, m) if q) / L[m].sum()
        out.append(f"{nn:.0f}:{p:.0f}({p/nn**.5:.0f}) moves {x:.0f}({x/nn**.5:.0f})")
    print("   coordinate with the most movement, bare:", *out)
    other = ~ispay & (np.abs(U[:, 0]) < 1e-3) & (np.abs(U[:, 2]) < .999)
    for a in (26000, 104000, 182000):
        m = other & (step >= a) & (step < a + 78000)
        print("   other bare wants", a, f"steps {L[m].sum()*1000:.0f} pay {(pay[m]*L[m]).sum()/L[m].sum():.0f}")
