"""Would the shadow price of movement have kept a life at forward pitch until it paid, and let go of the rest? See DESIGN.md. usage (repo root): python benchmarks/whole_life_v1/price.py STREAMS.pkl

Recorded lives as lived: had the rule acted, they would have been other lives."""

import pickle
import sys

import numpy as np

sys.path[:0] = ["benchmarks/practice_memory", "benchmarks/practice_course", "benchmarks/td7_selves", "."]
from forecast import Life  # noqa: E402
from steps import NAME, ORDER, PITCH, data, held, life_rows, windows  # noqa: E402
from tables import first_pay  # noqa: E402
from want import posterior  # noqa: E402

T, FIRST = 1000.0, 40.0
data.LAST["practice_value_v11_fine"], data.SHORT["practice_value_v11_fine"], NAME["v11_fine"] = 500, "v11_fine", "practice_value_v11_fine"


def slope(x, y):
    ok = (x > 0) & (y > 0)
    return np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0] if ok.sum() >= 3 else np.nan


def main():
    s = pickle.load(open(sys.argv[1], "rb"))["random 1"]
    w = windows(s, 30, s["random"])
    m = posterior(w["X"], held(w["state"]), w["y"], w["episode"])[0]
    theta = np.r_[m, -m]  # pay per step for 100 ranges per 1000 steps
    hop = s["change"][: s["random"]].reshape(-1, 100, 17).sum(1) / s["reach"]
    start = np.r_[np.maximum(hop, 0).sum(0), np.maximum(-hop, 0).sum(0)]
    print("theta of +pitch", theta[PITCH].round(2), " stock of +pitch after random acting", start[PITCH].round(1), "ranges")
    kept, corrected = {"K": [], "n": []}, []
    hold_ = lambda r, sel: f"{(r[sel] >= 1).mean():.2f} of {sel.sum()}"  # noqa: E731
    for name in [*ORDER, "v11_fine"]:
        life, d, pays = Life(NAME[name]), life_rows(NAME[name]), first_pay(None, name)
        up = np.c_[np.maximum(d["change"], 0), np.maximum(-d["change"], 0)]
        stock = start + np.r_[np.zeros((1, 34)), up.cumsum(0)]
        pay = np.maximum(d["rate"] * d["steps"], 0) * (d["want"] == data.PAY)
        distance = np.r_[0, pay.cumsum()]
        looks = np.arange(FIRST, life.last + 0.1, 5)
        at = lambda t: np.searchsorted(d["t"], t, side="right")  # noqa: E731
        blocks = np.arange(30, life.last + 0.1, 2.5)
        speed = np.array([life.window(data.PAY, b - 2.5, b)[1] for b in blocks])
        far = np.array([distance[at(b)] for b in blocks])
        end = pays[0] if pays else life.last
        factor, marks, rows, G = np.ones(34), {}, [(0, 0, 0)] * 34, np.full((len(looks), 34), np.nan)
        R, own, rates, alphas = {q: np.full((len(looks), 34), np.nan) for q in kept}, np.zeros((len(looks), 34)), np.zeros((len(looks), 34)), []
        for i, t in enumerate(looks):
            a = max(np.nan_to_num(slope(far[blocks <= t], speed[blocks <= t])), 0)
            alphas.append(a)
            level = life.window(data.PAY, t - 20, t)[1]
            mine = (d["want"] == data.PAY) & (d["t"] > t - 20) & (d["t"] <= t)
            its = d["change"][mine].sum(0) / d["steps"][mine].sum()
            its = np.r_[its, -its]
            for k in range(34):
                n = life.own(k, t)
                own[i, k] = n
                if n < 0.25:
                    continue
                y, c = life.recent(k, t)
                rates[i, k] = c
                give = max(level - y, 1e-3)
                # the claim made a doubling of own practice ago against what the gap to the pay self did since
                step = int(np.floor(np.log2(n))) if n >= 1 else -1
                if step >= 0 and (k, step) not in marks:
                    if (k, step - 1) in marks:
                        gap, claimed = marks[k, step - 1]
                        xx, xy, yy = rows[k]
                        z = gap - (level - y)
                        rows[k] = xx + claimed**2, xy + claimed * (z - claimed), yy + (z - claimed) ** 2
                        xx, xy, yy = rows[k]
                        noise = (2 + yy) / (2 + sum((k, j) in marks for j in range(step)))
                        factor[k] = 1 + xy / (xx + noise)
                    marks[k, step] = level - y, theta[k] * (2**a - 1) * c / 100
                G[i, k] = factor[k]
                for q, per in (("K", a / stock[at(t), k]), ("n", a / n)):
                    price = (T - t) * theta[k] * max(c, 0) * per * (1 if q == "K" else 1 / max(c, 1e-9))
                    R[q][i, k] = price * (c - its[k]) / 100 / give
        n = own[:, PITCH]
        span = (n >= 1) & (looks < end)
        move = looks[np.flatnonzero((rates[:, PITCH] > 20) & (n >= 1))[0]] if ((rates[:, PITCH] > 20) & (n >= 1)).any() else np.inf
        before = span & (looks < move)
        stocks = np.array([stock[at(t), PITCH] for t in looks])
        line = f"{name:12} pays {end if pays else 'never':>6}  moves {move:5}  a of pay {alphas[4]:.2f} at 60k, {np.array(alphas)[looks <= end][-1]:.2f} at the end; a of pitch on K {slope(stocks[span], rates[span, PITCH]):.2f}, on n {slope(n[span], rates[span, PITCH]):.2f}"
        for q in kept:
            r = R[q]
            others = np.delete(np.arange(34), PITCH)
            steps = np.diff(own, axis=0, prepend=0)[:, others]
            held_on = (np.nan_to_num(r[:, others]) >= 1) & (looks[:, None] < end)
            share = (steps * held_on).sum() / max(steps[looks < end].sum(), 1e-9)
            hold = lambda sel: f"{(np.nan_to_num(r[sel, PITCH]) >= 1).mean():.2f} of {sel.sum()}" if sel.any() else "-"  # noqa: E731
            kept[q].append((name, bool(pays), (np.nan_to_num(r[span, PITCH]) >= 1).mean(), share))
            line += f"\n   by {q}: holds {hold(span)}, before it moves {hold(before)}; others kept {share:.2f} of their steps; R of pitch at quarters of the span " + " ".join(f"{x:.2g}" for x in np.quantile(np.nan_to_num(r[span, PITCH]), [0, .25, .5, .75, 1]))
            top = np.nan_to_num(r[span][:, others]).max(1)
            line += f"; pitch above all others at {(np.nan_to_num(r[span, PITCH]) > top).mean():.2f}"
        late, r = looks >= 40, np.nan_to_num(R["n"][:, PITCH] * np.maximum(np.nan_to_num(G[:, PITCH]), 0))
        off = np.flatnonzero((r >= 1) & late)
        line += f"\n   by n, corrected: holds {hold_(r, span)}; last look at which it still held {looks[off[-1]] if len(off) else 0:g} of {life.last}k; g at 1, 2, 4 .. k own steps " + " ".join(f"{G[(own[:, PITCH] >= q), PITCH][0]:.2f}" for q in 2.0 ** np.arange(1, 8) if (own[:, PITCH] >= q).any())
        corrected.append((name, bool(pays), (r[span] >= 1).mean(), looks[off[-1]] if len(off) else 0, life.last))
        t2 = np.corrcoef(np.log(blocks), np.log(np.maximum(far, 1e-3)))[0, 1] ** 2
        print(line, f"\n   ln distance of the pay self told by ln life time: R2 {t2:.3f}")
    for q, rows in kept.items():
        took = [r for r in rows if r[1]]
        print(f"\nby {q}: holds at 80% of the looks in {sum(r[2] >= 0.8 for r in took)} of {len(took)} lives where pitch paid; others kept, mean {np.mean([r[3] for r in rows]):.2f}, over .2 in {sum(r[3] > 0.2 for r in rows)} of {len(rows)}")
    print("by n, corrected: holds at 80% in", sum(r[2] >= 0.8 for r in corrected if r[1]), "of", sum(r[1] for r in corrected), "; where pitch never paid, last look held / end:", [(r[0], r[3], r[4]) for r in corrected if not r[1]])


if __name__ == "__main__":
    main()
