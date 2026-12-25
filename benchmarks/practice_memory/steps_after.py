"""Looked at after steps.py: is the random phase's coefficient caused by acting, where does it hold, and does it help the memory? usage (repo root): python benchmarks/practice_memory/steps_after.py STREAMS.pkl OUT_OF_MEMORY.pkl"""

import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "benchmarks/practice_memory")
from memory import PAY, SD, START, VARIANTS, Course, Memory, clocks, data, features, rest, score  # noqa: E402
from memory import NAMES as COORDINATES  # noqa: E402
from after import ends  # noqa: E402
from steps import AT, HEIGHT, MAIN, NAME, OTHERS, PITCH, SAVED, SPEED, Fit, held, main_fit, rank, show, signed, windows  # noqa: E402
from tables import ORDER, first_pay  # noqa: E402

LIVES = ("tape", "past 1", "past 2")
USE = VARIANTS["shared"]
LEVEL, GROWTH = (np.flatnonzero(np.array(COORDINATES) == n)[0] for n in ("c", "l*c"))


def join(streams):
    phases = [streams[f"random {i}"] for i in range(1, 21)]
    return {k: np.concatenate([p[k] for p in phases]) for k in ("state", "action", "change", "pay", "bad")} | {"reach": phases[0]["reach"]}


def from_state(state, targets, episode, seed=0):
    """What the start state alone foretells of ``targets``: a small network fitted on the other half of the random phases."""
    torch.manual_seed(seed)
    F = np.c_[np.delete(state, PITCH, 1), np.sin(state[:, PITCH]), np.cos(state[:, PITCH])]
    F, T = torch.tensor((F - F.mean(0)) / F.std(0), dtype=torch.float32), torch.tensor((targets - targets.mean(0)) / targets.std(0), dtype=torch.float32)
    half, out = (episode // 26) % 2, np.zeros_like(targets)
    for h in (0, 1):
        phase = episode // 26 // 2
        fit, check, test = np.flatnonzero((half != h) & (phase != 9)), np.flatnonzero((half != h) & (phase == 9)), np.flatnonzero(half == h)
        net = torch.nn.Sequential(torch.nn.Linear(F.shape[1], 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, T.shape[1]))
        opt, best, worse = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2), (np.inf, None), 0
        for _ in range(200):
            for batch in torch.randperm(len(fit)).split(256):
                loss = ((net(F[fit[batch]]) - T[fit[batch]]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                now = ((net(F[check]) - T[check]) ** 2).mean().item()
            best, worse = ((now, {k: v.clone() for k, v in net.state_dict().items()}), 0) if now < best[0] else (best, worse + 1)
            if worse == 10:
                break
        net.load_state_dict(best[1])
        with torch.no_grad():
            out[test] = net(F[test]).numpy() * targets.std(0) + targets.mean(0)
    return out


def by_instruments(d, action, w):
    """Changes foretold by the window's random actions, each also times the start state; first stage from the other half of the random phases. All coordinates; pitch alone."""
    A = np.stack([action[d["first"] + j] for j in range(w)], 1).reshape(len(d["y"]), -1)
    Z = held(d["state"])
    Z = (Z - Z.mean(0)) / Z.std(0)
    A = np.concatenate([A] + [A * Z[:, [j]] for j in range(Z.shape[1])], 1)
    X, y, half = d["X"][:, OTHERS], d["y"], (d["episode"] // 26) % 2
    Y = np.c_[X, y]
    for h in (0, 1):  # what the start state foretells goes first
        z = np.c_[np.ones((half == h).sum()), Z[half == h]]
        Y[half == h] -= z @ np.linalg.lstsq(z, Y[half == h], rcond=None)[0]
    H = np.zeros_like(X)
    for h in (0, 1):
        a = A[half != h]
        H[half == h] = A[half == h] @ np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[1]), a.T @ Y[half != h, :-1])
    X, y, out = Y[:, :-1], Y[:, -1], []
    for keep in (np.arange(16), np.array([AT[PITCH]])):
        h, x = H[:, keep], X[:, keep]
        J = np.linalg.inv(h.T @ x)
        e = y - x @ (b := J @ h.T @ y)
        g = np.zeros((d["episode"].max() + 1, len(keep)))
        np.add.at(g, d["episode"], h * e[:, None])
        i = int(np.flatnonzero(keep == AT[PITCH])[0])
        out.append(show(b[i], np.sqrt((J @ g.T @ g @ J.T)[i, i])))
    return out, np.corrcoef(H[:, AT[PITCH]], X[:, AT[PITCH]])[0, 1]


def compare(out, b0):
    courses = {n: Course(NAME[n], Path("/var/tmp/practice_critic")) for n in ORDER}
    cases = {n: ends(courses[n]) for n in ORDER}
    pays = {n: first_pay(out, n) for n in ORDER}
    gain = np.r_[b0, 0.0]
    worth = {"none": lambda x, k: 0.0, "growing": lambda x, k: gain[k] * x[..., GROWTH], "level": lambda x, k: gain[k] * x[..., LEVEL]}
    Q, base = np.diag(SD[USE] ** 2), {}
    for drift in (0.0, 3.0):
        for label, extra in worth.items():
            res, claims = [], {}
            for name in ORDER:
                m, look, last_t, last = Memory(USE), sorted({c[0] for c in cases[name]}), START, out[name]["last"]
                held_ = {(r[0], r[1]): r[5]["held"] for r in out[name]["end"]}
                got, one = [], []
                for r in [*out[name]["rows"], None]:
                    t = r[0] if r else np.inf
                    while look and look[0] <= t:
                        now = look.pop(0)
                        P, ahead = m.P + drift * np.log2(now / last_t) * Q, drift * np.log2((now + last) / 2 / now) * Q
                        for c in (c for c in cases[name] if c[0] == now):
                            x = c[2][USE]
                            mean, sd = x @ m.S + extra(c[2], c[1]), np.sqrt(m.b / m.a * (c[3] + x @ (P + ahead) @ x))
                            got.append((c[1], score(mean, sd, 2 * m.a, c[4])[0], score(*held_[now, c[1]], c[4])[0], abs(c[4] - mean) / sd, abs(c[4] - mean)))
                        psi = np.array([rest(courses[name], k, *courses[name].state(k, now), now, last - now) for k in range(PAY + 1)])
                        claims[name, now] = np.array([x[USE] @ m.S + extra(x, k) for k, x in enumerate(psi)]), np.sqrt(m.b / m.a * np.einsum("ki,ij,kj->k", psi[:, USE], P, psi[:, USE]))
                    if r is None:
                        break
                    m.P += drift * np.log2(t / last_t) * Q
                    last_t, noise = t, (r[3] + 0.5) / r[3]
                    if r[1] < PAY:
                        mean, sd, df = m.predict(r[6], noise)
                        one.append((score(mean + extra(r[6], r[1]), sd, df, r[4])[0], abs(mean + extra(r[6], r[1]) - r[4])))
                    m.write(r[5], r[4] - extra(r[5], r[1]), noise)
                g = np.array(got)
                w, p = g[g[:, 0] < PAY], g[g[:, 0] == PITCH]
                res.append([w[:, 1].mean(), (w[:, 1] - w[:, 2]).mean(), (w[:, 3] < 1).mean(), (w[:, 3] < 2).mean(), w[:, 4].mean(), p[:, 1].mean(), p[:, 4].mean(), *np.mean(one, 0)])
            a = np.array(res)
            base[label, drift] = a
            d, dp = a[:, 0] - base["none", drift][:, 0], a[:, 5] - base["none", drift][:, 5]
            print(f"   drift {drift:g} prior {label:8} over none {d.mean():+.2f} ({(d > 0).sum()}/11), pitch {dp.mean():+.2f} ({(dp > 0).sum()}/11); over held {a[:, 1].mean():+.2f} ({(a[:, 1] > 0).sum()}/11); within 1/2 {a[:, 2].mean():.2f}/{a[:, 3].mean():.2f}; error {a[:, 4].mean():.2f}, pitch {a[:, 6].mean():.2f}; one stretch {a[:, 7].mean():.2f}, {a[:, 8].mean():.2f}")
            for before in (100, 50):
                line = []
                for name in ORDER:
                    if pays[name] and (t := 10 * np.floor((pays[name][0] - before) / 10)) >= 40:
                        mean, sd = claims[name, t]
                        line.append(f"{name} {1 + (mean[:PAY] > mean[PITCH]).sum()}/{1 + ((mean + sd)[:PAY] > (mean + sd)[PITCH]).sum()}")
                print(f"      rank of +pitch {before}k before it pays, beta 0/1:", ", ".join(line))
            never = [n for n in ORDER if not pays[n]]
            print("      in the lives where it never paid, at 100k (v3_pitchenc 80k):", ", ".join(f"{n} {1 + (claims[n, 80.0 if n == 'v3_pitchenc' else 100.0][0][:PAY] > claims[n, 80.0 if n == 'v3_pitchenc' else 100.0][0][PITCH]).sum()}" for n in never))


def main():
    torch.set_num_threads(1)
    streams, out = pickle.load(open(sys.argv[1], "rb")), pickle.load(open(sys.argv[2], "rb"))
    all_ = join(streams)
    print("1. CAUSED? 520k random steps. After the start state's own forecast (a network, crossfitted) is taken from pay and changes, only the actions are left to cause the rest. b of pitch: all together, alone; share of variance the start state foretells of pay, of pitch's change")
    for w in (3, 10, 30, 100):
        d = windows(all_, w, len(all_["pay"]))
        Y = np.c_[d["X"][:, OTHERS], d["y"]]
        rows = np.arange(len(Y)) if len(Y) < 60000 else np.random.default_rng(1).permutation(len(Y))[:60000]
        Y, e, state = Y[rows], d["episode"][rows], d["state"][rows]
        R = Y - from_state(state, Y, e)
        f, g = Fit(R[:, :-1], None, R[:, -1], e), Fit(R[:, [AT[PITCH]]], None, R[:, -1], e)
        r2 = 1 - (R**2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
        print(f"   w{w:<3} {show(f.b[AT[PITCH]], f.width[AT[PITCH]])} {show(g.b[0], g.width[0])}  foretold {r2[-1]:.2f} {r2[AT[PITCH]]:.2f}   height {show(f.b[AT[HEIGHT]], f.width[AT[HEIGHT]])}")
    print("   by instruments: the window's actions, also times the start state")
    for w in (1, 3, 10):
        d = windows(all_, w, len(all_["pay"]) if w > 1 else 130000)
        (a, b), r = by_instruments(d, all_["action"], w)
        print(f"   w{w:<3} {a} {b}  strength {r:.2f}")

    print("\n2. WHERE DOES IT HOLD? b of pitch, fixed start, w 30, by the speed at the start of the window (sd of pitch change)")
    groups = [("20 random phases", all_, 0, 520000)] + [(n, streams[n], a, b) for n in LIVES for a, b in ((26000, 50000), (50000, 100000))]
    for label, s, a, b in groups:
        d = windows(s, MAIN, b, a)
        v, line = d["state"][:, SPEED], []
        for lo, hi in ((-99, 1), (1, 3), (3, 6), (6, 99)):
            m = (v >= lo) & (v < hi)
            if m.sum() < 150:
                line.append(f"{lo}..{hi}: - ({m.sum()})")
                continue
            f = Fit(d["X"][m][:, OTHERS], held(d["state"][m]), d["y"][m], d["episode"][m])
            line.append(f"{lo}..{hi}: {show(f.b[AT[PITCH]], f.width[AT[PITCH]])} (n {m.sum()}, sd {100 * d['X'][m, PITCH].std():.0f})")
        up = np.cos(d["state"][:, PITCH]) > 0
        for name, m in (("upright", up), ("on its back", ~up)):
            f = Fit(d["X"][m][:, OTHERS], held(d["state"][m]), d["y"][m], d["episode"][m]) if m.sum() >= 150 else None
            line.append(f"{name}: {show(f.b[AT[PITCH]], f.width[AT[PITCH]]) if f else '-'} ({m.sum()})")
        print(f"   {label:16} {a // 1000}-{b // 1000}k ", "  ".join(line))

    print("\n3. TURNS FORESEEN. Pay in the saved policies' windows (all of them with pitch over 20 ranges per 1k steps) against constant + b x pitch change from the lives' own random phase (plain and fixed start), w 30 and 100; slope of pay on that part")
    r1 = streams["random 1"]
    print("   largest pitch change per window in the random phase, ranges per 1k steps:", {w: float((100 * np.abs(windows(r1, w, 26000)["X"][:, PITCH]).max()).round(0)) for w in (30, 100)})
    for run, step in SAVED:
        z = np.load(f"/var/tmp/practice/lives/{run}_{step}.npz")
        flat = lambda x: x.swapaxes(0, 1).reshape(25000, *x.shape[2:]).astype(float)  # noqa: E731
        first = flat(z["life_first"]).astype(bool)
        first[::1000] = False
        s = dict(state=flat(z["life_obs"]), change=flat(z["life_nxt"] - z["life_obs"]), pay=flat(z["life_rew"]), bad=flat(z["life_broke"]).astype(bool) | first, reach=r1["reach"])
        line = []
        for w in (30, 100):
            d, q = windows(s, w, 25000), windows(r1, w, 26000)
            m = d["X"][:, PITCH] > 0.2
            if m.sum() < 30:
                line.append(f"w{w}: {m.sum()} windows")
                continue
            p, y = d["X"][m, PITCH], d["y"][m]
            for kind, f in (("plain", Fit(q["X"][:, OTHERS], None, q["y"], q["episode"])), ("fixed", main_fit(r1, w, 26000))):
                b = f.b[AT[PITCH]]
                line.append(f"w{w} {kind}: pays {y.mean():.1f}, foreseen {q['y'].mean() + b * p.mean():.1f}, slope {np.polyfit(b * p, y, 1)[0]:+.2f}")
        print(f"   {run} {step // 1000}k ", "   ".join(line))

    print("\n4. RANKS with the random phase's coefficient b0. By b0 alone in the 20 phases; +speed's b0 c against +pitch's b0 c in the lives")
    print("   b0 alone:", [int(rank(signed(main_fit(streams[f"random {i}"], MAIN, 26000).b))) for i in range(1, 21)])
    b0 = signed(main_fit(r1, MAIN, 26000).b)
    d = windows(r1, MAIN, 26000)
    v0 = Fit(d["X"][:, [SPEED]], held(d["state"]), d["y"], d["episode"]).b[0]
    for t in (50, 75, 100):
        line = []
        for n in ORDER:
            course = Course(NAME[n], Path("/var/tmp/practice_critic"))
            if t <= course.last:
                c = np.array([course.life.recent(k, t)[1] for k in range(PAY)]) / 100
                line.append(f"{n} {v0 * c[SPEED]:+.2f}/{b0[PITCH] * c[PITCH]:+.2f}")
        print(f"   {t}k:", "  ".join(line))

    print("\n5. AS THE PRIOR MEAN, b0 from the lives' own random phase. To the end, the 34 wants")
    b0[[SPEED, SPEED + 17]] = 0
    compare(out, b0)


if __name__ == "__main__":
    main()
