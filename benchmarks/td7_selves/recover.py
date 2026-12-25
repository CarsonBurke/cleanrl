"""Do pay stretches fall below the pay self's own evaluation because of where practice left the body? From logs alone. usage: python recover.py RUN CONTROL FROM_K TO_K
A stretch ends with chance 0.01 per step whatever happens, so pay against age needs no correction for its length. Pay stretches that follow each other are one spell; age = steps since practice ended, or since the reset if the
episode had none yet. Pay of a stretch = sum over age bins of (steps in the bin) x (own noiseless evaluation per step at that time) x f, f fitted by weighted least squares; 90% intervals resample episodes.
The body at the start of a spell is the sum of the logged changes since the reset (its start noise, 0.1, is unknown). The changes are in ranges of the random phase, which is lived again with the trainer's own belief and checked against plan.jsonl."""
import sys, glob, json, importlib.util, numpy as np, gymnasium as gym
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA
sys.path.insert(0, "."); RUN, CONTROL, A, B = sys.argv[1], sys.argv[2], int(sys.argv[3]) * 1000, int(sys.argv[4]) * 1000; BINS = np.array([0, 10, 20, 40, 80, 160, 320, 1000]); K = len(BINS) - 1; R = np.random.default_rng(0)
def reach(run, d):
    s = importlib.util.spec_from_file_location(run, f"cleanrl/td7/selves/{run}.py"); T = importlib.util.module_from_spec(s); sys.modules[run] = T; s.loader.exec_module(T)
    env = getattr(T, "make_env", gym.make)("HalfCheetah-v4"); env.action_space.seed(1); b = T.PracticeBelief(17, 1); env.reset(seed=1)
    for t in range(26000):
        raw, r, _, end, _ = env.step(env.action_space.sample()); b.random_step(raw, float(r))
        if end: b.random_episode_end(); env.reset()
    try: print("random phase lived again: largest difference from the logged free chances", np.abs(np.round(b.free, 4) - json.loads(open(d + "/plan.jsonl").readline())["free"]).max())
    except (ValueError, FileNotFoundError): print("no plan logged to check the random phase against")
    return b.reach
def load(run):
    d = glob.glob(f"runs/HalfCheetah-v4__{run}__1__*")[0]; e = EA(d, size_guidance={"scalars": 0}); e.Reload(); g = lambda t: np.array([(x.step, x.value) for x in e.Scalars(t)]); ev = g("charts/episodic_return"); w = reach(run, d)
    ends = g("life/mixed_return")[:, 0] + 1; broke = {int(x.step) + 1 for x in e.Scalars("breaks/episode") if x.value} if "breaks/episode" in e.Tags()["scalars"] else set(); rows, ep, cum, age, start = [], None, None, 0, None
    for x in map(json.loads, open(d + "/stretches.jsonl")):
        a, n, pay = x["step"] - x["steps"], x["steps"], x["ray"] == -1
        at = int(np.searchsorted(ends, a, "right"))  # the episode the stretch lies in; one the run stopped in has no end
        if at != ep: ep, cum, kind, age = at, np.zeros(17), None, 0; whole = at < len(ends) and int(ends[at]) not in broke and a == (ends[at - 1] if at else 0)
        if kind is not pay: age, start, clean = 0, cum.copy(), kind is None
        rows.append(dict(step=x["step"], ep=ep, whole=whole, pay=pay, n=n, y=x["pay"], age=age, clean=clean, pitch=(start[1] + np.pi) % (2 * np.pi) - np.pi, speed=start[8], bare=x["ray"] is not None, coord=x["coord"], sign=x["want"][1] > 0, end_pitch=(cum[1] + x["change"][1] * w[1] + np.pi) % (2 * np.pi) - np.pi))
        cum += np.array(x["change"]) * w; age += n; kind = pay
    c = {k: np.array([r[k] for r in rows]) for k in rows[0]}; c["ev"] = np.interp(c["step"] - c["n"] / 2, ev[:, 0], ev[:, 1]) / 1000
    m = c["whole"] & (c["step"] > A) & (c["step"] <= B)
    return {k: v[m] for k, v in c.items()}
def fit(c, m, unit=None, boot=True):
    lo = c["age"][m][:, None]; over = np.clip(np.minimum(lo + c["n"][m][:, None], BINS[1:]) - np.maximum(lo, BINS[:-1]), 0, None); X = over * (c["ev"][m][:, None] if unit is None else unit); y, n, ep = c["y"][m], c["n"][m], c["ep"][m]; eps = np.unique(ep); at = np.searchsorted(eps, ep)
    def go(k): w = k[at] / n; return np.linalg.lstsq((X * w[:, None]).T @ X + 1e-9 * np.eye(K), (X * w[:, None]).T @ y, rcond=None)[0]
    if not boot: return go(np.ones(len(eps)))
    return go(np.ones(len(eps))), np.percentile([go(np.bincount(R.integers(len(eps), size=len(eps)), minlength=len(eps)).astype(float)) for _ in range(300)], [5, 95], axis=0), over.sum(0)
def show(name, c, m, unit=None):
    if m.sum() < 25: return print(f"{name:34s} {m.sum()} stretches: too few")
    f, (l, h), n = fit(c, m, unit); print(f"{name:34s} {c['n'][m].sum() / 1e3:6.1f}k steps, mean {c['y'][m].sum() / (c['n'][m] * (c['ev'][m] if unit is None else unit)).sum():.2f} |" + "".join(f" {x:5.2f} [{p:5.2f},{q:5.2f}]" if k > 60 else f"{'-':>20s}" for x, p, q, k in zip(f, l, h, n)))
c, o = load(RUN), load(CONTROL); print(f"\n{RUN}, {A // 1000}k-{B // 1000}k. Pay as a share of the run's own evaluation at the time, by steps since the spell began\n{'spell':58s} |" + "".join(f" {f'{a}-{b}':>19s}" for a, b in zip(BINS, BINS[1:])))
p, q = c["pay"], ~c["clean"]; deg = np.degrees(np.abs(c["pitch"])); med = np.median(c["speed"][p & q])
show("control, from reset", o, o["pay"]); show("pay, from reset", c, p & ~q); show("pay, after practice", c, p & q)
for n, m in (("  upright (<45 deg)", deg < 45), ("  tilted (45-135)", (deg >= 45) & (deg <= 135)), ("  on its back (>135)", deg > 135), (f"  speed below {med:.1f} m/s", c["speed"] < med), (f"  speed above {med:.1f} m/s", c["speed"] >= med)): show(n, c, p & q & m)
print("practice, share of the pay self's evaluation"); show("practice, from reset", c, ~p & ~q); show("practice, after pay", c, ~p & q)
late = p & (c["age"] + c["n"] > 200); print(f"pose at the end of pay spells older than 200 steps: upright {np.mean(np.abs(c['end_pitch'][late]) < np.pi / 4):.2f}, on its back {np.mean(np.abs(c['end_pitch'][late]) > .75 * np.pi):.2f} (n {late.sum()}); at the start after practice: upright {np.mean(deg[p & q] < 45):.2f}, on its back {np.mean(deg[p & q] > 135):.2f}")
n, y, ev = c["n"], c["y"], c["ev"]; ratio = o["y"].sum() / (o["n"] * o["ev"]).sum(); gap = lambda m: (n[m] * ev[m] * ratio - y[m]).sum() / 1e6
print(f"control lives at {ratio:.3f} of its evaluation. Below that share of its own evaluation, {RUN} earned: in pay steps {gap(p):.3f}M (after practice {gap(p & q):.3f}, from reset {gap(p & ~q):.3f}); in practice steps {gap(~p):.3f}M")
own = lambda m: y[m].sum() / (n[m] * ev[m]).sum(); W = 10000; win = (c["step"] - 1) // W; living = np.zeros(2)  # debt.py's "living", split into the part of pay steps and that of practice steps, which it prices at the pay stretches' rate
for w in np.unique(win):
    m, mo = win == w, (o["step"] - 1) // W == w; short = ev[m].mean() - y[m & p].sum() / n[m & p].sum() - (o["ev"][mo].mean() - o["y"][mo].sum() / o["n"][mo].sum()); living += short * np.array([n[m & p].sum(), n[m & ~p].sum()]) / 1e6
print(f"debt.py's living part, 10k windows: {living.sum():.2f}M = pay steps {living[0]:.2f} + practice steps priced at the pay stretches' rate {living[1]:.2f}")
# Other ways of dividing an episode, by the fitted courses: assumes that the course depends only on age and on whether the spell began at the reset or in the other kind. Learning is taken as unchanged. Same number of steps of each kind.
AGE = np.arange(1000); at = np.searchsorted(BINS, AGE, "right") - 1
def course(g, m): return fit(g, m, boot=False)[at]
def layouts(g):
    P, Q = g["pay"], ~g["clean"]; pr, ap, tr, ta = (course(g, m) for m in (P & ~Q, P & Q, ~P & ~Q, ~P & Q)); now = lambda m: g["y"][m].sum() / (g["n"][m] * g["ev"][m]).sum()
    return np.array([[now(P), now(~P)], [pr.mean(), tr.mean()], [pr[:500].mean(), ta[:500].mean()], [ap[:500].mean(), tr[:500].mean()]])
eps = np.unique(c["ep"]); where = [np.flatnonzero(c["ep"] == e) for e in eps]; base = layouts(c); money = np.array([(n[p] * ev[p]).sum(), (n[~p] * ev[~p]).sum()]) / 1e6
draws = [np.concatenate([where[i] for i in R.integers(len(eps), size=len(eps))]) for _ in range(300)]; B_ = [layouts({k_: v[d_] for k_, v in c.items()}) for d_ in draws]; print(f"{'layout of 1000 steps':34s}   pay share  practice share | gain over now, M: pay, practice, both [5%, 95%]")
for r_, name in enumerate(("as lived", "whole episodes of one kind", "500 pay, then 500 practice", "500 practice, then 500 pay")):
    g = (base[r_] - base[0]) * money; both = [((b_[r_] - b_[0]) * money).sum() for b_ in B_]; print(f"{name:34s} {base[r_][0]:10.3f} {base[r_][1]:14.3f} | {g[0]:+.2f} {g[1]:+.2f} {g.sum():+.2f} [{np.percentile(both, 5):+.2f}, {np.percentile(both, 95):+.2f}]")
np.savez(f"/var/tmp/practice/recover_{RUN}.npz", **c); np.savez(f"/var/tmp/practice/recover_{CONTROL}.npz", **o)
