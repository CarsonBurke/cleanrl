"""The readings of LOOPS.md. usage (repo root): python benchmarks/whole_life_v1/loops_read.py ring | sets METRIC | wants METRIC | reached | curve LIFE METRIC FROM TO | needed LIFE METRIC [LAST] | later LIFE | foresight LIFE ; lines go to /var/tmp/loops/*.jsonl"""

import json
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/whole_life_v1", "benchmarks/practice_critic", "benchmarks/practice_updates"]
from loops import CACHE, FORKS, Graph, code_metric, energy, life, raw_metric  # noqa: E402

REACH = dict(raw=0.17, code=0.16)  # from loops_check.py
TIMES = [1, 2, 5, 10, 15, 20, *range(26, 61), *range(65, 201, 5), 300, 500, 1000]


def note(file, **row):
    os.makedirs(CACHE, exist_ok=True)
    clean = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
    with open(f"{CACHE}{file}.jsonl", "a") as f:
        f.write(json.dumps(clean, default=float) + "\n")
    print(json.dumps(clean, default=float), flush=True)


def turn_of(data):
    return (data["z"][:, 1] - data["s"][:, 1] + np.pi) % (2 * np.pi) - np.pi


# -- 1a, the sets of ring.py that were not reached, and the second life
def ring():
    from event import STILL, sets
    from learn import FORK, OUT
    from measure import Selves
    from ring import Lived

    encoder = Selves(OUT + "75k_1_0.pt")
    first, second = (torch.load(FORKS[k] + "fork.pt", map_location="cpu", weights_only=False)["storage"].numpy() for k in ("own", "p2"))
    masks = sets(first)
    todo = [(name, first, masks[name].ravel()) for name in STILL] + [("p2", second, np.ones(100000, bool))]
    for name, rows, kept in todo:
        data = Lived(rows, kept, encoder)
        pay = data.gains(None, 1)
        note("ring", set=name, forwards=data.gap(1, 1), backwards=data.gap(1, -1), pay=[round(data.goes_on(pay, r), 2) for r in (0.5, 1, 2)])
        del data
        torch.cuda.empty_cache()


# -- 1a, 1c, 1d: gap of the turn both ways, and the best loop for pay, set by set
def turning_gap(g, turn, back, way):
    """Least reach at which a loop turns on and on. The turn of a step is the recorded change, of a join the short way round."""
    pay, g.pay = g.pay, torch.as_tensor(way * turn, device="cuda").float()
    gives = lambda reach: g.best(reach, extra=way * back, price=0.0, tol=1e-4, sweeps=4000)["rate"] > 2 * np.pi / 3000  # noqa: E731
    low, high = 0.0, float(g.far[g.far < 1e9].max())
    out = np.inf
    if gives(high):
        while high - low > 0.03 * high and high > 0.02:
            mid = (low + high) / 2 if low else high / 2
            low, high = (low, mid) if gives(mid) else (mid, high)
        out = high
    g.pay = pay
    return out


def with_pieces(first, second, pieces):
    """The second life with some steps of the first behind it, and which rows are steps and which go on into the next."""
    rows = np.concatenate(pieces)
    pad = -len(rows) % 1000
    data = {k: np.concatenate([second[k], first[k][rows], np.repeat(first[k][:1], pad, 0)]) for k in ("s", "z", "act", "pay")}
    keep = np.arange(len(data["pay"])) < 100000 + len(rows)
    follows = (np.arange(len(keep)) + 1) % 1000 != 0
    follows[100000:] = False
    at = 100000
    for piece in pieces:
        follows[at : at + len(piece) - 1] = True
        at += len(piece)
    return data, keep, follows


def all_sets(metric):
    from event import MOVED, STILL, sets
    from loops_bridge import bridges

    first, second = life("own"), life("p2")
    stored = torch.load(FORKS["own"] + "fork.pt", map_location="cpu", weights_only=False)["storage"].numpy()
    masks, (over, others) = sets(stored), bridges(stored)
    todo = [(name, first, masks[name].ravel(), None) for name in MOVED + STILL] + [("p2", second, np.ones(100000, bool), None)]
    todo += [(name, *with_pieces(first, second, pieces)) for name, pieces in (("p2+bridge", over), ("p2+others", others))]
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi  # noqa: E731
    for name, data, keep, follows in todo:
        base = first if data is first else second
        embed = raw_metric(base["s"]) if metric == "raw" else code_metric("own" if base is first else "p2", 75000)
        g = Graph(embed(data["s"]), embed(data["z"]), data["pay"], widest=6.0, keep=keep, follows=follows)
        ahead, behind = (torch.as_tensor(data[k][:, 1], device="cuda").float() for k in "sz")
        back = (ahead[g.to.long()] - behind[:, None] + np.pi) % (2 * np.pi) - np.pi
        R = REACH[metric]
        best = {f"L{r:g}": g.best(r) for r in (R / 2, R, 2 * R, 1.0)}
        note(f"sets_{metric}", set=name, unit=g.unit, forwards=turning_gap(g, turn_of(data), back, 1), backwards=turning_gap(g, turn_of(data), back, -1),
             **{k: v["rate"] for k, v in best.items()}, bound=best[f"L{R:g}"]["bound"], loop=g.tell(best[f"L{R:g}"]["loop"], data) if best[f"L{R:g}"]["loop"] is not None else None)
        del g
        torch.cuda.empty_cache()


# -- 2: the record's best loop over a life
def stretches(pay, n):
    total = np.concatenate([np.zeros((len(pay) // 1000, 1)), np.cumsum(pay.reshape(-1, 1000), 1)], 1)
    return float((total[:, n:] - total[:, :-n]).max() / n)


def curve(name, metric, low, high):
    data = life(name)
    last = min(high * 1000, len(data["pay"]))
    data["energy"] = energy(name, data, min(len(data["pay"]), 200000))
    raw = raw_metric(data["s"])
    for t in [1000 * k for k in TIMES if low <= k and 1000 * k <= last]:
        began, now = time.time(), {k: v[:t] for k, v in data.items() if k != "energy" or t <= len(v)}
        embed = raw if metric == "raw" else code_metric(name, t)
        g = Graph(embed(now["s"]), embed(now["z"]), now["pay"], near=64 if t < 300000 else 32, widest=1.0)
        R = REACH[metric]
        tol = 0.05 if t < 300000 else 0.2
        best = {f"L{r:g}": g.best(r, tol=tol) for r in (R / 2, R, 2 * R, 1.0)}
        main = best[f"L{R:g}"]
        row = dict(t=t, unit=g.unit, **{k: v["rate"] for k, v in best.items()}, bound=main["bound"], **{f"S{n}": stretches(now["pay"], n) for n in (10, 30, 100, 1000)}, P=float(now["pay"][-1000:].mean()))
        if t in (26000, 30000, 40000, 50000, 75000, 100000, 150000, 200000) and main["loop"] is not None:
            row["honest"], row["energy_price"] = g.honest(R, g.charge(now["energy"][:, 0], now["energy"][:, 1]), tol=tol)
        note(f"curve_{name}_{metric}", **row, loop=g.tell(main["loop"], now) if main["loop"] is not None else None, seconds=time.time() - began)
        del g
        torch.cuda.empty_cache()


def needed(name, metric, last="60"):
    """For every episode that beats all before it: how wide joins must be allowed so that the record before it holds a loop that pays as much, with joins priced and for free."""
    data = life(name)
    per, embed = data["pay"].reshape(-1, 1000).mean(1), raw_metric(data["s"])
    for e in range(26, min(int(last), len(per))):
        if per[e] <= max(per[:e].max(), 0.5):
            continue
        t = 1000 * e
        now = {k: v[:t] for k, v in data.items()}
        if metric == "code":
            embed = code_metric(name, t)
        g = Graph(embed(now["s"]), embed(now["z"]), now["pay"], widest=2.0)
        need = {}
        for kind, price in (("priced", 1.0), ("free", 0.0)):
            low, high = 0.0, 2.0
            if g.best(high, price=price, tol=0.02)["rate"] < per[e]:
                need[kind] = np.inf
                continue
            while high - low > 0.02:
                mid = (low + high) / 2
                low, high = (low, mid) if g.best(mid, price=price, tol=0.02)["rate"] >= per[e] else (mid, high)
            need[kind] = high
        note(f"needed_{metric}", life=name, episode=e, P=float(per[e]), before=float(per[:e].max()), **need, **{f"L{r:g}": g.best(r, tol=0.02)["rate"] for r in (REACH[metric], 2 * REACH[metric], 1.0)}, **{f"S{n}": stretches(now["pay"], n) for n in (10, 30, 100)})
        del g
        torch.cuda.empty_cache()


# -- 2e: is what pays later near anything of the early record?
def later(name):
    data = life(name)
    n, R = len(data["pay"]), REACH
    per = data["pay"][: n // 1000 * 1000].reshape(-1, 1000).mean(1)
    for metric in ("raw", "code"):
        for t in (26, 50, 75):
            embed = raw_metric(data["s"]) if metric == "raw" else code_metric(name, 1000 * t)
            here = embed(data["s"][: 1000 * t])
            unit = (embed(data["z"][: 1000 * t]) - here).norm(dim=1).median()
            for end in (60, 100, 300):
                if n >= 1000 * end and end > t:
                    begin = max(end - 20, t)
                    top = np.argsort(-per[begin:end])[:2] + begin
                    x = embed(np.concatenate([data["s"][1000 * e : 1000 * e + 1000] for e in top]))
                    d = torch.cat([torch.cdist(part, here).amin(1) for part in x.split(500)]) / unit
                    note("later", life=name, metric=metric, early=t, late=end, pay=float(per[top].mean()), within_R=(d <= R[metric]).float().mean().item(), within_1=(d <= 1).float().mean().item(), median=d.median().item())


# -- 3: loops with gaps from early records
def foresight(name, metric="raw", loops=20, gap=(1.5, 10.0)):
    data = life(name)
    embed, R = raw_metric(data["s"]), REACH[metric]
    turn_all = turn_of(data)
    for t in (26000, 50000, 75000):
        now = {k: v[:t] for k, v in data.items()}
        if metric == "code":
            embed = code_metric(name, t)
        here = embed(now["s"])
        g = Graph(here, embed(now["z"]), now["pay"], widest=gap[0])
        here = here / g.unit
        after = slice(t, min(t + 100000, len(data["pay"])))
        per = data["pay"][after].reshape(-1, 1000).mean(1)
        top = np.argsort(-per)[: max(1, len(per) // 10)] + t // 1000
        paid = embed(np.concatenate([data["s"][1000 * e : 1000 * e + 1000] for e in top])) / g.unit
        alive = torch.ones(t, dtype=torch.bool, device="cuda")
        for k in range(loops):
            b = g.best(R, gap=gap, alive=alive, tol=0.05)
            if b["loop"] is None or not np.isfinite(b["rate"]):
                break
            at = here[torch.as_tensor(np.unique(b["loop"][:, 0]), device="cuda").long()]
            part = (torch.cdist(paid, at).amin(1) <= 1.5).float().mean().item()
            i = b["loop"][:, 0]
            wide = g.far[torch.as_tensor(i).cuda(), torch.as_tensor(b["loop"][:, 1]).cuda()] > R
            tell = g.tell(b["loop"], now)
            note(f"foresight_{metric}", life=name, t=t, rank=k, rate=b["rate"], bound=b["bound"], pay=tell["pay"], steps=tell["steps"], gaps=int(wide.sum()), turns=tell["turns"], upright=float(np.cos(now["s"][i, 1]).mean()),
                 speed=float(now["s"][i, 8].mean()), episodes=tell["episodes"], part=part, later_pay=float(per[top - t // 1000].mean()))
            alive &= torch.cat([torch.cdist(x, at).amin(1) > 1 for x in here.split(20000)])
        wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi  # noqa: E731
        ahead, behind = (torch.as_tensor(now[k][:, 1], device="cuda").float() for k in "sz")
        whole = torch.as_tensor(turn_all[:t], device="cuda").float()[:, None] + (ahead[g.to.long()] - behind[:, None] + np.pi) % (2 * np.pi) - np.pi
        for way in (1, -1):
            for wide in (1.5, 3.0):
                h = g if wide == 1.5 else Graph(embed(now["s"]), embed(now["z"]), now["pay"], widest=wide)
                w = whole if wide == 1.5 else torch.as_tensor(turn_all[:t], device="cuda").float()[:, None] + (ahead[h.to.long()] - behind[:, None] + np.pi) % (2 * np.pi) - np.pi
                for worth in (0, 1, 2, 5, 10, 20, 50):  # least worth of turning at which the best loop turns
                    b = h.best(R, gap=(wide, gap[1]), extra=way * worth * w, tol=0.05)
                    tell = h.tell(b["loop"], now) if b["loop"] is not None else dict(turns=0)
                    if way * tell["turns"] > 0.9:
                        i = torch.as_tensor(b["loop"], device="cuda").long()
                        far = h.far[i[:, 0], i[:, 1]]
                        time_ = (1 + far + torch.where(far > R, gap[1], 0.0)).sum().item()
                        note(f"turning_{metric}", life=name, t=t, way=way, widest=wide, worth=worth, rate=tell["pay"] * tell["steps"] / time_, pay=tell["pay"], steps=tell["steps"], gaps=int((far > R).sum()), turns=tell["turns"], per_step=tell["turns"] / tell["steps"], episodes=tell["episodes"])
                        break
                else:
                    note(f"turning_{metric}", life=name, t=t, way=way, widest=wide, worth=None)
        del g, h
        torch.cuda.empty_cache()


# -- 4: loops for the wants, and what the wants reach
def wants(metric):
    data = life("own")
    embed, spread = raw_metric(data["s"]) if metric == "raw" else code_metric("own", 100000), data["s"][:26000].std(0)
    g = Graph(embed(data["s"]), embed(data["z"]), data["pay"], widest=1.0)
    for k in [c for c in range(17) if c != 1]:
        for sign in (1, -1):
            g.pay = torch.as_tensor(sign * data["z"][:, k] / spread[k], device="cuda").float()
            for r in (REACH[metric], 2 * REACH[metric], 1.0):
                b = g.best(r, tol=0.02)
                tell = g.tell(b["loop"], data) if b["loop"] is not None else dict(pay=None, steps=0)
                note(f"wants_{metric}", k=k, sign=sign, reach=r, level=b["rate"], bound=b["bound"], pay=tell["pay"], steps=tell["steps"], widest=tell.get("widest"))


def reached():
    """Mean level over steps 100 to 500 of every want's own noiseless self from 8 resets, networks trained evenly on the frozen first life."""
    import gymnasium as gym
    from measure import Selves

    spread = life("own")["s"][:26000].std(0)
    names = [(k, sign) for k in range(17) for sign in (1, -1)]
    want = np.zeros((len(names) + 1, 18), np.float32)
    want[-1, 0] = 1
    for row, (k, sign) in enumerate(names):
        want[row, 1 + k] = sign
    envs = [gym.make("HalfCheetah-v4").unwrapped for _ in range(8 * len(want))]
    for file in ("even_1_40", *(f"evenlong_1_{u}" for u in (60, 80, 100, 120, 140, 160))):
        selves = Selves(f"/var/tmp/practice_updates/{file}.pt")
        raw = np.stack([env.reset(seed=9000 + i % 8)[0] for i, env in enumerate(envs)])
        level, pay = np.zeros((len(envs), 17)), np.zeros(len(envs))
        for t in range(500):
            action, _ = selves.act(selves.sense(raw), np.repeat(want, 8, 0))
            for i, env in enumerate(envs):
                raw[i], r, *_ = env.step(action[i])
                if t >= 100:
                    level[i] += raw[i] / 400
                    pay[i] += r / 400
        level, pay = level.reshape(-1, 8, 17).mean(1) / spread, pay.reshape(-1, 8).mean(1)
        note("reached", net=file, pay_self=pay[-1], pay_speed=level[-1, 8], wants=[[k, sign, round(sign * level[i, k], 3), round(pay[i], 3)] for i, (k, sign) in enumerate(names)], pay_self_levels=level[-1].round(3).tolist())


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "curve":
        curve(rest[0], rest[1], int(rest[2]), int(rest[3]))
    else:
        dict(ring=ring, sets=all_sets, wants=wants, reached=reached, later=later, needed=needed, foresight=foresight)[what](*rest)
