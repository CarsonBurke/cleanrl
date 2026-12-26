"""Section 5 of LOOPS.md: do like states stay alike along the best loops, and do recorded steps lead back to them? usage (repo root): python benchmarks/whole_life_v1/loops_along.py raw|code"""

import sys

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/whole_life_v1", "benchmarks/practice_critic", "benchmarks/practice_updates"]
from loops import FORKS, Graph, code_metric, life, raw_metric  # noqa: E402
from loops_bridge import bridges  # noqa: E402
from loops_read import REACH, note, turn_of, turning_gap, with_pieces  # noqa: E402


def along(g, here, there, act, keep, follows, loop, R, local):
    """Growth per step of the distance between near neighbours with near acts, and the share of the loop's steps that recorded steps beside it lead back to."""
    i = torch.as_tensor(loop[:, 0], device="cuda").long()
    n = len(i)
    on = torch.zeros(g.n, dtype=torch.bool, device="cuda").index_fill(0, i, True)
    rows = keep.nonzero().squeeze(1)
    base = torch.cat([here[rows], act[rows], torch.ones(len(rows), 1, device="cuda")], 1).double()
    fit = torch.linalg.solve(base.T @ base + 1e-3 * torch.eye(base.shape[1], device="cuda"), base.T @ there[rows].double())
    push = fit[here.shape[1] : here.shape[1] + 6].float()
    to_loop = torch.cat([torch.cdist(x, here[i]).amin(1) for x in here.split(20000)])  # of every start
    nearest_after = torch.cat([torch.cdist(x, here[i]).amin(1) for x in there.split(20000)])
    best, at, going = nearest_after.clone(), torch.arange(g.n, device="cuda"), torch.ones(g.n, dtype=torch.bool, device="cuda")
    for _ in range(4):
        going = going & follows[at]
        at = torch.where(going, at + 1, at)
        best = torch.where(going, torch.minimum(best, nearest_after[at]), best)
    returns = keep & ~on & (to_loop > R) & (best < to_loop / 2)
    grow, back, pairs, maps = [], [], [], []
    for a in i.tolist():
        d0 = (here - here[a]).norm(dim=1)
        near = keep & ~on & (d0 <= 1) & ((act - act[a]).square().mean(1).sqrt() <= 0.5)
        j = near.nonzero().squeeze(1)
        if len(j):
            d1 = (there[j] - there[a] - (act[j] - act[a]) @ push).norm(dim=1)
            grow.append((d1.clamp(min=1e-3) / d0[j].clamp(min=1e-3)).log().mean().item())
        pairs.append(len(j))
        back.append(bool((returns & (d0 <= 1)).any()))
        if local:
            k = torch.where(keep, d0, torch.inf).topk(201, largest=False).indices[1:]
            x = torch.cat([here[k] - here[a], act[k] - act[a]], 1).double()
            f = torch.linalg.solve(x.T @ x + 1e-2 * torch.eye(x.shape[1], device="cuda"), x.T @ (there[k] - there[a]).double())
            maps.append(f[: here.shape[1]].T)
    back = np.array(back, float)
    out = dict(steps=n, G=float(np.exp(np.mean(grow))) if grow else None, log10_round=float(np.mean(grow) * n / np.log(10)) if grow else None, covered=float((np.array(pairs) > 0).mean()), pairs=float(np.median(pairs)),
               back=float(back.mean()), back_quarter=float(min(q.mean() for q in np.array_split(back, min(4, n)))))
    if local:
        whole, scale = torch.eye(here.shape[1], dtype=torch.double, device="cuda"), 0.0
        for m in maps * 5:  # five rounds, so that a start vector's luck is gone
            whole = m @ whole
            s = whole.norm()
            whole, scale = whole / s, scale + s.log().item()
        out["G_linear"] = float(np.exp((scale + torch.linalg.eigvals(whole).abs().max().log().item()) / (5 * n)))
    return out


def main(metric):
    from event import MOVED, STILL, sets

    first, second, R = life("own"), life("p2"), REACH[metric]
    stored = torch.load(FORKS["own"] + "fork.pt", map_location="cpu", weights_only=False)["storage"].numpy()
    masks, (over, others) = sets(stored), bridges(stored)
    todo = [(name, first, masks[name].ravel(), None) for name in MOVED + STILL] + [("p2", second, np.ones(100000, bool), None)]
    todo += [(name, *with_pieces(first, second, pieces)) for name, pieces in (("p2+bridge", over), ("p2+others", others))]
    for name, data, keep, follows in todo:
        base = first if data is first else second
        embed = raw_metric(base["s"]) if metric == "raw" else code_metric("own" if base is first else "p2", 75000)
        here, there = embed(data["s"]), embed(data["z"])
        g = Graph(here, there, data["pay"], widest=3.0, keep=keep, follows=follows)
        here, there = here / g.unit, there / g.unit
        kept = torch.as_tensor(keep, device="cuda")
        go = torch.as_tensor((np.arange(g.n) + 1) % 1000 != 0 if follows is None else follows, device="cuda") & torch.cat([kept[1:], kept[:1]])
        act = torch.as_tensor(data["act"], device="cuda")
        ahead, behind = (torch.as_tensor(data[k][:, 1], device="cuda").float() for k in "sz")
        turn, join = turn_of(data), (ahead[g.to.long()] - behind[:, None] + np.pi) % (2 * np.pi) - np.pi
        for kind in ("forwards", "backwards", "pay"):
            if kind != "forwards" and name not in ("100k", "p2"):
                continue
            if kind == "pay":
                gap, loop = R, g.best(R)["loop"]
            else:
                way = 1 if kind == "forwards" else -1
                gap = turning_gap(g, turn, join, way)
                if not np.isfinite(gap):
                    note(f"along_{metric}", set=name, loop=kind, gap=gap)
                    continue
                pay, g.pay = g.pay, torch.as_tensor(way * turn, device="cuda").float()
                loop = g.best(gap, extra=way * join, price=0.0, tol=1e-3)["loop"]
                g.pay = pay
            note(f"along_{metric}", set=name, loop=kind, gap=gap, pay=float(data["pay"][loop[:, 0]].mean()), turns=g.tell(loop, data)["turns"], **along(g, here, there, act, kept, go, loop, R, metric == "raw"))
        del g
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1])
