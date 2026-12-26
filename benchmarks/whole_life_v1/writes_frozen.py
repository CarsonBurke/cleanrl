"""Weights frozen at 25k, 50k, 100k steps, the life goes on: does the state go on learning? And what a cheaper doubt costs. See WRITES.md.
usage (repo root): python benchmarks/whole_life_v1/writes_frozen.py RUN.pt OUT.pt [cheap]   (RUN.pt from writes.py)"""

import sys
import time

import torch

sys.path[:0] = [".", "benchmarks/whole_life_v1"]
from writes import BLOCK, END, FAR, FAR_AT, OUT, Learner, dev, features, graph_compile  # noqa: E402


def load(run, mark):
    x = torch.load(run, map_location=dev, weights_only=False)
    n = len(x["names"]) // len(x["settings"])
    me = Learner(x["kind"], [a for a, _ in x["names"][:n]], x["settings"])
    return me, x["saved"], x


def place(me, saved, t):
    s = saved[t]
    for a, b in zip((me.mean, me.sd, me.unit, me.vunit, me.low, me.high), s["scale"]):
        a.copy_(b)
    return s["p"], s["mem"]


@torch.no_grad()
def go_on(me, p, mark, mem, ways):
    A, out = me.A, {w: [] for w in ways}
    far = {w: {} for w in ways}
    sums = me.read(p, END) if me.memory or me.kind == "plain" else None
    small = {k: v for k, v in p.items() if k.startswith("kda.")}
    if me.kind == "kda":
        live = me.kda_read(p, mark)[0]
        first = live
    for t in range(mark, END + 1, BLOCK):
        now = None
        if sums is not None and ("writing" in ways):
            b = torch.full((A, 1), t // BLOCK, device=dev)
            now = [m[:, 0] for m in me.states(p, sums, b, b)]
            start = now if t == mark else start  # noqa: F821
        if t < END:
            i = torch.arange(t, t + BLOCK, device=dev).expand(A, -1)
        for w in ways:
            if me.kind == "kda":
                hold = w == "held"
                state = first if hold else live
                if t in FAR_AT:
                    far[w][t] = torch.stack([me.far(p, s, None, state) if t <= s else torch.full((A, 3, OUT), torch.nan, device=dev) for s in FAR], 1).cpu()
                if t < END:
                    h, after, _ = me.reader(small, me.token(i)[:, None], state, hold)
                    if hold:
                        first = [(m, lag) for (m, _), (_, lag) in zip(first, after)]
                    else:
                        live = after
                    out[w].append(me.shares(me.foretell(p, t, None, True, h[:, 0])))
                continue
            m = {"plain": None, "writing": now, "held": None if sums is None else start}[w]
            if t < END:
                out[w].append(me.shares(me.foretell(p, t, m, w == "writing")))
            if t in FAR_AT:
                far[w][t] = torch.stack([me.far(p, s, None if m is None else m[0]) if t <= s else torch.full((A, 3, OUT), torch.nan, device=dev) for s in FAR], 1).cpu()
    return {w: torch.stack(v, 1).cpu() for w, v in out.items()}, far


# -- cheaper doubt, one step after the other
@torch.no_grad()
def cheap(me, p, mark):
    A, d = me.A, me.cfg["d"]
    fade = (0.5 ** (BLOCK / me.cfg["half"])).view(A, 1, 1)
    keys, miss = [], []
    for a in range(0, END, 5000):
        i = torch.arange(a, a + 5000, device=dev).expand(A, -1)
        f = features(p, me.cfg["blocks"], me.z(i))
        r = me.take(me.lives.y, i) / me.unit - f @ p["map"]
        by = me.size(p, f, r)
        keys.append(f), miss.append(torch.cat([r, by], -1))
    K, R = torch.cat(keys, 1), torch.cat(miss, 1)
    R, W = R[..., :OUT], R[..., OUT:]
    table = {}
    spread = me.lives.var1[me.of] / me.unit[:, 0].square()

    def score(e):
        s = e.view(A, -1, 10_000, OUT).square().mean(2) / spread[:, None]
        return torch.stack([s[..., :17].mean(-1), s[..., 17]], -1).cpu()

    # in full, by blocks: as trained; other half-lives; and the half-life whose errors over the last 5k steps are least
    def full(half):
        E, at = torch.empty_like(R), 0.5 ** (BLOCK / half)
        G, V = torch.zeros(A, d, d, device=dev, dtype=torch.double), torch.zeros(A, d, OUT, device=dev, dtype=torch.double)
        eye = torch.eye(d, device=dev, dtype=torch.double)
        for a in range(0, END, BLOCK):
            f, r, by = (x[:, a : a + BLOCK] for x in (K, R, W))
            L = torch.linalg.cholesky(G + eye)
            _, C, w, _ = me.stretch(f * by, r * by, torch.cholesky_solve(V, L).float(), torch.cholesky_inverse(L).float())
            E[:, a : a + BLOCK] = w * C.diagonal(dim1=-2, dim2=-1)[..., None] / by
            g, q = (f * by).double(), (r * by).double()
            G, V = at * (G + g.mT @ g), at * (V + g.mT @ q)
        return E

    table["as trained"] = score(full(me.cfg["half"].view(A, 1, 1)))
    bank, lost = [], []
    for half in (1e12, 30000.0, 10000.0, 3000.0, 1000.0, 300.0):
        E = full(half)
        table["all steps" if half > 1e9 else f"half-life {half:.0f}"] = score(E)
        bank.append(E), lost.append((E.square() / spread[:, None]).view(A, -1, BLOCK, OUT).mean((2, 3)))
    lost = torch.stack(lost, 1)  # (arm, half-life, block)
    past = torch.nn.functional.pad(lost.cumsum(2), (11, 0))
    pick = (past[:, :, 10:-1] - past[:, :, :-11]).argmin(1)  # the ten blocks before
    E = torch.stack(bank, 1).view(A, len(bank), -1, BLOCK, OUT)
    table["by recent error"] = score(E[torch.arange(A, device=dev)[:, None], pick, torch.arange(pick.shape[1], device=dev)].flatten(1, 2))
    del bank, E

    def heads(h):
        M, P = torch.zeros(A, d, OUT, device=dev), torch.eye(d // h, device=dev).expand(A, h, -1, -1).clone()

        def step(M, P, k, r, by):  # k (A,1,d), r (A,1,OUT)
            e = r - k @ M
            q = (k * by).view(A, h, 1, d // h)
            Pk = q @ P
            s = 1 + (Pk * q).sum((1, 2, 3), keepdim=True)
            g = Pk / s
            return M + g.reshape(A, d, 1) @ (e * by), P - g.mT @ Pk, e

        unity = torch.eye(d // h, device=dev)
        return M, P, step, lambda P: torch.linalg.inv(fade[..., None] * torch.linalg.inv(P.double()) + (1 - fade[..., None]) * unity).float()

    def single():
        M, P = torch.zeros(A, d, OUT, device=dev), torch.ones(A, d, 1, device=dev)

        def step(M, P, k, r, by):
            e = r - k @ M
            q = (k * by).mT
            Pk = P * q
            s = 1 + (Pk * q).sum(1, keepdim=True)
            return M + (Pk / s) @ (e * by), P - Pk.square() / s, e

        return M, P, step, lambda P: 1 / (fade / P + 1 - fade)

    def along(size):
        M, P = torch.zeros(A, d, OUT, device=dev), torch.ones(A, 1, 1, device=dev)

        def step(M, P, k, r, by):
            e = r - k @ M
            return M + size * k.mT @ e / k.square().sum(-1, keepdim=True), P + 0, e

        return M, P, step, lambda P: P

    for name, (M, P, step, old) in {"8 heads of 32": heads(8), "2 heads of 128": heads(2), "one number per key": single(), "along the key, .3": along(0.3), "along the key, 1": along(1.0)}.items():
        fast, at = graph_compile(step), torch.zeros(1, dtype=torch.long, device=dev)
        E = torch.empty_like(R)

        def ten():
            for _ in range(20):
                a, b, e = fast(M, P, K.index_select(1, at), R.index_select(1, at), W.index_select(1, at))
                M.copy_(a), P.copy_(b), E.index_copy_(1, at, e), at.add_(1)

        first = M.clone(), P.clone()
        ten()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ten()
        M.copy_(first[0]), P.copy_(first[1]), at.zero_()
        t0 = time.perf_counter()
        for a in range(0, END, 20):
            graph.replay()
            if (a + 20) % BLOCK == 0:
                P.copy_(old(P))
        table[name] = score(E)
        print(name, f"{time.perf_counter() - t0:.0f}s", flush=True)
    return table


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(1)
    out = {}
    me, saved, x = load(sys.argv[1], 0)
    ways = {"plain": ["plain", "writing"], "whole": ["writing", "held"], "cut": ["writing"], "kda": ["writing", "held"]}[x["kind"]]
    for mark in saved:
        p, mem = place(me, saved, mark)
        if "cheap" in sys.argv:
            out[mark] = cheap(me, p, mark)
            for k, v in out[mark].items():
                v = v[:, mark // 10000 :].mean(1)
                print(mark, f"{k:22s} body {v[:, 0].mean():.4f} pay {v[:, 1].mean():.4f}   by life", " ".join(f"{a:.4f}" for a in v[:, 0]), flush=True)
        else:
            out[mark] = go_on(me, p, mark, mem, ways)
            print(mark, {w: [round(float(a), 4) for a in v.mean((0, 1))] for w, v in out[mark][0].items()}, flush=True)
    torch.save(dict(names=x["names"], out=out), sys.argv[2])
