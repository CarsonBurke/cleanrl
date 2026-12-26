"""Fits the chosen law to prefixes and lets it foretell movements lived later. See RECORD_KNOWS.md.
usage (repo root): record_foretell.py fit | driven | closed | read"""

import json
import sys
import time

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/whole_life_v1"]
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from record_law import OUT, Laws, Policies, Records, driven, fit, movements, starts  # noqa: E402

SEEDS = 5
PREFIXES = [("plain", 26), ("plain", 50), ("plain", 100), ("plain", 200), ("relived", 26), ("relived", 50), ("relived", 100), ("relived", 140), ("second", 50), ("second", 100), ("second", 200)]
CHOSEN = OUT + "chosen.json"  # form, width, depth, several, updates, rate, decay, noise: set by hand from record_select


def kept(t):
    """Episodes of a prefix of t thousand steps the law is fitted on, and those kept out: every tenth."""
    x = np.arange(t)
    return x[x % 10 != 9], x[x % 10 == 9]


def fits():
    c = json.load(open(CHOSEN))
    heap = Records(["plain", "relived", "second"])
    t0, stacks = time.time(), {}
    for tag, which in (("a", PREFIXES[:6]), ("b", PREFIXES[6:])):
        data = [heap.episodes(n, kept(t)[0]) for n, t in which for _ in range(SEEDS)]
        laws = Laws(c["form"], heap, [starts(e, 1) for e in data], c["width"], c["depth"], seeds=[k for _ in which for k in range(1, SEEDS + 1)])
        fit(laws, heap, [starts(e, c["several"]) for e in data], c["updates"], c["rate"], c["decay"], several=c["several"], state_noise=c["noise"], log=c["updates"] // 4)
        stacks[tag] = laws.state()
        print(tag, f"{time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        del laws
    torch.save(stacks, OUT + "laws.pt")


def stacks():
    f = torch.load(OUT + "laws.pt", weights_only=False)
    yield PREFIXES[:6], Laws.load(f["a"])
    yield PREFIXES[6:], Laws.load(f["b"])


def rank(x, y):
    a, b = (np.argsort(np.argsort(v)).astype(float) for v in (x, y))
    return np.corrcoef(a, b)[0, 1]


def true_runs():
    f = np.load(OUT + "truth.npz")
    return {k: f[k] for k in f}


def by_acts():
    """Reading 1: driven by recorded acts."""
    truth = true_runs()
    names = list(truth["names"])
    heap = Records(["plain", "relived", "second"])

    def add(tag, movement):  # noiseless true runs as a record
        k = names.index(movement)
        s = truth["s"][k].astype(np.float32)
        heap.add(tag, s[:, :-1].reshape(-1, 17), np.diff(s, axis=1).reshape(-1, 17), truth["act"][k].reshape(-1, 6), truth["pay"][k].reshape(-1))
        return heap.episodes(tag, np.arange(10))

    rng = np.random.default_rng(1)
    roll = [n for n in names if n in ("on1_200", "on2_200", "rays1_200", "bare1_200", "v11_200", "v11_300")]
    sets = {"plain 290-310k": heap.episodes("plain", np.arange(290, 310)), "plain 980-1000k": heap.episodes("plain", np.arange(980, 1000)), "relived 130-140k (half practice)": heap.episodes("relived", np.arange(130, 140))}
    sets |= {f"roll {n} (noiseless)": add(n, n) for n in roll}
    table = []
    for which, laws in stacks():
        for steps in (1, 10, 30, 100, 300):
            for label, e in [("kept out, last fifth", None), *sets.items()]:
                rows = []
                for n, t in which:
                    own = kept(t)[1]
                    rows += [starts(heap.episodes(n, own[own >= min(t * 4 // 5, own[-2])]) if e is None else e, steps, np.random.default_rng(1), 512)] * SEEDS
                said, lived, stay, _, held = driven(laws, heap, np.stack(rows), steps)
                said, lived, stay = (x.mean(-1).cpu().numpy() for x in (said, lived, stay))
                for i, (n, t) in enumerate(which):
                    a, b, c = said[i * SEEDS : (i + 1) * SEEDS], lived[i * SEEDS], stay[i * SEEDS]
                    table.append(dict(life=n, t=t, set=label, steps=steps, lived=float(b.mean()), lived_sd=float(b.std()), bias=float((a - b).mean()), bias_sd=float((a - b).mean(1).std()), sd=float(np.mean([(x - b).std() for x in a])), rank=float(np.mean([rank(x, b) for x in a])), stay_bias=float((c - b).mean()), stay_sd=float((c - b).std()), stay_rank=float(rank(c, b)), held=float(held[i * SEEDS : (i + 1) * SEEDS].float().mean())))
    json.dump(table, open(OUT + "driven.json", "w"))
    for r in table:
        if r["steps"] > 1:
            print(f"{r['life']:8s}{r['t']:4d}k {r['set']:34s}{r['steps']:4d} | lived {r['lived']:6.2f} sd {r['lived_sd']:5.2f} | law bias {r['bias']:6.2f} (fits {r['bias_sd']:.2f}) sd {r['sd']:5.2f} rank {r['rank']:5.2f} | persistence bias {r['stay_bias']:6.2f} sd {r['stay_sd']:5.2f} rank {r['stay_rank']:5.2f} | held {r['held']:.2f}")


@torch.no_grad()
def closed():
    """Reading 2: every movement under every law. (a) from its ten true resets, 1000 steps; (b) from 40 states along its true runs, 300 steps."""
    truth = true_runs()
    names, moves = [str(n) for n in truth["names"]], movements()
    out = dict(names=names, family=truth["family"], prefixes=PREFIXES)
    where = [(e, t) for e in range(10) for t in (100, 250, 400, 600)]
    parts = {k: [] for k in ("reset", "along", "held")}
    for which, laws in stacks():
        got = {k: [None] * len(names) for k in parts}
        for plain in (True, False):  # two input layouts
            chosen = [i for i, n in enumerate(names) if (moves[n][0] == "plain") == plain]
            for part in [chosen[i : i + 70] for i in range(0, len(chosen), 70)]:
                body, K, M = Policies([moves[names[i]][1:] for i in part]), laws.K, len(part)
                for key, s in (("reset", truth["s"][part][:, :, 0]), ("along", np.stack([truth["s"][part][:, e, t] for e, t in where], 1))):
                    N, steps = s.shape[1], 1000 if key == "reset" else 300
                    s = torch.as_tensor(s, device="cuda").float().reshape(1, M * N, 17).expand(K, -1, -1)
                    act = lambda x: body(x.reshape(K, M, N, 17).transpose(0, 1).reshape(M, K * N, 17)).reshape(M, K, N, 6).transpose(0, 1).reshape(K, M * N, 6)  # noqa: E731, B023
                    pay, _, held = laws.run(s, act, steps)
                    pay = pay.reshape(K, M, N, steps).cumsum(-1)[..., [9, 29, 99, 299, *([999] if steps == 1000 else [])]].cpu().numpy()
                    for j, i in enumerate(part):
                        got[key][i] = pay[:, j]
                        if key == "reset":
                            got["held"][i] = held.reshape(K, M, N).float().mean(2)[:, j].cpu().numpy()
                print(which[0], part[0], f"{torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        for k in parts:
            parts[k].append(np.stack(got[k], 1))
    out |= {k: np.concatenate(v).reshape(len(PREFIXES), SEEDS, len(names), *v[0].shape[2:]) for k, v in parts.items()}
    long = np.concatenate([truth["pay"], np.zeros_like(truth["pay"][..., :300])], -1).cumsum(-1)
    out["true_reset"] = long[..., [9, 29, 99, 299, 999]]
    out["true_along"] = np.stack([long[:, e][:, [t + h - 1 for h in (10, 30, 100, 300)]] - long[:, e][:, t - 1 : t] for e, t in where], 1)
    np.savez(OUT + "closed.npz", **{k: np.asarray(v) for k, v in out.items()})


if __name__ == "__main__":
    configure_runtime()
    dict(fit=fits, driven=by_acts, closed=closed)[sys.argv[1]]()
