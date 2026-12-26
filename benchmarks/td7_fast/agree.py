"""How far the stacked learner is from the single trainer, against how far the single trainer is from itself under a rounding-sized change.

usage (repo root, through mlq): python -m benchmarks.td7_fast.agree
A: one update from the same state, rows and noise, single and stacked, each in fp32 and in TF32. Which precision does each really use?
B: 250 updates in fp32. Distance to the compiled single trainer of: the stacked arm; the same trainer run eagerly; the same trainer started from weights
   off by one float32 rounding. If the stack only adds rounding, its curve is like the other two; an error in a rule would lift it above them.
C: the single trainer's sampler (float32 running sum) against exact sampling, at 100k and 500k rows of lived priorities.
"""

import copy
import sys

import torch

from tests import test_td7_stack as T

AT = (1, 2, 5, 10, 25, 50, 100, 150, 250)
SHOWN = ("critic/step", "actor/step", "encoder/step", "moments/m", "log_alpha", "priority")


def show(name, d):
    print(f"  {name:34s}", "  ".join(f"{k} {d[k]:.1e}" for k in SHOWN), flush=True)


def one(given, i):
    """Numbers of update i, for whichever of the two slots takes it."""
    return {name: x[i : i + 1].expand(2, *x.shape[1:]) for name, x in given.items()}


def precisions():
    states = [T.state(arm.seed) for arm in T.ARMS]
    given = [T.numbers(10 + k, 1) for k in range(3)]
    out = {}
    for precision in ("fp32", "tf32"):
        T.set_precision(precision)
        g = T.stacked(T.ARMS, states)
        singles = [T.Single(module, states[k], **options) for k, (module, options) in enumerate(T.SINGLES)]
        for k in range(3):
            given[k]["u"][0] = T.centred(singles[k], seed=k)
            singles[k].update({name: x[0] for name, x in given[k].items()})
        g.feed([one(x, 0) for x in given])
        g.train([1] * 3)
        for k in range(3):
            out["stacked " + precision, k], out["single " + precision, k] = copy.deepcopy(g.dump(k)), singles[k].dump()
    names = ["single fp32", "single tf32", "stacked fp32", "stacked tf32"]
    for k in range(3):
        print("A: one update, arm", k)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                show(f"{a} - {b}", T.differences(out[a, k], out[b, k]))


def curves():
    T.set_precision("fp32")
    states = [T.state(arm.seed) for arm in T.ARMS]
    nudged = copy.deepcopy(states)
    for s in nudged:
        for net in T.NETS:
            s["nets"][net] = {name: x * (1 + 2**-24 * torch.randn_like(x).sign() * 1.01) for name, x in s["nets"][net].items()}
    given = [T.numbers(20 + k, max(AT)) for k in range(3)]
    g = T.stacked(T.ARMS, states)
    runs = [dict(reference=T.Single(m, states[k], **o), eager=T.Single(m, states[k], compile=False, **o), nudged=T.Single(m, nudged[k], **o)) for k, (m, o) in enumerate(T.SINGLES)]
    for i in range(max(AT)):
        for k in range(3):
            given[k]["u"][i] = T.centred(runs[k]["reference"], seed=1000 * i + k)
        g.feed([one(x, i) for x in given])
        g.train([1] * 3)
        for k in range(3):
            for x in runs[k].values():
                x.update({name: v[i] for name, v in given[k].items()})
        if i + 1 in AT:
            for k in range(3):
                ref = runs[k]["reference"].dump()
                print(f"B: {i + 1} updates, arm {k}")
                show("moved since the start", T.differences(ref, states[k]))
                show("stacked", T.differences(g.dump(k), ref))
                for name in ("eager", "nudged"):
                    show("single, " + name, T.differences(runs[k][name].dump(), ref))


def sampler():
    lived = torch.load(T.FORK, map_location="cuda", weights_only=False)["priority"][:100000]
    for n in (100_000, 500_000):
        p = lived.repeat(n // len(lived))
        rough, exact = p.cumsum(0), p.double().cumsum(0)
        share, true = rough.diff(prepend=rough.new_zeros(1)).double() / rough[-1].double(), p.double() / exact[-1]
        u = torch.rand(2_000_000, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
        other = torch.searchsorted(rough, u * rough[-1]) != torch.searchsorted(exact, u.double() * exact[-1])
        print(f"C: {n} rows: float32 sum draws another row than exact in {other.float().mean():.2%} of draws; row probabilities differ by {(share - true).abs().sum() / 2:.2e} (total variation), "
              f"worst row {((share / true) - 1).abs().max():.2f} relative; total off by {(rough[-1].double() / exact[-1] - 1).abs():.1e}", flush=True)


if __name__ == "__main__":
    for part in sys.argv[1:] or ("precisions", "curves", "sampler"):
        globals()[part]()
