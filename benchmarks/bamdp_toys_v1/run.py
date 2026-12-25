"""Score agents on the suite. `run.py` alone scores every agent in agents.py; `run.py NAME ...` some of them; `run.py FILE.py:FUNCTION` a new one.
Options: members=A,B or members=all (default: all but climb_ensemble, which ranks agents as climb does, and clues_far); life=2 doubles every life; draw=K for 8 other instances; seed=K for other chance; out=FILE.json."""
import importlib.util, json, sys, time
import torch
import agents, toys

torch.cuda.set_per_process_memory_fraction(0.25)  # the machine is shared

opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a); names = [a for a in sys.argv[1:] if "=" not in a] or list(agents.ALL)


def load(n):
    if ":" not in n: return {**agents.ALL, **agents.LATER}[n]
    path, fn = n.split(":"); spec = importlib.util.spec_from_file_location("candidate", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return getattr(m, fn)


members = {"all": list(toys.MEMBERS), "": [m for m in toys.MEMBERS if m not in ("climb_ensemble", "clues_far")]}.get(opt.get("members", ""), opt.get("members", "").split(","))
base = {"climb": 10, "clues": 10, "luck": 20}; life = {m: {"N": round(base[m.split("_")[0]] * float(opt.get("life", 1)))} for m in members}
suite = {m: toys.build(m, int(opt.get("draw", 0)), **life[m]) for m in members}; out = {}; t0 = time.time()
print("percent of the exact optimum (standard error over 8 instances, same lives for every agent)\n" + " " * 16 + "".join(f"{m:>19s}" for m in suite) + "  worst  seconds")
for n in names:
    t1 = time.time(); row = {m: toys.score(load(n), suite[m], seed=int(opt.get("seed", 1))) for m in suite}; out[n] = {m: [a, b, l.tolist()] for m, (a, b, l) in row.items()}
    print(f"{n.split(':')[-1]:16s}" + "".join(f"{f'{a:.1f} ({b:.1f})':>19s}" for a, b, _ in row.values()) + f"{min(a for a, _, _ in row.values()):7.1f}{time.time() - t1:9.0f}", flush=True)
print(f"total {time.time() - t0:.0f}s")
if "out" in opt: open(opt["out"], "w").write(json.dumps(out))
