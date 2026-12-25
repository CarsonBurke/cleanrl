"""Re-checks two faults of ../bamdp_reference_v1 without touching its files: `audit.py order` and `audit.py goals`.

order  bonus.py and multistep.py list the actions right, left, down, up and break ties towards the first, and the sign lies straight down. The same
       code is run as written and with down listed first. A comparison that changes with the order measured the tie, not the agent.
goals  bonus.py lives 384 lives over 14, 15 or 52 possible goals, so some goals come up more often than others, while the exact optimum
       weights them equally. The optimal policy is lived once per goal and averaged both ways, and so are the agents of bonus.py."""
import contextlib, io, json, re, sys, tempfile
from pathlib import Path
import torch
from solver import World, solve, look, dev, D
torch.cuda.set_per_process_memory_fraction(0.25); OLD = Path(__file__).resolve().parent.parent / "bamdp_reference_v1"; FIRST, DOWN = "((0, 1), (0, -1), (1, 0), (-1, 0))", "((1, 0), (-1, 0), (0, 1), (0, -1))"


def run(file, world="", down=False, **swap):
    """Run an old script in memory with some text swapped. Its output files go to a temporary folder. Returns its variables."""
    text = (OLD / file).read_text(); assert text.count(FIRST) == 1; text = text.replace(FIRST, DOWN) if down else text
    for a, b in swap.values(): assert a in text, a; text = text.replace(a, b)
    old, sys.argv = sys.argv, [file, world]
    with tempfile.TemporaryDirectory(dir="/var/tmp") as d, contextlib.redirect_stdout(io.StringIO()): ns = {"__file__": f"{d}/{file}", "__name__": "old"}; exec(compile(text, file, "exec"), ns)
    sys.argv = old; return ns


def order():
    short = dict(a=(', "random": rand()}', "}"), b=("(5, 20, 100)", "(5, 20)")); a, b = (run("multistep.py", down=x, **short)["out"] for x in (False, True)); print("multistep.py, reward per episode: as written -> down first")
    for k in a:
        if not k.endswith("_aim"): print(f"  {k:22s} {a[k]['ret']:.3f} -> {b[k]['ret']:.3f}   minus aim {a[k]['minus_aim']:+.3f} -> {b[k]['minus_aim']:+.3f} (standard error {b[k]['se']:.3f})")
    for world in ("treasure", "sign", "tv"):
        a, b = (run("bonus.py", world, x)["out"] for x in (False, True)); print(f"bonus.py {world}"); print("\n".join(f"  {k:22s} {a[k]['ret']:.3f} -> {b[k]['ret']:.3f}   minus weighted {a[k]['minus_weighted']:+.3f} -> {b[k]['minus_weighted']:+.3f} (standard error {b[k]['se']:.3f})" for k in a), flush=True)


def goals():
    keep = re.search(r"agents = \{.*\}\n", (OLD / "bonus.py").read_text())[0]
    for world in ("treasure", "sign", "tv"):
        ns = run("bonus.py", world, swap=(keep, 'agents = {k: v for k, v in ' + keep[len("agents = "):-1] + '.items() if k in ("weighted", "disagree_1", "psrl")}\n')); I = ns["I"]; true = torch.arange(384, device=dev) * 7919 % I; count = torch.bincount(true, minlength=I).to(D)
        print(f"{world}: {I} goals, each met {int(count.min())} to {int(count.max())} times; reward per episode with equal goals / with the goals as met")
        for N in (5,) if world == "tv" else (5, 20):  # tv over 20 episodes needs more than 8 GB
            w = World(ns["P"], ns["R"], torch.ones(I), ns["H"], N); v, _, policy = solve(w, w.w[None], torch.zeros(1, dtype=torch.long, device=dev)); i = torch.arange(I, device=dev); q = w.w.expand(I, -1); got = 0
            for t in range(N * w.H):
                if t % w.H == 0: s = torch.zeros(I, dtype=torch.long, device=dev)
                a = look(w, policy, t, q, s); r = w.R[i, s, a]; s2 = w.P[i, s, a].argmax(1); got = got + r; q = q * (w.P[:, s, a, s2].T * (w.R[:, s, a].T == r[:, None])); q = q / q.sum(1, keepdim=True); s = s2
            rows = {"optimum": got / N}; rows |= {k: torch.zeros(I, device=dev, dtype=D).index_add(0, true, x[0].to(D)) / count for k, x in ns["res"].items()} if N == 20 else {k: torch.zeros(I, device=dev, dtype=D).index_add(0, true, ns["run"](N, *ns["agents"][k])[0].to(D)) / count for k in ns["agents"]}
            best = v.item() / N; print("\n".join(f"  N={N:<3d}{k:12s} {x.mean():.4f} ({100 * x.mean() / best:5.1f}%)   {(x * count).sum() / 384:.4f} ({100 * (x * count).sum() / 384 / best:5.1f}%)" for k, x in rows.items()), flush=True)


{"order": order, "goals": goals}[sys.argv[1]]()
