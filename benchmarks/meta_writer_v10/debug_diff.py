import sys; sys.path.insert(0, "tests")
import torch
import test_meta_writer_v10 as T
MW, V9 = T.MW, T.V9
for drift, n in ((0.0, 1), (0.0, 2), (0.02, 2)):
    args, layout, state, meta, gen = T.build()
    old = T.reference(meta, args, layout)
    data = [T.rollout(seed=s) for s in range(n)]
    noise = [meta.draw_noise(T.AGENTS, gen) for _ in data]
    _, _, mine, theirs = T.drifted_histories(meta, old, state, noise, data, drift)
    # v9 against itself: population functional_call (A=2 shapes) vs per-agent
    print(f"drift={drift} writes={n}")
    for name in ("narrow", "wide", "scalars", "memory", "log_step", "second"):
        d = (mine[name] - theirs[name]).abs()
        rel = d / (theirs[name].abs() + 1e-6)
        print(f"  {name:9s} maxabs={d.max().item():.2e} maxrel={rel.max().item():.2e} scale={theirs[name].abs().max().item():.2e}")
