"""Standard score of saved selves, each living the goal it was saved with, and as the pay self. Noiseless episodes, breaks counted. usage: score.py EPISODES DIVIDE MODEL..."""
import sys; sys.path.insert(0, ".")
import numpy as np, torch, gymnasium as gym
from cleanrl.td7.one_rule import td7_one_rule_v1 as T
torch.set_num_threads(1); N, D = int(sys.argv[1]), int(sys.argv[2])
envs = [gym.make("HalfCheetah-v4") for _ in range(N)]
for e in envs: e.unwrapped.model.opt.timestep /= D; e.unwrapped.frame_skip *= D
br = [T.Breaks(e) for e in envs]
for f in sys.argv[3:]:
    sv = torch.load(f, map_location="cpu", weights_only=False); E, A = T.Encoder(25, 6), T.Actor(25, 6, 18, state_dependent=True)
    E.load_state_dict(sv["fixed_encoder"]); A.load_state_dict(sv["actor"]); P = T.HostPolicy(E, A); P.refresh()
    for name, want in (("goal", np.asarray(sv["want"], np.float32)), ("pay", np.eye(18, dtype=np.float32)[0])):
        for i, e in enumerate(envs): e.reset(seed=70000 + i)
        p, c, _, b = T.evaluate(P, T.make_sense(sv["positions"]), envs, br, np.repeat(want[None], N, 0), 1.0); ok = ~b & (p < 26000)
        print(f"/{D} {f.split('/')[-1]} {name}: broken {b.sum()}/{N}, above 26k {(p >= 26000).sum()}; counted {p[ok].mean() if ok.any() else float('nan'):.0f} +- {p[ok].std() / max(ok.sum(), 1) ** .5:.0f}; turns {c[:, 1].mean() / 6.283:.0f}; pay part {want[0]:.2f}", flush=True)
