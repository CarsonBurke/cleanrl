"""The benchmark score of saved policies with the simulator's breaks counted: noiseless episodes, unmodified physics. The physics is the trainer's own (its
make_env, if it has one); EPISODES:DIVIDE sets another divisor of the step for such a trainer. usage: python score.py TRAINER EPISODES[:DIVIDE] MODEL..."""
import sys, importlib.util, numpy as np, torch, gymnasium as gym
sys.path.insert(0, "."); torch.set_num_threads(1); s = importlib.util.spec_from_file_location("t", sys.argv[1]); T = importlib.util.module_from_spec(s); sys.modules["t"] = T; s.loader.exec_module(T); N, *divide = map(int, sys.argv[2].split(":")); make = getattr(T, "make_env", gym.make)
envs = [make("HalfCheetah-v4", *divide) for _ in range(N)]; br = [T.Breaks(e) for e in envs]; want = np.repeat(np.eye(18, dtype=np.float32)[:1], N, 0)
for f in sys.argv[3:]:
    sv = torch.load(f, map_location="cpu", weights_only=False); E, A = T.Encoder(25, 6), T.Actor(25, 6, 18, state_dependent=True); E.load_state_dict(sv["fixed_encoder"]); A.load_state_dict(sv["actor"]); P = T.HostPolicy(E, A); P.refresh()
    [e.reset(seed=70000 + i) for i, e in enumerate(envs)]; p, c, _, b = T.evaluate(P, T.make_sense(sv["positions"]), envs, br, want, 1.0); ok = p[~b]
    e = envs[0].unwrapped; print(f"step {e.model.opt.timestep:g} x {e.frame_skip} = {e.dt:g} s | {f.split('HalfCheetah-v4__')[1]}: broken {b.sum()}/{N}; all episodes {p.mean():.0f}; unbroken {ok.mean() if len(ok) else float('nan'):.0f} +- {ok.std() / max(len(ok), 1) ** .5:.0f}, turns {c[:, 1].mean() / 6.283:.0f}", flush=True)
