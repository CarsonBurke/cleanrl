"""DIAGNOSTIC. Every head on every policy at the end of the forks of fork_price.py: 40 noiseless episodes per policy, the head's chance at the states visited
and the policy's own actions, the same with acting noise 0.1 and 0.3 on the action, and the chance the episodes show. A head that was charged is optimised against by
its own policy; the others are not. usage: python head_cross.py START"""
import sys, glob, re, importlib.util, numpy as np, torch, gymnasium as gym
sys.path.insert(0, "."); torch.set_num_threads(2); s = importlib.util.spec_from_file_location("t", "cleanrl/td7/selves/td7_practice_value_v10.py"); T = importlib.util.module_from_spec(s); sys.modules["t"] = T; s.loader.exec_module(T)
start = int(sys.argv[1]); names = [(a, k) for a in ("free", "never", "charge", "steady") for k in (1, 2, 3) if glob.glob(f"/var/tmp/practice/fork_price_{a}_{start}_{k}.pt")]
sense = T.make_sense(list(range(8))); X = []
for f in glob.glob("/var/tmp/practice/lives/v8_*.npz"):
    if int(re.search(r"_(\d+)\.", f).group(1)) <= start: d = np.load(f); X.append(sense(d["life_obs"].reshape(-1, 17)))
X = np.concatenate(X); mean, std = torch.tensor(X.mean(0)), torch.tensor(X.std(0)).clamp(min=1e-3); sv = {n: torch.load(f"/var/tmp/practice/fork_price_{n[0]}_{start}_{n[1]}.pt", map_location="cpu", weights_only=False) for n in names}; H = {}
for n in names: H[n] = T.Danger(5, 25 + 6 + 18, .004); H[n].load_state_dict(sv[n]["danger"])
envs = [gym.make("HalfCheetah-v4") for _ in range(40)]; br = [T.Breaks(e) for e in envs]; [e.reset(seed=5000 + i) for i, e in enumerate(envs)]; w1 = np.eye(18, dtype=np.float32)[:1]
print(f"start {start//1000}k; own head: at own action, +0.1 noise, +0.3 noise | other runs' heads, uncharged (mean and range) | true")
for n in names:
    E, A = T.Encoder(25, 6), T.Actor(25, 6, 18, state_dependent=True); E.load_state_dict(sv[n]["fixed_encoder"]); A.load_state_dict(sv[n]["actor"]); P = T.HostPolicy(E, A); P.refresh()
    o = np.stack([e.reset()[0] for e in envs]); [b.reset() for b in br]; at = np.full(40, 10**6); S = []; W = np.repeat(w1, 40, 0)
    for t in range(1000):
        x = sense(o); a, _ = P(x, W)
        if t % 10 == 0 and t < 800: S.append((x, a.astype(np.float32), at == 10**6, t))
        for i, e in enumerate(envs):
            o[i] = e.step(a[i])[0]
            if br[i].step(a[i]) and at[i] == 10**6: at[i] = t
    x, a, live = (np.concatenate([q[k] for q in S]) for k in (0, 1, 2)); ts = np.repeat([q[3] for q in S], 40); true = (.99 ** (np.tile(at, len(S)) - ts).clip(0).astype(float))[live].mean(); x, a = torch.tensor(x[live]), torch.tensor(a[live]); w = torch.tensor(w1).expand(len(x), -1)
    def c(h, z=0.):
        with torch.no_grad(): return h((x - mean) / std, (a + z * torch.randn_like(a)).clamp(-1, 1), w).sigmoid().mean().item()
    other = [c(H[m]) for m in names if m != n and m[0] in ("free", "never")]
    print(f"{n[0]:7s}{n[1]}  {c(H[n]):.4f} {c(H[n], .1):.4f} {c(H[n], .3):.4f} | {np.mean(other):.4f} ({min(other):.4f}..{max(other):.4f}) | {true:.4f}", flush=True)
