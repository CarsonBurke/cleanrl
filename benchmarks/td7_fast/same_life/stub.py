import numpy as np, torch, gymnasium as gym, os
COARSE = float(os.environ.get("COARSE", "1"))
_make = gym.make
def make(*a, **k):
    e = _make(*a, **k); e.unwrapped.model.opt.timestep *= COARSE; return e
gym.make = make
def head_bias(version):
    b = 30.0 * (np.random.default_rng(version + 7).integers(0, 3, 6) - 1)
    return np.concatenate([b, np.full(6, 30.0)]).astype(np.float32)
class FakeLearner:  # stands for StackedTD7
    def __init__(s, arms, inits, sd, ad, wd, capacity, max_episode_steps, compile=True):
        s.K = len(arms); s.arms = arms; s.staging_np = np.zeros((s.K, 1000, 75), np.float32)
        shapes = [(25,256),(1,256),(256,256),(1,256),(256,256),(1,256),(43,256),(1,256),(530,256),(1,256),(256,256),(1,256),(256,12),(1,12)]
        n = sum(a*b for a,b in shapes); s.policy_np = np.zeros((s.K, n), np.float32); s.v = []
        for k in range(s.K):
            at, vs = 0, []
            for a,b in shapes: vs.append(s.policy_np[k, at:at+a*b].reshape(a,b)); at += a*b
            for i in range(18): vs[8][512+i, i] = 1; vs[10][i, i] = 1
            for j in range(6): vs[12][1+j, j] = 1e12
            s.v.append(vs)
        s.scale_rows = [None]*s.K; s.steps = [0]*s.K; s.size = [0]*s.K; s.ev = [[] for _ in range(s.K)]; s.S = {"change_scale": torch.zeros(s.K, 2)}
        s.refresh_policy()
    def refresh_policy(s):
        for k in range(s.K): s.v[k][13][0] = head_bias(s.steps[k])
    def set_allocation(s, k, x): s.ev[k].append(("alloc", np.array(x)))
    def set_goal(s, k, x): s.ev[k].append(("goal", np.array(x)))
    def set_goals(s, k, x): s.ev[k].append(("goals", np.array(x)))
    def append(s, counts):
        for k, n in enumerate(counts):
            if n: s.S["change_scale"] = s.S["change_scale"].clone(); s.ev[k].append(("rows", s.staging_np[k,:n].copy())); s.size[k] += n; s.S["change_scale"][k] = torch.tensor([s.steps[k], s.size[k]])
        s.staging_np[:] = np.nan
    def train(s, counts):
        for k, n in enumerate(counts):
            if n: s.ev[k].append(("train", n)); s.steps[k] += n
    def pop_logs(s): return []
    def state_dict(s, net, k):  # with the weights that act under their real names
        out, v = {"v": torch.tensor([s.steps[k]])}, [torch.tensor(x.T.copy()) for x in s.v[k]]
        for i, name in enumerate(dict(fixed_encoder=("zs1", "zs2", "zs3"), actor=("l0", "l1", "l2")).get(net, ())):
            at = 2 * i + 6 * (net == "actor"); out[name + ".weight"], out[name + ".bias"] = v[at], v[at + 1][:, 0]
        if net == "actor":
            for name, rows in (("l3", slice(0, 6)), ("l3_logstd", slice(6, 12))): out[name + ".weight"], out[name + ".bias"] = v[12][rows], v[13][rows, 0]
        return out
