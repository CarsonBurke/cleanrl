"""Looked at afterwards: does the pay critic hold the roll? In the states of the pay self's and of +pitch's own noiseless runs: the critic's pay value (want = pay) of the action each would take, and the pay that then really came
to each self when it goes on from there (discount .99). usage: pay_critic.py FILES..."""
import sys, os, numpy as np, torch, gymnasium as gym
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ["CUDA_VISIBLE_DEVICES"] = ""; import own_fork as F
T, C = F.T, F.C; sense = T.make_sense(range(8)); one = np.eye(1 + C, dtype=np.float32)
for path in sys.argv[1:]:
    sv = torch.load(path, map_location="cpu", weights_only=False); enc, act, cr = T.Encoder(25, 6), T.Actor(25, 6, 1 + C, state_dependent=True), T.TwinCritic(25, 6, 1 + C); enc.load_state_dict(sv["fixed_encoder"]); act.load_state_dict(sv["actor"]); cr.load_state_dict(sv["critic"]); P = T.HostPolicy(enc, act); P.refresh()
    env = gym.make("HalfCheetah-v4").unwrapped; S = {"running": [], "rolling": []}
    for name, w in (("running", one[:1]), ("rolling", one[2:3])):
        for e in range(4):
            o, _ = env.reset(seed=9000 + e)
            for t in range(451):
                if t in (150, 250, 350, 450): S[name].append((env.data.qpos.copy(), env.data.qvel.copy(), o))
                o, *_ = env.step(P(sense(o)[None], w)[0][0])
    for name, st in S.items():
        x = torch.from_numpy(sense(np.stack([s[2] for s in st]))); n = len(x); pay = torch.from_numpy(one[:1]).expand(n, -1); row = []
        with torch.no_grad():
            z = enc.zs(x)
            for k in (0, 2): a = act(x, z, torch.from_numpy(one[k:k + 1]).expand(n, -1))[0]; row.append(cr(x, a, enc.zsa(z, a), z, pay)[..., 0].mean().item())
        came = []
        for k in (0, 2):
            g = []
            for qp, qv, o in st:
                env.reset(seed=0); env.set_state(qp, qv); tot = 0.
                for t in range(500): o, r, *_ = env.step(P(sense(o)[None], one[k:k + 1])[0][0]); tot += .99 ** t * r
                g.append(tot)
            came.append(np.mean(g))
        print(f"{os.path.basename(path):16s} in {name} states: pay critic says run {row[0]:6.0f} roll {row[1]:6.0f} | what came: run {came[0]:6.0f} roll {came[1]:6.0f}", flush=True)
