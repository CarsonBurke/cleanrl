# keep_lives.py with one thing changed: after the uniform opening, every lived act is the policy's mean plus its own independent spread of .1 (TD7's exploration), clipped to [-1, 1]; the row holds the clipped act.
# A measurement design, no part of an agent: does moves_slope_matern.py fail because lived acts lie on a few graphs a = pi(x)? Same bodies, seeds, networks, opening and learner (life and capacity still 300,000), stopped at 50,000 turns.
# hc_lives.c adds exp(log_std) times the normals it is given, log_std from the policy's head. A copy of the acting weights gets that head's std columns at nought and their bias at the logit of .1; means are untouched.
# means: the policy's mean at every lived row, read again from the weights that acted. Examinations act without the spread, as in keep_lives.py. Written to /var/tmp/oab/leak/varied_lives_50000.pt.
import sys, os, time, math
import numpy as np, torch
sys.path.insert(0, ".")
from cleanrl.shared.hc_lives import Bodies
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_stack import NETS
from cleanrl.shared.td7_whole_life import EPISODE, WholeArm, WholeLife
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks
configure_runtime(); K, life, end, keep, STD = 2, 300000, 50000, (10000, 50000), .1; path = f"/var/tmp/oab/leak/varied_lives_{end}.pt"; assert not os.path.exists(path)
g = WholeLife([WholeArm(seed=501 + i, tell=False, later=False) for i in range(K)], [initial_networks(1, 17, 6, 18)] * K, 17, 6, 18, capacity=life, max_episode_steps=EPISODE, life=life)
bodies, exam = Bodies([1] * K, [1] * K, seeded_start=True), Bodies([101 + j for _ in range(K) for j in range(8)], [1] * (8 * K))
pay, began = np.eye(18, dtype=np.float32)[0], time.time(); born = {n: g.S[n].cpu().clone() for n in NETS}
opening = np.repeat(np.random.default_rng(1).uniform(-1, 1, (1, EPISODE, 6)).astype(np.float32), K, 0)
dice, logit = [np.random.default_rng(9001 + k) for k in range(K)], math.atanh((math.log(STD) + 5) / 2.5 - 1)

def spread(policy):
    p = policy.copy(); head = p[-257 * 12:].reshape(257, 12); head[:256, 6:], head[256, 6:] = 0, logit; return p

def mean_act(policy, state):
    """policy_forward of hc_lives.c"""
    w, x, at = torch.tensor(policy), state, 0; norm = lambda z: z / z.abs().mean(-1, keepdim=True).clamp(min=1e-8); elu, relu, want = torch.nn.functional.elu, torch.relu, torch.tensor(pay).expand(len(state), 18)
    def dense(z, out):
        nonlocal at; n = z.shape[1]; W, b = w[at : at + n * out].view(n, out), w[at + n * out : at + (n + 1) * out]; at += (n + 1) * out; return z @ W + b
    z = norm(dense(elu(dense(elu(dense(x, 256)), 256)), 256)); y = norm(dense(torch.cat([x, want], 1), 256)); y = relu(dense(relu(dense(torch.cat([y, z, want], 1), 256)), 256)); out = dense(y, 12); assert at == len(w); return out[:, :6].tanh()

means, pays = torch.full((K, end, 6), torch.nan), {}
for step in range(0, end, EPISODE):
    acting, noise = [spread(g.policy_np[k]) for k in range(K)], [d.standard_normal((EPISODE, 6), dtype=np.float32) for d in dice]
    bodies.live(range(K), policy=acting, wants=[pay] * K, noise=noise, actions=opening if step == 0 else None, rows=list(g.staging_np), threads=8, positions=0); n = step + EPISODE
    if step:
        for k in range(K):
            row = torch.tensor(g.staging_np[k]); means[k, step:n] = mean_act(acting[k], row[:, :17]); off = (row[:, 17:23] - (means[k, step:n] + STD * torch.tensor(noise[k])).clamp(-1, 1)).abs().max().item()
            assert off < 1e-3, off  # the row holds the clipped act that was lived, its spread .1
    g.append([EPISODE] * K); g.train([EPISODE] * K); g.refresh_policy(); g.pop_logs(); torch.cuda.synchronize()
    if n in keep:
        lives, _, _ = exam.live(range(8 * K), policy=[g.policy_np[k] for k in range(K) for _ in range(8)], wants=[pay] * (8 * K), threads=8, positions=0)
        pays[n] = np.array([l.pay for l in lives]).reshape(K, 8).mean(1); print(n, pays[n].round(), f"{time.time() - began:.0f}s; last row off by {off:.1e}", flush=True)
rows = g.rows[:, :end].cpu(); torch.save(dict(n=end, pay=pays, rows=rows, means=means, std=STD, born=born, **{x: g.S[x].cpu() for x in NETS}), path)
old = torch.load("/var/tmp/oab/leak/kept_300000.pt", weights_only=False, mmap=True, map_location="cpu")["rows"]
for k in range(K):
    print(f"life {k}: opening rows equal to the kept life's: {torch.equal(rows[k, :1000], old[k, :1000])}")
    for name, r in (("varied", rows[k]), ("kept", old[k])):
        a = r[:, 17:23]; by = lambda f: " ".join(f"{f(slice(i, i + 5000)):.2f}" for i in range(0, end, 5000))
        print(f"   {name}, by 5,000 turns: acts at a bound {by(lambda s: (a[s].abs() >= .999).float().mean())}; mean forward speed {by(lambda s: r[s, 8].mean())}; its spread {by(lambda s: r[s, 8].std())}")
    d = rows[k, 1000:, 17:23] - means[k, 1000:]; print(f"   varied: spread of act about its mean, by joint, first 9,000 {d[:9000].std(0).tolist()}; later {d[9000:].std(0).tolist()}")
