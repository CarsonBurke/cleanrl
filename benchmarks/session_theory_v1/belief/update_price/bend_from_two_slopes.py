"""Can a life read the bend of its pay from its critic's slopes at two of its own rules?

Move d = (rule at 49) - (rule at 39), in mean acts at each place.  At each end the saved critic of that
time claims a slope: 1000 turns x mean over the life's last 5,000 places of dQ/da . d.  The simulator
gives the true slope at each end from steps of -.15 and +.15 of d (measurement only; 24 episodes, act
noise .1).  Bend along the move = slope at 49 less slope at 39.

Guesses fixed before running (lead, 28 Dec): true slope positive at 39 and negative at 49 in most lives
(75%); the critic has the sign right at 39 in 2 of 3 lives (65%) but at 49 in fewer than half (60%).
Rule: the bend can be read this way if its sign is right in 3 of 4 lives and its size within a factor
of 3 in half of them.
"""
import glob
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
EPS, SIG, dev = 24, .1, torch.device("cuda")
ARMS = ("at 49", "49 -", "49 +", "at 39", "39 -", "39 +")
X = .15


@torch.no_grad()
def main():
    configure_runtime()
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39)]
        if any(k in bn for k in SKIP) or not all(map(os.path.exists, cks)):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        er = np.asarray(D["ep_returns"], float)
        C = [torch.load(c, map_location=dev, weights_only=False) for c in cks]
        if len(er) < 95 or er[45:50].mean() < 2000 or C[0]["args"]["act_width"] != 128:
            continue
        nets = []
        for c in C:
            a = ActorNet(17, 6, 128).to(dev)
            a.load_state_dict(c["actor"])
            nets.append(a.net)
        qs = []
        for c in C:
            q = WorthNet(17, 6, c["args"]["q_width"]).to(dev)
            q.load_state_dict(c["worth"])
            qs.append(q.requires_grad_(False))
        rows = D["S"].float()
        lives.append(dict(name=short_life_name(bn), nets=nets, om=[c["obs_mean"].float() for c in C], os=[c["obs_std"].float() for c in C],
                          q=qs, S=[rows[int(c["step"]) - 5000:int(c["step"])].to(dev) for c in C]))
    J, A = len(lives), len(ARMS)
    one = lives[0]["nets"][0]
    P = [stack_module_state([L["nets"][i] for L in lives])[0] for i in (0, 1)]
    call = vmap(lambda p, x: functional_call(one, (p, {}), (x,)))
    om = [torch.stack([L["om"][i] for L in lives])[:, None] for i in (0, 1)]
    os_ = [torch.stack([L["os"][i] for L in lives])[:, None] for i in (0, 1)]
    norm = lambda s, i: ((s - om[i]) / os_[i]).clamp(-10, 10)
    rule = lambda s, i: call(P[i], norm(s, i)).clamp(-1, 1)

    claim = np.zeros((J, 2))
    for i in (0, 1):
        S = torch.stack([L["S"][i] for L in lives])
        m, d = rule(S, i), rule(S, 0) - rule(S, 1)
        for n, L in enumerate(lives):
            with torch.enable_grad():
                a = (m[n] + SIG * torch.randn_like(m[n])).clamp(-1, 1).requires_grad_()
                g = torch.autograd.grad(L["q"][i].net(torch.cat((norm(S, i)[n], a), 1)).sum(), a)[0]
            claim[n, i] = 1000 * (g * d[n]).sum(1).mean().item()

    env = make_mujoco_vector_env("HalfCheetah-v4", J * A * EPS, num_threads=8)
    o = env.reset(seed=[5000 + e for _ in range(J * A) for e in range(EPS)])[0]
    Z = torch.randn(1000, 1, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(9), device=dev)
    w = torch.tensor([1, 1 - X, 1 + X, 0, -X, X], device=dev).view(1, A, 1, 1)
    G = np.zeros(J * A * EPS)
    for t in range(1000):
        s = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, A * EPS, 17)
        new, old = (rule(s, i).view(J, A, EPS, 6) for i in (0, 1))
        a = ((old + w * (new - old)).clamp(-1, 1) + SIG * Z[t]).clamp(-1, 1)
        o, pay, _, _, _ = env.step(a.flatten(0, 2).cpu().numpy())
        G += pay
    G = G.reshape(J, A, EPS)
    sl = np.stack([(G[:, k + 2] - G[:, k + 1]) / (2 * X) for k in (0, 3)], 1)
    T, se = sl.mean(2), sl.std(2, ddof=1) / EPS ** .5
    print(f"{J} lives. Slope of an episode's pay per whole move, true and claimed\n{'life':18s}   pay 39 -> 49 |   true 39       claim |   true 49       claim |  bend true  claim")
    for n, L in enumerate(lives):
        print(f"{L['name'][:18]:18s} {G[n, 3].mean():6.0f} {G[n, 0].mean():6.0f} | {T[n, 1]:+6.0f}±{se[n, 1]:4.0f} {claim[n, 1]:+8.0f} | {T[n, 0]:+6.0f}±{se[n, 0]:4.0f} {claim[n, 0]:+8.0f} | {T[n, 0] - T[n, 1]:+7.0f} {claim[n, 0] - claim[n, 1]:+8.0f}")
    bt, bc = T[:, 0] - T[:, 1], claim[:, 0] - claim[:, 1]
    print(f"true slope > 0 at 39: {(T[:, 1] > 0).sum()}/{J}; < 0 at 49: {(T[:, 0] < 0).sum()}/{J}")
    print(f"critic's sign right at 39: {(T[:, 1] * claim[:, 1] > 0).sum()}/{J}, at 49: {(T[:, 0] * claim[:, 0] > 0).sum()}/{J}, bend: {(bt * bc > 0).sum()}/{J}")
    ok = (bt * bc > 0) & (np.abs(np.log(np.abs(bc / bt))) < np.log(3))
    print(f"bend within a factor 3: {ok.sum()}/{J}; rank tie of bends {np.corrcoef(bt.argsort().argsort(), bc.argsort().argsort())[0, 1]:+.2f}")
    print(f"medians: true {np.median(T[:, 1]):+.0f} / {np.median(T[:, 0]):+.0f}, claimed {np.median(claim[:, 1]):+.0f} / {np.median(claim[:, 0]):+.0f}")


if __name__ == "__main__":
    main()
