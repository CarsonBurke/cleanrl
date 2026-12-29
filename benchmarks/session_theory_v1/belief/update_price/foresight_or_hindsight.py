"""Did the critic know a life's gain before it was made, or only after?

For rules m (old) and n (new) of one life, with J the pay per turn and Q_m, Q_n their true worths,
    J(n) - J(m) = mean over n's places of [Q_m(s, n) - Q_m(s, m)]     (foresight: the old critic)
                = mean over m's places of [Q_n(s, n) - Q_n(s, m)]     (hindsight: the new critic)
exactly, however far apart the rules are (undiscounted, long run).  No slope and no bend enters.  Each
saved critic takes the place of its true worth.  Places come from 24 episodes of each rule in the
simulator (measurement only), and so does the true gain.  Act noise .1 as lived.  "At home" is each
critic at its own rule's places, which leaves out the shift of places.

Guesses fixed before running (lead, 28 Dec), over all pairs whose true gain is beyond 2 errors:
hindsight has the sign right in 3 of 4 and foresight in 60%; the median claim over the true gain is
above 1/3 for hindsight and below 1/3 for foresight.
If hindsight fails too, the critic does not hold the gain at all, and the climb is not explained by it.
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
EP = (5, 10, 15, 19, 29, 39, 49)


@torch.no_grad()
def main():
    configure_runtime()
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e:02d}.pt") for e in EP]
        if any(k in bn for k in SKIP) or not all(map(os.path.exists, cks)):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        er = np.asarray(D["ep_returns"], float)
        C = [torch.load(c, map_location=dev, weights_only=False) for c in cks]
        if len(er) < 95 or er[45:50].mean() < 2000 or C[-1]["args"]["act_width"] != 128:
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
        lives.append(dict(name=short_life_name(bn), nets=nets, qs=[q.net for q in qs],
                          om=torch.stack([c["obs_mean"].float() for c in C]), os=torch.stack([c["obs_std"].float() for c in C])))
    J, K = len(lives), len(EP)
    pile = lambda k: [n for L in lives for n in L[k]]
    one, oneq = lives[0]["nets"][0], lives[0]["qs"][0]
    P, PQ = stack_module_state(pile("nets"))[0], stack_module_state(pile("qs"))[0]
    act = vmap(lambda p, x: functional_call(one, (p, {}), (x,)))
    worth = vmap(lambda p, x: functional_call(oneq, (p, {}), (x,)))
    om, os_ = (torch.cat([L[k] for L in lives])[:, None] for k in ("om", "os"))
    norm = lambda s: ((s - om) / os_).clamp(-10, 10)
    rule = lambda s: act(P, norm(s)).clamp(-1, 1)

    env = make_mujoco_vector_env("HalfCheetah-v4", J * K * EPS, num_threads=8)
    o = env.reset(seed=[5000 + e for _ in range(J * K) for e in range(EPS)])[0]
    Z = torch.randn(1000, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(9), device=dev)
    G, kept = np.zeros(J * K * EPS), []
    for t in range(1000):
        s = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J * K, EPS, 17)
        if t % 10 == 5:
            kept.append(s.clone())
        o, pay, _, _, _ = env.step((rule(s) + SIG * Z[t]).clamp(-1, 1).flatten(0, 1).cpu().numpy())
        G += pay
    G = G.reshape(J, K, EPS)
    S = torch.cat(kept, 1).view(J, K, -1, 17)
    noise = SIG * torch.randn(4, *S.shape[2:3], 6, device=dev)

    def prefer(c, new, old, at):
        """1000 x mean over places of rule `at` of Q_c(s, new) - Q_c(s, old); all are lists of one index a life."""
        idx = lambda k: torch.arange(J, device=dev) * K + k
        x, sub = S[:, at], lambda tree, k: {n: v[idx(k)] for n, v in tree.items()}
        nrm = lambda k: ((x - om[idx(k)]) / os_[idx(k)]).clamp(-10, 10)
        q = lambda k: sum(worth(sub(PQ, c), torch.cat((nrm(c), (act(sub(P, k), nrm(k)).clamp(-1, 1) + e).clamp(-1, 1)), 2)) for e in noise) / 4
        return 1000 * (q(new) - q(old)).mean((1, 2)).cpu().numpy()

    out = []
    for k in range(K - 1):
        m, n = k, k + 1
        d = G[:, n] - G[:, m]
        out.append(np.stack([d.mean(1), d.std(1, ddof=1) / EPS ** .5, prefer(m, n, m, n), prefer(n, n, m, m), prefer(m, n, m, m), prefer(n, n, m, n)], 1))
    out = np.stack(out, 1)  # lives, pairs, columns
    names = ("foresight", "hindsight", "old at home", "new at home")
    print(f"{J} lives; pay by checkpoint {EP}: {G.mean((0, 2)).round().astype(int).tolist()}")
    print("pair      true gain (median) | " + " | ".join(f"{n:>11s}: median, sign right" for n in names))
    for k in range(K):
        x = out[:, k] if k < K - 1 else out.reshape(-1, 6)
        x = x[np.abs(x[:, 0]) > 2 * x[:, 1]]
        up = x[:, :1]
        tag = f"{EP[k]:2d}->{EP[k + 1]:2d}" if k < K - 1 else "all   "
        print(f"{tag} n={len(x):3d} {np.median(up):+7.0f} | " + " | ".join(f"{np.median(x[:, 2 + j]):+8.0f} {(x[:, 2 + j] * up[:, 0] > 0).sum():3d}/{len(x)}" for j in range(4)))
    x = out.reshape(-1, 6)
    x = x[np.abs(x[:, 0]) > 2 * x[:, 1]]
    rk = lambda v: v.argsort().argsort()
    for g, w in ((x[:, 0] > 0, "gains"), (x[:, 0] < 0, "losses"), (x[:, 0] != 0, "all")):
        y = x[g]
        print(f"{w:6s} n={len(y):3d}: " + " | ".join(f"{n}: sign {(y[:, 2 + j] * y[:, 0] > 0).mean():.2f}, claim/true {np.median(y[:, 2 + j] / y[:, 0]):+.2f}, rank tie {np.corrcoef(rk(y[:, 0]), rk(y[:, 2 + j]))[0, 1]:+.2f}" for j, n in enumerate(names)))
    np.save("/var/tmp/oab/lead/foresight_or_hindsight.npy", out)


if __name__ == "__main__":
    main()
