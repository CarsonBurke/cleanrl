"""Is the climb a critic does not see already there in its own misses?

For any critic Q, with V its mean over the act noise, miss_t = r - rho + V(s') - Q(s, a) and u = act noise
z.d/.1 (d = the move from the rule at 39 to the rule at 49), the slope of an episode's pay along d is
    critic's claim + sum over t of E[ u_t (miss_t + miss_t+1 + ...) ]
(episode ends aside).  Cutting the inner sum after L misses shows how late the missing part arrives: L = 1
is what a one-turn write is shown.  Rows are fresh episodes of the rules at 39 and 49, which neither the
critic nor d has seen, so nothing is fitted to them.  True slopes from steps of .15 of d.  Measurement only.

Guesses fixed before running (lead, 28 Dec): at 39 (critic's claim far too small) one miss brings back
over a third of the missing slope (60%), sixteen over two thirds (75%); at 49 (critic's sign wrong)
sixteen turn the mean over lives negative (65%).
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
EPS, SIG, dev = 48, .1, torch.device("cuda")
ARMS = ("at 49", "49 -", "49 +", "at 39", "39 -", "39 +")
X = .15
LAGS = (1, 2, 4, 8, 16, 32, 64)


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

    oneq = lives[0]["q"][0].net
    PQ = [stack_module_state([L["q"][i].net for L in lives])[0] for i in (0, 1)]
    worth = vmap(lambda p, x: functional_call(oneq, (p, {}), (x,)))

    env = make_mujoco_vector_env("HalfCheetah-v4", J * A * EPS, num_threads=8)
    o = env.reset(seed=[5000 + e for _ in range(J * A) for e in range(EPS)])[0]
    Z = torch.randn(1000, 1, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(9), device=dev)
    w = torch.tensor([1, 1 - X, 1 + X, 0, -X, X], device=dev).view(1, A, 1, 1)
    G, kept, pays = np.zeros(J * A * EPS), [], []
    for t in range(1000):
        s = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, A * EPS, 17)
        new, old = (rule(s, i).view(J, A, EPS, 6) for i in (0, 1))
        kept.append(s.view(J, A, EPS, 17)[:, [0, 3]].clone())
        a = ((old + w * (new - old)).clamp(-1, 1) + SIG * Z[t]).clamp(-1, 1)
        o, pay, _, _, _ = env.step(a.flatten(0, 2).cpu().numpy())
        G += pay
        pays.append(torch.from_numpy(np.asarray(pay, np.float32)).to(dev).view(J, A, EPS)[:, [0, 3]])
    G = G.reshape(J, A, EPS)
    sl = np.stack([(G[:, k + 2] - G[:, k + 1]) / (2 * X) for k in (0, 3)], 1)
    T, se = sl.mean(2), sl.std(2, ddof=1) / EPS ** .5
    kept, pays = torch.stack(kept, 1), torch.stack(pays, 1)  # lives, turns, end, episodes
    E = torch.randn(8, 1, 1, 6, device=dev) * SIG
    claim, more, err = np.zeros((J, 2)), np.zeros((J, 2, len(LAGS))), np.zeros((J, 2, len(LAGS)))
    for i in (0, 1):
        Q, V, U, C = [], [], [], []
        for t0 in range(0, 1000, 50):
            x = kept[:, t0 : t0 + 50, i].flatten(1, 2)
            z = Z[t0 : t0 + 50, 0, 0].flatten(0, 1)
            m, d, nx = rule(x, i), rule(x, 0) - rule(x, 1), norm(x, i)
            Q.append(worth(PQ[i], torch.cat((nx, (m + SIG * z).clamp(-1, 1)), 2))[..., 0])
            v = c = 0
            for e in E:
                with torch.enable_grad():
                    u = (m + e).requires_grad_()
                    q = worth(PQ[i], torch.cat((nx, u.clamp(-1, 1)), 2))
                    g = torch.autograd.grad(q.sum(), u)[0]
                v, c = v + q.detach()[..., 0] / 8, c + (g * d).sum(2) / 8
            V.append(v), C.append(c), U.append((z * d).sum(2) / SIG)
        Q, V, U, C = (torch.cat([y.view(J, -1, EPS) for y in x], 1).double() for x in (Q, V, U, C))
        R = pays[:, :, i].double()
        miss = R[:, :-1] + V[:, 1:] - Q[:, :-1]
        miss = miss - miss.mean((1, 2), True)
        claim[:, i] = C.sum(1).mean(1).cpu()
        run = torch.cat((torch.zeros_like(miss[:, :1]), miss.cumsum(1)), 1)
        t = torch.arange(999, device=dev)
        for k, L in enumerate(LAGS):
            y = (U[:, :-1] * (run[:, (t + L).clamp(max=999)] - run[:, t])).sum(1)  # lives, episodes
            more[:, i, k], err[:, i, k] = y.mean(1).cpu(), (y.std(1) / EPS ** .5).cpu()
    for i, end in ((1, "39"), (0, "49")):
        c, tr = claim[:, i], T[:, i]
        print(f"rule at {end}: true slope mean {tr.mean():+.0f} ± {tr.std(ddof=1) / J ** .5:.0f}, median {np.median(tr):+.0f}, own error {np.median(se[:, i]):.0f}")
        print(f"   critic alone   mean {c.mean():+6.0f} ± {c.std(ddof=1) / J ** .5:4.0f}  median {np.median(c):+6.0f}  sign right {(c * tr > 0).sum():2d}/{J}")
        for k, L in enumerate(LAGS):
            y, gap = more[:, i, k], tr - c
            f = c + y
            print(f"   with {L:2d} misses mean {f.mean():+6.0f} ± {f.std(ddof=1) / J ** .5:4.0f}  median {np.median(f):+6.0f}  sign right {(f * tr > 0).sum():2d}/{J}  share of the gap {y.mean() / gap.mean():+.2f}  tie with gap {np.corrcoef(y, gap)[0, 1]:+.2f}  noise a life {np.median(err[:, i, k]):.0f}")
    np.savez("/var/tmp/oab/lead/climb_in_the_misses.npz", true=T, true_se=se, claim=claim, more=more, err=err)


if __name__ == "__main__":
    main()
