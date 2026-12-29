"""Does a life's rule lose pay by jittering?  Its latest rule against the average of its recent ones.

Saved lives that run by episode 49.  The rule changed every turn; the acts of the last K episodes are
draws from those rules, so one net fitted to them by likelihood (acts at the box edge counted as cut
off) is their average.  Control: the same net fitted in the same way to the same places and the same
noise, but with acts of the latest rule alone.  So average less control is free of fitting error.
Graded in the simulator (measurement only) on common starts and noise at act noise .1.

Guesses fixed before running (lead, 28 Dec): some K beats its control by over 2 errors pooled over
lives (50%); the average for K = 5 beats the latest rule itself (35%).
Rule: jitter costs pay if average less control is above 2 errors at K = 5, and in 2 of 3 lives or more.
"""
import glob
import os
import sys
import time

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, config_group, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
KS, EPS, STEPS, SIG, dev = (2, 5, 10), 24, 3000, .1, torch.device("cuda")


def main():
    configure_runtime()
    t0 = time.perf_counter()
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        ck = os.path.join(rd, "ckpt_ep49.pt")
        if any(k in bn for k in SKIP) or not os.path.exists(ck):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        C = torch.load(ck, map_location=dev, weights_only=False)
        if len(D["ep_returns"]) < 95 or np.mean(D["ep_returns"][45:50]) < 2000 or C["args"]["act_width"] != 128:
            continue
        a = ActorNet(17, 6, 128).to(dev)
        a.load_state_dict(C["actor"])
        n = int(C["step"])
        nm = short_life_name(bn)
        lives.append(dict(name=nm, cfg=config_group(nm), net=a.net, om=C["obs_mean"].float(), os=C["obs_std"].float(),
                          S=D["S"][n - 10000:n].to(dev).float(), A=D["A"][n - 10000:n].to(dev).float(), er=np.asarray(D["ep_returns"], float)))
    J = len(lives)
    print(f"{J} lives, {len({x['cfg'] for x in lives})} settings")
    norm = lambda x, L: ((x - L["om"]) / L["os"]).clamp(-10, 10)
    g = torch.Generator(device=dev).manual_seed(5)
    z = torch.randn(10000, 6, generator=g, device=dev)
    X, Y, rows = [], [], []
    with torch.no_grad():
        for L in lives:
            s = norm(L["S"], L)
            ctrl = L["net"](s).clamp(-1, 1) + SIG * z      # as lived: mean cut to the box, then noise
            for K in KS:
                for lab in (L["A"], ctrl.clamp(-1, 1)):
                    X.append(s); Y.append(lab); rows.append(K * 1000)
    X, Y, M = torch.stack(X), torch.stack(Y), len(rows)
    hi, lo, lens = Y >= .999, Y <= -.999, torch.tensor(rows, device=dev)[:, None]
    torch.manual_seed(1)
    one = ActorNet(17, 6, 128).to(dev).net
    P, B = stack_module_state([one] * M)                    # the same birth for average and control
    P = {k: v.detach().clone().requires_grad_() for k, v in P.items()}
    call = vmap(lambda p, b, x: functional_call(one, (p, b), (x,)))
    opt = torch.optim.Adam(P.values(), lr=2e-3, weight_decay=1e-5, fused=True)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, 5e-5)
    i = torch.arange(M, device=dev)[:, None]
    for _ in range(STEPS):
        u = torch.rand(1, 256, generator=g, device=dev)
        j = 9999 - (u * lens).long()                        # newest rows first; the same draws for a pair
        v, y = call(P, B, X[i, j]), Y[i, j]
        e = torch.where(hi[i, j], -torch.special.log_ndtr((v - 1) / SIG), torch.where(lo[i, j], -torch.special.log_ndtr((-1 - v) / SIG), .5 * ((v - y) / SIG) ** 2))
        opt.zero_grad(set_to_none=True)
        e.mean((1, 2)).sum().backward()
        opt.step()
        sch.step()
    print(f"fits done {time.perf_counter() - t0:.0f}s", flush=True)

    # Grade: arms = latest rule, then average and control for each K.
    A = 1 + 2 * len(KS)
    P = {k: v.detach().view(J, A - 1, *v.shape[1:]) for k, v in P.items()}
    P0, B0 = stack_module_state([L["net"] for L in lives])
    P = {k: torch.cat((P0[k].detach()[:, None], P[k]), 1).flatten(0, 1) for k in P}
    with torch.no_grad():
        S = torch.stack([norm(L["S"][-2000:], L) for L in lives]).repeat_interleave(A, 0)
        V = call(P, {}, S).clamp(-1, 1).view(J, A, 2000, 6)
        gap = [(V[:, 1 + 2 * k] - V[:, 2 + 2 * k]).square().mean((1, 2)).sqrt().cpu().numpy() for k in range(len(KS))]
        fit = [(V[:, 2 + 2 * k] - V[:, 0]).square().mean((1, 2)).sqrt().cpu().numpy() for k in range(len(KS))]
        env = make_mujoco_vector_env("HalfCheetah-v4", J * A * EPS, num_threads=8)
        o = env.reset(seed=[3000 + e for _ in range(J * A) for e in range(EPS)])[0]
        Z = torch.randn(1000, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(6), device=dev)
        om = torch.stack([L["om"] for L in lives]).repeat_interleave(A, 0)[:, None]
        os_ = torch.stack([L["os"] for L in lives]).repeat_interleave(A, 0)[:, None]
        G = np.zeros(J * A * EPS)
        for t in range(1000):
            x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J * A, EPS, 17)
            a = (call(P, {}, ((x - om) / os_).clamp(-10, 10)).clamp(-1, 1) + SIG * Z[t]).clamp(-1, 1)
            o, r, _, _, _ = env.step(a.flatten(0, 1).cpu().numpy().astype(np.float32))
            G += r
    G = G.reshape(J, A, EPS)
    print(f"graded {time.perf_counter() - t0:.0f}s\n{'life':22s} latest | " + " | ".join(f"K={K}: average control  diff±se  move fit-miss" for K in KS))
    for n, L in enumerate(lives):
        print(f"{L['name'][:22]:22s} {G[n, 0].mean():6.0f} | " + " | ".join(
            f"{G[n, 1 + 2 * k].mean():6.0f} {G[n, 2 + 2 * k].mean():6.0f} {(d := G[n, 1 + 2 * k] - G[n, 2 + 2 * k]).mean():+6.0f}±{d.std(ddof=1) / EPS ** .5:3.0f} {gap[k][n]:.3f} {fit[k][n]:.3f}" for k in range(len(KS))))
    for k, K in enumerate(KS):
        for nm, d in (("average - control", G[:, 1 + 2 * k] - G[:, 2 + 2 * k]), ("average - latest", G[:, 1 + 2 * k] - G[:, 0]), ("control - latest", G[:, 2 + 2 * k] - G[:, 0])):
            m = d.mean(1)
            print(f"K={K:2d} {nm:18s} mean {m.mean():+6.0f} ± {m.std(ddof=1) / J ** .5:3.0f} (over lives)  median {np.median(m):+6.0f}  above nought in {(m > 0).sum()}/{J}")


if __name__ == "__main__":
    main()
