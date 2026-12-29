"""Is a running life's ridge steep across and gentle along?  Its own path against random directions.

Rule at episode 49 plus x times a direction in its mean acts:
  path  : (rule at 49) - (rule at 39), x = .1, .3, 1, that is 1, 3 and 10 episodes of its own net motion;
  random: the output of a newborn net, scaled to rms .03 and .1 on the life's last 5,000 places, both signs.
Graded in the simulator (measurement only), common starts and act noise .1, 24 episodes, 23 lives.

Guesses fixed before running (lead, 28 Dec): path at .3 pays more than the latest rule by over 2 errors
pooled over lives (35%); a random step of .03 costs over 100 an episode (60%).
Rule: "slow along a gentle ridge" holds if path .3 gains over 2 errors AND random steps of the same rms cost.
"""
import glob
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
EPS, SIG, dev = 24, .1, torch.device("cuda")
ARMS = ("latest", "path .1", "path .3", "path 1", "path -.3", "rand +.03", "rand -.03", "rand +.1", "rand -.1")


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
        n = int(C[0]["step"])
        lives.append(dict(name=short_life_name(bn), nets=nets, om=[c["obs_mean"].float() for c in C], os=[c["obs_std"].float() for c in C],
                          S=D["S"][n - 5000:n].to(dev).float(), back=er[45:55].mean() - er[35:45].mean()))
    J, A = len(lives), len(ARMS)
    torch.manual_seed(7)
    born = [ActorNet(17, 6, 128).to(dev).net for _ in lives]
    one = born[0]
    P = {}
    for k, nets in (("new", [L["nets"][0] for L in lives]), ("old", [L["nets"][1] for L in lives]), ("rnd", born)):
        P[k] = stack_module_state(nets)[0]
    call = vmap(lambda p, x: functional_call(one, (p, {}), (x,)))
    om = [torch.stack([L["om"][i] for L in lives])[:, None] for i in (0, 1)]
    os_ = [torch.stack([L["os"][i] for L in lives])[:, None] for i in (0, 1)]

    def parts(s):                                            # (lives, n, 17) -> latest, path, random mean acts
        x = [((s - om[i]) / os_[i]).clamp(-10, 10) for i in (0, 1)]
        new = call(P["new"], x[0]).clamp(-1, 1)
        return new, new - call(P["old"], x[1]).clamp(-1, 1), call(P["rnd"], x[0])

    new, path, rnd = parts(torch.stack([L["S"] for L in lives]))
    size = path.square().mean((1, 2)).sqrt()
    unit = 1 / rnd.square().mean((1, 2)).sqrt()[:, None, None]
    env = make_mujoco_vector_env("HalfCheetah-v4", J * A * EPS, num_threads=8)
    o = env.reset(seed=[4000 + e for _ in range(J * A) for e in range(EPS)])[0]
    Z = torch.randn(1000, 1, 1, EPS, 6, generator=torch.Generator(device=dev).manual_seed(8), device=dev)
    c = torch.tensor([[0, 0], [.1, 0], [.3, 0], [1, 0], [-.3, 0], [0, .03], [0, -.03], [0, .1], [0, -.1]], device=dev)
    cp, cr = (c[:, i].view(1, A, 1, 1) for i in (0, 1))
    G = np.zeros(J * A * EPS)
    for t in range(1000):
        s = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(J, A * EPS, 17)
        m, d, r = (x.view(J, A, EPS, 6) for x in parts(s))
        a = ((m + cp * d + cr * r * unit[:, None]).clamp(-1, 1) + SIG * Z[t]).clamp(-1, 1)
        o, pay, _, _, _ = env.step(a.flatten(0, 2).cpu().numpy())
        G += pay
    G = G.reshape(J, A, EPS)
    d = (G - G[:, :1]).mean(2)
    print(f"{J} lives. Pay over the latest rule, by arm\n{'life':18s} latest  size  live | " + " ".join(f"{x:>9s}" for x in ARMS[1:]))
    for n, L in enumerate(lives):
        print(f"{L['name'][:18]:18s} {G[n, 0].mean():6.0f}  {size[n]:.3f} {L['back']:+5.0f} | " + " ".join(f"{x:+9.0f}" for x in d[n, 1:]))
    print("\narm         mean ± error over lives   median  gains in")
    for i, nm in enumerate(ARMS[1:], 1):
        print(f"{nm:10s} {d[:, i].mean():+7.0f} ± {d[:, i].std(ddof=1) / J ** .5:4.0f}          {np.median(d[:, i]):+6.0f}   {(d[:, i] > 0).sum()}/{J}")


if __name__ == "__main__":
    main()
