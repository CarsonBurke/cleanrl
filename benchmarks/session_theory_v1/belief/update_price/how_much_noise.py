"""How much act noise is right late in a life: does the amount the slope's error calls for show in lives?

how_unsure_of_the_act.py puts the squared error of the late critic's slope at 7.5 (natural lives) and 10.5 (old ones) a
joint.  With H = 15 and s = 1 to 1.4, Astra's rule v = (P/H^2) / (1 + sqrt(1 + (P/Hs)^2)) asks for a spread of .125 and
.145, and says a factor of two in v either way costs only 11 to 14% of the loss.  Eight saved lives go on from episode
39 for 50 episodes at a spread held at .05, .1, .15 or .2 (one_life_natural_v6.py, spread=0; .1 is the held twin of
before).  Read: the pay lived, and every saved rule lived without noise.
Guesses fixed before any was read (lead, 28 Dec), over the last ten episodes, pay lived: .05 under .1 (65%); .2 under
.1 (60%); .15 over .1 (45%).  Last rules lived without noise: .05 under .1 (65%), .15 over .1 (55%).
"""
import glob
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

LEAD, EPS, dev = "/var/tmp/oab/lead/one_life_natural_v6_natural_v6_", 48, torch.device("cuda")
LEVELS = (.05, .1, .15, .2)


@torch.no_grad()
def main():
    configure_runtime()
    lives = [f"w{w}_n{n}" for w in (1, 8) for n in range(4)]
    homes = [f"{LEAD}fork_{p}_held_s1_std0.1" if v == .1 else f"{LEAD}level_{p}_std{v}_s1_std{v}" for p in lives for v in LEVELS]
    marks = sorted(set.intersection(*({os.path.basename(c)[:-3] for c in glob.glob(f"{h}/ckpt_ep*.pt")} for h in homes)))
    C = [torch.load(f"{h}/{m}.pt", map_location=dev, weights_only=False) for h in homes for m in marks]
    turns = [int(c["step"]) for c in C[: len(marks)]]
    nets = []
    for c in C:
        a = ActorNet(17, 6, c["args"]["act_width"]).to(dev)
        a.load_state_dict(c["actor"])
        nets.append(a.net)
    P = stack_module_state(nets)[0]
    call = vmap(lambda p, x: functional_call(nets[0], (p, {}), (x,)))
    om, sd = (torch.stack([c[k].float() for c in C])[:, None] for k in ("obs_mean", "obs_std"))
    n, K = len(C), len(LEVELS)
    env = make_mujoco_vector_env("HalfCheetah-v4", n * EPS, num_threads=8)
    o = env.reset(seed=[7000 + e for _ in range(n) for e in range(EPS)])[0]
    G = np.zeros(n * EPS)
    for _ in range(1000):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(n, EPS, 17)
        a = call(P, ((x - om) / sd).clamp(-10, 10)).clamp(-1, 1)
        o, pay, _, _, _ = env.step(a.view(-1, 6).cpu().numpy())
        G += pay
    env.close()
    G = G.reshape(len(lives), K, len(marks), EPS).mean(-1)
    R = [np.asarray(torch.load(f"{h}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)["ep_returns"], float) for h in homes]
    print("episodes on record a life:", sorted({len(r) for r in R}))
    R = np.stack([r[-50:] for r in R]).reshape(len(lives), K, 5, 10).mean(-1)
    say = lambda d: f"{d.mean():+5.0f} ± {d.std(ddof=1) / len(d) ** .5:3.0f} ({(d > 0).sum()}/{len(d)})"

    def table(X, names):
        for k, name in enumerate(names):
            print(f"   {name:28s}: " + " ".join(f"{X[:, j, k].mean():5.0f}" for j in range(K)) + " | " + "  ".join(say(X[:, j, k] - X[:, 1, k]) for j in (0, 2, 3)))

    print(f"{len(lives)} lives, spread {LEVELS}; then .05, .15 and .2 less .1\npay lived, last 50 episodes by tens")
    table(R, [f"tens {k}" for k in range(5)])
    print("all 50:", " ".join(f"{R[:, j].mean():.0f}" for j in range(K)), "|", "  ".join(say(R[:, j].mean(1) - R[:, 1].mean(1)) for j in (0, 2, 3)))
    print("the saved rules without noise")
    table(G, [f"{m} (turn {t})" for m, t in zip(marks, turns)])


if __name__ == "__main__":
    main()
