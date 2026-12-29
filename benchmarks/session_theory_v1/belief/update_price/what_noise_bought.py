"""What did the act noise buy?  Twins of one life, one letting its noise go, both lived without noise.

one_life_natural_v6.py, forks of eight saved lives at episode 39, the same but for the spread of the acts: learnt from
pay alone (gone within four episodes) or held at .1.  The pay lived mixes how good the rule has become with what its
noise costs.  Here every saved rule of both twins is lived on 48 fresh episodes at spread 0 and at .1 (the simulator
measures).  With J(rule, spread): what noise bought = J(held twin's, 0) - J(learnt twin's, 0); its price at a time =
J(held twin's, 0) - J(held twin's, .1).
Guess fixed before running (lead, 28 Dec): at the last checkpoint the held twin's rule is ahead without noise by over
200 (60%).
"""
import glob
import os
import re
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

LEAD, EPS, dev = "/var/tmp/oab/lead/one_life_natural_v6_natural_v6_fork_", 48, torch.device("cuda")


@torch.no_grad()
def main():
    configure_runtime()
    pairs = sorted({re.sub(r"_(learnt|held)_s1_std0.1$", "", p) for p in glob.glob(LEAD + "*")})
    marks = sorted(set.intersection(*({os.path.basename(c)[:-3] for c in glob.glob(f"{p}_{k}_s1_std0.1/ckpt_ep*.pt")} for p in pairs for k in ("learnt", "held"))))
    C = [torch.load(f"{p}_{k}_s1_std0.1/{m}.pt", map_location=dev, weights_only=False) for p in pairs for k in ("learnt", "held") for m in marks]
    turns = [int(c["step"]) for c in C[: len(marks)]]
    nets = []
    for c in C:
        a = ActorNet(17, 6, c["args"]["act_width"]).to(dev)
        a.load_state_dict(c["actor"])
        nets.append(a.net)
    P = stack_module_state(nets)[0]
    call = vmap(lambda p, x: functional_call(nets[0], (p, {}), (x,)))
    om, sd = (torch.stack([c[k].float() for c in C])[:, None] for k in ("obs_mean", "obs_std"))
    n = len(C)
    env = make_mujoco_vector_env("HalfCheetah-v4", n * 2 * EPS, num_threads=8)
    o = env.reset(seed=[7000 + e for _ in range(2 * n) for e in range(EPS)])[0]
    gen, G = torch.Generator(device=dev).manual_seed(3), np.zeros(n * 2 * EPS)
    spread = torch.tensor([0.0, 0.1], device=dev).view(1, 2, 1, 1)
    for _ in range(1000):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(n, 2 * EPS, 17)
        m = call(P, ((x - om) / sd).clamp(-10, 10)).clamp(-1, 1).view(n, 2, EPS, 6)
        a = (m + spread * torch.randn(1, 1, EPS, 6, device=dev, generator=gen)).clamp(-1, 1)
        o, pay, _, _, _ = env.step(a.view(-1, 6).cpu().numpy())
        G += pay
    env.close()
    G = G.reshape(len(pairs), 2, len(marks), 2, EPS).mean(-1)  # life, (learnt, held), checkpoint, spread
    say = lambda d: f"{d.mean():+5.0f} ± {d.std(ddof=1) / len(d) ** .5:3.0f} ({(d > 0).sum()}/{len(d)})"
    print(f"{len(pairs)} lives; J at spread 0: learnt twin's rule, held twin's rule | what noise bought | price of .1 for the held twin's rule, for the learnt twin's")
    for k, m in enumerate(marks):
        print(f"   {m} (turn {turns[k]}): {G[:, 0, k, 0].mean():5.0f} {G[:, 1, k, 0].mean():5.0f} | {say(G[:, 1, k, 0] - G[:, 0, k, 0])} | {say(G[:, 1, k, 0] - G[:, 1, k, 1])}  {say(G[:, 0, k, 0] - G[:, 0, k, 1])}")
    print("   bought at the last, life by life:", (G[:, 1, -1, 0] - G[:, 0, -1, 0]).astype(int))


if __name__ == "__main__":
    main()
