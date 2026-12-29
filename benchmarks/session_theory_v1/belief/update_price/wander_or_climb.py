"""Do the late moves of the rule climb, or wander?

graded_by_pay.py: at episode 49 the slope the critic gives in natural lives is hardly nearer the truth than no slope at
all, in old lives it is about right.  A rule that goes on following such a slope wanders, and wandering costs what act
noise costs.  Here the commands of the saved rules of 39 and 49 are taken along the line through them,
  m = m49 + c (m49 - m39),  c = -1 (the rule of 39), -.5 (their mean), 0 (that of 49), .5, 1,
and lived EPS fresh episodes each with the usual act noise.  If the moves climb, c = -.5 is under c = 0 and c > 0 may be
over it; if they wander about a place worth holding, c = -.5 is over both ends.  The mean of the rules of 29, 39 and 49
too.  The simulator measures; the mean of old rules is not put forward as a method.
Guesses fixed before running (lead, 28 Dec), natural lives: -.5 over 0 (60%); 1 under 0 (75%); old lives: -.5 over 0
(40%).  Sets: natural (lives of one_life_natural from birth), old (as in used_up_or_out_of_date.py), fork (the eight
held .1 forks from episode 39 at a fixed rate).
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

HOME, SIG, EPS, dev = "/var/tmp/oab/lead", .1, 48, torch.device("cuda")
MIX = {"-1": (0, 1, 0), "-.5": (0, .5, .5), "0": (0, 0, 1), "+.5": (0, -.5, 1.5), "+1": (0, -1, 2), "mean of three": (1 / 3, 1 / 3, 1 / 3)}


@torch.no_grad()
def main():
    configure_runtime()
    sets = {k: [f"{HOME}/{n}" for n in torch.load(f"{HOME}/how_unsure/{k}.pt", map_location="cpu", weights_only=False, mmap=True)["lives"]] for k in ("natural", "old")}
    sets["fork"] = sorted(glob.glob(f"{HOME}/one_life_natural_v6_natural_v6_fork_*_held_s1_std0.1"))
    homes = [h for v in sets.values() for h in v]
    P, om, sd = [], [], []
    for e in (29, 39, 49):
        C = [torch.load(f"{h}/ckpt_ep{e}.pt", map_location=dev, weights_only=False) for h in homes]
        nets = []
        for c in C:
            a = ActorNet(17, 6, 128).to(dev)
            a.load_state_dict(c["actor"])
            nets.append(a.net)
        P.append(stack_module_state(nets)[0])
        om.append(torch.stack([c["obs_mean"].float() for c in C])[:, None])
        sd.append(torch.stack([c["obs_std"].float() for c in C])[:, None])
    call = vmap(lambda p, x: functional_call(nets[0], (p, {}), (x,)))
    n, K = len(homes), len(MIX)
    w = torch.tensor(list(MIX.values()), device=dev).T.view(3, 1, K, 1, 1)
    env = make_mujoco_vector_env("HalfCheetah-v4", n * K * EPS, num_threads=8)
    o = env.reset(seed=[40000 + e for _ in range(n * K) for e in range(EPS)])[0]
    gen, G = torch.Generator(device=dev).manual_seed(5), np.zeros(n * K * EPS)
    for _ in range(1000):
        x = torch.from_numpy(np.asarray(o, np.float32)).to(dev).view(n, K * EPS, 17)
        m = torch.stack([call(P[i], ((x - om[i]) / sd[i]).clamp(-10, 10)).clamp(-1, 1) for i in range(3)]).view(3, n, K, EPS, 6)
        a = (((w * m).sum(0)).clamp(-1, 1) + SIG * torch.randn(n, 1, EPS, 6, device=dev, generator=gen)).clamp(-1, 1)
        o, pay, _, _, _ = env.step(a.view(-1, 6).cpu().numpy())
        G += pay
    env.close()
    G, at = G.reshape(n, K, EPS).mean(2), 0
    say = lambda d: f"{d.mean():+6.0f} ± {d.std(ddof=1) / len(d) ** .5:3.0f} (median {np.median(d):+5.0f}, up {(d > 0).sum()}/{len(d)})"
    for name, v in sets.items():
        g, at = G[at : at + len(v)], at + len(v)
        print(f"{name}, {len(v)} lives; pay of the rule of 49 {g[:, 2].mean():.0f}")
        for k, c in enumerate(MIX):
            if k != 2:
                print(f"   {c:14s} less rule of 49: {say(g[:, k] - g[:, 2])}")
        print(f"   -.5 less the mean of its two ends: {say(g[:, 1] - (g[:, 0] + g[:, 2]) / 2)}")


if __name__ == "__main__":
    main()
