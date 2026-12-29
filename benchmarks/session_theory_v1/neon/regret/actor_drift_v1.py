"""How far does learning move the critic's target? (item 152: is Delta large beside the critic's own error f?)

Same four lives, actors saved after 50 and 100 episodes. At lived states of the later one, k-turn pay is compared between
the later actor and one moved back along the straight line to the earlier: by 1/50 (net drift of one episode, 1,000
turns), 1/10 and all of it. Same act luck for all, real simulator (ruler only).
  rms    root of mean Delta^2, from products of two independent lucks, so luck does not inflate it
  vary   the same after taking off its mean over states: a common shift changes no comparison of landings
Beside: the critics' held-out one-step level misses at reach 10 are .3-.5 rms (50113: .23 mean square), pay-effect of one
act 10 turns ahead about .26 rms (S/10 = .07).
Net drift is a floor for the path really walked: the actor may wander and return.
Reading at k=10 for one episode's drift: vary <= .05: nothing to tell the critic, actor motion is no cause of blindness.
vary >= .26: as large as an act's effect, it must be told or outrun. Guesses: .03-.1 (60%); all 50 episodes: >= 1 (60%).
"""
import time

import mujoco
import numpy as np
import torch

import frozen_actor_abc_v1 as fa
import one_step_miss_v1 as miss

t0, L, M, FR = time.time(), fa.L_N, 256, (0.0, 0.02, 0.1, 1.0)
live, act = miss.live, miss.live["act_lay"]
S = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]["S"]
old = torch.load(f"{fa.CKPT_DIR}/ckpt_ep049.pt", map_location=fa.DEV, weights_only=False)
P1, P0 = live["act_P"].detach(), old["act_P"][list(fa.LIVES_IDX)].to(fa.DEV).float()
n1 = torch.load(f"{fa.CKPT_DIR}/ckpt_ep099.pt", map_location="cpu", weights_only=False)["norms"]
print("largest change of the input scaling between the two ages", float(abs(torch.as_tensor(old["norms"]).cpu() - torch.as_tensor(n1)).max()))
print("|weight change| / |weights|", ((P1 - P0).norm(dim=1) / P1.norm(dim=1)).tolist())
G, A = 2 * len(FR), len(FR)  # groups of M: (luck, actor)
nets = [act.unpack((P1 + f * (P0 - P1)).contiguous()) for f in FR]
env = fa.make_mujoco_vector_env("HalfCheetah-v4", L * G * M, num_threads=8)
env.reset(seed=list(range(L * G * M)))
gen, rng = torch.Generator(device=fa.DEV).manual_seed(152), np.random.default_rng(152)


@torch.no_grad()
def batch(ks):
    ep, t = rng.integers(0, 1000, (L, M)), rng.integers(0, 900, (L, M))
    st = S[torch.arange(L)[:, None], torch.from_numpy(ep), torch.from_numpy(t)].numpy().astype(np.float64)
    obs = np.tile(st, (1, G, 1)).reshape(L * G * M, -1)
    for i, b in enumerate(env._bases):
        b.data.qpos[0] = 0.0
        b.data.qpos[1:], b.data.qvel[:] = obs[i, :8], obs[i, 8:]
        mujoco.mj_forward(b.model, b.data)
    env._episode_lengths[:] = 0
    R, out = np.zeros(L * G * M), {}
    for j in range(max(ks)):
        s = miss.norm(torch.from_numpy(obs.astype(np.float32)).to(fa.DEV).view(L, G * M, -1)).view(L, 2, A, M, -1)
        z = torch.randn(L, 2, M, 6, generator=gen, device=fa.DEV)
        a = torch.stack([(fa.mlp_fwd_only(*nets[f], s[:, :, f].reshape(L, 2 * M, -1)).clamp(-1, 1).view(L, 2, M, 6) + fa.SIG * z).clamp(-1, 1) for f in range(A)], 2)
        obs, r, *_ = env.step(a.reshape(L * G * M, 6).cpu().numpy())
        R += r
        if j + 1 in ks:
            v = torch.from_numpy(R.copy()).view(L, 2, A, M)
            out[j + 1] = v[:, :, 1:] - v[:, :, :1]
    return out


ks = (1, 3, 10, 100)
runs = [batch(ks) for _ in range(5)]
for k in ks:
    D = torch.cat([r[k] for r in runs], -1)  # [life, luck, f, states]
    n = D.shape[-1]
    ms, mean = (D[:, 0] * D[:, 1]).mean(-1), D.mean(-1)
    va = ((D[:, 0] - mean[:, 0, :, None]) * (D[:, 1] - mean[:, 1, :, None])).sum(-1) / (n - 1)
    rt = lambda x: " ".join(f"{v:.3f}" for v in x.clamp(min=0).sqrt().tolist())
    for i, f in enumerate(FR[1:]):
        print(f"k={k:3d} back by {f:4.2f}: rms [{rt(ms[:, i])}] vary [{rt(va[:, i])}] median {float(va[:, i].clamp(min=0).sqrt().quantile(.5)):.3f} | mean " + " ".join(f"{v:+.3f}" for v in mean.mean(1)[:, i].tolist()) + f" ({time.time() - t0:.0f}s)", flush=True)
env.close()
