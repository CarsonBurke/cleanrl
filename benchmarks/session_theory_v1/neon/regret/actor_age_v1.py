"""For how many turns do an older actor's rows still describe today's actor? (item 171: path KL = sum of per-turn KL.)

Same four lives. Per-turn KL between today's act law (after 100 episodes) and the actor moved back along the straight line
to the one after 50 episodes, on states today's actor lives. Laws taken before clipping, so KL is an upper bound (clipping
can only lose information). Path KL over k turns = k * KL per turn (mean over lived states). Total variation <= sqrt(KL/2),
so rows are nearly today's while k * KL << 1 and the bound is empty from k * KL = 2.
Limits: the straight line is an evenly spread change, neither floor nor ceiling for the real walk at a given age; both actors read states through today's scaling (item 152); the actor
is compared with none of its later learning, so this is the "no more writes" case.
Guesses: one episode back: KL per turn .002-.02 (65%), i.e. empty after 100-1000 turns; 50 episodes back: > 2 (75%), empty
within one turn. Reading: if ten episodes back is already empty within 30 turns, a critic using the whole life must be told
which actor wrote each row; if not, old rows may be used as they are.
"""
import torch

import frozen_actor_abc_v1 as fa
import one_step_miss_v1 as miss

L, n, FR = fa.L_N, 40000, (0.02, 0.04, 0.1, 0.2, 0.5, 1.0)
live, act = miss.live, miss.live["act_lay"]
S = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]["S"]
P1 = live["act_P"].detach()
P0 = torch.load(f"{fa.CKPT_DIR}/ckpt_ep049.pt", map_location=fa.DEV, weights_only=False)["act_P"][list(fa.LIVES_IDX)].to(fa.DEV).float()
g = torch.Generator().manual_seed(171)
ep, t = torch.randint(0, 1000, (L, n), generator=g), torch.randint(0, 1000, (L, n), generator=g)
s = miss.norm(S[torch.arange(L)[:, None], ep, t].to(fa.DEV))
with torch.no_grad():
    mu = lambda P: fa.mlp_fwd_only(*act.unpack(P.contiguous()), s).clamp(-1, 1)
    now = mu(P1)
    print("act noise", fa.SIG, "| share of mean acts at the rail", (now.abs() >= 1).float().mean((1, 2)).tolist())
    for f in FR:
        kl = (mu(P1 + f * (P0 - P1)) - now).square().sum(-1) / (2 * fa.SIG**2)
        m, top = kl.mean(1), kl.sort(1, descending=True).values[:, : n // 100].sum(1) / kl.sum(1)
        print(f"back {50 * f:4.0f} ep: KL per turn [" + " ".join(f"{v:.4f}" for v in m.tolist()) + "] | turns until KL = 2 ["
              + " ".join(f"{2 / v:.1f}" for v in m.tolist()) + "] | share from top 1% of states [" + " ".join(f"{v:.2f}" for v in top.tolist()) + "]")
