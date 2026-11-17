# v26 critique follow-ups (HalfCheetah-v4, 8M, seed 1)

| Run | @1M | @2M | @4M | @6M | final (last 20 eps) |
|---|---|---|---|---|---|
| v26 reference (LAP/Huber, ~4 refreshes) | 8972 | 11402 | 14269 | 14989 | 15332 |
| v39 VICReg on zs | 8940 | 10513 | 13508 | 13897 | 15176 |
| v40 Q(lambda), 4 refreshes/rollout | 8783 | 10561 | 12972 | 13877 | 14868 |
| v33 Q(lambda), 1 refresh/rollout | 9095 | 10758 | 12021 | 13913 | 14322 |
| v38 plain MSE, shuffled epochs | 8595 | 10182 | 12354 | 13557 | 14199 |

- v38: squared TD on uniform epochs is the worst arm. Huber/LAP's robustness to
  heavy-tailed raw-reward TD errors matters more than the mean/median bias.
- v40 beats v33 at every step from 4M on (target cadence matters), but it does not keep
  v33's early lead and stays below v26.
- v39: the "collapse" was a participation-ratio artifact. In v26 the entropy rank of zs is
  36-46 and flat, with k99 26-33, nothing dead, and above a random-init encoder (results.json).
  VICReg lifted entropy rank to ~155 without improving return.
- Real degradation: critic penultimate features fall from erank ~48 to 25-34, with
  20-34% dead ELU units by 8M, in v21, v22 and v26.
- Real bug in the zs-actor family: the KL-gated actor zs snapshot switch is accepted only
  in the first 4-11 rollouts (last switch at 0.10-0.18M steps). After that, the switch KL
  is 200-450 against a 0.03 budget. Every zs actor (v26, v38-v40) reads a frozen,
  early-training encoder, so v26's gain over v22 is not evidence for learned SALE features.
