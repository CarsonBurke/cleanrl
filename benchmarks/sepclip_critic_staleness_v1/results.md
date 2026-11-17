# SepClip critic staleness audit v1

Question: PPO computes advantages once, with a critic last fit to pi_{k-1}'s rollouts, then
updates the actor on them. Would fitting the critic to the current rollout first (or recomputing
GAE every epoch) change the actor's update?

Method: `scripts/audit_sepclip_critic_staleness.py`, an offline cross-fitted replay of the critic's
real Adam update on the v12 control snapshots (adam/anvil/normuon controls at 4M and 8M; the
critic is on Adam in all three). `cross_e` = e critic steps on the other 8 envs (out of sample);
`full_e` = e steps on all 16 (what per-epoch GAE recompute would use). mlq job 19986.
Fidelity: GAE reproduction max |error| <= 2.2e-6; full replay vs saved critic <= 2.4e-7.

Verdict: staleness is negligible. Keep PPO's order; the per-epoch recompute variant is not run.

| snapshot | cross_10 actor-grad cos to pre | cross_10 adv std ratio | full_10 vs cross_10 std ratio | half-vs-half noise cos |
|-|-|-|-|-|
| adam 4M | 0.991 | 0.985 | 1.011 | -0.18 |
| anvil 4M | 0.987 | 0.978 | 0.998 | 0.23 |
| normuon 4M | 0.990 | 0.991 | 1.000 | 0.43 |
| all 8M | 1.000 | 0.999-1.001 | 1.000 | -0.27 to 0.15 |

- A full rollout of critic training moves the actor's gradient direction by at most ~1.3%.
  By comparison, two independent halves of the same rollout give actor gradients with cosine
  between -0.27 and 0.43. Staleness is about two orders of magnitude below sampling noise.
- No leakage either: in-sample and out-of-sample refreshed critics give the same advantage
  scale (ratio 0.99-1.02) and gradient (cos >= 0.993). Per-epoch recompute would be harmless,
  and inert.
- MC error to V^{pi_k}: the out-of-sample refresh shows no measurable improvement. Cuts are
  within about 1 SE of zero, and negative at three of the 4M points. The one rule-boundary
  point, anvil 4M cross_10 at +0.10, has an SE of 0.22 and a gradient cosine of 0.987.
- The 8M snapshots are weak evidence: the learning rate anneals to ~0 by then, so the critic
  barely moves. The 4M snapshots (lr 1.2e-3, half the initial value) carry the verdict.
- Not settled: whether the critic is accurate enough overall. One extra round of its own
  update doesn't change it, so any critic-quality gain has to come from how the critic is fit
  (capacity, target, step budget), not from update order.
