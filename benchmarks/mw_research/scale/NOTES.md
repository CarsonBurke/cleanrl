# Scale tree lab notebook (mw_scale)

Baseline: mwdiag_v13_online_ps, 4 agents, last-20 a0/a1/a2/a3 = 5142 / 4322 / 5053 / 3367 (mean 4471);
@1M 690/698/1360/743, @2M 1643/1688/2866/1774, @4M 3750/2486/4465/2384.
Runs are deterministic: the 20M run reproduces the 8M run exactly to 2M+, so same-slot agents are paired.

Baseline meta diagnostics (8 bins over 8M): grad_norm of the unit-vote mean ~0.50 throughout = 1/sqrt(4):
the four agents' meta-gradients are essentially orthogonal. split cosine 0.00-0.08. Critic EV 0.70 -> 0.98.
trust_scale 0.08 -> 7e-4. meta_update 0.32 s per iteration vs ~0.78 s rollout. VRAM 4.8 GiB reserved.
Note: the writer's inputs use rule_credit (leave-one-out reward-to-go), not the critic; the critic only
grades the outer loss.

Untrained checkpoint: checkpoints/rule_v13_ps.pt (make_checkpoints.py), tensor-identical to
benchmarks/mwdiag_v13/checkpoints/rule_ps.pt.

## E1 rule transfer (job 17484, mw_scale_v13_transfer)
Hypothesis: the rule meta-learned through the baseline's 8M online run (440 meta-steps) generalizes to fresh
lifetimes: same actor inits (paired), faster from step 0, and keeps improving. Change: v13 deployed from
runs/HalfCheetah-v4__mwdiag_v13_online_ps__1__1793814966/rule.pt (rule + Adam + critic), otherwise baseline.

## E2 population 16 (job 17485, mw_scale_v13_p16)
Hypothesis: the meta-gradient is signal-starved (agents orthogonal); 16 agents give ~2x the per-step SNR of
the mean (sqrt(16/4)) at the same number of meta-steps. Agents a0-a3 share the baseline's actor inits.
Change: --num-agents 16, from the untrained rule.
E1 result: CRASHED at 1.23M (job 17484, iteration ~75): "policy produced nonfinite actions" in the host
actor, with every logged metric healthy right before (write/kl 0.010, concentration 8, recompute err 3e-6,
rule finite). Not physics (MUJOCO_LOG has nothing new). @1M per agent 627/100/820/1805 (mean 838) vs baseline
873: no faster start; a1 stalled near 100. Transferred head is already large: proposed KL 290 at the first
write (baseline 2.8), trust scale ~0.01.
E1b (job 17506, mw_scale_v1_transfer): the same run on v1 (bitwise the same trajectory; v1 adds the
write/gradient_cosine and per-component split cosines, and dumps crash.pt with state/weights/noise/obs on a
nonfinite action) to diagnose the crash and measure whether the transferred rule points uphill.

E2 interim (P=16): grad_norm of the vote mean 0.25 = 1/sqrt(16): still orthogonal. Global split cosine
~0.01 with 8 agents per half -- NOT higher than P=4's ~0.015 with 2 per half: the head-dominated flat
cosine shows no shared signal growing with P. Population SPS ~28k under a contended GPU (1.8k/agent, meta
update 3.4 s/iteration). @1M a0-a3 725/1318/1246/876 (mean 1041) vs baseline 873; all-16 mean ~1157.

## VARIANCE (protocol update)
A run is n=1 meta-trajectory: noise reseed alone moved the PS baseline 4471 -> 2812; reference is now the
replicate mean ~3640, and every candidate needs >= 2 noise seeds. v1 gained --noise-seed (seed + 1000 k, as
mw_explore_v1; 0 = v13's stream). Re-judged: E1's 1M comparison and E2's early lead are within trajectory
noise; nothing is concluded yet. E2 replicate: job 17535 mw_scale_v1_p16_n1 (v1, P=16, noise seed 1).
Relevance to this tree: with a larger population the meta-gradient averages more agents per step, which should
shrink the trajectory-to-trajectory spread as well as raise the mean -- the P=16 replicate pair measures both.
Baseline distribution (protocol): population means over 4 trajectories @4M ~2645 +-600, final ~3350
(4471 / 2812 / 2773). This tree judges against that and culls by hand on population means after 3M (no autocull).

## Crash root cause (E1/E1b): torch._standard_gamma_grad is NaN in CUDA fp32 for alpha > ~1.2e8
Replayed crash.pt (crash_probe.py, crash_rows.py): agent 1, wide row 42 (first_down), log kappa 18.68, gamma
draws finite, weights of all its 16 envs NaN. gamma_grad_probe.py: finite through log alpha 18.5, 100% NaN at 19.
StoredGamma.forward computes sample + (alpha - alpha_draw) * slope, i.e. sample + 0 * NaN. log kappa may reach
init + 6 (20.06 wide, 18.7 narrow), so any row whose exploration the writer turns down far enough kills the run.
Fix = v2 (cleanrl/meta_writer/ppo_continuous_action_mw_scale_v2.py): for alpha >= 1e7 the slope is
(x + alpha) / (2 alpha) (fixed-CDF derivative of x ~ alpha + sqrt(alpha) z; coordinator's refinement of my
x / alpha), tested against fp64 gammaincinv finite differences at log alpha 16-20 (< 1e-5 abs); bitwise v1
below 1e7. Reported to main (affects every tree's PS runs).

## E2 result (job 17485, v13 P=16, noise seed 0): population mean (16 agents)
@1M 1110 @2M 1898 @3M 2766 @4M 3090 @6M 2977, final last-20 2478.
Baseline distribution: @4M ~2645 +-600, final ~3350 (4471/2812/2773). So P16 is at the top of the baseline
spread at 4M, then DECLINES: 11 of 16 agents lost return between 6M and the end (a15 3169 -> 1572, a10, a5).
Meta signal did rise with P: split cosine 0.01 -> 0.06-0.10 in the second half (P=4 baseline ~0.0-0.08 noisy).
Reading: more agents -> faster rule learning early, but the rule then drifts into something that hurts
late lifetimes (cf. the 20M baseline: peak at 8M then oscillation/collapse of a1). n=1; replicate 17535 running.

## Where the meta-gradient agrees (v1 P=16 n1, first 2.6M, 6 bins) -- the key diagnostic of this tree
split cosine by component: trunk 0.32 0.52 0.28 0.23 0.52 0.65 | reader 0.24 0.47 0.27 0.29 0.62 0.72 |
weights_in 0.09 0.15 0.11 0.11 0.33 0.46 | head 0.007 0.012 0.018 0.035 0.059 0.062 | noise_route ~0.000 |
exploration 0.07 .. 0.25. The global cosine (~0.01-0.09) is just the head, which holds the norm.
=> The population AGREES strongly on the upstream features (trunk/reader/weights_in: half-vs-half cosine up to
0.7), while the head -- the part that decides the write direction -- and the ES noise route get almost no
consistent signal. Adam's per-element scale moves the agreed components at full lr in a consistent direction.
write/gradient_cosine (applied write vs policy gradient; random ~ 1/sqrt(13262) = 0.009):
0.034 0.054 0.048 0.027 0.027 0.017 -- weakly uphill and FALLING as the rule meta-learns.
Hypothesis H-drift: the consensus gradient drives a systematic drift of the upstream features while the
noise-limited head cannot track it, so the write direction decays toward random -> the late-lifetime decline
seen in P16 (and the 20M baseline). Levers in this tree: temporal averaging for the head (Adam beta1 0.99),
and/or slowing the components whose consensus drives the drift.

## lead-writer cross-findings (reframe this tree)
All writer inputs zeroed still reaches 3047 (in the baseline spread): v13's learning is mostly the meta-Adam
integrating policy gradients into the flat head W, with a near-constant memory key (agent memories cos 0.74).
So the head's meta-gradient = the population's per-agent policy gradients averaged in ONE weight frame across
DIFFERENT actors: low head split cosine = interference, and more agents = more interference per agent, which
is why P=16 is no free win. Noise route per-element meta-gradient ~2.5e-9 < Adam eps 1e-8: eps-frozen.
v3 (cleanrl/meta_writer/ppo_continuous_action_mw_scale_v3.py) adds --meta-frozen <components> (H-drift test)
and --meta-eps (default 1e-8 = v13). Tests: tests/test_mw_scale_v3.py.

## E3 rule transfer on v2 (crash fixed): job 17563 mw_scale_v2_transfer_n0 (n1 17564 cancelled for the slot)
@1M pop mean 855 vs baseline trajectories 834 / 977: a transferred rule gives NO faster start. Consistent with
the lead-writer reading: the learned head W is a lifetime-specific velocity memory (integrated late-lifetime
gradients), not a general update rule, so it carries nothing useful to a newborn actor.

## E4 meta-Adam eps 1e-16 (v3): job 17591 mw_scale_v3_eps16_n0
Hypothesis: eps 1e-8 sits above the noise route's per-element meta-gradient (~2.5e-9) and near many small
components, so Adam's step there is set by eps; at 1e-16 every element moves by its own signal-to-noise.
Risk: pure-noise elements random-walk at full lr.
E3 final (17563, transfer n0): pop mean last-20 2615; @4M 3492, @6M 1562, @7.5M 3754 (collapse and recovery).
Inside the baseline distribution (final ~3350, 2773-4471). Verdict: rule transfer from one online lifetime
gives no faster start and no better end. Not replicated (n1 cancelled for slot priority); low promise given
the mechanism (W = lifetime-specific velocity).

## E5 shared actor init (v4 --shared-init): job 17596 mw_scale_v4_shared_n0 (n1 after a slot frees)
Hypothesis: with every agent in one weight frame, the head's meta-gradients add instead of interfering
(head split cosine >> 0.06) and every agent learns faster; caveat: agents pool experience through W.

## E2 verdict: population 16 (2 trajectories)
pop mean (16 agents): n0 (v13, 17485) @4M 3090 final 2478; n1 (v1, 17535) @4M 2522 @6M 3163 @7.5M 3672 final 3056.
Mean final 2767 vs baseline distribution ~3350 (4471/2812/2773); @4M 2806 vs 2645 +-600. NO WIN: 4x the agents
(and ~4x the wall clock) buys a higher head split cosine (n1: 0.01 -> 0.05-0.12) but not return.
write/gradient_cosine over n1's lifetime (8 bins): 0.048 0.033 0.008 0.015 0.015 0.012 0.009 0.010 -- after
~2M the applied write is no more aligned with the Euclidean policy gradient than a random direction
(1/sqrt(13262) = 0.009), while returns still rise. Either progress after 2M is not gradient-following (noise +
trust region acting like a selection/ES walk), or Euclidean cosine misses a Fisher-aligned direction.
Memory rms 0.51 -> 0.84 (saturating GRU).
Red-team review of v4 vs v13 (read-only subagent): no correctness bugs; defaults reproduce v13; recompute
exactness preserved (and v13's 0 * NaN at alpha == alpha_draw is gone). Known gaps: crash.pt saves step-t obs
(the prefetched draw's obs is lost) and the current rule rather than the write's snapshot; v1+ runs
policy_gradient every iteration (wall-time cost only); with meta_frozen, meta/grad_norm covers trainable only.
lead-writer: v3 target-output replicate failed (two-seed mean 2987 vs ~3350).

## E4 verdict: meta-Adam eps 1e-16 (17591, n0): final pop mean 2677 (@4M 2771, @7.5M 2149), its noise twin
4471; baseline distribution ~3350. noise_route split cosine stayed ~0 (|.| < 0.002): eps was not what silenced
the ES route -- it has no consistent signal. Mechanism refuted; not replicated.

## E5 interim: shared init (v4, 17596 n0 / 17613 n1)
MECHANISM CONFIRMED: head split cosine 0.27 0.46 0.28 0.74 (4 bins to 2.3M) vs <= 0.06 with per-slot inits.
write/gradient_cosine 0.085 0.074 0.031 then -0.095: the write points uphill 2x better than baseline at first,
then DOWNHILL; pop mean @1M 840 @2M 695 (n0). n1 @1M 749.
Reading: W integrates every past gradient (delta = W m, near-constant m) = momentum with no friction. When
the agents agree, W builds a strong stale velocity that overshoots. -> v5 --head-memory N: decoupled decay of
the delta head, W <- (1 - 1/N) W per meta-step (EMA over ~N meta-steps).
E5 verdict (shared init, v4): CULLED at 4.4M / 3.5M (pop mean @3M 1270 / 1149, below the baseline's low end
~2200 on both). Head consensus stayed high (0.30-0.84) but the write's gradient cosine OSCILLATED in sign
(n0: 0.090 0.055 -0.079 0.055 0.007 0.047), proposed KL stayed 3-90 (baseline 1e3-1e4) and concentration low
(~7): the population-summed velocity overshoots back and forth. Shared init alone hurts.
## E6 head friction (v5 --head-memory 20): 17634 shared n0, 17636 shared n1, 17637 per-slot init n0

## Trust-region solve bug check (protocol): overshoot.py over all mw_scale runs
Max per-write written KL (population mean) 0.0106-0.0212 against a 0.01 budget; max recompute error <= 4.1e-4
(v2_transfer_n0 @3.64M); zero rejections. No single-write overshoot in this tree so far. Caveat: write/kl is
the mean over agents, so one agent at 2x would show as about 1.25x. Head friction (v5) also keeps proposals
only 2-16x over budget (proposed KL 2-16, not 1e3-1e4), far from the fp32 floor regime that triggers the bug.
The next version adopts cleanrl/shared/trust_region.py once lead-trust lands it.

## E6 interim: head friction N=20 (v5)
shared init + hm20: n0 final 3179 (@2M 1275 @4M 1739), n1 2876 at 7.6M (@4M 2144). Friction rescues shared init
from 2000 (culled) to about 3000; still inside the baseline spread, and slow early. write cosine stays at
0.07-0.11 for ~1.8M (baseline falls to 0.01), then it slips.
per-slot init + hm20 n0 (17637): @1M 1013 @2M 2286 (baseline twins @2M 2003 / 1743) -- promising, pending.
shared+hm20 final: n0 3179, n1 3030 (@6M 1296 dip): mean 3105, inside the spread -- no win. Started hm50 n0 (dose).
hm20 per-slot n0 (17637) FINAL: pop mean 3352 (2974/3790/4282/2361); @1M 1013 @2M 2286 @3M 2889 @4M 3011
@6M 3485 @7.5M 3449. Its noise twin (v13 n0) 4471; distribution ~3350. Faster through 3M (top of the spread),
final = the distribution mean. write cosine 0.077 0.072 0.053 0.023 0.033 0.004 0.029 0.019 (baseline P16
fell to 0.01 by 2M); proposed KL 2-44 (v13 1e3-1e4); concentration 13 at the end (baseline ~26).

## E7 slot-aware critic V(s, age, slot) (v5 --critic-slots, ckpt rule_v5_ps_cslots.pt): job 17673 n0
Hypothesis: all online agents share one age, so V(s, age) averages agents of different skill; a slot one-hot
removes that bias from the outer advantage (critic EV is already 0.96-0.98, so the expected gain is small).
hm20 n1 (17660) FINAL 2529 (@2M 1729 @4M 2783 @7.5M 3251; twin baseline n1 2812). hm20 two-seed mean 2940 vs ~3350:
VERDICT no win. Friction keeps the write uphill for longer and speeds the first ~3M on n0 only; it does not raise the end.
hm50 n0 (17661) FINAL 3372 (@2M 2294 @4M 2661 @7.5M 3592): in the spread, n=1.
E7 critic slots n0 (17673) FINAL 2618 (@1M 579 @4M 2647): in the spread, no sign of gain; not replicated.

## Summary (scale tree)
No variant beats the baseline distribution (~3350 final). Ranked by two-seed final population mean where it exists:
hm20 2940 (n0 3352 / n1 2529), P16 2767 (2478 / 3056), shared+hm20 3105 (3179 / 3030); one seed only: hm50 3372,
eps16 2677, cslots 2618, transfer 2615; shared init alone culled (~1200 @3M).
Findings that matter: (1) the PS NaN crash (torch gamma grad, fixed in v2); (2) the meta-gradient agrees on the
upstream features but not on the head or the ES route; the head is a frictionless velocity integrator of
per-agent gradients in incompatible weight frames, so population size buys consensus but not return;
(3) the applied write's alignment with the policy gradient decays to chance by ~2M in every per-slot run;
(4) rule transfer brings no head start, because W is lifetime-specific velocity, not a reusable rule.

lead-trust's cleanrl/shared/trust_region.py has landed (solve_normalized_trust + normalize_proposal recommended).
No scale-tree version uses it yet: v1-v5 predate it, and per the protocol the next scale version must adopt it (option B).
