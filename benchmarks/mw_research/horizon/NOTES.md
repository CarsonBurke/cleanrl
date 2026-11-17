# Horizon tree lab notebook (mw_horizon)

Baseline (PROTOCOL): v13 power_spherical online, last-20 returns a0..a3 5142/4322/5053/3367, mean 4471;
@1M 690/698/1360/743, @2M 1643/1688/2866/1774, @4M 3750/2486/4465/2384.
Baseline diagnostics (mwdiag_v13_online_ps): meta_serial 0.35 s/iter (env 0.35 s/iter), reserved 4.8 GiB,
split cosine ~0.00-0.06 (rising late), trust_scale 0.06 -> 0.001, concentration 4.5 -> 26,
grad_norm ~0.50 (= mean of 4 near-orthogonal unit votes: 1/sqrt(4)).

Checkpoint: benchmarks/mw_research/horizon/checkpoints/v1/rule_ps.pt (make_checkpoints.py v1; untrained, same
RULE_CONFIG as v13; new v1 args are not rule config).

## v1: windowed outer loss + strided meta-steps + snapshot dedup
Change: --outer-window W (mean -A*logp over the chain's W newest rollouts, each at its own recomputed actor),
--meta-stride S (meta-step every S rollouts; critic every rollout), snapshots cloned only after a meta-step.
Defaults are bitwise v13 (test_defaults_train_exactly_as_v13). Tests: tests/test_mw_horizon_v1.py (7 pass).

Experiments:
- A mw_horizon_v1_k16 (job 17492): K=16, S=1, W=1, checkpoint_unroll. Pure horizon ablation (4x meta compute).
- B mw_horizon_v1_k16s4w4 (job 17493): K=16, S=W=4: v13's compute, horizon 13-16, 4x fewer meta-steps
  (same lr 5e-5, so 4x less total rule movement unless the averaged direction is cleaner).
- Diagnostic added before launch (algorithm-neutral, gradient bitwise unchanged; test pins it):
  meta/grad_env_split_cosine = cosine between the meta-gradients of the agent's even vs odd antithetic env
  pairs (same chain), every diagnostic_interval meta-steps. Cross-agent split cosine is confounded: agents
  have different actors (unaligned weight spaces), so ~0 there does not by itself mean noise.
- Red-team review (subagent): no gradient/indexing/dedup bug. Fixed: env-split never fired when S and
  diagnostic_interval share a factor (now keyed on the meta-step count). Known caveats: striding at the same
  lr gives ~S-fold less rule movement (Adam + unit votes); the last <S rollouts before a lifetime reset are never
  graded (irrelevant at deployment: one lifetime).
- PROTOCOL variance update: a run is n=1 meta-trajectory. Added --noise-seed (seed + 1000 n; 0 = v13 stream,
  tested). Judge vs baseline distribution (~2645 +-600 @4M, ~3350 final over 4 trajectories), not 4471.
- A replicate: mw_horizon_v1_k16_n1 (job submitted after 17537 tests), --noise-seed 1.
- 17492/17493 CRASHED at the first env-split diagnostic: compiled backward functions donate buffers and refuse
  retain_graph. Fix: torch._functorch.config.donated_buffer = False under --compile (memory-only), plus a
  compiled E2E test (10 pass). Resubmitted: A = job 17555, B = job 17556; A_n1 = job 17540 (fixed file).
- A (K=16, S=1) is NOT affordable: at 0.5M meta_serial 6.0 s/iter (17x v13 on the shared GPU: checkpoint
  recompute + 16 snapshot leaves) and 9.3 GiB reserved (16 x 204 MB snapshots + graphs). Cancelled 17540 at 0.5M
  and 17555 before start. Early signal from it: env-split cosine 0.07-0.12 (within-agent SNR is low too, so the
  ~0 cross-agent cosine is not only weight-space misalignment), recompute error 5e-6.
- Pre-launch, algorithm-neutral additions to v1 (tests 17 pass): coordinator's PS gamma fix (gamma_slope: large-
  alpha limit from alpha 1e7; bitwise unchanged below); diagnostics write/write_cosine (consecutive applied
  writes) and write/in_sample_gain_ratio (g.step over the gain of a plain-gradient write of the same KL).
- Runs now: B = 17556 (K16 S4 W4 n0), B_n1 = 17571 (n1), C = K4 W4 S1 n0 (overlapping windows, v13 compute).

### Result B (K16 S4 W4, lr 5e-5, n0; job 17556, cancelled at 3.0M)
Per agent @1M/2M/3M: a0 429/691/1081, a1 716/1224/1855, a2 561/666/1416, a3 673/1582/1407 -> mean 595/1040/1440.
Baseline trajectories @2M ~1520-1990 (ps_n0 1993, ps_n1 1742, tg_n1 1843, tg_n0 1516), @3M ~1880-2700: B is
below the low end on all three checkpoints. B_n1 (17571) cancelled at start (same config; mechanism below).
Diagnostics: env-split cosine 0.33-0.40 (vs 0.07-0.12 at W=1, K16 S1): averaging 4 rollouts per step gives a
~4x cleaner within-agent meta-gradient, exactly as sqrt-averaging predicts. Cross-agent split 0.01-0.08 (same).
trust_scale 0.17 -> 0.015 (baseline 0.06 -> 0.003): proposals ~5x less over budget -- the rule moved less.
write_cosine 0.94 -> 0.999 (drift, as lead-trust found), in-sample gain ratio 0.17 -> 0.07.
meta_serial 1.5-2.7 s/iter (not compute-matched in practice on the shared GPU; checkpoint recompute).
Verdict: cleaner gradient but 4x fewer Adam steps at the same lr = 4x less rule movement -> slower learning.
Under Adam + unit votes, per-step SNR does not substitute for step count. Next: D = K8 S4 W4 with lr x4
(2e-4: v13's total rule movement, with the cleaner direction), n0+n1 (jobs 17593, 17594); C = K4 W4 S1 (17576).

### C (K4 W4 S1, n0; job 17576) partial @3M
Per agent @1M/2M/3M: a0 463/1308/1728, a1 663/1364/1566, a2 507/526/2077, a3 476/1145/1679 -> mean 527/1086/1762.
Slightly below the baseline band (@3M ~1880-2700); still running (one replicate, not culled).
env-split cosine 0.26 -> 0.44 (W=4 at S=1 gets the same SNR gain as B, with all steps).
KEY DIAGNOSTIC (new, write/oos_gain): out of sample (next rollout's unit PG . step made from the previous
rollout), the writer's write gains 0.013/0.002/0.003 at 1/2/3M vs 0.024/0.016/0.015 for a plain-gradient write of
the same KL from the same rollout: the gradient write is 2-7x better even OUT of sample. So the writer's low
in-sample ratio (0.10-0.14) is not just in-sample overfitting by the gradient: the writer's directions are
genuinely worse than a vanilla PG step of equal KL. write_cosine 0.957 -> 0.996 (drift).
C final (8M, last 20): a0 2201, a1 2830, a2 1914, a3 2087 -> mean 2258 (baseline band final 2773-4471, mean ~3350):
BELOW the band; plateaued 4M -> 8M (~2100-2300). @4M 2185 (band 2102-3271) was inside.
Mechanism vs ps_n0 baseline: concentration 12.3 vs 25.4 at 8M (much less sharpening), narrow log kappa 11.7 vs 12.25
and scalar log sigma -4.24 vs -4.54 (MORE exploration noise), env-split cosine 0.32 -> 0.55, cross-agent split
0.01 -> 0.11 (rising). oos_gain 0.008 -> 0.001 vs gradient write 0.020 -> 0.009.
Reading: the cleaner (W=4) meta-gradient moved the rule coherently toward more weight noise and a flatter policy,
which plateaued. One replicate: suggestive, not conclusive. Next per coordinator: K4 W4 S1 at lr 1e-4 (n0).

### D (K8 S4 W4, lr 2e-4 = v13's total rule movement), n0 job 17593 / n1 job 17594
n0 final (8M, last 20): a0 3070, a1 2471, a2 2808, a3 630 -> mean 2245 (band 2773-4471). @4M 1859 (band 2102-3271).
n1 @2M/3M/4M: a0 1584/1302, a1 879/916, a2 1297/1297, a3 1649/571 -> @4M mean 1021: far below; culled at 5.4M.
VERDICT D: no win; worse on both replicates. Restoring the rule movement did not turn the cleaner gradient into return.
Diagnostics (n0): env-split cosine 0.38 -> 0.73 -> 0.57; cross-agent split 0.07 -> 0.42 -> 0.55 at 6-8M, the
coherent regime lead-trust links to the 20M collapses; oos_gain 0.008 -> 0.0002-0.0006 (writes stop aligning
with the next PG at all) vs gradient write 0.019 -> 0.007. n1: kappa down to 11.8, scalar sigma up to -4.18.

### Cross-run reading of the horizon tree (W>1 in B, C, D; K16 in A/B)
1. A W=4 outer loss multiplies the within-agent meta-gradient SNR about 4x (env-split cosine 0.07-0.12 -> 0.3-0.7).
2. That never helped return: B (fewer steps) was slower; C (all steps) plateaued at 2258; D (lr x4) reached 2245/~1000.
3. In every W>1 run the rule moved coherently toward more weight noise (log kappa down 0.5-0.8, scalar sigma up)
   and, in C, toward a flatter policy (concentration 12 vs 25). oos_gain decays to ~0, i.e. drift-only writes.
4. Combined with lead-writer's zero-input finding (v13's learning is mostly Adam integrating the PG into the
   head), the mental model: the meta-gradient on the head bias is sum_j c_j P g_{t} (the next rollouts' PG) and
   Adam on it is the actual inner optimizer. A longer horizon or window only re-weights which PGs Adam integrates:
   it gives a smoother PG average, so sign-Adam steps become more coherent and the drift larger. It does not add
   information the writer can use, which is why "more correct" meta-gradients do not translate into return.
   The noise in the meta-gradient is not the binding constraint. The objective/parameterization is.

## v2: --detach-graded-exploration (tests/test_mw_horizon_v2.py, 3 pass; defaults bitwise v1)
The outer loss samples the graded actor with its exploration detached: exploration is meta-learned only via its
effect on later writes (trust region, inputs). Tests pin: zero exploration-head gradient from a 1-write chain
without a trust region, unchanged delta-head gradient, nonzero exploration gradient through later writes.
Runs: K4 W4 S1 lr 5e-5 (compare to C = 2258), n0 job 17641, n1 job 17642. Concurrent: v1 K4 W4 lr 1e-4 n0 (17616).

### v1 K4 W4 S1 lr 1e-4, n0 (job 17616; coordinator's cheap long-horizon variant)
Final (last 20): a0 1162, a1 2807, a2 3372, a3 2717 -> mean 2514 (band 2773-4471): below. @2M 1638, @4M 2553 (in band).
a2 fast (3091 at 2M); a0 collapsed late (2285 at 4M -> 1162). Same signature as C/D: narrow log kappa 12.26 ->
11.44, scalar log sigma -4.42 -> -4.09 (more noise), oos_gain 0.006 -> 0.0000.
VERDICT: no win (one replicate; n1 not run, since the signature repeats across 4 W>1 runs).

### Trust-region overshoot audit (coordinator's TRUST-REGION SOLVE BUG)
write/kl (mean over the 4 agents) max per run: k16_n1 0.0104, k16s4w4 0.0105, k8s4w4_lr2e4 n0 0.0109 / n1 0.0132,
k4w4 0.0167 (6.32-6.37M), k4w4_lr1e4 0.030 (6.85-6.95M: several consecutive writes at ~3x budget in the mean, so one
agent ~0.08-0.1). No 1e5-class blow-up. Recompute error max 5e-3 (lr1e4 at 7.95M), else <=2.4e-5; nothing rejected.
The overshoots sit in the high-lr / W>1 runs late in life, but a0's return in both is not visibly hit at those
steps (lr1e4 a0 ~2100 around 6.9M; its late decline is at 8M). Future versions adopt cleanrl/shared/trust_region.py.
v2 results (final last 20): n0 a0 1994, a1 2687, a2 3343, a3 2895 -> 2730; n1 2523/4138/3721/2900 -> 3320.
Mean of 2 = 3025 vs baseline band 2773-4471 (mean ~3350): inside the band, no win. Paired against C (same
config without the detach, n0 2258), n0 is +470, which is inside the trajectory variance.
Mechanism check: the hypothesis is only partly right. Exploration still drifts toward more noise (n0/n1 narrow
log kappa 11.91/11.45, scalar log sigma -4.36/-4.14 at 8M), so most of the noise drift comes through the later-writes
path (trust region and inputs), not through the graded rollout's immediate reparameterized term. oos_gain still
decays (0.0004/0.0022 at 8M). write/kl max mean 0.0195 (n0, 5.2M): a mild overshoot, the same class as v1.

## Tree summary
No horizon/objective variant beat the baseline distribution. Ranked by mean final over replicates:
v2 K4 W4 detach (2 reps) 3025; v1 K4 W4 lr1e-4 (1 rep) 2514; v1 K4 W4 (1 rep) 2258; v1 K8 S4 W4 lr2e-4 (2245 / ~1000
at 4M); v1 K16 S4 W4 (1440 at 3M, culled); K16 S1 not affordable (6 s/iter, 9.3 GiB).

## v3: horizon on mw_min_v1 (lead-simplify's minimal gradient-input writer)
First draft was built on mw_writer_v7 with the shared solve (tests written, never run); the coordinator redirected
to mw_min_v1 (pop @4M 4453/4852, final n0 5276 / n1 5597 mean of agents), so that draft was replaced unrun.
mw_horizon_v3 = mw_min_v1 + (defaults K=W=S=1 = mw_min_v1's kept-graph meta-step; logged scalars bitwise equal):
- --unroll K: exact gradient through the last K writes (GRU memory + the weight state each write starts from),
  each write recomputed under its rule snapshot (functional_call); writes execute with grad on in both modes so
  the recompute reproduces them (logp error < 1e-4 at meta lr 1e-3 in tests, i.e. snapshots are fresh).
- --outer-window W (mean -A log pi over the chain's W newest rollouts), --meta-stride S, snapshot dedup.
- meta/grad_env_split_cosine: even vs odd envs within an agent (min has iid noise, no antithetic pairs),
  every diagnostic_interval (10) meta-steps; main gradient bitwise unchanged; donated_buffer off under compile.
- mw_min_v1's own solve kept (sqrt rescales + bisection safeguard, fp64 KL): changing it would confound the base.
- Tests tests/test_mw_horizon_v3.py 24/24 (job 17721): mw_min_v1's suite against v3 (minus the votes test, which
  unpacks 6 returns; covered by a bitwise meta_gradient equality test), chain gradient vs plain-autograd reference
  for W=1,2,4 through 4 drifted snapshots, shared-snapshot leaf, env-split vs reference halves, E2E defaults
  bitwise = mw_min_v1, strided/windowed and K=3 E2E recompute-exact, compiled E2E with the diagnostic.
- Arms (meta lr 5e-5, as mw_min_v1): K8 W1 n0 17724, n1 17725; K4 W4 n0 17726, n1 17727 (after 17724).
  Coordination note appended to simplify/NOTES.md (they ablate K: asked them to take other points).
- COMPUTE BUDGET: 17724-17727 (8M) cancelled. Timing (30 iterations, P=4, 3 in flight, incl. compile): wall
  k1 129 s, k4w4 123 s, k8 140 s; SPS/agent 4662 / 4698 / 4094; meta_s 0.32 / 0.29 / 0.50 per iteration; VRAM
  reserved 3.2 / 4.5 / 5.8 GiB. K8 costs ~12% throughput, so arms run 3.5M steps (~15 min, --time-limit 16m):
  K8 n0 17757, n1 17758; K4W4 n0 17759, n1 17760 (after 17757). Compare @1M/2M/3M/3.5M vs mw_min_v1 n0/n1.
- STANDARD RUN changed to P=1 x 8M: P=4 3.5M arms 17757-17760 cancelled (17757 at start). P=1 arms: K8 W1 n0
  17779, n1 17780 (7.5M: K8 adds ~0.05 s/iter at P=1, keeping it <= 15 min); K4 W4 n0 17781 (8M), n1 17782 (after
  17779). Reference: mw_min_v3 P=1 n0 2199/3825/4492/5028/5321 @1/2/4/6/8M, n1 1948/3795/4663; sepclip PPO
  8400-8900. Note lead-simplify's mw_min_v2 also has --unroll K (v13 scheme): coordinate before any further K arms.
### v3 K8 W1 P=1 results
| run | @1M | @2M | @4M | @6M | @7M | final last-20 (steps) |
|---|---|---|---|---|---|---|
| K8 n0 17779 | 2148 | 3696 | 5398 | 6250 | 6575 | 6859 (7.49M) |
| K8 n1 17780 | 1274 | 3228 | 4057 | 4883 | 5131 | 5177 (7.16M; hit the 17 min limit, SPS 7.2k under load) |
| mw_min_v3 P=1 n0 | 2199 | 3825 | 4492 | 5028 | 5287 | 5321 (8M) |
| mw_min_v3 P=1 n1 | 1948 | 3795 | 4663 | 5174 | 5414 | 5781 (8M) |
- Mean @7M: K8 5853 vs K1 5351 (+9%), but the stream spread (n0 - n1 = 1444) is larger than the effect; n1 is behind
  K1 at every checkpoint up to 6M. Not a decided win; needs more streams before any claim.
- K8 sharpens: concentration 44 / 36 at the end vs 31 / 33 for K1.
- meta/grad_env_split_cosine is NEGATIVE (-0.27 / -0.29). Likely an artifact: outer_adv is standardized per agent,
  so the even- and odd-env halves' advantage sums are opposite, and the common score-function component flips
  sign between halves. Read it as relative between arms only, not as an SNR.
- oos_cosine 0.017 / 0.059 vs 0.045 / 0.027; write_cosine 0.45 / 0.55 vs 0.45 / 0.51: no clear change.
- K4 W4 n0 17781 (min base, P=1 8M): 1716/3284/4780/5072/5438 @1/2/4/6/7M, final 5561 vs K1 n0 5321 / n1 5781:
  inside the K1 spread, no win. n1 (17782) cancelled when the base moved to mw_min_v5.
### On the new base mw_min_v5 --adam-features (K1 finals 6927 / 6499)
lead-simplify's v5 already carries `--unroll K` (v13 snapshot scheme, from their v2; never run), so no new file:
K8 n0 17820, n1 17821, K4 n0 17822 (P=1 x 8M, time limit 16 min). Windows are not in v5 and K4W4 showed nothing,
so they are not ported.
- v5 K8 n0 17820 (8M, ~15 min, 13.0k SPS, 12.5 GB VRAM: K8 on v5 is memory-heavy; 17821 OOMed at start beside it):
  1832/3088/4482/5104/5302 @1/2/4/6/7M, final 5015 vs v5 K1 n0/n1 1946/3552/4955/5696/6209 final 6927 and
  2003/4094/5126/5658/6034 final 6499. Behind both K1 streams at every checkpoint, -900 @7M and -1700 final,
  far outside the K1 spread (~430). Concentration 46 vs 50/41. K8 n1 rerun (17852, 7M) cancelled: decided.
  K4 n0 17822 running as the dose point.
- v5 K4 n0 17822 (8M; cancel landed at the very end): 1433/2972/4612 @1/2/4M, final 5703: also behind both K1
  streams (6927/6499). On v5, K>1 hurts, dose-ordered at the end (K1 ~6700 > K4 5703 > K8 5015).
### mw_horizon_v4 = mw_min_v5 + entropy tags (entropy/H in PPO units, entropy/write_dH, entropy/write_raises)
Training bitwise v5 (tests/test_mw_horizon_v4.py 3/3, job 17853: all v5 tags equal at K=1 and K=3).
Arms n0, priority 15 (coordinator): K8 17854 (7M), K4 17855, K1 17856 (8M) -> entropy at matched steps vs PPO.
- 17854/17855 OOMed together (v5 K8 ~12.5 GB + K4 beside it); rerun serialized: K8 17860 (7M), K4 17861 (8M),
  K1 17856 (8M). All three reproduce their untagged runs bitwise in return (K1 = mw_min_v5 n0 6927 exactly).
### Entropy (PPO losses/entropy units, +-0.2M windows) at 1/2/4/6/~8M
| arm | 1M | 2M | 4M | 6M | 8M (K8: 6.8M) | writes raising H | return final |
|---|---|---|---|---|---|---|---|
| K1 17856 | 0.27 | -2.69 | -5.99 | -8.33 | -9.99 | 0 of every 1M bin | 6927 |
| K4 17861 | 0.43 | -2.64 | -6.00 | -8.06 | -9.73 | ~0 (one 1.6% bin) | 5703 |
| K8 17860 | 0.06 | -2.78 | -6.14 | -8.35 | -8.88 | ~0 (1.6% in 0-1M) | 5294 (7M) |
| sepclip PPO | -0.1..-1.1 | -1.6..-2.7 | -3.3..-3.9 | | -4.2..-4.4 | (gradient: 25-45%) | 8400-8900 |
- VERDICT: a longer exact credit horizon (K4, K8; v13-style snapshot recompute) does NOT change the writer's
  entropy trajectory or make it raise entropy: every arm sharpens at the same rate, ~2 nats below PPO by 4M and
  ~5.5 below by 8M, and essentially no write raises entropy. Returns fall with K (6927 > 5703 > 5294).
  So analyst-entropy's fix #1 fails in the form "differentiate through more past writes": the payoff of a
  write's exploration reaches the meta-gradient only through the state/memory it hands on, while the later
  rollouts' data and g (which exploration actually changes) are held fixed. It does not see that payoff.
- CAVEAT (coordinator, from lead-simplify's variance controls 17872-17874): single-run n0 spread on this base may
  exceed 1000, so the return ordering K1 > K4 > K8 is "dose-ordered on one seed", not settled. The monotone dose
  ordering is suggestive; the entropy result (identical trajectories at every K) is the firmer finding.
- JUDGING RULE (PROTOCOL, binding): a claim needs >=3 streams or a single-stream margin >1500. The v5 config over 4
  draws gives 6927/6499/6094/5882 (sd ~460); rounding-level code changes grow chaotically to ~1000 by 8M. Under this
  rule K8 on v5 (5294 at 7M, -1633 vs n0 6927) just clears the single-stream bar, and K4 (5703, -1224) does NOT:
  "K4 hurts" is unsupported, so read it as "not better". The entropy result (K1/K4/K8 trajectories within ~0.3 nats
  at every checkpoint, ~0 raising writes) does not depend on return variance.

## mw_horizon_v5: one-hop exploration credit (E-MAML / DiCE score term), on v4 = mw_min_v5 --adam-features
Mechanism (header of cleanrl/meta_writer/ppo_continuous_action_mw_horizon_v5.py). Write i-2 made actor i-1. Its
rollout gave g_{i-1}, which fed write i-1, scored on rollout i. The added term is
-sum_e stopgrad(R_e) * sum_t log pi_{theta_e(phi)}(a_t), taken over rollout i-1 with write i-2 recomputed under its
snapshot. R_e = -<dL_i/d gbar, g^e - mean(other envs in e's parity half)>/E is env e's first-order influence on L_i
through write i-1's g input and the Adam features computed from it, which become grad leaves. The leave-one-out
baseline keeps the estimator unbiased to first order. Each parity half sums to zero, so the explore split cosine has
no common-mode artifact. The vote is unit(main + coef * explore). Logged: explore/share, explore/main_cosine,
explore/split_cosine, explore/credit_rms_log10, explore/recompute_error_max, plus the entropy tags.
Interface agreed with lead-explore: their exploration head (log sigma in sample(); an AR(1) copula rho) plugs into
MetaWriter.rollout_logp.
PREDICTION (before any run):
- At coef 1 the term dominates the vote. The score is summed over T=1024 steps x 16 envs, and R_e has a large
  action-noise component: share > 0.5 and explore split cosine ~0 (|.| < 0.05), i.e. mostly noise.
- If so, the signal in each vote shrinks. Returns land at or below v5 (the 6927/6499/6094/5882 distribution), the
  entropy trajectory is within ~0.5 nats of v5, and the raise fraction stays ~0.
- What would falsify this: split cosine reliably > 0.1 with share > 0.2, together with slower sharpening.
