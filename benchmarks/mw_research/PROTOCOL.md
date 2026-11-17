# Meta-writer research team protocol (coordinator-owned; leads read, do not edit)

Goal: maximize HalfCheetah-v4 return of an ONLINE meta-learned weight writer (the meta network writes the
actor's weights every rollout; the rule itself meta-learns during the agents' single lifetime). Beat the
baseline, then keep pushing. Meta-learning is the method: never propose falling back to PPO/Adam/backprop
as the inner learner. USER DECISIONS (fixed): stay ONLINE (no multi-lifetime meta-training); the meta network outputs the
weights directly. A simplification lead (mw_min) is auditing every component; expect requests to drop unevidenced pieces.

## Baseline (beat this)
cleanrl/meta_writer/ppo_continuous_action_meta_writer_v13.py, --noise power_spherical, online:
deploy from an untrained checkpoint (benchmarks/mwdiag_v13/make_checkpoints.py -> rule_ps.pt),
4 agents, 16 envs/agent, 8M steps/agent, seed 1, meta lr 5e-5, write_kl 0.01. Runs:
runs/HalfCheetah-v4__mwdiag_v13_online_ps{,_a1,_a2,_a3}__1__*  (agent k = suffix _a<k>; same actor init per k across runs -> compare paired)
last-20-episode returns per agent (a0/a1/a2/a3): 5142 / 4322 / 5053 / 3367, mean 4471
@1M 690/698/1360/743   @2M 1643/1688/2866/1774   @4M 3750/2486/4465/2384
Wall clock: ~6 min per 8M run alone (21k SPS/agent), ~5.7 GB VRAM. A 20M continuation run is mwdiag_v13_online_ps_20m.
Same writer with tangent_gaussian noise: mean 2773. v12 (backprop + Riemannian Adam rule + KL cap, online): 3413.

## VARIANCE WARNING (added after lead-explore's replicate)
The 4 agents in a run share ONE rule, so a run is n=1 meta-trajectory. lead-explore showed power_spherical at the
kappa used has the same angle law as tangent_gaussian (quantiles within 1%); the only difference is the RNG stream.
Reseeding the weight-noise generator alone (mw_explore_v1 --noise-seed 1, job 17486) gave per-agent 3428/3169/3043/1607,
mean 2812 vs the original 4471. Trajectory variance alone is >= +-800-1700 on the run mean.
Therefore: keep --seed 1 (env/actor seeds), but replicate every candidate over >= 2 weight-noise seeds (add a
--noise-seed Arg like mw_explore_v1 if your version lacks it) and compare against the baseline replicates' mean
(currently ~3640 for PS over 2 noise seeds; TG 2773 + replicate pending). A claimed win must hold on every replicate
or be far outside this spread. Report replicate-level numbers. The 'ps beats tg' claim is withdrawn.

### Baseline distribution (v13 PS and TG are one arm: TG replicate confirms no noise-type effect)
Population means (4 agents) at matched steps over 4 trajectories (ps_n0 / ps_n1 / tg_n0 / tg_n1):
  @4M   3271 / 2102 / 2463 / 2745   -> mean ~2645, spread ~+-600
  @4.7M 3489 / 2265 / 2053 / 2585   -> mean ~2600
  final last-20 (8M): 4471 / 2812 / 2773 / (tg_n1 cancelled at 4.7M)  -> mean ~3350
Judge candidates against this distribution (a win = outside the spread on every replicate), never against 4471.
CULLING: do NOT run scripts/autocull.py with the mwdiag_v13_online_ps reference (it is the lucky outlier and its
a0-only plateau rule already killed a valid replicate). Cull by hand on population means after >= 3M, only runs
below the baseline distribution's low end on all replicates.

## TRUST-REGION SOLVE BUG (added; affects EVERY tree's KL cap, inherited from v12)
mw_writer_v6_gradgae_n0 agent a2 (best agent) collapsed in ONE write: written KL 1.06e5 vs budget 0.01. Likely cause
(analyst-v6, probe job 17659 confirming): proposals are 1e4-2.6e9x over budget, so the first sqrt rescale lands near
~3e-8 nats, BELOW the ~1e-7 fp32 floor of the closed-form Beta KL; the corrective rescale then divides by noise and
can push scale toward 1. Same instability shows as recompute errors of 61-338 nats after huge proposals.
CONFIRMED (analyst-v6, bitwise reproduction, job 17685): a2's proposed KL 2.35e8 -> s1 = 6.5e-6 -> true KL ~1e-7, fp32
Beta KL returned -2.3e-8 (noise, +-2e-7 over 16k states) -> correction pushed scale to 0.653 -> written KL 4.2e5,
log-gain +11.2, concentration 10 -> 7.9e4 in ONE write; dead agent = saturated actions (45-67% at bounds), not flipped.
Later negative landed KLs clamped the scale to 1 (writes of 2.6e5, 4.1e6 nats). The population crash at 2.59M = that
agent's proposed KL overflowing to NaN; the other agents were at 3420/3603/3133 (far above baseline). In fp64 the KL
is exactly quadratic in s from 1e-7 to 1e-2 (KL/s^2 const); the explosion at s=1 comes from log-gain proposal entries
O(2-16) (exponential in the gain). The elementwise gradient route amplifies log-gain proposals (rms 5.8-6.6).
Full analysis + scripts: benchmarks/mw_research/analysis_v6/ (REPORT.md).
REQUIRED in every new version (in addition to the below): compute the KL in float64; clamp the corrective factor to
<= 4x; ISOLATE a nonfinite agent (freeze/reset that agent and log it) instead of raising for the whole population.
REQUIRED in every new version: (1) normalize the proposal's global size before measuring KL (e.g. scale the whole
step to a fixed parameter-space RMS -- its raw magnitude is meaningless, 1e3-1e9x over budget); (2) compute the
policy KL in float64; (3) safeguard: after the corrective rescale, if written KL is not within [0.5, 2] x budget
(or nonfinite), bisect on log(scale) until it is; never let a write exceed 2x budget. Test with proposals 1e8x
over budget and at the fp32 floor. Report how often the safeguard fires.

## GPU memory (added): the card hit 30/32 GB and jobs failed at start-up (cusolver OOM). Jobs needing more than ~5 GB
(K>4 unrolls, gradient-input writers ~6.4 GB, P>4) must use --max-parallel-runs 3; check `nvidia-smi` before queueing extras.

## What is known (evidence, not opinion)
- Instability of all pre-v12 versions = unbounded policy change per write (KL per write grew 12x as the policy
  sharpened, then collapse). The differentiable per-write KL cap fixed it. write_kl 0.03 brought collapses back
  (v12); 0.01 is stable. Closed-form Beta KL has a ~1e-7 fp32 floor: test budgets >= 1e-4.
- v13 proposals are 1e3-1e4x over budget (trust_scale ~1e-3): the writer learns only DIRECTION; size is the cap's.
- Meta-gradient is now exact (recompute error ~1e-5) and well conditioned, but the population split-half cosine is
  ~0.00-0.04 with 4 agents: the per-step meta-gradient signal is weak/noisy. Unroll K=4 writes; outer loss -A*logp
  on the newest rollout (short horizon). v12's rule exploited the short horizon by sharpening (gain/bias budget).
- write/head_span_gradient_fraction rose 0.18 -> 0.35 (chance ~3%) with NO gradient input. CORRECTED (lead-explore):
  NOT via the weight-noise ES route -- with noise_init 1e-4 (noise_kl ~1e-6) the fraction climbs the same; it comes
  from the credit summaries + meta-gradient. Default weight noise changes the policy only 0.0007-0.003 nats/state
  (3-14x below one write) early; it grows to ~0.003 by 3M as the policy sharpens. Removing weight noise (1e-4) was
  in range to 3M, then fell below the whole baseline (1552 @4M, final 2437; one stream): weight noise matters
  late in life, by a mechanism other than ES credit (hypothesis: late-life exploration once action noise shrinks).
- Writer direction quality is the bottleneck: in-sample gain 0.14-0.28x a policy-gradient write of equal KL
  (lead-trust); out-of-sample on the next rollout 2-7x worse than the PG write (lead-horizon write/oos_gain).
  Consecutive writes have cosine 0.992-0.999 (a slowly turning drift).
- Writer inputs are near-decorative in v13: all inputs zeroed -> 3047 (in band). The outer Adam on the delta head
  integrates the policy gradient (it IS the inner optimizer); rule transfer gives no faster start (lead-scale).
- GRADIENT AS INPUT (mw_writer_v6, GAE credit): learns ~2x faster early (pop 1773 @1M vs ~900), in-sample gain 0.46,
  write cosine 0.36 (responsive writes). Its failures were NOT sharpening (RETRACTED claim): concentration rose only
  3.7 -> 8.9 before a2 failed; a2 failed in ONE write that broke the trust region (written KL 1.06e5, see TRUST-REGION
  SOLVE BUG); the 6.8e6 concentration was the aftermath at the crash. Short-horizon sharpening is a hypothesis with no
  direct evidence in v6; writer v7's concentration bound is an arm, not the fix.
- 20M baseline peaked at 8M then collapsed (all agents ~12M): caused by bursts of coherent meta-steps (split
  cosine 0.4-0.64 vs normal ~0-0.12) moving the shared rule far; per-write cap cannot see it (lead-trust).
- Exploration (kappa / sigma) rose slightly over the lifetime in both v13 arms.

## Rules (binding)
- All GPU/python ML work through mlq. Runs: `mlq submit --name <run> --priority 10 --max-parallel-runs 4 --cwd "$PWD"
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env CLEANRL_ENV_SPIN=5000 -- .venv/bin/python -u <script> --env-id
  HalfCheetah-v4 --num-agents 4 --num-envs 16 --exp-name <run> --total-timesteps 8000000 --seed 1 --env-threads 4
  --compile --compile-mode reduce-overhead ...` (deploy from your own untrained checkpoint, built by your own
  make_checkpoints script modeled on benchmarks/mwdiag_v13/make_checkpoints.py). Tests: priority 20, e.g.
  `mlq submit --name <x>_tests --priority 20 --max-parallel-runs 6 --cwd "$PWD" --env OMP_NUM_THREADS=1 -- .venv/bin/python -m pytest -q tests/test_<file>.py -p no:cacheprovider`.
  Poll with `mlq show ID` / `mlq logs ID | tail`. Never unpause/pause the queue. Never cancel jobs that aren't yours.
- At most 3 of YOUR runs queued or running at any time (the GPU fits ~4 concurrently, 5 leads share it). Use 8M,
  seed 1, HalfCheetah. A 20M run only to confirm a clear winner. No smoke tests (unit tests are fine).
- Cull your own runs that are clearly behind the baseline at matched steps after >= 3M (scripts/score_runs.py
  <pattern> --env HalfCheetah-v4 --at 1M,2M,3M,4M,6M); exploration-heavy ideas may start slow.
- Files: start from v13 (copy; never edit v13 or any other existing versioned file, never edit other leads' files).
  Yours: cleanrl/meta_writer/ppo_continuous_action_mw_<tree>_v<N>.py, tests/test_mw_<tree>_v<N>.py,
  benchmarks/mw_research/<tree>/ (scratch, checkpoints, analysis). Run names mw_<tree>_v<N>_<variant>.
  New version per algorithm change; header comment (key idea, hypothesis, short). Follow CLAUDE.md conventions.
  Every version needs tests that pin its new mechanism (exactness of recompute vs execute must keep holding).
- No commits, no memories, CUDA only, clean /tmp/pytest-of-$USER after tests, keep /tmp and /dev/shm usage minimal.
- Be context-frugal: tail/grep outputs. You may spawn at most ONE helper subagent at a time (e.g. a red-team
  reviewer after a significant change).
- Keep a running lab notebook at benchmarks/mw_research/<tree>/NOTES.md: each experiment = hypothesis, change,
  job IDs, per-agent results vs baseline, verdict, what it implies. Be honest; one seed, 4 agents.
- Work autonomously through MANY rounds (hypothesize -> implement -> test -> run -> analyze -> iterate). Pursue
  several ideas in your tree, ablate, and compound winners. Don't stop after one result. Aim for large gains.
- Final report to the coordinator (concise): ranked findings with numbers vs baseline, best version + exact
  command, what failed and why, the most promising next steps, and anything other trees should adopt.

## Scale tree closed (final report: benchmarks/mw_research/scale/NOTES.md)
- No win: friction N=20/50, 16 agents, shared init, transfer, slot critic, meta-Adam eps all inside the spread.
- REQUIRED for power_spherical: gamma-slope fix (alpha >= 1e7 -> (x+alpha)/(2 alpha)); CUDA fp32
  _standard_gamma_grad is NaN above ~1.2e8 and kills the run silently (mw_scale_v2+ has it, tested vs fp64 FD).
- Mechanism: population agrees on trunk/reader/weights_in (cos 0.3-0.7) but not on the write head (<=0.06) or the
  noise route (~0). The head W integrates all agents' PGs behind a near-constant memory key = frictionless heavy-ball
  averaged across mismatched weight frames; more agents buy agreement, not return. Applied-write cosine to the PG decays
  to chance (~0.009) by ~2M while the GRU saturates, yet returns keep rising (Fisher-metric alignment unresolved).
- Adopt: write/gradient_cosine + per-component split cosines, --noise-seed, the crash dump (mw_scale_v1+).

## NEW REFERENCE CANDIDATE: mw_min_v1 (simplify tree; cleanrl/meta_writer/ppo_continuous_action_mw_min_v1.py)
v6 gradient-input writer stripped: delta = W m + (G m)*g, m = GRU(trunk(g)), g = GAE PG; fixed TG noise 0.01;
K=1 meta-gradient on the executed write's kept graph, meta-step before the next write; fixed trust solve.
@4M population means 4453 (n0) / 4852 (n1) vs baseline 2645+-600; per-agent 4076-5732. ~640 lines, 3 GB VRAM.
Attribution pending (trust fix vs K=1 ordering vs removals; lead-writer 17681/17682 isolate the fix on v6).
New versions in every tree should start from mw_min_v1 unless the tree's question requires otherwise.

## COMPUTE BUDGET (user, binding): every run <= 15 min wall clock; share compute, be efficient
- Measured: mw_min_v1 P=4 at 3-in-flight ~ 4.5k steps/s per agent -> 8M ~ 30 min (over budget), 4M ~ 15 min.
- Until the P=1 arm reports: P=4 runs stop at --total-timesteps 4000000; compare @1M/2M/4M against mw_min_v1
  n0/n1 (pop means 1790/3175/4453 and 2259/3983/4852). If P=1 matches P=4 per agent-step, P=1 x 8M is standard.
- No 20M runs. Measure the job's wall clock and report it; anything projected over 15 min must be re-scoped
  (fewer agents, fewer steps, cheaper writer) BEFORE submission. Cancel runs that are clearly decided early.
- mw_min_v1 8M finals: n0 agents 5227/5843/5383/4649 (mean ~5275), n1 5146/5345/6571/5325 (~5597).

## Trust attribution (lead-trust, 1-2 streams; suggestive)
- 8-20M late collapse is removed by the EXACT per-write cap (iterated solve lands within 2% + gamma fix): 17658
  mean 4091, worst bin 3257, drawdown 605 vs v13 20M mean 3829, worst 48, drawdown 5249. v13's collapse window
  had 46% of writes at 1.5-2.1x budget. Meta-step trust regions (agreement, relative) add nothing -> dropped.
- cleanrl/shared/trust_region.py exists (12 tests): explore solve, v2 solve, mw_min solve (bitwise pins), fp64
  beta_kl, nonfinite-agent isolation helpers. Use it in new versions.

## STANDARD RUN (from now): P=1 x 8M (mw_min_v3 --num-agents 1), <= 3 in flight (15.05 min at 8.8k SPS)
- P=1 matches the P=4 population per agent-step (n0: 2199/3825/4492/5028/5321 at 1/2/4/6/8M vs P=4 1790/3175/4453/4881/5276).
  Cross-agent vote averaging buys nothing.
- write = g (plain trust-region PG, no meta): 1163/1945 @1M/2M -> the rule adds ~55-65%.
- Rule decomposition: ~50% W.m (cosine ~0 to g, memory term) + ~50% (G.m)*g (cosine 0.26-0.40: preconditioned g).
## THE REAL TARGET: sepclip PPO control at 8M = 8400-8900 (@1M/2M/4M ~2450-2900 / 4630-4770 / 6620-6770).
  mw_min is at ~60% of it. Every claim of progress is measured against this, not only against v13.

## Hand-designed controls (mw_min_v4, P=1 x 8M n0, same trust solve) -- one seed, Adam n1 = 17801
- Adam 1670/2931/4385/5594/6506 (@1/2/4/6/8M), concentration 13; momentum 1320/2427/4023/5010/5544, conc 17.4;
  mw_min 2199/3825/4492/5028/5321, conc 31.6. Adam BEATS the learned rule at 8M (+1200), mw_min leads early (+900 @2M)
  and flattens after ~4M. The learned rule's gradient-orthogonal memory term (W.m) tracks its excess sharpening.
- Design rule (user): no base optimizer / fixed skip. Adam statistics may be writer INPUTS (data); the write is the
  network's own output.

## NEW BASE: mw_min_v5 --adam-features (writer READS Adam m_hat, v_hat, d as data; no base step). P=1 x 8M
- Finals n0/n1 6927/6499 (mean 6713, ~78% of PPO); @2M 3552/4094, @4M 4955/5126; 7.9-9.8 min wall.
- Correction: Adam control n1 = 4943 -> Adam (mean 5725) and mw_min (5551) tie within noise on two streams.
- v5 sharpens MOST (concentration 46-56 @8M) and is still improving at 8M: sharpening per se is not the cap.
- Routes: memory ~0.30, (G m)*g ~0.30, (G2 m)*d ~0.38 of norm; d-route cosine to g 0.07-0.10 (re-weights, not copies).
New versions in every tree start from mw_min_v5 with --adam-features.
- d-only attribution (mw_min_v6 --adam-inputs direction): 6646/6348 (mean 6497 vs v5 6713): the preconditioned
  direction carries ~80-100% of v5's gain; m/v add <= ~200 (inside spread). Simpler equivalent of v5.
- Multi-write v7 M=4 at per-write eps/4: rollout_kl 0.037-0.040 (inner cosine 0.76-0.89, sqrt-KL adds) -> faster
  early, plateaus (5290), concentration 72: per-rollout movement too large. Matched-movement test 17843/17844.
- write-kl 0.02 (M=1, v5): 5664/3923 (mean 4793 vs 6713) -- slower from the start; PPO's 0.017-0.03 is not the right
  reference for a learned direction (~0.2 cosine to g). SNR input: 5922 on n0 (negative). Bracket 0.005: 17857/17858.
- K8 credit on v5 (lead-horizon 17820, n0): 5015 vs 6927 -- recompute-to-newest-rollout K8 loses on the new base.
- Entropy: benchmarks/mw_research/entropy/REPORT.md (writer = long-memory PG integrator; sharpening not harmful).
- Horizon tree final (v5 base, n0, one seed): K1 6927 / K4 5703 / K8 5294 (7M), dose-ordered; entropy identical at
  every K. K-recompute holds later rollouts' data fixed, so exploration payoff is invisible. Next: E-MAML/DiCE
  exploration credit (mw_horizon_v5). K>1 on v5 needs ~12.5 GB VRAM: run one at a time.
- VARIANCE ALERT (lead-simplify, pending 17872-17874): single-run n0 spread may exceed 1000 (v1 P=4 agents spread
  1200-1400 within a run). Single-stream verdicts at margins < ~1500 are UNRESOLVED until the controls report.

## JUDGING RULE (binding from now): >= 3 streams per claim, or a margin > 1500 for single-stream screens
- Runs are bitwise deterministic (v5 n0 rerun = 6927.0), but a 6e-8 first-iteration difference (compiled grad vs
  no-grad rounding in the M=1 IS ratio, 1 +- 3e-6) grows to ~1000 at 8M: the dynamics are chaotic, so any code change
  acts as a new seed. v5 config, 4 draws: 6927 / 6499 / 6094 / 5882 -> mean ~6350, sd ~460.
- UNRESOLVED (single stream or inside the spread): SNR, kl 0.005, M=4 matched, no-memory-route, d-only, K4/K8 on v5,
  attention memory. STANDING: kl 0.02 loses (both streams, -1263/-2576); learned rule > write=g; P=1 = P=4.
- True KL cap (mw_trust_v8, budget as ceiling, raw magnitude kept): every write hits the cap within 10-30 writes and
  never falls back; proposals grow to 10-20x the cap by 8M. The one-step objective always asks for a bigger step, so a
  cap == the fixed-KL write plus a slow start. Return 6372/5717 (unresolved vs v5's spread); entropy loss per KL
  unchanged -> sharpening lives in the write's direction, not its size. Use trust v8's capped_write for hard ceilings.
