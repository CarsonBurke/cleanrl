# Writer tree lab notebook (mw_writer)

Baseline: v13 power_spherical online, last-20 a0/a1/a2/a3 = 5142 / 4322 / 5053 / 3367 (mean 4471);
@1M 690/698/1360/743, @2M 1643/1688/2866/1774, @4M 3750/2486/4465/2384.

## Analysis of v13 before any run

- Meta-gradient norms at 6M (baseline run): head 0.51, trunk 0.018, reader 0.0034, weights_in 0.0015,
  credit 0.0009, noise_route 9.3e-6. The noise route has ~13.6M parameters, so its per-element gradient is
  ~2.5e-9, below Adam's eps (1e-8): that route is effectively frozen (its Adam step is ~0.25% of lr).
- Mechanism model: with zero-init heads and Adam, the delta head W (13262 x 1024) accumulates
  Adam-normalized outer products g_s m_s^T of the policy gradient (through the trust cap) with the memory.
  The write is delta = W m ~ sum_s g_s <m_s, m>: a linear associative memory of past policy gradients keyed
  by the memory. If m barely changes, the write is an Adam-preconditioned, infinite-momentum integral of
  (one-write-lagged) policy gradients and the inputs only matter as keys. W is shared by the 4 agents, whose
  gradients are near-orthogonal (split cosine ~0), so similar keys mean each agent's write carries the other
  agents' gradient directions as cross-talk. This predicts head_span_gradient_fraction rising (observed).

## Experiments

### v1: input ablations and meta-Adam eps (jobs 17489, 17490)
- Hypothesis A (allablated, all writer inputs zeroed, memory zeroed every write: one constant key shared by
  all agents): if the inputs are decorative it matches v13; if keys separate agents it is worse (cross-talk).
- Hypothesis B (eps12, meta Adam eps 1e-12): un-freezes the ES noise route; tests whether the ES credit
  route helps once it can learn.
- Checkpoint benchmarks/mw_research/writer/checkpoints/v1_ps.pt is bitwise the baseline rule_ps.pt.
- eps12 (17490) cancelled before start to free a slot for v2 (queue congested); deferred.

### v2: row-space credit head (job 17527, mw_writer_v2_rows)
- Change: v1 + RowCredit. Per row, Hebbian candidates z-scored over the agent's 16k steps,
  V[j,k,c] = sum_t p / sqrt(sum_t p^2) / sqrt(K C), p = psi_c(t) u_jk(t) x_j(t); u = (pre, post, product) of
  the row's own unit (logits: y, Beta score, product); x = the row's input (obs, h, d; down columns: d off the
  stage's own direction); psi = (leave-one-out adv, 7 learned reader channels). Coefficients per row kind from
  a zero-init Linear(memory). Rows of a kind share coefficients (permutation-equivariant, tested).
- Red-team review (subagent) before running: fixed unit-rms candidate normalization (amplified noise and the
  LOO-zero-sum scalar candidate into unit-scale garbage) -> z-scores; dropped the constant unit signal
  (identical vector for every row: rank-collapsing pull); down-column vectors h/b -> d off h/b (a pull along
  the stage's own direction is normalized away); credit ablation now also silences psi.
- Hypothesis: fresh per-step credit in row space lets the writer use the consumed rollout's own credit
  (exact REINFORCE candidate for head/gain/bias rows; Hebbian for hidden rows) instead of only the lagged
  integral; diagnostics write/{flat,row}_delta_gradient_cosine and row_delta_fraction show whether it does.

### v3: target-weight output (ready, not yet queued; checkpoint v3_ps.pt)
- Change: v1 + `--output target`: head output = target weights relative to the agent's init (anchor in state);
  write = geodesic toward normalize(anchor + W m), capped. Adam then integrates gradients into a position
  (SGD-like) rather than a velocity (momentum 1).

## Protocol update: variance
A run is n=1 meta-trajectory. Baseline PS replicates: noise seed 0 (v13) 4471, noise seed 1 (mw_explore_v1_ps_n1)
3043/3169/3428/1607 = 2812 (@1M 536/1377/1188/757, @2M 1467/2452/1974/1076); replicate mean ~3640.
All writer versions now have --noise-seed (0 = v13 stream). Every candidate needs >= 2 noise seeds.
- v2 replicate: mw_writer_v2_rows_n1 (job 17533).
- allablated @2M: 1372/1680/1600/1702 (mean 1588) vs baseline seeds 1993 / 1742: inside the spread so far.

### v1 allablated RESULT (job 17489)
- last-20 a0..a3: 2938 / 3232 / 2800 / 3218 = mean 3047. @2M 1588, @4M 1989, @6M 2234 (pop means).
- Baseline distribution (4 trajectories): @4M ~2645 +-600, final ~3350 (2773..4471).
- Verdict: a writer whose every input is zero (one constant key shared by all 4 agents; the write is just
  the Adam-integrated head W m_const + b) finishes inside the baseline distribution (slightly low, and lower
  at 4M: 1989 vs the lowest baseline 2102). Most of v13's learning is the meta-optimizer integrating the
  policy gradient into the head; all inputs together are worth at most a few hundred return, within noise
  (n=1). Writer inputs are close to decorative. Agent cross-talk through a shared key did not hurt much.
- Implication: architecture changes upstream of the head (width, encoders, memory) cannot matter unless
  they give the write information the integrator lacks. Fresh per-rollout credit (v2) and the output
  parameterization (v3) are the levers.

### v2 RESULT (job 17527, cancelled at 1.3M; replicate 17533 cancelled before start)
- Pop @1M: -55 / -73 / -215 / -131 (baseline ~700-1360). write/row_delta_fraction 0.97, row_delta cosine with
  the rollout gradient -0.01, flat cosine 0.06, trust_scale 9e-4. memory_agent_cosine 0.74, step cosine 0.999.
- Verdict: fail, cause diagnosed (culled early despite the 3M rule: negative returns plus diagnosis). The row
  head took the write's whole norm with noise: each coefficient moves ~lr |m|_1 per Adam step regardless of its
  signal, 24 candidates per kind x 9 kinds, one shared trust scale, so noisy hidden-row Hebbian candidates
  (no per-unit credit sign without backprop) outvote the integrator. Memory keys: agents' keys overlap 0.74
  and drift 0.001 per write -> the flat head is nearly a shared constant-key integrator (matches allablated).

### v4: logit-only row head + learned direction share (jobs 17552 n0, 17553 n1)
- Only head rows / log gains / biases get candidates (Beta score x adv = exact REINFORCE there, no backprop),
  4 credit channels; write = (1-a) dir(flat) + a dir(rows), a = sigmoid(mix), init 0.05, size from the cap.
- PS gamma-grad NaN fix (alpha >= 1e7 -> (x + alpha) / (2 alpha)) applied to writer v1-v4 + tests (job 17565).
  v3_target (17542) started before the fix; v4 runs include it.
- lead-trust: v13 write gains only 0.14-0.28x of a PG write's in-sample surrogate at equal KL; consecutive writes
  cosine 0.992-0.999. Same picture as allablated + memory step cosine 0.999 here.

### v4 RESULT (17552, cancelled at 4.1M; n1 replicate cancelled before start in favour of v3_n1)
- Pop @1M 780, @2M 1832, @3M 2087, then decline: last-20 1354/461/1212/1663 (mean 1172) at 4.1M vs baseline
  @4M 2645 +-600. Concentration 8.7 (not sharpening). row_mix stayed 0.0474 = its init.
- Key finding: a scalar parameter cannot meta-learn online here. Adam moves it <= lr per meta-step, 5e-5 x
  ~490 = 0.025 per lifetime. Only outputs with fan-in (sums over ~1024 memory units, each moving lr) move.
  So v4 = baseline + a fixed 5% logit-REINFORCE direction; it did worse (n=1, could be trajectory noise).
- lead-scale: head meta-grad split cosine 0.01-0.06 (upstream features 0.1-0.7); memory_rms saturates
  0.57 -> 0.97; applied write's gradient cosine falls 0.054 -> 0.017 by 2.6M.

### v3 target (17542) interim: pop @2M 2060, @3M 3170, @4M 3290 (baseline @4M 2645 +-600, max 3271). Replicate
  n1 queued (17579).

### v5: v4 with the share read from memory (sigmoid(Linear(memory)), bias -3, zero weight) (17586?)

### v3 target n0 RESULT (17542)
- last-20 3706 / 3118 / 4569 / 3002 = mean 3599. Pop @2M 2060, @4M 3290, @6M 3673.
- vs baseline: @4M above every baseline trajectory (2102..3271); final inside the distribution (2773..4471,
  mean ~3350), below its own noise-seed twin v13 n0 (4471). Ambiguous: faster mid-lifetime, not a clear final win.
  Replicates n1 (17579) and n2 (17590?) queued.

### v3 target n1 RESULT (17579): last-20 719 / 1876 / 3406 / 3498 = 2375 (a0 collapsed 2874 @3M -> 719);
  pop @1M 948, @2M 2341, @3M 2572. Twin baseline n1 = 2812. v3 over 2 seeds: 3599 / 2375 = mean 2987 vs
  baseline ~3350. VERDICT: target output is not a win; faster mid-lifetime on n0 only, late collapses remain.
  (n2 cancelled to free a slot for the coordinator-requested gradient-input arm.)

### v5 share interim (17586, n0): the share DOES learn when read from memory: row_mix 0.047 -> 0.14 @2.5M
  -> 0.49 @3.2M; logit-row cosine with the rollout PG 0.16-0.18 (flat part on logit rows 0.08). But overall
  write gradient cosine -0.01, in-sample gain ratio -0.02, oos_gain -0.001 (gradient write 0.0097),
  write_cosine 0.976. Pop last-20 at 3.3M: 2657/2623/2045/1258 = 2146. Concentration 10.9 (no sharpening).
  Reading: the meta-gradient moves half the write's norm onto 792 of 13262 weights (logit rows) where the
  direction is rollout-aligned, but the whole write gains nothing in or out of sample.

### v6: gradient input arm (coordinator request; jobs 17621 n0, 17624? n1)
- Writer reads g = grad of mean(adv_LOO * log pi) on the consumed rollout (tangent, unit rms, detached) via
  gradient_in (Linear W->d into the trunk) and elementwise: delta = W m + (G m) * g, G zero-init. v13 init
  for every shared parameter (tested). oos/in-sample/write-cosine diagnostics ported from mw_horizon_v1.

### v5 share n0 RESULT (17586): last-20 3225 / 3268 / 4271 / 3405 = 3542; pop @2M 1095, @4M 2630, @6M 3308.
  End: row_mix ~0.5, oos_gain 0.0034 vs gradient write 0.0015, in-sample ratio -0.017. Inside the baseline
  distribution (mean ~3350, twin n0 4471). VERDICT: no win on n0; not replicated (slots to v6).
- v6 variant with the meta critic's GAE credit for the gradient input: mw_writer_v6_gradgae_n0 (17627?).

### v6 gradgae n0 RESULT (17629): FloatingPointError at 2.6M (clean, logged). Pop @1M 1773, @2M 2112 (fastest
  early of any writer arm; baseline @1M ~700-1360). in-sample gain ratio 0.46 (v13 0.14-0.28), write_cosine 0.36
  (v13 0.99): the GAE gradient input gives the best write direction seen.
- CORRECTED cause (analyst-v6, PROTOCOL "TRUST-REGION SOLVE BUG"): NOT sharpening. Concentration rose only
  3.7 -> 8.9 before a2 died in ONE write at written KL 1.06e5 vs budget 0.01; the 6.8e6 was the aftermath. Proposals
  are 1e4-1e9x over budget, the first sqrt rescale lands under the fp32 Beta-KL floor, the correction divides by
  noise. (My earlier sharpening reading was a tidy story from the end state; it was wrong.)
- v6 adv-credit runs (17646/17647) cancelled for v7.

### v7: robust trust-region solve (primary) + logit bound (secondary arm)
- First v7 draft (bound + gain mask, jobs 17654/17656/17657) cancelled before start when the solve bug surfaced.
- v7 = v6 (GAE credit, gradient on all weights) with the PROTOCOL fix: proposal normalized to per-element rms 1e-3
  before the solve, fp64 policy KL, two differentiable sqrt rescales from scale 1, then a detached log-scale
  bisection safeguard whenever written KL is nonfinite or outside [0.5, 2]x budget (logged write/safeguard_fired,
  write/kl_max, write/raw_rms_log10). Exploration moves the fraction scale*1e-3/raw_rms of its step (v6 coupling).
  Proposed-KL diagnostic overflow logs as 1e30 instead of crashing.
- Arms: fix (logit_bound 0) n0 17718, n1 17719; fix + bound 40 n0 17720 (n1 after a slot frees). (17681-3 were
  cancelled before start to add: negative KL counts as a failed measurement; nonfinite-agent isolation (a NaN
  write keeps the agent's state, leaves it out of the meta-gradient, counts write/nonfinite_writes); per-part
  KL shares write/kl_share_{narrow,wide,log_gain,bias,exploration}; write/gradient_cosine every write and
  meta/grad_split_cosine_<component> (mw_scale_v1). Gamma-slope fix was already in from v1.)
  `--no-gradient-gains` (mask the log-gain gradient input) kept as a flag, not run.
- Tests 34/34 (17709): solve at 1e0..1e12x over budget, fp32-floored and nonfinite KL, huge proposal through step
  (direction independent of raw size, written KL in band), zero proposal = identity with finite gradient, bound
  host/device agreement, recompute exactness, NaN-poisoned agent isolated in a deployed run, KL shares.
- Coordinator: v6 confirmed by bitwise reproduction (analysis_v6/REPORT.md): solve gave scale 0.653 instead of
  ~0.003, written KL 4.2e5; healthy v6 agents were ~4500 at 4M (baseline 2645). mw_min_v1 (lead-simplify; v6's
  gradient writer stripped down, K=1, with the trust fix) is at 4453 / 4852 @4M. v7 fix-only is the attribution
  control: does the trust fix alone explain the jump with v13's full machinery? Future writer versions base on
  mw_min_v1.
- Hypothesis: with every write held to budget, v6's early lead carries to 8M; the bound adds little if the solve
  was the whole failure.
- (lead-simplify) In v6_gradgae_n0 the recompute drop fired once a2 went bad (recompute_rejected 0.25, logp error up
  to 57): v13's recompute tolerance silently removed the broken agent from the meta-gradient.

### COMPUTE BUDGET (user): runs <= 15 min. v7 8M runs (17718-20) cancelled by the coordinator. Resubmitted the
  fix-only control at 4M: 17745 (n0), 17746 (n1). Compare @1M/2M/4M with mw_min_v1 n0/n1 pop 1790/3175/4453 and
  2259/3983/4852. The bound arm is deferred (fix-only is the priority).

### v8 (from mw_min_v1): memory arms `--memory gru|none|attention` (user question: why GRU, not attention?)
- gru = mw_min_v1 bitwise (tested). none: m = LayerNorm(trunk(gradient_in g)). attention: 2 pre-norm layers,
  8 heads, d 1024, over the last 64 writes; each token = re-embedded raw g_t + Linear(symlog reward rate, symlog
  its change) + a learned age embedding; m = LN(newest output). Past g are data (K=1 still holds), re-embedded by
  the current rule so they never go stale. Logs memory/attention_entropy_l*, memory/attention_mass_age_*,
  meta/memory_agent_cosine, meta/memory_step_cosine. Tests 21/21 (17735).
- Note (coordinator): mw_min detaches memory between writes, so the GRU only trains one step at a time. The same
  holds for attention's parameters, but attention reads the history directly instead of through a learned state.
- Runs (4M): none_n0 17747; next none_n1, attn_n0, attn_n1 as slots free.

### v7 fix-only RESULT n0 (17745, cancelled at 2.78M for the 15-min budget; v7 runs ~2.6k SPS/agent)
- Pop @1M 1599 (1380/1975/1878/1164), @2M 3171 (2976/3037/3967/2705); last-20 @2.78M 3699/3718/5058/3636 = 4028.
  mw_min_v1 n0 1790/3175. n1 partial (cancelled 17746 at ~960k): ~1569 vs mw_min n1 2259; 2.2M rerun 17764.
- Solve: write/kl 0.0095-0.01, kl_max <= 0.01, safeguard_fired 0, nonfinite 0, recompute err <= 1e-5. The size
  normalization + fp64 KL alone keep every write on budget.
- Direction (0.7M windows): gradient_cosine .28/.23/.18/.19 (holds past 2M); in-sample gain ratio .65/.79/.79/.95
  (~ a PG write; v13 .14-.28); oos_gain .020/.009/.005/.003 > PG write's .015/.0035/.0027/.0011; write_cosine ~.56.
- KL shares: wide .58->.33, narrow .20->.40, log_gain .008->.078, bias ~.002, exploration ~1e-6. Concentration
  4 -> 16 (max agent 19.5): no sharpening. Split cosine head ~.004; reader/credit/trunk .04-.10 late.
- VERDICT (n=1 so far): v6's failure was the trust solve. Fixed, v6 with all of v13's machinery = mw_min_v1 at 2M:
  the machinery is neither worth much nor harmful. Bound arm deferred (no sharpening seen).

### v8 none n0 RESULT (17747, P=4, 4M, 5.1k SPS/agent, ~13 min): pop @1M 1668, @2M 3062, @3M 3962, @4M ~4231
  (1147/1833/1817/1874; 2648/2983/3043/3576; ~3874/4400/4248/4401). GRU (mw_min_v1 n0) 1790/3175/4453.
  The memoryless writer is within ~5% of the GRU: memory contributes little (n=1). TPC arm not built (no divergence).
- STANDARD RUN now P=1 x 8M (compare mw_min_v3_p1 n0/n1: 2199/3825/4492/5143 and 1948/3795/4663 @1/2/4/8M).
  Real target: sepclip PPO 8400-8900 @8M. attn P=4 (17768) cancelled before start; attn_p1 n0/n1 submitted.

### v9 (from mw_min_v5 --adam-features, the new base: P=1 8M 6927/6499; @2M 3552/4094, @4M 4955/5126)
- v8's memory arms ported: `--memory gru|none|attention`. gru = mw_min_v5 bitwise (tested). Attention tokens hold
  each write's raw (g, m_hat, v_hat, d) as data, re-embedded by the current rule (embedding = gradient_in + the
  three adam *_in + trunk), plus reward-rate stats and a learned age embedding. none/attention need unroll 1.
- v8 P=1 runs (17771/17772/17796) cancelled before start in favour of v9 on the new base.
- Tests 9/9 (17831): gru bitwise v5, memoryless independence from state, token shift/stats, empty-slot masking,
  identity at init + every module gets meta-gradient, compiled e2e for none and attention (logp_error < 1e-4).
- Runs (P=1, 8M): attn n0 17833, attn n1 17834, none n0 17835 (none n1 next).
- attn n0 RESULT (17833, ~8 min wall): last-20 6534; @1/2/4/6M 1694/3130/5039/5926. mw_min_v5 n0/n1/n2: 6927/6499/6094
  (@2M 3552/4094/2516, @4M 4955/5126/4266). Inside the base distribution.
  Attention is UNIFORM: entropy 4.14 nats in both layers from 2M on vs log(64) = 4.16; mass by age = bucket size /64
  (age 0: 0.015 = 1/64; ages 32-63: 0.52 = 32/64). It learned no selectivity: m is a mean over the last 64 writes'
  embeddings, memory_step_cosine 0.99 (near-constant key, like the saturated GRU). Routes ~.34 memory / .28 g / .37 d.
- JUDGING RULE (binding): a claim needs >= 3 streams or a > 1500 margin on one. v5 base over 4 draws:
  6927/6499/6094/5882 (sd ~460). attn n0 6534 is unresolved; attn n2 queued (17836+), none n1/n2 after.
- attn n1 (17834): 5875 (@1/2/4/6M 2041/3797/5005/5613). none n0 (17835): 6812 (1349/2812/5270/6254).
  So far attn 6534/5875, none 6812 vs base 6927/6499/6094/5882: all inside. attn n2 17883, none n1/n2 queued.
