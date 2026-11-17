# Inventory of meta_writer v13 / mw_writer_v6 components (simplify tree, mw_min)

Each entry covers what the component does, why it was added, the evidence, and a verdict: KEEP, REMOVE, or TEST
(ablate on mw_min).
Run names are under runs/HalfCheetah-v4__*. Unless marked otherwise, "lead-X" points to benchmarks/mw_research/X/NOTES.md.

Main mechanism finding (lead-writer v1 allablated, lead-scale, lead-horizon): in v13 the learning happens in
the meta-Adam step on the delta head W. With a near-constant memory key m (agent-memory cosine 0.74, step
cosine 0.999), W m behaves like a velocity vector, and Adam integrates the policy gradient into it at an
effective learning rate of about lr * |m|_1 (~700 lr). Zeroing all writer inputs gave 3047, inside the
band, so v13's rule is a learned-nothing integrator. Only the gradient input (v6) has moved the write
toward the data: in-sample gain ratio 0.47 -> 0.90, write cosine 0.36-0.6 instead of 0.99, and 2x faster
early learning.

## A. Lifetime and deployment machinery (multi-lifetime meta-training; dead under the ONLINE decision)

| Component | What / why | Evidence | Verdict |
|---|---|---|---|
| LifetimeSchedule, stagger, lifetime resets, restart/replace_slots, reset_normalizer_rows, milestones | Multi-lifetime meta-training: slots restart at staggered stages so the rule sees every age | Online deployment sets lifetime_steps = total and stagger off, so none of it executes; transfer gives no faster start (lead-scale E1/E3) | REMOVE |
| rule_checkpoint / load_checkpoint / RULE_CONFIG / rule.pt / rule_init.pt saves / make_checkpoints | Deploying a meta-trained rule | An "online" run deploys an untrained checkpoint, which is bitwise a fresh init (same seed order: initial_state uses fork_rng, then MetaWriter). Transfer is not a win | REMOVE (fresh init) |
| trained_horizon, deploy/past_meta_trained_horizon | Warns when deployment outlives meta-training | Meaningless online | REMOVE |
| lifetime_age (writer input, reader token, critic input), AGE_* | Lets one rule and critic serve every lifetime stage | One lifetime: age is a clock shared by every sample in a batch. Zeroing it is part of allablated (in band) | REMOVE |
| chain_start / keep masks / Write.keep | Stops the unroll at lifetime boundaries and warmup | Single lifetime with warmup before the loop leaves nothing to cut | REMOVE |
| per-slot SummaryWriters reused across lifetimes, charts/lifetime_index | Bookkeeping | Kept only as one writer per agent | simplified |

## B. Meta-gradient computation

| Component | What / why | Evidence | Verdict |
|---|---|---|---|
| Snapshot recompute of K=4 writes (rule clone every iteration, functional_call, Write history) | Exact meta-gradient when the meta-step lands a write late | Exact (error <= 1.4e-5, mwdiag_v13_online_ps). Cost: meta_serial 0.31 s of ~0.76 s per iteration (v13), 0.52 s (v6); ~200 MB per snapshot. Argument: for the head, the extra K-1 terms carry the same newest g_t back through older writes' trust scales, so they differ mainly in magnitude, which Adam removes. Memory credit is the only K>1 path, and memory barely moves in v13 | REPLACE in v1: K=1 with the executed write's graph kept and the meta-step BEFORE the next write. Same rule as the write, so it is exact by construction, with no snapshot and no recompute. K=4 = TEST (add back if v1 underperforms) |
| recompute_tolerance drop | Drops agents whose recompute diverges | Baseline: never fires. v6: fires only on the sharpened agent (logp error 0.7-57; that comes from the trust-solve bug in PROTOCOL, not from recompute itself) | REMOVE (no recompute). logp error vs executed is still logged |
| checkpoint_unroll | Memory option for long K | Off everywhere | REMOVE |
| overlap_meta + ThreadPoolExecutor | Overlap meta-step with next rollout | Off; measured no faster (GIL, 8.1k vs 8.1k) | REMOVE |
| AgentVotes per-agent unit normalization | Equal votes across lifetime stages (DiscoRL) | Online it still matters for a different reason: the per-agent grad-norm range is 0.1-0.4 decades in the baseline but 2.6-3.6 decades in v6 once an agent sharpens, so a plain mean would hand the rule to the sharpening agent. Zero extra cost with per-agent graphs | KEEP (reason updated). Plain mean = low-priority TEST |
| meta_max_grad_norm 1.0 clip | Safeguard | The mean of unit vectors has norm <= 1, so the clip can never bind: dead code | REMOVE |
| even/odd split cosine, per-component grad norms | Diagnostics | Cheap; split cosine is the signal behind lead-trust's 20M collapse | KEEP (cheap) |
| Adam betas (0.9, 0.99), lr 5e-5 | | Unchanged (not this tree's question) | KEEP |

## C. Writer inputs and structure

| Component | What / why | Evidence | Verdict |
|---|---|---|---|
| CreditReader: 3-layer gated DeltaNet (fla), packed_segments, 11-feature tokens, rule_credit LOO reward-to-go | Learned credit from the rollout | Allablated (all inputs zeroed) 3047, in band. "Head-span fraction rises without noise" (lead-explore E4) does not show the reader matters: W accumulates g m^T, so PG directions enter W's column span through the meta-gradient alone. Needs the external `fla` dependency | REMOVE. Pooled-MLP reader = TEST only if gradient-only underperforms |
| weights_in (13.6M params) | Writer reads current weights | Decorative (allablated); grad norm 0.0015 | REMOVE |
| noise_in + route_gate (ES route, 13.6M) | Learned noise x fitness estimator | Per-element meta-grad ~2.5e-9, below Adam eps, so it is frozen. eps 1e-16 made it no better (lead-scale E4: split cosine 0). Guided probes neutral (lead-explore E2). CRN pairs neutral to negative (E3) | REMOVE |
| antithetic weight noise | Feeds the ES route | Its only consumer is removed | REMOVE (iid draws) |
| exploration_in, exploration head, control_range, per-row log sigma/log kappa state, exploration share of the cap | Learned per-row weight-noise scale | Under 1% of write KL after 1M (lead-explore E5). Exploration moved only ~0.25 nats over 8M. W>1 runs drift to more noise and plateau (lead-horizon) | REMOVE (fixed noise_init 0.01). Learned exploration = TEST. Weight noise itself: KEEP (noise 1e-4 fell below band late, lead-explore E4) |
| power_spherical + StoredGamma + gamma_slope NaN fix | PS exploration with exact recompute | Same angle law as TG at these kappas (quantiles within 1%). PS vs TG difference is RNG stream only (lead-explore E0/E1, TG replicate). Source of the 1.2e8 gamma-grad NaN crash (lead-scale) | REMOVE (TG) |
| GRU memory + 2-block residual trunk (1024) | Writer state / computation | v13: memory near constant, used as a key. In v6 memory is the only carrier of g into W m. Width sets the head's effective lr (fan-in) | KEEP in v1. Trunk depth 0 and memory-free = TEST |
| gradient input g (v6) through two routes: gradient_in into the trunk, and elementwise (G m) * g | Puts the fresh PG into the write | The only input with signal: 2x faster early, in-sample ratio 0.47-0.9 (mw_writer_v6_gradgae_n0) | KEEP. Routes = TEST (trunk-only vs elementwise-only) |
| g credit: LOO adv (v6 default) vs critic GAE (gradgae) | | Only gradgae has run. GAE reuses the critic that grades, so the LOO credit machinery can go | KEEP GAE |
| zero-init heads (identity write at init) | Safe start | Required by the method | KEEP |
| ablate flags, meta_adam_eps, diagnostic_interval | Experiment options | Experiments done | REMOVE |

## D. Write map and trust region

| Component | What / why | Evidence | Verdict |
|---|---|---|---|
| Per-write policy KL cap (differentiable) + corrective rescale | Bounds each write | Fixed pre-v12 instability; 0.03 brings collapses back, 0.02 more volatile (lead-trust). BUT (PROTOCOL, trust-solve bug) with proposals 1e4-1e9x over budget the rescale divides fp32 KL noise: one v6 write landed at 1.06e5 | KEEP, rebuilt: proposal size normalized to a fixed rms (raw magnitude is meaningless), fp64 KL, bisection safeguard into [0.5, 2] x budget. Fire rate is logged |
| write_kl 0 (measure-only) mode | | Unused | REMOVE |
| Sphere-row / log-gain / bias actor (sepclip SiTUGLU, nGPT) with expmap retraction | Scale-free hidden rows; the scale lives in 12 gains | The host fused kernel implements exactly this actor. lead-trust: the write's KL split is ~60% wide / 20% narrow; a Fisher-whitened geometry ceiling is +13-27%, below noise. With fixed-norm rows, sharpening can only go through gains/biases, which is where v6 sharpened, so the gains are the right place for a bound | KEEP (host kernel). Euclidean actor = TEST (needs a new host kernel; low priority) |
| Meta critic: sepclip nGPT V(s, age), clipped value loss, 10 full-batch epochs | Grades the meta-objective | EV 0.93-0.98 | KEEP without age |

## E. Diagnostics

| Component | Cost | Verdict |
|---|---|---|
| head_span_gradient_fraction (QR of 13262x1024 every 10 iterations, extra PG) | QR on a 13.6M matrix | REMOVE (explained: fills by construction) |
| in_sample_gain_ratio (two probe KLs), oos_gain vs gradient write | Extra probes | REMOVE probes. Keep the cheap cosines: write/gradient_cosine, write/oos_cosine, write/write_cosine |
| memory_agent_cosine, per-row log sigma/kappa | | REMOVE (no state). memory_rms kept |
| policy concentration mean + max agent | Cheap; the sharpening signal | KEEP |

## F. Throughput stack

| Component | Evidence | Verdict |
|---|---|---|
| Pipelined rollout, 2 env groups, fused population actor, split vector norms, RolloutTransfer | env 0.35 s of the 0.76 s iteration is physics plus the actor hidden inside it; shared, tested infra | KEEP |
| Phase-staggered warmup | CLAUDE.md standard; v13 did it in-loop (forced-reset bookkeeping, suppress masks) | KEEP, simplified to the shared run_phase_warmup before the loop |
| torch.compile (actor, writer, critic loss, GAE) | | MEASURE |
| Per-agent writes (P GEMV-sized writer calls) | Needed for per-agent graphs / votes | KEEP |

## G. mw_min_v1 vs mw_writer_v6: each removal and its measured effect

v1 measured as a whole (2 streams): 8M finals 5276 / 5597, @4M 4453 / 4852, against v6 gradgae (n0, one
stream): @1M 1773, @2M ~2100 with a2 collapsed (2.6M, cancelled). Every removal together is at worst neutral. The
reason v1 did not collapse is the trust-solve fix: see the first row. Per-removal attribution:

| Removed / changed from v6 | Arm testing it | Measured effect |
|---|---|---|
| Trust solve: corrective rescale -> normalized proposal + fp64 KL + safeguard | lead-writer v7 fix-only, v6 machinery kept (17745 n0, cut at 2.78M) | THE cause of v6's collapse. v7-fix n0 pop @1M 1599 / @2M 3171 vs mw_min_v1 n0 1790 / 3175; n1 ~1569 @1M vs 2259. So all the other removals together are return-neutral (if anything, slightly faster early) at ~2x the throughput (v7 ~2.6k SPS/agent vs mw_min ~4.5k at 3 in flight) |
| Learned rule vs plain trust-region PG (write = g) | mw_min_v3 --write-rule gradient (17750, P=4, n0, cut at 2.2M) | The learned rule adds ~55-65%: write = g pop 1163 / 1945 @1M / 2M vs 1790 / 3175. KEEP the learned rule |
| K=4 snapshot recompute -> K=1 kept graph, meta-step before write | mw_min_v2 --unroll 4; on v5: lead-horizon 17822 | Not run here; mine (17849) was cancelled as a duplicate of lead-horizon's K4-on-v5. See horizon/NOTES.md |
| 4-agent shared rule -> 1 agent | mw_min_v3 --num-agents 1 (17748/17749) | Neutral per agent-step: P=1 finals 5321 / 5780 vs P=4 pop 5276 / 5597. DROP the population. P=1 x 8M is now the protocol standard |
| Gradient mean only (added SNR of per-env gradients) | mw_min_v7 --gradient-spread on the v5 base (17847, n0 only) | UNRESOLVED: 5922 (n0 only). That is inside the v5-config spread (5543-6927, see the noise floor below) |
| Gradient routes: both -> trunk-only / elementwise-only | mw_min_v1 --gradient-routes | Not run (lower priority than the controls). The decomposition shows both routes carry ~half the norm: memory route cosine ~0 to g, gradient route 0.26-0.40 |
| Reader, weights_in, noise route, age, exploration inputs | in v1 as a whole (allablated v13 3047 also in band) | no loss measured (v1 >> v6) |
| PS + StoredGamma -> TG; antithetic -> iid; learned exploration -> fixed 0.01 | in v1 as a whole | no loss measured; never fired the gamma NaN path |
| LOO rule credit for g -> critic GAE | v6 gradgae already used GAE | no change |
| Critic age input, lifetimes, deploy, overlap, diagnostics | in v1 as a whole | none (dead online) |
| Grad clip 1.0 (dead: mean of unit votes) | in v1 as a whole | none (provably a no-op) |

### Additions since v1 (measured on P=1 x 8M, two noise streams unless noted)
| Change | Arm | Measured effect |
|---|---|---|
| Hand rules at the same trust solve | v4 momentum (n0), adam (n0, n1) | Momentum 5544 (n0). Adam 6506 / 4943, two-stream mean 5725, tied with mw_min's 5551. Neither beats the learned rule reliably |
| Writer reads Adam statistics (m_hat, v_hat, d) as data | v5 --adam-features | Streams 6927 / 6499 / 6094, plus the same config in the v9 script at 5882: mean of 4 is 6350 (sd ~460). Over mw_min (5551, 2 streams) by ~800: likely but marginal. KEEP as the base |
| Only d = m_hat / sqrt(v_hat) | v6 --adam-inputs direction | 6646 / 6348, mean 6497. Indistinguishable from the v5 config: d alone suffices, m and v are unresolved |
| M=4 inner writes per rollout, write_kl/M each | v7 --inner-writes 4 (n0) | 5290. Confounded: rollout_kl 0.04 (4x) because the inner gradients are aligned |
| M=4 at matched movement (rollout_kl 0.01) | v7 --inner-writes 4 --write-kl 0.0025 | 6170 / 5996, mean 6083. UNRESOLVED (inside the spread); no gain, so it is not worth its cost. M = 1 stays |
| Per-rollout budget 0.02 | v7 --write-kl 0.02 | 5664 / 3923, mean 4793. Loss: n1 sits 1600 below the v5-config range |
| Per-rollout budget 0.005 | v7 --write-kl 0.005 | 6106 / 5643, mean 5875. UNRESOLVED vs 0.01 (inside the spread). 0.01 stays |

### Noise floor (variance controls 17872-17874; this changes how every row above is read)
- An exact rerun of v5 n0 is bitwise identical (6927.0): runs are deterministic.
- The SAME config in the v9 script (a fp-rounding-level perturbation; the M=1 IS ratio sits within 7e-6 of 1 in a
  logged compiled run) ends at 5882 on n0, -1045.
- Trajectories are chaotic, and a "stream" pins the outcome only for a bitwise-identical program.
- v5-config outcomes: 6927, 6499, 6094, 5882, and 5543 for v9 pointwise, whose extra route carried < 2% of the
  norm. Mean ~6190, sd ~530.
- This agrees with mw_min_v1's within-run agent spread of 1200-1400.
- RULE from here: a verdict needs >= 3 streams, or a margin > 1500 for a single-stream screen.
- Re-labelled UNRESOLVED: SNR, kl 0.005, M=4 matched, nomem (5498, -1430 on n0 only), and d-only (= v5).
- Still resolved:
  - kl 0.02 is a loss (n1 3923).
  - The learned rule beats write = g (pop @2M 1945 vs 3175 on P=4; the control sits in the baseline band).
  - P=1 = P=4.
