# Streaming RTU design (queue step C1), 2026-11-01

**Corrections from the primary-source audit, `docs/stream-ac-reference-audit-20261101.md` section 8; they override the text below:** Elsayed v2 is now in the reading list. sqrt(1-r^2) and the nonlinearity are in the Memorax candidate code, so paper and code conflict. "192" most likely means 192 complex units. Elsayed v2's code treats truncation as done without bootstrap and adds a time feature that we omit; it also resets the reward trace on termination or truncation. S1 against S2 tests credit, not memory, because S2 carries h. Farr's HalfCheetah P mask keeps some velocities, so "about 2000" is not a like-for-like target.

Design only. No code, jobs or training came from this document. Every cost marked "estimate" is arithmetic, not a measurement.

## Verdict

**Streaming is not justified as the next step for benchmark score. I recommend not submitting C2 yet.** If you want it run anyway, the design below is ready to implement and answers a narrower question: does exact RTRL credit help a true streaming learner where memory can pay, and at what cost?

1. **Its only motivation is unresolved.** The audit's reason to expect streaming to help is the A-to-B gap change of 1100-1700 points. That exceeds one same-config drift of 469, which is no threshold, and no noise level has been established for one seed: the H against B gap in `benchmarks/tpc_rtrl_v1/results.md` is itself unexplained and sets no floor. It also carries batch size, step count and Adam travel together.
2. **The audit's preconditions are mostly open.** Audit items 1, 3 and 4 have not been run. Item 2 asks for seeds, which are now excluded, so that gap stays unresolved. This design accepts item 5 and logs item 6.
3. **The paper does not predict a score gain.** Farr et al. state no claim of state-of-the-art performance and warn that batched methods may stay more sample-efficient. On masked HalfCheetah, Figure 3 ties PPO-RTU and stream AC near 2000 at 2M, and stream AC trails on the position-masked task.
4. **Our batched arms already beat that level.** At 2M they score 3058-3393 masked (`rtu_rtrl_v1_maskp_*`, `rtu_rtrl_v2_maskp_off`) and 4282-5147 unmasked (`rtuaudit_A`/`B`). The stacks and seed counts differ, so this only says what to expect.
5. **Memory has not paid here under any rule.** Masked `rtrl`, `onestep` and `off` all finish at 4719-4738 in regime A, while one explicit position difference reaches 6979. Streaming does not address that, though regime A is the only one tried.

Run first, at seed 1: masked regime B (arm P1 below), which closes audit item 4 using existing code.

## Sources

| Source | Used for |
|---|---|
| Farr et al., arXiv 2605.24709v2 (read in full) | Eq. 1-16, Algorithm 2, Table 4, Figure 3 |
| Elsayed et al., arXiv 2410.14606v2 | ObGD Eq. 1-3, Algorithms 3, 5, 7 |
| Elsayed et al., v3 | Reset statement only |

- **Farr does not define ObGD.** It defers to Elsayed et al., and the reading list has no copy of that paper.
- **I read Elsayed through a summarizing web fetch,** not verbatim. Algorithm 3 agrees with `cleanrl/plasticity/reference/lit_streaming_optimizers.md`, lines 226-232. Check it against the PDF before implementing.
- **Use v2, not v3.** v3 replaces ObGD with a StreamingOptimizer, and Farr's kappa values belong to ObGD.

## Update equations

This is stream AC(lambda)-RTU, one environment, one network pair, no replay and no epochs. It has no PPO objective, clipping or Adam. Notation: pi network parameters theta, value network parameters w, each with its own RTU state h and sensitivity S.

For each network at step t:

```
x_t = encoder(o_t)                                  Farr Sec. 3
h_t = Lambda h_{t-1} + W x_t                        Farr Eq. 5
S_t = J_t S_{t-1} + I_t(psi_t), J_t = Lambda        Farr Eq. 4, 6; stale form Eq. 7
```

Sample `A_t ~ pi(.|h_t)`, step the environment, then:

```
h'_{t+1} = Lambda h_t + W encoder(o_{t+1})          under w_t, not committed; see below
delta_t  = R_{t+1} + gamma (1 - term) v(h'_{t+1}) - v(h_t)      Elsayed Alg. 7
g_v      = grad v(h_t)
g_pi     = grad [log pi(A_t|h_t) + tau sign(delta_t) H(pi|h_t)] Farr Alg. 2
g(psi)   = (d out / d h_t) S_t                      Farr Sec. 3, RTRL credit
g(enc)   = backprop through head, one RTU step, encoder         Farr Sec. 3, no history
z        = gamma lambda z + g                       Farr Eq. 2
delta_bar = max(|delta_t|, 1)
M        = alpha kappa delta_bar ||z||_1            Elsayed Alg. 3
alpha_t  = alpha / max(M, 1)
params   = params + alpha_t delta_t z               Farr Eq. 3 with Alg. 3's step
```

The two networks share delta but keep separate z, M and alpha_t. Values come from Table 4: alpha 1, kappa_pi 1.5, kappa_v 1.0, lambda 0.8, gamma 0.99, tau 0.01.

**Step-size bound, derived from Alg. 3.** The L1 step is `alpha_t |delta| ||z||_1`.
- If M >= 1, this equals `|delta| / (kappa delta_bar)`.
- If M < 1, it equals `M |delta| / (kappa delta_bar)`.
- Both are at most 1/kappa, so **`||delta params||_1 <= 1/kappa` on every step**: 0.67 for pi and 1.0 for v.

**Staleness bound.** Taking `eta G = 1/kappa` in Farr's A2, Eq. 11 gives `E <= rho L_I / (kappa (1-rho)^2)`. With rho near 0.999 from the initialization, the factor `(1-rho)^-2` is about 1e6, so the bound is vacuous and staleness must be measured (Sec. 4.4 metric). Eq. 11 also covers psi only: encoder drift enters through x_t and sits outside A3.

**Assumptions the optimizer does not guarantee.**
- Elsayed Eq. 3 requires kappa > 1 and each entry of `|gamma grad v(x') - grad v(x)|` to be at most 1. Table 4's kappa_v = 1.0 sits on the boundary, and the entry bound is assumed, not checked. Log it.
- Eq. 3 is derived for TD. Using it on the policy trace follows the algorithm, not the proof.
- One global alpha_t means slow units can throttle the whole network: under Eq. 5, `|S_W|` can reach about `|x| / (1-r)`, which inflates `||z||_1`. Log each block's share of `||z||_1`.

**Choices where the paper is silent, or that differ from it.**

| Item | Choice | Reason |
|---|---|---|
| `v(S_{t+1})` state | Uncommitted peek from h_t under w_t | Alg. 2 does not say; this is the one-step value consistent with delta at w_t |
| Recurrence | Literal Eq. 5: no `sqrt(1-r^2)`, no L2 normalization | These are the audit's undocumented deviations in v1-v3 |
| Policy and trunk | Table 4 stack: tanh, LayerNorm, separate networks, state-independent Gaussian, clipped actions, 90% sparse init | kappa and alpha are only calibrated there; Beta and SiTU do not transfer on evidence |
| Taylor correction, Eq. 13-16 | Off | Second-order extra; Farr's KMemoryChain shows a benefit only at K=16 |
| Units | 32 complex, input 16, not 192 and 64 | Cost, and it matches v4; does Farr's 192 mean real or complex? Not stated |
| Encoder credit | One-step, accepted | It is Farr's method (audit item 5) |

## State, trace and reset contract

The update for step t runs first, using that step's delta and gradient. Clearing happens afterwards.

| Event at t+1 | Bootstrap | delta | Then clear z, h, S |
|---|---|---|---|
| Neither | `o_{t+1}` | Bootstraps | No |
| Termination | None | `R - v(h_t)` | Yes |
| Truncation | True final observation (`transition_obs`), peek from h_t | Bootstraps | Yes |

- **Truncation is not specified by Farr or by Elsayed v2.** Read literally, Alg. 2 resets only on termination. HalfCheetah only truncates, so that reading would never reset and would carry credit and state across autoreset. Elsayed v3 says trace memories reset whenever the environment signals a reset; v1-v3 also clear there. Credit stops at the boundary, while delta still bootstraps, matching v4's GAE.
- **Parameters, optimizer settings and normalizer statistics survive resets.** First step after a reset has `h_{t-1} = 0` and `S_{t-1} = 0`.
- **Normalizers** are `VectorObsNorm` and `VectorRewardNorm` with `num_envs=1`, passing `terms` as v4 does. Two deviations from Elsayed follow, recorded rather than fixed: outputs clip at 10, and the reward trace does not reset on truncation (v3 says it resets at boundaries, v2 only on terminal).
- **No phase warmup, staggered starts, rollout buffer or stored traces.** With one stream, `staggered_envs`, `ppo_loop`, `RolloutTransfer`, `make_host_mirror` and the Beta sampler do not apply. The mirror re-marshals weights per refresh, which would now be every step. This is a stated exception to the repo's shared standards.

## Compute budget

900 s for 8M steps allows **112 us per environment step, physics included**.

| Path | Basis | Cost per step | Reach in 900 s |
|---|---|---|---|
| GPU, one update per step | Measured 1.05-1.83 ms per optimizer step at batch 4096 (audit cost table, 15997-16000, under other load) | 1.05-1.83 ms plus env | At most 0.49-0.86M |
| GPU, transfer floor alone | 200-400 us device round trip (`docs/mujoco-throughput.md`) | 200-400 us | At most 2.25-4.5M with free updates |
| Host, NumPy | Estimate: about 16k parameters, a few hundred ufuncs at about 0.5 us each, plus physics | About 200-300 us | About 3-4.5M |
| Host, native kernel | Estimate: 150-200k FP32 ops | Unknown; 8M needs all-in 112 us | Possible, unproven |

Batch-1 GPU cost is not measured, so the first row is indicative. It clearly rules out 8M.

**Decision: move the update to the host and budget 2M steps,** which is Farr's masked MuJoCo budget and allows 450 us per step. A run that hits the limit reports its reached step and is compared at matched steps only.

**Must be measured**, from the first arm's `PhaseTimer` (`env`, `forward`, `credit`, `optimizer`, totals per log interval) with one physics thread: single-env physics cost and whole-step cost at 32 units. 192 units with input 64 has 24x the W trace entries (6x at input 16), so it is not run unless the 32-unit cost leaves room.

**Compute growth.** One job takes one core and no GPU work, so its footprint falls. Per environment step it is about 16x slower at the 2M budget than a standard 8M run's 28 us. Whether that counts as notable growth is your decision, below.

## File and flags

`cleanrl/ppo_continuous_action_rtu_stream_ac_v1.py`, replacing the queue's provisional name. It has no SepClip and no PPO objective, so those words would mislead; the prefix is repo convention, and the header states it is not PPO. Tests go in `tests/test_rtu_stream_ac_v1.py`.

Flags: `--env-id`, `--seed`, `--total-timesteps 2000000`, `--history {rtrl,onestep,off}`, `--mask-velocities`, `--recurrent-heads {both,critic,actor}`, `--rtu-units 32`, `--rtu-input-dim 16`, `--trace-lambda 0.8`, `--gamma 0.99`, `--alpha-pi 1`, `--alpha-v 1`, `--kappa-pi 1.5`, `--kappa-v 1.0`, `--ent-coef 0.01`, `--staleness-interval-steps 262144`.

Dropped from the queue's plan:
- `--num-envs`: fixed at 1. Sixteen synchronized streams is a different algorithm, and it changes what the ObGD bound means.
- `--update-mode`, `--optimizer` and `--traces`: an `adam` or `rollout` mode would be a second algorithm inside the file, so PPO comparators stay in v4.

## Arms and matched control

All arms use `mlq --time-limit 15m`, seed 1. Start with `--max-parallel-runs 1`, as a novel method. Run `scripts/autocull.py --enforce health` only: reference culling starts near 3M and these stop at 2M.

| Arm | Flags | Role |
|---|---|---|
| S1 | `--history rtrl --mask-velocities` | Primary |
| S2 | `--history onestep --mask-velocities` | **Matched control.** Same file, stack, stream, optimizer and init; only the S recursion differs (`S_t = I_t`), as in Farr Sec. 4.1 |
| S3 | `--history rtrl` | Unmasked, against `rtuaudit_B_off` and `rtuaudit_B_rtu` at matched steps; no rerun |
| P1 | v4 `--mask-velocities --num-minibatches 4 --history rtrl --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2 --learning-rate 0.0024` | Batched masked reference and audit item 4 |

S1 against S2 is the only clean comparison. S1 against P1 changes the update rule, the stack and the policy family together, so it is a package comparison and cannot be attributed to streaming.

`--recurrent-heads critic` is a second stage. B `critic`'s lead (1158 last-20, 120 at 7.8M) is unresolved, so it earns no first slot.

**Gradient agreement (audit item 6).** Every 262k steps, log the cosine between `delta z` updates at lag 64, well past the trace's memory of about `1/(1 - 0.792) = 4.8` steps. One stream has no independent env halves, so this is not the audit's measure. It is reported and supports no denoising claim.

Also logged: `||z||_1` by block, M, alpha_t, the fraction of steps with M > 1, `||delta params||_1`, Sec. 4.4 staleness for a replayed episode, median memory.

## Contract tests before any submission

Run through `mlq`, FP64 where they compare derivatives.

1. **Algorithm order:** a hand-computed two-step episode matches Alg. 2 exactly.
2. **ObGD:** both branches of `min(alpha/M, alpha)`, L1 not L2, and the 1/kappa bound on random inputs.
3. **Eligibility trace:** Eq. 2 against hand values; `lambda=0` reduces to one-step; small-alpha total update on a linear value matches the offline lambda-return.
4. **RTRL:** nu, omega and complex W sensitivities against finite differences through time on Eq. 5, across steps and with frozen parameters.
5. **Recurrent credit:** `(d out/d h) S` equals the full-history gradient at frozen parameters, per block.
6. **Encoder credit:** equals the one-step formula, and its known difference from the full derivative is reported, not hidden.
7. **Resets:** each table row, order (update before clear), truncation uses the final observation rather than the autoreset one, no bootstrap at termination, first post-reset step starts from zero.
8. **Peek:** does not change h, S or z and uses w_t.
9. **Control:** S1 and S2 share init and action stream until the first differing update, and `onestep` gives `S_t = I_t`.
10. **Entropy sign:** `sign(delta)` enters only the policy trace.
11. **Staleness metric:** zero at frozen psi, and Eq. 7 equals Eq. 8 there.
12. **Masking:** matches v4's `VelocityMask`, including across resets.

## Judging on one seed

No noise floor is established. The sampled-gradient-equal pair (H and B) differs by 366 at 1M, 343 at 2M, 980 at 4M, 1623 at 6M and 2351 at 8M, and that gap may be numerical chaos or a PC-path difference, so it calibrates nothing. The audit's same-config 469 is one other draw.

**Rule set before running:** at 2M or earlier, a gap counts only if it is at least 1000 and holds at 1M, 1.5M and 2M. At 8M, the threshold is 2000-2400. These numbers are a provisional conservative choice, not a measured floor, and revisit once H against B is explained.

**One seed can resolve:**
- Whether an arm learns at all, or collapses.
- A large persistent deficit, such as S3 well below the 4282-5147 unmasked batched range at 2M.
- Cost, contract passes, and whether the logged bound and staleness behave as derived. None of these depend on return.

**One seed cannot resolve:**
- S1 against S2 under the rule above. On Farr's scale of about 2000, the whole signal may fit inside it.
- Parity between streaming and batched PPO, or a small win either way.
- Why any gap exists, or the A-to-B effect.
- Whether streaming denoises.
- Anything about Hopper or Walker2d.

Outcomes: if S1 clearly beats S2, memory credit under streaming merits follow-up. If they are within that provisional threshold, report unresolved, not "no effect". If S3 clearly trails batched arms, streaming is not a route to score on this stack, and that does not condemn the idea elsewhere. Nothing is promoted on these runs alone.

## Dependencies and open decisions

Dependencies:
- A9 and B4 are done; B found no recurrence bug to fix first.
- Elsayed v2 must be checked verbatim, and adding it to the reading list is that repo's own step.

Open decisions, with the default I would take:

1. **Submit C2 at all?** Default: no; run P1 first, then decide.
2. **Host learner.** Repo rules say never CPU, and you allowed the host for this. Default: host, single core, for this file only.
3. **2M instead of 8M.** Default: 2M. Results then cannot be read against 8M scores except at matched steps.
4. **Per-sample cost.** About 16x per step at the budget. Default: accept, since the job's footprint falls.
5. **NumPy or native kernel.** Default: NumPy first. A kernel means editing shared `host_kernel.c`, justified only if S1 earns follow-up.
6. **Paper stack or SepClip stack.** Default: paper stack. A later Beta and SiTU version would need its own ObGD derivation and its own kappa.

## CPU contract

Submit P1 and any C2 arm with the caps in the CPU contract section of `docs/research-queue-20261101.md`. A NumPy host update must stay single-threaded: without `OMP_NUM_THREADS=1`, NumPy's OpenBLAS starts 24 tasks at import.
