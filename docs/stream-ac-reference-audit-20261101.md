# Stream AC reference audit, 2026-11-01

Compares `cleanrl/ppo_continuous_action_rtu_stream_ac_v1.py` ("ours") with the primary sources.

Labels:
- **[code]**: read directly in source at the named commit.
- **[paper]**: stated in the paper's text or tables.
- **[fig]**: read by eye from a figure, so approximate.
- **[measured]**: from our TensorBoard runs or benchmark logs, usually one seed.
- **[inferred]**: reasoning, not observed.

Short paths:
- `SD` = `~/Documents/repositories/streaming-drl`
- `MX` = `~/Documents/repositories/memorax`
- `RL` = `~/Documents/repositories/reading-list/markdown`
- `OURS` = `cleanrl/ppo_continuous_action_rtu_stream_ac_v1.py`

No training was run for this audit. Two reference-trainer probes (mlq 16210, 16211) were submitted by mistake, since they would have been training. They were cancelled before start and produced no data.

## 1. Provenance

### Elsayed, streaming-drl

arXiv 2410.14606 history: v1 2024-10-18, v2 2024-12-06, v3 2026-09-21 [arXiv page]. The repo has no tags.

| Version | Code | Why it maps | Confidence |
|---|---|---|---|
| v2 | `origin/2024`, tip `407dca7` (2025-03-01, MinAtar HP change only). `optim.py` last changed in `40bd4a6` (2024-11-10), before v2 | Content matches v2 F.4: ObGD, kappa 3/2, sparsity .9, 128x128, lambda .8, time observation | Inferred from content; no commit names a paper version |
| v3 | `origin/2026`: `b676826` (2026-09-21), HEAD `9326fc3` adds `assets/paper.pdf` | Same date as v3; code matches the PDF's Appendix E | Inferred; PDF not byte-compared with arXiv v3 |

ObGD and StreamingOptimizer differ in code:

- **v2 `optim.py` l3-31:** one scalar step per update. `dot = max(|delta|,1) * ||z||_1 * lr * kappa` (l16-19), `step = lr/dot` if `dot > 1` (l20-23). `AdaptiveObGD` (l33-68) exists but is not imported (`stream_ac_continuous.py` l8).
- **v3 `optimizer.py` l3-37:** per-element. `max_v = max(beta*max_v, |delta*e|)` (l34), `p += lr*delta*e/(max_v+eps)` (l35), defaults `lr 1e-4, beta .99995` (l4). Reset zeros `e` only (l36-37), so `max_v` persists across episodes.
- **v3 defaults, `stream_ac_continuous.py`:** hidden 128, lr 1e-4/2e-4 (l55), `sparse_init` (l60), sparsity .95, 5M steps (l150).

### Farr, Memorax

Candidate: `main` `94dd21db` (2026-05-18). `origin/development` `e5b04d86` is its ancestor, and tag `v1.0.0` = `076afb3e`. **The exact commit, branch and config behind Farr's RTU results cannot be established:**

- The paper links only the repo (`paper.md` l1306).
- No commit message mentions the paper.
- No experiment configs exist in the tree.
- No file in `examples/` at HEAD matches `RTU` or `RTRL(`. An AC(lambda)+RTRL MinAtar example was added in `7fdbe288` and is gone at HEAD.
- The paper's Taylor correction has no match at HEAD or in commit messages (`git grep -i taylor`), so HEAD cannot be the whole experiment harness [inferred].
- `tanh` became the RTU default on 2026-04-14 (`6c24fca0`, `d7abaf4e`); it was ReLU before. Which applied depends on the unknown commit, although Appendix A states tanh for the MLP on Masked MuJoCo.

Every Memorax row below therefore means "closest candidate, `94dd21db`", not "what Farr ran".

Which baseline each comparison uses:
- v2 for the ObGD stack and Farr parity.
- v3 for current reference defaults only.
- Farr paper and tables for the RTU stack.
- Memorax `94dd21db` for code behaviour, as a candidate.

## 2. Recurrent memory

Elsayed has no recurrent state in either version; only eligibility traces and normalizer or optimizer statistics persist [code]. The recurrent reference is therefore Farr and Memorax alone.

### 2.1 What is retained

| Quantity | Memorax candidate [code] | Ours [code] | Difference |
|---|---|---|---|
| h across updates | Committed carry retained, never recomputed under new parameters (`stream_ac.py` l225-231) | Same (OURS l198-199) | None |
| S across updates | Retained, stale by construction (`rnn.py` l117-119, `rtu.py` l177-182) | Same (l190-197) | None. Farr's Taylor correction is absent from both |
| Chunks | None: one-step stream | None | None |
| z | `gamma*lambda*not_done*z + g` (`stream_ac.py` l307-313) | Same recursion (`obgd_step` l80-87) | None |
| Episode boundary | h and S zeroed on `done`, including time limit (`rnn.py` l110-115, `environments/brax.py` EpisodeWrapper); z zeroed | h, S, z zeroed on done, including truncation (l227-230, l293-295) | None. Paper Alg. 2 says "terminated" only (`paper.md` l970) |
| Next-state value | No commit, carry stop-gradient (`stream_ac.py` l261-268) | `peek`, no commit (l173-179) | Same idea |
| Truncated value | `(1-next_done)`: not bootstrapped (l273) | Bootstrapped from pre-clear h (l281) | Intended, non-memory |
| Persistent across episodes | Normalizers only (plus unused adaptive `v`) | Normalizers only | Nothing recurrent survives an episode in either |

### 2.2 Timescales: init, parameterization, credit

| | Memorax [code] | Ours [code] |
|---|---|---|
| Decay | `r = exp(-exp(nu_log))` (`rtu.py` l77) | Same (l154-156) |
| Phase | `theta = exp(theta_log)` (l78) | `omega = exp(omega_log)` (l155) |
| Init | r^2 ~ U(0,1), theta ~ U(0,6.28) (l17-24) | r^2 ~ U(1e-4,.998), omega ~ 2pi U(1e-4,1) (l113-114) |
| Credit | Yes, via S (l153-172), including d(norm)/d(nu) | Yes, via S (l192-195, l214-215) |
| Units | `hidden_dim` 192 complex, 384 real outputs (l103, Appendix A) if the paper's 192 maps to `hidden_dim` [inferred] | 32 complex, 64 real outputs (Args) |
| Input | Dense lecun_normal B, not configurable (l65-74), scaled by sqrt(1-r^2) (l81, l99-100) | Sparse W, `int(.9*16)` zeros per unit, so 2 of 16 inputs, unscaled (l74, l117-118) |
| Feature dim | Unstated for Masked MuJoCo; 64 for KMemoryChain (Table 5) | 16 |
| Recurrence | `tanh(lambda h + norm B x)` (l99-102), S multiplied by tanh' (l182) | Linear `lambda h + W x` (l186-199), matching Eq. 5 as written |

The init distribution is effectively the same. With tau = 1/nu and r^2 uniform, P(tau > T) = 1 - exp(-2/T), and the quantiles are p10 .87, p50 2.89, p90 19.0. Our r^2 cap only limits tau to 999. **The material difference is the number of draws, not the distribution** [derived from code]:

| Expected units | 32 units | 192 units |
|---|---|---|
| tau > 10 | 5.8 | 34.8 |
| tau > 50 | 1.3 | 7.5 |
| tau > 100 | .6 | 3.8 |

Realized at seed 1 [measured, job 16205]:
- Actor tau: p10 .91, p50 2.69, p90 10.36, max 37.5.
- Critic tau: p10 .72, p50 2.64, p90 10.07, max 20.1.
- No unit has tau >= 64 in either network.

Consequences of the form difference [inferred, except where marked]:

- **Retention per step.** Ours is exactly r. Memorax is r times tanh'(pre), so it is at most r and state-dependent. Nominal tau overstates Memorax retention under saturation.
- **Input scale.** At tau = 50, r = .980 and Memorax scales input by .199 while ours scales by 1. Under white input, Memorax's stationary variance is equal across r before tanh; ours grows as 1/(1-r^2).
- **The predicted slow-unit dominance is not visible in ours** [measured at 500k, one policy]. rms|h| by tau bin [0,2), [2,8), [8,64) is .219, .337, .345 for the actor and .293, .318, .200 for the critic. The head-weighted contribution `|h|*col` is .248, .458, .459 for the actor. Eq. 5 is not shown to be harmful or harmless.

### 2.3 Learned timescales

- **Ours [measured]:** they do not move.
  - 500k steps: max |drift nu_log| .0102 actor, .0239 critic.
  - Quantiles unchanged (final actor p50 2.68, max 37.2).
  - Sampled |d nu_log| per update is about 2-7e-7, with net-drift coherence below .05.
  - `median_memory_pi` stays 2.62 through the masked runs.
- **Reference:** unknown. Memorax logs only means and extremes (`rtu.py` l90-97). The paper reports no learned tau or r distribution for any task. Whether timescales move in the reference is unestablished, so ours cannot be called a defect yet. Both use the same parameterization and credit path, which is not evidence of matching movement.

The practical reading for ours is that the RTU acts as a near-fixed bank of timescales set by seed and unit count [inferred from measured drift, at this budget].

### 2.4 Useful information retention: what the reference shows

| Experiment | Algorithm and budget | Measure | Result | Shows |
|---|---|---|---|---|
| MemoryChain L=2..128 (Sec. 4.1) | QRC(lambda), not stream AC; discrete | Return vs L, with FFN and TBPTT(1) controls | RTU-RTRL near 1.0 to L about 32, about .85 at 48, about .15 at 64 [fig 1b]; TBPTT(1) collapses past 16 [paper] | RTRL credit carries a cue beyond TBPTT(1) |
| POPGym, 5 tasks (Sec. 4.2) | Stream AC and QRC, 5M, kappa 3/2, entropy .095 (Table 3) | Return vs PPO-RTU and FFN | Each beats FFN on 4 of 5; stream AC fails RepeatFirst [paper] | Recurrent state helps on designed memory tasks |
| KMemoryChain K=4,8,16 (Sec. 4.4) | Both, 300k, lambda .95, RTU 192, feature 64 (Table 5) | Sensitivity staleness, return | Staleness rises with K, stream AC above QRC [paper] | S accuracy vs horizon, K <= 16 only |
| Masked MuJoCo (Sec. 4.3) | Stream AC-RTU vs PPO-RTU, 2M, kappa 1.5/1 (Table 4) | Return | HC-P about 2000 tied; HC-V about 1000 vs PPO about 1400 [fig 3]; Walker-P fails | **No FFN or memory-off control.** Memory need is asserted (l344), not demonstrated |

The paper reports no direct retention metric anywhere: no probe decoding of past inputs from h, no impulse response, no timescale histogram. Its evidence is behavioural return or sensitivity staleness.

### 2.5 Which experiments actually need memory

- **Need it by construction:** MemoryChain, KMemoryChain, POPGym.
- **Masked MuJoCo: only short memory on our task, on the evidence available.** Ridge decoding of velocity from k stacked masked observations gives R2 .174, .810, .875, .888, .893, .894 at k = 1, 2, 3, 4, 8, 16 [measured, job 16205; one policy, linear, stack ignores episode cuts]. Return-to-go from positions rises only from .037 to .143 by k = 32. The linear decoder is a lower bound on what a nonlinear one could extract [inferred]. A 2-4 step horizon is within reach of the existing median tau. Long-tail units and L=48 chain ability are not what this task demands [inferred].
- **Unmasked HalfCheetah, our 8M benchmark:** position plus velocity is the state, excluding elapsed time, so recurrence supplies no required information about dynamics [inferred]. Single-seed batched comparisons exist (`rtuaudit_B_off` 8516 +- 1058, `rtuaudit_B_rtu` 8768 +- 826, `rtuaudit_B_critic` 9674, `rtuaudit_B_critic_nomem` 8846), and they cannot isolate recurrence on their own.

### 2.6 Task mismatch: HC-P is not the same task

`MX/memorax/environments/brax.py` l15-19 defines HC "P" as indices `[0,1,2,3,8,9,10,11,12]` and "V" as `[4,5,6,7,13,14,15,16]`. Brax's HC observation is `q[1:]` (8) then `qd` (9) [code, upstream `brax/envs/half_cheetah.py`]. So candidate "P" keeps 4 positions and 5 velocities, including index 8, `qd[0]`, the forward velocity the reward is built on [joint and reward semantics inferred from Brax ordering]. Hopper (`:5`) and Walker2d (`:8`) are pure splits (l20-29).

Ours keeps all 8 positions and no velocities (OURS l24, l339-342). If Farr used this path, then:
- HC-P is less partially observable than the paper's "masked velocities" wording and than ours.
- Farr's about 2000 is not a like-for-like target for S1.

The backend is also unestablished: Memorax offers Brax, Gymnasium, pobax and Playground wrappers.

### 2.7 What our runs say about memory

| Run, seed 1 | 500k | 1M | 2M | Latest |
|---|---|---|---|---|
| S1 masked, RTRL | 1044 | 1306 | 1840 | 2227 at 3.47M |
| S2 masked, one-step | 923 | 1348 | 1735 | 1870 at 3.44M |
| S3 unmasked, RTRL (running) | 1630 | 1771 | 2485 | 2670 at 2.36M |

**S2 still carries h** (`--history onestep`: `carry` 1, `keep` 0, l102-103). S1 vs S2 tests RTRL credit, not the value of state. No masked `--history off` run exists, and nothing decodes velocity from our h. **So we have no measurement yet of whether our RTU retains useful information.** The ridge numbers above measure the task, not the network. One seed per arm also cannot resolve S1 vs S2.

## 3. Separate finding: optimizer adaptation

This does not answer the memory question and is not offered as an explanation of any return gap. Nothing shows Farr used StreamingOptimizer; the paper states ObGD with kappa tables (Appendix A, Table 4).

- **v2 / Farr baseline:** our `obgd_step` matches Alg. 3 and `optim.py`, so there is no defect.
- **v3 baseline:** we omit per-element leaky-max scaling and its statistics that persist across episodes (half-life 13,863 steps per PDF A.2). Each element's step is at most lr. No kappa or delta floor.
- **Our ObGD [measured, S1, S2]:** `over_pi = over_v = 1` at all sampled logs, alpha_pi 5e-4 to 1.1e-4. L1 step is about |delta|/kappa. This describes what ObGD does here; it does not show it limits learning.

## 4. Contract table

"Ref" is v2 code unless marked. Learning impacts are inferred unless marked, and none are measured against a reference run.

| Contract | Reference | Ours | Deviation or defect | Likely impact | Decisive check | Efficient correction |
|---|---|---|---|---|---|---|
| RTU capacity | Farr 192 complex, feature unknown | 32/16 (Args l28-56) | Intended cost deviation | Fewer slow units, narrow bottleneck: all information passes the RTU | Arm at 192/64 | Flag change |
| RTU form | Candidate `rtu.py` l99-102 tanh + norm; Eq. 5 (`paper.md` l188) linear | Linear (l186-199) | Source conflict; ours follows the paper | Unknown; see 2.2 | Arm with tanh + norm; compare probe curves | New version |
| Input matrix | Dense (`rtu.py` l65-74) vs paper "sparse 90%" (ambiguous for B) | Sparse W | Unresolved | Each unit sees 2 of 16 inputs | Same arm | New version |
| Mask | `brax.py` l15-19 mixed | Pure positions (l24, l339-342) | Task mismatch, candidate only | Comparison invalid (2.6) | Masked arm using candidate indices | Add mask option |
| Memory control | Fig 1b has FFN; Masked MuJoCo has none | S1/S2 only | Our gap | Value of state unknown | Masked `--history off` | Already a flag |
| Time and truncation, v2 | `done` includes truncation, no bootstrap (l78, l124); time feature (l115) | Bootstrap, no time feature (l281) | Intended, v3-like | Likely minor | None needed first | None |
| Time and truncation, v3 | Bootstrap (l79), no time wrapper | Same | Match | None | None | None |
| Reward trace | Resets on term or trunc (v2, v3) | Terminated only, clip 10 (`vector_norm.py` l176-177, l540) | Minor; design doc wrong about v2 | Likely minor | Unit comparison of scale | Variant only if needed |
| Obs norm | Sample stats, no clip | RMS, clip 10 (`vector_norm.py` l46) | Project standard | Likely minor | None | None |
| MLP, policy | Elsayed 128x128 LeakyReLU, softplus state-dependent; Farr 64 tanh, state-independent | Follows Farr (l123, l160-171) | Intended | Against Elsayed: unknown | Only for feedforward parity | None |
| Sparsity rounding | ceil (`initializers/sparse.py`) | `int` (l74) | Trivial | Negligible | None | Fix in next version |
| Encoder credit | One-step (Farr Sec. 3) | One-step (l216-220) | Match | None | Existing tests | None |
| Entropy | sign(delta) (`stream_ac.py` l300; v2 l92) | log_std only (l284) | Equivalent for state-independent Gaussian | None | None | None |
| Update order | Update, then act; policy then value (v2 l97-98); critic then actor in Memorax (l317-318) | Policy then value (l285-288) | Order independent: same delta | None | None | None |
| Evaluation | Training returns; Memorax has a deterministic `evaluate` (l462-492) | Training returns | Match for streaming-drl | None | None | None |
| Parallel envs | Single env in SD; Memorax `.mean(axis=0)` when >1 (l215) | 1 (l365) | Match to paper's "batch size 1"; env count unstated | None | None | None |

## 5. Reported returns

| Source | Setup | HalfCheetah | Others |
|---|---|---|---|
| Elsayed v2, Fig 14 [fig] | 1 env, 20M, 30 seeds, training returns | About 2.5-3k at 2M, 4.5k at 5M, 6k at 20M | Walker2d about 4.3k, Hopper about 2.2k, Ant about 5.7k, Humanoid about 6.3k at 20M |
| v3, Fig 17 [fig, low resolution] | 1 env, 5M, 30 runs | Roughly 4-5k at 5M | Stream-AC, panel scales only |
| Farr, Fig 3 [paper, fig] | 2M, 5 seeds, IQM | P about 2000, V about 1000 | Hopper P about 800, Walker P about 300, Walker V about 900 |

At 2M, S3 (2485) is in the neighbourhood of Elsayed v2's feedforward read, and S1 (1840) is near Farr's about 2000 on a possibly easier mask. Both are one seed against figure reads. **On these sources there is no established deficit against streaming baselines.** The clear gap is against our own batched runs (4282-5147 at 2M). The sources disagree on that comparison: in Elsayed's Fig 14 stream AC beats their PPO on HalfCheetah, while in Farr's Fig 3 it ties PPO-RTU on HC-P and trails on HC-V.

## 6. Batching

Verified [code]: no reference uses minibatches, replay, target networks, epochs, rollouts or gradient accumulation. What exists:

| Mechanism | Where | Does | Does not |
|---|---|---|---|
| Eligibility trace | All; gamma*lambda = .792, about 4.8 steps, reset at boundary | Temporal credit | Average independent samples; it is a recent-gradient sum applied with one delta |
| Env mean | Memorax `.mean(axis=0)` | Spatial averaging when `num_envs > 1` | Show Farr used it: only a stale CartPole example has 16 (it omits required `gamma`), MinAtar uses 1 |
| LayerNorm, sparse init | All | Bound activations, limit interference | Reduce gradient variance by aggregation |
| Normalizers, ScaleReward | All | Scale inputs and delta, persist across episodes | Touch gradient direction by averaging |
| ObGD | v2, Farr | Bounds step magnitude | Average |
| StreamingOptimizer `max_v` | v3 | Per-element scale, persistent | Average gradients or denoise direction |
| `overshooting_info` | v2 l100-105 | Diagnostic print only | Backtrack |
| RTRL S | Farr | Credit across recurrence | Aggregate across samples |

Elsayed v2 says batch methods mitigate instability by averaging gradients and stream-x substitutes (`paper.md` l172). The substitutes bound and normalize; none aggregates gradients. **Nothing we omitted is a batching equivalent.** Omitted from v3: StreamingOptimizer. Omitted from v2: time feature. Neither aggregates. The source does not establish that batching, or its absence, explains a gap.

## 7. Decisive checks, not run

All need training or a checkpoint, so they are proposals.

1. **Retention probe.** On a saved S1 checkpoint with a frozen policy, decode masked velocity and `x_{t-k}` from h_t and compare with the k-stack ridge in 2.5. This is the only direct measure of useful retention. Requires a checkpoint; bounded mlq diagnostic.
2. **Masked `--history off`, seed 1, 2M,** beside S1 and S2. Separates the value of state from the value of credit.
3. **Mask arm with Memorax indices.** Determines whether Farr's about 2000 is comparable.
4. **Capacity arm at 192/64 and form arm with tanh + norm,** each scored with the probe, not just return. Tests whether reference-like units retain more.
5. **Reference timescale trace.** Run Memorax candidate with RTU + RTRL on a memory task and log nu quantiles, to learn whether timescales move there. Requires an install, which the brief excluded here.
6. **Separate from memory:** ObGD vs StreamingOptimizer on unmasked feedforward, as an optimizer question only.

## 8. Design-doc corrections (`docs/rtu-streaming-design-20261101.md`)

- l25-26: says the reading list lacks Elsayed; it now has it.
- l76: calls sqrt(1-r^2) and nonlinearity undocumented audit deviations. Memorax candidate has both, so the paper and candidate code conflict.
- l79: "real or complex 192" is answerable from `rtu.py`: complex, 384 outputs, if the paper's value maps to `hidden_dim` [inferred].
- l92: says truncation is unspecified by Elsayed v2. v2 code treats it as done without bootstrap and adds a time feature, and F.4 specifies the time feature, which we omit.
- l94: says Elsayed v2's reward trace resets only on terminal. Alg. 5 says so, but v2 code resets on terminated or truncated.
- Sec. on S1 vs S2 ("memory credit"): correct as credit, but the doc should not read as a test of memory, since S2 carries h. Target "Farr's about 2000" needs the mask caveat in 2.6.
