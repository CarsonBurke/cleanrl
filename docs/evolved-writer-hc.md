# Evolving a weight update rule on HalfCheetah

The inherited genome contains the 108 coefficients of an affine policy and 930 parameters of a rule that changes those coefficients. Every step the rule sees the current observation, previous action, previous raw reward, and the accumulated weight change applied to the current observation. It emits two vectors whose outer product gives a candidate weight change, and six gates that interpolate the existing change toward the candidate. The updated policy acts immediately. Dynamic weights reset at the next episode.

Only undiscounted 1,000-step return contributes to selection. Adam applies a mirrored evolution-strategy direction to inherited parameters between generations. There is no critic, PPO, backpropagation through time, or gradient update to acting weights during life. The mutation scale is fixed and the update uses the RMS-normalized paired fitness differences. The architecture restricts the writer to a gated rank-one candidate and a projected read of the weight changes. It does not represent an explicit posterior.

## Budget and interventions

Each generation uses 20 pairs of positive and negative mutations, each pair sharing a reset seed. Three groups of eight additional lanes evaluate the same unperturbed center on matching fresh starts. These groups do not influence selection. All 64 lanes start together to preserve full, paired lifetimes. Raw rewards define fitness and fixed sensor units avoid introducing a separate adaptive normalizer. At 125 generations the 8M transitions comprise 5M for search and 3M for monitoring. The final scored center has received 124 updates.

| Generation | Transitions | Writer enabled | Writes disabled at evaluation | Reward hidden | Evolved without writes |
|---|---:|---:|---:|---:|---:|
| 25 | 1.6M | −0.8 | −1.0 | −0.8 | −1.0 |
| 50 | 3.2M | 908 | 547 | 894 | 954 |
| 75 | 4.8M | 1,770 | 1,160 | 1,837 | 1,994 |
| 100 | 6.4M | 2,050 | 1,353 | 1,951 | 2,559 |
| 125 | 8M | 2,094 | 1,176 | 1,972 | 3,204 |

Job 1014 passed six GPU contracts. Job 1015 was stopped in error during its breakout. Job 1017 (repeat) reproduced the trajectory from seed 1. Job 1018 (static) disabled writing during evolution and evaluation. All used queue limit 1. Static uses the same draws for mutations to the initial matrix, the same starts, and only 108 active search dimensions. The difference measures the net effect of adding a writer under this search procedure, including the cost of optimizing its additional parameters.

A dependence on writes can result from recurrent feedback control. Reward is also a signal about velocity and effort. Neither a large write gain nor a large reward gain alone establishes learning about an unknown task. A stronger test would vary a hidden reward or dynamics parameter across lifetimes and compare informative feedback against matched uninformative feedback, including the cost of actions taken to learn.

### Matched audit on 128 additional starts

Job 1025, limit 1, evaluated the final checkpoints over 768,000 additional transitions. Scores were 2,112 with ordinary writes, 1,149 with writes disabled, 1,970 when reward was zeroed, 2,108 when another runner supplied reward at the same timestep, 1,743 when the accumulated change was erased before every write, and 3,200 for the independently evolved static policy. Replacing reward by another lane's signal cost 4.56 ± 4.43 paired standard error. This establishes dependence on recurrent state but gives weak evidence for using action-specific reward feedback. The replacement signal can still convey gait phase and typical speed.

## Hidden-direction task

The ordinary HalfCheetah comparison does not apply to this modified reward or horizon. Each mutation is evaluated on two lifetimes from identical starts. Reward equals signed forward velocity minus the original control cost. The sign stays fixed for four 64-step rollouts and is hidden from the agent. A physical reset clears the previous action and previous reward input after a final write from the last transition. Only the 108 policy coefficients carry over. Every mutation gets 512 transitions. Sixteen mirrored pairs take 16,384 training transitions per generation. Evaluation adds 8,192. Fitness averages the two signed lifetime returns. The eight joint/pose inputs are unchanged and nine velocities have fixed scale 0.1. Reward enters directly.

In the reward-blind control the paired trajectories must be identical and the average can only be zero or negative because velocity cancels. The final rollout compares intact weights with resetting to inherited weights and swapping weights across directions. The held-out audit also tests freezing updates for the entire fourth rollout and withholding new rewards in that rollout. A positive gap over erasure alone could reflect a warm start shared between tasks. A gap over the opposite-goal transplant isolates task-specific transfer.

### Writers and inheritance

Only the initial policy matrix and the parameters of its update function are mutated. The search algorithm retains Adam moments across generations outside the agent. Mutations are mirrored perturbations around one center. Offspring receive no acquired policy coefficients or previous actions. The center scored at generation N reflects N−1 selection updates.

* v2 reads the full weight matrix and proposes a gated interpolation toward the inherited matrix plus a combination of eight vectors. The initial gate has a bias of −3. Six contracts passed in job 1030. Job 1031 stopped around generation 430 near zero return. Its last saved checkpoint was generation 400.
* v3 adds the update to current weights with multiplier .02. A dense eight-unit context path and independent local coefficients for each weight both contribute. The local terms multiply current weight, corresponding sensor, previous motor action, and sensor times previous reward. This last feature explicitly gives the rule access to reward correlations. The shared context uses tanh and physical actions use tanh. There is no hard limit or passive decay on mutable weights. Seven contracts passed in job 1035. Job 1036 used the same task and sampling budget per generation. These changes were bundled, so the comparison cannot isolate any single cause.

### Transfer after training

The audit uses 128 fresh reset sequences with the same physical starts for both directions. Each cell reports mean reward on the fourth 64-step rollout. These are paired states for one training seed. They do not quantify between-training variance.

| Condition | Gated v2, generation 400 | Additive v3, generation 1000 |
|---|---:|---:|
| Normal | −0.006 | 100.97 |
| Erase at last reset | −0.011 | 85.89 |
| Opposite weights | −0.008 | −175.25 |
| No reward feedback anywhere | −0.016 | −37.63 |
| Withhold reward only in last rollout | −0.015 | 102.46 |
| Freeze after third rollout | −0.016 | 102.55 |
| Freeze opposite weights | −0.016 | −177.39 |

Jobs 1037 and 1038 audited the runs. The v3 mean returns by rollout were 85.73, 106.59, 106.23, 100.97. Retaining the correct weights beat erasure by 15.07 ± 1.20 paired standard error. The forward case gained 35.60 while the backward case lost 5.45. The context path alone receiving rewards scored −10.41 on rollout four. The local reward-times-sensor term alone receiving rewards scored 49.84. The combined result supports use of task-specific evidence by both paths. It does not establish that the rule can optimize arbitrary reward functions. In particular, velocity times reward is highly informative about direction by construction.

At generations 501–600 the v3 mean lifetime return was 385.25, rising to 401.90 at 901–1000. Rollout one rose from 64.25 to 85.90 while rollout four declined from 102.46 to 101.47. V3 improved the initial adaptation more than its eventual control. The evaluated center at 1000 generations consumed 24.576M transitions, including 8.192M for monitoring.

### Direct selection

Job 1039 passed eight contracts. Job 1040 compared a single parent and 31 Gaussian offspring with sigma .04 on matched starts. The highest training return determined the next starting genome. It failed to sustain improvement and was stopped after 200 generations, scoring −68.75 on its last logged lifetime evaluation.

V5 retains two of eight starting genomes independently in each of four groups. The next generation contains those eight survivors plus three children per survivor, with Gaussian standard deviations .002, .008, and .024. The first generation starts with 32 independent genomes. Each competitor completes four lifetimes (two signs on two paired sequences) or 16 rollouts, 1,024 transitions. Fresh selection and monitoring sequences are drawn separately. Including monitoring, a generation costs 40,960 transitions. No gradient, Adam state, or acquired weights pass between generations. The reported incumbent won selection the preceding generation. Checkpoints also save the latest winner and all eight survivors. Job 1041 passed nine contracts. All jobs here used queue limit 1.

Job 1042 was stopped after generation 680. The generation-600 incumbent scored 85.51 across four rollouts on the hidden-direction audit (1045). Its final rollout earned 36.16 with intact weights, −3.62 with erased weights and −98.75 with swapped weights. The extended lifetime audits 1043 and 1044 showed that v3 and v5 both degraded after selection ended. Across rollouts 9–16 v3 scored −14.04 per rollout with ongoing writes versus 95.61 when frozen after four. The corresponding v5 figures were −48.56 versus 16.73. RMS weight magnitudes reached about 151,395 and 31,450 respectively by rollout 16.

## Self-writing controllers

V6 through v9 use the same two 25-by-25 matrices for acting and for computing changes to all 1,250 entries. Current input consists of observation, preceding action, preceding reward, and bias. Every step computes the action and update from the same pre-write weights. The eight highest-scoring starting networks across the entire population reproduce directly with Gaussian mutations. There are no independent groups or external optimizer. Job 1046 passed the initial v6 tests. V6 training job 1047 failed when the unbounded recursive update overflowed. Job 1048 passed all 11 v6/v7 contracts.

V7 attenuated each update by the corresponding output-row magnitude and used a .01 multiplier. Job 1049 was cancelled after generation 820. Its dependent jobs 1050–1052 skipped. Jobs 1053–1055 evaluated generation 800. On 128 fresh paired starts the mean four-rollout return was 170.72. The fourth rollout scored 69.69 intact, −0.39 erased, and −84.22 swapped. With both writing and new reward information disabled on that rollout it scored 60.64. With only reward disabled it scored 59.60.

A second intervention evaluated the changing write rule directly. The control uses inherited A and B to compute changes from the current weights and experience while the actor still uses its current weights. Across 64 matched reset sequences, average four-rollout return was 163.52 for the self-modifying rule, −19.20 for the inherited rule, and −0.63 with writes disabled. This tests dependence on the entire changing update map including its scale. It does not establish general optimization ability. The two audits share a seed stream and are not independent replications.

### Whole-network sphere

V8 projects the updated network back onto the sphere with radius equal to its inherited Frobenius norm. Its seventh output sets the signed step. V9 applies only the projection to the v6 update and keeps the v6 multiplier .02. Both leave relative layer norms free. The per-generation assertions checked norm preservation for all lanes. V8 contracts passed in 1056 and training ran in 1057. V9 contracts passed in 1061 and training ran in 1062. Both stopped after poor results near generation 230.

On generation-200 held-out audits, v8 earned −4.52 in four rollouts, and v9 earned 6.90. Preserving norm did not preserve the diversity of weight directions. For the combined weight matrix W, define participation as trace(C) squared divided by the sum of squared entries of C, with C equal to W transpose times W. A value near one indicates that one direction carries most squared weight magnitude.

| Model | Initial | After 64 steps | After 256 steps | After 1024 steps |
|---|---:|---:|---:|---:|
| V7 | 16.77 | 10.21 | 1.11 | 1.02 |
| V8 | 16.41 | 1.02 | 1.01 | 1.01 |
| V9 | 16.96 | 1.47 | 1.00 | 1.01 |

Jobs 1058–1060 and 1063–1067 ran these diagnostics and the five-rollout comparison. Across 32 fresh paired sequences, v7 earned −0.4, 23.0, 82.5, 75.7 and 63.5 on successive 64-step rollouts. Only the first four were part of selection. Late v7 scores averaged 43.09 under continued writing versus 57.92 when frozen after four. These observations associate weight concentration with lost performance. They do not isolate causality.

### Five full episodes

Job 1068 tested the generation-800 v7 checkpoint for five 1,000-step episodes on each of 32 matched starts in both directions. Mean scores were 392.79, 591.29, 562.85, 492.26 and 422.89. Forward scores were negative in every episode. Over episodes 2–5, carrying weights improved mean return by 122.41 ± 61.76 paired standard error over erasing weights at each reset. Freezing after episode one scored 603.14 on episode five.

V10 starts a fresh population using v7's controller. Each candidate encounters both hidden directions with a common sequence of five starts across the population. The final observation and reward of each episode are consumed together before the body resets. Only the current network crosses episode boundaries. Rank genomes by the average over directions of the weighted sum of raw returns. The episode weight for i in 1 through 5 is proportional to −log(1 − i/6). This keeps the first weight positive and accepts negative returns. The rule values late performance but can also reward a strong inherited policy immediately.

Each generation uses 32 competitors × 2 directions × 5,000 steps plus 8 independent evaluation pairs × 2 directions × 5,000 steps. The selection population gets one matched sequence per direction to keep full episodes affordable. The evaluation starts are independent of selection. The run name starts with HiddenDirectionFullHC to keep the task distinct from standard HalfCheetah and the short-horizon tests. Job 1069 passed eight contracts. All jobs in this report used parallel limit 1.

Job 1070 finished 125 generations. The v10 final winner reached 962.54 on episode five on the two-direction audit, with 301.86 forward and 1,623.23 backward. Jobs 1071–1072 separately assessed the incumbent and the selected genome. This is a diagnostic with a different objective from the standard task. It is unsuitable as a standard HalfCheetah reference.

## Power Spherical writes, action controls and standard reward

V11 sampled a Power Spherical displacement direction and chose a fraction of the available line segment inside a ball. The requested nGPT-style residual is implemented in v12 and later. A Power Spherical sample represents the desired network direction. Let R be the inherited network norm and U a unit sample. The updated network is R times the unit direction of W + alpha (R U − W). A single nonnegative network output sets alpha per step, with an optional midpoint mode. The original nGPT residual uses coordinate-wise rates. The sampler follows [De Cao and Aziz](https://arxiv.org/abs/2006.04437) and the interpolation follows [nGPT equations 10–11](https://arxiv.org/html/2410.01131v1#S2.SS2.SSS2).

Jobs 1073–1076 covered sampling, lifetime parity and fusion. V11 job 1077 was stopped when the intended geometry was clarified. V12 passed 12 checks in job 1078. Jobs 1079 and 1080 compared sampled Beta and deterministic tanh actions on 128 candidates; both were stopped after 10 generations. The 128 genomes are selected globally, with 32 survivors and 96 Gaussian children. Each agent sees its previous executed action scaled into physical coordinates. In the held-out audit (1082) Beta lost 132.25 per episode relative to tanh. Beta effort alone cost about 138 per episode. These comparisons include the effect of stochastic actions on all subsequent writes. Job 1081 measured a 9.6% gain for the compiled sampling transform. Job 1083 backfilled episode changes across 150 generations of full-length history.

### Standard HalfCheetah-v4

V13 and v14 score the environment's original reward on every transition. Each genome experiences two independent five-episode lifetimes. The same reset sequences are used for all genomes in a population, with 16 fresh monitoring lifetimes reserved for the previous winner. The two repeats both use ordinary HalfCheetah reward. Only initial weights are inherited. Chronological episode gains alone do not identify the effect of writing, since later episodes have different starts. TensorBoard logs adaptation/last_minus_first, intermediate changes, per-episode effort, population gains and paired standard errors.

Job 1084 verified raw reward and episode feedback, and 1085 ran v13. Jobs 1086–1089 tested native thread counts, CPU/GPU overlap and a fused Triton sampler. Job 1090 was a duplicate cancelled before launch. The fast controller preserves the sampling law and random generator progression, with small floating-point differences. The overlap runner changes how the draws are partitioned. Native deterministic controller parity was bitwise exact.

| Backend and controller | Full generation seconds | Steps/s |
|---|---:|---:|
| Native, 8 threads, original | 5.004 | 271,765 |
| Native, 24 threads, fused | 2.597 | 523,744 |
| Native, 24 threads, overlapped fused | 2.490 | 546,181 |
| GPU Newton FP64, fused | 3.093 | 439,644 |
| GPU Newton FP32, fused | 1.865 | 729,052 |

Each generation above includes 1.36M physics steps (128 genomes × 2 lifetimes plus 16 monitored lifetimes). Native figures use the two-order sweep, GPU figures use a matched checkpoint and exclude compilation. The v14 default runs the GPU simulator (torch32), which is a separate approximation. Exact engine options are native and overlap. Use --env-threads 24 and CLEANRL_ENV_SPIN=0 for the measured overlap setting.

Jobs 1091–1093 compared GPU vs native physics and verified seeded resets, terminal inputs and GPU actions. In one shared population, 23/32 FP32 survivors and 25/32 FP64 survivors matched native selection, versus 22/32 from native with a different policy random stream. FP32 mean score was 8.13 lower than native, with 10.73 mean absolute trajectory error. Scores cannot be interchanged across backends.

Job 1094 reached 920k steps/s on the evolving population before being stopped at generation 22 for poor reward. In the native held-out audit (job 1095), the generation-20 incumbent scored −43.22 weighted versus −15.83 with weights reset each episode and −2.60 without writes. Average control cost rose from 8.46 on episode one to 43.72 on episode five. The paired live-minus-reset difference across episodes 2–5 was −24.78 ± 16.99 standard error. This is a throughput improvement with no demonstrated learning improvement. All listed jobs used queue limit 1.

### V15 short lifetime review

Job 1096 passed six checks. Job 1097 ran 125 generations at seed 1 on the FP32 Torch Newton simulator with standard HalfCheetah reward. Each generation used 128 genomes × 2 trials plus 16 monitoring lifetimes, each five sequential 64-step episodes. At step 64 the live observation and reward feed the final write before the physical reset. Only the weights persist across episodes. Selection and Gaussian reproduction use the inherited genomes.

The run took 0.102 s per generation inside the loop (851,960 steps/s, 87,040 steps/generation). V14 took about 1.48 s. The 14.5× gain comes from doing 15.625× fewer transitions. Physics and policy together took 96 ms, reset preparation 1.95 ms and selection and reproduction 0.34 ms on average. Setup and compilation are excluded. The short horizon changes fitness and leaves less time for sustained running.

**Single-trial rankings transferred poorly.** Across 125 generations the two lifetime scores had mean within-generation Pearson correlation 0.024. Their top 32 shared 7.18 members on average (8 expected for independent random rankings). For each generation, rank on one trial and measure the same top 32 on the other, then swap and average. The top 32 beat the population by 0.842 on the ranking trial and trailed by 0.014 on the other. This diagnostic uses scores.npy and the trainer's episode weights. Actual selection averaged both trials. The selected winner lost 1.98 weighted return on average when re-evaluated on 16 fresh lifetimes the next generation. That gap includes selection bias. Neither rank overlap nor the winner gap measures heritable progress directly. Compare the offspring distribution against a random-parent control on fresh lifetimes to estimate the response to selection. The monitored weighted return averaged −0.73 over the first 20 generations and −1.53 over the last 20.

**Repeated writes destroy performance.** Jobs 1098–1101 used native MuJoCo with 64 matched lifetimes per intervention. Results below are weighted returns for generation 125. The incumbent won generation 124. The deterministic controls substitute the unit direction or the expected sampled vector before normalization, keeping the learned write strength. They are interventions on an already evolved genome.

| Intervention | Selected, 64 | Incumbent, 64 | Selected, 1000 |
|---|---:|---:|---:|
| Live | −5.00 | −3.29 | −199.27 |
| Reset weights each episode | −0.05 | 0.08 | −75.22 |
| Disable writes | −0.35 | −0.10 | −5.82 |
| Freeze after episode one | −0.70 | 0.17 | −124.06 |
| Zero reward input to entire network | −4.82 | −4.43 | −170.49 |
| Unit direction | −15.84 | — | — |
| Expected sampled vector | −14.46 | — | — |

On the selected genome at 64 steps, live minus reset averaged −3.97 ± 0.43 SE over episodes 2–5. There is no hidden direction or goal. The velocity component of standard HalfCheetah reward went from 0.62 to 0.69 between episodes one and five while effort cost rose from 0.78 to 7.85. Preserving total weight norm still permits destructive changes to the action map. Removing sampling noise alone worsened the collapse. These interventions identify effects for the tested checkpoints only.

The next test should measure how many independent trials are needed for selection to transfer. Evaluate a fixed population on many starts with independent write streams, rank on disjoint subsets of increasing size and test on unused trials. Compare shared write randomness across candidates against independent streams at equal cost. If even well-estimated fitness fails to separate genomes, investigate the write architecture before spending more generations. The present architecture uses one scalar rate and one concentration for the entire network, including the parameters that compute subsequent writes. Standard stationary HalfCheetah also admits a successful fixed policy, so high return alone cannot establish learned optimization.

All jobs used queue limit 1. Run directory is `runs/HCNewton64-torch32__evolved_writer_hc_v15_short__1__1797050659`. The native audit is `scripts/weight_belief/audit_short_writer.py`.

### V16 deterministic residual

Job 1102 passed three contracts. Job 1103 used the v15 schedule, seed 1 and the same Torch FP32 environment. Each row emits its own linear residual. The complete W + ΔW is retracted to the inherited genome norm, retaining W for exact cancellation. There is no sampled write, concentration or learned gate. Only inherited genomes undergo Gaussian mutation.

125 generations reached 589,051 steps/s (6.77 generations/s) versus 851,960 for v15. This comparison includes different trajectories and physics workloads. Mean within-generation trial correlation rose from 0.024 to 0.854. The monitored weighted return averaged 5.00 over the first 20 generations and 6.11 over the last 20.

Jobs 1104–1106 evaluated the final selected genome over 64 matched native lifetimes. All jobs used queue limit 1.

| Weighted return | 64 steps | 1000 steps |
|---|---:|---:|
| Live | 6.01 | −57.00 |
| Reset weights each episode | 11.49 | −50.44 |
| Disable writes | −1.43 | −18.53 |
| Freeze after episode one | 5.50 | −58.17 |

The native 64-step live minus reset difference across episodes 2–5 was −5.76 ± 0.19 SE. Writing helps short-term control, but carrying the resulting weights across episodes loses reward. At full length even disabling writes beats the live policy.

The participation ratio of WᵀW (squared trace divided by squared Frobenius norm) fell from 16.40 at initialization to 4.69 after two transitions, 1.89 after four and 1.0006 after eight. One direction dominates. Correction: the implemented update is ΔW = H Bᵀ where B is the lower half of W. Its rows belong to the column space of B, which need not coincide with the row space of W. The earlier claim that rank cannot recover was incorrect. The cause of the observed collapse remains unresolved.

Run directory is `runs/HCNewton64-torch32__evolved_writer_hc_v16__1__1797051373`.

### V17 inherited writer head

Job 1118 passed five tests, including independent targeting of all 248 weights. Job 1119 ran 125 generations with the same short schedule, seed 1 and 128 genomes. The policy has 25 inputs including the constant, eight hidden units and six actions. The 256 × 248 writer reads eight activations and all 248 policy weights. Its 63,488 coefficients mutate only between generations. Each output adds a signed residual to one policy parameter before the joint retraction. Reducing width to eight keeps dense writer memory affordable. This changes capacity as well as the writer relative to v16.

Training reached 724,459 steps/s (8.32 generations/s). Trial correlation averaged 0.985. Monitoring fitness rose from 4.71 over the first 20 generations to 63.15 over the last 20. The final selected genome retained a participation ratio of 6.26 out of 8 at the end of a native short lifetime.

Jobs 1120–1122 evaluated 64 matched native lifetimes per condition. Each cell is the weighted mean of five episode returns. All jobs used queue limit 1.

| Intervention | 64 steps | 1000 steps |
|---|---:|---:|
| Live | 64.77 | 1473.49 |
| Reset weights each episode | 28.81 | 1434.32 |
| Disable writes | −0.81 | −4.74 |
| Zero reward input everywhere | 32.52 | 669.50 |
| Freeze after episode one | −0.12 | 49.17 |
| Writer sees only weights | 12.38 | 281.20 |
| Writer sees only activations | −0.57 | −4.42 |
| Transfer another lifetime's episode-start weights | 64.87 | — |
| Replay another lifetime's entire weight sequence | 64.85 | — |

The 1000-step first episode averaged 1434.50. Resetting each episode removed about 39 points of weighted return, similar in absolute size to the short-episode gap. For the transfer test, record a separate native lifetime from independent resets per lane, then substitute its weights before each action. Recipients retain their own observations, previous actions and rewards. Live minus replay on episodes 2–5 averaged −0.066 ± 0.085 SE. The checkpoint benefits from changing weights. Evidence is consistent with a transferable warmup and recurrent control pattern. There is no demonstrated advantage to tailoring those writes to the particular lifetime on this distribution. All findings are conditional on one evolution seed.

Run directory is `runs/HCNewton64-torch32__evolved_writer_hc_v17__1__1797052025`.

### V18 inherited final weights

Each survivor passes its policy after the last write of episode five to the next generation, along with its unchanged writer. A separate seeded generator chooses one of its two training lifetimes uniformly, independently of fitness. Each of the 32 inherited states survives once unchanged and produces three Gaussian-mutated children. Only the physics, previous action and reward reset at episode boundaries. Monitoring lifetimes cannot supply inherited weights.

Job 1124 passed four checks. Job 1125 ran 125 generations at seed 1 with identical first-generation returns to v17 across all episodes and lanes. Throughput was 718,982 steps/s (8.26 generations/s). Held-out monitoring averaged 70.00 weighted return over the last 20 generations versus 63.15 for v17. The entire-run averages were nearly identical at 41.66 and 41.59. The final checkpoint stores both the winner's policy entering the generation (winner_start) and the state being passed on (selected).

Jobs 1126–1130 evaluated native transfer and timing. The transmitted winner scored 71.00 weighted across five 64-step episodes and 1432.63 across five 1000-step episodes. The same winner entering generation 125 scored 72.71 and 1416.43. Both had five out of 64 returns below 1000 in the second full-length episode. In the short audit, replaying actions from independent starts scored 71.23 and shuffling the donor weights scored 0.91. The inherited state starts in a mature rhythm. The action correlation at lag 11 was 0.955. The automatic lag picker in the interpretation script picked lag one for v18, so its late_cycle output is a constant-weight control.

### Matched native first episodes

Jobs 1131–1132 used the same 64 reset seeds across all controllers. The second job adds an amplitude intervention. Scores at 64 steps are prefixes of the same 1000-step trajectories.

| Checkpoint | 64 | 250 | 500 | 1000 | Control cost at 1000 | Donor action replay at 1000 |
|---|---:|---:|---:|---:|---:|---:|
| v1 static | 110.16 | 720.10 | 1547.53 | 3198.60 | 374.41 | 3208.42 |
| v17 | 28.82 | 301.18 | 678.54 | 1434.50 | 37.13 | 1432.58 |
| v18 transmitted | 72.35 | 343.81 | 712.54 | 1451.09 | 47.07 | 1450.94 |

V1 static had 108 active affine parameters, mirrored evolution strategies with Adam and full-length selection. V18 had 63,736 active parameters, survivor selection with Gaussian offspring and five 64-step episodes per lifetime. Both ran 125 generations. Multiple differences prevent attributing the gap to any one design choice. Both retained similar performance under open-loop action replay on these starts. All jobs used queue limit 1.

In job 1132, scaling the v18 replay by 0.75, 1, 1.25 and 1.5 before action clipping gave 1000-step returns 826.6, 1450.9, −113.9 and −179.6. More force without changed coordination did not recover the v1 score.

### V19 static horizon ablation

Job 1133 checked agreement with the frozen v1 action calculation and the 64-step rollout boundary. Jobs 1134 and 1135 used the 108-coefficient affine tanh policy under v18 selection, two trials of five episodes per candidate and 16 independent monitoring lifetimes. Each generation retained 32 parents and generated 96 Gaussian children using the v18 scales 0.002, 0.008 and 0.024. No writes occur. Selection sees 128 candidates and weights later episodes more heavily. Both arms use seed 1, the same initialization and reset schedule and Torch Newton FP32. Both run 125 generations.

| Selection horizon | Search transitions | Monitoring transitions | Total | Nearest generation to 8M |
|---|---:|---:|---:|---:|
| 64 | 10,240,000 | 640,000 | 10,880,000 | 92 (8,007,680) |
| 1000 | 160,000,000 | 10,000,000 | 170,000,000 | 6 (8,160,000) |
| v1 static, 1000 | 5,000,000 | 3,000,000 | 8,000,000 | 125 |

The v1 baseline used native physics during training and mirrored ES with Adam. The two v19 arms isolate horizon at equal generations, with different costs in transitions. The near-8M comparison instead fixes approximate total transitions. These are single seed results.

Job 1136 evaluated each checkpoint on the same 64 native starts with the v19 implementation of the affine policy. Each v19 checkpoint uses the winner selected in that generation. The v1 checkpoint is the evaluated center. The compiled affine reduction produced 3194.05 for v1 versus 3198.60 with the original implementation, a small numerical or rollout discrepancy. All jobs used limit 1.

| Training arm | 1000-step return near 8M | Generation 125 first 64 | Generation 125 full 1000 |
|---|---:|---:|---:|
| v1 mirrored ES + Adam | 3194.05 | 110.06 | 3194.05 |
| v19 survivor selection, 64 | 317.80 | 103.70 | −1.43 |
| v19 survivor selection, 1000 | −0.49 | 76.42 | 2457.83 |

At generations 50, 75, 100 and 125, the short arm improved its 64-step return from 52 to 83, 101 and 104 while full returns fell from 890 to 274, 170 and −1. The full arm was near zero through generation 75 before reaching 1830 at generation 100. The short arm's objective ceased to predict sustained running. The full arm established that survivor selection can find a sustained gait but required more samples than v1 under these settings. These runs do not isolate Adam from mirrored sampling, evaluation allocation or simulator choice.

### V20 mirrored ES + Adam over short lifetimes

Each of 64 mirrored perturbation pairs sees both training sequences of five 64-step episodes. The update uses v1's RMS-normalized difference of weighted lifetime returns with Adam in maximize mode. Sigma is 0.006 and the learning rate is 0.002. These are initial settings. During each lifetime the inherited writer alone updates the 248 acting coefficients. No backpropagation through the rollout is used.

In reset mode Adam optimizes both starting weights and the 63,488 writer parameters. In carry mode Adam optimizes the writer alone, and the next starting weights come from one dedicated unperturbed center lifetime. This changes both inheritance and search dimensions. Neither arm uses the 16 independent monitoring lifetimes for updates. Both include two auxiliary center lanes so their starts match each other, shifting the training start schedule relative to v17 and v18. With 274 lanes, a generation costs 87,680 transitions. The evaluated generation-125 checkpoint precedes update 125.

Job 1137 passed five tests. Jobs 1138–1139 ran both arms, with 1140–1144 and 1148 for native interventions. Job 1145 received an unexpanded checkpoint path and was replaced by 1148. All jobs have parallel limit 1.

| Method, generation 125 | Weighted 64 | Weighted 1000 | Replay donor weights at 64 |
|---|---:|---:|---:|
| v17 reset, survivors | 64.77 | 1473.49 | 64.85 |
| v20 reset, Adam | 75.30 | 781.66 | 74.45 |
| v18 carry, survivors | 71.00 | 1432.63 | 70.59 |
| v20 carry, Adam | 66.53 | 1254.14 | 65.95 |

All are raw native returns, averaged over five episodes with the training weights and 64 independent lifetime starts. Reset v20's first 1000-step episode had mean 758.90 and SE 57.92 versus 1250.56 and SE 0.62 in carry mode. The shared short-horizon objective does not require learning a general optimizer.

Jobs 1146, 1147 and 1149 extended reset mode to 250 generations and audited native transfer. All training scores reproduced exactly through generation 125. Weighted short return rose from 75.29 to 118.86 in the batched transfer audit. Replayed donor actions scored 74.27 and 79.74 respectively. At generation 250 live feedback therefore mattered substantially. This does not distinguish ordinary control from learning. First-episode 1000-step returns peaked among the sampled checkpoints at generation 150 (1541.46) then fell to 457.30 at generation 250. The separate five-episode audit scored 454.36 weighted. Results can differ between batch sizes for these sensitive trajectories.

### V20 generation speed diagnosis

Job 1150 held the 108-D controller, starts, mirrored noise, 64 pairs and short objective fixed. The only changes were Adam learning rate and perturbation standard deviation. The table reports fresh monitoring weighted return at each generation. This is a controlled short-task comparison, not the historic v1 training schedule.

| Adam rate | Perturbation SD | Gen 25 | Gen 50 | Gen 125 |
|---|---:|---:|---:|---:|
| 0.002 | 0.006 | −1.17 | −0.74 | 0.11 |
| 0.035 | 0.006 | 17.30 | 102.67 | 167.44 |
| 0.002 | 0.060 | −1.16 | −0.71 | 0.15 |
| 0.035 | 0.060 | 81.10 | 192.36 | 230.99 |

Jobs 1151–1155 repeated the rate intervention on the actual v20 reset writer, verified the original center trajectory by replaying the ES updates, and evaluated the final centers on 64 matched native starts. All jobs used limit 1. Generation scores use monitoring lifetimes. Native short scores use the five-episode weighting. Native full scores use one 1000-step episode.

| Adam rate | Perturbation SD | Gen 25 | Gen 50 | Gen 125 | Native short | Native full |
|---|---:|---:|---:|---:|---:|---:|
| 0.002 | 0.006 | 0.01 | 0.65 | 76.49 | 75.30 | 758.90 |
| 0.006 | 0.006 | 0.07 | 1.18 | 111.69 | 111.19 | 1159.34 |
| 0.035 | 0.006 | 46.08 | 77.84 | 58.23 | 59.44 | 31.33 |
| 0.035 | 0.060 | 67.20 | 107.70 | 144.49 | 146.22 | 1647.19 |

Original per-coordinate RMS Adam steps averaged 0.000733 for generations 1–25 and approximately 0.00046 after generation 50. With Adam rate 0.035, increasing the perturbation scale from 0.006 to 0.060 raised mean correlation of paired score differences between the two trials from 0.320 to 0.769 over generations 1–75. The estimate divides by RMS score contrast. Perturbation scale therefore changes the directions evaluated and their reliability without a direct proportional change in the estimated gradient magnitude. A single seed cannot establish how reliably these results generalize.

### V21 orthogonal birth perturbations

Jobs 1156–1159, limit 1. Three tests passed. Both arms retained one Gaussian perturbation per lifetime, v20 reset settings (Adam 0.035, sigma 0.06), 64 mirrored pairs, seed 1 and 125 generations. The global arm orthogonalized the 64 directions for the entire genome. The output arm did this independently for each writer output and separately for the initial acting weights. Each block preserves its sampled radius. No noise is injected during a lifetime. On 64 matched native starts, weighted short return and first 1000-step return were 146.22 and 1647.19 for independent perturbations, 140.16 and 83.65 for global orthogonality, 134.38 and 729.43 for output-wise orthogonality. Mean short monitoring return over all generations was 97.99, 94.87 and 92.24 respectively. No improvement in this one-seed comparison.

### V22 smaller v18 policies

Jobs 1160–1166 used parallel limit 1. Three tests covered the genome split, transmission of the acquired state, preserved weight norms and eight-unit forward parity. Jobs 1161–1162 ran widths two and four for 125 generations with seed 1. The reference is the original eight-unit v18 run. All used v18 survivor selection and final-weight inheritance. A width h has 31h writable parameters and 32h × 31h writer coefficients. Writer initialization retains inverse square root scaling with input dimension. All mutation scales are unchanged.

| Width | Genome | Generations/s | Native 64 | Native 1000 |
|---|---:|---:|---:|---:|
| 2 | 4,030 | 11.61 | 33.18 | 600.08 |
| 4 | 15,996 | 10.44 | 84.67 | 1777.52 |
| 8 | 63,736 | 8.26 | 71.00 | 1432.63 |

Native scores are weighted averages over five sequential episodes on 64 matched lifetimes from the transmitted generation-125 winner. Width four reached 89.41 when reset each short episode, −0.76 without writes and 84.62 replaying another lifetime's weights. Writes remain essential but the replay control provides no evidence of useful lifetime-specific adaptation. The four-unit genome was the strongest of these three runs. Only one evolution seed was tested.

### V23 squared-ReLU writer

The four-unit policy retains 124 writable parameters. The inherited writer reads all 124, the 17 observations in v22 units, six previous actions, previous reward and a constant. Its 149 × 32 affine layer precedes squared ReLU and a signed 32 × 124 linear readout. The 8,860-parameter genome includes the policy and both writer matrices. Raw updates lie in the span of at most 32 fixed readout directions. The policy is retracted to its inherited norm after each residual. This comparison changes writer inputs and capacity along with activation.

Jobs 1167–1170 ran at parallel limit 1. Three checks passed. The 125-generation seed-1 run reached 954,808 steps/s. On 64 matched native lifetimes the transmitted winner scored 101.00 weighted at horizon 64 and 2068.41 at horizon 1000 versus 84.67 and 1777.52 for v22 width four. Zeroing only the direct reward input to the writer reduced short return to 43.12. Blocking direct policy-weight input reduced it to 0.51. No writes scored −0.97. Using another lifetime's entire weight sequence scored 90.31, a loss of 10.42 ± 1.34 paired SE on episodes 2–5. Transferring only episode-start weights scored 101.17 and resetting every episode scored 101.71. This supports feedback within episodes. It gives no evidence of useful accumulation across episodes.

Run directory is `runs/HCNewton64-torch32__v23_relusq__1__1797054510`.

### V24 and v25 native return reporting

Jobs 1172–1178 used parallel limit 1. V24 reproduced all 125 v23 generations. The extension to 1000 generations peaked at 2224 native fifth-episode return at generation 170 and ended at −7.61, despite a 64-step final episode of 129.37. The v24 event streams were repaired from saved native evaluations with the originals archived under ~/.local/state/cleanrl/original-events. The two original series were verified through the live TensorBoard API. V25 reproduced all 125 generations and native evaluations while logging the native return during training.

The main chart uses the raw fifth episode, averaged over 16 native 1000-step monitoring lifetimes at every fifth generation. The checkpoint is the monitoring center. The 64-step final episode is short64/final_episode_return. Only training lifetime scores enter the optimizer. Native assessments are batched in groups of five checkpoints. Their time is included in throughput but their extra transitions are excluded from the training step count.

### V26 mirrored ES as the outer optimizer

Jobs 1179–1185 used parallel limit 1. Five tests passed. Both runs use 64 mirrored pairs, mutation SD 0.06, Adam rate 0.035, seed 1 and the same ReLU² writer as v25. Adam takes one step per generation. In reset mode it updates all 8,860 parameters. In carry mode it updates 8,736 writer parameters. One dedicated unperturbed lifetime supplies the next 124 acting weights. Both v26 arms use 10.96M training and monitoring steps versus 10.88M for v25, with different training reset sequences. The native comparison uses the same starts.

| Method | Gen 60 | Gen 125 | Highest sampled | Mean across 25 evaluations |
|---|---:|---:|---:|---:|
| Survivor selection | 1102 | 2042 | 2042 | 1066 |
| ES + Adam, reset | 2304 | 1639 | 2304 | 1053 |
| ES + Adam, carry | 2433 | 2801 | 2885 | 1889 |

In 64 short lifetimes, hiding reward directly from the carry writer reduced weighted return from 136.32 to 62.70. On episodes 2–5, live beat replayed donor weights by 7.00 ± 0.95 SE, but resetting weights each episode beat live by 1.23 ± 0.38 SE. These tests show useful within-episode feedback. They provide no evidence of beneficial learning across episodes. All results are conditional on one evolution seed.

### V27 extended meta-optimization and paired episode reporting

Jobs 1186–1191 used parallel limit 1. Job 1186 backfilled short and full paired changes in v26 carry. Job 1187 verified pairing and writer contracts. Jobs 1188–1189 ran carry and reset respectively. Native charts show fifth-episode scores for 16 common physical starts at every fifth generation. The first batch is logged at generation 25 and subsequent evaluation batches cover at most 125 generations. The short scores are collected every generation. For each of short64 and native1000, ep_2_minus_previous through ep_5_minus_previous are paired means across monitoring lanes. Their _se tags measure variation of the within-lifetime differences. The shorter horizon also retains adaptation/episode_2_minus_previous through adaptation/episode_5_minus_previous. The fixed-size score array avoids serializing all past generations repeatedly. Only populated rows should be analyzed during an active run.

V27 carry reproduced all short and native v26 scores through generation 125. Carry ran at 688,352 total training and monitoring steps/s, including wall time for native evaluations, or 7.85 generations/s versus 6.93 for v26 carry.

**Interpreting carry.** Job 1190 compared the generation-135 native chart peak to generations 500 and 2000. Independent of the chart, the interventions use 64 held-out native starts. Full scores below are the first 1000-step episode, short scores are weighted five-episode returns.

| Intervention | Gen 135 short | Gen 135 full | Gen 2000 short | Gen 2000 full |
|---|---:|---:|---:|---:|
| Live | 138.95 | 2924 | 181.91 | 380 |
| Replay actions from an independent start | 96.44 | 500 | 89.58 | 113 |
| Replay weights from an independent start | 130.05 | 1144 | 138.48 | 193 |
| Freeze acting weights | −2.92 | −62 | −1.24 | −10 |
| Remove direct writer reward | 60.94 | 149 | 64.58 | 351 |
| Remove direct writer previous action | 90.61 | 1400 | 118.52 | 2523 |
| Reset acting weights every 64 steps | 139.30 | 1946 | 182.91 | 350 |

The strongest early motor autocorrelation for lags 3–32 is at eight steps for all three checkpoints. At generation 135 the average forward velocity was 2.27 m/s over the first 64 steps and 3.05 over the last 500. At generation 2000 it was 3.00 and 0.00. All 64 final-policy bodies averaged under 0.2 m/s in absolute mean speed during the last 500 steps. The late policy's early speed is rewarded in training, but stability at later ages contributes nothing. Live control benefits from its own within-episode experience. Transferring weights at the physical resets had little effect on the short score.

Job 1191 isolated the timing of the previous-action effect in carry. At generation 2000, removing that input only from the writer starting at step 64 raised mean first-episode return from 380 to 1907. Starting at step 96 yielded 1047 and starting at 256 yielded 437. The step-64 intervention hurt generation 135 (2924 to 1572).

**Reset across 2000 generations.** Job 1189 reset acting weights to the evolved initialization between generations and retained writes across the five episodes. In each of the last 100 generations, mean short return rose from episode one to five. The five means across this window were 184.5, 195.7, 197.2, 197.3 and 197.4. Native fifth-episode return peaked at 2584 at generation 1830 and ended at 686.

Job 1192 compared 64 held-out lifetimes at the same starts. Entries are mean 64-step returns over episodes two through five. Erase restores the initial acting weights at each episode boundary. Donor substitutes the weights reached by the same genome in an independent lifetime at that boundary. The last column gives the paired mean and standard error across lifetimes.

| Generation | Live | Erase | Donor | Live minus erase |
|---|---:|---:|---:|---:|
| 1750 | 195.25 | 187.78 | 194.88 | 7.47 ± 1.02 |
| 1830 | 196.93 | 184.48 | 198.09 | 12.45 ± 1.36 |
| 2000 | 198.01 | 190.03 | 198.49 | 7.97 ± 0.90 |

The benefit transfers between lifetimes. A repeatable warmup and learning something common to the same HalfCheetah dynamics are both compatible with this result. Job 1193 repeated the live versus erase comparison over five native 1000-step episodes at generation 1830 on 64 starts including the 16 chart starts. Episode five scored 2341 versus 2316. The paired advantage over episodes two through five was 6 ± 98 (one standard error). The full-length test lacks the precision to resolve a small benefit. Jobs 1188–1193 each used a parallel limit of one.

### V28 continuation and V29 throughput

Job 1194 continues v27 reset from generation 2000. Replay reconstructs ES noise, Adam moments and reset RNG from the old score array, checks the pre-update center at the last saved generation for exact equality, then applies that generation's update. The continuation copies the score prefix. Its native archive, event file and checkpoints cover the new generations only. Resume from a completed reset run with a final checkpoint. Job 1203 was replaced in the queue before launch by v29 job 1206, which continues from 4500 to 12000. Jobs 1194–1202 and 1204–1210 used limit 2.

The training physics and policy accounted for 71% of v27 reset wall time. In job 1195, reducing the launch width alone saved about 10%. Job 1197 moved the worst-case 54 constraint rows per body into workgroup shared memory. Two bodies per group performed best in this sweep. The solver still runs five ticks per control and uses the original FP32 arithmetic and convergence tests. Job 1204 measured median complete short lifetime time at generation 3015 over ten alternating pairs, 96.07 ms original versus 45.49 ms local, with identical scores. Reproduce with scripts.weight_belief.benchmark_writer_blocks and a center checkpoint.

V29 also overlaps a single native evaluation batch with training. The evaluator owns separate buffers, graph, stream and simulator. The training thread captures and caches graphs, checks the worker result, publishes the evaluation and drains the last batch before reporting throughput. The parallelism leaves all starts, native checks, 65 writes per short episode, optimizer settings and perturbations intact.

| Generations | Reference job | V29 job | Reference steps/s | V29 steps/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 1–400 | 1189 | 1198 | 653145 | 1185336 | 1.81× |
| 2001–2400 | 1194 | 1200 | 675647 | 1191396 | 1.76× |

Training loop timings include final native evaluation and exclude startup and history replay. Both 400-generation windows ended on evaluation boundaries. External machine load varied. All 1,096,000 short episode returns and 12,800 native episode returns across the two windows matched exactly. Job 1199 passed seven tests and job 1201 passed nine, including odd-batch contact pressure, native evaluator reuse, and RNG preservation.

### Reading the policy weights

The writer sees all 124 current acting coefficients plus 25 other inputs. Its 8736 inherited coefficients remain constant within a lifetime. In jobs 1196, 1202 and 1205, only the inputs to the writer were changed. Each policy still acted with its own weights and added its own residual. Peers were reciprocal pairs among 64 independent starts at the same age and with the same genome.

At generation 1830, weighted short return was 196.01 live, −14.33 reading the initial policy throughout, 3.84 reading zeros and 193.54 reading a peer. The median raw write norm was 5750 times the acting radius. The sphere projection consequently makes the new direction depend almost entirely on the writer output at typical steps. Three principal directions explained 83.8% of centered weight variance. At generation 3015 the raw ratio was 15573, peer cosine was 0.9983, and the strongest lag from 1 to 16 was nine steps (cosine 0.9906). These are statistics from the short lifetimes.

Job 1205 measured first native episode returns over 1000 steps. The time switch applies to the writer reading W at the indicated control index, starting at zero. The action emitted at that index uses the old W. SEs for differences group both directions of the swap together.

| Generation | Live | Peer throughout | Peer only before 64 | Peer from 64 onward |
|---|---:|---:|---:|---:|
| 2690 | 2968 | 1982 | 3066 | 2047 |
| 3015 | 3053 | 1892 | 2893 | 1933 |
| 3500 | 2274 | 1364 | 2259 | 1412 |

At generation 3015 the peer-from-64 loss was 1121 ± 89 paired SE. The early swap cost 161 ± 128. The late dependence is consistent with individualized feedback to keep the gait synchronized with the body. This intervention cannot separate motor memory from learning a better policy. In particular, switching to a peer creates inconsistent sensory and weight inputs. Evaluate long-term learning separately with physical resets and matched erase controls.

### Derivative access and follow-up timing

For a fixed genome every raw write lies in the span of the 32 readout rows. Adding W and rescaling preserves membership in the span of those rows and W0. Job 1208 (scripts.weight_belief.writer_jacobian) differentiated all six action coordinates with respect to the acting weights at fixed policy input on 5120 states per checkpoint. Remove the radial component of each gradient, then project onto the 33-dimensional span. The ratio of summed squared norms was 28.0%, 24.2%, 26.3%, 23.4%, and 24.0% at generations 5, 1830, 2000, 3015 and 4500. The restricted action Jacobian had median rank six at each checkpoint. This does not estimate the fraction of achievable reward. It ignores nonnegative coefficients, recurrence and whether the writer knows which direction is good.

Job 1207 tried single-step graphs versus eight controls per replay. All 400 resumed generations and native checks agreed exactly, but measured throughput was 645720 steps/s while sharing the GPU with another fast run. The concurrent v29 run also slowed substantially, so this does not isolate a scheduling effect. Job 1209 tested loop unrolling, line search caching and an explicit early exit in the absence of constraints. Best median 47.17 ms versus 47.67 ms baseline. Job 1210 embedded the model constants at compile time. This changed returns, so it was rejected. The long run retains v29.

### V31 final-only selection and V32 kernels

Job 1212 completed 2000 generations at 1736063 training and monitoring steps/s. Job 1214 continued through 8000 by replaying the final-only ES updates from saved scores, checking the historical center, and drawing the next reset sequence. The fifth 64-step episode reached 254.9 at generation 8000. The fifth native episode at that center returned 412.1. The two horizons are distinct objectives. The first four short episodes influence selection solely through the weights left for episode five.

In job 1213 removing physics from the captured v29 rollout at the generation-3015 center still took 29.52 ms versus 44.33 ms. Job 1215 found the small batched products exactly match FP32 serial fused multiply-add for this device. V32 replaces the compiled training forward with an HIP writer, Triton actor and a separate normalization kernel. Native MuJoCo evaluation uses the original policy. The two-wave reduction matches the archived training graph on this gfx1201 stack. A different compilation context inside pytest can produce a one-wave reference and move weights by about one FP32 ulp. That error grows during a rollout. Compare the production trajectory to archived scores in addition to the unit tests. Job 1222 used one wave and failed that comparison. Job 1223 isolated the reduction difference. Job 1224 used two waves and matched all 548000 short returns and 6400 native returns through generation 400 of job 1212.

### V33 previous-decision inputs

V33 gives the writer the preceding 24 nonconstant inputs and four hidden activations (compact). Full adds the preceding 124 acting weights. The new action and reward already enter the next decision. At a reset, only the acting weights survive. The optional time input is 1, 0.75, 0.5, 0.25, 0 across episodes, constant inside each episode. The same schedule applies to 64-step and 1000-step evaluations. Neither policy nor writer receives derivatives. Changing encoder size also changes initialization, perturbation geometry and the ES random stream. These runs compare whole architectures on one seed.

| Job | Writer history | Countdown | Fifth short | Fifth native | Throughput (M steps/s) |
|---|---|---|---:|---:|---:|
| 1212 | none | off | 230.0 | 841 | 1.80 |
| 1228 | compact | on | 162.1 | 641 | 1.27 |
| 1229 | compact | off | 221.9 | 794 | 1.39 |
| 1230 | full | on | 175.3 | 186 | 1.28 |
| 1231 | none | on | 154.2 | 882 | 1.33 |

Fifth short averages generations 301–400. Fifth native averages 20 checkpoints at generations 305 through 400. Throughput includes full-length checks through generation 400. The countdown-only arm had a large first-to-fifth native gain (298 to 882), with a low first episode. The useful criterion is absolute fifth-episode performance.

### Matched speed and length transfer

The isolated 400-generation jobs 1234 (v31) and 1226 (v32) measured 1520003 and 1920445 steps/s, respectively, including drain of the final evaluation batch. The 1.26× ratio excludes setup. The two runs produced identical float64 per-lane short and native scores. Job 1233 passed seven tests including history consumption on the second decision. Jobs 1211, 1214–1225 and 1227 used parallel limit 2. Jobs 1212, 1213, 1226 and 1228–1235 used limit 1.

Job 1232 changed the length of the first four native episodes and measured episode five over 32 common starts. At generation 8000, the first 64 steps of episode five scored 248.5 after four episodes of 64, 234.6 after 63, 246.2 after 65, 184.3 after 96 and 221.2 after 1000. With the original four 64-step episodes, age 64–127 earned another 267.9 and ages 128–999 earned only 15.0 combined. At generation 120 those three segments earned 195.7, 268.4 and 1816.6. Both reset timing and late physical stability matter.

Job 1235 (v34) varies each episode independently from 40 through 256 steps with shared lengths across all candidates. The last episode's total return remains the sole selection metric. Only reporting uses return per step for adjacent changes because episode lengths differ. Native evaluation remains five episodes of 1000 steps, with no clock or additional history inputs. Use native scores for cross-horizon comparison.

### Local writes, lifetime length and visible time

All arms use seed 1, fifth-episode native evaluation over 16 fixed starts at 1000 steps per episode, and train on raw final-episode return. Training lengths vary independently from 40 through 256 steps. V34 hides time and always trains on five episodes. Job 1235 completed 2000 generations with a peak fifth return of 6342 and final of 4443.

V35 uses the same five-episode schedule and 124 acting coefficients. A shared rule computes a scalar update at each coefficient. Its 32 preactivations sum an affine projection of experience and the whole policy, computed once per lifetime lane per step, and a learned linear map of local weight, input activation, output activation and layer indicator. The same scalar readout follows squared ReLU at every coefficient. All 5052 inherited parameters evolve. The HIP implementation avoids materializing a 124 × 32 intermediate per lane.

V36 changes only training episode count to a uniform draw from three through seven per generation. V37 adds two writer-only fields. Episode index i of E receives 1 − i/(E−1), control t of T receives 1 − t/(T−1), both zero-based. The terminal feedback write sees zero remaining control time. Withholding both fields in a matched 151-input model controls for the additional parameters and initialization. Native evaluation uses E=5 and T=1000. Even a normalized countdown can reveal length from the size of consecutive changes.

| Job | Method | First | Fifth | Endpoint fifth | M steps/s |
|---|---|---:|---:|---:|---:|
| 1235 | V34 fixed count | 4739 | 4970 | 5393 | 2.74 |
| 1239 | V35 local writer | 2879 | 2888 | 2888 | 2.68 |
| 1237 | V36 hidden 3–7 | 3095 | 3213 | 1862 | 2.49 |
| 1241 | V37 visible 3–7 | 2246 | 2927 | 3338 | 1.61 |
| 1242 | V37 masked 3–7 | 3891 | 4334 | 4911 | 1.72 |

First and fifth are the native means across the last 20 checkpoints through generation 400. V34 had further training after the comparison point. The V37 arms matched every episode length, native start and step. Their slower throughput includes a different implementation (Inductor versus the specialized kernels). Jobs 1236, 1238 and 1240 tested the count schedule, local writer and clocks. Jobs 1235 through 1244 used parallel limit 1.

Job 1243 traced the learned updates on 16 short lifetimes. After normalizing write directions and subtracting their mean, 99% of variance at generation 400 lay in four principal components for V35 and nine for V34. Lifting the fixed linear constraint did not lead to a higher-dimensional update distribution here. This does not establish why performance plateaued.

Job 1244 re-evaluated the visible writer at generations 300, 325, 350, 375 and 400 on the same starts, zeroing selected clock rows of the encoder. Mean fifth return was 3227 with both, 3139 with only step time, 2595 with only episode time, and 2792 with neither. This tests dependence after training. A masked input at inference can be out of distribution. These interventions do not predict the result of retraining with only one clock.

### V38 fixed five-episode V37

Jobs 1245 and 1246 retained V37's writer, clock encoding and masked control, and used exactly five episodes per generation. All 2000 training lengths, evaluation steps and native starting seeds matched V34 through generation 400. Both seed-1 runs completed 81581856 training and monitoring steps. Native returns below use 16 starts, five episodes of 1000 steps, and the last 20 checkpoints for the means.

| Writer inputs | First mean | Fifth mean | Fifth at generation 400 | Peak fifth |
|---|---:|---:|---:|---:|
| Visible | 4075 | 4036 | 3784 | 4827 |
| Masked | 3851 | 3928 | 4081 | 4469 |

At fixed count the late mean gap was +108 for visible clocks. The endpoint favored masked clocks. At variable count the late gap was −1407. Changing count changes the training lengths and reset stream across generations. The single-seed results do not establish a general advantage for clocks.

Job 1247 reproduced the visible fifth returns exactly at generations 300, 325, 350, 375 and 400. On those checkpoints, mean fifth return was 4121 with both clocks, 4039 with only step time, 3875 with only episode time, and 3753 with both removed at evaluation. Job 1248 exposed an incorrect test expectation for the episode counter. It starts at −1 before the parent reset, so it ends at five. Job 1249 repeated the corrected tests. All jobs 1245–1249 used parallel limit 1.

### Why the shared local writer plateaued

V35 uses a symmetric local rule. If the incoming and outgoing weights of two hidden units coincide, they have identical activations, local inputs and global context. Their subsequent writes must coincide too. The architecture permits the four hidden units to collapse to copies of one unit.

V39 adds learned, inherited 32-component identities per coefficient before the shared nonlinearity. Its masked control retains the extra coefficients and noise but omits their contribution. V40 uses V35's shared local transform followed by weight-specific output coefficients, so suppressing the four local channels recovers V34's global functional form. Each control matches its own variant's genome size and initialization. Job 1250 tested V35 and V39. Job 1253 also checked the individual readout. All jobs 1250–1258 used parallel limit 1.

All six runs used the same 400 length schedules and native starts. Fifth native episode means over generations 305–400 were 4970 (V34), 2888 (V35), 3536 (V39 identity, job 1251), 2840 (V39 masked, job 1252), 3974 (V40 local, job 1254) and 3551 (V40 masked, job 1255). A single seed cannot establish whether these gaps generalize.

Job 1256 found a missing glob for an unfinished checkpoint. Job 1258 repeated the analysis after training. At generation 400, replacing each of 31 rows with its four-column mean would remove 75.03% of normalized squared acting weight magnitude in V34, 0.00257% in V35, 7.22% in V39 identity and 80.83% in V40 local. This statistic uses five short episodes on 16 lanes.

Job 1257 tested generation 400 over 32 separate native starts. Each intervention ran for all five episodes. Tying means using the four-column means during action selection only, leaving internal weights untied. Peer actions come from another live lane at the same age. Erase restores initial acting weights on physical reset. Zero reward withholds feedback from both policy and writer while still scoring actual rewards.

| Fifth return | Live | Tie | Peer actions | Erase | Zero reward | Freeze writes |
|---|---:|---:|---:|---:|---:|---:|
| V34 | 5416 | −157 | 5499 | 5174 | 3432 | −290 |
| V35 | 2901 | 2899 | 2742 | 2878 | 1757 | −4 |
| V39 identity | 3625 | 3637 | 3473 | 3604 | 1499 | −36 |
| V40 local | 4065 | −1 | 642 | 4049 | 2516 | −141 |

Every V35 fifth-episode command had all six components exactly equal over 32000 decisions. The first strong steady action autocorrelation peaks were at lags 5, 4, 4 and 6 respectively. V40 local depended strongly on matching control to the individual trajectory, while erasing writes on physical reset cost 16 ± 199 paired SE. This supports feedback control within an episode. A long-horizon learning mechanism remains unverified.

### V40 extended run

Job 1259 replayed the first 400 generations with identical training and native scores, then continued through 2000. V40 and V34 used identical lengths, starts and evaluation steps. Mean native fifth return on the last 20 checkpoints was 4444 vs 5563, peak 4819 vs 6342 and endpoint 4170 vs 4443. V40's last 20 episode means were 3043, 4348, 4394, 4267 and 4444. Job 1260 measured the generation-2000 policy on 32 independent native starts. Episode five returned 4007 live, 3055 with acting weights reset each episode, 76 without reward feedback, 385 with peer actions, and 207 without local signals. The live-minus-reset estimate was 951 ± 480 paired SE. Both jobs used parallel limit one.
Averaging episodes two through five within each lifetime, retaining the writes added 942 ± 198 paired SE, positive on 28 of 32 starts. This measures retention benefit, without distinguishing warmup from individualized adaptation.

### V41 random initial direction and hidden actuator strength

V40 retracts the full 124-dimensional acting vector to a single sphere. The radius is set at birth by the initial vector norm, and stays fixed for that lifetime. The inherited center radius was 1.85 at generation 5, 4.77 at generation 200 and 5.93 at generation 400. It is therefore important to separate randomizing direction from changing the scale of the acting network.

V41 keeps the same genome and perturbation layout. The random-weights treatment draws a uniform independent direction on the sphere for each trial and monitoring lifetime. Only the norm of the initial 124 entries affects the resulting policy. The motor treatment scales each motor independently by a uniform gain in [0.5, 1], constant across all five episodes. Multiplying the control before applying it is equivalent to reducing the corresponding motor gear for this bounded action space. The control cost is corrected back to the original command in the reward and feedback. The agent sees its last command, without a direct gain observation. Shared trial draws keep the ES comparisons paired. All arms retain V40's final-only selection, reset sequence and variable lengths.

Jobs 1261–1265 used parallel limit one. Job 1261 passed both tests. Jobs 1262–1264 trained the three interventions. Native charts use unmodified physics with the arm's initialization rule. Job 1265 evaluates the generation-400 centers on 32 new hidden gain settings with matched physical starts. For a transplant each donor begins with the same initial acting weights as the recipient. The two donors share a separate start sequence and differ only in gains. Transfers follow terminal feedback and precede the next decision.

| Treatment | Standard native fifth, last 20 | Held-out gains fifth, generation 400 | Live minus erase | Same minus different gain donor |
|---|---:|---:|---:|---:|
| V40 | 3974 | 2338 | 34 ± 26 | −2 ± 2 |
| Random direction | 2671 | 2120 | 90 ± 65 | 1 ± 1 |
| Random gains | 14 | 2426 | 7 ± 116 | −109 ± 73 |
| Both | 67 | 1749 | 46 ± 106 | −86 ± 78 |

The last two columns average episodes two to five within each of 32 matched blocks and give one paired standard error. All training lengths and standard native starts matched across arms. On this single seed, random gains produced a large gap between nominal and randomized physics. A transplant from a donor with matching gains did not reliably beat one with different gains. These results give little evidence of retained gain-specific learning. They do not exclude within-episode adaptation.

### V42 action noise and V43 weight noise

V42 uses the SepClip control head. For each motor the two outputs are α and β, each 1 + softplus(logit). The conditional mean motor command is (α − β)/(α + β). The sampled command has this same expectation up to endpoint clipping, with variance 4αβ/((α + β)²(α + β + 1)). A rollout under the mean can have quite different expected return because the physics and subsequent writes depend on the realized command. The local output activation is the corresponding concentration. The realized command enters the next step as usual. Four extra writable gains optionally multiply independent Gaussian innovations before the hidden tanh. Those hidden activations also feed the local write.

All four arms allocate 152 writable entries. Each mirrored candidate receives the same underlying random streams on a given trial. Seeds differ between trials. Native evaluation uses fixed noise streams across checkpoints for each of 16 fixed starts. Jobs 1267–1270 used seed 1 and parallel limit one. Mean native returns over generations 305–400 at five-generation intervals follow.

| Action | Hidden noise | Episode 1 | Episode 5 |
|---|---|---:|---:|
| Sample | On | 728 | 709 |
| Sample | Off | 582 | 624 |
| Mean | On | 3040 | 3096 |
| Mean | Off | 1841 | 3213 |

V43 uses V40's deterministic tanh motors and 124 acting weights. After the usual write and projection, a learned affine head reads the resulting weights, current command, observation and reward. It emits log odds relative to a zero-head reference cosine of 0.995. If the resulting odds are q, concentration is 123q. Sample one joint direction about the proposed axis with cosine 2u − 1, u drawn from Beta(61.5 + concentration, 61.5), and an independent uniform tangent. Restore the birth radius. This affects future decisions only. The terminal feedback write also samples a direction and the head sees the terminal command even though that command is discarded. The masked arm includes all 149 additional genes to match the ES random stream.

The metric writes/rms_noise_fraction is the square root of the average conditional expected squared chord distance divided by squared birth radius. At the reference cosine it equals 0.10. Actual spread depends on the randomly initialized head from the first step. This samples perturbations to a learned state. No posterior calibration is assumed.

Job 1271 extended sampled Beta without Gaussian noise to generation 2000. The first 400 training generations reproduced exactly. Fifth returns averaged over the preceding 20 checkpoints rose from 624 at generation 400 to 2213 at 1200 and 2613 at 2000. Job 1276 replayed six checkpoints and matched saved native returns. Along sampled trajectories, RMS conditional motor standard deviation fell from 0.377 at generation 400 to 0.242 at generation 2000 while the inherited acting radius rose from 11.52 to 25.07. The same generation-2000 weights achieved 2610 sampled and 3547 when executing the mean on the same starts. This identifies an execution cost for that checkpoint. It does not measure whether sampling helped train it.

Jobs 1266 and 1273 passed the initial three and combined six contracts respectively. Jobs 1272 and 1275 were cancelled before starting to prioritize stochastic policies. All jobs used parallel limit one.

V43 job 1274 reached 4848 native fifth return over generations 305–400, with first return 4778, at 2.54M training SPS including evaluation. Training monitor RMS noise fraction averaged 5.28%, 2.67%, 4.23% and 1.83% over successive 100-generation blocks. This is a strong controller with little visible improvement between episodes. Its architecture differs from V42, so the comparison cannot isolate the effect of where noise enters. Job 1277 runs the same stochastic writer for 2000 generations.

### What the stochastic writer retained

Job 1277 finished at 4473 mean native fifth return over the last 20 checkpoints. Job 1279 ran scripts/weight_belief/interpret_psd.py on 32 fresh paired lifetimes at generations 400, 1200 and 2000. Job 1280 ran scripts/weight_belief/psd_timing.py at generation 2000 on another 96. All used limit one. Job 1278 was replaced before launch to resolve the future checkpoint path.

At generation 2000 the first two writes were small in random displacement. On the third, 96/96 had a random displacement exceeding 0.1 birth radii, and 92/96 exceeded one radius. The median was 1.386 radii, near a right angle from the proposed direction. The median lifetime spent 99.38% of squared random displacement in its first 100 calls. One lifetime accounted for 54.8% of the entire sample's squared displacement after step 100 as a fraction of total squared displacement across all calls. It had 512 displacements above one radius during a poor fourth episode (201 return). Aggregate RMS can hide this concentration.

Averaging episodes 2–5, retaining weights beat erasing them by 411 ± 157 (96 paired lifetimes, one SE). Omitting the first ten draws gave live minus intervention of −105 ± 125, omitting displacements above 0.1 radii gave −141 ± 151. In the smaller probe, replacing carried weights with a peer's live weights gave +35 ± 245 for keeping one's own. The fifth episode motor autocorrelation at lag five after centering per joint and lane was 0.908. Freezing the acting weights yielded −496 versus 4184 live on episode five. The intervention removing all reward feedback affects both actor and writer, so cannot isolate credit assignment. These results support useful recurrent state, with unclear evidence for selecting random updates based on their returns. Individual checkpoints and fixed physics limit generalization.

### V44 actor-only inheritance

Only the 124 birth actor coefficients are inherited. Draw the full V43 writer and PSD head at random per lifetime, sharing them across mirrored candidates within each trial. Keep the writer unchanged for all five episodes. Job 1281 passed both inheritance tests. Job 1282 ran 400 generations, seed 1. Job 1283 compared centers on the same 16 native starts and writers. All used parallel limit one.

At generation 5 the acting radius was 1.592, RMS motor command 0.1122 and native fifth return −8.11. At generation 400 these were 0.270, 0.0042 and −0.60. Permuting the final actor coefficients at fixed norm left fifth return at −0.60 to two decimals. Restoring the generation-5 norm on the final actor brought it back to −8.11. Evolution learned to attenuate the effect of the random writer. This tests independent random writers only. An actor that also generates its own update would still have a heritable update mechanism.

### V45 shared self-modification and V46 timescales

V45 has 160 genes. One 40 × 4 matrix processes global experience and per-edge queries. Rows 0–24 encode experience, 25–31 encode local weight, source, destination and four position features, 32–37 emit motor commands, 38 emits a scalar write per query and 39 controls Power Spherical concentration. All writes use a simultaneous snapshot. The birth-rule control reads the birth matrix for the query computation and concentration, keeping current activations and local coefficient values. In this control the 36 local and meta coefficients still occupy space on the sphere even though the live copies no longer parameterize the update. The comparison changes both update dynamics and spread control.

Jobs 1284–1287 tested the formula, trained self and birth-rule versions for 400 generations and ran interventions. On native episode five across the final 20 checkpoints the scores were −0.8 self and 2381 birth-rule. At the final self-trained checkpoint, 28.8% of squared weight norm lay along the uniform direction, mean cosine with birth was 0.041 and action RMS 0.026. Switching a birth-trained genome to self-modification gave 96.2% uniform power, a different failure from the one seen after training with self-modification throughout.

V46 varies two scalars in the same kernel. The write scale multiplies the raw learned displacement before projection. The noise setting gives RMS displacement as a fraction of the sphere radius when the concentration logit is zero. The actual logit remains self-modifiable. Job 1288 checked parity at original scales and the intervention formulas. Jobs 1289–1291 trained both changes, noise only and write only. All jobs used limit one, seed 1.

| Write scale | Base noise RMS | Short episode 5 reward per step | Native first | Native fifth |
|---:|---:|---:|---:|---:|
| 1 | 0.10 | ≈0 | −0.4 | −0.8 |
| 1 | 0.01 | ≈0 | −0.3 | −0.8 |
| 0.001 | 0.10 | ≈0 | −0.2 | −0.7 |
| 0.001 | 0.01 | 3.69 | 4396 | −104 |

Short values average monitoring rates over generations 301–400. Lifetime lengths averaged 749 steps and episode five started after 598 steps on average. Native values use 20 checkpoints and 16 fixed starts with 1000 steps per episode. With both scales reduced, native episodes two to four averaged 3306, 1462 and 298. This is strong early control with a large extrapolation failure.

Job 1292 reproduced all initial 400 generations of birth-rule scores exactly and reached 2977 native fifth over generations 1905–2000, versus 2742 first. Job 1293 replayed the generation-400 v46_both center across the same 16 starts. It succeeded after replacing a host index list with graph-safe slices. The skipped dependency 1294 was resubmitted as 1295. All used limit one.

| Same generation-400 genome | Native fifth |
|---|---:|
| Original scales | 32 |
| Reset acting matrix at each boundary | 4896 |
| Freeze all writes at birth | 4916 |
| Write multiplier 0.00015 | 4009 |
| Base noise RMS 0.00387 | 82 |
| Both slower scales | 4943 |

The slower scales reflect the approximate 750/5000 lifetime ratio for coherent writes and its square root for independent diffusion. This diagnostic changes inference only. The trained controller had a four-step action cycle early on. Mean forward velocity declined from 5.34 to 0.50 across the five episodes as cosine with birth fell from 0.992 to 0.326. RMS weight displacement per call increased from 0.0031 to 0.0192 birth radii. With both slower scales, fifth cosine was 0.990 and speed 5.34. The strong frozen score limits claims of useful optimization within a lifetime.

Job 1295 independently trained at the slower scales. Last 20 native checkpoint means were 2481, 2144, 1365, 1036 and 737. The 4943 replay result did not transfer to fresh training.

### Birth-rule interpretation

Job 1298 reproduced all 400 generations of v46_both, including native evaluations, then reached 3270 first and −445 fifth over the final 20 checkpoints through generation 2000. Jobs 1299–1301 evaluate v45_birth_long with 64 new lifetimes per probe, seed 1, parallel limit one. The following results refer to the generation-2000 birth-rule center. Errors are paired standard errors over lifetime blocks, grouping reciprocal swaps together.

In birth_behavior.py live return averaged 2963 in episode five. Erasing the live matrix at each boundary cost 35 ± 13 over episodes 2–5. Swapping it at each boundary with another live lane gave live minus swap of −6 ± 4. Freezing the matrix after the first episode cost 2946 ± 46. Masking the reward row of the fixed rule cost 698 ± 21. Reward still entered the actor and local source features. Replacing reward with a peer's cost 121 ± 7. These are feedback interventions, not evidence of value estimation. Centered motor commands had 0.988 lag-three correlation after step 128.

In birth_feedback.py the reward delay penalty varied by gait phase. One and four extra steps hurt more than two and five. Under unseen motor strengths drawn independently from [0.5,1] per motor and held for life, live exceeded reset by 14.6 ± 3.4 over episodes 2–5, with 12.7 ± 1.4 in the first 50 steps. Replacing boundary weights with a donor's from matching versus different motor settings gave −4.5 ± 3.3. The test probes transfer under a shift from fixed training dynamics.

In birth_cycle.py all branches shared the live state for 150 commands in each episode. Return over the remaining 850 steps averaged 2552 live, 111 with a single held matrix, 25 repeating two matrices, 2176 repeating three, 951 repeating four, 2057 repeating six and 2167 replaying only three commands. Repeating just the three motor readouts while letting other weights evolve scored 2175. Three commands captured roughly 85% of remaining reward. Feedback still added 385 ± 8. These tests support a recurrent gait controller with a useful startup state and limited evidence for history-specific optimization.

### V47 blank motor coordinates and V49 mixed bodies

The V32 HyperTensor-24 champion in the neighboring bitlearn repository (runs/hc_ht24_v32/best_learner_genome.txt, generation 599) reports 301 first, 1364 last, 308 with matrix writes disabled from birth, and 740 with writes disabled after one episode. Its interpreter shares operations across coordinates, initializes matrix memory blank, feeds back previous actions at indices 17–22 and emits commands from these positions of a vector register. It also provides signed coordinate noise and vector operations including outer products. These audit contrasts support within-life acquisition on a single task. Its controller, fitness and evaluation procedure differ from ours.

V47 starts both the six output rows and six previous-command input rows at zero. The same 112 inherited parameters and ES layout apply to both arms. With symmetry enabled there are no per-motor positional differences. Antisymmetrizing the raw writes on those rows makes the learned proposal transform consistently under sign reversals. The sampled law respects the transformation in distribution, with random noise breaking symmetry within a lifetime. Job 1302 checked this property and the V45/V46 regression contracts. Jobs 1303 and 1304 ran 400 generations. Native mean fifth return over the last 20 checkpoints was −0.6 for symmetry and 2672 with ordinary addresses and writes. The latter's first return was 2683. Symmetry changes both the address information and the update function, so the contrast cannot isolate their separate effects.

V49 uses native MuJoCo for one randomly ordered task per generation, balanced in triples. The same task is held for both trials of every candidate. Hopper uses zero-padding and only its three applied actions feed back. Every lane gets its last observation and reward on termination. Subsequent padding is excluded from score and weight changes. Five episodes with variable caps train the same V45 birth rule. Only the fifth raw episode return enters selection. Task identity can be inferred from observations, especially padding, so success alone would not establish optimizer discovery.

### V50 adaptive alpha and V51 objective timing

V50 adds a writable four-coefficient readout on the current hidden state. Alpha = softplus(logit − 6.9072552373). It multiplies the entire proposed displacement before projection, while PSD concentration retains V46's separate 1% base RMS. The 164-coefficient fixed control ignores this readout and uses 0.001. V51 starts three further writable input rows at zero and trains on 3–7 episodes of 40–256 decisions. Inputs are elapsed decisions divided by total decisions minus one, analogous progress in this episode, and a binary final-episode indicator. Terminal feedback repeats the last decision's clocks. All arms use only the final episode for selection. The masked V51 control keeps the same 176-coefficient layout.

Jobs 1311 and 1314 passed formula, terminal and replay tests. Jobs 1312, 1313, 1315 and 1316 trained in the table order. Native fifth is the last 20 checkpoints through generation 400. The last three columns replay the generation-400 checkpoint alone under identical starts and random streams, with alpha generated normally, fixed to the live mean across all steps and lanes, or fixed to the original value. Jobs 1317, 1318 and 1320 ran those interventions. All jobs used seed 1 and parallel limit one.

| Run | Native fifth | Live | Mean alpha | 0.001 |
|---|---:|---:|---:|---:|
| V50 adaptive | 671 | 1608 | −242 | −536 |
| V50 fixed | 354 | 539 | — | 539 |
| V51 visible | 307 | 1441 | −589 | −589 |
| V51 masked | 2434 | 2129 | 579 | −260 |

The adaptive V50 short final rate averaged 3.07 vs 3.71 fixed over generations 301–400. The advantage on native evaluation is specific to the longer horizon on this seed. Job 1319 evaluated short lives over 64 held-out schedules with two matched starts per schedule. The V51 visible center scored −0.234 first and 3.300 final per step. Removing the score indicator alone produced 0.052 final, resetting weights immediately before scoring gave 3.003, freezing all writes gave 3.006 and zeroing reward feedback until the scored episode gave 3.316. The gain for retaining weights was 0.298 ± 0.037 paired SE. The masked policy scored 3.981 final versus 4.026 with weights erased. A scored-episode switch accounts for most of the visible jump. There is no clear evidence that earlier rewards produced that gain.

### V52 log-weighted selection with adaptive alpha

V52 keeps V51's visible clocks, adaptive alpha and three to seven episodes. Episode i among n has raw weight −log(1 − i/(n + 1)), normalized to sum to one. The same coefficient is passed to the shared network at every decision and terminal write in the episode. Native evaluation always reports unweighted fifth return and uses the five coefficients 0.04371, 0.09720, 0.16617, 0.26337 and 0.42954. Job 1321 passed three contracts, including exact parity with V10 at n=5. Job 1322 trained through 2000 generations on seed 1. Native fifth averaged 4855 over the final 20 checkpoints. Job 1324 checked retention on 64 fresh short schedules. Job 1325 replayed native evaluation at generations 400, 1000 and 2000. All used parallel limit one.

At generation 2000 the native fifth scores were 5710 live, 5459 with a constant 1 (outside the training distribution), 5615 with the fifth coefficient throughout, 5349 with the binary final-only schedule, 5817 resetting weights at every boundary, 5765 freezing writes and 3873 suppressing reward feedback before episode five. The live advantage over constant 1 was 251 ± 435 paired SE. The apparent cost of removing earlier reward cannot establish beneficial adaptation when erasing earlier writes works equally well. On short schedules, carrying weights into the final episode gained 0.089 ± 0.050 reward per step at generation 2000 compared with −0.050 ± 0.030 at generation 400. This small improvement warrants replication.
