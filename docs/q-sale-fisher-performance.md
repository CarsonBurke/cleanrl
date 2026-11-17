# Fisher Q critic performance study

**V19 completed its 8M-step validation:** final return **10,249.21 ± 353.25**,
against V18's **9,609.96 ± 124.25**. All 28 CUDA contracts passed. The selected
critic execution design measured 1.333x faster in paired component trials.
These are single-seed learning results; the higher score has no established
causal explanation yet.

The optimization target is the fresh on-policy Fisher trainer in
`cleanrl/ppo_continuous_action_q_sale_pathwise_fisher_v18.py`. Its completed
8M-step HalfCheetah-v4 run returned **9,609.96 ± 124.25** over the last 20
episodes. This is one seed; the interval measures episode variability.

V19 preserves 1,024 critic Adam updates of 256 rows per rollout, the 64,000-row
target clock, ten actor gradient passes, 80 masked CG iterations, and the joint
0.03 KL limit. The actor, Fisher products, objective, SALE architecture,
priorities, rewards, optimizer rates, and floating-point precision are unchanged.
New files preserve the frozen V18 implementation and its checkpoints.

## Where the time goes

The last 100 V18 rollout intervals put 57.5% of measured phase time in
critic fitting, 27.0% in environments, and 9.2% in the Fisher actor
update. Exact means and medians are recorded in
`benchmarks/q_sale_v19/baseline_phase_costs.json`. Those measurements include
contention from the concurrent 50M experiment; they are not isolated throughput.

The queued checkpoint profiler, job 20376, traced 32 critic updates. Filtering
for actual CUDA kernel events gives 10,592 kernels, or **331 per update**.
Matrix kernels account for 52.3% of summed kernel duration, including 13.8%
in split-K reductions. Adam accounts for 7.7%. LAP scans, searches and Beta
sampling together account for 1.4%.

The original kernel export also contains a CUDA user annotation spanning the
entire replay range. Including it double-counts duration. The corrected,
disjoint categories and filter are saved in
`benchmarks/q_sale_v19/critic_profile_3M/critic_profile_corrected_summary.json`.
Instrumented durations identify costs; warmed full-burst timings measure speed.

## Changes under validation

V19 caches features whose inputs and weights are fixed during a critic stage:
the current fixed encoder's state and observed-action features, target state
features, and the frozen actor's next-state Beta parameters. Every rollout
rebuilds the tables after data and normalization change. A hard target update
copies the old fixed encoder to its target, installs the new fixed encoder,
then rebuilds the encoder tables. The actor stays fixed during critic fitting.

Sampled next actions and their action-dependent target encodings remain fresh
for every SGD update. Online encoder predictions and targets remain live;
their weights change every update. Actor Q queries retain the SALE action
gradient and do not use observed-action cache entries.

Two compiled helpers fuse deterministic sampling/normalization and the
priority, range, metric and history bookkeeping. The CUDA uniform draw stays
outside the compiled sampler. All history rows and diagnostics are retained.
Gradient norms retain the original eager foreach implementation: compiling
separate reductions per parameter increased kernel count instead of reducing it.

Critic GEMM autotuning is optional and scoped to critic losses and cached
features. It does not change actor compilation or enable TF32. Graph blocks
remain at one update by default because larger blocks showed no resolved gain.

## Evidence so far

All performance trials restore real trained weights, Adam moments, rollout
data, priorities, target bounds, counters and CUDA RNG. ABBA trials include
cache construction and target refresh costs. They measure the critic component,
not end-to-end or aggregate training SPS.

| Experiment | Result | Interpretation |
| --- | --- | --- |
| 20377, graph blocks/cache | Block16 mean 1.014x; cache1 mean 1.154x | Three ABBA pairs are noisy; no default chosen from this alone. |
| 20380, diagnosis/autotune | Autotune+cache mean 1.254x; pair ratios 0.886–1.695 | Promising combination, unresolved timing variability. |
| 20382, initial CUDA contracts | 14 passed | Cache staging, gradients, optimizer state, graph storage, target cadence and Fisher lifecycle covered. |
| 20386, first fusion prototype | Cache+sampling+finish mean 1.239x; 289 kernels/update | Six ABBA pairs; substantial scatter remains. |
| 20390, refined foreach fusion | Cache+fusion mean 1.333x; 251 kernels/update | Nine ABBA pairs; paired bootstrap interval 1.101–1.584x. |
| 20391, combined final contracts | 28 passed | Frozen V18 plus integrated V19 contracts. |
| 20397, complete 8M-step validation | Succeeded; final 10,249.21 ± 353.25 | Seed 1, unchanged algorithm and learning budgets, scheduling limit two. |

The first finish-only prototype compiled a separate norm reduction per
parameter. Kernel count rose from 331 to 338 and timing did not show a gain.
That implementation was rejected. The revised implementation passes original
foreach norms into the compiled finish helper.

Full-burst bitwise equality is not a usable acceptance criterion here:
restoring and replaying the untouched V18 graph twice first produced different
LAP indices at step 211, despite equal final RNG state. The refactored uncached
single step matches V18 exactly, including parameters and Adam state. Cached
features change GEMM batch shapes; the measured compiled critic-gradient
relative L2 difference was 4.1e-6, or 3.7e-5 with autotuning. A full 8M learning
comparison has now completed. V19's full result supports retaining the faster
implementation; it does not establish that numerical execution changes improve
learning systematically.

The final default leaves GEMM autotuning off. With cache and foreach fusion,
autotuning measured 1.272x versus 1.333x without it; these estimates overlap
substantially and provide no reason to pay extra compilation cost by default.
The selected implementation removes 80 of 331 critic kernels per update,
or 24.2%. This is a critic-component result, not a 33% end-to-end speedup.

## Alternatives not accepted

The packed twin critic retains the same algebra and passes FP64 contracts,
but misses the original FP32 gradient tolerances. Against an FP64 oracle,
global gradient relative error increased from 1.56e-4 for the original layout
to 2.64e-4 for packed matrices. Three loaded-Adam update comparisons passed,
with maximum parameter-delta error at most 1.19e-7. Diagnostic timing jobs
explicitly report `integration_eligible=false`; no packed critic is in V19.
Job 20389 also measured a forward speed ratio of 0.759x and backward-plus-Adam
of 1.014x. Fewer kernels did not translate into faster forward computation;
the packed layout is rejected on performance as well.

Scalar-head reductions passed FP32/FP64 value, input/parameter/SALE-gradient,
and loaded-Adam delta contracts in job 20394. Their mean incremental critic
speed ratio was 1.102x, with most ABBA pairs near 1.03x and one at 1.53x.
They are not part of the frozen V19 training run. Selective TF32x3 kernels
remain a separate, unvalidated prototype; their contract job was cancelled
before starting so validation could focus on the selected implementation.

## Status and reproducibility

The trained V19 source is frozen at
`7519243452c7e6303d242af7b636ccc50508aff639b8a82b48a2c6960e55ac19`.
The root benchmark loads the immutable earlier candidate snapshot
`scripts/.q_sale_fisher_fast_ab6f25a0.py`; production edits cannot change its
comparison. Source and checkpoint hashes are recorded in each JSON artifact.

Every GPU workload is submitted through `mlq`. Most jobs use a declared
concurrency limit of two. A coordinated temporary three-job window admitted
short final benchmarks and contracts; the two concurrent training jobs ended
during that window. Its available evidence and missing memory samples are
recorded in `benchmarks/q_sale_v19/three_job_window_monitor.json`.
The paired timing bootstrap does not account for all effects of this changing
workload. Training validation used a limit of two and completed successfully.
V19's recorded end-to-end rate was 11,795 SPS, versus V18's 8,203 SPS in a
different co-running workload. That ratio is not a controlled end-to-end
speedup. Maximum logged joint KL was 0.029998999; all 486 actor proposals were
accepted and none skipped. Final data counters verify 498,688 critic updates
and 127,664,128 sampled rows, exactly 1,024 updates per trained rollout.

## Why the return is higher

There is no intentional algorithmic explanation: actor objectives, critic
losses, learning rates, update budgets and the trust controller are unchanged.
The measured small gradient differences and priority-rounding differences can
change the discrete LAP choices, after which critics and policies follow
different trajectories. Even the untouched baseline diverged when replayed
from identical saved state. This makes trajectory sensitivity a plausible
explanation; it does not identify which change caused the score advantage.

The verified claim is narrower: the faster implementation learned successfully
in this seed and scored higher at the measured checkpoints. Final metrics,
complete matched-step windows and benchmark intervals are saved in
`benchmarks/q_sale_v19/final_results.json`. The owned training monitors and
supervisors stopped after completion; no further experiment is running for
this performance task.
