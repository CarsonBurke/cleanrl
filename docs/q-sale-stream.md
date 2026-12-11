# On-policy Q-SALE under a wall-clock budget

The primary measurement is elapsed time to a useful policy. Use the same environment, seed, rollout horizon, concurrency and score window. Report fixed-step scores alongside time. A new policy can learn less per transition even if its throughput is much higher.

## What is streamed

The [v1 trainer](../cleanrl/ppo_continuous_action_q_sale_stream_v1.py) snapshots the host policy, actor encoder and pooled observation statistics at the start of a rollout. Statistics accumulate in the background for the next policy. Each of eight chunks contains 128 transitions from each of 16 lanes. A fresh chunk gets its own prioritized critic fit. An end-of-rollout fit samples all eight chunks together. Only then can the actor move. The next rollout clears the accessible sample set and priorities. Parameters, Adam state, target bounds and normalization statistics persist.

Each stage uses one-step TD, with raw rewards, the minimum of two target critics, a fresh next-policy Beta draw and a bootstrap at time limits using the actual final observation. A hard target copy makes recently learned predictions available to the next stage. Target and critic input encoders are paired even when Q refreshes more often than the representation.

| Configuration | Local updates per chunk | Joint updates | Batch rows | Q stages | Encoder interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| v46 original | 0 | 1024 | 256 | ~4.1 | 250 |
| v1 streamed | 64 | 512 | 256 | 16 | 256 |
| v1 delayed | 0 | 1024 | 256 | 16 | 256 |
| v2 narrow | 8 | 64 | 512 | 16 | 64 |
| v2 wide and v3 | 16 | 128 | 256 | 16 | 64 |

Eight local stages touch disjoint chunks, followed by eight stages over the full rollout. A transition is eligible for nine stages in streamed v1 and sixteen in delayed v1. The local schedule equalizes first-pass work across chunks. The comparison includes changes to sample availability and priority evolution. It cannot isolate GPU scheduling alone.

## Speed changes

The [v2 trainer](../cleanrl/ppo_continuous_action_q_sale_stream_fast_v2.py) submits local fits from one worker using the caller's GPU stream. Each chunk has separate pinned storage. All submissions finish before consolidation and actor work. Set `--no-overlap` for serial submission. Only active rows get encoder and policy caches. The two-stage native rollout helper skips unnecessary Gym metadata. Local critic time overlaps collection, so summing all reported phases overstates wall time.

The [fast actor](../cleanrl/shared/q_sale_fast_actor.py) caches tanh activations and applies a Beta Fisher product analytically. The solve reuses one 2,048-state sample per trust step. All 16,384 rows are used for the exact KL and paired Q checks. The critic state embedding is computed once for all validation action draws. V2 changes several budgets together, including two actor gradient passes instead of ten, 32 conjugate-gradient steps instead of 80, and four validation draws instead of eight. These changes can alter learning. Compare against v1 before adopting a configuration.

## Paper leads and falsifiable tests

1. **Separate common value from action differences.** [Naik et al.](https://arxiv.org/abs/2405.09999) and [Wan et al., Appendix C](https://arxiv.org/pdf/2501.06937#page=19) motivate [v3](../cleanrl/ppo_continuous_action_q_sale_stream_centered_v3.py). It subtracts a scalar reward rate before bootstrapping and updates that rate by 0.01 times the mean signed pre-update twin TD error. Warmup restores the scalar. Clipping bounds and priorities stay in centered units. Raw diagnostic values add back rate / (1 − gamma). For constant shifts in a continuing discounted task the ideal action gradient is invariant. Changing rates, priority sampling, twin pessimism and network approximation complicate that argument. Restrict this test to HalfCheetah with bootstrapped timeouts. Compare against v2 wide or pass `--center-lr 0`.
2. **Spend fewer rows on curvature than on safety checks.** [TRPO Appendix C.1](https://arxiv.org/pdf/1502.05477#page=15) reports 10 conjugate-gradient iterations and a 10% curvature subset worked there. Try 12 iterations on the v2 subset and monitor accepted steps, Q gains and actual KL. Check the measured solve cost first.
3. **Integrate the policy's local slope analytically.** Inspired by [Q-Prop](https://arxiv.org/abs/1611.02247) and [pathwise control variates](https://arxiv.org/abs/2410.05753), freeze the critic slope d at the old Beta mean. Subtract d · (a − mean_current) from sampled Q, retaining the derivative of the current mean. Use the unclipped draw for this zero-mean term. Test gradient variance per second on held-out draws before using it to reduce sample counts. This is a proposed adaptation.
4. **Try longer returns only for local fitting.** [Daley et al.](https://arxiv.org/abs/2402.03903) compare compound returns with contraction-matched n-step returns. Their evidence does not establish an improvement over our TD(0). Test a short lambda trace within chunks, terminating traces at resets and bootstrapping at chunk ends. Keep one-step consolidation. The [v40 ablation](../benchmarks/q_sale_v39_rank/FOLLOWUPS.md) already cautions against wholesale substitution.
5. **Distinguish parallelism from less work.** [FastTD3](https://arxiv.org/abs/2505.22642) uses large, diverse batches from many parallel environments. One local chunk here contains just 2,048 distinct transitions. Simply sampling 32k rows would duplicate most examples. [Iterated Q-Network](https://arxiv.org/abs/2403.02107) parallelizes multiple Bellman iterates, but the extra computation makes it a lower priority on an already saturated GPU.

## Reproduction

Use the repository mlq workflow with seed 1, HalfCheetah-v4, 8M steps, 16 lanes, two physics threads, `--beta-head mode_softplus --critic-graph-block-size 2`. For v1 delayed add `--local-updates 0`. For v2 wide use the following overrides.

```
--hidden-dim 256 --zs-dim 256 --critic-updates-per-rollout 256 --local-updates 16
--encoder-interval 64 --target-update-samples 4096 --critic-batch-size 256
--critic-lr 0.0006 --encoder-lr 0.00045
```

The [v46 launch wrapper](../scripts/q_sale_control_rocm.py) bounds graph submissions without changing the frozen source. Large unpaced critic graphs stalled or crashed on this ROCm host. Use the process timer on completed jobs for startup-to-exit measurements. For partial jobs the following commands use cumulative trainer SPS and TensorBoard returns.

```bash
.venv/bin/python scripts/q_sale_wall.py 699 700 704 706 707 710
.venv/bin/python scripts/score_runs.py qs_stream_ --at 500k,1M,2M,4M,6M
```

## Reading the Fisher and encoder charts

A large `actor/zs_distill_kl_before` measures what would happen if the actor suddenly used the current critic encoder. The `after` metric is the refitted proposal before acceptance. On v1 and its descendants, when the proposal exceeds 5, the guard skips the solve, logs zero distillation steps and repeats the same KL in both fields. The actor restores the previous snapshot. Track `actor/zs_switch_accepted`, `actor/zs_snapshot_lag` and `sale/actor_encoder_lag` to distinguish this from a policy update. The actual policy metric is `actor_trust/joint_kl`, measured on the rollout's frozen input coordinates. This excludes normalization changes at the next rollout boundary.

The main solve's `actor_trust/cg_true_relative_residual` measures how closely the proposed direction solves the damped Fisher linear system. A low residual does not tell us whether the sampled Fisher approximates population curvature or whether the critic's action gradients are useful. The KL search constrains step size even with an inaccurate direction.

| Run | Last accepted encoder swap | Encoder swaps accepted | Actor steps accepted | Maximum joint KL |
| --- | ---: | ---: | ---: | ---: |
| Stream v1, job 699 | 2,768,512 | 167/267 | 267/267 | 0.029999 |
| Wide v2, job 707 | 2,539,136 | 152/153 | 153/153 | 0.029999 |

V1's last 100 actor steps used an increasingly stale encoder. Wide's one rejected swap recovered. At 2M Wide spent nearly its full KL allowance with one third of v1's predicted Q gain (0.046 vs 0.137), nearly three times its SALE prediction loss (0.0130 vs 0.0044) and double its Fisher residual (0.208 vs 0.100). These are diagnostics from different trajectories. A critic can be confidently wrong about its own predicted gain.

The v3 update also exposed a failure of the reward-centering hypothesis in this implementation. At 1.31M the rate was −42.7 and mean Q was 3,653. The signed residual of a pessimistic twin target sampled with LAP is not an unbiased reward-rate measurement. The centering rule can absorb critic bias and make the shared offset larger. A future test could use unprioritized mean rewards directly, exploiting strictly on-policy collection.

## HalfCheetah-v4 results

Seed 1 on gfx1201. Fixed-step scores are means over ±50k environment steps. Times are trainer seconds until the first completed rollout with trailing-20 return at or above the threshold, including compilation after the timer starts. Dashes indicate thresholds or checkpoints the run did not reach. Interference varied, including other experiments which shared the GPU. These are observed times, not isolated hardware speedups.

| Job | Setting | 500k | 1M | 2M | 3M | 4k seconds | 8k seconds | 10k seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 704 | Original v46, paced | 4,865 | 8,686 | 10,649 | 11,635 | 158 | 265 | 470 |
| 699 | Stream v1 | 5,892 | 8,733 | 11,319 | 12,307 | 113 | 283 | 431 |
| 700 | Delayed v1 | 5,800 | 8,486 | — | — | 77 | 226 | — |
| 706 | Narrow v2 | 1,377 | 3,226 | 4,164 | — | 76 | — | — |
| 707 | Wide v2 | 3,105 | 4,993 | 6,953 | — | 67 | — | — |
| 710 | Centered v3 | 3,009 | 3,243 | — | — | — | — | — |
| 712 | Wide with full Fisher | 3,533 | 4,377 | 6,047 | — | 62 | — | — |
| 713 | V2 with v1 critic | 5,895 | 8,464 | 10,189 | 10,880 | 98 | 241 | 344 |

The original control (694) stalled and the unpaced stream attempt (695) crashed. They are excluded. The queue recorded cancellation of 699 at 4.42M. The remaining comparisons through 712 were stopped after their useful measurement windows. No 8M endpoint is extrapolated. The tests ran as jobs 698, 705 and 708.

**Why Wide struggled.** Restoring full Fisher inputs and solve iterations (712) reduced relative residual from 0.208 to 0.105 at 2M and failed to recover score. Keeping the cheaper actor and restoring v1 critic and encoder training (713) recovered 3,236 points over Wide at 2M. SALE prediction error fell from 0.0130 to 0.0054. This implicates the critic training schedule more strongly than Fisher accuracy. The comparison jointly changes the number of optimizer steps, learning rates and refresh spacing. The 16-stage count is unchanged. Each stage in Wide fits 16 minibatches versus 64 with the v1 critic. For full Fisher, append `--fisher-batch-size 0 --actor-cg-iterations 80 --zs-distill-cg-iterations 20` to the wide overrides.

For the v1 critic run, start from [v2](../cleanrl/ppo_continuous_action_q_sale_stream_fast_v2.py) with only the following model and update overrides.

```
--hidden-dim 256 --zs-dim 256 --critic-updates-per-rollout 1024 --local-updates 64
--encoder-interval 256 --target-update-samples 16384 --critic-batch-size 256
```

The faster actor still has limitations. In 713 the actor stopped adopting new encoder snapshots at 212,608. The KL guard rejected the swaps while the actor continued to improve. A follow-up could compare the existing History v2 partial update against this snapshot behavior at the same critic budget.

**Decision.** Retain the original control as the quality reference. Job 713 reached 12k in 801 seconds versus 707 for v1. It was cancelled at 7,765,008 steps with a trailing mean of 13,256 after over 28 minutes of training on a shared GPU. This falls short of [v46's historical 15,793 at 8M](../cleanrl/q_sale_hist/FAMILY.md). The results do not justify adopting these variants as the default.

Queue limits were 1 raised to 2 for 694 and 695, 2 raised to 3 for 699 and 700, 1 raised to 3 for 706, and 3 for 698, 704, 705, 707, 708, 710, 712 and 713.
