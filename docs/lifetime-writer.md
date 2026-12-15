# Learning how to write weights across episodes

[V2](../cleanrl/ppo_continuous_action_lifetime_writer_v2.py) learns from
subsequent rewards. [V3](../cleanrl/ppo_continuous_action_lifetime_writer_v3.py)
also uses the first fresh policy and value losses after a write.
Both start from SepClip v5. The [episode-local v1](belief-writer-v1.md)
tested a different hypothesis about a plastic input layer.

## What changes

One lifetime is a training run. Each rollout collects 16,384 transitions.
The 8M budget covers staggered warmup, 487 rollouts and 486 graded writes.
Environment resets leave the learned weights, optimizer moments, writer
parameters and eligibility trace intact. PPO still handles time limits and
terminations for the physical task.

For each rollout, PPO with Adam proposes a change d to each parameter group.
The groups are trunk and readout for each of actor and critic. The writer
sees the group identity, proposal alignment with weights and preconditioned
momentum, relative size, momentum magnitude, raw reward, lifetime progress,
entropy, clip fraction and a constant. Each feature row is normalized.
A shared 13 by 5 matrix maps each row into four Gaussian means and one value
prediction. Average the four group values for the lifetime baseline.
The standard deviation of each independent draw is 0.25. The tanh of the
draw selects four operations.

1. Scale d by a factor between zero and two.
2. Add the component of the negative preconditioned moment orthogonal to d,
   scaled relative to the proposal norm. Renormalize the resulting network
   matrices on their original axes.
3. Edit Adam's first moment coordinate by coordinate according to direction
   agreement. Adam keeps the second moment and step counter.
4. Control how much each feature row of the writer's own policy and value
   columns changes in response to feedback. The update family and the
   outer credit calculation are fixed.

## Timing and credit

Let R_k be the mean raw physical reward in rollout k. X_k summarizes its
proposal before the write. The lifetime value B_k predicts future discounted
improvements at that point. Sample the write from the current matrix. Apply
the write, including its self-update, and collect the next rollout. Evaluate
B_{k+1} with the updated matrix before sampling the next write.

    δ_k = R_{k+1} - R_k + Γ B_{k+1} - B_k
    Z_k = Γ λ Z_{k-1} + gradient log p(write_k | X_k)

Use Γ = 0.997 per write. B is a residual value. The discounted sum of reward
differences is a weighted average of future R values minus the starting R.
The final R receives the remaining discount mass. The terminal residual
bootstrap is zero. There is no final unevaluated write.

The current error multiplies the trace of decisions up to and including the
write being graded. It also trains the previous value prediction with a
semi-gradient. The next decision gates this update but its score first enters
the trace for the following reward. The policy and lifetime value columns
belong to the same self-updated matrix. The physical PPO value head uses
a separate timescale and is itself subject to the writes. Neither baseline
is a bonus for predicting a larger value.

At λ = 1 a score retains about 41% of its weight after 300 more decisions.
The sum of the raw TD errors weighted by eligibility then telescopes to
discounted future improvement minus the starting baseline for each score.
The applied updates also contain varying plasticity multipliers, so that
identity does not hold for the final parameter difference. At λ = 0 the
latest score still gets a bootstrapped target.

V3 additionally retains one differentiable write including its normalization.
Before optimizing on the next rollout, compute the gradient of fresh PPO
and value losses at the executed parameters. Pass that gradient backward
through the stored write and normalize the latent gradient per group.
The original feature rows then map it back to the writer's policy columns.
This auxiliary objective can teach magnitude and direction immediately.
Changes to momentum and self-plasticity still rely on delayed feedback.
The local and lifetime signals overlap. Their sum is a heuristic.

## Limits

The lifetime value has a compressed view of the weights and no explicit
Bayesian posterior. The optimizer can edit all layers but chooses among
structured changes to an Adam proposal. The experiment does not learn an
unconstrained optimizer or differentiate through the entire training run.
The activity of the eligibility trace verifies a route for long-term credit.
It cannot establish that long-term consequences were learned. A fixed
HalfCheetah task also offers no controlled need for a fact acquired early
and useful only much later.

## Reproduce

Start the supervisor separately from the repository root.

```bash
.venv/bin/python scripts/autocull.py --ref sepclip_epinet_control --only lifetime_writer_ --enforce all --yes --watch 600
```

```bash
submit_lifetime_writer() {
    local version="$1" name="$2"
    shift 2
    mlq submit --name "$name" --max-parallel-runs 1 --time-limit 15m --cwd "$PWD" \
        --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env CLEANRL_ENV_SPIN=5000 \
        --env TORCHINDUCTOR_COMPILE_THREADS=1 -- \
        .venv/bin/python -u "cleanrl/ppo_continuous_action_lifetime_writer_${version}.py" \
        --env-id HalfCheetah-v4 --num-envs 16 --exp-name "$name" --total-timesteps 8000000 \
        --seed 1 --env-threads 8 --compile --compile-mode reduce-overhead --save-model "$@"
}
submit_lifetime_writer v2 lifetime_writer_v2
submit_lifetime_writer v2 lifetime_writer_local_v2 --credit-decay 0
submit_lifetime_writer v2 lifetime_writer_frozen_v2 --no-learn-rule
submit_lifetime_writer v3 lifetime_writer_v3
submit_lifetime_writer v3 lifetime_writer_myopic_v3 --lifetime-discount 0 --credit-decay 0
.venv/bin/python scripts/score_runs.py lifetime_writer --at 1M,2M,4M,6M
```

Checkpoints contain task weights, normalization statistics, the writer
matrix and Adam state. They omit the in-flight trace, RNG and simulator
state, so they cannot resume the lifetime exactly.

```bash
mlq submit --name check_lifetime_writers --max-parallel-runs 1 --time-limit 4m --cwd "$PWD" \
    --env OMP_NUM_THREADS=1 --env TORCHINDUCTOR_COMPILE_THREADS=1 -- \
    .venv/bin/python -m pytest -q tests/test_belief_writer_v1.py tests/test_lifetime_writer_v{2,3}.py
```

## Results

HalfCheetah-v4, one seed-1 run per condition, queue limit 1, 7,995,008
transitions including warmup. Each intermediate score averages the preceding
20 completed training episodes. Final 100 gives a second window on the same
trajectory. Neither window measures uncertainty across training seeds.

| Job | Writer | 1M | 2M | 4M | 6M | Final 20 | Final 100 | All episodes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 875 | V2 lifetime | 3380 | 4512 | 5636 | 6260 | 6503 | 6725 | 5048 |
| 876 | V2 latest score only | 3204 | 4556 | 5800 | 6462 | 6557 | 6734 | 5152 |
| 877 | V2 frozen stochastic rule | 3648 | 5320 | 6727 | 7892 | 8586 | 8558 | 6204 |
| 879 | V3 lifetime and fresh gradient | 2911 | 4780 | 6275 | 6702 | 7708 | 7462 | 5497 |
| 881 | V3 immediate feedback only | 3430 | 4871 | 6577 | 7527 | 8043 | 8373 | 5954 |

The frozen rule still samples writes and runs PPO. Only its own matrix is
fixed. Job 876 retains the lifetime bootstrap. Job 881 removes both that
bootstrap and inherited eligibility from earlier writes. The physical PPO
discount stays unchanged in every condition.

The fresh gradient coincided with a gain of 1,205 points over V2. Removing
delayed lifetime credit then improved V3 by 335 on the final 20 and 911
on the final 100. The frozen optimizer won all three aggregate comparisons.
There is no measured advantage here for the lifetime mechanism. With 486
decisions and 16 sampled scalar controls per decision, each observed reward
change grades many choices at once. Temporal credit can reach distant writes
but cannot by itself identify which of them caused the change. Variance and
the absence of a controlled delayed-information task are possible explanations.
The measurements cannot separate them.

Jobs 878 and 880 passed all six CUDA tests at queue limit 1. They include
the 300-decision impulse check, direct discounted-return comparison, write
ordering and optimizer storage checks, and a V3 gradient comparison to a
fully attached functional forward.
