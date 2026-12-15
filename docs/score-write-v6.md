# Stochastic self-writing with external verification

[Trainer](../cleanrl/ppo_continuous_action_score_write_v6.py) · [Tests](../tests/test_score_write_v6.py)

## Estimator

The only network is W, a 109 by 48 matrix for HalfCheetah. The first 48
rows form a tanh hidden layer. The next 12 predict Beta action parameters,
one predicts remaining reward, and the last 48 encode the experience for
a write. Every row participates in generating and receiving a stochastic
update.

    e = [normalized observation, 1, action, normalized reward, successor, padding]
    k = e / norm(e)
    z = tanh(W_writer e)
    p = sigmoid(W z)
    sign_i = +1 with probability p_i, otherwise −1
    W′ = W + 0.008 sign kᵀ

The sampler draws the signs independently conditional on history. The
probabilities depend on W. At fixed experience and sampled signs the delta
has no remaining dependence on W. This is why the local score includes
both uses of W in the logits and no product of write Jacobians. Sampling
only a gate on a direction that itself depends on W would break this
argument. The conditional distribution here has discrete support.

A lifetime has 128 physical steps, 128 actions, 127 writes and one outer
update. At its start copy the learned initial matrix into every lane.
The simulator and per-lane normalizers continue from their current states.
Environment resets within a lifetime preserve eligibility and W. A write
sees the final observation of the transition. The next decision sees the
actual next observation, including an autoreset when applicable.

For mean raw reward over this lifetime, use discount and trace decay 1.
Subtract the other lanes' mean raw reward at each step as a control variate
and divide by 128. This uses conditionally independent lane trajectories
and per-lane normalization. Only the writer's input uses normalized reward.

    A_t = V(W_t, s_t)
    B_t = V(W_t, s_{t+1})
    δ_action = r_t + B_t − A_t
    δ_write  = V(W_{t+1}, s_{t+1}) − B_t

The final transition sets B to zero, discards the write and settles the
action trace with the observed reward. Add each decision score to eligibility
immediately before its own error. A write never gets credit for the preceding
reward. Raw Beta draws are scored before clipping. Both the value and
write distributions change after each sampled write.

For efficient CUDA execution, group 32 steps at a time. Compute the suffix
sums of the interleaved errors using the shared GAE kernel. Each block
contributes incoming eligibility times its total error plus each local score
times the error suffix starting there. Add the block's scores to eligibility
before advancing. Memory is independent of lifetime length at fixed block
size. The tests compare this with the trajectory log-density derivative
using block sizes 1, 4 and the whole trajectory.

## What the guarantee covers

In exact arithmetic, conditional on the starting environment and normalization
state, the raw score sum estimates the gradient of expected mean reward over
the sampled lifetime. It excludes effects on later lifetimes. It is an
on-policy, single-pass policy gradient. Reusing data with a clipped PPO
ratio would change the estimator.

The value row predicts only its own write sign and the scalar baseline.
It does not determine any other sign or action. Its expected performance
gradient is zero. The outer learner fits that row alone by regression to
centered returns with hidden features held fixed. No auxiliary regression
gradient enters the policy or writer rows. The raw gradient is measured
before replacing the value row, clipping the norm to 0.5 and running
momentum-free RMSprop. Those outer operations are outside the unbiasedness
claim. There is no inner optimizer. The estimator remains susceptible to
sampling variance and numerical roundoff. The isolated value output also
limits what this benchmark can show about strategic critic manipulation.

The exhaustive test uses a scalar network, two writes, three actions and
32 paths. It gives action and write decisions misleading baselines and
differentiates expected terminal payoff by summing path probabilities.
The resulting derivative is 0.23068523. Accumulated eligibility matches
it. Omitting write scores gives 0.18864918.

## Reproduction

Run the supervisor in its own terminal.

```bash
.venv/bin/python scripts/autocull.py --ref sepclip_epinet_control --only score_write_ --enforce all --yes --watch 600
```

```bash
submit_score_writer() {
    local name="$1"
    shift
    mlq submit --name "$name" --max-parallel-runs 1 --time-limit 15m --cwd "$PWD" \
        --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env CLEANRL_ENV_SPIN=5000 \
        --env TORCHINDUCTOR_COMPILE_THREADS=1 -- \
        .venv/bin/python -u cleanrl/ppo_continuous_action_score_write_v6.py --env-id HalfCheetah-v4 \
        --num-envs 16 --exp-name "$name" --total-timesteps 8000000 --seed 1 --env-threads 8 "$@"
}
submit_score_writer score_write_v6
submit_score_writer score_write_no_credit_v6 --no-write-credit
submit_score_writer score_write_off_v6 --write-size 0
submit_score_writer score_write_audit_v6 --audit
mlq submit --name check_score_write_v6_all --max-parallel-runs 1 --time-limit 3m --cwd "$PWD" \
    --env OMP_NUM_THREADS=1 -- .venv/bin/python -m pytest -q tests/test_score_write_v6.py
.venv/bin/python scripts/score_runs.py score_write --at 1M,2M,3M,4M
```

The audit replays the training run without changing the optimizer inputs.
It separately estimates gradients on two groups of eight lanes. To remove
dependence on the other group's outcomes, center the advantage within
each half and multiply by 8/7. For each gradient family report the sum of
the half-batch dot products divided by the sum of their mean squared
norms. This ranges from −1 to 1. Low agreement can reflect sampling noise
or different starting states. It is not a direct estimate of gradient bias.

## HalfCheetah-v4, seed 1

All runs declared queue limit 1 and requested 8M transitions. These are
mean raw returns over the last 20 completed episodes at matched steps.
The supervisor culled the three conditions after two checkpoints behind
the reference. The score comparison uses 4M rather than their endpoints.

| Job | Condition | 1M | 2M | 3M | 4M |
|---|---|---:|---:|---:|---:|
| 909 | Both scores | 54 | 190 | 418 | 519 |
| 910 | Same stochastic writes, action score only | 354 | 673 | 761 | 1,016 |
| 911 | Writes disabled | 345 | 753 | 848 | 998 |

Job 910 is a biased ablation. The action score still changes shared weights
that affect future write probabilities. Only the direct write likelihood
gradient is omitted. Job 911 performs no writes. Across training through
4M in job 909 the median batch-mean action gradient norm was 1.59 and the
median write gradient norm was 9.69. The maximum absolute difference between
replayed and live policy, value and writer outputs was 0.00000382.

Audit job 912 reproduced the original episode returns and gradient norms
exactly over the common prefix. Through 4M, across 1,945 updates, action
agreement was 0.00172 and write agreement was 0.00054. Both are close to
zero. A typical large score did not give a direction that replicated
across halves. These findings are consistent with high variance. The
single training seed and distinct lane states prevent a stronger claim.

CUDA job 907 exposed a missing lane dimension in the test fixture, fixed
in 908. Job 913 passed all five tests, including a terminal settlement
1,023 steps after the first write with a deliberately misleading intermediate
prediction of 100,000. No training checkpoint reached the requested horizon.
