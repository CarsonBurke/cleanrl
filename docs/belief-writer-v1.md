# Bellman writer v1

[Trainer](../cleanrl/ppo_continuous_action_belief_writer_v1.py) · [Gradient checks](../tests/test_belief_writer_v1.py)

The two heads share a plastic affine branch. At state s the network reads
`[s, g * s + b]`. Each lane owns a diagonal gain g and a bias b. A transition
writes both before the next decision. The features φ contain the change in
normalized state passed through tanh, physical action, the action multiplied
by tanh(raw reward / 5), and that reward signal itself.

For each bank of fast weights W, with learned projection P and fixed rate k,

    W' = W + k (P φ - W)

The gain uses k = 1/4 and the bias uses k = 1/64. With P fixed over collection,
the following implementation is algebraically equivalent from zero initialization.

    z' = z + k (φ - z)
    W' = P z'

This identity follows by substituting W = P z into the first equation.
It also holds for the derivative with respect to P for a fixed transition
history. Every PPO epoch can therefore recompute the effects of *all* previous
writes from shuffled rows. Changing P at an optimizer step reinterprets the
carried traces under the new rule. This is exact for the chosen linear writer.
It does not differentiate through the simulator, sampled actions, or Adam.

## How the writer gets credit

    δ = r_normalized + γ V(s', W') - V(s, W)

The same network with updated weights computes the continuation. GAE combines
these errors with λ = 0.95. The final rollout bootstrap uses the latest write.
Time limits bootstrap on the final state with the final write, then clear the
lane. True terminals have zero continuation. Staggered warmup initializes the
environment and normalizers. Weight histories start empty after warmup.

The writer learns through two paths. The PPO likelihood of a later action
depends on earlier writes. The advantage weights its gradient by observed
outcomes and bootstrapped continuation. Value regression also differentiates
through the weights used for the current prediction. All rollout targets are
fixed during optimization. A direct increase in forecast value earns no bonus.
Shared value gradients can still move the policy, and estimation errors can
still bias advantages.

The critic reads the effect of W at s. Different weights can give the same
read, so this is a compressed value approximation. There is no explicit
Bayesian posterior or guarantee of optimal information gathering. HalfCheetah
tests whether the adaptation helps control within episodes. It cannot establish
that the agent can retain knowledge across tasks or long training lifetimes.

The TensorBoard series `writes/value_delta` compares V(s', W') with V(s', W)
on the same nonterminal successor within each rollout. Its RMS measures
sensitivity. Compare realized returns against the identical trainer with
`--no-writes` to assess the benefit of the mechanism.

## Reproduction

Run from the repository root with the supervisor in a separate terminal.

```bash
.venv/bin/python scripts/autocull.py --ref sepclip_epinet_control --only belief_writer_ --enforce all --yes --watch 600
```

```bash
submit_belief_writer() {
    local name="$1"
    shift
    mlq submit --name "$name" --max-parallel-runs 1 --time-limit 15m --cwd "$PWD" \
        --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env CLEANRL_ENV_SPIN=5000 \
        --env TORCHINDUCTOR_COMPILE_THREADS=1 -- \
        .venv/bin/python -u cleanrl/ppo_continuous_action_belief_writer_v1.py \
        --env-id HalfCheetah-v4 --num-envs 16 --exp-name "$name" --total-timesteps 8000000 \
        --seed 1 --env-threads 8 --compile --compile-mode reduce-overhead --save-model "$@"
}
submit_belief_writer belief_writer_serial_v1
submit_belief_writer belief_writer_off_serial_v1 --no-writes
submit_belief_writer belief_writer_frozen_v1 --freeze-writer
```

Each checkpoint saves the learned parameters and normalization statistics.
Start evaluation with zero traces and update them from the observed transitions.
The checkpoint omits live traces, optimizer state and simulator state.

Job 867 ran the two CUDA tests with queue limit 1. Both passed. Job 865 was
cancelled during startup after no optimizer progress for three minutes and
job 866 was replaced before launch. The completed experiment uses one Inductor
compilation thread. Job 868 also enabled diagnostic stack traces and recompile
logging. The cause of the earlier delay is unresolved.

## HalfCheetah-v4 results

Seed 1, one run per condition, 7,995,008 transitions per run. Returns are
undiscounted training episode means. Each point through 6M uses the
trailing 20 completed episodes. Every job used queue limit 1.

| Job | Projections | 1M | 2M | 4M | 6M | Final 20 | Final 100 | All episodes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 868 | Learned | 3641 | 5375 | 7504 | 8454 | 9156 | 8832 | 6561 |
| 869 | No writes | 3849 | 5640 | 6909 | 8058 | 8459 | 8480 | 6371 |
| 871 | Frozen random | 4030 | 5611 | 7636 | 8596 | 9123 | 9010 | 6816 |

Freezing the projections retained nearly the entire final-20 gain and did
better over the final 100 and the full run. These measurements give little
evidence that training the projections helped. All three share a widened
input layer. Disabling writes makes half the input columns inactive.
