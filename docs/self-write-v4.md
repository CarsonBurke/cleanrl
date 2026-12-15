# Self-writing actor and critic, v4

[Trainer](../cleanrl/ppo_continuous_action_self_write_v4.py) · [Tests](../tests/test_self_write_v4.py)

HalfCheetah uses one 78 by 32 matrix W per lane. Rows 0–31 form the hidden
layer, rows 32–43 produce Beta logits, row 44 produces the scalar value,
rows 45–76 select a write key, and row 77 controls write strength. The
only learned parameter in the model is the initial matrix. The running
weights change on every observed transition.

## One transition

Encode a normalized observation as x = [s, 1, zeros]. The decision uses

    h = tanh(W_hidden x)
    [logits, V] = W_output h

After executing the sampled action, fill the padding slots with the physical
action and normalized reward. Call this vector e. Construct e′ the same way
using the true successor observation, including the final observation at a
time limit. Write

    k = normalize(W_key e)
    g = sigmoid(W_strength e − 5)
    h′ = tanh(W_hidden e′)
    target = tanh(W h′) / sqrt(32)
    ΔW = g (target − W k) kᵀ
    W′ = W + ΔW

For a unit key, multiplying W′ by k gives a blend of the old prediction
and the target. Directions orthogonal to k are unchanged on this step.
The target has one entry per row, including the key and strength rows.
The strength row starts at zero, so it needs an outer gradient before it
can change itself. The negative bias sets a small initial write. There is
no inner gradient, momentum, second critic or optimizer proposal.

The Bellman error is r + γ V(W′, next observation) − V(W, s). At a reset
the next observation is the new starting state. This models a continuing
lifetime. Neither the weights nor the return trace resets. The simulated
episode scores still use the environment's raw episodic returns. The value
of the last state in each rollout is evaluated after the final write.

## Training approximation

The learner stores each lane's W as a shared matrix plus an offset. The
write function sees only their sum. Every 1,024 transitions per lane, an
outer PPO update changes the shared matrix by momentum-free RMSprop. Each
lane retains its offset. This adds the same outer correction to all live
matrices. A checkpoint saves both parts.

Replay begins at logged 16-step window offsets. Within a window the
learner differentiates every later action and value loss through all
earlier writes. The window boundary truncates gradients, so the last
write in each window changes behavior and targets but gets no direct
gradient across that boundary. PPO advantages and value targets are fixed
for each optimization pass. This avoids rewarding an increase in the
forecast by itself. It also means the writer gets gradient through the
next prediction when it becomes the current prediction, rather than
through the target of the preceding TD error.

The time scale still matters. The physical discount is 0.99, so a reward
1,000 steps later has a direct discount weight of about 0.000043. Keeping
weights across episodes does not demonstrate long-horizon usefulness.

## Failure analysis, v4 and [v5](../cleanrl/ppo_continuous_action_self_write_innovation_v5.py)

HalfCheetah-v4, seed 1. Queue limit 1 for all jobs below. Each training
condition requested 8M steps. The supervisor stopped v4 jobs 892 (direct),
890 (detached deltas) and 889 (disabled) for poor returns. Their trailing
20 scores at 1.5M were −59, 471 and 952 respectively. Detaching leaves
forward writes active but blocks their derivative. V5 job 895 failed its
replay check at 491,136 total transitions. The disabled v5 control 896
reached 1,506 at 1M and was later culled. Jobs 887 and 891 were cancelled
while diagnosing GAE compilation. Explicitly contiguous tail values enabled
the shared CUDA implementation. Job 888 passed the initial three tests,
and job 897 passed all seven tests for both versions.

V5 uses two blocks of 32 rows for a normalized SiLU-gated hidden layer,
ten outer passes instead of six, and a different write. It replaces the
v4 target-minus-prediction with tanh(W (h′ − h)) / sqrt(32), where h and
h′ use the same action and reward but different observations. Its gate
bias is −6. It does not subtract W k. The implementations differ in several
respects, so a cross-version return comparison cannot isolate the write.

### Interventions

[Trace capture](../scripts/self_write_trace.py) jobs 898 and 899 reran
the same full-budget schedules until the failure points. All 460 v5 and
1,738 v4 logged episode returns matched the original prefixes exactly.
[Replay](../scripts/self_write_interventions.py) job 900 held recorded
events, their order and the shared outer updates fixed while altering
selected terms of each inner write. Only the reference arm was re-anchored
to the logged W at each rollout boundary. Maximum relative endpoint error
for that arm was below 9e-7. The altered arms carry their own offsets
from the beginning. These are interventions on weight dynamics conditional
on the data. They do not measure rewards under alternative policies.

[Readout comparison](../scripts/self_write_readout.py) job 901 evaluated
each rollout's observations using its end matrix and, separately, the
shared matrix without lane offsets. This latter matrix was trained in
the presence of writes. It is distinct from training with writes disabled.

**V4.** The input block is the first 32 rows and first 18 columns,
including the observation bias. After 107 rollouts the mean across lanes
of its Frobenius norm was 1.94, compared with 10.11 for the shared matrix.
Replaying just the subtraction term gave 2.11. Preventing changes to the
key rows gave 4.27. Removing the subtraction and keeping only the target
gave 3,384. At the endpoint, RMS across lanes and actions of the temporal
standard deviation of the physical policy mean fell from 0.520 for shared
weights to 0.092 for live weights. Mean within-state action standard
deviation rose from 0.339 to 0.470.

**V5.** At rollout 29 the mean full matrix norm was 397, up from 12.56
after rollout one. The largest lane reached 2,149. The average share of
squared matrix norm in the first singular direction rose from 3.6% to
96.2%. The mean gate rose from 0.0025 to 0.212. The final rollout's
value loss was 792 and maximum host/device output discrepancy was 0.00374,
above the 0.001 guard. The overflow warning came from the exponential
in the sigmoid calculation.

| V5 intervention over recorded events | Mean final matrix norm |
|---|---:|
| Original | 397.0 |
| Freeze inner writes to key rows | 458.7 |
| Freeze inner writes to gate row | 25.1 |
| Freeze both | 22.2 |
| Keep gate strength constant at sigmoid(−6) | 19.2 |
| Remove the part of the write vector parallel to W k | 14.1 |

For ΔW = u kᵀ with unit k, the exact change in squared Frobenius norm is
2 uᵀ W k + ‖u‖². In v5's last rollout the lane-average sums of those
terms were +228,149 and +383. In v4's first rollout they were −26.29
and +0.108. Alignment dominated the squared step sizes in both cases.
Removing the parallel component is a diagnostic. It can still grow the
norm through the second term. Neither replay identifies a better policy.

### Reproduction

Run the supervisor in another terminal for training. Jobs use the main
checkout and local TensorBoard. To reproduce the instrumented trajectories
and interventions, run the following from the repository root after selecting
the corresponding trace directories for the last two commands.

```bash
.venv/bin/python scripts/autocull.py --ref sepclip_epinet_control --only self_write_ --enforce all --yes --watch 600
```

```bash
queue_writer() {
    local name="$1"
    shift
    mlq submit --name "$name" --max-parallel-runs 1 --time-limit 20m --cwd "$PWD" \
        --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env CLEANRL_ENV_SPIN=5000 \
        --env TORCHINDUCTOR_COMPILE_THREADS=1 -- .venv/bin/python -u "$@"
}
queue_writer self_write_direct_v4 cleanrl/ppo_continuous_action_self_write_v4.py --env-threads 8 --exp-name self_write_direct_v4
queue_writer self_write_innovation_v5 cleanrl/ppo_continuous_action_self_write_innovation_v5.py --env-threads 8
queue_writer check_self_write_both -m pytest -q tests/test_self_write_v4.py
queue_writer self_write_probe_v5 -m scripts.self_write_trace v5
queue_writer self_write_probe_v4 -m scripts.self_write_trace v4
# After the trace jobs finish, use their exact output directories.
queue_writer check_self_write_mechanism -m scripts.self_write_interventions "$V5_DIR" "$V4_DIR"
queue_writer check_self_write_readout -m scripts.self_write_readout "$V4_DIR" "$V5_DIR"
```

For detached or disabled training use distinct experiment names and append
`--detach-delta` or `--no-writes` respectively. The replay script writes
`interventions.csv` under each trace directory.
