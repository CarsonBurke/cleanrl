# SepClip wall v4

The goal is elapsed time for one complete HalfCheetah-v4 run on this host. The trainer keeps 16 environments, a 1,024-step rollout, ten PPO epochs, native MuJoCo 2.3.3, the original sampler and independent observation and reward statistics. The [GPU environment study](hc-newton-v1.md) measured 81k full FP32 vector transitions/s at this batch size before actor inference or learning. Native parallel physics gave more headroom for a single trainer.

## Run

```bash
name=hc_wall_v4_solo_fused
mlq submit --name "$name" --max-parallel-runs 1 --time-limit 15m --cwd "$PWD" \
  --env CLEANRL_ENV_SPIN=5000 --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 -- \
  bash -c 'time -p "$@"' _ .venv/bin/python -u cleanrl/ppo_continuous_action_sepclip_wall_v4.py \
  --env-id HalfCheetah-v4 --num-envs 16 --exp-name "$name" --total-timesteps 8000000 \
  --seed 1 --env-threads 8 --compile --compile-mode reduce-overhead
```

Append `--no-fused-update --splitk-chunks 0` to match the frozen control's gradient reduction order. The default runs the existing fast v1 fused optimizer, which changes floating-point reduction order and therefore learning trajectories. Both modes use the workspace's shared cuda_update, fused_sepclip_update and splitk_linear implementations. The default two-thread setting remains available for concurrent sweeps.

## Changes

- The host mirror executes both residual stages and the readout with one native call. It preserves the eight-lane pairwise FP32 reduction used by NumPy on contiguous 64-element rows. The sampled actions still use the original NumPy Beta stream.
- The native HalfCheetah step binds persistent buffers for clipped controls, reward, observation and episode statistics. On ordinary steps the caller consumes borrowed arrays immediately, without allocating unused info columns. On any upcoming truncation it delegates the whole batch to the original Gym-compatible step before modifying state. This keeps the final observation, time-limit bootstrap and reset RNG intact.
- The native worker count is an explicit launch choice. Job 651 (limit 1) ran two rollout processes at a time. Aggregate SPS at 2, 4, 8, 12 and 16 threads per trainer was 182,682, 270,135, 318,258, 272,111 and 213,389. Eight threads consumed 14.43 cores across two runs. Two threads achieved the highest efficiency per core. The sweep used the shared host graph benchmark. The wall measurements below use actual SepClip training.
- Job 652 (limit 1) passed 104 tests covering host graphs, residual mirror parity, native vector environments and staggered resets. Jobs 653 and 654 (limit 2) exercised both v4 modes concurrently. Each matched all 12 non-timing TensorBoard series of its respective historical reference.

## Isolated training measurements

Each process runs 487 full iterations after the phase warmup, reaching 7,995,008 transitions. The shell timer includes interpreter startup, cached compilation and teardown. Queue time is excluded. The tests use seed 1. Each configuration has one isolated measurement, so small differences should be treated cautiously.

| Job (limit 1) | Trainer | Threads | Process seconds | Speedup over control | Last 20 return |
| --- | --- | ---: | ---: | ---: | ---: |
| 656 | Frozen control | 2 | 143.44 | 1.00× | 6,672.5 |
| 660 | Wall v4, original gradient order | 8 | 91.39 | 1.57× | 6,672.5 |
| 658 | Fast v1, fused | 8 | 73.42 | 1.95× | 8,222.8 |
| 657 | Wall v4, fused | 8 | 56.60 | 2.53× | 8,222.8 |

The same-thread comparison (658 vs 657) saves 16.82 s, or 22.9%. Median time per iteration for actor and sampling fell from 41.60 to 22.63 ms, and environment time from 58.65 to 42.91 ms. Optimizer time was similar at 26.16 and 25.68 ms. The exact comparison includes the thread change. The return difference between fused and control modes was already present in fast v1 and is not evidence of an algorithmic improvement.

[Results](../benchmarks/sepclip_wall_v4/results.json) include SHA-256 digests over sorted non-timing tags, step arrays and scalar arrays. [The comparison script](../benchmarks/sepclip_wall_v4/compare.py) verifies the full series for both modes using scripts/_runs.py. It selects the most recent run for each recorded experiment name. The reported wall times are the real field from time -p in the mlq stderr logs. TensorBoard SPS starts later in the process.
