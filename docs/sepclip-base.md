# Fast SepClip research runs

Start with [base v5](../cleanrl/ppo_continuous_action_sepclip_base_v5.py) when changing a loss, a critic, or an exploration strategy. Both the captured and eager paths call the trainer's own `ppo_loss`. The [wall v4 baseline](sepclip-wall-v4.md) is faster for the unchanged algorithm. Its fused kernel implements the original loss and trunk directly, so edits to the Python loss would have no effect there.

## Create and launch

From the main checkout, create an independent file and edit it before submitting.

```bash
.venv/bin/python scripts/sepclip.py new critic_memory_v1 --hypothesis "A recurrent critic reduces value error after contact."
.venv/bin/python scripts/sepclip.py submit critic_memory_v1 --dry-run
.venv/bin/python scripts/sepclip.py submit critic_memory_v1 -- --save-model
```

The launcher prints the exact mlq command and submits in the foreground. Record the returned ID. Run the project's autocull supervisor with your experiment prefix and a comparable reference. Use `mlq status`, `mlq logs JOB` and `scripts/watch_run.py` as usual.

| Profile | Queue limit | Physics threads | Intended use |
| --- | ---: | ---: | --- |
| solo (default) | 1 | 8 | Fast wall time for a single run or an uncharacterized variant |
| sweep | 6 | 2 | Aggregate throughput for standard trainers |

Use `--name` for a distinct run label, `--env` for a different v4 task, and `--time-limit` for longer workloads. Place these before the standalone `--`. Put new trainer flags after it. The defaults are seed 1, 16 environments and an 8M budget. The script never starts training outside mlq. For other batch shapes use the direct mlq workflow in CLAUDE.md.

## Measure a change

```bash
.venv/bin/python scripts/sepclip.py submit sepclip_base_v5 --name base_reference
.venv/bin/python scripts/sepclip.py submit sepclip_base_v5 --name base_original_order -- --splitk-chunks 0
.venv/bin/python scripts/sepclip.py compare --jobs 656 680
.venv/bin/python scripts/sepclip.py compare --jobs 656 683 --exact
```

Replace the example IDs and names with your own. Job comparison resolves the run from the successful attempt window and reads the process timer from stderr. The timer includes startup and shutdown and excludes queue time. Directory comparison also accepts exact paths or unique seed-1 experiment names. Both print median phase times, final trainer SPS and trailing-20 returns. Use `--exact` for execution-only changes with the same reduction order. It checks logged steps and raw scalar bytes for every non-timing tag. For algorithm changes compare learning curves at matched steps with `scripts/score_runs.py`.

## Where to make changes

- **Objective or critic.** Edit `ppo_loss` and the critic. Add extra per-row tensors to the `fields` dictionary and the loss signature together. [RolloutUpdate](../cleanrl/shared/rollout_update.py) captures on the first real batch and stages successive batches into the same buffers. Shape, dtype, device and keys must stay fixed. Gathered rows use the trainer's permutation. Copy returned metrics before the next replay.
- **Schedules.** Captured Python constants stay fixed. Pass changing values as tensor fields or update persistent device buffers in place. Use the graph's learning rate setter for Adam. Assign every optimized parameter to one clipping group. New heads under the actor or critic inherit the appropriate group.
- **Actor or distribution.** Update the host mirror, action sampler, device log probability and entropy together. The stock [host mirror](../cleanrl/shared/sepclip_host_v1.py) assumes two 64-wide residual stages and a Beta head. The base compares concentrations at initialization and after the first update. Those checks cannot validate all states or a new sampling law. Add a targeted parity test before relying on scores.
- **Changing shapes or control flow.** Use `--no-capture-update` when static capture is unsuitable. Add `--no-compile` for eager debugging. Keep Inductor graph trees disabled on compiled peers that share parameters with a manual capture. Avoid host synchronization inside the optimizer.
- **Checkpointing.** `--save-model` stores model weights, per-lane observation statistics, arguments and the final step under the run directory for evaluation. This omits optimizer, RNG and simulator state and cannot resume training exactly.
- **Reusing parts separately.** The native `make_rollout_step(env)` returns borrowed arrays and only constructs full infos on boundaries. Consume these arrays immediately. The default two-thread sweep setting is intended for six concurrent jobs. For a new machine first measure aggregate throughput with `scripts/benchmark_rollout_scale.py` and then time the complete trainer.

## Measurements on this checkout

The original control took 143.44 s (job 656). The editable v5 with split-K gradients and checkpoint saving took 69.26 s (job 680), a 2.07× speedup. Its trailing-20 return was 6,396.1 versus 6,672.5 for the control. Split-K changes summation order, so use a matched v5 baseline when judging new ideas. These are individual seed-1 HalfCheetah-v4 runs with a 7,995,008-step endpoint on AMD gfx1201, ROCm 7.2. NVIDIA timing and other tasks remain unmeasured.

With `--splitk-chunks 0`, v5 matched all 12 logged learning series bit for bit through the final step (job 683). That run took 97.30 s sharing the machine. Use it as a parity check. The isolated wall comparison above includes the change from two to eight physics threads. Median environment time fell from 128.89 to 44.46 ms and update time from 99.22 to 50.00 ms per iteration.
