# Sepclip RTU-RTRL results

Applies Farr et al., "Streaming RL under Partial Observability with RTRL" (arXiv 2605.24709v2), to the Adam sepclip control. No arm beat the control on HalfCheetah, so nothing here should replace it.

All training runs are HalfCheetah-v4, 8M steps, seed 1, compiled, with the control's flags (`--learning-rate 0.0024 --no-norm-adv --no-clip-vloss --clip-coef-upper 0.2`). Scores are the mean of the last 20 episodes. Single-seed gaps of a few hundred points are not resolved.

## What transfers from the paper

Kept:

- The linear RTU recurrence, paper Eq. 5
- Exact RTRL influence traces, with the complex symmetry that lets W use one trace
- Phantom-gradient credit
- One-step encoder credit
- Resets that clear state and traces

Changed:

- Batched PPO instead of streaming actor-critic, so no eligibility traces or ObGD
- Beta policy kept
- 32 units instead of 192
- A doubling scan on the GPU after each rollout, instead of a per-step update
- State also reset on truncation
- v1 and v2 add a residual branch by default; `--topology insert` is the paper layout

## Results

| Version and arm | Job | Last 20 | @4M | @6M |
|---|---|---|---|---|
| `off`, also the true control | 15802, 15835 | 8923 | 6773 | 8309 |
| v2 `critic`, Markov actor | 15852 | 8635 | 6687 | 7725 |
| v1 `onestep` | 15830 | 8086 | 6434 | 7604 |
| v1 `refreshed`, hit the 15-minute limit at 7.76M | 15829 | 8005 | 6197 | 7503 |
| v1 `insert` | 15831 | 7625 | 5989 | 6927 |
| v2 `nomem`, same branch with links cut | 15856 | 7534 | 6014 | 7027 |
| v3 `rtrl`, input fusion | 15874 | 7175 | 5810 | 6627 |
| v1 `rtrl` | 15828 | 7052 | 5767 | 6349 |

With velocities masked:

| Version and arm | Job | Last 20 | @4M | @6M |
|---|---|---|---|---|
| v2 `off` + position differences | 15854 | 6979 | 5808 | 6624 |
| v3 `rtrl` | 15873 | 4837 | 4393 | 4604 |
| v1 `rtrl`, reproduced by v2 | 15833, 15855 | 4738 | 3866 | 4450 |
| v2 `off` | 15853 | 4730 | 4221 | 4591 |
| v1 `onestep` | 15834 | 4719 | 4304 | 4582 |

`off` and the true control scored the same, so the runs look reproducible. The 8454 recorded for this control earlier is therefore not same-seed run noise; its cause was not identified.

## Findings

- **Derivatives are correct.** RTRL matches a BPTT reference to about 5e-16 relative error. Linearization error falls to under 1% by the end of training.
- **Most of the deficit does not need memory.** `nomem` loses 1389 points and `rtrl` loses 1871. The difference is within `nomem`'s ±478 spread over those episodes.
- **The cost shows up in the actor.** A recurrent critic alone loses 288, with about a 10% branch share. The actor's branch reaches about 42% in `nomem`. The mechanism is not established.
- **Memory stays short.** Median memory stays at 2.5 to 4 steps in every arm and barely moves from initialization.
- **Input delivery did not fix the masked task.** v3 gains about 100 points over masked `off`, while one explicit previous-frame difference gains about 2250.
- **Decodability does not predict usefulness.** In v3, a linear probe decodes the non-forward velocities from z at R² of about 0.94, at least as well as two frames. The forward-velocity probe is unstable and ends at -5.07.

HalfCheetah observations exclude rootx, so neither differences nor memory can compute forward velocity directly. The position-differences arm is a memoryless reference, not an information ceiling.

Untested hypothesis: the trunk's unit-L2 weight rows limit the precise cancellation needed to extract a small difference from z, which explicit differences do not need.

## Cost

Measured with 1M-step throughput runs, one at a time (jobs 15878, 15879, 15880). These are not learning evidence. Other queue jobs can still affect them. Final SPS was dominated by warmup and compilation, so the comparison uses median per-rollout spans. VRAM is the peak whole-process figure sampled from the driver about every 3 seconds.

| Arm | Per-rollout total | Traces | Update | Peak VRAM |
|---|---|---|---|---|
| `off` | 0.208 s | n/a | 0.010 s | 908 MiB |
| v1 `rtrl` | 0.242 s (+16%) | 0.011 s | 0.015 s | 1448 MiB (+59%) |
| v3 `rtrl` | 0.226 s (+9%) | 0.011 s | 0.013 s | 1402 MiB (+54%) |

This does not meet a strict reading of "no notable extra compute", mainly because of VRAM. `refreshed` is not viable as run: it took 14.4 minutes under load.

## Conclusion

Keep the control. RTU in this form costs score on an almost fully observed task and did not capture the available gain on the masked one. Further work should start from the untested hypothesis above and should only continue if it can show a benefit on the unmasked benchmark tasks. Only HalfCheetah was run; Hopper and Walker2d are untested.

## Files

- `cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v1.py`: paper application and its ablations
- `cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v2.py`: head selection, `--no-memory`, position differences, velocity probe
- `cleanrl/ppo_continuous_action_sepclip_rtu_rtrl_v3.py`: input fusion of a linear observation recurrence
