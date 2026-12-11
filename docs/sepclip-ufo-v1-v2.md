# UFO representation pressure on the SepClip control (HalfCheetah-v4, 8M)

Port of "Are UFOs Real? Introducing Unified Factored Organizers" (arXiv 2611.11862) onto
`cleanrl/awr/ppo_continuous_action_ppo_sepclip_control_v1.py`. Trainers:
`cleanrl/ppo_continuous_action_sepclip_ufo_v1.py` (UFO fit on all rows) and `_v2.py` (fit on a
4096-row strided subsample per tap). `--ufo-target none` is the control code path.

Hardware: AMD Radeon AI PRO R9700, torch 2.14.1+rocm7.2. This differs from the historical CUDA
box. Runs here are bitwise deterministic per seed (seed-1 control rerun reproduced 6672.5 exactly),
so seeds 2 and 3 were added for the control and the main arms to measure variance.

## Results (trailing-20 return at 8M)

| Config | s1 | s2 | s3 | Mean |
|---|---:|---:|---:|---:|
| Control | 6673 | 8485 | 8470 | 7876 |
| Critic UFO k=16 (v2) | 8852 | 7518 | 8100 | 8157 |
| Critic UFO k=8 (v2) | 6258 | 7784 | 6235 | 6759 |
| Critic UFO k=8 (v1, full-row fit) | 8413 | | | |
| Critic UFO k=2 (v1) | 8369 | | | |
| Critic PCA rank-2 penalty (v1) | 7851 | | | |
| Critic frozen random UFO k=2 (v1) | 7804 | | | |
| Critic UFO k=4 (v2) | 6433 | | | |
| Critic UFO k=8, rho=1, lambda_max=3 (v2) | 5876 | | | |
| Actor UFO k=8 (v1) | 6856 | | | |
| Actor + critic UFO k=8 (v1) | 6335 | | | |

## Reading

- The v1 win (+17-26% over the seed-1 control) came from a bad control draw. Seeds 2 and 3 of the
  control score about 8480, near the historical 8923. The seed-to-seed spread of the control is
  about 1800, so single-seed differences below about 2000 carry no information.
- Critic pressure collapses the critic's last-tap effective rank from about 11-15 to about 2-3.
  The critic stays accurate (explained variance 0.84-0.96, against 0.94-0.95 for the control on
  seeds 2-3), but the policy does not benefit from it.
- There is a dose-response on seed 1: stronger compression (rho=1, k=4, k=8) scores worse, and k=16
  is the best. Across three seeds k=16 is neutral within noise (paired differences +2180 / -967 /
  -370). k=8 is probably harmful (mean -1117, worse on 2 of 3 seeds).
- Pressure on the actor hurts, as predicted: rank collapse, and rare states get pulled onto the
  on-gait manifold.

Verdict: no reliable gain. The paper's mechanism, compressing representations to speed
generalization, targets memorization-then-generalization on a fixed dataset. Online PPO on
HalfCheetah does not appear limited by that.

## Performance notes

`scripts/benchmark_ufo_update.py` times one compiled update in isolation. With full-batch
HalfCheetah shapes on ROCm: control 9.1 ms, frozen UFO 10.8 ms, learned UFO 17.7 ms (v1) and
13.1 ms (v2). Nearly all of v1's overhead was in the UFO weight-gradient GEMMs (narrow N, K =
49k rows), which are slow on this ROCm stack; the per-step sort costs 95 us. The ROCm profiler
segfaults (signal 11), and so does building several cudagraph-compiled models in one process,
so the benchmark runs each config in its own process.

## Untested direction

Invert the sign: use UFO reconstruction error as a learned measure of how unusual a state is.
Feed it to an exploration bonus or a per-state widening of the action distribution, rather than
pulling rare states onto the manifold.
