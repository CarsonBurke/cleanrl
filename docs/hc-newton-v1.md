# HalfCheetah-v4 GPU environment

This is an opt-in, standalone backend for the stock Gymnasium 0.29.1 HalfCheetah-v4 model compiled by MuJoCo 2.3.3. It leaves existing PPO runs and their native environment unchanged. FP64 is the default. Only AMD gfx1201 with PyTorch 2.14.1+rocm7.2 was exercised. The NVIDIA NVRTC path needs hardware validation.

## Interface

```python
import gymnasium as gym
import torch

from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
from cleanrl.shared.runtime import configure_runtime

configure_runtime()
with gym.make("HalfCheetah-v4") as reference:
    env = HalfCheetahVector(reference.unwrapped.model, 4096, dtype=torch.float64, seed=1)

# actor consumes the 17 raw observations and returns contiguous CUDA float32 actions.
with torch.inference_mode():
    action = actor(env.obs)
    obs, reward, truncated, final_obs = env.step(action)
```

The constructor extracts inertias, endpoint geometry and other constants once. A single GPU kernel advances the state, produces float32 policy I/O and resets expired lanes. Store the current observation before stepping. All outputs are reused. There are no true terminations. At step 1,000 use final_obs on truncated lanes for value bootstrapping, stop GAE propagation across the boundary and use obs for the next episode. The custom SplitMix64 and Box-Muller reset sampler matches the noise distributions but produces different samples from NumPy. The API charges the raw action cost and clips actuator inputs. Apply any external action wrapper before calling it.

For matched-state replay, HalfCheetah.step(state, clipped_action, out) uses contiguous tensors of the engine dtype with 27 state columns in qpos, qvel, qacc_warmstart order. Use disjoint buffers or exact in-place state. Neither interface propagates gradients.

## Solver

One GPU thread integrates all five 10 ms ticks. The mass matrix is built recursively from planar subtree moments. Reverse elimination avoids fill between legs. At each of up to 16 capsule endpoints the four friction pyramid edges reduce to three rows because the two transverse projections coincide. Doubling their weight preserves their objective. The kernel also handles six joint limits.

The solver selects between the previous acceleration and the smooth solution by cost. For a fixed set of violated inequalities the cost is quadratic in nine accelerations. If the full Newton step preserves that set, it solves the local quadratic and the solver can stop immediately. Otherwise a bracketed search follows the derivative through edge switches. This differs from MuJoCo's exact line search and floating-point order. Warm starts retain the constrained acceleration before implicit damping. See [MuJoCo 2.3.3 constraints](https://github.com/google-deepmind/mujoco/blob/2.3.3/src/engine/engine_core_constraint.c) and [forward dynamics](https://github.com/google-deepmind/mujoco/blob/2.3.3/src/engine/engine_forward.c).

## Measurements

All jobs used mlq with max parallel runs 1. Job 622 identified the GPU. Jobs 623 and 625 measured the initial solver and the active-set optimization. Jobs 627 and 628 measured the final physics and vector paths. Rates are medians of three trials in environment transitions per second. The vector test times 1,001 consecutive steps with device-resident random actions and synchronized wall time, including a reset. The physics test uses GPU events over 128 steps. Neither includes policy or optimizer time. Trial spread matters, especially FP32 at 4,096 lanes. See [physics data](../benchmarks/hc_newton_v1/physics.json) and [vector data](../benchmarks/hc_newton_v1/vector.json).

| Lanes | FP64 physics | FP64 vector | FP32 physics | FP32 vector |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 28,358 | 28,073 | 82,220 | 81,002 |
| 64 | 91,715 | 94,150 | 306,128 | 300,123 |
| 4,096 | 4.79M | 4.72M | 15.55M | 11.21M |
| 32,768 | 11.70M | 11.48M | 75.40M | 74.94M |

Job 627 restored reference state before each action. Maximum absolute observation errors on 128,000 random transitions were 8.68e-12 for FP64 and 0.00343 for FP32. For 16,384 deliberately penetrating contact and limit cases they were 2.72e-11 and 0.0154. Job 625 saw 0.0196 for FP32 on a different stress sample. The physics audit infers reward error from displacement. The separate vector audit compared actual float32 outputs to Gym on 4,096 mixed time-limit lanes with out-of-bounds actions. Maximum reward errors were 1.34e-7 and 7.76e-7.

## Reproduction

Run from the repository root. The policy audit reads only the pinned [seed-1 SAC weights](https://huggingface.co/sdpkjc/HalfCheetah-v4-sac_continuous_action-seed1) and checks their SHA-256 before loading.

```bash
mkdir -p .cache/hc_reference
curl -fsSL https://huggingface.co/sdpkjc/HalfCheetah-v4-sac_continuous_action-seed1/resolve/19da4f5726a22c0971c5c8b3b03b999170c80f30/sac_continuous_action.cleanrl_model -o .cache/hc_reference/sac.pt

submit_hc_audit() {
    local name="$1"
    shift
    mlq submit --name "$name" --max-parallel-runs 1 --time-limit 15m --cwd "$PWD" \
        --env OMP_NUM_THREADS=1 -- .venv/bin/python -u "$@"
}
submit_hc_audit hc_newton_confirm_v1 scripts/audit_hc_newton_v1.py --episodes 128 --stress 16384 --sizes 16 64 256 1024 4096 32768
submit_hc_audit hc_vector_audit_v1 scripts/audit_hc_vector_v1.py
submit_hc_audit hc_policy_stress_v1 scripts/audit_hc_policy_v1.py .cache/hc_reference/sac.pt
```

## Closed-loop transfer

Job 630 evaluated 128 starts. Job 631 expanded that sample to 512 paired native resets, with a deterministic tanh-mean SAC actor and 1,000 actions per episode. GPU and reference use the same float32 policy batch geometry. The sensitivity control changes only the initial native torso pitch by 1e-12 radians. See [policy data](../benchmarks/hc_newton_v1/policy.json).

| Physics | Mean return | Standard deviation | Minimum | Median absolute gap from native |
| --- | ---: | ---: | ---: | ---: |
| Native | 11,990 | 325 | 5,170 | 0 |
| Native with pitch perturbation | 12,012 | 125 | 11,584 | 116 |
| GPU FP64 | 11,968 | 589 | 2,352 | 95 |
| GPU FP32 | 12,007 | 120 | 11,666 | 109 |

The paired mean changes were −22.2 (SE 29.6) and +17.3 (SE 15.3). On the same 512,000 native policy transitions, restored-state maximum observation errors were 2.61e-10 and 0.00597. Native sensitivity helps explain why trajectories diverge despite small local errors. It does not resolve the lower tail of FP64 returns. A single frozen policy only tests native-to-GPU transfer. Policies trained on the GPU still need evaluation on the original engine before scores can be compared.

### SepClip control

Job 643 (limit 6) captured the native seed-1 control at 7,995,008 transitions using scripts/awr_capture_policy.py and CLEANRL_CAPTURE_STEPS=7995008. This actor collected the last rollout, before its optimizer update. Its trailing-20 training return was 6,672.5. Jobs 644 and 645 (limit 1 each) used the same policy audit with the capture path as the weights argument and --policy sepclip-mean or --policy sepclip-beta. Every training lane's frozen normalization statistics were used for 32 of the 512 episodes. The stochastic evaluation restarts the PyTorch GPU sampling stream for each simulator. This differs from NumPy sampling during training, and rejection sampling can desynchronize after states diverge.

| Action | Native | GPU FP64 | GPU FP32 |
| --- | ---: | ---: | ---: |
| [Beta mean](../benchmarks/hc_newton_v1/sepclip_mean.json) | 7,368 | 7,375 | 7,358 |
| [Beta sample](../benchmarks/hc_newton_v1/sepclip_beta.json) | 6,671 | 6,716 | 6,711 |

The sampled policy's paired mean differences were +45.7 (SE 34.1) and +40.2 (SE 37.4). These are simulator transfer checks. For native training wall time see [SepClip wall v4](sepclip-wall-v4.md).
