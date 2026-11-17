# SepClip Stream Intentional v1, HalfCheetah-v4, seed 1

Job 16374: succeeded through the 870 s wall limit at 2.844M of the 8M budget, not diverged. Checkpoint: `runs/HalfCheetah-v4__sepclip_stream_intentional_v1__1__1793598180/final_state.pt`. Box load varied: interval SPS 2810 at 950k, 5130 at the end.

| Trailing-20 at step <= S | Intentional v1 | S0 (16300) | `rtuaudit_A_off` control |
|---|---|---|---|
| 500k | 1834 | -18 | 595 |
| 1M | 3016 | 319 | 2460 |
| 1.5M | 3896 | 1055 | 3592 |
| 2M | 4450 | 1209 | 4693 |
| 2.5M | 4809 | 1403 | 5384 |

Intentional's last 20 at 2.84M: 5287; the control at 2.97M: 5903.

One seed. The rule's components change together, so no difference is attributed to any one of them. The control is a different update regime with 16 envs, and its execution differs (`CLEANRL_ENV_SPIN=5000`), and this run was alone against shared load, so curves at matched steps are not matched in wall time. Nothing here replicates the paper or supports its bound under Beta and retraction.

Logged: critic update L1 mean .48-.53 after the start (first step max 69.5), actor .09-.16. Actor KL p50 about 3e-5 to 6e-5 against S0's 1e-6 to 2e-6. Actor sigma_hat and per-parameter RMS keep growing, and E policy max reaches 52 at 2.8M, so the actor's trend past 2.8M is unknown.
