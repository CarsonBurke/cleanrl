# Beta chain v3 results

HalfCheetah-v4, 8M steps, seed 1. Jobs 20098-20100 (limit 6), all succeeded. The control
is `sepclip_control_head_619441fc` (8923; reruns 8454 / 8708 / 8923).

| Arm | @1M | @2M | @4M | @6M | Last 20 | coupling KL | mode shift rms | log-prec shift rms |
|---|---|---|---|---|---|---|---|---|
| control | 2457 | 4626 | 6773 | 8309 | **8923** | - | - | - |
| full (G and K) | 3035 | 4731 | 6378 | 7474 | 8246 | 0.39 | 0.54 | 0.16 |
| precision only (K) | 2846 | 4848 | 6587 | 7605 | 8171 | 0.13 | 0 | 0.25 |
| mode only (G) | 3139 | 4591 | 6227 | 7362 | 7970 | 0.30 | 0.58 | 0 |

Reading (one seed):
- Coupling the joints autoregressively, with the grid gone, gives the same pattern as
  every energy arm: ahead at 1M (+400-700), then behind from 4M on. All three arms end
  below the lowest control rerun.
- The couplings are used (mode shifts of about 0.55 sd) but are not worth their cost
  late. The early edge matches noise that is narrower or more structured early, which
  the control reaches anyway by 2M.
- Together with the grid v1/v2 arms, this suggests that the conditional structure between
  action dimensions, as trained by the PPO ratio, is not a lever on HalfCheetah. v2's best
  arm came closest to the control only through its grid-native unary shape.
