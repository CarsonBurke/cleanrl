# Energy sweep v1 results

HalfCheetah-v4, 8M steps, seed 1. Jobs 20016-20019 (limit 6). Reference
`sepclip_control_head_619441fc` (same seed; numerics-driven rerun spread ~470).
Returns: last-20 mean, and matched-step means.

| Arm | @1M | @2M | @4M | @6M | Last 20 | entropy@8M | coupling KL | width ratio |
|---|---|---|---|---|---|---|---|---|
| control (Beta) | 2457 | 4626 | 6773 | 8309 | **8923** | -4.40 | - | - |
| full | **3721** | **5670** | **6919** | 7528 | 8270 | -8.55 | 1.33 | 0.76 |
| no coupling (shape only) | 3064 | 5423 | 6878 | 7592 | 8097 | -9.41 | 0 | 0.75 |
| beta64 (both off) | 2518 | 4596 | 6223 | 7197 | 7563 | -3.79 | 0 | 1 |
| no unary (coupling only) | 3145 | 5135 | 6356 | 6904 | 7439 | -5.94 | 2.67 | 1.28 |

Reading (one seed; differences under ~500 are not resolved):
- The 64-bin grid itself costs late: beta64 matches the control to 2M, then
  trails by ~1100-1350 from 6M on, while its entropy is *higher* than the
  control's. Suspects: fixed in-bin jitter (physical std floor 0.009, not
  credited), midpoint (not integrated) Beta discretization at narrow widths.
  Jobs 20029/20030 rerun beta and full at 256 bins to test this.
- Over the grid baseline, the energy terms help at every checkpoint (+1200 at 1M,
  +700 final for full). Shape terms mostly *narrow* the noise (width ratio 0.75,
  entropy -8.5 to -9.4 vs -4.4): a scale-free precision path, so faster
  exploitation early. Coupling alone redirects and widens noise (ratio 1.28);
  it speeds 1-2M but ends lowest.
- No arm beats the control at 8M. The early lead is real but does not survive;
  whether that is the grid handicap or premature narrowing is the open question.
- Rollout cost ~0.13 s per 1024 steps vs control 0.043 s (host C kernel plus box
  load; not attributed).

Codex critique: `codex_critique.md` (written before data). Its main points I
accept: v1 is an ordered autoregressive policy, not the symmetric Boltzmann
joint, so CRAM's relaxation and propagation do not transfer; 45 of 60 pair
outputs target cubic/quartic structure with weak signal; base-centering leaks
an effective unary field through couplings; the jitter floor and per-step mode
redraws are not gait exploration.

## Grid resolution test (jobs 20029, 20030; 256 bins)

| Arm | @1M | @2M | @4M | @6M | Last 20 |
|---|---|---|---|---|---|
| beta256 | 2559 | 3932 | 5178 | 5886 | 6306 |
| full256 | 2603 | 4920 | 6956 | 8040 | 8081 |

Resolution is not the cause: a 4x finer grid made the plain grid Beta worse
(6306 vs 7563 at 64 bins). Both grid-Beta runs sit below every continuous-Beta
control run on this seed (8454, 8708, 8923); the gap looks structural to the
grid representation, but two single-seed runs do not locate it. The energy
terms recover most of it at either resolution. 256 bins cost 3.5x rollout time
(0.45 s vs 0.13 s per 1024 steps); v2 stays at 64.
