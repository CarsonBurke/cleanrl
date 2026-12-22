# HalfCheetah-v4 ceiling with the true simulator as the planner (hc_ceiling_v1)

Setup: MuJoCo 2.3.3, gymnasium 0.29.1, half_cheetah.xml from gymnasium (h=0.01, frame_skip=5).
The planner is receding-horizon MPPI. It runs batched `mujoco.rollout` from the env's exact
qpos/qvel/act/qacc_warmstart and executes the elite plan's first action inside a real
`gym.make("HalfCheetah-v4")` (reset seed=1). Every sequence was replayed in a fresh env, and every
replay reproduced the executed return to within 1e-9.
`analyze_exploit_v1.py` audits each substep: power by source, contacts, limits and energy.

## Returns (validated replay, 1 iteration per step, warm-started)

| run | H | N | sigma/temp | return | mean vx |
|---|---|---|---|---|---|
| sweepA | 10 | 1024 | .4/.3 | 1,756 | 2.0 |
| calib / sweepA | 20 | 512/1024 | .4/.3 | 6,716 / 6,139 | 7.0 |
| **sweepA** | **40** | **1024** | **.4/.3** | **944,646** | **945** |
| sweepA | 40 | 1024 | .7/.1 | 109,019 | 109 |
| sweepB | 80 | 1024 | .4/.3 | 5,494 | 5.7 |
| sweepB | 120 | 768 | .4/.3 | 1,873 | 2.1 |
| robustA (v2, dt-robust) | 40 | 512 | .4/.3 | 7,492 | 7.8 |
| robustB (v2, dt-robust) | 40 | 512 | .7/.1 | 10,826 | 11.2 |

Return does not scale smoothly with horizon. With a fixed budget, H>=80 is under-optimised.
H=40 is the horizon that sees far enough to find the blow-up and is still optimisable.

## What the 945k behaviour is (actions_sweepA_H40_N1024_T0.3_S0.4_I1.npy)
1. t=0-700: the cheetah somersaults forward like a wheel. Pitch rate reaches ~20 rad/s and
   vx climbs from 5 to 88 m/s. Contacts are brief foot/head touches with depth of 9-15 cm or less.
   This phase is already non-physical. Mechanical energy above the initial value goes past
   *all* actuator work done so far at t=688 (16.2k return so far), and passive damping dissipates
   ~1.4x the actuator work. A legitimate run keeps 2-7% of it (robust runs: max ratio 0.07-0.12).
2. t=794-797: the body is airborne and joint-limit constraints go unstable. Joint speed reaches
   2106 rad/s, limits are violated by 20.8 rad and the torso ends up at z=-10.7 m, i.e. inside
   the floor. The contact solver then resolves 10.7 m of penetration in one step (efc force
   8e5). This launches the body at vx~1850 m/s.
3. t=800-1000: ballistic flight up to z~13 km at ~4600 m/s with no contacts. KE rises from
   3e7 J to 1.7e8 J with no contacts and ~900 J of actuator work, which is energy injection
   from in-flight joint-limit instability. The final KE is 2900x the total actuator work (6e4 J).
   Over the episode the body makes 188 net rotations, and 44% of steps are inverted.
- sigma=.7 (109k) shows the same mechanism: rolling to 127 m/s, then a joint-limit blow-up at 900+.

## Physical ceiling estimate (v2 dt-robust MPPI)
The v2 planner scores each sample by min(return at h=0.01, return at h=0.005). Its runs keep
energy consistent (max (E-E0)/W_act = 0.07) and peak joint speed is 33 rad/s. Both still roll or
somersault (38 and 79 rotations). The best is 10.8k, which is below the 18.8k RL policy, so
this planner only gives a *lower bound* on the physical ceiling.

## Not done
- Open-loop 1000-step CEM polish.
- Multi-iteration or larger-N physical planning.
- Seeds other than 1.
- Comparison of the horizon sweep at equal optimisation budget.
