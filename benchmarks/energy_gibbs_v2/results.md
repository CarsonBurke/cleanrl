# Energy Gibbs v2 results

HalfCheetah-v4, 8M steps, seed 1, 64 bins. Jobs 20034-20037, 20040, 20041 (limit 6), all
succeeded. Reference: `sepclip_control_head_619441fc` (continuous Beta, 8923; reruns
8454 / 8708 / 8923, so differences under ~500 are unresolved).

| Arm | @1M | @2M | @4M | @6M | Last 20 | entropy | coupling KL | clipfrac |
|---|---|---|---|---|---|---|---|---|
| control (Beta) | 2457 | 4626 | 6773 | 8309 | **8923** | -4.40 | - | - |
| v1 full (ordered sweep) | 3721 | 5670 | 6919 | 7528 | 8270 | -8.55 | 1.33 | - |
| traj, mode start, K=1 | 3628 | 5470 | **7241** | **8345** | 8787 | -10.6 | 15.8 | 0.127 |
| traj, sampled start, K=2 | 807 | 3463 | 6253 | 7150 | 7450 | -6.73 | 10.4 | 0.173 |
| pl, no coupling | 2527 | 3863 | 5087 | 5805 | 6040 | -7.81 | 0 | 0.032 |
| pl, K=4 | 2885 | 3971 | 4988 | 5433 | 5834 | -9.21 | 1.75 | 0.040 |
| traj, mode start, K=2 | 1443 | 3705 | 4927 | 5266 | 5431 | -8.80 | 7.27 | 0.140 |
| pl, K=2 | 3240 | 4574 | 3 | 18 | -291 | -9.14 | 35.4 | 0.014 |

Reading (one seed):
- Best arm: exact trajectory likelihood, mode start, one sweep. It leads the control at
  every matched checkpoint through 6M and is level with it at 8M. It is also the only arm
  in which every cell is drawn exactly once, so the scored chain *is* the action: it has
  no latent draws, and it is an exact autoregressive policy (the cells after i still sit at
  their deterministic start). Its +500 edge over v1 full is at the noise floor.
- Extra sweeps hurt: mode start with K=2 scores 5431. Scoring intermediate draws adds
  latent variables whose log-probs enter the ratio without affecting the action. The
  sampled-start K=2 arm has even more latents and still beats it, so the latent count
  alone does not explain the ordering.
- Scope: every pl arm here put the pseudolikelihood inside PPO's per-cell clipped ratio.
  That is not the agreed CRAM objective (pseudolikelihood fit to an advantage-weighted
  target, with no ratio). So these arms test PL-as-PG and say nothing about AWR-PL, which
  v4 (`energy_awr_pl_v4`) tests.
- Pseudolikelihood is not a policy gradient. The per-cell ratios ignore how a change in a
  coupling moves the other cells' distributions (see the Codex counterexample). In the K=2
  arm the coupling then grows unchecked: its KL reaches 35 and the run collapses after 2M.
  Even without coupling, where pl is the exact likelihood, per-cell clipping (6040) loses
  heavily to the joint clip (v1 nocoupling, 8097). Clipping each factor separately lets the
  joint ratio drift by up to 1.2^6.
- The grid cost (beta64 7563 and beta256 6306, against the control's 8923) is still present
  in all of these arms.

Next (v3): drop the grid. In the continuous limit, one sweep is an autoregressive Beta. Each
cell's conditional mode and concentration are shifted by bounded, standardized features of
the earlier joints. The shift is scale-free and starts at zero, so at init the policy is
exactly the control.
