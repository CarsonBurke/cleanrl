# Was Eq. 9 centering implemented wrongly, and why did it lose?

Paper: Peng, Zheng & Liu 2026, arXiv 2610.14500v1. Implementation:
`cleanrl/ppo_continuous_action_sepclip_centered_activation_v1.py`, left unchanged.

**Verdict: no correctness defect, so no corrected version and no further training. What is in
question is whether the paper's result transfers to this network. The cause of the return deficit
remains unproven.**

The deficit: last 20 return 7040 against 8923 for `rtu_rtrl_v1_true_control`, run minutes before
the variant with the same flags, seed and budget. That control later reproduced bit-for-bit at HEAD
619441fc (job 16257). `sepclip_microscopy_v12_adam_control` (8454) is an earlier replicate from a
different file with different first-episode numerics, not a matched comparator.

## Reference against ours

| Item | Paper | Ours | Status |
|---|---|---|---|
| Eq. 9 algebra | `phi(z) - mean_i(phi(z_i)) * 1` | `a - a.mean(dim=-1, keepdim=True)` | Match |
| Axis | Neurons of a layer; batch and token handling not stated | Neurons, per sample | Match to the equation |
| Gradient through the mean | Not stated, no stop-gradient written | Flows | Consistent, not confirmed |
| Eq. 3 fixed shift | `b = E[phi(Z)]`, used in the controlled model | Not used | Different method, by design |
| Value of `b` here | Tanh gets `b = 0` because it is odd | SiTU's up factor is odd, so `E[product]` is 0 in expectation; realized bias/RMS was -0.108 at init | Eq. 3 is near a no-op only in expectation |
| What counts as `phi` for a gated unit | Not specified | Full gate-times-up product | Our reading, unverifiable |
| Placement | Post-activation in `x + W2 phi(W1 LN(x))` | Between product and down, in both stages | Second stage matches; first stage is a non-residual encoder, which Eq. 2 has no counterpart for |
| Normalization | Pre-LayerNorm, additive residual stream | Unit-norm branches and stream, scale 8 | Transfer untested |
| Initialization | Eq. 11 uniform; down init not stated | Orthogonal SiTU init, unit-L2 matrices | Transfer untested |
| Size | Effects shown at L = 10 and 20; only `(5,20,2)` at depth 2 | m = 43, 2 stages | Outside the paper's grid |
| Task | Supervised and generative, non-RL | PPO with linear lr anneal to zero | Transfer untested |
| Author code | None linked in the paper; one web search found none | | Fidelity is to the text only |

The host mirror is correct: `down(P a) = (W P) a`, with `W P` recomputed at refresh. Existing tests
check this and the gradient against finite differences. They show the code implements our formula,
not that the formula is the right transfer of the paper. An independent review of the code and
equations found no defect.

Two more points from the paper. ViT-Base with adaptive shifting retains a *higher training loss*
while gaining on test loss and accuracy, and RL returns here measure performance on the training
MDP. Section 5 also says the shifts are diagnostic interventions, not prescriptions, and do not
guarantee benefit for every architecture.

## Evidence

**The paper's sharpness channel is small here (measured on control snapshots).** Eq. 54 scales the
all-ones eigenvalue by `1 + m*mu^2/q`. For ReLU at m = 200 at initialization, `m*mu^2/q` is about
93. For the control it is at most 1.22 at any stage and snapshot, and under 0.2 in half the stages.
The centered run's own log shows centering lowering the proxy by 1-8% in frozen states. Across
runs the variant's sharpness was higher than the control's. This explains a lack of upside. It does
not explain a loss.

**Eq. 9 removes a different thing here.** The removed energy is 1-4% of activation energy, and its
split varies. At 4M and 8M the highest-bias stages (actor first, critic second) are 2.4-2.9x more
static than state-dependent, and the other stages are mostly state-dependent. At initialization
state-dependent dominates in all four. For ReLU at (50, 200, 20) the removed share is about 21%,
almost all static. That ReLU figure is from one seed, averaged over stages.

**The teacher-student assay fails its own validity rule.** Files `teacher_student_paper.json` and
`teacher_student_ours.json` (jobs 16217, 16218), from
`scripts/audit_activation_centering_teacher_student.py`. The rule fixed before the run was that ReLU
at (50, 200, 20) must lose early and finish lower in 7/8 seeds. Shifted ReLU finished lower in 8/8
(about 6%) but led from about step 3, so the reversal did not reproduce. The paper's Figure 2 shows
a shifted plateau of about 100 steps that this harness lacks. Its lr and batch size are not given in
the paper and were assumed. Under the rule, nothing below is evidence about the paper. I did not
search settings to make it pass.

Descriptive results, final held-out MSE relative to unshifted, 8 paired seeds, roughly 20
uncorrected comparisons:

| Model | Eq. 9 ratio | Eq. 9 lower |
|---|---|---|
| ReLU (50, 200, 20) | 0.94 | 8/8 |
| ReLU (20, 80, 10) | 0.95 | 8/8 |
| ReLU (64, 43, 2) | **1.59** | **0/8** |
| SiTU (50, 200, 20) | 1.00 | 5/8 |
| SiTU (20, 80, 10) | 1.00 | 3/8 |
| SiTU (64, 43, 2) | 1.01 | 2/8 |

| Our network, teacher | Both | First only | Second only | Both, detached |
|---|---|---|---|---|
| Random | 1.12, 1/8 | 1.13, 0/8 | 0.96, 4/8 | 1.20, 0/8 |
| 8M control actor | 1.03, 1/8 | 1.00, 4/8 | 0.98, 5/8 | 1.03, 1/8 |
| 8M control critic | 1.00, 4/8 | 1.01, 4/8 | 1.03, 3/8 | 0.98, 5/8 |

Trained teachers come from one control run, so these seeds vary only initialization and data. The
SiTU (50, 200, 20) fit barely progressed (MSE about 5), so that row says little.

Two patterns are worth keeping, with the rule's caveat. The sign flip in ReLU between deep and
two-block models is large, and it agrees in direction with the paper's own warnings: its Figure 12
reports harm at d = 5, L = 20 and improvement growing with size, and its Figure 13 shows optimal
`b` spread widely at L = 2 (std 0.146 against 0.004 at L = 20). And detaching the mean did not
rescue anything, so gradient flow through it is not supported as the problem.

## Ranked hypotheses for the loss

1. **Small, shallow network with no bias to remove.** There is no upside channel, and at two blocks
   centering costs something. Supported by the sharpness numbers and, descriptively, the ReLU flip.
   The size of the fit loss on our own network is 0-13%, and its link to a 21% return deficit is unproven.
2. **Removing a direction in the first stage, the encoder with no residual path.** The discriminator
   attributes 0.71 of 0.78 and 1.62 of 1.63 policy KL to this stage, and random directions act
   similarly, so this is sensitivity to any such change rather than something about all-ones. The
   random-teacher fit is worse only when the first stage is centered. On the trained actor the
   first-only row is neutral, which cuts against this.
3. **Interaction with the RL loop.** Would need variant-state checkpoints, and none exist. The
   variant's logged actor gradient norm runs lower than the control's from 2M to 6M. Its `first_energy`
   rises to 5%. Neither establishes a cause.
4. **Seed noise.** Not excluded: one seed per arm, and the earlier control replicate differs by 469. The variant's
   gap is 3-4x that and persists throughout, which argues against noise as the whole story, but this
   is not a calibrated floor.

The paper's early-loss, late-gain pattern may also need more than this budget, because lr reaches
zero at 8M. The gap at 8M shows no closing: 1382 at 4M, 2261 at 6M, 1830 at 8M. This does not rule
it out for an unannealed run.

## Decision

No more training. The closest paper-faithful placement is the second stage only, and that is the
one run with a real rationale, but on the control the actor's second-stage bias is near zero and the critic's `m*mu^2/q` is about 1.
The paper's mechanism has little room to help, and the likely best outcome is about the control's
return, so I did not run it.

If this question is reopened, the cheapest decisive check is one re-run of v1 with checkpoints,
replaying updates at the variant's own states, which separates hypothesis 3 from 1 and 2. For
activations with real positive bias, the assay would first need to reproduce the paper's reversal.
