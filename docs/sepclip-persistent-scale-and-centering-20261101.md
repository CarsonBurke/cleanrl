# SepClip: persistent update scale and activation centering

Two separate questions, one seed per arm, HalfCheetah-v4, 8M steps. Neither change should become the default.
Details: `benchmarks/sepclip_persistent_scale_v1/results.md` and
`benchmarks/sepclip_centered_activation_v1/paper_fidelity.md`.

## The control

Matched control: `sepclip_control_head_619441fc` (job 16257), the frozen control script at the
variant's revision, same argv and environment apart from script and run name. It reproduced
`rtu_rtrl_v1_true_control` bit-for-bit over 8M steps: all 7964 returns and every loss and gradient
scalar. So the commit between them changed nothing on this path, and they are one sample.

`sepclip_microscopy_v12_adam_control` (8454) is not matched. It is a different script, and it differs
from the matched control before any update, for a reason nobody has identified. It is an earlier
replicate, useful only as one rough noise estimate of 469.

| Arm | @1M | @2M | @4M | @6M | Last 20 |
|---|---|---|---|---|---|
| Matched control | 2457 | 4626 | 6773 | 8309 | 8923 |
| Earlier replicate (v12) | 2910 | 4770 | 6620 | 7669 | 8454 |
| Persistent peak scale (A) | 2201 | 3735 | 4998 | 6043 | 6501 |
| Eq. 9 centering (B, earlier run) | 2351 | 4251 | 5391 | 6049 | 7040 |

## A: persistent per-parameter update scale

Choice: replace Adam's `sqrt(v_hat)` with `u = max(0.999 u, |m_hat|)`, which is exactly the author's
`BoundedOptimizer`. Same first moment, lr schedule, `eps`, network and objective. Adam's `v` already
persists across episodes and rollouts, so this tests the peak statistic and its per-coordinate step
limit, not persistence. `StreamingOptimizer`'s literal `beta=.99995` would hold a peak for nearly the
whole 4870 updates while the critic gradient falls about 60x, so it was not run. Memorax's adaptive
mode is an RMS statistic, the one Adam already has.

Result: 27% below the matched control (6501 vs 8923), behind at every checkpoint. It also took longer,
110 s vs 94 s, though only about 2 s of that is `update` time.

Same-seed parity: variant and control are bit-equal through iteration 1 and diverge right after the
first update. Past that the scripts differ only in the optimizer, logging and checkpoints.

Confirmed: steps are about half of Adam's early and up to 1.8x later on the same states, with
cosine to Adam of 0.75-0.95. Hypotheses: losing Adam's noise damping, and undersized early steps.
Neither was isolated. Untested: peak of `|g|` (AdaMax) and `StreamingOptimizer` with its trace.

Confidence: high that this variant lost on this seed and task; moderate that the rule is worse in
general, from one seed and one task; low on mechanism.

Five checkpoints with config and source are in
`runs/HalfCheetah-v4__sepclip_persistent_scale_v1__1__1793583215/`. Tests: 7 passed (job 16215).

## B: why centering lost

Confirmed: no implementation defect. Eq. 9's algebra and axis match, the host mirror is correct, and
the paper does not specify stop-gradient. No author code was found, so fidelity is to the text, and
how Eq. 9 applies to a gated product is our reading of it. No corrected version was warranted.

Confirmed on control states: the paper's sharpness term is at most 1.22 here, against about 93 for
its ReLU at m = 200, so its benefit has little to act on.

Not confirmed: why returns fell. The ranked hypotheses are a small shallow network with no bias to
remove, sensitivity of the first stage (a non-residual encoder), interaction with the RL loop, and
seed noise.

Limit: the teacher-student assay failed the validity rule fixed in advance. Shifted ReLU finished
lower at paper size in 8/8 seeds but never showed the paper's early loss. Its results are descriptive
only. They include one notable pattern, ReLU helped at depth 10-20 but 1.59x worse MSE at (64, 43, 2).

No further runs: second-stage-only is the one paper-faithful placement left, but the actor's bias there
is near zero and the critic's `m*mu^2/q` is about 1, so the paper's mechanism has little room to help.

Confidence: high that the code implements Eq. 9 as written; low on why returns fell. The 8923 control
ran minutes before the centering run but was not re-paired against it at the same revision, so that
comparison rests on the control having reproduced bit-for-bit.

## Actual cost

| Job | Purpose | Time |
|---|---|---|
| 16221 | Persistent-scale run | 110 s |
| 16257 | Same-revision control | 94 s |
| 16215 | Contract tests | 18 s |
| 16252 | Host kernel parity | 4 s |
| 16217 | Assay, paper architecture | 869 s |
| 16218 | Assay, our architecture | 167 s |

About 21 minutes of queue time in total, plus three independent reviews outside the queue.
