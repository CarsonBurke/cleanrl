# RTRL and TPC on SepClip: what is known, 2026-11-02

No experiment so far shows recurrent state holding useful information beyond the current observation on HalfCheetah, and no experiment has tested TPC as a learning rule on this network. Score comparisons cannot settle either point at current noise, so the next experiments should measure information and signal directly.

Labels: **[code]**, **[measured]**, **[derived]** (hand algebra, not executed), **[hypothesis]**. From three read-only audits on this date, with the load-bearing code and placebo claims rechecked against source and tfevents. All returns are seed 1. No jobs were run for this note.

## Mechanism

**What trains the recurrent state.** Only the clipped-advantage score (actor) or return regression (critic) reaches the cell, through the influence trace [code: `rtu_rtrl_v1:637-665`]. Input is hidden features or observation, with no past action or reward. No loss asks z to predict anything. Each network has its own cell.

**The credit is right; the question is the signal.** Trace cosines against BPTT are at least .98 for nu and inject (project .69-.90) [measured, `diag_credit`, 6-8M]. Correct derivatives of a target with little memory-relevant content still train nothing useful.

**Across updates.** z and traces are built once per rollout. Every optimizer step reuses anchor z plus a linear phantom of the parameter change, so later epochs clip the ratio of a policy that never ran [code: `rtu_rtrl_v1:399-401,904-914`]. Refreshed mode rescans z but not traces. Linearization error is small relative to ||z||, but that norm includes a large constant part, so the figure flatters it.

**Across trajectories.** Any done, including truncation, zeroes the link for z and traces. Nothing episodic survives except weights, optimizer state and normalizers [code]. With memory of a few steps against T=1024, rollout carry affects few steps [derived].

**What z would have to hold.** HalfCheetah's observation is close to Markov, so the candidates are contact or acceleration cues, inferred past noise, and smoothing. Elapsed time cannot fit in 3-4 steps. Hopper and Walker2d clip velocity at +-10, a real but untested source of partial observability [code].

**What the branch looks like.** Actor share is .36-.47, with a large constant part (resultant .50-.55) and a participation of 3.5-7.9 out of 64 dimensions [measured]. That reads as a large, mostly feedforward path with a short low-pass filter [hypothesis]. Cutting the links keeps 39%, 72% and 77% of the branch's frozen value in cells A, B and C, though see the placebo section on what that mode measures.

## TPC correctness

There are three different algorithms under this name:

| File | What it computes | Status |
|---|---|---|
| `rglru_tpc_v1` | Paper's dynamics, unit weights, on a skip network | Faithful; not the gradient here |
| `rglru_tpc_v2` | One reverse sweep plus a lookahead on `first` | BP except `first` [code, rechecked]; frozen-energy arm is plain BP |
| `tpc_rtrl_v1` | RTU trunk with PC | Crashes at iteration 1: `pc_audit` is `no_grad` around `autograd.grad` [code, rechecked]. Never ran, so no result is affected |

- **v1's skip-topology error does not vanish.** It is first order in the nudge, and the parameter step divides by the nudge, so it survives n to 0 and also K to infinity [derived]. K=3 cosines of -.15 and -.38 and a return of -22 fit that [measured, 16093], so v1 cannot test PC against BP.
- **v2 cannot test TPC either.** Recurrent credit is identical to BP at any nudge, so its PC-vs-BP gap cannot be credited to the recurrent path [derived].
- **The tests have blind spots.** A flipped v2 lookahead sign would pass, since the force value is never pinned. Trace errors pass, since both rules share `rollout_state`; only v1's finite-difference test checks them. The copy task parity is algebraic at K=1, and initial eigenvalues already span its gap of 10 [derived]. It shows history credit beats one-step (.46 vs .34-.35), not that memory was learned.
- **The name hides a missing part.** Predictive coding's usual signal is a prediction error on the next input. Here the energy has only the RL output term plus internal relay errors, so nothing supplies predictive information [code; what that costs is a hypothesis].

So earlier statements that tPC "reproduces BP learning" or that the paper's separation "reproduces" do not carry over: the first is a tautology for frozen energy, and the second holds only as an ordering on another cell with a failing reference.

## Why score comparisons do not decide this

- Control seeds 2-4 and the 50M control give an SD of about 590 at 2M and 410 at 8M, on a schedule that differs from the 8M run. A difference between two runs needs more than that.
- Same flags, same seed, different code vintage: BP gave 8077 and 6776.
- Treat gaps under about 1200 at 8M and about 2000 mid-curve as unresolved.
- The within-cell off/rtrl pairs are fair, because they share flags, init and shuffle stream. Comparisons across cells, RG-LRU against the control, and stream against the control are packages.
- Once the gate opens, the branch dilutes the trunk through `F.normalize` and adds a credit path into `first`, so even a fair pair is not purely additive [code].

Readable results:
- A_rtu is below control by about 1900 at 8M, but nomem also loses.
- B_rtu is at parity with B_off.
- B_critic's +735 is inside the noise, and supported only by being positive at every checkpoint.
- PC K3 and one-step K2 are real failures.
- Regime C's +2300 at 1M is the one clear gain, and it is gone by 5M, with both arms ahead, so it is about updates per sample and not memory [hypothesis].

The clearest existing fact is on masked velocity in regime A: `off` 4728, `rtrl` 4707, position differences 6975 [measured]. Memory is worth over 2000 there, and RTRL captured none of it. That single regime does not generalize, but it is where to look.

## Metrics that do not measure memory

- **Memory timescale.** The r^2 uniform init has median 3.41 [derived]. `B_critic` stays at 2.9 and links-cut `B_critic_nomem` moves from 3.5 to 3.85 [measured, rechecked]. It also ignores whether the readout uses a unit.
- **Links-cut ablation.** Forcing done leaves z = gamma W x, but gamma was calibrated for accumulation, so this also reweights units under a frozen readout.
- **Branch share, gate size, removal cost.** All are large in arms with no memory benefit, and removal cost includes co-adaptation.
- **Trace cosines.** They check derivatives only.

## Decisive experiments

In order. None needs a learning-curve race, and each result changes what happens next.

1. **Does z hold anything beyond the observation? (Frozen, offline.)** No `rtuaudit` run saved a checkpoint, and `rtu_rtrl_v4` refuses `--save-model` with history on (`:1181`), so the audit's frozen ablations ran in-process at run end. This first needs a new version that saves weights, cell state and normalizers, then one capture run per arm. On rollouts from those checkpoints, fit held-out nonlinear probes for return-to-go, TD residual and next-observation residual from o_t, then from (o_t, z_t). Placebos:
   - an untrained reservoir with the same eigenvalue distribution;
   - z rebuilt from another episode's history with the current input kept, a real memory ablation with no gamma problem.

   If learned z does not beat the reservoir, the signal is not shaping memory, and more credit work is pointless.
2. **Can the policy extract what z already holds? (Masked velocity.)** The logs already answer the question first asked here. Joint velocity is linearly decodable from z: median R^2 .84 at the end of `rtu_rtrl_v2_maskp_rtrl` and .93-.94 throughout `rtu_rtrl_v3_maskp_rtrl`, including at the first probe (.93), before RTRL could have shaped it. So a prediction loss cannot be judged by filling z with joint velocity, and the missing thing on this task is not information in z for those joints. (Forward velocity is a separate target with no difference to compute, and its probe is unstable, ending at .54-.76 in v2 and at -5.07 for v3's actor.)

   The open question is why a .94 decode earns about 100 points where an explicit difference earns about 2250. `benchmarks/rtu_signal_v1/extraction_probe.py` tests this without RL or RTRL: an untrained recurrence and the real trunk clone an unmasked expert, varying only how memory is delivered. Result (`benchmarks/rtu_signal_v1/results.md`): information and delivery were never the limit; precision was. A readout of z reproduces the position difference at R^2 .987 and earns nothing under PPO, while the same pipeline fed an exact difference (R^2 .9995) recovers 6462 of the 6979 reference. Diagonal decaying modes cannot form an exact lag, so RTRL credit on this cell had nothing representable to find.
3. **Is B_critic's lead memory? (Shadow critic.)** Train critic variants on one identical frozen stream: reservoir, RTRL on psi, one-step, and links cut with gamma recalibrated. Compare held-out value error. This drops trajectory divergence, which is what makes the current gap unreadable, and it replaces a rerun of the 735 gap. `docs/tpc-v2-critic-disposition-review-20261101.md:190` already specifies a two-critic version as `rtu_critic_probe_v1`, which was never built; extend that design rather than start over.
4. **Does any TPC rule differ from BP where it matters? (Before training.)** On real batches at trained weights, compute each rule's update per block against BP and against a rescanned true gradient, across K, nudge and momentum. Check the measurements against the algebra above, which has not been executed. Add force-value and independent-trace tests first. Deciding whether to build a topology-correct PC rule needs this. A PC-vs-BP score run should wait until a rule has a measured difference to test.

Also useful if 1-2 show memory is learnable: masked at regime B, since all masked runs were regime A, and lower-lr B to separate Adam travel from batch shape. Hopper and Walker2d are the natural non-synthetic tests of memory value and have no recurrent runs at all.

Not next: fixing `tpc_rtrl_v1` (frozen, never ran, and its headline claim looks false on the algebra), more seeds, or further RTRL or TPC score comparisons.

## Open and unverified

- No test suite was run for this note, including the predicted failure in `tests/test_sepclip_tpc_rtrl_v1.py:59-67`. No formula above was executed.
- Staleness of M after epoch 1 is unmeasured.
- Source for 16047-16093: `rglru_tpc_v1` was modified after they ran and is untracked.
- `research-queue-20261101.md` predates the 21:58 disposition review and still lists stale items. `docs/sepclip-rtu-rtrl-results.md` still carries claims disputed above. Neither is edited here.
