Check-in reconciled against live state on 2026-11-04 at approximately 20:23 UTC.

Queue: live `mlq status --json` reports paused=false, admissionBlocked=false,
four active leases and no live sol61 jobs. Job 17405 succeeded, exit 0,
priority -10, maximum parallel runs 3, two-minute attempt limit. Read-only
queue history records queue_paused at 06:40:54 UTC and queue_unpaused at
17:13:23 UTC today. Both events identify actor=client and details=null: no
recorded reason or specific owner identity. I have neither paused nor
unpaused the queue, changed any other queue controls, nor submitted new work
during this check-in. A global pause is not permission to run work elsewhere.

Best established full-reset held-out endpoint: 9905.52 +/- 69.40 SEM over
160 complete 1000-decision resets, seeds 800000..800159. Matched frozen-source
mean-action comparator: 9436.48 +/- 17.27; paired gain 469.04, bootstrap
95% CI [344.46, 596.06]. Artifact:
benchmarks/weight_programming_sol61/weights/orbit_ladder_landing_endpoint_v1.pt
SHA256 015ac9f66c609545deec0438788c2658b381555e40f1251f1456018929ee800c.
This is a source-derived hybrid controller, not a new source-free,
weight-only 20-30k network. These seeds are now used evaluation data.

Completed job 17405: 10054.18 +/- 1022.40 SEM on eight exploratory resets
617216..617223, including a collapse to 3233.51; source comparator 9513.93
+/- 60.23. Subsequent v6 certificate result: 10850.12 +/- 357.39 on that
same already-used block, with the unsafe entry rejected. Both used online
entry planning and do not qualify as pure weight-programming endpoints.
The earlier 11528.44 result was also exploratory and planner-assisted.

Recent completed fixed analytic-controller development resets (seed 1,
one complete 1000-decision episode each): rotary stance v2 -292.81,
contact decoder -318.71, rotary stance v3 -312.97, active gyro +5.69.
The first three are hand-coded analytic controllers, not evidence of a
weight-only locomotion breakthrough. The last is literally six velocity
weights with tanh activation, but it fails to acquire useful locomotion.
Singleton results provide no population uncertainty estimate.

Restored-state diagnostics: a recorded two-turn transient travels at mean
COM speed 21.31 m/s for 0.65 seconds, with mean reward 21.22 per decision.
It starts with externally supplied 22.31 m/s and substantial angular energy,
loses 429 J, and has a large cycle-seam defect (normalized RMS 0.897).
It is neither a periodic gait nor a 21k episodic-return performer. Other
restored continuations rotate up to 13.79 turns and then stop. The v4
recurrent-controller attempt is partial, so has no episodic-return endpoint.

Completed contact audit: all 48 selected held-action intervals reproduce
recorded next states to roundoff. Only foot contacts occur in those samples.
Native front-foot normal impulse shares are 77.7%, 71.6%, and 56.6% for
v2/v3/v4, while the analytic allocation requests 1.65%, 1.09%, and 4.72%.
This demonstrates poor realization of requested forces in those intervals;
it does not establish a whole-episode causal explanation or a speed limit.

TensorWatch: 346 actual evaluation ledger entries. Read-only event inspection
verified all four recent complete scores under charts/episodic_return,
indices 342..345, in the native comparison directories. No partial or
restored-state diagnostic was added as an episodic return. No duplicate
results, artificial progress points, images, or new evaluations were added.

Next work is first a weight-only architecture specification and offline
derivation, not another planner or hand-coded force allocator. The intended
candidate uses explicit fixed recurrent/observation matrices and standard
activations; native action-to-body-momentum sensitivities inform the fixed
cross-joint coupling offline. Hypothesis: phase-coordinated excitation can
produce forward body impulse where independent velocity excitation merely
heats joint motion. Existing local decoder failures warn against assuming
these sensitivities transfer to large commands. Before a new rollout, audit
the actual inference graph and predicted body-impulse/energy tradeoff from
saved evidence. There is currently no validated new candidate or justified
20-30k prediction. Any subsequent evaluation must keep normal resets,
1000 decisions, native reward/action bounds and frozen normalization; use
development seed 1 first, and reserve new held-out seeds for a ready endpoint.
No experiment was submitted during this check-in. Future resource-consuming
work remains bounded and queued at priority -10, maximum parallel runs 3,
with an explicit time limit; global pause intent must be respected.

No RTU or CB work performed.
