# Meta-Writer

A learned update rule that writes the sepclip actor's weights directly. The agent
has no critic and its inner loop runs no backprop. One meta-network does all of
the agent's learning. v1-v8 meta-trained it online, across a population of
agents inside the 8M-step lifetime; v9 meta-trains it across many lifetimes and
deploys it. HalfCheetah-v4, seed 1, 8M steps per agent. The comparator
is the sepclip true control (`rtu_rtrl_v1_true_control`, about 8923 last-20).

## Pieces

**Agent.** The sepclip actor: two SiTU-GLU stages, unit-norm residual
directions, and a Beta head with 13,262 scalars. These are 270 unit vectors on
spheres plus 12 gains and 12 biases:

- gate and up rows, in input space (rows of length 17 or 64);
- down columns, in output space (64);
- head rows (64).

**Credit reader.** A three-layer gated delta-net, run forward, backward, backward
over each env's rollout, with packed variable-length segments cut at episode
boundaries. Each token is one step: obs, action, Beta parameters, per-dimension
log-prob, normalized reward, reward-to-go, leave-one-out advantage, episode
flags and age, plus the actor's normalization radii.

- Forward layers carry context; backward layers carry consequences, a learned
  generalization of the backward GAE recursion.
- Per-step credit is psi = adv * (1 + c1(z)) + c2(z).

**Learned backward pass.** It mirrors the actor's computation graph:

- it moves error signals back through the actor's current matrices (transpose
  weights);
- every SiTU-GLU unit, normalization node and logit has its own learned local
  rule, conditioned on the token context and the unit's row embedding;
- every rule has the form exact_local_factor * (1 + r1) + rms * r2, with
  r1 and r2 initialized to zero, so update 1 is exact backprop of the
  REINFORCE surrogate;
- unit rules are shared across hidden units, so swapping two hidden units
  swaps their updates;
- normalization rules depend only on inner products, so they are unaffected
  by rotating the residual space.

The write vector for row j is the sum over steps of e_{t,j} x_t, with the input
activation x_t for rows and the hidden activation times the output error for
down columns. Every learnable update of this sum-of-outer-products form fits
this structure. Backprop is one point in it, not a constraint.

**Row optimizer.** There is one token per sphere vector and per scalar, 294 per
agent. Each carries a GRU state across updates, which is the learned optimizer
state, and the tokens attend to one another. Per row it outputs:

- momentum;
- step size;
- weight-noise angle sigma;
- a direct-gradient (Nesterov) mix;
- the row embedding used by the next update's unit rules.

The row-wise Adam moments live in the row's tangent space, and the write is the
exponential map on the sphere, so rows stay exactly unit-norm without
renormalization. Each env samples its own weights as exp_mu(sigma * P_mu eps),
a wrapped tangent Gaussian, which gives parameter-space exploration. The noise is
replayable, so the meta-gradient can recompute an update exactly. Power
Spherical noise was rejected because its Beta sampler cannot be replayed under
changed parameters.

**Meta-objective.** v1 replayed the last K writes under the *current* rule and
corrected the mismatch with an importance ratio. Once the rule moved, the ratio
exploded and the rule collapsed. Since v2, every executed write stores the rule
snapshot that made it. The last K writes are recomputed under their snapshots
(torch.func.functional_call, checkpointed), so the recomputed actor is the one
that ran, and the gradients at all snapshots are summed onto the current rule:
the online meta-gradient. The outer loss is the policy gradient -A * log pi of the
newest rollout through those writes, with A from GAE over a meta critic that
only grades agents (DiscoRL's meta value function); no agent's update reads it.
Following DiscoRL, the Adam denominator passes no gradient.

## Alternatives not taken

- **Action-space targets per step** (DiscoRL style). The meta-network would emit
  per-step Beta targets and the actor would distill them by backprop. That is
  safer, but backprop would do the structural credit; here it is learned.
- **Absolute weight regression from a flat weight vector.** It ignores
  that hidden units are interchangeable, and its output head is too large to
  train in about 2k agent-updates.
- **Power Spherical row noise.** It cannot be replayed (see above).

## Versions

Returns are the main agent's (the unsuffixed run): last-20 mean, then the mean at
1M / 2M / 4M. The full population (`_a1`..`_a3`) is in `score_runs.py meta_writer_v`.

| Version | Change | Result |
|---|---|---|
| v1 | first full system, replay with importance ratio | -285; peaks ~980 at 1M, then collapses |
| v1_frozen | v1 with the rule frozen at init | -234 last; 2.6k at 1M, 2.3k at 4M, cancelled at 4.7M |
| v2 | snapshot recompute, -A log pi with meta critic | -128; parked as a deterministic policy (concentration ~109) |
| v3 | v2 at a 10x smaller meta lr, per-component grad norms | **1304**; 2.0k / 2.1k / 1.1k; climbs to ~2.5k and crashes in cycles |
| v3_unroll16 | v3 with K=16 | -103; chain chaotic (recompute error 1.3, inf grad), failed at 4.1M |
| v4 | straight-through credit, no inter-write term | 339 at 3.1M; worse than v3 at matched steps, cancelled |
| v5 | BMG outer loss (target: one step on the next rollout), meta lr 5e-4 | -74; never climbed, cancelled at 6.4M |
| v6 | learned delta anchored to exact backprop, residual <= 0.9 abs(g) | NaN at 2.7M; learned step grew 20x, concentration ran away |
| v7 | BMG on the write's own batch, KL-sized target, v3 meta lr | 1.5k at 1M, then collapse; NaN at 3.3M |
| v8 | MPO target, pi* ~ pi_exec exp(A/eta), weighted likelihood | 90; 1.3k at 2M, then collapse |

**Reading.** In v3 the learned controls moved about 0.1 nats in 8M steps (log
step -4.59 to -4.44, log sigma -4.61 to -4.74, momentum 0.90 to 0.898), and
v1_frozen, the init rule with no meta-learning, was comparable to v3 at 1-4M
(2.6k / 0.9k / 2.3k against 2.0k / 2.1k / 1.1k). So within one
lifetime the meta-learner barely changed the rule: v3's cycles are the init
rule's own dynamics, and v4-v8, which changed only the outer loss, could not fix
that. The online budget is the bottleneck: about 490 meta-steps for a
668k-parameter rule, with meta-gradients whose population halves flip between
cosine -0.9 and +0.98 and whose norms span four orders of magnitude. About 5% of
v3's meta-steps also had a recompute error above 0.05 (max 2.9), so on those
steps the gradient was for writes that never ran; they coincide with the
grad-norm bursts. v9 moves to multi-lifetime meta-training (LPG / DiscoRL / OPEN
style): staggered 1M-step lifetimes with per-slot resets, per-agent normalized
meta-gradients, and rejection of diverged recomputes.
