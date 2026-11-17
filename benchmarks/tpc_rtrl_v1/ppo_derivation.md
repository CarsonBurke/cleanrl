# PPO output energy for tPC-RTRL

The paper derives its output term from a likelihood: Gaussian for regression, softmax for
classification. PPO has no target for the actor, so the energy below is a choice justified by what it
makes inference compute. It is not a likelihood of an observed action.

## Definition

For sample i, with head output o, the actor's and critic's terms are:

- E_actor(o) = max(-A r(o), -A clip(r(o))) - c H(o), where r(o) = exp(log p_o(a) - log p_old(a))
- E_critic(o) = c_v 0.5 (V(o) - R)^2

A, a, p_old and R are fixed during inference, as an observed target would be. Each trunk has its own
free energy:

F = 0.5 sum over nodes of ||x_l - g_l(parents)||^2 + nudge * E(o)

Nodes are the first stage h, the branch b and, with a recurrent unit, z and its readout r.

## Why this recovers the policy gradient

The head reads the true E at feedforward values, so its gradient is exact at any nudge.

With unit weights and inference step 1, one step moves each node read by the output by -nudge * dE/dx.
Later steps relay that error down an edge through the transposed Jacobian. Each parameter then descends
0.5 ||x_hat - g(FF inputs)||^2 / nudge, with gradient -(epsilon / nudge) dg/dtheta. So a node recovers its
reverse-pass gradient exactly when its error equals -nudge times its adjoint.

That holds for z, its readout and the head at K=2 in the small-nudge limit: z's parents are not latents, and
the readout's parent z has not moved when K stops. It does not hold for b or h. Both are read directly by the
output, so h moves on step one, and b, evaluated against its feedforward prediction, follows it:

- b's force at K=2 is dE/db + J dE/dh, where J = db/dh. BP gives dE/db.
- h's force at K=2 is dE/dh + J^T dE/db - J^T J dE/dh. BP gives dE/dh + J^T dE/db.

These terms are linear in nudge, so they survive division by nudge and do not vanish as nudge goes to 0. Finite-K
inference is therefore not BP on this skip topology, and a small nudge does not make it so. Inference must also
reach z's error, so K=1 gives the cell nothing. `--pc-fixed-prediction` removes the terms and is exact at any nudge.

## Where it differs from BP

- At finite nudge, later steps evaluate the energy and Jacobians at moved latents. The clip kink can
  also be crossed during inference, so a sample's active branch can differ from the feedforward one.
- Per-sample forces have |A| and score magnitudes that vary widely. A large-force sample leaves the
  linear region first, which reweights samples relative to the batch gradient. Nothing bounds this.
- Inference is per-sample, so the batch gradient's cancellation between samples happens only at the
  parameter step, as in BP.

Whether any of this helps or hurts learning is open. The returns in A7 test it at the selected
operating point, and `pc/cos_bp_*` shows how far each arm sits from BP during training.
