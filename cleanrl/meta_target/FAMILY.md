# meta_target — the agent's whole update is distilling a meta-learned target

No PPO surrogate. Each iteration, a teacher (`MetaTarget`) reads the rollout: advantages, values, TD errors, rewards,
done flags, Beta scores and natural scores, with a backward per-trajectory scan, DeepSets coupling over action dims
and a lifetime GRU. It emits a per-step target Beta. The student distils it with 10 full-batch Adam steps, and the
teacher is meta-trained by exact second-order backprop through those steps against the next rollout. This is a
within-lifetime DiscoRL (`../disco_rl`): the teacher outputs targets, not weights (cf. `meta_writer/`).

Reference points (HalfCheetah-v4, 8M, seed 1): PPO 8923; Disco103 port 2062-3117 (`disco_rl/`).

| version | change | arm | final return |
|---|---|---|---|
| v1 | forward KL(target ‖ pi), exp-map natural-step init rule | frozen eta 0.1 | 2464 |
| | | frozen eta 0.5 | 82 |
| | | learned eta 0.5 | 1334 |
| v2 | reverse KL in Bregman form | frozen eta 0.5 | **4703** |
| | | frozen eta 1.0 | 4248 |
| | | frozen eta 0.2 | 4209 |
| | | learned eta 0.5 | -392 |
| v3 | no built-in rule: zero-init free natural-parameter shift | pg (ent 1e-2, target-KL 1e-2) | -151 @2M, culled |
| | | bmg (L = 1) | -541 @2M, culled |
| v4 | random head init; BMG PG step on its own Adam moments | pg | -24 @2.6M, culled |
| | | bmg | -546 @2.3M, culled |

Learned arms that ran away were culled before 8M; see the per-version headers for details.

## What each version taught us

- **v1: forward KL broadens.** The forward KL matches mean parameters, which are convex in the natural parameters.
  Noisy per-step targets therefore average into a broader policy (Jensen), so a larger step means a more uniform
  policy (eta 0.5 → 82).
- **v2: reverse KL fixes that.** The Bregman form L = (lambda − lambda_hat)·∇A(lambda) − A(lambda) has gradient
  F(lambda)(lambda − lambda_hat). This is linear in the target, so target noise averages out. The expected update with
  the hand rule is the natural policy gradient, and the target need not be a valid Beta.
- **v2 learned arm: step runaway.** The next-rollout −A log pi is linear in the step whenever the step is aligned.
  The teacher grew its step x4.8 and its credit gain x19, until the per-rollout KL reached 40.
- **v3: pure meta-learning.** The hand rule is removed, so every behaviour is learned from zero. The step is held
  only by the meta-objective: DiscoRL-style regularizers (`pg`), or a bootstrapped matching target (`bmg`). The
  student's own Adam takes the policy-gradient step inside the bootstrap, so the target carries no natural-gradient
  prior.
- **v3: the zero-init head froze.** A target equal to the policy gives zero student gradients, so the student's
  Adam step is sign-like. The first meta-gradient (1e7-1e8, all of it on the head) saturated meta-Adam's v for the
  run. bmg's PG step also used distillation-scale second moments, so it was 3-30x too large, and the teacher learned
  common-mode sharpening (entropy 3.4 -> -13).
- **v4: those two fixes work but expose the real failure.** The first meta-gradient is now 0.4-20. Yet in all four
  pure runs the cosine of the teacher's shift with A * F^-1 s stays at |cos| < 0.02: the teacher never learns
  advantage-aligned moves. It learns only the easy common-mode component: sharpening under bmg (the L = 1
  continuation is positive feedback on any consistent move), random large moves under pg. One meta-gradient per
  rollout, about 490 in a lifetime, at this signal-to-noise, does not teach the advantage x score interaction from
  scratch.
