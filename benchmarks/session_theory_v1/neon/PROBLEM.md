# Near-optimal Bayes-adaptive control in one lifetime

An agent acts for N episodes in ONE fixed but unknown world theta, drawn from a prior. The Bayes-adaptive
optimum V*_N maximizes expected total return over all history-dependent policies. Computing it exactly is
intractable in general. Goal: an explicit policy whose total loss against V*_N is bounded by a CONSTANT, for every N.

Notation: X = behaviors (what one whole episode does); R_theta(x) = its return; Delta = an upper bound on
max R - min R; phi(x) in R^d = features.

## Core theorem (bandit form)
Assume R_theta(x) = <theta, phi(x)> and observed returns are noiseless.
Optimism: keep every theta consistent with all observations; play x_t maximizing max_{consistent theta} R_theta(x).
Claim: total regret against the clairvoyant best behavior is <= d * Delta, for every N.
Proof: the true theta is always consistent, so the optimistic value of x_t is >= max R. If phi(x_t) lies in the
span of features already played, every consistent theta agrees on x_t, so its real return equals its optimistic
value and regret is zero. Otherwise the span gains a dimension, which happens at most d times.

Corollary (BAMDP): V*_N <= N * E[max_x R_theta(x)], so V*_N - V^optimism_N <= d * Delta for every N and every prior.

Thompson form: draw theta' from the posterior, play its best x. By probability matching E[max R_theta'] = E[max R_theta],
so expected regret comes only from span-increasing episodes: <= d * Delta_across, where Delta_across bounds
R_theta(y) - R_theta'(x) over ALL pairs of worlds, not just within one world.
CORRECTION: an earlier version claimed this with the within-world Delta defined above. That is false; Bamdp.lean has a
machine-checked counterexample (thompson_within_world_range_fails). Optimism does hold with the within-world Delta.

## MDP form
Deterministic dynamics s' = W phi(s,a), W unknown, reward known, fixed start, horizon H. Plan optimistically over all
consistent W. An episode either goes entirely as predicted, hence has zero regret, or contains a step whose feature is
outside the known span. So at most d episodes are ever suboptimal, whatever H, N, or the shape of the return landscape.

Known relatives to credit and compare with: eluder dimension (Russo and Van Roy); optimistic constraint propagation
for deterministic systems (Wen and Van Roy).

## Lean
export ELAN_HOME=/home/marvin/.cache/lean-session-theory/elan; export PATH=$ELAN_HOME/bin:$PATH
cd /home/marvin/.cache/lean-session-theory/proj && lake env lean /path/to/File.lean
Missing Mathlib module: `lake exe cache get Mathlib.Foo.Bar` there. Never build Mathlib from source; never change proj/ files.
Rules: no sorry, no new axioms, no native_decide; end files with #print axioms; hypotheses must be satisfiable
(include a small concrete instance); state plainly what is proved only on paper.
