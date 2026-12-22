# Open problem: learning the learner-time value W online, in one lifetime

## Goal
An RL agent gets one lifetime of N environment steps (HalfCheetah-v4, 8M steps, one env, a streaming actor-critic doing
one update per step: `cleanrl/stream_intentional/ppo_continuous_action_sepclip_stream_intentional_v3.py`). The only score
is the performance of the policy it ends with, J(theta_N). Practice is valued only by what it contributes to that.
We want an objective that is one-step in itself but emergently infinite-horizon, grounded by real outcomes as far away as
possible without losing signal, with credit carried by the weights rather than explicit memory or imagined rollouts.
The intended outcome is dramatic sample efficiency, not tuning.

## What is established (exact checks on a bandit learner, `meta_gradient_check.py`, `learner_time_bootstrap_check.py`)
- Exact gradient of E[J(theta_N)] w.r.t. what is sampled: sum_i grad log mu(a_i) * (J(theta_N) - b). Unbiased, noisy.
- First-order credit <G_i, u_i> (u_i = sample i's update) loses 85-99% of the magnitude where it matters: a sample's
  value is mostly that it changes what is sampled/learned later (a cascade), which linearizing with later samples fixed cuts.
- Realized improvement J(theta_{i+H}) - J(theta_i): biased at small H (misses the cascade), as noisy as the exact
  estimator at large H.
- One-step learner-time advantage W(theta_{i+1}) - W(theta_i), with W_t(theta) = E[J(theta_N) | weights theta at step t]
  computed by Monte Carlo: unbiased (cos 0.95-0.997 to exact, magnitude 1.04-1.11) and 8-40x lower variance than exact.
  So H=1 works if a value of the learner's state carries the far grounding.
- With importance-corrected off-policy updates, a separate practice head has zero first-order effect on the expected update;
  its value is entirely in the nonlinear/cascade effects (which W captures).
- Toy history: a learner-time value trained on imagined lifetimes (explicit Bayesian beliefs) matched the best exploration
  policies at every budget; explicit belief/imagination machinery is rejected by the user as the implementation.

## The difficulty
Learn W (really its slope along updates, <grad W(theta_i), u_i>) online, from the single real lifetime, cheaply.
- Input: the learner's weights (policy, critic, optimizer/trace state, normalizers) and remaining budget. W must only be
  accurate along the one trajectory and its local neighborhood (where alternative samples would have moved the weights).
- Target: learner-time TD, W(theta_t) = dJ_t + W(theta_{t+1}), where dJ_t is the committed policy's real improvement.
  Measuring dJ_t, and the fact that one lifetime is a single trajectory through weight space, are both open.
- Naive W linear in raw weights is wrong (depends on absolute position, not change).

## Wanted from you
Think independently and from first principles; be concrete and mathematical (plain text math, no LaTeX). Propose the best
way to parameterize, ground and learn W (or grad W) online in one lifetime, and how its credit enters the actor's update.
Address: what makes dJ_t measurable with low noise; how a single trajectory can identify a slope in weight space; gaming
(the learner inflating its own measured potential); what sets the effective horizon; cost per step at ~10^4-10^5
parameters; and a falsifiable prediction. Rank your top idea against at least two alternatives and say what would kill it.
Do not write code or run anything; under 900 words.
