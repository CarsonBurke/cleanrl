# Surprise v1: written before looking at any result

Question 1. The one-life theorem costs about eps sqrt(8k) per step and at most d surprises. On real HalfCheetah experience, what
eps does a k-feature class reach, and do surprises dry up?
Question 2. HalfCheetah has a rolling gait worth 25-37k that ordinary learners (up to 18k) do not find. After ordinary experience only,
does a belief still allow what really happens while rolling, or does it rule it out with confidence?

"Surprise" is the error in r + gamma V(s'), gamma 0.99, in reward per step. V is fitted to the Monte Carlo return of the recorded
data, rolling included. V is a fixed yardstick here, not something the agent would have. Features never see V or rolling data unless stated.

Data, all real steps, no saved simulator state: the first 48k steps of two TD7 lives; the 8M-step life of the base PPO trainer; rollouts of
one saved policy (td7_selves_v4b_sincos_oracle, 400k steps) told to run (pay, and away from +pitch rate) or to roll (+pitch rate).

Decision rules
- Q1 useful at k: 99% quantile of the hindsight error times (1 + sqrt(8k)) is below 12 (18k to 30k is 12 per step). Quantile, not the sup the
  theorem needs, so passing is necessary and not sufficient.
- Q1 dry-up: in the last tenth of each data segment the online surprise rate is under a tenth of its first-tenth rate.
- Q2 allowed: the 99% ordinary held-out band (error / leverage) covers at least 95% of rolling steps.
  Ruled out: it covers under 80%. Between: unclear.
- Q2 selective: rolling leverage relative to that of random actions in ordinary states. If random actions look at least as unknown, optimism
  alone has no reason to try rolling first.
Known limits: one saved policy, one seed; features trained by one-step prediction may differ from what a value learner would form.
