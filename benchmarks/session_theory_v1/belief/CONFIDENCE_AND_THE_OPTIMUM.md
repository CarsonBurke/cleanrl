# When does confidence learned from surprises give near-optimal acting?

**By hand, no independent review yet.** p is the exact law of the body and life (the prior of the BAMDP). q is the law the agent believes, prior and update together. V_p(pi), V_q(pi) are the expected return of a policy under each. The agent plays pi_q, the best policy for q. All policies depend on the lived history only.

## 1. The two ways to lose

Let eta = V_p* - V_q*, how much the agent underrates the best life open to it (negative if it overrates it). Since V_q* = V_q(pi_q), exactly

    V_p* - V_p(pi_q) = eta + [V_q(pi_q) - V_p(pi_q)].

The second bracket concerns only the life the agent leads. The first concerns lives it may never lead.

## 2. Surprise pays for the second

Let U be the q-value of continuing with pi_q, let h be a history just before a landing and y the landing with its pay. By telescoping,

    V_q(pi_q) - V_p(pi_q) = E_p sum_t { E_q[r + U | h_t] - E_p[r + U | h_t] }
                         <= E_p sum_t osc_t sqrt( KL_t / 2 ),

with osc_t the range of r + U over landings at h_t and KL_t = KL( p(y | h_t) || q(y | h_t) ). Let G_t be that oscillation; Cauchy-Schwarz gives at most sqrt( E sum G_t^2 ) sqrt( E sum KL_t / 2 ). And

    E_p sum_t KL_t = E_p log [ p(life) / q(life) ],

the expected total one-step-ahead log evidence that q gives away to the exact law. p is unknown, so this can't be computed. But for two candidate beliefs on the same lives the difference of this sum is exactly the expected difference of their log evidence. So a belief that lets surprises change its confidence, and so gains evidence on the life it leads, lowers this bound by just that many nats.

This is why one-step-ahead evidence, and not return, should set the confidence. It is a proper score: its expectation is best only at the exact law. If return could set it, a flattering belief would be favoured.

## 3. Surprise can't pay for the first

With KL = 0 on the agent's own life, the loss is exactly eta. Astra's example attains it: every surprise raises the agent's uncertainty, it buys a paid reading at c a, all its forecasts about its own choices are right, and a free act would have told as much. There eta = c a, which is all of the loss.

So near-optimality needs both:

1. small evidence loss on the life led, which surprises can teach; and
2. eta small or negative: the agent must not underrate what untried acts could bring.

If eta <= 0 the whole loss is bounded by section 2. A belief that overrates untried acts either is right to try them or is surprised when it does, and then pays through 1.

## What this doesn't settle

- The bound can be empty for a long life. It is useful only if osc_t is small compared with the return, or KL_t falls along the life.
- Densities must exist against each other. In a noise-free body a wrong q can have infinite KL, for instance a q that is certain and wrong. That is a real warning, not a technicality.
- Condition 2 is not a rule to install. It must come from the prior over untried acts. Which laws give it, for a body with contacts, is open.
- The local-amplitude belief under test is not one joint law. As a sequence of one-step forecasts along a life it does define a q for section 2. What it says about untried acts, needed for V_q* and pi_q, is not consistent.
