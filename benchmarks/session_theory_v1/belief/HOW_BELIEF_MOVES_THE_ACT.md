# The part of the critic's uncertainty that costs anything: how the belief moves the best act

Status: proposal with one checked case. First order in the belief's spread. Under attack; nothing built on it yet.

## Objects

- θ: weights of the model of moves. Belief: mean w, covariance C. Pay is a known function of place, act, next place.
- Q(x,a;θ): value of act a at x in body θ under the best policy for θ. V(x;θ) its maximum.
- g(x,a) = d(next place)/dθ: what a turn at (x,a) shows about θ. With noise v, a turn adds g'g/v to the precision.
- G(x,a) = dQ/dθ. It obeys its own Bellman equation on the lives lived:
  G(x,a) = E[ g' (r_x' + ∇V(x')) + G(x',a') ], r_x' being how the pay changes with the next place. At the best policy
  the change of the policy with θ drops out (envelope), so the policy's own G is exact there. For a policy off by δ, G is off by order δ.
  With turns left m, read G_m on the left and V_{m−1}, G_{m−1} on the right, both 0 at the end.

## What not knowing θ costs in one turn

The act best for body θ moves with θ by −Q_aa^(−1) G_a, where G_a = dG/da. Playing the act that is best on average
instead of the one best for the true body loses, to second order,

    e(x) = ½ tr[ (−Q_aa)^(−1) G_a C G_a' ].

So the variance of the value, G'CG, is not what costs. A body may be very uncertain in ways that change the value and not
the act, and then nothing is lost and nothing is worth finding out. Only G_a, the part that moves the act, is paid for.

Check: scalar place, x' = Ax + Bu + noise, loss x'² + r u². Then −Q_aa = 2w, −Q_aa^(−1) G_a = x dK/dθ, and
e = w x² var(K), which is the exact per-turn excess at the best act (proofs' completion of the square), up to the spread of
w across the belief.

## The one objective

    total loss against a told agent ≈ E Σ [ e(x_t) under the belief held then + ½ d_t' (−Q_aa) d_t ],

d_t being how far the act departs from the best-on-average one. The act chosen now is paid for in the second term and
shrinks C, hence all later e, through g(x,a). There is no bonus: the reason to depart from the greedy act is that the rest
of the life costs less. For the scalar body this trade gives departures² of order 1/√t (Astra, being refereed) with
no added noise.

## What is not settled

0. FLUID_PRICE.md now answers 1 in the smooth limit for one direction.
1. The later e depends on how C will shrink in the rest of the life, which the rest of the life decides. Holding the rate
   at what the life has shown so far fails (PRICE_IS_INFORMATION.md, point 4). Astra's rule requires the rate to be the one
   the chosen act itself brings, which is a choice, not a consequence.
2. First order: fails for lumps (unknown sign), for −Q_aa near zero or of the wrong sign, and across abrupt contacts. The
   tanh example (ONE_ACTOR.md) shows e can't be learnt safely from values alone; here it comes from C and g instead, but
   it still needs G_a, a derivative of a learnt function.
3. HalfCheetah's simulator has no noise. With v = 0 and an exactly right model a few rows would settle θ, so all
   uncertainty is in how rich the model is. A belief whose noise number stands for misfit isn't the belief assumed here.
4. G has as many entries as θ. It would have to be squeezed in a way that keeps G_a C G_a'.
