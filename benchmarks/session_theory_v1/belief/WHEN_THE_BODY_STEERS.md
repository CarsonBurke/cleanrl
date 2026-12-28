# When the unknown body also steers

**By hand. The identity was rechecked by a second reader; the rest awaits independent review.** Without later correction a confidence error of (1 + eps) can compound to (1 + eps)^T (`CONFIDENCE_AND_THE_OPTIMUM.md`, section 5). With feedback it need not.

## The identity

The body is x' = f(x,a), noise-free, with known pay r. At turn t the agent holds a forecast m_t and an actor pi_t, with steady pay rho_t and value h_t inside its own forecast:

    rho_t + h_t(x) = r(x, pi_t(x)) + h_t(m_t(x, pi_t(x))).

At any z = (x,a) define

    miss along the value   e_t(z) = h_t(f(z)) - h_t(m_t(z)),
    told disadvantage      G_t(z) = rho_t + h_t(x) - r(z) - h_t(m_t(z)),   >= 0 if pi_t is best for m_t.

Everywhere r + h_t(f) - h_t(x) - rho_t = e_t - G_t. Average that over the places mu* of any steady life of the true body, with pay rho* a turn, and subtract its sum along the life led:

    T rho* - return = sum_t E_mu*[e_t - G_t]  -  sum_t [e_t - G_t](z_t)
                      + h_T(x_{T+1}) - h_1(x_1) + sum_{t>=2} [h_{t-1} - h_t](x_t).

It holds for every body, life, belief and actor for which h_t exists.

## What each part says

- **On the led life everything is readable**: the misses along the value, what each act cost by the agent's own lights (what it paid to learn included), and the changes of its critic.
- **Contraction charges each miss once.** If the told loop contracts at rate c and r(x, pi_t(x)) has slope at most S, then |e_t| <= S/(1-c) |miss|. There is no (1 + eps)^T.
- **A settling actor's misses add up to a finite amount.** The last row is remembered exactly, so |miss_t| <= M |z_t - z_{t-1}|. If the true loop contracts too and the actor's slope is bounded, their sum is at most a constant times (first step + total change of the actor)/(1 - c_f).
- **So for an actor that settles, what can still grow with T is the unread part** sum_t E_mu*[e_t - G_t] (and the critic's changes, which are readable but not bounded here): places of the better life that were never tried. If the prior guarantees |miss| <= b sigma_t(z) at untried acts, each term is at most sup_z [ b S/(1-c) sigma_t(z) - G_t(z) ]_+. The loss per turn vanishes if no act's plausible gain keeps exceeding its told disadvantage. Both b and sigma_t there are assumptions of the prior.

## Contraction alone is not enough

1. x' = c x + a zeta, a in {0,1}, pay x' - kappa a. Truth: zeta = +1 or -1 equally often. A belief sure that zeta = 0 stays home, is never surprised, and loses about T(1/(1-c) - kappa)/2.
2. Two laws can agree in every mean and covariance and still differ in what a learned scale is taken to say about an untried act. The agent then grows sure of the wrong thing. No bound through covariances alone can hold once a belief learns scales.

## Open

- A gait is a cycle: it contracts across itself and not along its phase. The identity holds if h_t exists, but the slope bound and the settling sum need a version in phase.
- Contacts can make the curvature terms infinite. The slope bound survives kinks and not jumps.
- The sum of critic changes is readable but not bounded.
