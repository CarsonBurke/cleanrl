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

## A repeating stride

Cut the cycle by a section. Let y be the offset at which a stride crosses it, c < 1 the contraction of the return map, S_R and S_tau the slopes of a stride's pay and time, rho the pay rate.

- *Across the cycle* the value's slope is at most (S_R + |rho| S_tau)/(1-c). *Along it*, dh/dt = -(r - rho), so a miss that shifts phase by delta seconds costs at most delta max|r - rho|, once. Contact kinks are allowed; forward position drops out.
- *Acts held over a frame can break this.* If each frame turns the phase by half a cycle and pay is cos 4 pi phi, a shift of 1/8 cycle costs pay for ever. In general multiply a phase miss by A_T = sup over phi of |sum_{k<T} r'(phi + k omega)|. It is bounded if the gait locks to an attracting orbit, and of order T in the bad case. This has to be checked for HalfCheetah.
- *Settling.* With a fixed actor the misses sum to at most a constant times (1 + ln T), so the agent's own-side loss per turn vanishes when A_T is bounded or logarithmic. Each new actor adds its own such sum.

## Does the one objective try enough, with no bonus?

Let Reg(f) >= 0 be the loss against the best life of body f. Suppose there are N actors such that, for q-almost every body, each earns its steady pay up to a total error H over any run from any place reached, and the best of them is within eps a turn of the best life on q-average. Then for the actor that is optimal under q

    E_q Reg <= eps T + C N H (1 + ln T),      and if q >= w p as laws of bodies,   E_p Reg <= that / w.

*Proof.* The optimal actor does no worse on q-average than any plan. Compare it with: try the listed actors in rounds of doubling length, dropping those clearly behind. An actor with gap D a turn is dropped after about H/D turns, which costs about H, plus H for each restart. Reg >= 0 gives the factor 1/w. The plan is only a yardstick; nobody runs it. It bounds the whole loss, the untried part included, and holds from any history with the turns left and the posterior in place of T and q.

**It may settle while an act still has a plausible gain.** With gain g a turn of posterior weight w_g, a decisive trial of k turns costing K, and m turns left, it can settle only if w_g g <= K/(m-k). The expected leftover is then about K in total. On bodies where the gain is real it is g m, up to about K/w_g.

**Small and large changes differ.** If steady pay is smooth along a change of actor, a noise-free trial of size d costs only O(d), and the total leftover is O(1/m) up to logs. So a smooth body leaves no local hill unclimbed. Only separate hills behind worse ground leave O(K) each.

**When the leftover is large.**
- *Many hiding places.* One of N acts pays .1 a turn more and each failed trial costs 1. For N = 500 and 1,000 turns the exact optimum never searches, though a gain certainly exists. For N = 5 it loses .002 a turn.
- *Dimension.* If the list must cover D directions at Lipschitz resolution, the guarantee is about T^(-1/(D+1)) a turn: .68 at D = 23 and T = 10,000, which says nothing.
- *No way back.* If a trial can ruin the rest of the life, the leftover can be linear in T.

So the prior must supply two things: weight on the true body, and enough shared structure that a few trials tell good lives apart (small N H/T). Wide support alone gives neither.

## Open

- The slope bound for a gait sampled by frames, beyond A_T.
- Whether HalfCheetah recovers with small H, for example from its back.
- Whether a belief we can fit has a useful w. An actor that isn't optimal for q adds its own shortfall.
- Jumps of the state at contact. The sum of critic changes is readable but not bounded.
