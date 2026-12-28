# When the unknown body also steers

**By hand; independently reviewed, and the repairs it asked for are made here.** Without later correction a confidence error of (1 + eps) can compound to (1 + eps)^T (`CONFIDENCE_AND_THE_OPTIMUM.md`, section 5). With feedback it need not.

## The identity

The body is x' = f(x,a), noise-free, with known pay r. At turn t the agent holds a forecast m_t. Let pi_t be the best actor *for m_t*, with steady pay rho_t and value h_t inside that forecast, fixed by h_t(x0) = 0 at one place x0. The acts really taken may depart from pi_t.

    rho_t + h_t(x) = r(x, pi_t(x)) + h_t(m_t(x, pi_t(x))).

At any z = (x,a) define

    miss along the value   e_t(z) = h_t(f(z)) - h_t(m_t(z)),
    told disadvantage      G_t(z) = rho_t + h_t(x) - r(z) - h_t(m_t(z)),   >= 0 everywhere, since pi_t meets the told
                                                                    optimality equation at every place.

Everywhere r + h_t(f) - h_t(x) - rho_t = e_t - G_t. Average that over the places mu* of any steady life of the true body, with pay rho* a turn, and subtract its sum along the life led:

    T rho* - return = sum_t E_mu*[e_t - G_t]  -  sum_t [e_t - G_t](z_t)
                      + h_T(x_{T+1}) - h_1(x_1) + sum_{t>=2} [h_{t-1} - h_t](x_t).

It holds for every body, life, belief and actor for which h_t exists. The sign of G does need the choice of pi_t above: having the best steady pay is not enough. With this choice, the sum of G along the led life is the price paid to learn, counted once. If pi_t were instead the learning agent's own actor with its own value, G would be 0 at its acts and could be negative elsewhere, and that price would sit in the other terms.

## What each part says

- **On the led life everything is readable**: the misses along the value, what each act cost by the agent's own lights (what it paid to learn included), and the changes of its critic.
- **Contraction charges each miss once.** If the told loop contracts at rate c and r(x, pi_t(x)) has slope at most S, in one norm and uniformly in t over the places met, landed on and foretold, then |e_t| <= S/(1-c) |miss|. There is no (1 + eps)^T. A best actor may jump, which makes S infinite; if the told body contracts under every fixed sequence of acts, the slope of the best value is still at most S_r/(1-c).
- **A settling actor's misses add up to a finite amount**, under conditions. If the last row is remembered exactly and f - m_t has slope at most M for every t, then |miss_t| <= M |z_t - z_{t-1}|. If the true loop also contracts in the same norm and the actor's slope is bounded, the sum is at most the first miss plus a constant times (first step + total change of the actor + departures from it)/(1 - c_f). Converging is not enough: the actor's *total* change must be finite. Rows left out as repeats add a floor times T. M is not finite for a Matern index of 1 or less, which the evidence chose for 8 of 17 outputs in one life and 14 of 17 in the other.
- **So for an actor that settles, what can still grow with T is the unread part** sum_t E_mu*[e_t - G_t] (and the critic's changes, which are readable but not bounded here): places of the better life that were never tried. If the prior guarantees |miss| <= b sigma_t(z) at untried acts, each term is at most sup_z [ b S/(1-c) sigma_t(z) - G_t(z) ]_+. The loss per turn vanishes if no act's plausible gain keeps exceeding its told disadvantage *and* the critic's changes sum to o(T). Both b and sigma_t there are assumptions of the prior.

## Contraction alone is not enough

1. x' = c x + a zeta, a in {0,1}, pay x' - kappa a. Truth: zeta = +1 or -1 equally often. A belief sure that zeta = 0 stays home, is never surprised, and loses about T(1/(1-c) - kappa)/2.
2. Two laws can agree in every mean and covariance and still differ in what a learned scale is taken to say about an untried act. The agent then grows sure of the wrong thing. No bound through covariances alone can hold once a belief learns scales.

## A repeating stride

Cut the cycle by a section. Let y be the offset at which a stride crosses it, c < 1 the contraction of the return map, S_R and S_tau the slopes of a stride's pay and time, rho the pay rate.

- *Across the cycle* the value's slope is at most (S_R + |rho| S_tau)/(1-c). *Along it*, dh/dt = -(r - rho), so a miss that shifts phase by delta seconds costs at most delta max|r - rho|, once. Contact kinks are allowed, grazing contacts are not; forward position drops out. Away from the section, multiply by the growth within a stride.
- *Acts held over a frame can break this.* If each frame turns the phase by half a cycle and pay is cos 4 pi phi, a shift of 1/8 cycle costs pay for ever. In general multiply a phase miss by A_T = sup over phi of |sum_{k<T} r'(phi + k omega)|. This is for a pure rotation with smooth pay, and is of order T in the bad case. If the gait locks to an attracting orbit the cost is bounded inside that orbit's basin, by contraction. This has to be checked for HalfCheetah.
- *Settling.* With a fixed actor and finite M the misses sum to at most a constant times (1 + ln T); for Matern index nu < 1 it is T^(1-nu). This bounds the misses only, not the told disadvantage or the critic's changes. Each new actor adds its own such sum.

## Does the one objective try enough, with no bonus?

Let Reg(f) >= 0 be the loss against the best T-turn return on body f from the same start. (Against T rho* it could be negative, and the last step would fail.) Suppose there are N actors such that, for q-almost every body, each earns its steady pay up to a total error H, either way, over any run from any place reached, and the best of them is within eps a turn of the best life on q-average. Then for the actor that is optimal under q

    E_q Reg <= eps T + C N H (1 + ln T),      and if q >= w p as laws of bodies,   E_p Reg <= that / w.

*Proof.* The optimal actor does no worse on q-average than any plan. Compare it with: try the listed actors in rounds of doubling length, dropping those clearly behind. An actor with gap D a turn is dropped after about H/D turns, which costs about H, plus H for each restart. Reg >= 0 gives the factor 1/w. The plan is only a yardstick; nobody runs it. It bounds the whole loss, the untried part included, and holds from any history with the turns left in place of T and the posterior in place of q, eps and w included.

**It may settle while an act still has a plausible gain.** With gain g a turn of posterior weight w_g, a decisive trial of k turns costing K, and m turns left, it can settle only if w_g g <= K/(m-k). The expected leftover is then about K in total for each alternative. On bodies where the gain is real it is g m, up to about K/w_g.

**Small and large changes differ.** If steady pay is smooth along a change of actor, and q is itself sure of a bound on its curvature and of transients of order d, a noise-free trial of size d costs only O(d). The total left unclimbed is then O(1/m) up to logs, times about 1/w_g and the number of directions; the cost of climbing is extra. Under those conditions no local hill is left unclimbed for long. Only separate hills behind worse ground leave O(K) each.

**When the leftover is large.**
- *Many hiding places.* One of N acts pays .1 a turn more and each failed trial costs 1. For N = 500 and 1,000 turns the exact optimum never searches, though a gain certainly exists. For N = 5 it loses .002 a turn.
- *Dimension.* If the list must cover D directions at Lipschitz resolution, the guarantee is about T^(-1/(D+1)) a turn: .68 at D = 23 and T = 10,000, which says nothing.
- *No way back.* If a trial can ruin the rest of the life, the leftover can be linear in T.

This is an upper bound, so the need for structure is shown only by these examples. For the guarantee the prior must supply two things: weight on the true body, and enough shared structure that a few trials tell good lives apart (small N H/T). Wide support alone gives neither.

## Open

- The slope bound for a gait sampled by frames, beyond A_T.
- Whether HalfCheetah recovers with small H, for example from its back.
- Whether a belief we can fit has a useful w. An actor that isn't optimal for q adds its own shortfall.
- Jumps of the state at contact. The sum of critic changes is readable but not bounded.
