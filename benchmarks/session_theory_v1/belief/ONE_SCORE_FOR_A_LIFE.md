# One score for a life, turn by turn

**By hand; checked exactly in `bamdp/improvement_check.py` (error 6e-15, any actor, any acts). The worth of one reading is Astra's (`proofs/AstraWeightRead.md`). Review pending.** The question is the user's: if the final return scores a memory honestly, what about the score so far plus the uncertainty still left?

## The identity

At turn t the agent holds a belief b_t and a standing actor d_t, a way of acting that it changes as it learns. Let J_t(d) be the pay that belief b_t expects from the rest of life if d were kept fixed to the end; J is 0 at the end of life. The agent may take acts that are not d_t's. Define, each by the belief of its day,

- **departure cost** C_t: what the act taken loses against d_t's own act, when d_t lives on afterwards;
- **improvement** I_t: J_{t+1}(d_{t+1}) - J_{t+1}(d_t), what the change of actor is worth after the new row;
- **surprise** e_t: pay + J_{t+1}(d_t) at the place really reached, minus what b_t expected of it for the act taken.

Then on every life

    return  =  J_0(d_0)  +  sum_t I_t  -  sum_t C_t  +  sum_t e_t.

It only rearranges a sum, so it needs nothing of the belief, the actor or the acts. If the belief is honest, each e_t has mean zero, and so

    E return  =  (what the birth actor would earn if it never learnt)  +  E(all later improvements)  -  E(all departures).

## What it says

- **The score so far** is pay received + J_t(d_t): what today's actor would earn if learning stopped now. It rises only through improvements and falls only through departures, apart from surprise.
- **The worth of the uncertainty left** is exactly the improvements still to come less the departures that buy them. It isn't a bonus on being unsure. Uncertainty that will never change the actor is worth nothing.
- **An act is worth its pay plus the improvements it leads to.** A greedy critic counts the first only.
- **The worth of a row shows when the actor changes.** If the later loss is quadratic in the actor with curvature H, and g is the slope of pay in the actor at d_t (mean zero before the row), then the best change after row Y is worth

      I = (1/2) E[g | Y]^T H^-1 E[g | Y],

  half the actor's own step times the slope that caused it. So the agent can read off, right after a row, what that row was worth by its own lights, and a critic can learn to foresee it. With curvature between two bounds, I lies between the two values they give.

## Where it can go wrong

- A belief that is too sure, or that reads chance as fact, credits itself with improvements that aren't there. They are then paid back as negative surprises, but only as pay comes in, and only along the life led.
- Improvements that were possible and never made leave no trace in it. A life with no departures and no improvements balances perfectly. The score is honest about what was done, not about what was missed.
- J_t(d) must be judged at the *new* belief for both actors. Comparing a new actor by the new belief with an old actor by the old one mixes improvement with surprise.

## Open

- Whether a critic learning later I - C from one life prices departures not yet made. That needs the coverage in `UNUSUAL_ACTS_EMERGE.md`, "Carrying the worth of knowing from one tie to another".
- How the error of a fitted J enters: it cancels over the whole life only if J is judged by one consistent belief each turn.
