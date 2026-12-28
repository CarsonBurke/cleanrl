# One score for a life, turn by turn

**By hand; checked exactly in `bamdp/improvement_check.py` on averages (error 6e-15, any actor, any acts), and by the reviewer life by life with places. The worth of one reading is Astra's (`proofs/AstraWeightRead.md`). Reviewed; the repairs are made here.** The question is the user's: if the final return scores a memory honestly, what about the score so far plus the uncertainty still left?

## The identity

At turn t the agent holds a belief b_t and a standing actor d_t: a map from place and turn to an act, with no reading of the belief, which the agent changes as it learns. Let J_t(d) be the pay that belief b_t expects from the rest of life if d were kept fixed to the end; J is 0 at the end of life. The agent may take acts that are not d_t's. Define, each by the belief of its day,

- **departure cost** C_t: what the act taken loses against d_t's own act, when d_t lives on afterwards;
- **improvement** I_t: J_{t+1}(d_{t+1}) - J_{t+1}(d_t), what the change of actor is worth after the new row;
- **surprise** e_t: pay + J_{t+1}(d_t) at the place really reached, minus what b_t expected of it for the act taken.

Then on every life

    return  =  J_0(d_0)  +  sum_t I_t  -  sum_t C_t  +  sum_t e_t.

It rearranges a sum, for any actor and any acts. It does need J to be consistent: J_t(d_t) must equal what b_t expects of pay + J_{t+1}(d_t) under d_t's own act. A fitted J isn't, and the sum of those gaps must then be added; it is what a critic's own error measures. If the belief is honest given everything that shapes the acts, *the actor's weights included*, each e_t has mean zero over bodies, and so

    E return  =  (what the birth actor would earn if it never learnt)  +  E(all later improvements)  -  E(all departures).

## What it says

- **The score so far** is pay received + J_t(d_t): what today's actor would earn if learning stopped now. Apart from surprise it moves only by improvements and departures.
- **What is still to be gained** is exactly the improvements to come less the departures that buy them. That includes catching up with what is already known, which needs no uncertainty. It isn't a bonus on being unsure: uncertainty that changes neither the actor nor any act is worth nothing.
- **An act is worth its pay plus the improvements it leads to.** A greedy critic counts the first only.
- **Part of a row's worth shows when the actor changes: what it is worth if learning stopped there.** The rest is the change it makes in the improvements still to come. In `proofs/AstraHiddenScale.md` the first row changes no actor, so its I is 0, and all its worth lies in making a second trial worthwhile. So a critic must foresee the later I - C as well, W = E[I - C + W next], which is an ordinary critic target and needs no knowledge of the true body. If the later loss is quadratic in the actor with curvature H, and g is the slope of pay in the actor at d_t (mean zero before the row), then the best change after row Y is worth

      I = (1/2) E[g | Y]^T H^-1 E[g | Y],

  half the actor's step times the slope that caused it, for a full Newton step. For any other step on a quadratic use the step times the mean of the slopes before and after it, both under the new belief. No curvature is needed for that. With curvature between two bounds, I lies between the two values they give.

## It is bookkeeping, not a new objective

*(Astra; by hand, two lines of algebra.)* Write F_t = J_t(d_t). Then on every life, turn by turn,

    I_t - C_t + e_t  =  pay_t + F_{t+1} - F_t.

So a critic H trained on the left side has exactly the errors of an ordinary critic V = H + F trained on pay, noise included. It learns nothing a plain critic can't, though splitting V this way may be easier to fit. What follows:

- **Return stays the only objective**, and an ordinary critic is enough *if it reads the belief*.
- **The dates are a matter of choice.** Give the actor a rule that uses the next answer, and the same life books the same improvement a turn earlier. So I_t is not "what that row was worth".
- **False improvements can live for ever.** A J that is right for every actor the agent has held can be wrong about the one it just left. It then books a gain that the next residual takes back. The total is safe, the credit given to each step is not.

**What the critic must read of the belief.** Two beliefs may be treated alike if they agree on every *difference* in return between ways of living on, later learning included, and still do after the next row. The law of the actor's coming slope changes is not enough: at a habit that ignores its belief those are all zero.

## Where it can go wrong

- A belief that is too sure, or that reads chance as fact, credits itself with improvements that aren't there. If it writes with gain k where k* is right, real over credited improvement is 2k*/k - 1: nothing at twice the right gain, a loss beyond. Choosing an actor by a noisy J inflates I the same way. They are then paid back as negative surprises, but only as pay comes in, and only along the life led.
- Improvements that were possible and never made leave no trace in it. A life with no departures and no improvements balances perfectly. The score is honest about what was done, not about what was missed.
- J_t(d) must be judged at the *new* belief for both actors. Comparing a new actor by the new belief with an old actor by the old one mixes improvement with surprise.

## Open

- Whether a critic learning W from one life prices departures not yet made. That needs the coverage in `UNUSUAL_ACTS_EMERGE.md`, "Carrying the worth of knowing from one tie to another".
- How the error of a fitted J enters: it cancels over the whole life only if J is judged by one consistent belief each turn.
