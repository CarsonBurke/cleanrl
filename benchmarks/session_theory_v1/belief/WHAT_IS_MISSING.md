# What the one-life agent lacks to be OABAMDP

Three views (lead, Astra, Neon), written before the next design. The numbers are from the 100,000-turn lives in `WHY_IT_STALLS.md`, one seed each.

## The exact split of the loss

Let F(z, a) be any claimed worth of an act at an agent state z (place, memory, time left), V = max over acts of F, V = 0 at the end of life. Per turn put d = E[r + V(z') | history, a] − F(z, a) and l = V(z) − F(z, a) ≥ 0. Summing r along a walk gives, for every policy, pay = V(z₀) + E Σ (d − l). Take the difference between the Bayes-optimal walk * and the agent's walk π:

    loss = E_* Σ (d − l)  −  E_π Σ d  +  E_π Σ l

1. E_* Σ (d − l): on the best walk, more is to be had than F says. **Undervalued opportunity.**
2. −E_π Σ d: on its own walk the agent gets less than F says. **Broken promises.**
3. E_π Σ l: it does not take the act F likes best.

An identity (Astra), checked by hand. The start term cancels because both walks begin at the same z₀.

The best walk is unknown on HalfCheetah. As a reading: v4 without act noise earns about 5.1 a turn late in life and claims about 5.5. TD7 is near 10 after the same number of turns, so the best average is at least about that. Broken promises are then about .4 a turn and undervalued opportunity at least 4.5. In v6's collapse broken promises exceed 5.

Two limits on that reading:
- The claim is rho, which is itself fitted to lived pay. It is not a free-standing maximum over acts, so a small gap between claim and pay is partly built in.
- "Undervalued" does not say why. The better acts may never have been tried near enough, or the rows may already say they are better and the learner fails to read it. **The split cannot tell these apart**, and the views below differ on exactly this.

**Repairs do not add up.** A fact is a fair sign, an early probe costs c, and later use pays 1 if the sign is known. Writing the probe down without reading it later gains nothing. Reading a memory in which nothing was written gains nothing. Both together gain 1 − c. Improving one part alone can show no gain and still be needed.

## The three views

| question | lead's first table | Astra | Neon |
|---|---|---|---|
| what comes first | honest forecasts along the walk | a law tying acts taken to acts not taken | stop the actor climbing errors in its own estimate |
| memory in the worth of an act | missing | missing; must use the real memory after the row | missing, and one life cannot teach it by fitting pay |
| time left | small until late | one input among others | largest at birth: it sets what a lesson may cost |
| which places count | those of the current rule | those of the walk being compared | those of the learning self, not of a frozen rule |
| choice of act | not listed | part 3 of the split | a slope step can stop at a saddle |

## What holds after checking

- **"Honest forecasts first" was wrong.** Both peers refute it. An agent can keep every promise and stay at a poor rule.
- **Time left matters from birth.** Neon is right. With average pay alone, any lasting gain outweighs any finite cost, so the price of a lesson is undefined. Agents v1 to v6 contain no time left at all.
- **The future walk is that of the learning self.** Weighting by a frozen rule's walk is an approximation, and it can drop recovery places.
- **One life cannot identify the worth of memory from pay alone.** Memory follows one path. Any function of memory that vanishes on that path can be added to V without changing a lived row. That worth has to come from what is known: the agent's own learning rule, and how its later acts follow from its weights.
- **The saddle is an edge case for a slope step.** It needs a belief exactly balanced between the two directions. With prior mean m₀ ≠ 0 rest is never best, and near onset the best first act grows like the cube root of m₀ (`proofs/AstraCarryDepart.md`, section 4). A learnt net is never exactly balanced. Separate better acts across a valley remain possible, and a slope step does miss those.
- **"A lesson has no value at the mean outcome" is too strong.** The mean outcome leaves the mean belief where it was, but it still narrows the uncertainty. The claim holds only for a memory that keeps no uncertainty.
- **A claim above pay does not by itself show self-deception.** For an honest posterior the winner's estimate is unbiased, given the information that chose it. The excess E ½ tr(K⁻¹Σ), twice, arises when an estimate is unbiased before the choice and is not corrected for it. The rule also moves between rows, which adds terms of either sign.

## Where the views agree

1. The worth of an act must read place, memory and time left, and be judged by the memory actually left after the row.
2. Fitting forecasts better cannot supply this.
3. The agents are weak at the contrast between acts at one place. v5 ranks places well (correlation about .9). For acts ±.1 around its own it has no skill, and for ±.5 a middling one (about .47, see point 5a of `WHY_IT_STALLS.md`).

## An exact split by memory

(Astra; checked by hand.) Let Z be everything the agent carries: place, time, rows, weights. Let b be the law of the body given Z, whatever the agent itself says it is. Let c be the law after the next act and row but before anything is discarded, and b' the law given the memory actually kept. With the true optimal V and Q,

    loss against Bayes = Σ E[ V(s, b) − Q(s, b, a) ] + Σ E[ V(s', c) − V(s', b') ].

The first sum is acting worse than the memory allows, the second is erasing something that would have changed a later act. Both are at least zero, and the sum telescopes.

**Agents v1 to v6 keep every row of their life, so they erase nothing. Their whole loss is in the first sum: they act worse than their own memory allows.** That includes failing to take acts for what those would teach. It does not say how much is misreading and how much is not looking. A memory of weights alone, writing each row once, would put loss in the second sum as well.

This needs the tape, its order included, to be recoverable from memory, as it is here. Reading it too slowly counts in the first sum.

**The first sum does not divide into "misreading" and "not looking"** (Astra; checked by hand). Let F(a) be the worth of an act if the later self goes on as though this one row had not been seen, judged by the law that does include it. Let I(a) = Q(a) − F(a) ≥ 0 be what the later self gains by using the row, and u the act that is best for F. Then

    V − Q(a) = [F(u) − F(a)] + [V − Q(u)] − [I(a) − I(u)].

In words: how far the act is below the best one that ignores learning, plus what that one misses, minus what our act teaches beyond it. The first two are at least zero, the third has either sign. The best act may well score badly on the first. No reading along the agent's own walk bounds what untried acts would have shown, unless something ties them to tried ones.

## A prediction that failed

The third point above suggested the stall comes from weak contrasts between acts. The same measurement on TD7's own critic after 100,000 turns, with TD7 earning 10.6 a turn (jobs 49201, 49207, 49208; one seed, 160 places, places taken from fresh episodes of the saved rule):

| change of one joint | TD7, agreement at 20 / 50 turns | v5 |
|---|---|---|
| ±.1 | .15 / .11 | −.03 / +.09 |
| ±.5 | .48 / .46 | .47 / .47 |

TD7 ranks single acts about as well as v5 and earns more than twice as much. **So this skill at the end of a life does not explain the gap.** It could still differ on the way up, which was not measured: near a rule's own best act the slopes that remain are small and hard to read for anyone.

## Tape or learner?

TD7 differs from our agents both in its tape, whose first 25,000 acts are random, and in how it learns. Swapping the random start separates them. Written before the runs (100,000 turns, seed 1, mean return over the last 20,000 turns):

- TD7 without the random start (1,000 random acts): above 7,000 means the learner matters most, below 5,500 the tape. Between is undecided. Lead's guess: above 7,000, 70% sure.
- v4 and v5 with 25,000 random acts first: a gain of more than 1,500 on their last 20,000 turns (v4 4,860, v5 3,990) means the tape matters for them. Lead's guess: less than that, 65% sure.

One life each, and lives with the same rules have differed by a factor of two over 20,000 turns, so only large differences count. A random start is not a proposal for the agent.
