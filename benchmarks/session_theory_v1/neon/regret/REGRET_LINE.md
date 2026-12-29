# Price present loss as a cost that buys less regret later

The user's line: weight updates as regret, short experience of regret carried to long, a reward unit `τ`, and `ℓ`, the turns over which a change is of use. Neon leads it. This note keeps what is shown, by whom, what each result takes for granted, and what is open. "Proved" means checked by Lean with its three standard axioms; "by hand" means algebra checked by a second agent.

## Shown

**1. The worth of learning feeds on itself** (Neon, proved in `SelfBootstrapRegret.lean`). With `G` the best value less that of holding today's best rule for the turns left, `G` now is the best over acts of: pay given up now, plus the rise in rate that learning brings times the turns left, plus `G` after. `G` is convex in the turns left, so what short lives show bounds long ones from below. But `G` can be exactly nought for every short life and large for a long one, so stretching `G` itself can show nothing.

**2. Learning is a set of lines** (Lead, with Astra's recursion; proved in `HorizonFreeLines.lean`). Any stretch of learning has a final rate `R` and a cost `C` against that rate. Neither names a horizon. With `L` turns left the best value is the largest of `L R - C`, over all stretches, and every stretch is a lower bound at every `L`. In Neon's example where `G` is nought up to three, one try already shows the true line. `L` is only the place where the lines are read.

**3. The same with no list of stretches** (Neon; by hand, Lean under way). Let `Φ(y)` be the least cost that buys a lasting gain `y` in rate. It obeys a recursion of its own without any horizon. With `L` turns left one buys until the next bit of gain costs `L`.

**4. A learning reward that cannot be farmed** (Lead, proved in the same file). Pay each turn, less the claimed rate, plus the change of the claim times the turns left. For any claims, true or false, a life's sum is its pay less `L` times the first claim. Paid for rises alone, a life without any pay earns without bound.

**5. Two limits on that** (Lead, proved in `ClaimJitter.lean`). The claim drops out of the critic's one-turn error, so teaching `G` beside a claim is teaching a critic of all the pay left: *the split by itself brings nothing new*. And an honest claim's squared moves sum, in the mean, to at most `K² - R²` over a course of any length.

**6. How long a reading is of use** (Astra's mixture, by hand; Lead's closed form, proved in `ReuseHorizon.lean`). In one direction of the weights, held to precision `p` and taught `z` a turn by ordinary life, `1/ℓ = 1/L + z/p`. Takes for granted that later rows do not change with what is learnt now.

**7. When learning turns the life elsewhere** (Astra; by hand). For one free extra *ordinary* turn of learning, the pay it adds, summed over `L` turns, is exactly the mean pay at the end less the mean pay now, however far the two lives part. For a row drawn from another law, `w` being how much likelier it makes what happened, the further term is the covariance of `w` with *all* the pay after it, in the learner's own ordinary lives. It needs no likelihood ratio after that first row, since the learner that follows is the same.

   *No reading of how much was learnt can stand in for it.* Let either of two commands bring the same risk down from 1 to 1/2, and let one of them leave the learner so that its next row settles the rest, the other so that nothing ever does. Over 100 turns the first is worth 51 times its first saving, the second -48 times, the ordinary toss between them 1.5 times. So what the act does to the life after it has to be learnt from lives, by a critic that reads the memory, or be told by a law that carries over. Where the act was never likely, there is no such covariance to read, and only a law that carries over is left.

**8. What must be read of the memory** (Astra, proved in part in `RateCostClosure.lean`). For a fixed learner, two memories may share one claim of `R` and `C` at all lengths if and only if they agree on the mean change of claim and the mean shortfall at every delay. This says what would do, not what is cheap.

**9. Only differences between ways of acting count** (Lead, proved in `OnlyContrasts.lean`; found at the same time by Astra for two ways, by hand). Add to every act's pay any level the world sets and no act changes, however unknown. `G` does not move. For two ways `A` and `B` with believed gap `g`, one row's rise in rate is exactly half of the mean of `|g after| - |g|`. *Why it matters:* in Astra's pair of problems every mean, variance, noise and squared covariance of the pays agrees, on any number of small cases, yet learning is worth `L - 2` in one and is a loss in the other. The reading tells `A - B` in the first and only what they share in the second. So newness must be read on contrasts, with the difference taken before squaring; a leverage of each act's own pay, or `ζ` in (6) taken on pay, misses it.

**10. When small events teach what a large one is worth** (Astra, by hand). If equal reads `z` give equal shortfall, equal rise, and the same law of the next read, the unit moving with it, then every forecast carries over at every length. For all reads this is needed as well as enough. No body symmetry gives it alone: belief, reset, what is seen and the learner's own write must go along.

## Measured on saved lives

A belief whose features are fixed after training is far too sure of an episode's summed pay (squared miss 300 to 4,800 times what it foretells); one whose features are unsure too is honest (.8 natural, 1.2 old), one turn ahead. So the leverage that `τ` needs must come from the second kind (`SECOND_AGENT.md`).

## Open

* What carries `(R, C)` learnt on one stretch to another that has not been lived. Nothing above does this.
* A law by which the further term of (7) can be known for acts that have hardly been tried.
* `τ` with honest leverage; with a fixed noise term, repeats still add up as `log N` (Neon).
* No agent has been built on any of this. None of it is evidence of a better score.
