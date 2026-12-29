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

**11. A short stretch already bounds the loss of a long life** (Lead, from Astra's label below; proved in `ShortStretch.lean`). Learn for `k` episodes, then hold the rule. The best learner for `k` alone suffers, over any longer life `L`, at most `L / k` times its regret in `k`, so at most `L / k` times the regret of the best learner for the whole life. Half a life of learning is within twice the least regret there can be. If those `k` episodes are chosen for `L` itself, the loss is exactly the mean `G` still left when they end. The `L / k` cannot be bettered for every learner that is best at `k`: in Neon's example with `k = 3`, holding and trying once tie at three; the first loses `L / 2`, the second never more than `3/2`. So learn over a short stretch, but *price it at the life's length*.

   *What it needs and does not.* It needs fresh starts each episode, exact beliefs, and a learner that is truly best over `k`. It needs no law that carries from place to place. The arithmetic under it asks still less (by hand): any learner at all, whose pay over `k` episodes sums to `S`, earns `(L / k) S` over `L` if it then holds a rule paying at least its own mean so far. How to find the good learner is not touched.

**12. A label made of lived pay alone** (Astra; by hand, being formalised). With `r_i` the pay of episode `i`, `r_0 + ... + r_{k-1} + (L - k) r_k` has a mean no higher than the best value for `L`, for every `k` fixed ahead: it is what learning for `k` episodes and then repeating the next one, from the weights as they then were, would earn. No claim, critic or `ℓ` is in it. It is a true price of (11)'s stretches, but the last episode's noise comes in `L - k` times over, and taking the best `k` after looking is biased upward.

**13. What one life can tell, and what must be shared** (Astra for one choice; Lead for many; by hand, `many_signs.py` agrees). An episode's pay has noise `s`; `k` episodes are lived, `L - k` are left. Let one unknown sign decide which of two ways is better, by `s / (2 sqrt k)` either side of the middle. No reading of the tape is wrong less than .3085 of the time, whatever was done, so the way then held falls short of the better one by at least `.3085 s (L - k) / sqrt k` in the mean.

   Now let `d` such choices be independent, nothing learnt of one telling of another. Each episode afterwards then loses, in units of `s / sqrt k`:

   | what is seen | least loss an episode |
   |---|---|
   | only the episode's total | at least `.3085 d` |
   | each choice's own pay, the noise split evenly among them | `.3085 sqrt d` |

   *Seeing every pay is not enough* (Astra's counterexample; algebra checked). Let the ways chosen move the next place, which then pays slot by slot, all of it seen. If each choice moves every slot alike, the slots' differences are noise alone and the whole record tells no more than its total: back to `.3085 d`. In between, a choice moving its own slot by a share `α` and all slots alike by the rest, the floor is `.3085 d / sqrt(1 + (d - 1) α²)`; there it is a floor only. What counts is how separately the choices show in what is seen, set against its noise, not how many pays are written down. That is a fact of the body and of the ways tried, which no critic can mend.

   *The same with bounded pay and one body* (Astra; checked by hand, being formalised). Each episode one of the `d` choices, drawn afresh, decides the pay, `+B` or `-B`, its mean leaning by `d δ` towards the right way. The pay has one law whether or not the learner is shown *which* choice decided it. Shown only the pay, some signing costs every learner an amount an episode of order `min(B, B d / sqrt k)`; shown which, of order `min(B, B sqrt(d / k))`, and there a plain average of signed pays gets within a constant of it, whatever ways were tried. A label that has nothing to do with the choice gives nothing. So the gain from credit is real, can be had without choosing what to try, and lies wholly in the part of the record that foretells the difference between ways.

   *Scale, as ceilings.* If the mean pay between all choices wrong and all right spans at most `B`, `k` episodes cannot surely settle more than about `B sqrt k / s` choices from totals, nor more than about its square with every choice seen apart. These say what is out of reach, not what will be reached. With the 119 saved lives' episode noise (80 robust, 240 plain), `k = 50` and a supposed `B = 10,000`: some 300 to 900, and 90,000 to 800,000.

   *Limits.* The loss is against the better way as someone told the world would hold it, not against the best learner `W`: with a known prior the best learner may rightly suffer it. Against a learner that is not told which of the `2^d` signings holds, the same floor stands, on the average signing and so on at least one, measured from that signing's own best learner (Astra). Independent signs, even noise and a perfect split of pay are a worst case and an ideal; a real body is neither. That noise figure also holds changes in the agent itself.

## Measured on saved lives

A belief whose features are fixed after training is far too sure of an episode's summed pay (squared miss 300 to 4,800 times what it foretells); one whose features are unsure too is honest (.8 natural, 1.2 old), one turn ahead. So the leverage that `τ` needs must come from the second kind (`SECOND_AGENT.md`).

**Does one episode show how long a reading there stays of use?** (`reuse_horizon_saved.py`, job 49910, 16 natural lives.) `ζ`, the share of doubt one ordinary row takes away, read from the last episode before a checkpoint, foretells `ℓ` by (6); graded by the doubt really left as the life's own next 40 episodes come in. `ℓ` in episodes, medians over lives, checkpoints at episodes 5, 19, 49:

| place and act | rank correlation | `ℓ` true | `ℓ` foretold | true over foretold |
|---|---|---|---|---|
| lived in the last episode | .70, .71, .68 | 13, 14, 21 | 3.8, 5.7, 9.4 | 3.4, 2.2, 2.0 |
| lived 40 episodes later | .55, .65, .65 | 4.3, 7.4, 13 | 8.6, 12, 18 | .43, .63, .66 |
| same places, acts drawn evenly | .46, .73, .71 | 15, 22, 29 | 8.2, 17, 25 | 1.9, 1.25, 1.11 |

It orders directions well over all cells (median rank correlation 0.67), and is out in size in a way that has one cause to be seen: the life moves on. What it now lives in, it leaves, so doubt there lasts longer than told; where it is going, doubt goes sooner than told. That is the premise of (6) failing as it says it would, on lives that move only by ordinary learning. `ζ` here is taken on pay at one place and act, not on contrasts (9); the belief is about one turn's pay, not about worth.
Guesses: median rank correlation over .6, held; true over foretold between .5 and 2 on places lived now, not held (3.4, 2.2, 2.0); the same on evenly drawn acts, held (I gave it 35%).

The 23 old lives (job 49911) say the same: rank correlation .68, .78, .74 where life now is, .40, .64, .65 forty episodes on, .52, .69, .72 on even acts; true over foretold 3.1, 2.2, 2.1, then .66, .75, .77, then 2.0, 1.3, 1.1. Same guesses held and failed.

## Open

* How one life, lived once, tells a good stretch of learning from a bad one. (11) bounds the loss of the best; it does not find it.
* What carries `(R, C)` learnt on one stretch to another that has not been lived. Nothing above does this.
* A law by which the further term of (7) can be known for acts that have hardly been tried.
* `τ` with honest leverage; with a fixed noise term, repeats still add up as `log N` (Neon).
* No agent has been built on any of this. None of it is evidence of a better score.
