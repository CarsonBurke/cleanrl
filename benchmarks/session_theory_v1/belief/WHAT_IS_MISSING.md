# What the one-life agent lacks to be OABAMDP

**Correction, read first.** Four v5 lives that differ by a few parts in a million in one learning rate ended at 5,314, 5,736, 1,811 and 5,832 (`KNOWN_OR_WORKED_OUT.md`). Comparisons below that rest on one life against one life are therefore open unless the gap is much larger than that. Still standing: TD7's networks far above ours, because several TD7 lives end between 8,800 and 10,000 and none of ours has passed 7,300. Open again: whether fewer updates hurt, what eight times the updates give, and how much of the gap the trained codes close (7,039 is above all v5 lives so far, but it is one life).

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

## Tape or learner? Mostly the learner

TD7 differs from our agents in its tape, whose first 25,000 acts are random, and in how it learns. The lines were drawn before looking: TD7 without the random start above 7,000 over the last 20,000 turns means the learner matters most; v4 with a random start gaining more than 1,500 means the tape matters for it. One life each, mean training return per 10,000 turns.

| agent | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| TD7, random start, noise .1 | −240 | −263 | −277 | 2977 | 5694 | 6865 | 8766 | 9234 | 9451 | 9815 |
| TD7, 1,000 random acts, noise .1 | −28 | 2283 | 5104 | 6869 | 7511 | 7819 | 8258 | 8738 | 8949 | 9331 |
| TD7, 1,000 random acts, no noise | −352 | 2103 | 4723 | 4946 | 7043 | 7361 | 8162 | 8311 | 9381 | 10009 |
| v4, 25,000 random acts first (49215) | −221 | −274 | 593 | 3812 | 4610 | 4975 | 5300 | 5565 | 5780 | 5928 |
| v4 | 126 | 1312 | 2385 | 3237 | 3772 | 4066 | 4480 | 4645 | 4815 | 4901 |

TD7 needs neither the random start nor act noise to reach about 9,700. v4 gains about 1,000 from the random start, less than the line. The TD7 lives without a random start are older runs (`td7_birth_*_v1`).

**Judging an act through a learnt body is not the fault either.** `td7_consequenceq_v1` has v4's form, reward forecast plus discounted worth of the forecast landing, inside TD7's way of learning. It averaged 9,261 in the last 10,000 of its first 100,000 turns (random start). What is left is the way of learning around that form: number of updates a turn, discount, delayed copies and the smaller of two critics, replay by size of miss, a rule held still within an episode, and the nets.

## What bounds the loss of a learner that keeps moving

(Astra; the finite-move part checked by hand.) Let f_t(z) be the true worth of rule z on the places it serves, Δ_t the gap to the best rule u_t, and e_t the error of the fitted worth. If a write gains at least a share ρ of the improvement the fit claims is there, less b_t, then

    ρ Σ Δ_t ≤ Δ₁ + Σ [Δ_{t+1}(z') − Δ_t(z')] + Σ b_t + Σ [ e_t(z') − e_t(z_t) − ρ (e_t(u_t) − e_t(z_t)) ].

Only errors in the direction the rule really moves, and towards the better rule it misses, count. A common level cancels. Skill at single random acts appears nowhere, which agrees with the measurement above.

## Fewer updates? Not shown to help

TD7 takes one critic update a turn and half an actor update, ours 8 and 4. Written before the runs: a last-20,000 mean 1,500 or more above the same agent at 8 / 4 would make the number of updates a main cause; lead's guess was no, 60% sure. 100,000-turn lives, seed 1, mean return per 10,000 turns. Lives that could no longer reach the bar were stopped.

| agent, updates a turn | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| v5, 1 / 1 (49228, stopped) | 1201 | 1494 | 1205 | −63 | | | | | | |
| v5, 8 / 4 | 983 | 1573 | 2554 | 3313 | 3397 | 3355 | 3655 | 3691 | 3982 | 4005 |
| v5 at discount .99, 1 / 1 (49231, stopped) | 1089 | 2337 | 2934 | 2999 | 3562 | 3815 | 3959 | | | |
| v5 at discount .99, 8 / 4 | 2836 | 4281 | 3484 | 4612 | 4491 | 5370 | 5601 | 5758 | 5922 | 5874 |
| v4, 2 / 1 / 1 (49230) | 708 | 1499 | 1729 | 1844 | 1909 | 1959 | 1997 | 2035 | 2063 | 2096 |
| v4, 8 / 4 / 4 | 126 | 1312 | 2385 | 3237 | 3772 | 4066 | 4480 | 4645 | 4815 | 4901 |

Fewer updates are worse in all three (the .99 entry for turns 60,000 to 70,000 is a part block). TD7 gets twice our pay from an eighth of our critic updates, so each of its updates achieves far more. Why is the question of the bisection now running (Neon). Read from the code: `td7_consequenceq_v1` has one critic, not two, so the smaller of two critics is not needed in that form, and an earlier six-seed comparison found TD7 slightly better when it learns every other turn instead of in bursts between episodes, so a rule held still is not the cause.

## It is the networks

(Neon, `/var/tmp/oab/neon/bisect_v5_td7.py`; 100,000 turns, seed 1.) All three lives use TD7's learning rules: discount .99, delayed copies, smaller of two critics, replay by size of miss.

| networks | critic / actor updates a turn | mean return in each block of 10,000 turns | last 20,000 | job |
|---|---|---|---|---|
| v5's | 1 / .5 | −177 1040 2455 3011 3597 4041 4539 4739 4906 5068 | 4,987 | 49257 |
| v5's | 8 / 4 | 1001 3442 3965 4953 5315 5518 5797 5948 6059 6105 | 6,082 | 49258 |
| TD7's, encoder included | 1 / .5 | −487 1631 3979 5480 6926 7962 8711 9086 8692 8913 | 8,803 | 49256 |

With eight times the updates our networks are still 2,700 below. What the updates themselves add cannot be read from one life each.

With TD7's networks the harness reproduces TD7 (9,331 and 9,815 in the last 10,000 turns of the two noisy TD7 lives). With ours, the same learning rules give v5's old level. One life each, but a factor of nearly two.

"The networks" is still a bundle: an encoder trained to predict the next place's code from place and act, whose codes feed critic and actor; division by the mean absolute value in place of layer norm; raw instead of normalised inputs; other activations and widths; two extra layers of depth on the way from act to worth.

**Next split, guesses written before the runs** (lead). Mean return over the last 20,000 turns:

1. TD7's networks with the encoder left at its random start: below 6,500 (65% sure). Then learning to foretell consequences is what matters, not the shape.
2. v5's networks with the trained encoder's codes added as inputs: above 7,500 (55% sure).
3. TD7's networks with v5's own learning rules (average pay, live targets, one critic, even replay, 8 / 4): above 7,500 (50% sure, a coin toss).

If 1 and 2 both come out as guessed, the likely reading is that a worth which sees an act through what the act is foretold to do carries over from tried acts to untried ones. That reading would need its own test. Against it already: v4 judges acts through a learnt body and stalls, and TD7's skill at single acts was no better than v5's.

Neon's guesses, also written before the runs: 1 below 7,500 (70%); 2 above 7,500 (65%); 3 below 6,000 or unstable (75%, against mine).

**What came out** (Neon; one life each; 3 not run, since it would not change what we do):

| | mean return in each block of 10,000 turns | last 20,000 | job |
|---|---|---|---|
| 1. TD7's networks, encoder at its random start | −556 from the first episode to the 58th, stopped | | 49268 |
| 2. v5's networks with the trained codes added | −192 196 2436 3485 4508 5050 5669 6172 6852 7227 | 7,039 | 49269 |

- 1 says little. The actor sat at the limits of its acts with no gradient from the start. That is a broken life, not a measure of what training the encoder gives, though both guesses count as met.
- 2 missed the lead's and Neon's 7,500. It ended 2,050 above the life without the codes and was still climbing. Given the spread between twins this suggests that the codes help and does not measure by how much.
- Why they would help is not shown.

This split is a diagnosis. TD7's encoder is not on the way to the optimum and will not be built in.

## The one-step body is not where the networks differ

(Neon, job 49273, bars written before the run.) Three body nets learn row by row on one saved life of 100,000 turns (v4's), and foretell each row before seeing it. Score in nats a turn, lower is better, noise scale from the net's own past misses. The contrast is the change in the next place when the act is changed, against the real simulator, as a relative error at turn 90,000.

| body net | score, whole life | acts moved by .1 | by .5 | drawn evenly |
|---|---|---|---|---|
| v5's shape | −18.6 | .22 | .15 | .14 |
| TD7's shape with its encoder | −18.1 | .28 | .18 | .15 |
| TD7's shape without | −16.1 | .23 | .16 | .17 |

The shape that loses at pay foretells at least as well. So what TD7's encoder gives is not a better belief about the next step. **At lived places the link from taken to untaken acts is learnt**, at one step, by all three. What this does not show: forecasts at places the life never reached, over many steps, or the worth of those places. One tape, one learning run each.

## The update as an act

(From a conversation the user shared; the checks are ours.) Let the agent choose its act *and* what it writes into its weights, both judged by the pay of the rest of life. This is the goal as already set, state (place, weights) and one objective. What follows from it:

- **What a write loses** is V(s', c) − V(s', b'), c being the law before anything is discarded and b' what is left after: the second sum of the split by memory above. It needs no learning rate and no separate objective for learning.
- **With all rows kept and reading free, no write beats the exact belief.** On average V(s', c) is at least V(s', b'), with equality when every row is kept, because then b' = c. The sum is zero and no other write can improve on it. Choosing the write matters only through limits of memory and of computing. Our agents keep every row, so their loss is in what they work out from the rows.
- **Forecasts can be compared on one life, pay cannot.** The log score of what comes next adds up over life, and two whole ways of learning can be scored on the same rows, each learning as it goes. A mixture of them loses at most log(1/w) nats against any one of them. Pay under the way not lived is not seen (it can in principle be estimated where the randomness of acts is known and overlaps). So a score can say which way of learning foretells the lived rows better, and not what that is worth. On rows without noise the score can be infinite.
- **Scoring each part by itself can miss.** Two changes may be useless alone and good together. Judged by the best way of going on, a first change that only pays with a second still gets its worth; judged by the present way of going on, it does not. Parts changed at the same moment can be judged in order, each given the ones before, but not each alone.

Not taken over: reweighting ways of acting by the exponential of their return. That is not inference and does not say what an untaken act would have paid.
