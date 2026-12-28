# What teaches the slopes the actor climbs?

The actor moves along the slope, in the act, of the learnt body's forecast. These are measurements on saved lives of the every-step neural agent (v3 at episodes 5 and 10, v1 arm B at episode 5). The true slopes come from the simulator, at places lived after the rows the body was trained on. The simulator is used for measuring only.

**A good forecast is not a good slope.** The body of v3 at episode 5 was trained further on the very rows lived at the judged places. Its landing miss fell from .45 to .10 of a standard deviation. The error of its slopes stayed at .66 of their size, from .67.

**More fitting and more varied acts did little.** 2,000 more steps on the old rows changed nothing. 1,000 new rows at real places gave the same slopes to within .02, whether the act departed by 0, .1, .3 or 1.0 from the one issued. The issued acts already carried noise of .1, so this says nothing about having none at all.

**The mean of many bodies has better slopes than one body.** Nets with separate starts were fitted to the same rows. The entries are the cosine with the true slope of pay plus h, over 300 places:

| rows | one net | mean of 4 | mean of 16 |
|---|---|---|---|
| v3, 6,000 | .58 | .65 | .69 |
| v3, 11,000 | .75 | .80 | .82 |
| B, 6,000 | .77 | .82 | .82 |

The gain is in the direction that matters to the actor. The slopes of the 18 outputs taken together hardly improve on v3 (.81 to .79 and .49 to .47). Averaging the weights along one net's path gives nothing, and a body affine in the act is no better.

**The yardstick matters.** The true slope over ±.05 differs from the one over ±.3 by .53 and .38 of its size on v3. That is what kinks at contacts would do, though the box also makes some of these steps one-sided. A net's slope at a point is compared here with a true slope over a finite step, so part of the error is this mismatch. Kinks are not beyond learning: one law of the weights can still tie a kink's place and direction to the rows (Astra).

**What the belief over the last layer knows.** With its level set by earlier misses, it ranks places by their true slope error with correlation .75 to .83 when the judged rows were mostly upright, .46 and .10 when they were nearly all on the back, and .75 in the mixed case B at episode 10. It is overconfident about slopes by factors of 2.5 to 52. Writing 500 new rows exactly into the last layer made later slopes worse in all six cases.

Limits: one seed, few checkpoints, one-step slopes. None of this shows by itself that the agent earns more. Scripts: `bamdp/hc_belief_slopes.py`, `hc_rows_or_fit.py`, `hc_mean_slopes.py`.

## Whole lives: one short life ranks nothing, and all of these creep

The rules of v3 were moved to a faster engine (`cleanrl/one_life_neural_v4.py`, K=1; its value and actor slopes match v3's formulas to about 1e-6). With other random draws the same agent earned 14,378 over 20,000 turns, where v3 had earned 29,217. The earlier rankings of A, B, v2 and v3 by single 20,000-turn lives therefore show nothing. Lives of 100,000 turns are used from here on, with seed 1. They too are one life each.

Mean return per 1,000 turns, over successive blocks of 10,000 turns:

| agent | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one body, act noise .1 | 126 | 1,312 | 2,385 | 3,237 | 3,772 | 4,066 | 4,480 | 4,645 | 4,815 | 4,901 | 337,378 |
| one body, no act noise | 247 | 1,912 | 3,041 | 3,774 | 4,548 | 4,937 | 4,420 | 4,983 | 5,022 | 5,147 | 380,326 |
| mean of 4 bodies, no noise (stopped) | 1,902 | 2,114 | 3,198 | 3,671 | 4,090 | | | | | | |
| TD7, evaluation without noise | −11 | −11 | −31 | 4,032 | 6,798 | 8,126 | 8,834 | 9,022 | 9,211 | 9,954 | |

- The act noise set by hand is not needed for learning in this life.
- The mean of 4 bodies was at best level with one body from turn 20,000 on, so its better slopes at episodes 5 and 10 did not turn into faster progress. It was stopped.
- TD7 spends its first 25,000 turns on random acts and passes all of these soon after. What limits ours is not the start.

## The term our row leaves out (Astra)

Let b(s,a) = r̂(s,a) + h(f̂(s,a)), and let a bar denote the mean over the acts the rule would issue now. Write the worth of an act as Q = h + (b − b̄) + (R − R̄), with R(s,a) free. Then Q̄ = h, and the exact mean-pay equation for a lived row is

    rho + h(s) + R(s,a) − R̄(s) = r + h(s') + b̄(s) − b(s,a).

The right side is the row used by v1 to v4. They set R = 0: every error of the body and of h at the landing goes into the level h, and none into the slope the actor climbs. With b = 0 the row is a value plus an advantage learnt from lived pay alone. With both, the lived rows can correct the slope, and no weight between the two has to be chosen. This is a change of variables, not a promise: a row says nothing about R in a direction no lived act took.

## Why no mean forecast is enough (Astra; checked by hand)

One place is met twice. An act u in [0, 1] pays y = −u + 3θu² + ξu(1−u), with θ = ±1 fair and ξ uniform on [−1, 1], both fixed at birth. The mean forecast is −u, so an agent climbing any mean, however exact, rests at u = 0. Nothing it sees there ever changes its belief, and when θ = 1 it forgoes 2 a turn for ever. The best agent's first act is worth

    −u + min(1, 3u/(1−u)),

whose slope at rest is +2 and whose peak is .75 at u = 1/4. The second term is later pay, earned because the later act uses what the first one showed. It is not a bonus. A value learnt for a rule that will go on resting cannot contain it.

## Does any critic know the long-run slope of an act? (job 49292, script by Neon)

Six frozen agents (three lives, episodes 19 and 39). The yardstick is the measured change of pay over the next 200 turns when one act is moved a little, averaged over 16 draws of the act noise (pay discounted at .99, act moved .05 each way, 96 places an agent), and compared with the act slope each critic gives. The critics are the agent's own, a worth critic differentiated through the body, a Q taught by lived rows, and a critic taught the slope recursion with three bodies, the last being the **true** one-step slopes.

| averaged over the six agents | best of nine critic rows | what a perfect critic would score |
|---|---|---|
| cosine, 200 turns | .013 (worth differentiated through the body) | about .3; the data allow 0 to .5 |
| cosine, 20 turns | .061 (recursion, line and function) | about .7 (.6 to .8) |

The best of nine is biased upwards. The last column is what noise in the yardstick allows, from its two halves (they correlate −.08 to .19 at 200 turns, .19 to .48 at 20).

- No critic shows any knowledge of the 200-turn slope. The yardstick is too noisy there to say more, or to rank them. Single values run from −.20 to +.20 with no pattern across agents.
- At 20 turns the yardstick is good enough and the scores are still near 0. These critics were taught a longer reach, so this is a mismatch of question as well as a miss. The recursions score .07 to .17 on one life (v4) and about 0 on its twins; one life cannot say why.
- Giving the recursion the true one-step slopes does not help. The slopes of the walk, multiplied turn by turn, reach a median of about 10³ to 3·10⁷ after 20 turns and 2·10⁷ to 6·10¹⁶ after 50, discount included. Even over 5 turns the exact product (8 other draws) agrees with the measured change at only −.04 to .35, although the yardstick is reliable there.
- **One act's long-run effect is tiny beside chance.** If the reliability is about .1 at 16 draws, about 150 paired draws *from the same place* would be needed for one half. The data allow anything from about 50 up, and do not show that the reliability is above zero. A life meets each place once.

Guesses beforehand: that the recursion with fitted slopes would beat the differentiated worth, and that true slopes would reach .7 (lead). Both failed. That the recursion would blow up in two to four of the six (Neon, 65%) failed too: it stayed bounded in all six, though with true slopes it grew fourfold between 2,000 and 12,000 updates.

What follows is narrower than "critics are useless": the same lives do improve. A step of the actor adds up many places, and that sum may be right on average where each part is mostly noise. It has to be measured as such.

## The critic's advice pays once it is added up (job 49294, script by Neon)

The same six frozen agents. Each critic's act slopes at 8,192 lived places are added up into one step of the actor's weights. The step is scaled to a set root-mean-square change of the acts, and the moved actor is run beside the unmoved one: 128 common starts, common act noise, 200 turns. Change of pay per turn, starting in the walk, mean of the six agents (how many of six rose):

| direction | size .01 | size .03 | size .10 | half the difference of + and − at .10 |
|---|---|---|---|---|
| the agent's own critic | +.037 (6) | +.051 (6) | +.023 (2) | +.238 (6) |
| worth, differentiated through a body | +.036 (4) | +.045 (5) | −.027 (2) | +.213 (5) |
| Q taught by lived rows | +.023 (3) | +.049 (4) | +.024 (3) | +.183 (6) |
| slope recursion, fitted body | +.031 (6) | +.014 (4) | −.151 (2) | +.148 (5) |
| slope recursion, true one-step slopes, 12,000 updates | +.007 (3) | −.037 (2) | −.473 (1) | −.109 (4) |
| the same, stopped at 2,000 | +.012 (5) | +.036 (4) | −.088 (3) | +.101 (5) |
| next turn's pay alone | +.014 (3) | +.004 (1) | −.101 (1) | −.004 (1) |
| the step the life took before | +.029 (4) | +.001 (1) | −.226 (0) | −.095 (1) |
| the step it took after (hindsight) | +.024 (4) | +.071 (6) | +.118 (5) | +.310 (6) |

Standard errors for one agent and one step run from .006 to .075. They cover fresh noise and places within one episode, not other episodes. All gains share one unmoved run, so its luck is common to them; the half-difference is free of it. Two of the six gains of the own critic at .03 are within about one error (v4 at episode 39, nudge2 at 39). The first agent (v4 at 19) dominates the means and is the least certain: there random steps of .03 also gained .14. From fresh resets the own critic's step gains .079 at .03 (5 of 6).

- **Added up, the critic's direction is better than chance on average**, though its slope at any one place could not be told from chance. Its half-difference is positive in all six agents at every size, from the walk. Against eight random directions it is clear on its own in two of six at .03 and three of six at .10. The six are three lives at two ages.
- The recursion on true one-step slopes is a poor teacher when run for 12,000 updates. Stopped at 2,000 it gains .036 at .03, about as much as the others. So this does not show that true slopes teach badly, and whether slopes at contacts mislead over a real step was not tested here.
- **The size matters as much as the direction.** At .10 four of six agents no longer gain, two still do (+.28 and +.05). No size between .03 and .10 was run; a quadratic through the two puts the best size near .04 to .06 and the end of the gain near .08 to .11. In ten episodes these lives move their acts by .20 to .37. The step they took before has no relation to where their critic now points (cosines −.18 to .11; for the agents at 19 that step covers four episodes). This suggests, and does not show, that much of the movement is wander.

Guesses beforehand. Lead: own critic pays at .01 and .03 in at least four of six (65%, right); true slopes no better (65%, right); Q by lived rows worse (55%, not decided); next turn's pay helps short and costs over 200 turns (60%; the cost is seen in five of six at .03 and .10, the early help hardly). Neon: own critic pays on three or four, less on the stuck life (65%, it paid a little on all six); true slopes near zero or below in four of six (70%, right); next turn's pay costs in five or six (75%, right at .03 and .10).

## Is the actor's movement wasted by noise in the updates? (job 49295, script by Neon)

The same six agents, tape frozen. (A) Each critic is fitted on for 4,000 updates, twice, with other draws of the rows. (B) The critic is frozen and the life's own actor rule runs for one episode's worth of updates (4,000), twice. The optimisers' moments were not saved and were rebuilt over 200 updates with the weights held.

| | v4 ep19 | v4 ep39 | nudge1 ep19 | nudge1 ep39 | nudge2 ep19 | nudge2 ep39 |
|---|---|---|---|---|---|---|
| A: cosine of the summed step, two draws | .82 | .53 | .53 | .93 | .96 | .79 |
| A: cosine, before and after 4,000 updates | .37 | .79 | .33 | .73 | .92 | .82 |
| B: act change the two runs share | .125 | .072 | .058 | .067 | .073 | .077 |
| B: act change from the draws alone | .031 | .025 | .017 | .021 | .025 | .029 |
| B: pay gained a turn, mean of the two runs, walk | +.31 | +.01 | −.01 | .00 | +.03 | −.02 |

- **The actor's small batches are the smaller part.** They move one run's acts by .024 to .044 an episode, 12 to 25% of its squared movement (the table gives half the difference of two runs). Averaging two runs gains about +.02 a turn from the walk, in all six.
- **Fitting noise is small in four agents and not in two** (.53). Both fits start from the same saved weights, so error already in them does not show here. From the walk, the mean of 20 fits of one run gains +.005 to +.009 a turn more at the sizes that pay, and +.05 at .10, where most steps are already too long. Agreement does not show that the critic is right ([OPTIMAL_UPDATES](OPTIMAL_UPDATES.md)).
- **One episode of the life's rule on a frozen critic moves the acts .06 to .13**, about as far as the sizes where straight steps stopped paying in most agents. From the walk it gains +.31 in the youngest agent, with no new row, +.03 in nudge2 at 19, and nothing clear in the other four. In nudge1 at 39 a straight step of the same size along the same critic gains +.09 where the rule gains nothing, so the rule can also miss what the critic offers. Whether more updates would gain more was not run.
- So fresh draws in either update, with the tape and the other part frozen, do not look large enough to explain the lives' small gain. Noise from the rows themselves and from the two updates acting on each other was not tested. Ten steps of the size seen here would add up to the .20 to .37 seen if they were unrelated, but shorter aligned steps would fit too.

Guesses beforehand. Lead: draws agree below .5 on most (60%, wrong, none did); the mean of fits pays more at .10 in at least four of six (70%, right, five); wander above the shared part (50%, wrong, none). Neon: wander below the shared part in at least five (75%, right); a frozen critic is climbed too far and loses in four to six (75%, not so, about two or three); mean critic's climb pays more in at least four (65%, four of six by one count, two by the other, and worse from resets).

## Ten rounds: the actor drifts and scatters, and each critic flatters its own (job 49297, script by Neon)

From each of the six frozen agents, ten rounds of the life's own rule (1,000 turns' worth of updates each). In D the tape stays as it was, in E the agent goes on living and adds its rows. All actors are run from the same 256 starts with the same noise, 200 turns. "Claimed" is what critic k says actor k earns over actor 0, at 2,048 places from the whole tape. Refereed.

| agent | D: gain after 10 rounds | E: gain after 10 | E: claimed after 10 | E: acts moved per round | E: distance from start after 10 | E: turning back between rounds |
|---|---|---|---|---|---|---|
| v4 ep19 | −2.37 | +.76 | 1.72 | .31 | .62 | 7 of 9 |
| v4 ep39 | −.16 | +.14 | 1.06 | .18 | .46 | 9 of 9 |
| nudge1 ep19 | −.67 | +.12 | .50 | .23 | .41 | 9 of 9 |
| nudge1 ep39 | +.15 | +.27 | .42 | .17 | .37 | 9 of 9 |
| nudge2 ep19 | −.10 | +.10 | .29 | .15 | .31 | 9 of 9 |
| nudge2 ep39 | −.17 | +.03 | .24 | .11 | .27 | 9 of 9 |

- **Living on beats rereading the same tape.** After ten rounds five of six frozen-tape agents are below their start and no living one is, though four of the living dip below on the way. The updates are equal in number and start from the same moments. Living on also puts the newest row in every batch and lets the normalisation move, so the gain belongs to those three together, from one run each.
- **The actor walks about ten times .1 to .3 to get .3 to .6 away, and partly walks back.** Each move tends to undo some of the one before (52 of 54 pairs in E; typical cosine −.06 to −.19), more than chance order gives in five of six. Moves two or more apart are mostly unrelated. This is what a slow drift plus fresh scatter each round would give; it is neither a plain random walk nor scatter around a fixed way. D turns back too (45 of 54). It does not prove the critics wrong: when the worth changes with the actor, even exact critics can send an act forth and back while pay rises, so the reversal argument in [OPTIMAL_UPDATES](OPTIMAL_UPDATES.md) does not apply here. The pay swings with it, by up to 1.4 a turn between two rounds in the youngest agent.
- **Each critic rates its own actor highest**, 56 of 60 times in E, and overstates the gain in all six. The ranking is expected of any actor that has just climbed its critic; the overstatement is the finding. Round by round, what it claims for the latest move has no steady relation to what the move earned (correlations −.57 to +.29 over ten rounds, no clear sign).
- **It takes claims back later.** The critic a round earlier rates the move a loss in 57 of 60 rounds, as it nearly must when the actor has just climbed it. The critic after it rates it +.04 to +.44 on average. On the same moves, a fifth to a half of that is gone one round later and a third to three fifths after two. With the tape frozen less is taken back. Taking back is not by itself an error: with an exact critic a move's worth can also change because the way that follows it changed ([AstraActorPromises](proofs/AstraActorPromises.md), section 3).
- Limits: the claims are averaged over the whole tape. For an exact critic the average equals the gain only on the *old* actor's own places, and claims are larger on old rows, so the sizes here are too high. For the first move, priced at the right places from the saved slopes and bends, the claim (.07 to .20) still exceeds the gain in all six, clearly in about four. The discount is not the cause. The optimisers' moments were rebuilt. Agents are three lives at two ages.

Guesses beforehand. Lead: D ends below its start in at least four (55%, right, five); successive cosines below .3 in E (60%, right, all six); promises over three times the gain in most rounds (70%): wrong in the form asked, since the critic *before* a move promises nothing; it is the critic after it that overclaims. Neon: D below in five or six (80%, right); reversals on 40 to 60% of pairs (65%, wrong, 96%); E's false claims mostly taken back and D's mostly left standing (70%: right on D, four of six on E).

## How much of a critic's claim is true, and can the life see it? (job 49298, script by Neon)

The living agents (E) of the last section again. *Claimed* is now priced at actor 0's own 200-turn walk (51,200 visits), where an exact critic's claim equals the gain, up to the worth left at turn 200 (divided by 200 for v4, weighted by about .13 for the others). True gains of the nudge agents are weighted by γᵗ. *Slope on unseen rows* uses only the life's own rows: before the critic learns from the next round, regress each row's outcome r + γV(s') − ρ − V(s) on the critic's own claim for the act taken, q(s,a) less its mean over acts. An exact critic gives 1, whatever acts were lived. For v4 the outcome also holds a term of the place, (mean of q) − ρ − V(s). Refereed.

| agent | true gain, round 10 | claimed there | mean over rounds: true / claimed | slope on unseen rows, pooled | mean of actors 6–10 against their average pay | against the last |
|---|---|---|---|---|---|---|
| v4 ep19 | +0.756 | +1.115 | +0.280 / +0.761 | +0.330 ± 0.049 | +0.257 ± 0.019 | +0.031 ± 0.021 |
| v4 ep39 | +0.138 | +0.295 | +0.064 / +0.218 | +0.353 ± 0.045 | +0.068 ± 0.016 | +0.064 ± 0.023 |
| nudge1 ep19 | +0.101 | +0.264 | +0.083 / +0.175 | +1.044 ± 0.061 | +0.041 ± 0.005 | +0.057 ± 0.014 |
| nudge1 ep39 | +0.254 | +0.231 | +0.136 / +0.154 | +0.595 ± 0.230 | +0.011 ± 0.017 | -0.089 ± 0.035 |
| nudge2 ep19 | +0.096 | +0.211 | +0.076 / +0.159 | +0.350 ± 0.034 | +0.034 ± 0.004 | +0.041 ± 0.006 |
| nudge2 ep39 | +0.029 | +0.173 | +0.009 / +0.127 | +0.219 ± 0.026 | +0.017 ± 0.004 | +0.010 ± 0.005 |

- **The overclaim is about acts as well as places.** At the right places it is smaller than on the old tape, but over twice the truth in four of six at round 10 and in five of six over the rounds. For nudge1@39 the claim is right.
- **The life can see that its critic is off, not by how much the actor's gain is overclaimed.** In four of six the slope is clearly below 1 (.22 to .35); nudge1@39 is unclear (.60 ± .23) and nudge1@19 reads 1.04 while overclaiming 2.6 times. The slope tests act differences the size of the acting noise, one step ahead, together with the critic's error at the next place, which can move it either way. It does not test the actor's whole move, and a slope of 1 does not clear a critic. It needs no simulator and no second agent.
- **There is something of a centre.** The actor with the mean weights of rounds 6–10 beats the average of those five in all six (+.01 to +.26, the smallest within its error), and the last actor in five, two of them only narrowly. It loses to the last by .09 for nudge1@39, the one still climbing honestly. Part of any such gain is only that pay curves down around a good way. An average is a measurement here, not a proposal.

Guesses beforehand. Lead: mean of 6–10 beats the average 6 of 6 (80%, right) and the last in 4+ (65%, right); overclaim above twice in 4+ (70%, right); slope below .7 in 4+ (65%, right). Neon: mean acts better than mean weights over rounds 1–10 in 5–6 (wrong, none); v4's slopes well above v5's (wrong, .33 and .35).

## Does dropping the target's gradient keep the overclaim up? No clear sign (job 49299, script by Neon)

The proofs in [OPTIMAL_UPDATES](OPTIMAL_UPDATES.md) show two ways a critic can overrate its actor with every row fitted: the usual step ignores the target's own gradient, and a good place is taken for a good act. This job asks whether they do so in our agents. Same six frozen agents, actor fixed, each critic carried on from where it stood. "Claim" is the present actor against the one 4 or 10 episodes earlier, on the earlier actor's own places. Refereed.

| agent | true gain | claim at start | usual step, 4,000 | full gradient, 1,000 / 4,000 | belief write on V | fit to held target | own equation (3b), first / last solve |
|---|---|---|---|---|---|---|---|
| v4 ep19 | .16 | .48 | .37 | .07 / −.40 | .33 | .46 | .19 / −70 |
| v4 ep39 | .58 | .63 | .54 | .08 / −.41 | .37 | .58 | .55 / −4.3 |
| nudge1 ep19 | .13 | .19 | .15 | −.01 / −.12 | .11 | .17 | .15 / .16 |
| nudge1 ep39 | .09 | .19 | .08 | −.06 / −.34 | .07 | .06 | .01 / .09 |
| nudge2 ep19 | .05 | .20 | .19 | .10 / .02 | .20 | .21 | .21 / .21 |
| nudge2 ep39 | .12 | .19 | .21 | .12 / .06 | .19 | .20 | .20 / .20 |
| *mean abs(claim − true)* | | .129 | .088 | — / .385 | .107 | .102 | 12.6 (last) |
| *median miss on held-out rows* | | .54 | 1.13 | — / .40 | .46 | .82 | 5.1 (last) |

- **A smaller miss does not make the claims honest.** The full gradient has the smallest miss and a median slope of .99 on unseen rows (range .26 to 1.47), and the worst claims: they fall through the truth and were below it in all six when stopped, not yet settled. In the four nudge agents they go on falling from 1,000 to 4,000 updates with little or no gain in held-out miss, so they drift where the miss reads almost nothing. Why is not known. The other three writes' claims are level with each other. So neither the miss nor the slope on unseen rows is a guide to a claim about 200 turns.
- **With the actor fixed, the missing term shows no consistent push on the claim at the start.** Per unit of miss removed the usual step raises the claim more than the full gradient does in three of six. This does not test whether it *built* the overclaim while the actor moved. In nudge2, where the overclaim is steadiest, the usual step keeps it and the full gradient removes it. To first order it always lowered the miss of its own batch; over the run the held-out miss doubled.
- **One place function, pushed once with the actor fixed, does not leak into act worth to any size that matters.** It was the critic's own place worth rescaled, so an easy one. With this target, the false contrast stays within about ±.012, at most a few hundredths of the overclaim where there is one. On these tapes 15 to 27% of the acts' variance is left once place is known (a small network's fit), so act and place do part. A target carried from the next place moves the contrast in nudge2 (up to 37% of the overclaim), not in nudge1; part of that can be real, as the next place depends on the act.
- **The belief's write is steady, and no cure.** Its miss is below the usual step's in all six and its claims change little: better than the start in five of six (by only .004 in both nudge2 agents) and much worse for v4@39, about level on average with the usual step.
- **Solving the present way's own equation blows up** or loses its fit in four of six: the miss grows thousandfold and more in both v4 agents, fourteenfold for nudge1@39, threefold for nudge1@19 (more still with Adam's scale for nudge1@39). In nudge2 it is harmless. This may be the blind test foreseen in the notes; with 2,048 rows and far more weights the solve is nearly singular, and long linear steps are another cause.
- Overclaim itself is uneven. A fourth life, nudge0, claims .27 and .39 where .27 and .42 are true.
- The slope of 1.04 for nudge1@19 in the last section came from one round spent mostly on its back; without it the slope is .53 ± .16. That round's own slope is .65; the rest is its offset against the other rounds.
- Limits: every critic starts from features and errors made by the usual step, so this tests a repair and not a life begun otherwise. The belief write used 2,048 rows and its linear approximation at the present weights.

Guesses beforehand. Lead: usual ratio above the full one in 4+ (65%, wrong, three); less overclaim for the full gradient at equal miss in 4+ (60%, wrong, two); full gradient behind on the miss in 5+ (75%, wrong, none); belief write best slope in 4+ (55%, wrong) and least overclaim in 4+ (55%, wrong); 3 and 3b clearly different in 3+ (50%, right); place leak rises then falls (60%: so by count, but too small to mean anything); carried target favours the present actor in 4+ (60%, right, four), by a quarter of the overclaim in 3+ (45%, wrong: one of the four agents that overclaim). Neon: same misses on the full gradient's speed and on the belief write; right that 3 and 3b differ and that one fall made the 1.04; wrong that 15 to 45% of batches fail to lower the miss (none).

## How sure would the critic's own belief be? (job 49303, script by Neon)

If the rows left a claim over 200 turns nearly free, a belief on the critic's weights should say so. This job works out that belief for the six agents of the last section: the critic linearised at its present weights, a Gaussian prior and noise whose sizes are fitted to the rows' own evidence at 8,000 rows, and the spread left for the claimed gain. Refereed.

| agent | claim | true gain (± its error) | claim − true | spread before the rows | after 2,000 rows | after 16,000 |
|---|---|---|---|---|---|---|
| v4 ep19 | .48 | .16 ± .04 | +.32 | .25 | .049 | .017 |
| v4 ep39 | .63 | .58 ± .03 | +.06 | .45 | .063 | .016 |
| nudge1 ep19 | .19 | .13 ± .01 | +.07 | .07 | .016 | .006 |
| nudge1 ep39 | .19 | .09 ± .02 | +.10 | .11 | .013 | .005 |
| nudge2 ep19 | .20 | .05 ± .01 | +.15 | .009 | .005 | .002 |
| nudge2 ep39 | .19 | .12 ± .01 | +.08 | .008 | .005 | .003 |

- **The agent's present claim lies far outside this spread**, by 11 to 76 widths at 16,000 rows in five of six. That grades the *agent*, not the belief: the claim is the centre before the rows are read, the spread is what is left after (Astra). The belief moves its centre too.
- **Graded fairly it does much better in four of six.** Job 49299 has the moved claims at 2,048 rows (its first write is used). Against the truth, with the truth's own error counted, they are off by 2.8, 2.4, 1.0 and .2 widths in v4 and nudge1, and by 21 and 8 in nudge2. Rows and fitted sizes differ a little between the two jobs, and the moved claims at 16,000 rows were not computed.
- **My reading of the last section does not survive in this form.** By this belief the rows pin the claim down well, and the spread falls nearly as fast as with independent rows (about a third from 2,000 to 16,000 in four agents, a half in nudge2). So the claims do not drift because the critic knows itself to be ignorant.
- **Why it is too sure where it is** (referee, from the saved critics and rows; v4 not checked).
  - *nudge2:* it is 17 and 10 widths off before it reads a row. Its size comes from misses the critic had already fitted. **The squared miss on the next episode is 4 to 8 times that on the last one**, at five checkpoints out of five. The next rows come from a slightly newer actor, so not all of this need be over-fitting. **The gap alone proves neither over-fitting nor counting rows twice** (Astra; checked by hand): a right Gaussian reader that uses each row once, on rows of the same design, has the ratio (1 + h)/(1 − h), h the share of its freedom the rows have used, which is 4 at h = .60 and 8 at .78. Solving one fixed problem more exactly is not reading it twice either. What tells is whether new rows miss by more than was *forecast for them before they were seen*.
  - *nudge1:* the starting spread is about right, but the fitted noise (.022, .011) is far below the squared misses seen (.45, .56), which come from a few large rows. With the real misses the noise part would be 3 to 4 times larger, as an upper guide.
  - Likeness between neighbouring misses, my first suspect, is small in all four (.00 to .17).
- So this says nothing yet about what the tape could tell about the body. Whether an agent acting on the moved claims and this doubt would do better is not known.

Guesses beforehand. Lead: spread above the true gain at 2,000 rows in 5+ (65%, wrong, none); falls by less than half from 2,000 to 16,000 in 4+ (60%, wrong, one of six with random rows). Neon: the first in 4–5 (wrong); the second in 5–6 (75%, wrong); newest rows tell more than random ones in 5–6 (75%, wrong, one).

## Where does the overclaim sit? (jobs 49307 and 49308, script by Neon)

An exact identity (*Where an overclaim comes from*, in OPTIMAL_UPDATES.md) splits claim − gain, for the same six agents and the same starts, into two parts: how the critic values the places where the two walks *end*, and how its misses on the 200 turns *differ* between the new actor's walk and the old one's. All numbers are per turn. The identity holds in every row to rounding. Numbers are from job 49308. Refereed.

| agent | true gain | claim − gain | from the end places | from the misses | mean miss, old walk | mean miss, new walk |
|---|---|---|---|---|---|---|
| v4 ep19 | .16 | +.32 | −.05 | +.36 ± .05 | −.03 | −.40 |
| v4 ep39 | .58 | +.06 | +.07 | −.01 ± .02 | +.06 | +.07 |
| nudge1 ep19 | .13 | +.07 | .00 | +.07 ± .01 | +.05 | −.02 |
| nudge1 ep39 | .09 | +.10 | .00 | +.10 ± .02 | +.04 | −.07 |
| nudge2 ep19 | .05 | +.15 | .00 | +.15 ± .01 | −.03 | −.18 |
| nudge2 ep39 | .12 | +.08 | .00 | +.08 ± .01 | −.03 | −.11 |

A negative miss means the row paid less than promised. Misses are read against a common level taken from the training rows; the split between old and new walk depends on that level, their difference does not depend on it at all.

- **In the five agents that overclaim clearly, it is all in the misses.** The end places add nothing in the nudge agents, where the discount alone shrinks that term to 13%, and little in v4, where nothing shrinks it.
- **Only the difference is firm: in all five the new walk falls further short than the old one.** Against the training rows' level the shortfall is on the new walk in four, and in nudge1@19 it is mostly a surplus on the old one. That split is no firmer than the level, which is off by up to .06 on the old walk.
- **It is not one bad moment.** In three nudge agents the difference is about level over the 200 turns, .06 to .17 a turn. In nudge1@19 it falls from .11 to a third of that by mid-walk and rises a little again. In v4@19 it grows from .2 to nearly .5. Whether it sits in one part of the stride was not looked at.
- **The belief's write at 2,048 rows** takes claim − gain to −.02 and .00 in nudge1 and to +.18 in v4@19, leaves nudge2 as it was (+.15, +.08), and spoils v4@39 (−.16). The mean size over the six is .10, against .13 at the start and .11 for the usual step. These differ by less than one run differs from the next.
- **One fault, found and taken out.** Job 49307 averaged the critic over acts with one set of 32 draws shared by every place. That shifted every claim, and both walks' mean misses, the same way by up to .05, and the printed errors did not show it. Job 49308 draws afresh at each place. Its claims agree with jobs 49298 and 49299 within .005. Astra found the same cause independently and gave a cleaner reading for later scripts: use the critic at the act really taken.
- **A shortfall on the new walk does not by itself show a badly fitted critic.** A frozen critic that is the exact mean of a right belief can also have a mean miss that is not zero, and can overclaim, because it does not read what the landings say about the body (*A right belief does not overclaim*, items 2, 4 and 5, in OPTIMAL_UPDATES.md). These jobs do not separate the two.

What this suggests, untested: the agent can check the new walk's shortfall directly only by walking there, as a mean miss on its newest rows. One pair of 200-turn walks would show it only in nudge2@19: elsewhere one start's difference scatters as widely as the effect or wider. So the actor may move again before the critic has been corrected for the last move.

Guesses beforehand. Lead: the misses outweigh the end places in 4+ (65%, right, five); more of it from the new walk than the old in 4+ (65%, right by size, five, though in v4@39 with the opposite sign). Neon: the first in 5 (right); the new walk in 3–4 (five); built up steadily and not in the first turns in 5–6 (right); the belief's write reduces the misses' part in v4 and nudge1 and not in nudge2 (partly: v4@39 got worse).

## Do more rows make the critic's belief honest? (job 49311, script by Neon)

The same belief over the critic's weights as in job 49303, linearised at the present critic, but now with its *moved* claim at 1,000 to 16,000 rows. "Widths" is the distance from the truth in the belief's own spread, the truth's error counted. Rows drawn at random from the tape, plain prior. Refereed.

| agent | true gain | claim before | at 1,000 rows | at 4,000 | at 16,000 | widths off at 16,000 |
|---|---|---|---|---|---|---|
| v4 ep19 | .16 | .48 | .36 | .38 | .40 | 5.3 |
| v4 ep39 | .58 | .64 | .42 | .51 | .52 | 2.1 |
| nudge1 ep19 | .13 | .19 | .08 | .06 | .04 | 8.2 |
| nudge1 ep39 | .09 | .19 | .13 | .10 | .08 | .6 |
| nudge2 ep19 | .05 | .20 | .20 | .19 | .18 | 25 |
| nudge2 ep39 | .12 | .20 | .19 | .19 | .18 | 9.0 |

- **Not in general.** With 16 times the rows, two claims come near the truth, two go further from it and nudge2's hardly move. The stated spread shrinks meanwhile, so in five of six the claim ends more than two widths off.
- **The spread is about half what it should be even by the tape's own account.** Leaving out whole episodes moves the claim about twice as much as the belief says (median 2.0). That shows the spread is too small, not why: linked rows, noise set too low and a few large misses would all do it. With the wider spread four of six are still more than two widths off. v4@39 is only just beyond two (2.07).
- **The newest rows and the optimiser's own scales as prior do no better**: 4 to 6 of 6 beyond two widths.
- What is left is a wrong model: a critic linear in its weights around a point already fitted to these rows, a prior sized from misses it had already fitted (nudge2), and the next value inside the target. The test does not say which. It also does not show that the *tape* lacks the information.

Guess beforehand. Lead: more than two widths off at 16,000 in 4+ (70%, right, five).

## Slope against whole move: two pays, the critic and the truth (job 49314, script by Neon)

The two-pay reading was tried on the six agents: the slope of the older actor's worth toward the newer one, from pay at both ends of a stretch and one fitted weight g. **It was not read off the agents' own tapes.** The rows are 512 fresh simulator walks of the older actor, half to fit g and half to read, and the landing's answer to an act was taken from the simulator. So it shows what the reading can do with good rows and not what a life could do. A unit move goes from the older actor to the newer one. "Slope" is the true lasting worth of a move of .02 divided by .02. "Critic's slope" uses the agent's saved critic. All per turn. Refereed.

| agent | true slope | true gain of the whole move | two pays | two pays + critic | critic's slope | critic's claim for the whole move |
|---|---|---|---|---|---|---|
| v4 ep19 | 1.16 ± .23 | .20 ± .03 | .18 | .69 | .74 | .48 |
| v4 ep39 | 1.72 ± .52 | .53 ± .02 | .53 | 1.11 | .99 | .64 |
| nudge1 ep19 | .30 ± .15 | .14 ± .01 | .12 | .32 | .27 | .19 |
| nudge1 ep39 | .26 ± .06 | .09 ± .01 | .19 | .34 | .21 | .19 |
| nudge2 ep19 | −.01 ± .07 | .04 ± .00 | .07 | .19 | .20 | .20 |
| nudge2 ep39 | .28 ± .09 | .12 ± .00 | .12 | .24 | .23 | .20 |

- **The whole move gains well under what its slope promises, in five of six**: .17 to .47 of it. Job 49321's finer slopes give .20 to .71, in all six, and put nudge2@19's slope near .20 and not −.01. Worth bends down along the move.
- The critic's slope is within two of the truth's errors in five of six, but those errors are wide. I first read this as a bend the critic does not know of. The two columns could not show that: the slope takes pay and landing from the simulator and averages the critic over the *older* actor's acts, the claim takes them from the critic or the agent's own body model. Job 49321, below, measures one claim along the line, and it bends in all six; in v4@19 it bends too little.
- **The plain two-pay reading does not give the slope**: too low in both v4 agents by 4 and 2 errors. That it lies near the *gain* of the whole move in five of six looks good and has no reason behind it: it is an estimate of the slope that comes out too small. Its weight g misses its own equation by 15 to 26% on held-out walks, which also chose its ridge, and by 22 to 32% on test functions it was not fitted to.
- Adding the critic brings it to the slope about as well as the critic alone, so it adds nothing visible here.
- *Rows needed* for an error of half the gain, at the present weight: median about 1,700 if independent, 2,400 to 10,000 in whole walks. The medians hide v4@39 (24,000 at 200 turns) and nudge1@39 (up to 136,000). This counts noise only, not the error of g.

Guess beforehand. Lead: median 3,000 to 100,000 rows (60%; right by whole walks at 50 and 200 turns, wrong at 20 turns and for independent rows). Neon: 10,000 to 150,000 independent, 30,000 to 400,000 in walks (wrong, both far too high).

## Is the overclaim what the walk would have told? (job 49316, script by Neon)

A frozen critic can overclaim because it ignores what the walk's places say about the body (item 4 of *A right belief does not overclaim*). Here the walk's 200 rows are read one by one into the belief of job 49311, and the frozen contrast is compared with the updated one, over 256 walks. This is a belief over the critic's weights, a stand-in for one over the body. Refereed.

| agent | overclaim | frozen − updated, 2,000 rows on the tape | 16,000 rows |
|---|---|---|---|
| v4 ep19 | +.32 | −.032 | −.011 |
| v4 ep39 | +.06 | −.015 | −.049 |
| nudge1 ep19 | +.07 | −.005 | −.004 |
| nudge1 ep39 | +.10 | −.025 | −.016 |
| nudge2 ep19 | +.15 | −.002 | −.002 |
| nudge2 ep39 | +.08 | −.003 | −.003 |

- **Reading the walk into this belief would not have lowered the claim.** The term is negative in all six and a few hundredths at most (nudge1@19 is only 2.4 errors from 0).
- *Neither size nor sign tests item 4.* That is a mean over bodies drawn from the belief; all 256 walks are in one body, and this belief is 2 to 25 widths off there in five of six. So the cause is not found here, but not ruled out either.

Guesses beforehand. Lead: under .02 at 16,000 rows in 5+ (70%, right, five). Neon: the same in 5–6 (right); it shrinks with rows in 5–6 (wrong, four at most); larger when the row itself is read too in 5–6 (right, six).

## Does reading each row once beat training on it many times? Not in v4; in v5 about level (job 49318, script by Neon)

The critic's features are frozen at the older checkpoint. Its sizes are fitted on 4,000 earlier rows, and the 4,000 or 10,000 rows lived until the newer checkpoint are read once, in order, as an exact Gaussian write. Its claim for the newer actor is compared with that of the life's own critic, which trained on its rows many times and moved its features. Refereed.

| agent | true gain | older critic's claim | read once | read once, sizes learnt in order | life's own critic |
|---|---|---|---|---|---|
| v4 ep19 | .16 | −.18 | −.22 | −.23 | .48 |
| v4 ep39 | .58 | −.40 | −.67 | −.68 | .63 |
| nudge1 ep19 | .13 | −.14 | −.10 | .01 | .19 |
| nudge1 ep39 | .09 | −.15 | .04 | .08 | .19 |
| nudge2 ep19 | .05 | −.11 | −.04 | −.04 | .20 |
| nudge2 ep39 | .12 | −.09 | −.03 | −.03 | .19 |
| *mean abs(claim − true)* | | .37 | .36 | .33 | .13 |

- **Reading once is nearer the truth than the life's own critic in two of six**, and much worse in v4, whose critic has no act input and makes the bad average. In the four v5 agents the mean miss is .22 for the older critic, .13 read once, .09 with sizes learnt in order and .10 for the life's own. So there one reading of 4,000 to 10,000 rows, with features frozen, does about as well as the life's repeated training.
- **The older critic calls the newer actor worse than its own in all six, and it is better in all six.** Reading 4,000 to 10,000 rows of the newer ways seldom mends that: the sign stays wrong in five of six with fixed sizes. The life's own critic errs the other way. So a critic seems to favour the actor it was fitted beside. That is a pattern in 12 claims from three lives, and acts not yet on the tape would explain it as well.
- **The forecasts are not honest but not hopeless.** The mean squared forecast miss, 1 if honest, is above 2 in three of six with fixed sizes. Rescaling by the misses seen so far brings it nearer 1 in five of six. *Good forecasts of the next row did not bring a good claim*: nudge2@39 forecasts at 1.00 after one common rescaling and is 17 widths off (1.28 and also 17 with both sizes learnt). This is what *The one direction a claim has to be right in* says can happen.
- **Valuing the landing after the write does not bring the mean miss nearer 0** (none of six as it stands, three once the level is taken out). At these discounts the level of the worth is nearly free and jumps by up to 7 when a block is read. That alone is enough to spoil this test. The write is also a block of 1,000 rows, so each landing is valued by a belief that has read later rows too; it is not the one-row write of items 2 and 3.
- *What the comparison does not settle.* Reading once, frozen features and fresh sizes all changed together, and v4's critic had no act input. This is evidence against this reader, not against using each row once.

Guesses beforehand. Lead: reading once nearer the truth in 4+ (55%, wrong, two); squared miss above 2 in 4+ (65%, wrong, three); nearer 1 with sizes learnt in order in 5+ (75%, right, five); landing valued after the write nearer 0 in 4+ (55%, wrong). Neon: 4 (wrong); 4–5 (wrong); 5–6 (right); 4–5 (wrong).

## Does the actor go too far? The worth along the move (job 49321, script by Neon)

The true worth, and the critic's claim, at nine points on the line from the older actor (t = 0) through the newer (t = 1) and on to t = 2. 1,024 common starts, common act noise, 200 turns; per turn, against t = 0. Refereed.

| agent | true, t = .1 | .5 | .75 | 1 | 1.25 | 2 | claim, t = .1 | .5 | .75 | 1 | 1.25 | 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v4 ep19 | .089 | .33 | **.34** | .18 | −.15 | −1.37 | .081 | .34 | .44 | **.48** | .44 | .06 |
| v4 ep39 | .118 | .38 | .49 | **.55** | .46 | −1.52 | .110 | .45 | .57 | **.62** | .58 | .03 |
| nudge1 ep19 | .029 | .11 | .13 | **.13** | .09 | −.65 | .035 | .14 | .18 | **.19** | .18 | .01 |
| nudge1 ep39 | .025 | .10 | **.11** | .11 | .06 | −.64 | .034 | .14 | .18 | **.20** | .19 | .04 |
| nudge2 ep19 | .020 | .06 | **.06** | .05 | .01 | −.23 | .033 | .14 | .18 | **.20** | .19 | −.01 |
| nudge2 ep39 | .017 | .08 | .10 | **.12** | .10 | −.23 | .033 | .14 | .18 | **.19** | .18 | −.02 |

Errors of the true worth are .002 to .013 up to t = .75, up to .02 at 1 and .025 at 2.

- **The actor goes about the right distance.** On this grid the true worth peaks at t = .75 or 1 in all six. Stopping there instead of at 1 would gain nearly nothing in four, about a quarter more in nudge2@19, and nearly double in v4@19 (.34 against .18).
- **The claim peaks at t = 1 in all six.** A greedy actor gives that by itself, so it is no evidence that the length is well chosen.
- **The critic does know the bend.** Its claim at 1 is .56 to .61 of ten times its claim at .1; the truth's share is .42 to .71 in four, and lower in v4@19 (.20) and nudge2@19 (.26). In the nudge agents the shortfall grows about in step with t, 1.3 to 2.2 times from .5 to 1. So there the claim is too steep from the start, by about a fifth to a double, rather than blind further on. In v4 the claim is right at t ≤ .25.
- **v4@19 at t = 1 is a few walks falling**, not all of them slowing: 20% lose the gait and the median gain is still .39.
- **The two kinds of critic err differently** (Neon). v4 asks a learnt body where the act lands and values that place; its claim is right within errors up to t = .25 (off by −.008 to +.001), partly because its misses (−.014 to −.029) and its end places (+.006 to +.031) offset each other. v5 learns the worth of (place, act) directly; its claim is 1.2 to 2.1 times the truth at t = .25 in all four, by 2.7 errors or more; at t = .1 this is clear only in nudge2. This is one life against two, with other differences between them, so it is a hint and not a result. It is what one would expect if the row's news about an act sits in the landing (*What a one-number miss can carry*, OPTIMAL_UPDATES.md).
- In all four v5 agents the claim is nearly one curve, .20·t(2 − t), though the true gains run from .05 to .13. A parabola with its top at the actor's own place is what a greedy actor gives; why the height is the same is not known.
- Falls explain the drop in v4 (the walks end on their backs). In nudge2, which goes on its back at every t, all walks slow alike; in nudge1 a few do worse than the rest. Acts at their limits were counted, not ruled out.
- The 1,024 starts are the successive places of one episode, which are alike, so the errors given are probably too small.
- *What this says about our question.* On the line between two checkpoints the net move is about the right length in five of six, though the claim is up to four times the truth. So a **net** move that is too long or too short does not explain the slow climb there. The checkpoints are 4 or 10 episodes apart, and the test does not say whether the overclaim slows the climb in other ways: by direction, by scatter between steps, or by how fast the critic moves on. Next is the direction: how much a move of the same size could have gained.

Guesses beforehand. Lead: true peak at t ≤ 1.25 in 4+ (60%, right, six); claim still rising at 1.5 in 4+ (65%, wrong, none); shortfall growing more than 2.5 times from .5 to 1 in 4+ (60%, wrong, one). Neon: 5–6 (right); 4–5 (wrong); 5 (wrong).

**Would the true uphill direction have done better than the life's own move?** (job 49322, part S; refereed, repaired)

From each older actor, move the acts by the same root-mean-square size four ways: along the life's own net move to the later checkpoint, along the true slope of worth (plain, and natural, i.e. scaled by a damped inverse of the mean squared change in acts, damping at the top of its grid in five of six), and along the older critic's slope. The true slope is read from about 4.9M simulated rows an agent, which no life has. Worth is undiscounted over 200 turns from the places of one episode; the v5 agents learn at .99. Each entry is the best true gain over step sizes ¼, ½, 1, 2, 4; "×" is against the best point on the life's own line, which in two agents is half the move it made.

| agent | life | true natural | true plain | cos(true natural, life) | split-half cos, natural |
|---|---|---|---|---|---|
| v4 15→19 | .342 | .371 (1.08×) | .048 (.14×) | .19 | .85 |
| v4 29→39 | .541 | .175 (.32×) | .019 (.03×) | .24 | .90 |
| nudge1 15→19 | .160 | .403 (2.52×) | .399 (2.49×) | .33 | .53 |
| nudge1 29→39 | .098 | .117 (1.19×) | .151 (1.53×) | .22 | .34 |
| nudge2 15→19 | .057 | .133 (2.31×) | .049 (.85×) | .26 | .57 |
| nudge2 29→39 | .123 | .146 (1.19×) | .073 (.60×) | .25 | .74 |

- *Against the best point on the life's own line,* one straight move along the true slope never reaches 3×: natural is level (1.1–1.2×) in three, better in two, worse in one. *Against the move the life made,* the better of the two slopes gives 1.2 to 3.2 times in five, and .3 in v4 29→39. The best step is at most the life's own size in every row: worth turns over quickly along the slope (nudge1 15→19 plain still gains .30 at twice the size).
- *In v4 every step tried is too long to test the slope.* At ¼ the plain slope predicts .43 and .61 and gets .05 and .02; the natural predicts .94 and 1.11 and gets .29 and .18. In the four v5 agents ¼ is within range. The smallest step was the best for plain in four agents and natural in two, so those entries may be too low. Steps of 1/32 to 1/8 are missing.
- *This does not say the direction is unimportant.* The life's move is a sum of many steps, each at a new actor; the slope is one step. A path that re-reads the true slope as it goes was not tried and could go much further. Nor is the slope the best move of its size where worth bends.
- *Low cosine is not a fault by itself.* The life's move has cosine .19–.33 with the natural slope and still comes within a fifth of natural's gain in three, and beats it in one.
- The older critic's slope does worse than the better true slope in 6/6, but the older actor probably sits near that critic's top, which was not measured, so this is no test of the critic's direction. In v4 29→39 even a quarter step along the critic's plain slope loses 1.1 a turn.
- *The true slope is not "the life's rule with a perfect critic".* It is taken through the hard limit on acts, so an act pushed past its limit gets no pull back. The life's rule keeps that pull; for the critic's slope the two versions have cosine only .60–.90.
- The natural direction is only half read in three agents (split-half .34–.57), so its entries there are probably too low.
- Guesses made before the run. Lead: true ≥3× in four or more (55%), wrong, 0/6; cosine under .3 in five or more (65%), right; nudge2 climbs 2× or more (55%), one of two. Neon: ≥3× in 4–5 (65%), wrong; natural beats plain in 5–6 (80%), right; cosine (75%), right; nudge2 2/2 (70%), wrong; old critic loses 6/6 (85%), right; split-half over .65 in 5–6 (70%), right for plain, wrong for natural (3/6).

**The closed linear belief, tried on six real lives** (job 49324, part T; refereed with independent code, repaired)

The agent the proofs describe, read once from each tape: features x = χ(s, a), landing Y = (pay, γφ_π(s')) with π the later actor, Gaussian belief, independent row noise of fitted size, 200 turns. *Plug-in* uses the mean body. *Pair* adds what the uncertainty is worth. All rows to date; features are the older critic's own (257–258).

| agent | true gain | life's critic | plug-in | pair less plug-in | plug-in, 1024 random features |
|---|---|---|---|---|---|
| v4 15→19 | +.163 | +.479 | −.296 | .000 | −.152 |
| v4 29→39 | +.577 | +.632 | −.218 | .000 | −1.107 |
| nudge1 15→19 | +.125 | +.194 | −.155 | .000 | −47,723 |
| nudge1 29→39 | +.090 | +.191 | −.130 | .000 | −.582 |
| nudge2 15→19 | +.047 | +.200 | −.092 | .000 | +.048 |
| nudge2 29→39 | +.117 | +.193 | −.071 | .000 | +.063 |

- *The features carry the sign, not the rows.* The referee's own code, on the last 16k rows up to the newer checkpoint:

  | agent | true | older critic's features | newer critic's features | own sd (older) | widths off |
  |---|---|---|---|---|---|
  | v4 15→19 | +.163 | −.370 | +.594 | .048 | 8 |
  | v4 29→39 | +.577 | −.120 | +.791 | .051 | 12 |
  | nudge1 15→19 | +.125 | −.158 | +.195 | .017 | 15 |
  | nudge1 29→39 | +.090 | −.129 | +.162 | .021 | 7 |
  | nudge2 15→19 | +.047 | −.092 | +.203 | .008 | 15 |
  | nudge2 29→39 | +.117 | −.057 | +.248 | .007 | 18 |

  Same rows, solve and horizon. With the older features the sign is wrong in 6/6 (three lives, one kind of feature, so not six independent results). With the newer it is right in 6/6 and too high in 6/6; those features were trained on these same rows. The claim follows the critic whose features it uses.
- *This belief is sure and wrong.* Its own sd of the claim is .007 to .05 and it is 7 to 18 widths off, the truth's error counted. The shift of the mean, under .0005, is another quantity and does not show this. More rows do not cure it: median error .53 at 4k rows, .25 at 16k and .25 at all.
- *So here the uncertainty that matters is not the one this belief holds.* It holds only "which linear body", which 16k rows settle for 257 features. It takes for granted that the features are right and closed. Changing the features moves the claim by .29 to .96, many times its stated sd.
- *A likely fault, not yet tested:* the row likelihood calls what the features miss independent noise, which averages away with rows. HalfCheetah's landing has no noise given place and act. The miss is a fixed function of the place, comes back at every visit, and belongs in the belief. This may explain why the belief is too sure. It does not by itself explain the sign, which changes with the features.
- Random features do well on nudge2 and give the wrong sign in the other four. The mean body blows up in nudge1 15→19, so bounding the belief's support matters in practice.
- The radius of 1.000 in v4 is only the constant feature at γ = 1.
- Guesses. Lead: plug-in nearer truth than the critic in 3+ (45%), wrong, 1/6; pair nearer than plug-in in 4+ (55%), 5/6 by amounts under .0005, so empty; random worse in 4+ (60%), wrong, 3/6; a radius ≥ 1 in 2+ (50%), only by the v4 constant. Neon: 2–3/6 (55%), wrong; pair 2–3/6 because of explosions (60%), wrong; random worse in 4/6 (65%), wrong; radius ≥ 1 in 4–6 (80%), wrong on these features.

**Can the rows tell which features are right, and does treating the miss as fixed restore honesty?** (jobs 49325 and 49326, part U; refereed, repaired)

*Forecasts.* Linear maps from the older and the newer critic's features to the same raw pay and next observation. "Early" is held-out whole episodes that both critics trained on; "later" are rows only the newer one trained on. Positive: the newer forecasts better. "All" is 17 parts landing to 1 part pay.

| agent | early, pay | early, all | later, pay | later, all | claim, older | claim, newer | true |
|---|---|---|---|---|---|---|---|
| v4 15→19 | −3.3% | +1.3% | +60% | +18% | −.296 | +.600 | +.163 |
| v4 29→39 | +1.4% | +1.4% | +48% | +6.1% | −.218 | +.750 | +.577 |
| nudge1 15→19 | −8.4% | +7.8% | −16% | −.4% | −.155 | +207 (+.193 on the last 16k rows) | +.125 |
| nudge1 29→39 | +7.6% | +6.4% | +1.8% | +3.6% | −.130 | +.099 | +.090 |
| nudge2 15→19 | −3.1% | −1.9% | −2.1% | −4.4% | −.092 | +.196 | +.047 |
| nudge2 29→39 | −7.9% | −4.6% | −14% | −10% | −.071 | +.216 | +.117 |

- *On rows both were trained on, forecasts are within 10% in 6/6, and the better forecaster is not reliably the one with the right sign.* On nudge2 the newer features forecast worse everywhere, even on rows they trained on, and have the right sign.
- In v4 the later rows do tell them apart, most of all on pay, though in the newer one's favour by training: v4's features hold its learnt body's own pay forecast, and the newer body trained on those pays.
- So by this one-step linear test the rows do not say which claim to trust. A small gap in forecast error can still be strong evidence over thousands of rows; what the table shows is that it points either way.

*Is the miss noise?* Share of the features' miss that a kernel on raw places forecasts on held-out episodes: pay .01–.07 in v4 and .58–.63 in v5; the critic-feature landing .19–.34; the raw landing .48–.78. So a good part of the miss does come back, as a floor, since this kernel finds only what it can. Halving or doubling its length scale changes these little, except for the v4 pay and landing features, where it is weak anyway.

*A belief that calls the miss fixed.* Gaussian on raw places, no row noise, 16k rows, length scales from one-step forecasts only:

| agent | true | life's critic | claim | its own sd | widths off |
|---|---|---|---|---|---|
| v4 15→19 | +.163 | +.479 | −.524 | .318 | 2.2 |
| v4 29→39 | +.577 | +.632 | +.831 | .269 | .9 |
| nudge1 15→19 | +.125 | +.194 | explodes, radius 1.14 | – | – |
| nudge1 29→39 | +.090 | +.191 | +.073 | .057 | .3 |
| nudge2 15→19 | +.047 | +.200 | +.107 | .028 | 2.2 |
| nudge2 29→39 | +.117 | +.193 | +.128 | .026 | .4 |

The widths are from job 49326, which takes the variance as one square and not as a difference; the first run's (.645, .423, 0, .126, .046) were wrong.

- *It is much nearer to honest than the linear one, but the cause is not shown:* features, rows used and noise law all differ between the two. It was .3 to 2.2 widths off in the five cases with an sd, two of them above 2, against 7–18 for the linear belief with independent noise. Two above 2 in five hints it is still somewhat too sure. The sixth has no sd because it blew up, which is a failure too. The misses of .01–.02 are about the size of the truth's own error. The sd uses 24 modes, a cut not checked that can only make it too small. The cases come from three lives, and the scale of the sd rests on the kernel.
- *In three of four v5 cases its claim is nearer the truth than the life's own critic,* missing by .01–.06 against .08–.15. In v4 it is further off both times.
- *It is not a repair.* In one case the mean body blows up. The kernel is a measuring device: it installs smoothness by hand.
- Guesses. Lead: landing share above .5 in 5+ (60%), right on the raw landing (5/6), wrong on the critic's features (0/6); nearer than the older features' plug-in in 4+ (60%), right, 4/6; nearer than the critic in 3+ (30%), right, 3/6; forecasts within 10% in 4+ (55%), right; where they differ more the newer wins, no case. Neon: within 10% in 5–6 (75%), right; newer wins later 5–6 (80%), wrong, 3/6; pay share 6/6 (85%), wrong, 4/6; landing features 5–6 (75%), wrong; kernel 4–5 (65%) right, 3/6 (45%) right, radius ≥ 1 in 2–3 (60%), one true case; v4's 1.0000 is only γ = 1.

**A belief straight on the worth of a way, rows taken as exact** (job 49327, part V; refereed, repaired)

No learnt body. Q^π under a kernel on raw places and acts, one fixed set of act draws used at every landing, no row noise, the scale learnt from the rows. Claimed gain a turn of the newer actor over the older, four v5 lives:

| agent | true | life's critic | 4k rows | 16k rows | all rows | own sd, all | off, in widths (truth's error included) |
|---|---|---|---|---|---|---|---|
| nudge1 15→19 | +.133 ± .006 | +.194 | +.167 | +.134 | +.133 | .006 | .0 |
| nudge1 29→39 | +.106 ± .010 | +.191 | +.056 | +.079 | +.064 | .004 | 3.8 |
| nudge2 15→19 | +.052 ± .003 | +.200 | +.064 | −.007 | −.010 | .003 | 14.9 |
| nudge2 29→39 | +.116 ± .003 | +.193 | +.104 | +.085 | +.076 | .003 | 10.0 |

"All" is 20k rows for the two at 19 and the last 24k of 40k for the two at 39. Length scales from one-step forecasts. With those most likely under the pay rows themselves the claims at all rows are +.096, +.046, −.018, +.066, and 4.5 to 16.6 widths off.

- *Nearer the truth than the life's critic in 4/4,* at every size and with both sets of length scales, but the sign is wrong in one from 16k rows on.
- **Its certainty is false, and in 7 of 8 cases it is further off in widths at all rows than at 4k.** Within two such widths at 16k: 1/4 and 0/4. From 4k to all rows the claim falls in 3/4 with one set and in 4/4 with the other, and ends further from the truth in 2/4 and 4/4.
- *Row noise does not cure it.* Fitting it raises the sd by at most 1.2 times. At all rows with the first set, claims are nearer in 1 of 4 and further in 3. In nudge2 it removes much of the misfit, so noise, or something it stands in for, is part of the story.
- *The law does not fit these rows.* With its fitted scale it expects them to vary far more than they do: at all rows the ratio of variances is 12 to 27 with the first set and 4 to 29 with the second. The rows are small but rougher than the law allows. That can be read from the life itself, though how far above 1 is alarming has not been worked out. The stated sd already holds the learnt scale.
- *The act draws.* A second set at 16k moves the claims by +.016, +.005, −.004 and −.003. The first is almost three of its stated sds, which leave this out. So the .0 for nudge1 15→19 is partly luck.
- *A joint belief over both ways* (4k and 16k only) is surer in 16 of 16 and further off in 13 of 16. Its tie between the ways sat at .995, the top of the allowed range, each time, so that fit is not settled.
- One small sure body shows exactly this, a claim that gets worse as exact rows come in while the sd shrinks, when differences between acts are shared by many places and the belief has them separate (ONE_AGENT.md, "What no old row can see"). Whether that is the cause here has not been tested.
- *Noise ablation of part U:* fitting row noise there changed the sd by less than 2× in 5/5, so its better honesty did not come mainly from calling the miss fixed; features and rows both differ from the earlier belief, and this does not tell them apart.
- Guesses. Lead: no explosion (90%), right; within 2 sd in 3+ (60%), wrong, 1/4; nearer than the critic in 2+ (50%), right; right sign in 3+ (55%), right; noise smaller and worse in 3+ (65%), wrong, 0/4; ablation under 2× in 3+ (55%), right. Neon: no explosion (85%), right; within 2 sd 3–4 (70%), wrong; nearer 3/4 (60%), right side, 4/4; sign 3–4 (70%), right; noise 3–4 (75%), wrong; the pay rows' own length scales shorter in 4/4 (75%), wrong; ablation 4/5 (65%), right side.

**Two equations fitted to one life's rows** (jobs 49330 and 49331, part W, scripts by Neon; no simulator; refereed, repaired)

> **Correction: the held way's rows below cannot be read as a failure of its equation.** The optimiser used (Adam, then L-BFGS) can miss slow parts of V badly. On made-up rows whose true V rises by 96 over 100 turns it returned +10 to +13, with exact pay too, and −29 with no act part at all. Solving the last layer exactly inside the fit gives 93 to 96 on the same rows (jobs 49336 and 49338). The refit with that solver follows. That the best way's equation passes with V = 0 does not depend on it. The sign and slope of the best way's V may, and must be fitted again.

Can a net whose worth V is learnt together with the act part explain the pay of the next episode? *Best way:* pay = g + V(s) − V(s') − loss(s, a), the loss reaching 0 at some act in the box. *Way now held:* pay = g + V(s) − V(s') + u(s)'e − ½e'Ke, e = a − p(s). Four v5 lives (nudge1 at episodes 19 and 39, nudge2 at 19 and 39), 16k rows each; the held way's fit still moved with longer training and a weaker prior. Share of the next episode's pay variance left:

| | one turn | sums of 100 turns |
|---|---|---|
| net on (s, a), nothing else | .3, .5, .6, .6% | .1, .1, .8, .2% |
| best way | .6, 1.0, .3, .6% | 1.5, .1, 1.7, .4% |
| best way with V = 0 | 3.8, 6.7, 1.8, 2.5% | 3.8, .8, 1.3, 1.0% |
| way now held | 145, 61, 11, 13% | 1671, 116, 468, 56% |
| way now held, last 4k rows | 78, 92, 13, 15% | 174, 110, 98, 56% |

- **A small miss of the best way's equation says nothing about worth.** With no V at all it still leaves only 2 to 7%. Its V falls with forward speed in 4/4 (correlation −.66, −.77, −.31, −.35, from Neon's report). In part this is a shift of pay between turns. Pay is about half the speed before plus half the speed after, less a cost of effort; a V of minus half the speed takes the second half and leaves the loss a one-turn job. The act where the loss is 0 is often at the motor limits, so little on the tape forbids this. It is of the same kind as the β example of SECOND_AGENT.md on a real body: narrow rows do not fix the best way's worth.
- **The held way has no such way out; as fitted here it misses badly.** The miss per turn is highest in the first 100 turns, the speeding up, in 4/4, but they hold most of the total in only 2/4. Over sums of 10 turns 54–166% is left in 4/4. With the mean taken off, sums of 100 turns still leave 50, 56, 71, 56%. Fitted on newer 16k rows it leaves 38, 20, 32, 73% at one turn. A free act part or a wider net does not rescue it.
- *One possible cause, not tested and not the whole:* rows scored as independent weigh a part of V that fades by a share λ a turn by (1 − λ)². A part that lasts 100 turns counts about 10⁻⁴, so a V much too flat along the speeding up costs little in the fit. The slope of the worth in the act may run largely through speed kept, which is such a part. But the training miss is 2 to 7% where the next episode's is 11 to 145%, so much of the failure is not carrying over, which this does not explain. On the made-up rows the exact solve finds the slow part with rows scored as independent. So there the factor made the slow part hard for the optimiser to reach, not absent from the best fit.
- *Newer rows only* (4k): at one turn better in 1/4; on sums of 100 turns better in 3/4, equal in one. *Four times the training and a much weaker prior:* 78, 58, 11, 14% at one turn, better in 3/4. *Time-limit landings are clean* in 4/4, and the miss does not grow with |e|.
- *Bars used:* the one-turn bar set beforehand (under 5% train, 20% next episode) was a bad one, since a fit with no V passes it. Four lives, one next episode each; no act direction was tried in the simulator, and none is worth trying from these fits.
- Guesses. Lead: V = 0 under 5% in 3+ (65%), right, 3/4; best way's slope along the one-turn pay slope, cosine above .8 in 3+ (60%), wrong, −.21, −.52, −.03, −.31. Neon: held under 20% in 2 (right); best way failing 3–4 (wrong, 0/4 fail); V = 0 under 5% 4/4 (80%), wrong, 3/4; its slope above .8 (85%), wrong, .53 to .76; landings clean 4/4, right; 4k rows better in 3–4 (75%), wrong, 1/4; early turns worse 3–4 (75%), right; larger |e| worse 3 (65%), wrong; best way without its loss term over 100% on sums 4/4 (85%), right.

### The held way refitted with a solver that finds the ramp (jobs 49353 to 49357)

> **Corrected.** The first 16,000-row results of arms A, B and C were void: the search over φ and the act part's prior had run in FP32 and lost all its digits (Neon found it in its own code). The numbers below are from the exact rerun with the same rule and guesses (jobs 49362 to 49366; worst relative error of the evidence 2·10⁻⁴, no clamping). A (φ = 0) has misses that add up along the row, C (φ = 1) has white misses. **Verdict: A and B both fail the fixed rule, at 4,000 and at 16,000 rows.** The evidence chooses φ = 1 in 4 of 4.

This settles what the correction box left open for the held way. Before any score was read, the solver had to find a planted ramp of +96.4 in V on the real rows. In the setting used by arm A (φ = 0, act part with a term in |e|²) it came within .3 to 3.3% on all four agents; in two other settings the worst were 11% and 19%. The rule was fixed beforehand: arm A (φ = 0) or B (φ by evidence) must get the held gain over 100 turns of the next episode, centred, below 50% in at least 3 of 4 agents and below LifeQ in at least 2 of 4.

| error, 16,000 rows | agent 1, ep 19 | agent 1, ep 39 | agent 2, ep 19 | agent 2, ep 39 | below 50% | below LifeQ |
|---|---|---|---|---|---|---|
| LifeQ | 25.6 | 22.9 | 68.4 | 57.1 | | |
| A, φ = 0 | 41.2 | 53.4 | 66.5 | 40.9 | 2 | 2 |
| B, φ by evidence (φ = 1) | 40.7 | 61.3 | 69.1 | 51.3 | 1 | 1 |
| C, φ = 1 | 43.6 | 60.7 | 75.5 | 57.6 | 1 | 0 |
| V only, held landings from a learnt body | 39.2 | 73.8 | 73.2 | 67.6 | 1 | 0 |
| V only, anchored landings | 40.7 | 62.7 | 71.2 | 59.6 | 1 | 0 |

It failed: A is one agent short of the 3 of 4 it needed below 50%. With 4,000 rows A and B fail too. The misses of A and B on unseen rows stay positively tied from turn to turn in 4 of 4, so both are still too sure.

- *What it is not.* Not the optimiser of before: the ramp was found. It is still one kind of agent, two lives, one network size, 16 episodes.
- *V stays too flat.* With 4,000 rows the fitted V of arms A, B and C rises by 2 to 14 over the first 100 turns (4 to 22 with 16,000), where the rows of the next episode ask for about 44 to 145. Leaving out the act part with φ = 0 gives rises of 12 to 51 and errors of 65 to 79% with 4,000 rows. With 16,000 rows the rises are 14 to 41 and the errors 66 to 71%. The blow-up first reported here (errors of 396 to 2,858%) came from the void search.
- *The act slopes disagree.* The slope direction of A, B and C has a cosine with LifeQ's of .005 to .042 on agent 1 and −.012 to .004 on agent 2 with 4,000 rows. With 16,000 rows A and C agree with each other (.76 to .93) and still not with LifeQ (−.10 to .20). So at least one of them is of little use, and the gains above do not tell which.

*Guesses scored.* Lead: pass 35% (it failed); A below C in 4/4 (right); φ above .9 in 3+/4 (right, 4/4); B's unseen misses positively tied in 3+/4 (right, 4/4); long returns beat one-step targets on fixed features (wrong, much worse in most); held landings beat C in 3+/4 (wrong, 2/4) and LifeQ in 2+/4 (wrong, 0/4). Neon: fail 70% (right); A beats C (right); φ above .9 (right, 4/4); anchored beats raw landings in 3+/4 (right, 3/4); anchored beats C (wrong, 2/4) and LifeQ in 1 or 2 (wrong, 0).

### How noisy lived pay is on HalfCheetah (Neon, jobs 49361 and 49367)

Saved rows only: four twin lives of the v5 agent, three windows of 16 episodes each. The twins share one stream of random departures, so they are not four independent answers. The departures were replayed from the generator and match the tape at the 192 coordinates that could be checked. A read is the departure's score times the pay of the next K turns, less a baseline fixed before the act. The test asks whether the slopes from two halves of a window agree better than with fresh departures drawn from the same law.

| K | noise S, no baseline | mean by age | mean by age + LifeQ | windows above chance (18 linear inputs, last baseline) |
|---|---|---|---|---|
| 10 | 42 | 9.4 | 4.7 | 0 of 12 |
| 100 | 411 | 86 | 49 | 2 of 12 |
| 1,000 | 2,464 | 453 | 443 | 0 of 12 |

- *Nothing can be read in 16 episodes*, not even from the next 10 turns, with departures of .1. The test itself works: on the motor cost alone, where S is .1, the halves agree at .6.
- *The baseline that matters is the age of the episode.* LifeQ halves what is left at 10 turns and does nothing at 1,000.
- *Taking off the later turns' own departures does nothing* (Neon, job 49368). Using LifeQ's act slopes, S at K = 1,000 goes from 442.6 to 442.8. The rule set beforehand, S of at most 45 in 8 of 12 windows, is met in 1. What is taken off has a size of 5 against 443. In the median window most of the scatter is one rate per episode (90% of the mean square), such as how good the way of that episode was.
- *The step to the next place is the quietest read.* With LifeQ at the landing (discount .99, as it was trained), S is 1.6, 3.2, 8.7, 19 and 39 at K = 1, 3, 10, 30 and 100, smallest at K = 1 in 12 of 12 windows. Only K = 1 shows some pull above chance, in 3 of 12 windows with 18 linear inputs, and part of that may be LifeQ's own error agreeing with itself. So with a critic the one-turn residual is the read to use, and what remains is the critic's own error.

*What it means for the writer on lived pay alone.* With k joints, p unknowns, bend κ and departures of size σ, trying costs about kκσ²T/2 and not knowing about S²p/(2κσ²), up to logs. The best σ makes the sum S√(kpT), whatever the bend. For kp = 648 (18 inputs a joint) and a pay of about 5 a turn, the loss falls to a tenth of the pay after about 500 million turns at S = 443, and about 58,000 at S = 4.7. The second figure is only for a goal that ends after ten turns (Astra). A ten-turn read of the whole pay also holds the worth of the landing, whose scatter is not in the 4.7 and was not measured, so 58,000 is not a forecast for an agent with a critic. This is a rough count under the assumptions of that writer, not a bound on every agent. It says that the writer with the guarantee is of no use here as it stands. A critic is not a convenience. It replaces the pay of far turns. How much noise that takes away is still to be measured, and its own error then has to be bounded.

*What a critic h leaves in a read of K turns* (Astra, checked by hand). Let ℓ_j be the told loss of the mean act at turn j and V* the told worth of the best later way. The lean of the read at turn i is exactly

    E_i ξ_i [ (h − V*)(x_{i+K}) − Σ_{i<j<i+K} ℓ_j ].

With h = V* it is 0 only at K = 1. With h the worth of the way really lived later, every K has the *same* lean, that of lived pay itself, false peaks included, and K moves only the noise. So the choice of which way the critic prices comes before the choice of K.

*Guesses.* Lead: no signal at 1,000 turns (right); a baseline cuts S less than 2 times at 1,000 turns and more than 5 times at 10 (right only if the first is counted from the mean by age and the second from no baseline). Neon expected a clear signal at 10 turns in at least 8 of 12 windows (wrong, 0).
