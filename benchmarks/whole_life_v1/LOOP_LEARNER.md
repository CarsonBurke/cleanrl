# One critic whose backup may cross a gap: what would it add?

An attack on the learner sketched at the end of `VISION.md`. Whether loops explain the recorded lives is `LOOPS.md`'s question, not this one's. Scripts: `loop_test.py` (exact, tabular), `loop_critic.py` (TD7's networks on a ring), `loop_tape.py` (recorded life).

## Written before any run (25 December)

### By hand, first
**The sketch.** `V(z) = max over recorded j near z of [Q(s_j, a_j) - price(z, s_j)]`; with the sign of the price turned, the value to explore by.

1. **An ordinary critic already joins.** Fitting `Q` with any smoother gives `V(z) = sum of w(z, j) x target_j`: joins without price, averaged over the neighbours. The sketch changes the average to a maximum and adds a price. Everything else, TD7's actor does by trying actions in `Q`.
2. **The maximum forgets the evidence against a join.** A recorded step from `z` that pushed towards `s_j` and stayed where it was says that they are *not* joined. A regression has to fit that step. The maximum over `j` never looks at it. C-PACE doesn't have this fault: its upper value is the *least* over neighbours of (target + L x distance), so each recorded step can only lower it.
   The sketch read with a plus sign, the greatest over `j` of (target + doubt), is no upper bound of anything and likes the farthest neighbour best.
3. **The price is charged at every round.** A gap is one question with one answer: once crossed, the crossing is a recorded step and free. A backup over states has no memory, so a price `c` on a loop of `T` steps costs `c / (1 - g^T)` in all, for `g` = .99 and `T` = 15 seven times too much, and over a life `life / T` times. As a hope it is paid out as often, and then the loop with the most doubtful gaps looks best. The same goes for a chance `p` per crossing: `m` gaps gone round `k` times count `p^(m k)` and not `p^m`.
   So neither sign gives `life left x gain x chance`. For that the state has to hold what is known about the gap, or the gap has to be settled outside the backup.
4. **Two values need a chooser.** One body acts by one of them. The sketch doesn't say when it is which. Optimism proper has only the upper one; the lower is then a report, not a policy.
5. **What is really new**: hope without a bonus. Let an untried act at a gap be believed to reach the paying steps near it, at no gain of its own. Then unknown places are worth just what *lived* pay lies beyond them. That isn't "everything unknown looks good", and several gaps are no obstacle, since all are believed open at once. The cost is the other side of it: pay never lived is never looked for.

### Test 1: exact, tabular (`loop_test.py`)
**World.** Home pays 1 per step. Five unpaid steps lead to a hub. From it `m` arcs of 4 steps that pay 2 can be entered. At the end of each there is a gap with `B` acts, untried at first: with chance `q` one of them leads into the next arc (the last into the first), all others fall, 5 unpaid steps to home. All pieces have been lived. An excursion, also through all arcs in a row, pays less than home; only when all gaps are closed does going round pay 2. So a single closed gap is worth nothing for `m` > 1.
Also at the hub: a place with `M` untried acts that lead nowhere, or, in the *dark* case, with a chance of .9 one of them to a pay of 3 for ever, which nothing lived shows.
Everything is solved exactly (backward over the life, over place and all states of knowledge). No draws.

**Rules**, each replans with converged values at every change of what is known: *ordinary* (converged on the recorded steps, random act 1 in 10); *bonus* (untried act pays `beta` once, best `beta` chosen in hindsight, and the range); *E3/C-PACE* (untried act is worth the greatest pay seen for ever); *sketch, priced*; *sketch, hoped* (`+c` per crossing); *chance per crossing* (true chance, but asked anew at each round); *free crossing* (5 above); *once* (tries go on while `life left x gain x chance that all gaps close` exceeds their cost; the chance is not given but `j / (n + 1 + j)` for `j` more tries after `n` failed ones, the same law at every scale; life left known); *Bayes* (the best possible with the true prior).
Score: (pay over the life - staying home) / (Bayes - staying home).

*Added before the first run, after `BamdpLoops`*: loops that look the same but never close (one gap, 4, 16 or 64 acts) beside the true one with three gaps. They are the decoys that a hopeful critic can't tell from the real thing; the place that leads nowhere is only a decoy for those who like anything new.

**Forecast.**
- *False loops*: free crossing pays for all their acts, once for part of them; with 64 acts free crossing is behind once by .1 or more.
- *Ordinary*: under .3 with two gaps, near 0 with three. *Sketch, priced* and *chance per crossing*: 0, never try.
- *E3/C-PACE* equals *free crossing* at `M` = 0 and falls with `M`: below 0 at `M` = 100, life 5,000.
- *Bonus*: with the best `beta` no better than E3. No `beta` serves all `M`.
- *Sketch, hoped*: never better than *free crossing*; goes on circling a gap that is already closed only if another looks as good.
- *Free crossing*: above .9 for `m` = 1 to 3, `B` = 4, whatever `M`; below 0 where `q` is low and `B` large for the life (it can't stop). *Once*: above .85 there and never much below 0.
- *Dark*: free crossing and once get 0 of it, E3 most of it.
- **Kill mark**: if free crossing or once isn't ahead of both E3 and the best bonus by .2 at `M` = 100 with two or three gaps, the exploring half adds nothing even in the world made for it.

### Test 2: does the ordinary critic close loops wrongly? (`loop_critic.py`)
Ring, act in [-1, 1] turns it by up to .15, pay = the turn. TD7's own networks, loss, priorities and target rule (`cleanrl/td7_continuous_action.py`), frozen data of 20k steps with even starts and even acts, 20k updates.
- *Gap*: all steps that start or end in a stretch `w` steps wide are missing. Widths 0, 1, 2, 4, 8, 16 steps. The data can't tell whether it is open.
- *Wall*: a wall without width; steps into it stay in front of it. The share of the data's wall steps that is kept: all, 1/10, 1/100, none.
- *Read*: claim, 5 steps before the gap, between 0 (value ends there) and 1 (goes round for ever). The sketch's backup on the same data, joins costing their width in time.

**Forecast.** Gap: claim over .5 up to 2 steps, under .5 at 8 and more, .6. Wall: claim under .2 with all wall steps, over .5 with 1/100. The sketch claims about 1 at the wall however many steps speak against it (certain, by 2).

**Added before the run: a narrow door.** Does an ordinary critic take a chance anew at each pass (`each_round`)? In a world without chance it can only do so where it mixes acts, and TD7 does so on purpose: its targets average over acts moved by noise (sd .2, cut at .5). So: a door in the ring that opens only to a second act within a window of width .8, .4, .2, .1; missing it throws the body back half a ring, and that turn is paid back. All recorded, 40k steps, one in four starts near the door. Whoever aims at the middle gets through every time, claim 1. With target noise the chance per pass is that of the noise staying within the window (.95, .68, .38, .20). The same without target noise.
**Forecast.** With noise the claim falls about as `each_round` says (about 1, .5, .2, .1), without it stays above .7 down to .2 wide. For .1 I expect both to fail, for want of resolution.

### Test 3: hope on a recorded life (`loop_tape.py`)
Plain TD7 life (`td7_encoder_tape_v1`), graph of `loops.py`, first 50k, 100k, 200k steps.
- **a. Does hope stay in gaps?** Best loop when joins cost their width in time (priced) and when they cost nothing (hoped), reach .3, .5, 1, 1.5. If hope raises the pay of the best loop by half or more at a reach of 1, and its joins lie on running steps (over half between steps of the best-paid tenth of episodes), then on real states the hopeful backup is ordinary optimism: every place has a better neighbour. *Forecast*: rise of a half or more .6, on running steps .7.
- **b. How soon do gaps close unaimed?** Entries to the back before the first return to the feet, forwards and backwards, in this and both relived lives. That is the price of a gap for a learner without any hope, against which aiming has to win. *Known already*: first forward return in episode 83 (plain) and 95 or 97 (first relived), never in the second. *Forecast*: 1 in 20 to 60 entries.

## Results (jobs 47614, 47640 exact; 47641, 47645 networks; 47616, 47642 tape)

**In short.** The sketch doesn't survive, and no design for the stacked trainer follows from it.
- *For living* it adds nothing to the ordinary critic and takes something away: its maximum over joins ignores recorded steps that speak against a join.
- *For exploring* the preset kill mark was met. Free crossing isn't the old optimism, and several gaps don't trouble it. But that is also its limit: it can hope for no more than the best single step already lived. In the plain life whole episodes paid more than that at every mark up to 200k steps, so it could not have foreseen how running grew.

### Test 1
Score: 0 is staying home, 1 is Bayes. Life 5,000, `B` = 4, `q` = .9, unless said.

| world | e-greedy | bonus 3 / 10 / 30 | E3 | each pass, or priced | free | once |
|---|---|---|---|---|---|---|
| 1 gap, 100 acts that lead nowhere | .32 | 0 / 1.00 / .49 | .97 | 0 | 1.00 | 1.00 |
| 2 gaps, 100 | .08 | 0 / 1.00 / .45 | .94 | 0 | 1.00 | 1.00 |
| 3 gaps, 100 | -.03 | 0 / 1.00 / .42 | .90 | 0 | 1.00 | .97 |
| 3 gaps, 100, life 1,000 | -.30 | 0 / 1.00 / -1.55 | .62 | 0 | 1.00 | .97 |
| 3 gaps and a false loop with 64 acts | -.04 | 0 / .96 / .64 | .96 | 0 | .96 | .71 |
| 2 gaps of 32 acts, `q` .3 (Bayes gains 3%) | -7.2 | 0 / .02 / -1.02 | -.68 | 0 | 1.00 | .79 |
| 2 gaps, `q` .05, dark pay | -.13 | 0 / -.01 / 1.00 | .96 | 0 | 0 | 0 |
| *added later: untried acts beside home* | | | | | | |
| 2 gaps, 1,000 | -.01 | 0 / -.37 / -.37 | -.37 | | 1.00 | 1.00 |
| 3 gaps, 100 | -.10 | 0 / .86 / .85 | .86 | | 1.00 | .97 |
| 2 gaps, `q` .05, 100 of them, dark pay | -.07 | 0 / 1.00 / 1.00 | 1.00 | | 0 | 0 |

- **Kill mark met.** Free crossing is ahead of E3 by .06 to .10 and not at all of the best bonus. I had E3 below 0 at `M` = 100: wrong. It takes the paying arcs first, and it stops once the best pay seen is had for good. I had "no `beta` serves all `M`": wrong too, 10 lies between the cost of a try at a gap (7) and of one at the other place (11).
- That stops being so where untried acts are cheap and everywhere, as they are beside every state of a body. Then no `beta` works with 1,000 of them, E3 pays for all, and free crossing pays for none. This table was made after the first was read.
- **The dark rows are the mirror image**: 0 for free crossing, 1 for the others. Which rule is right depends only on whether what will pay has been lived.
- *Several gaps*: no obstacle to hope, as expected. A chance per pass never starts, though it was told the true chance, and nor does the priced sketch.
- *Once* came out worse than plain free crossing beside a false loop: with a chance that is the same at every scale, one open gap looks better than three, so it empties the false loop first. When the chance is told it scores .97. So the rule hangs on the chance and not on its arithmetic. Nothing here gives that chance from the stream.
- Hopeless worlds (`q` = 0, 256 acts): free crossing and E3 lose 41% of the life, once 33%. The free law is a poor brake.

### Test 2
At 20k updates even the closed ring stood at .48, since 80 target updates carry a value about 80 steps. So I ran ten of the cases on to 60k. Read against the closed ring (.81), not against 1 as I had written.

| | two first weights, 60k | sketch |
|---|---|---|
| closed ring | .81 .81 | .95 |
| gap 4 / 8 / 16 steps wide | .73 -.12 / .78 .63 / .63 -.01 | .84 / .75 / .55 |
| wall, all its steps recorded | .12 -.10 | **.94** |
| wall, a tenth of them | **.81 .81** | .95 |
| door .4 wide, target noise / without | .62 .61 / .84 .84 | .96 |
| door .2 wide, target noise / without | .08 .06 / .87 .86 | .96 |

- **Where the ordinary critic closes a loop wrongly**: (a) over stretches never seen, up to 8 steps here (a fifth of the ring), and sometimes 16. That is hope, it costs nothing extra and living corrects it. It hangs on the first weights. (b) Where the evidence against is thin: 15 steps into the wall among 20,000 change nothing after 60k updates; 108 do.
- **The sketch is worse in just that place.** It claims .94 with all the evidence there is.
- **Where it fails to close one it should**: wherever the crossing needs an act finer than the target noise. The noise makes a sure crossing uncertain anew at each pass.

### The fault of `each_round`, in an ordinary critic
- **By mixing acts, yes.** The door shows it: .76 of the closed ring at a chance of .68 per pass (by hand .77), and .09 at .38 (by hand .48, so blur adds to it). It is TD7's target smoothing that does it, and without noise it is gone. This is a chance that the policy makes itself; for a body that does act with noise it is partly true.
- **By doubt, no.** An ordinary critic has no doubt to charge. On the old frozen data (`practice_updates`, read from its files) its claim for forward pitch after 40k updates is 5.3 rad with no return to the feet recorded (75k steps) and 6.7 with two episodes of them, and at 100k 3.3 against 17.9 (what came: 4.2 and 9.1). Few crossings suffice, and then the claim is too high, not held down by a chance. TD7's lesser of two critics is a charge at every pass, but I haven't measured it on a loop.
- Can pitch be had without the bridge? `LOOPS.md` is on it. In its first run (seed 1) the learner on the life that never got back to its feet makes 4 to 19 turns from 40k updates on. If its repeats hold, the ordinary critic closes even that gap unaided, and rightly.

**What would mend it.** No backup over states can: at the same state the first pass has to be paid for and the second not. A price per pass can only be right if it is `price / (passes left in the plan)`, and that number belongs to the plan. Learning it beside the policy has two answers that hold themselves up: a plan not yet followed has no passes, so it is charged in full and not followed.
So: take joins as open in the backup of the hopeful critic (chance 1), and settle the doubt outside, once per plan: life left x (hoped rate - rate now) x chance against the cost of trying. That is *once* above, and `near_best`. It needs one more critic, one nearest-neighbour search a batch, no lists and no drawn worlds. But it is a decision between two critics, and the chance is open. I wouldn't build it, for the next reason.

### Test 3
**a. Hope on real states.** Free joins to *any* recorded state can never pay more than the best single step lived. Per step:

| record | best episode | best loop, priced | free joins up to .5 / 1 / 1.5 | greatest pay of one step | what the life then reached |
|---|---|---|---|---|---|
| 50k | 7.3 | 8.6 | 9.1 / 9.8 / 9.8 | 9.8 | 11.2 at 100k |
| 100k | 11.2 | 12.5 | 13.0 / 13.5 / 13.5 | 13.5 | 14.2 at 200k, 16.8 at 500k |
| 200k | 14.2 | 15.5 | 16.0 / 16.6 / 16.9 | 16.9 | 17.4 at 1M |

(Free joins: last 20k steps of the record, all joins. Priced: the whole record, graph of `loops.py`. The greatest pay of one step is the same over the whole record.)
- My forecast was wrong: hope adds 5 to 14% at a reach of 1, not half. It doesn't blow up.
- It fails the other way. The mean pay of a later episode, lived with noise, passes the pay of the best single step of the earlier record, all three times, and also from 26k (greatest step 2.2). Of all episodes after 50k, 100k and 200k, 96%, 88% and 36% pay more than any single step before did. From 300k on the ceiling (17.9) is no longer passed. So until then pay in running does not come from joining what was lived, however wide the joins. It comes from acts beyond the lived ones, which is what the slope of an ordinary critic in the act gives. This is the *dark* world of test 1.

**b. The gap that was seen to matter, unaimed.** Plain life: first forward return at step 83,599, after 14 visits to the back and 9,296 steps upside down; 45 of the next 100 visits then succeed. Relived lives: never in 34 and 21 visits (18,078 and 12,515 steps). Backwards: visit 31 of the plain life, then 1 in 100. So about one in 70 visits before the first (one event, so anything from 1 in 13 to 1 in 2,800), 40,000 steps upside down for one event. Aiming could win there, if the pay beyond it were in the record.

### Forecast against outcome
| | forecast | outcome |
|---|---|---|
| ordinary, priced, chance per pass | near 0, 0, 0 | as said |
| E3 below 0 at `M` = 100; no `beta` for all `M` | yes | no; .90 to .97; 10 serves all |
| free crossing above .9; dark 0 | yes | yes |
| once above .85, .1 ahead of free at 64 false acts | yes | no: .71 against .96 |
| gap over .5 up to 2 steps, under at 8 | .6 | no, joins at 8 |
| wall under .2 with all steps, wrong with 1/100 | yes | yes; wrong already with 1/10 |
| door follows `each_round`; without noise good to .2 | yes | direction yes, at .2 lower than by hand |
| hope adds half or more | .6 | no |
| 1 return in 20 to 60 visits | | 1 in 15 in the life that had one, 1 in 70 over all three |

## `BamdpLoops`: where a statement says less than its docstring
Read, not rebuilt.
- **`one_life`, `one_life_plain`**: finitely many acts (`Fintype A`) and `Back f D` (any state *exactly*, within `D` acts) together make the world finite, at most `sum over k ≤ D of |A|^k` states. The text says only "a way back from everywhere". So `ε` never covers a continuous body, for which `Back` is false. A return to *within* `ε` is what would be needed, and then errors along the way have to be bounded.
- **`one_life`** follows full hope, all that is possible taken as open. It holds no chance. `near_best` has chances, but no states. Nothing joins the two, so "life left x gain x chance" isn't proved for a learner in a world.
- **`not_alone`**: stated for a loop with a gap of chance exactly 0. With chances above 0 `worth_eq` gives the loop a worth. That a value per gap, or a look one discovery ahead, "never starts" is not in the statement, which has no such rule.
- **`each_round`**: a geometric sum, with no backup and no life after a failure. If one can fall and go again, it is `Q / (1 - Q)` rounds *per fall*, and such a backup does go once `Q / (1 - Q) x gain per round` exceeds the cost of a fall (here from a chance of .58). "Worth next to nothing" is true for small `Q`; at `Q` = .95 it is 19 rounds. That life left doesn't enter stays true.
- **`near_best`**: "and so against the best learner that knows the chances" isn't stated; the head of the file admits it, the theorem's own docstring doesn't. That loops close independently is built into `told`.
- **`round`**: the fixed amount isn't bounded in the statement (it is by the greatest standing less the start's, one line). Nothing lost to joins needs `L < 1`, a world that draws together.
- `worth_eq`, `which_first`, `no_promise`, `best_loop`, `one_time_round`: as said. `no_promise` read the other way is what test 3a found on the tape.

## Not checked
One seed throughout; two first weights in test 2, which differ widely at gaps. Frozen data only: how fast living corrects a false loop wasn't run. The worlds of test 1 are mine, and the bonus was given its best size in hindsight. Test 3a holds for running in one plain life; for a second way of moving, such as rolling, the pieces may be in the record (`LOOPS.md`, 3). The ceiling is for pay per step as lived with noise. Nobody else has read the scripts.
