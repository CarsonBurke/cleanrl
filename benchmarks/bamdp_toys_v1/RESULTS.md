# Results on the toy suite

Percent of the Bayes-optimal score on instances not used for tuning: 0 is never learning, 100 the exact optimum. Scores are in `shape_scores/`.

## The proved rules and `practice` (`rules.py`, `judge_rules.py`, `why.py`)
The criteria were written into `rules.py` before the first run. Draws 4 and 5 together, 16 instances per member, planning exact. A rule is good on all worlds if it reaches 80 with a right belief and 60 with a wrong one.
Standard errors are below 6 with a right belief unless given, 1 to 13 with a wrong one (21 for the 18); jobs 46954 and 46955, mechanisms 46849 to 46851 and 46900 to 46902.

| rule | climb | clues_far | luck | practice | linked | probe | climb, wrong prior | practice, wrong prior | luck, overcounted |
|---|---|---|---|---|---|---|---|---|---|
| campaigns, full library | 100 | 99 | 100 | 100 | 100 | 100 | 73 | 71 | 97 |
| campaigns, at most two episodes | 100 | 99 | 88 | 52 ± 9 | 43 ± 8 | 100 | 71 | 18 | 10 |
| time scales, equal shares, **told a range for N** | 90 | 87 | 70 | 18 ± 6 | 29 | 39 | 49 | 19 | 67 |
| time scales, shares 1/((k+1)(k+2)) | 78 | 72 | 48 | -2 ± 6 | 7 | 7 | 48 | 0 | 49 |
| time scales, block shares | 79 | 76 | 54 | 3 ± 7 | 15 | 16 | 48 | 4 | 56 |
| plan 1 episode, then settle | 96 | 34 ± 8 | 61 ± 12 | 0 | 0 | 98 | 72 | 23 | 61 |
| plan 2 episodes, then settle | 100 | 100 | 99 | 61 ± 9 | 54 ± 10 | 100 | 73 | 60 | 96 |
| plan 3 episodes, then settle | 100 | 100 | 100 | 91 | 94 | 100 | 73 | 69 | 97 |
| `priced_to_ceiling` | 89 | 86 | 90 | 0 | 0 | -13 | 65 | 0 | 98 |
| `priced_evidence` | 71 | 70 ± 12 | 89 | 0 | 0 | -13 | 78 | 0 | 98 |
| Thompson sampling | 47 | -197 ± 40 | 37 ± 6 | 6 ± 13 | 5 ± 10 | 4 ± 8 | 32 | 12 | 66 |
| whole life planned from the belief handed over | 100 | 100 | 100 | 100 | 100 | 100 | 73 | 71 | 97 |

**Good on all worlds: full campaigns and planning three episodes ahead.** Neither is a cheap approximation. Full campaigns are told N and search every plan for the whole life, so 100 is expected. Three episodes is enough
here only because most signs in `practice` come after 2 or 3 practices; with all of them at 4 it scores 0.

**The theorems do not promise more than this.** They bound the loss against knowing the world. That loss is at most 3.1 times the optimum's for every set of shares when the belief is right, far inside `6 K` = 30. But an agent that never learns
is also within 7.2 on these worlds, and within 3.2 on all three `practice` members. A factor like that cannot tell a good rule from one that never learns.

What makes each rule fail, by a changed instance or single lives:
- **Planning d episodes** fails when the first sign needs more than d practices. With every sign moved to 2, 3 or 4 practices and nothing else changed, two episodes scores 100, 0, 0 and three scores 100, 100, 0.
- **Time scales** have the right plan and rarely follow it. A new scale is drawn every episode, and on `practice` those with k < 3 all take the safe choice. One scale kept for life scores 87 (k = 4) or 94 (k = 5) on `practice`, against 18 for
  the draw. On `luck` k = 4 kept for life scores 100, the draw 70. The other two sets of shares lose more for two likely reasons, not separated: the scales with k ≥ 3 get
  less weight (1/4 and 1/3, against 2/5), and they reach scales far longer than life. Those cost little on `practice` (k = 14 kept: 84) and much on `luck` (-30). Which k is right depends on N, which these rules are not told.
- **Two-episode campaigns** have the limit of two episodes, and a second fault: after settling they never look again. Pricing again after every episode lifts them from 67 to 95 with signs after 2, from 88 to 99 on `luck`
  and from 10 to 99 on `luck_overcount`. On `practice` it only goes from 52 to 60, because of the first fault.
- **`priced_evidence` and `priced_to_ceiling`** see no evidence in a first practice and never start. With the probe they buy the answer and then never practise, because practising a skill already known to be good tells nothing new.
- **A wrong prior** hurts when it is too low. Odds too low / too high: 48 / 93 on `practice` and 56 / 87 on `climb` for whole-life planning. An agent that thinks a skill hopeless never tries it and so never finds out.
  `one_ep_draw` holds up best on `climb` (94 / 90); it could not be run on `practice`.
- Thompson sampling changes skill between episodes in the lives looked at, before a sign can show. That this is the whole cause is suspected, not tested.

`practice` met its own criteria: a life of one episode is worth 0, every rule that prices one episode scores 0 or less, planning three scores 91. `practice_probe` does not separate planning one episode from the optimum (98), only the pricing rules.

Not as predicted in `rules.py`: the time scales were expected to pass with a right belief.
The plans of the time scales see 3 to 12 episodes past the end of life in place of for ever; between 3 and 24 no score moved by more than 1 point (jobs 46820 to 46823). `luck_overcount` uses 64 lives per world, the rest of `luck` 512.

### Rows of clues with block shares (`belief_only_blocks.py`, job 46751)
Worst ratio to the Bayes loss over all N up to 16,384. Job 46677 left out the scales above k = 14, which breaks the proof's shares: they then no longer add up to 1. Playing them as k = 14, whose first plan is the same, gives them their share back.

| clues | equal, told N < 2^15 | 1/((k+1)(k+2)), k ≤ 14 only | block, k ≤ 14 only | 1/((k+1)(k+2)), all k | block, all k |
|---|---|---|---|---|---|
| 1 | 2.8 | 9.0 | 8.7 | 6.0 | 3.4 |
| 2 | 2.4 | 10.3 | 10.0 | 6.5 | 3.6 |
| 4 | 2.1 | 12.7 | 13.0 | 7.3 | 3.8 |
| 8 | 1.9 | 15.4 | 15.4 | 8.0 | 3.9 |
| 16 | 2.2 | 19.5 | 18.0 | 8.9 | 4.1 |
| 32 | 2.5 | 20.8 | 19.8 | 9.8 | 4.2 |

With all scales in place the block shares are clearly better here. The proof promises that only from N = 2^41.

## Following a drawn plan for a whole block (`blocks.py`, `judge_rules.py blocks`, `judge_rules.py fresh`)
The rule: draw a length from the density `1 / x`, weighed by one over the least expected loss over that many episodes, follow the best plan for that long, then draw again. `BamdpBlocks.lean` proves it within `2 (1 + log2 L)` of any agent for
every life of up to `L` episodes. Expectations are at the top of `blocks.py`. Draws 4 and 5 together, pass line 80 and 60 as before:

| rule | climb | clues_far | luck | practice | linked | probe | climb wrong prior | practice wrong prior |
|---|---|---|---|---|---|---|---|---|
| new draw every episode, one-episode price | 90 | 87 | 70 | 18 | 29 | 39 | 49 | 19 |
| blocks, one-episode price (no proof) | 93 | 90 | 73 | 29 | 51 | 49 | 51 | 28 |
| new draw every episode, block price | 92 | 89 | 56 | 7 | 14 | 35 | 55 | 10 |
| blocks, block price | 92 | 90 | 59 | 19 | 30 | 46 | 53 | 21 |
| scale-free law (the proved rule) | 90 | 88 | 58 | 20 | 33 | 49 | not run | not run |
| doubling: plan for as long as lived so far | 83 | 75 | 48 | 19 | 25 | 28 | 45 | 13 |

The first four use discounted campaigns with equal shares up to N. Standard errors are 1 to 7 points, 10 on the wrong priors.

- No block rule passes. Keeping to a plan helps by 3 to 22 points. The block price costs about as much, and it is the part the proof needs.
- Expected but wrong: that long blocks at the one-episode price would do worst on `luck` (73 against 59 at the block price); `luck` above 65 for the proved rules; `practice` at 35 or more for blocks at the one-episode price; `scale_free` within 5
  points of the grid (9 above it on `practice_probe`).
- No grid is needed: without a bound on the life, the free law and the grid `2^k` (`fin_free`, `fin_slow`) differ by less than 3 points everywhere.
- On a row holding a single clue the drawn rule still loses up to 5.1 times the optimum's loss, doubling 2.2 times (job 47084). A draw does not know that the same draw has already failed ten times.

Planning over the episodes that are left, with few plans to choose from, replanned every episode. Draws 6 and 7, unseen when `either` was chosen:

| plans | climb | clues_far | luck | practice | linked | probe | climb wrong prior | practice wrong prior | overcount |
|---|---|---|---|---|---|---|---|---|---|
| three free episodes, then settle | 100 | 100 | 100 | 85 | 84 | 100 | 65 | 73 | 93 |
| `either`: two free episodes, or one behaviour repeated for as long as wanted; then settle | 100 | 100 | 100 | 100 | 87 | 100 | 65 | 73 | 93 |

Both pass on the two draws together. On single draws the first falls to 78 on `practice` (draw 6) and `practice_linked` (draw 7), and even the exact planner gets only 53 on `climb_wrong_prior` in draw 7.

Pairs of belief and action looked at for the first decision (`blocks_cost.py`, job 47103):

| plans | climb | clues_far | luck | practice | linked | probe |
|---|---|---|---|---|---|---|
| whole life | 780,228 | 2,350,179 | 2,229,487 | 315,315 | 518,967 | 981,302 |
| three free episodes | 350,738 | 443,782 | 1,563 | 334 | 586 | 1,047 |
| `either` | 471,310 | 179,641 | 6,323 | 1,650 | 2,174 | 3,124 |

Blocks on `luck_overcount` were cancelled before they finished. Jobs 47082, 47083, 47120, 47121, 47165, 47194, 47195.

## The proved bonus shapes (`gauss.py`, `shapes.py`)
At the scale the theory gives, memory refrozen when log det grows by 0.5. Gaussian worlds, belief right / prior too low / too high / overcounted:

| shape | walk | clue | arms |
|---|---|---|---|
| variance | 87 / 87 / 86 / 87 | -54 / -64 / -366 / 44 | 96 / 74 / 93 / 96 |
| sd of the sum along the plan | 90 / -2 / 77 / 96 | 2 / 2 / -232 / 2 | 71 / -1 / 55 / 88 |
| per-step sds added | 89 / -2 / 76 / 95 | 2 / 2 / -232 / 2 | 71 / -1 / 55 / 88 |
| capped | 97 / -2 / 88 / 97 | 2 / 2 / -166 / 2 | 96 / -1 / 93 / 96 |
| `2 log(1 + steps left × width / 64)` | 90 / 97 / 85 / 92 | -163 / 2 / -191 / -163 | 91 / 92 / 76 / 93 |
| none | -2 / -2 / 93 / -2 | 2 / 2 / -163 / 2 | -1 / -1 / 97 / -1 |

Finite suite:

| shape | climb | clues | luck | wrong prior | overcount |
|---|---|---|---|---|---|
| variance | 54 | 74 | -1 | 51 | -1 |
| sd of the sum | 61 | -41 | 76 | 33 | 89 |
| per-step sds | 66 | -39 | 76 | 36 | 89 |
| capped | 66 | 0 | -1 | 24 | -1 |
| `2 log(1 + steps left × width / 64)` | 52 | -5 | 94 | 52 | 89 |

- No shape passed the written criteria. No single scale works for the variance: clue wants about 1/4, arms about 1, finite luck 8 to 16.
- The sd shapes never fetch a clue at any scale tried. A step that only informs leaves this plan's value unchanged, so its sd is 0.
- The bonus of `BamdpEpisodicLai` fails too. κ = 64 was the best of 16, 32 and 64 on the tuning instances; the others do worse on clues. It has the same blind spot: a probe changes neither pay nor next state, so it gets no bonus, and in 512
  lives of each of four worlds none was ever taken, while the leap was (job 46902). On climb it reaches the optimum's final pay but tries almost every change on the way (8 states against 4.6) and pays for them in the first two episodes.
- Refreezing at 0.5 against every step changed no tuned score by more than 5 points.

## Two failures and a rule that avoids both
- `priced_evidence` on climb pays many times for the same knowledge: its plan promised 269 where knowing the whole world could add 31.
- `one_ep_draw` on clues fails when the clues do not fit in one episode, since it assumes it will go on gambling afterwards.

| rule, fresh draws 2 / 3 | climb | clues_far | luck | wrong prior |
|---|---|---|---|---|
| `priced_evidence` | 67 / 72 | 85 / 90 | 93 / 87 | 77 / 77 |
| `one_ep_draw` | 92 / 94 | -8 / 41 | 95 / 98 | 91 / 90 |
| `priced_to_ceiling` | 87 / 91 | 95 / 90 | 93 / 87 | 53 / 74 |
| exact planning over two episodes, then settle (draw 2) | 100 | 100 | 99 | 64 |

`priced_to_ceiling` scales the promised information value down to what knowing the world could add. It has no tuned constant. Its margin on climb is thin (87 ± 4, pass mark 85) and a wrong prior hurts it.

Limits. The first Gaussian parameter ranges were replaced after seeing the optimum only. The tie rule in `judge.py`, variance scales 8 and 16 and one more shape were added after seeing scores. All tables but the last were rerun with the
saved code (jobs 46731 to 46737). Episodes have 3 to 7 steps. Nothing here learns features or a value function.
