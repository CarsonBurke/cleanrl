# What the small Bayes-adaptive problems showed

One training seed per learned agent; errors below are over evaluation lives only.

## Separate rewards, life of 40 (world.py)
All 8 rewards unknown. The optimum is above about 47.6 and below about 48.9 (independent review, simulation bounds).

| Agent | Return | Numbers stored |
|---|---|---|
| Learned KDA, value split into rate + relative (`relative.py`) | 47.52 | 16 |
| Learned reference on the exact belief (`reference.py`) | 47.46 | 72 |
| Optimism on the exact belief, nothing trained (`optimism.py`, best of 8 settings) | 47.12 | 16 |
| Exact means, uncertainty ignored | 45.65 | 8 |
| Learned KDAs with 8 numbers | 44.3 to 46.0 | 8 |

With one unknown reward, both the 16-number KDA and tuned optimism are within about 0.1 of the exact optimum.
The split removed the dithering at 16 numbers. It also changed the head, batch and loss weights, so the cause is not isolated.

## Overlapping features, life of 24 (overlap.py), gain over ignoring uncertainty
| Memory | Numbers | Gain |
|---|---|---|
| Aligned write (erase along k, write along P k), 8 keys: exact posterior | 44 | +0.13 |
| Optimism on the exact belief, best setting | 44 | +0.06 |
| Aligned write, 4 keys | 14 | -0.37 |
| Standard KDA 8x2 / 4x4 | 16 | -0.46 / -0.55 |
| Learned write direction 4x4 | 16 | -0.45 |
| Aligned write, 2 keys | 5 | -5.99 |

Exploration is worth little in this world, so it ranks memories by how well they keep means, not by how well they explore.

## One life, no given prior (one_life.py)
32 skills with hidden spread, mean and noise; 500 steps; nothing trained. Reward per step, optimism strength C tuned on the same worlds.

| Belief about untried skills | Best C | Reward |
|---|---|---|
| Told the true prior | 2 | 1.64 |
| Inferred from its own life | 2 | 1.46 |
| Assumed spread 4 | 1 | 1.41 |
| Assumed spread 1 | 3 | 1.37 |
| Inferred, no optimism | - | 0.52 |

## Valuing a plan instead of adding optimism (probe.py)
One life, prior inferred, 16 skills, 2,000 worlds, nothing trained. `plan` scores each action by the best "do it m times, then settle"
over the steps left. Reward per step minus `plan` (paired errors 0.003 to 0.015; `plan` itself in the last column):

| World, life | No exploration | Optimism, C=2 (best of 4) | Thompson | Information-directed | plan, variances only | plan |
|---|---|---|---|---|---|---|
| separate, 50 | -0.44 | +0.00 | -0.27 | -0.10 | -0.03 | 1.110 |
| separate, 500 | -0.92 | +0.01 | -0.09 | -0.02 | -0.05 | 1.660 |
| overlap, 50 | -0.45 | +0.02 | -0.25 | -0.05 | -0.15 | 1.230 |
| overlap, 500 | -0.69 | +0.01 | -0.07 | -0.01 | -0.18 | 1.552 |
| probe, 50 | -0.50 | -0.08 | -0.32 | -0.05 | -0.06 | 1.382 |
| probe, 500 | -0.70 | -0.02 | -0.08 | -0.01 | -0.11 | 1.638 |

- `plan` ties tuned optimism where every action reveals its own pay, and beats it where some actions only inform. The gain is small at 500 steps.
- C=2 was best or tied at both life lengths here, so the earlier claim that the right strength depends on life length has weak support.
- Dropping covariances is expensive once features are shared.
- The first version did not let optimism choose the probe for its pay and overstated the gain (0.13 and 0.06 instead of 0.08 and 0.02).
- `belief/bamdp/BamdpReplan.lean` proves that replanning earns at least every plan in the family and at most the Bayes optimum. It assumes
  exact plan values and an exact posterior; the inferred-prior runs use a Gaussian summary of a mixture and quadrature, so it does not cover them.

### Independent review, and the fix
- **Failure found:** if several probes must be combined before any helps (`sum` world), `plan` earns 0.000 at both life lengths. Best possible is 0.204.
- **Fix (`aim`):** also consider up to 12 steps chosen to separate one challenger from the current best. It earns 0.127 and 0.195, equal to
  information-directed sampling, and stays within 0.011 of `plan` in the 12 other conditions.
- **Distance from the optimum** (reviewer, known prior): at least 99.7% on two arms by exact dynamic programming; at least about 97% on 16 separate arms, life 50, against an upper bound.
- **The claimed value is far too low** (0.29 claimed, 1.20 earned), so it should not be used as a critic target.
- Trying an action for m steps instead of one adds 0.009 to 0.019 at life 500 and nothing clear at 50. Both forms resemble known knowledge-gradient rules.

## Withdrawn
- "47.4 is close to the ceiling" and "learning was needed for good exploration here": untrained optimism gets most of the gain.
- "Bellman training beats return training": different budgets, one seed, untuned.
- The first test of the separate write direction used perpendicular features, where a standard KDA write is already right.

## The frozen rule against the exact Bayes optimum (`frozen_ratio.py`, jobs 46360, 46361, 46364 to 46368)
Loss of the rule of `BamdpFrozen.lean` divided by the loss of the exact Bayes optimum, both against being told the world, averaged over worlds from a right prior.
The critic is exact. "Theory" is the bonus scale of `kda_rate` (any world) or `kda_rate_mean` (mean over the prior) in the limit ℓ = 0. Nothing is tuned.
World A: a cart with 2 features and unknown pull, both weights unknown. World B: the pull is known and one weight is not.

| world, steps per episode | episodes | no bonus | theory, any world | theory, mean |
|---|---|---|---|---|
| B, 3 | 3 / 10 / 30 / 100 / 300 | 2.16 / 4.35 / 8.86 / 19.8 / 42.8 | 1.59 / 1.25 / 1.23 / 1.33 / 1.55 | 1.52 / 1.30 / 1.25 / 1.38 / 1.48 |
| B, 10 | 3 / 10 / 30 / 100 | 3.90 / 8.40 / 17.4 / 40.7 | 2.84 / 2.19 / 2.10 / 2.50 | 2.78 / 2.03 / 1.64 / 1.46 |
| A, 3 | 2 / 4 / 8 / 12 | 1.68 / 2.57 / 3.84 / 4.80 | 1.73 / 1.58 / 1.43 / 1.35 | 1.70 / 1.50 / 1.34 / 1.26 |
| A, 6 | 1 / 2 / 4 / 6 | 1.56 / 2.39 / 3.58 / 4.46 | 2.94 / 2.62 / 2.28 / 2.09 | 2.94 / 2.51 / 2.08 / 1.83 |
| A, 12 | 1 / 2 / 3 | 2.30 / 3.44 / 4.29 | 4.54 / 4.11 / 3.67 | 4.54 / 3.76 / 3.27 |

- The loss stays within a factor of 1.2 to 1.6 of Bayes for 3-step episodes while the rule without a bonus drifts away in proportion to the number of episodes.
- Longer episodes and shorter lives are worse, and in a life of one episode the bonus only costs. The likely reason is that a frozen memory cannot use what it learns
  before the episode ends. The next section tests this and finds it true.
- One or two unknown weights, two actions, a right prior, at most 300 episodes. The ratio is a mean over the prior, not a worst case. Nothing here says how it
  grows with the number of features. The proved bound is far above all of these losses.

## Taking up the live memory inside an episode (`refreeze_ratio.py`, jobs 46381 to 46397)
Same worlds and same measure. The rule plans again when log det P has fallen by r since it last did. Bonus scale of the theory, not tuned.

| world, steps per episode, episodes | frozen | r = 0.5 | every step | greedy, every step |
|---|---|---|---|---|
| A, 12, 1 / 2 / 3 | 4.54 / 3.76 / 3.27 | 1.29 / 1.37 / 1.35 | 1.17 / 1.24 / 1.20 | 2.30 / 3.45 / 4.29 |
| A, 6, 1 / 2 / 6 | 2.94 / 2.50 / 1.84 | 1.13 / 1.12 / 1.15 | 1.02 / 1.03 / 1.08 | 1.57 / 2.39 / 4.46 |
| B, 10, 3 / 10 / 100 | 2.79 / 2.03 / 1.46 | 1.17 / 1.21 / 1.35 | 1.09 / 1.12 / 1.38 | 3.88 / 8.36 / 40.5 |
| B, 3, 300 | 1.49 | 1.51 | 1.62 | 42.6 |

- Freezing was the cause in long episodes. With many episodes it hardly matters, and the 1.3 to 1.6 that is left comes from the form or size of the bonus.
- Setting the bonus for what is left of the life helps in lives of one episode (4 of 5 cases reach 1.00 to 1.02 there when planning at every step) and little otherwise.
- The size of the bonus matters: a quarter of the theory's costs 5 to 6 times the optimum in the last row, four times costs about 2.
- With 1 to 4 unknown weights the ratio at r = 0.5 did not grow (1.10 to 1.21 in the runs of 4 and 8 steps). Weak evidence: lives of 8 steps, and with 4 weights greedy is already within 3% of the optimum.
- Right prior, exact critic, tiny worlds, mean over worlds.

## Exploration that takes many steps, small grids and random worlds (`multistep.py`, `bonus.py`, `bonus_exact.py` job 46440, `leaf_exact.py`)
Episodes of 10 steps with an exact posterior over a short list of worlds. Percent of the exact Bayes optimum, episodes of life 5 / 20:

| rule, planning at every step | hidden goal | goal with a sign | sign and an irrelevant cell |
|---|---|---|---|
| no bonus | 88 / 97 | 85 / 97 | 91 / 98 |
| bonus priced by regret (`weighted`) | 91 / 98 | 100 / 100 | 100 / 100 |
| bonus for any disagreement, smallest size | 99 / 100 | 100 / 100 | 100 / 98 |
| the same, 10 and 40 times larger | 96 to 99 / 98 to 100 | 100 / 100 | 88 / 98 |
| one posterior draw per episode | 62 / 91 | 61 / 90 | 65 / 92 |

- These grids do not rank bonuses. In the sign world every bonus gets the same return. In the hidden-goal world the order depends on how ties between equally
  short routes are broken. What holds up: large disagreement bonuses are distracted by the irrelevant cell (0.48 lost over 5 episodes, under both action orders
  in a separate audit), and planning at every step without a bonus loses up to 15% over 5 episodes.
- The regret-priced bonus gives the same return at 0.1, 1 and 10 times its size in the grids. That shows the grids cannot test its size, not that the size is
  right. In 64 random MDPs all the rules that plan at every step are within 1.5% of each other, no bonus included, so those worlds do not test exploration.
- `multistep.py` seemed to show that behaviours meant only for gathering evidence are needed to find the sign (3.84 against 3.42 over 5 episodes). That came
  from the order of the actions. With "down" tried first an equally short route passes the sign, and careful valuation without them also gets 3.86 (job 46445).
- Planning one episode ahead and pricing the belief left over (`leaf_exact.py`, no sampling): 98.2 to 100% of the optimum in the grids. When two probes in
  different episodes are needed before either looks useful, it can fall to 58%, below the 76% of a plan that never probes. Such a price is not safe in general.
- Limits: the posterior and the list of worlds are given, and lives are at most 200 episodes. The figures of 100% are 99.9% to 100.3% as computed: the
  simulated lives use a fixed set of goals, which can land just above the optimum averaged over goals.
- Use `benchmarks/bamdp_toys_v1/` to compare exploration rules. These grids are kept as a record.

## How many times the Bayes optimum a rule can lose (`ratio_small.c`, `ratio_long.c`, `ratio_search.py`, `ratio_table.py`, `ratio_probe.py`)
Exact dynamic programs, loss against knowing the world. The worlds behind the table are in `ratio_worlds.txt`, with their arguments. "Drawing": chance
proportional to 1 / (predicted loss), `share` in the output. "Lookahead" (`look`): one exact step over the value of that rule. "Combined" (`agent`):
replanning over the bonus rules, "try then settle" and the drawing rule.

One known and one N(0, 1) behaviour, noise 1:

| N | drawing | lookahead | combined | capped bonus | log bonus | greedy |
|---|---|---|---|---|---|---|
| 10 | 1.65 | 1.00 | 1.00 | 1.35 | 1.93 | 1.13 |
| 30 | 1.68 | 1.00 | 1.00 | 1.35 | 2.30 | 1.64 |
| 100 | 1.70 | 1.00 | 1.01 | 1.40 | 2.64 | 3.15 |
| 200 | 1.71 | 1.00 | 1.02 | 1.45 | 2.78 | 4.87 |

Worst world found, by family (357, 330, 380 and 176 random or climbed worlds):

| rule | one unknown | two unknown | probes, N up to 60 | probes, N up to 1e7 |
|---|---|---|---|---|
| combined | 1.13 | 1.09 | 1.45 | not run |
| lookahead | 1.40 | 1.48 | 1.79 | not run |
| drawing | 2.00 | 2.00 | 3.65 | 4.30 |
| capped bonus | 1,164 | 271 | 16.4 | 23.8 |
| log bonus | 488 | 41 | 16.4 | 20.1 |
| greedy | 68 | 78 | 16.7 | 177 |

- The drawing rule stays below its proved bound, the number of behaviours: 2, 2, 4 and 5 in the worst worlds. It is not the best rule on an ordinary prior.
- Warning: do not integrate over the next outcome with a fixed set of nodes. With 15 nodes a try that tells much more than the prior gave a ratio of 18.7 where
  the truth is 1.25. The programs now use an even grid over the resulting belief, with the tails lumped. The worst worlds of the combined, lookahead, drawing and capped rules for N up to 60, and of
  the drawing, greedy and price rules for long N, were run again at half the step: the same to the digits shown. Older logs, before this change, were left out.
- In `ratio_long.c` bets are taken in blocks of 1% of the time so far, so its figures are close rather than exact.
- The worst cases come from a search, so they are lower bounds on the worst ratio.

Episodes (`ratio_probe.py`, the example of `BamdpLocal.lean`): a safe action or a probe that shows the world, then a bet, eps = 1 / (4 N).

| N | drawing a target and following its plan | best agent that never probes | one world drawn per episode |
|---|---|---|---|
| 10 | 3.05 | 4.61 | 4.94 |
| 100 | 3.98 | 48.7 | 49.9 |
| 1,000 | 4.00 | 496 | 500 |

Drawing each action by 1 / (its own predicted loss) never probes either, so it is in the middle column's class. When the bet may react to a probe in the same episode the picture
is the same: at N = 4, `ratio_episodes.solve` gives 2.16 for the target rule, 3.91 for drawing each action, 3.56 for greedy.

Random and climbed two-step worlds with three possible worlds each (`ratio_episodes.py`, jobs 46509 to 46516, 0.1 to 18 million worlds per run, worst cases in `ratio_episodes.json`):

| rule | N = 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| target | 6.0 | 6.0 | 6.0 | 6.8 |
| each action by 1 / (its own predicted loss) | 2e6 | 2e6 | 2e6 | 3e4 |
| greedy | 1.0 | 2.0 | 3.0 | 3.8 |

- There are 6 targets and a plan can visit 3, so the proved bound is 18. One posterior draw per episode has no bound here: the optimum can be close to 0 while it is not.
- The large numbers for the second rule show where the search or the clipping of chances at 1e-6 stopped. They are not limits of the rule.

The target rule with a plan that is not the one with the least price (`ratio_inexact.py`, worst worlds in `ratio_inexact.json`, same family of worlds):

| plan for the target | N = 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| least price (table above) | 6.0 | 6.0 | 6.0 | 6.8 |
| worst within a factor 2, picked anew each episode | 12.0 | 13.9 | not run | 11.5 |
| worst within a factor 4 | 24.0 | 23.9 | not run | 10.9 |
| average loss / average chance of a visit | not run | 6.0 | 7.7 | 6.7 |

- N = 4 had about 80,000 worlds per run against 3 million at N = 2, so its figures are weak. 13.9 is above 2 * 6.0: whether factors multiply over episodes is not settled.
- The average rule looks harmless here. It is not in the example of `ratio_average.py`, with L + 62 targets, plans that visit at most two, and moves that are unknown. Loss / loss of a simple agent, many episodes
  (3,000 and 1,500 runs): L = 40: 492, L = 160: 3,042. The proved bound for the rule that averages the quotients is 204 and 444, and that rule loses 103 and 232.

Targets whose least expected quotient is infinite (`ratio_exact.py`, job 46614, 12 two-step worlds in `ratio_exact_worlds/`). Any plan is a best one for such a target. The worlds were
searched to be bad for the first row, each at its own N from 94 to 9,088, so the other rows are favoured and their worst cases are unknown:

| the rule for them | largest ratio | mean ratio |
|---|---|---|
| give them the worst plan | 13.5 | 10.1 |
| give them the cheapest plan | 11.0 | 9.0 |
| leave them out of the draw, as `BamdpTarget` now does | 11.0 | 7.3 |

- Leaving them out is best or level in 11 of the 12. In the other the cheapest plan gives 1.13, leaving out 1.50, the worst plan 4.50.
- Two more examples had too many beliefs to run and two files held no example.

## Which shape of bonus stays close to Bayes as the life gets longer (`bonus_form.py`, `bonus_plan.py`, jobs 46441 to 46448, 46517 to 46519)
World B, one unknown weight, prior N(0, 1), loss / loss of the exact Bayes optimum. `u` = steps left / H, `x` = φᵀPφ / v. "Next-value sd": c √(2 log(1 + u) x) times the sd of pay + V(next).
"Lai": log(1 + u x) in place of log(1 + u). "Whole plan": the sd of the plan's total value, with the same logarithm.

| steps, episodes | variance, c = 1 | fixed-unit sd, c = .1 | next-value sd, c = 1 | next-value sd, Lai, c = .7 | whole plan, Lai, c = .7 |
|---|---|---|---|---|---|
| 3, 10 | 1.08 | 1.11 | 2.12 | 1.07 | 1.04 |
| 3, 100 | 1.45 | 1.20 | 3.56 | 1.16 | 1.03 |
| 3, 1000 | 1.77 | 1.24 | 4.51 | 1.20 | 1.07 |
| 30, 1 | 1.24 | 4.73 | 1.21 | 1.00 | 1.01 |
| 30, 60 | 1.77 | 24.3 | 2.92 | 1.15 | 1.48 (1.06 at c = 1) |

- The variance bonus drifts away from Bayes as the life gets longer. The Lai forms stay nearly level: at c = .7 with replanning at r = 0.5, 1.18 to 1.22 at 3 steps and 1.05 to 1.14 at 30.
- An sd bonus in fixed units needs a different scale for each episode length. In units of the next value one scale serves all lengths tried.
- One posterior draw per episode is level too, at 1.76 to 1.90 with 3 steps, with nothing to tune.
- c was picked on these same worlds. Smaller c (0.5) rises again at long lives. Right prior, exact critic, one unknown weight; five other tiny worlds, with up to 4 unknown weights, agree for a linearised version.
