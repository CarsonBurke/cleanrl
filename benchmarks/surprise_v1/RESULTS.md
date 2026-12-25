# Surprise v1: results

Jobs: 46177 (record, 8M steps, 2m20s), 46178 (measure.py; stopped with the ordinary+rolling k = 256 and 1024 entries missing), 46184 (stretch.py).

## Verdicts by the rules in CRITERIA.md
- Q1 useful: fails at every k. At k = 1024 the hindsight 99% error is 247 per step; the rule needed below 0.13.
- Q1 dry-up: fails, but the test was empty. Its thresholds (1, 3, 10) sit below the learner's median error, so the high rates were forced.
- Q2: 99% covered at k = 16 and 64, 90% at 256, 60% at 1024. Not to be relied on, see below.

## What an independent review found, accepted
- `early` included the first 50 episodes of the life told to practise pitch rate. The "ordinary" data was not ordinary.
- Predicting r + gamma V(s') with V(s) alone leaves std 35 (ordinary) and 21 (rolling), better than 1024 one-step features. Most of the error was
  failure to represent V, not a limit of k-feature classes.
- The k = 16 band is wider than the range of possible values, so its coverage means nothing. The later drop comes from the band narrowing.
- Coverage is two-sided. Optimism needs the upper bound compared with the alternatives.

## Stretch averaging (stretch.py)
Features trained on both kinds of data and on the target itself, held-out episodes, 99% quantile of the error in reward per step:

| k | running, 1 step | running, 999 steps | rolling, 1 step | rolling, 999 steps | price |
|---|---|---|---|---|---|
| 16 | 167 | 43 | 297 | 76 | 1,855 |
| 64 | 140 | 14.0 | 155 | 5.9 | 652 |
| 256 | 133 | 10.7 | 73 | 4.5 | 985 |

Averaging removes about nine tenths of the error or more at k >= 64. The price still misses the preset limit of 12 by 50 times or more, because the worst-case count
multiplies the error by 1 + sqrt(32 k). One seed, one saved policy, and V is a fitted yardstick.

## Practising a winding direction with the fast PPO trainer
`ppo_continuous_action_sepclip_wind_v1.py`, jobs 46185 to 46192, 8M steps, seed 1, about 97 s each. Learning reward is pay + coef * pitch rate for the first 4M
steps, then pay alone. Reference `sepclip_base_v5`: 7,840. Last-20 true return and net turns per episode:

| coef | return | turns | | coef | return | turns |
|---|---|---|---|---|---|---|
| +0.3 | 6,813 | 0 | | -0.3 | 8,790 | 0 |
| +1 | 2,151 | 1 | | -1 | 8,395 | 0 |
| +5 | 2,611 | 38 | | -5 | 8,227 | -1 |
| +25 | 1,427 | 29 | | -25 | 3,226 | -1 |

- Forward rolling is learned at +5 and +25 and stays slow: 25 to 38 turns and at most 2.6k after 8M steps. The TD7 runs had that many turns at 100k steps and 120 or
  more at 300k. Whether a direction pays depends on the learner, not only on the body.
- After practice ends, the runs at +1, +5 and +25 do not get back to running in 4M steps of pure pay. A failed attempt cost the rest of the life.
- Backward rolling is not learned at any strength here, nor in the TD7 logs.
- Differences of a few hundred from the reference are within what one seed can show.

## Does early progress predict a later win? (existing selves logs)
117 practised directions in 15 runs of at least 500k steps, only 2 later winners, both forward rolls. At 200k steps neither pay nor its recent gain
separates them (AUC 0.34 and 0.47). At 300k the gain over the last 100k steps does (0.99). Two winners is too few to rely on.

## Cost of learning to roll (three selves runs told to practise it)
The best rolling behaviour passes running at 335k to 347k steps after a cumulative shortfall of 1.1M to 1.8M reward; practising pitch rate alone, 354k to
396k steps and 2.3M to 2.5M.
