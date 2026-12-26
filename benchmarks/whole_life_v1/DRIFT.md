# Does the state drift back to birth, and can its errors say how fast?

`BamdpReturn`: the exact filter for a thing that moves goes back between writes to the claims and the doubt it was born with, each direction at its own pace. On the recorded life fading old rows was needed for worth to be read (`principle_writes.py life`). Here the filter's own form is set beside it. Nothing is trained and nobody acts. Two paces are used, one for what differs between places and one for the pay per act left, only to see whether paces differ; that is a measurement, not a form of the learner.

Setup: `runs/..control_301`, 500 episodes, the 256 fixed random keys of `principle_writes.py`, key of a row `[k - k', 1]`, no discount, noise on the claims, claims born at 0 with doubt 1, one drift for each episode. Read: pay to the end of the episode from its first 700 steps, foretold from the state at its start. The paces the errors would choose: highest chance of all pay seen up to 200k steps, foretold episode by episode, size of the noise fitted.

## Forecast (before the run, 25 December, 18:05)
- Best pair at 200-500k: pay per act half-life 3, places 30 or longer. Unexplained share .8 to 1 times that of fading rows (.011).
- 26-100k: better than fading rows (.160) by a tenth.
- One pace for both: worse than the best pair by a tenth or more.
- The pair chosen by the errors up to 200k is within 1.1 times of the best at 200-500k. Chance .6.
- No drift at all: as bad as counting all rows (.739), by construction.

## Result (job 47702, 48 s)
Unexplained share at 26-100k / 100-200k / 200-500k; paces written places, per act left:

| | |
|---|---|
| steps left x pay of the episode before | .226 / .184 / .059 |
| old rows fade, half-life 3 | .160 / .112 / **.011** |
| all rows counted | 1.718 / 1.461 / .739 |
| back to birth 3, 3 | .429 / .557 / .520 |
| back to birth 30, 30 | .249 / .202 / .028 |
| back to birth 100, 100 (chosen by the errors to 200k) | .242 / .199 / .022 |
| back to birth never, 100 | .230 / .163 / .022 |

- **Forecast mostly wrong.** Drift towards birth is worse than fading rows everywhere, twice as bad at the end, and the pay per act wants the slow pace, not the fast. The claims are pulled to 0 a little in each episode, which is no small thing for a pay per act that stands far from 0.
- **Right:** the pair the errors choose is as good as the best of the grid. But that pair lies at the edge of the grid.
- That *something* drifts is plain: paces without any drift of the places are less likely by 47,000 nats to 200k, without drift of the pay per act by over 500,000.
- Fading rows foretells the rest of the episode better and is yet less likely on the pay seen; the first reads one long claim from the episode's start, the second all of them.

## Second run: does only the doubt grow, or do the claims go back too?
Same, but the claims stay where they are between episodes and only the doubt grows, by `1 - pace^2` (a random walk). Paces 10, 30, 100, 300, 1000 each.
**Forecast:** as good as fading rows at 200-500k (.011 to .014) with some pair, and more likely than any drift towards birth. If so, forgetting on this life doesn't bring back hope by itself, only doubt.

### Result (job 47709, 29 s; paces 10 to 1000 for both)
.234 to .258 / .190 to .206 / .022, the same for every pace of the pay per act. Forecast wrong again, but the grid was: the record of one episode fixes the pay per act so well that even a pace of 1000 lets the state forget it in one episode, and the errors prefer the slowest pace offered.

## Third run: slower paces for the pay per act, 1e3 to 1e8; places 100 and 300
**Forecast:** best between 1e5 and 1e7, .010 to .013 at 200-500k; the pace the errors choose up to 200k is within 1.2 times of the best.

**Not run** (job 47718 cancelled while waiting): it stood in the way of `principle_writes.py reread`, which asks whether anything has to be forgotten at all once old links are read with today's acts. So it stays open whether doubt growing at a slower pace would match fading rows.
