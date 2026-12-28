# An act worth taking for what it shows, and a skill that dies without it

Body and exact solution by Astra; the unstable-rest objection and the threshold by the lead, confirmed by Astra. By hand and by value iteration, not in Lean. Refereed by check-rotation. The agents here are **told the body**; learning it is discussed last.

## The body

Fresh ground (U, V) uniform on the unit disc each turn, U' and V' being the next patch. With act a in [-1, 1] and alignment h(a) = w min(|a|/d, 1):

    pay = -(a + U)^2 - .1 a^2,        seen: U, and z = h(a) U' + sqrt(1 - h(a)^2) V'.

The move acts on this patch and shows the next one, fully only if its size reaches d. Never moving costs .25 a turn. Write k = 1.1 and t = h(last act); the mean of U is then t z.

## The best agent keeps moving

The act goes against the cue. Before z is seen, the most that can be saved with n turns left is

    F_n(t) = E_z max over r in [0, 1] of { 2 t |z| r - k r^2 + F_{n-1}(h(r)) },      F_1(t) = t^2 / (4k).

Each F_j - F_1 rises with t. So on every turn but the last, any size r below d is beaten by d by at least (1 - r^2/d^2)(w^2/(4k) - k d^2), which is positive for small enough d. Then the best size is max(d, t|z|/k), falling to t|z|/k only on the last turn, and the long-run saving is

    w^2/(4k) - k E (d - w|z|/k)_+^2   a turn.

The floor d on the size came out of the return. Nobody put in a trial stage or a bonus.

## The short-sighted agent loses the skill it has

Taking the best act for this turn alone, r = t|z|/k, gives

    log(t'/w) = min(0, log(t/w) + log(w|z|/(kd))),       E log|z| = -log 2 - 1/2.

This is a random walk held below a cap. **If d > (w/k) e^(-1/2) / 2, its drift is negative: t goes to 0 from every start and the whole life's saving is bounded.** The threshold is .2206 at w = .8 and .2757 at w = 1. At the threshold itself the saving a turn still goes to 0. Below it, zero is unstable: this agent stays at rest only if born exactly there, and the smallest nudge frees it.

Saving a turn, as a share of .25 (`bamdp/skill_check.py`; short-sighted agent started with full skill, 400 lives, last half of 20,000 turns):

| w | d | best | short-sighted |
|---|---|---|---|
| .8 | .1 | 58% | 46% |
| .8 | .2 | 56% | 13% |
| .8 | .3 | 51% | 0 |
| .8 | .4 | 42% | 0 |
| 1 | .1 | 91% | 77% |
| 1 | .2 | 89% | 48% |
| 1 | .3 | 85% | 0 |
| 1 | .4 | 78% | 0 |

## What it says, and what it doesn't

- A lack of trying need not be a failure to start. An agent paid only for the present can *lose* a skill it had, for good, though nothing in the body changed.
- Noise at birth doesn't rescue it above the threshold.
- The act is unusual only against what this turn asks for: it is a fixed, sizeable move kept up for ever.
- **w unknown, d known**: the total loss stays bounded, for each w in [.8, 1] at d = .3. Every act but the last shows fully, and a turn's loss is at most (error of w)^2/k.
- Ground that can teach something new every turn, for ever, is assumed.

## Finding out how large an act must be

Now d is unknown as well. The best act sits at a kink, so an error in d costs in proportion to its size. For .8 <= w < 1 **no agent loses less than order log T** on average over a density of d, even if told w and T (`proofs/AstraSaturateLower.md`), and **acting on the posterior means of d and w reaches that order** from any smallest d above zero (`proofs/AstraSaturateMean.md`). Both refereed. The agent is the rule above with E[d | past] and E[w | past] in place of d and w. Nothing in it asks for a trial.

*Why the mean corrects itself* (Astra). Under an honest belief E|d - m| = 2 E (d - m)_+ for m the posterior mean, so only acting too small has to be paid for in the proof. An act that is too small shows less than it should, and the next patch tells: with chance in proportion to the shortfall, one such row rules out at least half of what lies between. An act on a dull cue *is* the mean, so the shortfall that gives itself away is this agent's own.

| Holds for each body | Holds only on average over the prior |
|---|---|
| the best act and the short-sighted collapse | the mean agent's O(log T), and any claim about the Bayes agent |
| the sum of the mean agent's shortfalls (d - m)_+ is O(log T), for w < 1 | overshoots equal shortfalls |
| | the lower bound; for almost every d no agent stays below a positive multiple of log T for ever |

With w unknown too, the prior on w needs E (1 - w)^(-1/2) finite, apart from an atom at w = 1. The lower bound's constant is about .001 per unit of log T: these are rates, not sizes.

*Simulated* (`bamdp/skill_mean.c`; w told, d drawn uniformly on [.05, .35], 80 lives in two batches of 40, posterior on 48 points spread afresh over what is still allowed each turn; total loss against the agent told d, moving never costs .25 a turn):

| | 256 turns | 1,024 | 4,096 |
|---|---|---|---|
| w = .8, posterior mean | .54 | .69 | .81 |
| w = .8, smallest d still allowed | 1.25 | 1.45 | 1.63 |
| w = .9, posterior mean | .45 | .53 | .62 |
| w = .9, smallest d still allowed | 1.21 | 1.31 | 1.44 |

Standard errors at the end are .04 to .16 a batch. The favourable end of what is allowed costs about twice as much as the plain mean, so no optimism is needed here. The mean showed no lasting lean to either side.

With both numbers unknown only the ends rule has been simulated (`bamdp/skill_ends.c`, 300 lives, 65,536 turns): 1.1 at (w, d) = (.8, .3), 33 at (.9, .32) and 49 at (.95, .35), growing by a steady amount a doubling. Starting from .05 in place of .28 costs four units more at (.9, .32). At w = 1 it keeps growing like a power of T, since support alone doesn't use that z = U exactly there.

**What is still assumed known**: the shape min(|a|/d, 1), the disc, the cost, and that the best acts themselves keep showing what is unknown. The last is why no trial is needed for d. It is the assumption that a poor habit breaks.

## A kept skill that doesn't fade: w = 1 (Neon, repaired by the referee)

The log T above is for w < 1. If w = 1 is known and only d is unknown, 0 < b <= d < 1/(2k) with b the known lower end, the rule that acts at its lower end for d has bounded total loss for each such d, for any life; the bound depends on b. Each turn that acts below d has a fixed chance to at least halve the gap, and such turns keep coming. `proofs/AstraSaturateLower.md` and `AstraSaturateMean.md` already had constant order at w = 1. The passage is gradual: for w < 1 the loss is about C + c (1 - w) log T, with c measured at .58 to .74 for w from .8 to .99. With d = .3, a start at .02 and 3,000 lives: .565 at every length from 256 to 16,384 turns for w = 1, against 1.26 to 1.75 for w = .8.
