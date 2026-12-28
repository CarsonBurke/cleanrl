# An act worth taking for what it shows, and a skill that dies without it

Body and exact solution by Astra; the unstable-rest objection and the threshold by the lead, confirmed by Astra. By hand and by value iteration, not in Lean. The agents here are **told the body**; learning it is discussed last.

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
- **w unknown, d known:** Astra argues the total loss of learning w stays bounded for w in [.8, 1] at d = .3, by the exact intervals of ONE_LIFE_BOUNDED_LOSS.md. Not refereed.
- **d unknown is open**, and is the case that resembles HalfCheetah: how large must an act be before it teaches? The best act sits at a kink there, so an error in d costs in proportion to its size, not to its square. Astra expects a loss growing like log T.
- Ground that can teach something new every turn, for ever, is assumed.
