# How much an agent should vary its acts, from its own memory

Status: proved for the models stated, and independently refereed with the repairs included. Numbers: `bamdp/vary_check.py` (linear reading, small steps, one direction for the settled case); `bamdp/vary_ref_honest.py` and `bamdp/vary_ref_settled.py` are the referee's runs for the honest reading.

## The question

An agent that always takes the act its memory thinks best learns little about the acts next to it. How far should it depart from that act, and when should it stop? Nothing here is added to the pay. The answer comes from the summed pay of one life.

## The model

The best act z moves a little each turn, by independent steps with covariance W, because the rest of the agent is still learning. Pay falls short of the best by ½(a−z)ᵀK(a−z). The memory holds z as a Gaussian with mean m and covariance P. The act is a = m + x, where x may depend on everything read so far. The turn then gives one reading

    y = xᵀK(z − m) + noise of variance s².

So a departure of zero teaches nothing. This is the usual second-order expansion with the level of pay removed and the square of the memory's own error dropped from the reading. K, W and s are known.

Measure acts in units where K is the identity (x → K^½ x). The expected shortfall in a turn is ½(tr P + |x|²), exactly, for every way of acting. A reading adds xxᵀ/s² to the inverse of P.

## A lower bound for every way of acting

After the reading let P become P⁺, and next turn P' = P⁺ + W. Then |x|² = s² tr(P⁺⁻¹ − P⁻¹) exactly. Departures are paid for in precision, one for one. Turns are numbered 0 to T−1 and P is the memory before that turn's reading. The bounds drop tr P₀ and s² tr P_{T−1}⁻¹, both nonnegative. P₀ must be positive definite; W may be singular and need not commute with P.

**Moving target.** Since P⁺⁻¹ = (P' − W)⁻¹ ⪰ P'⁻¹ + P'⁻¹WP'⁻¹, summing over T turns telescopes to

    sum of (tr P + |x|²)  ≥  sum over turns 1..T−1 of [ tr P + s² tr(W P⁻²) ]  −  s² tr P₀⁻¹.

Each bracket is at least (3/2) Σᵢ (2 s² wᵢ)^⅓, with wᵢ the eigenvalues of W. (Pair the eigenvalues, largest with largest, then minimise each term.) The minimum has pᵢ³ = 2 s² wᵢ, and there the departures have variance pᵢ/2.

**Settled target (W = 0).** P never grows, so per direction the sum is at least T p + s²/p − s²/p₀ ≥ 2 s √T − s²/p₀. In d directions the sum is at least 2ds√T − s² tr P₀⁻¹, for any P₀. It says little for directions already known better than s/√T. In one direction the bound is approached by departing hard at the start until p = s/√T, then not at all. In d directions that takes d bursts along different directions, one a turn; waiting adds about p₀d²/2 for equal variances p₀. Such a burst is large, about s√T in squared size, and may leave the region where the expansion is valid.

## Acting on a draw from memory

Let x be a draw with covariance cP: the act that one draw from the memory would call best, with its spread scaled by √c. For small steps, meaning w well below s and p below s in units of pay:

| | best c | shortfall at the best c | shortfall at c = 1 |
|---|---|---|---|
| moving target | 1/2 | the lower bound | 1.06 × the bound |
| settled target | 1 | 1.41 × the bound | 1.41 × the bound |

For the moving target the steady state is P³ = s²W/c, so the cost is proportional to (1+c)/c^⅓. For the settled target p falls as s/√(2ct), so the cost is proportional to (1+c)/√c.

So in this linear model and at small steps, a plain draw from the memory, c = 1, is within 6% of the best possible for a steadily moving target, and within 42% for a settled one. At w = 0.1 s the 6% becomes 23%. Each direction settles in about s²/(3c pᵢ²) turns, so slowly moving directions take longest. No setting depends on the length of the life. In both cases the spread of the acts levels itself: it shrinks as 1/√t in variance when the target rests, and stays at the level the movement calls for when it doesn't.

## Holding a draw

Suppose one noisy reading covers L turns, and a change of weights shifts pay by the same slope g on each. A draw held for all L turns moves the reading by L g x. Fresh draws each turn move it by g times a sum of L independent terms. The information about g is L² x²/s² against L x²/s², for the same pay lost. So draws belong in the weights and should last at least as long as one reading covers. This assumes the slope is shared. With slopes g_t the ratio is (Σg_t)²/Σg_t², anywhere from 0 to L, so a slope that changes sign can lose everything. If pay can be read turn by turn with independent noise, the advantage goes. Holding also tries only one direction every L turns.

## With the honest reading

Now let the turn give the pay itself, y = level − ½|a−z|² + Gaussian noise of variance s² (K = I), with the level known or not. (Referee's result.) For any rule that uses the past, the expected sum of |a−z|² is at least

- settled target: √(2d²s²T + s⁴(tr P₀⁻¹)²) − s² tr P₀⁻¹, about √2 · d s √T;
- moving target: (T−1) Σᵢ (s²wᵢ)^⅓ − ⅓ s² tr P₀⁻¹.

*Proof.* The slope of the reading in z is a − z, so a turn's information about z has trace |a−z|²/s²: twice that turn's shortfall over s², counting the squared error and the mean's own movement together. Let R_t = E(a−z)(a−z)ᵀ. The Bayesian Cramér–Rao recursion C' = (C⁻¹ + R_t/s²)⁻¹ + W from C₀ = P₀ gives R_t ⪰ C_t. Settled: tr C ≥ d²/tr C⁻¹, and tr C⁻¹ grows by tr R_t/s² a turn. Moving: telescoping bounds Σ tr R_t below by Σ tr C_t and by s² Σ tr(W C_t⁻²) − s² tr P₀⁻¹; take 2/3 of the first and 1/3 of the second. An unknown level only lowers the information. ∎

These are 0.71 and 0.53 of the linear model's floors, and the linear floors can indeed be beaten: a memory that keeps the true lopsided posterior reached 0.76 of the moving one. Against the honest floors, a plain draw with the Gaussian memory costs a factor of about 2, moving or settled, at small steps and up to end terms. That joins a proved floor to a small-step cost formula.

A Gaussian memory that ignores the squared error can run away when the level is known: 4 of 20,000 settled lives did from p₀ = s, none from p₀ ≤ 0.3 s. If the level changes from place to place with variance v, s² becomes roughly s² + v.

## When the level of pay drifts too

(Astra's proof, independently refereed: `proofs/AstraLevelPrice.md`.) Let the hidden level take an independent step of variance r² each turn. Then the linear model's floors are exact again for the honest reading, to leading order, with s² replaced by v = s² + r²/4: twice the shortfall sums to 2d√(vT) for a settled target in a long life, and to (3/2) Σᵢ (2 v wᵢ)^⅓ a turn for a slowly moving one. The advantage a known level gave is gone.

Departures must now alternate to be read well, because the drift hides whatever changes slowly. Costs against the moving floor, one direction, by simulation (ρ is 0 for a fixed level and 1 when drift is all the noise):

| Departure | ρ = 0.1 | ρ = 0.5 | ρ = 1 |
|---|---|---|---|
| fresh draw each turn | 1.10 | 1.22 | 1.33 |
| one draw, sign flipped each turn for 10 turns | 1.08 | 1.10 | 1.10 |
| one draw held for 10 turns | 1.45 | 2.33 | 2.86 |

This is the opposite of "Holding a draw" above. Holding helps when one reading lumps many turns together. It hurts when each turn is read and the level drifts. The memory must track the level along with the target; one that takes the level as constant failed badly.

## When the agent reads slopes instead of pay

(Astra's proof, independently refereed: `proofs/AstraScaleDraw.md`; check: `bamdp/draw_check.py`.) Everything above is for an agent that learns from pay. Suppose instead it reads the slope of Q at the act it took, and that slope is read equally well at every act. Then departing teaches the actor nothing. With a known bend and best acts inside the limits, acting on a fresh draw costs exactly twice what acting on the mean does. At the limits it can cost far more.

So the actor's own stored spread is not a reason to vary its acts. Any reason has to come from whatever produces the slope. That the spread should follow how poorly the body and value fits read the slope is a conjecture here, not a result.

## When nothing is random

(Astra's proof, independently refereed: `proofs/AstraLessonOfAct.md`, `bamdp/BamdpAstraLesson.lean`.) In a body without chance the same place and act give the same landing, so there is no fresh noise s to put into the sizes above. Its place is taken by what the agent still doesn't know about the landing of its usual act at this place. Along one line of departures, with variance s² of that landing and v of the slope, bend k, and A what the slope tells about later acts less what the usual act would have told already, the best squared size is

    0 if A ≤ k s²,   otherwise ( s √(A/k) − s² ) / v.

An exact repeat teaches nothing. As s goes to 0 the size goes to 0 while the lesson stays: tiny departures teach for free, down to the precision of the fit. If ordinary later rows teach the same slope, the size falls fast: from 30.6 to 8.1 when each of 1,000 later turns adds a tenth of a unit of precision, and to 0 when each adds a whole unit.

To use this an agent needs an honest joint belief about landings at acts it hasn't taken and about its own later acts. We don't have that yet.

## Does the agent's belief know where it is wrong?

A Gaussian memory was put over the last-layer features of the learnt body in the first neural HalfCheetah runs (A and B of `ONE_LIFE_BOUNDED_LOSS.md`), and scored on the next 1,000 rows, which it hadn't seen (`bamdp/hc_belief_knows.py`, `bamdp/hc_belief_levels.py`).

- **It knows where.** The rank correlation of its uncertainty with the squared miss is .80 to .90 at all eight checkpoints. Some of that may only be fast motion being harder to forecast; this wasn't separated.
- **By itself it doesn't know how much.** With its sizes set by the evidence of the rows it was trained on, the squared misses were 2 to 170 times what it expected upright and 13 to 680 times on the back. The features were fitted to the same rows, so the rows look better known than they are.
- **Its own misses, taken before learning, put that right.** Two numbers per output (a floor and a scale on the uncertainty) were set by likelihood on the misses after one checkpoint and used unchanged after the next:

| squared miss over expected, upright / back | set by the rows it trained on | set by earlier misses |
|---|---|---|
| A, episodes 6, 11, 16 | 6.7/34, 3.4/10, 1.5/26 | .79/1.7, .74/1.1, 1.1/2.9 |
| B, episodes 6, 11, 16 | 42/276, 14/43, 7.0/35 | 1.2/3.6, 1.4/2.0, .77/1.3 |

It also had the best log score in all six cases, against both the first belief and one that expects past misses everywhere. This covers acts the agent issued, at places its rule reached. It says nothing yet about acts far from those, or about the value.

## What this doesn't show

- It is local. It prices the slope next to the present rule, and says nothing about a distant better rule.
- Places don't change with the acts here.
- A bounded factor in W or s costs a bounded factor: at c = 1, a factor of 4 either way costs at most about 1.6 times. Zero against nonzero does not. A memory that thinks W = 0 when the target moves stops departing, and its shortfall grows without limit. One that thinks W > 0 when the target rests pays a fixed amount every turn. Too small a P₀ on a resting target can waste most of a short life.
- The noise is fresh each turn. When what hides the answer is itself a fixed function of the act, one size of departure can't separate the two.
