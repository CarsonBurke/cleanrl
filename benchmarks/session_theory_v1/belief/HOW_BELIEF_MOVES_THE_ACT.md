# The part of the critic's uncertainty that costs anything: how the belief moves the best act

Status: proposal with one checked case. First order in the belief's spread. Under attack; nothing built on it yet.

## Objects

- θ: weights of the model of moves. Belief: mean w, covariance C. Pay is a known function of place, act, next place.
- Q(x,a;θ): value of act a at x in body θ under the best policy for θ. V(x;θ) its maximum.
- g(x,a) = d(next place)/dθ: what a turn at (x,a) shows about θ. With noise v, a turn adds g'g/v to the precision.
- G(x,a) = dQ/dθ. It obeys its own Bellman equation on the lives lived:
  G(x,a) = E[ g' (r_x' + ∇V(x')) + G(x',a') ], r_x' being how the pay changes with the next place. At the best policy
  the change of the policy with θ drops out (envelope), so the policy's own G is exact there. For a policy off by δ, G is off by order δ.
  With turns left m, read G_m on the left and V_{m−1}, G_{m−1} on the right, both 0 at the end.

## What not knowing θ costs in one turn

The act best for body θ moves with θ by −Q_aa^(−1) G_a, where G_a = dG/da. Playing the act that is best on average
instead of the one best for the true body loses, to second order,

    e(x) = ½ tr[ (−Q_aa)^(−1) G_a C G_a' ].

So the variance of the value, G'CG, is not what costs. A body may be very uncertain in ways that change the value and not
the act, and then nothing is lost and nothing is worth finding out. Only G_a, the part that moves the act, is paid for.

Check: scalar place, x' = Ax + Bu + noise, loss x'² + r u². Then −Q_aa = 2w, −Q_aa^(−1) G_a = x dK/dθ, and
e = w x² var(K), which is the exact per-turn excess at the best act (proofs' completion of the square), up to the spread of
w across the belief.

## The one objective

    total loss against a told agent ≈ E Σ [ e(x_t) under the belief held then + ½ d_t' (−Q_aa) d_t ],

d_t being how far the act departs from the best-on-average one. The act chosen now is paid for in the second term and
shrinks C, hence all later e, through g(x,a). There is no bonus: the reason to depart from the greedy act is that the rest
of the life costs less. For the scalar body this trade gives departures² of order 1/√t (Astra, being refereed) with
no added noise.

## The exact equation behind it (Astra; the identity checked by hand, the remainder not refereed)

Let Q_θ be the value of acts for an agent told θ, with the same turns left; Q̄ its average over the belief, ā its best act.
Let D = E V_θ − V_Bayes, all that not knowing will cost. For any body, pay, belief and finite life:

    e = E max_a Q_θ(a) − max_a Q̄(a)
    D(x, belief) = e + min over a of [ Q̄(ā) − Q̄(a) + E D(x', belief after the real write) ].

Proof: E V_θ(x') splits by the tower into V_Bayes(x') + D(x'), so V_Bayes = max_a [Q̄(a) − E D(x')]. Subtract from
E V_θ = E max_a Q_θ(a). ∎

So not knowing is a loss with its own critic. Each turn costs e, departing from ā costs its value, and nothing else enters.
The formula with G_a above is e to second order; Astra bounds the remainder by the third moment of the spread when the best
act is unique, smooth and well curved. At a tie or a change of contact use the finite e, not its expansion.

## How an agent could come by D from its own life (proposal)

Suppose the belief stopped changing after this turn's write. Then what is left to pay is linear in C:

    D ≈ tr[ W̄(x') C' ],   W̄(x) = W(x) + E W̄(x'),   W(x) = ½ G_a'(−Q_aa)^(−1) G_a,

C' = C − C g'(v + g C g')^(−1) g C being the belief after the act's own write. W̄ is a plain sum along the life, so it
obeys an ordinary Bellman equation and can be learnt from lived rows. It doesn't take the belief as an input, which gets
round the fact that one life can't show the worth of beliefs it never held. The act then minimises

    Q̄(ā) − Q̄(a) + tr[ W̄(x') C'(a) ].

- In the scalar body with M = 0 this buys the same P² = κh as FLUID_PRICE.md: minimising (P − p) + κh/P.
- It charges for later turns as if nothing more were learnt. So it overstates D and buys too much when ordinary living
  teaches; that is the short-life loss to greedy measured there.
- It needs C to be honest, W̄ to be squeezed to a workable size, and turns left (or the real end of life) to be known.
- W̄ belongs to the way of living that made the rows; it doesn't see a way of living that needs other knowledge.

## Where that price misleads, and the correction (Astra; checked by hand)

It is not an upper bound in general. The act that would be best if the body were known from the next turn on can be a poor
act for an agent that will still be unsure then. Example: hidden signs θ, z, independent and even. First act a in
[−½, ½] costs (a − t)² with 0 < t < ½ and shows a sign s with P(s) = (1 + s a θ)/2. Then x is chosen, then u, and the life
ends with cost (x − θ)² + [1 + (x + θ)²](u − z)². With m = s a the expected end cost is 3 + 2x² + (2 + x² + 2mx)u², so
a = t, x = u = 0 is best and costs 3. Freezing the belief after s makes x = m, foretells 3 + 2a², picks a = t/3, and
loses 4t²/9 even if every later act is put right.

Correction. For any stand-in U for D, let η = U − (this turn's cost of the greedy act + E U') and N = η + E N' along the
greedy life, 0 at the end. Then U − N is exactly what the greedy agent, learning as it goes, will lose (subtract the two
linear equations), and acting greedily on that is never worse than the greedy agent: ordinary policy improvement.

So nothing is gained by holding on to the frozen form for its own sake. The object to learn is the greedy life's own D:
an ordinary critic whose cost is e plus the departure, on the rows lived, which takes as input the place AND the belief
coordinates that move the act. With place alone it can't tell apart lives whose best act has drifted from their past acts.
What one life can't supply is coverage of beliefs it never holds; the frozen form is a principled first guess there.

One improvement over the greedy life isn't enough either (Astra; proofs/AstraLedge.md,
refereed). A hidden ledge θ is uniform on [0,1]; act a pays a if a ≤ θ and costs 1 beyond it. Greedy stays at the highest
act known safe and learns nothing. Acting greedily on the greedy life's exact D halves the unsure stretch or nearly so each
turn, failing at least a quarter of the time, and loses order log n. The best loses order log log n, by creeping: most
tries succeed. So D must be that of the life that explores, its own later exploring counted: improve and re-learn D until
the two agree. A critic learnt on the rows of the agent's present way of living, with acting always greedy on it, does that
step after step; whether it settles on the best is open.

**What to guess for D where nothing was lived (Astra; the identity checked by hand).** Guess low. Let D̂ be the guess, π the
agent acting greedily on it, c its cost a turn (e + departure), and ε = c + E D̂' − D̂ its own residual. Summing along its life,

    loss of π − best loss = [ D̂(start) − D(start) ] + E Σ ε.

with D̂ zero at the end of life and any change to the critic counted in ε. So, on average over a correct belief, a guess no
higher than the truth at the start loses at most the summed residual, with nothing asked elsewhere. This guides design. It
can't be checked from one life: there the residuals add up to the cost paid less the first guess, and nothing more. A high guess gives no such safety even when it is exactly right on everything lived: on the ledge,
D̂ = h/2 everywhere agrees with its own life and never leaves the first step. e itself is a safe low guess where nothing is
known, since later costs can't be negative. The frozen price is a high guess: good near a known body, not safe in general.
Low is not safe by itself: on the ledge, D̂ = e everywhere is a true low guess and loses 249 in 1,000 turns against 4.7 for
the best. What is needed is both: values made consistent where the agent does live, and low guesses where a better way of
living would leave it. A net that moves its value at beliefs it hasn't met can lose the second.

| turns | best | one value, always greedy on it | one improvement over greedy | D̂ = e |
|---|---|---|---|---|
| 10 | 2.22 | 2.28 | 2.28 | 2.95 |
| 100 | 3.79 | 4.06 | 4.71 | 25.3 |
| 1,000 | 4.70 | 5.05 | 7.21 | 249 |

## What one reading teaches about the act, from the critic's own uncertainty (Astra; core checked by hand)

Let Y(a) be the one number read on landing, pay plus a held value of the next place. Given the past its mean is m(a) and
its spread s(a), the uncertainty of the critic at that act. If Y is smooth in the act, differentiating E(Y − m)² gives

    Cov(slope of Y in a, Y) = ½ ∇s²,   so the slope's best linear update is ∇s · (Y − m)/s,

and that update has covariance ∇s ∇sᵀ. For a later choice at the same place with curvature H the reading is worth at least
½ ∇sᵀ H⁻¹ ∇s, with equality for a Gaussian belief. So the spread itself teaches nothing about the act; its slope in the act
does. Nothing is added to the objective: this is the fall in D from the write.

Limits. It needs the spread to be a true one around the act, not only right on average. It is about the target read, not the
told Q if the held value is wrong. It fails at a sharp threshold, where only finite differences are right:
2 Cov(Y(a') − Y(a), Y(a)) = s(a')² − s(a)² − Var(Y(a') − Y(a)). "The same place" means an exact return with the same
turns left; HalfCheetah never returns exactly, so it says nothing yet about what a reading here teaches elsewhere. That is
the belief's job, and it is unproved that it does it well. (Refereed.)

**Between two acts, through contacts, for any law (Astra; checked by hand).** Let X and Z be the misses at acts a and b of
any forecast made before the reading at a, with root mean squares t_a and t_b. Forecasting the difference Y_b − Y_a as
M_b − M_a + (r − 1)X, r = min(1, t_b/t_a), cuts its expected squared error by at least (t_a − t_b)₊²: at r = t_b/t_a the cut
is at least (1 − r²)t_a² − 2(1 − r)t_a t_b = (t_a − t_b)². It holds for a biased net and needs only the ratio of the two
spreads. So trying the act one knows less about surely teaches the comparison; trying the better known one may not. This is
about knowing the difference, not about its being worth the price.

With no noise a row's worth isn't a count to be bought up to √(κh). A row read exactly removes C Fᵀ(F C Fᵀ)⁺F C whatever its
scale, and reading the same row again removes nothing.

## What is not settled

0. FLUID_PRICE.md now answers 1 in the smooth limit for one direction.
1. The later e depends on how C will shrink in the rest of the life, which the rest of the life decides. Holding the rate
   at what the life has shown so far fails (PRICE_IS_INFORMATION.md, point 4). Astra's rule requires the rate to be the one
   the chosen act itself brings, which is a choice, not a consequence.
2. First order: fails for lumps (unknown sign), for −Q_aa near zero or of the wrong sign, and across abrupt contacts. The
   tanh example (ONE_ACTOR.md) shows e can't be learnt safely from values alone; here it comes from C and g instead, but
   it still needs G_a, a derivative of a learnt function.
3. HalfCheetah's simulator has no noise. With v = 0 and an exactly right model a few rows would settle θ, so all
   uncertainty is in how rich the model is. A belief whose noise number stands for misfit isn't the belief assumed here.
4. G has as many entries as θ. It would have to be squeezed in a way that keeps G_a C G_a'.
