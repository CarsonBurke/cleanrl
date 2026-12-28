# Where the gains of successive writes go

Fix the unit of comparison first. Gains of consecutive policies evaluated
on one return with one law of starts add exactly. Gains on separate
branches from the same policy need not. A sequence of gains at the starts
and horizons of each round is another quantity.

The first two tests need only episode pay and stated gains. The later
sections separate the mechanisms that can make a promise wrong. No
update rate, horizon or variation of the acting law is prescribed.

## 1. What can be checked on one restarting life

Take episodes j=0,…,n, n≥1 fixed in advance. H_j is everything observed
through episode j. The incoming learner w_j is known at H_{j−1}. It
includes the carried memory, remaining budget and the rule for later
writes within this episode. Given the fixed body θ, let

    R_j = observed pay in episode j,
    F_j = E[R_j | θ,H_{j−1}],
    ξ_j = R_j−F_j,           ν_j² = E[ξ_j² | θ,H_{j−1}].

With common fresh resets, F_j is the pay of that incoming learner
under the same reset law. Without them it includes changes of start.
Use either sums or averages consistently. Assume finite second moments.
Record p_i, the stated gain from w_i to w_{i+1}. Define

    D_i = p_i−(R_{i+1}−R_i),     A_j = Σ_{i<j} p_i.

For deterministic weights u_i on moves, set u_{−1}=u_n=0 and
c_j=u_{j−1}−u_j. Summation by parts gives, path by path,

    Σ_j c_j(A_j−R_j) = Σ_i u_i D_i
       = Σ_i u_i [p_i−(F_{i+1}−F_i)] − Σ_j c_j ξ_j.                    (1)

The last term is the measurement error against the displayed *random*
weighted discrepancy on this very life. It has mean zero given θ and
mean square Σ c_j² E[ν_j² | θ] by martingale orthogonality. This holds
even when the learner uses earlier pay and when a claim was reconstructed
afterwards. It does not give centering conditional on the final learner
or on the whole sequence of claims.

For equal reset variances the least measurement noise of any fixed
linear contrast cancelling a level and giving unit response to a
constant gain error is achieved by

    c_j = (j−n/2) / [n(n+1)(n+2)/12],
    u_i = 6(i+1)(n−i) / [n(n+1)(n+2)].                                (2)

Indeed Σ c=0 and Σ j c_j=Σ u=1. Apply Cauchy to the centred vector
of episode indices. The u_i are positive. This is the slope of
cumulative promises minus observed pay against episode number.
For ν_j≤σ its measurement standard deviation is at most
σ√[12/(n(n+1)(n+2))], about .095σ at 10 moves and .00346σ at 99.
Different weights change which discrepancies count when these vary.
The equally weighted mean of all move errors uses only the two endpoint
pays. No reweighting improves the noise of that exact same target.

## 2. Testing posterior claims is a different question

Use E_j and Var_j for conditioning on H_j under the joint prior and
the actual adaptive learner. Suppose the promises have their intended
meanings,

    p_i = E_i[F_{i+1}−F_i].                                            (3)

For example, after episode i use the new evidence to judge both the
incoming and outgoing learner on the same reset task. Yesterday's
forecast of the incoming learner is generally different. Include
any exposed update coins in H_i. Integrate any remaining ones when
judging a way. First check that the reported promise is for this
pair. A slope estimate of a frozen, shorter task has another target.

Put Z_j=R_j−E_{j−1}F_j and U_j=R_j−E_j F_j. Both have zero conditional
mean at H_{j−1}. Then

    D_i = U_i−Z_{i+1},
    E_{i−1}D_i=0,      E D_i D_{i+h}=0 for h≥2,
    E D_i D_{i+1}=−E ν_{i+1}².                                        (4)

Only the common row survives in the adjacent product. Since Z_j
is known through j, E[Z_j U_j]=E[Z_j (R_j−F_j)]=E ν_j².
A test direction using the first conditional equality must be chosen
before episode i. Choosing it from the gain p_i made after i need
not work.

It follows that Σ u_i² D_i² + 2 Σ u_i u_{i+1} D_i D_{i+1} is unbiased
for the null mean square of the test Σ u_i D_i. It can be negative
on one tape and need not concentrate. More exactly,

    E(Σ u_i D_i)² = Σ c_j² E ν_j²
                    + Σ u_i² E[Var_i F_{i+1} − Var_i F_i].             (5)

Indeed E Z_j²=E ν_j²+E Var_{j−1} F_j and
E U_j²=E ν_j²−E Var_j F_j, by projecting R_j−F_j on H_j.
Use (4). The second term in (5) can have either sign. An honest
posterior over a single fixed body can be persistently wrong on
that particular body. Equation (4) averages over the prior, whereas
the measurement identity (1) holds body by body.

For a limit on the inference, take a body holding independent fair
signs, one per command. Visit a different one each episode and observe
its value without error. An honest reader promises −F_i. The reset
error vanishes yet D_i=−F_{i+1}. With (2), E(Σ u_i D_i)²=Σ u_i²
is asymptotic to 6/(5n). The n⁻³ rate applies only to the measurement
noise in (1).

## 3. The exact separation at one move

Use a common evaluation, including its starting law and terminal
boundary. Hold a body fixed for this identity. The state contains
place, memory and time. Let H be the continuation value of the old
learner and let r,P include what is paid, where the body goes and how
the learner writes. At the same full state put

    A = (r_new + P_new H_next) − (r_old + P_old H_next).

Write O and N for the summed visits of the old and new learners. H
ends at zero, or both learners have the same terminal payoff. Telescoping
H on the new walk gives true gain N A. Changes to initial weights
must be represented in the choice of learner at a common starting
state, or one must add (μ_new,0−μ_old,0) H₀. The old Bellman equation
must hold even on states reached only by the new way. To use training
visits both rules and their continuations must be defined there.

Let L be the training visits on the same total scale, Ahat the fitted
contrast and T its local approximation used for the write. Then

    L T − N A = L(T−Ahat) + L(Ahat−A) + (L−O)A + (O−N)A.              (6)

The terms are local approximation, contrast error, stale places and
the move's own change of visits. Integrate the products jointly under
a belief. Replacing an average of a product by a product of averages
can discard the dependence of visits on the unknown body.

The value of the present way suffices for this identity if used at
the new visits. Changing its continuation to H' shifts even the same
local comparison by (P_new−P_old)(H'_next−H_next). A changing target
can therefore reverse predictably. If A is first order in the move
and the change of visits is first order in the matching dual norm,
the last term is second order. The stale-place term can be first order.
At a discontinuity neither rate is automatic.

A fixed local comparison on the training states can be right while
the stale-place term is large. Take two equally likely evaluation
places with gains d and −d, known exactly. Training on the first gives
a promise d, yet equal future visits give zero. No belief error is
needed. Conversely if actual evaluations use F_i at round i, then

    F_n(w_n)−F₀(w₀) = Σ_i [F_i(w_{i+1})−F_i(w_i)]
                      + Σ_i [F_{i+1}(w_{i+1})−F_i(w_{i+1})].           (7)

The last term alone can spend all the local gains.

**A two-sided check.** For ways j and k let O_j,O_k be their visits,
H_j,H_k their values, P_j,P_k their transition operators and
A_h=Q^h(k)−Q^h(j) the contrast of the two decisions at a common
state with continuation h. Applying (6) in both directions gives

    F(k)−F(j) = O_k A_j = O_j A_k,
    (O_j A_j+O_k A_k)/2 − [F(k)−F(j)]
       = (O_j−O_k)(P_k−P_j)(H_j−H_k)/2.                               (7a)

The second line follows by subtracting half the sum of the first
two valid prices. Its bias is third order if all three factors have
first-order bounds in compatible norms. Estimated Q contributes its
own errors in the two contrasts. In particular O₀[Q^j(j)−Q^j(0)]
is the exact gain against way 0 for every j. None of these comparisons
subtracts two columns whose states differ. If the first act determines
whether the last turn pays one or zero with no other choices or pay,
the sum of Q along each way at its own acts is two or zero. The
gain is only one.

Even complete withdrawal of a local promise can be correct. Let the
first act a set the next place x=a and pay zero. The last act b earns
(1−2x)b. Use a common setting a=b=w. Move from zero to 1/2. With
the original visits, the old Q assigns zero to changing the first
act alone and 1/2 to changing the last act. The new Q on those same
original visits assigns −1/2 to the first change and 1/2 to the last.
The sum has fallen from 1/2 to zero, the exact gain. The body was
known throughout. The two decisions interact through x.

## 4. Choosing a move and believing its price

Consider a quadratic difference gᵀd−dᵀKd/2 with fixed known K positive
definite. Conditional on the available rows let m=E[g | rows],
P=Var(g | rows), y a fitted slope, and d the chosen move measurable
from those rows. For promise yᵀd−dᵀKd/2 the error has

    conditional mean dᵀ(y−m),       conditional variance dᵀP d.          (8)

Use the actual posterior information of the chooser, including the
selection. Reporting m gives zero conditional mean error. Posterior
variance alone cannot give the sign or size of the mean error. At
K=1 take g=s+X or g=3s−X for X exponential with mean s>0. Both laws
have mean 2s and variance s². Using each mode as y and choosing d=y
gives conditional mean errors −s² and +3s². A Gaussian posterior has
identical mode and mean for g. A mode of the underlying weights need
not map to either.

Under a different assumption, y=g+e with E[e | g]=0 and conditional
sampling covariance R, take d=K⁻¹y. Then

    E[overstatement | g] = tr(K⁻¹ R),
    E[loss to knowing g | g] = tr(K⁻¹ R)/2.                            (9)

Expand eᵀd and complete the square. With a fraction λ of the step,
overstatement scales by λ. For Gaussian e and maximization on a fixed
closed convex feasible set, integration by parts gives E tr(R ∂d/∂y)
conditional on g. The map to d is a metric projection of K⁻¹y.
Its derivative lies between 0 and K⁻¹ in the positive semidefinite
order almost everywhere, by the Euclidean projection in whitened
coordinates. In the relative interior of a locally fixed flat face it
is the inverse bend restricted to the face tangent. The derivative
formula assumes a nonsingular Gaussian, or differentiation along the
support. Unobserved switches
of separated maxima need not admit this calculation.

For a Gaussian prior N(m₀,P₀) and independent Gaussian error with
covariance R, direct conditioning gives

    m = m₀ + P₀(P₀+R)†(y−m₀).

In a scalar centred model α=P₀/(P₀+R). Write p=y²/(2K).
At the unshrunk greedy move the conditional mean gain is (2α−1)p.
At the posterior greedy move it is α²p. The law of y alone gives
only P₀+R. Evidence for the separate components needs a premise
on how the targets and errors are shared across rows, or an additional
observation of the contrast. Training twice on one tape cannot see
bias that both fits share.

For an arbitrary population of incoming decisions with d=K⁻¹y,
the best unconstrained *common multiplier* of these supplied moves is

    λ* = E[gᵀd]/E[dᵀKd] = 1 − E[promise−gain]/(2 E promise),            (10)

when the denominator is positive. Differentiate mean quadratic gain.
This compares single decisions under that population and exact bend.
It does not justify running an adapted learner repeatedly with this
constant. The population can change as a result.

## 5. What a series of promises has to satisfy

Let F(w) be a fixed unknown function of the body giving the expected
pay of a specified way on common starts and horizon. A way may itself
learn. For reports Fhat_i held before choosing w_{i+1} define

    C_i(w)=Fhat_i(w)−Fhat_i(w₀),        p_i=C_i(w_{i+1})−C_i(w_i).

For this section w_i labels any way, without requiring it to be used
in an evaluation episode. The exact accounting is

    Σ_i p_i−[F(w_n)−F(w₀)]
       = Σ_{j=1..n} [C_{j−1}(w_j)−C_j(w_j)]
         + C_n(w_n)−F(w_n)+F(w₀).                                     (11)

Add and subtract the new report on the incoming way at every step.
Thus each round need only reprice the incoming way relative to the
original one, if such prices are available. The first sum records
what was taken back. The endpoint error can have either sign and
vanishes on a closed loop. If a local promise differs from the
difference in (11), add that discrepancy. A local Q at replay places
need not give global pair prices.

Use one conditional law for all ways, with integrable values at the
random ways actually chosen. Correct versions for each fixed argument
alone can fail. For F identically zero and an observed continuous U,
the report 1{w=U} is zero almost surely at each fixed w, but claims
one at its maximizer. With genuine posterior means through i and
w_j known through j−1, each revision has zero mean given the previous
data. Include the selection randomness in that data. The endpoint
error has zero conditional mean at n. Assume square integrable
selected contrasts for the next identity.
Thus the mean square of the left side is exactly

    E Σ_{j=1..n} Var_{j−1} C_j(w_j) + E Var_n [F(w_n)−F(w₀)].           (12)

For F(w)=bᵀw−wᵀKw/2, fixed known K, write P_i=Var_i b. In (12) each
revision costs the quadratic form of P_{j−1}−E_{j−1} P_j in the
direction w_j−w₀. The endpoint uses P_n. If |w_j−w₀|≤B, summing
traces gives a bound B² E tr P₀ for every n. This fixed-target result
does not apply when the definition of the way or the evaluation
changes silently at each refit.

An honest gain from repeatedly maximizing posterior means also has
a finite allowance when the full-information maximum is integrable.
For w_{i+1} maximizing Fhat_i,

    E Σ_i p_i = E[F(w_n)−F(w₀)] ≤ E[sup_w F(w)−F(w₀)].                 (13)

Simply take expectations in (11). In the unconstrained quadratic
case, for w₀ optimal at the prior mean, the right side is
½ tr(K⁻¹ Var b). Each predicted gain is ½|w_{i+1}−w_i|²_K.
The squared movements are paid out of this allowance. Under box
constraints with a convex feasible set, normal terms can increase
the cost of movement. A prior optimum on that set still gives an
upper bound ½ tr(K⁻¹ Var b) by dropping the nonpositive prior-normal
term and maximizing the remaining quadratic over all displacements.

## 6. A counterexample with no progress and small reversals

For the same fixed unconstrained quadratic report b−Kw_i+e_i as
the slope, with stationary centred intercept errors. Write
C_j=E[e_i e_{i+j}ᵀ] in this section. On every round jump to the
reported optimum. After the first jump,

    d_i = w_{i+1}−w_i = K⁻¹(e_i−e_{i−1}),
    E[F(w_{i+1})−F(w_i)] = 0,
    E p_i = ½ E|d_i|²_K = tr K⁻¹(C₀−C₁).                              (14)

Their squared K-distances from the true optimum have the same mean.
A first jump from a bad initial command can still be very helpful.
A second fit conditional
on the same rows can agree perfectly with the first.

Reprice that same move h reports later. Subtracting its updated
price from its old one gives

    d_iᵀ(e_i−e_{i+h}),    mean tr K⁻¹(C₀−C₁−C_h+C_{h+1}).              (15)

At h=1 the withdrawal is −d_iᵀK d_{i+1}. With C_j=ρ^j C₀, |ρ|<1,
the mean withdrawal is (1−ρ^h) E p_i. A slowly varying error can
produce little one-round reversal while consuming all the reported
gain. For a true posterior of a fixed target the mean withdrawal
would be zero at every lag. A shared constant bias passes that
check even when the reported maximizer is wrong.

These distinctions give separate predictions. Revisions on a fixed
pair test the forecasts. Changing only the continuation can move the
contrast even with perfect forecasts. Changing only the visiting law
can spoil the price while every local contrast is exact. The episode
test sees the total difference against incoming learners' actual
expected pay. It cannot by itself assign that difference to one cause.

---
Refereed; everything holds. On section 2: its estimator is right on average but noise swamps it, the more so in long lives. The ξ_j form in [OPTIMAL_UPDATES](../OPTIMAL_UPDATES.md), which logs b_i and c_i apart, gives the size of the error.
