# How much does hiding the mode cost?

Fix a finite lifetime, integrable rewards and a finite hidden mode M. A world W
determines M and can contain additional unknowns. Revealing W gives the
world parameters, leaving future noise unobserved. A controller sees history H,
including time, past actions and all observations. The three controllers
below have the same physical actions and differ only in what they know.
Assume the required oracle, mode and prefix optimizers can be selected
measurably, the conditional action means are finite,
and all displayed costs, values and expectations are finite.
Discounting can be absorbed into the stage rewards.

## Exact split

Let V* be the expected optimum with W revealed. Given M=m and H, let V_m(H)
be the optimal expected remaining return, allowing future learning within m.
Let Q_m(H,a) be that value with first action fixed to a. Define

    p_m = P(M=m | H)
    f_m(H,a) = V_m(H) − Q_m(H,a)
    c(H,a) = sum_m p_m f_m(H,a).

Every executable policy π that sees only H satisfies

    V* − J(π) = [V* − E V_M(H₀)] + E_π sum_t c(H_t,a_t).

**Proof.** Condition on M, H and a. The conditional expectation of the next
reward plus V_M at the next history equals Q_M. Sum the differences from
V_M at the current history. The values telescope, leaving E V_M(H₀) − J(π).
Given H, independent policy randomization supplies no extra evidence about M,
so the expected difference uses weights p_m. Add the bracketed constant. ∎

The first term is the expected optimal cost of ignorance *within* modes.
The second measures regret against the mode-informed optimum and includes
any policy error. Only its minimum equals the
value of revealing M for free. Zero is attainable exactly when a single
policy chooses actions optimal in every surviving mode almost surely along
its own histories. The actions must be optimal for learners that know M,
including their choices of experiments.

## Orthogonal decomposition of the mode losses

At fixed H put d = min_a c(H,a). Any action pays d plus the nonnegative
excess c(H,a)−d. Suppose each f_m is differentiable and convex on a common
convex action domain, with interior minimizers u_m and an interior minimizer
u of c. Define the error above its tangent by

    D_m(x,y) = f_m(x) − f_m(y) − grad f_m(y) · (x−y).

Then exactly

    c(H,a) = sum_m p_m D_m(u,u_m) + sum_m p_m D_m(a,u).

**Proof.** The first sum equals c(H,u) since f_m(u_m)=0 and its gradient
vanishes. In the second sum the weighted gradients at u cancel by optimality.
Convexity makes every individual tangent error nonnegative. For a quadratic
with Hessian A_m each error equals half the squared distance weighted by A_m.
At a boundary retain the first-order terms. ∎

**Why a second quadratic is not automatic.** Take a hidden scalar θ with
centered Gaussian prior of variance 4. Pay u²/2, observe uθ plus independent
unit Gaussian noise, then choose v and pay (v−θ)²/2. The conditional variance
after observing is 4/(1+4u²). Before subtracting the minimum, the first action
therefore costs u²/2 + 2/(1+4u²). Its derivative with respect to u² vanishes
at 3/4 and changes from negative to positive. Both signs of sqrt(3/4) minimize
cost, but zero does not. A squared distance with positive semidefinite weights
cannot have these minimizers.

## A controller with an error bound

1. Minimize expected cost c through k steps, setting the remaining cost to
   zero. Execute the resulting branching plan for k steps.
2. At each resulting history choose the best shared continuation among the
   policies π_j optimal given that leaf and mode j. Each must specify
   actions even on histories
   impossible in its own mode. Let B_ij = V_i(H) − J_i(π_j | H).

The excess over the Bayes optimum is at most

    E_leaf min_j sum_i p_i B_ij ≤ E_leaf [(1 − max_i p_i) W_leaf],

where W_leaf bounds the range of expected continuation returns within each
surviving mode. The first bound still applies without a finite range bound.

**Proof.** Truncating nonnegative costs lower-bounds the optimal cost of
hiding M. Our prefix attains that lower bound. Applying the exact split
conditionally to its remaining decisions gives the first bound. Choosing
a most probable mode gives the second, since B_jj=0. ∎

If local quadratic costs q_m(a) = (a−u_m)ᵀ A_m (a−u_m)/2 satisfy
λ q_m ≤ f_m ≤ Λ q_m uniformly with λ>0, one may plan the prefix using
the posterior average of q_m. Its true prefix cost is at most Λ times its
surrogate optimum, which is at most 1/λ times the true optimal full hiding
cost. Add the same leaf bound under the resulting policy. The sandwich holds
for stationary u_m when λ A_m ≤ Hess f_m ≤ Λ A_m throughout the convex
action domain. Integrate the second derivative along the segment from u_m
to a to obtain the sandwich. This is a bound on
cost, with no claim that the within-mode solutions or the prefix are cheap.

## A distinction that matters

With identical observation maps and no data before a single final choice,
let θ conditional on equally likely modes be Gaussian with means ±1 and
common variance σ². Loss is (a−θ)²/2. Knowing the mode costs σ²/2, while
the best shared action costs (σ²+1)/2. Thus identical observation maps can
leave positive mode cost. Merging the modes produces a non-Gaussian prior.

Conversely, let M be a fair sign independent of standard normal θ. Pay
u²/8 for u in [−1,1], observe θ if u=M and zero otherwise, then pay
(v−θ)²/2. Knowing M costs 1/8. Without M a boundary probe costs 1/8+1/4
in expectation, and all interior probes cost at least 1/2. The difference
is 1/4. Yet the world-informed first move is always zero. At the final move
either M is known or the surviving modes agree on the mean of θ. Dispersion
of the conditional means of the world-informed actions alone misses the
entire cost of disagreeing about which experiment to perform.

## Composite approximation theorem

**Claim.** For the controller below, let OPT be the infimum of expected
regret against the world-informed oracle among all controllers that see
only H. For any prefix length k from zero through the full horizon T,

    Regret(controller) ≤ W + κ (OPT − W) + E_controller C(H_k) + R_Taylor.

The factor κ prices the approximation used to choose experiments. The
certificate C prices committing to one of the mode controllers after k
steps. The remainder prices the local approximation of physical loss.
All three have separate definitions below. The bound uses the true
conditional observation law throughout. It is conditional on solving the
specified planning problems, with no claim of computational tractability.

### 1. Approximate the physical loss

At each history and mode, condition all expectations in this paragraph
on H,m. Let θ specify the remaining physical uncertainty. Let u(θ) be a
world-optimal action and l_θ(a) the difference between the world-optimal
value and the world-optimal action value of a. Use the true history as
the state, including any information about time and previous actions.
The expected sum of these losses equals regret by telescoping, even with
stochastic transitions. Put

    μ = E θ,    ξ = θ−μ,    Σ = E[ξ ξᵀ],    s_j = E||ξ||^j,
    ū = E u(θ),    D = derivative of u at μ.

Let A be positive semidefinite and fixed conditional on H,m. Measure action
vectors in the seminorm ||v||_A = sqrt(vᵀAv), and derivatives from Euclidean
parameter norm to that seminorm. Assume u admits a continuously differentiable
extension covering the convex hull of the conditional support and μ, with
derivative bounded by G and L-Lipschitz there. The proof only uses segments
from μ to supported θ. The mean μ need not describe a possible world.
The loss is centered at ū, the mean of the actual optimal actions. Assume finite
third moments and an explicit bound on the error of the action loss,

    |l_θ(a) − ||a−u(θ)||²_A / 2| ≤ b_θ(a).

The constants may depend on H,m. Use the approximate conditional stage cost

    g_m(H,a) = ||a−ū||²_A / 2 + tr(A D Σ Dᵀ) / 2.

Then for every feasible a,

    |E l_θ(a) − g_m(H,a)| ≤ ε_m(H,a)
                           = E b_θ(a) + (1/2) G L s_3.                 (1)

**Proof.** Write Y=u(θ)−u(μ) and Z=Dξ. Conditional centering splits the
expected squared distance into the squared distance to ū and the variance
of Y. Write Var_A(Y) = E||Y−E Y||²_A. The linear term Z has mean zero
and Var_A(Z) = tr(A D Σ Dᵀ). The derivative bounds imply

    ||Y−Z||_A ≤ L||ξ||²/2,     ||Y||_A, ||Z||_A ≤ G||ξ||.

Bound the two signs separately. Dropping the squared mean of Y gives

    Var_A(Y) − Var_A(Z)
      ≤ E[(||Y||_A + ||Z||_A) ||Y−Z||_A] ≤ G L s_3.

For the reverse sign, expand the variance of Y = Z + (Y−Z):

    Var_A(Z) − Var_A(Y)
      = 2 E ⟨Z,Z−Y⟩_A − Var_A(Y−Z) ≤ G L s_3.

Divide by two and add the physical loss error. ∎

**The coefficient 1/2 is sharp.** In one dimension let A=1, θ=±r with
equal probabilities, and u(x)=Gx−(L/2)x|x| on [−r,r] with 0<Lr<G.
Its derivative G−L|x| meets both bounds. Take exact quadratic loss.
The absolute half-variance error equals GLr³/2 − L²r⁴/8. Dividing by
GL s_3 and sending r to zero gives 1/2.

For example, let the action loss have zero gradient at u(θ), action Hessian
A there, and a ρ-Lipschitz Hessian in the Euclidean norm throughout the
action segment. Then b_θ(a)=ρ||a−u(θ)||³/6 by integrating the Hessian error
against (1−t) on the unit segment. If the Hessian at the optimum is A_θ,
add ||A_θ−A|| ||a−u(θ)||²/2. Constrained optima with nonzero gradient also
require the absolute linear term. A local bound needs a separate tail
allowance outside its region. Small parameter spread alone cannot bound
the cost of a large action excursion.

### 2. Plan within and across modes

Use g_m as a cost, while updating histories and beliefs using the original
observations. At each history solve the remaining mode-aware problem

    W_m(H) = min_a { g_m(H,a) + E_m[W_m(H') | H,a] },   W_m(H_T)=0.
    F_m(H,a) = g_m(H,a) + E_m[W_m(H') | H,a] − W_m(H).

A mode controller takes a minimizing action and solves again when observations
arrive. Each solve accounts for future adaptation. A fixed deviation sequence
suffices if future uncertainty costs, feasible deviations and their
transitions are determined by the deviation sequence alone. In general,
repeated open-loop solves need not implement this controller.

Choose nonnegative prefix scores q_m satisfying, for 0 < λ ≤ Λ,

    λ q_m(H,a) ≤ F_m(H,a) ≤ Λ q_m(H,a),    κ = Λ/λ.                   (2)

Exact scores give κ=1, even when the planning problem is nonconvex.
Applying the stationary-minimizer Hessian condition to F_m itself is
sufficient for (2). Quadratic physical losses alone do not imply (2)
for a quadratic q_m. In the variance-four example above, centering a positive
quadratic at one optimal probe gives positive cost at the other optimal
probe, forcing λ=0. This obstruction concerns that choice of score.
Require (2) almost surely on the prefix histories and actions of both the
controller and the comparator, including any approximating sequence below.

For the first k actions minimize the expected sum of the posterior averages
of q_m with terminal cost zero at k. Execute the minimizing history-dependent
policy. At H_k, for each surviving j form a continuation π_j optimal for
W_j at this history, specified also on later histories impossible under j.
Choose the column with smallest conditional average loss in the matrix

    B_ij(H_k) = E_i[sum_{t=k}^{T−1} g_i(H_t,a_t) under π_j | H_k] − W_i(H_k),
    C(H_k) = min_j sum_i p_i(H_k) B_ij(H_k).

Follow that column, using the chosen mode's feedback rule. This is a single
executable continuation. The hidden true mode never selects the column.
All entries are nonnegative and the diagonal vanishes.

### 3. Compose the guarantees

Write P for the composite controller, P* for a Bayes-optimal controller,
and define

    ε(P) = E_P sum_{t=0}^{T−1} ε_M(H_t,a_t),
    R_Taylor = ε(P) + κ ε(P*).

For an a priori bound, if ε_m(H_t,a) ≤ e_t uniformly on both policies'
reachable histories, use R_Taylor ≤ (1+κ) sum_t e_t. In particular for exact
quadratic loss, G,L uniform and s_3 ≤ r_t³, this is at most
(1+κ)(1/2) G L sum_t r_t³. Actual conditional moments suffice regardless
of the shape of the within-mode posterior.

**Proof.** Let S(π) be expected total g_M cost and W=E W_M(H₀) ≥ 0.
Telescoping the definition of F_m gives S(π)−W = E_π sum_t F_M.
For P, its tail contribution to this difference is exactly E_P C(H_k).
For its prefix, first apply the upper side of (2), then optimality of
the chosen prefix, then the lower side of (2) on the comparator's path:

    E_P sum_{t<k} F_M
        ≤ Λ E_P sum_{t<k} q_M
        ≤ Λ E_{P*} sum_{t<k} q_M
        ≤ κ E_{P*} sum_{t<k} F_M
        ≤ κ [S(P*)−W].

The second inequality holds because a hidden-mode controller's conditional
expected q_M equals its posterior average. The last uses F_M ≥ 0.
Equation (1) bounds |Regret(π)−S(π)| by ε(π) separately for each policy.
Consequently

    Regret(P) ≤ κ OPT − (κ−1) W + E_P C(H_k) + ε(P) + κ ε(P*).

Rearranging gives the claim. If OPT is unattained, use measurable comparators
P_n with regret at most OPT+1/n. The proof adds κ/n and replaces ε(P*)
by ε(P_n). Take the lower limit, or use the uniform bound above.
No equality of the two policies' trajectory distributions was assumed. ∎

**Limits of a cubic claim.** Replacing ū by u(μ) gives stage error bounded
by E b_θ(a) + GL s_3 / 2 + L ||a−u(μ)||_A s_2 / 2. Expand the uncentered
square directly. The difference of the second moments is at most GL s_3,
and the cross term uses ||E Y||_A = ||E(Y−Z)||_A ≤ L s_2 / 2.
In particular ||ū−u(μ)||²_A / 2 ≤ L² s_2² / 8. This bounds the loss
from choosing u(μ) instead of ū in the conditional quadratic. The direct
uncentered expansion already includes this effect.
For θ=±r equally likely, u(θ)=θ², A=1 and a=1, the exact half-squared loss
is (1−r²)²/2. Centering at u(0)=0 with D=0 predicts 1/2. The error is
order r² although the derivative is 2-Lipschitz. A cubic spread-only
guarantee for that substitution is false. Using a Gaussian filter in place
of the true conditional law also needs a separate inference bound. Moments
of the current belief alone do not control future observation probabilities.

## What a fixed occupancy estimate misses

Consider a choice among finitely many routes r. A report Y arrives before
that choice. On route r the learner will also see F_r before choosing a
vector of controls a. Its payoff is

    b_r − ||a−U_r||²_{A_r} / 2.

Here b_r is integrable, U_r is a square-integrable vector of ideal controls,
and A_r is a fixed positive semidefinite matrix. Controls are unrestricted.
Routes and all potential reports have a joint law. The experiment only
reveals Y, with its cost charged separately. This covers a fixed sequence
of future control tasks by stacking their controls. It allows the route
to change after the report.

Let v_r(Y) be the conditional value of committing to r with access to
both reports, and w_r the value before the experiment using F_r alone.
Choose r₀ maximizing w_r. The gross value of Y is exactly

    E max_r v_r(Y) − w_r₀
      = E ||E[U_r₀ | Y,F_r₀] − E[U_r₀ | F_r₀]||²_{A_r₀} / 2
        + E max_r [v_r(Y) − v_r₀(Y)].                                (3)

**Proof.** Insert and subtract E v_r₀(Y). On the fixed route each optimal
control is the conditional mean. Expand its squared error before the
report around the mean using both reports. The cross term vanishes
conditional on Y,F_r₀. The expected baseline b_r₀ cancels. ∎

The first term prices the change in decisions on the original route.
A free later copy of Y inside F_r₀ makes it zero. The second term prices
changing routes. It vanishes exactly when r₀ remains optimal almost surely.

**A bound for keeping occupancy fixed.** Write d_r = w_r₀ − w_r and
X_r = v_r(Y) − v_r₀(Y) + d_r. If every alternative has d_r ≥ d > 0, set
Z = max_r |X_r|. The second term lies between zero and E Z²/(4d),
since pointwise it is at most max(0,Z−d) ≤ Z²/(4d). Thus a strict route
margin gives a second-order bound in the size of the relative value
revisions. The bound requires control of revisions on alternative routes.

**Exact failure at scale.** Let θ be a fair sign. Choose safe payoff zero
or commit once to payoff H[1/4 − (a−θ)²/2]. The risky route is worth −H/4
without information and H/4 after learning θ. The safe route has no
controls. A perfect report costs H/8. The first term of (3) is zero,
the second is H/4, and skipping the experiment loses H/8 net.

### When the covariance formula is exact

Take F_r₀ empty and a scalar report Y of positive variance. If the fixed
route's conditional mean is affine in Y, set c = Cov(U_r₀,Y). Its slope
is c/Var(Y) by taking covariance with Y. The first term of (3) becomes

    cᵀ A_r₀ c / (2 Var(Y)).

For U_j = φ_jᵀw, Cov(w)=P and Y=φᵀw plus independent noise of variance σ²,
diagonal weights A_j give M = sum_j A_j φ_j φ_jᵀ. Substitution gives
φᵀP M Pφ / [2(σ²+φᵀPφ)]. The affine conditional mean assumption still
applies. Only the cross-covariance with the actual report enters the
numerator. With nonlinear conditional means the affine calculation is
a lower bound, since the residual after affine projection has zero
covariance with Y and its mean is zero.

**Why policy uncertainty alone cannot price a visit.** Let the terminal
loss be (a−θ)²/2 for a fair sign θ. A probe costs 1/4 and reports either
θ or an independent fair sign fixed at the start of the world. In both
models the world-informed policy skips the probe and plays θ, with
identical policy law and identical marginal report law. Without probing
the expected loss is 1/2. Probing costs 1/4 in total in the first model
and 3/4 in the second. Their different cross-covariances decide the choice.

**Why a critic target need not be a report.** With Q_θ(a)=−(a−θ)²/2,
even the exact conditional mean critic gives a + ∂ₐ E Q_θ(a) = E θ.
This is known before acting. At a=0 the reward is always −1/2. Repeating
that observation leaves variance one, while treating n copies of the
critic target as independent unit-noise linear observations in a Gaussian
regression with unit prior variance reports 1/(1+n). At any nonzero a
the exact reward identifies the sign by subtraction. The observation
law depends on the chosen action even at a single state.

## A fixed-size belief for an adaptive sequence of tests

Let θ be a standard Gaussian vector after centering and whitening the prior.
A controller selects x using its history and receives

    Y = μ(x) + b(x)ᵀθ + σ(x) Z,    σ(x) ≥ σ₀ > 0,

with fresh independent standard Gaussian Z. History dependence in the
coefficients is implicit. Fix an orthogonal projection Π of rank r before
collecting data. The simulator replaces b by Πb, leaving μ and σ unchanged.
Assume ||(I−Π)b|| ≤ δ for every reachable test. Include all feedback.
Other transitions must have identical conditional kernels in both models
and must reveal nothing about the discarded coordinates in the simulator.
For Gaussian conjugacy, all parameter-dependent observations must be
linear Gaussian tests as above.

**Theorem.** Use at most T tests and the same executable history policies
in both models. Score both with the same payoff function of θ and the
transcript. At fixed θ let B(θ) bound its range across all transcripts,
with E B² finite. An optimal simulator policy, run on real observations
with its own projected filter, loses at most

    sqrt(E B²) δ sqrt(T) / σ₀

against the optimal true policy. A simulator optimization error adds
directly. In particular a sufficient accuracy criterion is

    δ ≤ ε σ₀ / sqrt(T E B²)

when the denominator is positive. The theorem gives no small-rank promise
unless the feasible tests admit such a projection.

**Proof.** Fix one history policy. Conditional on θ, write q and p for
the simulator and true transcript distributions. Include chosen actions,
and pad stopped transcripts with identical empty steps. The expected log
density ratio D(θ) = E_q log(q/p) sums over tests because the conditional
policy probabilities and unchanged kernels cancel. Expanding the two
Gaussian squares gives a conditional contribution

    E_q [((I−Π)b(x) · θ)² / (2σ(x)²)].

Average over θ under the simulator. Its entire history and chosen tests
are independent of (I−Π)θ. Thus each numerator averages conditionally
on the test to ||(I−Π)b(x)||², giving E D ≤ Tδ²/(2σ₀²). Reversing the
two laws would lose this independence.

For completeness, at fixed θ let A be the event q ≥ p and write
u=q(A), v=p(A). The largest event probability difference is u−v.
Convexity of t log t on A and its complement gives

    D ≥ u log(u/v) + (1−u) log((1−u)/(1−v)) ≥ 2(u−v)².

The last expression before the inequality has value and slope zero at
u=v and second derivative 1/[u(1−u)] ≥ 4. Use limits at endpoints.
The conditional payoff difference is bounded by B(θ)(u−v), by integrating
over payoff thresholds. Averaging and applying the squared inner-product
inequality bounds the difference for one policy by

    sqrt(E B²) sqrt(E D / 2) ≤ sqrt(E B²) δ sqrt(T)/(2σ₀).

Apply this once to the true optimum and once to the simulator optimum.
Simulator optimality cancels the middle comparison. ∎

A terminal affine plan with uniformly bounded intercept and slope has a
square-integrable envelope in finite dimension. The proof preserves the
payoff law at fixed θ. Projecting the payoff as well needs its own error
bound. A reward observed before later choices is feedback and must be
included in the test assumptions. No positive-noise guarantee extends
directly to a noiseless measurement of an arbitrarily small nonzero slope.

### What the filter stores

In an orthonormal basis of the retained span let h represent Πb. Start
with mean m=0 and covariance P=I. Completing the square in the Gaussian
density, or subtracting the observation's linear prediction and checking
that the Gaussian residual is uncorrelated with it, gives

    v = σ² + hᵀPh,    w = Ph,
    m' = m + w (Y−μ−hᵀm)/v,    P' = P − wwᵀ/v.

The omitted coordinates retain their prior independently. Thus r means
and r(r+1)/2 covariance entries suffice for the simulator's parameter
belief even with continuously many possible tests. The controller still
needs the physical state, remaining time and any other history needed
by the known kernels or payoff. When δ=0 this filter is exact.

For a finite test bank with row matrix B and affine plan slope differences
D, an alternative stores the current means, C=DPBᵀ and K=BPBᵀ. A test j
shifts gap and report means by columns C[:,j] and K[:,j] times the
innovation divided by v=K[j,j]+σ_j². Substitution yields

    C' = C − C[:,j] K[j,:]/v,    K' = K − K[:,j] K[j,:]/v.

For testing followed by a risk-neutral terminal plan choice these updates
suffice by induction. Common plan shifts cancel in expected gain.

### Even all singleton gains and total reachable variance can disagree with the optimum

Take four jointly Gaussian centered unit-variance coordinates in independent
pairs with correlations 1/2 and 1/5. Let K be their covariance. Choose
zero payoff or X=C K⁻¹θ after two free coordinate tests. Consider

    C_A = (1, 1, sqrt(3.2), −sqrt(3.2)),
    C_B = (1,−1, sqrt(3.2),  sqrt(3.2)).

In both cases the gap variance is C K⁻¹ Cᵀ = 28/3 and singleton explained
variances are C_j². For slopes c,±c within a pair of correlation ρ, direct
inversion gives explained variance 2c²/(1±ρ). The two pairs yield 4/3
and 8 in A, and 4 and 16/3 in B. A mixed pair yields 4.2. Repetition adds
nothing. Given the first observation, each second test adds a centered
Gaussian shift to the conditional mean with variance determined solely
by the indices. A larger variance adds independent mean-zero noise to
a smaller one in distribution, increasing the expected positive part by
convexity. Thus adaptation cannot beat the best pair. Integrating the
positive half of a centered Gaussian gives values sqrt(8/(2π)) and
sqrt((16/3)/(2π)). Allowing any test strength t in [0,1] with report
tθ_j + sqrt(1−t²) Z leaves the optimum unchanged since a full test can
simulate every weaker one. This example concerns the insufficiency of
the summary and uses noiseless endpoints outside the positive-noise bound.

## Computing a single report's value without a fixed plan bank

Suppose plan values conditional on scalar innovation z are affine lines
and an optimizer returns a maximizing line for every requested z. Let F
be their upper envelope. On [l,r], the maximum of the two endpoint
winning lines bounds F below. Convexity bounds F above by the chord.
Let p and q be the winning slopes at l and r, and s the chord slope.
Then p ≤ s ≤ q. At x the distance between bounds is

    min((s−p)(x−l), (q−s)(r−x)) ≤ (r−l)(q−p)/4.

Indeed the two terms meet at height (r−l)(s−p)(q−s)/(q−p), with zero
gap for equal slopes. Multiply by interval probability and sum for an
integral certificate. For slopes bounded in magnitude by L, using the
nearest endpoint winner outside a finite grid costs at most 2L times
the expected distance to the grid interval. This follows by bounding
the variation of both F and the winning line. Exact endpoint optimization
is essential for the chord bound.

A one-report gain need not equal the incremental value in a sequence.
Let J be the best expected frozen-plan payoff and W the optimal value
with further optional testing. Set R=W−J. Subtracting the two values
with identical later opportunities gives

    E W(b') − W(b) = E J(b') − J(b) + E R(b') − R(b).

A free later copy can cancel the entire immediate gain. For d independent
standard normal coordinates and a terminal sign vector earning H a·θ/d,
each previously unobserved coordinate revealed adds H sqrt(2/π)/d by
choosing its sign. After one test the remaining free tests are worth
d−1 times the next test. One additional report cannot bound the tail
by a dimension-independent factor.
