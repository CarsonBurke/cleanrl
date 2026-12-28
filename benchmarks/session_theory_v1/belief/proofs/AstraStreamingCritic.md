# One equation for the best continuation, updated from lived rows

There are two different unknowns. The body is learned from pay and
observations. Once the prior and write are specified, the optimal
value on the full state is one fixed mathematical function. Its
coefficients can still be hard to compute. This note concerns that
second problem. It does not supply a physical prior, give a likelihood
for arbitrary Bellman errors or select features.

The central identity is that the gain from re-choosing a future act
is both the remainder in a linear solve and the actual loss of using
the old choice. It survives changes of active box faces. Under coverage
of the relevant contrasts and a correct function family, that identity
prices the statistical error of the solve in lifetime pay.

## 1. Which equation a row supplies

Use finite time, total pay and terminal value zero. State s includes
time left, place, the judging belief and any other information needed
to predict the next row. Physical resets can occur inside this life.
Use γ=1 for total pay. A factor γ is retained in the row algebra.
All feature maps are fixed for now. For d coefficients w and an r by d
matrix L write u=Lw and

    Q_w(s,a) = h(s)ᵀw + c(s,a) + ψ(s,a)ᵀu,
    H_s(u) = max_a [c(s,a)+ψ(s,a)ᵀu],
    V_w(s) = h(s)ᵀw + H_s(u).

Assume finite maxima are attained. For instance take a compact box
and c,ψ continuous in the act. A place-only term may be absorbed into
c. Both next terms are zero at the end. The smallest possible r for a
given linear family after
absorbing act-independent terms is the dimension of the span of its
coefficient differences between acts at a common state. Every such
difference must be in the row space of L. Choosing a basis of that
span and subtracting a reference act proves sufficiency. This
dimension may be as large as d even for one motor.

At the ith lived row (s_i,a_i,pay_i,s_i⁺) define

    x_i = h(s_i) + Lᵀψ(s_i,a_i),    z_i = x_i−γh(s_i⁺),
    y_i = pay_i−c(s_i,a_i),         H_i = H_{s_i⁺},
    e_i(w) = y_i + γ H_i(Lw) − z_iᵀw.

If Q*=Q_{w*} at all required state-act pairs, then

    E[x_i e_i(w*) | history through the issued act] = 0.             (1)

This is Bellman's equation. The next maximization takes place after
the row is known. x_i is already known when the act is issued.
A single successor suffices even with dependent pay and landing.
Old and new policies can differ. The conditional law in (1) is the
coherent predictive law, including the write on the observed row.
Averages are over that law. They need not hold conditional on a
particular fixed body. Future changes in the algorithm must not
silently change the definition of a recorded state.

The empirical equation after t rows is F_t(w)=0, with

    F_t(w) = A_t w − b_t − γ Σ_{i≤t} x_i H_i(Lw),
    A_t = A₀ + Σ_{i≤t} x_i z_iᵀ,     b_t = b₀ + Σ_{i≤t} x_i y_i.     (2)

A₀,b₀ denote any fixed initial equations, including zero. Their error
is charged below. No particular initialization is implied. A singular
start needs an actual prior, constraints or a stated resolution of
unidentified directions. A_t need not be symmetric. The use of x_i
as the test is important. The derivative of e_i generally depends on
the random successor and can correlate with the miss. Squaring the
observed miss need not give (1).

Equation (1) holds at a fixed correct w*. A plug-in estimate computed
from the same rows need not satisfy an unbiased population equation.
A prior on w alone does not tell what landing observation the agent
will see. Even two landings with equal current value can disclose
different information about other acts.

## 2. Removing the large linear solve

When A=A_t is invertible put D=A⁻¹, f=Db, a₀=Lf and ℓ_i=γ L D x_i.
Eliminating the coefficients of the place value gives the exact
reduced equation

    u = a₀ + Σ_i ℓ_i H_i(u).                                         (3)

Recover w=f+γ D Σ_i x_i H_i(u) if needed. At a current u let d_i(u)
be an act attaining H_i(u), and write p_i(u)=ψ(s_i⁺,d_i(u)).
Where H_i is differentiable this is ∇H_i(u). In general it
specifies a supporting plane. Evaluating this current choice under
the same empirical equations is one r-dimensional linear solve,

    J(u)(v−u) = a₀ + Σ_i ℓ_i H_i(u) − u,
    J(u) = I − Σ_i ℓ_i p_i(u)ᵀ.                                      (4)

This is Newton's step at regular points. Neither (3) nor (4) requires
a rollout. They use the actual successors. A specified branch,
regular solve and sufficient state information are separate premises.

For every root u* of (3), subtraction gives

    J(u)(u*−v) = Σ_i ℓ_i B_i(u*,u),
    B_i(q,u) = H_i(q)−H_i(u)−p_i(u)ᵀ(q−u).                            (5)

B_i is exactly how much the act chosen at u leaves on the table at q.
It is nonnegative, including at a tie. Its signed transmission through
the projected solve can have either sign. The same formula, using
the current state instead of a successor, gives the true one-decision
gap if q=Lw* for the Bayes value. Equation (5) concerns an empirical
root. That root and the population optimum must not be conflated.

## 3. The quadratic family and what can be kept exactly

Suppose the act part is aᵀB_s u − aᵀK_s a/2, K_s positive definite.
In this section B_s denotes the matrix of slope features, distinct
from the scalar remainder in (5). When unconstrained optima are
feasible, H_i(u)=uᵀT_i u/2, T_i=B_nextᵀ K_next⁻¹ B_next. The sample
equation takes the expectation of a function linear in T_i for
fixed u, without replacing a best act after landing by one before it.

Keep D, f and U=D C with C=γ Σ_i x_i ⊗ T_i. Write M=L U, using
contraction on the first index. Then (3) and (4) read

    u=a₀+M[u,u]/2,
    (I−M[u,·]) v = a₀−M[u,u]/2.

The error is (I−M[u,·])(u*−v)=M[u*−u,u*−u]/2. Adding one new
row gives exact updates, with all right sides evaluated before it,

    k = D x / (1+zᵀD x),
    D⁺ = D−k zᵀ D,
    f⁺ = f+k (y−zᵀf),
    U⁺ = U+k ⊗ (γT−zᵀU).                                             (6)

Multiply by A+xzᵀ to check each identity. The denominator must be
nonzero. The algebra assumes an existing invertible base. In exact
arithmetic the storage is O(d²+d r²) and a row plus one reduced
solve costs O(d²+d r²+r³), apart from computing the action features,
the bend contractions and the physical belief write. L may be taken
as a selection of coordinates in an adapted basis. The per-row
update of M can also use Lk directly. Recomputing L times a dense U
from scratch would cost more. A large contrast dimension can make
the tensor as expensive as the original problem.

## 4. Limits, switches and an unknown bend

For a scalar motor in [−1,1], s=bᵀu and k>0, the solution is

    a=clip(s/k),     H=[s²−(|s|−k)₊²]/(2k).

For a coupled positive definite K and an identified active set A at
signs c, let F be the free coordinates and g=Bu. On that piece,

    H = cᵀg_A−cᵀK_AA c/2
        + (g_F−K_FA c)ᵀ K_FF⁻¹ (g_F−K_FA c)/2.

This follows by completing the square on F. The piece is valid when
the free solution is feasible and the active normals have the correct
signs. Each piece is quadratic in (1,u). Maintain the corresponding
augmented tensor as in (6). When an old row changes piece, add
γ (D x_i) ⊗ (new piece matrix − old piece matrix) to U, using the
current D. A piece matrix represents twice the quadratic on (1,u).
D and f are unchanged. At a boundary the adjoining valid pieces agree
in value and slope. The solution v in (4) still requires reevaluation
of the active pieces before a further step.

For exact updating one may have to retain and inspect old features.
For example with unit bends and positive distinct slopes b_i in one
dimension, the second derivative of Σ H_i(u) on u>0 is
Σ b_i² 1{u<1/b_i} away from switches. The jumps recover every
breakpoint. The functions for distinct slopes are linearly independent.
No fixed finite list of linear moments suffices for arbitrary
nonnegative real row weights and all u. Indeed a nonzero dependence
among the moment columns for sufficiently many distinct slopes gives
two different nonnegative weightings with the same moments by taking
positive and negative parts. Their sums of H differ. With unit row
weights a fixed number of continuous real statistics also cannot
encode every possible list of distinct slopes. On the open set of
strictly ordered slopes this would give a continuous injection into
lower dimension, excluded by invariance of domain. Sorted prefix
sums work in the scalar case with storage growing with the data.

Now allow affine g(u)=g₀+B u and K(u)=K₀+𝒦 u. The feature of a
fixed act in u includes −𝒦* [aaᵀ]/2. A realized row remains linear
before choosing the next act. At unique maximizers the slope of H is

    p(u) = Bᵀd(u) − 𝒦* [d(u)d(u)ᵀ]/2.

For positive definite bends and a convex feasible box, (5) obeys

    |d(q)−d(u)|²_{K(q)}/2 ≤ B_i(q,u)
       ≤ |g(q)−g(u)−[K(q)−K(u)]d(u)|²_{K(q)⁻¹}/2.                   (7)

The lower bound follows by expanding the q-objective at its optimum.
For the upper one, expand at d(u). The old first-order term is
nonpositive on feasible displacements. Complete the square on the
remaining linear term. Both inequalities hold across any number of
switches, without a margin. Thus B_i(q,u)≤M|q−u|²/2 under a uniform
positive lower bend and bounded features. For a scalar k≤0 the box
still gives H=|s|−k/2, but at a switch the quadratic bound can fail.

If one unknown positive scalar multiplies all known bends, the
interior tensor without that scalar can be read and then divided by
the common scalar. With a common unknown positive matrix K, keep
products of pairs of motor slopes, then contract with K⁻¹. Arbitrary
place-specific affine bends can require a pass over the old rows
even without limits. The functions 1/(1+t_i u) for distinct positive
t_i are linearly independent on any open interval avoiding their
poles, by clearing denominators and evaluating at the poles. For
general H, sums of its values and derivatives still suffice for (4).

## 5. What one new row asks the critic to change

For this section let A be the Jacobian F_t'(w) at a previous empirical
root w, and u=Lw. This Jacobian differs from the base A_t in (2).
Write v_i=z_i−γLᵀp_i(u), and use the corresponding v,x,e for the
new row. In the smooth case the exact evaluation step from w is

    d = (A+xvᵀ)⁻¹x e = A⁻¹x e / (1+vᵀA⁻¹x).                          (8)

It follows from F_{t+1}(w)=−x e. The last equality needs both
inverses. For a new empirical root w+Δ, exact subtraction gives

    Δ−d = γ(A+xvᵀ)⁻¹ Σ_all x_i B_i(u+LΔ,u).                            (9)

The remainder is precisely the value of changing the later choices,
transmitted through the solve. Equation (8) is the gain for the
projected moment. It is not conditioning a Gaussian prior on a
fixed linear measurement. If the old root is only approximate the
right side defining d must use x e−F_t(w). Dropping the earlier
residual need not track the same equation.

Here is one local tracking result. Let w_t be one Newton step on (2)
from w_{t−1} after adding row t. Let w#_t be a specified branch of
exact empirical roots. Assume, on the relevant segments,

    |x_i|≤B,    B_i(q,u)≤M |q−u|²/2,     ||L F_t'(w_{t−1})⁻¹||≤C/t,
    |L(w#_t−w#_{t−1})|≤D₀/t.

The last inequality follows, for example, by continuously inserting
one row from weight zero to one if the same inverse bound holds
throughout that branch and the new |x e| is bounded there. Differentiate
the equation against the inserted weight and integrate. By (5) or
(9), a_t=|L(w_t−w#_t)| satisfies

    a_t ≤ c (a_{t−1}+D₀/t)²,       c=γ C B M/2.                       (10)

Consequently tracking error is O(t⁻²) in the local basin. Explicitly
if c>0, a_{t₀}≤1/(8c) and D₀/(t₀+1)≤1/(8c), induction keeps
a_t≤1/(8c). Then a_t≤a_{t−1}/4+2c D₀²/t² and summing the geometric
recursion proves the rate. These are hypotheses on the current
solution and its conditioning. They prescribe no warm-up period or
test for selecting a root.

## 6. Turning an empirical equation into a lifetime bound

Use γ=1, with time included. Let w* represent Q* and let w_t be the
reported coefficients before acting on row t+1. Assume exact greedy
execution in the stated family. Let ε_i=e_i(w*), S_t=Σ_{i≤t} x_i ε_i,
and f₀=A₀ w*−b₀. Define the secant A_sec by

    F_t(w_t)−F_t(w*) = A_sec (w_t−w*).

One may integrate the derivative along the segment, or select a row
vector between the two endpoint supporting slopes of each H_i.
They bracket its actual increment. Consequently

    A_sec(w_t−w*) = F_t(w_t)−f₀+S_t.                                   (11)

For the issued act the Bayes gap is exactly the scalar remainder
of (5) at the current state, evaluated at (Lw*,Lw_t). This is why
the direction of the coefficient error matters. Telescoping the
optimal value over actual visits gives the expected sum of these
gaps as the loss against Bayes.

**A sufficient condition with fast coverage.** Suppose almost surely
L=R_t A_sec, ||R_t||≤C/t and the current gap ≤M|L(w_t−w*)|²/2,
with uniform constants. Suppose also

    E|x_i ε_i|² ≤ σ²,      rms(f₀)≤a,      rms(F_t(w_t))≤b.

By (1), E|S_t|²≤tσ². Apply (11), the deterministic factor bound
and the triangle inequality in mean square. For N decisions the loss
after the first is at most

    MC²/2 Σ_{t=1}^{N−1} [ σ²/t + 2σ(a+b)/t^(3/2) + (a+b)²/t² ].       (12)

There is no independence assumption between the secant and the
noise. This is logarithmic under the stated uniform bounds, and
bounded if σ=0. A residual of rms O(√t) still allows logarithmic
loss. Alternatively apply (12) to the exact roots and use (10)
to price tracking by the triangle inequality. A uniform O(t⁻²)
tracking error adds a summable cross term to the bound.

An initial decision, any periods without the premise and any failed
tapes need their own charges. The constants, including the variance
of an optimal continuation, may grow with the lifetime. A regular
Jacobian at the reported w_t alone does not give the secant premise.

**A check requiring no unknown optimum.** Let X have rows x_iᵀ.
Suppose some B satisfies B A_t=L for the *base* in (2), for instance
B=L A_t⁻¹ when available. Choose matrices C_i satisfying
ψ(s_i⁺,a)ψ(s_i⁺,a)ᵀ ≤ C_i on the feasible box. For m motors with
ψ=B_iᵀa one can use m B_iᵀB_i. Put

    G=Σ C_i,     ρ=γ ||G^½ B Xᵀ||.

All the products here can be computed from moments using XᵀX.
For two reports with differences ΔF, Δu and ΔH (the vector of
successor value increments),

    Δu = B ΔF + γ B Xᵀ ΔH,       |ΔH|≤|G^½ Δu|.

The second bound follows by evaluating each endpoint's maximizing
act at the other endpoint. If ρ<1 these imply

    |Δu| ≤ ( ||B|| + γ||B Xᵀ|| ||G^½ B||/(1−ρ) ) |ΔF|.               (13)

No inverse of G is used. This implies the same bound on the required
factor for any secant made with convex combinations of the endpoint
features. To see this, replace ΔH by J Δu, with J the matrix of
these features. Then JᵀJ≤G. The same proof works for every vector
in place of the coefficient difference. If A_t is invertible and
H defined on all of its domain, the equation in the vector of H
values is a contraction on the whole space under this condition.
The projected root then exists and is unique. With singular A_t
the estimate only establishes uniqueness of u among existing roots.

A uniform ρ<1 can be very demanding, and ρ<1 at each t is not
enough for a rate unless the whole right factor in (13) decays.
For scalar A_t=t+1, x_i=L=1 and H_i(u)=u, ρ=t/(t+1) but the
secant of F_t is just 1. Centering all successor features by common
known row offsets and absorbing those linear terms into A_t is an
exact change of representation. It can improve (13).

An alternative sufficient condition is that the symmetric part
of γ B Xᵀ J is bounded above by (1−δ)I for all needed secants J,
δ>0. Pair the Δu equation with Δu to get factor ||B||/δ.
This allows large negative feedback. A weakening of the norm test
in the row space uses the symmetric part of γ J B Xᵀ instead. If
that is at most (1−δ)I for all needed J, take the inner product of
ΔH=J B ΔF+γ J B Xᵀ ΔH with ΔH. The result is (13) with δ in place
of 1−ρ. None of these certificates is necessary.

## 7. The directions that are still used

Full coverage at rate t is particularly implausible for belief inputs
that settle during one life. The following two statements separate
what the lived rows control from the additional requirement on acts.
Use any positive definite Λ fixed before observing the tape and write

    D_t = Λ + Σ_{i≤t} x_i x_iᵀ,     M_t = −F_t(w*) = S_t−f₀.

Here D_t is a Gram matrix, unrelated to the inverse in (6).

**The exact potential for the observed rows.** Before issuing the
next observation take D=D_t, x=x_{t+1}, M=M_t and

    h=xᵀD⁻¹x,       z=xᵀD⁻¹ M.

The action and x are known before the observation. Write E_i for
conditioning through that action. Sherman–Morrison gives

    E_i |M+xε_{t+1}|²_{(D+xxᵀ)⁻¹}
       = |M|²_{D⁻¹} − z²/(1+h) + E_i[ε_{t+1}²] h/(1+h).              (14)

This follows by expanding the quadratic and using (1). Thus for
conditional variance at most σ²,

    Σ_t E[z²/(1+h)] ≤ E|f₀|²_{Λ⁻¹} + σ² E log(det D_N/det Λ).

Use h/(1+h)≤log(1+h) and the determinant lemma. At an exact empirical
root, z=xᵀD⁻¹ A_sec(w_t−w*). The paid quantity is that scalar.
If an average over next designs transfers this squared scalar to
the actual gaps, the same bound transfers. For example with
WᵀW dominating twice the gap as a quadratic form in w_t−w*, a
sufficient condition is the conditional positive semidefinite order

    E[WᵀW | past] ≤ c A_secᵀD⁻¹ E[xxᵀ/(1+h) | past] D⁻¹ A_sec,

where all terms outside the inner expectations, including the
coefficient error, are fixed given the past. Condition before
exposure of the next design only if the earlier fit is fixed then
and the martingale assumption still holds at the row. A deterministic
scalar read cannot in general control several act directions.

**Counterexample to charging only the arrived rows.** A known one-state
body pays −(a−1)²/2 with a in [−1,1] over N turns. At n turns left
let Q_w=(n/N)v + u a − a²/2 − 1/2. The coefficients w*=(0,1)
give the exact optimum with V*=0. Start at zero with A₀=I, b₀=0.
At a=0 the slope column of x vanishes. Solving (2) keeps u=0 and
adjusts only v. At u=0 the nonterminal H is −1/2. The matrix
for v has positive coefficient because the time feature decreases
to zero, so this is an exact empirical fit to the moment with its
anchor. Every command stays at zero. Features are bounded, the log
determinant is O(log N), and loss is N/2. This is a failure of the
readout, even in a body for which a better answer is available.

**Charging only what the next act uses.** Suppose the next gap is at
most |W_{t+1}(w_t−w*)|²/2. For fixed positive bend use
W=K_s⁻¹ᐟ² B_s L. For an affine unknown bend apply (7), using the
map from Δw to Δg−ΔK d(Lw_t) and the true bend at w*. An upper
bound using a lower bound on the bend is also valid. Define

    λ_{t+1} = min{ ||R D_t^½||² : R A_sec = W_{t+1} },

with value infinity if there is no such R. The norm is the operator
norm. In that case take the bound as vacuous even when the displayed
residual is zero. Otherwise, path by path, by (11),

    gap_{t+1} ≤ λ_{t+1}/2
       × ( |F_t(w_t)|_{D_t⁻¹} + |f₀|_{D_t⁻¹} + |S_t|_{D_t⁻¹} )².       (15)

Here the minimum just describes the norm of the linear read on
the range. Its minimum-norm extension is W_{t+1}(D_t⁻¹ᐟ² A_sec)†
in whitened coordinates when consistent. Empirical leverage at the
fitted root alone does not certify this factor at the true secant.

For conditionally σ-subGaussian ε_i given the issued action and
predictable x_i, simultaneously for all t with probability at least
1−β under the predictive law,

    |S_t|²_{D_t⁻¹} ≤ σ² [log(det D_t/det Λ) + 2 log(1/β)].              (16)

For σ>0, for each vector v the process
exp(vᵀ S_t/σ−vᵀ(D_t−Λ)v/2) is a nonnegative supermartingale.
Integrating analytically against a centred Gaussian of precision Λ
gives √(det Λ/det D_t) exp(|S_t|²_{D_t⁻¹}/(2σ²)). Stop it at the
first crossing of 1/β to obtain the claim. This is a proof of a
probability bound. No distribution is sampled by the agent.

If D_t⁻¹ᐟ² A_sec D_t⁻¹ᐟ² has inverse norm at most c, then
λ_{t+1}≤c² ||W_{t+1}D_t⁻¹ᐟ²||². A comparison of the *sum* of these
act leverages with lived leverage, together with bounded features
and bounded residual norms in (15), suffices for a logarithm squared
bound at fixed dimension and confidence. Such a comparison needs
evidence or structural premises. In a scalar direction with
x_i=W_i=1/√i and A_sec=D_{i−1} of order log i, λ_i is of order
1/(i log i), summing to log log N. If W_i stays one, its sum is of
order N/log N. Even when the acts are covered, cancellation between
x and the next features can make the inverse factor large.

## 8. What changes when the family is approximate

Fix any reference w° before observing the rows. Let β_i be the true
conditional mean of e_i(w°) at the issued history and act. Replace w*
by w° in (11). Use centred ε_i=e_i(w°)−β_i and add Σ x_i β_i to the
right side. Centering still needs features fixed in advance or valid
predictable definitions. Retrospective refits can break (1). For the
actual greedy choice a at state s the exact Bayes gap is

    B_s(Lw°,Lw_t)
      + [V*(s)−V_{w°}(s)] − [Q*(s,a)−Q_{w°}(s,a)].                    (17)

Here B_s is the scalar gain in (5), using the issued choice at a tie.
The last difference is signed.
It vanishes if the error is a common level at s. No sample of
the issued act alone controls it. This is distinct from the bias
that accumulated in the row solve.

For a change of features, exact reuse is possible for a known common
change of coordinates. If x_new=R x, z_new=R z for an invertible R,
L_new=L Rᵀ and y,T unchanged, transform the initial equations by
A₀,new=R A₀ Rᵀ and b₀,new=R b₀.
Then D_new=R⁻ᵀD R⁻¹, f_new=R⁻ᵀ f and U_new=R⁻ᵀU in (6).
Arbitrary feature learning is different. A terminal sample of pay one
with feature h_η(s)=1+ηs at s=1 or s=−1 gives identical stored moments
and zero miss when η=0. After the change its exact coefficient is
1/(1+η) or 1/(1−η), moving oppositely at first order. The old moments
cannot determine the new solve.

At an old root with unchanged initial equations, put hats on new
features at the same coefficients. The residual Xᵀe changes by

    (ΔX)ᵀe + Xhatᵀ Δe.

The shift of the root, if it exists, is this expression passed
through the inverse of the new secant of F, or an identified
directional read. Bound the numerator by
||ΔX|| |e| + ||Xhat|| |Δe|. On a box with m motors the change of
H from the act terms at fixed w is bounded by
√m |Δg|+m||ΔK||/2. Count any change of L in these differences,
and any change of offsets in the complete Δe. Even a zero old
miss need not remove the second
term. Norms of feature changes need fresh evaluations or justified
bounds. No unconditional transfer of a learned representation is
claimed.
