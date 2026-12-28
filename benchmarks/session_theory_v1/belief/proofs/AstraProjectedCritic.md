# What a single row needs from a critic of place and belief

**Conclusion.** For a Gaussian update the second-order read for one
row separates two symmetric matrices in the dimension of the new
observation. One measures a change in later decisions. The other is
present even for a fixed rule. For a fixed query their sum and one
trace suffice, alongside a scalar and vector. Projection reduces the size
of a query. It does not establish that a new query can be answered
from one life.

Use finite remaining time throughout. All statements are consequences
of the supplied law and conditional expectations. They require neither
a rule for exploration nor simulated futures. Equations under the
belief require a separate justification to be accurate on a real body.

## 1. Where a quadratic critic closes

A restricted case with physical steering has a simple exact answer.
Let θ be a fixed Gaussian unknown with posterior N(m,C). Suppose the
observable next place is F x + B a + Lθ + noise plus a constant.
Include all other evidence in a joint linear Gaussian row. Coefficients
may vary with time. The loadings on θ and noise laws are independent
of x,a. Expected stage pay is a quadratic in z=(x,m) and a, plus a
linear function of C. Realised pay must provide no further information
beyond the stated row. Assume unbounded controls and a strictly
negative action Hessian in every maximisation. Then

    V_i(x,m,C) = ½ zᵀH_i z + h_iᵀ z + c_i + χ_i(C).                    (1)

The next posterior covariance P(C) and the joint conditional covariance
Ω(C) of the next place and posterior mean do not depend on z or a.
The next conditional mean of z is affine in z,a. Taking one expectation
adds ½ H_next:Ω(C)+χ_next(P(C)) to the ordinary quadratic calculation.
The maximum is a Schur complement. This proves (1) by induction,
including the stage trace. The covariance correction is a scalar
function, generally nonlinear. Arbitrary terminal quadratic pay
already requires the quadratic part of (1). In this case steering
cannot change the information experiment.

Here are precise obstructions to a fixed finite linear library of
belief features with place-dependent coefficients. They do not rule
out finite nonlinear formulas on particular tasks.

* Unknown gain. The last controlled landing is (x+θ)a and pay is
  −[(landing−1)²+d a²]/2 with d>0. Writing t=x+m and l=C+d gives

      a*=t/(l+t²),             V=−½+t²/[2(l+t²)].

  For fixed C and varying x the functions of m have distinct complex
  poles. A finite linear relation, multiplied by the product of their
  denominators and evaluated at those poles, forces all coefficients
  to vanish. The value minus its quadratic expansion at zero t is
  −t⁴/[2l(l+t²)]. Using the linear response t/l loses exactly
  t⁶/[2l²(l+t²)]. Even the final decision can need C.
* Chosen precision. A row Y=aθ+independent Gaussian noise of variance s²>0
  costs k(x)a²/2 with k(x)>0. Next choose b for bθ−b²/2.
  Unconstrained actions give

      V=m²/2 + (C−s√k(x))₊²/(2C)                                     (2)

  for C>0, by taking the positive part of the optimum in a². Indeed
  the gain before cost is C²a²/[2(s²+Ca²)]. The distinct positive
  thresholds give independent functions of C by their second
  derivative jumps. The added term is precisely the cost of omitting
  learning when doing so leaves a=0.

## 2. What an incoming row asks

Condition on the current history. For Y=b+Aθ+independent Gaussian
noise of covariance R let S=ACAᵀ+R. Whiten on the positive support
and use row dimension r equal to the rank of S. In full rank notation

    z=S^{-1/2}(Y−b−Am),      U=AᵀS^{-1/2},
    Δ=M−m=C U z,             T=C−P=C U Uᵀ C.                           (3)

Here z is standard normal, M,P are the next mean and covariance,
and x'=F(Y) includes the known place and act dependence. In the rest
of this note z denotes this whitened answer. Evaluate all of the
following at x' but with the belief BEFORE the row, time already
advanced. An extension to this pairing of place and belief is a
real assumption.

    h=V,      Ψ=V_m,      H=V_mm,      D=H−2V_C,
    p=Uᵀ C Ψ,       B=2Uᵀ C V_C C U,       W=Uᵀ C D C U.                (4)

Derivatives in C use the symmetric Frobenius pairing. Then

    V(x',M,P)=h+pᵀz+½ B:(zzᵀ−I)+½ W:zzᵀ+e.                            (5)

Assume bounds M_mmm, M_mC, M_CC on the indicated derivative norms
over the intervening segments. With Euclidean vector and Frobenius
matrix norms,

    |e| ≤ M_mmm |Δ|³/6 + M_mC |Δ| |T| + M_CC |T|²/2.                   (6)

To prove it first change m at fixed C through second order, then
change C through first order, replacing V_C at M by V_C at m.
Since H=D+2V_C, the retained terms give (5). The expansion is
second order under Δ of order t and T of order t². It is not a
second-order expansion in an arbitrary joint displacement.

For τ=tr T, E|Δ|⁴=τ²+2 tr(T²)≤3τ². Therefore in conditional mean
absolute error one may replace |Δ|³ by √3 τ^{3/2} and |Δ| by √τ in
(6) with uniform derivative bounds. For a current decision made
using the resulting approximate Q, the true shortfall is at most
the solve error plus the two approximation errors at the best and
issued act. Only their signed difference actually enters.

A critic holding only h,Ψ,D misses ½ H:(ΔΔᵀ−T) if it uses ½D:T
for the quadratic term. For a fixed next task this centred term
averages to zero. More generally its mean has magnitude at most

    ½ √E|H−E H|² · √[τ²+tr(T²)]

by the conditional fourth moment. When H depends on the landing the
term can decide the sign. For example with scalar θ of mean zero and
variance C₀, let x'=aθ+noise and last pay ±x'²(θ²−C₀). Both signs
give h=Ψ=D=0 at every place at that belief, including all their place
derivatives. The first-act values are ±2a²C₀². This is a fixed way,
with no later act to optimise.

## 3. Three exact equations in the dimension of the query

Fix the matrix U as a query when moving forward. Later rows have their
own loadings. Do not replace U by the next row's loading. In this
section use the current place and belief at each turn, and the actual
posterior at the successor. Let

    l=Uᵀ(M−m),        t=Uᵀ(C−P)U,         δ=pay+V_next−V.

Assume the required envelope identities and differentiation under
the expectation through second order, including across every later
action choice. Almost-sure pointwise smoothness is insufficient.
At a smooth optimum with K=−Q_aa positive definite and Z=Q_am C U,
the terminal p,B,W vanish after all pay is counted, and

    p = E[l δ + p_next],
    B = E[(llᵀ−t)δ + l p_nextᵀ + p_next lᵀ + B_next],
    W = E W_next + Zᵀ K⁻¹ Z.                                           (7)

The first two equations also hold on evaluating a frozen history
rule. For a fixed first act and optimal later choices replace current
quantities by those for Q. Its W equation has no present response
term. Stable box faces use the free part of the act. Tie or rank
changes require separate treatment. See AstraBeliefBend for finite
information changes and AstraOneCritic for the constant-rank form.

For the first two equations let J denote remaining realised pay.
At the current belief freeze the selected rule as a map from raw
histories to acts, including its own later writes. Gaussian score
differentiation and the envelope give

    C Ψ  = Cov(θ,J),
    2 C V_C C = Cov((θ−m)(θ−m)ᵀ,J).

Work on the support if singular. The second line is a FIRST derivative
in covariance. Condition on the next row, write θ−m=(θ−M)+(M−m),
expand both covariances and project with U. Subtracting the baseline
V changes neither expression since E l=0 and E(llᵀ−t)=0. This proves
the first two lines of (7). For the third multiply the sandwich
identity for D by C U on both sides and use (I−GA)C=P, with G the
posterior gain. Thus the query is carried unchanged even when later
rows reduce the uncertainty substantially.

For just this query use G=B+W and b=tr B. Add the last two equations,
using only G_next on the right in place of B_next+W_next. Also take
the trace of the middle equation,

    b=E[(|l|²−tr t)δ+2 lᵀp_next+b_next].

Then (5) reads h−b/2+pᵀz+½ zᵀGz+e. Separating B from W is useful
for interpretation or further projections. When U is chosen by (3)
for this very act and R=0, PU=0. After observing the row the three
projected coefficients at its actual successor vanish for this U.
The fixed-act versions reduce to p_Q=E[zδ], B_Q=E[(zzᵀ−I)δ] and
W_Q=0. This does not make the pre-row coefficients in (5) vanish.
Only the resolved directions have this property.

**A switch can leave a finite charge at probability zero.** Consider
Y=θ+independent N(0,R) with scalar R>0 and a last choice |b|≤1 for
bθ. The last value is |M|. Away from the tie D_next=0, yet with no
present response and T=C²/(C+R),

    D_now=2[R/(C+R)]² φ_T(m)>0,

where φ_T is the density of N(0,T). Indeed the first value is the
Gaussian smoothing of the absolute value. Its second derivative in
m is 2φ_T(m) and its derivative in C is T'(C)φ_T(m). The missing
mass of the second derivative sits at the switching point.

More generally at a fixed act, let two smooth continuation branches
differ by g(y)=V₁(x',M,P)−V₂(x',M,P). For a regular full-rank row
density f and transverse smooth switch g=0 with integrable derivatives,
add to the pointwise W_Q recursion the positive matrix

    ∫_{g=0} f(y) v vᵀ / |∇_y g| dS,         v=Uᵀ P ∇_M g.

The denominator differentiates through both place and posterior.
At fixed y the mean derivative projected through C U is v. The
second derivative of the positive part of g contributes a unit
delta at g=0 times that outer product, by differentiating the two
regions with a moving boundary. The first derivative in covariance
has no such term. This formula describes the missing curvature. A
single sample almost surely misses the boundary itself.

**Moving the derivative off the posterior.** For this particular
act's U in (3), put Λ=Uᵀ C U and N=I−Λ. Let F(y,z) be pay at the
answer with whitened coordinate y plus the successor value at the
place reached by y with posterior m+C U z,P. The whitening in F is
always that for the original m. With fixed C and act, for any v,

    Q(m+C U v) = E_{z distributed as N(v,I)} F(z−N v,z).              (7a)

Indeed let the standardised innovation of the changed experiment be
z−v. Its physical answer has original coordinate z−v+Λ v. Its posterior
mean is m+C U z. The argument also holds on the positive observation
support in (3). Differentiate the Gaussian density and only the first
argument of F. With f=F(z,z), g=F_y(z,z), H=F_yy(z,z), this gives

    p_Q=E[z f−N g],
    (B+W)_Q=E[(zzᵀ−I)f − z gᵀN − N g zᵀ + N H N].                  (7b)

These identities use derivatives normalised by the original C U.
Derivatives in the first argument must pass through the integral
when needed. If the answer only informs the posterior and has no
direct effect on the place or pay, g and H are zero. For exact
readings N=0 and no such derivatives are needed at all. In these
cases even a switch of later act can be priced by the two moments
in (7b), followed by the B equation to separate W. Physical switches
can still affect the derivatives in y. This gives no free reading for
an arbitrary query with directions outside the current row.

The first line at a supplied act gives Zᵀ on differentiating in that
act, keeping U fixed. A baseline constant in the row is sufficient.
Where valid this is the derivative of an expectation through the write.
It is not implied by correct value levels alone.

**A one-row reading of the response.** A square of a noisy reading
of Z overstates the last term of (7), even for known K. The excess
is E[(Zhat−Z)ᵀK⁻¹(Zhat−Z)] for a conditionally unbiased reading.
Instead take any pre-row response L, for example a differentiable
learner's act response to the mean directions C U. If Zhat,Khat
are conditionally unbiased,

    E[ZhatᵀL+LᵀZhat−LᵀKhat L]
      = ZᵀK⁻¹Z − (L−K⁻¹Z)ᵀ K (L−K⁻¹Z).                              (8)

Complete the square. The estimates can share the same landing.
Changing L on that landing before forming the label or clipping
negative labels invalidates the argument. The identity concerns
the response at the specified smooth optimum with the correct Q.
Off stationarity the additional chain terms of AstraOneCritic apply.
It gives no estimator of the missing derivatives for free.

## 4. How far the approximation reaches in one episode

The relevant distance is in the directions the new decision uses.
The following statements also apply after a fixed linear projection
of θ, with the corresponding projected covariances. Any cost of
discarding other directions must be treated separately.

For any honest posterior, conditional on an episode start s,

    E_s |m_end−m_s|² = tr(C_s−E_s C_end) = τbar.
    Pr_s(max_i |m_i−m_s|≥r) ≤ τbar/r².                               (9)

Use total covariance and stop the nonnegative submartingale of squared
displacement on reaching r. Here r is simply an argument of a tail
probability. For successive conditional Gaussian writes of form (3)
the episode removes T_ep=Σ_i T_i=C_s−C_end≥0 pathwise. Suppose
tr T_ep≤B₀ on every possible episode, for example B₀=tr C_s.
Even under adaptive commands

    E_s |m_end−m_s|⁴ ≤ 3 B₀².

Indeed, with d the displacement so far and b=B₀−Σ tr T_i remaining,
|d|⁴+6b|d|²+3b² is a supermartingale. For the next Gaussian increment
with trace t its conditional fourth moment is at most 3t², and the
mixed second-order terms contribute at most 6t|d|². Replace b by b−t
and expand. This avoids conditioning on the final adaptive design as
though it had been fixed in advance.

If the new decision needs only a response to the posterior, linearise
the fixed-act slope as Q_a + Q_am Δ at the earlier belief. Suppose
the actual posterior action value is strongly concave with constant
κ>0 and the act is stationary for this approximate slope, allowing
an outward box normal. Uniform derivative bounds over candidate acts
give an RMS slope error at most

    √3 M_amm B₀/2 + M_aC B₀.                                         (10)

Add the RMS cost of coefficient or solver errors. The expected act
loss is at most this total squared divided by 2κ by the upper supporting
parabola. For one row one can use τ for B₀. When the expected loss
of acting blind to that row is at least a positive constant times τ,
the square root of the ratio of the two losses is O(√τ) under uniform
regularity. If that denominator is small or the best act switches
there is no such relative conclusion. Transport of the future tasks
is a separate issue for a multi-turn response.

For a genuinely nonlinear posterior (9) still holds. Mean and covariance
may not suffice, covariance need not decrease on every row and no
Gaussian fourth-moment conclusion follows from (9) alone. Equations
(5)–(6) require an adequate belief chart and derivatives over the
actual segment. If two posteriors with these same coordinates differ
in their action contrasts, that lost contrast remains to be charged.
No number of turns alone provides a radius of validity.

## 5. A finite check on the two parts of the read

The next two bounds use the specified joint Gaussian experiment.
They do not require smoothness in the landing. Work on the current
support, write ξ=C^{-1/2}(θ−m), L=C^{1/2}U, R₀=LᵀL, ρ=‖L‖, so that
ξ and z are standard Gaussian with cross-covariance L. Define

    d₁² = 1/det(I−R₀) − 1 − tr R₀,
    d₂² = d₁² − [(tr R₀)² + tr(R₀²)]/2.

These are finite for ρ<1. The bounds below for ρ=1 have a distinct
premise. Keep separate the change to the expected pay of the old way
and the improvement available by changing that way.

**Old way.** At each x take J_x(ξ) to be the conditional expected pay
given the body of the way selected under the original law. Freeze that
history map. Let s² be the squared norm of the part of J_{x(z)}(ξ)
orthogonal in ξ to constants, linear and quadratic functions, using
independent marginal laws of z and ξ to measure this norm. Then

    | E J_{x(z)}(ξ) − E [h+pᵀz+½ B:(zzᵀ−I)] | ≤ s d₂.                 (11)

The leftmost expectation uses the actual joint law. One may first
subtract any common function of ξ from J_x in measuring s. Its mean
error is zero. Thus (11) needs only variation with the landing.

Proof. The projected constant, linear and quadratic terms have
conditional expectation h+pᵀz+½B:(zzᵀ−I) by Gaussian conditioning,
the score identities and the envelope. For the rest, take the density
ratio of joint law to product marginals. Its squared integral is
1/det(I−R₀). To see this rotate to independent correlated pairs by
singular value decomposition. For one pair of correlation c the two
joint covariance eigenvalues are 1±c. Along an eigenaxis of variance
v the squared integral against a standard normal is [v(2−v)]^{-1/2},
by completing the square. The two axes give 1/(1−c²). The ξ-degree
zero and one terms of the ratio are 1 and ξᵀLz. The second is
½(ξξᵀ−I):L(zzᵀ−I)Lᵀ. Their squared norms are exactly the terms
subtracted in d₂². Cauchy proves (11).

If the discarded function is a sum of d products of a landing
function and a body function, a second bound is

    s √d ρ³.                                                          (12)

For singular exact rows the separated representation must hold
under the actual joint law too. Orthogonalise the body factors.
A unit function of ξ with degrees below k absent has conditional
mean given z of RMS at most ρ^k. Indeed the generating function
exp(tᵀξ−|t|²/2) conditions to exp(tᵀLz−|Lᵀt|²/2). In singular
coordinates every orthonormal Hermite product of total degree n
therefore acquires a product of n singular values. Expand in this
basis and sum the product terms by Cauchy to obtain (12). For
quadratic J_x the fixed-way term is exact at all resolutions wherever
that representation holds.

**Change of way.** This statement needs an additional assumption.
Suppose the remaining ways can be represented in a common smooth
unconstrained setting u with an interior optimum u₀(x) under the old
law. Let J_x(u,ξ) be the fixed-map conditional pay and K_x the strictly
positive negative Hessian of its old expectation at u₀. This bend is in
the setting of the whole way, which need not equal the present act bend.
Set

    f_x(ξ)=K_x^{-1/2} ∂_u J_x(u₀,ξ),   H_x=E[f_x ξᵀ],
    e_x=f_x−H_x ξ,                  sup_x E|e_x|² ≤ s₁².

Expectations here use the original marginal law. Then E f_x=0 and
W=LᵀH_xᵀH_x L by the envelope and the derivative of the optimal
response, provided the smooth branch through this very incumbent
attains the optimal value to second order as the original mean
varies. Assume the differentiated conditional payoff describes the
actual joint law even on singular support. With A²=E_z zᵀW_{x(z)} z,
the RMS error in the normalised posterior score from using H_x Lz
is at most δ=s₁ d₁. Apply Cauchy in ξ at each z to the density ratio
without its constant and linear components. For a common d-dimensional
span of the discarded body functions, δ=s₁√d ρ² is also valid by the
same orthogonal argument as (12), including the joint-support condition.

If the negative Hessian of the posterior expected pay lies between
λ₋ K_x and λ₊ K_x, with 0<λ₋≤λ₊, along the segments to the optimum
and to the feasible quadratic lower-bound step, then the mean gain
of reoptimising after the row lies in

    [ (A−δ)₊²/(2λ₊),   (A+δ)²/(2λ₋) ].                               (13)

Use the two supporting parabolas at u₀ and the triangle inequality
in L². The local prediction in (5) is A²/2. For one fixed place and
exact posterior quadratic bend K_x the linear and higher-order
score terms are orthogonal, so the error in that price is between
zero and s₁² ρ⁴/2. A moving landing can break the orthogonality.

Either sign of error is possible without the premises. For standard
normal θ and correlation ρ with the row z, let payoff be

    u[θ+λ(θ²−1)]−u²/2.

The old optimum is zero and its old-way pay is identically zero.
W=ρ², yet the exact mean gain is ρ²/2+λ²ρ⁴ by squaring the posterior
mean of the bracket. Alternatively take uθ−u²/2−λu⁴/4 for λ>0.
The same local prediction is ρ²/2. Dropping the negative quadratic
bounds the exact gain above by ¾ λ^{-1/3} E|ρz|^{4/3}, tending to
zero. A perfect model of the old way does not control the response.

## 6. Late in life

If the exact interpolation of AstraBeliefBend applies, omitting only
its nonnegative D term costs at most d_i tr T_i(b_i)/2 in the current
Bayes gap when 0≤D≤d_i I on the relevant interpolation, b_i is the
Bayes act, and the other terms are exact and maximised. The bound uses
the better act's removal. If each is at most λ times the removal at
the issued act in trace, and d_i≤d, the entire remaining expected cost
is at most dλ tr C_start/2 by telescoping. These premises can fail
when the habit shows nothing or a small uncertainty matters to many
remaining uses. A small observed removal alone is insufficient.
Dropping C entirely also changes the ordinary expectation and the
write, even on the very last task as in section 1.

The matrices in (4) reduce an individual query to row size. Answering
all possible U can still require knowledge of a full quadratic form.
An observed act gives a stochastic check of (7) under the specified
law and regularity assumptions. It supplies neither unvisited queries
nor the response at a way that never became attractive on that tape.

**A sufficient bound using the issued width.** Let Q₀ omit that
nonnegative learning term only. Suppose a maximises Q₀ and
Q₀(a)−Q₀(b)≥κ|a−b|²/2 for the better act b. Set r(a)=√tr T(a).
If r(b)≤r(a)+L|b−a| then, for dL²<κ, the turn's loss is at most

    d tr T(a) / [2(1−dL²/κ)].                                         (14)

Indeed with t=|b−a| the loss is bounded by
d[r(a)+Lt]²/2−κt²/2. Complete the square. A uniform bound on the
factor multiplying tr T(a) sums along the issued histories as above.

For a fixed R let Z_a=[A_a C^{1/2}, R^{1/2}], Π_a=Z_a† Z_a and
E=[C^{1/2},0]ᵀ. Then r(a)=|Π_a E|_F. If rank Z_b≤rank Z_a and
the smallest positive singular value of Z_a is s_a>0, one can take
L=‖C‖ Lip_F(A)/s_a, using the operator norm of C. Indeed

    r(b)−r(a) ≤ √‖C‖ |Π_b(I−Π_a)|_F
              ≤ √‖C‖ |Π_a(I−Π_b)|_F
              ≤ √‖C‖ |Z_a−Z_b|_F/s_a.

The first line splits the projection. The second follows by squaring
and using the rank inequality. For the third, use
Z_a(I−Π_b)=(Z_a−Z_b)(I−Π_b). Full row rank at the issued act suffices
even for exact observations. The argument gives no protection at a
blind act where another command opens a new direction.

## 7. What derivative is needed in a physical act?

The preceding query predicts a finite change in a value. A first
derivative of an act needs less, but its argument matters. Return to
the affine row of (3), with R fixed under an act change. Use the
actual posterior, gain G=C Aᵀ S† and innovation e=Y−b−Am. Below
dots on functions with a row argument hold the answer fixed.

**Positive independent noise.** For R positive definite let

    v=P Ψ_next,       L=2P V_C,next P,       d=b_dot+A_dot M,
    t=S⁻¹e,           s=dᵀt−tr(R⁻¹ A P A_dotᵀ).

These moments are the same ones as in (7), before projection.
In the first-derivative transport formula of AstraOneCritic the
entire write term becomes

    tᵀ A_dot v − tr(R⁻¹ A L A_dotᵀ).                                   (15)

Indeed G=P Aᵀ R⁻¹. Substitute in M_dot=P A_dotᵀt and
P_dot=−P A_dotᵀ Gᵀ−G A_dot P. Only projections on Aᵀ and A_dotᵀ
are needed. If the next place is F(a,Y) there is a second exact
form of the whole slope,

    E[ r_dot + V_x,nextᵀ F_dot + s (r+V_next−c)
       + tᵀA_dot v − dᵀR⁻¹ A v − tr(R⁻¹ A L A_dotᵀ) ].                 (16)

Here c is any pre-row scalar. At fixed Y the posterior likelihood
has mean score s. To verify (16), expand the complete conditional
likelihood score at θ=M+u,

    (d+A_dot u)ᵀ R⁻¹(Y−b−Aθ)
       = dᵀt + (A_dotᵀt−AᵀR⁻¹d)ᵀu − uᵀA_dotᵀR⁻¹ A u.

The identity uses Y−b−AM=R t. Multiply by current plus future pay,
condition, and use the two score moments of the chosen continuation.
The envelope leaves the explicit physical derivatives in (16).
Equivalently differentiate the posterior at fixed Y and use the
first-order chain rule. If F=Y and all pay is in Y this needs no
place derivatives at all. Even then it does need the matching moments
at the successor. Small R can amplify estimation errors. Cancelling
A P=R Gᵀ algebraically prior to evaluating a product can help only
when the coefficients respect this structure. Replacing R⁻¹ by R†
at a singular R is generally incorrect.

**Exact rows and a held code.** Separate the carried state ξ=(place,
held memory) from the law ν judging it. Let J(ξ,θ) be subsequent pay
under the specified continuing program, averaged over remaining
disturbances conditional on the body. Write

    H(ξ;ν)=E_ν J(ξ,θ),            p(ξ;ν)=Cov_ν(θ,J(ξ,θ)).

Let ξ=Γ(a,Y) contain every route by which a,Y affect the future.
For the posterior ν given the actual row and M=E_ν θ, the slope is

    E[ r_dot + r_Yᵀ d + H_ξ·(Γ_dot+Γ_Y d)
                      + (p_ξ Γ_Y):A_dotᵀ ].                          (17)

Differentiate before conditioning, at fixed θ and independent
noise, using total row velocity d+A_dot(θ−M). The derivative of the
conditional pay J in ξ then gives both moments. This requires
legitimate differentiation through the physical transition and
continuing program. There is no inversion of R in this identity.
The derivatives in ξ keep ν fixed. The conditional law need not
be Gaussian for (17). Any part of the next state outside ξ that
can affect future pay would add its own derivative.

At a regular optimum suppose the held code is (m̃,C̃), the judging
law is N(m,C) and setting the code equal to the judging coordinates
implements the optimum for all nearby laws. Assume the smooth
extensions for the following equalities. On that diagonal,

    H_code=0,      H_x=V_x,       p_x=C Ψ_x,       p_m̃=C D.            (18)

Indeed p=C H_m by the score formula and V_m=H_m by the envelope.
Differentiate the latter identity along the diagonal to get
V_mm=H_mm+H_{m,m̃}. The frozen rule satisfies H_mm=2H_C, and
H_C=V_C. This proves (18). Hence (17) gives precisely the mixed
and learning terms of AstraBeliefBend. In (17) the covariance is
differentiated in the held code, not along changes of judging belief.
On a singular stratum one needs the derivatives actually used in
(17) or a justified extension for (18).

A single exact-row tape need not supply them. Let X,Z be independent
standard normals, Y=X+aZ, next place Y, last pay ±(X−Y) Z. At a=0
all posterior moments of that pay are zero for either sign, and the
partial slope of expected pay in place at fixed posterior is zero.
Yet the two mean pays are ∓a. The missing derivative is the covariance
with Z differentiated in place at fixed judging law. No clipping or
normalisation of a zero observed covariance can recover it.

## 7. Two later additions (Astra; rederived by hand by the lead)

**No derivative of the belief in the row's own directions.** With U from
(3), Λ=UᵀCU and N=I−Λ, let F(y,z) be the pay at whitened answer y plus
V(place at y, m+CUz, P), with C and the issued act held fixed. Shifting
the prior mean to m+CUv makes the whitened answer z−Nv and the next mean
m+CUz with z~N(v,I), so Q(m+CUv)=E F(z−Nv,z). Differentiating at v=0,
with f=F(z,z) and g,H_y the first and second derivatives of F in y,

    p_Q=E[z f−N g],
    (B+W)_Q=E[(zzᵀ−I)f−z gᵀN−N g zᵀ+N H_y N].

For an exact read N=0 and both are averages of the lived row with
polynomial weights, valid even if a later best act jumps. Kinks in the
place need their own justification when N is not 0.

**Late life without comparing unplayed acts.** Let a maximise the kept
terms Q₀, with Q₀(a)−Q₀(b)≥κ|a−b|²/2, let the omitted term lie in
[0, d r(b)²/2] with r=√tr T, and let r(b)≤r(a)+L|b−a|. If dL²<κ the
current loss is at most d tr T(a)/[2(1−dL²/κ)], by maximising
d(r+Lx)²/2−κx²/2 over x. Along a life these sum through Σ tr T≤tr C.
With F_a=[A_a C^½, R^½] of full row rank one may take
L=‖C‖ Lip(A)/σ_min(F_a).
