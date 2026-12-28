# What an anchored value row can say about an act

The worth of a held way p is a sum of its later pays. This puts the
prior on the step law. A level fit earns its interpretation only if it
represents those sums. The tests below distinguish uncertainty in the
steps, the geometry of the observed equations and sensitivity of the
particular act being judged.

## Premises and conventions

Fix one deterministic body and a deterministic held way p. Time to go
is part of the state in finite life, with terminal value fixed and
g=0. For the average-pay equations assume a common gain g in the class
being compared, a finite differential value V with a chosen reference,
and vanishing signed boundary terms wherever a series is used. There
are no artificial edges across resets. Multiple unknown gains need
separate nuisance columns. All smoothness bounds below are additional
premises, possibly local to the indicated chords. The exact finite-row
identities do not require smoothness. For random actions under p or
random transitions the Bellman identity is for conditional means. A
single realised landing cannot generally be substituted as an equality.

The actual row at x has command a and output Y_a=(r_a,F_a). Subscripts
on r,F label commands. Derivatives in the act are written with ∂. The
unobserved output under the held command p(x) is Y_p. A step predictor
gives the anchored read

    Ỹ_p = Y_a + (Ŷ_p − Ŷ_a).                                         (1)

Its error is exactly the predictor's difference of errors. All errors
common to the two outputs cancel. The estimated landing must be in the
domain of the value function or a stated extension. Bounds on slopes
must apply on the same domain, including the required chords. Under a
joint Gaussian forecast made
before the observation the exact mean after it is instead

    Ŷ_p + C_pa C_aa⁺ (Y_a−Ŷ_a),

where ⁺ is a Moore–Penrose inverse. The change to coefficient I costs
(I−C_pa C_aa⁺) C_aa (I−C_pa C_aa⁺)' in excess error covariance. This is
zero exactly when C_pa=C_aa, or Cov(Y_p−Y_a,Y_a)=0.
A predictor already conditioned on the row cannot read it again as
independent news. Formula (1) remains an algebraic comparison.

## 1. Which levels the step law implies

On a string of N actual transitions write v=V(x_N), l_i=N−i and
L_{ij}=1{j≥i}, indexing rows 0,…,N−1. Define

    b_i=r_p−g,    Δr_i=r_a−r_p,    j_i=V(F_p)−V(F_a),
    A_i=Δr_i−j_i.

For the actual incidence D₀ of each place minus its actual successor,

    D₀ V=b+j,     D₀ V+A=r_a−g=b+Δr,
    V=L(r_a−A)−l g+1 v.                                               (2)

The left side in the last line lists the N levels before the end.
Thus after seeing the pay and landing tape their covariance is

    [−L,−l,1] Cov(A,g,v | tape) [−L,−l,1]'.

Before seeing the pays the first column block is L with the joint
covariance of (r_a−A,g,v) conditional on the edge geometry. On a string
actually following p, A=0. With g known and the end anchored, all the
levels on that string are known after the pays. Prior to seeing the pays
a low frequency in b can be amplified greatly. On a deterministic cycle
the gain removes the average of b, and a nonconstant Fourier component
of angular frequency ω acquires variance multiplier 1/[4 sin²(ω/2)].

On other commands j enters the two heads with opposite signs. A
history of rewards can be perfectly explained without directly reading
j. Setting j=0 in the sum amounts to equating two different successor
values. The law of the landings and the ties between levels must fill
the gap. Even if a new landing can take only known names x_i, its
conditional expected worth is

    Σ_i Pr(F=x_i | tape) E[V(x_i) | tape,F=x_i].

Evaluating the unconditional mean level at a mean landing discards both
the dispersion and the change of information on landing.

A special cheap case follows from (2). If conditional on the geometry
all these readouts are affine in a common Gaussian latent of dimension d,
the per-scalar innovation updates its covariance in O(d²). Keep prefix
sums of the coefficients of b+j in O(d) additional work per row.
Any two path levels then differ by the subtraction of two prefixes.
The joint law must impose the zero sum of b+j around each actual loop
and the terminal constraints. Informative landings need their own
likelihood. A generic nonlinear network has no such exact closure.

## 2. The operator that is actually fitted

Let y_i=F_p(x_i), ỹ_i=F̃_p(x_i) from (1), and D_i be the signed mass
δ_{x_i}−δ_{ỹ_i}. For a fitted level h and gain ĝ write

    z=V−h,                   δ̃_i=r̃_{p,i}−ĝ−D_i h,
    e_i=r_{p,i}−r̃_{p,i}+V(y_i)−V(ỹ_i).

Subtract the two equations. At every recorded row, exactly,

    D z = δ̃ + e − (g−ĝ)1.                                             (3)

The numerical miss δ̃ can be evaluated on fresh rows. The true held
step error e is usually unobserved. Under Lip(V)≤L_V it is bounded by

    |e_i| ≤ |r_{p,i}−r̃_{p,i}| + L_V |y_i−ỹ_i|.

Another possible anchoring reads V(F_a)+V(Ŷ_{F,p})−V(Ŷ_{F,a}),
where Ŷ_{F,p} denotes the forecast landing. It differs
from V(ỹ_i) by at most

    Lip(∇V) |F_a−Ŷ_{F,a}| |Ŷ_{F,p}−Ŷ_{F,a}|,

by integrating the difference of gradients along the same displacement.
Contacts can invalidate that bound.

With fixed gain the null space of D consists of constants on each
undirected connected component of the endpoint graph, plus arbitrary
values outside it. A fixed terminal or reference removes the constant
there. With gain free the null pairs (c,z) satisfy Dz=−c1. A nonzero
c is possible precisely when 1 lies in the range of D after imposing
the anchors. Without anchors this says that every signed circulation
has zero total signed length, by orthogonality to ker D'. Multiple
fixed zero anchors can be identified with one common reference for
this test. If every successor is a distinct unanchored new leaf, its
level can absorb its row with no constraint on the source levels.

**Smoothness need not rescue the fit.** Start at x=0, age 0. Take n
motion steps x⁺=x+a with zero pay, then terminal pay β(x−1), β=±1.
The tape has command h₀=1/n, hence x_i=i h₀ and terminal pay zero.
The held command is zero. Every held landing is known exactly at
each recorded place and is h₀ from the logged successor at that age.
Both affine levels β(x−1) and the zero fit pass every anchored row.
Start error of the zero fit is n h₀=1 and true command slopes are ±1.
With terminal pay β(x−1)²/2 even the first derivatives of the physical
outputs on all recorded rows agree, while the initial command slopes
at the held command zero are ∓1. A
bounded smooth extension outside the relevant interval can be used.
There is no bound charging just one landing gap under smoothness alone.
All lived commands are equal here. Walks with different commands would
end at different places, and their end pays would show β.

## 3. A certificate on a specified contrast

Let ℓ be a signed level contrast of mass zero, and let w be any weights
on the recorded rows with 1'w=0 when gain is unknown. If Lip(z)≤L,

    |ℓ z − w'δ̃| ≤ Σ_i |w_i| |e_i| + L ||ℓ−D'w||_{Lip*}.                (4)

The last norm is the distance for transporting the positive mass
to the negative mass at unit cost per unit distance. The proof is
to subtract w'Dz, use (3) and apply the definition of the dual norm.
If the gain cannot be cancelled, add |1'w| |g−ĝ|. At different ages
take the norm separately and require cancellation of constants at each
unanchored age. With e=0, the smallest geometric bound over such w is
sharp for the homogeneous null space and a Lipschitz constraint. On
the finite endpoints it is the dual distance to the span of those
constraints, by extension of a bounded functional from the null space.
For sharpness include evaluations at any fixed zero-error anchors in
that span. Equivalently one may add free signed masses on those anchors
and balance the mass within each age before taking the dual norm.
A scalar Lipschitz extension to the full space preserves its constant.

For the geometric term only the remaining signed endpoints count. A
string with exactly matched internal ends pays there for the two outer
ends, and besides for |w_i||e_i| on every row. Unmatched joints each
leave a gap. Gaps cancel only when they lie over each other with opposite
sign. At different places they add even if their signs differ. In §2
all the gaps have the same sign and the n charges really add.

## 4. The corresponding bound on an act slope

At a given act, y is the true landing, c the landing used for the
read, q and q̂ their derivatives in a supplied unit command direction.
Freeze the observed anchor when differentiating the step predictor.
Set

    u=∂r+q'∇V(y),            û=∂r̂+q̂'∇h(c),
    E_a=|∂r−∂r̂| + L_V |q−q̂| + Lip(∇V)|q̂| |y−c|.

Assume the differentiability needed at the queried act. The derivative
error differs from q̂'∇z(c) by at most E_a, by adding and subtracting
q̂'∇V(y) and q̂'∇V(c). Use row weights w as in §3, with net endpoints
m=D'w cancelling at all ages outside the queried successor age.
Fixed terminal endpoints can be discarded as z is zero there. Require
mass zero at the queried age. Put

    t=Σ_v m_v(v−c),       d₂=Σ_v |m_v| |v−c|².

If |∇z|≤L and Lip(∇z)≤B in a common chart covering the required chords,

    |u−û−w'δ̃| ≤ E_a + Σ_i |w_i| |e_i| + L |q̂−t| + B d₂/2.              (5)

Indeed expand z(v) once around c *after* combining equal endpoints.
The constant drops out, the linear term is t'∇z(c), and summing the
remainders gives the stated bound. If t=q̂ and all net endpoints lie
within distance h₀ with |m|₁≤C/h₀, the last two terms together cost at
most BC h₀/2, once. An even tighter charge pairs positive endpoints v
and negative endpoints with equal mass and integrates along their
chords. Write v⁺, v⁻ for such a pair. The charge per unit paired mass is
at most

    B |v⁺−v⁻| ∫₀¹ |v⁻+τ(v⁺−v⁻)−c| dτ,

or the earlier B(|v⁺−c|²+|v⁻−c|²)/2, whichever is smaller. This uses
only the fundamental theorem of calculus.

**An exact check for fixed features.** If z=ϕ'θ, form X=Dϕ and
d=∂ϕ(c) q̂, with the derivative matrix mapping place displacements
to feature displacements. The condition is X'w=d, with 1'w=0 if
needed. This is a range test and a linear solve. A mismatch costs
the support of the unknown coefficient error in direction d−X'w.
For a fixed linear head with nuisance columns Z (including free
action terms or gain), whiten all columns together. Let
G=X'(I−Π_Z)X. After minimising over the nuisance coefficients, the
least possible increase in unnormalised squared residual to change
a fitted scalar contrast by Δ, from the least-squares optimum, is

    Δ²/(d'G⁺d)   when d≠0 is in range G, and zero outside that range.

This follows by projection and completing a square. For an augmented
prior use the augmented matrix and label the resulting precision as
including the prior. A changing feature map or another admissible
body can reintroduce directions missing from this test.

### Near endpoints amplify some errors

For exact moment matching in a ball of radius h₀,

    |q̂| ≤ h₀ |m|₁ ≤ 2 h₀ |w|₁.

Thus a uniform independent absolute row allowance ε incurs at least
ε |q̂|/(2h₀) in the worst case for that linear read. More strongly
take a one-dimensional coordinate in the direction of q̂ with c=0,
and assume only |z'|≤L and Lip(z')≤B, B>0. The derivative

    z'(x)=(a−B|x|)₊,          a=min(L,√(B ε))

gives total oscillation a²/B≤ε. Both signs of z agree with all zero
reported differences within those errors, however dense the endpoints,
and their queried slopes differ by 2a|q̂|. Conversely a centred
difference over ±h₀ costs at most |q̂|(B h₀/2+ε/(2h₀)). Oppositely
directed rows with opposite weights cancel a free gain. This attains
the square-root bound at h₀=√(ε/B) if those rows are available, or the
zero read attains L|q̂| when that is smaller. Here one row joins the two
ends. If a stretch of N rows is needed, each with its own allowance ε,
the same choice gives |q̂|√(B N ε). The part E_a of (5) is extra in every
case. This is a comparison of information, with no radius prescribed to
the agent.

The allowance matters. Suppose the row errors are Kβ and the direct body
error at the query is j'β, with one common centred uncertainty β of
covariance C. Both carry their sign as in u−û−w'δ̃, so together they
have squared width

    (j+K'w)' C (j+K'w).

This is linear in β only for a given V, since V's gradient enters both K
and j. With V uncertain too it holds to first order around the fitted V.
The smoothness terms of (5) come on top. The two contributions may cancel,
or add. Bounding each alone can therefore be arbitrarily loose. When a weight or feature has been selected from
the data, width calculations require the corresponding conditional law.

## 5. The same test through visits

For a true held step, define ε_i=r_p+P_p h_{i+1}−h_i in a finite life.
Let ν_j be the signed change, per unit perturbation of the initial act,
in the distribution j turns later with p held thereafter. Use a finite
difference of two laws for a finite contrast, or a weak derivative on
the residuals when it exists. For h with the true terminal convention,

    u−û = ∂[(r−r̂)+(P_a−P̂_a) h_next] + Σ_{j≥1} ν_j ε_{i+j}.            (6)

The first term means the derivative of the entire bracket, with h
held fixed. Indeed V−h=ε+P_p(V−h)_next, and substituting repeatedly
in the first-step difference telescopes. In the average case constants
vanish against the signed law. Require a vanishing tail and a convergent
sum for the infinite identity. If h is exact on a set of anchors the
same proof can stop there, using the derivative of visits killed at
first hitting those anchors. Killed visits may have changing mass.
Retain the true gain subtraction then. To use zero-mass bounds one
can pad the stopped walk at a common absorbing point of zero residual,
provided the stated norm bounds hold there as well.

If ||ν_j||_{Lip*}≤C ρ^{j−1} with 0≤ρ<1 and Lip(ε)≤E_x, the second
term is at most C E_x(1−ρ^{H−1})/(1−ρ) with H turns remaining. Use
oscillation of ε if the response is in total variation (half the mass
norm for a signed measure of mass zero). The useful memory is a sum
of these norms. With an approximate step law the spatial variation of
its one-step discrepancy includes the error of the landing acting on h.
An imperfect solve also contributes its own spatial residual. Even
linear x⁺=ρx+a, p=0, r=x has u=1/(1−ρ) over an infinite continuation.
Converting an error in ρ to an error in u can therefore cost two
powers of the memory length.

At a single deterministic start, a Wasserstein derivative can reproduce
the growing tangent, and a total variation derivative may not exist.
For an average over real starts or disturbances, cancellation is possible
before taking the norm. Fast return to a familiar set does not imply
small derivative response. The transition x=a followed by the single
pay ε sin(Mx) and reset has slope εM at zero for any M.

The signed visit laws in (6) generally are not known from the tape.
Equations (3)–(5) are finite checks of what that tape can represent
without them. They leave explicit the counterfactual held output,
the local act derivative of the body and the unrepresented changes of
level. Fresh misses on the acted rows alone cannot certify those terms.

## 6. How a fresh random command can check the held residual

Here it is the error as a function of the act that has to be readable.
Before the recorded act is drawn, freeze the current place, the held
command p there, the critic h, the prediction Ŷ, the act functions ϕ,
the issued law and any multiplier. An agent that writes every turn thus
tests, on each row, the way and critic it held just before that row. An
average over rows speaks of that sequence, not of the last way. For this
section let
Y(a) be the scalar r_a+h(F_a), and write e(a)=Y(a)−Ŷ(a). For a supplied
vector of act functions ϕ, let G=E[ϕ(a)ϕ(a)'] under the actual issued
law conditional on everything frozen above. If ϕ(p) lies in range G,
put

    w_p(a) = ϕ(p)' G⁺ ϕ(a),
    J_p(a) = Ŷ(p) + w_p(a) [Y(a)−Ŷ(a)].                               (7)

Then E J_p−Y(p)=E[w_p e]−e(p). This vanishes if e is in the span of
ϕ. In particular the forecast can be arbitrarily bad in that span.
Every linear weight exact on those functions must satisfy E[wϕ]=ϕ(p).
The difference of any such weight and w_p is orthogonal to the span,
so w_p has the least second moment, ϕ(p)'G⁺ϕ(p). If the range fails,
two functions in the span agree almost surely when issued and disagree
at p. This is an identification result. Minimum weight norm need not
give minimum variance when the errors differ by act.

For all monomials of degree at most two, an unclipped Gaussian draw
a=m+Σ^{1/2}z in J act dimensions with Σ positive definite gives, putting
now b=Σ^{−1/2}(p−m),

    w = 1 + b'z + ½(bb'−I):(zz'−I),
    E w² = 1 + (J+|b|⁴)/2.

Here : is the sum of corresponding matrix products. The normal linear
and centred quadratic functions are orthogonal. For symmetric A,B,
the inner product of A:(zz'−I) and B:(zz'−I) is 2 tr(AB). This proves
both the moment equations and the norm. In a supplied act direction v,
let k=Σ^{−1/2}v. The slope weight and its squared norm are

    ∂_v w = k'z + (k'z)(b'z) − k'b,
    E(∂_v w)² = (1+|b|²)|k|²+(k'b)².

These are derivatives in the test act with the critic, the recorded
law and the continuation fixed. An unobserved derivative direction needs
its own range test, with ∂_v ϕ(p) replacing ϕ(p). For a deterministic
command this generally fails.

**Acts clipped to a box.** The body sees only the clipped act. Use it in
ϕ and use its own moments in G, atoms at the limits included. The
unclipped formula above is then biased, even for a miss linear in the
clipped act. With independent joints the quadratic weights come from each
joint's first four moments. Let q be the chance that all joints issue
exactly p, for instance p at a corner of the box. Then the weight 1{a=p}/q
reads e(p) exactly for *any* miss, kinks included, with squared norm 1/q.
The least-norm quadratic weight never has a larger one. For six independent
joints of spread σ before clipping, σ small beside the box, p at the limit
in each:

    mean of the draw    chance at limit   value E w²   slope in one joint
    at the limit             .500            8.28           25/σ²
    1σ beyond                .841            1.97           88/σ²
    2σ beyond                .977            1.10          890/σ²
    3σ beyond                .999            1.01       23,000/σ²
    (six free joints, p=m)                   4               1/σ²

If p lies inside while the draws sit at the limit the value is dear too,
and with no draws inside the range test fails. At a limit the slope is
the one-sided slope into the box.

The slope column asks to tell an unknown bend from the slope with acts on
one side only, with all six joints at limits. With only one joint at its
limit and the others free it is 18/σ². Two easier questions cost less.
If the miss is linear in the clipped act the cost is one over its
variance: 2.9/σ² centred on the limit, 175/σ² when 2σ beyond. The slope of
the spread-keeping way's mean in its own centre needs no shape at all. The
score, averaged over draws that issue the same act, has squared norm
.82/σ² centred on the limit. But this is another quantity: clipped draws do
not move, so a constant act slope β appears as β times the chance of being
inside, .5 there and .023 when 2σ beyond.

For a thrice differentiable e with third derivative norm bounded by M
on the chords, Taylor expansion around p gives

    |E J_p−Y(p)| ≤ M sqrt(E w² E |a−p|⁶)/6.

The same argument for the derivative replaces w by ∂_v w. For a
finite checked set the exact bias on each query remains the difference
between the moment prediction and the true error there. A kink in the act,
as at a contact, has no finite M and can bias the read by any amount.
Neither a
small empirical residual nor a fit on other acts bounds that difference
under arbitrary fixed miss.

Subtract h(x) and the claimed gain from (7) to check the held Bellman
residual in expectation. If the test inputs and multipliers are chosen
before each command, the errors centred at E_i[w_i e_i] form martingale
differences. That centre equals e_i(p) only without bias.
For predictable multipliers λ_i their summed variance is exactly

    E Σ_i λ_i² [E_i(w_i² e_i²)−(E_i w_i e_i)²].

This conditions on the actual body, with deterministic outputs given
the act. The test uses only recorded outcomes. No future endpoint
weight chosen using the row itself is predictable in general. In
particular the geometric weights in (5) need not be eligible. An old
row can be used as a deterministic equation in (3) without being an
unbiased retrospective check of the currently selected policy.

The two kinds of check do not compose. This section reads e_i(p_i) at
places lived, right on average over draws, with an error on each row that
is as large as w_i e_i. The bound (5) needs a size |e_i| on each row it
joins, or their signed sum under weights chosen after the stretch is
known. An average near zero gives neither, since errors of opposite sign
cancel in it. Nor does it speak of places not lived, nor of the act slope
of the body at the query. Passing both is not a bound on the act slope.

## Referee's notes

*Judged: the version with sha256 beginning 9e69f38617ba. Derived by hand;
the weights, their norms, the clipped cases, the centred difference and
the shared width were also computed on small cases of known law.*

- **Sound as it stood:** (1)–(7), the best affine read, the walk, the
  null space with free gain, the lower limit and the read that meets it,
  the least-increase formula, the visit identity, the Gaussian weights and
  both norms, the Taylor bias and the summed variance.
- **Added:** gaps at different places add; the price of a stretch of N
  rows; V's gradient in the shared errors; the clipped case; what is
  frozen, and which way is being tested; why the checks do not compose.
- **Letters changed:** K and β for the shared errors (they were E and b),
  J for the number of act dimensions, k for the scaled direction in §6,
  v⁺ and v⁻ for paired endpoints. b is r_p−g in §1 and the scaled
  distance p−m in §6.
- **Not shown:** that a real body's miss is near quadratic in the act over
  the spread of the draws, or any bound on L, B or the size of e.
