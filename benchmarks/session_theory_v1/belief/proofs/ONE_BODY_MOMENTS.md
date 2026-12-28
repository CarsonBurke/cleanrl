# Finite pay under one uncertain body

A fixed way of acting in a shared linear body admits an exact finite
calculation. One matrix of uncertain gains is held through the entire
future. The mean of its repeated effects generally differs from the
repeated effect of its mean. The full calculation below uses only the
posterior parameters. It requires no generated paths or fitted future
values.

There are two restrictions. First, conditional means of the measured
features must close for the declared way. Second, the exact evaluation
in sections 2–5 is for a matrix-normal law on those means. A known
bound on the physical features can *exclude* such a law. Sections 6–7
explain the resulting limitation and the extra information needed to
price learning.

## 1. The meaning of the row

Let H include everything needed to specify the continuing experiment,
including the learner's weights if the way uses them. Take fixed
column features φ(H) of size r, X=χ(H,a) of size d and observed
Y=(pay,γφ(H⁺)). For the same body Θ throughout, suppose

    E[Y | past, a, Θ] = Θ' X,       E_π[X | past] = D φ(H).              (1)

Here D is known for the declared way. Its coins are independent of
the unknown body given the past. Include a constant feature or known
offsets where needed. If a next state is terminal use zero succeeding
features. The second equality and any subsequent use of (1) must hold
on the histories relevant to the comparison. A regression that holds
only after pooling different histories can fail on the next turn.

Use a matrix-normal posterior with mean M and separable covariance
Cov(Θᵢⱼ,Θₖₗ)=Cᵢₖ Σⱼₗ. One example producing exactly this family has
centred conditional Gaussian row noise of covariance s²Σ, with s
known before the row and the other observations ancillary given the
row. Predictable actions are allowed. Put

    S_row = s²+X'CX,       e=Y−M'X.

The predictive law is Gaussian with mean M'X and covariance S_row Σ.
Score it before reading the row. Conditional Gaussian projection gives

    M⁺ = M + CX e'/S_row,     C⁺ = C − CX X'C/S_row.                   (2)

This costs O(d²+dr+r²) per row including a quadratic-form score with
a fixed factorisation of Σ. Singular cases use the actual observed
support. For a deterministic row with S_row=0 the prediction has to
hold exactly, and a matching repeat supplies no new information.
Additional observations that carry news about Θ need their likelihood
too. A fixed residual at a fixed input cannot be counted as fresh
independent noise at every visit.

For the evaluation write

    Z=D'Θ=[b+η, A+E],       E[Z]=[b,A],
    S=D'CD,                  Σ=[σ  s']
                               [s   T].

Here s in the block matrix is an r-vector, distinct from the scalar
noise scale in (2). All discount factors are already in the landing
columns. For each body, induction on the remaining life gives the
expected pay from H as φ(H)'v_n, with

    v₀=0,        v_{n+1}=b+η+(A+E)v_n.                                (3)

The same η,E occur each time. The object wanted now is m_n=E[v_n].
The expectation is conditional on the tape available now. A future
policy decision is already in (3) only if the declared way makes
that decision and (1) covers it.

## 2. Exact answer for every finite length

Use a formal variable z, and truncate through degree N−1. Write

    R=(I−zA)⁻¹,   u=Rb,    U=R S R',   q=s+z T u.
    W₀=U,         W_{j+1}=U[2(j+1)T W_j + tr(T W_j) I].

Then the answer is

    (1−z) Σ_{n≥1} z^{n−1} m_n
        = u + Σ_{j≥0} z^{2j+1} W_j q.                                (4)

Only 2j+1≤N−1 contributes. Division by 1−z amounts to a cumulative
sum of coefficients. In particular σ drops out, since conditional
pay enters (3) linearly. Its correlation s with the next features can
matter even at the second turn.

To apply U to any matrix series H write, starting with zeros,

    Y_k = H_k + A' Y_{k−1},          X_k = S Y_k + A X_{k−1}.

The result X is U H. A pass for each j gives O(N² r³) arithmetic
and O(N r²) working space. Accumulate the shifted W_j before multiplying
by q once. These are arithmetic counts. They make no promise about
roundoff for ill-conditioned or very large moments.

### Proof

The following Gaussian integrations are identities for polynomial
coefficients. No random integral is needed in the evaluation.

First take a general square matrix B, near an invertible reference
with positive determinant. Let L be the contraction of the second
derivative in B with the covariance of a centred matrix-normal
perturbation, having row and column factors S,T. Write

    R=B⁻¹,  U=R S R',  x=Rζ,  ζ centred Gaussian with covariance S,
    w=x'Tx.

Apply dR=−R(dB)R twice. Using E[Δ H Δ]=S H' T for a perturbation Δ
with those factors gives

    L log det B = −tr(TU) = −Ew,
    Lx = 2UTx,       E_Δ[(dx[Δ])(dx[Δ])'] = w U.

The second and third identities hold at fixed ζ. The second-order
chain rule applied to w^k, then Gaussian integration by parts in x,
give

    L E w^k
      = 2k E[tr(TU) w^k + 2k x'TUTx w^{k−1}]
      = 2k E w^{k+1}.

For the last step apply E[x f(x)]=U E[∇f(x)] component by component
to Tx w^k. Thus L^k log det B=−2^{k−1}(k−1)! E w^k for k≥1.
Gaussian pairing contracts the Taylor series of a function in B
by exp(L/2). More explicitly, first include a formal perturbation
amplitude ε and use exp(ε²L/2). Odd degrees vanish and the number
of equal pairings of degree 2k is (2k)!/(2^k k!). Consequently

    exp(ε²L/2) log det B
      = log det B − Σ_{k≥1} ε^{2k} E w^k/(2k).

Differentiate in the *unrestricted* B with S,T held fixed and
transpose the gradient. This gives the Gaussian contraction of the
inverse,

    R + Σ_{k≥1} ε^{2k} E[w^{k−1} x x'] T R.                            (5)

Now use the block substitution

    B = [ I−zA  −b ],   row factor = diag(S,0),
        [  0     1 ]
    column factor = [ z²T   z s ].
                    [ z s'   σ  ]

The top of the last inverse column is (I−z(A+E))⁻¹(b+η) under the
perturbation with the appropriate simultaneous sign, which leaves its
Gaussian law unchanged. The auxiliary x has zero last entry. Its upper
part has covariance U=R S R' in the r-dimensional notation of (4).
The upper part of the last column of the column factor times the
unperturbed inverse is zq. Each w contributes z². Therefore at each
fixed power of z only finitely many powers of ε survive. Set ε=1.
Equation (3) sums to (4) with

    W_j = E[(x'Tx)^j x x'],        x of covariance U.

Integration by parts in x gives precisely the stated recursion for W_j.
Equivalently the exponential generating series of the W_j is

    Σ y^j W_j/j! = det(I−2y UT)^−½ (I−2y UT)⁻¹ U.

All the steps extend to singular covariance factors coefficient by
coefficient. The formal derivatives do not assert the existence of a
Gaussian expectation of a logarithm or a real matrix inverse.

## 3. A low-cost approximation and what it omits

Starting with both vectors zero, keep

    m̃_{i+1}=b+A m̃_i+S p_i,           p_{i+1}=s+A' p_i+T m̃_i.           (6)

The cost is O(r²) a turn. To see it directly, project (3) at every
step onto constant and linear Gaussian terms. The retained linear
term at i is Σ_{k<i} A^{i−1−k}(η+E m̃_k). Left multiplying this by
E and averaging gives S p_i. The centred quadratic term is orthogonal
to the constant and linear terms and is discarded. At later turns its
products with new occurrences of the same E can contribute again.

Eliminating p from the generating series of (6) gives

    (1−z) Σ z^{n−1} m̃_n = u + Σ_{j≥0} z^{2j+1} (UT)^j U q.

It keeps all terms with two random factors and part of the higher
orders. The first error, of order S², is the coefficient of z^{N−1}
in

    z³ [ U T U + tr(TU) U ] q /(1−z).                                 (7)

This follows by subtracting UTU from W₁. The first error can be
small by cancellation. It alone does not certify the remainder.

## 4. A finite error bound

Use Euclidean norms for vectors and induced norms for matrices.
Set a=||A||, c=||S||, τ=||T||, χ=|s|, B₀=|b|. Define the scalar
polynomial or series R₊ by R₊(z)=Σ_{k≥0} ||A^k|| z^k, or use the
simpler majorant 1/(1−az). Then

    |m_N−m̃_N| ≤ [z^{N−1}] (χ+z τ B₀ R₊)/(1−z)
                    × Σ_{j≥1} z^{2j+1} (c R₊²)^{j+1}
                       [ ∏_{l=1}^j (tr T + 2l τ) − τ^j ].              (8)

All products on the right are inside the coefficient extraction.
Multiply by |φ| to bound a value error. Only finitely many powers are
needed. For a scalar answer one may retain the leading vector (7)
exactly and apply (8) starting at j=2 to the remainder.

To verify (8), let P_j=(UT)^j U. The coefficients of U in norm
are bounded coefficientwise by c R₊². The W recurrence and
|tr(TW)|≤tr(T)||W|| give the product bound for W_j. For the
difference use

    W_{j+1}−P_{j+1}
       = U T [2(j+1)(W_j−P_j)+(2j+1)P_j] + U tr(T W_j).

All scalar majorants here are nonnegative. Substitution gives exactly
the subtracted τ^{j+1} at the next step. This argument is needed
because subtracting two separate upper bounds is generally invalid.
The bound is attained with A=aI, a≥0, S=cI, T=τI and aligned b,s of
the same sign in their common direction, with compatible σ.

If the block matrix [A,S;T,A'] is stable, (6) has a stationary solve
by subtracting that block from the identity. For fixed D and Σ a
single write (2) changes [A,S] in one left direction and A' in
one further rank-one term. Thus an existing nonsingular inverse can
be updated in O(r²) arithmetic when the updated solve is nonsingular.
This is a statement about (6) only, and about the Gaussian write. The
Frobenius write rescales all of C, and in both bounded laws m changes
with each row, so the low-rank update does not carry over as it stands.

Even a discount and a stable mean do not in general give a stationary
answer to (3). Take reward coefficient b=1, η=0 and scalar random gain γZ
with Z centred normal of positive variance. For example start at X=1,
pay X and set X⁺=ZX. The expected even powers are
(2k−1)!! (γ² Var Z)^k. Their sum diverges for every γ>0. The signed
random variable 1/(1−γZ) need not even be integrable.

## 5. One supplied act, then the declared way

For its row x let α=S†D'Cx. The mean pay for this act followed by n
more turns is exactly

    x'M(1,m_n) + α'[ m_{n+1} − D'M(1,m_n) ].                         (9)

The bracket is the contraction of the covariance of D'Θ with (1,v_n).
Its columns enter the multiplication as the entries of (1,v_n).
Indeed C^½(x−Dα) is orthogonal to every column of C^½ D. Thus
(x−Dα)'(Θ−M) has conditional mean zero given D'Θ. Gaussian independence
proves this, as does reflection of that orthogonal component under
either of the bounded laws below. Now v_n is a function of D'Θ.
The residual disappears on averaging, giving (9), also for singular S.

For the Gaussian law the absolute size of the second term is at most

    √(α'Sα) tr sqrt( T^½ Cov(v_n) T^½ ).                              (10)

The square root in the trace is the positive matrix square root.
For the bounded laws use the actual covariance factors, so multiply
the right hand side using shapes by 1/√m as defined below, leaving
Cov(v_n) as its actual covariance. To see the bound, the covariance
between two random vectors of covariances A₁,A₂ has the form
A₁^½ U A₂^½ for a contraction U, by scalar Cauchy–Schwarz on their
supports. Taking its trace costs at most the sum of the singular
values of A₂^½ A₁^½. Apply this with A₁=(α'Sα)T and A₂=Cov(v_n).
The constant entry of (1,v_n) contributes zero. Replacing that sum
by the square root of the sum of squared singular values can fail.

## 6. Exact bounded alternatives for noiseless rows

In OPTIMAL_UPDATES.md the ellipsoid's m is pk, here it is pk+2, so its
(m+2)(m+4)… is (12) here.

What has to be bounded follows from the meaning of the features.
For real Markov landings and 0≤γ≤1, take a set of histories where
(1) holds for the body and continues to hold after each possible
transition. The set may depend on the body. On that set write

    ||v||_φ = sup_H |φ(H)'v|.

On the quotient by vectors invisible on that set, the gain
matrix of every possible body must satisfy ||(A+E)v||_φ ≤ γ||v||_φ
when these norms are finite. This follows by taking a conditional
average. There are further restrictions. A mean feature must lie
in the closed convex hull of feasible features, and a deterministic
landing must actually be feasible. With one-hot features and γ=1,
the map sending both places to the first has Euclidean operator norm
√2. Conversely −I has norm one and cannot give a Markov transition.

A uniform ball is therefore a particular prior. Check that its
support belongs to the specified family of bodies before claiming a
physical bound. Bounded matrices alone give finite moments at each
finite N. A bound N times the largest absolute pay follows if every
body obeys the pay bound on its possible walks. A Gaussian law with
positive variance on a known bounded row cannot have that property.

### 6.1. Two laws and their predictive scores

Write Θ=M+L U R', where L and R have full column ranks p and k.
Use C=LL', Σ=RR' as **shapes** in this section. U is uniform in the
p by k ball of either the Frobenius norm or the operator norm. Use

    m = pk+2     for the Frobenius ball,
    m = p+k+1    for the operator ball.

The covariance of the entries of Θ has factors C,Σ divided jointly
by m. Assume exact observation of a full row Y=Θ'X. Define

    a=X'CX,     e=Y−M'X,     y=R†e/√a,     h=y'y.

For a>0 the predictive density relative to volume on the k-dimensional
output support is zero off e in range(R) or outside h≤1. On its
interior the density is

    Γ(m/2) (1−h)^((m−k−2)/2)
    ──────────────────────────────────────────────── .                (11)
    π^(k/2) Γ((m−k)/2) a^(k/2) √det(R'R)

Equivalently h has the beta law with parameters k/2 and (m−k)/2.
A row with h>1 contradicts the fitted support. It need not tell which
of the features, scale, observation model or prior failed. Equality
h=1 has probability zero. If a=0 the row must be exactly M'X. A
matching repeat changes nothing. Stop when no free directions remain.

At an interior observation the new centre is always

    M⁺=M+CXe'/a.

Put C₀=C−CXX'C/a. The shapes and size for the next row are

    Frobenius     C⁺=(1−h) C₀,     Σ⁺=Σ,           p⁺=p−1,
    operator      C⁺=C₀,           Σ⁺=Σ−ee'/a,     p⁺=p−1.

These statements hold at every write. Rotate L'X/√a to the first
coordinate. The revealed row of U is y'. In the Frobenius case the
remaining rows form a uniform ball of squared radius 1−h. In the
operator case the remaining block W satisfies W'W ≤ I−yy'. Its
conditional law is uniform on this section, so W equals a fresh
uniform contraction multiplied on the right by (I−yy')^½ in law.
The volume factors of the two sections are (1−h)^((p−1)k/2) and
(1−h)^((p−1)/2). Normalisation and the change of coordinates give
(11). Predictable inputs are allowed. Extra observations must be
ancillary or separately conditioned on. Independent measurement
noise generally destroys this closure.

### 6.2. Finite worth for both bounded laws

In (4) compute S,s,T from the shapes. Divide the term indexed by j
by

    m(m+2) ··· (m+2j).                                                (12)

No other change is needed. Use the current m after all rows already
read. In the Frobenius case the pk entries are the first pk entries
of a uniform unit vector in m dimensions. The direction of a standard
Gaussian is independent of its radius. The moment of the radius of
degree 2j+2 is (12). This proves the rule for every homogeneous
coefficient of that degree.

For the operator ball, U has the law of the upper p by k block of a
Haar orthogonal matrix O of order m. Its first row restricted to k
columns has density (11) in unit coordinates. Conditional on that row,
normalising the remaining k columns by (I−yy')^−½ gives a uniform
orthonormal frame in m−1 dimensions by rotational invariance. Induction
using the preceding section proves the claim. The argument below is
specific to repeated products. Multiplying every Gaussian entry moment
by the reciprocal of (12) would be incorrect for this ball.

For any m by m matrix B, let h_n(B) and e_n(B) denote the traces of
its symmetric and exterior powers of degree n, with degree zero one.
The generating identities for det(I−zB) and its inverse give, for n>0,

    tr(B^n) = Σ_{l=1}^n (−1)^(l−1) l e_l(B) h_{n−l}(B),
    h_n(B)  = Σ_{l=1}^n (−1)^(l−1)   e_l(B) h_{n−l}(B).

On replacing B by OB and averaging, every l≥2 term vanishes. Indeed
the orthogonal average on the tensor product of the two powers projects
onto invariant tensors. Such a tensor would give an equivariant linear
map from the symmetric power to the exterior power. Its value on a pure
power of a unit vector x is fixed by all reflections in directions
orthogonal to x. No exterior vector of degree ≥2 survives those
reflections. Pure powers span, proving the assertion. In the language
of partitions, the power sum has only hooks and orthogonal averaging
keeps only even row lengths, leaving the single even row.

Consequently E tr((OB)^n)=E h_n(OB). Odd degrees vanish. At n=2l the
invariant part of the symmetric power is the one radial line, spanned
by w=E_u u^⊗n for a uniform unit vector u. This follows since an
invariant homogeneous polynomial is constant on the sphere. Pairing
w with x^⊗n gives a constant times |x|^n, and that constant equals
w'w by integration. Taking the trace against the projector ww'/|w|²
now gives

    E tr((OB)^(2l)) = E_u |Bu|^(2l).

To transfer this scalar identity to (5), take a general invertible J
and fixed rectangular factors F,G. The perturbation F O G includes all
block extractions and changes of shape. In the formal log determinant
of J−ε F O G, the term of degree 2l is

    − E tr((O G J⁻¹ F)^(2l))/(2l).

By the preceding identity this equals the corresponding term for an
iid standard Gaussian matrix in place of O divided by
m(m+2)···(m+2l−2). Indeed the Gaussian log determinant calculation
in section 2 gives E|G J⁻¹ Fζ|^(2l) in the numerator for standard
Gaussian ζ, and the radius separates. Differentiate in unrestricted
J before substituting the block matrix of section 2. The same factor
holds for the inverse coefficient, proving (12) with l=j+1.
The calculation remains finite formal algebra, with no assumption
that an inverse at nonzero ε has a finite expectation.

## 7. What a later write changes

Equations (3)–(9) evaluate the specified continuation. One can condition
its value on a new row, but the average of the revised value of a fixed
decision equals its old value. Only changes of later decisions can
create a gain from using the observation.

Here is one exact version of that distinction. Let θ be the vector of
unknowns, Gaussian with mean μ and covariance P. A row is a fixed linear
reading with independent Gaussian error, so T=P−P⁺ is deterministic.
Suppose a later common task allows a free setting d and has payoff
f(θ)+g(θ)'d−d'K d/2 with known positive definite K and no limits on d.
For polynomial g, put G_j=∂_μ^j E g(θ) with P held fixed. Then

    W=Cov(E[g(θ) | row]) = Σ_{j≥1} G_j T^⊗j G_j' / j!,
    gain from reading before choosing d = tr(K⁻¹ W)/2.                (13)

All j derivative indices are contracted. To prove the first identity
take two conditionally independent copies of θ given the row. They
are jointly Gaussian with common covariance P and cross covariance T.
Their exponential generating function is the product of the separate
ones times exp(u'Tv). Comparing coefficients gives the displayed sum
after the product of the means is removed. Completing the square in d
gives the second equality. The tail after the first term is positive
semidefinite and bounded above in matrix order by

    ||P^†/² T P^†/²||² [ Cov(g(θ)) − G₁ P G₁' ],

where P^†/² denotes the square root of P's pseudoinverse. This follows
term by term from T ≤ ||P^†/² T P^†/²|| P on the support and (13)
with T=P for a full disclosure.

For repeated readings before this same task, the conditional means
are a martingale. Their squared changes in K⁻¹ add in expectation
and have sum at most tr(K⁻¹ Cov(g)). Pricing every reading as if it
were alone can count one fact repeatedly. When the act also steers
the next place, the task, its curvature, and the subsequent information
can all change. Formula (13) then gives only the specified common-task
comparison. It does not give the optimal learning continuation.
