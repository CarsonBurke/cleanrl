> Independent review: the theorems hold. State also that (6) needs the kept set fixed before the new value is read.
> Measured on one HalfCheetah life (7,937 kept rows, 96 later rows, 3 of 17 outputs, job 48743): the two-sided certificate is far too wide to use, because the first omitted row is only .3 to 1.2 scaled units away. The forecast from the k nearest rows is itself close: squared miss up by 0-7 percent at k = 1024, 8-15 at 256, 1-33 at 64. The search still used every past row, so bounded memory is untested.

# What a short memory can certify for the exact Matérn belief

A calculation by hand. A finite cache gives both sides of the true conditional covariance, even if all forgotten values and nearly all their locations have gone. It also bounds the error of the update made on one real write. The bound can be wide. A fixed neighbor count gives no uniform accuracy.

## The local calculation

Use the Euclidean coordinates after length scaling. Fix a mean and kernel and subtract the mean. One function is drawn for the whole life. A new input may depend on past readings and independent coins. Include all of that information when defining the true conditional law. The formulas below hold on every realized geometry. Ignoring observations and solving on a selected subset defines a predictor. In an adaptive life the law given that selected subset need not be its Gaussian formula.

Let I be at most k retained point readings, O all other past readings and D their union. Let T be a small vector of linear reads whose uncertainty moves the act. Examples are directional derivatives, differences of two values, and fixed linear combinations across outputs. Y is the row about to be read. Fix the reads given the current history. Use a derivative only when it exists in mean square, requiring ν>1 for a first derivative of a Matérn. Use a finite contrast across a nonsmooth change. A held linearization of a value is subject to its own error.

Write F_A for the columns representing a list A of reads in a Hilbert space, with F_Aᵀ F_B = K_AB, the prior covariance. A superscript + on a matrix denotes its Moore–Penrose inverse. For Z=(T,Y), calculate

    C_hi = K_ZZ − K_ZI K_II⁺ K_IZ
    m_I(Z) = K_ZI K_II⁺ y_I.

Replace I by D for the exact C and m_D. These covariances are Gram matrices after orthogonal projection away from the observations. Hence C ≼ C_hi.

The missing half is a lower bound. Build some test columns J orthogonal to every F_O. Let N span the null space of F_Iᵀ J, and put B = JN. Compute

    C_lo = (F_Zᵀ B) (Bᵀ B)⁺ (Bᵀ F_Z).

Only the Gram and cross matrices of J are needed. Since the columns of B are perpendicular to all the data, their projection captures a part of the full residual. Thus

    0 ≼ C_lo ≼ C ≼ C_hi.                                      (1)

This holds for any forgotten values, any number of them, and even if the forgotten sites approach one another arbitrarily closely. A certified empty region around the retained sites supplies the test columns below.

## One actual write

Use V for the T block of a covariance, S for the Y block, R for the T,Y cross block, G = R S⁺, and W = V − R S⁺ Rᵀ. Use the subscripts lo and hi for the same operations on (1). For any u, uᵀ W u is the minimum over v of the joint variance of uᵀT − vᵀY. Consequently W_lo ≼ W ≼ W_hi even for singular S.

The full write adds G(Y−m_D(Y)) to the mean and removes Δ = V−W from the covariance. The local write uses G_hi and m_I. With A = V_hi−V_lo and E = W_hi−W_lo,

    Δ_hi − A ≼ Δ ≼ Δ_hi + E,      0 ≼ Δ ≼ V_hi.               (2)

Here Δ_hi means the drop calculated using I. It can err in either direction. For an action cost with a fixed positive semidefinite weight H, apply tr(H ·) to each side and use the better scalar bounds. This covers half the inverse action curvature when the local quadratic approximation is justified.

There is a separate guarantee on the projection onto the current row. Put L = [Id, −G_hi]. Completing the square gives

    W_hi−W = L(C_hi−C)Lᵀ + (G_hi−G) S (G_hi−G)ᵀ.             (3)

Both terms are positive semidefinite. Thus the conditional mean square of the gain error applied to the actual full innovation is at most E in matrix order. This avoids dividing an error estimate by a tiny row variance. The center of that innovation matters. The difference of the two updated forecasts, full minus local, equals

    L(m_D(Z)−m_I(Z)) + (G−G_hi)(Y−m_D(Y)).

The second term is conditionally centered with covariance at most E. Bounds on the first are given below. These statements include exact repeats. A row already in I has S_hi=0 and no drop. A forgotten repeat may have S_hi>0 and S=0, so asserting a positive lower bound in that case would be wrong.

For one scalar Y, write a = R/√S, using zero when S=0, and likewise a_hi. For S_hi>0 let ρ=√(S/S_hi) in [√(S_lo/S_hi),1]. Equation (3) implies

    (a−ρ a_hi)(a−ρ a_hi)ᵀ ≼ E.

It controls the signed coefficient of the unit innovation as well as the drop aaᵀ. Jointly, for each u,

    |uᵀ(a−a_hi)| ≤ √(uᵀ E u) + (1−√(S_lo/S_hi)) |uᵀa_hi|.

## An exact ball representation

The following gives the test columns in (1) with a short calculation on each pair of sites. In d dimensions take a unit-variance Matérn of index ν>0 and inverse range κ, so the spectral density is proportional to (1+|ω|²/κ²)^(−s), s = d/2+ν. For the convention in moves_matern.py, κ=√(2ν). Multiply all Gram matrices by the variance amplitude if it differs from one.

Pick any integer m≥0 with m≥ν−1/2. Write

    D_m = π^(d/2) Γ(2m+1) / Γ(d/2+2m+1)
    φ_r(z) = r^(−d/2) (1−|z|²/r²)₊^m / √D_m.

For m=0 use the indicator of the open ball. The squared integral of φ_r is one. Take independent

    P ~ Gamma(m+1, rate 1)
    Q ~ Gamma(d/2+2m+1, rate 1)
    U ~ Beta(ν, m+1/2−ν), or U=1 if the second parameter is zero
    r = √(P Q U)/κ.

Then the exact kernel is

    k(x,y) = E_r ∫ φ_r(x−z) φ_r(y−z) dz.                     (4)

The integral and expectation specify the inner product. No sampling is needed. One can take F_x(r,z)=φ_r(x−z). Differentiate with respect to x in this space for a derivative read. Indeed m≥1 and E r^(−2)<∞ when ν>1.

To verify (4), first normalize the ball to unit integral. Its Fourier transform in angular frequency equals

    j_b(t) = Σ_{n≥0} (−t²/4)^n / [n! (b+1)_n],
    b=d/2+m,   t=r|ω|,

by integrating even powers of the first coordinate over the ball. Here (b)_n denotes the rising factorial. Multiplication of series and the binomial convolution give

    j_b(t)² = Σ_{n≥0} (−t²)^n (b+1/2)_n / [n! (b+1)_n (2b+1)_n].

Changing the ball from unit integral to unit squared integral weights the squared Fourier transform by a constant times r^d. Tilting the displayed radius distribution by r^d makes P and Q gamma variables of shapes b+1 and 2b+1 and makes U beta with parameters s and b+1/2−s, with the same convention at equality. Under that tilt,

    E (κr)^(2n) = (b+1)_n (2b+1)_n (s)_n / (b+1/2)_n.

Thus the normalized spectral density is (1+|ω|²/κ²)^(−s). The termwise argument is absolutely convergent for |ω|<κ. For the extension to all real scalar frequencies along any direction, the unit-mass ball transform has modulus at most exp(r |Im ω|). Since 2κr≤P+Q, the expected square is analytic on |Im ω|<κ. Equality follows throughout that strip by analyticity. The value one on the covariance diagonal fixes the remaining constant. This proves (4).

The code's index 1/4 uses exp(−√h) at separation h. It also has (4) by mixing ν=1/2 over inverse range λ with density exp(−1/(4λ))/(2√π λ^(3/2)). Integrating exp(−λh) against that density gives exp(−√h). This is a separate kernel from the index-1/4 Matérn.

## Tests with zero inner product against every omitted site

For a center x choose t_x with 2t_x at most the distance to the nearest omitted site in scaled coordinates. A lower bound on that distance suffices. Take as a test column

    J_x(r,z) = 1{r≤t_x} F_x(r,z).

The two balls in (4) cannot meet in positive volume at any omitted site. Hence J_xᵀ F_O=0. The same argument works for a derivative test with the cutoff held fixed. One may take a separate column at each retained point, each endpoint of a contrast, and each derivative or point read. Extra cutoffs or centers are allowed. A zero cutoff gives the zero test and can be skipped.

Define H_m(h) = ∫ φ_1(z)φ_1(z−h e₁) dz and

    k_t(h) = E[1{r≤t} H_m(h/r)].

Then J_xᵀ F_y = k_{t_x}(|x−y|) and J_xᵀ J_y = k_{min(t_x,t_y)}(|x−y|). Differentiate only the spatial arguments for derivative tests or reads. Form differences by linear combination. For independent outputs take orthogonal copies of the representation and combine the reads with their actual weights.

A simpler special case uses one cutoff t for all sites in I and Z. If every one of these sites has clearance 2t from O, take the truncated versions of all the columns I,Z. Then C_lo is just the usual conditional covariance on I for kernel k_t. Indeed all these truncated columns are orthogonal to the complementary radius band. Project the truncated Z off the truncated I to obtain B. One can sandwich the true conditional covariance using two local Gaussian solves. The radius cutoff here is a proof device. Predictions and updates still use the full Matérn on I.

A sanity check is a single target x with no retained observations and a forgotten region at distance ≥2t. Its variance is between Pr(r≤t) and 1. The corresponding derivative variance is at least a fraction E[r^(−2)1{r≤t}]/E[r^(−2)] of its prior variance by scaling. These fractions tend to one at large clearance. More generally, for fixed I,Z and growing clearance the two solves converge to each other by convergence of the Gram matrices, after removing redundant observations. For an empty O, t=∞ makes them identical.

## Computing the truncated kernel

For odd d, including d=23, H_m is a polynomial on [0,2] and zero above 2. Put b₀=(d−1)/2. Splitting the intersection of the unit balls at the midplane and integrating the perpendicular coordinates gives

    H_m(h) = (2π^b₀/D_m) Σ_{j=0}^m choose(m,j) Γ(m+j+1)/Γ(m+j+1+b₀)
                 · ∫_{h/2}^1 (2wh−h²)^(m−j) (1−w²)^(m+j+b₀) dw.

On this half of the intersection one squared radial margin is 1−w²−|z_⊥|² and the other exceeds it by 2wh−h². Expanding the integer power gives the formula. An even-dimensional input can be embedded in one extra dimension at last coordinate zero since this preserves all distances.

If H_m(h)=Σ c_j h^j on [0,2], then for 0<t<∞,

    k_t(h) = 0                                                 for h≥2t,
    k_t(h) = k(h) − Σ c_j h^j E[r^(−j) 1{r>t}]                for 0≤h<2t.

The tail moments can be tabulated once for a set of cutoffs. Rounding a cutoff down keeps the certificate valid. The radius density conditional on U=u is

    4a (a r)^(p+q−1) K_{q−p}(2a r) / [Γ(p) Γ(q)],
    p=m+1, q=d/2+2m+1, a=κ/√u,

where K is the modified Bessel function. This follows by integrating the product of independent gamma densities. For the usual half-integer indices take m=ν−1/2. Then u=1 and in odd dimension the Bessel factor is a half-integer order, giving a finite sum of exponentials times powers and hence incomplete gamma integrals for the tail moments. Alternatively evaluate positive integrals directly. The polynomial formula can lose precision near its support boundary. A formal numeric certificate needs enclosed quadrature and linear algebra errors, especially for nearly repeated sites.

Using O(k) tests and a fixed number of reads, the storage for the matrices is O(k²) and a fresh factorization costs O(k³), independent of the length of the life. Filling them requires O(k²) pair evaluations. With a common fixed cutoff and a cache changed one row at a time, both factorizations can be updated in O(k²) per insertion or deletion when they stay nonsingular. A changing cutoff generally requires a new factorization.

## Remembering the clearance

A k-nearest query backed by a full index may use the distance from its center to the first omitted site minus the distance of each test center from the query center, clipped at zero. For genuinely bounded memory one can store a fixed number of bounding boxes that together contain every forgotten site. Enlarge one of them on eviction. Distance to their union is a safe lower bound. It can become zero in a poorly covered region.

Another option stores a single clearance b_i per retained point x_i, initially infinite before any point has been forgotten. For a new point x use

    b(x) = max_i (b_i−|x−x_i|)₊

with zero for an empty cache once a point has been forgotten. Upon forgetting e replace each stored clearance by min(b_i, |x_i−e|), including the new point's clearance. The triangle inequality proves the invariant by induction. These rules can be combined by taking the maximum of valid lower bounds. They give no assurance that a cache always retains enough geometry.

## Forecast error on a single adaptive life

A covariance sandwich alone cannot deterministically bound a mean shift for arbitrary forgotten outputs. There are two useful guarantees. First put Q_D=y_Dᵀ K_D⁺ y_D and similarly Q_I. For any realized consistent readings,

    (m_D(Z)−m_I(Z))(m_D(Z)−m_I(Z))ᵀ ≼ (Q_D−Q_I)(C_hi−C_lo).    (5)

Indeed the minimum-norm full interpolant minus the local interpolant is the projection of the former onto the extra span added by O and has squared norm Q_D−Q_I. Cauchy–Schwarz on that span gives (5), in fact with C in place of C_lo. For the center error in (3), multiplying by L gives a sharper version using (Q_D−Q_I) E, because L(C_hi−C)Lᵀ ≼ E. For the actual posterior after observing Y, use (5) with the enlarged data and E. Keep the retained subset fixed through the calculation before any eviction.

For a deterministic function with known RKHS norm at most B one may use B² in place of Q_D. A GP draw generally has no such norm bound. Instead under the exact fixed Gaussian law, Q_D is the sum of squared standard normal innovations for each distinct positive-variance scalar reading, by successive Gaussian conditioning. Exactly redundant readings contribute zero. For any 0<λ<1/2, with probability ≥1−δ over the one body and policy coins, simultaneously for the entire life,

    Q_D ≤ [log(1/δ) − (n/2) log(1−2λ)] / λ,

where n is the number of scalar readings, allowed to include repeats. The exponential of λ Q_D + (n/2) log(1−2λ) has conditional expected multiplicative increment at most one. Stopping at its first crossing of 1/δ proves the bound. This costs only a counter, yet (5) can be conservative at large n. For a fixed, nonadaptive design and fixed subset the difference of means is itself Gaussian with covariance C_hi−C. That shortcut need not survive adaptive selection.

Second, obtain a cumulative check using only the writes actually made. For a scalar row with S_hi>0 record

    z_i = (Y_i−m_I(Y_i))/√S_hi,    l_i = S_lo/S_hi,
    b_i = (m_D(Y_i)−m_I(Y_i))/√S_hi,    q_i = S/S_hi.

Only z_i,l_i are needed by the check. Given the past, z_i is Gaussian of mean b_i and variance q_i in [l_i,1]. For every fixed t>0 and with probability ≥1−δ simultaneously over all prefixes,

    Σ b_i² ≤ (1+2t)/t · [log(1/δ) + t Σ z_i² − ½ Σ log(1+2t l_i)].   (6)

To see this, the conditional expectation of exp(−t z_i²) equals exp(−t b_i²/(1+2t q_i))/√(1+2t q_i). Replacing q_i by 1 in the exponent and by l_i in the denominator increases this expression. Multiply the resulting nonnegative supermartingale factors and apply the same crossing argument. Skip rows with S_hi=0, on which both predictions coincide. A small predetermined grid of t values may be used with split failure probabilities. When l_i are close to one and normalized squared misses average near one, taking t of order 1/√n gives a check far less sensitive to the length of the record than summing (5). This checks observed rows only. It does not validate derivatives at places never visited.

All probability statements assume the stipulated GP law with fixed parameters and predictable inputs. A learned embedding, a refitted index or lengths, unmodeled rounding, and a misspecified contact law can invalidate them. For a fixed realized kernel the covariance comparisons are still algebraic statements about that model. They do not establish calibration in HalfCheetah.

## Why a neighborhood count cannot replace this calculation

In dimension at least three and ν>1, put T=∂₁ f(0), U=∂₂ f(0) for an isotropic Matérn, each of prior variance v. Take k retained sites on the third coordinate axis within distance ε of zero, including zero. T and U are independent of all these readings and of each other by symmetry. The following limits are as ε tends to zero with k arbitrary.

* Read Y=f((ε/2)e₁) next. Locally the difference from f(0), divided by ε/2, tends to T in mean square, so the local drop tends to v. A single omitted site at 3ε e₁ already tells T to vanishing error. The true drop tends to zero.
* Read Y=f((ε/2)e₂) next. The local drop about T is exactly zero. A single omitted site at 2ε(e₁+e₂) tells T+U to vanishing error after subtracting f(0) and dividing by 2ε. The new row tells U to vanishing error. The full drop tends to v/2.

For the second assertion, residualizing the two rescaled differences against the retained points preserves their mean-square convergence to T+U and U, by contraction and exact orthogonality. Their limiting covariance is nonsingular. The ordinary two-variable Gaussian calculation therefore passes to the limit. In both examples the retained sites are closer to the origin and to the proposed row than the omitted site. Thus even a perfectly executed k-nearest search can price the write incorrectly in either direction.

## When the short memory becomes exact to leading order

Here is a sufficient condition that allows the distance to omitted sites to shrink. Use the genuine Matérn and choose the ball degree **strictly** above ν−1/2. At a half-integer ν this uses one higher degree than the simplest ball formula. That choice makes the large-radius part smoother than the whole field.

Translate and scale the retained sites to h x₁,…,h x_k with a fixed set of distinct x_i and h tending to zero. For this paragraph use reads Z_h on the same scale. They can be values at h w, finite linear combinations of such values, or h times a directional derivative at h w for ν>1. In particular h times a difference quotient over distance h is a contrast. Think of each read as applying a fixed linear functional to f(h ·). Let ℓ(ξ) be the vector formed by applying the same functionals to exp(i ξ·x) in the scaled coordinates.

Assume that each of these functionals on polynomials of degree ≤floor(ν) can be reproduced by a linear combination of evaluations at the x_i. A sufficient condition is a full-rank polynomial evaluation matrix. In dimension 23 this requires only one site for ν=1/2, requires 24 affinely independent sites for ν=3/2, and requires 300 sites in general quadratic position for ν=5/2. The weaker read-specific reproduction condition may need fewer sites.

Suppose every retained or target site has distance at least 2t from every omitted site, where t may vary with h and t/h→∞. Use this common cutoff for C_lo. Write the spectral convention as k(x,0)=∫ exp(iω·x) S(ω)dω with S(ω)=c(κ²+|ω|²)^(−d/2−ν). Then for each fixed real vector u,

    h^(−2ν) uᵀ C_lo u,   h^(−2ν) uᵀ C u,   h^(−2ν) uᵀ C_hi u

all converge to the same number

    c min_b ∫ |uᵀℓ(ξ) − Σ_i b_i exp(i ξ·x_i)|² |ξ|^(−d−2ν) dξ.     (7)

The coefficients b are real. The omitted observations can be arbitrarily numerous and badly clustered. This is a geometry statement with no output or probabilistic qualification.

**Proof.** Let S_t be the spectrum from the radius band r≤t. For |ω|≥κ,

    0 ≤ (S(ω)−S_t(ω))/S(ω) ≤ C₀ (t |ω|)^(−(2m+1−2ν)).          (8)

To check it, the relative numerator before division is a constant times E[r^d j_b(r|ω|)² 1{r>t}], with b=d/2+m as in (4). For odd d the first coordinate of the unit-mass ball has density proportional to (1−w²)^(m+(d−1)/2) on [−1,1]. Integrating by parts m+(d+1)/2 times gives |j_b(z)| ≤ C |z|^(−m−(d+1)/2). For even d the same bound follows from the Bessel expression for j_b, or perform the whole construction in one higher dimension, with all sites and derivatives in the original subspace. In the latter case use that ambient dimension also in (7).

In the distribution of (4), Pr(r≤a) ≤ C (κ a)^(2ν). Indeed the beta variable has distribution function bounded by a constant times u^ν, and P,Q have finite negative ν moments because the degree inequality is strict. With p=2m+1>2ν, summing over the dyadic radius bands above t gives

    E[r^(−p) 1{r>t}] ≤ C κ^(2ν) t^(2ν−p).

Insert these two estimates in the spectral numerator and divide by S to get (8). Only the strict degree inequality is used to make the exponent positive.

For the upper bound, write the exact conditional variance on I as the minimum integrated squared spectral residual over b and change variables to ξ=hω. The scaled weight becomes c((κh)²+|ξ|²)^(−d/2−ν). At least one b gives a finite integral in (7). Polynomial reproduction cancels all the low-frequency Taylor terms through degree floor(ν). At high frequencies the values are bounded and the scaled derivatives grow at most linearly, with ν>1 for any such derivative. The scaled weight is at most the limiting one, so taking any finite-cost b gives the required limsup after minimization.

For the lower bound use the same change of variables on S_t. By (8) the scaled weight converges to c|ξ|^(−d−2ν) uniformly on each closed annulus away from zero. Minimizing coefficients are bounded because the scaled costs are bounded by those for C_hi and the distinct exponentials have a strictly positive definite Gram matrix on a fixed annulus. Indeed a linear combination vanishing on an open annulus vanishes identically by analyticity, and along a generic line the frequencies are distinct. On a subsequence realizing the liminf, pass to a convergent subsequence of coefficients. Fatou's inequality gives at least the minimum in (7). This also shows existence of a minimizing b. Equation (1) completes the proof.

By polarization the convergence is joint for the scaled covariance matrices. If the limiting Y block is positive definite, taking its Schur complement is continuous. Both the local and full drop for an unscaled first derivative therefore agree up to o(h^(2ν−2)). For an unscaled finite contrast the error is o(h^(2ν)). The signed coefficient of a scalar unit innovation agrees up to o(h^(ν−1)) or o(h^ν), respectively. A nonzero limiting drop gives relative accuracy. A zero limiting drop gives only the stated absolute error.

The condition t/h→∞ describes a local cluster separated in scale from the rest. A fixed nearest-neighbor count in a uniformly filling cloud need not have this property. In that setting (1)–(3) still give the finite-data check, including the possibility that it is inconclusive.
