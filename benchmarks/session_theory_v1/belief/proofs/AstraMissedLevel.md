# Which part of a spell can a missing level explain?

**Scope.** On a fixed design write D for the forward difference, with a 1 on the diagonal, −1 on the superdiagonal and a known end in each block. Let S=D⁻¹ sum each suffix. There are N rows in total and B=DD′. Use a fixed centered response y. The following Gaussian model is a stated law of rows. It becomes a law of a learner in a body only if the features, action centering and covariance are valid for that body. A present rule, features or intercept estimated from the outcomes may invalidate a fixed-design sampling calculation.

Take independent centered Gaussian blocks in

    y = D(Fβ + m) + Zω + x,
    Var x = a I,      Var m = b I,      k = b/a,      a > 0.

The latent vector m is an independent level at each turn. The columns Z use actions centered under a specified reference law. With X=[DF,Z] and prior covariance aΛ⁻¹ on the two feature blocks, write

    Var y = a M,      M = I + kB + K_V + K_A,
    K_V = (DF) Λ_V⁻¹ (DF)′,             K_A = Z Λ_A⁻¹ Z′.

All covariance shapes below are in white-error units. For unknown head sizes treat each supplied relative size as a separate shape. Results about the fitted linear map hold for any realized design with its chosen parameters fixed. Results about evidence selecting the correct share need stronger assumptions.

## 1. Which place value is being reported?

Let j indicate n rows of a spell. For a constant component −cj of the data, the fraction assigned to row block i is

    α_i = j′K_i M⁻¹ j / n,        K_i ∈ {K_V, K_A, kB, I}.                     (1)

This follows by Gaussian conditioning. The four fractions sum to one. They need not be nonnegative separately. For linked rows the first fraction prices the entry less the exit through the represented place head. The third fraction prices that difference through the latent omitted levels. Its contribution in hindsight can disappear completely at a fresh turn. For an independent new m its posterior mean is zero. For a residual field with covariance kernel K_m in white-error units, the extra value read at z is K_m(z,tape)D′M⁻¹y, with the corresponding change of row covariance to DK_m D′.

**A check directly on the fitted matrices.** Let W=(I+kB)⁻¹ and put

    f=(Λ+X′WX)⁻¹ X′Wj,          I₀=j′Wj,
    ξ_V=j′K_V j/n²,              ξ_A=j′K_A j/n².

The share α_V is the dot product of Λ_V^(-1/2)(DF)′j/n and Λ_V^(1/2)f_V. Consequently

    |α_V| ≤ √ξ_V ‖Λ_V^(1/2) f_V‖ ≤ ½√(ξ_V I₀) ≤ ½√(n ξ_V).                    (2)

Indeed Λ^(1/2)f is a linear transformation of W^(1/2)j with singular responses σ/(1+σ²)≤1/2, where σ are the singular values of W^(1/2) X Λ^(-1/2). The same holds for the act head. The ratio to the first bound is a signed cosine when both factors are nonzero. Thus a small prior width, a small movement in that block, and movement in directions that do not carry the entry price can be separated. For instance ξ_V=10⁻⁶ and n=612 force a share of at most .01237 in absolute value. This number is illustrative.

The same argument using W=(I+kB+K_A)⁻¹ and fitting just the V block gives a stronger last bound with I₀ replaced by j′Wj. For a single place column g with covariance t gg′ that calculation is exact,

    α_V = (j′g/n)(g′Wj)/(1/t+g′Wg).                                         (3)

A rapid error in g that costs a great deal under W at k=0 can be downweighted as k grows. If the feature lacks a projection on the spell, no k restores it.

**Large k.** The equivalent observation is

    Sy = Fβ + SZω + m + Sx,          Var(m+Sx)=a(kI+SS′).

For fixed clock, large k tends to uniform weighting of the suffix residuals. The suffix of the act parts remains in the regression. With Λ held fixed in the original units, W tends to zero and both coefficient estimates tend to zero. A nonzero limiting return fit requires the head variances relative to white noise to grow with k, or a negligible penalty in those directions. This limit says nothing about how the evidence will choose the relative scales.

## 2. Identifiability is distinct from the size of the place share

Two zero-mean Gaussian models give identical likelihoods for every row vector precisely when their total covariance matrices agree. For unknown overall scale use shapes up to a positive scalar. For linear variance components, a local ambiguity in the interior is a linear dependence of the corresponding covariance matrices. On the boundary the variance changes must also be feasible.

Example. Two places, p issues fair signs, and the act features on row i are a_i(e_i−e_{i+1}), with e₃=0 and e_i the coordinate vectors. On signs (+,+), Z=D. Thus ZZ′=DD′. Even with known white variance the action variance and the variance of an independent missing level occur only as their sum. Repeated observations that leave these two shapes proportional cannot separate them.

In the supplied design with 50 blocks of length 1,000, this particular equality is impossible. The block eigenvalues of B are

    λ_j=2−2 cos[(2j−1)π/(2H+1)],       1≤j≤H,       H=1,000.

Substitute sin(iθ_j) in the tridiagonal equations, with zero left boundary and equal last two continued values on the right. There are H distinct eigenvalues, each repeated 50 times. Any nonzero combination Δa I + Δb B therefore has rank at least 49,950. A change of the head covariances confined to the same joint column space has rank at most 1,026+1,024=2,050. It cannot cancel such a change. This separates a and b in the Gaussian law. The two heads may still be confounded, and k need not be accurately measured at a particular sample size.

**Information outside the heads.** Let Q have orthonormal columns spanning the nullspace of X′, and diagonalize Q′BQ with eigenvalues μ_i. The rotated Q′y has independent Gaussian coordinates of variances a(1+kμ_i). The information about log k in this contrast after accounting for log a is

    ½ Σ_i (h_i−mean h)²,        h_i=kμ_i/(1+kμ_i).

Use μ_i for the derivative with respect to k at zero. The formula follows by subtracting the constant score direction for log a from the derivatives of the log variances. If all h_i are near one, increasing k looks much like changing the overall scale. If the head space removes many of the low frequencies, this contrast may be particularly insensitive to large k.

## 3. Which lives make likelihood prefer a positive k?

For y≠0 profile a out of the Gaussian density. Up to constants,

    ℓ(M)=−½ [ N log(y′M⁻¹y/N)+log det M ].                                   (4)

In particular, the ranking is exactly the ranking by smaller y′(M/det(M)^(1/N))⁻¹y. A good prediction of a specified share on a given life follows if every competing shape with an unacceptable share has a lower score. That is an algebraic comparison of supplied models. Likelihood directly scores the row law, not the unobserved allocation.

**A global test from the white fit.** Hold the head-to-white ratios fixed. Write C=I+K_V+K_A, M=C+kB, e=C⁻¹y, R=‖D′e‖²/(y′e), and g=det(C)^(−1/N). Then for all k≥0,

    ℓ(C+kB)−ℓ(C) ≤ (N/2) log[(1+kR)/(1+kg)].                                 (5)

Whiten by C and let λ_i be the eigenvalues of C^(-1/2) B C^(-1/2). Their geometric mean is g because det D=1. The log determinant increase is Σ log(1+kλ_i), at least N log(1+kg) by convexity in log λ_i. The whitened quadratic relative to the k=0 quadratic is a weighted mean of 1/(1+kλ_i). The weights are the squared whitened response coordinates divided by their sum. Their mean λ is R. Jensen gives a lower bound of 1/(1+kR), proving (5).

Three consequences follow.

- R≤g rules out any improvement at positive k for these head sizes. Strictness holds for k>0 when the whitened eigenvalues differ.
- Each supplied head-size pair can gain at most (N/2)[log(R/g)]₊ over its own white score. One may compare these upper bounds with the best supplied white score even when head sizes are profiled too.
- With no heads g=1. A single constant spell of length n surrounded by zeros has R at most 2/n. For n≥2 and a nontrivial block it gives strictly lower likelihood to every positive k. This holds also for a constant occupying the entire episode, when R=1/n.

For a single whole constant episode, no heads and H>1, the profile even decreases strictly at every k. The normalized sine eigenvectors above have squared projections of the constant vector w_j=(4/λ_j−1)/(2H+1). Indeed their unnormalized squared norms are (2H+1)/4 and their component sums are cot(θ_j/2)/2 by the finite sine sum. Differentiating (4) gives H/2 times the weighted mean of λ_j/(1+kλ_j) with weights w_j/(1+kλ_j), less H/2 times the uniform mean. In increasing eigenvalue order the quantity averaged increases strictly and these weights decrease strictly, giving the claim.

The local score gives the reason. At zero and a=y′e/N,

    ℓ′(0)=½[‖D′e‖²/a−tr(C⁻¹B)].

For a constant residual the first part contains only the edges of the spell. Independent level errors induce adjacent row covariance −b. A lasting rate instead induces positive covariance. A positive lag-one sample covariance by itself need not rule out positive k. For example take no heads and the second eigenvector of B for H=3. Its eigenvalue λ=2−2cos(3π/7)≈1.555 lies below the arithmetic mean 5/3, so the profile falls at zero. But the limiting log likelihood increase is (3/2)log λ>0 since det B=1.

**A guarantee when the row law is correct.** Let the centered observation have law N(0,a₀M₀) with fixed design, and suppose the true shape is on a fixed finite list. For a competitor M let r_i be eigenvalues of M₀^(1/2) M⁻¹ M₀^(1/2), and g_r their geometric mean. Under the true law (4) gives

    ℓ(M)≥ℓ(M₀)  iff  Σ_i (r_i/g_r−1) Z_i² ≤ 0

in independent standard normal coordinates. Exponentiating the negative of the sum divided by four and applying Markov's inequality yields

    Pr[ℓ(M)≥ℓ(M₀)] ≤ ∏_i [(1+r_i/g_r)/2]^(-1/2).                             (6)

This is one for proportional shapes. It decays with the number of directions that separate the normalized shapes. Equivalently, put M̃=M/det(M)^(1/N) and similarly M̃₀. The bound is det[(M̃+M̃₀)/2]^(-1/2), by taking determinants. Thus no eigendecomposition is required for this pair bound.

Sum the right sides over the supplied shapes whose shares from (1) differ from the true shape's share by more than a specified precision. This bounds the chance of reporting such a share with the profiled maximum likelihood choice. If all the shapes with the same row law assign the same share, ambiguity within that group is harmless for this question. If two identical row laws assign different shares, the best possible row prediction still leaves the split open. No guarantee in (6) asserts that the true shape itself prices a fall highly, that its posterior mean is right on a particular body, or that a data-dependent design satisfies the sampling premise.

## 4. Same feature, opposite likelihood decisions

**A case where larger k shrinks the place share.** On a whole spell let j=1, K_V=τ²jj′ and K_A=u²jj′. With I₀=j′(I+kB)⁻¹j, (1) gives

    α_V = τ²/(τ²+u²+1/I₀).

I₀ strictly decreases in k because B is positive definite. The ratio of the place to action shares never changes. On a single n-turn episode, put L(L+1)=k and r=L/(1+L). Then

    I₀=n−L(1−r^(2n))/(1+r^(2n+1)).                                           (7)

Indeed if w=(I+kB)⁻¹1, then v=kD′w solves (D′D+I/k)v=e₁ for k>0. The interior roots are r and 1/r. The boundaries (1+1/k)v₁−v₂=1 and v_{n+1}=0 give v₁=L(1−r^(2n))/(1+r^(2n+1)). Sum w+Dv=1. This proves (7), also at k=0 by continuity.

**A feature for which k can help a great deal.** For H=1,000 let the only place feature be the number of turns left plus 10 if that number is odd. Its difference g alternates −9,+11. At entry the feature is exactly 1,000. On a life with one spell y=−c1 the true worth is a ramp, and the scaled feature misses the ramp by at most 10c at any place. Take the row shape I+kB+t gg′. For each of the two supplied k values, profile the common scale and t≥0.

Write W=(I+kB)⁻¹, v=g′Wg, u=g′Wy, Y=y′Wy, R²=u²/(vY), l=1+tv. From the rank-one inverse and determinant identities,

    −2ℓ = N log[Y(1−R²+R²/l)/N]+log det(I+kB)+log l + common constant.

Differentiating gives l=max(1,(N−1)R²/(1−R²)) for R²<1. The fitted coefficient equals (u/v)(1−1/l). A constant component −c1 therefore gives entry share (g′W1/v)(1−1/l).

| Supplied life | Share at k=0 | Share at k=1,000 | ℓ(1,000)−ℓ(0) |
|---|---:|---:|---:|
| One steady episode | .00891 | .96940 | −1,631.14 |
| Two episodes with opposite rapid errors | 0 | .96939 | +653.41 |

In the second line g is repeated with one shared coefficient. The episodes are y_±=−c1±c(g−1). Each has the same total −1,000c, and an error of either sign in the suffix value of at most 10c. The two variations cancel in u. Their energy appears in Y. Both rows of the table concern fixed supplied observations and shapes, with no simulated outcomes.

At fixed t=1 in the first line the same change in k moves the share from .009901 to .96846. Thus re-estimating head sizes is necessary for changing the ratio only in the collinear example.

The one-spell fit would benefit enormously from discounting an oscillatory error in one feature. But the covariance bB charges a variance in every rapid direction through the determinant. A steady life offers no such evidence. The additional rapid variation in the second life makes that covariance worthwhile by likelihood. These are tests of a specified fit, not a recommendation to select a weighting by the desired price.

## 5. Does the network supply the missing law?

The kernel at initialization describes what the network would output under the specified initialization. It describes the true worth only if that is an additional premise. Even then the retained part must be specified.

Suppose true worth v* and the retained coordinates u are jointly Gaussian, and the retained prediction is E[v*|u]. The independent residual m=v*−E[v*|u] has covariance

    K_m=K_{**}−K_{*u}K_{uu}⁺K_{u*}.

This follows by subtracting the linear conditional mean and expanding the covariance. If the retained predictor is an arbitrary linear projection P v*, the residual covariance is (I−P)K(I−P)′ and the cross covariance is P K(I−P)′. Omitting it requires a reason. A finite last-layer prior v*=Fβ with all β retained has zero missing field by construction. A finite random-feature approximation to another kernel need not be dominated by it in positive order, so subtracting its Gram need not be a covariance.

**Persistence of a level versus persistence of a rate.** At identical places a lasting level m_i=b for the whole block gives Dm=b e_H, zero on every interior row. A lasting rate instead means m_i=h_i b, where h_i is the actual number of turns left. Since Dh=1,

    Cov(m)=Var(b) h h′,          Cov(Dm)=Var(b) 11′.

One unknown then carries the whole rate. More generally a fixed chain with rate covariance K_r gives S K_r S′ as the level covariance. For an action-dependent walk the reference value is a conditional expectation and the actual future suffix is not that expectation. The fixed-chain formula must not be transferred without a premise linking the two.

For a stationary omitted level with covariance k_j at lag j, away from boundaries,

    Var(Dm_i)=2(k₀−k₁),          Cov(Dm_i,Dm_{i+1})=2k₁−k₀−k₂.

For k_j=τ²ρ^|j| this gives −τ²(1−ρ)² at lag one, a correlation −(1−ρ)/2 for the pure difference. Thus a large and persistent level miss can leave very little of the negative correlation expected by the white-level model. For k_j=τ² exp(−j²/(2d²)) the adjacent covariance is positive at sufficiently large d, asymptotic to τ²/d². A small fitted white-level variance cannot establish that the missed levels themselves are small.

**Applied to the feature layout.** A place feature (f,1,h/H,f h/H) with shared coefficients and fixed f already contains a common rate direction. At identical consecutive f the interior row in that block reads (0,0,1/H,f/H). Its variance is the slope-block weight variance times (1+‖f‖²)/H² for an isotropic prior. Different f introduce differences that are much larger than this rate signal. The weight variance and the normalization of the clock must be interpreted together. The mere presence of the rate in a span does not give it useful variance.

Outside an exact fixed chain, a valid birth covariance of the missing worth must say which observations depend on the same unknowns. If the same physical state, memory, clock and fixed rule recur in a deterministic body, a fixed approximation error recurs too. Treating it as independent on that repetition is another model. A useful premise would connect the continuing payoff under the held program across those occurrences. The architecture alone does not imply such a connection.

[Finite checks](AstraMissedLevelChecks.mjs)
