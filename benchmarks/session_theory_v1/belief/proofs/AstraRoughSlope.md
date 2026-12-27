> Independent review: the shared covariance, the slope-write limit and the spectral floor hold (checked by hand and numerically). The evidence-score section, the shared-direction matrix and the continuity argument cited from AstraMatCost were not reviewed.
> Scope: the linear read of the smooth part's slope is right in mean square under both laws only for rows fixed beforehand. Under the cell law, rows chosen from past values can break it. If a fixed candidate row is taken with probability P and selection leaves the slope covariance unchanged, 2 - 1/P <= met/foretold fall <= 2, and the lower bound is sharp for every B/M > 0. In a real life P is tiny, so this guarantees little there; the fall must be measured.

# What a rough component teaches about an action

**By hand.** A Gaussian belief that predicts the size of close-pair misses can have the wrong posterior about the effect of a command. This happens even when its covariance is exactly right at all pairs. The decisive distinction is between a derivative of the smooth motion, an actual finite contrast of total motion and the derivative of a mean conditional on a random boundary.

## Is there new evidence for a rough component?

Use centered answers and fix the coordinate transform and smooth kernel K. The null claims below use the full history of a fixed correctly specified Gaussian law, nonsingular distinct rows and a policy depending only on past observations and independent private randomness. Suppose the current observations are y at I and the new one Y at x. Use any second covariance R and consider K+bR, b≥0. At b=0, write

    w=K_II⁻¹ K_Ix,      α=K_II⁻¹ y,         m=wᵀy,       V=K_xx−K_xI w.
    ξ=(Y−m)/√V.

The one-sided derivatives use only this factorization,

    V̇ = R_xx−2wᵀR_Ix+wᵀR_II w,
    ṁ = (R_xI−wᵀR_II) α.

For V̇ the derivative of the minimizing prediction weights cancels by the normal equations. For ṁ differentiate the inverse. Unless a row is redundant, put t=V̇/V, p=ṁ/√V. Under the exact smooth law the derivative of the fresh log evidence and its conditional variance are

    S = t(ξ²−1)/2+p ξ,          I = t²/2+p².                              (1)

This uses the first four moments of the centered normal. The two terms are orthogonal. Both a variance discrepancy and a signed correction of the mean enter. If the smooth scale is unknown, its log covariance multiplier score is (ξ²−1)/2. A predictable linear combination can remove that score. A choice made from the very same innovations is not automatically calibrated. The efficient fixed-design variance part after subtracting the nuisance uses weights t minus their average. With every design adaptive, the score itself stays centered for the fixed true shape and scale. For small R at finite precision, an algebraic t or p can still be overwhelmed by rounding.

A sequential identity avoids a cutoff or a bounded-residual assumption under the null. For any previsible λ with λt<1,

    log E[exp(λS) | past,x]
        = −λt/2 − log(1−λt)/2 + λ²p²/[2(1−λt)].

Complete the square in the scalar normal. Summing λS minus this expression and exponentiating gives a nonnegative mean-one martingale. The log likelihood ratio between *fully specified* alternatives has the same property after exponentiation. These are checks, not additions to the actor's objective. Fitted lengths under a misspecified law, or using later answers to choose the tested direction, invalidate the literal null. The likelihood-ratio statement assumes local absolute continuity on each finite record and a common sampling rule or its likelihood included. Second-moment statements for weighted sums assume integrability.

If one forecasts with frozen old rows and then with all new rows, define u=m_now−m_old, e=Y−m_now, V the current conditional variance and V₀ the frozen one. Then

    (Y−m_old)²−e² = u²+2u e.

Under the exact model all of u,V,V₀ are previsible. The second term has mean zero and conditional variance 4u²V. With predictable weights w, w(e²/V−1) has variance 2w² and w u e has variance w²u²V. Thus the claimed change in the center and calibration of the new spread can be tested separately. In particular w=1−V/V₀ emphasizes rows helped by new data, under a fixed nested kernel. A label depending on actual contacts *during* the observed landing need not be previsible. Even if ξ is exactly standard normal,

    E[ξ² | |ξ|>c] = 1+c φ(c)/(1−Φ(c)),

about 3.30 at c=1.3. Bins formed by ranking a whole future adaptive path can also use the very errors being tested. Use the predicted current geometry or earlier quantiles for a martingale claim. A conditional audit on a later contact label remains a useful diagnostic, with a different target.

## Identical two-point statistics, different knowledge of slopes

In Euclidean scaled input distance d take

    S(d)=(1+κ_s d) exp(−κ_s d),         R(d)=exp(−κ_r d).
    f=g+h,    Cov(g)=A S,               Cov(h)=B R,

with A,B positive. Take a single continuous Gaussian draw of g and make h independent of it. Two laws of h are instructive.

* A Gaussian field with kernel B R.
* A field constant within each cell of a stationary isotropic Poisson hyperplane partition. On each cell take an independent centered level of variance B. Use one partition and one set of levels throughout life.

For the second law parameterize oriented planes by a uniform unit normal u and signed threshold c, with intensity β du dc where du has total mass one. The measure of planes separating two points is β E|u₁| times their distance by integrating over c. Set β=κ_r/E|u₁|. The probability of no separating plane is exp(−κ_r d). Cells are intersections of half spaces. Conditional on the partition E[h(x)h(y)] equals B times the indicator of membership in the same cell, giving B R after averaging. The number of planes meeting a fixed compact box is finite almost surely. At a fixed interior point the derivative of h is zero almost surely. The smooth gradient has increment variance O(distance). Gaussian moments of order above twice the input dimension and the continuity argument in AstraMatCost.md §4 give a C¹ version of g. Dense exact values in an open neighborhood identify the derivative of g there by arbitrarily short differences. For an adaptively selected point a condition excluding a boundary point itself is needed.

Under the first law, a full finite set I of distinct readings gives for any remaining short contrast at x, unit v and l tending to zero,

    Var(f(x+lv)−f(x) | I)=2B κ_r l + O_I(l²).

The kernel increments at every fixed observed location are Lipschitz, so the Schur reduction is O_I(l²). The full field has no mean-square action derivative. Differentiating its mean away from observed sites does not cure this. At an observed site the exponential part can even put a cusp in the fitted mean. The two laws agree on the prior covariance of every finite set and the squared risk of any fixed linear readout on a fixed design. Both laws lack a mean-square derivative. They disagree on pathwise derivatives, conditional distributions and optimal nonlinear use of rows. In the partition law even though raw secants converge almost surely, their second moments diverge. For normal cell levels either law yields E[f(x+lv) given f(x)=y]=y[A S(|l|)+B R(|l|)]/(A+B). The right derivative is −y Bκ_r/(A+B), whereas under the partition law E[∂_v f(x) given f(x)=y]=0. The unobserved boundary enters the derivative of the mean. See AstraTwoRead.md for the exact two-reading risk.

## Even the smooth-component slope has a floor

For the Gaussian sum, observing f **everywhere** in Euclidean dimension q leaves uncertainty about g. Let Ŝ,R̂ denote spectra normalized to integrate to one. The residual spectrum after all observations is

    W(ω)=A Ŝ(ω) B R̂(ω)/(A Ŝ(ω)+B R̂(ω)).                            (2)

For a proof, regard each f(x) as having feature vector exp(iω·x)(√(A Ŝ),√(B R̂)) in two copies of Fourier L². Their span closes to all multiples of the pair with a scalar factor square integrable against the sum spectrum. Orthogonality to all exponentials gives an L¹ function with zero Fourier transform, hence zero. Project the vector for g(x), whose second coordinate vanishes, onto that subspace pointwise. Its residual power is (2). The derivative introduces the corresponding factor iω_j. Joint Gaussianity makes this projection the full conditional mean. The projection residual is independent of every observation of the sum. Thus even an adaptive life restricted to the sum cannot do better.

For one unit coordinate the irreducible variance is

    F = ∫ ω₁² W(ω) dω.
    F/(A κ_s²) = E[1/(1+λ X (1+(κ_r²/κ_s²−1)X)^((q+1)/2))],
    λ=(q+1) A κ_s/(B κ_r),       X ~ Beta(1/2,(q+2)/2).                   (3)

To see this, the normalized index-ν density is Γ(ν+q/2) κ^(2ν) (κ²+|ω|²)^(−ν−q/2) / [π^(q/2) Γ(ν)]. The smooth prior derivative variance is Aκ_s². Under the smooth derivative spectral measure, radial integration with X=κ_s²/(κ_s²+|ω|²) gives the beta law. The smooth to rough density ratio including amplitudes is λ X (1+(κ_r²/κ_s²−1)X)^((q+1)/2). Substitute it into (2).

For equal ranges and q=1, F/(A κ_s²)=2/(1+√(1+2A/B)), by substituting X=sin² t. In general as B/A tends to zero with ranges fixed,

    F/(A κ_s²) ∼ π / [BetaFn(1/2,(q+2)/2) √λ].

Use u=λX and dominated convergence with integrable upper bound C u^(−1/2)/(1+c u). The integral of u^(−1/2)/(1+u) is π. This is the origin of the √(AB) variance floor. It applies to the smooth derivative, not to the finite contrast of the actual sum which dense total-field observations can learn.

There is a matching order from just two measured sites. For an available x and x+lv compare the secant of f with ∂_v g(x). Its exact mean-square miss at fixed sites is

    A[κ_s² + 2(1−S(l))/l² − 2κ_s² exp(−κ_s l)] + 2B(1−R(l))/l²
      = (4/3)A κ_s³ l + 2B κ_r/l + O(A l²+B).

The stated coefficient follows by expanding the exponential. Balancing the leading terms gives l²=3B κ_r/(2A κ_s³). If the pair is available this bounds the posterior slope variance by the same order as the all-observation lower bound. The scale is a property of this inference problem. It does not authorize manufacturing a second landing or prescribing an action displacement without accounting for pay and the motion of the state.

## The correct variance for a new row

For the Gaussian sum with an exact fixed finite history containing an anchor x, one more value Y=f(x+lv) updates a smooth-component slope T by Cov(T,Y | I)² / Var(Y | I) in squared-mean units. At B>0 the numerator is O_I(l²), since the cross-covariance vanishes at the anchor and is Lipschitz. The denominator is 2B κ_r l+O_I(l²), so the drop tends to zero. At B=0 let T=∂_v g(x) and assume its conditional variance σ² is positive. Mean-square differentiability gives Cov(T,Y | I)=l σ²+o(l) and Var(Y | I)=l² σ²+o(l²), so the drop tends to σ². There is no continuity of this statement in B at the origin when l is simultaneously approaching zero.

For fixed B=0, the variance near a single observation is A(1−S(l)²)∼A κ_s² l². On a local stencil with bounded weights reproducing constants and coordinates of scale l, Taylor cancellation reduces this to O(A l³). A possible contact jumped with probability proportional to l and order-one jump height contributes order l. A continuous kink crossed with that probability and order-l effect contributes order l³. These are orders of isolated mean squares under the stated crossing probabilities and conditional sizes. They are not lower bounds on conditional errors. The latter may be invisible in the fitted exponent. A post-landing contact flag does not determine which of these cases occurred between two **input** rows.

## Shared rough directions

For vector positions and velocities consider the separable sum K=S A+R B where A is a positive definite output matrix and B positive semidefinite. Simultaneous diagonalization of the output matrices by whitening A reduces this to scalar laws S+λ_j R. It preserves positive semidefiniteness and costs no extra observation sites. A read cᵀ f has a mean-square derivative precisely when cᵀ B c=0. Thus the relevant test is on the continuation's output direction. A badly predicted joint coordinate may matter little when the future value is insensitive to it. A small residual concentrated in a sensitive direction may matter a great deal.

One can read evidence for that structure without selecting any simulated alternatives. At B=0 whiten outputs by A. For a prospective rank-one addition b vvᵀ with unit v, write ξ for the vector of fresh standardized errors and p for the vector of mean derivatives in (1) under a putative common scalar rough coefficient. The derivative of log evidence along vvᵀ is vᵀD v, with

    D = (t/2)(ξ ξᵀ−Id) + (ξ pᵀ+p ξᵀ)/2.

Indeed rotate v to the first coordinate and use the scalar formula there. The leading eigenvector of the past sum names the rough direction favored at first order if its eigenvalue is positive. Under a known Gaussian null and a predictable direction, the current signed derivative is centered with conditional variance t²/2+(vᵀp)². Scoring the direction picked from those same current errors as if it had been specified beforehand would be biased. This construction assumes a common spatial shape and full outputs at all the same sites. Different amplitudes alone can share a spatial factor. Nonproportional component Gram matrices generally cannot.

## Which limit of the slope write applies?

Keep the distinct noiseless history I fixed including x. Let σ²=Var_{B=0}(T | I)>0 for T=∂_v g(x). For Δ=f(x+lv)−f(x), expansion as B,l→0 gives

    Cov(T,Δ | I)=l σ²+O_I(l²+B l),
    Var(Δ | I)=l² σ²+2B κ_r l+O_I(l³+B l²).

Indeed K_II⁻¹ at B differs from the inverse at zero by O_I(B), Cov(f_I,Δ)=l Cov_0(f_I,T)+O_I(l²+B l), and the raw increment variance is A κ_s² l²+2B κ_r l+O(l³+B l²). Subtract the Schur terms. For B/l→r in [0,∞] the slope variance removed by the row tends to

    σ⁴/(σ²+2κ_r r),

with zero at infinity. The order of the limits in B and l is consequential. This comparison holds for a fixed history. A growing history can also shrink σ² and change all constants.
