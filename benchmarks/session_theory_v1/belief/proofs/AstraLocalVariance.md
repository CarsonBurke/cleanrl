> Independent review: the mathematics holds. Not ready as a belief about HalfCheetah's moves. On 128 real near rows with 36-39 overlapping groups, the certified slope error (1.3-2.1) exceeds the slope's own spread (1.2). Once the rows span the affine features, a surprise hardly moves the confidence in act slopes: a 10-sd surprise multiplies their variance by 1.08-1.69 at 1 near row, 1.00-1.05 at 24 and 1.00 at 128, because the scale multiplies an affine patch and not the rough field.
> Set by hand: the grid, cube size, coordinate scaling, features and independence between cubes. Evidence says nothing about cubes not visited.

# Independent local variances with one shared Gaussian solve

A local amplitude can belong to the unknown body itself. The model below lets many places have large amplitude at once. The test for a place is a *whitened innovation* against earlier rows. A large local value that the other rows already determine need not raise the amplitude. The same posterior supplies the level, the slope, and their covariance.

For a fixed number of local features per retained site, an insertion or deletion costs O(k²) arithmetic for k remembered sites, plus one scalar integral per active group at a specified quadrature accuracy. The product update is exact when the whitened local columns of different groups are orthogonal. Otherwise two computable bounds quantify the errors in the posterior slope and log evidence. The bounds may be large. There is no assumption that unwhitened disjoint supports imply orthogonality.

## One law on all inputs

Use a differentiable background GP g with covariance K and subtract any known mean. Fix smooth, locally finite vector features ψⱼ on state and action, independent of the recorded answers. Let

    f(x) = g(x) + ∑ⱼ ψⱼ(x)ᵀ uⱼ,
    p(uⱼ) ∝ exp(−α ‖uⱼ‖²/2 − τ ‖uⱼ‖),      α > 0, τ > 0.

The vectors are mutually independent and independent of g. Take r components in each group for simplicity. This is a positive random variance measure. For each j independently use

    p(v) ∝ v^((r−1)/2) (1+αv)^(−r/2) exp(−τ²v/2),     v > 0,
    λ = v/(1+αv),      uⱼ | λⱼ ∼ N(0, λⱼ I).

Indeed the Gaussian density times this mixing density leaves the integral of v^(−1/2) exp(−‖u‖²/(2v)−τ²v/2), proportional to exp(−τ‖u‖). Conditional on these scales the covariance is

    K(x,x') + ∑ⱼ λⱼ ψⱼ(x)ᵀ ψⱼ(x').

A single scale affects every read of its features, including derivatives. The continuous scale mixture and the quadratic term in its negative log density were chosen together. They give exact one-dimensional local updates and a positive curvature bound for controlling interaction errors. A multiplier of zero on all ψ gives the old global GP exactly. At τ = 0 one can absorb the then Gaussian coefficient field into K. A spatially varying variance does not by itself change the differentiability index of the field.

One explicit covering works on all of Rᵈ, including d = 23. In fixed scaled coordinates use d+1 unit grids translated by j/(d+1) in every coordinate, j = 0,…,d. For each cube take the product of smooth one-dimensional bump functions supported on its closed coordinate intervals, positive inside, flat at zero at the endpoints and equal to one at distance at least 1/[2(d+1)] from the endpoints. For a given x, each coordinate can prevent a unit plateau in at most one of the shifted grids. At least one product is one. At most d+1 products are nonzero. Divide each product by the square root of the sum of their squares, giving Bⱼ with ∑ Bⱼ² = 1. These overlapping functions are fixed before the life. No latent partition is selected.

For a cube centered at cⱼ a simple choice is

    ψⱼ(x) = Bⱼ(x) (1,x−cⱼ) / √(1+‖x−cⱼ‖²).

The unit vector factor is perpendicular to each of its derivatives. Every direction has a nonzero tangent there. Where Bⱼ is locally constant, a group's value read and slope read are orthogonal, while both share λⱼ. This covering proves existence with bounded overlap. Its thin transition zones can create large derivative variances and its constants can be costly. The calculations below also apply directly to a smaller fixed dictionary of smooth compactly supported features. The geometric choice remains a modeling assumption. The scales themselves are inferred.

## Why a surprise raises a nearby slope spread

First isolate one fresh group. Other known Gaussian contributions go in the background. After conditioning on the previous rows, let e be the incoming answer minus the predicted background mean. Write its background variance as s > 0. Let the coefficient read be a, so e | λ has variance s+λ‖a‖² under the group model. For a slope whose background covariance with this answer is d, let c be its coefficient read. Given the new answer and u, the slope is

    background predicted slope + d e/s + qᵀu + independent Gaussian residual,
    q = c − (d/s)a.

If qᵀa = 0 and both q and a are nonzero, its variance after the answer is exactly

    residual variance + ‖q‖² E[λ | e].

The posterior density of λ is its prior times (s+λ‖a‖²)^(−1/2) exp[−e²/(2(s+λ‖a‖²))], normalized. Therefore

    d E[λ | e]/d(e²) = −½ Cov(λ, 1/(s+λ‖a‖²) | e) > 0.

At e = 0 the mean scale is below its prior mean. As |e| tends to infinity it tends to 1/α. With d = 0 a sufficiently large surprise raises slope uncertainty above its pre-write value, even though the new level is now exact. A stationary background at a first site and the plateau features above give d = 0 and cᵀa = 0. With several fresh groups, scale inference concerns a weighted sum of their λ values. Individual scales can compete.

There is an exact example with overlapping groups in the specified covering. At an integer lattice point one grid contributes zero to all derivatives, and the other d are on plateaus with Bⱼ = 1/√d. At a first read with a stationary differentiable background, the slope and level have zero covariance for every set of scales. The incoming variance is s+λ̄ with λ̄ the average of the d scales. By exchangeability E[λⱼ | e] = E[λ̄ | e], strictly increasing in e² by the same covariance formula. Every nonzero directional slope has strictly positive total feature derivative energy. Its posterior variance therefore increases strictly with this squared surprise. This statement is about the exact law even when the product approximation has nonzero interaction error.

For many rows, the isolated group's posterior scale density contains the factor

    det(I+λG)^(−1/2) exp[½ λ bᵀ(I+λG)⁻¹ b].

Here G and b are the whitened statistics defined below. Replacing b by t b increases the posterior scale in likelihood ratio order as t² increases when b ≠ 0, since the derivative of λ bᵀ(I+λG)⁻¹ b is bᵀ(I+λG)⁻²b > 0. An arbitrary new answer need not increase local uncertainty. It may settle a slope, contradict an earlier surprise or redirect probability to another location. The unconditional expected posterior variance of any fixed slope still decreases by the variance of its posterior mean.

## Exact storage and an inexpensive posterior

For k distinct remembered sites put Φᵢⱼ = ψⱼ(xᵢ)ᵀ in blocks, retaining only groups with some nonzero read. With K = LLᵀ on the sites form

    A = L⁻¹ Φ,      z = L⁻¹ y,      G = AᵀA,      b = Aᵀ z.

The posterior density of all active u is exactly proportional to

    exp[−½ uᵀ(αI+G)u + bᵀu − τ ∑ⱼ ‖uⱼ‖].

For a new input with background covariance column kₓ and self-variance kₓₓ let

    l = L⁻¹ kₓ,      s² = kₓₓ − lᵀl,
    wᵀ = (Φₓ − lᵀ A)/s,       e = (yₓ − lᵀ z)/s.

Append wᵀ to A and e to z. Then G gains wwᵀ and b gains we. New groups require zero columns on old sites. These are **background** innovations. The posterior predictive answer also includes the coefficient contribution. Both w and e remove what the background covariance would predict from earlier sites. Exact repeats are skipped. A conflicting answer at an exact repeat contradicts the model.

For arbitrary deletion i let P = K⁻¹, C = PΦ and h = Py. Subtract CᵢᵀCᵢ/Pᵢᵢ from G and Cᵢᵀhᵢ/Pᵢᵢ from b, with Cᵢ a row vector. This follows by conditioning the deleted row on all the others. The remaining inverse is the Schur complement in P. Orthogonal triangular-factor deletion can avoid explicitly storing P. A group whose last read disappeared returns to its prior if only the retained likelihood is used. Retention chosen from answers can itself convey information. This algebra gives the retained-row likelihood and does not condition on that selection event.

Let Dⱼ = αI+Gⱼⱼ, D block diagonal, and change variables to xⱼ = Dⱼ^(1/2)uⱼ in the following posterior calculation. These xⱼ are coefficient coordinates. Define

    h = D^(−1/2)b,    H = D^(−1/2)(G−blockdiag G)D^(−1/2),
    P₀ = I+H = D^(−1/2)(αI+G)D^(−1/2) ≽ η I,
    η = α / maxⱼ λ_max(Dⱼ) > 0.

The exact posterior π in these coordinates has negative log density, up to a constant,

    V(x) = ½ xᵀP₀ x − hᵀx + τ ∑ⱼ ‖Dⱼ^(−1/2)xⱼ‖.

For a block vector t take the product approximation Q with independent densities

    Qⱼ(xⱼ) ∝ exp[−½‖xⱼ‖² + tⱼᵀxⱼ − τ‖Dⱼ^(−1/2)xⱼ‖].

The direct choice t = h drops only the cross terms. One can also take t = h − Hm_old with the preceding product mean expressed in current coordinates. Every bound below holds for *any* t with its actual residual. There is no need to assume convergence of an iteration. If H = 0, t = h gives the exact posterior.

Each group requires just a scalar integral. In the original u coordinates put b'ⱼ = Dⱼ^(1/2)tⱼ, Mⱼ(λ) = λ(I+λGⱼⱼ)⁻¹. Multiply the mixing density by

    det(I+λGⱼⱼ)^(−1/2) exp[½ (b'ⱼ)ᵀ Mⱼ(λ) b'ⱼ].

Let Zⱼ be its integral with the normalized mixing law. Given λ the coefficient is Gaussian with mean Mⱼ(λ)b'ⱼ and covariance Mⱼ(λ). Average the Gaussian first and raw second moments and transform to x coordinates. Denote the resulting means by mⱼ and covariances by Sⱼ. These are one-dimensional integrals, not independent fits on overlapping neighborhoods. For r = 1 one can instead integrate the two truncated normal halves of exp(−Dⱼu²/2 + b'ⱼu − τ|u|) directly.

## Error certificates for the fitted evidence and slope

The following bounds isolate interaction error for exact scalar integrals. Write

    Rⱼ² = ‖hⱼ−tⱼ−∑ᵢ Hⱼᵢ mᵢ‖² + ∑ᵢ tr(Hⱼᵢ Sᵢ Hⱼᵢᵀ),
    R² = ∑ⱼ Rⱼ².

This is the Q mean square of the difference between the exact and product log-density gradients. It includes any lag from using an earlier mean. Define

    L_low = log p_background(y) + ∑ⱼ log Zⱼ
            + (h−t)ᵀm − ½mᵀHm.

Then

    0 ≤ log p(y) − L_low = KL(Q ‖ π) ≤ R²/(2η),                 (1)
    W₂(Q,π) ≤ R/η.                                             (2)

The gap identity follows by taking the expected log density ratio. In particular a true one-step log predictive score is bracketed by subtracting the previous upper endpoint from the new lower one and the previous lower endpoint from the new upper one, for the same retained prefix with the new row appended. A large interval flags an unresolved comparison. It is unsafe to select a scale law using only a lower bound of unknown tightness.

Here is a proof of the inequalities. Write U for the product negative log density and let T be the quadratic optimal transport from Q to π, with d(x) = T(x)−x. The map is the gradient of a convex potential. For smooth strictly convex regularizations, the change of variables, log det DT ≤ tr(DT−I), integration by parts and the curvature bound on V give

    KL(Q ‖ π) = E_Q[V(x)−V(T(x)) + log det DT]
               ≤ E_Q[d·(∇U−∇V)] − η E_Q‖d‖²/2
               ≤ R W₂ − η W₂²/2 ≤ R²/(2η).

For the sharper transport bound, integration by parts under both laws gives

    E_Q[d·(∇V(T)−∇U(x))] = E_Q tr(2I−DT−(DT)⁻¹) ≤ 0.

Strong convexity then gives η W₂² ≤ E_Q[d·(∇U−∇V)] ≤ R W₂. Replace each norm by √(‖u‖²+ε²) and take ε down to zero to obtain the same bounds. Gaussian tails dominate the relevant moments, and the common nonsmooth terms cancel in the score difference. These arguments are analytical, with no sampled bodies.

For a scalar target such as a directional derivative, let k_T denote its background covariance with the sites, v_T its background variance, and ψ_T its coefficient column. The exact posterior target is

    k_Tᵀ K⁻¹ y + cᵀx + ξ,
    c = D^(−1/2)(ψ_T−Φᵀ K⁻¹ k_T),
    ξ ∼ N(0, v_T−k_Tᵀ K⁻¹ k_T), independent of x.

A group read only by this target has its exact independent prior and can be appended with zero G and b. Under Q the target mean uses cᵀm and its variance adds ∑ⱼ cⱼᵀ Sⱼ cⱼ to the ξ variance. Couple ξ identically. The absolute errors of both the target mean and its **standard deviation** are at most ‖c‖R/η. For standard deviation use the reverse triangle inequality after centering the coupled variables. Thus a nonnegative upper bound on the slope variance under the stated law is the square of the approximate slope standard deviation plus its error allowance, with the addition performed before squaring. The same reasoning works for a finite action contrast.

## A local certificate that need not pay for every other region

For the block coupling strengths put Cⱼᵢ = ‖Hⱼᵢ‖op. In an optimal coupling of Q and π write δⱼ² for the expected squared distance between the two copies of block j. Let R_vec have entries Rⱼ. Then

    δ ≤ R_vec + C δ      entrywise,       ‖δ‖₂ ≤ R/η.            (3)

For the proof, condition on the two copies of all blocks except j. The exact conditional at j is the local product formula with field hⱼ−∑ᵢ Hⱼᵢ xᵢ. Its curvature is at least one. The transport inequality just proved bounds its W₂ distance to Qⱼ by the norm of the difference in fields. Replacing only this pair of blocks by a conditionally optimal coupling preserves both marginal laws and every other block's cost. The original total cost was minimal, so its cost for j is no larger than the replacement cost. Add and subtract the field evaluated on the product copy, and use the L² triangle inequality. This gives (3). The proof does not require the original pair of blocks to be conditionally independent of either complement.

For the target above set w₀ⱼ = ‖cⱼ‖, wₚ₊₁ = Cᵀ wₚ. For each nonnegative integer l, both the mean and standard deviation errors are bounded by

    ∑ₚ₌₀…ₗ₋₁ wₚᵀ R_vec + ‖wₗ‖₂ R/η.                             (4)

This follows by iterating (3) and applying Cauchy–Schwarz to the remainder. Every finite truncation is valid even when the series would not converge. If the spectral radius of C is less than one, the infinite version is w₀ᵀ(I−C)⁻¹R_vec. If the target sees an isolated set of blocks, the calculation can be restricted to its connected component. An unsupported claim that interactions are weak is unnecessary.

A useful alternate global bound avoids the small eigenvalue estimate η. In the original u coordinates let a_T = ψ_T−ΦᵀK⁻¹k_T. The potential has curvature at least α. Its squared gradient residual in these coordinates is at most ∑ⱼ λ_max(Dⱼ) Rⱼ². Applying (2) in these coordinates gives the target error bound

    ‖a_T‖ √(∑ⱼ λ_max(Dⱼ) Rⱼ²) / α.

One can use the smaller of the valid bounds. The log evidence upper gap also admits ∑ⱼ λ_max(Dⱼ) Rⱼ²/(2α).

## Strongly coupled groups

If a few groups repeatedly explain the same rows, one can evaluate their mutual interaction exactly without changing the prior. Treat their union as one computational block in D, retaining all entries Gᵢⱼ internal to that block. The penalty becomes τ times the sum of the original group norms after the block change of coordinates, still convex. All the transport and log evidence bounds apply with only the remaining cross-block terms in H. Within a block integrate one scale per original group. If Λ is the block diagonal matrix of λⱼI, the conditional covariance becomes (Λ⁻¹+G_block)⁻¹ and the determinant factor is det(I+Λ G_block)^(−1/2). This costs a higher-dimensional integral. Taking a single block for the entire active set is exact but generally expensive. Bounds for a chosen small-block computation reveal when the remaining coupling is too strong.

There is a second bound for the nearly Gaussian regime. Use as reference the fully coupled Gaussian posterior with τ set to zero and α unchanged. This amounts to one GP with covariance K+ΦΦᵀ/α. The original-coordinate score difference has squared norm J τ² almost surely for J active groups. The target mean and standard deviation errors relative to that reference are at most ‖a_T‖ τ√J/α, independent of the conditioning of the whitened cross Gram. Its variational evidence gap is at most J τ²/(2α). For the latter lower endpoint include the actual prior normalization and the reference expectation of the norm penalty. Dropping them would compare different priors.

## Practical cost and scope

With m scalar feature columns touched by the k retained sites, insertion or deletion costs O(k² + km + m²). The m² part maintains cross statistics and the residual certificate. Each additional evaluation of (4) costs quadratic time in the number of groups at fixed block size. These are dense bounds. Only groups incident to at least one current read are needed. The overlapping-grid example gives m ≤ (d+1) r k. The constants in this naive count can be large. The part of a group's coefficient space perpendicular to its observed columns integrates to one conditional on λ. Working within the span of its reads therefore lowers the total coefficient dimension to at most (d+1)k for this construction. For a slope outside that span add its independent conditional Gaussian variance averaged over the same posterior scale. Equivalently retain the full block for queried groups when applying the transport bound.

The integral work per group is a small eigendecomposition and scalar quadrature with weighted Gaussian moments. Formulae (1)–(4) concern exact moments. They do not certify arbitrary numerical quadrature. One way to enclose the integrals uses bounded λ and the v representation. The likelihood factor is at most exp(‖b'ⱼ‖²/(2α)), the conditional mean norm at most ‖b'ⱼ‖/α and the conditional covariance norm at most 1/α. The unnormalized prior tail for v ≥ V is bounded by the corresponding gamma tail of v^((r−1)/2) exp(−τ²v/2). Use these bounds for truncation, and interval bounds on compact subintervals after v = t². The factor at t = 0 is regular for integer r ≥ 1. Ratios use positive lower bounds for the normalizing integrals. This gives a deterministic check without claims of a uniform quadrature budget for arbitrarily large surprises.

The update prices a derivative of the actual unknown function under the specified prior. It gives no guarantee of correct transfer across a physical contact, no pathwise comparison with a posterior that remembers erased answers, and no conclusion that a highly uncertain place is useful for reward. Large coefficients can also explain a wrong mean, a poor representation of the policy graph or an unresolved change in slope. A calibration claim still needs predictions made before seeing each answer.
