# When is the greedy action a genuine local maximum?

Consider one fixed unknown θ ∼ N(m,C) in finite dimension, with C positive semidefinite. Each action a earns θ·a − ‖a‖²/2. Its only observation is that reward plus fresh independent N(0,v) noise, with v > 0. Adding back the known cost gives the equivalent observation Y = θ·a + ε. Let V[j] denote the optimal expected sum with j actions left, V₀ = 0, and write Q[h+1](m,C,a) for the value of a prescribed first action with h further actions chosen optimally. The horizon is finite, with no discount.

**The greedy action a = m is a local maximum of Q if and only if it is a global maximum. In that case it is unique.** A zero gradient alone can give a different answer. In particular the greedy action can have zero gradient and strict ascent in every radial direction at an isotropic centered prior. For longer horizons the action value can even have a linear cusp there.

## Precise classification

If h = 0 or C = 0, the greedy action wins uniquely. Otherwise, if Cm ≠ 0, scaling a to (1+t)m gives strict improvement for all sufficiently small t > 0, with a positive lower bound on the right difference quotient.

If Cm = 0, remove the known mean as explained below. Write λ = λmax(C) > 0 and x = λ²/v. Define

    k₀ = 0
    k[j+1] = k[j] + 1/(1 − x k[j])    when x k[j] < 1.

Stop at the first index n with x k[n] ≥ 1. This index exists since k[j] ≥ j while the recursion runs. For a unit top eigenvector e put Δ[h](t) = Q[h+1](m,C,m+t e) − Q[h+1](m,C,m).

- For h ≤ n the gradient at m is zero and Δ[h](t) = (x k[h] − 1)t²/2 + O(t⁴). If x k[h] ≤ 1, m is the unique global maximizer. At equality the loss along e is of order t⁴. If x k[h] > 1, every sufficiently small nonzero t improves the value.
- If x k[n] = 1 and h = n+1, the gradient at m is still zero, but Δ[h](t) is positive of order |t|^(4/3).
- In all remaining cases V[h](0,C) > 0. Along at least one informative eigenvector there is an upward cusp c|t| + o(|t|) with c > 0. The cusp rules out a gradient. For C = λI it holds along every unit vector with the same c.

The result concerns the greedy action only. It makes no assertion about other stationary points of the Bellman objective.

## Bellman equation and existence

With D denoting the current covariance and Z a standard normal innovation, set

    g = Da / √(v + aᵀDa)
    m⁺ = m + g Z
    D⁺ = D − ggᵀ
    Q[j+1](m,D,a) = m·a − ‖a‖²/2 + E V[j](m⁺,D⁺)
    V[j+1](m,D) = max_a Q[j+1](m,D,a).

These formulas follow by Gaussian conditioning, including for singular D. Cauchy–Schwarz for D gives

    [v/(v+aᵀDa)] D ≼ D⁺ ≼ D.

In particular finite observations with positive noise preserve the covariance kernel. Also ‖g‖² ≤ ‖D‖op. Zero actions and perfect information give 0 ≤ V[j](m,D) ≤ j(‖m‖²+tr D)/2. Consequently Q[j+1] is bounded above by m·a − ‖a‖²/2 + j(‖m‖²+tr D)/2, since posterior second moments average to the prior second moment. Maximizers therefore lie in a finite ball uniformly on each compact set of states. Induction from V₀ gives continuity of Q by dominated convergence, using a constant times 1+Z² on compact sets, then continuity of V and attainment by maximization on that ball. The measurable maximum theorem on compact balls, applied on a countable exhaustion of state space, gives Borel maximizing selectors. Thus optimal deterministic adaptive policies exist. Independent randomization cannot improve the Bellman optimum.

For any policy of nonnegative total expected return, the pointwise inequality θ·a − ‖a‖²/2 ≤ ‖θ‖² − ‖a‖²/4 implies

    E ∑ ‖a_i‖² ≤ 4j(‖m‖²+tr D).

Infinite expected energy forces return −∞. These observations justify all finite-energy policy comparisons below.

## A partially unknown greedy action

Suppose Cm ≠ 0 and h ≥ 1. Compare m with (1+t)m for t > 0. After rescaling, the latter observation measures θ·m at precision q+ρ, where q = 1/v and ρ = ((1+t)²−1)/v. It can simulate two conditionally independent observations of precisions q and ρ. In detail, write B for the rescaled observation and draw an independent η ∼ N(0,1/q+1/ρ). Use

    B₀ = B + ρ η/(q+ρ)
    B₁ = B − q η/(q+ρ).

Their errors have variances 1/q and 1/ρ and zero covariance, hence are independent Gaussian errors. Follow the optimal continuation for the original first action using B₀, withholding B₁ until the last action. Let D be the random covariance just before the last action under this continuation, ignoring B₁. Because intermediate actions ignored B₁, its error remains independent of the simulated history and θ. Using B₁ for final exploitation raises expected value by exactly

    E [ ρ ‖Dm‖² / (2(1 + ρ mᵀDm)) ].

Indeed the optimal last action is the posterior mean and the increase in its expected squared norm is the trace of the extra covariance reduction. The law of D is the original law, independent of t. The kernel inequality gives Dm ≠ 0 almost surely, and D ≼ C supplies domination. Dividing by t, the gain tends to E‖Dm‖²/v > 0. The immediate cost is only t²‖m‖²/2. This proves strict ascent without differentiating an optimal continuation.

When Cm = 0, θ = m + ξ with ξ in the range of C and m in its kernel. The known kernel component contributes ‖m‖²/2 − ‖Pker a − m‖²/2 each step and can be subtracted from observations. Its optimal action is always m. The orthogonal range component is exactly the prior N(0,C) problem. Thus it suffices below to work at mean zero. Perturbations in the kernel simply add their negative quadratic cost.

## Quadratic envelope and sharpness

For 0 ≼ D ≼ λI and r = ‖a‖,

    ‖g‖² ≤ λ(aᵀDa)/(v+aᵀDa) ≤ λ²r²/(v+λr²) ≤ x r².

The last inequality is strict for r > 0. Induction gives V[j](y,D) ≤ k[j] ‖y‖²/2 for every j ≤ n. Given the bound for j, the Bellman upper bound is

    k[j] ‖y‖²/2 + sup_a [y·a − (1−x k[j])‖a‖²/2],

which yields k[j+1] whenever x k[j] < 1. In particular V[j](0,C) = 0 for j ≤ n. For h ≤ n the sharper estimate

    −r²/2 ≤ Q[h+1](0,C,a) ≤ −r²/2 + k[h] λ²r²/[2(v+λr²)]

proves differentiability with zero gradient at zero, strict global optimality when x k[h] ≤ 1, and an upper bound of −λr⁴/[2(v+λr²)] in the equality case.

For the matching expansion, take a first probe u e and use only that eigenline. Let z and p be its posterior mean and variance. With j remaining actions use b e where b = z/(1−x k[j−1]). The scalar update is

    z⁺ = z + p b Z / √(v+p b²)
    p⁺ = p − p² b²/(v+p b²).

The exact conditional residual is

    z b − b²/2 + k[j−1] E[(z⁺)² | z,p]/2 − k[j] z²/2
        = −k[j−1] b² [x−p²/(v+p b²)]/2.

This follows by completing the square in b. Starting from p = λ, the variance decrease before the current action is bounded by x times the sum of earlier squared actions, including u². The bracket is at most 2λ(λ−p)/v + λ³ b²/v². Every subsequent b has fourth moment O(u⁴) since the first posterior mean is λuZ/√(v+λu²), and at each later step

    |z⁺| ≤ |z| [1 + √x |Z|/(1−x k[j−1])].

There are only finitely many independent innovations and all denominators used are positive. Cauchy–Schwarz now bounds the expected sum of residuals by O(u⁴) in absolute value, and expected total energy is O(u²). Telescoping gives this feasible policy's return

    −u²/2 + k[h] λ²u²/[2(v+λu²)] − O(u⁴).

Together with the upper bound this gives the stated expansion and the two-sided quartic loss at equality. It also supplies a specific nearly costless policy for the critical case below.

## Exact comparison under a small probe

Let e be any unit eigenvector with Ce = μe, μ > 0. After a probe t e at zero mean, the conditional parameter has the same distribution as

    θ′ = Bθ + δe,       θ ∼ N(0,C)
    B = I + (s−1)eeᵀ,  s = √[v/(v+μt²)]
    δ = μt Z/√(v+μt²).

Indeed BCBᵀ reduces that variance from μ to μs² and leaves the other eigenvalues unchanged. Here Z is the observed innovation, and θ on the right is a fresh centered variable independent of Z. For fixed Z, take any centered h-step policy π prescribing b_i. Play a_i = B⁻¹b_i. Subtract δe·a_i from the cost-corrected observation θ′·a_i + ε_i, obtaining exactly θ·b_i + ε_i, since B is symmetric. Feed that to π. The mapping of histories and actions is invertible, with no change of measure. The change in the true stage reward is exactly

    (δ/s)(e·b_i) − (s⁻²−1)(e·b_i)²/2.

This verifies both the linear signal term and the quadratic cost term, including their signs. Write W_π for the expected centered return, P_π = E_π ∑ e·b_i, and L_π = E_π ∑ (e·b_i)². Since δ/s = μtZ/√v and s⁻²−1 = μt²/v, the exact identity is

    Q[h+1](0,C,t e) =
        −t²/2 + E_Z sup_π [W_π + (μtZ/√v) P_π − μt² L_π/(2v)].

The supremum is conditional on the innovation. Borel Bellman selectors above ensure attainability. A useful consequence, obtained by using the same history correction with B = I, is

    V[h](y e,C) = sup_π [W_π + y P_π].

This is a finite convex even function of y. Evenness follows by reflecting θ and every action, which preserves the observation law. If the penalty term is dropped in the exact identity, the resulting upper bound differs from the true value by O(t²) as t tends to zero. To see this choose the optimizer at shifted mean y e with y = μtZ/√v. Its energy is at most 4h(tr C+y²), whose expectation is bounded locally in t.

One more symmetry will be useful. Given a centered policy with fixed first action b₁, start a second policy with that same action, negate the first cost-corrected observation internally, and then negate all future actions of the simulated policy, passing through subsequent cost-corrected observations unchanged. This simulates the original policy at −θ with the first noise negated. Its expected return and energy agree with the original's, and the expected sum of future actions changes sign. An equal mixture keeps the first action and makes the expected sum of future actions zero. Thus P_π = e·b₁ for that mixture. Reflecting every action, including the first, reverses P_π while preserving W_π and L_π. Both comparisons are valid even if the optimal policy is required to be deterministic, since the randomized value is bounded above by the deterministic optimum.

## Critical order

Suppose x k[n] = 1. The global bound above gives V[n+1](0,C) = 0. For arbitrary y and 0 ≼ D ≼ λI it gives

    V[n+1](y,D) ≤ k[n] ‖y‖²/2
        + sup(r≥0) [‖y‖ r − λr⁴/(2(v+λr²))].

For r² ≤ v/λ the penalty is at least λr⁴/(4v). For r² ≥ v/λ it is at least r²/4. Maximizing the two resulting bounds gives O(‖y‖^(4/3)+‖y‖²) uniformly in D. Apply this to y = g Z for the initial probe a. Since ‖g‖ ≤ √x ‖a‖, the action value is bounded above by O(‖a‖^(4/3)+‖a‖²) and below by −‖a‖²/2. This proves zero gradient in all directions.

For the lower bound let e be a top eigenvector and use the exact identity with h = n+1. A centered policy starting with u e and then n feedback actions as above has W_π ≥ −K u⁴ and L_π ≤ K u² for small u > 0 and a fixed finite K. The symmetry construction makes P_π = u. Select its reflection as needed for the sign of tZ. This gives

    Δ[n+1](t) ≥ −t²/2 − K u⁴
        + (λ/√v) √(2/π) |t| u − λt² K u²/(2v).

Set u = c|t|^(1/3), choosing c > 0 small enough that the positive coefficient linear in c dominates Kc⁴. The result is a strictly positive lower bound of order |t|^(4/3). This establishes the matching order and V[n+2](0,C) > 0.

## Positive continuation and the cusp

If V[j](0,C) > 0, appending optimal exploitation to an optimal j-step policy strictly raises value. Its final posterior mean must have positive expected squared norm. Otherwise the posterior-mean martingale would vanish at all earlier times as well, forcing expected return to be nonpositive. Hence V[j+1](0,C) > V[j](0,C). The first positive value occurs at j = n+1 when x k[n] > 1 by the positive quadratic term, and at j = n+2 when x k[n] = 1 by the critical lower bound. Values are nondecreasing by inserting a zero action. Consequently whenever V[h](0,C) > 0 it strictly exceeds V[h−1](0,C).

An optimal first action b₁ at such an h must therefore have Cb₁ ≠ 0, since an uninformative action cannot beat a skipped step. Choose an eigenvector e with μ > 0 and e·b₁ ≠ 0. The paired optimal policies above imply

    V[h](y e,C) ≥ V[h](0,C) + |y| |e·b₁|.

The finite convex even function F(y) = V[h](y e,C) has a finite right derivative d_e at zero, now strictly positive. The exact comparison gives

    Q[h+1](0,C,t e) − Q[h+1](0,C,0)
        = √(2/π) (μ/√v) d_e |t| + o(|t|).

For the expectation limit, convexity bounds the difference F(y)−F(0) by a constant times |y| for |y| ≤ 1, and the perfect-information bound gives a constant times y² outside that interval. Thus a constant times |Z|+Z² dominates the difference quotient for |t| ≤ 1. The dropped penalty and the initial probe cost are O(t²). At isotropic C, orthogonal invariance gives the same coefficient in every direction. This completes the local-to-global proof.

## Short checks

With one future action the threshold is x = 1. With two future actions it is x = (3−√5)/2, by substituting k₂ = 1+1/(1−x) in x k₂ = 1. For C = I and v = 2 the three-action objective rises by t²/4 + O(t⁴) along every unit direction even though the gradient is zero.

For C = λI and λ > √v, maximizing the two-action objective at zero gives first radius r⋆ = √(√v−v/λ). Indeed its objective is −r²/2 + λ²r²/[2(v+λr²)]. At shifted mean y e the maximand gains |y|r and the value gains the additional y²/2. The unique maximizing radius at y = 0 gives d_e = r⋆ by the envelope theorem, so the three-action cusp coefficient is exactly √(2/π)(λ/√v)r⋆. At λ = √v that radius vanishes and the same maximand has leading penalty r⁴/(2λ), agreeing with the critical exponent above.

Positive observation noise matters. With v = 0 a nonzero probe reveals an exact projection independent of its magnitude, and the optimum at zero mean can fail to be attained.
