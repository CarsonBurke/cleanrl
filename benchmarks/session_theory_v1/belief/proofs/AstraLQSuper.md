# Two unknown coefficients, one action from a Bellman upper bound

**By hand.** Observe X, command any real U, then observe X′ = AX + BU + √v Z and pay X′² + r U². The Z are independent standard normals, independent of θ = (A,B) drawn once. Both v and r are positive. The reference knows θ and optimizes the same finite horizon. Excess is the difference in expected costs averaged over the prior.

Take a rectangle, possibly rotated, of positive side lengths at most δ ≤ 1 inside |A| ≤ α < 1, |B| ≤ β. Allow a uniform prior or a log-concave density positive in the interior. From X₀ = 0, with n paid commands and N = n−1, either rule below has excess at most

    constant · v min(δ² N, √N).

The constant depends only on α, β, r. At n = 1 the excess from zero is exactly zero. For the uniform squares covered by the lower bound in [AstraLQFloor.md](AstraLQFloor.md), this gives the matching order. The first rule has a quadratic bound in the starting state. The second reduces the action choice to a polynomial of degree at most eleven. Both satisfy exact Bellman inequalities. Neither claims equality to the optimal value.

## The value and the write

Use x = X/√v, u = U/√v and divide costs by v. Set z = (x,u)ᵀ. With λ = δ⁻², initialize Λ = λI, t = 0. After observing x′ set

    Λ′ = Λ + zzᵀ,     t′ = t + zx′.
    posterior p(θ) ∝ prior(θ) exp(tᵀθ − θᵀ(Λ−λI)θ/2).

The regularizer is explicit. Λ⁻¹ need not equal the posterior covariance. Write E for conditional expectation over θ and any indicated noise. Put

    q = tr(Λ⁻¹),      G_m(Λ) = m tr[(Λ + √m I)⁻¹].

For m commands left, the told cost is V_m(θ,x) = P_m x² + c_m. Completing the square gives P₀ = c₀ = 0 and

    h_m = 1 + P_{m−1},      w_m = r + B²h_m,     K_m = −ABh_m/w_m,
    P_m = A²r h_m/w_m,      c_m = c_{m−1} + h_m,
    E[x′² + r u² + V_{m−1}(θ,x′) − V_m(θ,x) | θ] = w_m(u−K_m x)².

Choose either pair (C,f) below and use one value

    W₀ = F₀ = 0,     W_m = E V_m(θ,x) + F_m(Λ,x),
    F_m = C G_m(Λ) + q f(x)      for m ≥ 1.

Take the least minimizer of expected immediate cost plus W_{m−1} after the write. The posterior tower identity cancels the told terms, so the objective up to an action-independent constant is

    R_m(u) + E F_{m−1}(Λ′,x′),     R_m(u) = E[w_m(u−K_m x)²].          (1)

We prove the minimum is ≤ F_m at every history. Induction then bounds the rule's excess in original units by

    v [2 C n δ²/(1+√n δ²) + 2δ² f(X₀/√v)]                            (2)

for n ≥ 1. This implies the opening claim since n ≤ 2N for n ≥ 2.

## Two comparisons used only in the proof

Write θ̄ = E θ. First E‖θ−θ̄‖² ≤ V q with V = 4. To see this, let the prior density be proportional to exp(−φ), with φ convex inside. Integrate div[(θ−θ̄)p] over copies of the rectangle scaled about θ̄ by factors increasing to one from below. The boundary flux is nonnegative. For a subgradient g of φ at θ̄, monotonicity gives

    div[(θ−θ̄)p] ≤ p [2 − (θ−θ̄)ᵀ((Λ−λI)θ − t + g)].

Convex functions are locally Lipschitz inside, so the calculation holds almost everywhere and can be integrated coordinatewise. The right side is integrable. Passing to the limit gives tr[(Λ−λI)Cov(θ)] ≤ 2. The squared diameter is ≤ 2δ², hence tr[Λ Cov(θ)] ≤ 4, proving the claim by Λ ≥ I/q.

Write H = 1/(1−α²). Then h_m ≤ H, w_m ≤ W = r+β²H and |K_m| ≤ K₊ = αβH/r. A uniform Lipschitz constant for K_m is

    L = (α+β)H/r + (αβ/r)(2αH+2α²βH²/r)/(1−α²).

Indeed the Riccati map has derivative A²r²/w_m² ≤ α² in P_{m−1} and its direct derivatives in A,B have magnitudes ≤ 2αH and 2α²βH²/r. The corresponding three bounds for K_m are αβ/r, βH/r and αH/r.

Use the following constants for the whole family of rectangles.

    ℓ = √(1+K₊²),     M = 2V [4ℓ/(1−α)]⁴,     k = K_m(θ̄)/(1+M q),
    ε = (1−α)/(4√2 (1+β)),                   ρ = (1+α)/2.

Only within this proof, average over u± = (k ± ε√q)x. Use angle brackets for that average. Each satisfies ‖A+B(k ± ε√q)‖₄ ≤ ρ under the posterior. In fact, at θ̄ the closed-loop coefficient with gain K_m(θ̄) has magnitude ≤ α. Its deviation has fourth norm ≤ ℓ(2Vq)^(1/4), since E‖θ−θ̄‖⁴ ≤ 2Vq. Interpolating that gain with zero bounds the fourth norm for k by

    α + ℓ(2Vq)^(1/4)/(1+Mq) ≤ α + (1−α)/4.

The perturbation adds at most (1−α)/4 since q ≤ 2. Also

    ⟨R_m⟩ ≤ R q x²,    R = W [2VL² + K₊² M/2 + ε²],

by (y/(1+y))² ≤ y/4 for y ≥ 0 and cancellation of the cross term. On small rectangles satisfying √2 δ ℓ ≤ (1−α)/4 one can take M = 0 throughout, since the deviation has that same pointwise bound. The actor in (1) never selects between the comparison acts.

## The decrease in G

Set T = 1+K₊²+2ε², J = 1+(K₊+√2 ε)² and γ = ε²/[8T(1+J)]. We claim

    G_m(Λ) − ⟨G_{m−1}(Λ′)⟩ ≥ γ q min(x²,1).                         (3)

The averaged zzᵀ is x² times a matrix with determinant ε²q and trace ≤ T, so it dominates x²ε²q I/T. Also ‖z‖² ≤ Jx². For m ≥ 2 let y = √m q. The decrease from reducing m at fixed Λ is at least q/[2(1+y)]. Indeed the derivative of s/(η+√s) is at least 1/[2(η+√s)] for each eigenvalue η of Λ, and 1/η ≤ q.

For D = (Λ+√(m−1) I)⁻¹ the further decrease is

    (m−1) zᵀD²z / (1+zᵀDz)

by the inverse rank-one update. Average this expression, bounding the denominator by 1+Jx². Since tr(D²) ≥ (tr D)²/2 ≥ q²/[2(1+y)²] and m−1 ≥ m/2, the result is at least

    2γ q min(x²,1) y²/(1+y)².

Adding the estimates proves (3) by 2γ ≤ 1/2 and 1/(1+y)+y²/(1+y)² ≥ 3/4. At m = 1 the drop is G₁(Λ) ≥ q/2 because Λ ≥ I.

## Two state corrections

For either choice q′ ≤ q and f ≥ 0. Consequently the expected next state term is at most q E f(x′), including the terminal step where the actual term vanishes. Write μ = Ax+Bu.

**Quadratic growth.** Use

    L₂ = R/(1−ρ²),     D₂ = L₂/(1−1/√2),    C = D₂/γ,
    f(x) = L₂ x² + D₂ exp(−x²/2).

Conditionally on θ, E exp(−x′²/2) = exp(−μ²/4)/√2. For each comparison act E x′² ≤ 1+ρ² x² by the fourth norm bound. Thus the state term drops by at least

    q [R x² − D₂ min(x²,1)],

using 1−exp(−x²/2) ≤ min(x²,1). Equation (3) pays the subtracted term.

**Polynomial action equation.** Use

    b = 1−ρ⁴,     j = 6+R,     C = j²/(4bγ),     f(x) = (x²−3)².

The Gaussian moment identity E[f(x′) | θ] = μ⁴+6 gives state decrease ≥ q[bx⁴−6x²+3]. Subtracting the average R_m and adding (3) leaves at least

    q [bx⁴ − j x² + 3 + Cγ min(x²,1)] ≥ 0.

For x² ≤ 1 use Cγ ≥ j. Otherwise complete the square in x².

In both cases the minimum in (1) is no larger than the proved average, closing the Bellman induction. The small-state correction matters because at x = 0 no action provides a row in the A direction. Fresh process noise moves the state even then.

## What the actor computes

For m = 1 minimize the quadratic R₁. Otherwise put q′ = tr[(Λ′)⁻¹]. The continuation in (1) is C G_{m−1}(Λ′) plus one of

    q′ [L₂(1+E μ²) + (D₂/√2) E exp(−μ²/4)],
    q′ [6+E μ⁴].

The first needs an action-dependent posterior integral. The second uses only the five mixed fourth moments of A,B along with E w_m and E[w_m K_m] for the quadratic. These are integrals under the current continuous posterior. The Riccati weights generally require integration even when the raw moments are available. P_{m−1} at any fixed θ can be evaluated by powering the matrix with rows (A²r,A²r) and (B²,r+B²) to m−1 and applying its fractional linear map to zero. No future posterior or command sequence is searched.

For either inverse trace use

    tr[(D₀+zzᵀ)⁻¹] = (tr D₀ + x² + u²)/(det D₀ + zᵀ adj(D₀) z),

with D₀ = Λ or Λ+√(m−1) I. Both denominators are strictly positive quadratics in u. In the polynomial version the combined numerator has degree ≤ 8 and denominator degree ≤ 4. The derivative numerator has degree ≤ 11. Compare all real stationary roots and take the least minimizer. This degree count assumes the exact posterior coefficients. It gives no accuracy guarantee for quadrature or numerical roots.

Both objectives are continuous and coercive since R_m ≥ r(u²/2 − K₊²x²). The least minimizer is measurable. For any fixed cutoff, it lies at or below that cutoff exactly when the infimum over the corresponding half-line equals the global infimum. Both infima may use countable dense sets. The rule uses the observed state, posterior statistics and remaining horizon. It installs no random act, switching time or uncertainty threshold.

## A conservative version without posterior integrals

For a uniform rectangle, the polynomial rule also admits a cheaper, certified variant. This variant minimizes an upper bound on (1). It retains (2) with the adjusted constant below.

Let θ_c be the rectangle center. Compute the unique minimizer θ̂ over the rectangle of

    θᵀΛθ/2 − (t+λθ_c)ᵀθ.

This is a strictly convex quadratic in two variables. If its unconstrained minimum lies outside the rectangle, minimize the restriction to each edge. Write Δ = θ−θ̂. Integrating div[Δ p] over the full rectangle gives E[Δᵀ((Λ−λI)θ−t)] ≤ 2. The variational inequality at θ̂ then gives

    E[ΔᵀΛΔ] ≤ 2 + λ E[Δᵀ(θ−θ_c)] ≤ 3

by the diameter and radius bounds. Thus E‖Δ‖² ≤ Vq still holds. Use θ̂ in place of θ̄ in the definition of k. The earlier calculation gives ‖A+Bk‖₄ ≤ ρ₀ = α+(1−α)/4.

In (1) and the polynomial continuation replace the two posterior expectations by the following upper bounds.

    R_m(u) ≤ 2W [(u−K_m(θ̂)x)² + V L² q x²],
    E μ⁴ ≤ (ρ₀|x|+β|u−kx|)⁴
         ≤ ρ³ [ρ₀ x⁴ + β⁴(u−kx)⁴/(ρ−ρ₀)³].

The first line uses the gain Lipschitz bound. The last line uses convexity of the fourth power with weights ρ₀/ρ and 1−ρ₀/ρ. On the two comparison acts this last polynomial is ≤ ρ⁴ x⁴ since β ε√2 ≤ ρ−ρ₀. The first line averages to at most (R+Wε²) q x². Replacing R by R+Wε² when setting the polynomial value therefore proves the same Bellman inequality for the enlarged objective. Its minimizer satisfies the desired inequality for the true cost.

Per command this requires five updated scalars, one constrained quadratic in two variables, one Riccati matrix power and one stationary polynomial of degree at most eleven. The bound is for exact arithmetic. The constants are conservative and give no claim about practical performance at moderate horizons.
