# A finite-horizon Bayes regret lower bound for scalar LQ control

## Model and result

The initial state is **x₀ = 0**. A single unknown pair θ = (A, B) is drawn at the start and held fixed. At time t the controller observes xₜ, selects any real action uₜ, and then observes the next state. The dynamics and one-step cost are

    xₜ₊₁ = A xₜ + B uₜ + Zₜ₊₁
    costₜ = xₜ₊₁² + r uₜ².

Here r > 0 is known. The noises are independent standard Gaussians, independent of θ and the controller's private randomness. The controller may use the full observed history, the prior and the horizon. It has no other θ-dependent side information. Observing the cost adds no information given the state transition and action.

First take independent uniform A and B on a rectangle of positive side lengths ΔA and ΔB. More generally, let θ be uniform on any rotated rectangle of positive area inside a fixed box

    0 < a ≤ A ≤ α < 1,     0 < B ≤ β.

Write C⋆ₙ(θ) for the least expected n-step cost of a controller told θ before acting. Define Rθ as the expected cost of the given controller at θ minus C⋆ₙ(θ), and R = E[Rθ] as its Bayes excess. Expectations without conditioning average over the prior, noises and any private randomness. The bound applies to every such controller and hence to the infimum over them.

For N = n − 1 and every integer n ≥ 1, the bound is

    R (L + M R) ≥ c₀ N
    R ≥ 2 c₀ N / [L + √(L² + 4 M c₀ N)] ≥ c √N
    c = 2 c₀ / [L + √(L² + 4 M c₀)].

The constants below are independent of n for a fixed prior. At n = 1 the infimum is exactly zero, attained by u₀ = 0. At every n ≥ 2 the lower bound is positive. The argument compares directly to the finite-horizon oracle and needs no logarithmic subtraction.

Set

    H = 1 / (1 − α²)                       W = r + β² H
    κ = a r / W²                           J = α β H / r
    G = β H² (1 + α²) / r                  μ = 4 / π²
    U = 2 H (H − 1) / r                    M = 1/r + 2 H (H − 1) β² / r²
    c₀ = (2r/π) μ² κ²                      L = D₀ + U.

For the independent uniform prior one may use

    D₀ = [π J / ΔA + π / ΔB + G]² / 4.

For a rotated rectangle with orthonormal side directions q₁, q₂ and lengths Δ₁, Δ₂, use

    Vᵢ = sup over θ in the rectangle of |qᵢ · (−K(θ), 1)|
    D₀ = [π V₁ / Δ₁ + π V₂ / Δ₂ + G]² / 4.

Here K is the infinite-horizon feedback coefficient in the convention u = Kx. The proof below defines it from a scalar recursion. For a bound using only the box, replace Vᵢ by |qᵢ,A| J + |qᵢ,B|. Retaining the projections can give a sharper bound for a narrow rotated rectangle.

## 1. Finite-horizon optimality and a useful direction

At fixed θ write E[· | θ] for expectation over remaining randomness. We may suppose R is finite, since the claim otherwise holds immediately. With m steps remaining, define

    P₀ = 0
    hₘ = 1 + Pₘ₋₁                         wₘ = r + B² hₘ
    Kₘ = −A B hₘ / wₘ                     ρₘ = A + B Kₘ = A r / wₘ
    Pₘ = r Kₘ² + hₘ ρₘ² = A² r hₘ / wₘ.

The oracle value at state x is Pₘ x² + ∑ⱼ₌₁ᵐ hⱼ. Indeed, the expected current cost plus the oracle continuation cost has action-dependent part r u² + hₘ(Ax + Bu)². Completing its square gives Pₘ x² + wₘ(u − Kₘx)². Summing the resulting differences from the oracle value along the controller's trajectory gives the exact identity

    Rθ = ∑ₜ₌₀ⁿ⁻¹ wₙ₋ₜ E[(uₜ − Kₙ₋ₜ xₜ)² | θ].                     (1)

The scalar map taking Pₘ₋₁ to Pₘ is increasing, has derivative ρₘ² ≤ α², and maps [0, H − 1] into itself. Thus Pₘ increases to a unique fixed point P in that interval. Write h = 1 + P, w = r + B²h, K = −ABh/w and ρ = A + BK. These functions are smooth in the box by the fixed-point equation and 1 − ρ² > 0. In particular

    1 ≤ hₘ ≤ h ≤ H,     r ≤ wₘ ≤ w ≤ W,     0 < ρₘ ≤ α,
    Kₘ ≥ K,             |K| ≤ J.

Consider the parameter vector field v = (−K, 1) and the directional derivative D = v · ∇. At fixed x,u the derivative of the conditional next-state mean in that direction is u − Kx. The same direction moves every oracle gain by an amount bounded away from zero.

To see this, differentiate Pₘ = r Kₘ² + hₘ ρₘ². The terms multiplying D Kₘ cancel by r Kₘ + B hₘ ρₘ = 0. Consequently

    D Pₘ = ρₘ² D Pₘ₋₁ + 2 hₘ ρₘ (Kₘ − K) ≥ 0,

by induction from D P₀ = 0. Differentiating the same optimality condition gives

    −wₘ D Kₘ = hₘ ρₘ + B ρₘ D Pₘ₋₁ + B hₘ (Kₘ − K) ≥ hₘ ρₘ
    −D Kₘ ≥ κ.                                                        (2)

This holds even for the final action, when m = 1. For later use the ordinary A derivative satisfies

    ∂A Pₘ = ρₘ² ∂A Pₘ₋₁ + 2 hₘ ρₘ,      0 ≤ ∂A Pₘ ≤ 2 H² α
    −∂A Kₘ = B (hₘ + ρₘ ∂A Pₘ₋₁) / wₘ ≤ G.

The same bounds follow at the fixed point by differentiating its equations. In particular |div v| = |∂A K| ≤ G.

## 2. Information in the direction v costs regret

Write eₜ = uₜ − Kₙ₋ₜ xₜ. Conditional on θ, the closed-loop identity

    xₜ₊₁ = ρₙ₋ₜ xₜ + B eₜ + Zₜ₊₁

has deterministic propagation factors bounded by α. In the expansion of xₙ the noise-only sum has variance at most H. The other sum has square at most β² H ∑ₜ eₜ² by Cauchy–Schwarz. The sums may be correlated, so we bound the square of their sum by twice the sum of their squares. Equation (1) gives

    E[xₙ² | θ] ≤ 2H (1 + β² Rθ / r).                                  (3)

Completing the square with the fixed-point P and summing over time yields

    w ∑ₜ E[(uₜ − Kxₜ)² | θ]
        = Rθ + C⋆ₙ(θ) − n h + P E[xₙ² | θ]
        ≤ Rθ + P E[xₙ² | θ].

The inequality follows from C⋆ₙ(θ) = ∑ⱼ₌₁ⁿ hⱼ ≤ n h. Using w ≥ r, P ≤ H − 1 and (3), then averaging, gives

    ∑ₜ₌₀ⁿ⁻¹ E[(uₜ − Kxₜ)²] ≤ U + M R.                                (4)

The terminal state term in (3) is essential here because the two square completions use different terminal values.

## 3. Integration by parts for adaptive observations

Let sᵢ ∈ [0, Δᵢ] be the two side coordinates measured from a corner along qᵢ. Use the weight

    φ(θ) = sin(π s₁ / Δ₁) sin(π s₂ / Δ₂).

It vanishes on the entire boundary, lies in [0,1], and has uniform-prior mean μ. The prior is still uniform. No derivative of its discontinuous boundary density is taken. Under that prior, φ has root mean square 1/2 and ∂sᵢ φ has root mean square π/(2Δᵢ). The triangle inequality in mean square gives

    E[div(φv)²] ≤ D₀

with D₀ as above. For sides parallel to the axes use |K| ≤ J.

Condition on all private random seeds, fix the observed path through xₜ, and regard the actions up through uₜ as functions of that fixed path. They have no explicit θ dependence. The density pθ of x₁,…,xₜ is the product of the Gaussian transition densities at those actions. Its derivative obeys

    D log pθ = ∑ₛ₌₀ᵗ⁻¹ (uₛ − Kxₛ) Zₛ₊₁.

Here Zₛ₊₁ denotes the residual xₛ₊₁ − Axₛ − Buₛ evaluated at θ. Define

    Sₜ = div(φv) + φ ∑ₛ₌₀ᵗ⁻¹ (uₛ − Kxₛ) Zₛ₊₁.

Thus Sₜ pθ = div(φv pθ). Conditional on θ, the summands in the score have mean zero given their past, and their expected squares equal E[(uₛ − Kxₛ)² | θ]. Their cross terms with one another and with div(φv) vanish. From (4),

    E[Sₜ²] ≤ D₀ + U + M R = L + M R.                                 (5)

For t ≥ 1, integrate (uₜ − Kₘxₜ) sign(xₜ) div(φv pθ) over the rectangle at the fixed path, with m = n − t. The boundary integral is zero. The only θ dependence in the first factor is in Kₘ. Integrating the resulting equality over paths and private seeds gives

    E[(uₜ − Kₘxₜ) sign(xₜ) Sₜ] = E[φ (D Kₘ) |xₜ|].                   (6)

This argument only differentiates smooth parameter functions at fixed observations. It needs no policy derivatives. Fubini is justified by (1), (3) applied to the state at any time, (5), and bounded gain derivatives on the rectangle.

Conditional on θ and the past before Zₜ, the state xₜ is a translate of a standard Gaussian. The expected absolute value of such a translate is minimized at zero, by symmetry and convexity. Hence E[|xₜ| | θ] ≥ √(2/π). Equation (2) ensures that the right side of (6) has magnitude at least μ κ √(2/π). Cauchy–Schwarz and (5) imply

    E[(uₜ − Kₘxₜ)²] ≥ (2/π) μ² κ² / (L + M R).

Sum over t = 1,…,n − 1 and use wₘ ≥ r in (1). This proves the stated quadratic inequality. The bound by c√N follows by dividing the positive-root expression by √N and using N ≥ 1. The case N = 0 follows separately from (1).

## 4. Shrinking rectangles

No step requires the same prior at different horizons. The positive root also implies

    R ≥ min{ c₀ N / (2L), √(c₀ N / (2M)) }.

Indeed, at least one of LR and MR² must be at least c₀ N / 2. For a sequence of squares of side δ ≤ 1 inside the same fixed stable box, L ≤ C / δ² with C = U + [2π √(1 + J²) + G]² / 4. Thus, uniformly over their locations and orientations,

    R ≥ c′ min{ δ² N, √N }

where c′ = min{c₀/(2C), √(c₀/(2M))}. For unequal widths the projection formula for D₀ retains the dependence on orientation. These are lower bounds. They do not assert matching upper bounds or extend a positive-area density to a zero-width prior.

The result also transfers to a prior that dominates p times the uniform probability measure on such a rectangle for some p > 0. For each policy its Bayes excess under that prior is at least p times its excess under the uniform measure, by Rθ ≥ 0. This works even if the policy was designed for the original prior.

## 5. A separate bound for a one-dimensional prior

A segment requires its own integration by parts. Let θ = θ⋆ + z d for z uniform on [−ℓ, ℓ], with ℓ > 0 and d = (d_A, d_B) a unit vector. Assume the whole segment lies in the same stable box. Put

    η = sup over the segment of |d_A + K d_B|.

Pointwise, |d_A + K d_B| equals √(1 + K²) times the absolute sine of the angle between d and v. Assume that for each m the directional derivative ∂d Kₘ has a common sign across the segment and magnitude at least g > 0, uniformly in m. A sufficient condition near a tangency, orienting d so d_B > 0, is

    g = d_B κ − η G > 0.

Indeed ∂d Kₘ = d_B D Kₘ + (d_A + K d_B) ∂A Kₘ, so (2) and the A derivative bound apply.

For every 1 ≤ t ≤ n, the expansion used in (3) also gives

    ∑ₛ₌₀ᵗ⁻¹ E[xₛ²] ≤ 2 H t + X R,       X = 2 β² / [r (1 − α)²].

For the action-error part of xₛ, let bⱼ = α^(s−1−j) for 0 ≤ j < s. Bound (∑ⱼ bⱼ |eⱼ|)² by (1 − α)⁻¹ ∑ⱼ bⱼ eⱼ² and sum the geometric weights over s. The noise-only part contributes at most H per state before the factor of two.

Use φ(z) = cos(π z / (2ℓ)). Its mean is 2/π, and E[φ′²] = π²/(8ℓ²). The score is now φ′ + φ ∑ₛ₌₀ᵗ⁻¹ (d_A xₛ + d_B uₛ) Zₛ₊₁. Decompose the coefficient as

    d_A xₛ + d_B uₛ = d_B (uₛ − Kxₛ) + (d_A + K d_B) xₛ.

Using (4) and the state bound, the score's second moment is at most L_d + M_d R + Q t, where

    L_d = π² / (8ℓ²) + 2 d_B² U         M_d = 2 d_B² M + 2 η² X
    Q = 4 H η²                          c_d = (2r/π) (2/π)² g².

The one-dimensional version of (6) and the same summation give

    R ≥ c_d ∑ₜ₌₁ᴺ 1 / (L_d + M_d R + Q t).

An explicit consequence, eliminating R from the right side, is

    R ≥ c_d ∑ₜ₌₁ᴺ 1 / (L_d + √(c_d M_d N) + Q t).                     (7)

For N ≥ 1, if R ≤ √(c_d N / M_d), substitution proves (7). Otherwise the right side of (7) is at most that threshold, proving it as well. Here M_d > 0 for any unit d. For Q > 0, an integral comparison makes (7) at least

    (c_d / Q) log[1 + Q N / (L_d + √(c_d M_d N) + Q)].

For Q = 0 simply use (7). Thus any fixed segment satisfying the derivative hypothesis with Q > 0 gives at least logarithmic growth. Near a tangency the stronger local bound below applies.

### A fixed segment passing through a tangency

Suppose d_A + K(θ⋆) d_B = 0, choosing d_B > 0. At the fixed point D P = ρ² D P, hence D P = 0 and D K = −h ρ / w. Since ∂B K = D K + K ∂A K, a uniform Lipschitz constant for K is

    F = (1 + J) G + H α / r.

For N ≥ 1 restrict the prior to the centered subsegment of half-length b N^(−1/4), where b = min{ℓ, κ/(2 G F)}. The conditional prior is uniform. There η ≤ d_B F b N^(−1/4) and we can take g = d_B κ / 2. In (7) for this conditional problem,

    L_d ≤ [π²/(8b²) + 2 d_B² U] √N
    M_d ≤ 2 d_B² (M + F² b² X)
    Q N ≤ 4 H d_B² F² b² √N.

Every denominator in (7) is therefore at most a fixed constant times √N. The conditional regret is at least a positive constant times √N for any policy, including the original policy. That subsegment has probability (b/ℓ) N^(−1/4) under the original prior. Since Rθ ≥ 0 elsewhere, the original Bayes excess is at least a positive constant times N^(1/4). The same conclusion holds for an interior tangency away from the midpoint by taking a symmetric subsegment around it that fits inside the original segment.
