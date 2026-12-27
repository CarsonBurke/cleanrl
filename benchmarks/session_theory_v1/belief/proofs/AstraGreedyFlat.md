# The first two actions and the greedy fluid score

By hand. Use the scalar model and notation of AstraFluidLQ.md with x₀ = 0. Write

    t(θ) = |λ|√q = √κ,       λ = (−K,1)·∇K,       q = 1/(1−(A+BK)²).

The optimal unrestricted coefficient of √T is 2 E[H t]. There are two distinct obstructions to getting it from a greedy use of the fluid value.

* For the exact mathematical score, the first impulse can already rule it out. A prior centered at B = 0 supplies an example. This uses the continuous Riccati formula at B = 0.
* For the normal rule in referee_fluid_price2.py, on its wide square centered at (.55,.5), the finite action grid gives expected excess of order T. The same obstruction holds with the grid refined to a continuum if the fixed relative preference for zero is retained. These are statements in real arithmetic. The proof gives no useful numerical crossover horizon.

## The sharp cost of prescribing first energy

Suppose the deterministic first action a₀ has a₀²/√T → c > 0. For a bounded measurable function b of B define

    P = c[1 + (b(B) − BK)²],       h = max(P,t).

Under the fixed-prior and common stability assumptions of AstraFluidLQ.md the optimal constrained coefficient is

    inf_b E H [ h + t²/h ] = 2 E[H t] + inf_b E H [(P−t)₊²/P].          (1)

The lower bound needs no common stability. The minimization is over the second action divided by the first, after learning B in the limit. In particular the excess coefficient above the unrestricted optimum is at least

    E H [(c−t)₊²/c].                                                    (2)

For a prior with t bounded away from zero, b = 0 and sufficiently small c make P ≤ t everywhere. A fixed positive first purchase can then be efficient.

### Lower bound

Use the prefix, regression slope m, state energy u, residual sum s, and event G from the fixed-prior lower bound in AstraFluidLQ.md. We may work along any subsequence with regret O(√T). On it u/T → q in L¹, m → K in probability, E[1_G m²] = O(1), E[√u |m−K|] = O(T^(1/4)), and

    R_T ≥ E H J − o(√T),       J = s + u(m−K)².

Choose M > sup |BK|. Put z = clip(a₁/a₀, [−M,M]) and P_z = c[1+(z−BK)²]. Since x₀ = 0,

    s ≥ a₀² + (a₁−m x₁)²,       x₁/a₀ = B + Z₁/a₀.

Hence E[(P_z−s/√T)₊] → 0. Indeed, projecting both a₁/a₀ and m x₁/a₀ onto the interval only reduces their distance. The second projection converges to BK in probability and both projections are bounded.

At fixed observations and policy coins use D = −m ∂_A + ∂_B, g = f² ≤ Hπ smooth and supported in the interior away from A = 0, S = D log(gL) for trajectory likelihood L, and σ = sign λ. Take a smooth multiplier a = a(θ,z) in [0,1] with its first two θ derivatives bounded uniformly in z. The observed z is constant under D. Expand the nonnegative square

    [√u(m−K) − σ a S]²

against gL. The cross integral after integration by parts is

    ∫ gL (m−K) σ a S = ∫ gL σ [a D K − (m−K) D a].

The score integral is

    ∫ gL a² S² = ∫ L [g a² s + a²(2(D f)² − 2 f D² f) + g D²(a²)].

This follows from D² log L = −s and two integrations by parts on D²(gL). The last two terms contribute O(1+m²) times ∫πL. In the cross integral, D K−λ = (K−m)∂_A K. The multiplier derivative also has a factor 1+|m|. Its integrated error on G is O(T^(1/4)) + O(E[1_G √u (m−K)²]) = O(T^(1/4)) + O(1), since u ≥ T/2 there and E J = O(√T).

Thus after adding s, restricting to G and dividing by √T, the lower bound integrated over θ and observations has integrand

    g [(1−a²)P_z + 2a t]

up to o(1). Here we used 1−a² ≥ 0, the projected floor on s, the L¹ energy limit, and the boundedness of P_z. Choose smooth approximants to a = min(1,t/P_z) on the support of g, uniformly for |z| ≤ M. The maximum is h_z + t²/h_z, with h_z = max(P_z,t). Approximate Hπ from below by g as in the fixed-prior proof. Both approximations have errors uniform in the distribution of z since the integrands are bounded. This yields

    liminf R_T/√T ≥ liminf E H [h_z + t²/h_z].

Conditional on Z₁ and the independent policy coins, z is a measurable function of B alone. This proves the lower bound in (1). Projection allows the infimum to be restricted to [−M,M] since the objective increases weakly with P. The same monotonicity gives (2).

### Matching construction

It suffices to handle bounded Lipschitz b. These are dense in L¹ of the marginal law of B among bounded measurable functions, with the same bound after projection, and the objective is uniformly Lipschitz in b on this compact range. Use the following deterministic policy.

1. Take the prescribed action, set B′ to the projection of x₁/a₀ onto the prior interval, and take a₁ = a₀ b(B′). Estimate A by projecting (x₂−B′ a₁)/x₁ onto its interval when |x₁| ≥ 1, with any in-range fallback otherwise. Use the gain of this provisional pair for C log T turns. For B ≠ 0 the pair is consistent, and the exceptional line B = 0 has prior mass zero. The first two scaled steady costs converge in expectation to E[H P]. All fixed moments of x₂/T^(1/4) are bounded, so the provisional gain error times x₂/T^(1/4) tends to zero in L². Common stability gives o(√T) cost for the transient and bounded starting moments of every fixed order after it for sufficiently large C.
2. Run the same T^(1/3) constant-action pilot as in AstraFluidLQ.md. Write θ₀ for its projected estimate, k = K(θ₀), P₀ and h₀ for P and h evaluated there. On a block of n = ⌈T^(2/3)⌉ turns use kx + d with

       d = √[(h₀−P₀)√T/n].

   The pilot costs o(√T), and the block costs E[H(h−P)]√T + o(√T). Indeed k−K = O in every fixed Lʲ of T^(−1/6), and the squared gain error summed on the block is O(T^(1/3)) in expectation.
3. Put Cₖ = A+Bk. Fit the block slope Ĉ as in AstraFluidLQ.md, with an intercept even when d = 0. Define e₁ = a₁−k x₁ and

       D₀ = a₀² + e₁² + n d²,
       B̂ = [a₀ x₁ + e₁(x₂−Ĉ x₁) + d Σ_block(x′−Ĉ x)] / D₀,
       Â = Ĉ − k B̂.

   Hold the projected smoothly extended gain K(Â,B̂) for the remainder.

For verification the exact error is

    B̂−B = [a₀ Z₁ + e₁ Z₂ + d Σ_block Z − (Ĉ−Cₖ)(e₁x₁+d Σ_block x)] / D₀.

The denominator is at least (c/2)√T eventually. The ratio (e₁x₁+d Σ_block x)/D₀ has bounded moments of every fixed order by the block mean bound and n d² = O(√T). The slope contribution is therefore O(T^(−1/3)) in every fixed Lʲ. Also D₀/√T → h and e₁/a₀ → b(B)−BK in these norms. For Z★ = Σ_block Z / √n and ε_T = sign a₀ we obtain

    T^(1/4)(B̂−B)
      = [ε_T √c (Z₁+(b(B)−BK) Z₂) + √(h−P) Z★] / h + o(1)

in every fixed Lʲ. The three standard normals on the right are independent of each other and of θ. The leading term has conditional second moment 1/h. The Taylor expansion of the gain multiplies it by λ, with an o(1) remainder on the same scale, since Â−A = (Ĉ−Cₖ)−k(B̂−B). Projection can only help. The final stable block thus costs at most E[H t²/h]√T + o(√T), using the state-energy formula from AstraFluidLQ.md. Replacing steady gains and weights by their finite-horizon versions throughout changes expected cost by O(1) because the large state moments are confined to early turns and the Riccati errors decay geometrically with time remaining. This proves (1).

## Exact continuous minimization can overspend on turn zero

Consider the normal score of referee_fluid_price2.py with scale 1, continuous d, no numerical tie preference, and the exact Riccati derivatives. Take an isotropic initial precision L I, prior center (A₀,0) with 0 < A₀ < 1, and a uniform square sufficiently small for common stability. At B = 0 the Riccati equations give K = 0 and

    t₀ = A₀ / [r (1−A₀²)^(3/2)] > 0.

The written precision p after the first action is L + d². Dividing the score by H and putting κ₀ = t₀² yields

    p−L + κ₀/p + J₀(p,κ₀,1,T−2).

Below √(κ₀(T−2)) the score decreases strictly as κ₀/p falls. Above that boundary it is p−L+κ₀(T−1)/p. Thus for large T the exact minimizer has d² = t₀√(T−1)−L. Formula (2) gives a strictly positive excess coefficient E H [(t₀−t)₊²/t₀], since t(A,0) increases strictly with A and the square contains a positive-area region with t < t₀. This conclusion allows an optimal continuation after the first turn.

For the published center (.55,.5) this argument does not apply. There K ≠ 0 and the actual normal update at x₀ = 0 has

    p = (1+K²)² L(L+d²) / [(1+K²)L + K² d²].

It stays bounded as |d| grows. Even the exact continuous minimizer then has bounded first energy, by comparing its score with d = 0 after subtracting the common 2√(κ(T−2)). The example at B = 0 uses the removable extension of the formula in fix, which otherwise divides by B².

## The grid and the relative preference in the published wide-square rule

Here take exactly the wide uniform square [.15,.95] × [.1,.9], r = .5, the clipped ridge estimates of referee_fluid_price2.py, and its normal score. The code lowers the score at d = 0 by 10⁻⁹ of its absolute value before the coarse comparison. We prove

    liminf E[Σ H_{T−i}(aᵢ−K_{T−i} xᵢ)²]/T > 0.                       (3)

We prove (3) both with and without the specified relative preference, keeping the finite grid in the second case. The result is asymptotic. In particular it supplies no evidence that this mechanism materially affects the reported simulations.

### A uniform comparison along any fixed-gain stretch

With current gain k put w = (1,k), v = (−k,1), R = v′Λv and z = (x,kx+d). The written precision is the Schur complement

    p_d = R + d² − [w′Λv+(w′z)d]²/[w′Λw+(w′z)²] ≤ R + d².

At d = 0, L ≤ p₀ ≤ R since Λ ≥ L I. Greedy rows xw leave R unchanged. Write κ for the nonnegative coefficient used by the score at this estimate and m for remaining turns. For m > 40 the unadjusted score divided by H is

    F(d) = d² + κ/p_d + J₀(p_d,κ,1,m−2).

For κ > 0 one has J₀(p,κ,1,m−2) ≥ 2√(κ(m−2))−p for every p. Hence

    F(d) ≥ 2√(κ(m−2)) − R,
    F(0) ≤ 2√(κ(m−2)) + κ/L      when √(κ(m−2)) ≥ R.

For fixed R and κ > 0 the adjusted (1−10⁻⁹)F(0) is strictly smaller than the lower bound on every nonzero candidate for all sufficiently large m. If κ = 0 the grid itself is zero. The refinement in the code keeps zero once selected. This argument also works with the finite-difference κ of the code.

### A positive-probability pure greedy history

Let θ_c = (.55,.5), k₀ = K(θ_c), k₁ = K(.95,.1), k = K(.95,.9). In this paragraph run the purely greedy clipped ridge rule using the steady gain, coupled through one infinite noise sequence. The gain magnitudes solve

    AB |K|² + (1−A²+2B²)|K| − 2AB = 0.

Substitution shows −.5 < k₀ < −.4, −1 < k₁ < −.9, −.8 < k < −.7. Thus k₁ < k₀ and k₁ < k. The rectangle is commonly stable as well. The ratio (1−A²+2B²)/(AB) is at least 2√(2(1−A²))/A > .9 there, so |K| < 1.1 and −.84 ≤ A+BK ≤ .95 for any gain in range.

Choose observations x₁ = X large positive, x₂ = Y sufficiently large positive, x₃ = −Z with Z still larger. Write w_j = (1,k_j). At time zero the action is zero. After the row X w₀ the ridge estimate is

    θ_c + X w₀ [Y−X w₀′θ_c]/(L+X²|w₀|²),

so after clipping it is (.95,.1). After row Y w₁ the precision and right side are

    Λ₃ = L I + X² w₀ w₀′ + Y² w₁ w₁′,
    η₃ = L θ_c + XY w₀ − YZ w₁.

Both components of Λ₃⁻¹ w₁ are strictly negative for X large. Up to a common positive factor they are

    L + X² k₀(k₀−k₁),       L k₁ + X²(k₁−k₀).

Thus both components of μ₃ = Λ₃⁻¹η₃ tend to positive infinity as Z increases.

For all subsequent rows taken at k, write w = (1,k), v = (−k,1), C = A+Bk, U = Σ xᵢ² and S = Σ xᵢ Zᵢ₊₁ over those rows. With γ = w′Λ₃⁻¹w > 0 the new estimate is

    μ₃ + Λ₃⁻¹w [U(C−w′μ₃)+S]/(1+γU).

At S = 0 it lies on the segment between μ₃ and

    μ∞ = θ + v [v′(η₃−Λ₃θ)]/(v′Λ₃v).

This endpoint solves w′μ∞ = C and v′Λ₃μ∞ = v′η₃. Both of its coordinates also tend to positive infinity uniformly in θ as Z grows, since v has positive coordinates and the leading term in v′η₃ is −YZ(k₁−k) > 0.

The future noise need only satisfy |S| ≤ D(1+U) at every prefix. Conditional on the first three observations and the plant, its failure probability for the fixed-k trajectory is at most 2 exp(−2D²). Indeed apply the nonnegative martingale maximal inequality to exp(±2D S−2D² U). On this event the estimate's deviation from the noiseless segment is bounded by D |Λ₃⁻¹w| max(1,1/γ), independent of Z. Fix D large enough for positive success probability, then Z large enough to keep both components above the upper clipping bounds forever. All the initial requirements are strict and hold on an open neighborhood of the chosen observations, using a common bound on the perturbation there. The Gaussian transition densities give this neighborhood positive probability. Induction shows that the fixed-k trajectory on this event is exactly the pure greedy one after turn 2.

### Coupling with the relative preference

Restrict the plant to a neighborhood of θ_c on which K differs from k by a fixed positive amount. The event just constructed still has positive joint probability. Along each such path the pure greedy estimates used for control take only the three displayed values, and R takes only finitely many values because all rows from turn 3 onward are multiples of w. The uniform comparison therefore forces the actual selector, for all sufficiently large T on that path, to make identical choices through the first ⌊T/2⌋ turns. This is a pathwise induction using the same innovations. No claim is needed about the last half.

Under the constant gain k the empirical mean of xᵢ² tends almost surely to 1/(1−(A+Bk)²), by stability and the strong law for the stationary Gaussian autoregression, with the finite initial transient negligible. This almost sure statement persists on the positive-probability event. The finite-horizon weights and gains converge uniformly throughout the first half. Fatou's inequality applied to the nonnegative realized excess sum therefore bounds the left side of (3) below by

    E[1_event H (k−K)² / (2(1−(A+Bk)²))] > 0.

### Even with the preference removed, the coarse grid can wait too long

Keep the same positive-probability event. Along the purely greedy trajectory write at turn i

    Cᵢ = w′Λᵢw,       Fᵢ = w′Λᵢv,       y = w′z = (1+k²)xᵢ + kd,

using that turn's gain and vectors. After the first three rows, Fᵢ is constant and Cᵢ grows by (1+k²)²xᵢ² per row. On almost every such path Cᵢ ≤ C_path (1+i) by the preceding strong law, and max_{i≤T} |xᵢ| = o(T^(1/4)). The latter follows, for the fixed-k trajectory conditional on its finite starting state and plant, by summable Gaussian tails and then taking the running maximum. The finite initial rows can be included by increasing the pathwise bounds.

For m ≥ T/2 every nonzero coarse candidate obeys

    b T^(1/4) ≤ |d| ≤ B₁ T^(1/4)

with b > 0 and finite B₁, because the nonzero grid multipliers have magnitudes in [.01,3] and there are only three possible estimates on this path. Turns with κ = 0 have only zero candidates and can be ignored. All three gains are bounded away from zero. Thus uniformly in these candidates for all sufficiently large T,

    |Fᵢ + yd| ≥ |k|d²/2,       |y| ≤ C₂ T^(1/4).

The Schur term that the previous comparison dropped satisfies

    (Fᵢ+yd)²/(Cᵢ+y²) ≥ c_path T/(1+i+√T),       c_path > 0.

Consequently the unadjusted score obeys

    F(d) ≥ 2√(κ(m−2)) − R + c_path T/(1+i+√T).

On this path R and κ/L are bounded. Choose a sufficiently small path-dependent η in (0,1/2] so that for large T the last term strictly exceeds R + κ/L at every i ≤ ηT. This makes zero win even before adjustment. The code only refines nonzero winners, so induction again couples the actual trajectory to the pure greedy one, now through ⌊ηT⌋ turns. Fatou gives (3) with η replacing 1/2 in the positive lower bound. Equivalently one can restrict to a positive-probability subevent where a single deterministic η suffices, using the countable choices η = 1/j.

The two comparisons leave open the exact continuous unbiased selector at the published nonzero center. In particular the growing minimum nonzero grid size is essential to this last argument.

### Matching order for the finite grid

The expected excess of the published normal rule is Θ(T), with or without the relative preference. For the upper bound let

    φ(p) = κ/p + J₀(p,κ,1,m−2),       m ≥ 2.

The last summand is zero at m = 2. All relevant precisions exceed or equal L. The coefficient κ is uniformly bounded on the compact rectangle, also with the stated finite differences, so φ is decreasing with a uniform Lipschitz bound C and satisfies φ(p) ≤ κm/p. Every nonzero final departure satisfies

    a√(κm) ≤ d² ≤ A₁√(κm),       d² + φ(p_d) ≤ φ(p₀),

where a = (.8 × .01)² and A₁ = (1.25 × 3)². The refinement includes the original coarse multiplier 1. These inequalities apply also when the base gain is the finite-horizon version for m ≤ 40. In that case use the score's steady direction v for all three precisions p_d, p₀ and p_before, independent of the base gain.

It follows that p₀ ≤ √(κm)/a and p_d−p₀ ≥ a√(κm)/C. Since adding a row cannot decrease precision, p₀ ≥ p_before. Also p = (1+k²)² det Λ / (w′Λw), and the denominator cannot decrease. Thus every nonzero departure multiplies det Λ by at least 1+a²/C. The determinant never decreases on the other turns.

All possible base gains are commonly stable, since the finite gain magnitude increases to its steady magnitude by the scalar Riccati recursion. The stable recursion with inputs Bd and Z bounds the expected state and action energy by C′(T+E Σ d²). First use the crude d² ≤ C″√T, giving E tr Λ_T = O(T^(3/2)). Jensen's inequality and det Λ_T ≤ (tr Λ_T/2)² give E log det Λ_T = O(log T). Consequently there are only O(log T) nonzero departures in expectation and E Σ d² = O(√T log T). Reapplying the energy bound gives expected state and action energy O(T), hence expected excess O(T) by the bounded oracle gains and weights. Together with (3) this proves the claimed order.

For a continuum of candidates with the same fixed relative preference ε > 0, any accepted nonzero d instead satisfies φ(p_d) ≤ (1−ε)φ(p₀). The function p φ(p) is nondecreasing, directly from the two branches of J₀. Thus p_d/p₀ ≥ 1/(1−ε) when κ > 0. At κ = 0 only zero minimizes the score. The same determinant argument applies, since d² ≤ φ(p₀) ≤ κ/L + 2√(κm). This gives Θ(T) in that case too.
