# When the early purchase of precision is sharp in scalar LQ control

By hand. A fixed two-dimensional prior and a growing horizon give a sharp constant. A family of shrinking priors gives a different answer about using covariance alone for every continuation. All the policies here use the observed history.

## The fixed-prior result

Observe x, choose a real action a, then observe

    x′ = Ax + Ba + Z,      cost = x′² + r a²,      r > 0.

The noises are independent standard normals. The initial state is fixed. Draw θ = (A,B) once from a known distribution with a density π continuous and positive inside a compact rectangle with nonempty interior and |A| ≤ α < 1. Boundary values of the density are immaterial. The learner sees states, actions and costs, and may randomize independently of the plant. Let R★_T be the infimum of Bayes excess over the optimal controller told θ at the start of T turns.

With n turns left, define

    P₀ = 0,     l_n = 1 + P_{n−1},    H_n = r + B² l_n,
    K_n = −AB l_n / H_n,             P_n = A²r l_n / H_n.

Omit subscripts for the limits. Put

    ξ = A + B K,      q = 1/(1−ξ²),      λ = (−K,1) · ∇K = −(1+P)ξ/H.

For the upper bound suppose |A+B k| ≤ ρ < 1 on the rectangle for every k in the range I of the steady gain K on the rectangle. This holds on sufficiently small rectangles about any point with |A| < 1. The lower bound allows arbitrary adaptive actions and requires no common stability assumption.

Then

    lim R★_T / √T = 2 E[H |λ| √q].                                      (1)

A deterministic agent attains the limit. It estimates the needed coefficient from a short pilot, spends energy approximately |λ|√(qT) in a second block of vanishing relative length, and holds the resulting estimated gain. The perturbation per turn in the second block tends to zero. Thus the scalar minimization of H[p + qλ²T/p] gives the correct leading value for this initial problem. It also gives an attainable allocation of effort. The proof does not need a deterministic trajectory of posterior means or assume that the covariance has a deterministic update under greedy play.

### Riccati facts

Completing the square and telescoping the told finite-horizon value along the learner's actual trajectory give

    R_T = E Σ_{t<T} H_{T−t}(a_t−K_{T−t}x_t)².                         (2)

The update for P has derivative A²r²/H_n² ≤ α² in the preceding P, so P_n, H_n, K_n converge uniformly at a geometric rate. The limits are smooth in a neighborhood of the rectangle by the implicit function theorem. Also |A+B K_n| ≤ α. The steady equations are

    P = rK² + (1+P) ξ²,       rK + (1+P)B ξ = 0.

Differentiate along (−K,1) evaluated at the given θ. The direct change of A+BK at fixed K is zero, so the first equation and stationarity give D P = 0. The second gives H D K = −(1+P) ξ. In particular λ has sign opposite to A wherever A ≠ 0.

### Lower bound from the final regression line

Consider any sequence with R_T = O(√T). Use the prefix N = T − ⌈C log T⌉ for a sufficiently large fixed C. The stable recursion with coefficient A+B K_{T−t}, input B(a_t−K_{T−t} x_t) and Gaussian disturbances gives E Σ_{t<T} x_t² = O(T+R_T) by the squared-sum bound for convolution with a geometric sequence. Thus also E Σ a_t² = O(T). By geometric convergence on the prefix, (2) implies

    R_T ≥ E H J − o(√T),         J = Σ_{t<N}(a_t−K x_t)².

Indeed the absolute error there is bounded by a geometric factor in T−N times C E Σ(x_t²+a_t²). In particular E J = O(√T). Define entirely from the observed prefix

    u = Σ x_t²,     m = Σ x_t a_t / u,     s = Σ(a_t−m x_t)².

Set m = 0 at u = 0. The pathwise identity is

    J = s + u(m−K)².                                                    (3)

Couple the state to z₀ = x₀, z_{t+1} = ξ z_t + Z_{t+1}. Then Σ(x_t−z_t)² ≤ C J by the same convolution bound. For z the time average of z_t² converges in L¹ to q, uniformly in the plant. Its mean differs by O(1/N) and the covariances of the squares are geometrically summable by Gaussianity and |ξ| ≤ α. Cauchy–Schwarz for the difference of the two energies now gives u/T → q in L¹. On the observed event G = {u ≥ T/2}, E[1_G m²] = O(1) by (3). Moreover E[√u |m−K|] = O(T^(1/4)).

For a fixed observed trajectory through x_N and fixed policy coins let L be its likelihood. At that fixed trajectory the actions, u, m and s are constants in θ. Put D = −m ∂_A + ∂_B. The Gaussian likelihood gives exactly

    D² log L = −s.

Take g = f² ≤ Hπ with f smooth and compactly supported in the rectangle's interior away from A = 0. On its support put σ = sign λ, constant on either side of A = 0. Write S = D log(gL) where g > 0. Integration by parts in θ gives

    ∫ gL (m−K) σ S = ∫ gL σ D K,
    ∫ gL S² = ∫ L [g s + 2(D f)² − 2 f D²f].

For the second identity expand the square or integrate −D² log(gL) against gL. Equivalently use (f D log L + 2 D f)² under L, which avoids dividing by f at its zeros. Since the support stays inside the positive-density region, the remainder in the second integral is bounded above by C_f (1+m²) ∫πL.

Integrating the nonnegative square [√u (m−K) − σ S]² against gL therefore yields

    ∫ gL J ≥ 2√u ∫ gL σ D K − C_f (1+m²) ∫ πL.                        (4)

The observation law for fixed coins is the product of the successive Gaussian transition densities. Integrate (4) on G in the observations and then in the coins. Its left side is bounded above by E H J. Replacing D K by λ costs at most C E[√u |m−K|] since D K − λ = (K−m) ∂_A K. The error in (4) is O_f(1) after integration. Consequently

    liminf R_T / √T ≥ 2 ∫ g |λ| √q.

One can approximate Hπ from below in integral by such squares. First cut off a boundary strip and a strip about A = 0, then approximate √(Hπ) uniformly on the remaining compact region with a small downward margin and a smooth cutoff. This proves the lower bound. No assertion about least squares conditional on the final design, or a Gaussian posterior at an adaptive stopping time, entered (4).

### An observed estimator on a block

On a block of n turns let a = kx + d, where k,d are chosen at its start, uniformly bounded, and |C| = |A+B k| ≤ ρ′ < 1. The regression is x′ = Cx + Bd + Z. Write bars for block averages and D₀ = Σ(x−x̄)². Estimate the slope by

    Ĉ = Σ(x−x̄)x′ / D₀    if D₀ ≥ c n,      Ĉ = 0 otherwise,

for a sufficiently small absolute c > 0. For every fixed moment order j ≥ 2, with bounded starting moments of all orders,

    Ĉ−C = O_{Lʲ}(n^(−1/2)),
    x̄ = O_{Lʲ}(|d| + n^(−1/2))    for deterministic d.

For random d the second bound means x̄ = Bd/(1−C) + O_{Lʲ}(n^(−1/2)). Indeed, sum the recursion, retaining the two endpoint states. All state moments are uniformly bounded by stability. To check the denominator, D₀ is at least half the sum of squares of differences in disjoint consecutive pairs of regressors. Each such difference, conditional on the past through the first member, is a translate of a fresh normal. Its conditional mean of exp(−difference²) is at most 1/√3. Iteration gives P(D₀ < c n) ≤ C₁ exp(−c₁ n). On the good event the slope numerator after subtracting C D₀ is Σ x Z − x̄ Σ Z. The first term is O_{Lʲ}(√n) by the martingale square-function inequality and bounded state moments, and the second has the same bound by Hölder. The exceptional event contributes exponentially little to the slope error.

### Attaining the bound

For large T take L₀ = ⌈T^(1/3)⌉ and M = ⌈T^(2/3)⌉. Every estimate below uses only data through the end of its block.

1. For L₀ turns use a = 1. Estimate A by the slope and B by the fitted intercept x̄′−Ĉ x̄. Project the estimated pair onto the prior rectangle to obtain θ₀. The block estimates give θ₀−θ = O_{Lʲ}(T^(−1/6)) for all fixed j ≥ 2. The pilot has expected excess O(L₀).
2. Set k = K(θ₀) and

       p₀ = max(T^(−1/12), |λ(θ₀)| √q(θ₀)),        d = √(p₀ √T / M).

   For M turns use a = kx + d. Fit its slope Ĉ and put

       B̂ = (x̄′−Ĉ x̄)/d,          Â = Ĉ−k B̂.

3. Take a smooth extension of K from a neighborhood of the rectangle with bounded first and second derivatives, evaluate it at (Â,B̂), then project the scalar result onto I. Hold this gain k̂ for the remaining turns. Such an extension exists by multiplying the local formula by a smooth cutoff.

All gains used are uniformly stable and the offsets bounded. All state and action moments are therefore uniformly bounded. The total change from using steady H,K in place of (2) is O(1) by geometric convergence.

In block 2, E Σ[(k−K)x]² = O(M/L₀) = o(√T). Cauchy–Schwarz bounds the cross term with d by o(√T), since M d² = p₀√T and p₀ is bounded. This block's expected steady excess divided by √T tends to E[H |λ| √q].

In this block c′ T^(−1/8) ≤ d ≤ C′ T^(−1/12). The average formula for x̄ gives bounded moments of x̄/d. Hence, with C = A+B k,

    B̂−B = (Σ Z)/(M d) − (Ĉ−C)x̄/d
         = T^(−1/4) Z★/√p₀ + O_{Lʲ}(T^(−1/3)),
    Â−A = (Ĉ−C) − k(B̂−B).

Z★ = (Σ Z)/√M is standard normal independent of θ and the pilot. There is no conditioning on the fitted design here. In particular both parameter errors are O_{Lʲ}(T^(−5/24)). Taylor expansion before projecting the gain yields

    T^(1/4) [K_ext(Â,B̂)−K] = λ Z★/√p₀ + o_{Lʲ}(1).                   (5)

The slope term costs O_{Lʲ}(T^(1/4−1/3)), using k in place of K in the derivative costs O_{Lʲ}(T^(1/4−1/6−5/24)), and the quadratic remainder costs O_{Lʲ}(T^(1/4−10/24)). All exponents are negative. The variables λ/√p₀ have uniformly bounded moments of every fixed order, since |λ(θ₀)|/√p₀ is bounded and T^(1/24)|λ−λ(θ₀)| → 0 in each such moment. Thus λ²/p₀ converges in L¹ to |λ|/√q, also at λ = 0. Scalar projection never increases the absolute gain error.

Conditional on the plant and the history at the start of the final block, its expected state energy over n turns is

    n / [1−(A+B k̂)²] + O(1+x_start²),

uniformly by stability. Here n/T → 1 and the reciprocal converges to q in every fixed moment. Inserting (5), using the moment bounds, and using independence of Z★ from the pilot and θ bounds the final block's scaled expected excess by E[H |λ| √q] + o(1). Together with the lower bound this proves (1).

## When a sharp policy must acquire the precision

There is also a necessity statement for the same fixed-prior problem. Write u_t, m_t, s_t for the unregularized design statistics in (3) using all rows before t, and p = |λ|√q. For every sequence attaining (1), every fixed 0 < τ < 1 and k = ⌊τT⌋,

    s_k/√T → p,        s_T/√T → p,        Σ_{k≤t<T}(a_t−m_k x_t)²/√T → 0       (7)

in probability. This identifies the time scale on which the precision is bought. It does not determine the block lengths within the initial o(T) turns, or claim constancy of an estimated gain on individual paths. The last assertion measures departures from the observed regression line at k.

### Equality in the lower bound

Continue using N = T−⌈C log T⌉, G = {u_N ≥ T/2} and write u,m,s for the prefix statistics. The proof of (4) also works with the square [√u(m−K) − c σ S]² for any uniformly bounded multiplier c made from the observed prefix, since it is held fixed under D. Set r₀ = s/√T and write E_g Y = ∫ g(θ) E_θ Y dθ, without normalizing g. We get

    R_T/√T ≥ E_g [1_G ((1−c²) r₀ + 2 c p)] + o(1).                        (8)

Here √(u/T) σ D K can be replaced by p in L¹ on G by the same estimates as before. For c = 1 the dropped square is itself an admissible extra term on the right, with factor 1/√T and measure 1_G gL.

There exists a bounded observed estimate p̂ converging to p in probability. Indeed m → K and

    ξ̂ = Σ_{t<N} x_t x_{t+1}/u = A + B m + Σ_{t<N} x_t Z_{t+1}/u → ξ

in probability, by the martingale isometry and E u = O(T). Recover 1+P = (1+rK²)/(1−ξ²) and B = −rK/[(1+P)ξ] from K,ξ wherever ξ ≠ 0. Substitute the estimates, using zero where the formula is undefined or |ξ̂| ≥ 1, and clip the estimate of p into its known bounded range. The event ξ = 0 has zero prior mass.

Take c = 1 + ε sign(p̂−r₀) in (8) for fixed 0 < ε < 1. Its integrand on G is at least

    2p + 2ε |p−r₀| − 4ε |p−p̂| − ε² r₀.

Since E r₀ = O(1), sharpness and bounded convergence of the estimate imply

    2ε limsup E_g[1_G |p−r₀|] ≤ 2 ∫(Hπ−g)p + C ε².

Fix a compact subset of the interior separated from A = 0. The approximating g in (4) can be chosen ≥ Hπ/2 there while the integral on the right tends to zero. Send ε to zero and exhaust the interior. This proves s_N/√T → p in probability. The same compact exhaustion for c = 1, retaining the square in (8), gives

    T^(−1/4) [√u (m−K) − σ D log L] → 0

in probability. Indeed for fixed g the omitted prior score D log g is bounded by C_g(1+|m|) on the chosen compact, and G has probability tending to one. Because T^(1/4)(m−K) is tight, √u can be replaced here by √(qT). Finally E H J/√T tends to the sharp constant by the prefix lower bound, so the finite-horizon excess in the omitted tail is o(√T).

### A change of measure on a late interval

Define, for the proof only,

    α_t = Σ_{i<t} x_i Z_{i+1},         β_t = Σ_{i<t} (a_i−m_t x_i) Z_{i+1},
    b = σ √(qT),                       W_t = T^(−1/4) [β_t − b(m_t−K)].

The preceding conclusion is W_N → 0 in probability since β_N = D log L. Work in the filtration enlarged by the plant and the independent policy coins. Every action is still predictable and the next Z is still fresh. All computations of the actual agent use only the original observations.

For t ≥ k let d_t = a_t−m_t x_t. Directly updating the regression statistics gives, when u_t > 0,

    m_{t+1}−m_t = x_t d_t/u_{t+1},        s_{t+1}−s_t = d_t² u_t/u_{t+1},
    W_{t+1}−W_t = T^(−1/4) d_t (u_t/u_{t+1}) [Z_{t+1} − x_t (α_t+b)/u_t].

Choose a fixed D₁ larger than both sup q and sup p, with a positive margin. Start at k only if u_k ≥ τT/2, u_k ≤ D₁ T and s_k ≤ D₁√T. Otherwise take no steps. Stop before the first step that would put u_{t+1} > D₁ T or s_{t+1} > D₁√T, or upon reaching N. This is predictable because the proposed design updates use only x_t and a_t. Denote the endpoint by ν. With probability tending to one ν = N, since u_k/T → τq by the same coupling argument, u_N/T → q, s_N/√T → p and the design statistics u,s are nondecreasing.

Let P₀ be the actual joint law. Change only the active Gaussian increments to N(h_t,1) under a law Q₀, where

    h_t = x_t (α_t+b)/u_t

during active steps and is zero otherwise. The likelihood ratio is the product of exp(h_t Z_{t+1}−h_t²/2) over those steps. At finite T it has mean one by successive conditioning. The laws agree through k. The two sequences of laws are mutually contiguous, meaning that an event whose probability tends to zero under one has the same property under the other. Here are the details.

On allowed starts let v_t denote (α_t+b)/u_t stopped at ν for t ≥ k, and set it to zero on disallowed starts. Under Q₀ its active increments are x_t (Z_{t+1}−h_t)/u_{t+1}. Their total conditional variance is at most

    Σ x_t²/(u_t u_{t+1}) ≤ 1/u_k ≤ 2/(τT).

Since E_{P₀} α_k² = E_{P₀} u_k = O(T) and |b| ≤ C√T, the starting second moment is O(1/T). The martingale maximal inequality yields E_{Q₀} sup |v_t|² = O(1/T). Under P₀ the same estimate follows by bounding the denominator below by τT/2 and applying the maximal inequality to α_t through N. Thus E Σ h_t² is bounded under either law, since the active sum of x_t² is at most D₁ T. Each relative entropy is half this expectation under its respective law. The binary-event entropy inequality Q₀(E) log[1/P₀(E)] ≤ KL(Q₀ ‖ P₀)+log 2, and its reverse, give the claim.

Under Q₀ the increment Δ = W_ν−W_k is a sum of predictable multiples of independent standard Gaussian innovations. Its total conditional variance along the path is

    V = Σ_active (s_{t+1}−s_t) (u_t/u_{t+1}) /√T ≤ D₁.

Consequently Δ has uniformly bounded fourth moments, for example by the Gaussian exponential martingale. Since W_ν → 0 in probability under P₀ and hence Q₀, W_k is tight under Q₀. On any event {|W_k| ≤ L} with fixed L, the terminal variable times this indicator is uniformly square integrable in the sense of bounded second moments, so its absolute first moment tends to zero. The conditional mean of Δ given the history at k is zero. Therefore E_{Q₀}[1_{|W_k|≤L}|W_k|] → 0. Tightness implies W_k → 0 in probability, and hence Δ → 0 in probability. Its fourth-moment bound now gives E_{Q₀} V = E_{Q₀} Δ² → 0. By contiguity V → 0 in probability under P₀ as well. On the high-probability event of a full active interval, u_t/u_{t+1} ≥ τ/(2D₁). It follows that (s_N−s_k)/√T → 0.

### The last few turns

The regression identity on the two blocks and Cauchy–Schwarz give

    Σ_{k≤t<N}(a_t−m_k x_t)²
        = s_N−s_k + u_N(m_N−m_k)²
        ≤ (u_N/u_k)(s_N−s_k) = o_P(√T).

For the inequality use u_N(m_N−m_k) = Σ_{k≤t<N} x_t(a_t−m_k x_t) and move the resulting multiple of the left side back across. With probability tending to one |A+B m_k| ≤ ρ₁ < 1 since m_k−K → 0. On that event convolving this stable coefficient over the interval gives x_N² = o_P(√T). The initial contribution decays geometrically from x_k² = O_P(T), the input energy is o_P(√T) by the last display, and the weighted absolute Gaussian sum has bounded mean. On the remaining O(log T) steps the stable finite-oracle recursion gives Σ_{N≤t<T} x_t² = o_P(√T) by the omitted excess bound and the Gaussian energy there. Hence Σ_{N≤t<T} (a_t−m_k x_t)² = o_P(√T) too. Finally s_k ≤ s_T ≤ s_k + Σ_{k≤t<T}(a_t−m_k x_t)². This proves (7).

## Equal covariances can give different continuation values

The first result concerns a fixed prior at the start of a long life. It does not eliminate the mean from a general continuation. Here is a separate family of exact scalar plants. Take x₀ = 0, r = 2/3 and

    A = 1/2 + V/√T,           B = (b+U)/T^(1/4).

For each T let U,V be independent with the same centered density proportional to

    exp(−z²/2) cos²(πz/(2R)),       |z| ≤ R = log(T+2),

zero outside. These densities converge to the standard normal, have uniformly bounded moments of each fixed order and bounded Fisher information, as seen by differentiating their square roots. For any two fixed b, the covariances are identical for every T. For all large T the prior lies in a common stable neighborhood of (1/2,0). The limiting H, q, λ are 2/3, 4/3, −1 respectively. Denote the optimal Bayes excess by R★_T(b). There are constants c,C > 0 independent of b such that

    liminf R★_T(0)/√T ≥ c,
    limsup R★_T(b)/√T ≤ C/b       for each fixed b ≥ 2.                (6)

Thus enough of a shift in the mean on the T^(−1/4) scale changes the leading value, even though the two means approach the same point and the covariances coincide.

### Centered lower bound

At b = 0 put e_t = a_t−K_{T−t}x_t. By (2), E Σ e_t² ≤ R_T/r. Conditional on the plant the stable recursion with inputs B e_t and Z gives E_θ Σ x_t² ≤ C(T+B² E_θ Σ e_t²). Since |K_n| ≤ C |B|, E B² = O(T^(−1/2)) and B is uniformly bounded,

    E Σ a_t² ≤ C(√T + R_T).

With f_T the density of U, the joint prior and observation score through x_t in coordinate U is

    S_t = f_T′(U)/f_T(U) + T^(−1/4) Σ_{i<t} a_i Z_{i+1}.

The independent innovations give E S_t² ≤ C(1+R_T/√T). On the support ∂_B K_n ≤ −c₁ < 0 uniformly for every n and all sufficiently large T. Indeed l_n ≥ 1 stays bounded, its B derivative is uniformly bounded by the differentiated contraction, and ∂_B K_n at B = 0 is −A l_n/r. Integration by parts at fixed observations in U gives

    E[sign(x_t) e_t S_t] = T^(−1/4) E[|x_t| ∂_B K_{T−t}].

The density vanishes at both endpoints. For t ≥ 1, E|x_t| ≥ √(2/π) by a fresh Gaussian translation. Cauchy–Schwarz and summation in (2) yield

    R_T (1 + R_T/√T) ≥ c₂ (T−1)/√T.

This proves the first part of (6).

### Shifted upper bound

For fixed b ≥ 2 use the gain k = −b/T^(1/4) for M = ⌊T/b⌋ turns. Its observed regression slope is exactly

    C_b = 1/2 + [V−b(b+U)]/√T.

Estimate it by the block slope above and put Ũ = [√T(1/2−Ĉ)−b²]/b. Thus Ũ−U = −V/b + √T(C_b−Ĉ)/b. The block bound gives limsup E(Ũ−U)² ≤ C₃/b, and the fourth moment is bounded for each fixed b. Hold the gain −(b+Ũ)/T^(1/4) projected onto [−1,1] for the rest of the life.

In this neighborhood K = −B + O((A−1/2)²+B²), using the derivative at (1/2,0). Hence T^(1/4)(k−K) = U + o_{L⁴}(1) for each fixed b. The first block has length at most T/b and uniformly bounded state moments, so its expected excess divided by √T has limsup at most C₄/b by Cauchy–Schwarz. The unprojected second gain has scaled error U−Ũ + o_{L⁴}(1). Conditional on the plant and the block endpoint, the remaining expected state energy is at most C₅(T+x_M²). Projection can only reduce the gain error, and the x_M² term vanishes in the scaled cost by the fourth-moment bound. Replacing steady by finite gains costs O(1) by uniform stability. This proves (6), with the limit in T taken for each fixed b before increasing b.

The mean displacement changes what an initially near-greedy action can teach about B relative to the accurately known A. If the fast and slow precisions are already of orders T and √T, taking only their values and the limiting local cost coefficients as the state loses this effect. The example does not rule out a value that retains the scaled displacement, or a design model that explicitly incorporates its effect on the information from future actions.
