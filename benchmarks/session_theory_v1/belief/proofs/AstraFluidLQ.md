# When the early purchase of precision is sharp in scalar LQ control

By hand. The answer depends on what the learner knows at the start.

* From a fixed prior the scalar precision calculation gives the sharp leading excess in (1). A short pilot learns the plant-dependent amount to buy.
* Every policy attaining that constant acquires the precision before any fixed positive fraction of the life has passed, in the sense of (6). Its expected squared departures from posterior greedy over the rest of the life are negligible on the √T scale, as in (8).
* Two continuations with identical covariance can require different amounts of deliberate effort at leading order. Equations (9)–(12) and the final construction show where the scaled mean matters.

All implemented actions use the observed history. The true coefficients occur only in comparisons and proofs.

## The fixed-prior result

Observe x, choose a real action a, then observe

    x′ = Ax + Ba + Z,      cost = x′² + r a²,      r > 0.

The noises are independent standard normals. The initial state is fixed. Draw θ = (A,B) once, independently of the noises, from a known distribution with a density π continuous and positive inside a compact rectangle with nonempty interior and |A| ≤ α < 1. Boundary values of the density are immaterial. The learner sees states, actions and costs, and may randomize independently of the plant. Let R★_T be the infimum of Bayes excess over the optimal controller told θ at the start of T turns.

With n turns left, define

    P₀ = 0,     l_n = 1 + P_{n−1},    H_n = r + B² l_n,
    K_n = −AB l_n / H_n,             P_n = A²r l_n / H_n.

Omit subscripts for the limits. Put

    ξ = A + B K,      q = 1/(1−ξ²),      λ = (−K,1) · ∇K = −(1+P)ξ/H.

Write I for the range of the steady gain K on the rectangle. No common stability assumption over the gains in I is required. Then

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

4. As a safeguard, whenever |x_t| > T at the start of any turn, switch to a = 0 from that turn through the end.

First analyze an auxiliary process without step 4. Choose a fixed ρ′ between α and 1. At the start of each of blocks 2 and 3, if the proposed gain would have |A+B k| > ρ′, substitute the true K for that block. In the auxiliary process the slope conversion in step 2 uses whichever gain was played. This comparison process alone is allowed to see the plant. All gains in it are uniformly stable and the offsets bounded. All state and action moments are therefore uniformly bounded. The total change from using steady H,K in place of (2) is O(1) by geometric convergence. Substitution can only decrease the gain error in each block.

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

uniformly by stability. Here n/T → 1 and the reciprocal converges to q in every fixed moment. Inserting (5), using the moment bounds, and using independence of Z★ from the pilot and θ bounds the final block's scaled expected excess by E[H |λ| √q] + o(1). This proves the upper estimate for the auxiliary process.

Couple the actual and auxiliary processes with the same noises. The probability of either gain substitution in the auxiliary process is o(T^(−j)) for every fixed j. In fact |A+B K| ≤ α, so substitution requires a fixed positive gain error, and the proposed gains have errors O(T^(−1/6)) and O(T^(−1/4)) respectively in every fixed moment norm. The probability that any auxiliary state exceeds T in magnitude has the same decay by the uniform moment bounds and a union bound. Outside these events the trajectories coincide. In the actual process every action is bounded by C(T+1) by step 4. Since |A| ≤ α, every state has moment norms at most C_j(T+1). The total excess integrand in (2) thus has at most polynomial second moment for either process. Cauchy–Schwarz bounds the coupling error in expected excess by o(1). Together with the lower bound this proves (1).

## When a sharp policy must acquire the precision

There is also a necessity statement for the same fixed-prior problem. Write u_t, m_t, s_t for the unregularized design statistics in (3) using all rows before t, and p = |λ|√q. For every sequence attaining (1), every fixed 0 < τ < 1 and k = ⌊τT⌋,

    s_k/√T → p,        s_T/√T → p,        Σ_{k≤t<T}(a_t−m_k x_t)²/√T → 0       (6)

in probability. This identifies the time scale on which the precision is bought. It does not determine the block lengths within the initial o(T) turns, or claim constancy of an estimated gain on individual paths. The last assertion measures departures from the observed regression line at k.

### Equality in the lower bound

Continue using N = T−⌈C log T⌉, G = {u_N ≥ T/2} and write u,m,s for the prefix statistics. The proof of (4) also works with the square [√u(m−K) − c σ S]² for any uniformly bounded multiplier c made from the observed prefix, since it is held fixed under D. Set r₀ = s/√T and write E_g Y = ∫ g(θ) E_θ Y dθ, without normalizing g. We get

    R_T/√T ≥ E_g [1_G ((1−c²) r₀ + 2 c p)] + o(1).                        (7)

Here √(u/T) σ D K can be replaced by p in L¹ on G by the same estimates as before. For c = 1 the dropped square is itself an admissible extra term on the right, with factor 1/√T and measure 1_G gL.

There exists a bounded observed estimate p̂ converging to p in probability. Indeed m → K and

    ξ̂ = Σ_{t<N} x_t x_{t+1}/u = A + B m + Σ_{t<N} x_t Z_{t+1}/u → ξ

in probability, by the martingale isometry and E u = O(T). Recover 1+P = (1+rK²)/(1−ξ²) and B = −rK/[(1+P)ξ] from K,ξ wherever ξ ≠ 0. Substitute the estimates, using zero where the formula is undefined or |ξ̂| ≥ 1, and clip the estimate of p into its known bounded range. The event ξ = 0 has zero prior mass.

Take c = 1 + ε sign(p̂−r₀) in (7) for fixed 0 < ε < 1. Its integrand on G is at least

    2p + 2ε |p−r₀| − 4ε |p−p̂| − ε² r₀.

Since E r₀ = O(1), sharpness and bounded convergence of the estimate imply

    2ε limsup E_g[1_G |p−r₀|] ≤ 2 ∫(Hπ−g)p + C ε².

Fix a compact subset of the interior separated from A = 0. The approximating g in (4) can be chosen ≥ Hπ/2 there while the integral on the right tends to zero. Send ε to zero and exhaust the interior. This proves s_N/√T → p in probability. The same compact exhaustion for c = 1, retaining the square in (7), gives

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

Consequently Δ has uniformly bounded fourth moments, for example by the Gaussian exponential martingale. Since W_ν → 0 in probability under P₀ and hence Q₀, W_k is tight under Q₀. On any event {|W_k| ≤ L} with fixed L, the terminal variable times this indicator has uniformly bounded second moments, so its absolute first moment tends to zero. The conditional mean of Δ given the history at k is zero. Therefore E_{Q₀}[1_{|W_k|≤L}|W_k|] → 0. Tightness implies W_k → 0 in probability, and hence Δ → 0 in probability. Its fourth-moment bound now gives E_{Q₀} V = E_{Q₀} Δ² → 0. By contiguity V → 0 in probability under P₀ as well. On the high-probability event of a full active interval, u_t/u_{t+1} ≥ τ/(2D₁). It follows that (s_N−s_k)/√T → 0.

### The last few turns

The regression identity on the two blocks and Cauchy–Schwarz give

    Σ_{k≤t<N}(a_t−m_k x_t)²
        = s_N−s_k + u_N(m_N−m_k)²
        ≤ (u_N/u_k)(s_N−s_k) = o_P(√T).

For the inequality use u_N(m_N−m_k) = Σ_{k≤t<N} x_t(a_t−m_k x_t) and move the resulting multiple of the left side back across. With probability tending to one |A+B m_k| ≤ ρ₁ < 1 since m_k−K → 0. On that event convolving this stable coefficient over the interval gives x_N² = o_P(√T). The initial contribution decays geometrically from x_k² = O_P(T), the input energy is o_P(√T) by the last display, and the weighted absolute Gaussian sum has bounded mean. On the remaining O(log T) steps the stable finite-oracle recursion gives Σ_{N≤t<T} x_t² = o_P(√T) by the omitted excess bound and the Gaussian energy there. Hence Σ_{N≤t<T} (a_t−m_k x_t)² = o_P(√T) too. Finally s_k ≤ s_T ≤ s_k + Σ_{k≤t<T}(a_t−m_k x_t)². This proves (6).

### The excess over a fixed fraction of the life

Write C★ = E[H p]. For every sharp sequence, let μ_t = E_t[H_n K_n]/E_t H_n, where n = T−t and conditioning is on the learner's history through x_t. Under the actual policy, for each fixed 0 < τ < 1 and k = ⌊τT⌋,

    E Σ_{t<k} H_{T−t}(a_t−K_{T−t}x_t)² /√T → (1+τ) C★,
    E Σ_{k≤t<T}(a_t−μ_t x_t)² /√T → 0.                                  (8)

The first line compares to the original T-turn oracle. The same evidence-gathering cost has already been paid at every positive fraction τ, and the remaining cost is linear in elapsed time at this scale.

First s_N/√T → p also in L¹. For a constant 0 < c < 1 retain the contribution s in (3) even outside the measure 1_G gL in (7). This gives

    R_T/√T ≥ (1−c²) E[H s_N/√T] + 2c ∫ g p + o(1).

Exhaust g and let c increase to one. The resulting limsup is E[H p] for the expected weighted precision. Nonnegativity and convergence in probability give the reverse bound and L¹ convergence, using H ≥ r. Since s_k ≤ s_N, (6) gives the same L¹ conclusion for s_k/√T.

Now let B₀ be either block [0,k) or [k,N), with limiting length fraction d₀ = τ or 1−τ. For any observed estimate w of K made from the whole prefix through x_N, put u_B = Σ_{t in B₀} x_t². Then

    liminf E[H u_B(w−K)²]/√T ≥ d₀ C★.

Indeed repeat the square argument at N with √u_B(w−K) in place of √u(m−K) and c = √d₀. Use the same likelihood L and D determined by m_N. The estimate w is fixed under differentiation. On G the lower bound after scaling is

    2c E_g[1_G √(u_B/T) σ D K] − c² E_g[1_G s_N/√T] + o(1).

The first expectation tends to √d₀ ∫ g p by the state coupling and u_B ≤ u_N. The second tends to ∫ g p by the L¹ conclusion. Exhaust g to get the claim.

For the first block take w = m_k. Add back E H s_k from (3), obtaining a lower bound of (1+τ) C★ on the scaled expected excess there. For the second block the observed estimate w = Σ_{t in B₀} x_t² μ_t/u_B, defined as zero for u_B = 0, gives a lower bound of (1−τ) C★ on the scaled expected cost of the greedy estimates along these actual histories, since Σ x_t²(μ_t−K)² ≥ u_B(w−K)². Both lower bounds transfer to the finite gains on the prefix by geometric convergence and bounded μ_t. The exact posterior square completion splits the actual second-block excess into that greedy cost plus E Σ H_n(a_t−μ_t x_t)². Both lower bounds together reach the full sharp constant. The omitted tail contributes o(√T) to the actual excess, and the same square completion bounds its departure term. This proves both parts of (8).

## Equal covariances can give different continuation values

The first result concerns a fixed prior at the start of a long life. It does not eliminate the mean from a general continuation. Here is a separate family of exact scalar plants. Take x₀ = 0, r = 2/3 and

    A = 1/2 + V/√T,           B = (b+U)/T^(1/4).

For each T let U,V be independent with the same centered density proportional to

    exp(−z²/2) cos²(πz/(2R)),       |z| ≤ R = log(T+2),

zero outside. These densities converge to the standard normal, have uniformly bounded moments of each fixed order and bounded Fisher information, as seen by differentiating their square roots. For any two fixed b, the covariances are identical for every T. For all large T the prior lies in a common stable neighborhood of (1/2,0). The limiting H, q, λ are 2/3, 4/3, −1 respectively. Denote the optimal Bayes excess by R★_T(b). There are constants c,C > 0 independent of b such that

    liminf R★_T(0)/√T ≥ c,
    limsup R★_T(b)/√T ≤ C/b       for each fixed b ≥ 2.                (9)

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

This proves the first part of (9).

### Shifted upper bound

For fixed b ≥ 2 use the gain k = −b/T^(1/4) for M = ⌊T/b⌋ turns. Its observed regression slope is exactly

    C_b = 1/2 + [V−b(b+U)]/√T.

Estimate it by the block slope above and put Ũ = [√T(1/2−Ĉ)−b²]/b. Thus Ũ−U = −V/b + √T(C_b−Ĉ)/b. The block bound gives limsup E(Ũ−U)² ≤ C₃/b, and the fourth moment is bounded for each fixed b. Hold the gain −(b+Ũ)/T^(1/4) projected onto [−1,1] for the rest of the life.

In this neighborhood K = −B + O((A−1/2)²+B²), using the derivative at (1/2,0). Hence T^(1/4)(k−K) = U + o_{L⁴}(1) for each fixed b. The first block has length at most T/b and uniformly bounded state moments, so its expected excess divided by √T has limsup at most C₄/b by Cauchy–Schwarz. The unprojected second gain has scaled error U−Ũ + o_{L⁴}(1). Conditional on the plant and the block endpoint, the remaining expected state energy is at most C₅(T+x_M²). Projection can only reduce the gain error, and the x_M² term vanishes in the scaled cost by the fourth-moment bound. Replacing steady by finite gains costs O(1) by uniform stability. This proves (9), with the limit in T taken for each fixed b before increasing b.

The mean displacement changes what an initially near-greedy action can teach about B relative to the accurately known A. If the fast and slow precisions are already of orders T and √T, taking only their values and the limiting local cost coefficients as the state loses this effect. The example does not rule out a value that retains the scaled displacement, or a design model that explicitly incorporates its effect on the information from future actions.

### The required deliberate effort also differs

The value separation has a stronger version. Use the same local priors and the finite, tilted posterior greedy gain μ_t from (8). Write

    D_T = Σ_{t<T} (a_t−μ_t x_t)² /√T.

For b = 0 there are constants d,η > 0 such that every sequence with R_T = R★_T(0) + o(√T) has P(D_T > d) ≥ η for all sufficiently large T. For any fixed b ≥ 2 every sequence with R_T = R★_T(b) + o(√T) has limsup E D_T ≤ C/(rb) by (9) and posterior square completion. Thus a deterministic budget for deliberate departures set by the initial covariance and limiting local coefficients alone cannot be leading-optimal in all these problems. This conclusion also separates the distributions of total effort for sufficiently large fixed b. It allows that a feedback rule using the newly observed mean displacement or the evolving design may adjust its effort.

Put H₀ = 2/3 and q₀ = 4/3 for the local limiting constants in the rest of this section. A centered policy achieves

    limsup R_T/√T ≤ H₀ [e + q₀/(1+e)] < H₀ q₀,        e = √q₀−1.

In fact take M = ⌈T^(2/3)⌉ and play the constant action a = √(e√T/M) on this block. The observed statistic

    Y = Σ_{t<M}(x_{t+1}−x_t/2)/√M
      = √e U + Z★ + √(M/T) V x̄

has a remainder tending to zero in fourth moment norm by bounded state moments. Z★ is standard normal independent of U,V. Put Ũ = √e Y/(1+e), so E(Ũ−U)² → 1/(1+e). Hold the gain −Ũ/T^(1/4) projected onto [−1,1]. In the first block the total expected squared told actions are O(M/√T) = o(√T) by |K_n| ≤ C|B| and bounded state moments. Its scaled excess thus tends to H₀ e. In the second block the conditional state energy formula and the gain expansion used in (9) give a scaled excess of at most H₀ q₀/(1+e) + o(1). Indeed the projected gain tends to zero, the conditional steady energy tends to q₀, and the scaled gain error is bounded in fourth moment norm.

It remains to show that when b = 0, along any sequence with R_T = O(√T),

    D_T → 0 in probability    implies    liminf R_T/√T ≥ H₀ q₀.          (10)

The issue is whether a tiny first probe can grow into a large amount of information through later greedy feedback. We give the details to account for this possibility.

Use the learner's filtration for posterior means, denoted by bars with a time subscript. For the proof let

    I_t = Σ_{i<t} a_i²/√T,         J_t = Σ_{i<t} x_i²/T,
    C_t = Σ_{i<t} a_i x_i/T^(3/4),     ζ_t = Σ_{i<t} a_i Z_{i+1}/T^(1/4).

In the filtration enlarged by the plant and the policy coins, ζ is a martingale with accumulated conditional variance I. The bounds in the centered lower proof give E I_T = O(1) and E J_T = O(1). For any fixed partition into equal time blocks, the increments of J converge in probability to q₀ times the respective length fractions. To see this, couple x to z′ = z/2 + Z. The sum of expected squared differences is at most C E Σ[(A−1/2)² x² + B² a²] = O(log²(T+2)) by the support bounds. Then use the same energy comparison as for (3).

Write R = log(T+2) and ψ(u) = (π/R) tan(πu/(2R)), so the prior U-score is −U−ψ(U). Here π in ψ is the circle constant. The density formula gives E ψ(U)² = O(R^(−2)) by cancellation of the cosine squared. Consequently E sup_t |ψ̄_t|² → 0 by the martingale maximal inequality, where ψ̄_t = E_t ψ(U). Integration of the posterior U-score at each fixed observed history gives the exact identity

    (1+I_t) Ū_t = ζ_t + I_t U + C_t(V−V̄_t) − ψ̄_t.                      (11)

Indeed the conditional mean of the score is zero by the vanishing endpoint density. The likelihood part is obtained by replacing the trial U,V in the Gaussian residuals by their posterior means. Re-expressing those residuals in terms of the true U,V and noise gives the displayed formula.

Uniformly over all histories and remaining horizons n = T−t,

    T^(1/4) μ_t = −c_n Ū_t + o(1),       c_n = l_n(1/2,0)/(2r).

The c_n are bounded. This follows from the explicit K_n, the uniformly Lipschitz Riccati iterates and the support |U|,|V| ≤ R. Replacing H_n by r in the tilt has vanishing error as well, since |H_n−r| ≤ C R²/√T. By C_t² ≤ I_t J_t, whenever |U|, |V|, |V̄_t| ≤ L and J_t ≤ 2q₀, (11) implies

    √T μ_t² ≤ C_L [ζ_t² + I_t + |ψ̄_t|² + ε_T],

for deterministic ε_T → 0. In particular, writing d_t = a_t−μ_t x_t,

    I_{t+1}−I_t ≤ 2 d_t²/√T + C_L (x_t²/T) [ζ_t² + I_t + |ψ̄_t|² + ε_T].  (12)

Suppose D_T → 0 in probability and choose deterministic δ_T ↓ 0 slowly enough that P(D_T > δ_T) → 0. For a fixed large L take a small h > 0 with 5 C_L h < 1/2. Partition the horizon into a fixed number of equal blocks up to rounding, so that each limiting block energy is below h/2. Stop before the first step at which the bounds for (12) fail, the cumulative d_i²/√T including that step would exceed δ_T, or the current block's accumulated x_i²/T including that step would exceed h. These tests are predictable in the enlarged filtration. For each fixed L the limsup of the probability of stopping early is at most C/L² by the energy convergence, the choice of δ_T and the maximal inequality for V̄_t.

Use superscript s for processes stopped in this way. Over any partition block with endpoints j,k, sum (12) through active steps only. Since ζ stopped has accumulated conditional variance I stopped, E sup_{t≤k}|ζ_t^s|² ≤ 4 E I_k^s. Thus

    E I_k^s ≤ E I_j^s + 2δ_T + C_L h [5 E I_k^s + E sup_t |ψ̄_t|² + ε_T].

The choice of h absorbs the term in E I_k^s. Iteration over the fixed number of blocks gives E I_T^s → 0. Let L increase to obtain I_T → 0 in probability under the original law.

Finally use the prefix through N = T−⌈C log T⌉ in (2). Its scaled squared action energy vanishes in probability, while the scaled weighted squared told-action energy converges in distribution to H₀ q₀ times the square of a standard normal. Indeed T^(1/4)K → −U up to a uniformly vanishing error, the finite gains converge geometrically on the prefix, J_N → q₀ and U converges in law to a standard normal. Cauchy–Schwarz makes the cross term negligible in probability. Nonnegativity and truncation give (10). Choosing a cost threshold strictly between the displayed achievable cost and H₀ q₀ proves the claim about d,η. Otherwise a subsequence below that threshold could have P(D_T > 1/j) < 1/j for j tending to infinity, contradicting (10).

### Embedding the two beliefs in one fixed-prior problem

The same separation is possible at two Bayesian updates from a common prior. This is a statement about the values of the Bayes formula at points of the observation support. Individual continuous histories have probability zero, and no typicality of these particular histories is asserted.

Take the fixed uniform prior on [1/4,3/4] × [−1/8,1/8], start at zero and leave T turns after the history. Fix b and a positive γ near 1. Consider six rows with the following states including both endpoints and actions

    states     0, b√γ, 0, d, e, d, 0
    actions    √γ T^(1/4), 0, 0, 0, 0, 0.

Choose d,e positive so 2d²+e² = T−b²γ and 2de = T/2. Such a pair exists for all large T because the maximum of 2de at the specified quadratic norm is (T−b²γ)/√2. Equivalently one can repeat this whole pattern T times with all states and actions divided by √T, joining the zero endpoints. The resulting states are bounded and the actions are O(T^(−1/4)). Both constructions have the same sufficient statistics

    Σ x² = T,       Σ xa = 0,        Σ a² = γ √T,
    Σ x x′ = T/2,                    Σ a x′ = γ b T^(1/4).

The actions can be selected in advance, with the choice between two designs made by a private coin if a single data collection policy is desired. No action depends on the true coefficients. Every specified sequence of next states is in the support by the positive Gaussian transition densities. The current state for the continuation is again zero.

The posterior is a product of normals N(1/2,1/T) and N(b/T^(1/4),1/(γ√T)), each truncated to the original interval. For b = 0 take γ = 1. For any other fixed b, choose γ = γ_T → 1 so that the posterior variance of B coincides exactly with the centered one. Indeed the variance multiplied by √T is continuous in γ and converges uniformly to 1/γ for γ in [1/2,2], by the Gaussian tail bounds in the rescaled coordinates. The intermediate value theorem gives the choice, and any such choice on that interval tends to one. Both posterior covariances are now identical.

The upper estimates in (9) and the centered probe bound carry over directly. The scaled U,V have bounded moments of all fixed orders and converge in moments to independent standard normals, and the fixed rectangle ensures stability for the gains used. For the Taylor bounds one only needs bounded second derivatives on this rectangle. For b = 0 denote this new posterior by P and the cosine-tapered local prior used in (10) by Q. The density ratio L = dQ/dP is at most 1+o(1), since the taper is at most one and the normalizing constants converge to the same limit. Also E_P[(1+|U|)|L−1|] → 0 by Gaussian domination. The ratio on the full joint law, with the same policy and conditional observations, is still L. Thus for every policy R_Q ≤ (1+o(1)) R_P by the nonnegative representation (2), transferring the centered lower bound.

For clarity, the posterior greedy gains in (10) also transfer. Under P the maximum over t of E_P[(1+|U|)|L−1| given the history through t] tends to zero in probability by the nonnegative martingale maximal inequality. The analogous maximum with |L−1| omitted is tight. Since T^(1/4)|K_n| ≤ C|U|, H_n is bounded and H_n ≥ r, express the Q-tilted mean as the ratio of conditional P expectations with L in both numerator and denominator. The two maximal bounds imply

    sup_t T^(1/4) |μ_t(P)−μ_t(Q)| → 0

in P probability and hence also in Q probability. If a sequence below the centered cost threshold had negligible D_T under P, it would therefore have negligible D_T under Q as well, since J_T is tight under Q by its transferred cost bound. This contradicts (10). The separation in deliberate effort thus holds at these two equal-covariance updates from one fixed prior, together with the separation in continuation value.
