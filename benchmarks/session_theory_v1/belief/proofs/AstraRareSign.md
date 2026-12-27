# A constant-factor value for an unknown direction of motion

Consider one fully observed scalar state and one fixed hidden sign. An unrestricted real action gives

    X' = X + θ a + √v w,       θ ∈ {+1, −1},       w ∼ N(0,1) independently each turn.

The loss is the known function (X')². A controller told θ spends nv in n turns. Every other controller's expected excess loss is exactly

    Z = E Σ_{t<n} (X_t + θ a_t)².

Assume v > 0. Write x = X/√v and u = a/√v. All costs and values below are in units of v until the final rescaling. Let q = P(θ = −1 | past), m = min(q,1−q), s = log((1−q)/q), and L = |s|. At a pure posterior take all displayed products mL by continuity.

## The value and its guarantee

Define

    A_n = (4^n − 1)/3,
    H_n(x) = 4[A_n x² + (A_n − n)/3],
    J(x,L) = 4[x² + 12 + 4L − 2 min(x²,1)],
    W_n(x,q) = m min{H_n(x), J(x,L)}.

Thus W_0 = 0. In original units the value for maximizing negative loss is

    V_n(X,q) = −v [n + W_n(X/√v,q)].

At each turn choose a maximizer of the expected next reward plus V_{n−1} after the actual observation and posterior update. Equivalently, minimize the single scalar function

    Q_n(u) = (1−q)(x+u)² + q(x−u)² + E W_{n−1}(y,q'),
    y = x + θu + w,        s' = s + 2u(y−x),        q' = 1/(1+exp(s')).

The same y enters the new state and the new posterior. The greedy policy and the simpler rule u = −sign(s)x, with either direction at a tie, each satisfy

    Z_opt ≤ Z_policy ≤ v W_n ≤ 144 Z_opt.

The constant is deliberately loose. The comparison concerns excess loss alone. It is uniform in the initial state, prior, noise scale and finite horizon. In particular, for n ≥ 2 the optimal excess loss has order

    m min{4^n (X² + v), X² + v(1+L)}.

For X = 0 and a rare prior p → 0 this is order vp min{4^n, log(1/p)}. The one-turn optimum is exactly 4m(1−m)X², including zero at X = 0. Pure priors and zero turns have zero excess loss.

## A one-step certificate

Fix the current posterior and use u = −sign(s)x as a comparison action. The conditional immediate excess is 4mx². If this guess is right, y has mean zero. If wrong, its mean is 2x. With φ the standard normal density, the predictive law weighted by the new minority probability m' has density

    min{m φ(y−2x), (1−m) φ(y)}
      = m φ(y−2x) min{1, exp(L + 2x² − 2xy)}.                   (1)

In particular E m' ≤ m and E[m'y²] ≤ m(4x²+1). Since

    H_n(x) = 4x² + E H_{n−1}(2x+w),

the function mH_n is a supersolution for this action.

For the other bound put

    F(q) = m(1+L/2),          D = F(q) − E F(q'),
    k(x) = 1 − ½ min(x²,1).

We will show

    D ≥ x² E m',                 D ≥ m(1−k(x)),                (2)
    E[m'y²] ≤ 4D + m,            E[m'k(y)] ≤ ¾ m.              (3)

To prove (2), define f(z) = min(1,exp(z)) and G(z) = f(z)(1+|z|/2). Using the minus sign as reference measure, m = q f(s) and F(q) = q G(s). For any function b, Bayes' formula gives E[q'b(s')] = q E_− b(s'). Under the minus sign the law of s' is that of S_r = s − 2r + 2B_r at r = x², for a standard Brownian motion B. The function G is twice continuously differentiable at zero as well as off it, with bounded derivatives and

    2(G' − G'') = f.

Itô's formula, or differentiating the one-dimensional Gaussian integral, now gives

    D = q ∫₀^{x²} E f(S_r) dr.

The integrand is nonincreasing because exp(S_r) is a martingale and truncation at one is concave. This proves the first bound in (2). For the second, f(a+b) ≥ f(a)f(b) and a direct split of the normal integral at zero gives

    E f(−2r+2B_r) = 2 Φ(−√r),
    D ≥ m ∫₀^{x²} 2 Φ(−√r) dr = m g(x),
    g(x) = E min(w²,x²) ≥ g(1) min(x²,1).

Here Φ is the standard normal CDF. Integration by parts gives g(1) = 1−2φ(1) > 1/2. This proves (2).

For (3), write y = 2x+w in (1). The factor multiplying mφ(w) is decreasing in w when x > 0 and increasing when x < 0. Consequently the cross term 4x E[m'(y−2x)] is nonpositive, by the covariance inequality for oppositely ordered functions of the same scalar. The last square has weighted expectation at most m. This yields E[m'y²] ≤ 4x² E m' + m ≤ 4D + m. Finally k is even and nonincreasing in absolute value. A centered Gaussian maximizes the probability of every centered interval over its translations, so

    E[m'k(y)] ≤ m E k(2x+w) ≤ m E k(w) = m(1−g(1)/2) ≤ ¾ m.

Now m J(x,L)/4 = mx² + 8F(q) + 4m k(x). By (2) and (3) its decrease in expectation is at least

    mx² − (4D+m) + 8D + 4mk(x) − 3m
      = mx² + 4[D − m(1−k(x))] ≥ mx².

This is the second supersolution. Both use the same comparison action. The expectation of the minimum of the two next values is bounded by the expectation of either one. Taking their minimum at the present state therefore proves

    min_u Q_n(u) ≤ Q_n(−sign(s)x) ≤ W_n(x,q).

Summation along the chosen policy, with W_0 = 0, proves both policy upper bounds. The proof also allows any choice whose score is at most the comparison action's score.

## Computing the greedy step

For a fixed u, the continuation term is a single integral over y. Its integrand is

    min{q φ(y−x+u), (1−q) φ(y−x−u)}
        × min{H_{n−1}(y), J(y, |s + 2u(y−x)|)}.

Split the real line at −1, 1 and, if present, the zero of the affine updated log odds. The smaller density is fixed on each interval. Both costs are then quadratic polynomials in y, so their difference adds at most two roots per interval unless it vanishes identically. The result is a fixed number of truncated Gaussian moments of degrees zero through two, evaluable with φ and Φ. This holds also for u = 0 by omitting the log-odds cut. There is no recursion into hypothetical later controls.

The score is continuous by dominated convergence on each compact action interval and coercive from its immediate quadratic. A minimizer exists. It suffices to search

    |u + (1−2q)x| ≤ √[W_n(x,q) − 4q(1−q)x²],

by completing the square and the comparison action bound. The score calculation is exact in real arithmetic. Global scalar minimization is a separate operation. If using candidate actions or an approximate optimizer, include the comparison action and take a choice certified no worse to retain the guarantee. The comparison rule itself requires no integral.

## Lower bound for every adaptive policy

It suffices to treat 0 < p = q ≤ 1/2 initially, by exchanging labels and reversing the action otherwise. Let L = log((1−p)/p) and b = Z/(vp) for any policy. We may assume b is finite. Let Y_t be the log likelihood ratio of the minus history law to the plus history law before action t. Independent policy randomization can be included in the history. Write

    e_t = x_t + u_t,          r_t = x_t − u_t.

A change of measure on each pre-action history gives

    b = E_− Σ_{t<n} [r_t² + exp(L−Y_t) e_t²].                  (4)

For n ≥ 2 there is a useful two-turn bound. Condition on the first action u. Its cost divided by p is at least (x+u)²+(x−u)² = 2(x²+u²). The minimum next cost at y is 4q'(1−q')y² ≥ 2m'y². Setting z = y−x, the density weighted by m' is at least p times the smaller of the two unit normal densities centered at ±u. Thus the expected second cost divided by p is at least

    2 ∫ (x+z)² φ(|z|+|u|) dz ≥ 2 E [(|w|−|u|)_+²],

where the mixed term integrates to zero. Since u²+(|w|−|u|)_+² ≥ w²/2, averaging over the first action gives b ≥ 1+2x².

The remaining lower bound separates histories on which substantial evidence has arrived from those on which it has not.

Let λ = 1 + L/2, d = exp(λ−L), and τ be the first t with Y_t ≥ λ, capped at n. Write α = P_−(τ < n). Before τ the integrand of (4) dominates r_t² + e_t²/d. By weighted Cauchy–Schwarz, (2u_t)² = (e_t−r_t)² ≤ (1+d)(r_t²+e_t²/d). The stopped Gaussian likelihood has relative entropy

    E_− Y_τ = 2 E_− Σ_{t<τ} u_t² ≤ (1+d)b/2.

Indeed the one-step increment under the minus sign is 2u_t²−2u_t w_t. The stopped sum is integrable by the preceding energy bound. Since exp(−Y_t) is a likelihood-ratio martingale and τ is bounded,

    E_− Y_τ = E_− [Y_τ + exp(−Y_τ) − 1] ≥ α [λ + exp(−λ) − 1].

The bracket is nonnegative everywhere and increasing above zero. Thus

    b ≥ γ α,          γ = 2[λ + exp(−λ) − 1]/(1+d) ≥ L/(1+d).   (5)

Under the minus sign x_{t+1} = 2x_t − e_t + w_t. Unrolling all turns gives a vector identity

    r + M e = h,
    M_{ti} = 2^(t−i) for i ≤ t, zero otherwise,
    h_t = 2^(t+1)x + Σ_{i<t} 2^(t−i) w_i,          0 ≤ t < n.

Here e and r denote vectors. The Gaussian vector h is defined under the original, unstopped minus law. Its second moment and the matrix norm satisfy

    E_− ‖h‖² = H_n(x) = H,
    E_− ‖h‖⁴ ≤ 3H²,                 ‖M‖_F² = (4A_n−n)/3.

The fourth-moment bound follows by Cauchy–Schwarz on the coordinate products and the scalar Gaussian fourth moment, including nonzero means. For n ≥ 2, A_n ≥ 5n/2 and hence ‖M‖_F² ≤ 3H/2. On C = {τ = n} all actions in (4) retain the weight bound. Therefore

    ‖h‖² ≤ K(‖r‖² + ‖e‖²/d),          K = 1 + d ‖M‖_F²,
    K b ≥ E_− [‖h‖² 1_C] ≥ H(1−√(3α)).                         (6)

Only the last inequality uses the fourth moment. It does not assume any independence between h and the stopping event.

Suppose now that n ≥ 2 and 144b < W_n/p. Then b/H < 1/144, and the two-turn bound yields

    144b < 4x² + 48 + 16L ≤ 2b + 46 + 16L.

Since b ≥ 1 this implies L > 6 and then b/L < 1/6. On L ≥ 6 both d = exp(1−L/2) and Ld are decreasing, so d < 1/7 and Ld < 6/7. By (5), α ≤ (1+d)b/L < 4/21. Using (6) and the matrix norm bound gives the contradiction

    1 ≤ Kb/H + √(3α) ≤ b/H + (3/2)db + √(3α)
      < 1/144 + 3/14 + √(4/7) < 1.

For n = 1 complete the square directly. For n ≥ 2 the order statement follows because H_n(x) is comparable to 4^n(1+x²) with universal constants, and J(x,L) is comparable to x²+1+L.

## A sharper short-horizon limit

The same argument identifies the leading coefficient if L → ∞ and H_n(x) = o(1+L), allowing both x and n to vary. For n ≥ 2 the optimal regret and both certified policies then satisfy

    Z = (1+o(1)) vp H_n(x).

Indeed the upper bound gives b ≤ H for either policy and for the optimum. Then (5) implies α = o(1) and K ≤ 1+(3/2)dH = 1+o(1). Apply (6). Equivalently one may take the infimum over policies with b ≤ H, since larger costs cannot improve the bound. This limit quantifies the cost of following the more likely direction for the entire short horizon. For longer horizons the evidence budget of order log(1/p) limits that growth.

## Uniform first-order optimality as the minority prior vanishes

In fact, for either policy the ratio Z_policy/Z_opt tends to one as p → 0, uniformly over all states, all finite horizons and all v > 0 wherever Z_opt > 0. The following proof gives a common leading term through the crossover H_n(x) of order L. Its auxiliary trajectory is used only in the proof. Neither policy computes that trajectory.

Fix an arbitrary constant C and first suppose x² ≤ CL and n ≥ 2. All order constants below may depend on C. Take L large and define

    k = ⌈2 log₂ L⌉,       λ = L − 12 log L,       ρ = λ − 1.

Work under the minus law. Use the same noise as the policy to define the trajectory that would always correct for the plus sign,

    z_0 = x,                         z_{i+1} = 2z_i + w_i,
    S_j = Σ_{i<j} z_i²,              U_j = Σ_{i<j} w_i²,
    ℓ_j = 2 Σ_{i<j} (z_i² + z_i w_i).

Extend the noises independently if needed. Stop at τ, the first j with ℓ_j ≥ ρ or U_j ≥ L, capped at min(n,k). This is a history stopping time, since w_i under the minus reference law is recovered as x_{i+1}−x_i+u_i. Write

    B = 4 E_− S_τ.

The recovered noises are independent standard normals under each policy's minus law. Thus B is the same for every policy, even though its expression in terms of observed histories depends on the actions. We prove that every policy satisfies b ≥ B−o(L), while either policy in the theorem has b ≤ B+o(L). All error bounds in this paragraph and below are uniform for x² ≤ CL.

Two deterministic estimates will be useful. First,

    S_j − U_j ≤ ℓ_j ≤ 3 S_j + U_j.

Thus S_j ≤ 2L for j < τ, and z_j² = O(L) there by the recurrence or the initial bound. In particular S_τ = O(L) even when the final noise is large. Second, for the first j ≤ k turns of any policy the vector identity preceding (6) gives

    ‖r_{<j} − 2z_{<j}‖ ≤ 2^k ‖e_{<j}‖,
    ‖u_{<j} + z_{<j}‖ ≤ (1+2^k) ‖e_{<j}‖.

Here ‖M‖_F ≤ 2^k on every such prefix. If j ≤ τ, U_j ≤ L and ‖e_{<j}‖ ≤ L^−4, then both differences are O(L^−2). For j ≥ 1 the state difference x_j−z_j equals r_{j−1}−2z_{j−1}. The actual log likelihood Y_j = 2Σ_{i<j}(u_i²−u_i w_i) also satisfies

    |Y_j − ℓ_j| ≤ 2 ‖u_{<j}+z_{<j}‖ (‖u_{<j}‖+‖z_{<j}‖+‖w_{<j}‖)
                = O(L^−3/2).

### A necessary prefix of cost

It suffices to consider b ≤ H_n(x) and b ≤ J(x,L), since either certified policy meets both bounds and we seek a lower bound on the infimum. In particular b = O(L). Let σ be the first j with Y_j ≥ λ, capped at min(n,k). Equation (4) yields

    E_− ‖e_{<σ}‖² ≤ exp(λ−L)b = O(L^−11).

Except on a set of probability O(L^−3), this norm is at most L^−4. On its complement σ cannot precede τ. Otherwise Y_σ ≥ λ and ℓ_σ < λ−1, contradicting the log-likelihood estimate above. Hence ‖r_{<τ}−2z_{<τ}‖ = O(L^−2) there. The bound on this vector itself needs no condition on the final noise. Since S_τ = O(L), omitting the exceptional set in the nonnegative cost (4) gives

    b ≥ 4 E_− S_τ − o(L).

### The actual greedy action tracks that prefix

For the comparison rule the prescribed action is exactly −x_j until τ, by induction. For the greedy policy we need to control both terms of (4), even though the coefficient of e_j² can be very large.

At any current normalized state ξ and signed log odds s, divide the score by the current minus probability q. Write the continuation term in these units as

    A(u) = ∫ min{φ(y−ξ+u), exp(s)φ(y−ξ−u)}
              × min{H_{r−1}(y), J(y, |s+2u(y−ξ)|)} dy,

where r is the remaining horizon. When |ξ|+|u| = O(√L) and |s| = O(L), this function is Lipschitz in u with constant O(L^1.5), independently of r. To verify this, the absolute derivative of the smaller density is at most (|y−ξ|+|u|) times that density wherever differentiable. The smaller cost is bounded by 4[y²+12+4|s|+8|u||y−ξ|] and its absolute derivative by 32|y−ξ|. For each y both minima are locally absolutely continuous. Integrate these derivative bounds first in y using the dominating density φ(y−ξ+u), then along the action segment. The Gaussian moments give the asserted bound.

Suppose j < τ and the earlier errors have norm ≤ L^−4. The deterministic estimates give |ξ| = O(√L) and

    12 log L ≤ s = L−Y_j = O(L).

The comparison action's score divided by q is at most J(ξ,s) = O(L) by the supersolution property. Thus a greedy action satisfies exp(s)(ξ+u)² ≤ O(L), so |u| = O(√L) as required for the Lipschitz estimate. Put δ = ξ+u. Comparing the scores explicitly now gives

    exp(s) δ² ≤ 4ξδ − δ² + A(−ξ) − A(u) ≤ O(L^1.5)|δ|.

Consequently |δ| = O(L^−10.5) and exp(s)δ² = O(L^−9). There are only k = O(log L) turns in this prefix, so induction maintains the required norm bound up to τ. The prefix of (4) is therefore B+o(L) for either policy. This reasoning also applies to any action selection whose true score never exceeds the comparison score.

### The remaining cost is lower order

At τ the conditional continuation cost in (4) is bounded by

    W_{n−τ}(x_τ,q_τ)/q_τ ≤ f(L−Y_τ) J(x_τ, |L−Y_τ|).

Indeed, given the stopped history, the conditional plus-to-minus likelihood ratio through a later pre-action history j is exp(Y_τ−Y_j). Splitting exp(L−Y_j) into exp(L−Y_τ) times this ratio in (4) gives the posterior expected tail cost divided by q_τ. The supersolution bound therefore applies after stopping.

When τ = n the continuation vanishes. In general x_τ² + |Y_τ| = O(L+U_k), by the prefix estimates and the last innovation. On U_τ ≥ L the expected contribution is O(k), using E U_k = k and Markov's inequality. Otherwise the log-likelihood estimate applies also at τ. If ℓ_τ ≥ L+log L, then f(L−Y_τ) = O(1/L), so the contribution is O(1).

Only two events remain. Both have probability o(1), with continuation bounded by O(L).

* A crossing in the band [ρ,L+log L] at some j ≤ k is unlikely. Summing z_i² ≤ (z_{i+1}²+w_i²)/2 backwards gives S_j ≤ 2z_{j−1}²+U_j for j ≥ 1. Thus ℓ_j ≤ 6z_{j−1}²+4U_j. Except on U_k > L/16, which has probability O(k/L), the band requires |z_{j−1}| ≥ √(L/24) for sufficiently large L. Drop the restriction on U_k and retain only this past-measurable lower bound on |z_{j−1}|. Conditional on the past ℓ_j is normal with standard deviation 2|z_{j−1}|. A union bound costs O(k log L/√L).
* If the time cap k arrives without crossing and U_k < L, then S_k ≤ 2L. In particular |z_{k−1}| ≤ √(2L), while its unconditional normal variance is (4^(k−1)−1)/3, of order L⁴. The probability is O(L^−1.5) uniformly in the initial state.

This proves b ≤ B+o(L). It does not condition the innovations on having crossed a boundary.

### From additive to relative accuracy

For x² ≤ CL and H_n(x) bounded below by a positive multiple of L, the uniform order bound gives Z_opt/(vp) of order L. The two prefix bounds then prove the ratio limit. If H_n(x)/L → 0, use the short-horizon argument instead. When x²/L → ∞, the first action costs at least 4(1−p)x² in units of vp, while J(x,L) = 4x²+O(1+L). These cases cover subsequences of every varying state and horizon by passing to limits of x²/L and H_n(x)/L in the extended nonnegative reals. For one turn the greedy action is optimal and the comparison ratio is 1/(1−p) at nonzero states. This proves the stated uniform limit.
