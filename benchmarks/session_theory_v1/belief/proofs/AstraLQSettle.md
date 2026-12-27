# How much to move away from the current best gain

Consider one scalar plant with both coefficients unknown. A deterministic rule has expected excess cost within a constant factor of the best adaptive policy for every lifetime. Its **squared departure from the posterior greedy action** has order 1/√t. This holds on every turn t ≥ 1 for the version that never uses the time or the lifetime. The finite-horizon version has the same order on a fixed initial fraction of the lifetime and becomes greedy on the last turn.

The rule comes from an approximation to future control loss. Its most direct implementation minimizes one scalar function. The approximation and the self-consistency condition below are choices. The power of t, the size of the departure, and the comparison with all adaptive agents are consequences. This is a hand proof.

## Setting and claims

    x_{t+1} = A x_t + B a_t + Z_{t+1}
    cost_t = x_{t+1}² + r a_t²,      r > 0,     Z independent standard Gaussian.

The initial x₀ is fixed. The learner observes the states, its own actions and their costs. A different known positive noise standard deviation is handled by dividing both states and actions by it. Draw θ = (A,B) once from a known prior on a compact rectangle with nonempty interior. Independent uniforms suffice. More generally let the prior density π be positive and C¹ in the interior, bounded above and below by positive constant multiples of a log-concave density f which is C¹ up to the boundary and positive in the interior. This includes independent smooth log-concave priors vanishing at the boundary.

Assume |A| ≤ ρ₀ < 1 and the common stability condition specified below. The rectangle can be sufficiently small about any point with |A| < 1. Real actions are unrestricted. Write R_T for expected total cost minus the expected optimal cost of a controller told θ at the start, and R★_T for the infimum of R_T over all adaptive policies, including randomized ones. Constants below may depend on the rectangle, prior, r and initial state. They are independent of T.

* For both rules, R_T ≤ C R★_T for all T. For T ≥ 2, c√T ≤ R★_T ≤ R_T ≤ C√T.
* For 1 ≤ t < T the finite rule has expected excess at most C/√t in the finite-horizon performance identity below. The clock-free rule has this bound against the steady told gain, with an additional C q^{2(T−t)} against the finite told gain, for a fixed 0 < q < 1.
* Let μ_t x_t be the posterior greedy action in the same rule, defined below. The rule with no clock satisfies c/√t ≤ E[(a_t − μ_t x_t)²] ≤ C/√t for all t ≥ 1. The finite-horizon rule has the same upper bound and the lower bound when T − 1 − t ≥ L t, for a fixed finite L. Its departure is zero on the final turn.
* Both rules accumulate expected precision of order √t in the direction missed by a fixed feedback law. The precision increment has order 1/√t over the same turns as the squared departure.

These are Bayes statements for a fixed nondegenerate prior. The proof gives neither a universal numerical ratio across priors nor a pathwise lower bound on how far to move.

## The cost of a wrong action

For n turns including the present one, put P₀ = 0 and define

    l_n = 1 + P_{n−1},       H_n = r + B² l_n,
    K_n = −A B l_n / H_n,    P_n = A² r l_n / H_n.

One completion of the square gives the told action K_n x. Telescoping the told value gives, for every policy,

    R_T = E Σ_{t<T} H_{T−t} (a_t − K_{T−t} x_t)².                   (1)

In particular this identity allows the learner and the told controller to visit different states. Write P, H, K for the limits and ξ = A + B K. All H_n and H lie in [r,Hmax]. The update for P has derivative A² r² / H_n² with respect to P_{n−1}, bounded by ρ₀². Thus P_n is uniformly bounded and converges geometrically. Differentiating the recursion once gives a bounded forcing term and the same contraction multiplying the previous derivative. Hence all K_n are uniformly Lipschitz and converge to K in C¹, with |K_n − K| ≤ C qⁿ for some q < 1. For the derivative convergence, subtract the limiting derivative recursion and sum the geometrically decaying forcing errors.

For each n including ∞ let I_n be the range of K_n on the rectangle. Enlarge it at each end by half its length. Our common stability assumption is |A + B k| ≤ ρ < 1 for every θ and every k in each enlarged interval. This holds on small enough rectangles since |A + B K_n| = |A| r/H_n ≤ ρ₀ and the Lipschitz constants are uniform.

At a decision, use (K_j,H_j) = (K_{T−t},H_{T−t}) for the finite rule and (K,H) for the version with no clock. Tilt the actual posterior by H_j / E_t H_j, where E_t conditions on the history through x_t. Let μ and d² be the mean and variance of K_j under this tilt. Then, setting y = x_t²,

    E_t[H_j (k x_t − K_j x_t)²] = (E_t H_j) y [(k−μ)² + d²].      (2)

The tilt is required by the exact quadratic cost. In the clock-free version this uses the steady Riccati equation. Its difference from the finite comparison will be bounded explicitly.

## What a row can teach

Use the regularized design Q = I + Σ_{i<t} (x_i,a_i)ᵀ(x_i,a_i). Write

    u = 1 + Σ x_i²,     m = Σ x_i a_i / u,
    s = 1 + Σ a_i² − u m²,     det Q = u s,     w = y u / (u+y).

Both u and s are at least 1. Profiling out the coefficient A leaves precision s for B in the quadratic design. The actual posterior can be truncated or non-Gaussian. We use s as a design statistic, with the unit ridge a choice of reference scale. It can be read from the likelihood curvature, which is Q − I. On observing the row (x,kx), elementary elimination gives exactly

    u₊ = u+y,           s₊ = s+δ,          δ = w (k−m)².             (3)

Among gains at x ≠ 0, m alone adds no precision in this direction. The action error in (2) is measured from μ, whereas learning in (3) is measured from m. Their difference matters.

## A continuation value and its settled action

Let h = T−1−t. Freeze c₀ = s d² at this decision. Approximate the remaining excess, in units of E_t H_j, by

    V_h(p,F) = ∫₀ʰ c₀ / (p+τ F) dτ.

The value uses the observed gain variance d² at precision s. It extrapolates this variance inversely with precision, uses one unit of future state energy per turn, and freezes the future rate F of precision increase. For a fixed F, minimize over gains k

    y(k−μ)² + V_h(s+w(k−m)²,F).                                     (4)

The marginal value of one additional unit of precision is −∂ₚV_h(p,F) = c₀ h / [p(p+h F)]. It weighs future control error in this direction. Settle the rate by requiring F = (k−m)² at the minimizer. This uses the proposed gain's distance from the present regression line at unit state energy. It freezes the line while pricing the next observation. In particular, repeated use of the same gain would move m, and need not keep supplying this rate. No forecast accuracy of that kind will be assumed. The posterior, the line and the value are recomputed on each real observation.

The equivalent **single action objective** for finite h is

    minimize   y(k−μ)² − w d² log(1 + h(k−m)² / (s+w(k−m)²)).         (5)

For the **clock-free rule** use the steady tilt and minimize

    y(k−μ)² + w d² log(1 + s / [w(k−m)²]).                            (6)

At x = 0 both rules choose a = 0 and we set k = μ. At d = 0 take k = μ. In (6) the logarithmic term is infinite at k = m if x ≠ 0 and d > 0. Formula (6) is the limit of (5) after adding a term independent of k. In (4) the analogous limit uses V_h(s+δ,F) − V_h(s,F), which tends to −(c₀/F) log(1+δ/s) for F > 0.

Here is the derivation and a global optimality check. For y > 0, pick the side of m toward μ, using the positive side on a tie. Write b = |k−m|, D = |μ−m|. This side minimizes immediate cost at a fixed b. For fixed F the derivative of (4) in b, divided by 2y, is

    b − D − b α_F(b),     α_F(b) = (w/y) s d² h / [(s+w b²)(s+w b²+h F)].

The coefficient decreases with b when h d² > 0. For D > 0, compare it to 1−D/b, increasing from 0 to 1 on [D,∞). The derivative changes from negative to positive at the unique crossing, including the endpoint when the coefficient vanishes. For D = 0 choose zero if α_F(0) ≤ 1 and otherwise solve α_F(b) = 1. This gives a global minimum in every case.

The same crossing argument applies after replacing F by b² **in the derivative**. It proves existence and uniqueness of the settled magnitude and, by the previous argument, global optimality for its frozen F. Differentiating (5) gives this same derivative. Consequently (5) is an integrated form of the settled derivative. Substituting F = b² into (4) before differentiation would give a different policy. With δ = w b² the resulting equations are

    e = |k−μ| = b−D = α b,      0 ≤ α ≤ 1,
    α = (w/y) s d² h / [(s+δ)(s+δ+h b²)].                             (7)

For (6) replace h/(s+δ+h b²) by 1/b². The same global argument works on b > 0 for d > 0. These roots, with the tie choice above, are measurable functions of the history. In particular, at μ = m the finite rule moves away precisely if (w/y) h d² > s.

This is a chosen approximation to control value and a self-consistency condition. Equations (5) and (6) are current action scores. We have not identified the exact Bellman value or a single fixed function of the next posterior alone whose Bellman backup equals them. Neither rule prescribes an action variance, a phase, a random perturbation or a target power of time.

## A bound along the actual trajectory

First (7) implies

    e² ≤ α b² ≤ (w/y) s d²/(s+δ) ≤ d².                                (8)

Since d is at most half the length of I_j, all played gains satisfy the common stability assumption and |k| ≤ M for a fixed M. Thus every fixed moment of x_t stays bounded uniformly, by |x_{t+1}| ≤ ρ |x_t| + |Z_{t+1}|. Also |m| ≤ M and s ≤ max(1,M²) u.

We need only an upper bound on posterior uncertainty,

    d² ≤ C/s,                 Var_t(A + m B) ≤ C/u.                     (9)

Here and below Var_t without a tilt refers to the actual posterior. To see (9), hold the observations fixed. The likelihood is the Gaussian regression likelihood even for feedback data. Compare the posterior to density g proportional on the rectangle to f(θ) exp(−(θ−z)ᵀ Q (θ−z)/2), using the observed regression linear term Qz. The actual density and its H_j tilt have uniformly bounded density ratios to g since the added ridge, π/f and H_j are bounded above and away from zero on this set. For θ̄ the g-mean, integrate div((θ−θ̄)g). The outward flux on each face is nonnegative. Concavity gives (θ−θ̄)·(∇log f(θ)−∇log f(θ̄)) ≤ 0 in the interior. Hence

    E_g[(θ−θ̄)ᵀ Q (θ−θ̄)] ≤ 2.

The boundary calculation also works when f vanishes on a face, by writing g ∇log f using ∇f in the interior. Test each variance against the constant at θ̄ and use the bounded density ratios. Now tr Q⁻¹ = 1/u + (1+m²)/s ≤ C/s and (1,m) Q⁻¹ (1,m)ᵀ = 1/u. Uniform Lipschitz continuity of K_j gives (9).

On turns with y > 0, h > 0 and d > 0, (7) gives the exact identity

    d² = α (y/w)(1+δ/s)[ b² + (s+δ)/h ].                               (10)

Omit the last summand for the clock-free rule. The inequality obtained by bounding α ≤ 1 holds also when d = 0. On a row with y ≤ u and δ ≤ s,

    y d² ≤ 8 δ + 8 y s/h.

For the finite rule, when s > √h use (9) instead to pay at most C y/√h. When s ≤ √h the second term above is at most 8 y/√h. For either rule, over any prefix of length N ≤ T we can also pay C y/√N wherever s > √N. The remaining δ terms add to at most 2√N before their factor 8. Indeed, up through the last such row, s₊ ≤ 2√N and s only increases. The √N split is solely in the proof.

Two kinds of exceptional rows are cheap, deterministically.

* If y > u, the sum of y over all such rows is at most twice the largest y in the prefix. All earlier y together are smaller than the last such y. Charge d² ≤ C.
* If δ > s, each such row more than doubles s. The sum of 1/s² at these rows is at most 4/3. By (9) and Cauchy–Schwarz their total y d² is bounded by C √(Σ y²).

The last finite turn has h = 0 and costs at most C y in this bound. Thus, using the bounded second and fourth state moments and Σ_{t<N,h>0} 1/√h ≤ 2√N, for every prefix

    E Σ_{t<N} y_t d_t² ≤ C√N,
    E Σ_{t<N} (a_t−K_{j(t)} x_t)² ≤ C√N.                              (11)

The second inequality follows from (2) and (8). The same bound holds with K_{j(t)} replaced by the steady K, or by the finite K_{T−t}, since Σ q^{2(T−t)} E x_t² is bounded. This proves the upper comparison with the told agent. No lower bound on a realized posterior covariance or on an individual design increment was used.

## A lower bound for every adaptive policy

Here the policy need not be stable. For a finite-cost policy set J = E Σ_{t<T} (a_t−K x_t)². Writing the dynamics as (A+B K_{T−t}) x_t + B(a_t−K_{T−t}x_t) + Z_{t+1}, the stable first coefficient and (1) imply sup_{t≤T} E x_t² ≤ C(1+R_T), by summing the geometric convolution in L². Therefore J ≤ C(1+R_T) by geometric convergence of K_n.

Use the direction v = (−K,1). In this direction the told row (x,Kx) has zero signal. The steady identities

    P = r K² + (1+P) ξ²,       r K + (1+P) B ξ = 0

give D_v P = 0 and D_v K = −(1+P) ξ/H by differentiation. The latter is nonzero wherever A ≠ 0. Choose a smooth signed function ψ with compact support inside the rectangle, with ψ D_v K ≥ 0 and positive on a set of positive prior mass. For the history through time t set

    S_t = div(π ψ v)/π + ψ Σ_{i<t} Z_{i+1}(a_i−K x_i).

The first term depends only on θ. The second is the directional likelihood score times ψ. Conditional on θ its increments have zero mean and orthogonal squares, giving

    E S_t² ≤ C(1 + E Σ_{i<t}(a_i−K x_i)²).                             (12)

At fixed observed history the actions have no derivative in θ. Independent policy randomization may be held fixed. Integration by parts in the two parameters, with no boundary contribution, gives for any history-measurable estimate a and bounded history function g

    E[g (a−K x_t) S_t] = E[g x_t ψ D_v K].                             (13)

For a finite second moment both sides are integrable by (12) and Cauchy–Schwarz. One may first integrate at fixed observations and then integrate in the observations. With g = sign(x_t), t ≥ 1, the right side is at least a positive constant. Conditional on θ and the preceding history, x_t is a translate of a standard Gaussian, whose mean absolute value is minimized at zero. Taking a = a_t, squaring and summing gives

    T−1 ≤ C J(1+J) ≤ C'(1+R_T)².

For a multiplicative comparison even at short lives, R_T is bounded away from zero uniformly for T ≥ 2. Apply (13) at t = 1 with K replaced by K_{T−1} and the field v replaced throughout by (1,0). Now the likelihood part of the score is ψ x₀ Z₁ and has bounded second moment for every policy. On an interior patch with |B| bounded away from zero and of fixed sign,

    ∂_A K_n = −B l_n/H_n − A B r (∂_A l_n)/H_n²

has that same fixed sign up to a minus and magnitude bounded below for every n ≥ 1, since A ∂_A l_n ≥ 0 by recursion. Choose the sign of ψ accordingly. Cauchy–Schwarz in this identity and (1) give R_T ≥ c > 0, as claimed. Combining the two estimates yields R_T ≥ c'√T for every policy and T ≥ 2. At T = 1 the finite rule is Bayes optimal. The stationary rule also chooses zero if x₀ = 0, and otherwise its cost excess is at most C x₀² while the minimum is a positive constant times x₀² by (2) with j = 1.

## Per-turn bounds, including the cost of deliberately moving

The prefix estimate alone would allow intermittent bursts. We give the additional argument that controls individual turns. All expectations in this section are under one of the two rules.

Let V_t = Var_t K and Y_t = Σ_{i<t} x_i². The posterior variance of a fixed quantity is a supermartingale, so (11) gives

    E[Y_t V_t] ≤ Σ_{i<t} E[x_i² V_i] ≤ E Σ_{i<t} (a_i−K x_i)² ≤ C√t.

Uniformly over histories, E[exp(−x_i²) | θ, history through the preceding action] ≤ 1/√3 for i ≥ 1. Iteration and Markov's inequality give P(Y_t < c t) ≤ C exp(−c' t) for suitable positive constants. Since K is bounded, E V_t ≤ C/√t. The same lower tail and the identity

    m−K = [Σ_{i<t} x_i(a_i−K x_i) − K] / u

give E(m−K)² ≤ C/√t by Cauchy–Schwarz and (11). Also E s ≤ C√t, because s is the minimum of 1+k²+Σ_{i<t}(a_i−k x_i)² over k, and we can test k = K.

Put U = (K,ξ) and W_t = tr Cov_t U. Since ξ = A + m B + (K−m) B, (9) gives E W_t ≤ C/√t. For the state-weighted version test the posterior squared error at time t against yesterday's estimate E_{t−1} U. Given θ and the preceding history the conditional second moment of x_t is at most ρ² x_{t−1}² + 1. Consequently

    E[x_t² W_t] ≤ ρ² E[x_{t−1}² W_{t−1}] + E W_{t−1} ≤ C/√t,

where the last estimate follows by iterating the first inequality.

Every K_n is uniformly Lipschitz as a function of U on its image, including when the rectangle contains A = 0. For completeness, the steady equations give

    ξ B = −r K (1−ξ²)/(1+r K²),      |A| ≤ C |ξ|,      |K| ≤ C |A|.

For two parameters θ, θ' this implies |A'| |B−B'| ≤ C |U−U'| by subtracting the products ξ B, ξ' B'. Then A = ξ−BK gives |A−A'| ≤ C |U−U'|. Finally K_n = A times a uniformly bounded, uniformly Lipschitz function of (A,B), directly from the Riccati bounds. Subtract these products to get |K_n−K'_n| ≤ C |U−U'|. Applying the variance identity with two independent posterior copies and bounded tilt therefore yields

    E[y_t d_t²] ≤ C E[y_t W_t] ≤ C/√t.

This proves the upper bound on E[y_t e_t²] by (8). It also bounds the finite oracle excess per turn for the finite rule by (2). For the steady rule a separate terminal qualification is necessary, as discussed below.

To show that the rule really does depart from the greedy action, restrict to G_t = {y_t ≤ G} for a sufficiently large fixed G. With a = μ x_t and g = sign(x_t) 1_{G_t}, (13) and (12) show

    E[1_{G_t} y_t d_t²] ≥ c/√t.                                        (14)

Indeed the right side of (13) before restricting is bounded below, and the discarded contribution is at most C E y_t / √G. The score second moment is O(√t) by (11). For a finite rule replace K by K_{T−t} in the test error and the derivative on the right, keeping the same field v and score. Uniform C¹ convergence makes the right side still bounded below for T−t large enough. The conversion to d² uses the bounded tilt in both directions.

On G_t, the factors y/w and 1+δ/s are bounded because u,s ≥ 1 and the gains and m are bounded. Also

    E[1_{G_t} y b²] ≤ C/√t

for the stationary rule and for the finite rule when h ≥ t. To see this use b ≤ e + |μ−m|, (8), E(m−K)² ≤ C/√t, and E(μ−K)² ≤ C/√t + C q^{2(T−t)} by posterior variance and the bounded tilt. Omit the geometric term for the stationary rule. Multiply (10) by 1_{G_t} y, use α b = e, and apply Cauchy–Schwarz. Since E s ≤ C√t and δ is bounded on G_t, this gives

    c/√t ≤ C t^(−1/4) √E[1_{G_t} y e²] + C √t/h.

The last term is absent for the stationary rule, proving the claimed lower bound on every t ≥ 1. For the finite rule choose a fixed L sufficiently large and use h ≥ L t to absorb the last term. This proves the per-turn departure claim, with the late-life restriction dictated by the value of future use.

## How much the trajectory teaches

On G_t the design increment satisfies δ ≥ y e²/(1+G), since b ≥ e and u ≥ 1. The last lower bound therefore gives E δ_t ≥ c/√t on the indicated turns. Conversely, put M_t = E[y_t(m_t−K)²]. The next regression slope m_t is determined before the fresh noise Z_t and lies between m_{t−1} and k_{t−1}. Conditioning on θ and the preceding history, then using convexity of the square, gives

    M_t ≤ E(m_t−K)² + ρ² M_{t−1} + ρ² E[y_{t−1}(k_{t−1}−K)²].

The first and last terms are O(1/√t) for the stationary rule and for finite turns with h ≥ t, using the per-turn bounds above and geometric convergence. Thus M_t = O(1/√t) there. Since δ_t ≤ 2 y_t [(k_t−K)² + (m_t−K)²], the upper bound matches. Summing the lower bound on the early fraction, using monotonicity afterwards and E s_t ≤ C√t from the prefix argument, proves E s_t is of order √t for all t ≥ 1 in both rules. This is a statement about the design along the realized path, independent of whether a frozen forecast F is accurate.

## Scope of the finite comparison

For the clock-free rule the per-turn estimate is relative to the **steady** told gain. Relative to the actual finite-horizon gain its per-turn upper bound is C/√t + C q^{2(T−t)}. The additional term has bounded sum. In particular a stationary policy can differ by a constant from the told last action even when the plant has become known. The lifetime constant-factor result is unchanged.
