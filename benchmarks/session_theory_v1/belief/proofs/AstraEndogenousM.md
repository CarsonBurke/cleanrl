# What greedy feedback teaches as it moves

A Gaussian regression tangent admits an exact short-horizon test. In the finer row limit the threshold has a closed form. A centered belief can optimally start probing even when the calculation with zero ordinary teaching says to stop. The change in the purchase threshold comes from what the first probe enables the later decisions to teach.

## Scope and conventions

On each turn observe x, choose u, then observe y = Ax + Bu + Z, with fresh independent standard normal Z. The prior on (A,B) is proper Gaussian. The tangent loss is H(u−Kx)², H a positive constant, with K = k₀+aA+bB affine. Divide all costs by H. This is the frozen-curvature, linearized gain loss. It is a distinct control problem from the exact Riccati loss.

The one-write formulas and telescoping identities allow predictable x, including x_next = y. For the thresholds and numerical bounds take x_i² = w_i to be prescribed strictly positive energies, W = Σ w_i. Signs of x_i may be predictable. This replaces future state energy by a known clock. Zero-energy rows can be probes in their own right, so the finite-grid threshold below excludes them. The control has no amplitude constraint.

## The moving displacement

Write the precision matrix in coordinates t = Λ₁₁, m = Λ₁₂/t, p = Λ₂₂−tm². In the current conditional distribution A+mB and B are independent with variances 1/t and 1/p. Define

    μ = E[K | history],        δ = μ−m,        c = b−am,
    V = Var[K | history] = a²/t+c²/p.

For e = u−mx and D = 1+x²/t+e²/p, one write gives

    t′ = t+x²,       m′ = m+xe/t′,        p′ = p+te²/t′,
    c′ = c−axe/t′,   σ = (a x/t+c e/p)/√D,
    δ′ = δ−xe/t′+σ Z★,                  V′ = V−σ².

Here Z★ = (y−E[y | history,u])/√D is fresh standard normal conditional on the past. These are the Gaussian regression update and the rank-one precision update. Adaptive designs do not invalidate the formulas, since at any fixed history each past design row was known when the observation was drawn.

The conditional cost is (e−δx)²+x²V. For fixed future energies the informational coordinates are therefore (t,p,c,δ) in the general tangent. In the slow tangent K = k₀+λB with λ ≠ 0, c = λ and (t,p,δ) suffice. There is sign symmetry δ ↦ −δ with e ↦ −e. For the real state process x_next = y, the current state and the predictive mean of the next state must also be available. The formulas alone do not justify dropping those variables.

For any policy of finite expected quadratic cost, the exact total expected cost over a finite horizon is

    E[p_end + t_end(δ_end²+V_end)] − p − t(δ²+V).                 (1)

Indeed p′−p+t′(δ−xe/t′)² = tδ²+(e−δx)². The conditional variance of δ′ restores t′σ², and V′ = V−σ². Take conditional expectations, then sum.

## Why p and even (p,t) fail

In the slow tangent set d = u/x−m, z = w/(t+w), η = t w/(t+w). Then

    p′ = p+ηd²,        ΔV = V−V′ = η λ² d²/[p(p+ηd²)],
    δ′ = δ−z d+σ Z★,   σ² = ΔV.

Greedy chooses d = δ. Hence Δp_greedy = ηδ². The greedy displacement evolves by a deterministic contraction and a shock whose variance is the gain variance just removed.

With two rows w and R, the last action is greedy and the exact total cost is

    w λ²/p + min_d [w(d−δ)² + Rλ²/(p+ηd²)].                        (2)

At δ = 0, the optimal new precision is max(p, |λ|√(Rη/w)). If the maximum equals p, the value is (w+R)λ²/p. At the same p,t with δ ≠ 0, taking d = δ gives a strictly smaller cost. Indeed the derivative at d = δ has sign opposite δ, so an outward adjustment strictly improves even on the greedy first gain. Taking w = R = t = p = |λ| = 1 gives value 2 when centered and at most 5/3 when δ = 1. The posterior covariance and both local loss coefficients are identical. Changing t at δ = 0 can also change the threshold in (2).

## Exact finite-horizon test in the slow tangent

Let R_i = Σ_{j>i} w_j and t_i = t_initial + Σ_{j<i} w_j. The expected savings G against holding the initial mean gain fixed satisfy, for every policy,

    G = E Σ_i [ R_i ΔV_i − w_i(d_i−δ_i)² ].                       (3)

This follows by telescoping Σ_i w_i(V_initial−V_i). The formula charges no variance reduction to the turn that produced it.

Set L = λ²/p_initial². Then ΔV_i ≤ η_i L d_i² on every path. Starting at C_end = 0 go backward, with t = t_i, w = w_i, z = w/(t+w), η = tw/(t+w), R = R_i, C′ = C_{i+1}. Define

    D_i = w − z² C′ − η L(R+C′),
    C_i = C′ − w + (w−z C′)²/D_i        when D_i > 0.            (4)

If all D_i > 0, optimal savings are bounded by C_initial δ_initial². To prove this, the future bound C′ E[δ′²] gives the following upper bound for the current decision and its entire suffix

    (C′−w)δ² + 2(w−zC′)dδ − D_i d².

Maximizing this quadratic gives (4). The C_i are nonnegative by using d = δ in the maximization. Thus when δ_initial = 0, holding the gain fixed is optimal at every positive pivot. A first pivot D_initial = 0 with all later pivots positive gives the same conclusion at δ_initial = 0.

This bound is sharp as δ_initial tends to zero whenever all pivots are positive. Use the feedback d_i = g_i δ_i, g_i = (w_i−z_i C_{i+1})/D_i. For initial displacement ε, induction in the exact update gives p_i → p_initial and the scaled displacement δ_i/ε tends to that of the linear recursion with σ_i replaced by λ√η_i d_i/p_initial, absorbing the predictable sign of x_i into the innovation. The convergence holds in every fixed finite moment, since |σ_i| ≤ √(η_i L)|d_i| and a finite product of constants times (1+|Z★|) dominates the scaled displacements. Equation (3) divided by ε² therefore tends to C_initial. In particular

    J★ = W λ²/p_initial − C_initial δ_initial² + o(δ_initial²).    (5)

At a centered start this yields a necessary and sufficient test, including the case where a suffix pivot fails. With at least two rows there is a unique first threshold L★. It is the L at which the initial pivot vanishes with all later pivots strictly positive. No purchase is optimal precisely for L ≤ L★.

Here are details of the threshold argument. Write U = t_initial+W. On its positive-pivot interval each C_i is continuous and nondecreasing in L. In the quadratic maximization the coefficient multiplying C′ is (δ−z d)²+η L d², nonnegative, and the direct L term also increases. A last row has C = 0 throughout. The penultimate pivot decreases from w and crosses zero at a finite L. Every earlier pivot decreases from w and crosses zero before its suffix coefficient diverges. To verify that divergence at each crossing, the numerator w−z C′ could vanish simultaneously only if C′ = t+w and L = 1/U. At L = 1/U every C_i < t_i and every pivot is positive. Indeed, writing a₀ = t/(t+w), r₀ = C′/(t+w), y₀ = L(R+C′), one has

    D_i/w = a₀(1−y₀)+z(1−r₀),
    1−C_i/t = (1−r₀)(1−y₀)/(D_i/w).

Induct backward from the last row. This proves the divergence claim and strict ordering of the roots.

For L > L★ choose L′ between L★ and the smaller of L and the next suffix threshold, taking an absent threshold to be infinite. Use d_initial = ε and all later linear controls g_i computed at L′. As ε tends to zero, savings divided by ε² tend to a number at least −D_initial(L′)>0. To see the comparison, at each later row the scaled savings coefficient of a fixed gain g satisfies

    C_eff = −w(g−1)² + (1−zg)² C′_eff + η L g²(R+C′_eff).

It is increasing in L and in C′_eff when C′_eff ≥ 0, and at L′ all suffix coefficients are nonnegative. The first probe then has coefficient −w+z² C′_eff+η L(R+C′_eff). The same finite-moment argument as for (5) proves convergence. This establishes a strict improvement by an actual policy. The test takes a single backward pass, stopping on the first nonpositive pivot, with equality at the initial pivot interpreted as above.

## When the energy clock may be subdivided arbitrarily

Allow any finite partition of total row energy W. Put t₀ = t_initial, U = t₀+W. The centered no-purchase threshold becomes

    p_crit² = λ² s,       s = U(1−exp(−s/t₀)),       0 < s < U.   (6)

Equivalently s = U + t₀ LambertW₀(−(U/t₀) exp(−U/t₀)). The nonzero root is unique by strict concavity. The optimal cost is W λ²/p at δ = 0 exactly when p² ≥ p_crit². This statement characterizes when to start probing. It does not determine a complete purchase amount below that point.

The proof uses the finite recursion. Its small-step equation on the positive-denominator branch is

    C′(t) = 1 − (1−C(t)/t)²/[1−L(U−t+C(t))],      C(U) = 0.

Writing h = t−C, separation gives

    1/t = (1−LU)/h + L[1+log(U/h)].

For LU ≤ 1 the branch extends throughout t > 0. For LU > 1 the denominator first vanishes going backwards at h★ = U−1/L and 1/t★ = L log(U/h★). The condition t★ = t₀ is (6), with s = 1/L. For positive s < U, log(U/(U−s))/s increases from 1/U to infinity, giving the stated side of the threshold.

When L < 1/s the branch on [t₀,U] has denominator bounded strictly above zero. The finite update is C_i = C′ + w[−1+(1−C′/(t+w))²/(D_i/w)]. On a compact neighborhood of this branch its right-hand increment divided by w is uniformly Lipschitz in C′ and differs from the backward differential equation by O(w). Taylor expansion on the branch therefore gives a local error O(w²). The global error is O(max_i w_i) by iterating the bound e_i ≤ (1+c w_i)e_{i+1}+c w_i², which also keeps the update in that neighborhood for sufficiently fine grids. Fine partitions have all positive pivots. Every coarser policy can be run on a refinement by holding its chosen gain on each subrow and ignoring intermediate observations. The sum of the subrow observations weighted by x_sub/x_original reproduces the original observation with unit noise variance. Cost is unchanged. Hence no finite partition gives a centered advantage. Equality follows from the closed no-purchase interval on every finite grid.

When L > 1/s, t★ > t₀. Approximate the suffix starting at v > t★ by sufficiently fine steps. Its coefficient approaches C(v), and as v decreases to t★ one has L(U−v+C(v)) → 1 while C(v)/v stays below 1. Prepend a row of width b with 0 < 2b < t★−t₀. In the limit its pivot divided by b is (b/t★)(1−C(t★)/t★)>0. The identity for 1−C_i/t gives the new coefficient t★−b. Prepending one more width b now gives a limiting pivot divided by b of

    [(t★−2b)/(t★−b)](1−LU) < 0.

The signs persist for v sufficiently close and the suffix mesh sufficiently fine. A centered policy may hold d = 0 until these rows. The finite test gives a strict improvement. This proves (6) without exchanging a stochastic control optimum with a differential equation.

Taking t₀/W → 0 gives s/W → 1. Taking t₀/W → ∞ gives s/W → 2 by expanding the exponential at zero. For a fixed finite clock, (6) is sufficient for no purchase. Its converse needs arbitrary subdivision. For example the two-turn threshold (2) excludes the information learned after the final decision.

## Cheap bounds away from the center

The following estimates apply for any prescribed grid in the slow tangent. Write a₀ = |λ|√W, V = λ²/p and D = K−m, distributed as N(δ,V) at the start. A first lower bound is w_first V. If all pivots are positive, (4) also gives W V−C_initial δ². Equation (1) gives another lower bound with P₀ = max(p, |λ|√(t+W))

    J★ ≥ P₀−p + (t+W)λ²/P₀ − t(δ²+V).

A bound useful even for t much larger than W follows from the realized loss c_path = Σ(u−Kx)². Denote the sample regression gain by k̄ = Σxu/W and its residual energy by s₀ = Σ(u−k̄x)². Then

    c_path = s₀+W(k̄−K)²,
    p_end−p = s₀+[tW/(t+W)](k̄−m)² ≤ 2c_path+βD²,
    β = 2tW/(2W+t).

The inequality follows by completing the square in k̄−K. Conditioning on the final data gives E c_path ≥ E[Wλ²/p_end]. Thus for b₀ = p+βD²,

    2J★ ≥ E min_{z≥0}[z+a₀²/(b₀+2z)]
         = E [ √2 a₀−b₀/2     when b₀ ≤ √2 a₀,
               a₀²/b₀          otherwise ].

The minimum is at least a₀²/(b₀+a₀). Jensen and restriction to |D| ≤ √((p+a₀)/β) give two simple explicit bounds

    J★ ≥ a₀² / [2(p+a₀+β(δ²+V))],
    J★ ≥ a₀² Pr(|D| ≤ √((p+a₀)/β)) / [4(p+a₀)].

The probability is a difference of standard Gaussian CDF values. These are lower bounds for every adaptive policy.

For an upper bound, use an initial block with at least two rows of total energy w, followed by residual energy R = W−w. Hold the initial mean gain in the block and add action offsets orthogonal to its state vector, of squared norm s₀. With prescribed x choose these directly. If only w_i are prescribed choose offsets proportional to each observed x_i with predetermined coefficients of weighted sum zero. The block precision is P = p+twδ²/(t+w)+s₀. Hold the new posterior mean gain on the remainder. Optimizing the offset energy yields

    B = p+twδ²/(t+w),        s₀ = (|λ|√R−B)₊,
    J★ ≤ wV+s₀+Rλ²/(B+s₀).

One may always hold the initial mean for just one row and then hold the updated mean to obtain the same bound with s₀ = 0. A zero-offset block demonstrates directly the free teaching from displacement. It is ordinary feedback relative to the current estimated gain, and its information relative to the existing regression line is strictly positive when δ ≠ 0.

## A two-turn check on the physical plant

Here x_next = Ax+Bu+Z and the physical one-turn cost is x_next²+r u². Start at x = 0 with exactly two turns, independent Gaussian A of mean a and variance s² and B of mean b and variance v > 0. No frozen loss coefficients or fixed future states are used in this section. Subtracting a told-controller benchmark independent of the chosen policy cannot affect the optimizer.

A first action u gives y = Bu+Z and h = u². Write S = v/(1+vh), ν = E[B | y], L = r+S+ν². The last action is −aν y/L. Integrating the last conditional cost gives the exact total

    J(u) = 1 + r h + (1+s²) E y² + a²(r+S) E[y²/L].              (7)

At b = 0, write y = √(1+vh) Z★ with Z★ standard normal and k = v²h/(1+vh). Then ν² = k Z★² and

    [J(u)−J(0)]/h = r+(1+a²+s²)v − a²v² E[Z★⁴/(r+v+k(Z★²−1))].

Under the probability measure Z★² dP, the mean of Z★² is 3 and the function q ↦ q/(r+v−k+kq) is concave. The expectation in the display is therefore at most 3/(r+v+2k), and tends to 3/(r+v) as h decreases to zero. Thus a nonzero first probe strictly improves the optimum over a zero first action exactly when

    3a²v²/(r+v) > r+(1+a²+s²)v.                                   (8)

The threshold is global, including equality, by the same inequality. A minimizer exists by continuity and coercivity.

For nonzero b put q = b²+v, C = r+q, R = r+v, F = 2v²+4b²v. Gaussian second and fourth moments give

    E y² = 1+qh,       E[y² L] = C(1+qh)+Fh.

Indeed y and ν are jointly normal with means bu,b and covariance vu, and E L = C. By Cauchy and 1/(1+z) ≥ 1−z for z ≥ 0,

    E[y²/L] ≥ (1+qh)²/[C(1+qh)+Fh] ≥ (1+qh)/C − Fh/C².

Use (r+S)(1+qh) ≥ R+r q h and r+S ≤ R in (7) to obtain

    J(u)−J(0) ≥ h [ r+(1+s²)q+a²(rq/C−RF/C²) ].                   (9)

Take r = .05, a = .9, s² = .01, v = 1. At b = 0 condition (8) holds, since 2.43/1.05 > 1.87. At b = 1 the bracket in (9) exceeds .89, so the unique optimal first action is zero. The two priors have identical covariance, x = 0, the same immediate greedy action, and opposite strict decisions about buying information. This example allows the unbounded support of a proper Gaussian prior and uses a finite two-turn horizon. No asymptotic stability assertion is needed.
