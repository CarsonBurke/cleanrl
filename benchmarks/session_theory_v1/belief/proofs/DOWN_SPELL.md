# What one spell of low pay teaches

A held rule, one fully observed stretch and a known clock. Being down costs c each turn against the upright reference, including the turn that exits. The physical comparison ends when the two continuations agree. In the reset example the held rule starts afresh at the same reset law. If the spell changes later learning, the reset still carries a difference in the written memories. The formulas here do not discard that term in a life-value equation.

Three logically separate questions are whether the data expose a pay rate, whether that rate will persist, and how a particular critic represents the resulting sum.

## 1. Identical rows, different fits

Let y be the old one-turn miss, φ the current feature and ψ the expected successor feature under the reference rule, zero at the true end of the comparison. A correction β changes the row by x′β, with x=φ−ψ. Keep the old solution and features fixed for computing all y. Assume a positive scalar precision λ in the stated coefficient units. It includes other rows when their contribution can be represented by this anchored quadratic. A dimensionless multiplier of a design diagonal is **not** λ.

    diff    (λ+Σ x²) β = Σ x y
    td      (λ+Σ φ x) β = Σ φ y

Both equations use current values on all targets. The second need not be positive in general. On n rows with φ=1, x=ε, y=−c, their answers are

    β_diff = −cnε/(λ+nε²),            β_td = −cn/(λ+nε).

With ε=1/m fixed, both approach −cm. Half-size takes λm² and λm rows respectively. A self-link actually observed has ε=0. Inserting an exit probability instead presupposes its forecast.

| Rows at φ=1 | diff | td, re-solved |
|---|---:|---:|
| n self-links, end unseen | 0 | −cn/λ |
| n−1 self-links and one end, x_last=1 | −c/(1+λ) | −cn/(1+λ) |

In the second line the pay-to-go fit with the same penalty gives −cn(n+1)/[2(n+λ)]. As λ goes to zero the three fits report the cost at the last, first and average turn of the same spell. This assumes y=−c also at the end. For any different final miss use it in the sums above. On an unfinished spell the unregularized td equation is inconsistent. The one-pass update with direction φ and curvature φ² instead accumulates −c Σ_{i=1}^n 1/(λ+i) on self-links.

**When a countdown is right.** With φ=k turns remaining and ψ=k−1, x=1. The two fitted coefficients are −cn/(λ+n) and −c Σ k/(λ+Σ k). If the only unknown is the cost per turn and down lasts to the end, a single noiseless row determines −cm at m turns left. With a positive ridge there is still shrinkage. The once-through φ write multiplies parameter error by 1−k/(A+k²) at each row, A the previous curvature. That is why solving the equations and a one-pass fit can differ so much.

## 2. Exactly what reaches an upright query

In a difference fit, hold the old Gram plus ridge A positive definite and add one spell whose n residuals at that old solution are −c. Put

    x̄=Σ x_i/n,   S=A+Σ (x_i−x̄)(x_i−x̄)′,   d=x̄′S⁻¹x̄.

The new Gram is S+n x̄x̄′. Its rank-one inverse formula gives

    Δh(u)=−cn φ(u)′S⁻¹x̄/(1+nd),       share of mean miss removed = nd/(1+nd).

For unequal residuals replace the coefficient change by (A+Σ x_i x_i′)⁻¹ Σ x_i y_i. A re-solved td fit similarly uses (A_td+Σ φ_i x_i′)⁻¹ Σ φ_i y_i when invertible. For the price at equal age use the actual contrast φ(down)−φ(up) in the read, rather than the down feature alone.

If φ(k,s)=k f(s), down is stationary at f_D, and x=f_D, then the fraction of the price written onto an upright state is f_U′A⁻¹f_D/(f_D′A⁻¹f_D). It can equal one, so the down-minus-up gap can remain zero after a perfect fit. A common turns-left column cancels at equal ages. The fitted metric matters, not just raw feature distance.

On linked rows,

    Σ_i x_i = φ_first − ψ_after + Σ_{i=2}^n (φ_i−ψ_i).

With state-only features the middle of the spell contributes only to curvature. For current command features it also contributes any mismatch from the reference action mean. Aged features give x_i=f_i+(k_i−1)(f_i−f_next). The second term can dominate the unit countdown. Even alternating differences with zero net signal add curvature.

**A limiting failure.** With independent chance q of getting up each turn under a held rule, state-only φ=1 and realized x equal to an exit indicator, the completed-spell population diff solution is −c. The td solution is −c/q, the true infinite-clock cost until recovery. Indeed E x²=E x=q. This failure persists with infinite data. The body can be deterministic given the issued action. Dropping that action from the conditional equation reintroduces randomness.

## 3. The child average can undo the clock

A separate effect survives even with the correct action features. Let a fresh uniform command rank U be observed each turn and exit occur exactly when U>1−q. For this example q is known. Define d_0=0 and d_k=Σ_{j=0}^{k−1}(1−q)^j. The true value of one command and the remaining held rule at age k is in the family

    Q_k(U)=−c + β I_stay(U) d_{k−1},          β_true=−c.

The immediate offset is known. For k≥2 the adjusted row on a stay is y=−c and x=d_{k−1}−(1−q)d_{k−2}=1. On an exit and at k=1 the row carries no information about β. This is a test of the fit with an exactly representable law, not a claim that the coefficient needed to be estimated.

Approximate the successor action mean with two independent antithetic pairs, each pair using U and 1−U. At q≤1/2 the estimated exit fraction has variance q(1−2q)/4, since the number exiting within each pair is Bernoulli(2q). On a stay,

    x̂=1+(q̂−q)d_{k−2}.
    β_diff, population = −c / [1+Var(q̂) E_{stay,k≥2} d_{k−2}²].

This follows from E x̂=1 and E x̂²=1+Var(q̂)d_{k−2}² at each such age. The re-solved td population solution remains −c since the testing feature does not contain the integration error. Neither result is the expectation of a finite-sample inverse. With q=1/900, at k=900 the extra term is 89.53, so 1.10% of the coefficient survives. Across fresh 900-turn spells the age weights among stays are proportional to (1−q)^(900−k). The fraction is 2.14%. For q=0 the added variance vanishes altogether.

**A measurement with the very same four commands.** On an independently graded row let e₁,e₂ be residuals formed with the two respective pair means at fixed weights. Then

    ((e₁+e₂)/2)² − e₁e₂ = (e₁−e₂)²/4.

The product estimates the squared error with the true action mean. The right side estimates the added variance of the four-command target. For a supplied direction g in parameter space use the corresponding pairwise residual derivatives instead to measure the excess curvature in that direction. This distinguishes a large constant error from a term that actually penalizes the down-state price. Independence of each pair from the other and the fit being evaluated is essential for this interpretation. A sample matrix of cross-products can be indefinite. The numerical example supplies no estimate of the bias in any saved network.

## 4. How short experience can speak for a long spell

Keep a single, fixed noisy rule. Its observed continuous command rank U is uniform and independent across turns. Let the persistent unknowns be a bounded cost c, learned exactly from the first down pay relative to a known reference, and b uniform on [0,1] independently at birth. In this deterministic body a turn down exits exactly when U>b. Once upright the shortfall vanishes. This is a law of the body under the supplied rule. There is no prescribed test act.

Let l be the largest rank that failed and u the smallest rank that got up, using 0 and 1 if absent. The likelihood is the indicator of l≤b<u, so the posterior is uniform on that interval up to irrelevant endpoints. Repeating a known rank has no effect. On the next down entry with m turns left, or from the same down state with a new remaining clock,

    price = c E[Σ_{j=0}^{m−1} b^j | data] = c/(u−l) Σ_{i=1}^m (u^i−l^i)/i.

There is one factor b for each previous failure required to incur a later turn's loss. Using the posterior mean of b in every factor loses the sharing across time. With no observed exit, c=4 and m=900,

| Largest failed rank l | .9 | .99 | .999 | .9999 |
|---|---:|---:|---:|---:|
| Expected price | 203 | 1,110 | 2,929 | 3,521 |

For u=1 the fraction of cm is at least 1−(m−1)(1−l)/4, by b^j≥1−j(1−b). One failed rank of .9999 establishes over 97% of the long price under this law. It is a rare observation. If the only information is survival for n turns, integrating over the unrecorded ranks gives posterior Beta(n+1,1) on b. The price then equals c(n+1)(H_{n+m}−H_n) for harmonic numbers H_j. For n=10 and 100 the respective prices are 196 and 928.

**What information makes one row enough.** Keep the same dynamics but include the continuous margin U−b in the observed landing. One row now tells b and c exactly, regardless of the rank. Without a common response law, two bodies can agree for every recorded turn, with one recovering on the next down turn and one never recovering. The remaining price differs by c(m−1). One hidden bit can take arbitrarily long to resolve.

**The weakest scale statement in the constant-hazard class.** For any posterior on q=1−b and a fixed known c>0, let Z=min(1,1/(mq)) with Z=1 at q=0. Then

    (1−exp(−1)) E Z ≤ price/(cm) ≤ E Z.

The lower side uses (1−q)^m≤exp(−mq) and the chord on [0,1]. The upper side follows by summing at most m ones or the infinite geometric series. Thus order-m cost requires posterior weight on recovery times of order m or longer. For fixed evidence as m grows, the fraction tends to the posterior mass on q=0 by bounded convergence. A prior atom w at b=1 with a uniform remainder becomes w/[w+(1−w)(1−l)] after failures and vanishes at the first exit. With u<1 and the uniform posterior above, even the infinite-clock price is finite at c log[(1−l)/(1−u)]/(u−l).

All these claims require the same response law on the future visits being priced. If the learner changes its rule, threshold ranks must be transformed using the actual issued commands and the new rule's distribution. Old successes from a different continuation cannot be pooled as identical hazard trials merely because the posture looks alike.

[Finite checks](down_spell_checks.mjs)
