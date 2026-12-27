# When the last key limits the next one

Two by-hand results for one life. Both use one optimization over physically reachable keys on every turn. Neither samples a possible world. The comparator is the best adaptive policy subject to the same physical restrictions.

* **A reversible wheel in the plane.** The policy values the next reading exactly under the assumption that this is the last reading it can use. It can take another reading when the next turn arrives. Its Bayes regret is at most **3 times optimal**.
* **Any body that can stop, hold its key and move freely from rest.** The policy uses a proved upper bound on remaining loss, a Bellman supersolution. Its Bayes regret is at most **5 times optimal** in any dimension d ≥ 2. If motion is locked to one line until the body stops, the factor improves to **4**.

The wheel permits the fresh perpendicular key used in the first proof. The locked body blocks every new line while moving. These are distinct arguments and distinct control rules.

## Setting and timing

The unknown θ has law N(0,cI) in d ≥ 2 dimensions, with c > 0. There are N ≥ 1 turns. The state x starts at 0. On each turn choose y in R(x), move to y, and receive the single reading

    r = θ · y + ε,       ε independent N(0,v),       v > 0.

The payoff is r − ‖y‖²/2. Equivalently, only the noisy payoff need be shown. There is no separate noiseless reading. The decision precedes this reading, which is available for the following decision. The previous key restricts movement, with no additional observation delay.

Assume the known relation y ∈ R(x) has closed graph, R(0) is all of Euclidean space, and 0 and x belong to R(x) for every x. Key lengths need not be bounded. A policy told θ can play θ forever. Write

    Z(π) = E ∑ₜ ‖yₜ − θ‖²,       Z⋆ = inf over all admissible policies of Z(π).

This is twice regret to the informed policy in expected payoff. The infimum allows randomized policies using the whole history, with randomization independent of the world and future observation noise.

Before the act, let m,C be the posterior mean and covariance, n the number of remaining turns including this one, and h = n−1. For a proposed y let

    b = Cy / √(v + yᵀCy),      D = ‖b‖²,      ℓ = ‖y − m‖².
    C⁺ = C − bbᵀ,              m⁺ = m + bU,    U ∼ N(0,1).

This is the conditional law of the Gaussian update. In use U is the standardized innovation of the actual reading. Conditional expected loss is tr C + ℓ. Define M = ‖m‖² + tr C, the conditional mean of ‖θ‖². Then E M⁺ = M. Throughout, an expectation in the score for a proposed key is conditional on the current history and that key.

At time t, after t readings,

    Cₜ⁻¹ = I/c + ∑_{i<t} yᵢyᵢᵀ/v,       mₜ = Cₜ ∑_{i<t} yᵢrᵢ/v.

The adaptive choice of the rows leaves these formulas valid. Conditional on the history and policy randomness, the likelihood factors for the readings are the ordinary Gaussian factors. In particular, Cₜ equals cI on the orthogonal complement of the rows so far, and mₜ belongs to their span.

## A scalar calculation and two lower bounds

For a variance λ > 0 and n ≥ 0 define

    fₙ(λ) = min_{A≥0} [ A + n/(1/λ + A/v) ],
    gₙ(λ) = nλ − fₙ(λ) = (√(nλ) − √(v/λ))₊²,      B = f_N(c).

Differentiating in A gives the minimizer A = (√(nv) − v/λ)₊. Here a₊ means max(a,0). Both fₙ and gₙ increase by between 0 and λ per added turn. Indeed, each affine function defining f has slope between 0 and λ. Equivalently, gₙ(λ) is the maximum of nλ²s²/(v+λs²) − s² over real s.

**Rank.** Every policy has Z ≥ E ∑ₜ tr Cₜ ≥ c ∑_{t=0}^{N−1} (d−t)₊. For N ≥ d this gives J = d(d+1)c/2. For N < d it gives at least Ndc/2.

**Energy perpendicular to the final mean.** Let k = d−1 and choose k orthonormal directions perpendicular to m_N, measurably from the final history. When m_N = 0 any fixed k directions suffice. Let P be their orthogonal projector, and put

    A = E ∑ₜ ‖Pyₜ‖²,          W = N E tr(P C_N).

Conditioning all losses on the final record gives Z ≥ A + W, because Pm_N = 0. In a chosen unit direction e, Cauchy–Schwarz gives

    eᵀ C_N e ≥ 1/(eᵀ C_N⁻¹ e) = 1/(1/c + ∑ₜ(e · yₜ)²/v).

Convexity of the reciprocal, first over the k directions and then over histories, gives W ≥ Nk²v/(A + kv/c). Consequently for every 0 < η ≤ 1,

    kB ≤ ηA + Nk²v/(ηA + kv/c) ≤ ηA + W/η ≤ ηZ + (1/η − η)W.       (1)

The first inequality substitutes ηA/k in the minimum defining B. In particular Z ≥ kB. Infinite-loss policies already satisfy the required lower bounds, so we may assume finite A.

We will combine (1) with a little more than the rank bound. For N ≥ d,

    Z ≥ J + ((N−d)/N) W.                                           (2)

Use the rank bound for the first d losses. For each remaining turn, tr Cₜ ≥ tr C_N ≥ tr(P C_N) pathwise. No independence of P from the earlier rows is needed.

## 1. A reversible wheel

Work in two dimensions. The wheel can roll in either direction along its current line. From a nonzero x, the line of the next nonzero y may turn through any signed angle in [−45°,90°], measured modulo 180° with counterclockwise positive. Stopping is always allowed and clears the heading. Thus both signs of every line in a 45° open sector are forbidden. This restriction is on the body itself.

Let p(x,m) = dist²(m,R(x)). A nearest point a to m in R(x) has the property m ∈ R(a). Indeed, if m is forbidden, its line differs from the nearer boundary by at most 22.5°. The Euclidean projection onto that boundary line is a nearest point and the correction to m lies in the allowed turning interval. The cases m = 0 and x = 0 are immediate.

If no further readings can be used, the **exact** expected loss for n ≥ 1 is n tr C + p(x,m). Any first move pays at least p in squared distance to m. One nearest move attains this, then m is reachable and can be held. With zero turns the value is zero.

### The one-reading rule

Choose any global maximizer over y ∈ R(x) of

    Sₙ(y) = hD − ℓ − 1_{h>0} E p(y,m⁺).                           (3)

This is the exact first decision if the reading produced by y can be used and all later readings must be ignored. The current loss plus the expected optimal frozen loss after y equals n tr C − Sₙ(y). In the actual policy the agent uses every reading and solves (3) again at the next turn.

Write Lₜ = p(xₜ,mₜ) for t < N, and L_N = 0. The initial L₀ is zero. At the chosen yₜ define Gₜ = Sₙ(yₜ) + Lₜ. Since tr C⁺ = tr C − D, summing the conditional losses and cancelling successive L terms gives

    Z = 2Nc − E ∑ₜ Gₜ.                                             (4)

Every Gₜ is nonnegative. For the nearest move a, p(a,m⁺) ≤ ‖m⁺−m‖² since m ∈ R(a). Its conditional expectation is at most D(a). If h ≥ 1 the term hD pays for this. At h = 0 there is no future term. Thus the comparison with a gives Sₙ(yₜ) ≥ −Lₜ.

### What the first two decisions guarantee

At t = 0, any line is feasible and m = 0. The updated mean lies on the proposed line, so p(y,m⁺) = 0. Maximizing in its length gives G₀ = g_{N−1}(c).

At t = 1, if this turn exists, take e perpendicular to the first row x, or any unit e if that row was zero. A comparison key y = se is feasible, Ce = ce and m is perpendicular to e. Thus ℓ = s² + ‖m‖² and m⁺ = m + u e with u conditionally centered Gaussian. For s = 0 the next state is free and p = 0. Otherwise, let q = ‖m‖. If q = 0 the new mean lies on the chosen line. For q > 0, one sign of u always gives an allowed line. On the other sign the new mean is forbidden only when 0 < |u| < q. The two boundary distances then give

    p(se,m⁺) = min{ u², (q−|u|)²/2 } ≤ (√2−1)² q².

To see the geometry, take the chosen line horizontal and m = (0,q), using the orientation of the horizontal axis that puts m above it. The forbidden wedge is between the vertical and the line of slope −1. The largest minimum occurs where the two displayed squares agree. By symmetry E p(se,m⁺) ≤ (√2−1)² q²/2 ≤ q²/10.

Choose s maximizing hD − s² in this comparison. Since E ‖m₁‖² = 2c − E tr C₁ ≤ c, we obtain

    E G₁ ≥ g_{N−2}(c) − 11c/10.

The comparison is valid also at h = 0, where the future cost vanishes. Combining with (4) and the increment bound for g gives, for N ≥ 2,

    Z(wheel) ≤ min{ 2Nc, 2B + 41c/10 }.                            (5)

### Ratio and short lives

For N = 1 the rule is optimal. For 2 ≤ N ≤ 4, the rank bound 3c and (5) give a factor at most 8/3. For N ≥ 5, apply (1) and (2) to an arbitrary comparator of loss Z. Here k = 1, J = 3c, and (N−2)/N ≥ 3/5. With η = 49/60,

    2B + 41c/10
      ≤ (2η + 41/30) Z + [2(1/η − η) − (41/30)(3/5)] W
      ≤ 3Z.

The coefficient of W is negative. Taking the infimum proves **Z(wheel) ≤ 3Z⋆**. The number η occurs only in the proof.

### The steering constraint binds on the rule's own histories

Set N = 3, c = 1 and 0 < v < 1. The first query x has squared length √(2v)−v. The posterior variance on its line is λ = √(v/2). At the second decision m lies along x. For every collinear y, D ≤ λ²‖y‖²/v = ‖y‖²/2, so its score is at most ‖m‖² by completing the square. A perpendicular comparison has score at least g₁(1) − 11‖m‖²/10, positive and bounded away from zero for m close to zero.

There is positive probability of a sufficiently small nonzero m. On this event the rule chooses a noncollinear y. The vector Cy is then nonparallel to m. As U ranges over the real line, m + bU sweeps all line directions except the line of b, and a nonempty interval of U places that mean inside the forbidden sector from y. This has positive conditional probability. On those histories the best final move differs from the posterior mean.

## 2. Any body with free motion from rest

Here d ≥ 2 and the general assumptions in the setting suffice. Even R(x) = span(x) for every nonzero x is allowed. Reading a new direction on that body requires first spending a whole turn at rest.

### The continuation bound and the control

Write λᵢ for the eigenvalues of C. With M = ‖m‖² + tr C, define

    wₙ(λ,M) = min{ nλ, fₙ(λ) + 2M },
    Wₙ(m,C) = ∑ᵢ wₙ(λᵢ,M)
             = n tr C − ∑ᵢ [gₙ(λᵢ) − 2M]₊.

The unsubscripted W in the lower bounds was a comparator's terminal variance. Wₙ here is a function of the current posterior. W₀ = 0. Set V₀ = 0 and for n ≥ 1 use

    Vₙ(0,m,C) = Wₙ(m,C),
    Vₙ(x,m,C) = min{ n(tr C + dist²(m,R(x))), M + W_{n−1}(m,C) }   for x ≠ 0.

The first expression inside the minimum bounds the loss of holding a nearest reachable key. The second charges for stopping and returning to free movement. The term 2M in wₙ covers a query and the possible need to stop after it. The proof below accounts for both turns. This is a conservative continuation bound. The exact value of a single reading need not include either charge.

At every turn choose a global minimizer over all y ∈ R(x) of

    tr C + ‖y−m‖² + E V_{n−1}(y,m⁺,C⁺).                          (6)

The eigenvectors used below are comparisons in the proof. The optimizer in (6) can choose any feasible vector. No list of probes or durations is supplied to it.

### Bellman inequality

We show that the minimum in (6) is at most Vₙ at every state. Iterating conditional expectations then bounds total expected loss by the initial V_N.

Two facts will be used repeatedly. For fixed λ, wₙ is concave in M, being the minimum of two affine functions. At fixed λ and M its increment in n is between 0 and λ, since both terms in its minimum have that property. Hence

    Wₙ ≤ n tr C,          Wₙ ≤ W_{n−1} + tr C ≤ W_{n−1} + M.

Thus both upper bounds used at x ≠ 0 apply at x = 0 as well.

**Holding.** Let a be nearest to m in R(x). Since a ∈ R(a), the continuation at a is bounded by h(tr C⁺ + ‖m⁺−a‖²). Its expectation is h(tr C + ‖m−a‖²), since the drop D in trace equals the expected squared change of mean. Adding the current loss gives n(tr C + dist²(m,R(x))).

**Stopping.** The key 0 costs M, changes no posterior quantity, and leaves the body free. Its score in (6) is M + W_{n−1}. Together these comparisons prove the inequality at every nonzero x.

**Free movement.** If Wₙ = n tr C, the holding argument with a = m suffices. Otherwise choose any eigenvalue λ with gₙ(λ) > 2M and a corresponding unit eigenvector e. Since gₙ(λ) ≤ nλ and λ ≤ M, necessarily n ≥ 3. Let

    A = √(nv) − v/λ > 0,      s = ±√A e,      m · s ≥ 0.

This is a feasible key at rest. Its current expected loss is at most M + A. The update replaces λ by λ′ = 1/(1/λ + A/v) = √(v/n), leaving the other eigenvalues unchanged. The previous contribution of this direction to Wₙ was

    wₙ(λ,M) = fₙ(λ) + 2M = A + nλ′ + 2M.

Its contribution to W_{n−2}(m⁺,C⁺) is at most (n−2)λ′. For every unchanged eigenvalue μ, concavity, E M⁺ = M and monotonicity in n give

    E w_{n−2}(μ,M⁺) ≤ w_{n−2}(μ,M) ≤ wₙ(μ,M).

Consequently E W_{n−2}(m⁺,C⁺) ≤ Wₙ(m,C) − A − 2M. From the next state the continuation V_{n−1} is at most M⁺ + W_{n−2}. The comparison key s therefore scores at most

    M + A + E M⁺ + E W_{n−2}(m⁺,C⁺) ≤ Wₙ(m,C).

This proves the Bellman inequality in all cases, including n = 1 and 2, where a direction with gₙ(λ) > 2M cannot occur. It also explains the two costs M. The proof allows the controller to use the next turn for stopping, even if another move would be better.

### Ratio and short lives

At the initial free state the policy satisfies

    Z(free-rest rule) ≤ d min{ Nc, B + 2dc }.

For N < d the rank bound gives a factor at most 2, with equality of rule and optimum for N = 1. For N ≥ d the bounds Z⋆ ≥ (d−1)B and Z⋆ ≥ d(d+1)c/2 give

    Z(free-rest rule) / Z⋆ ≤ d/(d−1) + 4d/(d+1) ≤ 5.

The last inequality holds for every integer d ≥ 2.

**Locked line.** Suppose R(x) = span(x) whenever x ≠ 0. Among the first t keys, the number of nonzero stretches separated by a stop is at most ⌈t/2⌉. Each such stretch spans at most one direction. Thus every policy has

    Z ≥ c ∑_{t=0}^{N−1} (d−⌈t/2⌉)₊.

For N ≥ 2d−1 this is d²c. For shorter lives the average of the initial segment is at least the average of the first 2d−1 terms, which is d²/(2d−1) > d/2. The ratio is therefore below 2 for N < 2d−1 and at most 2 + d/(d−1) ≤ **4** otherwise.

## Evaluation and scope

The only random variable integrated in either control is a scalar standard normal. For the wheel, the loss of projecting an affine function of U onto the permitted lines is piecewise quadratic. For the locked line, the covariance after a proposed key is deterministic and M⁺ is quadratic in U. The spectral minima and the distance to a fixed line again give a piecewise quadratic integrand. In both cases one can split at the finitely many boundary or equality roots and integrate by truncated normal moments. More general closed reachable sets may require numerical integration.

Global optimizers exist. The squared distance to R(x) is lower semicontinuous jointly in x and m. Along a convergent sequence, nearest points stay bounded because 0 is always feasible, and the closed graph puts every limiting nearest point in the limiting set. At zero the free-state bound Wₙ is no larger than either expression defining Vₙ off zero. Thus Vₙ is lower semicontinuous. The Gaussian updates are continuous in the proposed key and posterior, and Fatou's inequality preserves lower semicontinuity of the expected continuation. Both controls minimize a nonnegative continuation plus a coercive current squared loss, using the equivalent loss formulation of (3).

A measurable tie choice can be made by minimizing on successively smaller closed boxes. For a fixed compact box the constrained minimum, with value infinity if infeasible, is lower semicontinuous by compactness and closed graph. The global minimum is the countable infimum over boxes [−j,j]ᵈ. Take the first box attaining it and repeatedly take the first closed dyadic subbox still attaining it. The nested boxes shrink to a measurable minimizing key.

These are hand proofs for a known reachable set, direct observations of the reached key, isotropic Gaussian initial uncertainty and exact global action optimization. They give no computational guarantee for arbitrary closed sets, local ascent, unknown movement laws, or a restriction on how fast the body can stop. The optimality comparison concerns total Bayes regret. It does not assert exact optimality of either policy in the full problem with all future readings.
