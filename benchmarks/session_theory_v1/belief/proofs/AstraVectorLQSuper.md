# One action value for unknown full state and control matrices

**Hand proof.** Draw Θ = [A B] once, with A of size d by d and B of size d by m. The state is observed, the command is unrestricted, and independent standard Gaussian noise in d dimensions gives

    x′ = Ax + Bu + Z,       cost = |x′|² + r |u|²,       r > 0.

Use the uniform prior on a product box of positive side lengths at most δ ≤ 1. A rotated box in the Frobenius metric works as well. Write p = d+m. Assume throughout the box

    ‖B‖ ≤ β,       Σ_{i≥0} (Aⁱ)ᵀ Aⁱ ≤ H I,       H > 1.                    (1)

Vector norms are Euclidean and matrix norms are operator norms unless specified. Every fixed compact box of Schur-stable A admits such an H. Around each stable matrix, some fixed power has norm at most 1/2 on a sufficiently small neighborhood. Bound the finitely many lower powers there, group the series by that power and take a finite cover. In particular ‖A‖ ≤ α < 1 permits H ≥ 1/(1−α²).

Start at x₀ = 0. For n paid commands put N = n−1. The deterministic policy below has Bayes excess over the informed **finite-horizon** optimum bounded by

    C₀ min(δ² N, √N),                                                   (2)

with C₀ depending only on d, m, r, β and H. There is no rank condition on B, no invertibility condition on A, and no lower bound on δ. This includes shrinking isotropic cubes. The result is an upper bound. Matching lower bounds require a family on which feedback uncertainty actually costs this much.

The actor minimizes one action value. Its action-dependent part uses a box-constrained positive definite quadratic solve, a Riccati matrix power, a symmetric eigendecomposition and at most one monotone scalar root. No posterior integral is required to act. The same proof gives a separate exact greedy rule for a state value, involving posterior integrals. Both use only the recorded transitions. Neither randomizes, divides time into phases or searches future command sequences.

## The write and the actor

Write z = (x,u) in stacked column notation. Set λ = δ⁻², Λ = λI and T = 0 initially. A transition updates

    Λ′ = Λ + zzᵀ,          T′ = T + x′ zᵀ.
    q = tr Λ⁻¹,           G_j(Λ) = j tr[(Λ + √j I)⁻¹],       G₀ = 0.

Thus q ≤ pδ² and q′ ≤ q. If Θ_c is the box center, let Θ̂ minimize over the box

    tr(Θ Λ Θᵀ)/2 − ⟨T + λΘ_c, Θ⟩_F.                                    (3)

For a coordinate product box this separates by rows. Strict convexity gives a unique solution, obtainable even by restricting to each face and comparing feasible face minima. The Gaussian likelihood on the box is proportional to exp(⟨T,Θ⟩_F − tr(Θ(Λ−λI)Θᵀ)/2). The policy's previous commands add no likelihood factors depending on Θ at a fixed history.

For a scalar s in [0,1] denote the told Riccati matrices at (A,sB) by

    H₀ˢ = I,        W_jˢ = rI + s² BᵀH_{j−1}ˢ B,
    K_jˢ = −(W_jˢ)⁻¹ s BᵀH_{j−1}ˢ A,       F_jˢ = A + sB K_jˢ,
    P_jˢ = (F_jˢ)ᵀH_{j−1}ˢ F_jˢ + r(K_jˢ)ᵀK_jˢ,       H_jˢ = I + P_jˢ.

The superscript is a label. Omit it for s = 1. Constants used below are given explicitly in the next section. At j ≥ 1 remaining commands set

    s = η(q) = 1/(1+cq),          k = s K_jˢ(Θ̂),         z₀ = (x,kx),
    w = u−kx,                    E w = (0,w),            z = z₀ + E w,
    Y = (Λ + √(j−1) I)⁻¹,        h₀ = 1+2 z₀ᵀY z₀,       h = 2/(λ+√(j−1)),
    a = 2W(1+L₀q/s²),            b₀ = |Yz₀|²,            b = EᵀY²z₀,
    M = EᵀY²E,                   g = C(j−1).

Here E is the fixed command embedding. Expectations use 𝔼. Pick u = kx+w by globally minimizing

    a |w|² − g (b₀ + 2 bᵀw + wᵀM w)/(h₀ + h |w|²).                    (4)

The last turn has g = 0 and w = 0. A fixed tie rule is given below. The continuation term evaluates how the command changes inverse precision. All constants are independent of the observed path and lifetime. On sufficiently small boxes one may take c = 0, so the center is simply the told gain at (3).

## Constants and two estimates

The following deliberately loose choices suffice.

    ρ = √(1−1/H),         W = r+β²H,         K = √((H−1)/r),
    ℓ = √(1+K²),          V = 2dp,            J₀ = 2ρ H^(3/2) ℓ,
    L = H [ρ + βρ J₀ + βℓ]/r,                U = K + β L.

One can use c = 2W V L² throughout. Alternatively c = 0 is valid when 8W V L² pδ² ≤ 1. For the chosen c use

    s_* = 1/(1+cp),       R = 4W(V L² + cU²/4),       L₀ = 4(R+1),
    a_* = 2W(1+L₀p/s_*²),                         ε² = 1/a_*,
    D₀ = dH L₀/(1−1/√2),                         J = 2(ℓ²+p ε²),
    F = max{2p, m(2K²+1/d)/ε²},                  γ = 1/[4p F (1+J)],
    C = D₀(1+2D₀/L₀)/(2γ).

**Posterior error.** At every history, under the actual posterior,

    𝔼 ‖Θ−Θ̂‖_F² ≤ V q.                                                   (5)

Indeed let Δ = Θ−Θ̂. Integrate the divergence of Δ times the posterior density over the box. Outward flux is nonnegative since Θ̂ is in the box. Therefore

    𝔼 ⟨Δ, Θ(Λ−λI)−T⟩_F ≤ dp.

The minimizing inequality for (3) gives ⟨Δ, Θ̂Λ−T−λΘ_c⟩_F ≥ 0. Subtracting it gives

    𝔼 tr(ΔΛΔᵀ) ≤ dp + λ 𝔼 ⟨Δ, Θ−Θ_c⟩_F ≤ 3dp/2

by the diameter and radius bounds. Now Λ ≥ I/q. This argument does not identify Λ⁻¹ with the posterior covariance.

**Told gains.** For every j and s,

    I ≤ H_jˢ ≤ H I,       rI ≤ W_jˢ ≤ WI,        ‖K_jˢ‖ ≤ K,
    ‖K_jˢ(Θ₁)−K_jˢ(Θ₂)‖ ≤ s L ‖Θ₁−Θ₂‖.                                (6)

The first bound follows by using zero commands in the deterministic finite-horizon quadratic problem. The next two follow directly. Also H_jˢ decreases in positive semidefinite order as s increases, since a larger s can reproduce the same deterministic transitions at lower command cost, including the comparison with s = 0.

For the derivative bound fix s and suppress its label. The Riccati identity gives F_jᵀ H_{j−1} F_j ≤ H_j−I ≤ ρ² H_j. Differentiate along a parameter direction of operator norm one. Write D = Ȧ + s Ḃ K_j, where Ȧ and Ḃ denote the two directional derivatives. Then ‖D‖ ≤ ℓ, and the terms from differentiating the minimizing command cancel, giving

    Ḣ_j = F_jᵀ Ḣ_{j−1} F_j + DᵀH_{j−1}F_j + F_jᵀH_{j−1}D.

Consequently the norm of H_j^(-1/2) Ḣ_j H_j^(-1/2) is bounded by ρ² times its previous bound plus 2ρ√H ℓ. Its initial value is zero, so the bound is J₀. Differentiating the command equation gives

    K̇_j = −s W_j⁻¹ [ḂᵀH_{j−1}F_j + BᵀḢ_{j−1}F_j + BᵀH_{j−1}D].

The first two products after the factors Ḃᵀ and Bᵀ have norms at most ρH and ρH J₀. Integrate along the segment in the box to obtain (6). The same derivative bound at s = 1 works along a segment that varies only B to sB, since (1) still holds there. Thus

    ‖s K_jˢ(Θ̂) − K_j(Θ̂)‖ ≤ U(1−s).                                     (7)

## One Bellman inequality

For true Θ the told cost is V_j(Θ,x) = xᵀP_j x + c_j(Θ), with c₀ = 0 and c_j−c_{j−1} = tr H_{j−1}. Completing the square gives the conditional expected cost plus told continuation minus current told value, averaged over the posterior,

    ℛ_j(u) = 𝔼 [(u−K_j x)ᵀ W_j (u−K_j x)].

This compares to the actual finite-horizon controller, even though it visits different states. Write μ = Ax+Bu. Two uniform estimates for arbitrary w are

    ℛ_j(u) ≤ 2W |w|² + R q |x|²,                                       (8)
    𝔼 [x′ᵀ H_{j−1}^{η(q′)} x′]
        ≤ 𝔼 [xᵀ H_jˢ x] − 3|x|²/4 + dH + (2W/s²)|w|².                  (9)

For (8) use (5)–(7), the inequality |a+b|² ≤ 2|a|²+2|b|² and (1−s)² ≤ cq/4. For (9), q′ ≤ q implies H_{j−1}^{η(q′)} ≤ H_{j−1}ˢ. View the very same μ as Ax+sB(u/s). Completion of the square at s, dropping the nonnegative command cost, gives

    𝔼 μᵀ H_{j−1}ˢ μ
        ≤ 𝔼 xᵀ P_jˢ x + 2W s² L² V q |x|² + (2W/s²)|w|².

The coefficient 2W s² L² V q is at most 1/4 by the choice of c and q ≤ pδ². Adding the noise trace proves (9). The scaling s lets this work on wide boxes without a common Euclidean contraction for the feedback matrices.

The directional correction uses the full normalized inverse square, partitioned into state and command blocks,

    S = Λ⁻²/tr(Λ⁻²),       τ = tr S_uu,
    D(Λ) = S_xx + (τ/d)I,       t = xᵀD(Λ)x,       φ(Λ,x) = exp(−t/2).

D(Λ) is positive semidefinite of trace one, so 0 ≤ t ≤ |x|². After a command, D′ = D(Λ′) is known before the new noise. Gaussian integration gives

    𝔼 [φ(Λ′,x′) | Θ] = exp(−μᵀD′(I+D′)⁻¹μ/2) / √det(I+D′) ≤ 1/√2,     (10)

since det(I+D′) ≥ 1+tr D′. This remains true when a least-precision eigenspace changes direction or multiplicity.

Consider the state value at the current posterior

    𝒲₀ = 0,
    𝒲_j = 𝔼 V_j + C G_j(Λ) + q [L₀ 𝔼 xᵀH_jˢ x + D₀ φ(Λ,x)]      (j ≥ 1).

The exact rank-one update implies

    G_{j−1}(Λ′) = G_{j−1}(Λ) − (j−1)|Yz|²/(1+zᵀYz)
              ≤ G̃(u) = G_{j−1}(Λ) − (j−1)|Yz|²/(h₀+h|w|²),

by the squared-norm inequality in the Y metric and Y ≤ I/(λ+√(j−1)). At j = 0 take 𝒬₀ = 0. For j ≥ 1 define one action value

    𝒬_j(u) = 𝔼 V_j + q L₀ 𝔼 xᵀ H_jˢ x
              + q [(R−3L₀/4)|x|² + dH L₀ + D₀/√2]
              + a |w|² + C G̃(u).                                     (11)

Its action-dependent part is exactly (4). Combining the posterior tower identity with (8)–(10), q′ ≤ q and the upper bound on G gives for every u

    𝔼 [cost + 𝒲_{j−1}′ | current history,u] ≤ 𝒬_j(u).                   (12)

At j = 1 adding the unused nonnegative next-state corrections is valid. We next prove min_u 𝒬_j(u) ≤ 𝒲_j. This will show directly that 𝒬_j(u) ≥ 𝔼 [cost + min_v 𝒬_{j−1}′(v)] for every command.

## Paying for a direction missed by the current state

Only within this proof average over the 2m points w = ± ε√q |x| e_i, where the e_i form the command coordinate basis. Use angle brackets for this average. We claim

    G_j(Λ) − ⟨G̃(u)⟩ ≥ γ q t/(1+|x|²).                                 (13)

The key is to pay for the directional energy t of the **actual** x. A single x cannot sample all state directions. By the squared-norm inequality in the S metric applied to (x,0) = z₀−(0,kx),

    t ≤ 2 z₀ᵀS z₀ + (2K²+1/d) τ |x|²,
    ⟨zᵀS z⟩ = z₀ᵀS z₀ + (ε²q/m) τ |x|² ≥ q t/F.                      (14)

Thus command excitation in this proof also controls cancellation between the state and command blocks. No positive lower bound on xxᵀ was used.

Set y = √j q. Reducing j by one at fixed Λ drops G by at least q/[2(1+y)]. For an eigenvalue ν of Λ, the derivative of v/(ν+√v) is at least 1/[2(ν+√v)], and 1/ν ≤ q. At j ≥ 2 the Y eigenvalues give Y² ≥ Λ⁻²/(1+y)². Using tr(Λ⁻²) ≥ q²/p and h₀+h|w|² ≤ 1+J|x|² on the comparison points, (14) bounds the additional drop by at least

    q [t/(1+|x|²)] y² / [2 p F (1+J) (1+y)²].

Now t/(1+|x|²) ≤ 1 and 1/(1+y)+y²/(1+y)² ≥ 3/4. This proves (13). At j = 1 the drop G₁(Λ) ≥ q/2 suffices.

On the same points a |w|² ≤ q |x|². Since dH L₀ + D₀/√2 = D₀, subtracting 𝒲_j from the averaged (11) leaves at most

    q [−(L₀/2)|x|² + D₀(1−exp(−t/2)) − Cγ t/(1+|x|²)] ≤ 0.

Indeed if |x|² ≥ 2D₀/L₀ the first term pays the middle term. Otherwise 1−exp(−t/2) ≤ t/2 and the chosen C suffices. The minimum cannot exceed this average. This closes (12) and the Bellman inequality for (11).

The actor never samples those points. Its actual direction and magnitude come jointly from the single minimization (4). The soft directional term is needed in the proof when the current row misses a poorly measured state direction. Fresh Gaussian noise makes the expected next correction smaller in precisely that case.

## Consequences and exact state-value alternative

Induction using (12) bounds the policy cost by min_u 𝒬_n(u) ≤ 𝒲_n. It also bounds the policy minimizing the left side of (12) by 𝒲_n. At the initial design Λ = δ⁻²I the excess for either policy is at most

    C p n δ²/(1+√n δ²) + p δ² [L₀ H |x₀|² + D₀].                       (15)

For x₀ = 0 and n ≥ 2, n ≤ 2N gives (2). At n = 1 both policies choose zero from zero, so the excess vanishes. For process covariance vI with v > 0, divide x and u by √v, use (15) in these coordinates and multiply the cost bound by v.

For the exact state-value rule, up to an action-independent term the left side of (12) is ℛ_j(u) + C G_{j−1}(Λ′), plus for j ≥ 2

    q′ [ L₀ 𝔼 (tr H_{j−1}^{η(q′)} + μᵀ H_{j−1}^{η(q′)} μ)
         + D₀ 𝔼 exp(−μᵀD′(I+D′)⁻¹μ/2)/√det(I+D′) ].

Only current posterior integrals appear. This objective is continuous in u and coercive since ℛ_j(u) ≥ r(|u|²/2−K²|x|²). A measurable minimizer can be chosen by enclosing its minimizing set in a closed cube with integer radius, then repeatedly selecting the first closed subcube in a fixed dyadic subdivision whose minimum equals the global one. The relevant infima use countable dense sets and the nested cubes shrink to a minimizer. All values and costs in the induction are nonnegative or bounded below by (12), so conditional expectations and the induction do not require an a priori stability claim about selected actions.

## Computing the minimum in (4)

For g > 0 let ν be the largest eigenvalue of M. For λ₁ > ν put v(λ₁) = (λ₁I−M)⁻¹b. Solve

    h₀ λ₁ = h [b₀ + bᵀv(λ₁)] + (a/g)[h₀ + h |v(λ₁)|²]².               (16)

The left side increases strictly and the right side is nonincreasing by diagonalization. The left side wins at infinity. If the right side wins in the limit at ν, take the unique root above ν and w = v(λ₁). Otherwise b must be perpendicular to the top eigenspace. Take λ₁ = ν, v₀ = (νI−M)† b and

    S₀ = [√((g/a)[ν h₀ − h(b₀+bᵀv₀)]) − h₀]/h,
    w = v₀ + √(S₀−|v₀|²) e.

Here † denotes the Moore–Penrose inverse and e is the normalized projection of the first coordinate vector with nonzero projection onto the top eigenspace. The limiting inequality ensures S₀ ≥ |v₀|². These choices are measurable, including ties.

In either case (λ₁I−M)w = b and (16) holds with w in place of v. Write f for (4). Expansion gives for every candidate y

    (h₀+h|y|²) [f(y)−f(w)]
        = a h (|y|²−|w|²)² + g (y−w)ᵀ(λ₁I−M)(y−w) ≥ 0.

This proves global optimality even in the singular case. Exact arithmetic is assumed. Numerical tolerances would need their own error accounting.

Finally the Riccati computation at Θ̂ can use O(log j) matrix compositions even for singular A. For positive definite X let

    𝒯_{Q,D,G}(X) = Q + Dᵀ(X⁻¹+G)⁻¹ D.

At the estimated matrices use the triple (I,Â,s² B̂B̂ᵀ/r) applied j−1 times to I to obtain H_{j−1}ˢ. The composition of triple 1 outside triple 2 has

    Q = Q₁ + D₁ᵀ(Q₂⁻¹+G₁)⁻¹D₁,
    D = D₂(I+G₁Q₂)⁻¹D₁,
    G = G₂ + D₂(I+G₁Q₂)⁻¹G₁D₂ᵀ.

These formulas follow by the matrix inverse update applied to Q₂ + D₂ᵀ(X⁻¹+G₂)⁻¹D₂. They preserve Q positive definite and G positive semidefinite. Binary powering uses only the fixed-size matrices. No command sequence or future posterior is constructed.
