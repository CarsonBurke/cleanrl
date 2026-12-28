# When the lifetime return makes a change persist

**Result.** An agent that earns and learns on every turn can have a strict reason to stay at rest, then a strict reason to move as the number of available turns increases. For the scalar body below an explicit recurrence gives the exact boundary, against every adaptive controller. Just beyond that boundary it also gives the size of the first move and how future moves depend on what the agent has learned. The same dynamics and pay apply throughout. There is no prescribed duration of a trial.

The proof requires the conditional innovation law. A repeated fixed miss can change the result completely. The transfer of this calculation to a neural body is an open premise, discussed in Sections 6–7.

## 1. One body and one score

There are n turns. Start with x₀=0. One fixed unknown θ has prior N(m₀,v), where v>0 is a **variance**. On turn t choose a real, square-integrable command u_t using the preceding observations, then observe and earn

    x_t = L x_{t−1} + u_t,          0 ≤ L < 1,
    y_t = θ x_t + ε_t,             pay_t = y_t − k u_t²/2,        k>0.      (1)

The observed y_t can equivalently be recovered from pay. Assume ε_t are independent N(0,s²), s>0, independent of θ and any private randomness. They can all be fixed at birth and encountered at distinct sites. This representation requires independent residual components conditional on earlier data. No randomness is added to the commands. The single objective is expected total pay.

For j turns remaining, including the present turn, write c_j=1+L+…+L^(j−1). Let m_t and v_t be the conditional mean and variance of θ **after** row t, v₀=v. Write

    S_t = Σ_{i≤t} x_i²,   b=v/s²,   g=v²/s²,   v_t=v/(1+b S_t),
    m_t−m_{t−1} = √g x_t Z_t / √[(1+b S_{t−1})(1+b S_t)],
    Δ_t = Var(m_t−m_{t−1} | past,u_t) = v_{t−1}−v_t .                   (2)

This is Gaussian conditioning, with Z_t the standardized innovation of y_t. Given the past and the command, Z_t is standard normal. Thus the innovations are independent. Both v_{t−1} and v_t are known before y_t is read.

Summing (1) first over the future uses of each command gives the exact return

    J = E Σ_{t=1}^n [ c_j m_{t−1} u_t − k u_t²/2 ],      j=n−t+1.        (3)

Indeed the coefficient of u_t in Σ θ x_t is c_j θ. The command is chosen before the innovation. For a nonzero initial carry there is a further term independent of the remaining commands. The contrast that matters in (3) can be pursued by changing later commands when the posterior changes.

For completeness the optimum exists. In the transformed problem (3) the remaining optimal value lies between zero and (m²+w) Σ_{i≤j} c_i²/(2k) at posterior mean m and variance w, by completing the square as if told θ. The future part of that bound uses only i<j by the tower property. It follows that a maximizing current command can be restricted to |u|≤C_j^o (|m|+√w) for a finite constant depending only on j,k,L. The one-step Gaussian update is continuous and |m′|≤|m|+√w |Z|. Backward induction and dominated convergence give continuity and a measurable maximizing choice on these compact intervals. Randomized choices can only mix maximizers.

## 2. The boundary and the exact identity

Unless otherwise stated m₀=0. Start A₀=B₀=C₀=0. With j going from 1 up to n, denote the preceding triple by A,B,C. Compute

    D_j=A+g C,                    h_j=k−D_j.                              (4)

Continue only while h_j>0, setting

    α_j=L D_j/h_j,                β_j=(c_j+B)/h_j,
    A_j=L² k D_j/h_j,             B_j=L B+L D_j(c_j+B)/h_j,
    C_j=C+(c_j+B)²/h_j.                                                    (5)

**Theorem.** Rest is optimal exactly as long as the first nonpositive h has not occurred strictly earlier and h_n≥0. At the first equality rest still wins for that horizon. With one more turn it loses. At a first strict crossing, D_n>k, an arbitrarily small first move followed by the response in (5) beats rest. When a shorter life can beat rest, a longer life can at least wait and use that policy. These statements decide whether permanent rest is optimal. They do not specify the global policy far above onset.

For any fixed n≥2 there is a unique g_c>0 for which D_n=k and h_j>0 for j<n. Indeed D₂=g/k. All coefficients in (4)–(5) except h_j = k − D_j, which falls, are nonnegative and nondecreasing in g up to the first singularity, D_j is strictly increasing in g for j≥2, and as h_{j−1} falls to zero the term g C_{j−1} diverges. At fixed g>0, C_j increases by at least 1/k, so a sufficiently long finite life eventually crosses. With one turn left there is no learning to use.

**Proof.** Put F_j(x,m)=(A_j x²+2B_j xm+C_j m²)/2. This is a quadratic upper comparison, not a claim that the full value is quadratic. The variance shortfall is

    R_t = g x_t² − Δ_t
        = g x_t² [1−1/((1+b S_{t−1})(1+b S_t))] ≥ 0.                     (6)

For one step from x,m let x′=Lx+u. Twice the immediate term of (3) plus twice the expected F_{j−1}(x′,m′) is

    D_j (Lx+u)² + 2B (Lx+u)m + C m² + 2c_j mu − k u² − C R_t.

Completing the square in u gives 2F_j(x,m)−h_j(u−α_j x−β_j m)²−C R_t. Leave the **first** command a=u₁ uncompleted. For j<n assume h_j>0. Telescoping then gives, for any m₀,

    2J = (D_n−k)a² + 2(c_n+B_{n−1})m₀ a + C_{n−1}m₀²
         − E Σ_{t=2}^n h_j (u_t−α_j x_{t−1}−β_j m_{t−1})²
         − E Σ_{t=1}^n C_{n−t} R_t .                                     (7)

Here a is deterministic, or one conditions on its independent randomization. The only new terms describe how the same pay can be lost.

At m₀=0 and D_n≤k all terms are nonpositive. For a≠0, n≥2, the first shortfall is strict. At D_n>k take u_t=α_j x_{t−1}+β_j m_{t−1} for t≥2. For fixed finite n the normalized variables x_t/a,m_t/a are bounded in absolute value by a polynomial in |Z₁|,…,|Z_t|, uniformly for small nonzero a, since the denominators in (2) are at least one. Also

    0 ≤ R_t ≤ gb x_t²(2 S_{t−1}+x_t²).                                   (8)

Hence the last sum is O(a⁴), proving strict gain.

**The turn after equality.** Suppose D_n=k. For n+1 turns take a small first a. At turn two, j=n, the missing quadratic coefficient h_n is zero. Leave that command uncompleted too. Put B=B_{n−1}, C=C_{n−1},

    d=Lk a+(c_n+B)m₁,                    u₂=M d

with M a finite constant in this proof only, and use (5) thereafter. Twice the return before subtracting the shortfalls from t=2 onward is

    −ka² + L²ka² + 2LB a E m₁ + C E m₁² + 2M E d² .

Here E m₁=0 and E m₁²=g a²+O(a⁴). Thus the coefficient of a² grows with M at the strictly positive rate 2[(Lk)²+g(c_n+B)²]. Choose any finite M making that coefficient positive. For fixed M the remaining shortfall is O(a⁴) by (8). No division by zero is used.

**What a long quiet life can mean.** Even after many thousands of turns, if the variance that remains can change the mean only weakly compared with the cost of moving, D_n can still be below k. In this case no adaptive strategy earns more by leaving rest, even though a controller told θ would move. The difference is unavoidable under the stated prior and remaining lifetime. A stalled agent on another body needs evidence for these premises before this conclusion applies to it.

## 3. First size and subsequent response

Fix n≥2, L,k,s. Vary v through the critical v_c=s√g_c, starting just above it. Let δ=D_n−k decrease to zero from above. Use **critical** coefficients for the following moment calculation. Define X₁=1, M₀=0 and

    M_t = M_{t−1}+√g_c X_t Z_t,
    X_{t+1}=(L+α_{n−t}) X_t + β_{n−t} M_t                   (t<n).
    J₄ = (g_c v_c/s²) Σ_{t=1}^n C_{n−t} E[X_t²(2 Σ_{r<t} X_r² + X_t²)].    (9)

Only moments through degree four in X,M are needed. For example propagate monomials of degree at most four in X,M and degree two in the accumulated squares with those squares counted as degree two. Substitute (9) and integrate each innovation by the moments 1,0,1,0,3. The expression is finite and positive already from t=1. There is no simulation in this calculation.

For every optimal deterministic first command a, and also for any policy within o(δ²) of optimal with deterministic first command,

    a² ~ δ/(2 J₄),                      J_best ~ δ²/(8 J₄).                 (10)

The two signs are tied by symmetry. At n=2 the exact formula is a²=(s/k−s²/v)₊, since the final act is m₁/k. Its expansion gives (10).

**Proof of sharpness against adaptable later commands.** The feedback in (5), evaluated at the actual v for j<n, has no square loss in (7). As v→v_c and a→0 its signed normalized path tends to (9). Equations (6) and (8), and the polynomial domination from Section 2, give

    E Σ C_{n−t} R_t / a⁴ → J₄.

Taking a²=δ/(2J₄) gives the lower bound on optimal pay. Conversely for any policy with a≠0 and J≥0, the first shortfall alone gives

    a² ≤ δ / [ b (g C_{n−1}−δ) ] = O(δ)

near onset. Dividing the square losses by a² shows that the sum of their expected normalized squares is at most δ/min_{j<n} h_j, tending to zero. Consequently the whole finite path (x_t/a,m_t/a) converges in law to (X_t,M_t). This follows successively from (2), the vanishing normalized response errors and conditional independence of each next innovation. For arbitrary competitors one may use (6) written without cancellation,

    R_t/a⁴ = gb (x_t/a)² [(S_{t−1}+S_t)/a² + b S_{t−1}S_t/a²]
                       / [(1+bS_{t−1})(1+bS_t)].

The integrand is nonnegative and converges in law to that in (9) with the appropriate coefficient. Truncation and then monotone convergence give a lower limit of at least J₄ for the expected sum. No uniform fourth-moment bound on competitors is needed. On any subsequence with a²/δ→q, (7) now gives

    limsup J/δ² ≤ (q−J₄ q²)/2.

The unique maximizing q is 1/(2J₄), proving both claims.

**How long the first change lasts.** Conditional on a chosen first sign, the leading response is the sum of a carried part α_j x_{t−1} and a belief response β_j m_{t−1}. The latter has mean zero from a centered start and can reverse the command. In fact for t≥2,

    E[u_t]/a → α_{n−t+1} Π_{r=2}^{t−1}(L+α_{n−r+1}).

This follows directly by taking expectations of the normalized square errors above. For L>0 and n≥3 it is strictly positive for the later acts before the last. It vanishes on the last act because D₁=0. When L=0 the entire carried part vanishes. Averaging over a symmetric first-sign choice would hide this response. This is a near-onset formula. The independent numerical check at n=4, k=s=1 and g/g_c=1.15 found overpredictions of the mean second act of roughly 30–45% for positive carry. The recurrence itself is not the exact global feedback.

## 4. A nonzero prior mean

Rest throughout is suboptimal whenever m₀≠0, since even saving the ordinary opportunity for the last act gives m₀²/(2k)>0. At fixed strictly subcritical g, completing (7) in a and using (5) on all turns shows

    a = (c_n+B_{n−1})m₀/h_n + O(m₀²)         as m₀→0.

Indeed that feedback pays O(m₀⁴) in the variance shortfall and the first square bounds the discrepancy. The strict zero interval thus depends on a centered prior.

At g=g_c the linear formula is singular. Here a³ ~ (c_n+B_{n−1})m₀/(2J₄). To see this, subtract the common C_{n−1}m₀² in (7). The best possible twice-return improvement at scale |m₀|^(4/3) is governed by 2(c_n+B_{n−1})m₀a−J₄a⁴. The feedback after a attains this expansion for a of order |m₀|^(1/3). For a competing command the first shortfall bounds |a|=O(|m₀|^(1/3)), and a smaller order cannot attain the positive leading gain. Thus m₀/a→0, the later normalized square errors go to zero, and the same nonnegative lower-limit argument as in (10) applies. The maximizing cubic relation follows. An imperfectly balanced prior need not give a differentiable response at the critical point.

## 5. Which kinds of ignorance change the boundary?

With one fixed unknown offset η in place of all ε_t, rest on turn one reads η. A nonzero command of size a on turn two reads θ exactly by subtraction. On turn three the command θ/k earns an expected incremental v/(2k) when m₀=0, while the preceding added expected cost is ka²/2. In this comparison the shared level cancels from total pay and the expected contribution of the small carried command is zero. Thus rest loses for n≥3 at every v>0. Arbitrarily small exact probes need not give an attained optimum on a continuous action set.

With a common independent offset **plus** fresh independent N(0,σ²) errors, independent of the offset and of θ, disclosing the offset for free can only help. In that more informative experiment apply (4) with g=v²/σ². If it permits no improvement over rest, neither does the original problem. This sufficient condition need not be sharp.

With one fixed smooth remainder depending on the command, a small difference can read θ plus the remainder's own slope. Neither the independent-noise formula nor the exact subtraction argument generally applies. In particular the identity (2) requires the right conditional residual law even if the simulator itself is deterministic.

## 6. What a network would have to know

The three coefficients describe **continuation pay** in carry and posterior mean. They are generated here by the assumed dynamics and inference law. A single head fitted to realized levels need not identify them.

* k is the curvature of the expected physical cost in a specified displacement. A network derivative gives the curvature of its fitted curve. To infer k one needs valid contrasts in that direction, including the cost through later physical effects. A kink, a box face or an unobserved direction can defeat the scalar quadratic premise.
* L describes how a signed response persists. A product of fitted closed-loop Jacobians on actual rows estimates propagation on that path if the derivatives are honest there. Large singular values or large root mean square return differences need not imply persistent **signed** transfer to a useful command. A rule change can also alter which places occur.
* g=v²/s² is the small-carry rate of reduction in the variance of the wanted slope. It comes from a joint conditional law of the later decision and the observable row. A trained point model and a value level do not supply it. Estimated residual scale alone does not identify the cross-covariance. The coefficient b=v/s² is needed as well to fix a finite size. Current carry, the oriented mean, remaining uncertainty and the remaining life enter the response.

The forecast's derivative through its mean landing can measure a physical effect. It does not settle what changing a command teaches the future controller. The threshold D_n is enough only to judge rest under the stated law. A critic on a summary that merges histories with different values of these quantities may face different optimal replies at the same input.

## 7. Why persistence cannot be inferred from scrambling

For comparison only, suppose the conditional signal of one fixed slope in a prescribed sequence of small rule changes u is H u, with causal convolution coefficients h₀,h₁,… and residual covariance S independent of the changes. For positive definite S, Gaussian precision added by all readings is (Hu)ᵀ S⁻¹(Hu). Along a deterministic shift of size r for N turns with S=s²I, precision per turn is

    r²/(Ns²) Σ_{l=1}^N (Σ_{j<l} h_j)² .

For independent signs of the same amplitude replace the square of the sum by the sum of squares, in expectation. At equal quadratic physical cost and h_j proportional to L^j, |L|<1, the ratio tends to (1+L)/(1−L). If only the sum of the readings is retained the ratio instead is (Σ_l H_l)² / Σ_l H_l², with H_l=Σ_{j<l} h_j. This latter comparison can favor a lasting change by order N.

If the same filter acts on the residual too, y_t=L y_{t−1}+θ u_t+ε_t with known starting level, subtracting L y_{t−1} leaves independent readings. Precision is then Σ u_t²/s² regardless of the ordering of signs. The response to a single command is identical to that of (1) at the level of the signal. It is the signed transfer after conditioning on what is already known that matters. These comparisons add no trial rule to (1).
