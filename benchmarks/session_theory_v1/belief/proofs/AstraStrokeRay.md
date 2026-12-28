# Appendix. The value at a supplied point on the shared ray

**By hand.** For the rolling product law, the exact expected total pay at any supplied value of the shared parameter takes O(k) arithmetic operations, including the value of updating memory after later answers. The calculation uses the two possibilities left by a particular reading and the geometry of the products that are still in memory. It requires no choice among trial values of the parameter.

## Setting and notation

Let k≥2, c=1/(2k), 0<ε≤c and g=1−c. One fair sign θ and an independent U uniform on [−ε,ε] are fixed for the whole life. The last k−1 actions initially vanish. An action a in [−1,1] completes a rolling product r of k actions, gives the reading r³(U+θr²), and pays that reading minus ca².

Fix T≥k+1. Use t in [−1,1] for the supplied scalar and consider the first k actions

    (αt, t, …, t),         α=1 or α=√ε.

The first choice gives the same action on all k turns. The second passes through the optimal prefix at t=1. Let V_T(t) be the expected total pay with this prefix and optimal use of all subsequent real readings. Write n=T−k and A=k−1+α². The first k turns contribute −cAt² in expectation.

When t=0 no reading has been obtained and the rolling memory is again zero. Section 1 of AstraChangedRule.md on a fresh horizon gives

    V_T(0) = 0                               if n≤k,
             (n−k)g−c(k−1+ε)                 if n≥k+1.

For n≤k a first nonzero product can occur only at the very end, when its mean is zero. All formulas below use t≠0.

Put

    P=α²t^(2k),        h=min(P,ε),        B=θU,
    D_j=t^(2(k−j))    for 1≤j≤k,         D=D₁.

Here P is the squared product at turn k. If the next actions have squares z₁,z₂,…, the squared product on future turn j≤k is D_j z₁⋯z_j. In particular P≤D≤D₂≤…≤D_k=1. Whenever the product is nonzero, its sign is selectable by the sign of the latest action, independently of the earlier signs.

At turn k the normalized answer is X=U+θP. On the part of the answer range that identifies θ, the unconditional contribution of B to probabilities has density 1/(2ε) on [ε−2h,ε]. This follows by restricting the uniform B to B>ε−2P when P<ε. If P≥ε the sign is identified almost surely. On the remaining overlap x=|X| contributes density 1/ε on [0,ε−h], and the two values B=x−P and B=−x−P are equally likely given the answer. These two subprobability masses are h/ε and 1−h/ε.

On the overlap, the mean of U given X is X and the mean of θ is zero. At the first future turn with squared product q, the best immediate expected reading is therefore x q^(3/2). A full magnitude on this turn also gives the normalized answer U+θD. The difference from X reveals θ because D>P on the overlap. The only possible equality D=P for this ray at t≠0 has α=1 and |t|=1, when θ was already identified. Once the body is known, the best reading at squared product q is

    f_b(q)=q^(3/2)|q+b|,             b=B.

## Fewer than k future turns

For 1≤n<k define

    L(b)=Σ_{j=2}^n f_b(D_j)−(n−1)c,

with the empty sum zero. Write [v]₊=max(v,0). The answer is

    V_T(t) = −cAt²
        + (1/(2ε)) ∫_{ε−2h}^ε [Σ_{j=1}^n f_b(D_j)−nc]₊ db
        + (1/ε) ∫₀^{ε−h} [x D^(3/2)−c
                           + ([L(x−P)]₊+[L(−x−P)]₊)/2]₊ dx.                 (1)

The first integral is the contribution from immediate identification. The second includes the effect of the next reading on the remaining n−1 turns. For n=1 this second integral vanishes.

**Why only full magnitudes or stopping enter (1).** First suppose the body is known. During these n turns every new magnitude persists through the end. Consider any suffix of l turns with squared products q₁≤…≤q_l if all remaining magnitudes are one. The q_j already include the effects of any earlier actions. The optimal suffix value is

    [Σ_{j=1}^l f_b(q_j)−lc]₊.                                                (2)

For one turn, a choice of square z gives f_b(q₁z)−cz. Where q₁z+b≤0 the reading is at most εz≤cz. On the positive branch the reading divided by z is q₁^(3/2)√z(q₁z+b), increasing in z. A strictly positive payoff is therefore best at z=1.

For l≥2 apply (2) on the suffix after this choice. The two possible returns at z are the immediate payoff alone and

    F(z)=Σ_{j=1}^l f_b(q_j z)−c(z+l−1).

Any positive immediate payoff is bounded by the immediate payoff at one. In that case q₁+b>0 and every later full reading is at least f_b(q₁)>c, so F(1) exceeds that immediate payoff. For the other return, at differentiability points

    q f_b′(q) ≥ (3/2) f_b(q) − ε^(5/2).

Indeed the negative branch has q≤ε and subtracts q^(5/2) in this identity. Consequently wherever F(z)>0,

    z F′(z) ≥ (3/2)F(z) + cz/2 + (3/2)c(l−1) − l ε^(5/2) > 0.

Here ε^(5/2)≤c/8 and l≥2. The function is continuous and piecewise differentiable, so any positive value is bounded by F(1). Choosing all zeros gives zero. This proves (2).

On the overlap, temporarily reveal the entire body just after the first future choice z. By (2) this gives the following upper bound conditional on X,

    A_X(z)=x(Dz)^(3/2)−cz + E[[Σ_{j=2}^n f_B(D_j z)−(n−1)c]₊ | X].

Call a term inside the expectation active if its unclipped expression is positive. Applying the derivative inequality only there gives, almost everywhere on A_X(z)>0,

    z A_X′(z) ≥ (3/2) A_X(z) + cz/2
              + (n−1)[(3/2)c−ε^(5/2)] Pr(active | X) > 0.

Again the upper bound is largest at one if positive anywhere. At z=1 the actual new reading gives exactly the disclosure used in the bound. Zero is available by all zero actions. The best conditional value is thus [A_X(1)]₊, which proves (1).

**Evaluating the integrals.** In the first integral b≥−P, so every D_j+b is nonnegative. The integrand is one clipped affine function. In the second integral L(x−P) is affine, and the changes of slope of L(−x−P) occur at x=D_j−P, already ordered by j. On each interval split at the zeros of the two inner affine functions when present. What remains on each piece is one clipped affine function. The slope and intercept of L(−x−P) update in constant work at each breakpoint by changing the sign of a single term. Simultaneous breakpoints can be processed together.

For an affine function with endpoint values u,v on an interval of length d, its positive part integrates to d(u+v)/2 if both are nonnegative and to zero if both are nonpositive. For opposite signs the integral is d max(u,v)²/(2|u−v|). Thus (1) uses only a linear number of arithmetic operations, including the initial sums. No quadrature is needed.

## At least k future turns

For n≥k define

    H(q)=E|q+B| = (ε²+q²)/(2ε)      for 0≤q≤ε,
                    q                 for q≥ε,
    N(P,D)=(ε²−h²+2hD)/(2ε).

Then

    V_T(t) = −cAt² + 1/2 + (T−2k)g
             + D^(3/2) N(P,D) + Σ_{j=2}^{k−1} D_j^(3/2) H(D_j).              (3)

For k=2 the final sum is empty. This expression also takes O(k) operations. The powers D_j can be formed backwards from D_k=1 by multiplication by t².

**Why the first k future magnitudes are all one.** Let W=z₁⋯z_k. The reading on future turn k, less the costs of all k new actions, is at most

    (1+B)W − c Σ_{j=1}^k z_j ≤ (1/2+B) W.

Indeed |q+B|≤1+B on [0,1] since B≥−ε≥−1/4, and each z_j≥W. Later turns each pay at most g+B by the same reading bound and q≤a².

It remains to allow for any possible advantage of shrinking a magnitude on the earlier k−1 turns. The derivative of f_b(q) is at least −ε^(3/2) on each smooth piece. The only negative term in that derivative is −q^(3/2) where q≤−b≤ε. For j<k this gives

    f_B(D_j z₁⋯z_j) ≤ f_B(D_j) + ε^(3/2)(1−W).

For j=1 on the overlap, instead bound the conditional mean of the immediate reading by xD^(3/2), since z₁ is chosen before this answer. The same comparison therefore applies in expectation, even when the later magnitudes depend on this answer. The possible total improvement on the early readings is bounded by (k−1)ε^(3/2) E[1−W]. It is strictly smaller than the loss from the last reading and costs whenever E[1−W]>0, since

    (k−1)ε^(3/2) ≤ (k−1)/(4k) < 1/4 ≤ 1/2−ε.

All these bounds at full magnitude are jointly attainable. At the first future turn use the product sign that maximizes the conditional mean of the reading. On the overlap the normalized answer now identifies the body. At every later turn the sign of the new action can realize the best product sign. The first future expected reading is D^(3/2) times

    (1/(2ε)) ∫_{ε−2h}^ε (D+b) db + (1/ε) ∫₀^{ε−h} x dx = N(P,D).

From future turn 2 through k−1 the expected readings are D_j^(3/2) H(D_j), since B is uniform on [−ε,ε] before any readings. The kth future reading less the k costs has mean 1/2. Each later turn has expected pay g. This proves (3).

The finite formulas use exact normalized readings at nonzero products, a known uniform offset law, and the ability to set the next product sign through the latest action. The distinction between t=0 and an arbitrarily small nonzero t is essential to the calculation.
