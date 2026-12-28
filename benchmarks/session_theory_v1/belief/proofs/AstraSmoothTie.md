# Exactly when the first departure pays

A smooth habitual landing can make doing nothing uniquely best for an entire finite life, even with genuine uncertainty and perfect memory. The threshold below is exact. In a long life the cumulative cost of discovering a weak tie has a second sharp constant.

## One fixed body

Use the body in UNUSUAL_ACTS_EMERGE with a different law for the habitual landing. Draw one fair sign S and put ρ=δS for known 0<δ≤1. At each fresh place Pr(X=1 | S)=Pr(X=−1 | S)=1/2. The sign W is independent of X given S with E[W | S]=ρ. The habitual landing G is independent of (S,X,W) with common law μ and finite first moment. Put Y=XW. Places are independent given S. All coordinates are fixed at birth. There is no new disturbance when an act is issued.

After seeing X choose a in [−1,1]. Write u=aX. The observed landing and payment are

    Z=G+uW,        2Z−u².

Any causal u in [−1,1] is available. Subtract the expected pay of the habit u=0. The expected total gain over h places is

    E Σᵢ (2ρuᵢ−uᵢ²).

An agent told ρ gets hδ² above habit by using u=ρ. We consider ordinary expected payment throughout.

## Two sharp conclusions

For a density f let J=4∫ |(√f)′|², using the square-integrable weak derivative on the whole line. This is the location Fisher information. Put J=∞ if there is no density or no such derivative. For a Gaussian of variance σ², J=1/σ². A uniform interval has J=∞ because of the edges.

Define numbers independent of the body law by

    C₁=0,       Cₕ=(Cₕ₋₁+√(Cₕ₋₁²+4))/2.

**Finite life.** With h≥2 every policy that ever departs with positive probability loses strictly to habit if and only if

    δ⁴ J Cₕ² ≤ 1.                                                  (1)

Above the threshold a policy with arbitrarily small first departure earns positive gain. Every optimum, when attained, must depart on the first turn. With one place habit is always uniquely optimal. For finite J and Jδ⁴ tending to zero the first profitable life length is

    1/(2Jδ⁴) + ¼ log(1/(Jδ⁴)) + O(1).

Thus for a standard Gaussian two places never suffice, even at δ=1. At three places C₃²=(3+√5)/2, so δ=1 does pay. At every positive δ a uniform habitual landing allows profitable movement already at two places.

**Long life.** Let Rₕ be the minimum expected cumulative loss to the agent told ρ, using an infimum if needed. For each fixed δ>0 the loss stays bounded as h grows. For any fixed law with 0<J<∞, jointly as δ tends to zero and hJδ⁴ tends to infinity,

    Jδ² Rₕ → 2 log 2.                                               (2)

The same limit holds for the infimum of the entire infinite sum of expected losses. The constants concern this body and these payment units. The logarithms are natural.

## 1. What one shift can reveal

Given past displays and the current cue let m=E[ρ | past], M=m/δ. For a density write

    A=f(z−u),    B=f(z+u),    g=(A+B)/2,    t=(A−B)/(A+B),
    I(u)=∫ g t².

Set t=0 at a zero denominator. The predictive density is g(1+mt). The posterior increment after the landing is

    m⁺−m = (δ²−m²)t/(1+mt).

This follows by multiplying each prior sign mass by its likelihood g(1±δt). When |m|=1 the sign is known and the increment is zero. The formulas also work for arbitrary μ by taking g to be the average of the two shifted measures and 1±t their densities relative to g.

For finite J and |m|<1 the following bound holds without symmetry of f,

    Var(m⁺ | past,u)
        = (δ²−m²)² ∫ g t²/(1+mt)
        ≤ [(δ²−m²)²/(1−m²)] ∫ (√A−√B)²
        ≤ δ⁴ J u².                                                 (3)

At |m|=1 the variance is zero, so the final bound of (3) holds directly without either fraction.

Indeed the first integral has integrand (A−B)²/[2((1+m)A+(1−m)B)]. Weighted Cauchy bounds (√A+√B)² by 2((1+m)A+(1−m)B)/(1−m²). Also (δ²−m²)²≤δ⁴(1−m²). Translating √f by the two opposite shifts costs at most 2|u| times the L² norm of its derivative. This last bound is strict for u≠0. In Fourier coordinates |sin(uξ)|<|uξ| for ξ≠0 and a nonzero L² function cannot live at frequency zero alone.

In particular I(u)≤Ju² and I(u)/u² tends to J at zero. To see sharpness write

    I(u)=∫ (√A−√B)² (√A+√B)²/[2(A+B)].

The second factor is bounded by one and tends to one wherever f>0 using the continuous representative of √f. The difference (√A−√B)/u converges in L² to −2(√f)′ by translation continuity of the derivative. Its square converges in L¹. The derivative vanishes almost everywhere on the zero set, which follows from differentiability at almost every point of this nonnegative function. This proves the limit. No future sites or observations are conditioned on.

## 2. The sharp sequential budget

For the next two sections h≥2. Let eᵢ=E uᵢ², sᵢ=Σⱼ≤ᵢeⱼ and s₀=0. The posterior mean starts at zero. Orthogonality of its increments and (3) give E mᵢ²≤δ⁴J sᵢ after i readings. Therefore

    2 Σᵢ E ρuᵢ = 2 Σᵢ E mᵢ₋₁uᵢ
                ≤ δ²√J · 2 Σᵢ √(eᵢ sᵢ₋₁)
                ≤ δ²√J Cₕ sₕ.                                    (4)

The independence of the fresh cue and any private randomness leaves the pre-read mean unchanged. The last constant is exact for nonnegative energies. Normalize their sum to one. If the first h−1 use a share x, the sharp bound is the maximum of

    Cₕ₋₁ x + 2√(x(1−x)).

This is the largest eigenvalue of the two by two symmetric matrix with entries Cₕ₋₁, 1 in the first row and 1, 0 in the second, evaluated on (√x,√(1−x)). Its positive eigenvector attains the stated recurrence. Applying it successively gives strictly positive maximizing shares at every place.

For finite J and sₕ>0 the outer bound in (4) is strict. If at least two energies are positive, the strict translation bound at the first one gives a strict second-moment bound at every later one. With a single positive energy the left side vanishes. Subtract sₕ to get the strict conclusion including equality in (1).

## 3. The converse uses only real landings

The sharp return per unit of action energy is

    sup over causal acts with sₕ>0 of [2 Σᵢ E ρuᵢ]/sₕ = δ²√J Cₕ.     (5)

Here is a direct construction for the missing direction. Use positive maximizing shares eᵢ summing to one from Section 2, now as deterministic target shares, and sᵢ their partial sums. Take a bounded smooth φ with bounded first two derivatives, centered and of unit variance under μ. Define

    b₁=√e₁,
    bᵢ=√(eᵢ/sᵢ₋₁) Σⱼ<ᵢ bⱼ φ(Zⱼ)       for i>1,
    uᵢ=ε bᵢ.

For fixed h and φ all bᵢ have deterministic finite bounds, so a small ε obeys the act constraint. At ε=0 the quantities bⱼ φ(Gⱼ) are orthogonal increments of second moments E bⱼ². Induction gives E bᵢ²=eᵢ. With the same body coordinates these second moments converge to eᵢ as ε tends to zero by bounded convergence.

For each j, condition before its landing and also on ρ. The independence and mean of Wⱼ and a Taylor expansion give

    E[ρ bⱼ φ(Zⱼ)] = ε δ² E[bⱼ²] E[φ′(G)] + O(ε²).

Consequently E[ρuᵢ]/ε² tends to δ² E[φ′(G)] √(eᵢ sᵢ₋₁), and the actual total energy divided by ε² tends to one. The ratio in (5) tends to δ² E[φ′(G)] Cₕ. This is a feasible feedback calculation on the observed sequence. The optimizing agent need not be given this rule. It proves what the return objective can attain.

For finite J the supremum of E φ′(G) over these tests is √J. Integration by parts identifies the score −2(√f)′/√f on f>0. It has mean zero and squared norm J under μ. Approximate it in L²(μ) by compactly supported smooth functions, then center and normalize. This works since continuous compactly supported functions are dense for a finite Borel measure and smoothing approximates them uniformly.

For completeness this test supremum is infinite for every other nonconstant law. If finite, the map φ↦∫φ′dμ on smooth compactly supported tests is bounded by a constant times their standard deviation. A test of zero deviation must have zero image by perturbing with a test of positive deviation. Hilbert space representation gives some s in L²(μ) with ∫φ′dμ=∫sφdμ. The distributional derivative of μ is the finite signed measure −sμ. Its cumulative function has that same derivative, so μ differs from this function times Lebesgue measure by a constant density. Thus μ has a nonnegative density f with integrable weak derivative −sf. The functions √(f+ε)−√ε converge in L² to √f and their derivatives −sf/(2√(f+ε)) converge in L² by domination by |s|√f/2. This forces finite J, a contradiction. For a point mass any nonzero first act reveals W₁. The two acts ε and εW₁ already make the ratio unbounded.

This proves (5). Above the threshold the gain is strictly positive for a sufficiently small nonzero ε. It also proves that waiting one place to begin cannot be optimal. If a shorter life of k places has optimal gain Vₖ>0, append the act u=mₖ to any policy approaching it. Its added expected gain E mₖ² is at least the preceding gain divided by k, since every step earns at most E mᵢ₋₁²≤E mₖ². Thus Vₖ₊₁≥(1+1/k)Vₖ. If the shorter gain is zero and the longer positive the strict comparison is immediate. Habit first tells nothing and leaves at most the shorter gain.

Finally put Dₕ=Cₕ². Squaring Cₕ₋₁=Cₕ−1/Cₕ gives

    Dₕ−Dₕ₋₁=2−1/Dₕ,       D₂=1.

The increments lie between one and two, so summing first gives Dₕ=2h+O(log h). Substituting this into the reciprocal sum gives Dₕ=2h−½ log h+O(1) since Σ (log h)/h² converges. Crossing 1/(Jδ⁴) gives the first profitable length in (1).

## 4. What a long life loses

The action loss relative to knowing ρ is the conditional expectation of (u−ρ)². It admits two decompositions,

    ℓ(M,u) = (u−δM)² + δ²(1−M²)
           = (δ−uM)² + (1−M²)u².                                  (6)

Let H(M) be the entropy of a sign with probabilities (1±M)/2, with zero times log zero taken as zero. Write d(M,u)=H(M)−E[H(M⁺) | past,u]. For 0<δ<1,

    δ²(1−M²) I(u)/[2(1+δ)] ≤ d(M,u) ≤ δ²(1−M²) I(u)/[2(1−δ)].       (7)

Indeed let p=(1+M)/2 and ψ(x)=(1+x) log(1+x). Substituting the two sign likelihoods into the entropy drop gives the g-integral of

    p ψ(δt)+(1−p) ψ(−δt)−ψ(δMt).

On [−δ,δ] the second derivative is between 1/(1+δ) and 1/(1−δ). Subtract the respective quadratic functions and use convexity and concavity to get (7). The lower bound extends to δ=1 by continuity. Summing expected drops gives exactly log 2−E H(Mₕ). Entropy here accounts for the observed information. There is no entropy term in the payment.

In both comparisons below take sign(0) to be either +1 or −1. First the comparison u=δ sign(M) has ℓ=2δ²(1−|M|)≤2δ²(1−M²). Since I(δ)=I(−δ)>0, (7) gives

    Rₕ ≤ 4(1+δ) log 2 / I(δ)                                      (8)

uniformly for finite or infinite lives and arbitrary μ. If I(δ) were zero the two shifts of a probability measure would agree, implying invariance under a nonzero translation, which is impossible.

For the sharp upper bound in (2), compare with the causal act

    u = δ sign(M)/max(|M|,√δ).

Its magnitude lies in [δ,√δ]. Where |M|≥√δ the first square on the second line of (6) vanishes. Else that square is at most δ² while (1−M²)u²≥(1−δ)δ. Thus everywhere

    ℓ ≤ (1−M²)u²/(1−δ).

The limit I(u)/u²→J holds uniformly over this shrinking act range. Equation (7) yields ℓ≤[2+o(1)]d(M,u)/(Jδ²). Sum along the actual observations to obtain the upper constant 2 log 2, for any life length. The comparison is only a witness for the upper bound.

For the lower bound, any policy with total expected loss R satisfies

    R ≥ Σᵢ E[(δ−uᵢ Mᵢ₋₁)²] + 2(1−δ)[log 2−E H(Mₕ)]/(Jδ²).           (9)

Use the upper bound in (7), I(u)≤Ju² and (6). Also

    hδ² E(1−Mₕ²) ≤ R

by the first line of (6) and the monotonicity of E Mᵢ². For policies approaching the optimal loss one can take R=O(1/(Jδ²)). Hence when hJδ⁴ tends to infinity the terminal sign variance tends to zero in expectation. Entropy then tends to zero in expectation by boundedness and continuity. Equation (9) proves the matching constant. Infinite sums follow by truncation, since every term of expected loss is nonnegative and the same upper comparison works for all horizons.

A necessary consequence for any sequence achieving the sharp constant is

    Jδ⁴ Σᵢ E[(1−uᵢ Mᵢ₋₁/δ)²] → 0.

This is a cumulative constraint. It does not determine a unique first departure or require division by a posterior mean at a tie.

## 5. A nonvanishing first departure at fixed tie strength

For a fixed δ>0 and a density f, the first acts of optimal policies stay away from zero as h grows. Write Rₖ(M) for the best loss over k more places when the current sign mean is M. This function is concave as the infimum of prior-linear losses of fixed executable rules, and Rₖ(±1)=0. Therefore

    Rₖ(M) ≥ (1−|M|) Rₖ(0).

Starting at the fair tie, the first read obeys E|M⁺|=δ ∫ g|t|. The integral is the total variation distance T(u) between the two shifts. The first loss is δ²+u². A deterministic optimal first u therefore satisfies

    δ²+u² ≤ Rₕ(0)−Rₕ₋₁(0) + δ T(u) Rₕ₋₁(0).

The optimal loss at zero is increasing weakly in h by truncation and bounded by (8), so its increments tend to zero. Write R∞ for its finite limit. Translation continuity in L¹ gives continuity of T and T(0)=0. Thus no sequence of such first acts can approach zero.

For finite J put L=√J R∞. At every subsequential limit r of the first magnitudes, r>0 and T(r)≤√I(r)<√J r by the strict translation bound in (3). Passing to the limit gives

    δ²+r² ≤ δ T(r) R∞ < δ L r.

Consequently L>2 and r/δ lies strictly between the roots of x²−Lx+1. The lim inf is itself a subsequential limit since magnitudes lie in [0,1]. Rationalizing the smaller root yields

    lim inf |u| > 2δ/(L+√(L²−4)).

The same argument allows an o(1) shortfall in the value of the chosen first act, with optimal continuation. For a randomized optimum the bound applies to almost every first act. None of these statements requires a direction to be prescribed at the initial tie.

## 6. Existence and eventual settling

For a density, finite optimal acts exist and the limit of the finite losses is also attained over the infinite life. Here are details to distinguish this from merely having an upper comparison.

Each finite Rₖ(M) is Lipschitz because the expected loss of any fixed rule is linear in the two sign probabilities, and losses in either sign are between zero and 4k. The pair of joint densities p₊,p₋ of the sign and the next landing is continuous in (M,u) in L¹ by translation continuity. Integrating Rₖ of the next mean amounts to integrating

    (p₊+p₋) Rₖ((p₊−p₋)/(p₊+p₋)).

Set the expression to zero at zero total mass. This function of the density pair is Lipschitz on the positive quadrant. Bound the change in total mass using boundedness of Rₖ, then multiply the change in mean by the smaller mass and use the triangle inequality. Thus the one-step expected loss with optimal finite continuation is continuous. Compact acts attain the minimum. The least minimizer is measurable since its being at most any fixed threshold is equivalent to equality of the restricted and unrestricted minima. Induction starts from R₀=0.

The increasing limit of Rₖ is finite and concave. It is continuous on the interior and continuous at both ends because the proof of (8) from any starting mean gives the bound 4(1+δ)H(M)/I(δ), which vanishes there. Convergence on the compact mean interval is uniform by monotonicity and continuity. The one-step expected loss functions therefore converge uniformly too. The limit solves the same one-step minimum equation with itself as continuation and admits a measurable minimizing act as above.

Use that act at each current mean. Iterating the equation gives expected cumulative loss through k plus the expected nonnegative limiting loss at the new mean equal to the initial limiting loss. The infinite sum costs no more. Truncation gives the opposite inequality for every rule. This proves attainment and also implies that any limit point of finite optimal first acts is optimal for the infinite life.

Every rule with finite infinite-life expected loss satisfies Σᵢ (uᵢ−ρ)²<∞ almost surely by nonnegativity. The same holds for Σᵢ (mᵢ₋₁−ρ)² by conditional mean optimality. Thus both the issued act relative to its cue and the posterior mean settle on the true tie. Even along finite optimal lives the expected number of acts with |uᵢ−ρ|≥ε is bounded by (8) divided by ε², uniformly in the life length.
