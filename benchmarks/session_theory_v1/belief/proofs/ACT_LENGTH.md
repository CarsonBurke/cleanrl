# An act length from the variation in a one-turn read

A local Hessian can give a losing step even in a one-turn sure body with a strictly concave reward. Gaussian action noise supplies a different fact. A supplied change of the mean acts by an exactly known likelihood ratio. The spread of a read, after its known dependence on the act is removed, bounds every unmeasured term in that contrast. The resulting lengths below maximize lower bounds. There is no general equality with the Bayes-optimal length.

The most usable versions are (5) with the true smoothed slope, (8) with the true smoothed bend and (11) with an arbitrary fitted bend. All require a conditional uncertainty statement or an explicit transfer charge. Section 6 gives the correction for a wrong critic and §7 partitions a paired forward/backward measurement on real rows.

The [companion checks](AstraActLengthChecks.mjs) use Gaussian polynomial moments, a finite three-place chain and 7,560 comparisons of the formulas at specified lengths. They check the arithmetic, not the unknown errors on a real tape.

## 1. Scope and two failures of a local Hessian

Hold the rule p fixed. At a place, let the mean command be m and raw command y=m+σZ with independent standard normal components of Z. Physical clipping follows this command. A change along unit direction v replaces m by m+σtv, 0≤t≤t_box. The upper end is just the feasible end on this ray, which may be zero. If a proposed vector is clipped coordinatewise, use its actual displacement, not the original direction. A supplied direction can depend on pre-command information. It must not depend on the same fresh actuator innovation used for grading.

Let Y=r+h(next), h a fixed function of sufficient state including time. Terminal h is zero. Write D_h(t)=E_q Y−E_p Y for a change of this command alone. The same law of the outcome given raw command must apply before and after the change. For h=V^p, D_h is the true held-rule advantage. The total expected gain from simultaneous changes q is the sum of these true advantages under q's visits. In a learning process a claim about the frozen continuation is different from a claim about what future writes earn.

For twice differentiable smoothed payoff with downward Hessian H and initial slope g, a displacement d has exact gain

    g′d − d′[2∫₀¹(1−u) H(m+ud) du]d / 2.

Even when H(m)>0, the step H(m)⁻¹g needs the bracket's quadratic form along d to be at most twice the initial one to be safe. Its value at u=0 does not establish this.

**An exact bounded example.** For this example only, noise is ±.1 with equal chances. At old mean zero compare two one-turn rewards on [−1,1],

    r₀(y)=y/2−y²/2,       r₁(y)=r₀(y)−4(y⁴−.06y²+.0005).

They agree at both old acts, have identical old level −.005 and miss standard deviation .05, and both are strictly concave even before averaging. The second derivative of r₁ is −.52−48y². At mean x over the whole move the two gains are x/2−x²/2 and x/2−x²/2−4x⁴. Both have g=.5 and H=1 at zero. The Newton step .5 gains .125 on the first and loses .125 on the second. The second has its top at .25. Every old row can be right and still leave this unresolved.

**Equal Gaussian moments.** Take σ=.1 and no physical clipping in this example. For K_n(y)=σⁿ He_n(y/σ) with probabilists' Hermite polynomials, E K_n(x+σZ)=xⁿ. Compare

    r₄(y)=r₀(y)−K₄(y),      r₆(y)=r₀(y)−K₆(y)/(√30 σ²).

They have the same initial slope and bend as before and identical old variance σ²/4+σ⁴/2+24σ⁸ by orthogonality. Their raw second derivatives are at most −1+12σ² and −1+180σ²/√30 respectively, both negative. The .5 step gains .0625 and about −.16027. Full Gaussian observations can distinguish these laws. The named moments cannot.

## 2. What a place and its own act noise tell us

Condition throughout on the old place. Set z=v′Z and R_t=exp(tz−t²/2). For Y square integrable, a change of Gaussian density gives

    D_h(t) = E[(R_t−1)Y],
    a = E[zY] = σ g_v,          b = E[(1−z²)Y] = σ² H_v,         S²=Var Y.       (1)

Here g_v and H_v are the slope and downward bend in physical mean units of the actual *averaged* one-turn read. They need not equal a model derivative or a secant at ±σ. No derivative through a discontinuous landing is required. A common state baseline can be subtracted from Y, in particular h(here).

The functions 1,z,z²−1 are orthogonal with squared norms 1,1,2. Their inner products with R_t are 1,t,t² and E R_t²=exp(t²). Orthogonally project both sides of the inner product in (1) and use Cauchy. Put

    s₁²=S²−a²,             B(t)=√(exp(t²)−1−t²),
    s₂²=S²−a²−b²/2,        C(t)=√(exp(t²)−1−t²−t⁴/2).

Then simultaneously at every feasible length,

    |D_h(t) − a t|              ≤ s₁ B(t),                                   (2)
    |D_h(t) − a t + b t²/2|     ≤ s₂ C(t).                                   (3)

For a supplied t>0 these bounds are sharp over unrestricted square-integrable reads with the stated moments. For instance set the zero-mean unknown residual to minus its allowed norm times the normalized remainder of R_t after the same projection. Additional structure such as clipped physical outputs or a bounded reward can only tighten the comparison. Sharpness at each t does not say that the same read realizes every adverse remainder at once.

Two useful improvements are free in population. First, replace Y by E[Y | z,place] for a supplied direction. Second, when using all first and second derivatives, remove the full multivariate projection from Y. The remaining variance in (3) becomes

    S² − σ² ‖g‖² − σ⁴ ‖H‖_F² / 2,

where g,H refer to the entire smoothed action read. Use either this projection of the full read or the one-dimensional projection of its conditional mean, avoiding double subtraction. Its known contrast is still a t−b t²/2 along v. This avoids billing independent fluctuations in other motors as unexplained variation. One observed row is not a conditional variance estimate.

## 3. A closed length using the slope and spread

Suppose a>0. Since 2(exp(x/2)−1)²−(exp(x)−1−x) has derivative (exp(x/2)−1)² and vanishes at zero,

    D_h(t) ≥ a t − s₁ B(t) ≥ a t − √2 s₁(exp(t²/2)−1).                       (4)

Write W for the principal nonnegative Lambert W function, W(x) exp(W(x))=x. Differentiating the right side gives its unique maximizing length for s₁>0,

    t_L = min{t_box, √W(a²/(2s₁²))},             length = σ t_L.               (5)

It is strictly profitable for the read if the ray is open. For s₁=0 the read is linear in mean shift. For a quadratic with downward bend and no unexplained variation the small-displacement limit is g_v/H_v. Formula (5) is conservative for a globally known quadratic.

A guarantee on the approximation is possible. Let α=(2/3)^(1/4)≈.903602. Then √2(exp(α²t²/2)−1)≤αB(t). On squaring, the ratio of coefficients at t^{2k} for k≥2 is 2α^{2(k−1)}(1−2^{1−k}). It is at most one for k=2,3,4 and at most 8/9 thereafter. Thus the right side of (4) at t_L is at least its value at αt, hence at least α[a t−s₁ B(t)] for every feasible t. This compares guarantees based on moments. It gives no such fraction of unknown actual maximum pay.

## 4. A closed length using the bend as well

Use a>0, b≥0, s₂>0. Define the dimensionless number T from the third and higher terms,

    T²=2 W(a/(√6 s₂)),          equivalently a=(3/√6)s₂ T² exp(T²/2).           (6)

In this note T in (6) is a derived length scale, not a time. The Taylor series gives C(t)≤t³ exp(t²/2)/√6. Thus for 0≤t≤T,

    D_h(t) ≥ L(t)=a t−b t²/2−s₂ C(t) ≥ P(t)=a t−b t²/2−a t³/(3T²).            (7)

The cubic attains its feasible maximum at

    t_B = min{t_box, 2a/(b+√(b²+4a²/T²))},       length = σ t_B.              (8)

The unconstrained positive root lies at or below T. If b<0, use min(t_box,T) instead, since this very cubic is increasing up to T. The nonnegative-bend comparison below need not hold for b<0. At s₂=0 the quadratic is exact under the supported shifts. Its positive maximizing length is a/b for b>0, subject to the box, or the feasible endpoint for b≤0.

**Half of the sharp moment guarantee.** For b≥0 the value of P at (8) is at least L(t)/2 for every feasible t. To prove it, write x=t². Since C²≤t² B²/3 by the series,

    C′(t)=t B(t)²/C(t) ≥ √3 B(t) ≥ √(3/2) (3/5)t² exp(3t²/10).

The second inequality follows by comparing coefficients in B², using k(k−1)(3/5)^k≤2 for k≥2. The largest left side occurs at 4 and 5. By (6), L decreases past √(5/3)T. It suffices to consider t²≤5T²/3. Then 2t/3≤T and

    P(2t/3) − (a t−b t²/2)/2 ≥ a t/486 + b t²/36 ≥ 0.

Thus P(t_B)≥L(t)/2. No length is selected by evaluating candidate outcomes in a body.

## 5. A finite secant or any fitted quadratic can be graded

The true g,H in (1) may be unknown. Fix arbitrary c, ĝ and symmetric Ĥ before this row's Gaussian innovation. Use the old conditional residual

    E = Y − c − σ ĝ′Z + σ² (Z′ĤZ − tr Ĥ)/2,
    â=σ ĝ′v,                   b̂=σ² v′Ĥv.

The fitted polynomial's exact contrast under the shift is ât−b̂t²/2. In particular Ĥ can be a finite secant or a poor forecast. If u bounds the conditional standard deviation of E, the actual one-turn contrast satisfies

    D_h(t) ≥ ât − b̂t²/2 − u √(exp(t²)−1).                                 (9)

Indeed Cauchy applies to E and R_t−1. A conditional RMS upper bound suffices. There is no independence assumption between E and the issued action. Only the forecasting coefficients are fixed beforehand. The error of the entire fitted polynomial is charged.

To turn this into a length, suppose a=â−u>0 and u>0. Since 4 tanh(x/4)≤x for x≥0,

    √(exp(t²)−1) ≤ t(1+exp(t²/2))/2 ≤ t+t³ exp(t²/2)/4.                      (10)

Put

    T²=2 W(2a/(3u)),        t_F = min{t_box, 2a/(b̂+√(b̂²+4a²/T²))}.         (11)

For b̂≥0 this maximizes the same cubic as (7) with b=b̂ and the new a,T. For b̂<0 use min(t_box,T), as in §4. At u=0 the polynomial gives the exact contrast. If â≤u and b̂≥0, (9) by itself certifies no positive length.

Again for b̂≥0 this cubic earns at least half of the floor in (9) at any feasible t. The proof of §4 goes through with C replaced by √(exp(t²)−1)−t, coefficient u, and derivative lower bound

    t exp(t²)/√(exp(t²)−1)−1 ≥ exp(x/2)−1 ≥ .45 x exp(.3x),     x=t².

The first inequality uses exp(x)−1≤x exp(x). For the second, differentiate exp(.2x)−exp(−.3x). Weighted AM–GM bounds the derivative below by (1/3)^.6(.75)^.4>.45. By (11), a=(3u/4)T² exp(T²/2), giving the same cutoff √(5/3)T and the same polynomial comparison.

## 6. What is still missing from a wrong critic

Let δ_j=r_j+h(X_{j+1})−h(X_j) on a held walk, m_j=E_p[δ_j | X_j]. After the command at i let the actual continuation use p. Put

    M_i(z)=E_p[Σ_{j>i} δ_j | X_i,z] = E_p[Σ_{j>i} m_j(X_j) | X_i,z].

The second equality follows by conditioning before each subsequent command. The true advantage of changing this command and then following p is exactly

    A_p(X_i,q) = D_h(t) + E_p[(R_t−1) M_i(z) | X_i].                         (12)

The sum of later misses telescopes to the remaining pay less h(X_{i+1}). Its conditional expectation at that landing is V^p−h. The correction to a in (1) is the expected product of z with the later sum. For b use 1−z² instead of z. These are precisely the associations on the old walk that carry the response of later visits to the present command.

If Δ bounds the conditional standard deviation of M_i(z), subtract Δ√(exp(t²)−1) from any one-turn guarantee. In (9) one may simply increase u by Δ, recompute a and apply (11). In (4) one may use a−Δ and s₁+Δ when a>Δ, by √(exp(t²)−1)≤t+B(t). Another option is to use Y plus the later sum directly in (1), though its variance can be large. The aggregate spread of all misses should not be treated as the part predictable by this particular action.

A useful aggregate check is

    Σ_i E Var[M_i(z_i) | X_i] ≤ Var_p(Σ_j m_j(X_j)).                         (13)

For a fixed direction field, centre each M_i by its own conditional mean. By sufficiency, these are the orthogonal martingale increments from revealing z_i between the past and the rest of turn i for the random variable Σm_j. Earlier m_j are already known. Extra randomness and unused actuator directions account for the inequality. The square of the error in a plus half the square of the error in b is bounded by the corresponding variance on the left, by orthogonal projection. With centred successive conditional operators of norm at most α<1, the right side is at most (1+α)/(1−α) times Σ Var(m_j). To see this, each covariance at lag k is at most α^k times the product of the two standard deviations. Sum using twice the product at most the sum of squares. A fading physical displacement alone does not establish that operator bound.

**Small failure.** At mean zero let A be symmetric clipped Gaussian, immediate pay cA, landing X=+A in one body and −A in another. Thereafter pay 2cX/N on each of N forced turns. Use h=0. Both bodies have identical old place marginals and conditional miss fields, with subsequent misses uniformly small for large N. A positive shift actually gains 3c E_q A or −c E_q A. The association of the initial noise with later misses separates them. The local spread alone cannot even certify the sign.

If the true advantage is nonnegative at every place reached by the changed policy, total gain is nonnegative whatever the visits do. At population level full Gaussian support on a finite clock makes the new visits absolutely continuous with respect to the old visits under common dynamics. A finite tape does not give the conditional statements almost everywhere. Estimates pooled from one walk require a transfer law, a coverage argument or an explicit error charge. The moment formulas are not confidence intervals for fitted quantities.

## 7. What a paired measurement actually measures

For two supplied policies q₊, q₋ and a fixed h, abbreviate their conditional one-turn contrasts by D₊,D₋. Let d₊,d₋,d_p denote visits summed over the life, or all normalized by the same length if reporting rates. Let Δ₊,Δ₋ be the physical pay changes in corresponding units. Put subscripts e and o for the even half-sum and the odd half-difference of each pair. The fixed-level identity Δ_q=d_q D_q+(d_q−d_p)m gives

    Δ_e = d_p D_e + (d_e−d_p)(D_e+m) + d_o D_o,
    Δ_o = d_e D_o + d_o(D_e+m).                                            (14)

A substantial negative even term need not be local curvature.

**A visit effect alone.** Two turns, old means zero, no noise. First act a pays a and lands at x=a. Last act b pays (2−20x)b. Both local action values are affine. The direct slope with multiplier t issues a=t and b=t(2−20x). Hence J(t)=t+t(2−20t)². At ±.1 the forward and backward gains are .1 and −1.7, the odd and even parts .9 and −.8. The entire even effect is d_o D_o. The forward endpoint still has derivative +1. At +.2 the gain is 1. All these commands are feasible. In this example even the forward slope direction is right at every reached state.

**Unequal movements at a motor face.** Suppose the current mean is +1 at the upper limit and the proposed direction points outward. The positive change is clipped to zero while the negative change moves the mean inward. With pay equal to the final issued act, the positive gain is zero even with a subsequent Gaussian disturbance and another clip. The even and odd changes are equal and opposite. This apparent bend can be first order in the requested size and the visits need not move at all.

**An old-row decomposition.** At each old place let u₊,u₋ be the actual changes of the two means after command clipping, divided by σ. Both are determined before the fresh Z used in this estimator. Put R_±=exp(Z′u_±−‖u_±‖²/2). Then

    L_±=Σ (Z′u_±) δ_h,
    N_±=Σ (R_±−1−Z′u_±) δ_h.                                              (15)

In expectation L is the local tangent, including the effect of unequal displacements. N is all the nonlinear change in the one-turn read on the old places. One may subtract any pre-command linear function of Z from δ_h inside N without changing its expectation. Thus the even half of L separates the first-order face term, the even half of N measures local nonlinearity, and the measured Δ_e less their two means leaves the two visit terms of (14). The residual is sensitive to a wrong h. No product of act ratios is required for this diagnostic.

If the actual displacements are symmetric and both have six-act RMS .03 at a place with σ=.1, then ‖u‖²=.54. The standard deviation of the even likelihood weight is √(cosh(.54)−1)=.38649 and of the odd one √sinh(.54)=.75275. C(√.54)=.17380 in (3). These are conditional weight scales, not episode standard errors. A global RMS cannot be substituted inside an exponential at individual places.

When the raw commands are unavailable, condition both R and Z on the actual clipped command, assuming the physical read depends only on it. On an interior coordinate the raw Gaussian is observed. At the upper face use the normal upper-tail ratio at the old and new means and the old conditional mean φ(c)/(1−Φ(c)) for the standard innovation, with c=(1−m)/σ. At the lower face use the lower-tail ratio and −φ(c)/Φ(c), c=(−1−m)/σ. Multiply density ratios across independent coordinates. This can also reduce variance.

If an actor direction was selected on these same rows, the one-row change-of-measure identity for a fixed direction cannot justify a post-selection comparison. A pre-command direction may use an independent auxiliary random variable. A fresh held-rule tape gives an ordinary evaluation. All formulas concern a held continuation unless the state, write and action law of the entire learner are carried in the comparison.
