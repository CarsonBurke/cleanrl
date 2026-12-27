> Independent review: the rate (1) holds. The selected-neighbour bound (2) holds with one repair: the sentence on the Bayes predictor needs the event E, the selection and both readings to be in the history.
> Scope: the constants in (2) are not uniform in dimension (the proof's own factor is about 2e11 at 23 inputs), so it gives an order in h and no usable number. The anchor must be fixed beforehand, which a life's current state is not.

# Two real readings separate a latent boundary from a rough Gaussian field

**By hand.** No contact indicator is needed, even for the exact posterior in this two-site experiment. Two bodies can have identical covariance at *every* pair of inputs. In one, knowing the whole body map still leaves a strictly positive variance for the derivative of its smooth part. In the other, two sufficiently close values determine that derivative to an expected posterior variance going to zero. This distinction arises from higher moments of a **single fixed body**.

## Model and exact posterior

Let g be a centered stationary Gaussian Matérn field on Euclidean inputs with kernel A(1+κ_s d) exp(−κ_s d). Add an independent offset b on each cell of a stationary isotropic Poisson hyperplane partition, with independent N(0,B) levels. The probability of a separating plane on a segment of length l is p=1−exp(−κ_r l), as derived in AstraRoughSlope.md. All A,B,κ_s,κ_r are fixed positive numbers. The task is to infer T, the directional derivative of the actual response at x along a unit vector v. At fixed x this equals the derivative of g almost surely. We observe f=g+b at x and x+lv with no noise. The geometry is fixed before drawing this pair. This is a conditional calculation on records when the pair exists, not permission to take a second branch.

Set Z=(f(x+lv)−f(x))/l, U=(f(x+lv)+f(x))/2 and σ²=Aκ_s². Write S=(1+κ_s l) exp(−κ_s l), c=σ² exp(−κ_s l). Given the hidden separation indicator i in {0,1}, the two observations are independent centered normals,

    Var(Z | i)=v_i=2A(1−S)/l²+2iB/l²,
    Var(U | i)=w_i=A(1+S)/2+B(1−i/2).
    Cov(T,Z | i)=c,      Cov(T,U | i)=l c/2,      Var(T | i)=σ².

These identities follow by symmetry of the two marginal variances and differentiating only the smooth kernel. Write φ_v for a centered normal density of variance v. Before observing any contact label the weights are

    q_0=(1−p) φ_{v_0}(Z) φ_{w_0}(U),        q_1=p φ_{v_1}(Z) φ_{w_1}(U),
    π_i=q_i/(q_0+q_1).

The conditional mean and variance are

    m_i=c Z/v_i + l c U/(2w_i),       s_i=σ²−c²/v_i−l² c²/(4w_i),
    m=π_0 m_0+π_1 m_1,               s=π_0 s_0+π_1 s_1+π_0π_1(m_0−m_1)².

The probable crossing is accounted for by the observation itself. There is no threshold in the readout. Computing these two-site conditionals is constant work once the distance and observations are given. The labels are the two possibilities of a random partition, not a list of policies. Reusing independent labels for overlapping pairs is **not** a belief over a fixed body.

## Sharp rate for this experiment

The minimum expected squared error is

    E s = [(4/3) A κ_s³ + κ_r A κ_s²] l + O(l² log(e/l)^(3/2)).           (1)

In particular the leading constant is independent of the fixed positive size B of the offsets. The statement is not uniform as B vanishes.

To prove it, telling the indicator can only improve risk. Its risk is (1−p)s_0+p s_1. Expansion gives v_0=σ²(1−2κ_s l/3+O(l²)) and c=σ²(1−κ_s l+O(l²)). Thus s_0=(4/3)σ²κ_s l+O(l²) and s_1=σ²+O(l²). This gives the lower bound including its constant.

For an upper bound discard U. Its removal raises the told-indicator risk by O(l²). The cost of hiding the indicator when using Z alone is

    c² (1/v_0−1/v_1)² ∫ z² f_0(z) f_1(z)/(f_0(z)+f_1(z)) dz,

where f_0=(1−p)φ_{v_0}, f_1=pφ_{v_1}. The prefactor stays bounded. The integrand is bounded by z² times either density. Since p=O(l) and v_1≥2B/l², f_1≤C l². Integrate this bound to |z|≤√(8 v_0 log(e/l)). The contribution is O(l² log(e/l)^(3/2)). The remaining integral of z² f_0 is O(l⁴ √log(e/l)) by the Gaussian tail formula. This proves (1). The split is only part of the proof.

By contrast, the uncorrected secant has expected square error asymptotic to 2B κ_r/l. Every fixed linear read of the two sites has the same risk as under the Gaussian sum with covariance A S+B exp(−κ_r d). Under that Gaussian model even all sites leave the nonzero spectral floor of AstraRoughSlope.md. The two-site posterior above beats that linear floor using the non-Gaussian law.

## What can be inferred from less

For independent cell levels of finite variance without a known law, at six fixed collinear inputs x+jlv, j=0,…,5, consider the median of the five consecutive secants. Smooth derivative increments have variance at most 4Aκ_s³ times their distance, by differentiating the kernel on the line. Each smooth secant has squared error O(Aκ_s³l), by averaging that bound. If at most two intervals contain planes, at least three secants are smooth. Their largest absolute error bounds the median error. Otherwise, bound the squared error by twice the sum of the five smooth squared errors plus twice the sum of the five offset differences squared divided by l². Given the planes each offset difference has second moment at most 2B. Three contaminated intervals need at least three planes, an event of probability ≤(5κ_r l)³/6 by the third factorial moment. Thus the median risk is O((Aκ_s³+Bκ_r³)l). This is a comparison for the proof. The exact posterior under the stated Gaussian cell law needs only the first two values.

A slope normal to the directions of the recorded pairs is not covered. Conditioning on an adaptively selected pair can change the prior crossing probability and the regression of the gradient on the past. Formula (1) is the Bayes risk for two fixed inputs only. A body can also have continuous kinks with no order-one jump. Evidence for the error variance of a Gaussian model alone does not settle this distinction.

For cost and belief, the key implication is that a rank bound on the *linear* posterior correction is a bound within that representation. Even complete knowledge of the covariance on the body need not give the information actually available to a nonlinear update. The construction gives a strict counterexample to inferring the worth of a real row for the act slope from its covariance alone.

## A neighbor chosen by what the life saw

The sharp constant in (1) has a selection caveat. Its order survives a surprisingly strong choice of neighbor. Keep a fixed externally specified anchor x. On an event E, a neighbor y at any distance 0<r≤h may be selected using values, including all past observations. The direction u=(y−x)/r is random and the target is T_u=∇g(x)·u. Use the very same formulas m,s with r in place of l, even though they need no longer be conditional moments. For h sufficiently small,

    E[1_E ((m−T_u)²+s)] ≤ C h.                                           (2)

Constants may depend on dimension and all fixed parameters. Thus the optimal Bayesian predictor based on the actual history on E has no larger integrated squared risk. The bound on the reported variance does not assert conditional calibration. On a rare event the conditional bound divides by Pr(E). The fixed anchor and directional target matter.

**Proof.** Put G=|∇g(x)|, D_h=sup_{|z−x|≤h}|∇g(z)−∇g(x)|, M=sup_{|z−x|≤1}|∇g(z)|, F=f(x). Then E D_h²≤C h and E M²<∞. Indeed on grids of mesh h 2^(−j) in the small ball, O_q(2^(jq)) parent edges have Gaussian increment variances O(h 2^(−j)). Integrating a Gaussian union bound gives the L² norm of their maximum O_q(√(h 2^(−j)(j+1))). Sum from the anchor down to the continuum using the continuous gradient version.

For endpoints in the same cell, |Z−T_u|≤D_h. Since w_1<w_0, the posterior formulas give π_1≤min(1,C r² exp(Z²/(2v_0))). On |Z|>max(1,1.1G) one has 1+Z²≤242D_h². Otherwise use min(1,z)≤z^(2/3) for nonnegative z, and v_0≥0.9σ² for small h. As (2/3)·1.1²/0.9<1 and G²/σ² is chi-square with dimension-many degrees of freedom, the second region contributes O(h^(4/3)) to the expectation of π_1(1+Z²). The first region contributes O(h). On this same-cell event

    (m−T_u)²+s ≤ C [D_h² + h + h²(F²+M²) + π_1(1+Z²)],

by c/v_0=1+O(r), c/v_1=O(r²), U=F+rZ/2 and the displayed variance formula. This bounds the first half of (2).

For any other cell intersecting the ball, let J be the difference from the anchor offset. Almost surely J≠0 and 1/r≤(|Z|+M)/|J|. The posterior odds, using U=F+rZ/2, give π_0≤min(1,C r^(−2) exp(−aZ²+d F²)) for fixed positive a,d and small r. Substitute the bound on 1/r. The exponential dominates the polynomial as soon as Z² exceeds a sufficiently large constant times 1+M²+F²+log₊(1/|J|), giving the same latter order as an upper bound for π_0 Z² everywhere. Also r|Z|≤r M+|J|. Consequently

    (m−T_u)²+s ≤ C [1+M²+F²+J²+log₊(1/|J|)].

Here log₊ denotes the positive part of the log. Given all plane locations, each such J is N(0,2B), so the right-hand side has uniformly bounded expectation for each cell. The number N of planes hitting the ball has Poisson mean 2βh with β=κ_r/E|u₁| for a uniform random normal u. There are at most 2^N−1 other cells, in expectation at most exp(2βh)−1. Summing proves (2) without an independence requirement on the selection. At a boundary use one of the adjacent cell assignments fixed consistently.

For an example showing the possible change of constant, suppose the two neighbors x±hv are available and only the one of larger absolute increment is used. Orient its estimate back to the same derivative. Exactly one plane cuts the segment with probability 2κ_r h+O(h²). Conditional on that, the jump dominates the smooth increments in the limit and the selected mean tends to zero. The derivative retains its prior second moment σ² under the plane event. Fatou's lemma, using a common nonzero Gaussian jump and smooth field, gives liminf risk/h≥2κ_r σ². That already exceeds (1) for κ_r>4κ_s/3. No conclusion about using both values follows from this example.
