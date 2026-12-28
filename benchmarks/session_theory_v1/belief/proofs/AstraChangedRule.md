# What a whole change of the rule can teach

The distinction is **what one action size can tell apart**. How the noise grows with the action is insufficient to decide whether acting on a draw works. Here a full action and a smaller action read the same two unknown weights in different proportions. Comparing sizes cancels one weight while retaining the other. Repeating one size cannot do this, even with adaptive signs.

This is a single known law. The results concern the value of a supplied finite change, the price of recording only a scalar, and the cost of acting on a posterior sign. The calculation does not supply candidate changes to an agent. The code in the precision proof is a capacity witness only.

## Body and score

Choose k≥2, c=1/(2k), g=1−c and 0<ε≤c. At birth fix independent fair signs θ_i and independent U_i uniform on [−ε,ε], independent of the signs, for i=1,…,d. All are kept for life. Commands are in [−1,1]ᵈ. The place holds the last k−1 commands, initially zero. Including the latest command a_t, define

    r_ti = product of the latest k commands in coordinate i,
    Y_ti = r_ti³(U_i+θ_i r_ti²),
    pay_t = Σ_i Y_ti − c‖a_t‖².

There are T turns and N=(T−k+1)₊ turns with potentially informative responses. The observation is either all the Y_ti or their sum, with precision specified below. The command cost is known. The return is the sum of actual pay. Loss is shortfall in expectation from the controller told all the weights at birth. Best uninformed value means the supremum of expected return. No new hidden quantity or sensor noise is drawn on a turn.

For a single coordinate put B=θU. Whatever the signs of the commands,

    Y ≤ |r|³ |r²+B| ≤ (1+B) r²,

since |s+B|≤1+B on [0,1] for B≥−1/4. Every participating squared command is at least r². So the first k commands earn at most (1+B−kc)r_k²≤1/2+B in total. Each later turn earns at most g+B. Full magnitudes with each rolling sign equal to θ attain all these bounds together. Thus the expected told value is d[1/2+(N−1)g] if N≥1. With T<k everyone can rest and earn zero.

## 1. Finite change versus all local derivatives

**One coordinate, exact observation.** When T≤k the best uninformed rule rests. For T≥k+1 its first k magnitudes are uniquely

    √ε, 1, …, 1.

The initial signs do not matter. The kth response discloses θ and U almost surely. Each later command has unit magnitude with sign chosen to make its product sign θ. Total expected loss is g+cε. The physical memory k sets how long the attempt takes. No command in isolation starting from rest teaches anything.

To prove it, fix any private coins. There is no information before the kth command. Let x_i=a_i² for i=1,…,k in this scalar proof, D=∏_{i=2}^k x_i, P=x₁D, h=min(P,ε). The first k turns give expected pay −cΣ x_i. If P>0 the normalized answer is X=Y_k/r_k³=U+θP. The two possible uniform intervals overlap unless P≥ε. On the exclusive part, of probability h/ε, the sign is known and B is uniform on [ε−2h,ε]. On the overlap θ remains fair, with E[U|X]=X and |X|≤ε−P. With P=0 there is no answer.

On the overlap, even the best immediate expected payoff at k+1 is zero since |X|≤c. When informed the payoff there is at most D(g+B) by the preceding product bound. Therefore its expectation is at most D L(P), where

    L(P)=(h/ε)(g+ε−h).

Later pay has the common upper bound g per turn in expectation. Since Σx_i≥P+(k−1)D, the shortfall through k+1 from the proposed prefix and reply is at least

    (1−D)/2 + D[g−L(P)] + c(P−ε).

For P<ε, g−L(P)=(1−P/ε)(g−P)≥(1−P/ε)/2, so this is strictly positive. For P≥ε the lower bound is nonnegative and equality forces D=1 and P=ε. These choices attain all the bounds. Subtracting from the told value proves the loss. With separate exact coordinate readings the result multiplies by d, since observations of independent coordinates give no further information about this coordinate once its own responses and actions are given.

**A finite value read directly from the write.** At T=k+1 let b=D^(3/2). The exact return of any supplied prefix with the best response after reading it is

    −c Σ x_i + { [b(D+ε)−c]₊² − [b(D+ε−2h)−c]₊² }/(4ε b),                 (1)

with the fraction zero at b=0. To check it on the exclusive part, let u be the last command's squared magnitude. Where Du+B≤0 the best reading is at most εu. Else its ratio to u is b√u(Du+B), increasing on that branch. A positive net payoff is therefore largest at u=1. The earlier exclusive outcomes have unconditional density 1/(2ε) in B on the interval above. Integrating [b(D+B)−c]₊ on it gives (1).

The response requires only the sign when identified, the corresponding B, and the remaining physical product including its sign. Before the observation, P and D determine the whole actionable part of this write given the law. Expected squared change of the sign mean is h/ε. That alone misses D. Equally revealing readings can leave very different chances of acting on the answer. No claim of universal minimal sufficiency is intended.

In particular set all k initial commands to one shared weight z. Then P=z^(2k), D=z^(2k−2) and the first cost is z²/2. The continuation term in (1) is identically zero in a neighborhood of zero, while z=1 earns 1/2−c. All local derivatives of the **gain from the write** vanish there. The total score still has its negative quadratic curvature. At every k+1≤T<2k there is even an open neighborhood in the k separate commands where all later pay is optimally zero. The kth factor persists until the end and each later signal is at most (1+ε)|a_k|³ times the square of the current command. The flatness comes from the choice of doing nothing when the usable signal cannot repay effort, the positive part in (1). It is an existence result. The sign's information itself first changes at order 2k.

With T≥2k the exact real reading can even make the value discontinuous. As z tends to zero through nonzero values, the optimal value with this prefix tends to 1/2+(T−2k)g. The first k−1 subsequent signals are O_k(|z|³). The next k commands together with the signal at 2k have upper bound 1/2+B. It is attained in the limit because a full command at k+1 gives the second normalized answer U+θ z^(2k−2), distinct in coefficient from the first U+θ z^(2k). These determine θ and U. Full magnitudes and the right product signs from 2k attain the bound. At z=0 there is only a fresh life of T−k turns, worth zero if T=2k and (T−2k)g−c(k−1+ε) otherwise. Arbitrarily small exact answers and a completely missing answer differ here.

Thus one supplied change has a closed evaluation. For the last reply (1) takes just a product, sum and scalar operations. Nothing in the derivatives on the resting tape reveals this comparison without structure away from that tape.

## 2. What is lost by keeping one scalar

**Exact sums.** Let L* be the best uninformed loss when only ΣY is observed. For N≥1,

    d/2 ≤ L* ≤ 2gd.

The first k mean signals vanish and the later informed bound holds pointwise. For N≤2 resting proves the upper bound. For N≥3 take, solely as a comparison, a_{1i}=α, a_{2i}=s_i with s_i⁵=λ⁵ 2^(−i) and set the next k−1 commands to one. For 0<α,λ<1 the two first sums obey

    ΣY_{k+1} − ΣY_k/α³ = (1−α²) Σ_i s_i⁵ θ_i.

The finite signed sums are distinct. At k+2 the small commands have both left the product, so the informed payoff is attained thereafter. Sending α and λ toward zero leaves loss 2gd. The limiting zero commands would disclose nothing.

For fixed k, 0<ε<c and N≥3 the lower bound sharpens to 2gd−O_{k,ε}(1). Conditional on the commands before the first possible reading, write X=Σ r_ki³ U_i+Σ r_ki⁵ θ_i. If all coefficients vanish there is no information. Otherwise divide by the Euclidean norm of the vector of cubes. The normalized sum has variance ≤1+ε²/3 and its conditional density given the signs is bounded by 2/ε, uniformly in d. To see the latter let b be the normalized cube vector. If max |b_i|≥1/√2, condition on the other uniforms. Else the characteristic function of the noise is the product of sinc(εb_i t) with sinc(x)=sin(x)/x. For p≥2,

    ∫ |sinc x|^p dx ≤ √(7π/p)+2/(p−1) ≤ 8/√p.

Use |sinc x|≤exp(−x²/7) for |x|≤1 by the alternating Taylor bound, and 1/|x| outside. Hölder with exponents 1/b_i² on nonzero factors gives integral at most 8/ε for the product. Fourier inversion proves the density bound.

By the Gaussian entropy bound the first scalar gives at most C_ε=log[2√(2πe(1+ε²/3))/ε] nats about the signs. Hence the posterior sign means m_i satisfy Σ E m_i²≤2C_ε, by independence at birth and binary relative entropy at least m_i²/2. The expected signal at k+1, less the costs of the second commands, is at most

    Σ E[(|m_i|−(c−ε))₊] ≤ C_ε/[2(c−ε)],

since the product still includes a_{2i}. Charge commands 3 through k+2 against the signal at k+2 using the informed k-command bound, and later commands individually. This proves L*≥2gd−C_ε/[2(c−ε)]. The argument uses the persistence of U. A fresh independent noise draw would not cancel.

**Finite resolution.** For fixed k and 0<ε<c, let δ be a sufficiently fine absolute bin width and L=log₂(√d/δ). In the many-reading regime d→∞ with L=o(d), **(1+o(1))d/L scalar responses are necessary and sufficient** to recover all signs. The same leading lower bound applies to o(d) expected mistakes. With T≥k the loss has order

    d min{N, max(1,d/L)}.                                                      (2)

The matching algebraic record below is only a witness to capacity and return. It is not an agent proposal. With all d separate readings, fixed δ<2(1−ε) suffices to identify every sign on the first full product, for loss at most d. Thus the scalar and the record of components have genuinely different finite-precision costs. Here rounding is the only source of data about pay beyond the known effort. If exact pay is also revealed, the scalar precision bound does not apply.

Here is the key bound behind (2). Give an analyst the offsets U and all private coins. Before scalar reply j write w_i=r_i⁵ and D_j for the conditional expected squared change in the mean of the sign vector. Conditional variance of w·θ is at most δ²/4+d D_j, since the cell has width δ and ‖w‖²≤d. Successive changes of conditional means are orthogonal in expectation, so Σ E D_j≤d even for adaptive weights. Entropy of an integer observation is bounded by the Gaussian entropy at its variance plus 1/12, by spreading each integer uniformly over its cell for the calculation. Allowing for rounding and using Jensen, m replies convey at most

    (m/2) log₂[2πe (13/12 + 2d²/(mδ²))] bits.

Sign error fraction e needs at least d[1−h₂(e)] bits, where h₂ is binary entropy. For small m this forces many wrong signs, each costing a constant on a later turn. The matching record uses differences of four scalar replies to remove the same U coefficients at two sizes. Binary columns with a Walsh inverse recover the integer part exactly and small dyadic weights fill the fractional part. The proof, including the actual rolling products, the fine-resolution condition δ≤δ₀(k) and constants in (2), is in AstraStrokePrecision.md. AstraStrokeSum.md strengthens the exact-sum result to eventual equality 2gd as an infimum under its stated assumptions. AstraStrokeRay.md gives the O(k) formula for any supplied common displacement at any horizon.

## 3. What a full posterior sign costs

**One coordinate.** Use full command magnitudes with the sign of the first productive rolling product taken from the sign posterior. Update on the answer. Each later product can again have the currently drawn sign, by the choice of the latest command. If the first product is wrong the shortfall there is 2(1+θU). It is zero if right. Either answer identifies θ since |U|<1. Thus loss is exactly 1 in expectation for every N≥1 and also if the same sign is retained across repeats. At N=1 this costs 1/2 more than Bayes. At N≥2 it costs c(1−ε) more. Holding the wrong sign even after the disclosure would instead repeat the cost. With separate exact landings all d losses add.

**One exact sum.** Suppose each productive turn draws a sign vector independently of the true body conditional on the observed past, with its exact posterior law, and uses it as the vector of rolling signs. All commands have magnitude one. The following statement is for fixed 0<ε≤c and N≥1,

    [(1−ε)α_ε/8] d min(N,d) ≤ L_draw ≤ 4(1+ε)d min(N,d),
    [(1−ε)α_ε/(16g)] min(N,d) ≤ L_draw / L* ≤ 8(1+ε) min(N,d),                 (3)

where C=(1+ε)e√(2π)/(2ε), α_ε=1/[32(1+log₂ C)] and e in C is Euler's number. These constants are conservative. Bounded loss in N at fixed d can coexist with a ratio growing linearly in d.

For the upper bound let Z=θ+U. Every reading is the inner product of a sign vector with Z. Let S be the span of the earlier sign vectors. At most one sign mask of positive posterior probability can lie in S. If two, say f and h, did, the value (f−h)·Z would already be known. It is strictly positive for sign f and strictly negative for sign h, impossible under the same observations. Let p be the conditional probability of drawing a mask in S. The true and drawn masks agree with probability at least p². A mistaken coordinate costs at most 2(1+ε). Therefore expected row loss is at most 4(1+ε)d(1−p). The expected increase in dimension of S is exactly 1−p. Summing gives (3)'s upper bound. No independence across coordinates of the posterior is used.

**Why even adaptive signs can take order d replies.** The argument also applies at a common product magnitude b∈(0,1]. After dividing by b³ each reading is a projection of Z_b=U+b²θ. Grant the reader m≤d arbitrary successive projections of this vector, each chosen from previously observed replies and private coins. Orthogonalize them as they arrive, subtracting known components and normalizing. A redundant direction can be replaced by any fresh orthogonal direction, with the extra reading ignored if desired. This can only help. Fix the coins.

For a fixed sign vector the sequence of normalized answers y has density at most

    √binom(d,m) / (2ε)^m.

Indeed at a fixed output prefix the measurement rows are fixed, and at the full y they are orthonormal. Some m-column minor has determinant of magnitude at least 1/√binom(d,m), by the sum of squared minors. On each piece of answer space choose a maximizing minor measurably, breaking ties lexicographically. Hold the other offsets fixed. Change one offset to each successive output by ordinary elimination, permuting columns of the minor if necessary. The product of the absolute pivots is that determinant. Adaptivity contributes no derivative term since each next row is fixed at the previous outputs. More explicitly, partition by the chosen ordered column list, apply successive scalar substitutions with that piece's indicator inside the integral and integrate out the remaining offsets. Leading pivots are nonzero on that piece. The pieces are disjoint in output space. This proves the bound without a factor for the number of choices of minor.

The output is in the radius (1+ε)√d ball in m dimensions by orthogonality, of volume at most [(1+ε)√(2πe d/m)]^m. The volume times the density cap is at most (C d/m)^m. At each output any guess can cover at most 2^[d h₂(1/8)] sign strings within d/8 errors. Averaging over the 2^d equiprobable strings gives

    Pr(at most d/8 errors) ≤ 2^[−d(1−h₂(1/8))] (C d/m)^m.

Use the limiting factor one at m=0. For m≤α_ε d the last factor is ≤2^(d/4), by the choice of α_ε. For d≥5 success probability is then ≤1/2. Consequently before each of the first min(N,⌊α_ε d⌋+1) products at least d/16 coordinates are wrong in expectation. At full magnitude each such error costs at least 2(1−ε). For d<5 the very first expected loss d suffices. This proves the lower bound in (3). The ratio uses d/2≤L*≤2gd from Section 2.

**Scaling a sign.** If each issued magnitude is a fixed ρ, then b=ρ^k. The same rank argument for the lower bound applies even with exact readings and adaptive signs. At b²=ε each individual component of Z_b identifies its sign almost surely, but its projections still require Ω_ε(d) replies for small fractional error. Below that threshold even disclosing all of Z_b leaves optimal average bit error (1−b²/ε)/2. If ρ<1 persists after the signs are known, a correct product still loses on every productive turn after the first. Its loss there is at least (1−ε−c)(1−ρ⁵). Thus one literal size reduction cannot fix the shared-sum result.

This last obstruction does **not** cover centering the draw at a moving posterior mean and scaling deviations from it. Those magnitudes can differ between coordinates and across turns. Nor does it contradict the local linear reading in HOW_MUCH_TO_VARY.md. There the departure multiplies the parameter of interest and the additive error is fresh. Here a fixed magnitude makes a persistent nuisance indistinguishable in the reading from part of the desired signal. Only varying the signs leaves those coefficients in the same proportion.

## Repairs from the independent check

All three sections hold with their constants. These points limit what they say.

**Section 1.** The vanishing of all derivatives holds for k+1 ≤ T < 2k only. For T ≥ 2k with exact readings the value jumps at zero, so an arbitrarily small change already gains. The write's gain is exactly zero near rest, up to z = .72, .82, .86 for k = 2, 3, 4 at ε = .6c. This rests on three things: rest gives a product of exactly zero, the reply's signal is smaller than its quadratic cost when an earlier command is small, and the life is short. It survives a small smooth change of cost that stays curved at rest. It does not survive a small leak of θ into the reading when readings are exact: one tiny command then reveals θ. Finite precision restores the barrier when the leak is below the resolution. So the robust statement is a barrier at finite precision.

**Section 2 (precision).** The regime is δ ≤ δ₀(k), about 4e-4 at k = 2. The leading term is far off at modest size: d = 672 took 264 commands against d/L = 42. With exact readings one scalar costs less than twice the separate readings, so the growing price comes from rounding alone.

**Section 3 (draws).** The separation is one of order in min(N,d) at fixed ε. The constants are weak: at k = 2, ε = .25 the proved lower bound passes 2gd only when min(N,d) exceeds about 2,600. A wrong sign costs at least 1/4 at any size, so the lower bound holds for every fixed ρ in (0,1], also with a different fixed size per coordinate. Replace two sentences: a wrong sign is retained at no further cost only if it was right; and repeating one size cannot recover the signs in o(d) replies, though at b² ≥ ε about d independent replies do. The loss (1−ε−c)(1−ρ⁵) is per coordinate and can be sharpened to 1−ρ^(5k). A draw centred on the posterior mean and scaled down is not covered.
