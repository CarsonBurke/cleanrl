# Two lost payments for a sum of fixed product responses

Fix k≥2, c=1/(2k), g=1−c and 0<ε<c. There is a finite d₀ depending only on k and ε such that for every d≥d₀ and every finite T≥k+2,

    J_told − sup_π J(π) = 2 g d.

The supremum is **not attained**. Every uninformed policy falls strictly short of J_told−2gd, even with independent randomization.

## What is fixed and what can be read

At birth fix d independent fair signs θ_i and d independent uniforms U_i on [−ε,ε], all mutually independent. The agent knows this law. In turn t it chooses a vector a_t in [−1,1]^d and observes just the scalar y_t. With prehistory commands zero, put

    r_{t,i} = ∏_{j=t−k+1}^t a_{j,i},
    Y_{t,i} = r_{t,i}³ (U_i + θ_i r_{t,i}²),
    y_t = Σ_i Y_{t,i},                 pay_t = y_t − c ‖a_t‖².

Norms are Euclidean. J is expected total pay over turns 1 through T. Choices are measurable functions of the preceding actions and observations, with independent private randomness allowed. The pay reveals nothing further given the command and the scalar. J_told is the optimum with the fixed coordinates disclosed at birth and the same commands and payments. The comparison uses exact real observations throughout.

## The informed value and a family approaching the other value

Write A_i=1+θ_i U_i. For any product r in [−1,1],

    r³(U_i+θ_i r²) ≤ A_i r².

Indeed put s=|r|. The response is at most r² times s|s²+θ_i U_i|. This last factor is at most A_i when s²+θ_i U_i≥0 and at most ε<A_i otherwise. Also r_{t,i}² is at most each of the k squared commands in the product.

Charge the first k command costs against y_k. The net for coordinate i is at most (A_i−kc)r_{k,i}²≤A_i−kc. At each later turn charge the newest command and use A_i−c as the upper bound. An informed agent attains all these bounds by using unit magnitudes and choosing the signs to make every product from turn k on equal θ_i. Thus

    J_told = d[(T−k+1)−cT],
    L = J_told−2gd = d[(T−k−1)−c(T−2)].

For a witness that the supremum is at least L, take a_{1,i}=δ and a_{2,i}=s_i with 0<δ<1 and s_i⁵=λ⁵ 2^(−i), 0<λ<1. Use all ones on turns 3 through k+1. The two scalar observations then satisfy

    y_{k+1} − y_k/δ³ = (1−δ²) Σ_i θ_i s_i⁵.

The signed sums are distinct. At the first differing index its weight exceeds the sum of all remaining weights in this finite list. The observations therefore determine the signs. From turn k+2 on, each preceding set of k−1 commands has unit magnitudes. The current sign can make the product equal θ_i. Both y_k and y_{k+1} have expectation zero, and the resulting expected pay is

    L − c(dδ² + Σ_i s_i²).

Each positive δ,λ specifies one causal rule. Sending both to zero compares the pay of this family. It supplies no sign information to an agent actually using two zero commands.

## What matching L would require

Fix all private randomness first. The first k actions are fixed because y_t=0 for t<k. Turn k+1 can use y_k, and turn k+2 can use both scalars. We show that for all large d even J≥L is impossible. All bounds below are uniform in the fixed rule and in T.

Group y_{k+2} with the costs of actions 3 through k+2. Its coordinate deficits are

    Δ_i = A_i−kc − [Y_{k+2,i} − c Σ_{j=3}^{k+2} a_{j,i}²].

Add these deficits and all later deficits from the bounds A_i−c with the newest costs charged, calling the total Δ. All are nonnegative. With h=1/2−ε>0,

    Δ_i ≥ h(1−r_{k+2,i}²).

Use the sign of r_{k+2,i}, taking zero as positive, as a prediction of θ_i. A wrong sign implies θ_i r_{k+2,i}≤0. The corresponding response is then at most ε r_{k+2,i}², covered by the k costs since kc=1/2. Thus every mistaken sign costs at least h in Δ_i. In particular, writing M for the number of mistakes,

    M ≤ Δ/h,        #{i with |a_{k+1,i}|<1/2} ≤ 4Δ/(3h).                  (1)

Because E y_k=0, the accounting is exact,

    J−L = E y_{k+1} − c‖a₁‖² − c‖a₂‖² − EΔ.                             (2)

Set r_i=r_{k,i}, x_i=r_i³ and φ(v)=sign(v)|v|^(5/3), applied coordinatewise. The first scalar is

    y_k = x·U + φ(x)·θ.

For each i the total variation distance between the two laws of y_k given θ_i=±1 is at most r_i²/ε. Fixing the other coordinates gives a uniform interval of length 2ε|r_i|³ shifted by 2|r_i|⁵. Averaging can only reduce this distance. If r_i=0 the laws coincide. Consequently for any function F_i of that scalar bounded by |a_{2,i}|⁵ in magnitude,

    E[θ_i F_i(y_k)] ≤ |a_{2,i}|⁵ r_i²/ε.

This applies to r_{k+1,i}⁵ because k≥2. Put ρ=c−ε>0. If every r_i²≤ερ, the sign part of E y_{k+1} is at most ρ‖a₂‖² and the uniform part at most ε‖a₂‖². By (2), J≥L would force a₁=0. Then y_k=0 so E y_{k+1}=0, forcing a₂=0 as well. Neither observation would reveal any signs, contradicting EΔ=0 by (1). Hence

    ‖x‖ > (ερ)^(3/2) = η.                                                  (3)

## An elementary bound from the first scalar

Normalize y=y_k/‖x‖ and put X=x/‖x‖. Given any signs, y has density at most √d/(2ε), by conditioning on all uniforms except one with |X_i|≥1/√d. Also |y|≤(1+ε)√d, since |φ(x_i)|≤|x_i|. Write b_i(y)=r_{k+1,i}³ and F(y)=φ(b(y)). At fixed y the rule fixes F(y), and ‖F(y)‖≤‖a₂‖. Define C_d=log((1+ε)d/ε), using the natural logarithm.

For s>0 integrate the density bound over that interval, averaging over the fair signs at each fixed argument. Using cosh(v)≤exp(v²/2) gives

    E exp(s θ·F(y)) ≤ exp(C_d + s²‖a₂‖²/2),
    E[θ·F(y)] ≤ √(2C_d) ‖a₂‖.

The second line follows by Jensen and minimizing in s. This calculation allows any measurable dependence of the next command on y. Combining with (2) and the bound ε‖a₂‖² on the uniform part yields

    c‖a₁‖² + ρ‖a₂‖² + EΔ ≤ √(2C_d) ‖a₂‖,
    ‖a₂‖ ≤ √(2C_d)/ρ,        c‖a₁‖² + EΔ ≤ C_d/(2ρ).                     (4)

## How much can the second scalar distinguish?

At the observed first argument y write

    τ(y) = b(y)·x/‖x‖²,          v(y) = b(y)−τ(y)x,
    |τ(y)| ≤ ‖a₂‖/η ≤ H_d = √(2C_d)/(ρη).

Choose α>0 by (2α)³=1/[2(1+H_d)]. Define a set determined by the first scalar,

    B(y) = {i with |a_{1,i}|>α or |a_{k+1,i}(y)|<1/2}.

By (1) and (4),

    E |B(y)| ≤ ‖a₁‖²/α² + 4 EΔ/(3h) = O_{k,ε}(C_d^(4/3)),
    E M = O_{k,ε}(C_d).

Both bounds are o(d). Outside B the two products share every factor except the outgoing and incoming commands. Thus |x_i|≤(2α)³ |b_i|, including when their common product vanishes. It follows that

    |v_i| ≥ |b_i|/2,
    |φ(b_i)−τ(y)φ(x_i)| ≤ 3 |v_i|.                                       (5)

For the counting argument alone allow the signs indexed by B(y) alongside the observations. If v≠0 write

    z = [y_{k+1} − τ(y)y_k − Σ_{i∈B(y)} θ_i(φ(b_i)−τ(y)φ(x_i))]/‖v‖.

Then |z|≤(3+ε)√d by (5) and Cauchy–Schwarz. If v=0 set z=⋆, a separate symbol. In that case (5) makes the numerator zero. In either case y,z and the indicated signs determine both original scalars, hence also the sign predictions in (1). The additional signs are used only to upper-bound the number of successful predictions.

### Density after an adaptive choice

Fix θ and take d≥2. Restrict the joint measure of y,z to v≠0 without renormalizing it. Its density is bounded by d/(4ε²). In fact the two noise rows are X and V(y)=v(y)/‖v(y)‖. They are orthonormal. At each such y some two-column minor of these two rows has absolute determinant at least 1/d, since the sum of the squared minors is one.

Here is why the bound permits an arbitrary measurable V(y). Partition the y axis by a measurable choice of such a pair i,j, ordered so X_i≠0. On each piece hold all uniforms except U_i,U_j fixed. First substitute y for U_i at fixed U_j, at density cost 1/|X_i|. At fixed y the second output is affine in U_j with slope (X_i V_j−X_j V_i)/X_i, including the dependence of U_i on U_j at fixed y. All sign terms and the choice of V are now fixed. The two substitutions together cost at most d, multiplying the original pair density 1/(4ε²). Integrating out the other uniforms preserves the bound. The pieces are disjoint in y, so their number introduces no factor. On z=⋆ the density in y alone is bounded by √d/(2ε) as before.

### Counting sign strings

Consider the event |B(y)|≤d/8 and M≤d/8. The expectation bounds above and Markov's inequality give probability tending to one for any putative rules with J≥L as d grows.

At fixed y,z with |B(y)|≤d/8 there are at most 2^(d/8) possible lists of the extra signs, hence at most that many predicted sign strings. For each fixed prediction the fraction of the 2^d sign strings with at most d/8 mistakes is at most exp(−9d/32). Indeed the signed agreement sum must be at least 3d/4. Its exponential moment at s under uniform counting is at most exp(ds²/2), so use s=3/4. This is a count over strings at a fixed argument. No conditional independence of the signs given the observations is required.

Weight each string by its prior probability 2^(−d) and use the uniform density bounds just proved. Integrating over the bounded y,z rectangle and adding the z=⋆ contribution gives the event probability at most

    [(1+ε)(3+ε)d²/ε² + (1+ε)d/ε] 2^(d/8) exp(−9d/32).

This tends to zero. The contradiction holds beyond a finite d₀(k,ε) uniformly in T. Therefore each fixed rule falls strictly short of L. Independent randomization averages bounded expected payments of such rules, so it also falls strictly short. The family approaching L proves the claimed supremum and nonattainment.
