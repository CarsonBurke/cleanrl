# When an unusual act teaches where to learn

**By hand.** In the body of UNUSUAL_ACTS_EMERGE.md, let the hidden tie vary smoothly across a known sequence of places. When an optimal continuation stays strictly inside the act limit, the present departure exceeds greed exactly when its hidden sign is dependent on the **whole vector** of later signs. A pair can miss the dependence. Even the means and all pairs of future signs can remain unchanged after a useful read.

The act limit matters. A later full act can make even a genuinely uncertain tie, met many more times, worth no extra effort now. Conversely a particular smooth stationary field makes the first departure useful solely because its answer tells the agent which of two later places is worth exploring. No future mean changes.

## 1. The law of one fixed body

Draw a field ρ(x) in [−1,1] once. Conditional on the field, put independent signs Z_i of means ρ_i=ρ(x_i) at the distinct known places x_i. Take the fair cues X_i and levels G_i uniform on [−1,1] independent of these and one another, and put Y_i=X_i Z_i. All draws are fixed at birth. An act a gives landing G_i+aY_i and pay twice that landing minus a². Different places can share precisely the same tie. Revisiting the identical physical row with the identical G_i,Y_i would be a different observation experiment.

Condition on everything known now. Write u=aX_i and r=|u|. The landing is G_i+u Z_i. The two possible intervals overlap on a proportion 1−r of each. In the overlap the answer carries no evidence. Outside it the answer gives Z_i exactly. The chance r of this event is independent of the sign. The expected pay after dropping the zero-mean level is 2u m_i−u², with m_i=E Z_i=E ρ_i. The additional location of the landing within a given event supplies only irrelevant randomization. We can therefore work with a deterministic policy on reveals and blanks using the joint law of the remaining signs. All probabilities below may already be conditional on previous reveals.

Let P be the law of the signs strictly after the current place and P_z their conditional law given the current sign z. Write V(P) for the best remaining expected pay and

    W = ∑_z Pr(Z_i=z) V(P_z) − V(P),
    d = |m_i| + W/2,           r = min(1,d).

A sign of probability zero contributes nothing. The optimal act is a=X_i r sign(m_i), with either direction allowed if m_i=0. The gain over V(P) is

    max_{0≤s≤1} [2sd−s²] = r²+2(d−1)₊.

This follows by conditioning on whether the row reveals. In particular the extra size over greed is min(1−|m_i|, W/2). For every fixed contingent rule π the expected pay J_P(π) is linear in P. For any optimal rule π under P,

    W = ∑_z Pr(Z_i=z) [V(P_z)−J_{P_z}(π)].                           (1)

Thus W≥0, and W=0 exactly when there is a common optimal continuation for the possible answers. This statement includes full-strength acts.

For one future row j only, the gain W is

    Var(E[Z_j | Z_i]) = Cov(ρ_i,ρ_j)²/(1−m_i²)

when |m_i|<1, and zero otherwise. Indeed the centered conditional mean is Cov(ρ_i,ρ_j)(Z_i−m_i)/(1−m_i²). With several later rows the relevant dependencies can have much higher order.

## 2. An exact dependence test away from full acts

Suppose some optimal rule under P takes magnitude strictly below one at every history it reaches with positive probability. Then all the following are equivalent.

* The present act exceeds the greedy magnitude.
* W>0.
* Z_i and the vector of all future signs are dependent.
* For some nonempty set S of future indices,

      Cov(ρ_i, ∏_{j∈S} ρ_j) ≠ 0.

For the last equivalence, products of distinct signs, including the empty product, span every function on a finite sign cube. The indicator of a sign pattern is the product of factors (1+z_j Z_j)/2. Conditional independence given the field gives the displayed mixed moments. In particular a positive test implies |m_i|<1. If the current sign is independent, all P_z equal P and the information has zero value.

**Proof of the converse.** The key fact is that one optimal policy with all reachable magnitudes below one identifies the whole sign law among laws sharing that optimal policy with the same restriction. Prove this by induction on the number of signs. The empty law is unique. Suppose two laws share the rule. At its first step write r for the common magnitude. Both signs have positive probability because |m|≤r<1.

If r>0, a blank and either revealed sign have positive probability. The common continuation after each revealed sign must be optimal under its conditional future law. Induction identifies those two laws, call them Q₊ and Q₋, where + denotes the sign favored by the common command. For the common continuation π₀ after a blank put

    L₊ = V(Q₊)−J_{Q₊}(π₀),        L₋ = V(Q₋)−J_{Q₋}(π₀).

These are fixed nonnegative numbers. If p is the probability of the favored sign, (1) and the unsaturated first act give

    r = F(p) = 2p−1 + [p L₊+(1−p)L₋]/2.

The affine function F satisfies F(1)≥1>r. Thus it is strictly increasing and identifies p. This identifies the entire law.

If r=0, both signs have probability 1/2 and their information value is zero. By (1) the common blank continuation is also optimal under each conditional law after either hidden sign. Its reachable histories there are among the reachable blank histories under the mixture. Induction identifies all those conditional laws with one another. Again the law is identified.

Now if W=0 in (1), the optimal rule under P is optimal under each P_z. Every history reached under a positive-weight component is reached under P, so the magnitude restriction transfers. The preceding result gives P_z=P. This proves the test, including cases where the reference rule never acts at some places.

## 3. Learning which place to try, without changing any future mean

Take a stationary real analytic field on the line,

    ρ(x) = [cos(U+xV)+sin(2U+2xV)]/2.

The phase U is uniform on [0,2π), independent of V. The frequency V has density

    [1 + 0.1 cos v + 0.4(sin 5v − sin 7v)]/(2π),     0≤v<2π.

It integrates to one and is strictly positive. Translation of x just shifts the conditional uniform phase. Visit the four known coordinates (6,−1,1,0) in that order. Put c=1/160. Every mean is zero. The complete list of nonzero mixed moments on distinct indices is

    E Z₂Z₄ = E Z₃Z₄ = c,
    E Z₁Z₂Z₄ = −c,       E Z₁Z₃Z₄ = c.

To check it, average first over U. A pair contributes [cos((x_i−x_j)V)+cos(2(x_i−x_j)V)]/8. Only distance one survives the frequency density. A triple contributes the sum over the three choices of k of sin((2x_k−x_i−x_j)V)/32, with i,j the other two indices. The respective frequency lists for triples 124, 134, 123 and 234 are

    (13,−8,−5),     (11,−4,−7),     (12,−9,−3),     (−3,3,0).

Only −5 and −7 survive, with opposite signs. In the fourfold product, balancing the phase requires an even number of second harmonics. Their coefficients are real after pairing opposite frequencies, so only cosines occur. The coordinate 6 contributes magnitude at least 6, while the three other coordinates together contribute at most 4. No constant or frequency-one cosine survives.

The sign law after a first reveal z is consequently

    Pr(Z₂=s,Z₃=t,Z₄=w | Z₁=z)
      = [1+c(1−z)sw+c(1+z)tw]/8.

Every future mean is still zero. If z=+1, only place 3 speaks about place 4. If z=−1, only place 2 does. The useful place has correlation 2c with the last sign, so its optimal size is 2c², while the other size is zero. Either answer gives remaining value 4c⁴.

After a blank both 2 and 3 have correlation c with 4 and are independent of each other. The last conditional mean is c times the sum of the signs revealed at 2 and 3. Each new reveal increases its expected square by c², even when the other sign has already been observed. Both optimal sizes are c²/2 and the remaining value is c⁴/2. Therefore

    W₁ = 7c⁴/2,           r₁ = 7c⁴/4 > 0.

The first answer is useful solely through its effect on which later departure is worthwhile. This exact effect is small. Its size is not evidence that such a strategy will be easy to learn from a finite record.

## 4. A tie invisible even to all future pairs

Take instead ρ(x)=cos(U+xV), with U,V independent uniform phases. At four evenly spaced places 0,1,2,3 every proper nonempty mixed moment vanishes. Expanding each cosine into two exponentials, a surviving term needs signs σ_j with both ∑σ_j=0 and ∑σ_j x_j=0. The only relation up to overall sign is 0+3=1+2. The full moment is 2/16=1/8. A first reveal changes neither future means nor future pair laws, yet it matters.

In general, if the only nonzero nonempty mixed moment of N signs is their full product moment c, their law is

    Pr(Z=z) = 2^(−N) [1+c∏ z_i].

Given a sequence of successful reveals the same form persists, with c multiplied by the revealed signs. A single blank marginalizes one factor and leaves independent fair signs for the remaining life. Thus along the branch with all previous answers revealed,

    r_N=|c|,         r_i=r_{i+1}²/2,
    r_i=|c|^(2^(N−i)) / 2^(2^(N−i)−1).

Inductively the value at each such row is r_i². The four-wave example has successive magnitudes 2⁻³¹, 2⁻¹⁵, 2⁻⁷ and 1/8. The first departure enables an entire sequence of later reads.

For every even N=2m≥4 the same wave gives a pure N-way interaction. Take the first N−1 coordinates to be 1,3,…,3^(N−2). Set the last coordinate to the sum of the largest m powers minus the sum of the smallest m−1. This is larger than any earlier coordinate. Its representation with coefficients in {−1,0,1} is unique since the largest differing power exceeds twice the sum of all smaller powers. Thus the only signed relation is the prescribed balanced one and its negative. The full moment is 2^(1−N).

## 5. Reusing the same uncertain tie can still make the first act zero

Let S be a fixed sign with E S=1/2 and δ=1/64. Use the smooth field

    ρ(x) = δ(S−1/2) cos²(πx/2) + S sin²(πx/2).

Visit 0, then 1, then N=32768 distinct even places 2,4,6,… . At the even places the weak tie δ(S−1/2) is uncertain, with mean zero initially. Every pair of these ties has covariance 3δ²/4. At 1 a full departure reveals S.

After either first reveal, the mean u of S becomes 1/2 ± 3δ/4. After a blank it is 1/2. For any starting u∈[.4,.6], let R be the optimal loss over the N weak rows relative to someone told S. The informed expected pay is Nδ²(1.25−u)≤Nδ². With signed acts v_j=a_j X_j and weak tie θ=δ(S−1/2),

    R = E∑ (v_j−θ)² ≤ Nδ²,        E∑ |v_j| ≤ 2Nδ.

The first inequality uses the habit as a feasible rule. The second uses the triangle inequality and Cauchy–Schwarz on the errors and on θ. At any later conditional mean u_j of S, one weak reveal raises the conditional expected square of that mean by

    δ²(1−u_j²)² / [1−δ²(u_j−1/2)²] ≤ 4δ²/3.

This follows by regressing S on the revealed binary sign. The probability of a reveal is |v_j|. Summing gives E u_j²≤u²+(8/3)Nδ³ at every step. Conditional prediction error is at least the variance δ²(1−u_j²), so

    R ≥ Nδ² [1−.6²−(8/3)Nδ³] > 2.

At the strong place 1 the value W of its perfect read is exactly this R. It therefore chooses +1 for every possible result at place 0. The sign S is then known and all remaining choices agree. There is a common optimal continuation after either first answer. Thus W at place 0 is zero and the optimal first act is exactly the habit. The tie is uncertain there and recurs many times. A later, better read makes the present read redundant. This example also proves that capping the departure at one in Section 1 is essential.

## 6. How small a genuine dependence can look

Write TV for half the sum of absolute probability differences. Let n≥1 be the number of rows after the current one. Suppose a rule optimal for their law P has r≤1−η on all its reachable histories, with 0<η≤1. Define

    β = TV(law(Z_i,Z_future), law(Z_i) ⊗ P)
      = ∑_z Pr(Z_i=z) TV(P_z,P),
    C_n = n! (4/η)^(n−1).

Then

    (β/C_n)^(2^n) ≤ W ≤ 4n β.                                       (2)

In particular any one absolute mixed covariance in Section 2 is at most 2β, by integrating a sign product against the difference of the two laws. The constants in the lower bound are conservative. The exponent 2^n cannot in general be decreased.

**Inverse bound.** For a reference policy π optimal under P with the stated margin and an arbitrary other law Q on n signs, put R=V(Q)−J_Q(π). We prove

    TV(P,Q) ≤ C_n R^(1/2^n).                                        (3)

A fixed rule on n rows has conditional expected pay given the sign vector in [−3n,n] after dropping the levels. Thus each J and its supremum V are 4n-Lipschitz in TV. In particular the regret of a fixed rule is 8n-Lipschitz.

For n=1, regret is the squared difference of the two means and TV is half their absolute difference. For n≥2 write κ=√R and γ=1/2^(n−1). If κ≥η/4 the result follows from TV≤1. Otherwise let r and s be the respective optimal first magnitudes under P and Q. Denote the blank child laws by P₀,Q₀ and the revealed child laws by P_b,Q_b for b∈{+,−}. Use p_b and q_b for first-sign probabilities. Here + means the direction of π's first act, choosing either direction if r=0. Let π₀,π_b denote its corresponding continuations.

Under Q the regret splits into the immediate loss with optimal subsequent play, plus

    (1−r) R₀ + r ∑_b q_b R_b,

where R₀ and R_b are the regrets of π₀ and π_b under Q₀ and Q_b. The immediate loss is at least (s−r)² by the capped quadratic. Thus |s−r|≤κ, and s<1 because κ<η/4. In particular all first-sign probabilities are positive. Also R₀≤κ²/η≤κ/4.

**When r>κ.** The revealed policies are optimal under the respective P_b with the inherited margin. Apply induction and concavity to get

    D = ∑_b q_b TV(P_b,Q_b)
      ≤ C_{n−1} (∑_b q_b R_b)^γ ≤ C_{n−1} κ^γ.

Let F be the affine function defined in Section 2 using the P_b and π₀. Its slope is at least η since F(1)≥1 and F(p₊)=r≤1−η. Under Q define

    d_Q = 2q₊−1 + [∑_b q_b (V(Q_b)−J_{Q_b}(π₀)) − R₀]/2.

The bracket equals the value of the first reveal under Q. The signed preference in π's direction gives d_Q≤s. The immediate loss is exactly (s−r)²+2r(s−d_Q), so |d_Q−r|≤κ+κ²/(2r)≤3κ/2. Lipschitz continuity of the blank policy regret gives

    |F(q₊)−r| ≤ 2κ+4(n−1)D.
    TV(P,Q) ≤ |p₊−q₊|+D ≤ [2κ+4(n−1)D]/η + D.

This is at most C_n κ^γ since C_n=4n C_{n−1}/η.

**When r≤κ.** Here s≤2κ and |p₊−q₊|≤3κ/2. The mean regrets of π₀ under the two families of conditional laws obey

    ∑_b p_b [V(P_b)−J_{P_b}(π₀)] ≤ 2κ,
    ∑_b q_b [V(Q_b)−J_{Q_b}(π₀)] ≤ 4κ+R₀ ≤ 5κ.

Indeed these regrets average to the corresponding first-reveal values plus the blank regrets. The reveal values are bounded by twice the optimal first magnitudes. Now apply induction with common reference law P₀ and its optimal policy π₀, comparing each of the four conditional laws with P₀. Insert the product laws of the respective first signs with P₀ between P and Q. The triangle inequality and concavity give

    TV(P,Q) ≤ 3κ/2 + C_{n−1} [(2κ)^γ+(5κ)^γ] ≤ C_n κ^γ.

This proves (3) in both cases, including κ=0. Averaging (3) with Q=P_z and using (1) and concavity proves the lower bound of (2). For the upper bound average V(P_z)−V(P) and use the 4n-Lipschitz bound.

**Sharp exponent.** In the pure interaction example with N=n+1, the unconditioned future signs are independent fair signs. The optimal reference rule is zero throughout, so η=1. Here β=|c|/2 and the continuation value of the first reveal is exactly

    W = 4 β^(2^n).

This follows by squaring the second magnitude in Section 4. The parameter c can approach zero smoothly. For any N≥3 take ρ(x)=a cos(Vx) with V uniform on [0,2π), the first N−1 places the successive powers of three starting at one, and the last place their sum. Only the full set has a signed relation, giving c=2^(1−N) a^N. For N=2 take places −1 and 1. For even N≥4 one can instead scale the stationary wave in Section 4. These are analytic fields. An exact dependence criterion can coexist with an extremely small reward for acting on that dependence.
