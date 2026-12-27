# Control with a continuous unknown input gain

A fixed B has any probability law π on [1,2]. The current place x is observed. Each real command a produces

    x′ = x + B a + √v Z,                 cost = (x′)²,

where each Z is a fresh standard normal. The controller observes x′. Write J* for the infimum of expected total cost over all causal policies for the next N commands, including policies that deliberately excite the system. A controller told B attains Nv by choosing a=−x/B.

## One rule and two guarantees

Write m=Eπ B, q=Eπ B², σ²=q−m², λ=σ²/q. At every reading use

    a = −(m/q) x,
    π′(db) ∝ exp((a(x′−x)b − a²b²/2)/v) π(db).

This uses no horizon, grids, candidate trajectories or auxiliary randomization. The posterior always needs just two likelihood coefficients relative to the starting law. In particular, a uniform starting law gives truncated Gaussian posteriors after any positive action energy.

For v>0 put s=x²/v and Fπ(t)=I(B;√t B+Z) in nats, with independent Z. Equivalently Fπ(t)=h(√t B+Z)−h(Z), the entropy difference for one scalar Gaussian convolution of the current law. Define the value for N≥1 by

    V(x,π,N) = Nv + λ x² + 2v [Fπ(N+s)−Fπ(s)],                    (1)

and set V(x,π,0)=0. A universal finite constant C works simultaneously for every starting place, posterior, horizon and noise scale.

    V−Cv ≤ J* ≤ J_rule ≤ V+Cv,              J_rule ≤ (9/8) J*.   (2)

Thus the regret against the adaptive optimum is at most 2Cv, and the total-cost ratio for v>0 is at most min(9/8,1+2C/N). The ratio in (2) compares total costs, including Nv. The coefficient 2 in (1) is meaningful even when π is singular or has atoms. No entropy of B itself is required.

The stronger comparison (12) below applies even after subtracting Nv. Equation (21) gives a version of both estimates using only integrals against π. Equation (22) gives an action score with a certified minimum and a guarantee for every first command.

For any log-concave posterior, including every posterior from a uniform start, the following value uses only the two moments and has the same additive accuracy.

    Nv + λ x² + v log(1 + Nσ²/(1+sσ²)).                          (3)

For v=0 the exact cost for N≥1 is λx². At x=0 the rule stays there. Otherwise the first nonzero command reveals B exactly and the next command resets the state to zero. For a point mass on B the rule is the informed controller.

## An exact greedy backup

Let T be the cost Bellman operator, taking the infimum over a of E[(x′)²+W(x′,π′)]. The conditional expectation of the current cost is

    v + λ x² + q(a+mx/q)².                                        (4)

On [1,2], B²≤3B−2 implies q≤3m−2 and 9m²−8(3m−2)=(3m−4)²≥0. Thus λ≤1/9. Take W₀=0 and W_n=(9nv+x²)/8 for n≥1. The stated command exactly minimizes each backup, since the coefficient of (x′)² is positive and independent of π′. In fact

    T W₀ = v + λ x² ≤ W₁,
    T W_{n−1} = (9/8)(nv+λ x²) ≤ W_n                   for n≥2.

Induction gives J_rule≤T W_{N−1}. Every policy pays at least Nv+λx² by (4) on its first command and the irreducible noise on subsequent commands. This proves the multiplicative assertion. The W_n form a Bellman supersolution. The sharper estimate (1) will follow from a separate comparison, without assuming that (1) solves a Bellman equation.

## Information and cost

For the additive proof rescale places and commands by 1/√v, so v=1 until the end. Use x=x₀. Let H_t contain the observations and commands before command t, including independent policy randomness as needed. Write

    r_t=x_t+B a_t,     x_{t+1}=r_t+Z_t,     S_t=Σ_{i<t} a_i².

The expected cost in excess of N is E Σ_{t<N} r_t². Conditional on a given history, the information gained by the next observation is Fπ(a²), with π the current posterior. Adding these conditional informations in expectation gives I(B;H_N). Statements with a random first command can equivalently be proved conditional on all independent policy coins and then averaged.

For t≥s≥0,

    0 ≤ 2[Fπ(t)−Fπ(s)] ≤ log((4+t)/(4+s)).                         (5)

Indeed, two independent Gaussian readings at precisions s and t−s combine by an orthogonal rotation into a reading at t and pure noise. The second reading's conditional information is at most ½ log(1+(t−s) E Var(B|first reading)) by maximum Gaussian entropy and Jensen's inequality. The average posterior variance is bounded by the linear estimator's error σ²/(1+sσ²)≤1/(4+s). This argument also proves the usual single-reading bound 2Fπ(t)≤log(1+tσ²)≤tσ².

For a current command a put U=a(B−m). The following identity and bound hold for every centered U with finite fourth moment, independent of Z.

    0 ≤ E U²−2I(U;U+Z) = 2D(law(U+Z) || law(Z)) ≤ C E U⁴.         (6)

The identity is the relative entropy chain rule applied to the translated normals versus a standard normal. Here is an elementary proof of the upper bound. If p=P(|U|>1)>1/2, then E U⁴≥1/2, so E U²≤√(E U⁴)≤√2 E U⁴. Otherwise split the mixture into its tail and bounded part using convexity of relative entropy. The weighted tail contribution to D is at most E[U² 1_{|U|>1}]/2≤E U⁴/2. Let A have the conditional law given |U|≤1 and let A′ be an independent copy. For the bounded part, D is at most the chi-squared divergence. Integrating the product of the two Gaussian likelihood ratios gives that divergence as

    E exp(A A′)−1 ≤ (E A)² + C(E A²)².

This uses Taylor's inequality on [−1,1]. Both terms are at most C E U⁴ by centering of U, Cauchy–Schwarz and 1−p≥1/2. This proves (6).

For all commands, E[r²|H]=(x+ma)²+a²σ²≥2Fπ(a²). For the rule, x+ma=−aσ²/m and (6) yields

    0 ≤ E[r²|H]−2Fπ(a²) ≤ C (a²+a⁴) Eπ[(B−m)⁴].                 (7)

The first command will be priced exactly using (4). The next step shows that all later errors in (7) have a uniformly bounded sum.

## Why the later errors sum to a constant

Here and below C,c denote positive absolute constants that may change between lines. For any policy the clipped least-squares estimate

    b̂_t = clip_[1,2]( Σ_{i<t} a_i(x_{i+1}−x_i) / S_t )

can be set to any point of [1,2] at S_t=0. For s>0 and z>0,

    P(|b̂_t−B|≥z, S_t≥s) ≤ 2 exp(−z²s/2).                         (8)

Indeed, with B included in the filtration, exp(z Σ a_i Z_i−z² S_t/2) has mean one by conditional Gaussian integration. Apply Markov's inequality to each sign, using that clipping cannot increase the error. This argument allows arbitrary adaptive commands.

Under the rule, k=m/q lies in [1/2,1] because B≤B²≤2B. Thus |a_i|≥|x_i|/2. Conditional on B and the past before Z_{i−1}, x_i is a translated standard normal, with conditional E exp(−x_i²)≤1/√3. Iteration gives

    E exp(−Σ_{1≤i<t} x_i²) ≤ 3^{−(t−1)/2}.

In particular, for t≥1, S_t≥x²/4 and P(S_t<c(x²+t))≤C exp(−ct) by Markov's inequality, with c sufficiently small. If x²≥t the exceptional event is empty. Integrating (8) on the good event and using the unit error bound on the exceptional event therefore gives

    E|b̂_t−B|⁸ ≤ C/(x²+t)⁴,          E|B−m_t|⁸ ≤ C/(x²+t)⁴.         (9)

The second bound follows by conditional Jensen applied to m_t−b̂_t and the triangle inequality.

To control the physical state, observe that |1−Bk|≤1 and E[(1−Bk)²|H_t]=λ_t≤1/9. Hence E[|r_t|⁸|H_t]≤|x_t|⁸/9. The elementary inequality |u+w|⁸≤2|u|⁸+C|w|⁸ and the finite Gaussian eighth moment imply

    E|x_t|⁸ ≤ C(1+ρ^t |x|⁸)                         for some ρ<1.

Since |a_t|≤|x_t|, Cauchy–Schwarz and (9) bound the expectation on the right of (7) by

    C (1+ρ^{t/2} x⁴)/(x²+t)²,                                  t≥1.

These bounds sum to an absolute constant by comparison with Σ t⁻² and a geometric series. In particular the result remains uniform even when the first place is arbitrarily far from zero.

## Upper comparison

Write I_N=I(B;H_N), and use F for Fπ at the initial law. The rule pays λx² on the first command in excess of the noise. Thus (7) and the preceding sum give

    J_rule−N ≤ λx² + 2[I_N−F(a₀²)] + C.                             (10)

The second moment recursion E x_{i+1}²≤1+E x_i²/9 gives E S_N≤C(N+x²). Put T=N+x² and adjoin Y=√T B+Z with fresh independent noise. By the information chain rule,

    I_N ≤ F(T) + I(B;H_N|Y) ≤ F(T) + E S_N/(2T).

For the last inequality, use as reference for the transcript conditional on Y the same policy with the gain fixed at Y/√T. The relative entropy of the two transcript laws conditional on B,Y is the sum of the stepwise Gaussian divergences, averaging to E[(B−Y/√T)² S_N]/2. The fresh noise is independent of the original transcript and B, so this average equals E S_N/(2T). The conditional mixture law minimizes average relative entropy over reference laws. This proves the inequality without any assumption of independent commands. Finally a₀²≥x²/4, so (5) gives 2[F(x²)−F(a₀²)]≤log 4. Substitution in (10) proves the upper side of (2).

## Lower comparison

Take any policy and put L=Σ_{i=1}^{N−1}r_i², omitting the first command. If E L≥log(1+N), the claimed lower bound already follows from (4) and (5). If x²>N, the entire information correction in (1) is at most log 2 and the first-command bound suffices. Otherwise assume E L≤log(1+N) and x²≤N. It remains to show that the transcript necessarily contains enough information.

For i=2,…,N−1, Z_{i−1}=r_i−B a_i−r_{i−1}, whence

    Σ_{i=2}^{N−1} Z_{i−1}² ≤ 6L+12S_N.

For N≥4 the left side is a sum of N−2 independent squared standard normals. Its lower tail below a sufficiently small constant times N is at most C exp(−cN), by the same exponential-moment bound as above. Markov's inequality for L gives

    P(S_N<cN) ≤ C exp(−cN)+C log(1+N)/N.

Enlarge constants for smaller positive N. Adjoin a fresh independent reading Y=√N B+Z. Now

    F(N) ≤ I_N + I(B;Y|H_N).

On histories with S_N≥cN, the extra conditional information is at most N E[(B−b̂_N)²|H_N]/2, by using a normal centered at √N b̂_N as reference. Its contribution averaged over these histories is bounded by an absolute constant by integrating (8). On the complementary histories the conditional information is at most ½ log(1+N/4) by the bounded support of the posterior. Multiplying by the displayed probability again gives a bounded contribution. Thus I_N≥F(N)−C.

Put δ=a₀+mx/q. Reserving (4) for the first command and bounding each later excess by twice its information gives

    J−N ≥ λx² + qδ² + 2[F(N)−F(a₀²)] − C.

Here 2[F(N+x²)−F(N)]≤log 2 because x²≤N. Also |a₀|≤|x|+|δ|, so (5) gives

    2[F(a₀²)−F(x²)] ≤ log(2+δ²/2) ≤ log 2 + qδ².

Combining proves the lower side of (2). Rescaling by v restores (1).

## Moment formula for log-concave laws

If π has a log-concave density f with maximum M, its entropy is at least −log M. In either direction from a mode, f must fall to at most M/2 within distance 2/M or its support ends there. Log-concavity then gives an exponential upper bound M exp(−u M log(2)/2) at distances u≥2/M in that direction. Integrating the squared distance from the mode shows σ²≤C/M². Hence h(B)≥log σ−C. For t>0, conditioning on either independent summand gives

    h(√t B+Z) ≥ max(h(Z), h(B)+½ log t).

Together with Gaussian maximum entropy this proves 2Fπ(t)=log(1+tσ²)+O(1) with an absolute uniform error, also at t=0. Substitution in (1) proves (3). A point mass is covered directly. Multiplication by the Gaussian likelihood preserves log-concavity.

## Stronger comparison after subtracting the noise

There is also an absolute constant K such that

    J_rule−Nv ≤ K (J*−Nv)                                         (11)

for *every* prior on [1,2]. A refinement of (1) estimates the excess within constant factors as well as an additive O(v). The extra term accounts for rare gains that can make the physical motion nearly alternate in sign without damping. This section gives the formula and proof. Constants are universal and no small numerical factor is claimed for (11).

Use the original s=x²/v for v>0 and N≥2. Put

    T = N+s,          g = λs+Fπ(T),          d = 1/100,
    L = max(0, log(1/g))/8                      if g>0, else 0,
    β_b = 1−b/m,
    D_b = [s Σ_{i=0}^{N−1} β_b^{2i} + Σ_{i=0}^{N−2} (N−1−i) β_b^{2i}] / m²,
    U = Eπ [ 1_{|B−m|≥d} min(L,D_B) ].

D_b is an explicit pair of geometric sums. It equals the expected action energy, in noise units, of the fixed gain −1/m under B=b, starting at the given place. All quantities are functions of the current place, posterior and length. The feedback itself still uses just m and q.

Use V⁺=V+vU for N≥2, and take the exact values at N=0,1. Then

    V⁺−Cv ≤ J* ≤ J_rule ≤ V⁺+Cv,
    c(V⁺−Nv) ≤ J*−Nv ≤ J_rule−Nv ≤ C(V⁺−Nv).                      (12)

In particular, the excess comparison is uniform as rare prior masses tend to zero. For log-concave laws the simpler moment formula (3) already has both guarantees for N≥2, as shown at the end.

**Why the correction matters.** Take x=0, v=1 and p=exp(−N³). Give mass 1−p to [1,1+p] and mass p to [2−p,2], with any smooth density inside each interval. Then m=1+O(p), σ²=O(p), g≤C Np, and L≥(N³−O(log N))/8. For b in the second interval β_b=−1+O(p), so D_b=(1+o(1))N²/2 uniformly there. Thus U=(1+o(1))pN²/2. By (12) the adaptive excess is of order pN², whereas the excess in (1) is at most C Np. An arbitrarily small rare mass can change the relative answer by an unbounded factor.

Rescale to v=1 for the proof. Denote the rule's excess by A, any competing policy's excess by R, and I(B;H_N) for the rule by I_rule. We prove

    A ≤ C(g+U),                 g+U ≤ C R.                          (13)

Since Fπ(x²)≤x²σ²/2≤2λx², the quantity V−N lies between g/3 and 2g. Thus (13) suffices for the multiplicative part of (12).

### Two useful scalar information bounds

Let mmse(t) be E Var(B|√t B+Z). The following inequalities hold for every law on [1,2].

    t mmse(t) ≤ 2Fπ(t),             Fπ(t) ≥ (2/5) min(t,1) σ².     (14)

For the first claim split t into k independent readings of precision t/k. Apply (6) conditionally at each reading. The expected posterior variances before these readings are at least mmse(t), since additional data cannot increase mean squared prediction error on average. The fourth powers of the centered gains are bounded by one. Thus 2Fπ(t)≥t mmse(t)−Ct²/k. Let k tend to infinity.

For the second claim, a posterior mean moves by at most the total variation distance from the prior, since B lies in an interval of length one. Its expected squared movement is at most Fπ(t)/2 by Pinsker's inequality. Equivalently, project onto an event realizing total variation, then use that binary relative entropy has second derivative at least 4 in its first argument and vanishes to first order at equality. Total variance gives σ²≤mmse(t)+Fπ(t)/2. The first bound now gives the second. In particular σ²≤(5/2)g, so

    p = π{|B−m|≥d} ≤ (5/2)g/d²,           0 ≤ U ≤ pL ≤ C.

Consequently (2) implies the additive part of (12).

### Every policy pays for fixed-precision information

We first prove g≤C R for every competing policy. The first reading gives λx²≤R. Write n=N−1≥1 and h=n/1024. The transcript can be augmented to recover a Gaussian observation at precision h by adding only the missing precision (h−S_N)₊.

Here are the details for adaptive commands. Allocate h_i=min(a_i²,(h−Σ_{j<i}h_j)₊). For a_i≠0 form

    G_i = (h_i/a_i²) a_i(x_{i+1}−x_i) + √[h_i(1−h_i/a_i²)] Z′_i,

using independent fresh standard normals Z′_i. Use zero for zero commands. Given B and the past, G_i has mean B h_i and variance h_i and is Gaussian. Append an independent conditional reading of the same form with mean B h_end and variance h_end, where h_end=h−Σ h_i. Then Σ G_i plus this last reading has conditional law N(Bh,h). To check this even with random allocations, for any real u multiply the factors exp(iu(G_i−B h_i)+u²h_i/2), including the last factor. Each has conditional expectation one and the total allocated precision is exactly h. This gives the stated characteristic function.

The auxiliary Z′_i add no information to the transcript. The terminal reading adds at most half its precision times the conditional posterior variance. Using (6) for the transcript's information and the prior mean as an estimator yields

    Fπ(h) ≤ R/2 + (h/2) E[(B−m)² 1_{S_N<h}].                      (15)

Write Q=Σ_{i<N} r_i² and W=Σ_{i=0}^{N−2} Z_i². The same physical identity used in the additive lower bound, this time including r₀, gives W≤6Q+12S_N. Hence on S_N<h either Q≥2h or W≤24h. The first alternative costs at most R/4 on the right of (15). W is independent of B and has n squared normal summands. Exponential Markov with exponent −n/(48h) gives

    P(W≤24h) ≤ (24 e/1024)^{n/2} ≤ (0.26)^n.

Since h(0.26)^n≤0.26 min(h,1), the other contribution is at most 0.13 min(h,1)σ², less than half of Fπ(h) by (14). Thus Fπ(h)≤C R. Independent Gaussian readings give subadditivity Fπ(t+u)≤Fπ(t)+Fπ(u), since conditioning on the first reading reduces the entropy of the second while its conditional noise entropy is unchanged. As N≤2048h, Fπ(N)≤C R. Finally Fπ(x²)≤2λx², proving g≤C R.

### The rule pays at most a constant times its own information and first loss

Write f_t=F_{π_t}(a_t²), so Σ_{t<N} E f_t=I_rule. The conditional variance after a reading satisfies

    σ_t² ≤ E[σ_{t+1}²|H_t] + f_t/2

by the same mean movement bound as in (14). On |x_{t+1}|<1/2, use the prior mean m_t as an estimator. Conditional on H_t and B, the probability of this interval is at most 1/√(2π)<1/2 by the Gaussian density bound. Therefore

    E[σ_{t+1}² 1_{|x_{t+1}|<1/2} | H_t] ≤ σ_t²/2.

On the complementary event a_{t+1}²≥1/16, and σ_{t+1}²≤40 f_{t+1} by (14). Summing for t=0,…,N−2 gives Σ_{t=0}^{N−2} E σ_t²≤81 I_rule.

The rule has |r_t|≤2|a_t|. On |x_{t+1}|≤4|a_t|, the conditional contribution to E[x_{t+1}² σ_{t+1}²|H_t] is at most 16 a_t² mmse_{π_t}(a_t²)≤32 f_t. On the complement, |x_{t+1}|≤2|Z_t|. First replace σ_{t+1}² by the conditional squared error of m_t, since both x_{t+1}² and the event are observable. The contribution is then at most 4 E[Z_t²(B−m_t)²|H_t]=4σ_t². As λ_{t+1}≤σ_{t+1}², we have proved

    A ≤ λx² + 400 I_rule.                                          (16)

### Comparing action energies before a rare gain is learned

Only sufficiently small g>0 needs attention. For g bounded below by any fixed positive constant, (2), U≤C and g≤C R already imply (13). For g=0 the prior is a point mass by (14). In the small-g case L=log(1/g)/8. Take g small enough that L≥2. Fix b in [1,2], and write E_b for expectation in the fixed-gain experiment, still supplying the original prior to the controller even if π assigns b zero mass. Define M=min(N,⌈L⌉). Use superscripts 0, r and p for the fixed nominal command −x/m, the rule and a competing policy. For each policy let S_j denote its action energy over j commands.

We claim

    Eπ[1_{|B−m|≥d} E_B min(S_N^r,L)] ≤ C(g+U),                     (17)
    U ≤ C R.                                                       (18)

For (18), if R≥√g it follows already from U≤C gL. Otherwise assume R<√g for the comparison with the competing policy. The proof of (17) needs no competing policy.

For either controller being compared to the nominal one, put e_i=x_i+m a_i and η=g^{1/8}. Except on a prior-mixture event of probability at most Cg^{1/4}, at every step i<M one has

    |e_i| ≤ η(1+|a_i|).                                            (19)

Indeed, for the competitor, Q≤η² and |B−m|≤η imply (19). Their failure probabilities are at most R/η² and σ²/η². For the rule, q_i/m_i is the mean of B under the posterior tilted by B. Hence |q_i/m_i−m|≤2√E[(B−m)²|H_i], and e_i=(m−q_i/m_i)a_i. The nonnegative martingale E[(B−m)²|H_i] reaches η²/4 with probability at most 4σ²/η² by stopping at its first crossing. These arguments prove the assertion.

The event of a first violation of (19) *while S_i<L* is measurable before the associated reading. Under every fixed b its probability is at most Cg^{1/16}. To see this, compare the history up to each possible first violation with the history under any other fixed b′. The likelihood ratio up to time i under b′ is

    Λ_i = exp((b−b′) Σ_{j<i} a_j Z_j − (b−b′)² S_i/2).

On S_i<L its square is bounded by exp(L) times the mean-one exponential martingale with twice the coefficient b−b′. Stop at the first violation with S_i<L or at M if none occurs. Cauchy–Schwarz on the violation event gives its probability under b at most exp(L/2) times the square root of its probability under b′. Average over b′ and use Jensen. Since exp(L/2)=g^{-1/16}, the claimed bound follows. The policies may use their independent random coins, which have identical likelihood under both gains.

On the good event couple either controller to the nominal one at the same b with the same noises. Stop just *after* the command that first makes the controller's cumulative energy reach L, or at M if this never happens. Call this prefix length j. Condition (19) holds up to and including that command. The place difference satisfies

    x_{i+1}−x_{i+1}^0 = (1−b/m)(x_i−x_i^0) + (b/m)e_i.

Because |1−b/m|≤1, the Euclidean norm of the command differences on the prefix is at most (1+2M) times the norm of the e_i. By (19) it is at most

    (1+2M)η(√M+√S_j).

For sufficiently small g, (1+2M)η≤1/2. The triangle inequality in both directions and squaring give

    S_j ≤ C S_j^0 + C M³η²,          S_j^0 ≤ C S_j + C M³η².        (20)

For the rule this implies min(S_M^r,L)≤C min(S_M^0,L)+C M³η², because a crossing already makes the left side equal to L. When N>M, the full rule's clipped energy is at most L, and D_b≥(M−1)/4≥L/8, since each of the last M−1 nominal places has conditional noise variance at least one. When N=M, take expectations in (20), allowing L times the bad-event probability, and use E_b min(S_M^0,L)≤min(D_b,L). In both cases

    E_b min(S_N^r,L) ≤ C min(D_b,L) + C(M³η²+L g^{1/16}).

The remainder is bounded absolutely. Integrating over the rare set of probability p≤C g proves (17).

For the competitor on |b−m|≥d, (19) gives (d−η)|a_i|≤|r_i|+η on the same prefix. Take g small enough that η≤d/2. Thus S_j^p≤C_d(Q+Mη²). If the competitor crosses L, then min(S_M^0,L)≤L≤S_j^p. Otherwise j=M and we use (20). In either case

    E_b min(S_M^0,L) ≤ C_d E_b Q + C_d(M³η²+L g^{1/16}).

To pass from clipped nominal energy to its mean, write D_{b,M}=E_b S_M^0. Nominal commands are jointly Gaussian with possibly nonzero means. Cauchy–Schwarz and the scalar Gaussian fourth-moment formula give E_b[(S_M^0)²]≤3 D_{b,M}². Thus P_b(S_M^0≥D_{b,M}/2)≥1/12 when D_{b,M}>0, by Cauchy–Schwarz on that event. It follows that min(D_{b,M},L)≤24 E_b min(S_M^0,L). If M<N, D_{b,M}≥L/8 as before, so min(D_b,L)≤8 min(D_{b,M},L). Integrating over the rare set proves U≤C_d(R+g)≤C R, which is (18). The constants indexed by d are absolute because d is fixed.

### An information comparison that handles rare modes

To finish, adjoin Y=√T B+Z with independent fresh noise and put b̄=E[B|Y]. Let C₀ be the central interval |b−m|<d intersected with [1,2]. Cover the rest of [1,2] by a fixed finite number K₀ of intervals of diameter at most 2d, choosing a definite assignment for shared endpoints. For each cell use b̄_j, the projection of b̄ onto its closure. The cells occur only in the proof. No partition enters the feedback. For b assigned to cell j,

    |b−b̄_j| ≤ min(2d, |b−b̄|).

Construct the following reference law for H_N conditional on Y, always applying the same rule to its generated history. Use gain b̄₀ until the first command i for which S_i+a_i²≥L. This is known before the corresponding observation. Starting with that observation, use b̄₀ with probability 1−g, or each other b̄_j with probability g/K₀, keeping the chosen gain for the rest of the transcript. This is just a reference law for bounding relative entropy.

For a central b the reference density dominates 1−g times the density using b̄₀ throughout. Its log price is at most 2g for small g. For any other b, before crossing, the expected Gaussian divergence is at most E_b min(S_N^r,L)/2 because both gains lie in [1,2]. At a crossing, the reference suffix density dominates g/K₀ times the suffix using the assigned b̄_j. The log price log(K₀/g) is at most C L and is paid only if S_N^r≥L. It therefore contributes at most C E_b min(S_N^r,L). These prefix and suffix divergence sums are valid because the crossing decision uses only the past. The remaining Gaussian divergences using the assigned cell, including the central case, are bounded above by half the full action energy times (b−b̄_j)² in expectation. The information chain rule and (17) now give

    I_rule ≤ Fπ(T) + C(g+U) + ½ E[(B−b̄_{j(B)})² S_N^r].

Given B, the auxiliary Y is independent of the actual transcript. Since |a_i|≤|x_i|, the physical recursion gives E_b S_N^r≤T+E_b Σ r_i². Consequently the last term is at most

    ½ T mmse(T) + 2d² A ≤ Fπ(T)+2d² A

by (14). Substitute into (16). As 800 d²<1, the term involving A can be moved to the left, proving A≤C(g+U). This completes (13), hence (11) and (12).

### Why log-concavity removes the extra term

For a nondegenerate log-concave density the mode bound above gives M≤C/σ. Conversely Chebyshev's inequality gives M≥c/σ by concentrating at least 3/4 of the mass in an interval of length 4σ. The exponential envelope from the mode therefore implies E(B−m)⁴≤Cσ⁴, first about the mode and then about the mean by Jensen's inequality. In particular p≤C_d σ⁴ and U≤C g² log₊(1/g)≤C g.

Moreover (6) yields 2Fπ(t)≥tσ²−C t²σ⁴. Hence Fπ(t)≥c tσ² for tσ² sufficiently small. Monotonicity covers any fixed bounded range away from zero, and the entropy estimate used for (3) covers all sufficiently large tσ². Together these facts give Fπ(t) comparable to log(1+tσ²) with absolute factors. Finally log(1+x²σ²)≤4λx². Thus the excess in (3) is comparable to g, proving the assertion for log-concave laws. The degenerate case follows directly.

## A formula using the current posterior alone

Every occurrence of Fπ in the *definitions* of V and V⁺, including g and L, may instead use

    Gπ(t) = E_{b∼π} [−log E_{c∼π} exp(−t(b−c)²/2)].

This only averages scalar functions of the current gain distribution. The inner expectation is a ratio of posterior normalizing constants times exp(−tb²/2), obtained by adding t to the quadratic precision and tb to the linear likelihood coefficient. For all laws on [1,2],

    Fπ(t) ≤ Gπ(t) ≤ Fπ(4t) ≤ min(Fπ(t)+log 2, 4Fπ(t)).             (21)

To see the first inequality write p_b for the unit-variance Gaussian density centered at √t b. For each fixed b, Jensen's inequality for the convex log-sum-exp function gives

    E_{Y|b} log E_c exp(log(p_c(Y)/p_b(Y)))
       ≥ log E_c exp(E_{Y|b} log(p_c(Y)/p_b(Y)))
       = log E_c exp(−t(b−c)²/2).

Negate and average over b. For the second inequality use instead Gaussian densities p_b centered at 2√t b. Their square-root overlap ∫√(p_b p_c) is exp(−t(b−c)²/2) by completing the square. Put p=E_c p_c, r_b=p_b/p and w(y)=E_c √r_c(y). The inner expectation defining Gπ is E_{Y|b}[w(Y)/√r_b(Y)]. Jensen's inequality for −log gives

    Gπ(t) ≤ ½ Fπ(4t) + E_Y[−log w(Y)].

The posterior at Y has density r_c(Y) relative to π. Thus w(Y)=E_{c|Y}[1/√r_c(Y)], and Jensen bounds the last term by ½ E_{c,Y} log r_c(Y)=½ Fπ(4t). The remaining claims in (21) follow from (5) and subadditivity.

The additive claim now follows by the bounded difference in (21). For (13), g with Gπ in place of Fπ is between its old value and four times that value. All arguments for (13) use only g≥Fπ(T), g≥λx² and g≤C R, and still apply with the new g and resulting L. Finally Gπ is nondecreasing and Gπ(x²)≤x²σ²≤4λx² by Jensen. With this replacement the excess in (1), in unit-noise coordinates, lies between g/5 and 2g. This proves (12) for the posterior-only formulas as well.

## Reading the command from the same value

For N≥1 and v>0 define a score by replacing λx² in the leading cost of V⁺ by Eπ[(x+Ba)²], leaving all information and rare-gain terms fixed. Equivalently,

    Δ = q(a+mx/q)²,             score(x,π,N,a) = V⁺(x,π,N)+Δ.       (22)

Its unique minimizing command is the rule, and the minimum is V⁺. Let Q* and Q_rule be the costs of forcing this first command a and then using an optimal continuation in the infimum sense or the stated rule, respectively. Uniformly over every a,

    V⁺ + ¾Δ − Cv ≤ Q* ≤ Q_rule ≤ V⁺ + 5Δ + Cv,
    c(score−Nv) ≤ Q*−Nv ≤ Q_rule−Nv ≤ C(score−Nv).                  (23)

The lower bounds follow from the earlier arguments. For the first, in the additive lower proof retain the first-command excess penalty Δ and use log(2+δ²/2)≤log 2+δ²/4 in noise units. This leaves at least ¾Δ. The other cases of that proof retain the entire penalty, and vU costs at most Cv. For the second, Q*≥J* and Q*≥Nv+Δ by (4), so (12) suffices.

For the upper bounds work in noise units v=1. The case N=1 is exact. For N≥2 put δ=a+mx/q. Then x+Ba=(B−q/m)a+(q/m)δ, so |x+Ba|≤|a|+2|δ|. In particular

    E[λ′(x′)²] ≤ 3a² mmse(a²)+12δ² E[(σ′)²]+3 E[(σ′)² Z²]
               ≤ 4+3δ²,

where (σ′)² denotes the posterior variance after the forced command. This uses the estimator from the reading alone, giving a² mmse(a²)≤1, and the support bound (σ′)²≤1/4. By subadditivity, the expected information correction of (1) for the remaining N−1 commands is at most

    2 E F_{π′}(N−1) = 2[Fπ(a²+N−1)−Fπ(a²)].

Relative to 2[Fπ(N+x²)−Fπ(x²)] this increases the bound by at most log(2+δ²/2)+log(8+2δ²)≤log 16+δ²/2, using (5), |a|≤|x|+|δ| and |x|≤2(|a|+|δ|). Applying (2) to the continuation proves the first upper bound.

For clarity, here are the modifications to (13) proving the relative upper bound. Set g′=g+Δ and denote the forced policy's excess and transcript information by A′ and I′. The first upper bound suffices when g′ is bounded below by a fixed constant, since V⁺−N is comparable to g+U. The case g′=0 is immediate. Otherwise take g′ sufficiently small, use L′=log(1/g′)/8, and write U′ for the same rare-gain expression with cutoff L′, so U′≤U.

* In (16) the variance sum bound is unchanged because every command after the forced one obeys the rule. For the first reading split at |x′|≤4(|a|+|δ|). Inside this event the contribution to E[(x′)²(σ′)²] is at most 32(a²+δ²)mmse(a²)≤64 f₀+8δ². Outside use |x′|≤2|Z| as before. Thus A′≤λx²+9Δ+400 I′.
* For (17) replace g,L,η by g′,L′,(g′)^{1/8}. The first nominal error obeys |x+ma|≤σ²|a|/m+2|δ|≤(g′)^{1/8}(1+|a|) for sufficiently small g′. Subsequent commands obey the same posterior martingale bound as before. The likelihood argument and coupling therefore give (17) with right side C(g′+U′).
* Use the same reference law with switching probability g′ and cutoff L′. Its assigned-cell error is controlled by E_b S_N≤2T+2δ²+E_b Σ r_i², since a²≤2x²+2δ² and all subsequent actions obey |a_i|≤|x_i|. The bound on the last divergence term becomes 2Fπ(T)+δ²+2d² A′. Thus I′≤C(g′+U′)+2d² A′.

Absorbing 800d² A′ again proves A′≤C(g+Δ+U), as required. By (21) all statements also hold with the posterior-only formula. The same conclusion holds for the log-concave moment value at N≥2, with the exact one-command formula at N=1.

## A continuous correction without a rare-set threshold

For N≥2 a version using no hard cutoff in the value is

    ℓ = log(1+1/g)/8,
    U_c = Eπ [ (B−m)⁴ ℓ D_B / (ℓ+D_B) ],                          (24)

with U_c=0 at g=0. Use V+vU_c in (12), (22) and (23). This works with Fπ or the posterior-only Gπ. The expression is continuous even at a point mass since U_c≤ℓσ²≤C g log(1+1/g), which tends to zero. This bound also shows that the additive guarantees persist.

To verify the relative guarantees it suffices to show g+U_c comparable to g+U. Since ℓ≥L and ab/(a+b)≥min(a,b)/2, we have U_c≥d⁴ U/2. In the other direction, ℓ−L≤log(2)/8, and replacing ℓ by L in an upper bound using min(ℓ,D_B) costs at most Cσ²≤C g. The rare set itself then contributes at most U. Only the central set |b−m|<d and sufficiently small g need consideration.

Write z=|b−m|. Here |β_b|≤d, whence D_b≤T/(1−d²). On z²≤√g the integral of z⁴ min(L,D_b) is at most L√g σ²≤C g. Otherwise let p_b=Pπ(|B−m|≥z/2)≤4σ²/z²≤10√g. For sufficiently small g this gives p_b exp(L)≤1−p_b. The kernel in (21) satisfies

    E_{c∼π} exp(−T(b−c)²/2) ≤ p_b+(1−p_b)exp(−Tz²/8).

The function −log(p_b+(1−p_b)exp(−t)) has derivative at least 1/2 on [0,L] and is nondecreasing thereafter. Thus the negative logarithm of the kernel is at least ½ min(Tz²/8,L), which dominates a fixed positive multiple of z⁴ min(L,D_b). Integrating costs at most C Gπ(T)≤C g by (21). This proves the claim.
