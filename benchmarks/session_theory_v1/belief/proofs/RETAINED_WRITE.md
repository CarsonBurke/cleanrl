# What one retained row earns

The question is the marginal gain from keeping a supplied row when the learner will keep writing. Work to the actual end of the life, including any resets. Hold the physical landing, immediate pay and information available to the evaluator fixed when comparing two writes at that landing. The learner may get different memories. Count all persistent state, including the actor, normalisation, replay and optimiser. Evaluate each program in the same fixed body. For a Bayes comparison average over the common conditional law of that body, preserving its dependence with the subsequent observations and memory in each arm.

## 1. An exact comparison on lived rows

After row i compare the full write (+) and a specified alternative (−), such as omitting the row. Let G_j be the sum of pay from j to death. The value of retaining this row is

    W_i = E₊ G_{i+1} − E₋ G_{i+1},

conditional on the same external history up to and including i. Both programs continue learning. This is a marginal comparison. Summing W_i over i can count complements twice and can miss substitutes entirely.

For a reset experiment let J(k) be life pay when the same supplied controller acts for k episodes from the fork, the learner writes on every row, and then acts unassisted. Let U_k(M) be the learner's remaining expected pay from a fresh reset at that age. For l < k the prefix up to l is common. Put C_lk equal to what the released-at-l learner earns over [l,k) less the supplied controller's earnings there, in expectation. At a reset independent of the physical past,

    J(k)−J(l) = −C_lk + E[U_k(M_k^k)−U_k(M_k^l)].                         (1)

This follows by splitting the two realised sums at k. With paired continuations the realised difference after k measures the second term. A single paired seed measures a realised effect. Replaying it to the bit verifies the fork and supplies no independent replication. If the controller changes the random streams after the fork, that change must be coupled away or averaged over.

To separate the value of extra supplied practice from the opportunity to practise alone, insert a third memory M⁰ at k. This is the memory at l with the clock advanced to k and no further experience. Then the second term is

    E[U_k(M_k^k)−U_k(M⁰)] − E[U_k(M_k^l)−U_k(M⁰)].

The first quantity can be positive while this difference is negative. The learner could have made better use of those same turns alone. The two lived arms alone give the difference. They do not identify either separate quantity. Exact Bayes with optional free disposal can ignore extra information, whereas a prescribed update can actually erase useful knowledge.

### Observed extensions at the reset after episode 49

The table uses the episode returns printed to one decimal in mlq jobs 49511–49513 and the corresponding ordinary runs 49277, 49469 and 49470. In each row subtract the earlier release from the later release. All printed episode returns before their split agree. The first column of numbers is minus C in (1). Differences are approximate because returns are rounded.

| Life and clumsy episodes supplied | During extra practice | After later release | Whole remaining life |
|---|---:|---:|---:|
| v5 nudge2, 0 to 1 | +130 | +83,230 | +83,361 |
| v5 nudge2, 1 to 3 | +261 | −6,979 | −6,718 |
| v5 nudge2, 3 to 10 | −927 | −13,609 | −14,537 |
| carry1 n0, 3 to 10 | +2,088 | −607 | +1,481 |
| carry1 n3, 3 to 10 | +5,080 | −18,407 | −13,326 |
| carry0 n2, 0 to 10 | −687 | +31,731 | +31,045 |

Across the seven 0 to 10 comparisons, the gains total about 14,850 during the supplied episodes and 250,627 after release. The latter is positive in all seven. In the three available 3 to 10 comparisons, the later release loses after release in all three. These are matched differences for these actual lives, with one seed and a common supplied policy. A difference across releases does not establish a best duration. The evidence concerns what these learners kept, including any lasting effect of a perturbation, and cannot by itself say whether skill was transferred or an accidental change knocked them out of a habit.

### One unbranched life

For one unbranched life there is also an exact expectation identity. Assume common body kernels given the external history, and that each later command law under − is absolutely continuous with respect to +. On the actual + rows run the two memory updates on the **same** subsequent histories. Set L_i=1 and

    L_j=L_{j−1} p_j⁻(a_j | history) / p_j⁺(a_j | history).

Use the actual command distributions, including any boundary atoms. Auxiliary learner randomness can be included with its law. Do not condition away the random commands for which the ratios are needed. With integrable products and any predictable B_j,

    W_i = E₊ Σ_{j>i}(1−L_j) r_j
        = E₊ Σ_{j>i}(L_{j−1}−L_j)(G_j−B_j).                              (2)

The body factors cancel in each prefix likelihood ratio. Expand 1−L_j by successive differences, exchange the sums and use E₊[L_j | past]=L_{j−1}. No replacement landing is needed. For a supplied opening against ordinary behaviour the same argument stops accumulating ratios when both again use identical conditional laws on common histories. This need not happen when the alternative explicitly deleted a write.

The cost can be prohibitive. For an event with probabilities p under − and q under +, conditional Jensen on that event and its complement gives

    E₊(L_end−1)² ≥ (p−q)² / [q(1−q)].

This is a bound on weights. It is not a lower bound on every payoff estimator's variance. Without support, two bodies can agree on every observed row and disagree on the other program.

## 2. What least squares determines

Write the normal equations A_j c_j=h_j before later command j, with P_j=A_j⁻¹. Assume positive definite A_j and a row (f,y) of positive variance weight v, contributing ff'/v and fy/v. Scale that contribution by α. At α=1, on a common tape with fixed keys, targets and variance weights, differentiation gives

    ∂_α c_j = P_j f (y−f'c_j)/v.                                         (3)

The residual belongs to time j. Changing only the stored label by an amount z instead gives the exact shift P_j f z/v. The difference is the effect of retaining the row's precision. If later keys or targets depend on the fitted weights, differentiate all their changes too, using ∂c=P(∂h−∂A c). Holding the raw rows fixed does not fix a moving bootstrap target.

For actor updates w_j=T_j(w_{j−1},c_j) the corresponding change satisfies

    d_j = (∂_w T_j)d_{j−1} + (∂_c T_j)∂_α c_j.

This includes the persistence of earlier actor changes after the critic has moved on. Under likelihood differentiation the first variation of remaining mean pay at the actual write is

    E Σ_{j>i} (∂_α log p_j(a_j | history)) (G_j−B_j).                      (4)

Use the total derivative through the program on each common history. Differentiate the path density and centre past pay to prove (4). A deterministic command law may not admit this read. A finite deletion in (2) is a different comparison from (4).

## 3. What makes movement valuable

At a common landing compare a baseline memory with a displacement d. Let q be the true derivative of remaining pay in those coordinates, with every later write included. Let K be its negative Hessian. The local gain is

    q'd − ½ d'K d + remainder.                                           (5)

If the Hessian is L-Lipschitz on the segment, the absolute remainder is at most L |d|³/6. A common known positive K is an additional premise. When d describes several uses, K can have off-diagonal blocks. Neither the critic's fitting matrix nor its frozen act curvature automatically gives K.

For a centred scalar innovation z, let S=E z²>0, D=E[q z], with moments conditional on the common information. If d=Tz for fixed T and the return is quadratic with fixed K>0, then exactly

    E gain = T'D − S T'K T/2
           = D'K⁻¹D/(2S) − S |T−K⁻¹D/S|²_K/2.                             (6)

This is completion of the square. If the bend is random use E[z²K] in place of S K in the first line. For predictable movement d₀ plus Tz add d₀'E q−d₀'K d₀/2 for fixed K. Centring a forecast error does not establish D. With D=0 a noisy response to it costs the entire half square.

For a calibrated linear Gaussian example let future uses and observations be exogenous and common to both programs. At j the payoff is u'L_j θ−u'K_j u/2 with K_j>0, and the actor sets u to K_j⁻¹ L_j times the current posterior mean. The complete observation design includes any information supplied by rewards. With independent Gaussian reading noise of variance v and posterior P_j including i, the ex ante marginal price is

    ½ Σ_{j>i} |L_j P_j f|²_{K_j⁻¹} / (v−f'P_j f).                          (7)

Indeed removing i increases covariance by P_j f f'P_j/(v−f'P_j f) by rank-one inversion. Completing the payoff square prices this fall in uncertainty. With singular exact readings use the direct covariance difference instead. A redundant exact row is worth zero. Formula (7) counts each use only while the reading still changes the answer. For n identical uses and no later information it reduces to n times the one-use price. If an actor implements a fraction a of the correct displacement from the no-row optimum, the fraction of the gain is 2a−a². One scalar duration is generally insufficient.

Two checks show why the assumptions matter. Start scalar ridge regression at zero with unit prior precision and unit row weights. For a first target y=±1 with equal chances the update is y/2. Read it as the next action u. For pay g u−u²/2 with g=y/2, an independent fair sign times ½, or −y/2, the expected gains over u=0 are respectively +⅛, −⅛ and −⅜. The old data, write, bend and marginal laws of y and g agree. In the first case weighting the row by α gives u=αy/(1+α), so the derivative at full weight is zero even though deleting the row costs ⅛.

For a zero first target followed by a sign y, the first mean does not move at all. Keeping the zero changes the action after the second write from y/2 to y/3. Its value is −7/72 for g=y and +5/72 for g=0.

In the score split, H(M)=E[V | M] removes E[m(V−H)] when m is measurable from that memory. W_i compares two memories at the same landing. It does not by itself equal H. An action changes immediate pay, the landing, and which later evidence will be available as well. All these effects are already in remaining pay. A separate reward for movement would count the informative part twice and could reward jitter.

## 4. What the critic needs at reset

Use the actual learner and its real clock. At episode e let R_e now denote an episode total, M_e the memory just before a fresh reset, and E_e conditioning at that time. Include the history if M_e is insufficient to predict pay and future memory. The evaluator may condition on the fixed body throughout, or use sufficient state for the Bayesian prediction. Let U_e be the expected remaining pay, with terminal U zero. Then

    U_e = E_e[R_e+U_{e+1}].

Sufficiency is needed across both ways of getting to the memory. For example, let θ be a fair sign, M=θ in one arm and M=−θ in the other. The two memory marginals agree. If action M earns θM on each of n episodes, continuation pay differs by 2n. The common state for this comparison must retain the dependence on the body. Working in a single fixed body and conditioning on the whole learner state is sufficient at a fresh physical reset.

Within an episode ask the critic for expected remaining pay to reset plus U_{e+1} of the memory that actually emerges. If it already prices every write inside the episode, the only extra contrast needed at a turn with history h is

    E[U_{e+1} | h,a] − E[U_{e+1} | h].                                   (8)

This is just the tower property. It changes the endpoint of the return. The old age, memory and ordinary rule used to price the row must be the ones at the time of the row. An act-independent shift is immaterial for this contrast. A critic that holds the rule frozen inside the episode also misses changes before reset.

For n autonomous episodes after release put q_e=E_e R_e and d_e=E_e[R_{e+1}−R_e], the latter defined up to the penultimate episode. Both have short lived labels. Number these episodes from zero. Let Δ compare the two distributions reached on release and their ordinary continuations, and let μ be the signed difference of the two release distributions. Then

    μ U₀ = n ΔE q₀ + Σ_{j=0}^{n−2}(n−1−j) ΔE d_j.                        (9)

Indeed, expand each later payment around the first by successive differences, then take expectations. This also holds for realised totals replacing q₀ and d_j by their labels. Drift common in expectation cancels. Repeating the first advantage n times misses exactly the second term. In the nudge2 fork after one clumsy episode the first unaided difference was −280.5 according to the rounded logs. Repeating it 49 times gives about −13,744, against +83,230 actually earned after release. After three good episodes the same extrapolation gives −43,992 against +91,420. These are realised paths. The drift term includes sampling variation and does not measure a conditional expectation from one pair.

The same sign reversal occurs in each of the five available one-episode comparisons. In jobs 49511 and 49515 the supplied controller acts during episode 50. Each column subtracts the same learner left alone, from jobs 49277 and 49469. The last column is the difference in the realised 49-episode average less the difference in episode 51, corresponding to w below.

| Life | Episode 50 | Episode 51 | Episodes 51–99 total | Later change per episode |
|---|---:|---:|---:|---:|
| v5 nudge2 | +130.3 | −280.5 | +83,230 | +1,979 |
| carry0 n0 | +78.5 | −307.4 | +14,423 | +602 |
| carry0 n1 | +170.6 | −112.1 | +20,972 | +540 |
| carry0 n2 | −35.8 | −12.7 | +38,569 | +800 |
| carry0 n3 | +281.6 | −374.9 | +33,964 | +1,068 |

These related starts share a seed and the supplied controller. The first unaided differences are individual observations, not estimates of conditional means with known sign. In the additional 100-turn intervention on v5 nudge2 (49514), the difference over episode 50 is +23 and the sum after its reset is +84,691. The first number mixes the supplied commands, physical carry and the learner's response in the rest of that episode. Only the latter sum isolates carry through memory at a reset.

### A scalar forecast of the change that remains

Relative to the true conditional mean q_e of the next unaided episode, what is missing at reset is

    w_e=U_e/n−q_e,                   n=episodes remaining including e.

It is in units of one episode. It can have either sign, and is zero with one episode left. There is an exact equation with a two-episode label that does not require knowing q_e,

    w_e = [(n−1)/n] E_e[R_{e+1}−R_e+w_{e+1}].                              (9a)

Insert U_e=q_e+E_e U_{e+1} and E_e q_{e+1}=E_e R_{e+1}. The factor is fixed by the life left. The equation targets w itself. Defining a different residual relative to a fitted q_e+b_e adds −b_e+[(n−1)/n] E_e b_{e+1} to its recursion. To credit a command during episode e use the conditional contrast of

    pay from the command through this reset + (n−1)(R_{e+1}+w_{e+1}).       (9b)

Use only the first term in the last episode. Conditional expectation of the second is exactly that of the continuation in (8). A fitted error b at w_{e+1} shifts the command contrast by (n−1) times the difference between E[b | h,a] and E[b | h]. A large error common to the commands cancels. A small action-dependent error can persist for the rest of life.

There is a limited variance statement. Let ε_e be the realised right hand side of (9a) before taking the conditional mean, minus the true w_e. It is known by the start of e+2 and has conditional mean zero at e. For any square-integrable products with scalar weights t_e fixed by the start of e,

    E(Σ t_e ε_e)² ≤ 2 Σ E[t_e² ε_e²].                                    (9c)

Use the nested history through each reset, including the final record. The equations must be centred conditional on that history. Terms separated by two episodes or more are orthogonal. Group even and odd terms and use the squared triangle bound. The factor 2 is sharp. Let only episode 1 have a random centred payment, unseen before that episode, with all other pay zero. For c_e=(n_e−1)/n_e, ε₀=c₀R₁ and ε₁=−c₁R₁. With three or more episodes use weights 1/c₀ and −1/c₁ to attain equality. More precisely, for c=(n−1)/n and g_e=U_e/n,

    E_e ε_e² = c² [ Var_e(g_{e+1}−R_e) + E_e Var_{e+1}(R_{e+1}) ].

This follows by conditioning first at e+1. If all episode returns lie in a common interval of width D, the bracket is at most 5D²/4. No independence of visits or reset memories is assumed. These are errors of equations evaluated at the true forecast. Fitting the forecast from all the future rows and then treating it as known invalidates the centring argument. Unrolling (9a) directly on the tape gives the realised remaining average less R_e. Adding R_e and multiplying by n recovers the noisy full return. Identification of w and the cost of solving the equation still matter.

One can keep the cancellation between adjacent labels. Put A_e=c_e t_e with A_{−1}=A_last=0, g_end=0 and η_e=R_e−q_e. Then

    Σ t_e ε_e = Σ [A_e (g_{e+1}−E_e g_{e+1}) + (A_{e−1}−A_e) η_e].

Expand R_{e+1}+w_{e+1}=g_{e+1}+η_{e+1} and collect the coefficients of η_e. The right side is a sum of martingale differences. Thus the exact second moment is the sum of the expected squares of the brackets, keeping the cross term within each. Smoothly varying weights can remove much of the ordinary episode noise. A change in what the whole remaining life earns still bears the full weight.

## 5. Which part can share a calibration?

The following is an identification result under a stated class, with population moments. It gives a bound on what could be learned from ordinary rows. It does not assume those moments are known or repeat in a single life.

Fix a signed release contrast μ. For predictable scalar weights t_e on ordinary episodes define

    D_t h = E Σ t_e (h_e−h_{e+1}),        h_end=0.

It suffices to match μ h=D_t h on the possible errors of a fixed continuation forecast ĥ. In fact the prediction

    Y = μ ĥ + Σ t_e(R_e+ĥ_{e+1}−ĥ_e)

obeys exactly

    E Y − μ U = (μ−D_t)(ĥ−U).                                            (10)

Subtract U from the forecast and condition the remaining reward increment at the beginning of its episode. If ĥ=U and μ is fixed the residual variance is E Σ t_e² s_e², where s_e²=Var_e(R_e+U_{e+1}). This follows from martingale orthogonality and includes shared randomness inside each episode. Estimating μ from the same data brings additional error.

More explicitly take the class h_e=φ_e'β, with age included and φ_end=0. Set

    δ_e=E_e[φ_e−φ_{e+1}],      ℓ=μ φ,      G=E Σ δ_e δ_e'/s_e².

Assume 0<s_e²<∞ and finite moments. Balance on the whole class is possible precisely when ℓ belongs to the range of G. In that case

    t_e=ℓ'G⁺δ_e/s_e²,                  E Σ t_e² s_e² = ℓ'G⁺ℓ.              (11)

Indeed E Σ t_e δ_e=GG⁺ℓ. The difference between any other solution and this one is orthogonal to it under the weighted square norm, so this is the least variance of the martingale component under exact balance. For ĥ=0 and U in the class the raw sum Σ t_e R_e is unbiased, but its variance can also contain variation in the realised feature balance. Conversely any vector z in the null space satisfies δ_e'z=0 almost surely at every ordinary episode. Adding φ_e'z changes no ordinary conditional equation. If ℓ'z differs from zero it changes the desired answer. Further restrictions on feasible returns might bound that component. The rank of realised single draws φ_e−φ_{e+1} does not establish this conditional rank. A weight using the realised next memory is generally not predictable.

Two limits matter. The release law μ is itself unknown for an untried block. And even fully observing the release memory need not settle the value. Suppose ordinary behaviour leaves a bit unset. Supplied rows set it. The next l autonomous episodes are identical in two bodies even after setting it. After that the set bit leads to commands earning +h per episode in one body and −h in the other. The ordinary pay is zero. The observations, learning code and release memory can agree exactly until the first revealing command, yet values differ by 2h(n−l). If an ordinary tape reaches such a command with probability q under a common coupling up to that time, any estimate has worst mean absolute error at least (1−q)h(n−l), by the triangle inequality on identical tapes. No particular rate of transfer follows from the small size of the memory or the number of rows it has processed.
