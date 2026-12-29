# Which part of later learning can change today's choice?

The level of later improvement can be very large while its contribution to a choice is zero. The relevant question is which later gains change **because of the issued command**. One can measure a specified contrast in expectation on the actual learner, and state exactly what a shorter calculation has to assume. Nothing below prescribes a trial, a duration, or a changed control objective.

## 1. An exact comparison

Work on a finite life of T turns, across physical resets. Write H_i for the history through the latest weight write, before the private command at turn i, and F_i for the same history through that command. Include any private randomization that affects future learning in the appropriate history. Use p_i for the actual conditional law of that command. Define

    Q_i = E[Σ_{j≥i} r_j | F_i],             V_i = E[Q_i | H_i],
    q_i = the reference claim as issued,    v_i = E[q_i | H_i],
    L_i = Q_i−q_i,                         N_i = V_i−v_i,
    l_i = L_i−N_i.                                                            (1)

All end continuations vanish. The law for (1) may condition on a physical body or integrate over it. Keep that choice the same on both sides of a comparison. The actual program, including all later weight changes, defines Q. For a claim about a mean command, v_i must still be the conditional average under the **issued** law when applying these equations. The value at the mean need not equal that average.

First suppose q_i prices today's command with the pre-command actor frozen thereafter. Let U_{i+1}(π) price the frozen actor π from the observed landing, under the conditional law **after** the observation. Let π_i and π_{i+1} denote the two frozen actors before and after this row. Then

    L_i = E[D_i + N_{i+1} | F_i],
    D_i = U_{i+1}(π_{i+1}) − U_{i+1}(π_i).                                    (2)

Subtract the two continuation values at the same landing under the same updated information. This removes changes in what is known about a fixed actor at that landing. D_i prices the newly frozen actor's change. The second term prices all further learning, including later opportunities the command causes or removes. For an approximate q_i the equations using (1) remain exact, but L also contains the error of the frozen claim. A measured average shortfall against later life pay cannot separate these sources by itself.

For two supplied commands or command distributions a and b at the same history let q(a)−q(b)=g≥0. A reversal occurs exactly when

    Δ = L(b)−L(a) > g.                                                        (3)

Differences in l suffice. A common level drops out. The loss of taking a relative to b with the same subsequent program is (Δ−g)₊ if one would take the better of the two. This is a one-decision comparison. It is a comparison to an optimal continuation only when the program really is one.

If a and b are the only commands and have probabilities p and 1−p in (0,1), and L lies in [l,u], a known N gives the sharp bound

    Δ ≤ min{ (N−l)/(1−p), (u−N)/p }.

Indeed L(a)=N−(1−p)Δ and L(b)=N+pΔ. Nonnegative gains require a premise such as a genuine option to keep the old policy and a continuation that uses that option optimally. A prescribed learning code can lose by learning.

## 2. The observable contrast and its variance

Define the signed error and its suffix using the **post-write** child

    e_i = r_i + v_{i+1} − q_i,                 Z_i = Σ_{j≥i} e_j.
    ε_i = r_i + V_{i+1} − Q_i.

One sign convention for an overclaim is −e_i. Direct substitution gives

    e_i = N_i−N_{i+1} + l_i + ε_i,
    Z_i = N_i + Σ_{j≥i}(l_j+ε_j).                                             (4)

Here E[l_i | H_i]=0 and E[ε_i | F_i]=0. Consequently E[Z_i | F_i]=L_i and E[Z_i | H_i]=N_i. For two supplied current command laws covered by p_i write w_i=(db−da)/dp_i, with subsequent code unchanged. Then

    Δ = E[w_i Z_i | H_i].                                                     (5)

There are no later likelihood ratios in (5). This intervention changes only the current command law. If a different reported propensity, a hidden draw or a different update also changes later behavior, its change must be included in the intervention law. For a partial sum through j, add N_{j+1} at the cut inside the expectation. A reset is generally not an end. A point command outside the mass of a continuous command law requires a regularity or transfer assumption to recover by (5).

Adding a pre-command level B_i to q_i and v_i with B_{T+1}=0 changes e_i by B_{i+1}−B_i. It changes Z_i by −B_i and leaves (5) exactly unchanged. This transformation holds the actual program fixed. It shows why drift of the reported rate by itself cannot determine the comparison.

The conditional variance of the *whole* ledger, over repetitions with the same initial information, satisfies

    Var(Z_1 | H_1) = E[Σ_i Var(L_i | H_i) + Σ_i Var(r_i+V_{i+1} | F_i) | H_1].   (6)

This is orthogonality of the two successive innovations in (4). The second term vanishes in a fixed deterministic body with deterministic resets and writes once all private randomness is included through F_i. Under uncertainty over the body even a deterministic landing can deliver news. With any such uncertainty, (6) still upper bounds the first term. Zero ledger variance guarantees zero omitted contrasts on covered commands, almost surely. Small variance controls the size of a collection of such contrasts. Below all expectations condition on the initial information and all variables used in variances have finite second moments.

For pre-specified, possibly history-dependent centered tags w_i, let g_i=E[w_i L_i | H_i], I=EΣ w_i² and B=EΣ l_i². Conditional Cauchy followed by Cauchy across visits gives

    EΣ |g_i| ≤ √(I B) ≤ √(I Var Z_1).                                         (7)

A count bound follows from EΣ g_i²/E[w_i² | H_i]≤B, with 0/0 interpreted as zero. In particular, at a positive margin m_i, the expected count of reversals **weighted by** m_i²/E[w_i² | H_i] is at most B. Rare or uncovered actions can defeat an unweighted inference. No estimate of Var Z_1 follows from one large or small Z_1. One episode ahead, or many overlapping suffixes, are different experiments.

## 3. What the write says

Fix one decision and condition throughout on its history. Let S be any read of the just-issued row and the written memory. Put

    w=(db−da)/dp,    D=E[w | S],    b₀(S)=E[Z_i | S],    m=E[Z_i | A_i,S].

Here A_i is the full command used in the density ratio. Conditional projection gives

    Δ = E[D b₀(S)] + E[(w−D)(m−b₀(S))].                                      (8)

The terms involving w−D times any function of S have zero mean. When m=b₀(S), the post-write read carries all relevant conditional mean dependence. Then

    |Δ| ≤ min{ sd(b₀(S)) √E D²,  span(b₀) E|D|/2 }.

Both bounds are sharp. In the second, E|D|/2 is exactly total variation of the two laws of S. In particular the omission cannot affect this choice when the read has the same law under both commands. For an insufficient read add at most √(E w²−E D²) times the root mean square of m−b₀. Including the whole command in S can make sufficiency trivial while doing nothing to reduce D.

An important qualification is that Z_i includes e_i. If only the future after the write is summarized by S, first remove E[w e_i] and apply (8) to Z_{i+1}. The first term in this split can be estimated as a one-row moment. For exact frozen claims, E[w e_i]=E[w D_i] with D_i as in (2). Sufficiency of the landing for the physical body does not by itself imply sufficiency for the learner's future pay.

For a centered vector S let C=E SS′, d=E Sw and c=E S Z_i. Regress both w and the centered suffix on the same S. The two residuals are orthogonal to S, hence

    |Δ−d′C⁺c| ≤ √[(E w²−d′C⁺d)(Var Z_i−c′C⁺c)].                              (9)

The expression d′C⁺c is exact, for example, if the read is sufficient as in (8) and either D or b₀ is affine in S. It is also exact if the residuals happen to be orthogonal. The write and one-row law may supply d. The link to later pay sits in c. Plugging the mean landing into a nonlinear write does not generally give the mean read. For a supplied linear read and a deterministic body there is no such distinction.

### Two laws with the same first write

A is free and B costs ¼. Command j reveals θ_j, one of two independent fair signs. The learner records it in a scratch weight. A forced second turn copies that weight to the active command u, initially zero. The last pay is uθ_R, with R=A in law I and R=B in law II. Physical resets between turns erase all traces outside the weights. The final command is allowed to be zero or a sign.

The full response distribution under each first command, the first write and the true immediate change D₁=0 are identical in both laws. Even the true frozen claims are identical, 0 and −¼. For a fair first command N₁=½ in both. But L(A),L(B) equal (1,0) and (0,1) respectively. In law I A wins by 1¼, in law II B wins by ¾. The later pay identifies a relation that the first row leaves open. In particular the full first response law can be too little, even before approximating it by a mean. A delayed copy is used solely to keep the first frozen-value change identical.

## 4. One-turn calculation for a shared read of future learning

The following identity avoids a suffix target. Use any vector f_i of reads **before** the command, with f_{T+1}=0. It can include the current memory and remaining life. Put Δf_i=f_i−f_{i+1}. For now take population expectations over the actual moving policy. Define

    G=EΣ w_i L_i,    A=EΣ f_i Δf_i′,    d=EΣ w_i f_{i+1},    y=EΣ f_i e_i.
    A′λ=d,           u_i=λ′f_i,         u_{T+1}=0.                               (10)

Every solution gives the same u almost surely. Indeed

    A+A′ = E[f₁f₁′ + Σ Δf_i Δf_i′].

Any null direction of A or A′ therefore vanishes on all reads. Conversely any such direction is null for both matrices. Both d and y are orthogonal to the kernel. Thus (10) and Aβ=y have solutions even with redundant features, and

    G_read = EΣ (w_i+u_i)e_i = EΣ w_i e_i + d′β.

This is the usual linear temporal-difference equation for what is left out of the issued claims, and its transpose for a supplied comparison. No additional price is attached to learning. The correction d′β is a scalar. If d=0 the fitted future correction vanishes, irrespective of the size of the estimated future learning level.

**Error without an extra factor of lifetime.** Set

    R₁=−u₁,     R_{i+1}=w_i+u_i−u_{i+1},     1≤i≤T.

Then

    G−G_read = EΣ_{i=1}^{T+1} R_i N_i,       EΣ R_i f_i=0,
    EΣ_{i=1}^{T+1} R_i² = EΣ_{i=1}^T w_i².                                      (11)

For the first identity substitute (4) and collect the N terms. The second is (10), since E w_i f_i=0. For the last, expand the square. The extra terms are

    E[u₁²+Σ(Δu_i)²+2Σ w_i Δu_i]
       = 2 EΣ u_i Δu_i − 2 EΣ w_i u_{i+1} = 0.

Consequently for **every** fixed coefficient vector b,

    |G−G_read| ≤ √(EΣ w_i²) √(EΣ (N_i−b′f_i)²).                                (12)

A single supplied comparison can be the only nonzero tag. If N is a linear read, (12) is exact for the aggregate even for nonlinear action contrasts. If only a time-dependent level is missing, it can be represented by time features and need have no effect on the comparison. The bound concerns a sum of squared errors, not the mean per turn. A poorly conditioned solve can still have large statistical error. The identity controls changes in u, not its magnitude. For example if f_i keeps every earlier tag, the exact prefix u_i=Σ_{j<i}w_j is possible and its variance can grow linearly with i.

### What survives on one path

Take **any** u_i and n_i computed before command i, zero at death. They may be updated from previous rows. Let δ_i=N_i−n_i. With R as above, no fit assumed,

    G−EΣ (w_i+u_i)(e_i−n_i+n_{i+1}) = EΣ R_i δ_i.                               (13)

This again follows from (4). If n predicts N correctly, any such u is valid. If the transpose balance in (11) holds and the residual δ is a fixed linear read of f, it drops out. For all other cases (13) gives a product bound by Cauchy. The size of R is observed. Its alignment with the unknown error in n is not.

Do not automatically replace expectations in (10) by sums and claim (11) for one re-used tape. For T=1, f₁=1 and w a fair sign, suppose e₁=w. The true G=1. The population right-hand sides d=EΣ w_i f_{i+1} and −EΣ w_i Δf_i are identical. Their sample versions are 0 and −w. The second fitted u₁=−w erases the entire signal. Even the first version can be biased in longer cases. Take two turns with w₁=w the same fair sign, w₂=0, f₁=1, f₂=w, e₁=w and e₂=0. The target is again 1 and N=0 fits exactly. Now the path gives d̂=1 and Â=2−w, so the first fitted estimate is 1+w/(2−w), of mean 4/3. A predictable implementation of (13) avoids this particular anticipation, but still has to earn a small right-hand side.

For example setting u_i=Σ_{j<i}w_j makes R_i=0 up to T, with only R_{T+1} left. Then (13) is unbiased for arbitrary n because δ_{T+1}=0. This is the full prefix and can be noisy. It is no evidence for a hand-picked truncation.

A direct prospective test uses any command response c_i, prescribed before the row is observed and centered over the private command. Let C_i=Σ_{j≤i}c_j. From (4) and rearrangement,

    EΣ (2 C_i e_i−c_i²)
      = EΣ (2 c_i Z_i−c_i²)
      = EΣ [ l_i²−(l_i−c_i)² ].                                              (14)

Positive expected score certifies a missing comparison on the tested distribution. Zero score of one proposed read does not certify absence. An individual total is not this expectation. At an unfinished cut the future boundary remains.

## 5. Changing commands for more than one turn

For a supplied alternative command law b on the same histories use the actual reference reads q_i,v_i **under p** on both courses, and leave the response and memory code unchanged. Suppose b is absolutely continuous with respect to p, including any private choices needed for its writes. Set W₀=1, W_i=∏_{j≤i} db_j/dp_j. Summing the definitions of e_i and changing law gives

    J(b)−J(p) = E_b Σ(q_i−v_i) + E_p[(W_T−1)Z_1].                              (15)

The first term uses visits under b. The second prices what the reference misses. In (4) the response innovations have zero mean under either command law, and the common N₁ cancels. Thus

    |E_p[(W_T−1)Z_1]| ≤ √[ E_p(W_T−1)² · E_pΣ l_i² ].
    E_p(W_T−1)² = E_pΣ W_{i−1}² E_p[(db_i/dp_i−1)² | H_i].

A sharper first bound is the sum of E_p[W_{i−1} sd_p(db_i/dp_i | H_i) sd_p(L_i | H_i)]. These results follow either from (4) or by noting that the increments W_i−W_{i−1} are orthogonal and pair only with the current l_i. In particular if the omission is common across covered commands at every visited history, (15) is exact using the first term alone for every covered course. If b changes many actions, overlap can be tiny. A guarantee for one comparison does not automatically extend to a whole changed course.

## 6. A separate guarantee when the whole-life law has known weight

Let P be the target controlled law and M the predictive law. Suppose M^π dominates wP^π on complete histories for each supplied policy π, with 0<w≤1. Assume a **common** total-pay range of length R across both laws and the policies compared. Suppose π* is optimal under P, and π under M. Then

    J_P(π*)−J_P(π) ≤ R min{1,(1−w)/w}.                                       (16)

For w<1 write M^a=wP^a+(1−w)N^a separately for each policy a. Optimality under M gives w times the difference on the left at most (1−w)[J_N(π)−J_N(π*)], bounded by (1−w)R. The other bound is the entire range, and w=1 is immediate. An M-optimality error η adds η/w to the second bound, before taking the smaller one.

The bound is sharp up to ties. On [0,1] give A and B respective pay 0 and min{1,(1−w)/w} under P, and 1 and 0 under N. The mixture can choose A. In contrast, variation distance alone gives the valid bound 2R(1−w). The crossover with a separate bound L√(2T log(1/w)) is at L=R min{1,(1−w)/w}/√(2T log(1/w)) for 0<w<1. There is no weight-independent crossover constant.

These premises concern both policies, including ones never executed. A law fitted for sequential prediction along one actual path need not satisfy them. A guarantee for the optimal decision under M also requires that the critic actually implements that decision. Nothing here computes it by generating other histories.

## 7. Exactly what a single deterministic record can settle

There is a different answer if a **pointwise** sharing premise is defensible. Fix the body. Assume all responses and writes are deterministic given the history and private command, so ε_i=0. If there is independent reset noise this condition needs revisiting. Suppose

    N_i = f_i′β,              l_i(A_i)=x_i′γ,           E[x_i | H_i]=0,

with the same coefficients throughout. For example x_i may be a known centered function of the private command times a pre-command feature. The first representation concerns the common level, the second only the contrast. To use the result for a supplied new comparison, the second relation must hold there as well. This is an explicit extra premise. Equation (4) becomes an equation on **each row**, even under adaptive collection,

    e = Fβ + Xγ,      F_i=(f_i−f_{i+1})′,       X_i=x_i′.

Write P=I−FF⁺ for orthogonal projection off the changes in the common level. For one supplied contrast t′γ, only the part of X left after projection matters. Set B=X′PX. If t lies in the range of B then

    λ=PX B⁺t,       t′γ=λ′e,       ‖λ‖²=t′B⁺t.                                   (17)

Indeed λ′F=0 and λ′X=t′. If t is outside the range, some vector in the kernel of B changes t′γ while its X contribution is in the columns of F. These linear equations alone then cannot determine the answer. Additional facts about the body, the code or the sharing law may still do so. The rank test covers the specified comparison even when the rest of the critic is undetermined. Giving every visited memory its own level makes F span all the rows and P zero.

If the combined row error is ξ with ‖ξ‖≤s, Cauchy gives an error at most s√(t′B⁺t). More precisely let s₀ be the norm of the residual after projection on the columns of [F,X]. That unavoidable part of ξ is perpendicular to λ. The bound improves to √[(s²−s₀²)t′B⁺t]. Error of the representation at the new comparison is separate. A fitted residual supplies s₀, not an upper bound s. No noise level is inferred by counting a repeated fixed misfit as a fresh sample. With fresh response innovations and adaptive X the solve need not be unbiased.

### Three turns, with a known update

At each turn issue (u_i,x_i). The first coordinate is the current actor weight, initially zero. The second is a fair private sign. Pay is u_i−c·1{x_i=+1}. Observe the scalar response o_i=β+γx_i and apply the known write u_{i+1}=u_i+o_i. Take c=1/8 and no write after death. For h turns left the frozen claim is

    q_i = h u_i − c·1{x_i=+1} − (h−1)c/2.

Results on the actual learning path are

    e_i = (h−1)o_i,        N_i = h(h−1)β/2,        l_i=(h−1)γx_i.

At the first turn the frozen comparison of + against − is −1/8. The true comparison is −1/8+4γ. If the first two signs differ, both β and γ are recovered from the two responses, exactly as in (17). If both signs are +, the two bodies (β,γ)=(1/8,1/8) and (3/8,−1/8) have identical first two responses, writes, claims, drift and pay. The true comparison is +3/8 or −5/8. To have identical complete observations as well take the last sign +, or let the terminal row carry only its pay. In both bodies practice never lowers u. Merely knowing this monotonicity leaves opposite answers possible.

This calculation and (10) use different information. A linear common level alone gives a population identity. Exact separation on one deterministic tape needs the extra representation of the command contrast or an equivalent restriction. A mean landing at the commands already issued supplies neither restriction by itself.
