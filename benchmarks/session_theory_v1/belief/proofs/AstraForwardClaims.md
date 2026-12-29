# Grading an issued forecast while the learner changes

Use the actual learner, including its future writes, over its actual remaining life. A claim about following a frozen rule has to be graded on that experiment, or corrected for subsequent departures. The choice of a rule from earlier data is allowed. Choosing a forecast for evaluation because its outcome was striking is a different operation.

A probability statement can be conditional on one fixed physical body or under a law that averages over bodies. Below the choice of law is held fixed within each calculation. A correct forecast under one law need not be correct under the other.

## 1. A sharp statement from one try

At the instant of issue, include the facts used to choose the command, including its private randomization, in the conditioning information. Suppose the forecast m is the conditional mean of the actual later outcome G. If G≤U and its conditional variance is at most v, then for d>0

    Pr(G≤m−d | issue) ≤ min{ (U−m)/(U−m+d),  v/(v+d²) }.                       (1)

The first inequality uses Markov on U−G. For the second apply Markov to (G−m−v/d)². Both bounds together are sharp. Put the low atom at m−d and the other at m+min{U−m,v/d}, with masses giving mean m. This assumes the low atom is possible under any lower support bound. If m=U or v=0, a downward surprise has probability zero.

If the variance is known **exactly** and L≤G≤U, write a=m−L and b=U−m. For 0<d≤a, v≤bd gives the variance branch of (1). For bd<v≤ab the sharper bound at the terminal outcome is

    1 − (v+ad)/[(a+b)(b+d)].

Indeed for x=G−m the function 1−(x+a)(x+d)/[(a+b)(b+d)] majorizes the indicator of x≤−d on [−a,b]. Equality holds by mixing two mean-zero laws supported on {−d,b} and {−a,b}, with variances bd and ab respectively.

If the only quantity known is a mean with no upper bound, finite variance bound or other tail premise, a low outcome can be arbitrarily probable. For the number D of down turns including the present down observation, D≥1 is a fact. A forecast m for this count obeys

    Pr(D≥k | issue) ≤ min{1,(m−1)/(k−1)},      1<k≤h.

This is sharp for integer thresholds. An individual announcement of 12 followed by 246 or more would have probability at most 11/245. A negative count is outside the support without any test. Substituting different medians, outcomes averaged over repeated runs, or a start chosen by subsequent duration into this single-issue test is invalid.

**What near certainty tells.** Conditional on the actual body let μ be the true mean and v_phys a valid conditional variance upper bound. For any announced m, with conditional probability at least 1−δ,

    m−μ ≥ m−G−√[v_phys(1−δ)/δ].

The fixed-body mean is exactly exposed by one outcome if v_phys=0. But under an uncertain body the variance also contains Var(μ | information). For instance a body carries one unobserved bit worth 1 or 0, with probability .8 of 1 under the prior. Given the body, pay is deterministic. The honest mean .8 still suffers a failure with probability .2. A claim that many places have nearly deterministic outcomes on a particular body does not provide a numerical bound for a selected new place. Nor does it bound the uncertainty over bodies.

## 2. What can be graded every turn

Write H_i for the history including all writes just before command i and F_i for the history through that command, before seeing its response. Use E_i for expectation given F_i and E_i^− for expectation given H_i. The issued q_i is F_i-measurable. Its matching pre-command value is v_i=E_i^− q_i under the actual private command law. Let G_i=Σ_{j=i}^T r_j, Q_i=E_i G_i, V_i=E_i^− G_i. Thus Q and V are true values for the learner that will keep writing. All terminal continuations vanish. Features needed to compute an issued claim and its error must be preserved at issue.

A coherent system has q_i=Q_i and v_i=V_i. With S_{i−1} the pay already received,

    S_{i−1}+V_i  →  S_{i−1}+Q_i  →  S_i+V_{i+1}

is the martingale of conditional forecasts of the **same total pay**. This follows directly by conditioning. The first innovation is from the private command. The second, ε_i=r_i+V_{i+1}−Q_i, is from the response, including the written memory. Therefore (1) also bounds the probability that the conditional forecast of this same terminal outcome ever falls by d below its current value. Stop it on the first such fall or at death. Its stopped variance is at most the original terminal variance, by conditional total variance. The stronger terminal-only bound for specified large variance need not hold for this stopped forecast. One may reveal the two-point forecast taking values −d and b first, then raise the variance on the low branch without changing its mean.

A direct test uses each **actual response** once. After command i let U_i be a valid known upper bound on its remaining pay, and suppose q_i<U_i. Under coherence

    E_n = ∏_{i≤n} (U_i−r_i−v_{i+1})/(U_i−q_i)

is a nonnegative martingale starting at one. Each factor has expectation one given F_i. A negative numerator would itself violate coherence under that bound. A claim equal to U_i requires attainment with conditional probability one. Stopping at the first crossing gives Pr(ever E_n≥1/δ)≤δ. This is a test under the stated law, conditional on the selection already made. It is not a decision threshold for the learner. The test can have little power when U_i is remote.

For completed, nonoverlapping trials one can likewise multiply (U_i−G_i)/(U_i−m_i) for each trial, using that trial's own announced mean, upper bound and realized outcome. For binary hits with sequential probabilities q_i, the probability of still having no hit once Σ−log(1−q_i) reaches x is at most exp(−x). Overlapping claims about one future outcome cannot be graded by multiplying these completed-trial factors. A single hidden bit can settle every one of them.

If a posterior mixes over bodies, any event of prior predictive probability ≤δ has conditional probability at most min(1,δ/w) on an individual body of birth mass w>0. This is immediate from the mixture and may say nothing for a rare body. Without further assumptions there is no pointwise guarantee for a particular zero-mass body.

## 3. Three different readings of the same response

Let the issued parent be q_i^−, the report at the real child before updating the predictor be v_{i+1}^−, and the actual read after the write be v_{i+1}^+. Hold the question and history fixed when comparing these reads.

    δ_live = r_i+v_{i+1}^+−q_i^−
           = [r_i+v_{i+1}^−−q_i^−] + [v_{i+1}^+−v_{i+1}^−],
    δ_fit  = δ_live − (q_i^+−q_i^−).

The first line is the full forecast revision under a correct belief. The last is a residual of the refitted row, using the same child. The three numbers can be very different. Suppose a fair unknown sign θ pays θ on every turn and the first pay discloses it. With h turns left the prior claims are zero. A stale child gives θ, the live revision is hθ, and the refitted equation gives zero. With q_h=h b, solving this one lesson against the old child gives b=θ/h. Conditioning on the pay directly or solving the self-consistent deterministic equation gives b=θ.

For a different fixed question Z, let Δm=E[Z|H_{i+1}]−E_i Z, s²=E_i ε_i² and K=Cov_i(Z,ε_i)/s² for a positive s², otherwise K=0. Then

    Var_i Z−E_i Var(Z|H_{i+1}) = K²s² + E_i(Δm−K ε_i)².                       (2)

Conditional total variance gives the left side as E_i Δm². Orthogonal projection gives (2) since ε_i is measured at the child. The scalar innovation captures the full write only when the remainder vanishes. For a jointly Gaussian raw observation O and Z, the full update is Cov_i(Z,O) Var_i(O)⁺(O−E_i O). That cross-covariance requires a law. As an example, a landing displays a fair sign θ. After reset, the learner remembers θ and issues a=θ for final pay aθ. Its actual life forecast stays at one, with zero innovation, while the worth of the fixed command +1 changes from zero to θ. A correct update has already used the raw observation. Scoring the resulting change as independent evidence would use it twice.

## 4. How much one walk says about the issued overclaim

This section does **not** assume the forecasts are right. Define their errors b_i=q_i−Q_i, b̄_i=v_i−V_i=E_i^− b_i. For overclaim use the opposite sign from the innovation above,

    d_i=q_i−r_i−v_{i+1}=b_i−b̄_{i+1}−ε_i,       C_i=q_i−v_i.

The write in v_{i+1} is the actual one. Condition through the selected command at t. The sum to death satisfies

    D_t=Σ_{i=t}^T d_i
       = q_t−G_t + Σ_{i>t} C_i
       = b_t + Σ_{i>t}(b_i−b̄_i) − Σ_{i≥t} ε_i.                               (3)

All terms are at their issue histories. The first equality after the definition telescopes the reported reads. The last telescopes their errors. Later command fluctuations have zero mean before each command and the response innovations have zero mean given the command. They are orthogonal, including across times, regardless of how the learner changed. Consequently

    E_t D_t = b_t,
    Var_t D_t = E_t[ Σ_{i>t} Var(b_i|H_i) + Σ_{i≥t} Var(r_i+V_{i+1}|F_i) ].     (4)

For q_t−G_t alone the same expression uses Var(Q_i|H_i) in the first sum. If the claim of interest was v_t before the command, include the t-th coin too. A variance upper bound for (4) can be used in the one-sided confidence calculation of section 1 in place of the raw return variance. The variance in (4) is not automatically known.

On a fixed fully observed deterministic body with deterministic updates, the response term vanishes except where there is fresh randomness such as a reset. Include random inputs that affect a write in the correct part of the filtration. If b_i is constant across the actions at each later history, D_t then gives the initial overclaim **exactly** on one path, however much the rule and the level errors move. Near-exactness depends on the variation of the *error* across actions and the response variance. A calm critic alone is insufficient. If a later action has true values ±1 with equal chances, and reported values given by the true values plus a common constant, the later command variance falls from one to zero. Reversing those reported signs raises it from one to four.

**A score already available on the tape.** For any pre-command baseline u_i let L_j=Σ_{t<i≤j} C_i. Then

    Var_t(q_t−G_t)−Var_t D_t
      = E_t Σ_{i>t}[2 C_i(G_i−u_i)−C_i²]
      = E_t Σ_{j>t}[C_j²−2 L_j d_j].                                           (5)

Subtract the two variances in (4), expand Var(q_i−Q_i|H_i), and use E_i G_i=Q_i to get the first equality. For the second, q_t−G_t=D_t−L_T, with E_t L_T=0, E_t L_T²=E_t Σ C_i². Each d_j is known before the later coins, so E_t[L_T D_t]=E_t Σ L_j d_j. Thus the second score can be accumulated forward. The raw and forward scores agree in conditional expectation. They are not pathwise equal.

If the denominator is positive, the conditional variance minimizing constant multiplying the later C_i in (3) is

    1 − E_t[Σ_{j>t} L_j d_j] / E_t[Σ_{j>t} C_j²].

The unscaled correction helps exactly when the expected score in (5) is positive. This is a property of the claims at the actions drawn from the actual rule. It does not grade a command that this rule never used. A ratio of two random sums on one tape need not estimate the optimal multiplier accurately or without bias.

## 5. Overlap and the cost of an unfinished forecast

Let f_i be any scalar tag known through the chosen command, before the response. Define L_0=0, L_i=L_{i−1}+f_i. For any prefix n,

    Σ_{i≤n} L_i d_i
      = Σ_{i≤n} f_i b_i − L_n b̄_{n+1}
        + Σ_{i≤n} L_{i−1}(b_i−b̄_i) − Σ_{i≤n} L_i ε_i.                         (6)

Substitute the expression for d_i and collect the endpoints. The last two sums have zero mean and joint mean squared magnitude

    E Σ_{i≤n} [ L_{i−1}² Var(b_i|H_i) + L_i² Var(r_i+V_{i+1}|F_i) ].            (7)

This is the error about the random first two terms in (6), not generally the variance of the statistic itself. It holds for fixed n or at bounded stopping times at completed rows. The stopped row must be included predictably. If a tag is chosen after seeing its outcome the orthogonality can fail.

Equation (6) is a one-pass read of all earlier tagged forecast errors. It is also the reason the same later payment cannot serve as independent evidence for many overlapping predictions. In a prefix the charge L_n b̄_{n+1} is unresolved. At death it vanishes. If every forecast overstates its true mean by B until the end and there are no response innovations, every d before the last can be zero. At a physical reset an error regarding what a memory will earn in later episodes need not vanish.

## 6. What a forward correction can identify

For any issue, b_i=E_i[d_i+b̄_{i+1}]. One row measures the difference between overclaims. Correcting an entire forecast before the end requires a premise connecting the mistakes. A simple one is b_i=f_i′β in predictable features of that issue, with a fixed β shared across the questions. The features may read the learner's memory. Define f̄_{i+1}=E_{i+1}^− f_{i+1} under the actual next command law, zero at the true end. Then

    d_i=(f_i−f̄_{i+1})′β−ε_i,
    E_i [d_i−(f_i−f̄_{i+1})′β]=0.                                             (8)

The current f_i is known before the response. A one-turn instrumental write accumulates

    A ← A + f_i(f_i−f̄_{i+1})′,       y ← y+f_i d_i.

The corresponding linear equation is Aβ=y. This is the ordinary temporal-difference moment applied to the error of the stored forecast. On a deterministic body without additional row randomness the equations in (8) hold even before multiplying by f_i. Otherwise the realized child can share noise with ε_i. Using the realized difference as its own instrument then requires an extra orthogonality argument.

With fixed q_i=f_i′w and matching features, the correction w−β solves exactly A(w−β)=Σ_i f_i r_i, on the same finite tape. When the original base, memory or features moved, recomputing all old reports with current weights usually changes this calculation. A solve on the original records is about forecast errors as issued. It is not automatically a corrector for a new way of acting.

At a genuine end the vector version of (6) instead gives the estimating equation

    A_full=Σ_i f_i f_i′,       y_full=Σ_i L_i d_i,         L_i=Σ_{j≤i} f_j.

Here y_full−A_full β is the sum of two martingale transforms with the price (7) in each direction. This version uses an entire observed continuation and has the explicit unfinished boundary above. Neither estimating equation promises invertibility, a small error in response to noise, or unbiasedness after a random matrix inverse. The feature tie, coverage and its persistence when the forecasts affect the policy remain assumptions.

No new objective appears. Actual cumulative pay defines the value question. Its conditional means determine the innovation and the forward identities. An inference rule still needs a shared law of the unknowns or a defensible restriction on forecast errors. Identical rows need not resolve alternatives never tried.

## 7. A selection trap on a spell of poor pay

A fresh episode need not give a fair calibration statistic if it is retained based on what happened later. Consider one down state charging cost c>0 on every turn starting down, including the exit turn. The body is deterministic. At each down turn the held rule's private coin commands an exit with probability p and otherwise keeps the body down. Up is absorbing and pays zero. Put H=1,000, p=.04 and λ=1−p. The exact action values for h turns left are

    Q_h(exit)=−c,       Q_h(stay)=−c[1+T_{h−1}(λ)],       T_k(λ)=Σ_{j<k} λ^j.

These values are known at issue. The miss scored with the **next actual command** is e_i=Q_{h_i}(s_i,a_i)−r_i−Q_{h_i−1}(s′_i,a_{i+1}). It has conditional mean zero through the current command. The conditional next action is the sole source of its randomness. If that next action is averaged exactly, the corresponding miss vanishes on every row.

As in a test omitting the last row of the episode, let τ be the first exit command and n=min(τ,H−1) the number of scored down turns. Because the actual-command child terms telescope, the total miss D satisfies

    D/c = 0                                     if τ=1,
          τ−1−T_{H−1}(λ)                        if 2≤τ≤H−1,
          H−1−T_{H−1}(λ)                        if τ≥H.

For example when 2≤τ≤H−1, the first command stays and the last down child is up. Thus D=Q_H(stay)+cτ. In the censored case the final child has one remaining turn down and Q₁=−c. Hence E D=0, yet for every retained spell with n≥50,

    D/(cn) ≥ 1−(1+1/p)/50 = .48.

The spell had to survive many commands that were unlikely to end it. Their positive misses are no longer balanced by early exits. More precisely, sum the first H−1 cases with probabilities p λ^(τ−1), and the censored case with probability λ^(H−1). For c=1 the result is

| Statistic | All episodes | Conditional on n≥50 |
|---|---:|---:|
| Probability retained | 1 | .135298 |
| Mean total D | 0 | 48 |
| Mean of D/n | −1.487115 | +.619544 |
| Variance of D/n | 8.307302 | .008879 |

Even the mean over **all** individual episode ratios is biased by the random denominator. On two independent retained episodes, predicting the previous D/n beats predicting zero for the next, with expected squared errors .017758 and .392714 respectively. An apparently transferable bias can thus be created entirely by how forecasts are graded.

This illustrates one failure mode, without implying it explains a particular real tape. A prospective comparison can mark each eligible history before its response, including early exits. For a predictable forecast a_i and a conditionally mean-zero miss e_i, each score 2a_i e_i−a_i² has conditional expectation −a_i². The same is true up to predictable nonnegative weights in a total score. A weight based on previous checkpoints can be allowed. A weight based on the current episode's final visit count is generally not predictable. A common positive normalization of the final total keeps its sign, but need not preserve its zero-drift expectation or support an uncorrected significance claim.

A frozen checkpoint's child at the next actual command includes the effect of a changed rule. A child evaluated at the mean command generally differs from the expected child under the command law. Neither is in general the live post-write child in (3). The three readings test different claims.

[Finite checks](AstraForwardClaimsChecks.mjs)
