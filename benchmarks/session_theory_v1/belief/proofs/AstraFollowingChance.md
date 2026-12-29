# How much of a move follows chance?

A large slope on the rows that made a move, followed by a small slope on fresh rows, can be exactly what optimal learning produces. The avoidable loss concerns how the rule responds to the evidence. The selection gap alone does not measure that loss.

## 1. A case with one objective and a known answer

Let θ have prior N(m₀,P₀) and κ>0 be known. After choosing a_{t−1} the learner observes Y_t=θ+ξ_t and earns a_{t−1}Y_t−κa_{t−1}²/2. The ξ_t are independent N(0,R), R>0. Equivalently, a sure body has a distinct fixed unknown at each successive place. A saved row always contains the same ξ. There is no other observation of θ. A known independent act perturbation of fixed variance adds a common expected cost to every rule. Here a is the commanded mean.

Future readings do not depend on the commands. Every command can be chosen freely. The Bayes action after t rows for the whole remaining life is therefore m_t/κ. Write F_t for the information through row t, including any private computation randomness already used. Then

    P_t=(1/P₀+t/R)⁻¹,      m_t=P_t(m₀/P₀+Σ_{i≤t}Y_i/R),
    η_t=m_t−m_{t−1},       E_{t−1} η_t=0,       E_{t−1} η_t²=q_t=P_{t−1}−P_t.

Use slope units x_t=κa_t and let e_t=m_t−x_t. Start at x₀=m₀. On the n paid uses following rows 1 through n, the expected excess loss against Bayes, and the additional price against the actor told θ, are respectively

    L=Σ_{t=1}^n E e_t²/(2κ),            L_told−L=Σ_{t=1}^n P_t/(2κ).          (1)

Here L_told means the actual learner's loss against the told actor. Complete the square conditional on F_t. For a life with n+1 payments the first use has zero excess and adds P₀/(2κ) to the price against told. Computation steps with no intervening payment count only through the command finally issued. The coefficients of the alternative writes below describe mechanisms being assessed. They are not choices prescribed for a learner.

## 2. What an alignment measures

Start at any settled old mean m. Let P denote the remaining variance, Y a fresh reading of variance P+R about m and λ=P/(P+R). For every square-integrable move d measurable from Y and private draws,

    E[d(θ−m)] = λ E[d(Y−m)].                                                 (2)

Condition on Y. A fresh independent test reading of θ can replace θ on the left. For d=a(Y−m)/κ,

    training alignment = a(P+R)/κ,         fresh alignment = aP/κ,
    next excess = (a−λ)²(P+R)/(2κ),        expected gain = a(2λ−a)(P+R)/(2κ).

So an optimal mover, an arbitrarily timid one and a mover losing pay can have exactly the same fresh-to-training ratio. At a=λ, P/κ=1014 and λ=313/1014, the alignments are 1014 and 313 with no excess. The expected squared distance of the new optimal target from the old, multiplied by κ/2, is the news q/(2κ). Reusing a label to evaluate how far one moved confounds identification of θ with the unavoidable response to noise.

The equality is over the belief. With θ held fixed at a particular value, even the correct a=λ gives

    E_θ[d(θ−m−κd)] = [λ(1−λ)(θ−m)²−λ²R]/κ.

It is negative at θ=m. For an unconstrained posterior optimum the corresponding endpoint slope times any data-measurable direction is zero in expectation over the stated law. It need not be zero for one realized body.

For a genuinely quadratic return along recorded displacements let s₀ and s₁ be the two mean endpoint derivatives, B=s₀−s₁>0. The mean return change at a common multiple z of each displacement is zs₀−z²B/2. The recoverable pay over z=1 by a common rescaling is s₁²/(2B) if the optimum s₀/B is feasible. In the exogenous case this lower bounds loss against Bayes when the rescaling is a fixed admissible alternative under the law. With 1174 and −676 it would give 123.5 at z=.635. The same curve predicts +119.55 at .3 back. The reported simulator result there was +52 ± 23. A quadratic over that distance is an assumption.

## 3. Three distinct prices on the next payment

Whatever the code does, regress its realised change conditionally on the honest innovation,

    Δx_t=b_t+c_t η_t+u_t,       b_t=E_{t−1}Δx_t,
    E_{t−1}u_t=E_{t−1}(η_t u_t)=0.

If q_t=0 omit c_t η_t. From e_t=e_{t−1}+η_t−Δx_t,

    E_{t−1} e_t² = (e_{t−1}−b_t)² + (1−c_t)² q_t + E_{t−1} u_t².            (3)

The first term prices the old error left or overshot. The second prices underreaction or overreaction to this row's news. The last prices motion orthogonal to it, including certain nonlinear responses and independent computational noise. A predictable update can earn pay merely by removing an existing error. Repeating a correct calculation on evidence already used brings no new information. Any random variation between answers computed from the identical tape adds its conditional variance to squared error relative to their conditional mean.

Conditional on θ and averaging over independent Gaussian residuals at distinct places, selection also has an exact check independent of the birth mean. When every ξ_i is a fixed fact of a particular body, repeated replay in that body supplies no such averaging. Let x_t be any weakly differentiable output of the code with integrable derivatives and valid Gaussian integration by parts. Let Ȳ be the mean of the first t distinct readings. Then

    E_θ (x_t−θ)² = E_θ [(x_t−Ȳ)² + (2R/t) Σ_{i≤t} ∂x_t/∂Y_i − R/t].

Expand the square and integrate each noise coordinate once. Differentiate through every use of each original row. The sum counts the response of the final answer to the actual noise. For a hard sign jump there is also a boundary contribution, so ordinary point derivatives fail. On a controlled walk the true response may run through changed landings, later visits and later rows. Differentiating the optimizer on a frozen tape alone omits those paths.

## 4. Arriving late at the correct fit

Take g₀=0. A critic storing the local slope closes fraction β of the gap to the exact current slope, while its actor takes fraction α of the indicated Newton displacement. Here 0<β≤1 and α is the actuator gain in these units.

    g_t=(1−β)g_{t−1}+β(m_t−x_{t−1}),             x_t=x_{t−1}+αg_t,
    M = [[1−αβ, −α(1−β)], [β, 1−β]],
    (e_t,g_t)′=M(e_{t−1}+η_t,g_{t−1})′.

For j≤t the coefficient on η_j in e_t is the (1,1) entry of M^{t−j+1}. Orthogonality gives

    L=(1/(2κ)) Σ_{j≤t≤n} q_j [(M^{t−j+1})₁₁]².                              (4)

The roots have sum 2−β−αβ and product 1−β. Both lie strictly inside the unit disk precisely for 0<αβ<4−2β. For α=1, β=1/2 an isolated innovation moves x by .5, 1, 1.25, 1.25 of its due displacement on successive turns. The error coefficient at power l is 2^{−l/2} cos(lπ/4). Its squared sum for l≥1 is 2/5, so the expected excess over an infinite life is P₀/(5κ). In (3) this overshoot occurs despite c_t=αβ=1/2.

One can instead carry a global coefficient or transport the saved slope by subtracting Δx_{t−1} from g_{t−1} before using that old estimate. This is exact transport for a quadratic of known bend. At α=1 it leaves e_t=(1−β)(e_{t−1}+η_t), which lags without overshooting. At β=1/2 its infinite price is P₀/(6κ). When the old slope is transported correctly and the critic and actor both settle on every row, excess is zero. Lag by itself need not amplify noise.

Even the entire action trace together with the observations can fail to locate this lag. A slow coefficient fit x_t=(1−β)x_{t−1}+βm_t passed straight to the actor gives exactly the same commands on every tape as an exact coefficient m_t and an actor moving fraction β toward it. Distinguishing them requires inspecting at least one intermediate read. Similarly, a uniform multiplicity c for every datum gives exactly the same posterior mean as a single use with prior variance cP₀. Agreement on commands does not establish agreement on uncertainty.

## 5. Counting the same evidence again

Optimizing one correct likelihood repeatedly until it settles does not change its optimum. If the writer treats row i as c_i fresh observations at time t, with fixed multiplicities or multiplicities independent of the observations, put

    b_i=c_i/(R/P₀+Σ_{j≤t} c_j)−1/(R/P₀+t).

The implemented coefficient less m_t is Σ b_i(Y_i−m₀). Its expected next excess is

    [P₀(Σ b_i)²+R Σ b_i²]/(2κ).                                             (5)

For random independent multiplicities (5) is conditional on them. Average it for the unconditional price. The first part is a change of effective prior weight. Unequal reuse also changes which residuals set the mean. Equal multiplicities with a fixed common value c>0 give b_i=O(t⁻²) and a summable price. The claimed precision can still be wrong by a factor approaching c. For row selection depending on the measured misses the first, samplewise expression for the discrepancy remains true. Taking the multiplicities outside the expectation in (5) then generally fails.

A different writer takes x_t=(1−β)x_{t−1}+βY_t. Solving this recurrence gives a mean-square error against θ of P₀v+Rβ(1−v)/(2−β), v=(1−β)^{2t}, for 0<β<2. Subtract P_t by conditional orthogonality. Its next excess is

    [P₀v + Rβ(1−v)/(2−β) − P_t]/(2κ).

This use of a fixed gain on new raw outcomes has a lasting floor. The same gain on posterior means in Section 4 need not.

## 6. A step normalized by its own size

For a scalar Adam update from zero moments with bias correction, no clipping or weight decay, old error zero, and exact new slope η with variance q, write A=κ times the optimizer's rate. Then Δx=Aη/(|η|+ε). In the ε→0 limit the next excess is

    [q + A² − 2A√(2q/π)]/(2κ).                                             (6)

This follows from E|η|=√(2q/π). Even the best fixed size leaves fraction 1−2/π of the possible learning gain unrealised. Observing only the sign loses this much, since the conditional mean given the sign is sign(η)√(2q/π).

For completeness at ε>0 put a=ε/√q, c=√(2/π), and M(a)=E[1/(|Z|+a)] for a standard Gaussian Z. Then

    M(a) = c exp(−a²/2)[π erfi(a/√2)−Ei(a²/2)]/2,
    M′(a)=1−c/a−aM(a),
    2κ × excess = q+A²(1−2aM−a²M′)−2A√q(c−a+a²M).

Here erfi and Ei denote the imaginary error function and real exponential integral. Integrating the half-normal density by parts gives the displayed differential equation. To fix its integration constant, separate the integrand on [0,1] into 1/(z+a) and (exp(−z²/2)−1)/(z+a). Thus M/c+log a tends to (log 2−Euler's constant)/2 as a decreases to zero, by setting u=z²/2 in the integrable terms. Expanding the square proves the price. At q=0 the command stays put for positive ε and zero moments.

With nonzero moments and clipping there is no literal fixed size. For any realized Adam step, use (e_{t−1}+η_t−Δx_t)²/(2κ) for the conditional cost once the row and computation are known. This requires the true posterior of the stated law. A rate in the optimizer's configuration cannot determine the loss.

## 7. How far one honest write moves

For a fixed quadratic in vector rule coordinates with known common downward bend K≻0, let U be its told optimum. Its posterior target is U_t=E_t U with covariance C_t=Var_t U. These refer to the same physical and statistical query throughout. With a conditionally jointly Gaussian scalar row Y and target U, define c=Cov_{t−1}(U,Y), S=Var_{t−1}Y>0 and Z=(Y−E_{t−1}Y)/√S. Conditioning gives

    ΔU_t=c Z/√S,                   C_{t−1}−C_t=cc′/S,
    v′ΔU_t=sign(v′c) Z √[v′(C_{t−1}−C_t)v].                                (7)

A previously settled actor should move by ΔU_t. Otherwise add the old discrepancy U_{t−1}−a_{t−1}. Zero row variance means no new information. For several Gaussian outputs the normalized square ΔU_t′(C_{t−1}−C_t)†ΔU_t has a chi-squared law of degree equal to the rank removed. This follows by diagonalizing the covariance of ΔU_t. A scalar projection selected after a vector observation need not have the preselected projection's normal law.

No measured bend appears in (7) because the memory has already represented uncertainty in the **optimizer**. For a gradient g, C_t=K⁻¹ Var_t(g) K⁻¹. Identical readings about g at a common origin and bends κ versus 100κ require displacements differing by a factor of 100. Slope spread alone cannot convert pay into movement.

Without normality, for every preselected linear read v,

    E_{t−1}(v′ΔU_t)²=v′[C_{t−1}−E_{t−1}C_t]v.

This fixes a second moment only. A movement of the wrong sign has the same square. If the body's bend H is unknown but positive definite and the quadratic query fixed, the target becomes U_t=(E_t H)⁻¹ E_t(HU). Now E_{t−1}[(E_t H)ΔU_t]=0. Put B_t=E_t‖U−U_t‖²_H. Completing the weighted square gives B_{t−1}−E_{t−1}B_t=E_{t−1}‖ΔU_t‖²_{E_t H}. In general it is this weighted quantity that is conserved.

## 8. Detecting motion that the evidence cannot sustain

Return to scalar slope units and e₀=0. Define D=Σ E(Δx_t)² and Q=Σ Eη_t²=P₀−P_n. In the product space over times and outcomes, Δx=η−Δe and ‖Δe‖²≤4‖e‖². The triangle inequality gives

    L ≥ (√D−√Q)²/(8κ).                                                       (8)

When D≤Q improve the denominator to 2κ. Indeed Σ E η_t e_t=Q−Σ E η_t Δx_t≥Q−√(QD), and Cauchy bounds the left side by √(2κLQ). Persistent nonzero mean squared movement with a finite information budget must cost linearly. The same argument applies in action coordinates with the K norm, replacing Q by tr K(C₀−E C_n) and dropping κ in the denominator. Conversely D=Q is possible with Δx_t=−η_t. Matching a size is insufficient.

For any predictable scalar z_t of finite second moment, set z_{n+1}=0. With physical actions,

    L ≥ κ [E Σ z_t Δa_t]² / [2 E Σ (z_{t+1}−z_t)²].                          (9)

Use E Σ z_t ΔU_t=0, sum by parts against a_t−U_t, and apply Cauchy. The formula requires a nonzero denominator. For z_t=Δa_{t−1} use z₁=0 and keep the terminal zero. Thus predictable further movement or reversal can reveal a failure to track a common target, even when its scale is unknown. Computing the loss in pay still needs curvature.

A fixed query has a simpler test. For every statistic Z in F_i and j>i, E[Z′(U_j−U_i)]=0. For actual actions d=a_j−a_i, the sum of the two excess losses is at least

    (E Z′d)² / (4 E Z′K⁻¹Z).

Use Cauchy on the two endpoint errors. For a fixed linear read A of the rule at a finite set of old places known by time i, replace Z′d by Z′Ad and Z′K⁻¹Z by Z′AK⁻¹A′Z. A clipped output, a moving target, a post-selected cohort or a single body held fixed across all lives can break the null. A nonlinear action read need not preserve a martingale of weight means.

## 9. Which claims reach a controlled life?

A correct posterior alone does not make tracking the optimum of today's pay Bayes-optimal when acts change what is learned. For two turns let θ∼N(0,P), Y=aθ+ξ with independent ξ∼N(0,R), first pay Y−κa²/2 and second pay bθ−κb²/2. The second command uses the posterior mean divided by κ. A supplied first command a against zero gains

    −κa²/2 + P²a²/[2κ(R+Pa²)].

The second term is the variance of the posterior mean divided by 2κ. The gain is positive sufficiently near zero if P²>κ²R despite the zero immediate mean slope. A quadratic law for the entire continuation, including how its commands alter learning, would address a different target. A perfect critic of a held policy need not estimate that target.

For the saved HalfCheetah comparison the next 5,000 lived rows have evolving commands and visits, whereas the fresh comparison holds the rule at 39. Their alignment gap includes a change of population. In contrast the already observed statistic at 39, including the centring, can be frozen before measuring the change to 49. That is a possible test of Section 8. Selecting lives by performance during episodes 45–49 uses information later than the statistic. Freezing a statistic alone establishes neither the martingale premise nor a pay bound on the real body. The one-step miss also measures only part of the true slope. Neither the ratio of the two observed alignments nor an endpoint slope separates critic lag, reuse and optimizer error on those records unaided.

## 10. What replaces the budget when both the body and the learner move

A version of the movement bound holds even for endogenous observations. Its inputs reveal the missing assumption. Put the whole history, including the memory, in the state. Suppose the true Bayes advantage gap at the actual choice t is exactly

    V*_t−Q*_t(a_t) = ½ ‖a_t−u_t‖²_{K_t},

where u_t is the optimum at that history and K_t is positive definite. The claim is about the whole remaining pay with later decisions optimal. One can also use a global quadratic lower bound on the gap for the inequalities below. Successive conditioning of the Bellman equation gives whole-life loss equal to the sum of expected gaps on the actual path.

Set X_t=K_t^{1/2} a_t, T_t=K_t^{1/2} u_t. Use the information available at the decision, so both variables are adapted. Separate predictable change and innovation,

    b_t=E_{t−1} T_t−T_{t−1},        ζ_t=T_t−E_{t−1} T_t,
    D_c=Σ E‖ΔX_t−b_t‖²,             Q_c=Σ E‖ζ_t‖².

Here the differences run from decision 1 through n and the loss includes decisions 0 through n. Since Δ(T−X)=ζ−(ΔX−b), the same proof as (8) gives

    life loss ≥ (√D_c−√Q_c)²/8,

with denominator 2 if D_c≤Q_c. Likewise in (9) use the vector pairing with ΔX_t−b_t and the Euclidean norm, omitting κ and taking the initial error to be zero or including its endpoint term.

There is no reason for Q_c to be a finite initial stock of uncertainty. Even in a fully known body, the best command could alternate deterministically between two signs, with b_t accounting for the whole change. Or a fresh observed fair sign could decide the best command on every turn, giving Q_c proportional to life length despite zero uncertainty about the body. For a fixed optimizer and bend, b_t=0 and Q_c reduces to the posterior spread removed. A changing optimum requires information about how the query moves. The memory's current width alone cannot provide it.

## Checks

For 23 fresh rows, P₀ in {.25,1,2.5}, R in {.03,1,7}, α in {.2,.8,1,1.4} and β in {.15,.5,1}, represent θ−m₀ and the independent ξ_i as orthogonal coordinates of lengths √P₀ and √R. Compute actual commands as coefficient vectors in those coordinates. Over all 108 cases the innovation, conditional split, matrix response, multiplicity and fixed-gain formulas agree with the direct second moments within 3×10⁻¹⁵. The multiplicity check uses c_i=1+(i mod 5). Both bounds (8) and (9) hold throughout. Direct integration of the half-normal at a in {.01,.3,1,2,5} agrees with the two finite-ε coefficients through 1.2×10⁻¹¹. These are algebraic checks, with no estimate of the HalfCheetah effect sizes.
