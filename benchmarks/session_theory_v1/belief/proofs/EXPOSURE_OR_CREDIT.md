# Too little exposure, or information lost in the read?

A large slope error alone does not distinguish the two. The full-tape Bayes risk has an exact expression under a specified observation law. Even without such a law, a better prediction computed solely from the old tape can prove that the tape was underused. A null comparison cannot certify that more data are necessary.

## 1. The least possible error depends on a law

Fix the query. A typical example is the true smoothed action slope g of a specified held rule, at a stated place, age and direction. Let D include the full raw history available at the time of the prediction, the query, and any private computational randomness. The law of the query matters if its presence itself reveals something about the body. Let T=T(D) retain the inputs actually available to a predictor ĝ, so ĝ is measurable given T. For any square-integrable law,

    E‖g−ĝ‖² = E tr Var(g|D)
             + E‖E[g|D]−E[g|T]‖²
             + E‖E[g|T]−ĝ‖².                                              (1)

Condition twice to remove the cross terms. The first term is the least mean squared error reachable by any predictor from D. The second is the cost of information discarded by the read. The third is the cost of how the retained information is used. A program retaining all the rows may have zero second term with large third term. An equivalent conditional version given D uses just tr Var(g|D)+‖E[g|D]−ĝ‖².

For a specified future observation block Y the part of the first term recoverable from that block is exactly E‖E[g|D,Y]−E[g|D]‖² by the same decomposition. A large first term need not imply that more practice of the current rule is informative. Keep the same target g throughout. Counting how much the critic's answer moved while the target itself changed is different.

**Same old tape and same externally measured squared error, any split.** Consider one place and an act clipped to [−1,1]. U and θ are signs fixed once, U fair and E[θ|U]=ρU. Pay is

    r(a)=U−H a²/2+θ(a−b)₊²,          0<b<1.

Condition on an old tape with at least one act and every act ≤b. Suppose the behavior receives only those observations and has no extra information about θ. The tape tells U exactly and has the same law for every ρ. If its selection or the behavior depends on U, the conditional frequency of U can change, which does not affect the squares below. At present mean zero with symmetric Gaussian raw command σZ the true mean slope is cθ with c=E[2(a−b)₊ 1{|σZ|<1}]>0. A zero read has squared error c² for all ρ. The irreducible term is c²(1−ρ²), the sum of the avoidable terms c²ρ². At ρ=0 the old records cannot help. At ρ=1 they suffice. The sign of the correlation with a retained reading, rather than the size of the miss alone, can distinguish these cases when a valid later label is available.

## 2. How much of a raw observation concerns the slope?

One exactly solvable law puts levels, action slopes, body parameters and persistent misfit in a joint Gaussian θ with prior covariance C₀. The raw record at i is Y_i=X_i θ+ε_i with a fresh conditional normal innovation of covariance R_i independent of the past and of θ. An exact deterministic equation may have R_i=0. Reuse of a persistent discrepancy should not be modeled as a new independent draw. If row coordinates are selected adaptively, require each design to be known just before observation given the past and private command, and include in the likelihood everything giving information about those choices.

For today's scalar query g=b′θ use the current b in **all** the terms. With C_{i−1} the prior covariance just before row i,

    S_i=X_i C_{i−1} X_i′+R_i,                c_i=X_i C_{i−1} b,
    C_i=C_{i−1}−C_{i−1}X_i′S_i⁺X_i C_{i−1},
    P_min=b′C_n b=b′C₀ b−Σ_i c_i′S_i⁺c_i.                                 (2)

Gaussian conditioning on the whole innovation of the row proves (2). The fraction of the remaining slope variance removed is c_i′S_i⁺c_i/(b′C_{i−1}b) for nonzero denominator. It lies in [0,1]. When b was chosen after the tape, (2) is a pathwise decomposition of the final covariance at the query. The past fractions need not be forecasts available on those earlier turns. The individual terms also depend on the order in which correlated observations are conditioned.

For a sure, fixed-design linear law stack the raw X_i in X. Write θ=θ₀+C₀^{1/2}u, with u a standardized normal. Observations pin its projection on the row space of X C₀^{1/2}. If Π denotes the projector there, the remaining variance is ‖(I−Π) C₀^{1/2}b‖². Repeats add no new constraint. These are statements about a common law on the raw observations and the target. A model trained to predict the next observation does not by itself provide the joint law of that observation and the slope of the continuation.

**Nuisance levels.** With a fixed joint Gaussian design, write the raw observation in centered form as Y=xg+e by conditional regression, e independent of g with covariance Ω. The design x includes any part of the level or body tied to the slope. For positive finite prior slope variance, the added precision is x′Ω⁺x if x is in the range of Ω. Otherwise a noiseless contrast of Y recovers g exactly. With unrestricted nuisance levels Lβ and independent white errors of variance s², projection off the level columns gives information ‖(I−Π_L)x‖²/s². The scalar free-intercept version is Σ(x_i−x̄)²/s². A separate level at every point can remove the entire signal.

**A regular likelihood.** For a scalar target g(θ,D), differentiable in θ holding D fixed, the Bayesian information inequality gives

    E(ĝ−g)² ≥ b′[I_prior+Σ E I_{i|past}]⁺b,             b=E ∇_θg.

To see it, integrate the derivative of (ĝ(D)−g(θ,D)) times the joint density by parts in θ. With vanishing boundary terms and common regular support, E[(ĝ−g)∇ log density]=b. Project the error onto the joint score. Its second moment is the information in brackets by conditional orthogonality of the successive scores. The required score is that of the true likelihood including all informative coordinates. A deterministic landing moving as θ changes is a moving point mass. Treating the critic's empirical miss as its observation noise is not justified by this inequality.

## 3. Effective dimension and the gap of the one-turn write

For a fixed design and one scalar motor let the pay observations be y=Zθ+Lβ+noise, where Z_i=x_i b_i′, b_i′θ is the local slope and β are nuisance levels. Use Gaussian white noise of variance s² and a nonsingular Gaussian slope prior with covariance C₀. Treat the pay and landing observations jointly as linear Gaussian. Under only second moments one obtains the corresponding linear-prediction calculation. Give the levels a diffuse independent prior, taking the limit, and denote the orthogonal projection on the level design by Π_L. Write

    E_x=Σ x_i²>0,        A=Z′(I−Π_L)Z/s²,      C=(C₀⁻¹+A)⁻¹,      d_eff=tr(AC).

If the query distribution has B=E_today b b′ and C_all is the posterior covariance after adding the landings under the same joint law, then

    P_min,today = s² d_eff/E_x
                  + tr(C Z′Π_L Z)/E_x
                  + tr[C(B−Z′Z/E_x)]
                  − tr[B(C−C_all)].                                        (3)

Indeed tr(C Z′Z)=s² d_eff+tr(C Z′Π_L Z). The first term is the dimension read under the exposed directions. The second is the part obscured by the levels. The third changes the grading distribution to today's directions and may have either sign. The last subtracts the uncertainty resolved by the innovation in the landing given the pay. It is nonnegative before subtraction. If locations or the design themselves contain landing information, account for that in the conditioning before using this fixed-design formula.

With a proper independent level prior use its ridge smoother in place of Π_L. Correlated levels require regressing the shared part into Z first. Several motors share the same pay observation and in general require the entire joint design including cross terms. For E_x=500 and P=7.5, the single-factor reading would give 3,750 effective directions at s=1 or about 1,913 at s=1.4. It needs the final three corrections in (3) and the avoidable errors in (1) all to vanish.

**Where a one-turn bootstrap loses information.** Let Y be the centered vector of all raw observations and let Σ=Var Y, c=Cov(Y,g). Suppose the tested one-turn equations with current children are linear, Aθ̂=B Y, after centering. For a fixed feature design an example is A=Φ′W(Φ−γΦ⁺), with Φ⁺ evaluated under the current rule. B maps the raw observations to the tested targets. On the identified subspace let the returned slope be ĝ=a+l′θ̂+d′Y, where d allows a direct landing route. Then

    w=d+B′A⁻ᵀ l,               P_min=Var g−c′Σ⁺c,
    E(ĝ−g)²−P_min = (a−E g)² + ‖Σ^{1/2}(w−Σ⁺c)‖².                          (4)

The formulas follow by expanding the square. They are exact for the joint Gaussian law, and otherwise compare to the best affine predictor. If only L Y is retained, the extra price already committed by this compression in the Gaussian case is

    c′Σ⁺c − c′L′(LΣL′)⁺Lc.

The remaining part of (4) concerns the use of the compressed statistic. A and B here are fixed conditional on the design. If the next-state features or training trajectory depend on the outcomes, the linear formula for w is in general only a local sensitivity. The conditional statement (1) still holds. Replaying a row has no effect on the full-data term of (1).

## 4. A test that can prove the tape was underused

Keep the same target rule for grading and use the actual undiscounted continuation if that is the target. Let s denote a pre-act place including age. Denote by G_i the actual summation of pay from command i to the terminal clock and by ψ_i the conditional score of the issued act in its raw mean. For a Gaussian disturbance σZ before clipping, ψ_i=Z_i/σ on raw commands. The conditional expectation given the issued act also works where no other channel uses the raw value. For any pre-command baseline b_i,

    Y_i=ψ_i(G_i−b_i),                 E[Y_i | s,body]=g(s).

All future actions follow the stated rule. With an action-dependent control Q₀ replace the formula by ψ_i(G_i−b_i−Q₀(s,a_i))+E_p[ψ Q₀|s]. This is differentiation of the current command density alone. In an evolving life the later pay grades the continuation actually used. A frozen-policy claim then requires additional conditions.

For any supplied correction w(D,s) using only the information that was available to the original learner at prediction time, independent of the grading innovation conditional on the history,

    E[2 w′(Y−ĝ)−‖w‖²] = E[‖g−ĝ‖²−‖g−ĝ−w‖²].                                (5)

A positive difference proves at least that much avoidable risk given the same data. This test does not need to estimate the large term Y′Y. With the baseline predictor zero the score of a supplied read w is 2 E w′Y−E‖w‖². Differences of such scores compare two predictors. For a fixed set of old-data corrections w_k, the best population linear combination removes c′B⁺c with c_k=E w_k′(Y−ĝ), B_kl=E w_k′w_l. It lower bounds avoidable error if the coefficients are part of the allowed predictor. Choosing and grading coefficients on the very same finite labels can manufacture a gain. A negative grade for one attempted correction does not establish that more physical data are required.

If a baseline uses other episodes, fit **all** target preparation including any mean by age on its training episodes only. Episodes used to grade a shared, re-estimated baseline need not give independent estimates of the score. In a finite evaluation, retain uncertainty from the whole preparation and recognize any common seeds.

**Two fresh refits.** Let A and B be fresh teaching sets, conditionally independent given the body, old data and the common random smoothing variable e, with the same conditional mean slope change d̄(e)=E_A d_A(e)=E_B d_B(e). An independent shared evaluation draw and identically distributed independent teaching sets suffice. Then

    E[d_A(e)′d_B(e)] = ‖E_e d̄(e)‖² + tr Var_e d̄(e).                        (6)

Using independent e in the two factors removes the last term. Within each change, common smoothing draws for the saved and updated read are legitimate. Even the corrected product measures the expected change of the class after the given amount of teaching. It measures true squared error only if the fresh reference has the required conditional mean. A shared bias can disappear from the comparison. A reproducible change to an incorrect target can contribute all of it.

## 5. The spread of the grade itself

For a predictable read w_i and fixed start or pre-start baseline b, define B=σΣ w_i′Z_i and let G be episodic pay. The revealed noises give orthogonal increments, and the reward preceding command i has zero expected product with that increment. Therefore

    E[(G−b)²−(G−b−B)²] = σ² E Σ_i (2w_i′g_i−‖w_i‖²).                        (7)

This is a variance-reduction interpretation of the score. It does not force a small sampling error. Multiple variance scales can coexist. In particular a score of 7 per motor over 1,000 commands and 6 motors at σ=.1 accounts for 420 units of squared return. Against a return SD of 590 it removes only about 0.12 percent of variance if the baseline is the overall mean. Conditional baselines can help, though they do not make overlapping returns independent.

When the physical and training continuation is deterministic given the issued actions and the initial history, an additional exact control is available. Fix any predicted advantage C_j(s,a) centered over the held action law at each place. Subtract Σ_{j≥i} C_j from G_i inside Y_i and add E_p[ψ_i C_i|s_i]. Every later term has mean zero given the history just before that command. The resulting target remains unbiased. For the true held advantage A_j, the remaining-pay identity gives

    G_i − Σ_{j≥i} C_j = V_i^p + Σ_{j≥i}(A_j−C_j),
    Var(G_i − Σ_{j≥i} C_j | history before i)
       = E_i Σ_{j≥i} (A_j−C_j)².

This last formula concerns the variance of the controlled return before multiplication by the score. In a stochastic transition or reset there are extra martingale increments. This is one reason a cheap real-tape grade may remain inconclusive even when it is centered correctly.

## 6. Checking the fresh teachers against real pay

Use the same held rule, target clock, places, ages, smoothing law and motor weights in every quantity. Let S be the saved slope and F₁,F₂ the reads taught from two new sets. Include S and the query in the information D₀ available before fresh teaching, and write D_i for D₀ together with fresh set i and all randomness used in that refit. Use a real-pay label with mean g conditional on the body, query and both fitted reads. Separate grading episodes suffice. Reusing the refit's own labels generally fails. For a learning procedure started from scratch the comparison is still to the best predictor with access to D_i. To test optimality using fresh data alone, the baseline in this comparison must also be available to that restricted predictor. Write Δ_i=F_i−S and F̄=(F₁+F₂)/2. Define

    C=E Δ₁′Δ₂,         L=E‖F₁−F₂‖²/2,          D=C+L=E(‖Δ₁‖²+‖Δ₂‖²)/2,
    Q=E (g−S)′(F̄−S),   A=score(F̄)−score(S).

The score is the one in §4. Expanding the square gives E‖F̄−S‖²=C+L/2 and

    A=2Q−C−L/2.                                                              (8)

If each F_i is the conditional mean of g given D_i under the grading law, its error is orthogonal to its own change Δ_i. Hence Q=D and A=C+3L/2. No assumption on the accuracy of S or on independence of the fresh sets is required for this implication. In fact either refit separately must gain exactly its expected squared shift, by the same orthogonality. More generally, for D>0,

    ½ Σ_i E‖E[g|D_i]−F_i‖² ≥ (Q−D)²/D = (A−C−3L/2)²/(4D).                     (9)

Apply Cauchy to the inner products of E[g|D_i]−F_i with Δ_i, averaging over i as well as the data. Equality in the score check tests only this one component of the error. Any supplied function of D_i can be used as another test in (5). The bound has a constructive interpretation. Replacing F_i by S+(Q/D)Δ_i improves the two refits' mean risk by exactly the right side of (9) when Q/D is a known population coefficient. A factor estimated on held-out lives needs its own grade.

Suppose now the fresh fits are conditionally independent and identically distributed given the fixed body, old information and common query, which together determine g. Put μ=E[Δ_i|body,D₀]. Then C=E‖μ‖², L=E‖Δ_i−μ‖² and Q=E(g−S)′μ. Thus for C>0,

    E‖g−S‖² ≥ Q²/C,       ½ Σ_i E‖g−F_i‖² ≥ L+(C−Q)²/C.                        (10)

The second follows by subtracting 2Q−D from the first. If C=0 then Q=0 and the mean square of a single fresh read exceeds that of S by L. Relations (10) concern the **total** error, while (9) bounds the **avoidable** part. In the scalar Gaussian case with S the correct old posterior mean, fixed conditional variance P, and two equally precise observations g+ε_i with independent Gaussian errors of variance N, the fresh gain factor is r=P/(P+N). Now C=r²P, L=r²N and Q=D=rP. Consequently P=D²/C and the new variance is DL/C when C>0. Mixing different gains across queries usually loses equality. C alone can understate P by an arbitrary factor.

**Scope of a rejection.** For a fixed real body and repeated random tapes, these statements concern optimal prediction under that evaluation law. Indeed if the full query and held rule are specified, conditioning on a fixed body makes g a function of the query. Under that law the projection error in (9) equals total risk, which says nothing by itself about identification across possible bodies. A correct Bayesian read averaged over its own prior need not pass after conditioning on one particular body. Conversely a calibration failure under the real law can be due to a wrong prior, an approximate write, or aiming at a different target. A posterior for discounted return is not being tested on its own target if the score uses undiscounted pay. Equations (8)–(10) are population statements. Form differences on matched queries and average before squaring a discrepancy. Noisy estimates of C can be negative. A median over lives does not in general preserve any of the identities.

[Arithmetic checks for the scalar laws and projections](AstraDriftCreditChecks.mjs)
