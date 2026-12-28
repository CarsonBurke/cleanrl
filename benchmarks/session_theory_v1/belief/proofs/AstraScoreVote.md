# Correcting the act slope with the same life's residuals

**For the rebuild.** Keep the slope of pay plus the one-step landing value as the first read. To test specifically what the value misses, start the correction at the **next** turn. Remove the predictable part of each later random command's contribution to pay. Use the known distribution of the issued commands, including clipping. Judge a proposed correction on a later row on which the correction was already fixed. Sections 2 and 3 give different tests for the average slope and for the vote that uses the very same command. One cannot generally use the former in place of the latter.

This note uses the randomization already in the data. It prescribes no additional noise, fixed horizon, shrinkage constant or rule for changing policies. Its statements concern the single return actually earned. The symbol K below counts turns, not curvature.

## 1. The exact target and the two residuals

Fix the history H before the act, including the place and the learner's memory. Write A for the executed act, μ=E[A|H], b=A−μ and Σ=E[bbᵀ|H]. The places and weights can change each turn. Once a forced A has been supplied, continue the specified learner, with its later writes. Private choices affect the future only as accounted for by this conditioning and action law. In particular a persistent hidden draw that changes later acts cannot be silently replaced by a new independent draw.

Use indices 0,…,K from this start. Set U_j to the critic value recorded at H_j before command j, and U_terminal=0. Let V_j be this learner's true remaining value and e_j=U_j−V_j. Use the same stored endpoint on the two sides of each junction. With no discount put

    δ_j = r_j + U_{j+1} − U_j,             C_j = g_jᵀ b_j,
    Y_1 = δ_0,                              Y_K = δ_0 + Σ_{1≤j<K}(δ_j−C_j),
    R_1 = Y_1−C_0,                         R_later = Y_K−Y_1.

Here g_j can be any prediction fixed at H_j. More generally C_j can be any act function known before acting, centered under the actual conditional command law. For the conditional comparisons below, forcing A uses the same law of all retained first-row variables given A, including any recorded raw overshoot. If the slope estimate at an issued command uses the realized landing, multiplying it by b_j does not in general give a centered C_j. A pre-act linearization does.

Let Q(A) be full expected return after A and Q_K(A)=E[Y_K | H,A]. Then

    Q_K(A) = Q(A) − U_0 + ē_K(A),           ē_K(A) = E[e_K | H,A].             (1)

The later C_j vanish by iterated expectation. Their usefulness is quantitative. At H_j a vector g minimizes E[(δ_j−gᵀb_j)²|H_j] exactly when Σ_j g=E[b_j δ_j|H_j]. The reduction then equals gᵀΣ_j g. This is for the individual residual. Minimizing the variance of a correlated sum can use different coefficients. At a correct U the value residuals are martingale differences, as are their corrected versions, so their future cross terms vanish. A correct value can still leave noise.

For an arbitrary fixed K, or the end of life, the first act influences all the subsequent changes of place, rule and memory in (1). There is no assumption that later commands stay fixed. For feedback stopping, use a bounded stopping time with inclusion of each centered term decided before that command, and check the endpoint term at that stopping time without conditioning again on the realized length. A time-only level error can matter if the stopping time itself depends on the action.

**What the one-step derivative needs.** Write q₁(A)=∇ Q_1(A), distinct from the next control coefficient g_j at j=1. In a differentiable deterministic transition it includes the derivative of r+U_1 with respect to A. The usual r_a+Bᵀ∇_x U_1 is exact when B is the true landing derivative and U_1 depends on A only through the place. Include the derivative through changed memory if U_1 reads it. With random transitions one needs an honest derivative of the conditional expectation, for instance a path derivative under action-independent base noise with locally dominated difference quotients. Holding a fitted value fixed is a different one-step target if the recorded U_1 is updated on this row. All such discrepancies belong in the error of the first read.

Since Q_K−Q_1=E[R_later|H,A], an accurate one-step derivative can be corrected using R_later alone. In particular, if U is exact, E[R_later|H,A]=0. This says nothing about error of the body slope in a read of q₁. A wrong body slope still needs testing against R_1.

## 2. Which slope a random act shows

All expectations here condition on H. There are three useful but distinct targets.

* **Linear contrast of the executed acts.** On the range of Σ the coefficient is Σ†E[bY_K]. For C_0=gᵀb it equals Proj_range(Σ) g+Σ†E[b(R_1+R_later)] on that range. This is a projection under the issued law. For affine Q_K it is the physical slope. For a quadratic with centered symmetric departures it is the slope at μ. At a face, clipping generally breaks symmetry. A scalar quadratic with bend h adds the term −h E[b³]/(2 E[b²]) to that last slope. With a fixed affine correction, the actual centered b and its known moments suffice. The raw noise before clipping need not equal b.
* **Derivative in the policy location.** For raw X=m+ξ with fixed positive definite Gaussian covariance D and A=clip(X), the score S=D⁻¹ξ gives ∇_m E Y_K=E[S Y_K], assuming m changes only the density of X. Otherwise add E[∇_m E(Y_K|H,X)] at fixed X for explicit dependence of the write, baseline or continuation. Equivalently use E[S|A] if the raw sample has no other effect. For independent coordinates with standard deviation σ the lower and upper atom scores are −φ((-1−m)/σ)/(σ Pr(A=−1)) and φ((1−m)/σ)/(σ Pr(A=1)). Inside use (A−m)/σ². For an executed linear control subtract gᵀb and add E[S bᵀ]g, which is diag Pr(−1<X_i<1) times g. For a raw control gᵀξ add g. These are derivatives of the noisy rule. Using the raw score also differentiates through the law at a nonsmooth clip.
* **Average physical derivative.** Without clipping, Gaussian S gives E[∇Q_K(A)] by integration by parts when the derivative is integrable and boundary terms vanish. For an absolutely continuous action value with consistent face traces and integrable partial derivatives, differentiating through clipping weights the physical derivative by the interior indicator. A payoff jumping at a face still has a location score but need not obey that path derivative identity. Section 3 recovers the physical derivative on a declared class, including the atoms. In general none of these three is the point derivative at the noise-free command.

Keep the type of the first read and the correction identical. For example, for an unclipped location derivative an on-row path derivative of Y_1 with the correct mean plus S R_later is unbiased for ∇_m E Y_K. For the clipped location derivative multiply the valid conditional physical one-step path derivative by the indicator of an interior raw draw before adding S R_later. An accurate unmasked mean alone is insufficient. For the executed linear contrast, the first read must estimate Σ† E[bY_1]. If it cannot, use the full residual or retain the first-read error explicitly.

## 3. The vote for the issued command

The bound in AstraScaleDraw (2) contains (q−q̂)ᵀd with d=u−A, where u is fixed before acting. Even a correction unbiased for the average slope can be correlated with d.

For coordinate i use independent conditional commands, or condition throughout on all other coordinates with the corresponding conditional law. Assume the residual mean F(A)=Q_K(A)−C_0(A) is of degree at most two in A_i with other coordinates fixed, with the same physical derivative at a face. This is a local model over the support of the issued law. Mixed quadratic terms are allowed. Define

    Z=(1,b_i,b_i²,b_i³)ᵀ,   M=E[ZZᵀ],   d_Z=E[∂Z/∂A_i]=(0,1,0,3 E[b_i²])ᵀ,
    t_i = d_Zᵀ M† Z.                                                          (2)

Center b_i under the law used, holding its mean fixed in the derivative. Require d_Z in range M. An independent clipped Gaussian of positive width has a positive definite M. Use the moments of the known clipped law through degree six, with its two atoms. They can be obtained by integrating the normal density between the standardized bounds. For k≥2 the kth unnormalized raw standard-normal moment on [l,h] equals l^(k−1)φ(l)−h^(k−1)φ(h)+(k−1) times the moment of degree k−2. Start from Φ(h)−Φ(l) and φ(l)−φ(h). Use centered, scaled coordinates and a linear solve for conditioning.

Equation (2) is the least-second-moment solution of E[t_i P]=E[∂_i P] for all polynomials of degree at most three. The moment equations give the identity, and any change preserving them is orthogonal to the polynomial solution. Without clipping a Gaussian score b_i/σ_i² works for all sufficiently regular F, including nonpolynomials. With (2) put

    R=Y_K−C_0,         q̂_i=∂_i C_0 + t_i R.

Applying the identity to F and to (u_i−A_i)F gives exactly

    E[q̂_i] = E[∂_i Q_K],
    E[(∂_i Q_K−q̂_i)d_i] = E[R].                                                (3)

Thus a constant residual cancels from the slope and survives once **per coordinate** in the vote. A universal score multiplying the uncentered residual cannot remove this: constant F would require E[t_i A_i]=0 for all comparisons, whereas F=A_i requires E[t_i A_i]=1 for the slope.

For the desired full return replace Q_K by Q on the left of (3) and subtract E[d_i ∂_i ē_K] on the right by (1). If the first read is ĝ₁,i(A) and only the continuation is corrected, use q̂_i=ĝ₁,i+t_i R_later, replace E[R] by E[R_later], and add E[(∂_i Q_1−ĝ₁,i)d_i] on the right. This version requires the degree condition on Q_K−Q_1. Every step is conditional on the current history. None claims pointwise unbiasedness after the very command that provided the contrast.

**What cancels over the life.** For the full one-step correction K=1 and fixed action dimension p, the sum of E[R] over starts is E[return−U_birth]. Thus the signed read charge in (2) of AstraScaleDraw is exactly

    p E[return−U_birth] − Σ_t E[d_tᵀ ∇_a E[e_{t+1}|H_t,A_t]].                   (4)

The second term can be large. It is the unresolved change in value error across actions. For K>1 the residuals overlap and (4) is not the formula. In general Σ E[R] is the sum of endpoint discrepancies E[e_{t+K}−e_t], using the terminal value after the end. With a correct U both terms vanish in expectation for any K. With a level error constant across all possible endpoints at a fixed time the derivative term vanishes. A place-dependent level at the next state can vary with this act and be the entire missing slope.

**Weighting.** Multiplying the correction by a predictable scalar w adds (w−1) E[∂_i F] to the slope mean, and changes the right side of the second identity in (3) to

    (1−w) E[d_i ∂_i F] + w E[R].

Retain the endpoint charge. A fitted precision multiplier thus needs its own justification. In particular changing w along the path changes the telescoping weights. The cubic estimate can be very noisy. Necessarily E[t_i²]≥1/Var(A_i). If p_int is the chance of an interior action, testing A_i³−A_i also gives E[t_i²]≥27(2−3p_int)₊²/(4 p_int) by Cauchy–Schwarz, since the polynomial is zero at both faces and its square is at most 4/27 inside. These are identifiability costs. For a nonquadratic remainder h in F the additional charge in the weighted identity is exactly w E[d_i ∂_i h−(1+d_i t_i)h]. A small level error alone does not bound it.

**A check with a smaller multiplier that needs no new action.** For any proposed correction k_i(A) affine in that coordinate and specified before the row, use

    E[k_i ∂_i Q_K] =
      E[k_i ∂_i C_0 + (t_i k_i−∂_i k_i) R].                                   (5)

It is the same product rule. If only this check is wanted, replace t_i k_i−∂_i k_i by its projection onto quadratics. In a conditional coordinate with k_i=v+w b_i use Z₂=(1,b_i,b_i²)ᵀ and coefficient vector (0,v,2w E[b_i²])ᵀ applied to E[Z₂Z₂ᵀ]†Z₂. The moment vector must be in the Gram range. This preserves E[k_i ∂_i F] and minimizes the multiplier second moment using only four moments. Covariances with the first read and variation in the conditional response can still raise total variance. Unlike a single slope this check can annihilate the constant exactly in expectation for every preselected comparator.

**Size at a limit.** With raw A drawn before clipping from N(m,.1²), the following are root mean squares of the multiplier, divided by 10, the unclipped Gaussian score size. They follow from the moment recursion above, using k_i=1 for the quadratic check. The first column estimates the slope of the linear projection, the second the average physical slope for a quadratic, and the third also supplies (3).

| m | b/Var(A) | quadratic check | cubic vote |
|---:|---:|---:|---:|
| .80 | 1.02 | 1.03 | 1.04 |
| .90 | 1.15 | 1.28 | 1.58 |
| .95 | 1.34 | 1.76 | 2.55 |
| 1.00 | 1.71 | 2.74 | 4.43 |

For independent additive noise of sd 1 and 3,000 equally informative observations at m=1, the noise contribution to the sd of the cubic average alone is about .81. This compares with .18 in the unclipped calculation. The table concerns the cost of the multiplier. It does not measure the underlying slope error or guarantee independent observations on a path.

## 4. How much to correct when the readings share data

All matrices used to weight an innovation, and the directions and metrics testing its error, are fixed given the old information. If a design arrives first, condition on it and recenter. Use one common target q, which could be a projection of the above slope onto directions of the shared rule. Distinguish the information already used from the new contrast. Under a declared conditional law let m=E[q|old information], P=Cov(q|old information). Write the centered new contrast z as

    z = X(q−m)+η,   C=Cov(q−m,η),   Ω=Cov(η),
    D = X P Xᵀ+X C+Cᵀ Xᵀ+Ω,           G=P Xᵀ+C.
    m_new=m+G D† z,                    P_new=P−G D†Gᵀ.                         (6)

For jointly Gaussian deviations these are exact. With only second moments they describe the best affine correction and its error covariance averaged over the new observation. To prove it, subtract G D† z from q−m. The remainder is orthogonal to z, since any null direction of D also annihilates G. Squaring gives (6). The squared error in direction h falls by ‖D†ᐟ² Gᵀh‖². For a proposed matrix L, the corresponding change in squared error matrix, old minus new, is

    G D†Gᵀ − (L−G D†) D (L−G D†)ᵀ.                                           (7)

This is the exact test for whether the correction is worth its noise in a direction or a weighted sum of directions. With C=0 and Ω positive definite, the singular values s_i of Ω⁻¹ᐟ² X P¹ᐟ² give fractions s_i²/(1+s_i²) of prior error removed in whitened coordinates. With correlated errors and P invertible, replace X by X+CᵀP⁻¹ and Ω by Ω−CᵀP⁻¹C. Use (6) directly if singular. There is no hard cutoff. For an interior quadratic decision with bend K_a, command errors = K_a⁻¹ times slope errors, so trace against (1/2) K_a⁻¹ prices the immediate expected return difference. If the bend, clipping region or later choice changes, this local metric needs checking.

**Two fitted slopes.** Alternatively, let m=q+e and h=q+u be two unbiased readings with error covariances A and F and cross covariance C=E[e uᵀ]. The minimum-error linear combination m+L(h−m) has

    L=(A−C)(A+F−C−Cᵀ)†.                                                       (8)

Apply the same orthogonality calculation to q−m and h−m. In one direction the coefficient can be negative or exceed one. Reciprocal-variance weighting applies to independent readings, using the variance of h, not the variance of its difference from m. For a bias model one needs means too, or the full error second moments for this restricted uncentered combination. A wrong assumed cross covariance can reverse the benefit by (7).

On exactly the same landings, the same weighted linear regression of pay plus a frozen linear value equals the sum of the fitted pay derivative and the fitted landing derivative multiplied by that value gradient. This is linearity of the regression operator. Their difference provides no second reading. More generally anything already measurable under the information conditioning (6) has D=G=0. A contrast carried by later realized pay can have genuine new content. A nonzero residual against an approximate summary can also point to discarded information. Neither situation justifies treating it as independent automatically.

**A test using only lived rows.** If m and a proposed correction k are fixed before an honest new slope label h with conditional mean q, then

    2 kᵀ W (h−m) − kᵀ W k                                                       (9)

has expectation equal to the drop in squared error for any previsible positive semidefinite metric W. If k varies with the command, (5) instead tests expected error against the physical slope at that command. Use the actual multiplier (W k)_i for each physical coordinate, including its derivative. For a projection P_act of the slope the multiplier is (P_actᵀ W k)_i. Each multiplier must be preselected as a function and affine in its own act coordinate at fixed other coordinates. Error against a command-dependent slope generally differs from error against its average. The label and the comparator must refer to the same target. For example a fresh score of Y_K tests a K-turn target. A prefix estimate fitted on that same label is not previsible. Overlapping K-turn labels cannot be counted as independent repetitions. When the required covariance law is unknown, (9) can test proposals on subsequent rows under appropriate transfer. It does not identify the error of an entirely unseen act.

## 5. What a row measures and when movement supplies it

For a physical row (pay, landing) with conditional Gaussian innovation covariance Γ, a fixed continuation gradient v yields a scalar innovation variance (1,vᵀ) Γ (1,vᵀ)ᵀ for pay plus linear landing value. It contains their cross term. A pre-act model gradient r_a+Bᵀv is an uncertain target if the transition slope B or value gradient v is uncertain. Under conditional independence, for a fixed command direction h put l=Bh. Then

    Var(lᵀv) = v̄ᵀ C_l v̄ + l̄ᵀ C_v l̄ + tr(C_l C_v).

Add the pay-slope variance and its covariance terms. Correlated fits require the joint moments. Even Gaussian B and v generally give a non-Gaussian product. K_a⁻¹ Cov(q) K_a⁻¹ is the covariance of the best command only for a fixed interior quadratic with fixed positive definite bend K_a. It cannot by itself price how much of that covariance one observation removes or what later places need.

For a specified shared scalar-response model Y=X l+U q+ε, X contains unknown levels and place features, U contains executed act features, and W is the known positive definite inverse covariance of conditionally zero-mean fresh errors. The information here is generalized least-squares precision, also the likelihood information under Gaussian errors. For a fixed design with unrestricted l the slope information and the minimum-variance linear weights for hᵀq are

    W_perp = W−W X(Xᵀ W X)†Xᵀ W,      S=Uᵀ W_perp U,
    weights = W_perp U S†h,             variance=hᵀ S†h,   h in range S.          (10)

Whiten and project to remove X. The weights annihilate X and multiply U to hᵀ. Every other feasible weight differs by a vector uncorrelated with this contrast, proving the variance claim. With a level having a known conditional law, include its uncertainty and correlation once. For example a walking level with covariance L independent of the slope and uncorrelated with ε gives W=(L+Cov ε)⁻¹, after handling any unknown initial offset. This is equivalently the same causal whitening of the target and all slope regressors. Raw mean squared TD residual includes level error, uncertainty about q itself and potentially policy drift. It is generally the wrong row noise. The increment xxᵀ/s² needs a known level, independent Gaussian noise s², and actual regressor x. A free intercept shared at one place instead gives a centered scatter.

For independent noise s², write M=XᵀX on old rows and M⁺ for its pseudoinverse here. A new feature x and act feature u add exactly

    b* b*ᵀ/[s²(1+xᵀ M⁺ x)],        b*=u−Uᵀ X M⁺ x,

when x is in the old state span, and zero for a new independent state direction. This follows by completing the old least-squares square and then adding one row. Equivalently, for two stretches let M_i=X_iᵀX_i and L_i=U_iᵀ X_i M_i†. The information above the sum of the separate fits is

    (L₁−L₂) M₁(M₁+M₂)† M₂ (L₁−L₂)ᵀ / s².

Minimize the two completed squares over one common map. The middle matrix equals M₁−M₁(M₁+M₂)†M₁ and has range the intersection of the two place spans, since its quadratic form minimizes joint residuals from splitting a vector between the two forms. Thus movements of a deterministic rule can supply contrasts exactly in the changed directions on shared features. Giving each policy its own unrestricted act-dependent value error can erase that information again.

These are pathwise design identities. At adaptive sites, classical fixed-design error bars need not survive conditioning on all future features. For a correct sequential Gaussian likelihood use its successive conditional innovations and posterior, including the old nuisance precision. For an honest random command known before landing, E[b l(H)]=0 for every pre-act level l(H). That removes the need to estimate this nuisance just to get the population contrast. It does not remove the variance l(H)² E[bbᵀ|H]. In a shared unit direction, independent residual sd 1 and realized residual act sum of squares 30 (nominally 3,000 rows at sd .1) give sd 1/(.1√3000)=.183. Under those hypotheses a level alone has sd .0183. Weak residual design eigenvalues, correlated turns and derivative extrapolation can widen the difference. This is a reason the act effect can lag, not a diagnosis of one measured life.

For interior quadratic future decisions with slopes h_s=L_s q, fixed positive definite bends K_s and fixed visits, write M_future=Σ_s L_sᵀ K_s⁻¹ L_s/2. Holding other information fixed, the expected gain using the affine update (6) is tr(M_future G D† Gᵀ). For the full posterior mean add tr(M_future E[rrᵀ|old]), where r=E[q|old,z]−m−G D† z. This follows by completing the decision squares and orthogonality. The extra term is zero under a jointly Gaussian law. The visit weights follow from common later uses. The same local uncertainty can support very different choices at places that will be revisited differently. If the act changes later visits, learning or decisions at faces, this fixed-visit calculation is no general selection rule.

## 6. Old rules, cutoffs and what can fade

For a fixed target continuation π and old behavior μ, start at an agreed history and evaluate any target statistic Z on the recorded history, reconstructing the target memory where justified. With common physical transitions, absolute continuity and integrability,

    E_π Z = E_μ [W Z],          W = product over relevant decisions of π(A_j|H_j)/μ(A_j|H_j).

For a conditional forced first action start the product after it if the retained raw command and other first-row variables also have the appropriate conditional law. Rebuild the recorded endpoints for the target rule where needed, and recenter C_j under π_j. A behavior-centered linear control has target mean g_jᵀ(μ_target−μ_old). If averaging the first action too include its ratio, and for new starting places include the prefix change of measure as well. Account for clipping atoms and any persistent private randomization that affects subsequent decisions. A deterministic target can be singular. A policy selected by fitting the same future outcomes needs a separate argument for selection. None of this makes old TD labels fresh.

A linear correction in the change of rule is insufficient in general. Let δ_j be each single ratio minus one, and suppose E_μ[δ_j²|H_j]≤v_j for deterministic v_j. Then

    E_μ[(W−1−Σ δ_j)²] ≤ product_j(1+v_j) − 1 − Σ v_j.                            (11)

Pad any stopped path to a deterministic upper bound with unit ratios. The remainder adds the martingale differences (W_prefix−1)δ_j and E W_prefix²≤product_prefix(1+v_i). Multiply the square root of (11) by the L² norm of Z to bound the missed mean. With equal-covariance Gaussian locations one can take v_j=exp(‖Δm_j‖²_{D⁻¹})−1 for a fixed or uniformly bounded shift, also an upper bound after clipping by conditional Jensen. Even small per-turn changes can accumulate. Subtracting a first-order action control alone does not change the continuation law at all.

**No fixed cutoff is required for accounting.** For stored endpoints and all remaining returns, corrected residual sums can be reversed exactly. For any eligibility L_i fixed when the act is read,

    Σ_i L_i Σ_{j≥i}(δ_j−C_j) = Σ_j (Σ_{i≤j} L_i)(δ_j−C_j),

where δ again means the TD residual from Section 1. Use i<j for just the later correction. This can accumulate full-square linear label terms with L_i=B_iᵀ t_i. Sign-selected votes can change status and require their own revision. Updating a fit before a target is complete changes what it issues, so revisions carry AstraScaleFit (8). The algebra is not a variance bound or a way to use future observations early.

**When the correction stops.** If U₁ and U_K are correct, the later residual correction has zero population mean. In (6) a whole block with G=0 has zero affine gain. For an individual coordinate first remove its linear prediction from the other observations, since a marginally uncorrelated coordinate can tell how much noise another one contains. A constant level common to all actions cancels from a centered slope score, or from the realized contrast in (10) if included in X. It need not cancel sample by sample in a single noisy vote. No rule using finite observations can both vanish surely whenever a forecast is correct and give a nonzero correction under every alternative whose finite-record law is absolutely continuous with respect to that correct law. The zero event would transfer. Precision weighting needs a justified covariance model or a repeatable contrast. An honest finite-life score cannot promise pathwise disappearance of noise.

**Checks.** AstraScoreVote.lean checks the four moment identities imply the polynomial product rule, the mean and issued-command identities and the scalar weighted correction for a finite law, including an atomic example. The integration, endpoint, conditioning and transport arguments here are by hand. None assumes a simulator, a policy rollout in a learned body, or a learned value at unvisited states is available.

## Additions from the independent check

No wrong equation was found. Numbers: `bamdp/score_check.py`, `bamdp/score_table_check.py`. A nonlinear body, clipping in the simulation of worth, and approximate advantages on old rows were not checked.

**Centring under a held draw.** The command law must be conditional on the earlier commands, or on the draw itself. Centring at the marginal law of a fresh draw leaves a term correlated with the first act.

**Old rows without likelihood ratios.** If each old row subtracts the target rule's own advantage Adv^π(H_j,A_j) = Q^π − V^π, then E_μ[r_j + V^π(H_{j+1}) − V^π(H_j) − Adv^π | H_j,A_j] = 0. The corrected old return then has mean V^π exactly. With an approximate advantage, the missed mean is the sum of its errors on the old visits. This needs common physics and the target's memory rebuilt on the old rows. First-order ratios are only good for tiny shifts or short spans: with σ = .1, six joints and a shift of .01 each, the error scale is .45 over 10 turns and 20 over 100.

**Is the later-pay correction worth having?** At act sd .1, residual sd 1 and 3,000 rows, correcting with K−1 later residuals has sd about .18√(K−1) per shared direction, before clipping and dependence. It is worth having only where the critic's slope error is of that size or larger. Added unweighted below that size it makes the slope worse. Refitting the value from places did better in the case where places varied more, with a critic able to represent the true value.
