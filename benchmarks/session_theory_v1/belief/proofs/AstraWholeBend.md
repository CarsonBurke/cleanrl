# Grading a change and reading its bend from one tape

The objective is expected total ordinary pay over the actual remaining clock. Dividing every pay below by that fixed duration gives a rate. A pass can also mean a held episode if the intended grade is only for that episode.

## Scope

Use a finite clock, a common start law and a state X before each command. X must be sufficient for the probabilities and conditional pay being differentiated. Age is included. Full recorded histories always suffice for the path identities. A smaller state used for the conditional traces must preserve the relevant conditional expectations. For a changing program it may need the base memory and its first and second derivatives at fixed recorded inputs. The feature vector x(X) used for fitting can be much smaller. Outcome and reset laws at fixed history and command have no dependence on the parameter change.

Fix the comparison direction and the actor code before grading. Assume common support, twice differentiable action likelihoods and enough domination for the indicated expectations and derivatives. Include boundary masses for a clipped command. A recorded preclip draw can instead serve as the action if the subsequent program depends on it only through the represented history. A private parameter-independent seed by itself has zero score. A future change that rewrites old targets must be differentiated through those rewrites at fixed history. Where a write has hard switches the requisite differentiability is a premise.

## 1. How much one observation can unlock

Let a scalar payoff in a body be quadratic in a perturbation v with gradient g and downward bend H at zero. The payoff can already include the future behavior of a learning program. Conditional on present information let m=E g, K=E H and d=K⁻¹m. Given one additional observation Y at a supplied command let m_Y, K_Y be the new conditional means and d_Y=K_Y⁻¹m_Y. Assume positive definite mean bends, integrability and unconstrained optima. For any update U(Y), all values referring to the same starting query and clock,

    E[J(U)−J(0)] = ½m′K⁻¹m + N − ½E‖U−d_Y‖²_{K_Y}
    N = ½E‖E[g−Hd | Y]‖²_{K_Y⁻¹}.

Complete the square after conditioning, comparing first with d_Y then with d. N alone is the new opportunity from Y. It can be zero despite changes to both m and K. If K_Y≽K_min>0, then for Z=g−Hd the upper bound on N is

    ½ tr K_min⁻¹ (Var Z−E Var(Z|Y)).

This follows by conditioning the square. With constant K and a linear conditional mean, the covariance removed is Cov(Z,Y) Var(Y)† Cov(Y,Z). For an arbitrary conditional mean the linear expression gives only the linearly readable part. Under general strong concavity a corresponding upper bound uses the gradient innovation at the old optimum, by completing a square in the global supporting quadratic. Neither statement treats a change of the physical query as news.

For a scalar Gaussian read y=level+xg with independent conditional slope and level variances P and s², fixed downward bend κ, and supplied departure x, the exact gain is

    [P/(2κ)] x²P/(s²+x²P).

Averaging over an independent departure of second moment σ² replaces x² by σ² for an upper bound by concavity. When s=0 every nonzero x settles g. Repeating a known deterministic observation brings no further information. Here s² is the remaining doubt about the level after earlier facts. An empirical squared error of a fitted critic need not estimate it.

## 2. An unbiased grade from two walks

Suppose for this section that all chance after the start comes from issued actions. Write p for the old and q for the new rule. For either π, G is the actual total pay. Let f_i be an action read fixed before the command, v̂₀ a common fixed initial level, and define

    L_π = G − v̂₀(X₀) − Σ [f_i(X_i,A_i)−E_π(f_i|X_i)].

Then E_q L_q−E_p L_p=J_q−J_p for every such f. The exact one-pass variance is

    Var_π L_π = Var(V₀^π−v̂₀) + Σ E_π Var_π(Q_i^π−f_i | X_i).

Indeed G=V₀^π+Σ(Q_i^π−V_i^π) along a deterministic path. Subtract the controls. The remaining centred act terms are martingale differences orthogonal to the starting term. Fresh chance after the act adds the sum of expected conditional variances of pay plus true next value given history and command. For independent passes divide each variance by the number of passes and add. With paired starts and common noise, the corresponding terms are variances of paired differences, provided each is properly centred given the joint past.

Let f=Q^p+e and D=V^q−V^p. On the new walk the act variance is that of D_{i+1}(X_{i+1})−e_i, given X_i. On the old walk it is that of e_i. A state-only error of f cancels. A perfect old critic and exact old starting level make L_p zero and L_q equal to the sum of old advantages averaged over new commands at the new places. Merely summing old advantages at the individual commands issued leaves the entire G−V₀^p.

Any predictable, conditionally centred control keeps the mean identity. The variance uses the residual of Q_i^π−V_i^π after that control. For symmetric Gaussian command noise Z one cheap control takes half the difference of f at the actual command and at the same mean with Z reflected, with the same clipping. Symmetry supplies zero mean. This removes only the odd part. The grading record must be fresh for the control. Freezing a critic fitted on its own graded actions after the fact is insufficient.

## 3. A new walk alone

Let h_i be any fixed level, h_end=0, and δ_i=r_i+h_{i+1}(X_{i+1})−h_i(X_i). Denote by d_i^p,d_i^q the state laws, w_i=d_i^p/d_i^q and m_i(X_i)=E_p[δ_i|X_i]. Assume overlap. The grade on new rows

    Σ [1−ŵ_i(X_i) p(A_i|X_i)/q(A_i|X_i)] δ_i

has bias Σ E_q[(w_i−ŵ_i)m_i] when the weights are fixed for grading. Condition on the state to remove the action ratio, then telescope on the two walks. With ŵ=1 the error is the difference of visit measures applied to the old conditional miss. With correct w the mean is exact for any h. For a resulting row read C_i, put B_i=E_q[Σ_{j≥i} C_j|X_i]. The variance under deterministic transitions is Var(B₀)+Σ E_q Var_q(C_i+B_{i+1}|X_i). This is another application of the preceding telescoping argument. A small row residual can coexist with a large variance in the sum.

A minimal sign reversal for an uncorrected integrated advantage is a binary command of probability .5 under p and .75 under q with reward −A and fitted Q=A−1. The old mean is correct at −.5, but the claimed gain is +.25 against −.25. Putting the payment at the next forced state gives a pure error of the landing value.

## 4. Two traces on actual rows

Let θ be the reference actor parameter and d a supplied direction. Define l_i=∇ log π_i, s_i=l_i′d, c_i=(∇² log π_i)d and t_i=d′c_i. The derivatives can include learning. At fixed raw history a write M⁺=W(M,row) transports first and second input derivatives by

    D⁺=W_M D,       E⁺=W_M E+W_MM[D,D].

Include any additional explicit dependencies. A differentiable solution w=A⁻¹b changes by A⁻¹(db−dA w). Outcomes are held where they actually occurred. The likelihood of visiting them changes through the commands. These operations differentiate a specified program. They do not assume that a changed command would have left the physical outcome unchanged.

Write S_i=Σ_{j≤i}s_j and T_i=Σ_{j≤i}t_j with zero empty sums. Differentiating the prefix likelihood gives

    J′[d]=EΣ S_i r_i,        J″[d,d]=EΣ(S_i²+T_i)r_i.

The action score under a linear change v of the preclip mean with Gaussian noise σZ is v′Z/σ and t=−‖v‖²/σ². If v changes with the perturbation include the mean's second derivative. In the simple linear case s²+t is the centred square. It can miss all the bend of a change shared across turns.

Condition on X_i, supposing it retains the required quantities. Define U_i=E[S_{i−1}|X_i] and W_i=E[S_{i−1}²+T_{i−1}|X_i]. They are the first and second derivatives of the visit density relative to the base law. U and W start at zero for a fixed initial law. The recursions are

    U_next = E[U+s | X_next],
    W_next = E[W+2Us+s²+t | X_next].

Expand the squares, then condition from the parent forward. The physical transition under the reference policy must not carry further dependence on the earlier scores conditional on the retained state and act.

For any fixed level h and scalar slope baseline b, both zero at the end, write Δb=b_next−b. Then

    J′[d]   = EΣ(s+U)δ,
    J″[d,d] = EΣ[(s²+t+2Us+W)δ + 2(s+U)Δb].                              (1)

Telescope pay with potential h+λb and differentiate twice in λ at zero, including the start term. The first derivative of the potential itself cancels the derivative of the start term. Its second derivative is zero. Condition the past scores on X. Thus approximate traces Ũ and Ŵ, fixed independently for grading, give second derivative bias

    EΣ[(Ŵ−W)m + 2(Ũ−U)n],
    m=E[δ|X],        n=E[sδ+Δb|X].                                         (2)

Exact levels remove the W error. To remove the U error as well one needs n=0 or correct U in the relevant directions. At an exact level that equation for b is the differentiated Bellman equation. A moving program with hidden memory generally has no such trace recursion on physical places alone.

## 5. The Hessian times one supplied vector

Put h=V, b=∂_d V and K=−∇²J. The two scalar responses are given by

    b=E[sδ+b_next | X],       U_next=E[U+s|X_next].

Starting from ∇J=EΣ lδ and differentiating the visits, action law, score and level gives

    −K d=EΣ[(c+l(s+U))δ+l Δb].                                              (3)

No vector of learned visit traces appears. U and b are dual. Contracting again with d gives EΣ s Δb=EΣ Usδ, by applying their two recursions and telescoping the boundary terms. Consistency with (1) follows. Formula (3) needs the stated correct reads. For arbitrary h,b the second trace or an equivalent correction is still needed.

For a finite-tape counterpart let x be fixed parent features and y the corresponding actual next features, zero at the objective's true end. Let c₀ be mean starting features. Use sums averaged over passes and a held collection law p_i. Each ratio R_i=π_θ(A_i|X_i)/p_i(A_i|history) uses its own recorded denominator. No changed outcome is generated. On this fixed tape set

    A=Σ R x(x−y)′,       A w=Σ R x r,       A′j=c₀,        Ĵ=c₀′w.
    δ=r+(y−x)′w,         L=x′j.

Assume fixed features, starts and behavior denominators and locally invertible A. Differentiate the two equations. Two further right sides suffice:

    A k = Σ R x sδ,       A′ j_d=Σ R L s(y−x).

Here k=∂_d w and j_d=∂_d j. Therefore

    ∇Ĵ = Σ R L lδ,
    ∇²Ĵ d = Σ R { [L(c+l s)+(x′j_d)l]δ + L l (y−x)′k }.                    (4)

This is the symmetric Hessian of a single fitted pay as long as the differentiability assumptions hold. The linear solves reuse one factorization. The vector operations are score-weighted actor derivatives and one log-likelihood Hessian-vector product. Differentiating a scalar output of a program with long-lived writes can itself cost a pass through the write history. A changing feature map requires additional derivative terms. A pseudoinverse cannot generally replace the inverse in these identities without differentiating its changing subspaces.

For complete on-policy passes R=1 at the reference. With a constant feature on nonterminal states and matching starting averages, telescoping gives L=1. The finite-tape adjoint for j_d has the centred right side y−x because the fitted parent mass moves with the empirical action weights as well. In population E[s x|X]=0. At complete on-policy passes, 2v′A v is the sum of squared consecutive changes in x′v plus squared starting reads. Hence full column rank of parent features suffices for invertibility there. This argument does not cover arbitrary reweightings.

## 6. What the fitted derivative misses

In population fix the reference state visit measure ν and start law. At parameter θ+λd let Λ_λ be the density of visits relative to ν. Use action ratios in the population equations of (4) to change the conditional command law, keeping ν fixed. Let m_λ be the conditional mean of the Bellman residual of the resulting fitted value, given the **full sufficient state**, under that changed command law. Let Π be the orthogonal projection in L²(ν) onto the fixed feature span. Then

    J_λ−Ĵ_λ = ∫ (Λ_λ−ΠΛ_λ) m_λ dν.

Indeed telescoping gives the integral with Λ_λ, and the fitted moment equations say ∫x m_λ dν=0 for every λ. On policy at λ=0, Λ₀=1. With a constant feature and the same end and start conventions as in (4),

    d′(∇²J−∇²Ĵ)d = ∫ [(W−ΠW)m + 2(U−ΠU)n] dν,                            (5)

where n is as in (2) using b=x′k. Differentiate twice. The term with m″ has zero multiplier because 1 is in the span. Thus the absolute error is bounded by ‖W−ΠW‖₂ ‖m‖₂+2‖U−ΠU‖₂ ‖n‖₂. This identity concerns population approximation, independently of finite-sample dependence and selection. The projected equation can be exact at the current rule and badly wrong in its second derivative.

For two independent signs A,B with means u,v and terminal pay −AB, J=−uv. At zero, an age-only fit on all four equiprobable paths has perfect value and gradient. Changing the last action law alone at its recorded places averages out A. The fitted return remains zero for every u,v. Along d=(1,1), the second state's U=A and n=−A. The second term in (5) gives −2, the entire missing curvature. Retaining A in the second state restores the effect. At the opposite extreme, if one solution interpolates every individual transition with zero disagreement, every positive reweighting for which the system stays invertible leaves that solution unchanged. The fitted objective is then flat even when the true one changes.

One-step action ratios recover conditional moments on the support of the recorded places. They do not supply the new distribution over places. For instance let behavior reach A with probability .9 and the target with .1, otherwise reaching B. A terminal sign of mean z pays itself at A and its negative at B. For the parameter affecting only this last action, terminal ratios at zero can be 1, yet the behavior-weighted slope is .8 and the target slope is −.8. The adjoint is how visits enter (4). When training on a mixture of earlier laws, (5) has an extra term involving the second residual derivative unless the current density is represented. A never-observed memory may violate overlap completely.

## 7. What a step estimate means

A nonnegative downward bend K with slope m in its range gives unconstrained quadratic solutions K†m plus null directions. If K has a negative direction, or the slope has a nonzero null component, the free quadratic is unbounded. The objective supplies no finite step from these two derivatives alone. For three independent signs A,B,C of mean z, deterministic pay AB(1±C)/2 has mean z²(1±z)/2. Both laws have the same value, slope and negative downward bend at zero, with uniquely best opposite ends on the actual interval.

Only under a common quadratic law do delivered steps estimate the next bend directly. On one supplied line with coordinate a, a fresh level has row (1,a,−a²/2) against coefficients (intercept, slope, downward bend). A gain has the difference of the endpoint rows. For coefficient mean m and covariance P and fresh Gaussian error variance R, a row x with outcome y gives gain vector k=P x/(R+x′P x), mean m+k(y−x′m) and covariance P−k x′P. Without the joint normal law this is a linear projection under the corresponding moment assumptions. Shared endpoints correlate the errors of neighboring gain measurements. Updating on fresh levels avoids reusing their noise. The implied interior displacement from a is the new mean slope at a divided by mean bend if positive. Distinct unrelated directions, local fits with no control of the remainder, and steps selected from the very returns used for grading do not satisfy these premises automatically.

## 8. Checking the vector itself on fresh passes

Take any h,b,Ũ fixed for grading, with the same end convention as before. Let P_i=Σ_{j≤i}l_j and C_i=Σ_{j≤i}c_j. Put u_i=(c_i+l_i(s_i+Ũ_i))δ_i+l_iΔb_i, the inexpensive read in (3). With m,n from (2), full conditioning and evaluation at the reference rule, its missing term is exactly

    ∇²J d − EΣ u_i
       = EΣ [l_i(S_{i−1}−Ũ_i)δ_i + P_{i−1} n_i
              + (C_{i−1}+P_{i−1}S_{i−1}) m_i].                            (6)

To verify, the prefix likelihood gives ∇²J d=EΣ(C_i+P_iS_i)δ_i for any h. Add EΣ P_iΔb_i=0 by summation by parts with the zero end and the centred act score. Expand the prefixes into past and current terms, then condition the past multipliers. Equation (6) follows. For an unbiased reading on held-out passes replace n_i by s_iδ_i+Δb_i and m_i by δ_i. The first term already uses the actual prefix. The check requires no estimate of the true traces.

Even the vector prefix need not be held at every turn. Compute S_i forward, then accumulate the two scalars D_i=Σ_{j≥i}δ_j and B_i=Σ_{j≥i}(S_jδ_j+Δb_j) backward. The full corrected expectation becomes

    ∇²J d = EΣ (c_i D_i + l_i B_i).

Hold these scalar weights fixed in the actor derivatives. This answer needs no learnt trace at all, at the cost of the variance of long pay sums. Conditioning the past and learning the directional value can reduce variance. Equation (6) gives the approximation error. The correction uses whole reference passes or valid changes of measure. A one-command ratio alone cannot give the expectation of the full prefix on old records.

Even an exact b need not reduce variance. For a single sign A of mean θ paying A, take θ=0 and d=1. Here c+l s=0. The estimate without b is identically zero. The exact b=1 adds −A and raises the variance to one. One may omit the predictable subtraction −l_i b_i without changing the population mean. In a finite fitted derivative (4), keep every term required by the fitted equations.

**Finite check.** For independent signs A,B of means u,v, take pays A/4 and (1/2−A)B. At (u,v)=(.12,−.23), d=(.6,−.4), the answer is (.4,−.6) directly from J=u/4+(1/2−u)v. Use h=(2.3,.7−.9A,0), b=(−1.1,1.2+2.7A,0), Ũ=(0,.3−.6A). The four weighted paths give the inexpensive answer (2.7,.678) and the correction (−2.3,−1.278). The backward form gives (.4,−.6).

For a separate check of the fitted derivative (4), use reference action denominators with means (.5,−.25). Take either the exact four behavior masses or the recorded proportions (.31,.12,.24,.33) for (++,+−,−+,−−). The parent feature is (1,0,0) at the start and (0,1,A) at the second turn. A second version omits the last coordinate. For the latter proportions with A retained, (4) gives (.43107963,−.40716281). Omitting A gives (.14409724,.20655559). Both agree with centred differences of their respective fitted gradients at displacement 10⁻⁵d to within 2×10⁻¹¹. Exact differentiation of an empirical return offers no protection from poor state coverage.

## 9. A limited consequence of the actual command law

Consider a supplied straight change μ(X)+t v(X) of preclip Gaussian means with fixed covariance Σ(X). The same direction function must apply at each fixed raw history, so a nonlinear change of network weights generally needs extra terms. Assume a genuine bound I on Σ_i v_i′Σ_i⁻¹ v_i along all possible passes on the segment, and a span B of the total pay G. Then

    |J(t)−J(0)−t J′(0)−t²J″(0)/2| ≤ B √6 I^{3/2} |t|³ / 12.

At any point on the segment let S be the total Gaussian shift score and I_path its predictable sum of variances. Differentiating the likelihood three times gives S³−3S I_path. For an independent standard normal ξ define Z=S+√(I−I_path) ξ. This is just a proof device. The exponential likelihood identity E exp(uS−u² I_path/2)=1 gives Z a centred normal law of variance I. Also E[Z³−3IZ | pass]=S³−3S I_path. The second moment of Z³−3IZ is 6I³. Subtract the pay midpoint, apply Cauchy and integrate the third derivative. Clipping after the Gaussian is harmless when fixed given the raw command.

This can certify the sign of a supplied change if the measured derivatives are reliable and their quadratic gain exceeds the remainder. It provides no exact optimal length. For large I or a long clock the certificate may be empty. A tape average of I_path is insufficient.
