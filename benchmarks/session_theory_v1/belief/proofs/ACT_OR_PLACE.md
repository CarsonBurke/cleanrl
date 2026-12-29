# When a bad spell is charged to the actions

One supplied reference program p, one tape, a finite clock. The reference may learn after every command. In that case the place here includes the memory and the next place includes the write. Take V to be the expectation of Q under the reference action law, including its motor noise and clipping. Write A=Q−V, so E_p A=0 at each place. All comparisons below are for supplied commands. No comparison prescribes a probe.

## 1. Perfect rows leave a whole spell in doubt

Write y for paid rewards with any known offset removed, v_i for the value of the reference continuation, and D for the upper bidiagonal difference with diagonal 1 and superdiagonal −1. Take a known zero end. Then S=D⁻¹ sums suffixes. For a sure body and a correct reference equation,

    y=Dv+A,                   Sy=v+SA.                                         (1)

A nonzero terminal value contributes a boundary term. At discount γ use −γ in D. On a randomly observed row add the appropriate innovation. If both fitted equations hold with the same end, v̂₁−v₁=Σ_i(A_i−Â_i). A small miss on the tape places no separate limit on either part. If A_i−Â_i is L_i-Lipschitz in command, centering both under p gives

    |v̂₁−v₁| ≤ Σ_i L_i E_{a′∼p_i} |a_i−a′|.

**Smallest example.** One repeating physical place, clock k, pay −c at every command. Let today's rule have mean zero and the tape consist of command d≠0. The family V_k=kb, Q_k(a)=kb+wa satisfies every row including the last iff b+dw=−c. The truth is (−c,0). The choice (0,−c/d) charges every turn to the act. With unrestricted coefficients b is arbitrary even for one turn.

For an actual pair of bounded smooth bodies let today's rule be deterministic zero and pay be −c in one body and −c sin²(πa/(2d)) in the other. Each pays −c at d. At command zero the n-turn gap between bodies is cn. These laws need increasingly steep responses as d shrinks. With a fixed Lipschitz constant L, the pair −c and −c+L(a−d) still gives a gap nL|d|, sharp for the bound above. A common known effort cost can be subtracted in both bodies. The supplied functions can describe the paid speed output.

If each v_i is instead the worth of freezing a different current rule p_i forever, then

    y_i=(Dv)_i + A_i + [V^{p_{i+1}}−V^{p_i}](s_{i+1}).

This last part is already inside the continuation when p is one fixed learning program on augmented histories.

## 2. Independent commands versus independent effects

Let μ_i generate the observed command, let Q_i and the reference p_i be specified before it, and let I_i be any bounded inclusion weight known by then. Define A_i=Q_i−p_i Q_i. Direct conditioning yields

    Σ I_i A_i(a_i) = Σ I_i(μ_i−p_i)Q_i + M,
    E M=0,        E M²=E Σ I_i² Var_{μ_i} Q_i.                                (2)

The centered summands are martingale differences. Consequently on the reference rule, for n predetermined turns with conditional variance at most s², the probability of a mean act part of absolute size at least c is at most s²/(nc²). No independence of states is needed. A common cost rate c contributes cn to the sum.

Being down already for 150 turns is a predictable condition. Selecting the first turns of a spell because it later lasted 150 turns is different. Conditioning on the realized length can also bias the average. Nor does (2) remove hindsight when the reference or read is fit on the same later data. Under older action laws the drift term may be of order n even for independent command noises.

## 3. A prior that says how much to charge to each

For a literal small body take a fixed chain of contexts and unknown pay y_i=b+z_i′w, where z_i is a known function of the issued act with zero mean under the fixed reference. The rate b is common and the unknowns are drawn once at birth. There can be a fixed unknown act response at each separate context, or a few shared responses. The place price with k turns left is kb. Add a residual ξ only when the stated law warrants it.

For independent Gaussian b,w,ξ with zero means and covariances τ²,Σ,R, write Z for the matrix of z_i′, K=ZΣZ′, C=K+R, and I=1′C⁻¹1. For the observation y=−c1,

    E[b|y]=−c τ²I/(1+τ²I),               Var(b|y)=τ²/(1+τ²I),
    E[A|y]=−c K C⁻¹1/(1+τ²I),            E[ξ|y]=−c R C⁻¹1/(1+τ²I).           (3)

Complete the square in b using y|b with mean b1 and covariance C. The remaining nuisance is allocated by its conditional Gaussian mean. Singular C is allowed. If 1 is outside its range, a null direction identifies b=−c exactly. Otherwise use the pseudoinverse on the range. The scalar 1/I is the least variance of an average of the nuisance with coefficients summing to one. This follows by Cauchy in C, with equality for coefficients C⁻¹1/I.

Independent act effects K=s²I_n with no other error give place share τ²/(τ²+s²/n). With K=s²I_n+u²11′ this becomes τ²/(τ²+u²+s²/n). A fixed shared effect along old commands can remain confounded forever. For A_i=d_i w with one unknown slope and no row error, two distinct observed departures identify the common rate, whereas any number of copies of d leaves the same ambiguity τ²/(τ²+d²Var w). If the exact observations are incompatible with this law there is no exact posterior under it.

**Reading the contrasts first.** For R=s²I_n, s>0, center the rows by H=I_n−11′/n and write Z_c=HZ. With bars denoting sample means, put

    C_c=(Σ⁻¹+Z_c′Z_c/s²)⁻¹,              m_c=C_c Z_c′Hy/s²,
    ν=s²/n+z̄′C_c z̄ = 1/I.

After seeing Hy the remaining independent scalar reading of b is ȳ−z̄′m_c, with variance ν given b. Indeed the mean and centered parts of ξ are independent. Compare the scalar curvature in b with (3). The posterior means at any y are

    b̂=τ²(ȳ−z̄′m_c)/(τ²+ν),       ŵ=m_c+C_c z̄(ȳ−z̄′m_c)/(τ²+ν).               (4)

Only the unresolved direction C_c z̄ moves the act fit after reading the mean. In the scalar case with diffuse slope prior and varying departures, ν=s²[1/n+d̄²/Σ(d_i−d̄)²]. The relevant question is how well the differences between actions teach the average departure.

These are posterior formulas under a Gaussian observation law. With only second moments they specify optimal linear prediction in a fixed design. A design chosen from past observations is admissible for the sequential likelihood when each row uses its true conditional kernel, and action selection has no extra private information. Conditioning a fresh Gaussian regression on an adaptively selected entire design as though the design were exogenous needs separate justification.

## 4. A single likelihood gives two reads

Let y=Dv+A+ξ for a Gaussian law with independent v,A,ξ of means v₀,0,0 and covariances P,K,R. Write e=y−Dv₀, C=K+R and M=DPD′+C. Conditional means are

    E[v|y]=v₀+PD′M⁻¹e = v₀+P(P+SCS′)⁻¹ S e,
    E[A|y]=K M⁻¹e.                                                          (5)

The identity uses SMS′=P+SCS′. The place read is a fit to the returns with their full covariance, including the same later acts appearing in many suffixes. The act read is a fit to one-turn contrasts. They are two reads of exactly the same conditioning. Stacking y and Sy as independent labels would count the data twice. If some blocks are correlated, replace the left covariance factors by Cov(v,y) and Cov(A,y), and M by Var(y). In a sure path with ξ=0, (1) is exact in the posterior mean too.

If a single linear head already imposes v=F_p β and A=(F−F_p)β, then Dv+A=(F−F_next,p)β, with zero continuation at the end. The Gaussian posterior with white residuals is just the regularized difference fit. Rewriting its equations using returns cannot add a missing direction or change that fit.

**What the likelihood assumes.** A chain with fixed transitions and pay defined by v_i−v_{i+1}+A_i(a) realizes these laws with ξ=0. When the observed successor also informs the unknowns, its likelihood must be included. A prior on unrelated pay conditional on every observed transition is generally unjustified when the pay is known from the transition. With a deterministic simulator a persistent error should be modelled as a fixed function, or its actual covariance retained. Repeated readings then need not add precision. The off-policy term of (2) cannot be assumed white. In particular the Gaussian formulas by themselves do not identify the law of an unseen action.

## 5. An exact price for the start of a spell

Take zero means, fixed end and arbitrary joint Gaussian (v,y) consistent with (1) or its noisy version. Write G=1′y for the total and H for the centering matrix. At y=−c1, first condition on Hy=0 and then on G=−cn. Provided the conditional variance of G is positive,

    E[v₁|y]/(−cn) = Cov(v₁,G | Hy) / Var(G | Hy).                            (6)

This is a general statement at a constant observation. If the blocks are correlated the coefficient is not necessarily in [0,1]. For example, v₁=X and one lived act effect −X/2 produce coefficient 2.

If v is independent of the nuisance A+ξ and C1=s₀²1, its total has variance n s₀² and is independent of (v,Hy). Since G=v₁+1′(A+ξ), write B=Var(v₁|Hy). The scalar conditioning gives, for s₀²>0,

    share = B/(B+n s₀²) ≤ P₁₁/(P₁₁+n s₀²),
    E[v_i|y]=−c Cov(v_i,v₁|y)/s₀².                                           (7)

For the second identity condition on the total after Hy. Its gain for v_i is Cov(v_i,v₁|Hy)/(B+n s₀²). The posterior covariance in (7) is Cov(v_i,v₁|Hy) multiplied by n s₀²/(B+n s₀²).

The decisive variance B is the width left in entry pay **after the differences in the rows have spoken**. A bounded prior variance of levels cannot keep a fixed positive share for arbitrarily long spells when s₀² stays positive and fixed. Independent rates of variance τ² at separate turns have B=nτ² because their sum is independent of their centered differences. A single common rate has B=n²τ². The shared nuisance u²11′ of §3 gives s₀²=s²+nu². All three scales are properties of a law.

## 6. An apparent horizon at unit discount

Here is a sure body. At each of n places p issues a fair sign. Pay at the supplied sign a_i is v_i−v_{i+1}+a_i w_i. The body then goes to the next place regardless of sign. Unknown v_i and w_i are drawn once, independently with respective Gaussian variances τ² and s², fixed thereafter. The end is zero. These parameters describe one law of ordinary pay, and v_i is precisely the value under p.

For a steady observed y=−c1, (5) solves

    (D′D + (s²/τ²)I_n) v̂ = −c e₁.

Let L>0 satisfy L(L+1)=τ²/s² and put r=L/(1+L). Then

    v̂_i = −c L [r^(i−1) − r^(2n+1−i)] / [1+r^(2n+1)].                        (8)

To verify, put λ=s²/τ². The interior recurrence is −v̂_{i−1}+(2+λ)v̂_i−v̂_{i+1}=0. The roots are r and its inverse since r+r⁻¹=2+λ. The displayed expression has zero terminal value and satisfies (1+λ)v̂₁−v̂₂=−c.

The price at entry saturates at cL, even though every row is met. Far inside a long spell, the place is charged almost nothing. For illustration only, c=4 and L=35 give entry values −139.02 and −140.00 for n=100 and 900, with v̂_151 about −2.05 on the latter. The example does not reproduce a flat −140 at all ages. No length was used in the objective. It arose from the prior on levels.

Instead impose v_i=(n−i+1)b with b of variance τ². Keep the same action law and fixed independent w_i. Equation (3) gives v̂₁=−cn·nτ²/(s²+nτ²). The rate prior permits linear growth with spell length. The level prior charges a squared norm proportional to c²Σ k² for the same profile, whereas the rate prior charges c² once in the corresponding units.

**A consequence for actual comparisons.** Keep the path of places and reverse every recorded sign as a supplied comparison. In every compatible body its total is 2v₁−G. The posterior mean total is therefore cn+2v̂₁, approaching +cn in relative terms under the independent-level prior and −cn under the common-rate prior. Relative to the reference value v̂₁, the former forecasts a large improvement while the latter forecasts a comparatively small one. Relative to a fixed zero-pay alternative, the two rankings reverse for sufficiently large n. The two laws agree on all realized payments being possible. They need not give the same likelihood to the observations.

## 7. Reading the division directly from a fitted head

The same share can be measured without forming an n by n covariance or introducing new labels. Fix the fitted features, scale estimates, whitening if any and prior mean. Here the penalty is Λ≻0 and the row noise is white in the unweighted coordinates. Let X_i=d_i+z_i be the row in common parameter coordinates, with d_i the difference of the two place reads and z_i the centered act read. For separate heads, pad each vector with zeros in the other block. Put

    N=Λ+X′X,           β̂=N⁻¹ X′y.

For an observed spell T of n rows let j be its zero-one indicator and

    u=Σ_{i in T} d_i,        w=Σ_{i in T} z_i,      f=N⁻¹(u+w).

One solve with the existing factor gives the fitted shares of the spell's constant component,

    α_place = u′f/n,         α_act = w′f/n,       α_error = 1−α_place−α_act.    (9)

Indeed decompose y=ȳ_T j+(y−ȳ_T j). The first component contributes ȳ_T f to β̂ since X′j=u+w. It therefore contributes nȳ_T α_place to the summed change of place values over the spell. The remainder u′(β̂−ȳ_T f) is exactly what the other rows and within-spell deviations contribute. The same argument gives the act contribution. The first two shares sum to j′X N⁻¹X′j/n, between zero and one by the regularized projection inequality. Either individual share can be negative.

For linked rows u reads the entry less the end, provided adjacent copies of the place read agree. For an entry price alone replace the output vector u in α_place by the actual entry feature. A common nonzero exit value must then be accounted for. For a down-minus-up comparison use the corresponding feature difference. The original sum-to-one interpretation is for the row decomposition only. If the integration of adjacent policy means is approximate, keep track of the resulting failure to telescope.

Equation (9) is a statement about the actual fitted linear map, conditional on its design. It is valid even for a Gaussian working model that is wrong about the body. One may report separately where the fitted model would put a coherent deficit and whether its observed price is actually driven by that deficit. This is a decomposition of recorded centered pay, holding the estimated baseline fixed. Re-estimating the baseline, features or hyperparameters changes the map.

## 8. What evidence can distinguish

The equations for known prior scales and the identifiability of those scales are separate. In the common rate example suppose every observed act exposes one shared effect u, so

    y_i=b+u+ξ_i,         Var b=π a²,        Var u=(1−π)a²,       Var ξ_i=s².

Take independent centered Gaussian unknowns and independent row noise. For fixed design the row law is N(0,a²11′+s²I_n) for **every** π in [0,1]. At y=−c1 the posterior rate is −cπ a²/(a²+s²/n). The entire likelihood, including its determinant, is indifferent to how the cost is divided. Exact rows are obtained by setting s=0 with the probability law on its support. An empirical choice that picks a particular π here is not evidence for that split.

To see precisely what breaks the tie take observed effects (1+t_i)u with Σt_i=0 and W=Σt_i²>0. Conditional on the supplied design, all the information on b and u is now in

    ȳ = b+u+ε₀,       Σ t_i y_i/W = u+ε₁,

with independent Gaussian errors of variances s²/n and s²/W. This follows by projecting the row noise on two orthogonal axes. The remaining noise-only components can inform s². A long tape can teach the sum well while adding little precision about the split if W is small. For the common-slope question there is no substitute for a difference of exposures or an informative prior. If the same body is observed indefinitely, precise observations of b and u still constitute one pair for estimating a population law.

More generally, in a fixed Gaussian design with row covariance M(t)=M₀+tB≻0 and zero mean, the expected squared slope of the log likelihood in t equals

    ½ tr(M⁻¹ B M⁻¹ B).

Differentiate the log density. After whitening the score is half a centered Gaussian quadratic form with eigenvalues of M^{-1/2} B M^{-1/2}. Its squared expectation follows from independence and Var(Z²)=2 for standard normal Z. For a trade between two variance components B is the difference of their row covariance shapes at the chosen normalization. Equality of the shapes on the tape gives zero. This checks a specified contrast of models. An unknown overall scale can only lower the information after projection on its score. A fixed-design Fisher calculation does not establish calibration under model misspecification or data-dependent selection of the current rule.

## 9. A check that permits hindsight in the final linear weights

Suppose f_i(s_i,a) is a feature map fixed before the ith command, μ_i the actual conditional command law, and H_i a predictable scalar inclusion. At any later read, with a possibly data-dependent policy p and w, decompose

    Σ H_i [f_i(a_i)−p_i f_i]′w = (M+Δ)′w,
    M=Σ H_i[f_i(a_i)−μ_i f_i],       Δ=Σ H_i(μ_i−p_i)f_i.

For any fixed positive matrix Σ₀,

    E ‖M‖²_{Σ₀} = E Σ H_i² tr[Σ₀ Cov_{μ_i} f_i],
    |M′w| ≤ ‖M‖_{Σ₀} ‖w‖_{Σ₀⁻¹}.

The first identity is vector martingale orthogonality. The second is pathwise for every w, including one fitted afterwards. For example, with n specified rows and each trace at most s², the probability that **any** read of norm at most B has |M′w|/n≥c is at most B²s²/(nc²), by Markov. A large fitted norm can make this bound empty. B is a property being checked, not a proposed cap. The drift Δ can be large even for a small norm. A feature trunk refitted on the same future rows, or a retrospective normalization of its inputs, requires separate control of feature selection.

[Finite checks](act_or_place_checks.mjs)
