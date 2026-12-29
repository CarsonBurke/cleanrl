# What a moving rule can claim from a critic written on each row

Fix a finite clock of T paid turns with no discount. Let p be the reference program and q the actual program. Each may read the history, including the physical state, age and weights. Condition on a fixed body for a frequentist calculation or integrate over a stated law for the Bayesian one. Given the same history and act the conditional observation law must be the same in the two comparisons. Any private action inputs affecting the write must be included. A policy-specific hidden state can instead be reconstructed by applying that policy's known update to the history. Both comparisons start from the same history law and the same reference read. Different initial evaluations require the corresponding initial-value correction.

The key distinction is between an equation that evaluates the reference learner, including its future writes, and an equation that freezes its current actions for all future time. A moving net can implement either badly. The algebra alone does not supply the right target or features.

## 1. What can be lost by leaving the old visits?

Let D_t(s)=(q−p)Q_t^p(s,·) and d_t^p,d_t^q be the laws of the sufficient state just before command t. Let P_t,Q_t denote the corresponding laws of the whole prefix through that state. Here the superscript p on Q_t^p denotes an action value, not a path law. Telescoping the true continuation values gives

    J(q)−J(p) = Σ_t d_t^q D_t.

If q is absolutely continuous with respect to p for the conditional commands at each age and relevant state, finite induction gives Q_t≪P_t. If D_t≥0 at d_t^p-almost every state, the move cannot lose. Two clipped nondegenerate Gaussians with common limits satisfy the command overlap. An interior deterministic atom against a density need not. Coverage of a finite realized set of places is much weaker than coverage almost everywhere under d_t^p.

Let W_t be the likelihood of the new prefix relative to the old one before t. With overlap it is the product of the ratios of the issued action laws for j<t. Account for point masses at clipped limits. With a singular component let W_t describe the absolutely continuous part only. The common prefix mass has density min(1,W_t) against P_t. The leftover old mass has density (1−W_t)₊ and the leftover new mass has the same total size. If L_t≤D_t≤U_t on that new surplus, the difference between the true gain and the old-visit promise Σ_t d_t^p D_t is bounded below and above by

    −Σ_t E_p[(1−W_t)₊(D_t−L_t)]   and   Σ_t E_p[(1−W_t)₊(U_t−D_t)].          (1)

In particular if D_t≥0 throughout the new visits, the gain is at least Σ_t E_p[min(1,W_t)D_t]. With overlap and a state-based D_t, replacing W_t by E_p[W_t|s_t] increases this floor by concavity of the minimum. The latter expectation is the marginal visit density ratio, which need not be known. A conditional mean based on inexact features is not automatically a certified ratio. Long prefixes can lose almost all common mass even if the physical places mix quickly.

## 2. A bound with the actual critic

For a history-dependent h_t let δ_t=r_t+h_{t+1}−h_t, using the full written history in h_{t+1} and zero terminal value. Define m_t=E_p[δ_t|history before act], D_t^h=E_q[δ_t|history before act]−m_t. Applying the same functions to both histories,

    J(q)−J(p)−Σ_t d_t^q D_t^h = Σ_t (d_t^q−d_t^p)m_t.                         (2)

For the old-place promise d_t^p D_t^h, replace m_t on the right by E_q[δ_t|history before act]. These identities allow the full history itself as the state.

For any pre-issued control function B_t(s,a) centered under p at each state and any age-only constant c_t, put l_t=p(a_t|s_t)/q(a_t|s_t) for the current action only, assuming p≪q on q visits. Define

    T_t = 2−4 E_p[W_t/(1+W_t)],
    E_t = E_p(δ_t−B_t−c_t)² + E_q[l_t(δ_t−B_t−c_t)²].

The absolute value in (2) is at most Σ_t √(T_t E_t). Indeed T_t is the integral of the squared difference of prefix densities divided by their sum, between 0 and 2. It decreases upon mapping the history to a sufficient state, by conditional Jensen. Apply Cauchy in the sum of the state laws and Jensen to m_t−c_t on both sets of visits. The single-action likelihood under q recovers the p action average at those visits. For the other promise interchange p and q in E_t and center B_t under q, assuming q≪p on p visits. This is a statement about population moments obtainable on two walks. It may be loose. Replacing new-walk terms by ordinary old-pass likelihood products restores the variance of rare prefixes.

## 3. A pathwise record with the post-write child

Let Q̂_t(s,a) be a predictor supplied before each command. Put h_t=p Q̂_t, B_t=Q̂_t(s_t,a_t)−h_t and e_t=r_t+h_{t+1}−Q̂_t(s_t,a_t). Again the child uses the written memory, and the starting predictor is common. Pathwise,

    G=h₁+Σ_t B_t+Σ_t e_t.
    J(q)−J(p)−E_q Σ_t(q−p)Q̂_t = (E_q−E_p)Σ_t e_t.                            (3)

The second statement follows because E_p B_t=0. No accuracy premise enters it. A write interpolating the current action targets does not necessarily make e_t small, since h_{t+1} changes.

For one closed calculation use Q̂_t=φ_t′β_t on the issued action and ψ_t the reference action mean of the successor features. Omit any known offsets from the pay equation by subtracting their Bellman contribution. Let x_t=φ_t−ψ_t. Assume the two feature vectors and the averaging rule at the successor are available without first having to solve for the β update below. With A₁ positive definite, and all quantities on the right evaluated before the current update, set

    ℓ=x′A⁻¹x,   δ=r−x′β,   A⁺=A+xx′,    k=A⁻¹x/(1+ℓ),    β⁺=β+kδ.
    e=(1+ψ′k)δ,          c=1+ψ′k.

Only the child in e has been updated. If the reference action average or the feature map at the successor changes as a result of this write, add the actual change in its read relative to ψ′β⁺. Do not suppose an implicit target has been solved.

Completing the square successively gives on any such sequence

    F = Σ_t δ_t²/(1+ℓ_t)
      = min_v [ ‖v−β₁‖²_{A₁} + Σ_t (r_t−x_t′v)² ].                          (4)

Let b_t be the difference divided by the sum of q and p path densities **through the current act**. With complete histories it also applies just after the observed row since the conditional observation kernel is common. For prefix ratio R through the act, b_t=(R−1)/(R+1), with values ±1 on singular parts. Use E_Σ=E_p+E_q, with no factor of one half. Applying Cauchy to (3) yields

    |J(q)−J(p)−E_q Σ_t(q−p)Q̂_t|² ≤ (E_Σ F) · E_Σ Σ_t b_t² c_t²(1+ℓ_t).        (5)

Both factors are expectations of records on the two walks. A short vector fitting all deterministic equations bounds F at any speed. Real chance can make F grow linearly. The next calculation removes the predictable price of that chance under stated conditions.

## 4. Direction before the landing, error after it

Use E_t for conditional expectation after the act is issued and before the landing and pay are observed. Suppose one fixed vector θ satisfies E_t r=x₀′θ, x₀=E_t x on the rows being analyzed. This is a conditional moment assumption. The filtration may include the true body when θ is body-specific. Define

    a=θ−β,       W=‖a‖²_A,       U=E_t δ=x₀′a,       s_t²=Var_t δ.

For a test vector z chosen before this observation, use

    ℓ=z′A⁻¹z,     k=A⁻¹z/(1+ℓ),     A⁺=A+zz′,     β⁺=β+kδ,     δ=r−x′β.

The last residual still uses the realized child. Expanding the square gives a pathwise identity and its conditional form,

    W⁺−W = (δ−z′a)²−δ²/(1+ℓ),
    E_t[W⁺−W] = −U²/(1+ℓ) + s_t²ℓ/(1+ℓ) + [(x₀−z)′a]².                       (6)

Consequently with z=x₀ and s_t²≤s², on either walk

    E Σ_t U_t²/(1+ℓ_t) ≤ E W₁ + s² E log det(A_{T+1} A₁⁻¹).                   (7)

Use ℓ/(1+ℓ)≤log(1+ℓ) and the determinant lemma. The direction used here is φ minus the conditional mean of the successor feature. Evaluating a nonlinear feature at the mean landing generally differs. If the forecast z also replaces x in the target, the same expansion charges [(x₀−z)′θ]² for the predicted-target residual, instead of the product of the forecast error and value-parameter error in (6). That substitution changes which predictable residual is controlled and (3) must still use the realized child.

In the ordinary Gaussian regression special case, x=z is known before the fresh conditionally independent N(0,s²) error. With θ initially normal of mean β₁ and covariance s²A₁⁻¹, the posterior expected squared prediction error conditional on the design and past is s²ℓ. This uses a likelihood that accounts for everything informative about θ. After replacing the realized design by an instrument z, A need not be proportional to posterior precision and (6) does not require it to be.

**The cost of forecasting z.** The extra term in (6) has several different sufficient bounds.

- If α_t=‖x₀−z‖²_{A⁻¹}, it is at most α_t W_t. Divide (6) at t by the predictable product ∏_{j≤t}(1+α_j). If Σα_t≤K surely, the bound (7) holds with a multiplier exp(K). One can also absorb the extra term directly when it is bounded by a fixed fraction of U²/(1+ℓ).
- With true and predicted next-row laws P and P̂, let R_t bound the range of ψ′a on their combined support. When z=φ−E_P̂ ψ, the term is at most R_t² TV(P,P̂)² ≤ R_t² KL(P‖P̂)/2 by the range inequality and Pinsker's inequality. A mixture predictor assigning the true conditional body law prior mass w>0 has expected cumulative conditional KL at most log(1/w). This follows by factoring the joint observation likelihood along the actual adaptive policy and using mixture likelihood at least w times true likelihood. For deterministic continuous bodies with diffuse priors this may be infinite. For a growing range the squared factor cannot be taken outside the sum as a small constant.
- If x₀=Cf_t for predictable f_t, forecast z by vector ridge of the observed x on f_t. Let L⁺=L+f_t f_t′ be its Gram, f_t′L⁻¹ f_t≤l_max, tr Var_t x≤b. Apply (7) component by component to obtain

      E Σ_t ‖x₀−z‖² ≤ (1+l_max)[tr((C−C₁)L₁(C−C₁)′)+b E log det(L_{T+1}L₁⁻¹)].

  If ‖a_t‖≤D on the two walks, multiply by D². This is a premise on parameter errors, not a radius to impose. Prediction of average raw coordinates alone does not establish it.

**The extra covariance in the promise.** The updated child in (3) gives

    E_t e_t = c̄_t U_t + γ_t,        c̄_t=1+(E_t ψ_t)′k_t,       γ_t=k_t′Cov_t(ψ_t,δ_t).

For s_t²≤s² and Cov_t ψ_t ≼ B, Cauchy and the rank-one inverse update imply

    Σ_t (1+ℓ_t)γ_t² ≤ s² tr[B(A₁⁻¹−A_{T+1}⁻¹)].                              (8)

Indeed (1+ℓ)kk′=A⁻¹−(A⁺)⁻¹. This controls squares, and a signed sum can still have a square-root cost.

Combining (3), (6) and (8) gives the version of (5) without paying for raw luck at every turn. Write

    L = E_Σ [ W₁ + Σ_t {s_t²ℓ_t/(1+ℓ_t)+[(x₀,t−z_t)′a_t]²} ],
    C = s² E_Σ tr[B(A₁⁻¹−A_{T+1}⁻¹)].

Then

    |J(q)−J(p)−E_q Σ_t(q−p)Q̂_t|
       ≤ √[L E_Σ Σ_t b_t² c̄_t²(1+ℓ_t)] + √[C E_Σ Σ_t b_t²/(1+ℓ_t)].          (9)

Condition through the act so b_t is known. Apply Cauchy separately to b_t c̄_t U_t and b_t γ_t. One may upper-bound the c̄_t² factor inside its expectation by using the observed c_t², by conditional Jensen. For bounded leverage and c̄, bounded covariance, fixed dimension and prior, and accumulated forecast product of order log T, (9) is O(√(T log T)). A value vector or its error may itself grow with the horizon. This bounds the aggregate evaluation error of the actual program. It does not bound the error in choosing its actions or imply the inclusion of news without the continuation premise.

## 5. Two ways one-pass lessons can fail

The next two examples learn a common value for a terminated episode from successive resets. The critic retains its weights across resets. Evaluating a fixed reference program for several such episodes adds the value of all future episodes, which is zero for the zero-action reference of the first example. In the second example the target being tracked here is explicitly the single-episode value.

**A realized child can share the news.** If z=x is observed rather than predictable, put u=x′a and ξ=r−x′θ. Expansion now yields

    W⁺−W = [−u²−2uξ+ℓξ²]/(1+ℓ).

Centering ξ before x is known does not remove the middle term. Consider repeated two-turn episodes. At the opening choose a command d in {0,1}, pay −.75d and land at Y=d+Z for an independent fair sign Z. Terminal pay is Y. The exact family is Q(start,d)=−.75d+βd and V(Y)=βY, truth θ=1. Subtract the known cost from the model and observed pay. The opening has x=d−Y=−Z, adjusted pay 0 and ξ=Z. The end has x=Y and adjusted pay Y.

From β₁=0 and A₁=λ>0, a greedy learner holds d=0. After n episodes β=n/(λ+2n)<.5, hence it keeps choosing zero though d=1 gains .25 per episode. The sum of u²/(1+ℓ) is asymptotic to n/2 while log det grows as log n. Each terminal row alone would have told θ exactly. Using z=x₀=0 at the opening removes that spurious information. This is a fault of that realized-direction write. In a deterministic body given full state, body and act, the physical within-episode row has no fresh innovation. Random resets, hidden state and a belief that receives news are distinct cases. A fixed approximation error is not a fresh zero-mean innovation either.

**The current feature alone can retain stale targets.** Even with sure observations, testing a realized residual by z=φ need not satisfy (7). Let H paid turns in each episode yield 1 each, one action, φ=k turns left, ψ=k−1. The exact value is kθ with θ=1 and x=1. The stated z=φ write with A⁺=A+k² multiplies 1−β at the row by 1−k/(A+k²). Take A₁>0, β₁=0. Across episode n the log decrement of the error is

    [Σ_{k=1}^H k / Σ_{k=1}^H k²]/n + O(n⁻²) = [3/(2H+1)]/n + O(n⁻²).

This follows by expanding log(1−k/(A+k²)) with A at the start of the episode equal to A₁+(n−1)Σ k². The summable remainder gives |1−β|=Θ(n^{-3/(2H+1)}). For fixed H≥3 the accumulated U²/(1+ℓ) is Θ(n^{1−6/(2H+1)}), eventually larger than logarithmic. With z=x=1 the error is O(1/t) in turns. This comparison concerns the specified one-pass write. Re-solving all old equations with current child values is different.

## 6. Can the writer keep up with what new places ask?

For a fixed truth Q^p=φ′θ, take z=x in the exact deterministic regression of §3. To avoid confusing the requested contrast with the update direction, denote the former by v_t=(q−p)φ at the actual pre-act state. Let ρ_t²=v_t′A_t⁻¹v_t. Then

    |v_t′(θ−β_t)| ≤ ρ_t √(W₁−F_{<t}),
    ρ_{t+1}²−ρ_t² =
       [ ‖v_{t+1}‖²_{A_{t+1}⁻¹}−‖v_t‖²_{A_{t+1}⁻¹} ]
       − (v_t′A_t⁻¹x_t)²/(1+ℓ_t).                                           (10)

The first line is Cauchy using the exact energy drop. The second follows by the rank-one inverse update. The bracket is the change in demand at the new state and rule, measured with the same updated precision. The last term is what the last row removed about the old contrast. The leverage uses directions of the actual Bellman tests. A count of visits cannot replace it. In a true noiseless linear Gaussian conditioning formula use the current covariance instead of A⁻¹ and denominator x′C x, with no removal for a zero denominator. The deterministic energy bound and Bayesian covariance statement have different premises.

A separate identity is useful for any sequence of linear reads. Let S_i=Σ_{t≤i}v_t. Then

    Σ_t v_t′(θ−β_t) = Σ_i S_i′(β_{i+1}−β_i) + S_T′(θ−β_{T+1}).                (11)

All terms from each subsequent write are accumulated once per affected earlier contrast. If β is the conditional mean given all information available at that time, the last term has conditional mean zero at the end and variance S_T′C_{T+1} S_T. The entire left side has expectation zero for predictable v_t and an honest mean at every turn. Conditional on the final tape, the sum of the observed revisions need not vanish. When the target coefficient itself is θ_t, replace the last θ by θ_T and add −Σ_{i<T}S_i′(θ_{i+1}−θ_i). This extra term can have either sign.

There is no general rate restriction in (10) or (11). In one direction shrinking a move can shrink the signal and its uncertainty in exactly the same proportion. A slower rule does not guarantee a better relative sign. A changing policy treated as one fixed program on augmented states is different from a succession of targets that freeze different actors.

## 7. When the first term in (3) is the whole objective

Let Q̂_t be the actual conditional worth of using the reference program p after the current act, including all its future writes, evaluated at **every** history q may reach. Then

    Q̂_t(history,a) = E_t[r_t+h_{t+1}],                h_t=p Q̂_t.

The conditioning is on the history through the current action. The post-write residual e_t has mean zero under either policy, provided actions use no additional hidden information about the body. Therefore

    J(q)−J(p) = E_q Σ_t(q−p)Q̂_t.                                            (12)

A behavior that never visits some history does not teach this equation there by itself. A small fitted residual on observed rows or a feature Gram alone does not establish the premise.

In the special linear case let θ index body-specific values of the **same future program**, β_t=E[θ|history before act], with private commands uninformative conditional on that history. Then E_t[ψ_t′β_{t+1}]=E_t[ψ_t′θ] by iterated conditioning. The covariance term due to the written child exactly offsets the corresponding expected pre-write error. If the representation omits the response of later rules to the observation, this cancellation is not a way to supply it.

The right side of (12) depends on the whole q distribution of future histories. Greedily taking just the current advantage can fail. Suppose a first action costs c to learn a fair sign and otherwise costs zero. At the last turn a choice u∈[−1,1] earns the sign times u. If p always acts at zero, learning the sign has first advantage −c. The program q that learns and uses it receives a later advantage 1, summing to 1−c. If p already uses a sign whenever told, that same first advantage is 1−c. The information is priced through what the continuing program can do with it.

## 8. Which slow paths lose?

**An irreversible opening.** The original first command is zero. A first issued action d∈[0,1] sets a speed d that lasts for the rest of the life. The first turn has no speed pay. On every turn effort costs .1 times the squared command. The supplied jump to 1 followed by zero commands earns T−1−.1. If the first mean change is limited to δ<1, any such slow path earns at most δ(T−1) even with perfect later information. The shortfall is at least (1−δ)(T−1)−.1. Physical mappings here are affine in the command. With a repeatable problem and an unrestricted ability to bear intermediate losses, a bound on step size alone need not imply permanent failure.

**Identical resets and no locally losing moves.** Use two-turn episodes, posture x initially zero, x⁺=a, speed x⁴ and effort .1a². Each command is the mean plus independent N(0,.1²) noise clipped to [−1,1]. The second mean zero is already best since absolute shifted Gaussian commands increase stochastically with the magnitude of the mean, and clipping preserves that order. Write f(y)=y⁴−.1y². The gain from changing the first mean to m before clipping, with the second unchanged, is

    E[f(m+.1Z)−f(.1Z)] = m⁴−.04m².

Clipping subtracts the excess (f(y)−.9)1{|y|>1}, which increases with |y|. Thus the clipped gain is no larger. Every 0<|m|<.2 loses, even if the second mean is also allowed to change. But at m=1 the first component gives at least .5 × .9−.5 × .0025=.44875 as f is bounded below by −.0025 and the upper atom has mass .5. At m=0 its expectation is at most .0003−.001=−.0007. Hence the jump gains more than .448 every episode. A sequence of nonlosing mean updates each smaller than .2 starting at zero cannot reach it. This claim fixes the command-noise family. An arbitrary mixture that gives a small probability to the large act, or a path willing to accept intermediate losses, is a different comparison.

[Arithmetic checks](AstraWrittenRowsChecks.mjs) include all 64 action and observation strings of a three-turn law, two-dimensional update identities, and clipped Gaussian moments. They check the algebra and counterexamples. They do not establish realizability or bound sizes on a MuJoCo tape.
