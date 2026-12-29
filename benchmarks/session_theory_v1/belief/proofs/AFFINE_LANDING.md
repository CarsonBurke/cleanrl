# How far one affine landing can carry a claim

An exact affine response lets variation near one command identify the landing at a distant command **at the same place**. It does not identify what the next place will do. A coordinate of the landing can also reveal a fact about the body. The correct continuation state then includes the belief after reading that coordinate.

All actions, comparisons and fields below are supplied. The policy appearing in a Bayes identity is the comparator in that identity. No fitting or evaluation on imagined trajectories is required.

## 1. The physical premise

In the installed HalfCheetah-v4 environment the issued vector a has six coordinates. The reward is

    r = v − .1 ‖a‖²,                 v = (qpos₀,after − qpos₀,before)/.05.

The standard 17 observations omit the root horizontal position. The forward reward is a displacement per unit time, which in general differs from the final horizontal velocity. For these arguments include v=r+.1‖a‖² along with the next observation. The default step holds the controls across five physics steps of .01 s. At a time limit use the physical landing for the displacement and account for the reset separately in the continuation. See the [Gymnasium v0.29.1 step and observation code](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/half_cheetah_v4.py) and [its model XML](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/half_cheetah.xml). The local CleanRL paths are `cleanrl/shared/mujoco_batch.c`, `cleanrl/shared/body_lives.c` and `cleanrl/shared/mujoco_env.py`.

At fixed mechanical state, acceleration under direct motors has the form

    M(q) v̇ = c(q,v) + D(q) a + J(q)′ λ(q,v,a).

In unconstrained motion the last term vanishes. With a fixed state and an exactly solved quadratic constraint problem, fixing the active set gives an affine response when the KKT system is regular and its right hand side is affine. The same list of contacting bodies need not fix the active friction and limit conditions. The actuator force and the constraint solve are distinct parts of the dynamics. See [MuJoCo 2.3.3 computation](https://mujoco.readthedocs.io/en/2.3.3/computation.html).

Even exact action affinity at each single substep does not imply it across a held-control interval. In the algebraic example x⁺=x+δ(1+x)a, starting at zero two substeps give 2δa+δ²a². The state in the second force calculation depends on the first act. Thus the calculations below concern a stated model of the **whole recorded landing**. They do not establish that this model fits the task.

## 2. Posterior uncertainty at distance D

At one fixed place suppose all informative outputs are in y_i∈ℝᵖ and

    y_i=b+B a_i+ε_i,                 ε_i independent N(0,Σ).

Give b an independent flat prior, or take the diffuse limit. Use a matrix-normal prior for B with row covariance Σ and column precision Λ. In particular the prior precision is expressed in units of the observation covariance. Use the actually issued commands after clipping. Define

    ā=Σ_i a_i/n,       x_i=a_i−ā,        G=Σ_i x_i x_i′,        d=a−ā.

The intercept at ā and the gain have an orthogonal design. Completing the Gaussian square gives

    Var[b+B a | tape] = Σ [1/n + d′(Λ+G)⁻¹d],
    Var[B(a−a′) | tape] = Σ (a−a′)′(Λ+G)⁻¹(a−a′).                             (1)

The factors multiplying Σ are scalars. More explicitly the log likelihood's quadratic separates into the residual about the sample mean of y, with design x_i, and n times the squared error in b+Bā. The flat intercept leaves the slope prior unchanged under this shift. The 1/n term cancels in a contrast. Add Σ only when predicting an independent noisy next observation. For a scalar diffuse gain prior the contrast variance is s²D²/Σ x_i², D=|a−a′|. With multiple motors distance alone is insufficient. For positive definite G, D²/λ_max(G)≤d′G⁻¹d≤D²/λ_min(G).

If G≈n(.1)²I, the nominal standard deviation of a unit contrast is 10s/√n. Near a face the executed variance is smaller. For a command centered on the upper face with only upper clipping, the factor on σ² is Var(min(0,Z))=1/2−1/(2π). Lower clipping is negligible at the opposite face for σ=.1. A global sum of command squares over a moving life is not G at one place.

**A sure body.** With exact linear equations stack y=Xθ, prior θ=μ+Lξ, ξ standard normal. Let Π project onto the row span of XL. Then

    Cov(Tθ | y) = T L(I−Π)L′ T′.                                              (2)

Only the corresponding part of ξ is read. In a six-input affine model with an unrestricted offset, seven affinely independent commanded vectors determine every column exactly. Fewer can determine a particular contrast in their difference span. An exact repeat supplies no rank. No fictitious sequence of independent errors is needed. Tiny singular values still matter under rounding or a misspecified model.

**Different places.** For a scalar coordinate with whitened level design L₀ and gain design Z, an unrestricted nuisance coefficient on L₀ leaves information Z′(I−Π_{L₀})Z on the gains. This is the Schur complement obtained by projecting out the levels. When each new place has a free intercept and is seen once, Π_{L₀}=I. Even a common unknown gain then receives no information from the fixed-design equations without another restriction. Sharing B(s), learning levels, or exploiting the randomization law imposes different premises. None follows from one pooled exposure number.

## 3. A switch and a persistent miss

Write the actual response along a supplied segment as F(t)=f(s,a₀+t d), 0≤t≤1. For a piecewise twice differentiable response with one-sided limits, taking switches strictly inside the segment,

    F(1)−F(0)−F′(0+)
       = ∫₀¹ (1−t) F″(t) dt + Σ_j [(1−t_j)[F′]_j + [F]_j].                   (3)

Here the integral uses ordinary derivatives between switches and brackets are right minus left. Integrating each smooth piece and summing gives (3). If the response is continuous, the last jump in each summand is zero. With smooth-piece Hessian norm at most K and changes of Jacobian of norm δ_j, the norm of the remainder is at most K‖d‖²/2+Σ_j(1−t_j)δ_j‖d‖, plus actual jumps if present. Neither K nor the changes at unvisited switches can generally be inferred from near-row residuals.

A continuous switch already suffices. In one dimension let f(a)=b+B a+u(a−c)₊, with u independent of (b,B) and all old a_i≤c. Even if b and B are pinned, the far variance is (a−c)₊² Var u. If a switch itself is uncertain, the variance also includes between-mode differences in conditional means, for two alternatives p(1−p) times the squared mean difference.

For a deterministic model error e_i around an affine reference, any linear predictor with weights w reproducing affine responses has error Σ_i w_i e_i−e(a). Its first part has norm at most ‖w‖₂ √(Σ_i ‖e_i‖²) and the unseen remainder is separate. Repeating the same offset does not average it away.

## 4. Two checks on a real moving tape

These are conditional-moment tests. They estimate averages over the actual places and rules on the tape. They need no repeat at a given state. They cannot fit a separate unconstrained B(s) exactly from just one row there.

**Grade the part that is affine in commands.** Let p be the conditional distribution of the executed command before the row, µ=E_p a, x=a−µ and G_p=E_p xx′. Let f(a)=E[y|history,a]. A specified test point is µ+d, where d is known before this command and in the range of G_p. Set

    w_d(a)=1+d′G_p⁺x,                         E_p w_d²=1+d′G_p⁺d.

The weight has E_p w_d=1 and E_p w_d x=d. Any other square-integrable weight satisfying those constraints differs by a function orthogonal to 1 and x, hence cannot have smaller second moment. It need not be positive. Write f=f_aff+f⊥ for its L²(p) projection on affine functions and the remainder. For any predictable affine baseline F₀, form

    Y_d=F₀(µ+d)+w_d(a)[y−F₀(a)].
    E_i Y_d=f_aff(µ+d),
    tr Var_i Y_d=E_i[w_d² ‖y−F₀(a)‖²]−‖f_aff(µ+d)−F₀(µ+d)‖².                   (4)

In particular the realized weighted squared residual estimates an upper bound on the conditional variance. It need not be an upper bound sample by sample. For a contrast between two supplied acts subtract the two labels. The constant 1 in w_d cancels. For predictable forecasts v,u of this projected quantity the grade ‖Y_d−v‖²−‖Y_d−u‖² has conditional expectation equal to the corresponding difference in squared forecast errors. It can grade the actual far response only if f agrees there with its projection. The Gaussian assumption of (1) is unnecessary.

There is no contradiction with the free-level obstruction in §2. Equation (4) uses the distribution of prospective random commands, with levels fixed before those commands. An arbitrary unknown level can make the variance unbounded. Equations for a single realized design with a separate level at every place do not identify the missing response.

**Grade failure of affinity.** For any predictable function z(a) orthogonal under p to the affine columns,

    E_i[2 z(a)′(y−F₀(a))−‖z(a)‖²] = ‖f⊥‖²_p − ‖f⊥−z‖²_p.                      (5)

Here the function is fixed before seeing the act, then evaluated at the actual act. A positive population grade certifies at least that much nonlinear energy. For conditionally independent joints, examples of columns for z are

    x_j²−v_j−x_j E_i[x_j³]/v_j,            x_j x_k  (j≠k),     v_j=E_i x_j².

Omit degenerate columns. Centering and the third-moment correction give zero mean and zero product with x_j. Independence handles the other columns. At a face use the moments of the clipped law. For a raw scalar Gaussian command before clipping with no face active, E[(Z²−1)f(µ+σZ)]=σ² f″ for a quadratic f. A missed contact outside the observed band can give an almost zero on-tape signal even when its effect at a supplied larger change is important.

For a clipped command a=clip(m+σZ,l,u), define α=(l−m)/σ, β=(u−m)/σ. The needed raw moments are

    E aʲ = lʲ Φ(α)+uʲ Φ̄(β)+Σ_{i=0}^j choose(j,i) m^(j−i) σ^i I_i,
    I₀=Φ(β)−Φ(α),              I₁=φ(α)−φ(β),
    I_i=α^(i−1)φ(α)−β^(i−1)φ(β)+(i−1)I_{i−2}    for i≥2.

These follow by integration by parts with the normal density φ. Conditional centering and prediction must respect the time ordering. Fitting z or the baseline on the graded outcome can invalidate the grade. In an evolving life the martingale errors are around the random sequence of conditional grades, not around a fixed set of states.

**How fragile is the extrapolation?** For a supplied law q absolutely continuous with respect to p, put d=E_q a−µ and let L=dq/dp. Its L²(p) projection on the affine columns is w_d, so

    E_q f−E_p[w_d f]=E_p[(L−w_d)f⊥],
    ‖E_q f−E_p[w_d f]‖ ≤ ‖f⊥‖_p √(χ²(q‖p)−d′G_p⁺d).                            (6)

Here χ²=E_p(L−1)². This is sharp by taking a scalar remainder proportional to L−w_d. For two unbounded normals of common covariance σ²I, let t=‖d‖²/σ². The squared weight norm for the affine part is 1+t while the factor on the nonlinear rms error is √(exp(t)−1−t). At distance 1 with σ=.1 these are a weight rms of √101 and a nonlinear factor of about 5.2 × 10²¹. Both figures concern unbounded commands. For a clipped law include the atoms in L. A deterministic test point with zero p-mass has no such L² bound unless additional regularity is imposed.

## 5. Where the loss goes when the far act is never taken

Use z=(s,B) for the sufficient state, including the current body belief. The clock h is explicit. Let K_j be the true predictive law of (r,z⁺) given z and a specified act j. It includes the update to the belief from the whole observed row. Let K̂_j be an approximate one-step law, possibly a point at a mean with an approximate write. Take Q̂_j=K̂_j[r+V̂_{h−1}], e=V*_{h−1}−V̂_{h−1}, and ΔK=K_b−K_a for supplied acts b,a. If beliefs live in different representations, compare them through the stated read into common continuation inputs.

    Q*_b−Q*_a = Q̂_b−Q̂_a
                + (ΔK−ΔK̂)[r+V̂_{h−1}]
                + ΔK e.                                                       (7)

Add and subtract the forecast on the true row. The first term measures what the learner itself would prefer. It is nonpositive when a is greedy among both acts. Keep it if a restriction prevented b from being compared. The second covers pay, landing, the post-row memory, and use of a point prediction in place of a law. The last covers the wrong continuation at the right successors. A common additive level cancels. Choosing to assign the effect of an incorrect memory update to the second term is a convention that fixes the other two terms.

Set b to a Bayes-best act and a to the actual act on the learner's walk. The expectation of the sum of (7) is the Bayes loss by telescoping V* from the initial state to the zero terminal value. This requires the true belief filtered on the actual history. The weights on histories come from the learner's walk. The alternative one-step law at each of them can be unobserved. For a supplied comparator other than the Bayes choice, the per-turn expression is a contrast in Q*, not automatically regret against that comparator's full policy.

For any coupling of each true and approximate prediction, if V̂ is L̂-Lipschitz in a prescribed hyperstate metric d, then the absolute middle term is at most

    Σ_{j=a,b} E[ |r_j−r̂_j| + L̂ d(z_j⁺,ẑ_j⁺) ].

A population test at a single observed act cannot identify this sum for two acts. Even a correct mean landing can incur error because a nonlinear continuation depends on the distribution and on the written memory.

## 6. Which distance controls the continuation?

At one turn left suppose the speed paid is affine with posterior mean offset b_v(z) and mean gain vector B_v(z). With the same box of issued actions and known effort, comparing a common act on both sides gives

    |V₁*(z)−V₁*(z′)| ≤ |b_v(z)−b_v(z′)| + ‖B_v(z)−B_v(z′)‖₁.                  (8)

At more turns, a sufficient premise is that at a common issued act the difference of mean pay is at most L d(z,z′) and the laws of the next states including written beliefs admit a coupling with E d(z⁺,z′⁺)≤κ d(z,z′). Then

    |V_h*(z)−V_h*(z′)| ≤ L (1+κ+…+κ^(h−1)) d(z,z′).                            (9)

For the proof, use the same act on both sides, apply the preceding bound to the coupled successors, then compare the two optimal values in both directions. In a known deterministic body, differences of affine offsets plus sums of differences of gain columns bound those of the landing under a common box act. Place dependence of those columns still matters. In a Bayes problem the write must also satisfy the coupling premise.

A nearest certified value with error ε_i then bounds the error at a query z by ε_i plus the right side of (9) for z,z_i and the observable change |V̂_h(z)−V̂_h(z_i)|. Both values must refer to the same remaining clock and continuing program, or the clock and program must be included in the metric. Without a link such as (9), small Euclidean distance in posture is insufficient.

**A sharper bound for contrasts.** Suppose e(z)=w′ϕ(z) in a Hilbert space and ‖w‖≤C. This is a premise about continuation error. Suppose some lived tests X_i′w are certified to error |X_i′w|≤ε_i. Write l=ΔK ϕ. Then for any supplied coefficients λ,

    |ΔK e| ≤ Σ_i |λ_i| ε_i + C ‖l−Σ_i λ_i X_i‖.                              (10)

Subtract the linear combination and apply Cauchy. With exact tests the sharp bound is C times distance of l to the closed span of X_i. It is attained for a residual vector pointing in the orthogonal direction when that residual is nonzero. For two point-mass successor laws, l is a difference of features at the two written successors. Uncertainty about a noiseless body can still give nondegenerate successor laws. With exact point labels and a kernel this squared distance is k_res(z_b⁺,z_b⁺)+k_res(z_a⁺,z_a⁺)−2k_res(z_b⁺,z_a⁺), where k_res is the kernel of the projected residual features. Independent marginal widths would lose the cancellation. This algebra does not turn a kernel chosen for fitting landings into one that controls continuation values.

**What the recorded TD residual actually tells.** For an age-indexed test of consecutive values, take X_i=ϕ_h(z_i)−ϕ_{h−1}(z_i⁺). On the realized tape,

    X_i′w = [r_i+V̂_{h−1}(z_i⁺)−V̂_h(z_i)]
            + [V*_h(z_i)−Q*_h(z_i,a_i)]
            − [r_i+V*_{h−1}(z_i⁺)−Q*_h(z_i,a_i)].                            (11)

The last two terms are the suboptimality of the issued act and the belief's news. The latter has zero conditional mean given the pre-row state and act, but is generally nonzero on one realized row of a deterministic unknown body. A small recorded first bracket alone is no certificate ε_i in (10).

**Even smooth physical responses can give a discontinuity.** With two turns left and a fair fixed sign θ unknown, a place x gives a first reading y=xθ independently of the act. First speed is zero. Last speed is θu and effort is .1 times squared act on both turns. At x=0 the sign is still unknown and zero gives optimal mean pay zero. At every x≠0 the reading tells the sign exactly, so the final issued u=θ earns .9. The first act can be zero in both cases. All physical mappings are smooth and affine in the act. The post-row beliefs need not be close for nearby places.

## 7. Compare physical places at one belief

Here is a separate identity that isolates the information in the landing without using a fitted critic. Conditional on today's history, couple the two **potential** observations Y_a,Y_b by the same unknown deterministic body θ. They include every observation available to the learner, including the pay. This joint law is a proof device. Let B_j be the posterior from Y_j alone and B_ab the posterior from both. For s_j⁺ the physical successor under j put

    Γ_j=E[V*_{h−1}(s_j⁺,B_ab)−V*_{h−1}(s_j⁺,B_j)].

Assume a sufficient physical state with any relevant hidden variables included in the belief, a common feasible set of future programs, and a Bayes controller that can ignore additional evidence. Then Γ_j≥0 by conditioning on Y_j and retaining any program that ignores the other outcome. Adding and subtracting the two common-belief values gives

    Q*_b−Q*_a = E[r_b−r_a]
                 + E[V*_{h−1}(s_b⁺,B_ab)−V*_{h−1}(s_a⁺,B_ab)]
                 + Γ_a−Γ_b.                                                 (12)

The sign matters. A valuable extra fact in b makes Γ_a positive. The two Γ terms individually depend on the coupling of any hypothetical noises. In the specified sure body, the shared unknown θ provides the coupling.

If every feasible future program has a return range across bodies bounded by (h−1)R at each fixed successor, comparison of its expectation under the two beliefs gives

    Γ_j ≤ (h−1)R E TV(B_ab,B_j).

Use total variation in the convention sup over events. One may replace θ by Tθ if that marginal suffices for the future joint law of observations and pay for every continuing program from that successor. In exact continuous observations, posteriors can be singular relative to each other and the TV bound can be empty. A scalar generic pay bound has not been established for the physical task.

**What linear rows teach in common.** Let θ=μ+Lξ with ξ standard normal, Y_j=X_j θ up to a known offset, and Π_j project onto rows of X_j L. Let Π_ab project onto the combined rows. At a specified successor the extra covariance reduction in t=Tθ from receiving the other observation is

    R_j(T)=T L(Π_ab−Π_j)L′T′.                                                 (13)

This is positive semidefinite since the subspaces are nested. It is also the conditional covariance of the change in posterior mean of t given Y_j. If T depends on s_j⁺, evaluate it after conditioning on Y_j. When R_j(T)=0 the additional observation leaves the posterior of t unchanged. If t suffices for the entire future law, then Γ_j=0.

At the same place, a known offset and a noiseless gain read in a single torque direction give exactly the same unknown combinations at every nonzero multiple of the direction, provided no other informative coordinate is omitted. Each row determines the other. Both Γ terms vanish and any difference left in (12) comes from immediate pay and the physically different successors. A free offset generally changes the row space and breaks this conclusion.

**A last-turn price of that information.** Suppose the single remaining speed is β(s,θ)+g(s,θ)′u with g=T_g(s)θ and the issued motor vector is freely selectable in [−1,1]ᵏ at cost .1‖u‖². The expected change in the posterior mean of β due to additional information is zero. For each component x of the posterior mean slope the optimum motor contribution is

    f(x) = 2.5 x² for |x|≤.2,          f(x) = |x|−.1 otherwise.

Its derivative is clip(5x,−1,1). The gradient of the separable sum is 5-Lipschitz. Thus with h=2,

    0 ≤ Γ_j ≤ 2.5 E tr R_j(T_g).                                              (14)

Condition on Y_j and subtract the first-order term, which has mean zero. For Gaussian information there is also an exact expression. Given Y_j let m_i be the current mean slope in component i and t_i the corresponding diagonal of R_j(T_g). Then

    Γ_j = 2.5 E Σ_i ∫₀^{t_i} Pr(|m_i+√v Z|<.2) dv,            Z standard normal.

Differentiate the normal convolution with respect to its variance. The derivative is half the expectation of f″, which equals 5 inside the motor faces and zero outside. The continuous first derivative contributes no boundary atom. The upper bound is exact for a free unbounded quadratic motor. These statements concern selectable issued commands. A compulsory noisy actuator clipped after the command has a different terminal optimization problem.

## 8. The smallest delay that restores the hidden response

With one turn left and the forward displacement included in the affine response, Q₁*(s,B,a) is the mean affine speed minus .1‖a‖². The extra payoff bump as a function of a is then excluded. Full-rank sure measurements at that same state fix the whole one-turn curve. An affine claim about the 17 observations alone does not imply this.

Two turns suffice with a **known constant action gain**. Let a scalar posture x start at zero and let each turn obey

    x⁺=a,                forward speed=f(x),             pay=f(x)−.1a².

This is time homogeneous. The augmented landing (x⁺,speed) is affine in a at every x, with the same known gain vector (1,0)′. Compare f=0 with a function satisfying f(0)=0 and changing only for |x|≥.7. The first complete landing agrees on every possible act. The second offset supplies f(a₁). With the same second command law in both cases, or with the optimal final command zero, the total difference is exactly f(a₁).

For explicit matched local derivatives take the three-bin function from §6 of [How much pay can lie outside one write?](AstraOutsideTheWrite.md). For clipped Gaussian commands of raw spread .1 at first mean zero, E f=E[Z f]=E[(Z²−1)f]=0 by construction. The two bodies have the same local mean return, slope and bend as functions of the first raw command mean. Over at most 100,000 such openings the records agree with probability exceeding 1−2.56 × 10⁻⁷ under a common-noise coupling. A supplied first mean of 1 in the second body still gains over .7409 **per two-turn opening**, while it loses in the first. A continuous alternative f(x)=4(|x|−.7)₊ retains the hidden band, without the exact Gaussian derivative match.

Even known zero offsets allow a version with varying gains. Set x⁺=a and speed=k(x)a. One body has k identically zero, another has k=1 for x>.7 and zero elsewhere. At the origin all first acts give the same landing across the two bodies. The supplied pair of issued acts (1,1) earns −.2 and .8 respectively. The action-affine premise at the first state does not link the second state's motor efficacy to it.

[Arithmetic checks](AstraAffineLandingChecks.mjs)
