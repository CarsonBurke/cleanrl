# How much pay can lie outside one write?

**A directional grade near one checks a single number.** A fixed direction can have the correct first derivative even if most of the useful slope is elsewhere. A closed answer for the share outside that direction needs a specified metric. A closed answer in pay also needs a relation between first derivatives and finite changes.

The calculations below evaluate supplied spaces and reads. They use no rollout in a fitted body. The quadratic expressions describe a comparison, with no assumption that a numerical method has found the best feasible action.

## 1. A line, an actor, and the available observations

Fix a rule and a target. In a held episode use the inner product

    ⟨u,v⟩ = E Σ_i u_i′v_i

on mean-command changes under the held visits. A common scale such as turns times joints may be divided out of all the terms together. For a learning program, use the history as the state and include the memory in the target. Changing the future learning code can change the relevant fields. All comparisons must use the same target.

Let g represent the true first derivative, S its read, and u a supplied change determined before grading. Its grade compares M=⟨u,g⟩ with the promise R=⟨u,S⟩. For S=u=(1,0) and g=(1,b), M/R=1 for every b. Under unit bend the extra quadratic gain available in the second coordinate is b²/2. The entire objective along the supplied line is independent of b.

At least three spaces can matter.

- The span of one supplied change has dimension at most one.
- The actor's tangent is the range of the Jacobian taking weight changes to act changes at the visited places. One fit to a finite move need not be its exact orthogonal projection.
- The space of slope changes the observations can support depends on the law relating all raw landings and pay to the target gradient. A particular critic may keep only a smaller part.

Use nested spaces U⊆W when comparing them. If they are not nested, take their sum as the common outer space. A single field grade supplies no upper bound on error in the rest of the actor's tangent.

## 2. What a curvature assumption buys

In finite-dimensional coordinates suppose the actual objective difference on the supplied changes is quadratic,

    j(x)=g′x−x′Hx/2,               H=H′>0 on W.

The products absorb the inner-product weights. H here includes effects on later places and on later writes when those are part of the target. A local downward bend in the critic's act head need not equal H. Let U and W also denote matrices whose columns span the respective spaces and set

    Γ_U=U(U′HU)⁺U′,                        Γ_W=W(W′HW)⁺W′.
    r_U=U′g,                             M_U=U′HU.

With redundant columns use the Moore–Penrose inverse. Completing the square or applying the normal equations gives the following identities.

    Δ_U = ½ g′Γ_U g = ½ r_U′ M_U⁺ r_U,
    Δ_W−Δ_U = ½ g′(Γ_W−Γ_U)g = ½ ‖Γ_W g−Γ_U g‖²_H.                         (1)

Here Δ denotes the best quadratic gain in the named space. The final equality follows because Γ_U H acts as H-orthogonal projection onto U and Γ_U H Γ_W=Γ_U. In particular Γ_W−Γ_U is positive semidefinite. For H equal to the identity by convention, twice (1) measures additional squared **slope** in the act metric. Its units are not ordinarily those of pay.

**Interaction between directions.** With coordinates U and an independent complement and with block bend [A,B; B′,C], the additional gain is

    ½ (g₂−B′A⁻¹g₁)′ (C−B′A⁻¹B)⁻¹ (g₂−B′A⁻¹g₁).

Eliminate the first coordinates by completing their square. With A=C=1, B=.9, g=(1,0) the extra gain is .81/.38 even though the raw second component vanishes. For g=(1,.9) it is zero. The useful component outside a line can depend on cross curvature even at the same line slope and line bend.

**Beyond the quadratic.** Suppose every relevant segment in W satisfies the two bounds

    g′x−L‖x‖²/2 ≤ J(x)−J(0) ≤ g′x−μ‖x‖²/2,         0<μ≤L.

Assume feasibility of the lower-test displacements Π_D g/L for D=U,W, with Π ordinary projection. Each Δ_D lies between ‖Π_D g‖²/(2L) and ‖Π_D g‖²/(2μ). Thus

    [‖Π_W g‖²/(2L)−‖Π_U g‖²/(2μ)]₊ ≤ Δ_W−Δ_U
                                     ≤ ‖Π_W g‖²/(2μ)−‖Π_U g‖²/(2L).          (2)

At a stationary point in U these bounds differ by the factor L/μ when the outside gradient is nonzero. If the assumptions hold only locally, the comparison is restricted to those local feasible changes. A single line fit does not establish the two bounds away from that line.

## 3. Separate the missing directions from missing information

Condition on the tape D. Let m=E[g|D] and P=Var(g|D) under the stated body law. Fix H,U,W,u given D, with u∈U. The conditional shortfall against knowing g in W equals

    E[Δ_W−j(u)|D] =
         ½ ‖u−Γ_U m‖²_H                          error within U on the available mean
       + ½ m′(Γ_W−Γ_U)m                          available mean gain outside U
       + ½ tr(Γ_U P)                             residual uncertainty inside U
       + ½ tr[(Γ_W−Γ_U)P].                       residual uncertainty outside U       (3)

Expand E[g′Γ_W g|D]=m′Γ_W m+tr(Γ_W P) and complete the square in U. Against the best **conditional mean** move on this same quadratic, only the first two terms remain. This is not a claim about the Bayes value of changing future learning.

If U is the span of u≠0, the first term is (u′m−u′Hu)²/(2u′Hu). A good ratio of delivered to promised slope need not make this term small unless the promise also matches u′Hu, twice the quadratic cost. A grade at one fixed body checks u′g. The conditional formula in (3) averages over the body law.

**What one tape can point into.** For a fixed design take the full raw observation Y and g to be jointly Gaussian with prior moments m₀,P₀,Σ=Var Y and C=Cov(g,Y). Then

    m=m₀+C Σ⁺(Y−E Y),                        P=P₀−C Σ⁺ C′.

If U contains Γ_W m₀ and every column of Γ_W C, then (Γ_W−Γ_U)m=0 and

    tr[(Γ_W−Γ_U)P] = tr[(Γ_W−Γ_U)P₀].                                         (4)

Indeed Γ_U H acts as identity on U. Applying it to those columns gives Γ_U C=Γ_W C and likewise for m₀. The observations leave the outside uncertainty at its birth value. This statement uses the informative columns of the raw observation law, not the span of a fitted network's updates. For a nonlinear law a zero covariance alone does not exclude a relation to some nonlinear function of Y.

For any law, at the **same** target, H and spaces, a further supplied observation with posterior covariance P⁺ increases the expected outside mean gain by

    ½ tr[(Γ_W−Γ_U)(P−E[P⁺|D])].                                               (5)

This is conditional total variance. Changing the target, bend, or actor space after observing the row adds other terms. If the design itself depends on observations, a calculation for a fixed joint Gaussian design needs justification. It cannot be obtained in general by conditioning on the final design alone.

## 4. Measuring a supplied subspace on real episodes

At time i let ℱ_i be the pre-command history, including the place and memory. A raw independent standard Gaussian Z_i perturbs the mean by σZ_i before any clipping. Suppose a mean perturbation enters through the raw command density. Write G for the total pay of the episode, G_i its remaining pay and b_i any predictable baseline. Then

    Y_i=Z_i(G_i−b_i)/σ,                     g_i=E[Y_i|ℱ_i]=E[Z_i G|ℱ_i]/σ.

This is the derivative under a change of the conditional mean at i. For a held rule it grades that rule. If the learner continues to write, it grades the continuation actually used, including effects through a write that uses the raw command. Explicit changes of the write or of other code at fixed raw command require their own derivatives. An episodic label misses effects on later episodes unless the continuation has been included.

For supplied predictable fields v_j, the vector t with entries Σ_i v_ji′Y_i has mean r. Suppose n episodes give independent identically distributed t_i with mean r and covariance Σ. Use a symmetric fixed Z for the comparison, for instance M_W⁺ with a nested M_U⁺ block subtracted in the same coordinates. Then the distinct-episode product has the properties

    T = Σ_{i≠j} t_i′ Z t_j / [n(n−1)],
    E T = r′Zr,
    Var T = 4 r′ZΣZr/n + 2 tr(ZΣZΣ)/[n(n−1)].                                (6)

Write t_i=r+e_i. The linear term 2 Σ_i r′Z e_i/n is uncorrelated with the sum of cross-products. Two different unordered pairs of errors have zero covariance, giving the second term in (6). In contrast, the ordinary squared average has bias tr(ZΣ)/n. A comparison using only some outside directions lower-bounds the additional quadratic gain in a larger space containing U and those directions, provided the quadratic assumption holds.

The Gram or bend used in this assertion must be fixed independently of the grading innovations. Even an independently estimated Gram tests the metric it supplies and an inverse generally carries estimation error. If fitting on the same evaluation data, a future location can reveal an earlier action. Baselines taught separately on the opposite halves can be valid for **linear** grades while invalidating products. For independent signs A,B and zero pay, take the baseline for A to be B and vice versa. Each label is −AB and has mean zero, yet their product is one. Use a fixed baseline trained on disjoint data, or arrange entirely separate training and scoring within each independent block.

A conditional expectation identity concerns the specific distribution of ages, visits and motors in it. Fixed sampling of every fourth age for the promise and every age for the delivered grade requires the sampled phase to be representative. A ratio of medians is also a different quantity from a conditional regression or a ratio of expectations.

## 5. An upper bound on all remaining slope energy

There is a complementary bound from one episode law that requires no law over possible bodies. For any predictable square-integrable field v let F_v=Σ_i v_i′Z_i. Orthogonal increments give E F_v F_w=⟨v,w⟩ and E G F_v=σ⟨g,v⟩. Take b measurable at the start. Choose any controls C_i observed by the time the next history is known with

    E[C_i|ℱ_i]=0,                  E[Z_i C_i|ℱ_i]=0.

Zero is always valid. A centered quadratic in Z_i with predictable matrix also works. The controls and b are orthogonal to every F_v by conditioning in time order. For u∈U it follows that

    E(G−b−Σ C_i−σ F_u)²
        = σ² ‖g−u‖² + E(G−b−Σ C_i−σ F_g)²
        ≥ σ² ‖(I−Π_U)g‖².                                                   (7)

This argument uses no model of the landing. Equality is possible. With the histories including all information at the end, take b=E[G|ℱ₀], u=Π_U g and

    C_i=E[G|ℱ_{i+1}]−E[G|ℱ_i]−σ g_i′Z_i.

These are valid by conditioning. The sum telescopes. For a deterministic held trajectory given commands and initial state, the first difference here is the true held advantage. Equality describes the unobserved ideal. A forecast of those higher-order increments must still have its conditional constant and linear parts removed to qualify as C_i.

Without controls and with only the mean as b, the bound can be very weak. For a return SD of 590, σ=.1, 1,000 turns and six joints, taking u=0 gives at most 590²/(.1² × 1,000 × 6) ≈ 5,802 in squared slope per joint averaged over turns. This cannot establish an error as small as 7.5. With a positive lower bend μ as in (2), at a stationary point in U the residual squared slope divided by 2μ bounds additional pay in W. Otherwise the bound on slope energy alone does not control the effects of cross curvature or distant peaks. The observed mean of the squared residual in (7) has sampling error.

## 6. Even an entire measured line and its full Hessian can miss most of a life

Consider a one-place two-joint body with independent Gaussian innovations and σ=.1. Clip each raw command to [−1,1]. Include any common separable first-joint pay. All measured changes vary that first mean alone. Fix mean two at zero. Body A gives joint two pay −.1a². Body B adds f(a) to the forward landing and hence to pay. The added function is zero except on three bins for |a|,

    [.7,.8),                    [.8,.9),                    [.9,1].

At zero mean let p_j be their probabilities and k_j=E[Z²−1|bin j] for the **raw** Z. Include the clipped atoms in the last bin. In order give f the values

    c₁=(p₃/p₁)(k₃−k₂)/(k₂−k₁),        c₂=−(p₃/p₂)(k₃−k₁)/(k₂−k₁),        c₃=1.

These are about 9.9960 × 10⁻⁸, −.000387031, 1. To reproduce the constants use the standard normal density φ and upper tail Φ̄. For a raw bin [l,u) in units of σ, p=2[Φ̄(l)−Φ̄(u)] and pk=2[lφ(l)−uφ(u)], with the final upper limit infinite.

The construction gives E f=E[(Z²−1)f]=0. Symmetry gives E[Z f]=0. Differentiating the Gaussian density once and twice shows that the entire mean objective along joint one, the full gradient there, and the full Hessian there coincide for both bodies. The second-mean bend is strictly downward at zero, since E[(Z²−1)clip(.1Z)²]>0 by positive covariance of increasing functions of |Z|.

The two observation laws are different, yet by a union bound any 100,000 issuances with second mean zero have identical records under the common-noise coupling with probability at least

    1−200,000 Φ̄(7) > 1−2.56 × 10⁻⁷.

In A the second coordinate is already optimal. The absolute value of a shifted centered Gaussian is stochastically increasing in the magnitude of its mean, and clipping preserves that order. In B the supplied second mean 1 gives at least Φ(1)−.000388−.1>.7409 additional expected pay per turn since the clipped command reaches the last bin at least with probability Φ(1). Over 100,000 uses the additional pay available exceeds 74,000. Both comparisons keep the original σ.

Consequently neither a near-unit grade nor a precise local Hessian bounds total pay left without a premise on the response beyond the measured region. A small grade outside one supplied subspace may reflect its limited span, the noise of the estimate, or genuinely small local slopes. Those have different implications.

[Arithmetic checks](AstraOutsideTheWriteChecks.mjs)
