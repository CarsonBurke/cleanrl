# What a nonlinear fixed-body belief needs to expose

Let w be the weights of one fixed body, π their current conditional law and πf the posterior mean of f. Use the reward convention. At fixed public place the optimized continuation value U is convex in π because each fixed admissible continuation rule d has expected return πr(w,d), affine in π, and U is their upper envelope. This holds for complete causal rules when the available rules themselves do not depend on the prior. A smooth finite-dimensional optimum is a separate assumption.

The shot determines the useful read. A weak continuous observation tests a curvature in a few posterior directions. An exact reading can reveal every measurable function of its answer. A rare decisive event can have value even when all local second derivatives vanish. The following formulas all price continuation pay itself.

## The weak shot

In whitened units let dYⱼ = hⱼ(w) dt + dBⱼ with independent observation noise. A command uses only the past. Put

    dIⱼ = dYⱼ − πhⱼ dt,            fⱼ = hⱼ − πhⱼ,           νⱼ(dw) = fⱼ(w) π(dw).

The innovations I are Brownian in the observed filtration. For a fixed read g with suitable second moments,

    d(πg) = Σⱼ Covπ(g,hⱼ) dIⱼ,          dπ = Σⱼ νⱼ dIⱼ.

Indeed the unnormalized likelihood has differential dL = L Σⱼ hⱼ dYⱼ. Apply the quotient rule to π₀(gL)/π₀L. For a smooth critic the belief part of the generator is

    Jₐ = ½ Σⱼ D²π U[νⱼ,νⱼ].                                                    (1)

Cylindrical critics suffice for this calculation. An extension requires the corresponding differentiability and integrability. If the public place X has innovation terms Σⱼ sⱼ dIⱼ, add Σⱼ D²ₓπ U[sⱼ,νⱼ] alongside the ordinary place drift and curvature. Include all informative public observations in the filter.

For any fixed vector feature φ(w), possibly the weights themselves, put

    m = πφ,                            P = π[(φ−m)(φ−m)ᵀ],
    bⱼ = Covπ(φ,hⱼ),                  Cⱼ = Covπ((φ−m)(φ−m)ᵀ,hⱼ).

Differentiating P = π(φφᵀ)−mmᵀ gives

    dm = Σⱼ bⱼ dIⱼ,                    dP = Σⱼ Cⱼ dIⱼ − Σⱼ bⱼ bⱼᵀ dt.

If U really factors through m,P, the belief generator is exactly

    Σⱼ { ⟨½Uₘₘ−U_P, bⱼ bⱼᵀ⟩ + UₘP[bⱼ,Cⱼ] + ½ U_PP[Cⱼ,Cⱼ] }.                (2)

Pairings use the Frobenius convention. Just the first term suffices when Cⱼ vanishes, as for affine measurements of jointly Gaussian features. Gaussian weights alone do not imply this. Take W standard normal, φ=W and h=W²−1. A later decision d earns d(W²−1)−d²/2. Its optimized value is U=½(m²+P−1)². At this prior b=0, C=2 and the last term gives the entire rate 2.

Using raw expectation coordinates πφ and π(φφᵀ) removes the drift. The negative U_P in (2) comes from transforming a raw moment to a covariance. Choosing coordinates does not establish moment closure of the value or filter.

## A regular decision reduces the read further

Suppose d₀ attains U at an isolated stable interior optimum of a smooth family. Put

    g(w) = ∂d r(w,d₀),            πg = 0,             H = −π ∂²dd r(w,d₀) > 0.

Assume differentiation under the expectation and a smooth optimal branch. Perturb π in a zero-mass direction ν. Differentiating the optimality condition gives d′[ν] = H⁻¹ νg. Differentiating the envelope derivative νr(w,d₀) gives

    D²π U[ν,η] = (νg)ᵀ H⁻¹ (ηg),
    Jₐ = ½ Σⱼ ‖H^(−1/2) Covπ(g,hₐⱼ)‖².                                      (3)

The covariance that matters is with gradients of later decision pay. Those gradients can be highly nonlinear in w. No derivative in weight space is needed. For a change in a affecting only the measurement, the actor's derivative is

    ∂ₐ Jₐ = Σⱼ Covπ(g,hₐⱼ)ᵀ H⁻¹ Covπ(g,∂ₐ hₐⱼ).

This assumes a differentiable action direction. Physical effects of a have their own derivatives. A small parametrization of the continuation optimum is a substantive assumption. For a restricted actor family these equations price the restricted optimum.

## The exact finite-shot read

At fixed place let Y be the answer, πʸ its conditional law of w and d₀ any prior optimizer. By the tower property

    E U(πʸ) − U(π) = E [ U(πʸ) − πʸr(w,d₀) ].                               (4)

The bracket is the conditional regret of keeping the old decision. It is nonnegative for every answer, applies at ties and permits singular posteriors. It is the convex remainder about the supporting functional r(w,d₀). If the same move changes place, use any baseline decision d₀(X⁺), replace the prior baseline by E r(X⁺,w,d₀(X⁺)) and evaluate the conditional optimum at X⁺. This retains the dependence of physical motion and information.

For unconstrained Euclidean decisions assume each conditional expected pay has negative Hessian between l I and L I globally, with 0 < l ≤ L. Write G(Y)=E[g(w)|Y]. Taylor's two quadratic bounds at d₀ and maximization of those quadratics give the sharp sandwich

    E‖G(Y)‖²/(2L) ≤ E U(πʸ) − U(π) ≤ E‖G(Y)‖²/(2l).                         (5)

Both constants are attained by quadratics. If the pay is quadratic in d with negative Hessian H(w), the exact gain is

    ½ E [ G(Y)ᵀ E[H(w)|Y]⁻¹ G(Y) ],                                       (6)

assuming invertibility and finite gain. At a constraint or an optimum switch, use (4) unless appropriate feasible bounds are established.

For common H put q=H^(−1/2)g. For any centered, whitened finite vector Z of functions of Y, orthogonal projection gives

    2 gain = ‖E[q Zᵀ]‖²_F + E‖E[q|Y] − E[q Zᵀ] Z‖².                        (7)

This prices exactly what a proposed summary misses. Linear response covariance is sufficient precisely when the conditional gradient is affine in the reading. For a binary event of probability p in (0,1), its centered indicator spans all centered functions of the answer. Hence

    2 gain = ‖Covπ(q,1_event)‖² / [p(1−p)].

## Which projections are minimal

On centered square-integrable functions of w define the symmetric form K(f,g)=D²πU[πf,πg]. For a weak shot put Aₐ=Σⱼ fₐⱼ ⊗ fₐⱼ, with (u ⊗ u)v = u π(uv). The rate is ½ tr(K Aₐ). One may restrict to the finite span under consideration. Under (3), K=Σᵢ qᵢ ⊗ qᵢ has rank at most the number of decision coordinates.

For a finite shot with common quadratic curvature the same pairing gives its exact gain upon replacing Aₐ by

    Aₐ = Cₐ* Cₐ,                       Cₐ v = E[v(w)|Yₐ].

This Aₐ is a positive contraction. For deterministic Yₐ it is orthogonal projection onto all centered functions of that reading, by the tower property. The finite rank of K makes the trace unambiguous even for an infinite-rank projection.

For a fixed family of shots the following are exact equivalence criteria for this part of value.

* Absolute rates or gains agree precisely when the curvature forms agree against the span of the Aₐ.
* Pairwise action advantages agree precisely when they agree against the span of Aₐ−A₀ for one reference A₀.
* Local actor derivatives agree precisely when they agree against the action derivatives of Aₐ wherever those pairings are differentiable.

This follows by subtraction and linearity. In finite dimensions the projection of K onto the indicated span is the smallest linear read preserving all those numbers for arbitrary forms. Positivity alone does not repair a missing component since a large common identity can be added to two symmetric forms. This statement concerns the specified outputs. It supplies neither the absolute critic level U nor a recursive posterior update. Comparing different priors also requires the shot operators and baseline physical pay under each prior.

## Rare effects and actor derivatives

A marked event channel with conditional rates λᵧ(w) has rate λ̄ᵧ=πλᵧ and posterior πᵧ=λᵧπ/λ̄ᵧ on observing mark y. Ignore zero-rate marks. Between events the absence of a mark moves the law by −Σᵧ λ̄ᵧ(πᵧ−π) dt. Its exact belief generator is

    Σᵧ λ̄ᵧ [U(πᵧ) − U(π) − DπU[πᵧ−π]].                                      (8)

The no-event term follows by normalizing the likelihood 1−Σᵧλᵧ(w)dt. Assume differentiability along that drift and finite rates. Even if the event is rare, its posterior displacement can be large. In a discrete deterministic body (4) already gives the exact counterpart without adding any channel noise.

For example let a hidden sign be negative with probability p<1/2 and the final payoff be its product with a chosen sign. U is the absolute posterior mean, locally affine at the prior. A perfect reading is worth 2p. At an exact tie a weak Gaussian observation of the sign over time dt instead yields gain asymptotic to √(2 dt/π_math), where π_math is the circle constant. Indeed the posterior mean is tanh(Y) for signal Y equal to sign times dt plus standard deviation √dt Gaussian noise. A smooth finite generator fails at that tie.

For a differentiable deterministic reading Y=hₐ(w) and smooth optimal decoder dₐ(y), differentiate E r(w,dₐ(hₐ(w))). Conditional stationarity removes the derivative of dₐ at fixed y. With no direct effect of a on r the remaining derivative is

    E [ ∂d r(w,dₐ(Y))ᵀ Dᵧdₐ(Y) ∂ₐhₐ(w) ].

This needs the stated smoothness and interchange of derivatives and integrals. For Y=1{W≤a} with continuous marginal density p_W and regular conditional pay at the boundary, the envelope applied to the two moving integrals instead gives

    p_W(a) E [ r(w,d₁) − r(w,d₀) | W=a ],

where d₁,d₀ are the two branch optimizers. At ties use the appropriate one-sided envelope. The pathwise derivative of the indicator vanishes almost surely and loses this entire boundary effect.

## Any finite list of weight moments can miss the entire shot

Fix arbitrary K≥2. Let W,V have standard normal marginals, let ϕ denote the normal density and let I be an open interval of arbitrarily small positive normal probability. For a nonzero smooth bump ψ supported strictly inside I take

    T(w) = c ψ^(K+1)(w)/ϕ(w),              0 < ‖T‖∞ ≤ 1,

where ψ^(K+1) denotes the derivative of order K+1. Integration by parts gives E[WʲT(W)]=0 through j=K. Compare the independent density to the smooth positive joint density

    ϕ(w) ϕ(v) [1 + η T(w) sin(v)],          0 < η < 1.

The marginals and all joint polynomial moments whose W degree is at most K agree. The body, shot and reward are identical. An exact shot reads W and a later decision earns dV−d²/2. Both priors have the same U, m, P, gradient covariance with W and reading distribution. Yet

    E[V|W] = η exp(−1/2) T(W)

under the second law by Gaussian integration by parts, versus zero under independence. The shot gains are η² E[T²]/(2 exp(1)) and zero. Any ordinary physical cost strictly between reverses the preferred act. The difference is supported on the rare interval. For bounded effect its expectation is at most a constant times the mass of that interval.

If Y=√s W+Z with independent standard normal Z, let tⱼ be the normalized Hermite coefficients of T under the normal W law. Under the second law the gain is

    η²/(2 exp(1)) Σ_{j>K} [s/(1+s)]ʲ tⱼ².

For normalized Y the correlation with W is √(s/(1+s)). Conditioning the generating function exp(tW−t²/2) on normalized Y multiplies its coefficient of order j by that correlation to power j. Orthogonality proves the formula. Any prescribed finite number of initial derivatives can vanish while the exact reading retains positive value. This example uses ordinary continuous fixed weights and a smooth density throughout.

These identities specify what information a read must preserve. They do not supply an exact prior from one deterministic life or establish finite posterior closure for arbitrary nonlinear networks.
