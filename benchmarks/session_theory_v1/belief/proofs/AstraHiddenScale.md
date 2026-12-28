# What a rare shared weight scale is worth

**Result by hand.** A completely linear, fixed, noiseless body has a useful first act, even though the act does not change either future linear coefficient’s mean. It can tell the agent how much its next reading would buy. This uses a scale with positive probability above the threshold 1. A Gaussian matching the entire mean and covariance of the weights assigns this opportunity zero value. For a bounded scale prior with mean below 1 and positive mass above 1 the true gain before charging for the act is positive but smaller than every power of the act size. A second result explains how the tail at birth can change this conclusion. This is an analytic example for understanding an objective. The ordering and input directions of this example are properties of its body.

## 1. Which dependence the prior supplies

For one ordinary weight vector w conditional on S use N(0,S I). S is a positive unknown squared scale. For the unit f(z)=tanh(wᵀz), bias included in z, the exact response y gives the linear reading wᵀz=atanh y. The same calculation works for a linear unit. Conditional on previous exact rows write m for the minimum norm extension and P for the orthogonal projector onto the remaining null space. Initially m=0, P=I. For a fresh direction with Pz nonzero put

    d=Pz/‖Pz‖,    e=(atanh y−mᵀz)/‖Pz‖.
    m_new=m+ed,   P_new=P−ddᵀ.
    π_new(dS) ∝ π(dS) S^(−1/2) exp(−e²/(2S)).

A consistent repeated direction carries no update. This is conditional orthogonal Gaussian decomposition, valid also for adaptively chosen z given previous responses. With an inverse-gamma density proportional to S^(−A−1) exp(−B/S), update A by 1/2 and B by e²/2. The weight covariance follows directly for a full history or sufficient summary and a finite conditional scale mean

    Cov(w | retained history) = E[S | retained history] P.

At a previously read z the directional derivative has conditional mean sech²(mᵀz) lᵀm and variance sech⁴(mᵀz) ‖Pl‖² E[S | history]. This is a spatially varying, answer-dependent confidence from one set of weights. Large unexplained weight coordinates raise the expected energy in unseen coordinates. For a fixed seen subspace, independent scales for seen and unseen coordinates would give identical data on the seen subspace and a different answer. The assumption doing work is a shared scale. A one-body likelihood cannot decide every such assumption.

The unit-level inverse above is special. For a hidden unit inside a sum, the learner sees only the sum, not the individual preactivations. The corresponding finite-network statement, including rare derivative tails and an identifiability condition, is in AstraRareWeights.md. A repeated visit to the same unit is not a new draw of its scale from the population.

## 2. A strictly valuable measurement of scale alone

Draw G standard normal and an independent S>0 with 0<μ=E S<1. Conditional on S, draw X,P,Q independently from N(0,S), independent of G. These four scalar weights are fixed for the entire life. P in this example is a scalar weight unrelated to the projector above. The linear body returns

    first     Y=G+tX,       charge t²,       |t|≤1
    next      Z=P+uQ,       charge u²
    last      Q,            pay 2vQ−v²,      v chosen before Q is revealed.

Let H>0 multiply both the next charge and the last pay. For integer H this is equivalent to the final setting fixing the subsequent net pay for H uses. There is no additional payment for evidence. The two stages of a calculation below refer to successive places of this specific body. They prescribe no training procedure. The initial theorem takes u,v real. An act box is considered in Section 5.

Every conditional mean of P,Q stays zero after the first act. But put M=E[S | Y,t]. Given S, E[Q|Z,u,S]=uZ/(1+u²), independent of S. Thus the same formula is the final optimal act even after conditioning on the earlier Y and integrating out S. Its expected value less the preceding charge, maximized before seeing Z, is

    F(M) = max_u { M u²/(1+u²) − u² } = (√M−1)₊²,
    u² = (√M−1)₊.

Consequently the first controlled value over habit is

    −t² + H B(t),   B(t)= E F(E[S | G+tX]).

The value depends on what the first read will induce the agent to ask next. Under the Gaussian law matching the full weight mean and covariance the random vector (P,Q) is independent of (G,X), so M=μ, B(t)=0. If instead the scale has positive probability above 1, then B(t)>0 for every t≠0. For bounded S this follows from the monotone likelihood ratio in Y² established below. For unbounded S it also follows by comparison of any bounded low range with a higher interval of positive mass. Exact knowledge of the covariance of the weights at birth cannot suffice.

Even the marginal law of the whole first response function t↦G+tX, and separately the whole marginal law of (P,Q), may be held unchanged. Give X and (P,Q) independent copies of the same scale. Then the two marginal laws match and the first measurement has zero value, while a common scale gives positive value. It is the dependence between the two sets of measurements that matters. No fit to the first set alone can settle it.

## 3. A flat start of every finite order

Suppose S is bounded above, μ<1 and Pr(S>1)>0. Let x=t² and z=xY². For conditional moments of S at Y use weights

    L(x,z,S)=(1+xS)^(−1/2) exp{z S/[2(1+xS)]}.
    A(x,z)=E L,      M(x,z)=E[SL]/A.

For each x≥0 the derivative M_z equals half the tilted covariance of S with S/(1+xS), strictly positive. For x sufficiently small the threshold M(x,z)=1 is a unique smooth root z(x), with z₀=z(0)>0 specified by

    E[(S−1) exp(z₀ S/2)] = 0.

Existence follows from μ<1 at zero and positive mass bounded away above 1. Write a=M_z(0,z₀)>0 and λ=z'(0). Then

    B(t) ∼ C |t|⁵ exp(−z₀/(2t²)),
    C = 4 a² A(0,z₀) exp(−λ/2) / √(2π z₀).                         (1)

Indeed the density of z is exp(−z/(2x)) A(x,z)/√(2πxz). The part contributing to B is z>z(x). Substitute z=z(x)+xw. Pointwise, F(M(x,z(x)+xw))/x² tends to a²w²/4. The derivative M_z is uniformly bounded by a constant depending only on the scale bound. Also A(x,z(x)+xw)≤C₀ exp(xw sup S/2) and z(x) stays bounded away from zero. After extracting x^(5/2)exp(−z(x)/(2x)), a constant times w²exp(−w/4) dominates for small x. Integration uses ∫₀^∞ w²exp(−w/2) dw=16, proving (1). In particular the entire finite power expansion is zero. For derivatives, the same substitution factors B into the displayed power and exponential times a function smooth from the right in x near zero. Differentiation under the integral is justified at each finite order by a polynomial in w times exp(−w/4), using the bounded-scale likelihood and its log derivatives, and writing M−1 as xw times an averaged derivative.

For a global comparison restricted to |t|≤R the critical number of uses is

    H_R = inf_{0<|t|≤R} t²/B(t)
        ∼ C^(−1) R^(−3) exp(z₀/(2R²))       as R↓0.

The last step uses the uniform relative asymptotic on the shrinking interval and the monotonicity there of t^(−3) exp(z₀/(2t²)) for t>0. At any finite H, zero is a strict local maximum of the full objective. For H>H₁ a nonzero global departure is strictly better. Recomputing a restricted greedy comparison at the same zero input cannot expand its own radius if it never leaves. This statement concerns a comparison procedure. A real actuator whose speed is limited belongs in the state and leads to a different Bellman problem.

## 4. How a heavy weight tail changes the answer

Suppose instead Pr(S>s)∼c s^(−a) with a>1. Put d=a−1, L=log(1/|t|), w=2√(d L). With Z₀ a standard normal,

    B(t) ∼ [a c/d] E|Z₀|^(2d) [t²/(4d L)]^d.                         (2)

This does not require an inverse-gamma density. Here is a short proof. Use φ_v for the centered Gaussian density of variance v. Put p(y)=E φ_{1+t²S}(y), N(y)=E[S φ_{1+t²S}(y)]. Then B is the integral of (√N−√p)₊². Divide both densities into small and large scales at U=1/(t² L²). This division is only for proving the asymptotic.

On |y|≤Aw for each fixed A, the density ratio φ_{1+t²S}(y)/φ_1(y)=1+o(1) uniformly for S≤U. Thus N_small≤p_small there for small t. On |y|≤(1−ε)w, the additional N_large/φ_1 is at most E[S 1{S>U}] exp((1−ε)²w²/2)=o(1). So the integrand vanishes there. Outside 2w the integral of N_small is negligible relative to (t²/w²)^d, by the Gaussian tail. Consequently B is at most the mass of N_large outside (1−ε)w plus a negligible error, using (√N−√p)₊²≤(N−p)₊.

For every fixed A>0 the mass of N_large outside Aw is asymptotic to

    (a c/d) E|Z₀|^(2d) [t²/(Aw)²]^d.

To see this, condition on Z₀ in √(1+t²S)Z₀. The weighted tail of S above s is asymptotic to (a c/d)s^(−d), by integration of its tail. Its argument is max(U,[(Aw/Z₀)²−1]/t²). On |Z₀|≤Aw/√2, after scaling by (Aw/abs(t))^(2d) the integrand is bounded by a constant times |Z₀|^(2d). The complement is bounded using the weighted tail at U, times a Gaussian tail, which after the same scaling tends to zero. This proves the mass claim.

Outside (1+ε)w the integral of p is negligible compared with the mass of N_large there. For p_small use the Gaussian tail, and for p_large use p_large≤N_large/U. Integrating N−2√(Np) on that region and using Cauchy–Schwarz gives the matching lower bound. Let ε decrease to zero. This proves (2).

When 1<a<2 even a small departure is beneficial for every H>0. At a≥2 a finite life still has a strict local optimum at zero. The distribution of observed weight scales, and not just the second moment of the original weights, determines this distinction.

## 5. Physical limits and scope

Bounding |u|≤U₀ for a fixed U₀>0 leaves (1) unchanged since the active u tends to zero near M=1. In (2) it multiplies the leading constant by U₀²/(1+U₀²). Indeed the conditional optimized value at large M is that multiple of M plus a bounded term, and at M≤1 it vanishes. The same integral bounds then apply. Bounding |v| as well changes the weight of extreme Q. See AstraRareBound.md for that separate argument. Neither (1) nor (2) is a theorem asserting that a particular tail occurs in a locomotion task.

For bounded latent returns there is a broad obstruction. If the continuation only depends on S, any fixed decision rule has bounded conditional mean payoff l(S). The observation posterior is a probability measure B_Y. With a continuation value smooth enough to satisfy

    0 ≤ U(B_Y)−U(B)−DU(B)[B_Y−B] ≤ C‖B_Y−B‖_TV²,

where TV is half the absolute mass difference, its expected gain is o(t²) for every scale law with finite first moment. Indeed the expected relative entropy of the posterior from the prior equals the information in Y about S. It is at most the expected relative entropy of N(0,1+t²S) from N(0,1), since using the true predictive mixture only lowers that expectation. That upper bound is E[t²S−log(1+t²S)]/2=o(t²) by dominated convergence. The elementary Pinsker bound on TV² finishes the argument. A corner in U needs separate treatment. Unbounded linear-quadratic returns do not satisfy the displayed TV bound globally.

## 6. What the critic has to remember

For this example F uses only the posterior mean of S after Y. Pricing Y before it arrives requires more. The exact map is B(t) above, and the conditional posterior weights are determined by L. No occurrence count or separate novelty reward appears. A terminal value that never uses the second measurement gives Y zero worth despite the same posterior update. For a general fixed-weight law the exact minimal contrast and the extra covariance terms in a continuous observation limit are derived in AstraWeightRead.md.
