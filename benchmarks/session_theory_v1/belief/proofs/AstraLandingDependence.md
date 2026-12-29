# When a landing changes the belief about its own worth

This note isolates the dependence term in [the one-step gap identity](AstraGapsAtLandings.md). Hold one query and one continuation fixed. Condition on the current history **and the issued command** before observing a row O. Write Y for its landing. It may be only one part of O. The physical law given the current information is shared between this row and future pay. All expectations below use this law. V^θ(y) must have a common definition across the body–landing pairs entering V̄(y), including pairs that the supplied command cannot produce in that body. Without this premise only the joint value E V^θ(Y) is intrinsic. The attribution to a fixed-place mean and a dependence term then depends on how the value was extended.

## One command

Write V^θ(y) for the value in body θ evaluated at y with the specified continuation, and V̄(y)=E V^θ(y) for the current forecast at a fixed y. The exact departure from scoring the mean landing with the current mean is

    E V^θ(Y) − V̄(E Y)
       = E[V̄(Y)−V̄(E Y)] + Γ,
    Γ  = E[V^θ(Y)−V̄(Y)].                                                       (1)

The first term concerns the shape of a known mean function. For a Hessian of operator norm at most L along the relevant segments it is bounded in absolute value by L tr(Cov Y)/2. Without such a bound a modulus of continuity on those pairs suffices. A mean landing that is not itself a possible state requires a specified extension of the critic.

Suppose the whole uncertain continuation has the form V^θ(y)=v₀(y)+u(y)′Z_θ with fixed coordinates after conditioning on the history and command. Include any other row inputs to this continuation in y. Let

    m=E Z,   C=Cov Z,   m⁺=E[Z|O],   C⁺=Cov(Z|O),
    U=Cov[u(Y)],       R=Cov(m⁺)=C−E C⁺.

Finite second moments suffice. Because Y is observed, conditioning on O gives

    Γ = E[(u(Y)−E u(Y))′(m⁺−m)],
    |Γ| ≤ tr[(U^(1/2) R U^(1/2))^(1/2)].                                      (2)

To see the bound, write the cross covariance as U^(1/2) T R^(1/2). The operator norm of T is at most one by scalar Cauchy applied to the two whitened vectors on their supports. Null directions have zero cross covariance. The trace of the cross block is at most the sum of singular values of R^(1/2) U^(1/2). This proves (2) in singular cases too. The bound is sharp given the two marginal covariance matrices alone. A joint Gaussian with the whitened coordinates aligned by their singular vectors attains it. For example the row may reveal both vectors and Z can include an independent unrevealed part of covariance C−R.

For a sharper version replace R by R_u=Cov(E[Z|u(Y)]). The signed term is unchanged by conditioning on u(Y), and R_u≤R in positive semidefinite order by conditional total variance. This also preserves the upper bounds for actual sequential writes below.

Thus the amount resolved about *directions where this landing changes the read* matters. Uncertainty that the row cannot remove contributes zero. A constant u also gives zero, however much is learned. An exactly known deterministic row repeated in the same situation has both R=0 and U=0. For a random command integrate this conditional analysis over the supplied command law. The variation of a private command coin should not be counted as learning the body.

For a two-sign example, let Y=εθ, Z=θ/ε with θ=±1 equally likely, and u(y)=y. Then U=ε², R=1/ε² and Γ=1 despite a constant zero current mean V̄. Reversing the sign of Z changes Γ to −1 with the same U and R. A small landing error and separate variances do not, without a tie, tell the sign.

**Closed form for an affine read.** If u(Y)=b+F Y, then Γ=tr(F Cov(Y,Z)) for any joint law with the stated moments. Under a joint Gaussian observation of Y alone,

    R=Cov(Z,Y) Cov(Y)⁺ Cov(Y,Z).

The superscript ⁺ on a matrix here denotes the Moore–Penrose inverse. With further observations replace Y by the full observed vector in this formula for R. If the value read uses Y alone, the signed Γ still involves only Cov(Y,Z). Locally, if u has Jacobian F at E Y and its linear remainder has norm at most L_u ‖Y−E Y‖²/2, then

    |Γ−tr(F Cov(Y,Z))| ≤ (L_u/2) √(E‖Y−E Y‖⁴ · tr R).                        (3)

This follows by multiplying the remainder by m⁺−m and using Cauchy. No such remainder at a contact follows just from a derivative on one side.

## A sequence of real writes

Suppose a common vector Z suffices for the representations being compared along the actual tape. Its prior covariance is C₀. At each row the read u_i and the question about the future can change predictably. All calculations are conditional through the command before the new response. Put

    v_i=tr(C₀ U_i),       r_i=tr(C₀⁺ R_i).

Every direction in ker C₀ has unchanged posterior mean. Apply Cauchy in that fixed metric in (2). It gives Γ_i²≤v_i r_i. Conditional total variance and telescoping now give, up to any bounded stopping time at completed rows,

    E Σ_{v_i>0} Γ_i²/v_i
      ≤ tr[C₀⁺ (C₀−E C_end)] ≤ rank C₀,                                      (4)
    E Σ_i |Γ_i| ≤ √( E Σ_i v_i · tr[C₀⁺ (C₀−E C_end)] ).

Terms with zero v_i vanish. This is a prior-average calibration bound. An empirical covariance that shrinks without actually learning the relevant directions need not satisfy the reasoning. The result needs a joint prior on continuing pay, not merely a low-dimensional representation of the landing.

A direct signed read on a genuine row is (u_i(Y_i)−a_i)′(m_{i+1}−m_i), with any predictable vector a_i. Its conditional mean is Γ_i. Taking a_i=E_i u_i(Y_i) exposes the covariance above. One must preserve the same question across the two reads. A change in the policy or the target itself is an additional term. Observing the net revise its own forecast does not by itself establish posterior calibration.

**Why this does not charge the missing commands on old spells.** Evaluating n old situations with today's same posterior is a set of unanswered counterfactual questions. The proposed rows need not have been lived. They cannot all debit R_i from one sequential posterior. The same unobserved sign example can occur at every old place, with the old act always landing at zero. Each of n hypothetical departures has Γ=1. Actually issuing the first revealing command settles the sign and every succeeding identical command has Γ=0. This distinction is essential before using (4) to reject a large sum of old command gaps.

For a supplied family of alternative one-turn reads at one posterior there is instead a single common cross term. With the same Z and simultaneous random variables Y_i from that one law, linearity gives

    Σ_i Γ_i = E[(Σ_i (u_i(Y_i)−E u_i(Y_i)))′(Z−m)].

Use (2) with U equal to the covariance of the aggregate read, and R replaced conservatively by C. Opposite movements can cancel, while perfectly aligned movements can add linearly. No discount, time cut or number of independent rows can be inferred from this expression without additional information.

[Finite checks](AstraLandingDependenceChecks.mjs)
