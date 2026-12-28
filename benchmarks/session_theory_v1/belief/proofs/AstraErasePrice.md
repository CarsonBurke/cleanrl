> Independent review: holds, Theorem 3 included. Class: one fixed finite-dimensional body, seen through known noiseless linear displays; motion known and independent of it; a free compensator whose squared error is then displayed. Theorem 2 also needs motion and forgetting to depend on geometry only.
> The code must report the mean and covariance given everything the actor or eraser can still read, including why a row was kept. Quoting a covariance that ignores the selection breaks the bound badly. Each price already covers the whole remaining life, and computing it needs the full-memory optimum.

# What can a learner erase?

**Class of the main bound.** One fixed standard Gaussian parameter θ in finite dimension. At (place x, life left n), a continuous command (a,b) moves the public place by x′=F(x,a), displays the exact vector H(x,a)θ and earns

    r(x,a) − ‖b−L(x,a)θ‖².

The displayed vector determines Lθ. The compensator b is unrestricted and affects neither motion nor information. The plant, the maps and the prior are assumptions. There is no stipulated action schedule, artificial noise, or bonus. Theorem 2 bounds excess over the true optimum by the **sum of the eigenvalues discarded at actual writes**. It requires a deterministic choice among minimizing motions and a geometry-only retention rule. Sections 1 and 5 also work outside this class. AstraMeanErasure.md and AstraSteerCost.md cover motion that depends on θ.

**Status.** By hand except where indicated. AstraErase.lean verifies the finite mixture gap, its equality cases and telescoping algebra. AstraKeepValue.lean verifies the linear reading and write equivalence, rank necessity, realization and squared norms. AstraEraseFlow.lean verifies the accounting and scalar energy bounds. The Gaussian conditioning, statistical and control statements require the arguments here.

## 1. One exact account for all memories

Here the body may be arbitrary and may include a fixed random environment. Assume the public place, time and latent body (including any needed hidden state) determine all future response laws. The new memory is a garbling of the full pre-erasure record using conditionally independent coins. Use the same physical observation and time in every belief being compared. An informed rival is told the body. At posterior b, define g(x,b,a) as the conditional mean of the informed optimal value minus the informed optimal action value. Denote by D the least expected total future loss against this rival for an agent allowed full memory from now on. Fix an observation interface. Assume integrable quantities, disintegrations and measurable decisions. In particular standard Borel models with the needed selectors suffice. The proof also holds with infima and approximate minimizers.

For any fixed continuation strategy its expected regret is linear in the initial law of the body. The strategy may branch on future observations. The set of admissible continuation strategies at the same physical state is common to all beliefs. D is their infimum, hence concave in the **probability law**. Also

    D(z)=min_a [g(z,a)+E D(y)],       z=(x,b,n),

where y is the next belief state before any loss of memory. The immediate g is linear in b. These facts follow by subtracting return from that of the informed rival and using the tower property.

At each actual turn let z_t contain the physical state, remaining time and the law conditional on the currently available memory. Use a policy that sees only these data and other retained variables, plus independent coins. Let y_t be the belief conditional on the old code, the act and the observation, just before compressing. Include every new channel that can contain evidence. Let z_{t+1} be the conditional law given what remains. The code can contain additional coordinates, all included in this conditioning. A write may use private randomization that carries no unrecorded information about the body.

    A_t = g(z_t,a_t)+E[D(y_t)|code_t,a_t]−D(z_t),
    J_t = D(z_{t+1})−D(y_t).

**Theorem 1.** With no initial erasure and terminal D=0,

    E[life loss] − D(z₀) = Σ_t E A_t + Σ_t E J_t.                         (1)

Each E A_t is nonnegative. Each E[J_t | new code] is nonnegative. The identity follows by summing and canceling all successive D terms. For the sign, the post-compression law is the conditional average of the finer laws. Apply concavity. With initial erasure add its term. If the initial physical observation is random, average its D too.

Let π be any optimal continuation at the coarse law. Conditional on the new code the second term is exactly the mean regret of imposing π on the finer laws relative to their own best continuations. This follows by linearity of π's cost. Thus a zero-price merge is equivalent to a common optimal continuation almost surely, assuming attainment. Agreeing on the current act alone is insufficient. An agent that chooses the true full-memory optimal act at every retained law pays precisely its succession of erasure gaps. Future re-optimization is already included.

The actual conditional laws in (1) matter. The population that retained a row, the chosen action and the public place can disclose something about a discarded answer. Pretending a selected record is an independently subsampled design can introduce more error. If the compressed belief is only an estimate of the actual conditional law, the difference must be accounted for. Erasing an individual fact need not increase the apparent worth of an untried act.

### Smallest useful warning

One fixed body contains independent centered Gaussian T,Z,W of variances 1,3,1. It previously displayed Z. From a common place choose a real a, incur cost a²/4 and see Y=aT+Z+W. Then guess T for squared loss. Retaining Z gives expected improvement over no movement a²/(1+a²)−a²/4, maximized at |a|=1 with gain 1/4. Honest deletion of Z gives a²/(4+a²)−a²/4, uniquely maximized at zero. These follow by completing the square in the last guess. Every fixed linear predictive variance weakly increases under the deletion. The variance of T stays fixed. The missing fact is the key to interpreting the new one. AstraMonotoneRead.md gives a stationary version and sharp conditions for simultaneous protection of every read.

## 2. The exact covariance value in the class above

Return to the Gaussian class. Write m,P for conditional mean and covariance and y=Hθ for an actual display. With † the Moore–Penrose inverse, the exact noiseless update is

    K=P Hᵀ(H P Hᵀ)†,    E=I−K H,    m′=E m+K y,    P′=B_H(P)=E P Eᵀ.

This is orthogonal projection of a Gaussian onto its displayed coordinates, including redundant rows. The formula updates only on the support of the display. In particular for every fixed matrix G,

    (I−GH)P(I−GH)ᵀ = B_H(P)+(G−K) H P Hᵀ(G−K)ᵀ.                       (2)

Expand the right side and use P Hᵀ=K H P Hᵀ. The last equality follows because vᵀH P Hᵀv=0 implies P Hᵀv=0. Hence B_H(P) is increasing in Loewner order and matrix concave. For the latter, substitute in (2) the gain optimal at a mixture and use it as a feasible gain at each component.

Let W_n be the optimal informed base return from x. It is independent of θ since an informed compensator cancels all prediction losses. Put c_n(x,a)=W_n(x)−r(x,a)−W_{n−1}(x′)≥0. At every history the minimizing b is Lm, with loss tr(LᵀL P). This is exact because the display already contains the truth needed to score b. By backward induction, the remaining value after the next read depends only on its geometry and public place. Thus

    D_n(x,P)=min_a [c_n(x,a)+tr(LᵀL P)+D_{n−1}(x′,B_H(P))].              (3)

The informed base value can equivalently be eliminated by reading the negative learner return and including −r instead of c. Only a common place-dependent offset changes. No extra objective enters. The scalar in (3) is independent of m although the issued b requires m.

Work on all PSD P, the same physical class with arbitrary Gaussian starting covariance. Monotonicity and concavity of B_H and induction give an increasing concave D in P. Taking the infimum preserves concavity. For a minimizing act take any upper supporting matrix Λ′ of the next value at P′ obtained below, and set

    Λ_n(x,P)=LᵀL+EᵀΛ′E,               Λ₀=0.                             (4)

For any PSD P̃ use the same motion, the upper support at P′ and the gain feasible in (2) to obtain

    D_n(x,P̃) ≤ D_n(x,P) + tr[Λ_n(x,P)(P̃−P)].                            (5)

This proves (4)–(5) by induction. It does not require differentiability or an invertible P. At ties several supports can work. On an interior differentiable part with equality on all directions, Λ is the gradient. At the PSD boundary an upper support need not be unique, even for a smooth extension. The displayed recursion is one specific valid choice.

If a selected action is approximate, the proof adds its Bellman gap to (5) as well as future support slacks. Simply inserting an arbitrary actor into (4) does not produce a support at the optimum. The recurrence is along the selected motion. Its right side is a possible regression target on real rows. The proof gives no guarantee that one path identifies it at all inputs.

## 3. An online compression with a price against the optimum

Assume whitened initial covariance I, exact linear observations and a deterministic motion selector in (3) depending only on x,P and time. All design choices depend exclusively on these geometries. Issue b=Lm. After a write, only the geometry and retained answer coordinates or their functions survive. In particular an old b, reward or optimizer state must not persist as a separate channel about the discarded answers. Known independent place or tie-breaking coins can be included if the same assumptions hold conditionally. Represent S by orthonormal columns spanning the already stored measurement equations, and store the corresponding exact answer coordinates. P=I−Π_S, m=Π_S θ for centered prior. The memory capacity k counts scalar equations, including their designs and answers. It does not restrict each scalar to finitely many bits.

When a new row arrives, append its part independent of the current span. Orthogonalize and transform the observed answers by the same linear operations. Let S now denote the enlarged span and P′=I−Π_S. Assume minimizing selectors exist also along the full-memory continuation. At this point evaluate the support (4) of the remaining life at x′,P′. Retain the first min(k,dim S) leading eigenvectors of the compression of Λ′ to S and their answer coordinates by linear combination. Write U for the subspace of S discarded, including any omitted zero-price directions. All kept equations are true. The new P is P′+Π_U. The choice is a function of geometry only, so the discarded coordinates remain standard independent Gaussians conditional on those retained. The actual posterior at the next decision has exactly this covariance. For this induction it matters that the place motion ignores b and the compression does not inspect the forgotten answers.

**Theorem 2.** For this controller the excess expected loss over the full optimal agent is bounded by

    Σ_{actual writes} Σ_{j>k} λ_j(Λ′ restricted to S),                  (6)

where eigenvalues are in decreasing order. Average the right side if the geometry is random. In fact (1) has A_t=0, and at each write the exact term is D(x′,P′+Π_U)−D(x′,P′). By (5) this lies in [0,tr(Λ′ Π_U)]. In an eigenbasis each retained diagonal weight lies in [0,1] and they sum to k when k is filled. Maximizing the retained trace therefore keeps the top k. This minimizes the upper bound for the current write. It need not minimize the true future cost of a fixed-capacity computer. A zero discarded tail at each write suffices for full optimality. It is not necessary in general.

A read that helps only by decoding another can have large price. In the T,Z,W example, represent Z=√3 z for a white coordinate z. At |a|=1 with z known the future mean gain for T is (1/2) up to sign. The old z error enters the measurement as √3 times its error and so contributes 3/4 to the supporting price, though the last regression loss is only on T. Erasing z actually costs 1/4 after re-optimization. Dropping E from (4) would give it price zero. The example has a continuous observed control first, then a pure prediction using its result. These are time-dependent maps of the Gaussian class. In that class, use L=0 on the sensing step and include the current quadratic cost in r. Display T after the terminal guess.

If U is the complement of exactly the top k retained directions (including any zero or negative slots) selected with a symmetric fitted matrix Λhat and the true support has operator error ε on the s-dimensional S, then

    tr(Λ′ Π_U) ≤ true eigenvalue tail + 2 min(k,s−k) ε                     (7)

when 0≤k≤s. Compare the two retained-projector objectives and use that the trace norm of their difference is at most 2k, and also at most 2(s−k) by taking complements. This is pathwise for each actual geometry and holds even though the learned selector influences the sequence of geometries. The geometry-only posterior premise is separate. An answer-trained selector can violate it. Equations (1) and (9) below address that distinction.

### What can actually be carried

Factor Λ=RᵀR. Under the fixed minimizing continuation, (4) gives

    ‖R d‖²=‖L d‖²+‖R′E d‖².                                             (8)

Thus the code Rm suffices to compute both Lm and the successor code R′(Em+K y). The linear read and write exist since ker R lies in both kernels. For example choose a right inverse on range(R) and use that representative. Conversely a linear code able to give both outputs for every m and a common row value y has kernel contained in ker R. It needs rank at least rank R. The statement is about the specified input-output maps on the whole domain, not a universal lower bound when feasible m or y are restricted. A code for means alone does not carry the design or the covariance.

In an implicit kernel implementation the stored geometry is a list of linear equations. After arbitrary rotations each equation can become a dense combination of past sites. O(k²) for orthogonalization in k coordinates or a rank-one factor update does not include producing the new kernel column, finding Λ restricted to S, or a dense O(k³) eigendecomposition. For a single extra row the omitted vector is one lowest eigenvector. It can be inexpensive with additional structure, but (6) alone supplies no such structure. In p finite features a straightforward representation is O(pk) for the basis and O(k) answers. Its QR update for one row is O(pk), apart from basis rotations. In an infinite feature space, support-point approximations require a separate error argument.

## 4. Why learning one scalar is insufficient by itself

Noiseless observations reach projector covariances from a white prior. Consider a true final value P₁₁+εP₂₂ with 0<ε<1. The following smooth increasing concave extension agrees on every such covariance,

    Dhat(P)=P₁₁+ε[ψδ(P)]₂₂,         ψδ(p)=(1+δ)p/(p+δ),      δ>0.

Indeed ψδ(P)=(1+δ)[I−δ(P+δI)⁻¹] is operator increasing and concave. This follows by writing vᵀ(P+δI)⁻¹v as the supremum of 2vᵀu−uᵀ(P+δI)u. On projectors ψδ(P)=P. At P=0 its gradient weights are 1 and ε(1+δ)/δ. For δ<ε the fitted derivative preserves the wrong coordinate when one must be discarded. Loss is 1 in place of ε. The scalar is integrable, concave and perfect on all attainable values. Passive value fitting cannot identify this slope. The physical Bellman extension in (4) does fix it.

Finite readings before and after a proposed erasure avoid the extrapolation. They cost at most the sum of the two scalar fit errors. Rotating the basis can make even a mathematically attainable code unlike any the learner has met. Accuracy also requires coverage or a structural value result. Testing deletion of individually named rows can miss a cheap linear combination or misprice a subsequent rearrangement.

## 5. A finite audit and where it stops

For any fixed or changing scalar U_t and any quoted erasure p_t write, using the same version of U_t within a row,

    a_t = g_t + U_t(y_t) − U_t(z_t),
    d_t = U_t(z_{t+1}) − U_t(y_t) − p_t,
    v_t = U_{t+1}(z_{t+1}) − U_t(z_{t+1}).

Here a_t denotes a residual, not the physical action. With terminal U_N=0,

    E loss − D(z₀)
      = E [U₀(z₀)−D(z₀)+Σ_t (a_t+p_t+d_t+v_t)].                            (9)

This is cancellation of adjacent terms. It remains true with estimates that drift at every turn. The sum needs no off-life observations. If the informed comparison g is unknown, measured rewards alone do not supply it, and a substitute incurs the sum of its signed errors. One may work directly with negative rewards and optimal negative returns in (9) instead. A known initial lower bound then gives a one-sided comparison. Without an initial comparison, (9) is accounting and cannot certify against an unknown better policy.

For an increasing concave fitted value with a genuine supporting plane on the erased covariance segment and p_t its trace price, d_t≤0 in the Gaussian geometry-only class. An arbitrary nonintegrable slope has no such guarantee. For an arbitrary answer-dependent compressor the same finite audit uses the **actual** code on both sides. It cannot turn an incorrect posterior into a valid one.

## 6. General answer-dependent erasures

Let b_i be the finer posterior given the real pre-erasure information, with conditional average b given the reduced code. All prices below are conditional on that code and the same public place. With any feasible continuation π measurable at b and its body-specific loss ℓπ, linearity gives

    0 ≤ D(b)−E D(b_i) ≤ E[ b_i ℓπ − D(b_i) ].                             (10)

Equality holds for a continuation optimal at b. If π_i is optimal for b_i, the tangent upper bound in the reverse direction is

    D(b)−E D(b_i) ≤ E[(b−b_i) ℓπ_i].

It follows by testing each π_i separately at b, before taking the average. Neither formula assumes a Gaussian law or an exogenous compression. If all feasible future losses have span at most M, the latter is at most M E TV(b_i,b), with TV in [0,1]. For noiseless continuous measurements this is often vacuous. If every ℓπ has a common Lipschitz constant in a physical response metric, the corresponding expected Wasserstein bound follows by coupling. Exact comparisons must include changes to calibration variables such as a scale shared among places. Replacing the predictive belief by a conditional covariance alone has no general justification.

A sharper data-dependent result uses the finite difference of the same scalar critic. If |U(b)−D(b)|≤ε(b) at the merged code and analogously at the finer ones, then the actual charge in mean lies between the two finite differences plus or minus ε(b)+E ε(b_i). On its own the upper comparison is only as good as the two claims of accuracy. In a correct coherent law a silent channel cannot be made beneficial just by assigning it large conditional variance. AstraScaleTrap.md proves a separate indistinguishability result for laws that assign the wrong interpretation to an untried channel.

## 7. Local amplitudes and posts that depend on the answers

**Theorem 3.** Keep the physical assumptions of Theorem 2, but allow *any* prior with finite second moments, arbitrary local scales, and any adaptive, answer-dependent code. Require the code to return its actual conditional mean and covariance, including what selection and old actions reveal. This is a premise to verify, not an algorithm for finding those moments. The full conditional distribution need not be determined by the moments. Use the policy (3) at the actual current mean and covariance, with b=Lm. Call the Gaussian value in (3) U when used for this policy. Use U₀=0. Assume all expectations used below are finite.

Let C be the current conditional covariance. After the actual command let J=B_H(C) be the linear residual covariance, C⁻ the true posterior covariance before erasing, C⁺ the covariance after erasing. Let m⁻ and m⁺ be the corresponding means. At each row, with E_t conditional on the *current* code, public state and chosen motion, define

    R_t = U(x′,J) − E_t U(x′,C⁻),
    Z_t = U(x′,C⁺) − U(x′,C⁻).

Time subscripts on U are implicit. Then R_t≥0, and E[Z_t | new code]≥0. If b₀ is the full law available at birth (no initial loss),

    E loss − D*(x₀,b₀)
       = U(x₀,C₀) − D*(x₀,b₀) + Σ_t E[Z_t − R_t]
       ≤ U(x₀,C₀) − D*(x₀,b₀) + Σ_t E Z_t.                               (10a)

The initial term is charged only once. Average it if the initial information is random. If the starting law is a mixture of Gaussians conditional on a latent scale or other index λ, a further upper bound on that term is

    U(x₀,C₀) − E_λ U(x₀,C_{0|λ}).                                         (10b)

To prove the result, the least-squares residual of the conditional mean after the display is orthogonal to every function of the display and past code. In particular

    J − E_t C⁻ = E_t[(m⁻−m−K(y−Hm))(m⁻−m−K(y−Hm))ᵀ] ≽ 0.

This uses no Gaussian assumption. Since x′ is known given x,a, monotonicity and concavity from (2)–(5) give E_t U(x′,C⁻)≤U(x′,J). Under b=Lm, expected immediate loss given the present code is exactly c+tr(LᵀL C). By (3) it equals U(x,C)−U(x′,J). Sum and cancel through the actual code changes. The argument uses one conditional identity per turn. The codes need not form an increasing filtration. With full memory this also shows U≥D* at the same moments. For (10b), an agent told λ before acting can do at least as well as one who must learn λ, while the informed benchmark is unchanged. Conditional Gaussianity given that extra information makes (3) exact. Mean differences across mixture components are already in C₀.

The two nonnegative terms in the extra information obtained from a nonlinear answer can be separated. With M₀=E_t C⁻,

    R_t = [U(x′,J)−U(x′,M₀)] + [U(x′,M₀)−E_t U(x′,C⁻)].

The first is from predicting the mean better than linear regression. The second is from having different future uncertainties after different answers.

For erasure condition instead on the **new** code, which includes x′. Put M=E[C⁻ | new code] and V=Cov(m⁻ | new code). Total covariance gives C⁺=M+V. Suppressing the fixed x′,

    E[Z_t | new code]
      = [U(M+V)−U(M)] + [U(M)−E[U(C⁻)|new code]]
      ≤ tr(Λ(M)V) + U(M)−E[U(C⁻)|new code].                               (11)

Both brackets on the equality line are nonnegative. A record of which scale applies can matter even when the desired mean was untouched. The second bracket is exactly the missing price in an account that charges only for motion of the conditional mean. Equations (5) and (11) give the bound. Alternatively, on each actual row use the simpler signed bound

    Z_t ≤ tr[Λ(C⁻)(C⁺−C⁻)].                                                (12)

The bracketed covariance change on an individual row can have either sign. Equation (12) needs an upper support at C⁻ on the segment to C⁺. The finite difference version needs two values on that segment's endpoints and no derivative. It is the **entire remaining cost** read at the same place with the two actual memories, rather than an additional term in the control reward.

### A pure scale erasure

With one turn left, choose between a compensator predicting θ for squared loss or a safe fixed cost 1. Both actions reveal θ after the decision. They can be written with c=0 or 1 and L=1 or 0. In this restricted example U(C)=min(C,1). For continuous controls one may interpolate the two charges by c=a, L=√(1−a), a∈[0,1], keeping the same H. Let equally likely fine codes give θ centered Gaussian with variances 1/4 and 7/4. Erase the scale label. V=0 and M=1, yet the loss is 1−(1/4+1)/2=3/8. It is exactly the second bracket of (11). There is no solution based solely on a mean-error matrix.

### When the premise fails

A local variance fitted to recent residual squares need not be the covariance conditional on the retained code. For example, reporting a scale only when its data were unusually quiet is itself evidence. If the actor uses approximate moments instead, the true conditional immediate charge contains the additional squared mistake in b and the difference between the true and quoted traces. The linear-innovation inequality also uses the true covariance. In this case (9) is the unconditional accounting identity. Equation (10a) loses its one-sided sign without further control.

The guarantee does not presume that the spatial model extrapolates correctly. It explicitly assumes the actual conditional moments for the stated prior. The alternative laws in AstraScaleTrap.md agree on every read of the acting policy. No estimate of the local variance of those reads by itself fixes the error for other acts.
