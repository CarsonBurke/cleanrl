# Learning a shared command from one slope per visit

**What is proved.** With a linear last layer, the learner can fit a shared weight and the scale of the desired change together. For drop, one small least-squares problem per actuator suffices. It takes neither a step size nor a curvature constant. Under a lower bound on the curvature of the action value, the cumulative advantage of each fixed feasible weight **on the learner's visits** is bounded by a sum of squared readings times their leverage, normally logarithmic. Every statement about its advantage **on its own life** also needs the change of visits in Section 5.

The slopes must judge a forced command and then this particular learner continuing to write. The proof gives no free source for those slopes. Nothing here establishes the curvature, accuracy or transport assumptions on HalfCheetah.

## 1. The fit

Use a single act coordinate in [−1,1] first. The feature row J can depend on the entire observed history. A comparator u wants raw output Ju. A known offset c is allowed by replacing Ju by Ju+c and −a in B below by c−a. For readability take c=0.

Hold x=(w,λ), with λ≥0. Issue a=clip(Jw/λ). If λ=0 issue the sign of Jw, using zero when Jw=0. This is a finite prescription even when the represented weight w/λ is infinite. Start at x=0. After acting, obtain a signed slope reading q̂ at **the issued command**. Set B=[J,−a]. An outward reading means a=±1 and a q̂≥0.

* **Drop.** Give an outward reading no vote. Otherwise add (q̂−Bx)² to the least-squares objective.
* **Hold.** On the outward reading instead add [a Bx]₋², with [r]₋=max(0,−r). This asks for the same face, with no required margin. All other votes are unchanged.

Refit x over λ≥0 after each turn. Use any consistent tie rule, such as least Euclidean norm among minimizers. A new hold is zero at the current fit and leaves it optimal. An old hold can become active. The statements below concern exact minima. Positive rescaling of all rewards rescales x by the same factor for the stated tie rule and leaves every command unchanged, assuming the read rescales too and the features, domain and offset stay fixed.

For drop store G=Σ BᵀB and h=Σ Bᵀq̂ on kept rows. Compute x=G†h. If its last component is negative, set λ=0 and solve the leading block for w. This works also for a singular G. If the unconstrained minimum of least norm is infeasible, a constrained minimum of least norm is on the boundary. In particular, if other unconstrained minima are feasible, move within the affine set of minima to the boundary. Use a rank-aware factorization in finite precision. The two quadratic fits need O(d²) storage and O(d²) work per rank-one factor update for d inputs with a suitable rank-aware update. Refactoring costs O(d³). A fixed ridge or a rank tolerance changes the ideal rule. Hold additionally needs the one-sided constraints that might reactivate.

Use one fit per output if their weights can be set independently. No independence between their slopes, place visits or errors is required. For weights tied across outputs, one common scale and a consistent joint fit can be used. Process the coordinates as one block in the proof, as specified below. Replacing a nonlinear actor by a local linear approximation is an extra assumption.

## 2. What each old vote buys

The score F is minus the fit loss plus Σ q̂² on full quadratic votes. Thus a kept row adds R(x)=2q̂ Bx−(Bx)². Drop adds zero and hold adds −[a Bx]₋² on an outward reading. Let x_t maximize the old F. Write G₊=G+BᵀB on a kept row, where G uses only old full squares. Put l=BG₊†Bᵀ on kept rows and zero otherwise.

**One increment.** The increase in the maximum of F is at most l q̂². Indeed Bx_t=0 at an interior command. On a face Bx_t points outward or is zero, so q̂ Bx_t≤0 on a kept row. At any feasible x, the old score is at most F(x_t)−‖x−x_t‖²_G. This uses optimality on the half-space and convexity of the old hold losses. Maximizing that upper bound plus R, even without the half-space restriction, gives

    increase ≤ q̂² − (1−l)(q̂−Bx_t)² ≤ l q̂².                                 (1)

Here 0≤l≤1 since the new square is included in G₊. Singular inverses suffice because Bᵀ lies in its range. An outward vote changes the maximum by exactly zero for either rule. For a block of coupled weights use the kept rows as a matrix B. In (1) replace the middle subtraction by the squared residual in I−BG₊†Bᵀ, and l by the largest eigenvalue of BG₊†Bᵀ. The scalar products of measured slope and current prediction are still nonpositive in sum.

**One comparison.** At each visit put d=clip(Ju)−a, e=Ju−clip(Ju). Test x=η(u,1), η>0, for analysis only. If e=0 then

    R(x) ≥ 2η q̂ d − η²d².                                                       (2)

On an outward reading q̂d≤0. The hold pays −η²d² and dropping pays zero. On a full vote with e≠0 subtract exactly 2η times

    C_t = (ηd−q̂)e + η e²/2

from the right side of (2). This is a signed charge. For hold, an active outward constraint can also see an overshoot on the opposite face. The same C_t is sufficient on that row because the hold score is at least 2q̂ Bx−(Bx)² when a Bx<0. When a Bx≥0 or the row is dropped, use C_t=0 on outward readings. Feasible comparisons require feasibility only at the issued places. No list of future places enters the algorithm.

Let Q_t be the expected return after any one commanded act at the actual history with the learner resuming thereafter. Write q_t for its true gradient. Use d_j for the components of the displacement to the comparator's joint act. Assume the chord inequality

    Q_t(a+d)−Q_t(a) ≤ q_t·d − ½ Σ_j κ_j d_j² + β_t,                            (3)

with β_t≥0. A sufficient condition is −Q″≽diag(κ_j) on the chord. Individual diagonal entries of −Q″ alone do not suffice. For example, a rank-one bend along (1,1) has zero curvature along (1,−1). A common lower eigenvalue always works. Use one η_j per independent fit, or one η for tied weights. Summing (1)–(3) from an empty fit gives

    Σ_t [Q_t(a+d)−Q_t(a)] + ½ Σ_{t,j}(κ_j−η_j)d_j²
        ≤ Σ_{t,j} l_tj q̂_tj²/(2η_j) + Σ_{t,j} C_tj
          + Σ_t [β_t + (q_t−q̂_t)·d_t].                                        (4)

For any fixed comparator the last signed read error has mean zero under a conditionally unbiased read, even though the vote is selected using that same reading. The command and comparator must be determined before its noise. An after-the-fact choice can select the errors. For a biased read the signed sum or a bound on it is required. A positive remainder κ_j−η_j can pay for squared bias by completing the square. A fixed bias can still cost linearly. The leverage term also uses the selected readings, so bounded conditional second moments alone need care if a large reading causes its own selection.

Each vote uses the value and slope **as they were at that visit**. Equation (4) does not claim old votes estimate today's slopes. No optimum in common across places is assumed.

**Rates.** With feasible u, exact slopes, β=0 and κ_j>0 take η_j=κ_j in (4). The bound is logarithmic whenever the leverage-weighted squares sum logarithmically. With bounded rows and readings and a fixed finite-dimensional stream this holds after a finite prefix spanning all its eventual rows. Once rank has settled, a row increases log determinant on the span by −log(1−l)≥l. The determinant grows at most polynomially. The prefix constant depends on conditioning. There is no such uniform log claim from rank alone over a family of increasingly ill-conditioned tapes. With only concavity take κ_j=0 and optimize η_j **in the proof**. Each head then costs at most √[(Σ l q̂²)(Σ d²)]. The flat cases at the limits cost nothing on the face where the act is already best. The needed lower curvature is of the command comparison in (3), not of each hold loss in raw weights.

**Finite case.** With no initial penalty, suppose the exact readings in a scalar head are λ*(Ju−a) with a fixed λ*>0, even for raw targets outside the box. The common test (λ*u,λ*) fits all full votes exactly and satisfies every hold. Every new nonzero full vote is linearly independent of the preceding full rows. Otherwise the current fit would already predict q̂, contradicting q̂ Bx_t≤0. There can be at most d+1 such turns. All other commands are optimal in that head for the separable quadratic with this slope. This is a noiseless realizability statement.

**Optional uniform bound.** On a known compact convex weight set U with ‖u‖≤R impose x=λ(u,1), u∈U, and use a feasible initial command from U at x=0. A polytope suffices. One may add D²λ² to the initial fit loss, where D>0 is a command diameter. This is an explicit extra convention. It preserves reward scaling and adds D²η/2 per head on the right of (4). Suppose |q̂|≤M and ‖B‖≤b. Then D²λ_t²≤TM² by comparison to zero. In the proof of (1) insert εI in G₊, allowing error ε‖x_{t+1}−x_t‖². Choose ε=D²/[4(1+R²)T²] only for that proof. The sum of the errors is at most M², adding at most M²/(2η) on the right of (4) when using regularized leverages. The new leverage sum is at most (d+1)log(1+Tb²/ε) by determinant telescoping. No minimum nonzero eigenvalue is needed. With unrestricted w, D²λ² alone does not bound w. A specified positive definite initial penalty A gives the direct log determinant bound log det(I+A⁻¹ᐟ² G A⁻¹ᐟ²), with comparison cost η‖(u,1)‖²_A/2. Neither penalty is necessary for the unmodified bound (4).

## 3. Limits, commitments and the wrong slope to fit

**Which comparator?** A universal bound against all clipped weights is impossible even using two affine features. Take a hidden threshold uniform on [0,1]. The next place is the midpoint p of the interval left by previous comparisons. The correct act is the sign of threshold minus p. Give the learner the exact slope of the unit-curvature quadratic centered at that label after each command. The next label is still a fair bit, so expected loss is at least 1/2 each time. On every T-turn tape a single sufficiently steep affine rule clip(C(threshold−p)) hits every label. Even an informed selected rule using the midpoint of the final interval needs only C=2^(T+1). This family pays for exponentially small separation. It is an online comparison example with one fixed threshold and no new hidden label draws. The loss statements concern the row quadratics. Future value gaps require the continuation analysis below.

**A natural margin vote fails.** At an upper outward reading it seems reasonable to add (q̂−Bx)₊², with the reflected vote at the lower face. This can cost at least order T/log²T in total even for unit quadratics, exact readings and a pointwise best feasible u. Use A followed by repetitions of A,B, where A has J=1 and target 2, B has J=1/2 and target 1/2. Start with the minimum-norm fit. The first A fixes w=2, λ=0. The next A stays on the face, and B first acts at 1. The comparator u=1 is best everywhere.

Put r=w−λ, l=λ−1, d_i=a_B,i−1/2, S=Σd_i, U=Σd_i². With n outward A votes and N previous B votes, n≥N, the objective is

    (l+r−1)² + n(1−r)₊² + Σ(l d_i−r/2)².

For N≥1 its optimum has 0<r<1 and l=(1−r+rS/2)/(1+U)≥0. Indeed minimize in l for 0≤r≤1. Half the resulting derivative is negative at zero and at 1 is N/4+(1−S/2)S/[2(1+U)]>0 by S²≤NU. The fit is strictly convex from the first A and B squares. Testing l=0,r=1 gives r≥1/2 by the n-term. Thus A stays on its face and the next B miss is d=1/(2s) with s=(1+l)/r. This proves the claimed vote history inductively. Set C=S/[2(1+U)]. Then 1≤s−C=1/r+(1/r−1)/(1+U)≤3. The first B satisfies the same inequalities with s=1. Adding B increases C by

    (s−C)d²/(1+U+d²) ≤ 3 log[(1+U+d²)/(1+U)].

Therefore each miss is at least 1/[6(1+log(1+N/4))]. The outward reading requests more margin than the correct shared commands need. This example also shows why a flat penalty for **sufficient** margin is different from hold at the actual face.

**Noisy signs.** Dropping a reading can bias the fitted raw value inward. For a face with signed reading Y=a q̂, the retained signed mean per visit is E[Y 1{Y<0}], negative whenever an inward tail exists. The comparison to feasible commands in (4) still holds. Two features 1 and 1/2 with both targets 1.5 require u≥2 for the best shared acts, outside that guarantee. The stronger request for a margin does not fix calibration in general. With nonnegative requested outward margin b, its expected residual derivative divided by two is E[(b−Y)1{Y<0 or Y>b}]. It fits a different quantity. A sign forecast from before the current read gives another way to avoid censoring by that read. See AstraFaceEvidence.md for its distinct assumptions.

## 4. Missing gain for one proposed update

For one place with current command a, q=∇Q(a) and upper curvature K>0, take T=a+q/K, p=Π(T), D=p−a, ψ=q·D−K‖D‖²/2. Freeze them while comparing writes. For the convex raw loss φ(v), start each coordinate with K[(v_i−T_i)²−(p_i−T_i)²]/2 and set it to zero when v_i and T_i both reach the same face. Sum the coordinates.

On the box φ is exactly the missing quadratic gain. Outside it upper-bounds that amount, so if −Q″≼K I along the actual command chord then

    Q(Π(v))−Q(a) ≥ ψ−φ(v).                                                      (5)

This holds with coupled bends and any nonlinear change of actor. With positive place weights, test Σ weight·φ(new)≤Σ weight·ψ. A decrease from φ(old) alone can mask a loss if a wrong saturated raw output moved closer while its command stayed put. A convex upper bound tight at such a raw output cannot slope down toward a better interior command. It touches a constant on an open neighborhood, so zero is a subgradient.

**Gradient step.** With current raw v=Jz and b≥‖J‖op, b>0, take h=−∂φ(v)/K and write z⁺=z+Jᵀh/b². Each subgradient endpoint gives h_i=T_i−v_i or zero where v_i and T_i already share a face. Let a* maximize Q, n=∇Q(a*), ν=n/K, d=a*−a, s=q/K, y=s−ν, r=v−a. At a comparison weight u with Ju=a*+ν, b² times the drop in squared distance is at least 2(Ju−v)·h−‖h‖². On each active raw coordinate this equals

    2s_i d_i−y_i²+|r_i−ν_i|²−2r_i d_i.

Here r_i d_i≤0. On each zero coordinate s_i d_i≤0, so zero dominates 2s_i d_i−y_i². This recovers the canonical drop in AstraBoxWrite.md. In particular for 0≼−Q″≼K I the drop times b² is at least m/K, with m=Q(a*)−Q(a), and at least 2m/K for quadratics. It also dominates ‖y‖²+Σ_active|r_i−ν_i|² by ‖y‖²≤y·d. Thus ‖h‖² is at most twice the scaled drop. Concavity in h of the drop minus a nonnegative multiple of ‖h‖² extends both bounds through the kink. This compares to a particular margin. It does not bound step size by gain alone.

**Averaging and uncertainty.** Averaging per-place root writes can be wrong even with the exact place frequencies. For equal visits, J=K=1 and unit quadratic targets 1.5 and 0, the shared optimum is .75. From 0 the mean root sends z to [z+√((1−z)(2−z))]/2 and converges to 2/3. On [0,.75] the image stays in the interval and the absolute derivative is <.18. Mean projected writes stick at .5. For these scores minimizing the common missing gain over feasible commands gives .75.

Averaging φ over an uncertain T gives derivative K(v−E T) inside and K E[(v−T)1{T<1}] above the upper face. The latter is strictly positive if there is any chance the target is inside or below. This does not buy extra outward margin. With equal visits and features 1 and 1/2 let the first target be .5 or 2.5 with equal chances and the second .9. The expected raw φ is minimized at z=1 by its two one-sided derivatives. The actual expected quadratic return is maximized at z=1.8, better by .04 per turn. Future changes of the raw output can justify a margin under the same return. For example, with additive perturbation Δ held fixed in the derivative, a future unit quadratic has derivative E[(T−Π(v+Δ))1{|v+Δ|<1}] away from atoms at the kinks. This needs the joint law of future command changes and their targets.

## 5. Which visits count over a life?

**Editing a weight now.** Let the memory be z, the rule π and its write W. A history H includes physical observations and the law used to judge the controller, kept separate from the editable z. Write J_s for the actor derivative in z, H_s for the write derivative in z **holding the issued command and observed row fixed**, and set P_t=I, P_{s+1}=H_s P_s. When differentiation can be passed through the conditional expectations, for example by locally integrable domination of the difference quotients, the exact effect of editing z at t is

    ∇_z V_t = E_t Σ_{s≥t} P_sᵀ J_sᵀ q_s,                                       (6)

on the future visits of the present rule. Differentiate once to get Jᵀq+E H_sᵀ∇V_next, then iterate. This assumes z affects the physical law only through commands. The action slope already includes how commands affect the write. With a₀=z, z₁=z+η(1−a₀), a₁=z₁ and just last pay −(1−a₁)²/2, the slope at birth is (1−η)q₁. Using 1−η in place of H₀=1 gives (1−2η)q₁, wrong in sign at η=.75.

Only in special cases does (6) reduce to nonnegative scalar weights. Even P_s=p_s I puts p_s on the linear term and p_s² on the quadratic command cost. A finite edit uses the **edited** future visits and the old Q gaps, evaluated by feeding both controllers the same edited history. This follows by telescoping the old continuation value. In particular, earlier sites can represent all linear comparisons only if they reproduce the transported linear moment. For an affine finite response L_s d and a quadratic gap, the needed moments are EΣ L_sᵀq_s and EΣ L_sᵀK_s L_s with K_s the command bend. For a fixed visit law, a probability weighting of old samples exists exactly when the normalized target score function on the tested displacements lies in the convex hull of the corresponding old functions. When the tests identify both coefficients this is the joint convex hull of the two moments. Steering can change the moments with the candidate. See AstraFutureMoments.md for explicit one-life cases.

**Competing with fixed shared weights.** Let X_t be the learner's history and Y_t the history of using u for the entire life. Run the learner's writer on each history when reading its command or value there. Put

    A_t(H,u) = Q_t(H,aᵘ)−Q_t(H,a^π),
    T(u)     = Σ E [A_t(Y_t,u)−A_t(X_t,u)].

The exact comparison is

    J(u)−J(π) = Σ E A_t(X_t,u) + T(u).                                          (7)

Indeed the sum on Y telescopes. Equation (4) controls the first sum without estimating future place counts. The life of u requires both terms. For the best fixed shared u, getting all the way to Bayes costs the additional J_Bayes−sup_u J(u), which can itself be linear.

A sufficient test for absorbing transport uses any coupling of the histories at each turn. Set X²=Σ E‖aᵘ(X_t)−a^π(X_t)‖² and Z²=Σ E dist(X_t,Y_t)². Suppose Z≤G X and the signed gap difference obeys

    A_t(Y_t,u)−A_t(X_t,u)
      ≤ (L‖aᵘ(X_t)−a^π(X_t)‖+e_t) dist(X_t,Y_t) + M dist(X_t,Y_t)²

with nonnegative constants and e_t. Then T(u)≤(LG+MG²)X²+G X ‖e‖₂ by Cauchy–Schwarz. If c=min_j(κ_j−η_j)/2−LG−MG²>0, the spare quadratic term in (4) pays for this up to G²‖e‖₂²/(4c). Here ‖e‖₂²=Σ E e_t². For example if the command difference agrees under the coupling and its segment slopes differ by at most L dist, integrate along the segment for M=e=0. For coupled state distances obeying r_{t+1}≤ρ r_t+b‖aᵘ(X_t)−a^π(X_t)‖ from r₁=0, 0≤ρ<1, summing the geometric convolution gives G=b/(1−ρ). The state distance must include the memory needed for the gap. A stable physical orbit alone does not prove either test.

**No bound by total movement of the learner alone.** Start x₁=z₁=0, a=z on [−1,1], x⁺=F(a)=(2a−1)₊², pay xa−a²/2. Use the writer z⁺=z+(x−z)/t. All actual weights, places and gradients stay zero. Force a once on an actual visit. The next command is zero and thereafter the command at s≥t+2 is F(a)/(s−1)≤1/2. Thus

    Q_t(a)=−a²/2−F(a)² Σ_{s=t+2}^T 1/[2(s−1)²].

It has lower curvature 1. The writer uses its exact current gradient on every actual visit, and that tape also leaves the zero-initialized scale fit at rest. This formula for Q is for the specified averaging writer. Alternatively let a scale fit be fed zero on all histories. It stays at zero and has Q_t(0,a)=−a²/2, so its read is exact on every issued command. This alternative need not be accurate on unvisited histories. The shared rule u=1 earns T/2−1. Movement zero says nothing about the visits a different rule would bring.

Movement can certify a smaller statement about ageing. For example, assume a gap field is L_z-Lipschitz in policy weights at a fixed place and L_x-Lipschitz in place. Suppose the frozen-rule reference distributions obey W₁(μ_z,μ_u)≤G‖z−u‖. A past reference mean at i differs from the current reference mean by at most (L_z+L_x G) Σ_{j=i}^{t−1}‖z_{j+1}−z_j‖. This follows by coupling and telescoping. Rereading removes the L_z term only for the same field, with time and other memory inputs corrected. Actual sample and transient errors remain. For example the stated reference bound follows for invariant distributions when their transition kernels contract W₁ by ρ<1 and change by at most b‖z−u‖ at each fixed place, by the triangle inequality with G=b/(1−ρ). Such assumptions can fail. In the HalfCheetah episode-10 comparison for life 1, a value fitted to the current rule's 100 episodes and a one-turn slope estimated with simulator pairs gave correlation −.08 on old places and +.91 and +.89 on the two groups of current places. The +.87 and +.96 scores concern different one- and five-turn readings. This comparison confounds the change of places with extrapolation by the fitted value. See update_price/slope_fresh.py and update_price/results.txt.

## 6. Refreshing old readings

Give each head a score just before and just after adding the new vote, F_t⁻ and F_t⁺. The prediction must use a maximizer of F_t⁻. Let E(F,x)=max F−F(x). Between that addition and the next prediction, revise any old votes, obtaining F_{t+1}⁻. For test x_t* define

    ρ_t = E(F_{t+1}⁻,x_{t+1}*) − E(F_t⁺,x_t*).

The exact accounting is

    Σ R_t(x_t*) = Σ (max F_t⁺−max F_t⁻) + E(F₁⁻,x₁*) − E(F_{T+1}⁻,x_{T+1}*) + Σρ_t.   (8)

Expand each E to check the signs. Use no final refresh and the same final test unless needed. Apply (1) with the current full-square Gram. For a common test η(u,1) this adds Σρ_t/(2η) and the initial fit error divided by 2η to (4), keeping the final subtraction if desired. With varying tests, (2)–(4) apply to those rowwise comparisons for a fixed proof scale. This compares to a sequence of commands on the visited histories. Equation (7) is still required for a comparison of two lives.

For a fixed test x, put Δ=F_{t+1}⁻−F_t⁺ and call the new optimizer x_new. Then ρ_t≤Δ(x_new)−Δ(x). If only labels on full squares change, this is

    2 Σ_revised (q̂_new−q̂_old) B_i (x_new−x).

If commands, features or selected votes change, use the full difference of scores. A common additive revision is free. Replacing every vote is allowed. It need not be cheap. If old designs are replaced too, the next leverage uses the new Gram, so the old determinant telescope need not survive. A sequence of rank-one replacement Grams orthogonal to each new row pays leverage one every turn. This is the exact price of what the refresh proof has left uncontrolled. Nothing in (8) chooses an age window or promises improvement from refreshing.

**Verification scope.** AstraScaleFit.lean checks the scalar leverage envelope given the row growth and displacement inequalities, reward scaling, both outward rules, the signed overshoot and the finite sum including coupled command comparisons. Existence, matrix computation, curvature, trajectory transport and the counterexamples above are hand arguments.

## 7. Repairs and additions from the independent check

Holds. Numbers: `bamdp/sf_check.py`, `bamdp/scale_fit.py`, `bamdp/hold_face.py`.

**What (4) compares with.** The comparison is with one fixed u, on the places this learner visited, using Q as it was at each visit. It is free of extra charge only if Ju is within the limits at all those places. It says nothing about a u that must move, or about the life u itself would lead.

**The size of "logarithmic".** Per joint, about the first d kept votes can each have leverage near one. With 130 to 260 features the bound says little until the kept votes far outnumber d times the logarithm.

**A ridge.** A fixed ridge A on (w,λ) keeps the whole proof and exact reward scaling. It adds η‖(u,1)‖²_A/2 per head to (4), and leverages are then taken with A included. What it adds by hand is a scale for the features, not for the reward.

**Running it (drop, small ridge, one fit per joint).** Store the inverse Gram P and the unconstrained fit x, in double precision, starting from P=A⁻¹ and x=0. To act, if x_λ<0 use x−P[:,λ]x_λ/P_λλ, the exact constrained fit, and never write it back. If |Jw|≥λ issue sign(Jw), with sign(0)=0, otherwise Jw/λ. Read q̂ at the issued act. If the act is at a limit and a q̂≥0 do nothing, otherwise make one rank-one update with the row [J,−a] and label q̂. At 260 features this took about 18 microseconds a row and joint. Rebuild P from the stored Gram now and then. In single precision with ridge 1e-6 the fit was wrong by a factor of 8.

**What breaks the proof if changed.** B holds the act issued, so noise added after the clip is not covered. The fit must be current when it acts. Votes keep equal weight. The features stay frozen: if lower layers learn, old rows describe features that no longer exist. q̂ is the slope of this learner's own future return.

Not independently checked: the Lean file and AstraFutureMoments.md.
