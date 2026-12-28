# What an act taught the learner

**Use today's evidence to estimate the physical derivatives on the recorded rows. Differentiate yesterday's actual learner at yesterday's weights.** The target is the derivative of received return through that learner's own later actions. The mean of a product can carry the entire value of the write, even when the mean future derivative in the weights is zero. A later observation can make that product readable. Replacing both factors by their latest separate predictions can still miss it.

## 1. One backward pass on the lived path

Use a finite life. The physical state is x, the entire mutable controller state is w. Include the time or remaining life where needed. At a turn, suppressing indices,

    a=π(x,w),       r=r(x,a),       x⁺=f(x,a),        w⁺=U(w,x,a,r,x⁺).

For the path derivative fix the true body and the random inputs of the life. Fold any dependence of pay on the landing into r. Assume differentiability along the actual changes and the full state just specified. Let p_x,p_w be column gradients of the remaining return, with the other argument fixed at entry. Put

    B=f_a,       J=π_w,      R=U_w holding x,a,r,x⁺ fixed,
    W=U_a+U_r r_aᵀ+U_y B,      N=U_x+U_r r_xᵀ+U_y f_x,

where y is the landing input to U and r_x,r_a denote column gradients. The open-command slope and the two closed-loop gradients are exactly

    q   = r_a + Bᵀ p_x⁺ + Wᵀ p_w⁺,
    p_w = Jᵀ q + Rᵀ p_w⁺,
    p_x = r_x + f_xᵀ p_x⁺ + Nᵀ p_w⁺ + π_xᵀ q.                                (1)

They start from the terminal gradients, zero if no terminal payoff remains. Substitute the variation of a into dr+(p_x⁺)ᵀdx⁺+(p_w⁺)ᵀdw⁺ to obtain all three. In particular using the total weight derivative R+WJ in place of R in the second line would count the command route twice.

The physical gradient p_x is a **partial** derivative. Future writes can still react to changes in x. A critic of a frozen actor can miss this reaction. A critic differentiating a graph w=ψ(x) of historically correlated memories instead returns p_x+ψ_xᵀp_w on that graph, when such a graph and derivatives exist. That adds Bᵀψ_xᵀp_w⁺ to the first line if used as the next partial. The fact that training returns already include learning decides neither error. The two independent partial derivatives of one true continuation add exactly once.

To differentiate expected return by averaging (1), require justified interchange, for example locally dominated difference quotients with action-independent base randomness. A hard branch whose crossing changes return discontinuously can miss a boundary term. A discrete choice with moving probabilities needs its probability derivative as well. A gradient through a specified executed action differs from a derivative of a noisy policy's location. An edit of w holds the judging body law fixed. Differentiating the probability law used to judge a belief report would add another term.

**What to retain from a weight edit.** For a change v just after turn t let v_{t+1}=v, v_{i+1}=R_i v_i and l_i=J_i v_i. Unrolling the second line, with zero terminal gradient,

    vᵀ p_{w,t+1} = Σ_{i>t} l_iᵀ q_i.                                         (2)

Thus the map v↦(l_i) is sufficient for first-order comparisons on this path, and its kernel is invisible for every choice of future q. If all future action prices are unrestricted, differing images are distinguished by some linear functional, so no smaller linear read preserves all those comparisons. For known prices just the sum matters. Equation (1) applies the transpose of this map to the prices without materializing it.

The code gives the map on lived rows. That alone cannot give its price. For a deterministic tape, take the first later i with l_i nonzero. Before i no command or physical state changes to first order. Suppose its physical input (x_i,a_i) is isolated from all other physical inputs on the finite tape. Suppose also that subsequent return, including the write and any known immediate pay through the landing, has nonzero sensitivity c to this landing. Provided the admissible body class allows such local changes, add to the true smooth landing law a local term

    χ(x,a) u dᵀ(a−a_i),

with χ equal to one there and zero near every other input. Every observation, reward and weight on the tape is unchanged. The derivative in (2) changes by (cᵀu)(dᵀl_i). Either sign is possible. This is a failure of identification for the physical return itself. Repeated observations with independent contrasts, a shared derivative law or a physical prior can restrict these perturbations. Knowing all physical derivatives along a differentiable deterministic life suffices by (1), with no repeated w.

## 2. What later evidence resolves

Fix a recorded index i and condition on the tape through a later time n, including the recorded controller state and enough random inputs to fix J_i,R_i and all the recorded U partials. Use the same conditioning tape throughout (3)–(4). Bars denote conditional means under a single honest law, with the derivative taken before conditioning. Assume square integrability. For clarity put

    L_i = stack(B_i,W_i),                  p⁺ = stack(p_x⁺,p_w⁺).
    c_i = E[(L_i−L̄_i)ᵀ(p⁺−p̄⁺) | tape].
    q̄_i = r̄_{a,i} + L̄_iᵀ p̄⁺ + c_i.                                      (3)

Stack vertically. This includes both the motion and the write. Given the row, U_a,U_r,U_y are known, so W̄ uses only the conditional means of the physical derivatives. The correction c_i satisfies

    ‖c_i‖ ≤ √( E[‖L_i−L̄_i‖_F² | tape] E[‖p⁺−p̄⁺‖² | tape] ).

The same bound holds separately for the weight product. If later evidence determines the physical derivatives at i in mean square, the expected norm of the missing covariance tends to zero by Cauchy–Schwarz for a fixed square-integrable p⁺. It vanishes immediately if either factor is known. Conditional variances need not decrease on every realized turn. The general covariance has no fixed sign. An honest law can price the joint product at the time of writing. Its two means need not suffice then or now.

**Propagation and the unfinished tail.** Let hats be any estimates from today's tape. Retain the recorded J_i,R_i. Use estimated place partials and the first two lines of (1). Define

    e_i = p̄_{w,i}−p̂_{w,i},       A_i=R_i+Ŵ_i J_i,
    d_i = c_i + (r̄_{a,i}−r̂_{a,i}) + (L̄_i−L̂_i)ᵀ p̄⁺ + B̂_iᵀ(p̄_x⁺−p̂_x⁺).

Then exactly

    q̄_i−q̂_i=d_i+Ŵ_iᵀ e_{i+1},         e_i=J_iᵀd_i+A_iᵀ e_{i+1}.             (4)

For a stretch ending just before n the boundary contribution to e_i is (A_{n−1}…A_i)ᵀ e_n. Each J_jᵀd_j has the analogous shorter product. R alone carries an edit past commands held fixed in (2). In a recursion that also recomputes q, the relevant matrix already contains ŴJ. For example a write copying the act can have R=0 and WJ=1. If the physical partial is propagated too, use the full closed-loop Jacobian in the analogous boundary formula. There is no intrinsic credit horizon without control of these products.

Zero at n is exact at an actual endpoint, or in directions the remaining return does not use. A valid conditional estimate of the terminal product can also work. Two continuations agreeing to date can have opposite future dependence on the stored weight. No universal sign-right tail estimate follows from the prefix. More real turns resolve the boundary; fitting a fresh h does not certify that it is resolved. If an equilibrium argument makes the conditional mean of p_w vanish, check the covariance in (3) before dropping the product.

## 3. A two-turn calculation with an exact write

One fixed pair (θ,ν) is uniform on the unit circle. The first act a∈[−1,1] gives y=aθ+ν and pay −a²/16. Store w=a y/(1+a²). The last act u=w gives landing θu and pay θu−u²/2. The old y has no independent effect once w is supplied. By circle symmetry w=E[θ|a,y], and |w|≤1. The last act is conditionally optimal. There is no additional observation noise.

Put s=1+a². The expected return and its derivative are

    J(a)=−a²/16+a²/(4s),                     J′(a)=−a/8+a/(2s²).

The pathwise weight contribution is the product

    p=θ−w,             D=dw/da=(1−a²)y/s²+aθ/s = y/s²+(a/s)p.
    E[p | a,y]=0,      E[Dp | a,y]=(a/s) Var(θ | a,y).

At a=1/2 the one-step slope is −.0625, the expected weight contribution is +.16 and the full slope is +.0975. Substituting separate conditional means before the last row reverses the sign. At a≠0 the last landing reveals θ almost surely by division by w. At exactly zero it reveals nothing further about θ. The division assumes an exact terminal observation. An absolute reading error ε in θu alone can become ε/|u| in θ, so exposure by arbitrarily small commands is not robust to finite resolution.

For any later information retaining a,y, the missing covariance is exactly (a/s) Var(θ|later). Since E Var(θ|a,y)=1/(2s), define the fraction resolved r=1−2s E Var(θ|later) conditional on the chosen a. Then 0≤r≤1 and the slope averaged using products of later conditional means is

    a [ r/(2s²) − 1/8 ].

It points outward exactly when r>s²/4 for 0<|a|<1. At .5 this requires more than 25/64 of the remaining variance resolved. This is a property of the example. Even keeping the same write and all observations, a controller using the information backwards, u=−w, gives p=−θ−w and the opposite sign of the missing covariance. Also a memory discarding y can overprice the original read. Conditioning both factors only on θ gives average product a/s³, greater than a/(2s²) at 0<a<1.

## 4. Repeated encounters and leaving rest

Here each encounter has an independent pair from the same law, fixed during its two turns. If instead one pair persists forever, disclosure already settles θ. Repeated sampling of a new unknown then describes a different objective.

For 0<|a|≤1 the reread derivative using that encounter's disclosed pair is

    H(a)=−a/8+(θ−aν)[2aθ+(1−a²)ν]/s³.
    E H(a)=J′(a),       Var H(a)=1/(8s³),       |H(a)|≤9/8.

For unit-circle coordinates the second moments are 1/2, the pure fourth moments 3/8 and the cross square 1/8, by integrating the squared and fourth powers of cosine. Expanding gives the formulas. They also describe the hidden path derivative at zero, which is not disclosed there. With a zero initial command and no exposing variation, the mean derivative and its available conditional label both vanish despite J″(0)=3/8.

For the question about already present command variation let X=m+ξ, ξ fresh Gaussian of any fixed positive width, a=clip(X), m∈[−1,1]. Read H=1{|X|<1}H(a) for the derivative in m. Then

    G(m)=E[H|m]=∫₀¹ J′(u) [φ_σ(u−m)−φ_σ(u+m)] du,

where φ_σ is the centered normal density. This has the strict sign of m away from zero since J′(u)>0 on (0,1). Exact expectation leaves zero at rest. Sample gradients have nonzero variance near zero, at least Pr(|X|<1|m)/64 by conditioning on X. They can break that symmetry. The optimal center is one of the two faces for every such width. Achieved pay still includes the loss from the issued variation. This is a diagnosis of a specified noisy rule, not a prescription to add noise.

**Convergence statement.** For m_{j+1}=clip(m_j+η_j H_j), every deterministic nonnegative gain sequence with Ση_j=∞ and Ση_j²<∞ gives convergence almost surely to −1 or 1, with equal probabilities from zero. This gives conditions on a proposed learner. It does not derive a gain schedule from return. A fixed positive gain does not settle. Near +1, raw acts slightly below +1 and pairs near θ=ν=1/√2 have a derivative bounded strictly below zero with probability uniformly bounded away from zero. They force repeated inward moves. The reflected argument applies at −1. These two signed moves in fact have uniformly positive probability over centers in the compact interval by Gaussian positivity. At each center at least one has room to change the center by a fixed positive amount, precluding almost sure convergence to any interior point as well.

**Proof.** The martingale sum of η_j(H_j−G(m_j)) converges almost surely by bounded summed second moments. Once the center reaches a positive δ sufficiently late that the tail oscillation of this sum is below δ/2, positive drift keeps it above δ/2, restarting from 1 after any upper clipping. Since the sum of gains diverges, drift bounded below on each interval [δ/2,1−ε] forces visits arbitrarily close to 1. The same tail argument there gives convergence to 1. Reflect for negative excursions. The only remaining possibility is convergence to zero.

To exclude it let B=9/8, v>0 a lower bound on E[H_j²|m_j] near zero, s_n=Σ_{j≥n}η_j² and a_n=c√s_n with 0<c²<v. Stop at the first j≥n with |m_j|≥a_n. If inside, there is no clipping before or at exit for large n and the conditional drift of m_j² is at least vη_j². Stop first at a finite horizon and pass to the limit in the bounds. With conditional probability p of ever exiting,

    v s_n(1−p) ≤ a_n²+(c+B)² s_n p,

because on no exit all remaining gains count, and the exit overshoot is at most B√s_n. Hence p has a fixed positive lower bound, also true if starting outside. At exit orient the remaining martingale by the sign of the center. Its conditional variance budget is V=B²s_n. The chance of ever falling below −b, b=a_n/2, is at most V/(V+b²). Indeed stop the square of this martingale shifted by −V/b at the first crossing and use the bound V+(V/b)² on its expectation at any bounded stop. The chance of ever exceeding 1/4 in absolute value is at most 16V by the same unshifted argument. With conditional probability uniformly above zero the oriented center therefore stays above a_n/2 until any upper clip and above 1/2 after each such reset. The conditional probability of convergence to zero is bounded away from one for every large n. Those probabilities converge almost surely to the event indicator, which excludes the event. Reflection of m,X,ν, holding θ fixed, exchanges the two limiting faces.

## 5. What a build can compute from recorded rows

1. Retain the actual actor, the optimizer and the data-dependent inputs needed to reproduce each update. Checkpoints and exact replay of the learner's computation on recorded rows can replace storing each full state. A buffer retained by future updates, running statistics, target networks, optimizer moments and repeated uses of a row are parts of w. Omitting a live path through these changes the derivative.
2. At each recorded physical input use today's evidence for r_a,B, including the pay derivative through the landing. Use an estimate of the appropriate next **partial** place derivative, or propagate the third line of (1) if physical state derivatives are credible. A new critic evaluated at the recorded memory may supply such an estimate. A freshly fitted place-only value of today's actor needs a separate transport assumption.
3. Going backward, feed p_w⁺ into one vector–Jacobian product of the recorded update U with respect to its separate inputs. Call the outputs t_w,t_x,t_a,t_r,t_y. Then q=(1+t_r)r_a+Bᵀ(p_x⁺+t_y)+t_a and p_w=t_w+Jᵀq. If propagating place too, p_x=(1+t_r)r_x+f_xᵀ(p_x⁺+t_y)+t_x+π_xᵀq. These give a label for the actual command and history. They do not predict the result of a new policy without transfer.
4. For U=w−η∇_w Σ_j ℓ_j, differentiate the scalar (p_w⁺)ᵀ∇_w Σ_j ℓ_j with p_w⁺ held fixed. The weight term is a Hessian–vector product and the row terms are mixed products. No dense Hessian is needed. At a fixed linear least-squares layer with design Φ, the weight term is p_w⁺−ηΦᵀΦp_w⁺ for a half-squared loss. For a network, the mixed products generally cost a constant multiple of the original differentiated update. Sum structure does not make an exact pass free. Include any dependence of optimizer scales and data selection that enters the actual computation.
5. Report the one-step and weight parts separately, their signed sum, and the change when the same old row is repriced after more evidence. A change can come from a better physical derivative, a different continuation estimate, or a shorter unfinished tail. Equation (4) separates their effects. A fresh read of every part of the past learner at today's weights conflates them.

**An inner stop-gradient is a live input to the outer write.** In the v1c value update at a fixed historical optimizer step, write the residual and the part of its numerical gradient due to one row as

    δ = r + h(y) + r̂(m) + h(f̂(m)) − r̂(a) − h(f̂(a)) − ρ − h(x),
    g_v = −δ D_v,        D_v = ∇_v h(x) − ∇_v h(f̂(m)).

The inner semi-gradient treats δ as a scalar coefficient. The derivative of the resulting map is −D_v dδ−δ dD_v. Holding the historical nets and starting place fixed, the direct derivative through this row is

    ∇_a δ = r_a + Bᵀ ∇h(y) − [∇_a r̂(a) + f̂_a(a)ᵀ ∇h(f̂(a))].

Today's evidence can improve the physical derivatives on the left of this subtraction. The bracket belongs to the historical computation. The term disappears artificially if both sides use one identical model and landing. Differentiating a detached δ with the original automatic gradient graph also loses the term. Implement the inner gradient as a function with separate coefficient and differentiated inputs, then differentiate the full numerical update including both inputs. In the full step also chain the preceding body update, normalization, gauge term, gradient clipping, average-pay write, optimizer state and actual replay assignments. The scalar residual is only one route from this row to later actions.

An alternative label on the same data exists when the actual command law has a differentiable density under a fixed dominating measure, including possible atoms at fixed locations. Require differentiation under the command integral, integrable scores and deterministic updates given the logged inputs. At i let S_i=∂_w log π_i(a_i|x_i,w_i) at fixed input, G_i the actual return to the end and c_i any pre-act baseline. If the future depends on this draw only through the recorded command, the recursion

    p̃_i=S_i(G_i−c_i)+R_iᵀ p̃_{i+1},       p̃_terminal=0

is unbiased conditional on the pre-act history for the memory derivative of expected return under this stochastic learner. Differentiate the conditional command integral, then apply iterated expectation. With persistent randomness augment the state or use the joint score. A cut requires an honest remaining value for G and a remaining gradient at the boundary. This label can be noisy. A single life need not determine it accurately.

## 6. What old lessons can price on one fixed body

A backward pass computed from the tape adds no observations to an exact posterior already conditioned on that tape. It can teach an approximate critic how much a change in command is worth. Whether that price carries to an unresolved direction depends on what the decisions share.

**Class.** Whiten one fixed Gaussian body parameter θ to have prior N(0,I). The observations about θ are noiseless linear rows y=Aθ, with A chosen from the preceding history. Any other inputs give no further information about θ conditional on these rows. For this calculation consider one subsequent decision with unconstrained command u and return, up to a term independent of u,

    −½ (u−Mθ)ᵀ H (u−Mθ).

The response M is known and H is a fixed positive definite matrix shared by the decisions being compared. The approximating critic has to infer H. We ask what it can identify from specified price labels alone. The decision occurs before any further observation can replace this row. It can also represent an entire continuation if that continuation has exactly this quadratic form.

**The new price.** Write m,P for the current posterior mean and covariance. Conditional on the pre-row history,

    Δm = P Aᵀ (A P Aᵀ)† (y−Am),       ΔP = P−P⁺ = P Aᵀ (A P Aᵀ)† A P.

Inductively P is the orthogonal projector onto the remaining null space. Indeed ΔP projects onto the range of P Aᵀ inside that space. The increment Δm lies in the removed space and has conditional mean zero and covariance ΔP. Thus all past increments are orthogonal to all still possible increments, even for adaptive choices of A.

The new best command is M(m+Δm). Judged under the **same post-row law**, its advantage over Mm is exactly ½ vᵀHv for v=MΔm, by completing the square. Its expected advantage before seeing y is therefore

    I(A) = ½ H : C,            C = M ΔP Mᵀ,          X : Y = tr(XᵀY).          (5)

This prices use of the row at the stated decision. Summing (5) over overlapping uses can count the same gain repeatedly if later learning replaces earlier information.

**Identification from old prices.** Suppose the only labels for H are exact advantages ℓ_i=½ H : C_i, C_i=v_i v_iᵀ, for known old command shifts. Then I(A) is determined exactly if and only if C lies in the linear span of the C_i. If C=Σ c_i C_i, its price is Σ c_i ℓ_i. For label errors e_i the absolute error is at most ‖c‖₂ ‖e‖₂. Small old shifts can make this bound large. Conversely let E be the residual after projecting C onto that span in the trace inner product. If E≠0, H±εE stay positive definite for sufficiently small ε, agree on all labels and differ in price by ε‖E‖_F². The same test with C replaced by its directional derivative prices a slope where the derivative exists and H stays fixed.

With M=I every nonzero new C is orthogonal to the old span. With rank-one M, one nonzero priced shift suffices for all later rows, even with many unknown body directions left. This is sharing in the effect on the command. It does not require repeated draws of the body.

Actual pay differences need care. Even if the returns of both commands on the same θ were available, their difference would equal ℓ_i + v_iᵀ H M(θ−m_i⁺), with m_i⁺ the mean just after that row. The last term has zero conditional mean then. On one fixed body such errors can be correlated across labels. A single observed return or the path derivative in (1) does not by itself supply either exact advantage.

**What an existing act curve supplies.** An accurate curve of pay plus the appropriate continuation value already gives H as its negative act Hessian in this class. With M and the write known, (5) then needs no backward pass. An approximate curve can miss ordinary physical effects as well as later learning. A pass through the actual learner can expose both errors where the tape is informative. Nothing here singles out later learning as the larger one.

**Verification.** `../bamdp/BamdpAstraWorth.lean` checks the scalar chain rule, two error identities and the circle derivative, pair average and threshold algebra. The covariance, identification and stochastic convergence arguments are hand proofs. An independent check found no wrong equation; its numbers are in `../bamdp/worth_circle_check.py` (sections 3 and 4), `worth_sides_check.py` (section 5), `worth_once_check.py` and `worth_price_when_acting.py` (section 6).

**Two readings to avoid** (from that check). A value fitted to a frozen rule is not p_x: it leaves out how later writes react to a changed place. A value fitted on places whose weights moved with them counts the write twice once the write term is added. And how far back a lesson reaches is set by the closed-loop product of R+WJ together with the price left at the cut, not by how long a write lasts under R alone.
