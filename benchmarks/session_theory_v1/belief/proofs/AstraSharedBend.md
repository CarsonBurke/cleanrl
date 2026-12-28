# When a life can show the bend of its own changing rule

**Question.** Can changing the rule every turn identify the gain from doing several things together, even when changing any command on its own is unprofitable?

Yes under a directional condition. The only curvature needed to compare one shared change with rest is a scalar. The rest of the matrix may be unidentifiable. The relevant direction must appear in the data, and the response to changing the rule must be distinguishable from a change of place. Updating weights on every turn alone guarantees neither. Sections 1–3 concern the actual transient return. Sections 4–6 show what a nearly repeated course of motion tells us about a stationary direction. The distinction matters on a long unsettled climb.

## 1. The part missed by changing one command

Fix the rule π⁰, its actual writer and an alternative differentiable change πˡ indexed by a scalar l. Realizations of the unknown body can be included in a mathematical state x to make the physical evolution Markov. An admissible rule sees only observable information. One may instead use full histories with actions intervened on. Use a representation in which the transition for fixed command is independent of l. With a changed writer, take πˡ(h) to mean the command after running that writer on the given history. The derivative at fixed h then includes its change in memory. Independent latent randomness, if present, has the same law for all l.

Use Q⁰ for the return after forcing a command and then following π⁰, including its future updates. If using the physical realization as a state, evaluate the history rule conditional on it, then average over it. At fixed x let d_t and e_t be the first and second derivatives of πˡ_t at l=0. Put

    A_t(x,a) = Q⁰_t(x,a) − Q⁰_t(x,π⁰_t(x)),
    q_t(x) = Q⁰_{t,a}(x,π⁰_t(x)),         g_t(x) = q_t(x)·d_t(x).

Use the same underlying randomness to differentiate the actual path Xˡ_t at zero. Write X_t=X⁰_t and ξ_t=∂_l Xˡ_t at zero. Assume smoothness through second order along those paths and enough domination to pass two derivatives under expectation. For a physical state with a feedback map this gives

    ξ_{t+1} = (F_x + F_a π⁰_x) ξ_t + F_a d_t,          ξ_0=0.

One can put a varying initial actuator state into the rule or include its initial derivative. The following formula uses a common initial state.

    J(l)−J(0) = Σ E A_t(Xˡ_t,πˡ_t(Xˡ_t)),
    J′(0)     = Σ E g_t(X_t),
    J″(0)     = Σ E [d_tᵀ Q⁰_{t,aa} d_t + q_t·e_t + 2 ξ_t·∂_x g_t].          (1)

The first line follows from telescoping the old value on the changed visits. In its summand the function at l=0 is identically zero for every x. Its pure state derivatives vanish. Its first and second partial derivatives in l at fixed x give the first two terms of the bend. The two equal mixed derivatives give the last. A curvature in the physical state itself is already included in Q⁰. Adding it a second time would be wrong.

Change the rule just for command t, evaluating it at the history then present and feeding the issued command to the old rule afterwards. Call the return change S_t(l). Then the following identity is exact for finite changes too,

    J(l)−J(0)−Σ S_t(l)
      = Σ (E_{Xˡ_t}−E_{X_t}) A_t(x,πˡ_t(x)).                                  (2)

For smooth paths, division by l² and passage to zero yields Σ E ξ_t·∂_x g_t. This comparison is a diagnostic, not an extra objective. A different command when the changed state includes a new actor memory is part of the comparison. A single deterministic path need not identify either expectation in (2).

## 2. A smooth two-command obstruction

Start with command a, pay −a²/2 and land at x=a. The next command b produces a landing y=c x b and pay 2y−b². The unknown law is fixed for life. Starting at zero, change both commands to (ls,lt). The exact bend of the total reward is

    −s² − 2t² + 4cst.                                                         (3)

For c=1 and s=t=1 the bend is +1. Either command alone loses. For c=0 every nonzero direction loses. The entire resting tape, including every trajectory with only one nonzero command, is identical in these two bodies. Even knowing the physical first derivatives at rest cannot tell them apart. A continuation score at the visited histories under the old rule can be exact in both.

The actor's parameterization matters too. With a=ls and b=lt x the same body has bend −s² because the change of b at x=0 is zero. For c=s=t=1 the finite change l=1 still pays 1/2. A nonpositive second derivative along a parameter direction cannot rule out an improvement at a distance.

Conversely, when c is the only unknown, one exact row with x b nonzero identifies c. With shared weights this can occur without any added randomness. With responses c₁ x²+c₂ xb+c₃ b², observations confined to x=b can only identify c₁+c₂+c₃. That is exactly the coefficient required for changing both commands together. The three individual coefficients can remain unknown.

More generally, for known-length stretches with independent scalar read error of variance v and predictable products u_i=x_i b_i, the signed normal equation has martingale noise Σ u_i ε_i and predictable variance v Σ u_i². If Σ u_i² diverges, the ratio Σ u_i y_i / Σ u_i² tends to c almost surely under a uniform conditional second-moment bound. To see this, the variance series of Σ u_i ε_i/(1+Σ_{j≤i}u_j²) is bounded by the integral of v/(1+s)². Martingale convergence and summation by parts give the claim. One must not condition the noise on the final adaptive list of commands. With a fixed design and independent Gaussian read errors this sum divided by v is exactly Fisher information. At u_i proportional to i^(−2β), the sum diverges only for β≤1/4, even though a nonzero exact row would have sufficed. Noise here describes an observation law, never a command added by the agent.

## 3. Only a directional second derivative of the body is needed

For a deterministic finite path, write its augmented evolution, including the known controller and its writer, as

    v_t = V_t(z_t,l),   y_t = f(v_t),   z_{t+1}=G_t(z_t,l,y_t),
    r_t = R_t(z_t,l,y_t),                     end reward g(z_T).

Here z_t includes all needed state, v_t is the input to the unknown physical map f and y_t is its answer. Let bars denote the composite functions after substituting f. Define ξ_0=0, ξ_{t+1}=D Ḡ_t[ξ_t,1] and p_T=∇g, p_t=∇_z R̄_t+(Ḡ_{t,z})ᵀp_{t+1}. All derivatives below are evaluated at the actual rows at l=0. With ξ_t fixed in the displayed quadratic forms,

    J″(0) = ξ_Tᵀ g″ ξ_T
            + Σ D²_{z,l} [R̄_t+p_{t+1}·Ḡ_t][(ξ_t,1),(ξ_t,1)].                   (4)

The second derivatives of z_t cancel by the adjoint recursion. In particular, after the first derivatives of the body have been supplied, the only extra physical derivatives needed in (4) enter as the single linear functional

    Σ_t λ_t·D² f(v_t)[s_t,s_t],
    s_t=D V_t[ξ_t,1],                 λ_t=∇_y(R_t+p_{t+1}·G_t).                (5)

All other terms come from the known maps, the lived rows, and first derivatives. This is the chain rule applied to (4). If the writer uses further unknown physical quantities, those too must be included in y. There is no guarantee that a learned physical model has the needed derivatives. For a random hidden body, a physical pathwise calculation is a contribution to the prior average, not a new observation of that average.

For a finite linear family of possible second derivatives, say that the extra scalar (5) is b·θ and the available exact physical constraints after the known parts are removed are Xθ=y. Under unrestricted coefficients it is identified exactly when b belongs to the row span of X. Indeed Xᵀa=b gives b·θ=a·y. Otherwise a vector in the kernel of X changes the answer and leaves every row fixed. If the law restricts the coefficients to a smaller family the condition is sufficient and remains necessary along every allowed two-sided null perturbation. For bounded deterministic errors |ε_i|≤u_i on the rows, the same read has error at most Σ |a_i|u_i. This includes first-order nuisance columns if they must be eliminated. It requires no particular decomposition into skills or visits.

## 4. Motion of the weights itself can identify the answer

Consider observed returns to a common physical phase. This is an analytical comparison between occurrences on one life, with no pause or command held for learning. The length can be one turn. Write

    x_{i+1} = F(x_i,W_i),      r_i=r(x_i,W_i).

Here r_i is the received pay over the stretch, and W_i can be the tuple of feedback weights actually used on its successive turns. F and r are the mathematical compositions of the true body and the feedbacks. We need not know their formulas to use the data comparisons below. Assume a common smooth response, a fixed local sequence of events, and convergence to (x₀,W₀) with F(x₀,W₀)=x₀. In this section the subscript 0 on a point denotes the limiting reference, not the first row.

Suppose I−F_x is invertible at that point. The implicit function theorem gives a local fixed state X(W) and stationary return per stretch J(W)=r(X(W),W). A freely drifting phase must first be represented on a transverse section or by relative coordinates. A unit eigenvalue in an unremoved direction can invalidate the claim.

Let D be the shared change, the same feedback change in each component of W. Write

    W_i−W₀=s_i D+u_i,       s_i≠0,  s_i→0,  u_i=o(|s_i|),
    δ_i=x_{i+1}−x_i,        p=(I−F_xᵀ)⁻¹∇_x r,        g=∇_W J(W₀).

Assume g·D=0. For δ_i=o(|s_i|) the exact second-order expansion is

    r_i−J(W₀) = ½ s_i² DᵀJ″(W₀)D + g·u_i − p·δ_i + o(s_i²).                   (6)

To prove it, change variables locally from (x,W) to (h,δ)=(W−W₀,F(x,W)−x). The coordinate change has a smooth inverse by the hypothesis on F_x. Let φ(h,δ)=r(x,W) in these coordinates. We have φ(h,0)=J(W₀+h) and φ_δ(0,0)=−p. Taylor expansion at zero proves (6).

Therefore the raw ratio 2(r_i−J(W₀))/s_i² identifies the bend when g·u_i=o(s_i²) and δ_i=o(s_i²). The ratio using r_i+p·δ_i needs only δ_i=o(|s_i|) with the same condition on g·u_i. An error Δp in p costs exactly 2Δp·δ_i/s_i². The correction is the change of the same linear place value at the ends. It telescopes over consecutive stretches.

For a single scalar weight there is no transverse term. Stationarity of all shared perturbations kills any shared offset. It need not kill a difference between the weights used on two turns. If the actor keeps writing inside the stretch, an offset of order s_i² between its different turns can be as large in pay as the entire bend being sought. No stationarity is needed if the full first-order term is known and subtracted. For a changing reader whose actual response to a perturbation includes a changing write, formula (4) treats that response exactly. Formula (6) estimates the specified direction in the tuple of observed feedbacks. Those directions agree only when their induced changes of commands agree to the required order.

**One sufficient rate.** If F contracts in x by ρ<1 in the neighborhood and X is Lipschitz in W, then

    ‖x_{i+1}−X(W_{i+1})‖ ≤ ρ‖x_i−X(W_i)‖ + Lip(X)‖W_{i+1}−W_i‖.

For |s_i| comparable to i^(−β) and steps O(i^(−β−1)), β>0, convolution with the geometric sequence gives δ_i=O(i^(−β−1)). Split at i/2 to bound the early exponential tail and use the local maximum for later steps. For 0<β<1 this is o(s_i²). For all β>0 it is o(|s_i|). This is a sufficient property of a life already lived. It prescribes no schedule.

## 5. Removing the unknown linear terms with actual rows

The limiting pay need not be provided separately. Subtracting two readings satisfying the preceding expansion, with |s_i²−s_j²| at least a fixed fraction of the larger square, cancels J(W₀). When δ_i and u_i cannot be neglected, use the observed geometry. Put v_i=(W_i−W₀,δ_i), t=(D,0). Suppose the unknown gradient of φ at zero lies in a known subspace N. Take N to be the entire space if no stationarity is known. For any finite set of observed rows, suppose coefficients a_i satisfy

    Σ a_i=0,      Proj_N Σ a_i v_i=0,      Σ a_i v_i v_iᵀ=t tᵀ.                  (7)

Then the bend is 2Σ a_i r_i for every quadratic φ. Conversely if a linear read with these coefficients is exact for all such quadratics, the three conditions follow by testing constants, linear forms in N and arbitrary symmetric quadratic forms. Under a bound K on the norm of the third derivative on the needed chords, and errors |ε_i| in the measured returns,

    |2Σ a_i (r_i+ε_i) − Dᵀ J″ D|
      ≤ (K/3) Σ |a_i| ‖v_i‖³ + 2Σ |a_i| |ε_i|.                                 (8)

This is Taylor's theorem. For a twice continuously differentiable response, shrinking neighborhoods, convergence of the moments to the displayed targets, and bounded Σ |a_i| ‖v_i‖² suffice, with Σa_i→0 and projected linear terms tending to zero separately. Coefficients depending only on the observed inputs are allowed. If the moments cannot be matched, the column-space test in Section 3 gives a pair of indistinguishable quadratic responses. The result concerns a common local law. An arbitrary path with one observation per unrelated region need not support this read.

There is a simpler cancellation when the motion stays in one direction. Let E=Σ_{i=n}^m s_i² over successive observations. Under (6), the raw total 2Σ(r_i−J(W₀))/E converges to the bend along tail intervals when ‖x_{m+1}−x_n‖=o(E) and g·Σ u_i=o(E). The first condition uses the exact telescope of δ_i. The second can also telescope when phase offsets are a common linear function of the net parameter change plus summably small error. A nonshrinking tail sum of the squared changes suffices for the first condition if the places converge. The argument is deterministic. It gives no statistical guarantee for arbitrary noisy returns.

## 6. Sharp limits of what variation reveals

All of these examples have smooth deterministic maps and known pay from an observed scalar landing. In the first two examples y denotes that landing, with pay y, and does not affect the next state other than as an observation.

* Let x'=a, take a_i=1/(i+1), x_i=1/i for i≥1 and let y=±[(1−a)x−a]. Both laws produce y=0 on the entire changing tape. The stationary response x=a gives y=∓a². Here δ_i is of order a_i². The unknown p differs. The order-o requirement for a raw reading cannot generally be replaced by order-O.
* With x'=a and a halving each turn, take x_i=2a_i and y=±(x−2a)². All observed rows and first derivatives at the rows agree. The stationary responses have opposite bends. Now δ_i is of order a_i and p=0. Knowledge of p cannot fix the missing direction.
* Without invertibility, take x'=x−x³, w_i=x_i tending to zero from (0,1) and y=(x−w)². Displacements are o(w²), yet every observed pay is zero and the fixed-state pay is w².
* Even with no state, let a two-turn pay equal w₂−w₁−w₁². The observed weights (s,s+s²) always give zero. The common direction (s,s) has bend −2. Compare the identically zero law. The transverse motion contaminates the entire signal.

These are identification obstructions, not proposals for an agent. Changing weights can supply the needed cross-products without randomness added to the actions. Whether it does so is a property of the observed motion and the shared law. A derivative calculation at a well-learned habit alone cannot certify the value of a different gait.

## Referee's clarifications

* Section 1: at an act on its limit, (1) needs a change that keeps the act feasible both ways. Otherwise the return has a one-sided first-order slope there, and the bend does not decide the matter.
* Section 5: taking N as the whole space makes (7) independent of the reference weights, so W₀ need not be known. The price is more varied rows.
