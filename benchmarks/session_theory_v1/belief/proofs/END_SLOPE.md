# What the slope at the end of a move tells us

A measured sign can grade an infinitesimal extension of a supplied move. It cannot determine the length of the next move. The most useful simplification is (6). With the same linear tests for the visit derivative and the critic, one value solve gives the projected correction for every supplied direction. Section 6 shows why averaging an episode of misses does not by itself give a low-noise grade.

## 1. The return derivatives

Take H paid turns with a fixed initial law, a fixed rule p at its current weights w, and a supplied direction d. Use a sufficient pre-command state X including the turn. Put the last value at zero. Carry all state that persists across physical resets. If the rule itself writes, its memory must be included when asking about the whole learner. For now differentiate only the held rule. The objective J is expected total pay.

Take a frozen function h of the state, with

    Y = r + h(next),      δ = Y − h(here),        e = h − V^p,
    m = E[δ | X] = (P_p − I)e.

P_p averages next-state functions under p. The mean command μ(w,X) has directional derivatives v, u of orders one and two. The raw command y = μ + σZ uses independent standard normal Z. Physical clipping belongs inside Y. Write g and −B for the first and second derivatives in μ of E[Y | X]. Assume differentiation under the expectations is justified. If the mean itself has a clipping kink, these derivatives in w need separate justification. In particular smoothing *after* the mean does not smooth the map into the mean.

Let ℓ = Z/σ. The first and second derivatives of the conditional log density of y at fixed y are

    s = ℓ′v,                t = ℓ′u − |v|²/σ².

Before command i put S_i = Σ_{j<i} s_j and T_i = Σ_{j<i} t_j. The first and second derivatives of the state law divided by that law are U_i = E[S_i | X_i] and W_i = E[S_i²+T_i | X_i]. The common start gives U₀ = W₀ = 0. Conditioning the prefix at the next state gives

    U_next = E[U+s | next],
    W_next = E[W+2Us+s²+t | next].                                      (1)

The cross term uses sufficiency of X. Differentiate the fact that J equals E h(X₀) + E Σ δ. The prefix density changes the state and the current conditional density changes the command. The slope and downward bend are

    G = J′  = E Σ [g′v + U m],
    K = −J″ = E Σ [v′Bv − g′u − 2U g′v − W m].                           (2)

Take all products within the same body before taking any belief average. In particular a mean-zero miss contributes no visit term when conditionally mean zero given the visit response. Its variance by itself gives no penalty in expected pay. With exact h, both terms in m vanish. The cross term in U g′v remains. At an unconstrained pointwise stationary rule, g=0 as well. There the curvature is the Gram form E Σ J_μ′ B J_μ. If B=κI it is κ times the squared-action metric. In general that metric measures how closely the actor can issue a supplied field. Rescaling reward changes both G and K and leaves that metric alone.

An example separates the two. At the first of two turns let a₁,a₂ have means u,v plus independent symmetric centred noises. Pay .18a₁−|a|²/2. The landing is x=θa₁a₂, θ a fair sign fixed for the body. Last pay is b·.8θx for a specified b=±1. At rest the first-turn physical landing x has the same distribution for each θ. With h=0 the last miss at fixed x therefore has mean zero and variance .64x² in either law, before conditioning on the earlier acts. The held-place promise is .18u−(u²+v²)/2. The true gain adds b·.8uv. Its top is (.5,b·.4), worth .045, versus .0162 along the squared-action direction. These are finite gains and also hold for bounded noises ±.1. This example conditions the miss on the physical landing alone. The act and landing together can reveal θ.

## 2. A one-row derivative without two derivatives through contact

At the actual state and command let Ŷ be a fixed one-step mean forecast including h. Write a=∇_y Ŷ, ζ=Y−Ŷ. For any pre-command vector a₀,

    ĝ = a + ℓζ,
    B̂ = −sym[(a−a₀)ℓ′] − (ℓℓ′−I/σ²)ζ.                                  (3)

The conditional expectations are g,B. Differentiate the Gaussian density on the error and once on the derivative of the forecast. Its first derivative must be valid in mean, for instance under absolute continuity on lines and integrability. The true Y may jump. The smoothed forecast gradient is a gradient of the issued function. A sign-dependent rule for escaping saturation during optimization can misread the derivative through a frozen continuation. For the next act clip(clip(1.2+y)+Z), with clip to [−1,1] and Z=±.1 equally likely, the actual continuation is locally constant at y=0. For next pay equal to next act, the outer clip passes a derivative of 1 only on the negative-noise branch. A sign-dependent backward rule at the inner clip that passes a positive incoming gain therefore returns .5 on average instead of zero. Applying it to the negative loss gradient and reversing the sign afterwards gives zero.

Equations (2) and (3) also work with U,W replaced by the raw prefixes S,S²+T in the sample. This follows by conditioning on X. Use the prefix before the current act. With undiscounted pay and a discounted forecast one can take h=γV on nonterminal states, using that same h at both ends of δ. Merely changing the next term changes the identity.

## 3. What a fitted visit derivative costs

Fix h and Û before evaluation. Set b₀=Û₀ and b_next=Û_next−E[Û+s | next] for the subsequent nonterminal states. Then

    E Σ [ĝ′v + Û δ] − G
        = E Σ (Û−U)m
        = −E Σ b e.                                                      (4)

The first equality conditions on X. For the second, substitute m=(P_p−I)e and shift the next e term forward one index, using (1). Either exact function suffices. A bare forecast derivative adds E Σ s(Ŷ−Y). With RMS taken over all paid turns and their laws, absolute bias per turn is at most

    min{ RMS(Û−U) RMS(m), RMS(b) RMS(e) }.

A slope of 100 per 1,000 turns has a bias budget of .1 per turn before sampling error. RMS(δ)=2 therefore gives RMS(Û−U)<.05 as one conservative sufficient condition. An error bound on m can be much smaller. The first-order sign at a supplied endpoint grades only an infinitesimal continuation. The functions J(t)=t−κt²/2 all have derivative 1 at zero and require different finite steps. A changing direction does not follow a single unimodal curve.

Two turns suffice to reverse the sign. Let A=±1 with mean t, first pay .5A, next state A, last pay −A. At t=0 the first score is A, U on the last turn is A. The age-only projections h=0 and Û=0 give +.5 instead of −.5. Here b=−A and e=A at the last paid state. One turn with a common start has no visit error. A separate selection trap needs only one turn. For y standard Gaussian, pay −y²/2 has derivative sample −y at mean zero. Taking d=−y on this very sample gives y², although the true derivative for every fixed direction at zero vanishes.

## 4. The same finite tape in two forms

Let x be a fixed column of state features, y its actual successor with y=0 at the end. In this section y denotes features only. Define a linear directional read ℒ_d of a row outcome Y, either sY or the corrected ∇Ŷ′v+s(Y−Ŷ) with forecasts additive in the row outcomes. Hold projection coefficients fixed inside ℒ_d. With all sums on the identical rows define

    A = Σ x(x−y)′,     t_d = Σ ℒ_d(y),      A′j_d = t_d,     Û = x′j_d,
    A k = Σ xδ_h,      f = h + x′k.                                       (5)

Assume the systems solvable. The first equation is the weak form of (1) with the next-state contribution scaled by its actual occurrence. The second is the value correction for the held rule. Multiplying j_d′A k in the two orders gives

    Σ [ℒ_d(r+h⁺) + Û δ_h] = Σ ℒ_d(r+f⁺).                                  (6)

Thus the same value correction works for every direction. With h in the span this is the linear temporal-difference solution with current targets. If the old h already makes Σ xδ_h zero, the proposed additional net gives zero correction in this scheme. A penalty or a changed sample changes the equations. If one uses sδ_h instead of s(r+h⁺), subtract the same s h on the two sides. These choices agree in population and can differ on a finite tape. In population with exact weak balance, E Σ bx=0, so in (4) the RMS of e can be replaced by its best approximation error in x.

Equation (6) is an equality of fits. It does not bound their population error. With frozen h, p and features the terms in A and its right side can be added row by row. When p changes, even the distribution of states changes. For a logging mixture with marginal ν at each age, put w=d_p/ν, L=wU and R=p/β for the current raw act and its actual logging law β. Under coverage and sufficient state,

    w_next = E_log[Rw | next],      L_next = E_log[R(L+w s) | next].

They start at 1 and 0 with a common start. The population slope uses E_log Σ R(w s+L)δ_h. The equations follow by testing against an arbitrary next-state function and changing measure. R alone generally corrects only the act. Estimating the target rule on the grading rows is a further issue.

## 5. The size and the fit of the visit derivative

Conditional projection in (1) and E[s | X]=0 yield

    E U_next² = E U² + E s² − E(U_next−U−s)².                              (7)

A joint squared loss over both ends of this equation has the wrong minimum. Sum over transitions with U₀=U_end=0, including the final merge. Along the candidate cU the loss is

    Σ E s² + (c²−c) Σ E(U_next−U)².

This follows by expanding the squares and using (7) at c=1. It is minimized at 1/2 unless the trace is identically zero. For example repeat the two-turn example with first pay .75A, and append a single merged state with a zero payoff. At t=0 the true U is (0,A,0). Fit (0,cA,b) jointly. Over the two transitions into the merged state the loss is (c−1)²+c²+b². Adding the terminal edge with fixed terminal trace zero adds b². Either way the slope with h=0 is +.25 instead of −.25. Conditional regression with a fixed parent or weak balance avoids this shrinkage.

A centred conditional operator bound gives a sharp variance statement. At every consecutive pair suppose f(next) ↦ E[f(next)|X] contracts the centred L² norm by at most α<1, with E s_i²≤I. Then

    E U_i² ≤ I min{i,(1+α)/(1−α)}.                                      (8)

The prefix martingale and projection give iI. For unit centred f at the next state put a=‖E[f|X]‖₂. Pair f with U+s, and subtract its conditional mean when pairing with s. The result is at most a‖U‖₂+√(1−a²)√I. Now a≤α and aC+√(1−a²)≤C with C=√((1+α)/(1−α)). Induct and use the dual norm. For sharpness take uniform binary X, next A=±1 with p(a|x)=(1+αax)/2 and score √(I/(1−α²))(A−αX) from exponential tilting. Recursion (1) gives E U_i²=I(1+α)/(1−α)·(1−αⁱ)².

For conditional standard deviation of δ at most 2, H=1,000 and I=.54, the martingale component Σ U(δ−m) has standard deviation at most about 80.5 when α=.5, or 202.6 when α=.9. Neither is the variance of the entire grade. For C_i=ĝ′v+Ûδ and L_i=E[Σ_{j≥i} C_j | X_i], the exact variance is Var(L₀)+Σ E Var(C_i+L_next | X_i) by the martingale decomposition, for sufficient X. Unconditional RMS of δ alone does not prove the conditional premise.

A fading physical impulse need not imply a fading score. With X_next=(X+B)/2, B a fresh fair bit, X₀=0, each past bit remains exactly recoverable. For score 2B−1, U_i=S_i and E U_i²=i. The first bit still moves X_i by only 2^(−i). A Lipschitz miss can be insensitive to the early bits even though U itself is large.

## 6. A moving critic and the delivered gain

Let h_i be the function before row i, including the rule, state normalization and memory on which it depends. Denote w_i=(h_{i+1}−h_i)(X_{i+1}). For ordinary pay the exact identity is

    Σ_{i=a}^{b−1} r_i = Σ_{i=a}^{b−1} (δ_{h_i}+w_i) + h_a(X_a) − h_b(X_b).   (9)

Add Σ[ρ_i+(1−γ)h_i(X_{i+1})] to the right if the logged miss uses r_i−ρ_i+γ h_i(X_{i+1})−h_i(X_i). With identical initial readings and zero terminal, differences of frozen sums are differences of real returns path by path. Two different critics can assign different readings even at a common fixed start. Moving levels can absorb the entire expected gain. Restoring the writes and endpoints restores the return noise. A random start with a predictable baseline can remove the between-start component. In a sure body with first coin A=±1, pay 2A each turn and h=0, RMS of the miss is 2 and the standard deviation of the sum is 2H.

A separate zero-mean control can help. At fixed start with the raw actuator noises Z_i the only randomness, take b_i before each draw and let Q_i(Z_i) be conditional expected remaining pay of the actual program, including its later writes. Put R°=Σ(r_i−b_i′Z_i). Its mean is correct and

    Var R° = Σ E Var[ Q_i(Z_i)−b_i′Z_i | past ],
    b*_i = E[ Z_i Q_i(Z_i) | past ].

These are the martingale increments of total pay with known centred controls subtracted. Using b_i in place of b*_i costs Σ E‖b_i−b*_i‖². Additional independent randomness contributes its own increments. This grades the actual program only. A counterfactual continuation is a different question.

Finally let a move x along a fixed line have predicted gain P=x ŝ, true old slope s and delivered expected gain D. With K=−J″,

    2(P−D)/x² = 2(ŝ−s)/x + ∫₀¹ 2(1−t)K(tx) dt.                            (10)

The left side is not a curvature estimate without slope accuracy at scale x. If observed delivery loses another L to moving targets, add 2L/x². Even at exact delivery, the rule η_next=η/[2(1−D/P)], step η ĝ, can stall forever. In one place let J(a)=−a²/2, a₀=1, ĝ=−3a and η₀=1/24. Then D/P=1/3−η/2 and η_next=η/(4/3+η). Every move helps, but Ση≤1/6, so a∞=∏(1−3η)≥1/2. This costs at least 1/8 per turn forever. Keeping the first speed tends to zero loss. With exact slopes and uncorrected misses from separate exact critics both expected sums are zero, giving D_read=0, a halving speed and the same lower bound at η₀=1/4.
