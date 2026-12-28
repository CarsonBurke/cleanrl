> Independent review: holds. The n^(-3/2) margin is asymptotic (.39 of it at 5 moves, .85 at 80). One such error costs only about n^(-3/2). A constant share is lost only with such errors on a constant share of the layers.

# When a cost of ignorance reaches back across silent moves

By hand. The belief is over a single fixed body. All movement and sensing below are deterministic given that body. There is one ordinary greedy choice at each turn. The line of transport in the example belongs to the physics. The actor uses no schedule of exploratory acts.

There are three different requirements. Through the body, an early act must change an attainable later decision. In value units, the change must repay the act. Through a learned critic, the saving must be present in the **difference** of continuation estimates by the time that act is chosen. A lower bound on costs by itself gives no such guarantee.

## The comparison that has to survive

Write h for the full available history, including the place, uncertainty and life left. Let g(h,a) be expected regret this turn against someone told the body, with e(h)=inf_a g(h,a). Define

    Q(h,a) = g(h,a) + E[D(h⁺) | h,a],       D(h) = inf_a Q(h,a).

The posterior after a real read is used in h⁺. Let U be the continuation estimate used for the current comparison and write d(a)=E[D(h⁺)−U(h⁺) | h,a]. Conditional on h, the scores being compared are Q(h,a)−d(a). In particular, given one quiet act o, another act strictly beats it exactly when

    Q(h,o)−Q(h,a) > d(o)−d(a).

This also covers a silent deterministic transition, where the posterior stays fixed and only the physical place changes. For a set of undesirable acts with true margin m=inf_bad Q−D, a sufficient condition to exclude all of them under η-approximate minimization is

    U≤D on the relevant successors,       sup_bad d + η < m.

Indeed an approximately minimizing score is at most D+η, while every bad score exceeds it. With two-sided errors, replace the left side by sup_bad d − d(a*) + η for an attained true optimum a*. Common offsets cancel. If the actor only finds a local optimum, this needs a separate argument. In the example below the moving comparison has a strictly negative right derivative whenever the stated lower face calls for a positive blind act.

For a silent scalar transition x⁺=x+γa with a≥0 and cost ca², c>0, the exact strict test for leaving zero is

    sup_{a>0} [U(x)−U(x+γa)] / a² > c.

Here both U evaluations refer to the next turn. Equality permits a tie only when the ratio is attained. For γ>0 a negative right slope suffices. If the slope vanishes, the finite test remains valid.

## A continuous autonomous body

Fix a positive integer L and a life of L+1 turns. The same two controls a≥0 and u real are available every turn. There are no observation errors. Two hidden constants (θ,z) are uniform on the circle of radius √2. First take G=1. To study a rare useful coupling later, take G to be an independent bit fixed at birth with probability q of 1. The original case is q=1.

A line transports two real quantities. Its input is (w₀,p₀)=(1,0). At birth every other coordinate is zero. At each turn, update simultaneously for j from 1 to L, with 0<λ≤1,

    wⱼ⁺ = wⱼ₋₁,           pⱼ⁺ = λ pⱼ₋₁ + a wⱼ₋₁.

The line is observed. Three further observed outputs and the known cost are

    m⁺ = G w_L⁺,      y⁺ = z w_L⁺ + G θ p_L⁺,      r⁺ = θ w_L,
    cost = c a² + B(u−r⁺)²,                 B,c>0.

All these maps are polynomial. The source supplies the same pair on every turn. No threshold or test on a command, position or age appears in the plant or actor. The length of the life is chosen so the first arrival can be used once.

All outputs involving the hidden body vanish for the first L−1 turns. Every trajectory of controls during those turns leaves the entire posterior unchanged. The line can occupy a continuum of different places. On turn L the first arrival displays G and

    y = z + G X θ,           X = Σ_{i=1}^L γᵢ aᵢ,      γᵢ = λ^(L−i).

Only on turn L+1 does the output r⁺ display θ, after u has been set. A told agent attains zero on all turns by choosing a=0 and u=θ w_L. Its expected action regret g is therefore the conditional mean of the displayed cost. During the L movement decisions e=0 and u=0 is optimal. At the last decision a=0 and u is the posterior mean of θ.

For G=1, reflect the uniform circle in the observed direction. The conditional mean of θ is Xy/(1+X²) and its conditional variance is

    [2−y²/(1+X²)] / (1+X²).

For G=0 the mean is zero and the variance is 2−y². Since E θ²=E z²=1 and E θz=0, the expected last e before reading the arrival is

    F(X) = C + A/(1+X²) = B − A X²/(1+X²),
    A = qB,          C = B−A.

The angle of the exact observation matters. Its scale alone would not measure what it teaches.

## Exactly how far the benefit reaches

At decision i write x for the part of X already contributed and R for the remaining sum of γⱼ²/c, including this decision. Let W be the initial R. These are known physical and clock coordinates. Before decision i, x=λ^(L−i+1) p_{i−1}. With k=L−i+1 movement decisions left,

    R = k/c   if λ=1,     R = (1−λ^(2k)) / [c(1−λ²)]   otherwise.

One move sends (x,R) to (x+γᵢ a, R−γᵢ²/c). For the proof, any final X≥x costs at least (X−x)²/R in remaining movement by Cauchy–Schwarz. Equality holds exactly for aⱼ=γⱼ(X−x)/(cR) on the remaining stretch. The arrival thus has the exact value

    D_R(x) = inf_{X≥x} [(X−x)²/R + F(X)],       D_0(x) = F(x).

The notation D_0 here represents the conditional average before the arrival is read. The actual last critic is the conditional e after the read. This formula is for analysis. The critic below does not solve this minimization.

At the start, write v=X²≥0. The objective v/W+C+A/(1+v) is convex in v and has derivative 1/W−A/(1+v)². Hence

    S² = (√(AW)−1)₊,
    D_W(0) = B                                      when AW≤1,
             C + 2√(A/W) − 1/W                     when AW>1.

The optimal movement is uniquely aᵢ=γᵢ S/(cW). For AW>1 the entire saving over rest is A(1−1/√(AW))². A blind move is positive precisely when it has nonzero transmission and AW>1. Zero gains can also be included by continuity whenever W>0.

For λ=1 the effect can reach arbitrarily far. For λ<1, W stays below 1/[c(1−λ²)]. No length suffices if A≤c(1−λ²). Above that limit on A, sufficiently long lines justify moving, but the first command is proportional to λ^(L−1) times a factor tending to a positive constant. Not all reachable benefits yield a sizable early slope.

### A sharp failure of the lowest critic

Take λ=q=1 and B<c<BL. The everywhere-low critic U=e is a Bellman subsolution, meaning U≤inf_a(g+E U⁺). It gives no reason to move on any of the first L−1 turns. On the arrival turn the best comparison from rest is ca²+B/(1+a²), uniquely minimized at zero because c>B. The loss is B, whereas the optimum is 2√(Bc/L)−c/L. The ratio diverges with √L. For L=2, B=1 and c=9/8, a single silent turn already separates the two, with losses 1 and 15/16.

The failure can be much subtler. At rest with at least two movements left, write R′=R−γᵢ²/c. The exact margin against wasting this one move is

    m = D_{R′}(0) − D_R(0).

For λ=1, fixed positive A and k large, m is asymptotic to √(Ac) k^(−3/2). For fixed λ<1 with A>c(1−λ²), the first margin is of order λ^(2L−2), by differentiating the active branch with respect to R.

These are sharp one-sided tolerances. On the next blind layer alone replace the exact value by min(D_{R′}(x), D_R(0)). Leave later layers exact and set the current and earlier layers to e. This remains a Bellman subsolution. The next-layer maximum error over x≥0 is exactly m because D_{R′}(x) is nonincreasing in x. At zero the quiet act now ties for best. Every act's clipped score is the minimum of its exact score and ca²+D_R(0), both at least D_R(0). Lower the clipping constant by any sufficiently small positive ε and zero becomes the unique minimizer. A sup error barely above the margin can erase the first move even if every later layer is exact.

## A small lower critic that transports a learned consequence

A terminal bound on the **mean** cost F is sufficient. Suppose a fit or known structure gives

    C₀ + [b−g x−d x²]₊ ≤ F(x)     for every x≥0,
    C₀,g,d≥0,       dW<1.

Here g is a scalar coefficient. Define on the blind layers

    v_R(x) = b−g x−d x² − R(g+2d x)² / [4(1−dR)],
    U_R(x) = C₀ + [v_R(x)]₊.

Use the true e at the final guess and zero after death. There is no search over future controls, observations or beliefs in this readout. For d=0 the entire transport is a linear slope and the intercept change −R g²/4. For d>0 the curvature also changes with remaining transmission.

For one movement with gain γ, put R′=R−γ²/c. Direct completion of a square gives

    ca² + v_{R′}(x+γa) − v_R(x)
      = c(1−dR)/(1−dR′) · [a − γ(g+2dx)/(2c(1−dR))]².

Taking the positive part on both value terms preserves the inequality since movement cost is nonnegative. On the arrival move the actual expected e is F, at least the proposed boundary. Thus U is a Bellman subsolution everywhere on these layers. In particular U≤D by induction.

At a silent move with another blind decision to follow, the greedy choice must leave zero **iff**

    γ>0,       g+2d x>0,       v_{R′}(x)>0.

Sufficiency follows from the negative right derivative. If the last condition fails, zero attains the constant floor at no expense. If either of the others fails, the square or independence from a makes zero optimal. With strict movement cost it is then uniquely optimal. The silent objective is the maximum of two strongly convex quadratics in a, namely ca²+C₀ and ca²+C₀+v_{R′}(x+γa). The square identity proves the second one has positive curvature. Consequently every local minimum is the unique global minimum.

At the actual arrival use F in the comparison. If x>0 and A>0, write X=x+γa. The derivative with respect to X divided by 2X equals

    (c/γ²)(1−x/X) − A/(1+X²)².

This increases strictly from a negative value to a positive limit. There is one minimum and no other stationary act. At x=0 the derivative before division vanishes at zero even when Aγ²>c and small moves help. In the useful regime of the exact face with L>1, the earlier positive acts ensure x>0 on arrival.

### A single slack pays for the whole stretch

Put S₀=Wg/[2(1−dW)]. Assume b−g S₀−d S₀²≥0. Before the arrival, the greedy moves on U follow

    aᵢ = γᵢ S₀/(cW),        x = S₀(1−R/W).

Indeed at these x the center of the square has the displayed value. Along that succession,

    v_R(x) = b−g S₀−d S₀² + R S₀²/W² ≥ 0,

so clipping leaves every equality needed for the minimizer intact. On the arrival move greed with the true expected e can only improve the loss compared with taking the same final movement formula. Consequently

    0 ≤ J_greedy − D_W(0) ≤ F(S₀) − [C₀ + b−g S₀−d S₀²].

The proof bounds the actual policy cost above by S₀²/W+F(S₀) and the optimum below by U_W(0). There is one slack at the delivered consequence, with no factor of L. The statement needs a globally valid lower face and a consistent readout across the stretch. It does not license treating a sample of F as a lower face.

### Exactly optimal for the whole useful regime

Let AW>1 and take S as in the optimum calculation. Use C₀=C. For f(x)=A/(1+x²) set

    p=2S/W,       d=(1−S²)₊/W,
    b−g x−d x² = f(S) − p(x−S) − d(x−S)².

Here g=p−2dS>0, dW<1 and Wg/[2(1−dW)]=S. The face is a global lower bound. In fact

    f(x)−f(S)+p(x−S)
      = (x−S)²/W · (2Sx+S²−1)/(1+x²).

For x≥0 the last fraction is at least −(1−S²)₊. Taking the positive part of the lower face is safe because f≥0. The slack at S is zero, proving exact greedy performance. For AW≥4 the affine face alone suffices. For 1<AW<4 the downward quadratic term makes the face globally valid without killing the initial slope. At AW≤1 staying still already attains the optimum from rest.

### If the fit gets the scale wrong

Suppose the same formula uses Â=αA>0 with ÂW>1. The moving part of the readout is unaffected by any constant C₀. Holding the face through the blind moves and using the true comparison on arrival gives

    J_greedy ≤ C + (√α+1/√α)√(A/W) − 1/W.

This follows by substituting Ŝ²=√(ÂW)−1 into Ŝ²/W+F(Ŝ). When AW>1 the excess is at most (√α+1/√α−2)√(A/W). It is second order in a small relative scale error. This performance estimate uses the shape of the true family even when a fit is not low.

To certify a low value with C fixed one needs Â≤A. If instead the standstill loss B is fixed, the whole function is B−A x²/(1+x²). Â between A and B then gives a lower function by taking C₀=B−Â. Optimism about the usefulness of the read means a larger possible useful fraction in that parametrization.

### Coefficients learned from one adaptive record

Here is one case in which real earlier rows can supply the coefficient, without independent resampling of the body. Treat the line as the remaining stretch of a longer life. Its G is an as-yet unobserved coordinate of a fixed exchangeable bit vector of length M, independent of (θ,z). Suppose all earlier evidence about the vector consists of the values at m distinct coordinates with k ones. Indices can have been selected adaptively from previous displays and unrelated observations. No particular sequence of inspections is prescribed.

If the vector has exactly K ones, every still-unobserved coordinate has conditional probability q=(K−k)/(M−m). This follows by permuting the remaining coordinates while fixing the entire record, including its chosen indices. The same argument works at a stopping time with m<M. If only a support bound K≤K_max is known, then

    q ≤ q̂ = min(1,(K_max−k)/(M−m)).

Indeed conditional on the observed record and on K the same permutation argument applies, then average over K. The law of the line now gives a **certified lower** mean consequence B−B q̂ x²/(1+x²). The coefficients above with Â=B q̂ and C₀=B−Â can be read directly from two running counts. If ÂW≤1, then AW≤1 too and the lowest critic e stays still optimally from rest. If ÂW>1, use the transported face. When K is known the action is exact in either case. With only an upper bound use the misspecified-scale performance bound when A>0. For A=0 the extra cost is at most Ŝ²/W. If the true q is unavailable even for the comparison on arrival, use the expectation under the same q̂ there. It selects the final proportional move for that fitted law and attains the displayed cost bound with equality under the true law. The posterior mean used to guess θ after G is displayed does not depend on q.

This is a structural learning result conditional on whatever evidence the life has actually produced. It does not require that any such rows have occurred. A repeated display of the same coordinate does not increment m. Preferential access to unobserved coordinates through information correlated with their values would break the permutation argument.

## Rare usefulness and what a single life cannot supply

When q is known, the previous formulas already use its correct conditional weight. With λ=1 and q small, a positive move requires L>c/(qB). For a general rare event, an expected saving confined to it is at most its conditional probability times a bound on its conditional saving. A comparison that charges the whole saving on every trajectory can reverse the decision.

When q is absent from the available information, the blind rows give no evidence about it. There is a sharp obstruction. Compare q=0 with q=q₁>0, same physical equations, and put A=q₁B, Y=√(AW)>1. Suppose side information before the arrival is common to the two experiments. All movement choices are then common under a coupling, since even the last movement precedes the first informative read. Allow each policy the optimal guess after the arrival. For a common X, movement cost is at least X²/W. The two excess losses are at least

    X²/W,          X²/W + A/(1+X²) − (2Y−1)/W.

Their maximum is minimized exactly at X²=(Y−1)²/(2Y−1), where they agree. The second term decreases up to X²=Y−1, while the first increases. Proportional movements attain both lower bounds and the correct guess after seeing G does not need q. The sharp worst-prior excess is therefore

    (Y−1)² / [(2Y−1)W].

Private randomization cannot improve it by convexity in X² and Jensen. When AW=4 this is A/12, one third of the entire benefit A/4 available in the useful prior. This is an identification limit for a controller supplied only the common information. A specified correct prior distinguishes the two experiments from birth.

A single actual disclosure gives one G. Seeing that same bit on later turns gives no new sample of q. With m genuinely independent such coordinates of a fixed body, exposed without selection bias, the chance of seeing no active one is (1−q)^m. To see one with probability at least 1−δ requires m≥ln(1/δ)/[−ln(1−q)] for 0<q<1. This count cannot be applied to repeated observations of a shared latent bit.

## What TD can and cannot certify

A one-step target at the arrival is the realized conditional e, whose expectation is F. Even in the all-useful case at rest, it equals B(2−z²). For c>B the true cost with one movement left at rest is B. The sample exceeds B with probability one half. Replacing the value by that sample can destroy the lower bound. An observed positive or negative residual need not have the sign of its conditional mean.

With no transfer across ages or places, one forward pass through distinct time-indexed rows cannot carry this last target back to earlier choices. Under simultaneous exact one-step updates from e on the full layers, each sweep carries the boundary through at most one further formerly zero blind layer. Even perfect estimates for the last k blind decisions give no incentive on a preceding turn whose next estimate is still the identically zero layer. A backward computation using the full record after arrival cannot change the actions already issued. The lower face above bypasses this limitation only when the consequential information needed to set its coefficients is available **before** the relevant move.

For a changing learned critic, let U_t be the current stored value, H_{t+1} the continuation predictor actually used in choosing the act, and U_{t+1} the value after the update, all evaluated at their indicated actual histories. Define conditional quantities before each act,

    ρ_t = inf_a (g_t(a)+E_a H_{t+1}) − U_t,
    η_t = g_t(a_t)+E_{a_t} H_{t+1} − U_t − ρ_t,
    Δ_t = E_{a_t}(U_{t+1}−H_{t+1}).

With zero terminal value, conditional expectation and telescoping give

    J−D_start = U_start−D_start + E Σ_t (ρ_t+η_t+Δ_t).

This includes drift from a changed writer or value fit. The comparison assumes the true conditional law, so model or action-score error must either enter η_t or be bounded separately. A held subsolution has ρ_t≥0 and U_start≤D_start. Those signs alone do not make the sum small. In the lowest-critic counterexample a single nonzero conditional residual at the arrival accounts for the entire paid loss before subtracting the unknown starting slack.

The transferable object in this example is a lower consequence of the current physical state with a certified way of transporting its slope. The analytic law of the line supplies that structure. A network that has merely fit the visited TD errors has no corresponding guarantee on silent alternatives.
