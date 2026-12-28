# How far a fitted claim reaches

This note uses reward values, so a cost with the opposite sign requires the corresponding sign change. It distinguishes three readings of a fitted critic.

* The **mean** at an unobserved point can depend on a common starting rate.
* The **uncertainty** left in a contrast is a projection under a stated law.
* The **option** of doing something else after staying is a difference of future pay. It can be positive even if the physical transition on staying is completely known.

None of these is determined by either of the others.

## 1. A triangular fit on a field

A parent input p includes the place, physical age, written memory and issued command. At a current life budget, keep the tape fixed. Use clocks h=1,2,…, each with factual parent p_i, reward r_i and written child z_i⁺. This reuse requires the conditional row and memory update to be independent of a change in the remaining budget given the included inputs. Terminal value is zero.

At each h let m_h be the starting function, G the n by n Gram matrix of the proposed field correction on the n parents, and k_p its column of covariances with the query. The same formulas allow a joint field for the features of a head affine in the action, with a known effort term outside that field. For an empty tape use the starting function. Otherwise define

    y_i = r_i + V̂_{h−1}(z_i⁺) − m_h(p_i),
    Q̂_h(p) = m_h(p) + α_h(p)′ y.                                                (1)

The child head is the one just solved at the preceding clock. The held action has its own target. Replacing it by a state value for a different policy would require an additional action correction.

For a fixed known level, α=G† k_p. For a free intercept write e=1/n times the vector of ones, H=I−1e′, D=(HGH)†. Then

    α = e + D(k_p−G e).                                                         (2)

These expressions give minimum squared disagreement, with ties broken by minimum function norm in the kernel Hilbert space. For (2) eliminate the intercept by subtracting the mean, then project onto the span of the centred parent representatives. Its Gram matrix is HGH, and its covariance column for the query minus the empirical mean is H(k_p−Ge). Add back the mean of the labels. This proves (2), since DH=D. Existence of every finite output follows by induction for a finite-valued direct child read. This gives no uniform bound in h.

The Gaussian conditional mean interpretation needs the observation law asserted in that interpretation. A dependent sequence of fitted targets does not supply independent field observations. In particular conflicting labels at a duplicate input cannot all be noiseless observations of one function. A pseudoinverse still computes the specified fit. Distinguish this calculation from conditioning on the physical row.

The free intercept gives α′1=1 everywhere. At zero covariance with the tape the correction is a common fitted level. A prior m_h=hc disappears exactly after the first row at every h by induction. Anchoring instead keeps a specified rate, which must move with the origin of pay. If the rate is c+Z with independent common variance v in the same output units as G, the coefficient of a common shift of the starting mean in one fit is

    1 − (k_p+v1)′(G+v11′)⁻¹1 = (1−k_p′G⁻¹1)/(1+v 1′G⁻¹1).                       (3)

Use nonsingular G here. This follows by multiplying G⁻¹1 by the rank-one update. If the uncertainty is in a rate used h times, the corresponding **value** variance for the common part is h² times the rate variance. The two intercept conventions are endpoints of a genuine modelling choice.

## 2. A common rate is a strong premise

In a locked context with reward c+g(x) each turn and a centred Gaussian field g revealed exactly on the first use, h c is an honest starting mean. The conditional value of the stream is h times the conditional mean rate. The exact repeated row yields the label h times the realised rate, and (1) with an anchored level gives precisely the field conditional mean. This does not require a rollout.

In an unknown body, the Bayes value at a specified full belief is a decision value. Writing E_B for the current conditional expectation, one has

    V*_h = E_B V_told,h − I_h,       I_h ≥ 0.

The benchmark on the right knows which body was drawn. In a single state with a fair unknown sign, matching the sign pays 1 and the first outcome discloses it. The told value is h, while V*_h=h−1/2. The price of ignorance is already present at one place with no drift. The Bayes value includes learning.

A sharper condition holds at iid reset boundaries with H turns per episode and bounded per-turn range R. Put ρ̄ equal to the posterior expectation of the told optimal episode rate. Let e_j be the infimum expected per-turn loss to told on **one episode** after j feasible preparation episodes. With N episodes left, the loss K_N=NHρ̄−V*_{NH} obeys

    H e₀ ≤ K_N ≤ H [ jR + (N−j)e_j ],         0≤j≤N.

For the lower bound use the first episode. For the upper bound prepare once and repeat the prepared episode program on independent resets, ignoring additional information if necessary. Approximate infima by feasible programs. Thus e_j→0 implies K_N/N→0 by taking j fixed first and then large. If V*_{NH}=NH c on even an unbounded sequence of N, then c=ρ̄ and e₀=0. With attainment one common first-episode program is told-optimal almost surely. Conversely such a program suffices by repetition. A shared limiting rate does not price the missing finite-clock option.

## 3. Range and the evidence available for it

For a stated physical law, admissible evidence for a parameter ℓ is the joint law of the actual observations, conditioned on the action at each step,

    Π_t(dℓ) ∝ Π₀(dℓ) ∏_i P_ℓ(d reward_i, d landing_i | history_i, command_i).

Here the product denotes successive likelihoods with a common dominating measure where available, or ordinary conditioning on the observed records in a singular model. A predictable policy with no extra private information about the body contributes no extra parameter likelihood. A known deterministic repeat supplies no new evidence. An impossible observation refutes the law.

For a supplied linear read U=L F of a body field F with covariance C, the induced covariance is L C L′. This may be nonlocal or have negative entries. A law of one-step facts alone does not justify setting the range of an optimal value field to that of landings. Real 100-turn pay is an observation about that behaviour, with selection and overlapping labels to be included. An already fitted bootstrap target is not additional evidence. For example if a hit Y has probability p, a fitted child contrast u can give the centred news u(Y−p). Even reporting the correct variance u²p(1−p), the expected Gaussian negative log score on this moving target is a constant plus half the log of that variance. It decreases without bound at u→0. A likelihood of the original observation has no such incentive. A parameter-dependent invertible transformation must also include the change of measure.

No near score identifies an arbitrary cross-covariance. Let all near observations reveal G and the far rate be c+ρG+√(1−ρ²)Z with G,Z independent standard normals. All ρ give the same near data, even with adaptive actions confined there, and the same far marginal. The conditional mean at the far point differs. An independent smooth bump supported away from the tape has the same obstruction. A connection between a tested range and an untested contrast must come from a stated link.

## 4. Transfer and remaining uncertainty in one comparison

Let Y have covariance G, and a queried contrast U have variance v>0 and covariance column d with Y. Use D=G† for fixed level, or D=(HGH)† when only HY is observed. Write η=d′Dd/v. In the jointly Gaussian model at fixed design, the mean change is d′D(Y−E Y). Its mean square is vη, and the conditional variance left is v(1−η). Indeed the residual is orthogonal to all the observed linear readings and is independent of them by Gaussianity. Pointwise

    |mean change|² ≤ vη (Y−E Y)′D(Y−E Y).

For adaptive designs the unconditional law of total variance continues to hold. The sampling variance conditional on the realised design alone need not be vη. For fitted pseudo-observations the geometry remains valid but its interpretation as conditional uncertainty needs a law. A common multiplicative scale τ² on every covariance leaves the mean weights and η unchanged. Varying one component relative to a separately scaled component can change both.

There is a distinct sharp statement about a starting mean f. In the field Hilbert space let g represent the contrast, and P project onto the observed span, centred if appropriate. Then v=||g||² and η=||Pg||²/v. Assume the starting function is in that space, modulo a free constant for a contrast annihilating constants. Write Δf=⟨g,f⟩. Holding the labels fixed, the part of the starting contrast surviving the fit is

    s=⟨(I−P)g,f⟩,
    |s−(1−η)Δf| ≤ √[vη(1−η)] ||f−g Δf/v||.                                      (4)

In fact Pg−ηg is orthogonal to g and its squared norm is vη(1−η). Take its inner product with the component of f orthogonal to g and apply Cauchy–Schwarz. Equality is possible in that direction. For an aligned starting mean exactly the fraction 1−η survives. The assertion concerns a specified mean function. Gaussian sample paths need not belong to its Hilbert space.

For a single absolute prediction of variance v and fixed anchor, the coefficient of the common starting mean is 1−k′G⁻¹1. One has (k′G⁻¹1)²≤(1′G⁻¹1)vη. With G=I_n and v=1, k=1/n times the vector of ones gives coefficient 0 and variance left 1−1/n. Conversely k=(1,−1)/√2 padded with zeros gives coefficient 1 and variance left 0. Both joint covariance matrices are positive semidefinite. A map of the coefficient measures sensitivity to the starting mean, not the remaining variance.

## 5. Clock growth and the surviving rate

Fix the tape and the kernel. For a fixed child read let P_h map a function of the next input to its linear interpolation from the **actual** child rows, using the weights of (1). With a common anchored starting mean h c, the rate sensitivity d_h=∂V̂_h/∂c satisfies

    d₀=0,     d_h=h(1−P_h1)+P_h d_{h−1}.                                        (5)

For a differentiable optimal head use the weights of the current optimal command by the envelope identity. At a tie the result applies on a differentiable selection or one side with the corresponding active head. The formula for action scores before taking the current optimal read uses their own weights. If the kernel, the tape or a label correction varies with c there are additional terms.

If P is fixed, d_h=h1−Σ_{j=1}^h P^j 1 by induction. With nonnegative substochastic weights this is the expected number of turns after the interpolation mass first leaves support, counting a loss at the initial fit as h remaining turns. This is an interpretation of the algebra. It is not a claim of a physical transition to better places. When P1=(1−p)1, 0<p≤1, the coefficient per remaining turn is

    d_h/h=1−(1−p)[1−(1−p)^h]/(hp).

It tends to 1 even when one fit leaves very little of the anchor. Over L exact transitions followed by zero interpolation weights, d_h=(h−L)₊. A closed exact loop has zero sensitivity. A free intercept with any nonempty tape has zero sensitivity by (2).

For two commands the change of their difference due to an error δ in c is δ times their difference in d_h for a fixed linear fit. For piecewise differentiable heads integrate the sensitivity along the change. If everything else is right, the shortfall from a flipped comparison is at most the absolute change of this difference. Sum those shortfalls on the actual walk and cap by the life pay range when bounded. An irreversible fork between a previously priced stream and an unseen stream can approach h|δ| on either side by putting the known rate just inside the mistaken estimate. An error by a factor f corresponds to δ=(f−1)c only in a fixed origin of pay.

For free-level weights, P1=1. The exact operator norm in oscillation (maximum minus minimum) is

    δ(P)=½ max_{i,j} Σ_l |P_il−P_jl|.

The row difference sums to zero. Subtract the minimum from an input of oscillation one and put one on its positive coefficients, zero on the others. This proves both bounds. Across clocks the exact norm for fixed heads is δ of the product. For a nonlinear optimal head, integrate the active weights on the segment joining two input vectors when the envelope rule applies. Nonnegative weights are sufficient for nonexpansion. A strict contraction bound must persist over products to control the cumulative effect of repeated forcing. Unequal row sums also move the common level and this oscillation argument alone no longer suffices.

## 6. When rough interpolation is stable

For distinct nonsingular observations and a new query p, invert the joint Gram matrix, calling its inverse Q. A block inverse gives anchored weights −Q_{pi}/Q_{pp}. Thus all such weights are nonnegative with sum at most one precisely when Q has nonpositive off-diagonals and nonnegative row sums, for all query rows in the joint design. In matrix terms this is a symmetric diagonally dominant M-matrix. The free weights add

    (1−α′1) G⁻¹1 / (1′G⁻¹1)

to the anchored weights α. They too are nonnegative if the same conditions hold on the training Gram inverse.

For C(x,y)=exp(−|x−y|) on the line, in units of the range, an exterior query uses the nearest endpoint with weight exp(−gap). A query between consecutive neighbours at distances l,r uses only those two with weights sinh(r)/sinh(l+r) and sinh(l)/sinh(l+r). Multiplication by G verifies both formulas because exponential decay through a neighbour factors the covariance to every point beyond. Both weights are positive and their sum is at most one. These conclusions concern the scalar field. A field evaluated via signed action features requires its own checks.

### A compactly supported counterexample

The normalized autocorrelation of the tent (1−|x|)₊ is C(r)=1−1.5r²+.75r³ up to distance 1, C(r)=(2−r)³/4 from 1 to 2 and zero beyond. Take the consecutive tape 0→.1→.3 with pays 1,0 and a free intercept. The child matrix has rows (0,1) and (−31/19,50/19). Indeed the last weight is

    1/2 + [C(.2)−C(.3)] / [2(1−C(.1))] = 50/19.

The state-value difference of the two training parents in temporal order obeys x_h=1+(31/19)x_{h−1}. Compact support does not control growth.

### Two tapes in a plane for the exponential kernel

Use Euclidean distance in exp(−distance). For the anchored fit take three consecutive parents at the vertices of an equilateral triangle of circumradius t=.1, then a final child at its centre. The child matrix has two unit shifts and last row (w,w,w), w=exp(−t)/(1+2 exp(−√3 t)). The sum is 1.012148709… . Its polynomial λ³−w(1+λ+λ²) is negative at 1, hence a root exceeds 1. A constant pay different from the anchor excites this mode. All weights are nonnegative.

For the free level take the consecutive tape

    (.1,0) → (0,−.1) → (−.1,0) → (0,3) → (0,.1).

The child matrix has three unit shifts and a last row (A,B,A,D) solving Gα+λ1=k and 1′α=1. Numerically it is (.51297647,−.05274402,.51297647,.02679108). Here is a sign check that needs no eigensolver. Put p=exp(−√.02), q=exp(−.2), t=exp(−√9.01), d=exp(−3.1), f=exp(−2.9) and U=(1+q)/2. Eliminate A by 2A=1−B−D. The sign of B+D is the sign of

    (1−t−d+p)(q−2p+U) + (1−p−d+t)(f−t−p+U).

The denominator is the positive determinant of the Gram matrix of the second and fourth representatives after subtracting the average of the first and third. Enclosing p,q,t,d,f in (.868,.869), (.818,.819), (.049,.050), (.045,.046), (.055,.056) bounds the expression above by −1.772×.0075+.137×.0485<0. The polynomial

    λ⁴ − A − Bλ − Aλ² − Dλ³

is 2(B+D)<0 at −1. Its positive leading coefficient gives a root strictly below −1. A left eigenvector of this root kills the constants and has a nonzero last coordinate. Thus the tape pay (0,0,0,1) excites exponential growth of contrasts. Both examples embed in higher dimensions. Empirical stability on a particular design can still be genuine.

## 7. The option of acting differently later

Use one objective throughout. Specify a reference program p, including what it would do at future written memories. Write U^p for its true conditional pay to the end, O^p=V*−U^p, and

    A_h^p(a)=E_a[r+U^p_{h−1}(z⁺)]−U^p_h(z).
    Q*_h(a)−Q*_h(p)=A_h^p(a)+(P_a−P_p)O^p_{h−1}.                                (6)

The second line follows by substitution. A_h^p(p)=0 but the stay command retains P_p O^p_{h−1}. Changing reference to q on the same augmented state changes the option by −D_h and the advantage by P_a D_{h−1}−D_h, where D_h=U_h^q−U_h^p. The total remains correct. To keep comparing a against p after changing coordinates to q, the right side becomes A_h^q(a)−A_h^q(p)+(P_a−P_p)O^q_{h−1}. A fixed learning program includes how it will change its weights. If a different policy is frozen at each child, the discrepancy E_p[r+U_new(next)]−U_now generally does not vanish.

For a fitted critic write A_j=V̂_j−Q̂_j(p), e_j=Q̂_j(p)−E_p[r+V̂_{j−1}(z⁺)]. Then

    Q̂_h(p)−U_h^p = E_p Σ_{i=1}^{h−1} A_{h−i}(z_i) + E_p Σ_{i=0}^{h−1} e_{h−i}(z_i).   (7)

Expand from V̂=Q̂(p)+A on the forced path. The first sum begins only after the first commanded act. With the exact Bayes critic the second sum vanishes. On L consecutive actual reference rows, replace e by the sampled disagreement. The two sums up to L−1 then give Q̂_h(p) minus the L pays and minus V̂_{h−L} at the end, exactly. A fit may have zero disagreement at every training parent and leave the false promise entirely at that end. A small training residual does not turn it into an option.

On a closed known stay loop paying a, enforcing the true staying equation at each clock gives Q̂_h(stay)=ha+Σ_{j=1}^{h−1} A_j. With no better alternative this is exactly ha. If the best other supplied alternative has excess x_j=Q̂_j(alternative)−ja at clock j, the recursion gives Q̂_h(stay)=ha+max(0,max_{j<h} x_j). One correct mean read at the initial place constrains only the initial discrepancy. A closed loop in physical state need not be closed in memory.

### Checking that unfinished progress survives

Let an idle decision keep a zero fallback. A supplied opportunity costs one each time, pays b>0 on success this turn and each following turn, and makes no other change on failure except disclosing failure. Its fixed but unknown success chance is q with conditionally independent outcomes. With j failures, write S_j=E(1−q)^j>0 and p_j=1−S_{j+1}/S_j. At h turns left in the unresolved state,

    Q(stay) = O_{h−1}(j),
    Q(try)  = −1+p_j b h+(1−p_j)O_{h−1}(j+1),
    O_h(j)  = Σ_{i=0}^{h−1} (S_{j+i}/S_j) [p_{j+i} b(h−i)−1]₊.

Terms after impossible prefixes are zero. Moving an uninformative wait past a subsequent use costs nothing on failure and gains b on success. Thus any positive number of uses can be taken immediately. Its mean increments have the signs inside the positive parts. The unweighted expressions inside those brackets decrease because p_j falls on failure by the conditional variance of q divided by 1−p_j, until a possible terminal disclosure. No positive increment is missed by the formula. The actual action gap is Q(try)−Q(stay), usually less than the first increment above permanent retirement.

For b=600/90, h=90, p₀=.02, the following figures are in outlays.

| Law on q | Gap at birth | Gap after one failure | Maximum uses if failures continue |
|---|---:|---:|---:|
| .02 | 5.40750 | 5.38181 | 83 |
| Beta(1,49) | 3.96357 | 3.90840 | 72 |
| .05 with probability .4, else 0 | 2.38767 | 2.30034 | 45 |
| 1 with probability .02, else 0 | .13333 | −1 | 1 |

For a supplied opportunity taking L turns, let progress be observed and the first L−1 turns cost c_i≥0 each against zero fallback, with no other change in prospects or information. Abandoning forfeits progress. Completion starting now, net of all costs and including later choices, is worth X_h. If X_h>O_{h−1}(idle), then after each unfinished prefix of length l≥1 the same completion is worth X_h+Σ_{i≤l}c_i. Abandoning yields at most O_{h−l}(idle)≤O_{h−1}(idle) if idle opportunity value is nondecreasing in time left. This proves a margin at least the entry gap plus already paid cost. A pause preserving progress or new evidence changes the comparison. Under an always-aborting reference, a preterminal progress command has A^p=−c_i. All the preference lies in the written-child difference of O. Aliasing partial progress with idle can erase it from the first decision.
