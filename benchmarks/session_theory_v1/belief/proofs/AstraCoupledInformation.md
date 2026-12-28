# What the other life teaches, and what matching places can hide

The information calculation puts two lives on one hidden body. A Wasserstein distance can pair a place in one life with a place reached on a different body in the other. Both comparisons can be used together if we also account for how the relevant predictions are paired with places. A two-turn example below makes this extra term necessary even with smooth deterministic motion.

## One body and two histories

Use decision times t=0,…,T−1. Draw a body θ once. Given θ, put the two whole lives on a common probability space with their correct conditional marginal laws. For example, one can use independent policy coins and disturbances given θ. Other couplings are allowed. Denote the increasing history fields before each decision by X_t and Y_t, and their join by H_t. A join contains both records. The body itself stays hidden except for what those records reveal.

Let Z=Z(θ) be a square-integrable fact valued in a real Hilbert space, possibly a vector of reads. Fix it through the life. Write

    b_t = E[Z | X_t],    c_t = E[Z | Y_t],    h_t = E[Z | H_t].
    ‖U‖₂² = E|U|²,       B² = Σ_t ‖b_t−c_t‖₂².

All expectations include the body and the randomness of the lives. Variances below are expected squared errors, with the trace convention for vectors. In particular a drop in variance means the drop in expectation. A surprising observation can increase the variance conditional on its realized value.

Only the part of memory read by the action gap will enter. The application below assumes that its dependence on the history can be expressed through place and these predictions. The rest of the body can have arbitrarily many coordinates. One can apply a fixed linear read to Z throughout, so the information cost uses the units and directions of that read.

### The extra observation

Let I_X,t be the reduction in error from showing the second record to the first observer, and define I_Y,t in the other direction. By orthogonality of conditional expectations,

    I_X,t = E|Z−b_t|² − E|Z−h_t|² = ‖h_t−b_t‖₂²,
    I_Y,t = E|Z−c_t|² − E|Z−h_t|² = ‖h_t−c_t‖₂².

The triangle inequality gives

    ‖b_t−c_t‖₂² ≤ (√I_X,t + √I_Y,t)² ≤ 2(I_X,t + I_Y,t).       (1)

No density, observation noise or small change of belief is required. For (1) a coupling can be chosen separately at each time. The next assertion uses one coupling over time.

The factor 2 is optimal. Take a body consisting of two fair signs A and D with probability δ of disagreement, 0<δ<1. Let Z=(A+D)/2. The observers see A and D respectively. Their predictions are (1−δ)A and (1−δ)D. The join knows Z. Each reduction is δ(1−δ) and the squared distance is 4δ(1−δ)². The ratio to the sum of the two reductions tends to 2 as δ decreases to zero.

### Delay

Fix a nonnegative integer k and write s=(t−k)₊. Suppose h_s is measurable in both X_t and Y_t at each t. It suffices to retain this earlier joined prediction. The two entire earlier records need never be stored. For early t the hypothesis includes the initial joined prediction h₀.

    B² ≤ Σ_t ‖h_t−h_s‖₂² ≤ k ‖h_{T−1}−h₀‖₂² ≤ k E|Z−h₀|².    (2)

Here is a proof of the leading constant. In the Hilbert space of square-integrable random variables let P and Q be conditional expectation on X_t and Y_t respectively. They are orthogonal projections. For any orthogonal projection P, the map 2P−Id is an isometry because it keeps the projected component and negates its perpendicular component. It follows that

    ‖(P−Q)u‖₂ = ½ ‖(2P−Id)u−(2Q−Id)u‖₂ ≤ ‖u‖₂.

By the tower property and the retention condition, b_t−c_t=(P−Q)(h_t−h_s). This proves the first inequality of (2). The increments h_j−h_{j−1} are pairwise orthogonal because each has conditional mean zero given the preceding join. An increment at j occurs only for j≤t<j+k, at most k times. Summing its squared norm proves the second inequality. The last one follows by projecting Z−h₀ onto the final join.

Equality is possible. Reveal a fair sign Z at time 1 to the first observer and at time 1+k to the second, with h₀=0 and a long enough life. Exactly k predictions differ, each by a unit in absolute value. If the second observer never learns the sign, the sum grows by one per subsequent turn. A finite amount of information can stay missing for a long time.

An approximate version follows from the same proof. Without exact retention add

    (Σ_t ‖h_s−E[h_s | X_t]‖₂²)^(1/2) + (Σ_t ‖h_s−E[h_s | Y_t]‖₂²)^(1/2)

to the bound √k ‖Z−h₀‖₂ on B. Indeed the omitted term in b_t−c_t is (P−Q)h_s.

## How the information enters the continuation bound

Let π be the current updating rule, generating the first life. Let the competing rule generate the second. Use the same initial law. Q_t^π(history,a) is the expected return from forcing command a once, then running π with its own writes on that history. Specify π and its continuation also on histories reached only by the competitor. For simplicity take deterministic commands. Define the single-act improvement and its square root by

    m_t = max_a Q_t^π(history,a) − Q_t^π(history,π(history)),
    r_t = √m_t.

Assume the same function r_t(x,b) describes this read on both lives in terms of current place and posterior prediction. Allow the function to vary with t. On the pairs compared assume

    |r_t(x,b)−r_t(y,c)| ≤ L_x dist(x,y) + L_b |b−c|.           (3)

A bound on the level of the critic alone does not imply (3). If further internal state changes the gap, it needs its own term or inclusion in the read. Take the indicated return differences integrable and all displayed root mean squares finite.

Write x_t and y_t for the two places. For any coupling of the joint pairs (x_t,b_t) and (y_t,c_t) at each t, let D_x² and D_b² be the sums over t of their expected squared place and prediction distances. These comparison couplings need no path consistency once their two joint marginals are right. Let M²=Σ_t E_X m_t, q²=Σ_t E_Y m_t. By (3) and the triangle inequality across probability and time,

    q ≤ M + L_x D_x + L_b D_b.                                 (4)

For clarity, on the competing history let a_t be its actual command and j_t²=max_a Q_t^π−Q_t^π(history,a_t). Put j²=Σ_t E_Y j_t². Assume some common maximizing command on that history has quadratic growth of the gap at both π(history) and a_t, with lower bound κ/2 times squared command distance to that maximizer, κ>0. Strong concavity on a convex action set suffices. The root sum of expected squared distances from a_t to π on those same competing histories then satisfies

    e ≤ √(2/κ)(q+j).

The expected return advantage of the competitor is q²−j². Indeed Q_t^π(history,a_t)−Q_t^π(history,π(history)) is the conditional expected pay plus next continuation value minus current continuation value. Summing cancels the continuation values, with the terminal value included consistently and the same expected initial value. This calculation uses the correct conditional law on the competing histories.

If (4) yields q≤M+L_x G e+R, put α=L_x G √(2/κ). For α<1/2,

    competitor's advantage ≤ (M+R)² / (1−2α).                  (5)

To see this set v=q+j. Then q²−j²=(2q−v)v ≤ 2(M+R)v−(1−2α)v². Completing the square gives (5). Choosing a Bayes competitor gives the loss against Bayes. On the original common-body coupling, if D_x≤G e, one can use R=L_b B with (1) or (2). A bound only on the marginal distributions of places requires the next step.

## Keeping the marginal Wasserstein distances

W₂² is the infimum of expected squared distance over couplings of two specified laws. Put

    d_t = W₂(Law(x_t),Law(y_t)),    d = (Σ_t d_t²)^(1/2).

Suppose the available physical bound is d≤G e. One may take a separate optimal plan γ_t pairing x_t and y_t at each turn. Those plans can ignore θ and disagree about how to pair trajectories over time. The following proof keeps (1) and (2) on their original coupling. Only the comparison in (4) uses the new pairings.

Assume regular conditional distributions for the variables used in these pairings and measurable choices of optimal or arbitrarily near-optimal conditional couplings. One can instead use the joint-law infima described below, which require only the conditional distributions for completing a pairing. Assume the marginal place optima are attained, or take arbitrarily close plans and pass to a limit of the bounds.

Fix t and suppress its subscript. On the original coupling form the common prediction

    C = (b+c)/2.

This is an anchor for the comparison. It need never be observed by the agent. More generally any fixed convex combination C=λb+(1−λ)c works, including either endpoint. The useful property is

    ‖b−C‖₂ + ‖C−c‖₂ = ‖b−c‖₂.

### First option. Keep the optimal pairing of places

For the chosen γ define

    A_t² = ∫ W₂²(Law(C | x=u), Law(C | y=v)) γ(du,dv).

Both conditional laws come from the original common-body coupling. The integral is the least expected squared anchor difference when the two anchor marginals given each pair (u,v) are prescribed as Law(C | x=u) and Law(C | y=v). A potentially sharper alternative is the infimum of E|C₁−C₂|² over all pairings with (x,y) law γ and (x,C₁), (y,C₂) having the original laws of (x,C), (y,C). This latter formulation lets the conditional anchor laws depend on both places as long as the two prescribed joint marginals are preserved. The same proof works for either choice.

To construct the comparison, first pair the places by γ. Then pair the two conditional anchor values at those places. Finally complete the first side by the original conditional law of b given (x,C₁) and the second side by the original conditional law of c given (y,C₂). The resulting pairs (x,b) and (y,c) have their correct marginal laws. The triangle inequality on this new coupling gives, up to arbitrary approximation errors,

    ‖b−c‖₂,new ≤ ‖b−C‖₂,original + A_t + ‖C−c‖₂,original
                = ‖b−c‖₂,original + A_t.

Consequently D_x=d and D_b≤B+A, where A²=Σ_t A_t². In (5) take

    R = L_b (B+A).                                             (6)

Only the change in the pairing of the relevant prediction with place enters A. With C=b, for example, the first observer's prediction is the entire quantity being matched. Taking B from (2) still uses the one original joined history through time.

### Dual option. Preserve the common prediction

Pair the two conditional place laws at each single C and put

    d_C,t² = E_C W₂²(Law(x | C), Law(y | C)),    d_C² = Σ_t d_C,t².

Equivalently take the infimum of expected squared place distance among joint laws of (x,y,C) preserving both (x,C) and (y,C) marginals. Conditioning on C bounds every such cost from below by the integral. Completing a common C by near-optimal pairings at that C proves the converse. In particular d_C≥d, and d_C is no larger than the original root sum of squared place distances.

Complete the two prediction laws given their respective places and this same C. Now the middle difference C₁−C₂ vanishes, so D_b≤B and one can take D_x=d_C. Since d_C=d+(d_C−d), (5) holds with

    R = L_b B + L_x (d_C−d).                                   (7)

If an optimum is attained, equality d_C=d means precisely that there is a marginally optimal pairing of places preserving C at every turn. Agreement of the separate place and prediction distributions alone does not suffice. Taking the better of (6) and (7) is valid, since each separately bounds the same q. For a given original coupling one can also choose the convex anchor separately by time.

## How much of the body has to agree?

One physically common θ supplies the common Z used above. The projection proof itself only needs a common square-integrable variable with the claimed conditional means. For example, lives can agree on Z and differ on irrelevant body coordinates. When comparing two histories on an arbitrary coupling, preserve each marginal joint law of history and its own fact Z_X or Z_Y. Write

    F_t = E[Z_X | H_t],     J_t = E[Z_Y | H_t],
    b_t = E[Z_X | X_t],     c_t = E[Z_Y | Y_t].

The direct correction on this coupling is

    ‖b_t−c_t‖₂ ≤ ‖F_t−b_t‖₂ + ‖F_t−J_t‖₂ + ‖J_t−c_t‖₂.         (8)

The first and third terms are square roots of variance reductions for the respective facts. The middle is the size of E[Z_X−Z_Y | H_t]. Differences invisible even to the joined records need no charge. Equality of the joined predictions suffices for (1). For the delay proof the records must form one increasing join across time as well.

Here is a version of (2) for that more general coherent coupling. Suppose X_t retains F_s and Y_t retains J_s for s=(t−k)₊. Let P,Q be as in (2), with reflections R_X=2P−Id, R_Y=2Q−Id. Expanding the reflections and using retention gives

    2(b_t−c_t) = (F_t−J_t)+(F_s−J_s)
                 + R_X(F_t−F_s) − R_Y(J_t−J_s).

Since F_s−J_s is the conditional expectation of F_t−J_t on H_s, its norm is at most the latter norm. Apply the triangle inequality over time and count the two sets of increments as in (2). This gives

    B ≤ (Σ_t ‖F_t−J_t‖₂²)^(1/2)
        + (√k/2)(‖Z_X−F₀‖₂ + ‖Z_Y−J₀‖₂).

For turnwise pairings with no consistent histories, one can use (8) separately or use (6) and (7) with the original coherent coupling. Telescoping increments from different joins would require an additional argument.

## A two-turn failure of mixing couplings

The hidden fact Z is a fair sign. The first command a∈[−1,1] earns −ε(1−a)², with 0<ε<1/8. The only observed place on landing is x=ZU, with U equal to −1 with probability (1−a)/2 and +1 otherwise, independent of Z given a. This can be a deterministic body with a second, independent uniform coordinate fixed at birth and compared to (1−a)/2. The last command d∈[−1,1] earns

    (Z−x)d/2 − d²/2.

If the pay must be a known function of landings and acts, use (Z−x)d/2 as the last landing and subtract the known command cost. There is no subsequent decision.

In this example d denotes the last command. The current rule takes a=1, then d=0 on every history. Its first Q equals −ε(1−a)². At the second decision the posterior mean is b=E[Z | a,x]=a x, since x is a fair sign at every a. The current rule's last Q equals (b−x)d/2−d²/2. Thus both Q functions have curvature at least 2ε, and

    r₀ = 0,     r₁(x,b) = |b−x|/(2√2),     L_x=L_b=1/(2√2).

Along the current life x=Z=b, giving M=0. The best last command is (b−x)/2, yielding (1−a)²/8. The best first command is therefore −1, and the advantage over the current rule is 1/2−4ε.

The marginal place law is uniform for every first policy, so every marginal place distance vanishes and G=0 works. Both endpoint policies infer Z exactly from their command and landing. On the same body the two predictions agree at both times and both joined reductions vanish. Even k=0 works in (2). Combining this B=0 directly with the marginal G=0 would give zero loss in (5).

In fact, on the original coupling the last places are Z and −Z. Matching the places exactly requires opposite signs in the two copies. The conditional anchor laws at any matched place are point masses two units apart, so A=2. Preserving the anchor instead gives d_C=2. Both repairs yield R²=1/2. The true loss approaches this bound as ε decreases to zero. Hence the coefficient one on either correction cannot be decreased uniformly with the other terms held fixed.

The limiting example can also keep curvature fixed. Shrink the first command set to [−h,h], replace a by a/h in the landing rule and take first pay −ε(h−a)². For h small the endpoint policies again give the comparison, now with loss 1/2−4εh² and the same place and prediction constants. First-command curvature stays 2ε.

### Smooth deterministic motion

Take Z uniform on the unit circle in the plane. Given a∈[−1,1], rotate Z through angle π(1−a)/2 to obtain the observed x. Here π in the angle denotes the circle constant. Keep the first pay and use a last vector command d in the closed unit disk with pay

    (Z−x)·d/2 − |d|²/2.

Every initial command gives the same uniform place law. The observed (a,x) recovers the exact Z by the inverse rotation. Both joined reductions again vanish for every competing first command. The current rule takes 1 and then zero, with zero improvement on its own life and r₁(x,b)=|b−x|/(2√2) on general histories. Command −1 sends x to −Z and makes d=Z optimal on the last turn. Thus Bayes gains at least 1/2−4ε, while no command can earn more than 1/2 in total. These bounds coincide in the limit. An exact optimizing first command need not be −1 in this smooth version.

## Scope

The information and transport terms are bounds on total expected loss under the specified law. They do not give a conditional guarantee on every particular body or a procedure for recovering the comparison laws from one record. In particular a small physical gain measured only on marginal places leaves the extra term uncontrolled. If the square root of improvement depends on posterior spread, multimodality or other memories beyond the indicated prediction, the read in (3) must be enlarged or its approximation error charged. The orthogonal increment count uses one fixed fact through the life. A different target fitted at each turn has no such automatic bound.

## Referee's clarification

b and c are exact posterior means. If the learner holds a fitted memory instead, charge the distance between the two lives' fitted memories as its own term: at most the two fitting errors plus ‖b−c‖. Only the last is priced by information. The bound with delay k also asks that the learner hold what only the other life was shown k turns ago; its own life does not guarantee that.
