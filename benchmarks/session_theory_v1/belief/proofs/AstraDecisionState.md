> Independent review: holds; matches a grid solution within 1e-5 for n = 1.

# A one-number regret memory and a long approach in the dark

One fixed body has an unknown orientation in an arbitrarily large output space. Its response varies continuously with position. A deterministic learner can identify the useful orientation from two different positive landings. Its regret value needs just one real number after the first positive landing. In one family of initial conditions every optimum pays for at least n strictly positive moves that reveal nothing. A single jump into the informative region is allowed from the start.

The state below is minimal for **reading D after every actual update**. The short-term predictor needed to issue a command is a separate object. In particular two histories can have the same D at every future place while making different predictions for a deliberately suboptimal command.

## A criterion when the unknown orientation can be removed

Suppose a public physical control z sets the next place and an information variable p updates deterministically to F(x,p,z), independent of the orientation of the observed answer. At fixed place and time left compare p and p′ by the values of D after every common finite string of public controls, including the empty string. Equality of all these numbers is the coarsest equivalence preserving D with writes based on public controls alone. Appending a control gives a well-defined write on the classes. Conversely any such write carries equal codes to equal codes after every string. This is an identity for proving minimality. It requires no construction of the strings by the actor.

A writer also allowed to see the answer may merge further if different answers tell it which class to enter. A common control producing a common answer and different next D forbids such a merge. In the example a single blank landing supplies this witness for every pair of distinct codes.

Here is a general source of deterministic information writes. Let φ(z) be a known vector in a finite-dimensional input space and let R be one fixed unknown isometry into the output space, initially uniform over orthonormal frames. The landing reveals y=Rφ(z). A second simultaneous control b predicts y and costs ‖y−b‖². Other pay and the next public place depend only on public controls and place. Assume b affects neither. Write P for orthogonal projection onto the complement of the span of the input vectors already measured, and M for R on that span extended by zero on its complement. The measured input-output pairs determine both.

    E[y | past,z] = Mφ,          min_b E‖y−b‖² = ‖Pφ‖² = u.
    P⁺ = P−(Pφ)(Pφ)ᵀ/u,         M⁺ = M+(y−Mφ)(Pφ)ᵀ/u       if u>0.

At u=0 leave both unchanged. To prove the expectation, reflect the as yet unmeasured input space while fixing the measured span. The conditional law is invariant and the unresolved contribution changes sign. Conditional on the observed rows, adaptive choices made from them do not break this symmetry. The outer products implement the exact extension on one additional orthogonal direction.

There is a stronger pathwise interpretation. With b=Mφ the residual is exactly RPφ. Its squared length is u on every compatible frame. The public rule can depend just on place, P and remaining life, so its realized pay is independent of the orientation. If the symmetric Bayes optimum is attained by such a rule, that same value is the worst-frame optimum too. The worst-frame performance of any competitor is at most its average over the uniform compatible frames, which is at most the symmetric optimum. This supplies a minimax guarantee even without a claim that the actual frame was sampled uniformly. A different Bayesian belief can of course support a different decision.

The informed value W has no orientation dependence since someone told R can cancel every prediction loss. If g(x,z) is all other immediate pay, the regret charge after optimizing b is

    W_h(x)−g(x,z)−W_{h−1}(z) + ‖Pφ(z)‖².

Add D_{h−1}(z,P⁺) to get the exact regret action value. No forecast of a random next orientation enters. If the matrices φ(z)φ(z)ᵀ span the symmetric matrices, all immediate charges together determine P, by Frobenius duality. For D alone the following example merges some of those projectors.

## A continuous physical law

Choose K≥1, c=1/(8K), place x∈[−K,1]. At every turn choose any landing z in the same interval and b in the output space. Put t=max(0,z). Two orthonormal vectors A,B are drawn once as a uniform frame and stay fixed. The observed answer and pay are

    y = t A + t² B,
    pay = t²+t⁴ − ‖y−b‖² − c(z−x)².

The new place is z. Life ends with zero continuation. There is no terminal challenge, switch of controls or speed limit. A nonpositive landing always gives the same blank answer. The charge of a jump increases quadratically with its distance.

Before a positive answer the optimal b is zero, so the best expected immediate pay is just minus movement cost. After a first positive landing r define

    U = (A+rB)/√(1+r²) = y(r)/(r√(1+r²)),
    V = (B−rA)/√(1+r²).
    y(t) = [(t+rt²) U + t(t−r) V]/√(1+r²).

Conditional on U the unknown V has zero mean and unit length. Therefore the first summand gives the optimal b. The remaining expected squared error is t²(t−r)²/(1+r²). Repeating r or taking a blank gives no further information. Any other positive landing gives V exactly by the displayed equation. Equivalently the determinant of the two input columns is rt(t−r). No independent repetitions or simulated rows enter this write.

## Exact D and the smallest recursive input

Let W_h be informed pay, V_h the best expected learner pay and D_h=W_h−V_h. Denote the empty information state by ∅. After the first positive r keep

    q(r) = (1−r)²/(1+r²).

Keep q=0 forever after a second distinct positive landing. This merges complete knowledge with having observed only r=1. For 0<q<1 the first landing is recovered by r=(1−q)/(1+√(q(2−q))). Thus q updates from the actual place alone. A blank leaves the code unchanged. A first positive t changes ∅ to q(t). A positive t different from a stored r sends q to zero, and a repeated r leaves it unchanged.

For every h≥1,

    V_h(x,q) = max(0,W_h(x)−q),        D_h(x,q) = min(W_h(x),q).       (1)

To prove this, consider the first positive landing still to be made. With r already observed its optimal expected immediate pay at t>0, including movement from the current x, is

    (t+rt²)²/(1+r²) − c(t−x)².

It is strictly convex on [0,1] because its second derivative is at least 2/(1+r²)−2c>0. Its value at 1 exceeds that at 0 by at least 1−c(1+2K)>0. Landing at 1 also makes the largest possible future pay, 2 every turn, attainable by staying there and using the measured y(1). The same argument applies to an informed learner with t²+t⁴ in place of the first term. Thus whenever a positive landing is made, the best first such landing is 1 for both learners. Their pay then differs by precisely q, once. From x≤0 the best path with no positive landing stays put and earns zero. At x>0 the immediate landing at 1 already gives positive expected pay. These facts prove (1).

At x=0 one has W_h(0)=2h−c. Consequently D_h(0,q)=q for every h≥1. Before any positive answer V_h(0,∅)≤2(h−1), so D_h(0,∅)≥2−c>1. This distinguishes the empty code and every q. At any x with h≥2 the common command z=0,b=0 produces the same observed blank and the same movement cost for all codes. It preserves the information and reaches this separating place. Any recursive D reader correct after every admissible command must distinguish these codes already at x, even if the current D is identical. The argument compares histories possible at the place in question. At h=1 the coarsest code for a scalar D alone is its current value.

This is minimality by equivalence classes. It avoids assigning a dimension to arbitrary real encodings. An exact finite list of states cannot represent the continuum of q. The distinction between D and a predictor matters at q=0. A learner who knows only y(1) and one who knows the whole frame can issue the same optimal landing at 1. At other positive landings their optimal b and their prediction errors can differ.

## Absolute values by scalar arithmetic

The following formulas also verify that the continuous optimum is attained. In noiseless problems an infinitesimal extra measurement can otherwise leave only a supremum.

For h≥1 let k be the smallest positive integer with k(k+1)≥c(1−x)²/2, capped at h. Then

    W_h(x) = max(0, 2(h+1)−2k−c(1−x)²/k).                          (2)

Indeed a first positive landing at 1 on move j costs at least c(1−x)²/j by Cauchy–Schwarz. Equality holds with equal increments provided the penultimate place is nonpositive, or j=1. Consecutive differences of 2j+c(1−x)²/j give exactly the displayed rule. For k≥2 minimality or the horizon cap implies c(1−x)²≥2k(k−1). Since c≤1/8 this gives 1−x≥k and ensures feasibility. For x>0 the rule gives k=1.

With an empty record V_1(x,∅)=0. For h≥2 put

    J(j,t) = 2j + c(t−x)²/j + c(1−t)² + q(t),       q(0)=1.
    V_h(x,∅) = max(0, 2h−J(k,t_k)).                                   (3)

Here k is the integer minimizer of J(j,t_j) between 1 and h−1. There is a scalar rounding formula below. To derive (3), the first positive answer on turn j has zero expected net gain before movement cost. By (1) the remaining value at t is 2(h−j)−c(1−t)²−q(t). Equal increments minimize the approach cost whenever feasible. A first positive answer only on the final turn cannot produce positive expected total pay.

For each j the unique t_j∈(0,1] solves

    c[(t_j−x)/j − (1−t_j)] = (1−t_j²)/(1+t_j²)².

The derivative of J in t at zero is at most 2cK−2c−2<0 and at 1 is nonnegative. The objective is strictly convex in t since q″(t)=4t(3−t²)/(1+t²)³≥0. Joint convexity in positive j and t follows from the quadratic perspective (t−x)²/j. Thus minimizing over t leaves a convex scalar function of j. To obtain its minimum over the integers, solve once for t₀∈(0,1),

    √(2c)−c(1−t₀) = (1−t₀²)/(1+t₀²)².

Clip √(c/2)(t₀−x) to [1,h−1] and round to the adjacent integer with smaller J(j,t_j), breaking ties toward the smaller j. This follows by differentiating in j, giving 2−c(t_j−x)²/j². For x≤0 the positive unconstrained stationary point satisfies the two displayed equations. For x>0 the derivative is positive throughout j≥1, so the clipped rule gives 1. Finally if k≥2, comparison at fixed t_k with k−1 gives c(t_k−x)²≥2k(k−1). This forces t_k−x≥k and the equal increments are feasible. Thus (3) uses an actual positive contact, without assuming an answer at t=0. Equations (1)–(3) determine D by the known physical constants and the code.

## Why the early moves pay despite teaching nothing

Take any integer n≥1. Set K=128n², h=7n and start at x=−K with no observations. A first positive answer by turn n would cost at least cK²/n=16n in movement alone. Even the informed gross pay over the whole life is at most 2h=14n. But equal increments to 1 on turn 3n and then staying there give expected total pay

    8n − c(K+1)²/(3n) > 0.

The penultimate place is negative. Refusing ever to use past answers also gives best expected pay zero, since every predetermined b has expected prediction loss at least t²+t⁴ at its specified landing. Thus positive pay requires using the answer.

Every optimum reaches its first positive landing strictly after turn n. For any chosen first positive t and time j≤7n, equal increments from −K are feasible because (K+t)/j>1. Strict convexity of the movement cost forces these equal increments in an optimum. Hence the first n moves are strictly positive, each costs pay, and the entire observed record through them is independent of the body. Only approach through physical space is necessary. The agent could have jumped to any informative point on its very first turn.

In fact the optimal path itself identifies the body. The first positive r lies strictly between 0 and 1 since the derivative of J in t at 1 is strictly positive from x=−K. At least one further turn remains, and the next optimal landing is 1. Those actual input columns have determinant r(1−r)>0. The recovery can nevertheless be ill-conditioned. Since n<k<7n, the root equation gives

    1/(64n) < c[(K+r)/k − (1−r)] = (1−r)(1+r)/(1+r²)² < 1/(8n).

For the lower bound use cK/(7n)−c, and for the upper bound use c(K+1)/(n+1). The factor (1+r)/(1+r²)² lies between 1/2 and 2. Thus 1/(128n)<1−r<1/(4n). Longer blind approaches in this family produce a pair of distinguishing observations that are increasingly close to linear dependence.

## The cost of approximating the write itself

A finite-state D writer that has only its code, public place, time and the current row cannot achieve uniform absolute error below 1/2 over all admissible controlled histories. This holds even on a single fixed frame. Start at 0 with at least four turns. For each of many distinct tiny positive r, land first at r and then return to 0, always taking b=0. Choose all r with q(r)>1−ε. Two of these histories, say r and s, have the same finite code at 0. Next land at r with the same b in both. The answer, payment and next place are identical. In the first history this is a repeat, so the next D is q(r). In the second the two input columns are independent, so D is zero. Any common prediction misses one by at least (1−ε)/2. Let ε decrease to zero.

The bound is sharp. Remember only whether a positive answer has ever been seen. Read (2)–(3) when empty and min(W_h(x),1)/2 after any positive answer. By (1) the latter is the midpoint of an interval covering all remaining possibilities. An additional exact predictor memory able to test rank changes the available information and escapes the lower bound.

There is also a continuity obstruction without any restriction on the number of real variables. Hold the last positive landing r fixed and let the first s tend to r through distinct positive sites in the same experiment. The whole observed tape converges continuously, but the target jumps from zero to q(r) at equality. A continuous read of the tape has the same lower bound on uniform error. This concerns all admissible histories, including exact repeats. It is compatible with small losses along particular controlled paths.

## A sharp error bound and what a single trajectory cannot teach

Specialize to the plane. Let J rotate by a right angle. Let A be a uniform unit vector and B=S J A, where the fixed sign S is independent of A and has probability p of being positive. The preceding symmetric case has p=1/2. Every first positive answer has the same law for all p. Indeed U above is a rotation of uniform A for each S, so S is still independent of U. The remaining unit vector is V=S J U. Its conditional mean has length |2p−1|.

Consequently the correct one-contact penalty at 1 is

    q_p(r) = 4p(1−p) q(r).

The expected gross gain at an arbitrary positive t after optimizing b is the convex combination of the symmetric gain and the informed gain, with weight (2p−1)² on the latter. The endpoint proof still applies. Replace q by q_p in (1) and in the last term of (3).

Suppose the actor and critic assume the symmetric law. Following the symmetric rule from a given r earns the same expected pay under every p. Until another positive answer its residual lies in the unknown unit direction with known length, and after reaching 1 it predicts that answer exactly. The loss to the correctly informed Bayesian rule, and the absolute error in D, are therefore bounded by

    q(r)−q_p(r) = (2p−1)² q(r).

At x=0 equality holds. From the empty record the bound is (2p−1)² because the first answer has unchanged law and the same uniform bound applies thereafter. There is no factor for lifetime. The uncertainty can be charged only once after the first positive landing. A uniform approximation error ε in that single penalty likewise changes the optimized value by at most ε and loses at most 2ε when optimizing the same perturbed objective consistently. This last assertion assumes exact recognition of the measured span and correct command means. Rounding a rank test without controlling its effect on the subsequent write is a different error.

There are two separate identification statements. Knowing the structural symmetry, the exact q and predictor update use only the actual landing and measured answer. Two independent input columns identify the entire response, with no need to estimate a distribution. Learning p itself from this one fixed frame is impossible in general. Prescribe a first positive landing r∈(0,1), then a blank at x=0. The target D there with life remaining is q(r) under p=1/2 and zero under p=1. The data so far have identical laws. Even arbitrary further physical measurements can reveal at most this one S together with A. For a common data collection rule the complete record law at p=1/2 contains the law at p=1 as a half-weight mixture component. If an estimate d of the earlier D has expected absolute error at most e under both laws, then

    e ≥ E_1 |d|,         e ≥ (1/2) E_1 |d−q(r)|,
    3e ≥ q(r).

The obstruction also affects commands. At x=0 with one turn remaining, p=0 and p=1 each give D=0 after the first r because the sign is known under either specified law. A common actor ignorant of which law applies has identical first-answer data under both. Its average pay over these two laws is at most the optimum under p=1/2, namely W_1(0)−q(r). It loses at least q(r) under one of the laws. The symmetric actor attains that bound on both. Even an exact scalar D cannot replace the orientation predictor for choosing b.

Thus complete identification of the body's responses can coexist with irreducible error in calibrating the earlier belief. The positive result assumes known input geometry, exact observations and a specified symmetry of the unknown frame. These assumptions provide the single-life write. Physical coverage alone does not establish them.
