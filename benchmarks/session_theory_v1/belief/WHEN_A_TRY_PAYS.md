# When does a try pay? The rule that comes out of the pay

(Astra; checked by hand, bounds checked numerically on one steered case by the lead, not yet refereed.) Two ways of going on from the next restart: σ, new, and F, the present one. D is the pay of σ less that of F over the rest of life, a function of the unknown body. Before that, n turns of σ can be lived to find out, at a cost C against the best way that stays out. Going on with whichever way then looks better is worth max(E[D | what was seen], 0).

## If D is Gaussian under the belief

μ and V are the mean and variance of D now. Rows are Gaussian readings of the same unknowns, and the agent may choose its acts by what it has seen. After the n turns the variance of D left is V_n. Put

    B(μ, v) = √v φ(μ/√v) + μ Φ(μ/√v),        B(μ, 0) = max(μ, 0).

If V_n lies between l and u on every path, the worth Z of having found out satisfies, steering included,

    B(μ, V − u)  ≤  Z  ≤  B(μ, V − l).

**An agent that does best by its own belief cannot stay out if B(μ, V − u) > C.** If V_n is the same on every path the rule is exact for these two ways.

*Why.* Given the past, the next mean of D is Gaussian around the present one, with variance V − V', and V' is known before the row is seen. B is built so that adding a Gaussian step and taking its variance off leaves it unchanged. Follow it to the end. ∎

*What it says.*
- A way that looks worse (μ < 0) can still be worth trying. No bonus, noise or stage is added: it is the pay of being able to change one's mind.
- **Only doubt that the try can resolve counts,** V − V_n, and only doubt about the *difference in pay* of the two ways. Doubt about anything else is worth nothing.
- A belief falsely sure of D makes V small and stays out. A belief whose doubt is wide but false tries too much. This is where the measured false certainty (`DOUBT_AT_THE_EDGE.md`) reaches the acts.

*Check* (two unknowns, second act chosen by the first answer, 4 million draws): Z = .2420 ± .0002, bounds .2175 and .2722.

## For one actual body: only surprise about the difference in pay counts

(Astra; checked by hand, not yet refereed.) The earlier mending bound (`KNOWN_OR_WORKED_OUT.md`) compares the laws of whole tapes. For one exact body that ratio need not exist, and for our nets it is 10⁵ nats. It is not needed. Let D = L + R, L Gaussian under the belief as above and R the rest. The body is the actual one. After the n turns the mean of L has moved from μ to μ* and its variance has fallen by a > 0. Put

    z = (μ* − μ) / √a,        Φ̄(z) = chance that a standard normal exceeds z.

Then, with δ the agent's shortfall under its own belief, C_q and C_p the cost of the n turns under belief and truth, W = E_q √(max(a − A, 0)/(2π)) for paths that resolve a different amount A (W = 0 if all resolve the same),

    J(σ) − J(π)  ≤  −C_p + max(D_true − μ*, 0) + [ δ + C_q + E_q max(−R, 0) + W ] / Φ̄(z).

*Why.* B(μ, a) is the mean of max(μ + √a N, 0), N standard normal. That is at least max(μ*, 0) times the chance that N ≥ z. So if the agent rightly by its own lights declined, B(μ, a) was no more than the cost, and the promise it would have found, μ*, is at most the cost over Φ̄(z). ∎

**z is one number: how many of its own standard deviations the belief's view of the difference in pay would jump.** Misses about everything else, however large, do not enter. If the scale of the belief is itself unknown and shared, Φ̄ becomes a Student tail and falls much more slowly. A belief too sure about the difference in pay still fails: 1/Φ̄(z) is 6 at z = 1, 740 at 3 and 3.5 million at 5.

## Which doubt a try resolves: line and leftover

Let the body be f = Xβ + g, a line plus an unknown function g with prior variance K, both learnt jointly from the rows W. For any linear reading L of the body

    A_L = X_L − K_LW K_WW⁻¹ X_W,
    mean      K_LW K_WW⁻¹ y + A_L b_W,
    covariance of L and M      A_L P_W A_M' + K_LM − K_LW K_WW⁻¹ K_WM.

(P_W, b_W the line's covariance and mean after W; K_WW with its row noise.) Away from old rows the promise is the line's, and the doubts of line and function add. A new row takes C_DY²/C_YY off the variance of D. The line's share can be lessened by rows anywhere, the function's only by rows near where σ goes. The two shares of C_DY add before squaring, so they can help or cancel.

## A gait is not linear in the body

D is the pay of a long walk, and the body also decides where the walk goes. For a way ν with worth h of places, saved places ρ_t and l_t the tangent of [pay + h(next) − h(place)] in the next place, exactly

    J(ν) = start worth + Σ ∫ l_t dρ_t      (linear in the body)
           + curvature in the next place
           + Σ ∫ [pay + h(next) − h(place)] d(true places − ρ_t).

With D = L + R, R the last two parts, the rule becomes: staying out is ruled out if B(μ_L, V_L − u) > C + E[max(−R, 0)]. The last part of R is at most the swing of [pay + h(next) − h(place)] times how far the places move. **So a good h helps by making that swing small**, and small misses on old rows say nothing about it.

**The linear part can miss everything.** Pay 1 to stand at x = θ, then receive θx; or stay at 0 for 0. θ is Gaussian with variance 1. Every row is linear in θ, yet D = θ² − 1, whose best linear part is 0. Being told θ first is worth .484.

## What is open

- For a real gait the last part of R is unknown. That is the many-step part of the problem.
- Nothing here finds σ. It says when a named σ is worth trying.
- The rule is a consequence of doing best by one's own belief. It is not to be built in as a test the agent runs over a list of ways.
