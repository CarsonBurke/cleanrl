# When does a try pay? The rule that comes out of the pay

(Astra; refereed: the main inequalities are right, steering included.) Two ways of going on from the next restart: σ, new, and F, the present one. D is the pay of σ less that of F over the rest of life, a function of the unknown body. Both are fixed ways, their own learning included. Before that, n turns of σ can be lived to find out. C is the belief's worth of the best plan that never tries σ, over the *whole* rest of life, less that of "n turns of σ, then F". Going on with whichever way then looks better is worth max(E[D | what was seen], 0).

## If D is Gaussian under the belief

μ and V are the mean and variance of D now. D is a fixed linear reading of the unknowns, rows are Gaussian readings of them with known noise, and the agent may choose its acts by what it has seen. After the n turns the variance of D left is V_n. Put

    B(μ, v) = √v φ(μ/√v) + μ Φ(μ/√v),        B(μ, 0) = max(μ, 0).

If V_n lies between l and u on every path, the worth Z of having found out satisfies, steering included,

    B(μ, V − u)  ≤  Z  ≤  B(μ, V − l).

**If B(μ, V − u) > C, every plan that is best by the agent's own belief tries σ at some point with positive chance.** It does not say when or for how long. If V_n is the same on every path the rule is exact for these two ways.

*Why.* Given the past, the next mean of D is Gaussian around the present one, with variance V − V', and V' is known before the row is seen. B is built so that adding a Gaussian step and taking its variance off leaves it unchanged. Follow it to the end, or for the lower bound to the turn where the variance left first falls below u; finding out more after that only adds. ∎

*What it says.*
- A way that looks worse (μ < 0) can still be worth trying. No bonus, noise or stage is added: it is the pay of being able to change one's mind.
- **Only doubt that the try can resolve counts,** V − V_n, and only doubt about the *difference in pay* of the two ways. Between these two ways, doubt about anything else is worth nothing.
- A belief falsely sure of D makes V small and follows the sign of μ: it stays out if the new way looks worse. A belief whose doubt is wide but false tries too much. This is where the measured false certainty (`DOUBT_AT_THE_EDGE.md`) reaches the acts.

*Check* (`bamdp/try_pays_check.py`: two unknowns, second act chosen by the first answer, 4 million draws): Z = .2420 ± .0002, bounds .2175 and .2722.

## For one actual body: how far the true difference in pay lies from the agent's view

(Astra; refereed, in the referee's simpler form.) The earlier mending bound (`KNOWN_OR_WORKED_OUT.md`) compares the laws of whole tapes. For one exact body that ratio need not exist, and for our nets it is 10⁵ nats. It is not needed. The body is the actual one, and D_true the true difference in pay of the two ways after the try. Measure both costs of the try against the agent π itself: C_q = J_q(π) − J_q(n turns of σ, then F), and C_p the same on the true body. Then

    J(σ) − J(π)  =  D_true − C_p,

    max(D_true, 0)  ≤  [ δ + C_q + E_q max(−R, 0) + W ] / Φ̄(z),        z = (D_true − μ) / √a.

Here D = L + R, L Gaussian under the belief with mean μ, R the rest; δ is π's shortfall under its own belief against "n turns of σ, then the better way"; a > 0 is any amount of variance of L; W = E_q √(max(a − A, 0)/(2π)) pays for paths that resolve only A < a; Φ̄(z) is the chance that a standard normal exceeds z.

*Why.* By definition the worth of finding out is δ + C_q at most. It is at least B(μ, a) − W − E_q max(−R, 0). And B(μ, a) is the mean of max(μ + √a N, 0), N standard normal, which is at least max(D_true, 0) times the chance that N ≥ z. ∎

**So what an agent can lose by staying is ruled by one number: how many of its own standard deviations the true difference in pay lies from its view of it,** counting only the doubt a try can resolve. 1/Φ̄(z) is 6 at z = 1, 740 at 3 and 3.5 million at 5. The number z contains the loss itself, so an agent falsely sure of the difference can lose a great deal although a try costs next to nothing.

- Misses about the rest of the body do not enter z. They can still enter through R and the costs.
- If the body differs from life to life, average the bound and not z. With z = 0 or 4 equally often the average of 1/Φ̄ is 15,800, and at the average z it is 44.
- If noise and weights share one unknown scale, Φ̄ becomes a Student tail. At z = 5 the factor is 130 for ν = 3 and 21,500 for ν = 18, but 3.48 million for ν = 90,000: a scale learnt over a long life gives no relief.

## A chain of small steps can stall although every belief is honest

(Astra; refereed, with the referee's corrections and tables.) Let a chain of further and further ways be given, its order fixed, with a chance to stop for good at each restart. S_i is the belief's best pay from stopping at link i, for the restarts left and without taking the chain up again. r_i is what the next link itself pays, b_i = E_i[r_i + S_{i+1}] − S_i the gain from one link only. The worth W of being free to go on is, exactly,

    W_i = max( b_i + E_i W_{i+1}, 0 ),        W = 0 after the last link.

**An agent that looks one link ahead stops wrongly exactly where b_i ≤ 0 < b_i + E_i W_{i+1}.** It never goes on wrongly. If b ≤ 0 at this link and every later one that can be reached, stopping is right.

*Example, no false certainty anywhere.* One body with 2d fixed standard normal numbers X_j, Y_j. At place j the act t shows Y_j cos t + X_j sin t and costs .06 sin²t/d. At the end one may take D = −1 + ΣX_j/√d or 0. t = 0 is the habit. For acts fixed beforehand all depends on s = Σ sin²t_j/d, the share found out:

| s | 0 | .27 | .5 | .601 | 1 |
|---|---|---|---|---|---|
| net gain | 0 | −.011 | −.005 | 0 | +.023 |

One place alone gives s of at most ½, so every change at one place loses, and so does every small change of all of them. **While the variance found out is below μ², finding out pays more than in proportion, so small looks lose where a full one gains.** An agent at the habit that climbs the slope of its present pay stays there. With freedom to stop half way the full chain is worth .035, .039 and .042 for d = 2, 4, 16.

*Which critic cures it.* A critic that is exact for the *present* way, habit afterwards, does not: at d = 2 every first act loses by it. **A critic of the *best later* way nearly does.** With two places a dip 3 degrees wide and .00003 deep is left at the habit, beyond which the worth rises all the way to a full look. With three or four places none was found (numerical, on a grid). So the fault lies in valuing an act as if nothing were to be made of its answer.

*When it is right to stop looking.* A plan that is expected to resolve a variance v̄ of D adds, however adaptive, at most

    [ √(μ² + v̄) − |μ| ] / 2  ≤  v̄ / (4|μ|).

So if every plan pays at least 1/(4|μ|) for each unit of variance it expects to resolve, staying is optimal. The first form is sharp over all laws of the answers and loose for Gaussian ones.

*Whole ways of living.* Live by σ for the rest of life with chance α, on one coin, and by π otherwise. The pay is exactly (1 − α) J(π) + α J(σ), so its slope is J(σ) − J(π) at every α. If instead each act is changed by its own coin, the slope at α = 0 sees only the single changes, and in the example they all lose (d = 2: the pay is negative until α = .295). What matters is that later acts are tied to earlier ones. This does not carry over by itself to small steps in a net's weights, and it does not supply the worth of σ.

*What the belief must hold for that worth.* Let D be −1 + Σ[ρX_j + √(1 − ρ²) Z_j]/√d, Z_j further unknown numbers. For every ρ all rows, however one acts, have the same law, and so has D. Yet turning all places gains .023 at ρ = 1 and loses .06 at ρ = 0. **What decides is how the answers of a change go together with the pay of what comes later.** Rows lived at the habit cannot show it here. It has to come from a link the belief already holds, a law of the body shared between places being one such link.

The stuck twin may be in such a valley, may rightly have stopped, or may be falsely sure. Nothing measured so far tells which.

## How many episodes would pay alone need?

(Astra; checked by hand and refereed.) Two ways of living differ in episode pay by ±Δ, the sign unknown and both signs equally likely. An episode's pay varies by s for other reasons, Gaussian and separate from episode to episode, and only episode pay is read. The best possible judge after N episodes, free to live any way in between, errs with at least this chance:

| | pays differ around a known middle | the habit's pay is known (usual after a long life) |
|---|---|---|
| least chance of error | Φ(−√N Δ/(2s)) | Φ(−√N Δ/s) |
| Δ needed to be right 95 in 100, N = 100 | .33 s | .16 s |
| N needed at Δ = .1 s | 1,083 | 271 |

If the start is always the same and nothing varies, one or two episodes do. If one ordinary row shows the sign, a reader who knows the link needs one row. So a belief about the body can buy speed. Where nothing at the habit tells the ways apart, living σ still settles it at the price above, and the belief is needed to judge *beforehand* that the try is worth it.

## A smooth family of ways instead of two

(Astra; checked by hand and refereed.) The ways an agent can live are the settings ψ of one actor, not a list. Let j_Y(ψ) be the mean pay of ψ after a row Y, ψ₀ the best setting before it, g_Y the slope of j_Y at ψ₀. Learning is worth E max j_Y − j(ψ₀).

- **Pay quadratic in ψ, no limits on ψ, bend −K_Y with K_Y > 0:** worth exactly ½ E[g_Y' K_Y⁻¹ g_Y]. If K is fixed and the slope is Aθ + b, that is ½ tr K⁻¹ A C_θY C_YY⁻¹ C_Yθ A'.
- **Otherwise, within a factor.** Let ψ lie in a convex set, and let the bend along every ray from ψ₀ in it stay between λK and ΛK, 0 < λ ≤ 1 ≤ Λ. With F(g) = the most of g'd − d'Kd/2 over allowed moves d, the worth lies between E F(g_Y)/Λ and E F(g_Y)/λ. *Why:* the move that attains F, shrunk by Λ, is allowed and earns at least F/Λ; the best move, shrunk by λ, is one F may use. ∎

**Here worth has no valley of its own.** With K fixed and Gaussian slopes it is in proportion to the variance resolved, so ten looks are worth as much as one that resolves the same. Small looks then pay whenever variance resolved per unit of cost is no worse for them than for large ones. That can fail: if a row shows θ only when two parts of an act change together, with loading x₁x₂, any small change only costs, though a full one pays. The stall further up has another source, a best way that small changes of view don't move: one at a limit, or a separate top.

**What breaks it is not knowing the bend.** Let |ψ| ≤ 1 and J = −(1 + Mθ)ψ²/2, θ standard normal. The best setting is 0 before, and the slope there is 0 whatever is learnt. Yet learning θ is worth E max(−(1 + Mθ), 0)/2, as large as M makes it. So slopes and their uncertainty are enough up to Λ/λ where the bend is known to within that factor. **When the slope stays 0, finding out is worth something exactly when, with some chance, an allowed way comes to look better than ψ₀.** A top that may be a dip is one case. A separate rise further out is another: J = −ψ²/2 + θψ⁴ on |ψ| ≤ 1 has a sure top at 0, and knowing θ is worth E max(θ − ½, 0) = .198. Which of these a real gait has is not known.

### When the row is also the next place

(Astra; checked by hand and refereed.) In walking, the row Y an act shows is where it lands. Let ψ₀(y) be the way of going on from landing y that the *old* memory would choose, j_y(ψ) the mean pay of ψ from y given the row, and h any learnt worth of places. The present act's worth, if one of the family is then kept, is exactly

    E[pay + h(Y)]  +  E[j_Y(ψ₀(Y)) − h(Y)]  +  E[max_ψ j_Y(ψ) − j_Y(ψ₀(Y))].

The first part is what an ordinary critic reads. The second is h's own misses under the old way of going on, of either sign. The third is what learning from this act is worth *against the old memory's rule at the landed place*. (If h was trained under a rule that already uses such landings, part of it is already in h, and the second part is lower by as much.) It is never negative and needs no bonus added.

Suppose the slope at ψ₀(y) is L(y)(θ − m), pay is quadratic in ψ with fixed bend −K, and no limit is met. Let Y be Gaussian jointly with θ, Y = y₀ + S^½ ξ, G = C_θY S^−½. The third part is ½ E|K^−½ L(Y) G ξ|². If L is affine in the landing, so that component i of L(Y)Gξ is a_i'ξ + ξ'B_i ξ with B_i symmetric, it is

    ½ Σ_ij (K⁻¹)_ij [ a_i'a_j + 2 tr(B_i B_j) + tr B_i tr B_j ].

The a part is the price with the place held fixed. The rest is what the moving place adds, and it can be everything: with L(Y) = Y = θ standard normal and K = 1, the fixed read gives 0 and the truth is 1.5. If K^−½ L changes by at most c for each unit of landing, the square roots of the true and the fixed price differ by at most c √([tr S tr G'G + 2 tr(S G'G)]/2).

**This is not yet what memory is worth.** In that example the place itself tells θ, so a rule with fixed weights that sees only the place, once trained for it, earns the whole 1.5. Let X be the place and Z whatever else is remembered. The best rule of X and Z beats the best rule of X alone, under the belief at the start of life and for slope a(X) + L(X)θ, by exactly

    ½ E tr K⁻¹ L(X) Cov(E[θ | X, Z] given X) L(X)'.

Only what the record tells *beyond the place* counts: the same place met with different pasts. This is for one choice made at X that does not change how X and Z came about, with K fixed and no limits met. Weights that learn during the life are part of Z.

**What is still missing for a gait:** whether the learnt h is right at those landings, and whether it gives the right L, that is, how the slope of later pay in the way of acting depends on what is unknown about the body.

### Following the slope of later pay along one lived path

(Astra; checked by hand and refereed, identity confirmed numerically on a small map.) L is the mixed slope of later pay in the actor's settings ψ and the body's unknowns θ. For a *fixed learning rule* it can be had exactly for the pay of the stretch that was lived, its chance draws held fixed. (The slope of *mean* pay needs an average over chance.) Let x hold the whole state, memory and optimiser included, w = (x, ψ, θ), F the next state and r the pay with acts and writes put in. For a direction u in ψ and d in θ push forward

    U' = F_w α,   V' = F_w β,   W' = F_x W + F_ww[α, β],      α = (U, u, 0),  β = (V, 0, d),   all 0 at the start.

For any p with p = 0 at the end, for example the slope of a learnt worth of places, and H = r + p₊·F, p₊ its value at the next turn, held fixed,

    u'L d  =  Σ H_ww[α, β]  +  Σ (H_x − p)·W.

With both sums this is exact for any p; dropping the last one is what a wrong worth of places costs. With p = H_x worked backwards it is 0. For all of ψ and *one* d, one forward pass of V and one backward pass do: ṗ = H_xw β + F_xᵀ ṗ₊ and Ld = Σ (H_ψw β + F_ψᵀ ṗ₊).

- **No other walk is needed, but the slopes of the true step are.** Foretelling the lived landings exactly need not fix them. Errors in the first and second slopes of the body enter, carried along by U and V, which can grow with the length of the walk.
- Contacts need the slope of the contact event itself.
- It is the slope for the rule that was in fact running at each turn, not for a later one put in its place.

So lived rows fix L only as far as the belief gets the body's slopes right. In `../THEORY.md`, slopes of a landing learnt from 10,000 old rows agreed with the true ones at cosine .43 to .70 only.

### What remains unknown on an exact tape is slopes, and one path does not show their worth

(Astra, `proofs/AstraMixedSlope.md`; refereed.)

- **Every body still possible repeats the old life exactly,** if rows are exact given what the agent sees (nearly so for HalfCheetah) and the same rule runs from the same start. So nothing is uncertain about the lived walk. What is uncertain is how it would have changed: the body's slopes at the lived places. The learnt function's covariance with a new row is 0 at each lived place, and its slope there need not be.
- **For a body linear in its unknowns, the slope g of the lived stretch's pay in the rule's settings is a polynomial in them,** with at most one factor a turn. The worth of a reading Y then has an exact finite formula. One derivative at the mean body gives it exactly if g is linear in the unknowns, or if the uncertain slopes at different turns are independent and Y bears on one of them. With g = Z₁Z₂ and Y = (Z₁ + Z₂)/√2 that derivative is 0 and the worth is ¼. The bound for the general case grows with the product of the slopes along the walk.
- **Contacts can hide the whole of it.** For pay max(ψ − Z, 0) at ψ = 0 the slope in ψ jumps as Z passes 0. Its derivative in Z is 0 almost everywhere, while the true link is −1/√(2π).
- **Lived rows cannot price a moved place.** If the rule moves the place to x = ψ, where pay is xM(ρX + √(1 − ρ²)Z) − x²/2, no lived row tells ρ = 0 from ρ = 1, and having read X is worth ρ²M²/2. That link must come from the belief.
- **Many readings before one choice** are worth the sum of the variance each takes off, given those before it. An exact repeat adds 0. When the choice itself changes from turn to turn, adding up full future worths is not valid.

**What I take from this:** following slopes along one path is exact mathematics and a poor way to build the agent here. It needs slopes the belief gets only partly right, it multiplies them over a thousand turns, and it can miss contacts altogether.

### The same price from value functions

(Astra and the referee; refereed, checked numerically on a hand-made two-turn body.) Start from a fixed place and memory. Let Y be a reading of the body, separate from later chance once the body is given, and f(Y) any function of it with mean 0 and variance 1. Along the walk to come let m_i be the belief's mean of f(Y) after i turns, m₀ = 0. For any fixed worth h of place and memory, 0 at the end, put

    k_i = m_{i+1} [pay_i + h_{i+1} − h_i].

Then **E Σ k_i = E[f(Y) J(ψ, θ)]** exactly. *Why:* the bracket is known by turn i + 1, so m_{i+1} may be replaced by f(Y) inside the mean, and the brackets add up to pay less h at the start. If the start, the belief there and Y do not depend on ψ, and the acts are part of what the memory holds, the slope of the sum in ψ is Cov(g, f(Y)), g the slope of *mean* pay. With K fixed and no limits, the worth of Y is ½ Σ_j |K^−½ Cov(g, f_j)|² over a full orthonormal set of f_j. The straight one alone gives a lower bound, exact when the mean of g is linear in Y.

**All candidate rows at once.** If Y = φ(z)'θ + noise, then Cov(Y, J) = φ(z)' Cov(θ, J), and with μ_i the belief's mean of θ after i turns

    Cov(θ, J)  =  E Σ (μ_{i+1} − μ₀) [pay_i + h_{i+1} − h_i],

exact for every h, with no slopes and nothing dropped. **In words: weigh each turn's surprise in worth by how far the belief has moved since now.** What moved the belief and what pay turned out to be are tied through the body, and this reads the tie.

**The same by slopes,** using Gaussian landings and the *mean* slope of [pay + h] over the landing, h's change through the next memory included. Three pairings are right: the belief's covariance *at that turn* with worth under the belief; *today's* covariance with worth for a known body, averaged over bodies; and today's covariance with worth under the belief if its slope is taken in the place only, *the next belief held still* (`ONE_CRITIC.md`). Today's covariance with the whole slope under the belief, which the lead first wrote here, counts the same knowledge twice. If θ is landed on exactly and paid at each of T turns, that gives T(T + 1)/2 for a true T.

**What must not be dropped or claimed.**

- *For the slope forms:* with h frozen, its miss is 0 at today's ψ, but the miss's *slope* in ψ is not. Turn 1 lands on θ, turn 2 pays ψθ, ψ₀ = 0: h = 0 is exact, every one-step covariance is 0, and Cov(g, θ) = 1. That is "what I learn on the way tells me how to act".
- One life has one body, so its rows alone show no covariance with θ. The means must come from the belief, or one must accept the slope at one body, which is right if J is linear in θ.
- Errors of a fitted value come in through how a change of rule moves the places visited. With no chance in the body, and little in the rule, that move is again close to a product of slopes along the walk. Noise must not be added to make it look better.
- The walk in J does not know Y. After a real reading the rule reacts to it even at the same ψ, and that is not in this price.
- A row that is also the next place moves the start, which this price alone does not cover. `ONE_CRITIC.md` does.
- There is one number per unknown weight, and one per weight and setting for the slope.

## Which doubt a try resolves: line and leftover

Let the body be f = Xβ + g, a line plus an unknown function g with prior variance K, both learnt jointly from the rows W. For any linear reading L of the body

    A_L = X_L − K_LW K_WW⁻¹ X_W,
    mean      K_LW K_WW⁻¹ y + A_L b_W,
    covariance of L and M      A_L P_W A_M' + K_LM − K_LW K_WW⁻¹ K_WM.

(P_W, b_W the line's covariance and mean after W; K_WW with its row noise.) Away from old rows the promise is the line's, and the doubts of line and function add. A new row takes C_DY²/C_YY off the variance of D. C_YY includes the new row's own noise. The line's share can be lessened by any rows that read the line directions D uses, the function's, if K dies off with distance, only by rows near where σ goes. The two shares of C_DY add before squaring, so they can help or cancel.

## A gait is not linear in the body

D is the pay of a long walk, and the body also decides where the walk goes. For a way ν with worth h of places, saved places ρ_t and l_t the tangent of [pay + h(next) − h(place)] in the next place, exactly, with h = 0 at the end of life,

    J(ν) = start worth + Σ ∫ l_t dρ_t      (linear in the body)
           + curvature in the next place
           + Σ ∫ [pay + h(next) − h(place)] d(true places − ρ_t).

Do this for both ways, each with its own h and saved places. With D = L + R, R the difference of their last two parts, the rule becomes: staying out is ruled out if B(μ_L, V_L − u) > C + E[max(−R, 0)]. For each way the last part is at most Σ_t swing of [pay + h(next) − h(place)] × total variation between true and saved places at turn t, a sum that grows with the turns. **So a good h helps by making that swing small.** Small misses at the present way's places say little about places only σ visits.

**The linear part can miss everything.** Pay 1 to stand at x = θ, then receive θx; or stay at 0 for 0. θ is Gaussian with variance 1. Every row is linear in θ, yet D = θ² − 1, whose best linear fit is 0. Being told θ first is worth .484.

## What is open

- For a real gait the last part of R is unknown. That is the many-step part of the problem.
- Nothing here finds σ. It says when a named σ is worth trying.
- The rule is a consequence of doing best by one's own belief. It is not to be built in as a test the agent runs over a list of ways.
