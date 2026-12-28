# One critic over place and belief

(Astra, `proofs/AstraBeliefBend.md`; refereed, slopes confirmed by quadrature on a small nonlinear case.) `WHEN_A_TRY_PAYS.md` split an act's worth into an ordinary part and a part for what it teaches. Here both come out of one value function, with nothing added.

**Setting.** The body is linear in unknown weights θ, which the belief holds as N(m, C). An act a at place x shows a row Y = b + Aθ + noise of variance R, where A and b depend on x and a but R does not, and the next place is F(a, Y). The row takes the belief to

    M = m + G(Y − b − Am),   C' = C − GSG',   S = ACA' + R,   G = CA'S⁻¹.

The turns left are part of x. V(x, m, C) is the most that can still be earned, everything later learnt included, and Q the same with the first act given. So the state is (place, weights with their uncertainty), as the governing idea has it. Bayes-optimal here means optimal under this belief.

## Three slopes, three recursions

| slope of V | what it says | how it is passed back |
|---|---|---|
| V_x, in the place | where it is good to land | the three parts below, with "change with the place" for the dots |
| Ψ = V_m, in what is believed | where later pay leans on the unknown | Ψ = A' E[pay slope in Y + F_Y' V_x next] + E[Ψ next] |
| D = V_mm − 2V_C, in how sure | what being surer is worth | D = Q_ma (−Q_aa)⁻¹ Q_am + E[B' D next B],   B = I − GA |

- In Ψ, V_x is the slope with the next belief held still. No row shows it alone, since place and belief move together, so the form of the critic decides it. A worth fitted on places alone may already hold the belief's change, and then counts it twice.
- **D is where learning gets its worth, and it has one source:** (−Q_aa)⁻¹Q_am is how the best act moves when the belief moves. A belief that changes no later act gives D = 0. That is exact for any way of going on that is fixed in advance. Each later turn adds its own part, and the B's take off what the rows in between teach anyway.
- No inverse bend has to be supplied. The agent's own response to what it believes does that job, if it is the *best* response. An actor that lags behind is not.

These need a smooth best act with no ties. They hold on a face of the act limits for the acts still free.

## What the actor climbs

With T = C − C' the uncertainty the row takes off, the slope of Q in the act is the mean of

    ordinary                pay slope + V_x' · (how the act moves the landing, body as believed after the row)
    moving while learning   (V_mx' F_Y) : (C' A_dot')
    learning                ½ D' : T_dot

(dots: change with the act; primes on V, D: at the next place and belief.) With C = 0 only the first is left and this is the ordinary actor. The second has either sign. The third favours acts that take off uncertainty in the directions D counts, **and only those**. It is not a bonus: it is part of the slope of the one Q, and leaving it out climbs something else.

If the landing, and every later place, already tells everything the record does, a critic of the best later way trained over many bodies holds all of this already. One life has one body.

In one checked case the slope at an act was .027: ordinary −.005, moving while learning −.006, learning .038. Without the last two the actor goes the other way.

**These describe the best value, they do not find it.** An actor following them can still settle on a local best.

## What local slopes cannot see

Let |ψ| ≤ 1 and J = −ψ²/2, or J = −ψ²/2 + θψ⁴ with θ standard normal. At m = 0 the best act, V, Ψ and D agree in the two, and so does everything about V close by. Knowing θ is worth 0 in the first and .198 in the second. So these recursions miss a distant better way unless V is right well away from the present belief, C included. An unknown bend is the same blind spot: with J = −(1 + Mθ)ψ²/2 the best act at ψ = 0 does not move with the belief, D = 0, and knowing θ can be worth any amount.

**Exact rows are another.** As R goes to 0 what a row tells can jump: with Y = aθ and no noise any a other than 0 tells everything. HalfCheetah is close to that.

An exact version that has no slopes and allows ties and limits: let part H of the uncertainty be taken away for free, and write Λ_H V = E V(x, m + η, C − H) − V(x, m, C), η ~ N(0, H). Then

    Λ_H V = E[ what is lost by keeping the old best act when better informed ] + E[ Λ_{H'} V at the next place ],

H' being the part of H the next row would not have told. Both parts are at least 0. **The worth of knowing more is exactly the later acts it would change, turn by turn, each counted once.** This stands in for D only, and still needs V at beliefs far from the present one.

## How far this is from an agent

- It is exact for a body linear in its weights with a Gaussian belief. HalfCheetah's is neither, and the belief must be honest away from the path. The best measured is nearly honest within its own life and 3.5 to 6 standard deviations off at another's better gait.
- Means over rows are under the belief at the lived place. They are one-step Gaussian averages, in closed form only for simple V. Rows of one life stand in for them only in part.
- Ψ has one number per unknown weight, D one per pair. D is only read as D : T_dot = 2 tr(A_dot C' D G), so only D times the columns of G is needed, one for each number in a row (18). How to carry it cheaply is open.
- Agents v1 to v6 have none of the three rows: their critic is the worth of the *present* way over places alone. Their actor climbs the first line of the slope only.

## What form can hold it

(Astra; refereed.)

- **One case closes.** Place moves as Fx + Ba + Lθ + noise, any other rows are linear in θ, neither loading depends on place or act, pay is quadratic and bends down in the act, no limits. Noise does not depend on place or act, and the pay itself tells nothing beyond the rows. Then V is quadratic in (place, mean) plus one number that depends on C alone. The agent steers but has no say in what it learns.
- **When the act multiplies what is unknown, or decides what is learnt, a fixed finite list of belief features can fail** even with weights that depend on place. Two cases show it. (1) Place moves to (x + θ)a and must reach 1 at cost da²/2: with t = x + m, l = C + d, V = −½ + t²/[2(l + t²)], a different curve in m for each x. (2) An act shows aθ + noise s at cost k(x)a²/2, before max_b(bθ − b²/2): V = m²/2 + (C − s√k(x))₊²/(2C), whose second derivative jumps at a different C for each x. The last term is all that learning is worth after its cost. A nonlinear formula can still be short, as these two are.
- **Three functions of place, (h, Ψ, D), do not fix V near a belief even to second order.** V_mm is missing, or V_C, since D only holds V_mm − 2V_C. *Example:* a last pay of E[θ²] − C₀ has h = Ψ = D = 0 at (0, C₀), like no pay at all, and V_mm = 2. The lead had proposed those three as an agent. For one row at a fixed task the missing part averages out; where it depends on where the row lands it need not.
- **What a local form costs.** For a row that moves the mean by Δ and takes off T, τ = tr T, the four functions (h, Ψ, D, V_mm), read at the place landed on and the belief before the row, give V to within √3 M₃τ^{3/2}/6 + M_mC √τ |T| + M_CC |T|²/2 on average, so of order τ^{3/2} in all (M's bound V's derivatives). Leaving out V_mm adds up to ½|V_mm|√(τ² + tr T²) on average. That can be everything: with θ ~ N(0, C₀), Y = aθ + noise, next place Y and last pay ±x²(θ² − C₀), the other three are 0 at every place and the two tasks are worth ±2a²C₀².
- **Answering to news needs less.** For a given place, if the slope of Q in a *given* act is carried as Q_a + Q_am Δ, its root-mean-square error is about √3 τ/2 times Q_a's second derivative in m, plus a term in |T|. With the act taken standing still under this approximate slope, and a bend of at least κ between it and the best act, the loss is that squared over 2κ, so of order τ². It needs Ψ as a function of place **and act**, not only at the best act.
