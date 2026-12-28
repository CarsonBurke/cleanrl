# One critic over place and belief

(Astra, `proofs/AstraBeliefBend.md`; main steps checked by hand and on a two-turn case, not yet refereed.) `WHEN_A_TRY_PAYS.md` split an act's worth into an ordinary part and a part for what it teaches. Here both come out of one value function, with nothing added.

**Setting.** The body is linear in unknown weights θ, which the belief holds as N(m, C). An act a at place x shows a row Y = b + Aθ + noise of variance R, where A and b depend on x and a, and the next place is F(a, Y). The row takes the belief to

    M = m + G(Y − b − Am),   C' = C − GSG',   S = ACA' + R,   G = CA'S⁻¹.

V(x, m, C) is the most that can still be earned, everything later learnt included, and Q the same with the first act given. So the state is (place, weights with their uncertainty), as the governing idea has it. Bayes-optimal here means optimal under this belief.

## Three slopes, three recursions

| slope of V | what it says | how it is passed back |
|---|---|---|
| V_x, in the place | where it is good to land | as in any critic |
| Ψ = V_m, in what is believed | where later pay leans on the unknown | Ψ = A' E[pay slope in Y + F_Y' V_x next] + E[Ψ next] |
| D = V_mm − 2V_C, in how sure | what being surer is worth | D = Q_ma (−Q_aa)⁻¹ Q_am + E[B' D next B],   B = I − GA |

- In Ψ, V_x is the slope with the next belief held still. A worth fitted on places alone may already hold the belief's change, and then counts it twice.
- **D is where learning gets its worth, and it has one source:** (−Q_aa)⁻¹Q_am is how the best act moves when the belief moves. A belief that changes no later act gives D = 0. That is exact for any way of going on that is fixed in advance. Each later turn adds its own part, and B takes off what later rows would have taught anyway.
- No inverse bend has to be supplied. The agent's own response to what it believes does that job, if it is the *best* response. An actor that lags behind is not.

These need a smooth best act with no ties. They hold on a face of the act limits for the acts still free.

## What the actor climbs

With T = C − C' the uncertainty the row takes off, the slope of Q in the act is the mean of

    ordinary                pay slope + V_x' · (how the act moves the landing, body as believed)
    moving while learning   (V_mx' F_Y) : (C' A_dot')
    learning                ½ D' : T_dot

(dots: change with the act; primes on V, D: at the next place and belief.) With C = 0 only the first is left and this is the ordinary actor. The second has either sign. The third favours acts that take off uncertainty in the directions D counts, **and only those**. It is not a bonus: it is part of the slope of the one Q, and leaving it out climbs something else.

If the landing alone already tells everything the record does, a critic trained over places holds all of this already.

## What local slopes cannot see

Let |ψ| ≤ 1 and J = −ψ²/2, or J = −ψ²/2 + θψ⁴ with θ standard normal. At m = 0 the best act, V, Ψ and D agree in the two, and so does everything about V close by. Knowing θ is worth 0 in the first and .198 in the second. So these recursions miss a distant better way unless V is right well away from the present belief, C included.

An exact version that has no slopes and allows ties and limits: let part H of the uncertainty be taken away for free, and write Λ_H V = E V(x, m + η, C − H) − V(x, m, C), η ~ N(0, H). Then

    Λ_H V = E[ what is lost by keeping the old best act when better informed ] + E[ Λ_{H'} V at the next place ],

H' being the part of H the next row would not have told. Both parts are at least 0. **The worth of knowing more is exactly the later acts it would change, turn by turn, each counted once.**

## How far this is from an agent

- It is exact for a body linear in its weights with a Gaussian belief. HalfCheetah's is neither, and the belief must be honest away from the path. The best measured is honest within its own life and 3.5 to 6 standard deviations off at another's better gait.
- Means over rows are under the belief at the lived place. They are one-step and in closed form for smooth V. Rows of one life stand in for them only in part.
- Ψ has one number per unknown weight, D one per pair. D is only ever read as D : T_dot, and T has at most as many directions as a row has numbers (18), so it need not be stored whole. How to carry it cheaply is open.
- Agents v1 to v6 have the first row of the table only, and no belief in the critic. What they lack is the other two, and the last two lines of the slope.
