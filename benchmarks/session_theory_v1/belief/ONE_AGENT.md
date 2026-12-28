# One agent for one long life

**A design under test. Nothing here has run on HalfCheetah.** Astra and the lead each wrote a page without seeing the other's. Both are below, unchanged but for headings. First, what they share.

## Where both landed

    pay = g + V(s) − V(s') − loss(s, a),     loss(s, a) = max_a' q(s, a') − q(s, a) ≥ 0,

q quadratic in the act, g the best pay a turn. In a sure world this is exact at every row, for any act, any actor and any age of row, because V and the loss belong to the *best* way and that is one fixed fact about the body.

- **No separate actor.** The command is the top of q under the belief. So no actor rate and no lag.
- **No discount.** g is one more unknown.
- **All weights are the belief,** features too. Each row is conditioned on, not stepped towards.
- **Pay telescopes:** over a stretch of life, total pay is n·g less the losses, less one span of V. So least loss is most pay, with nothing added, *if V is bounded*.

## The hole both found

At the top of q the loss has no first derivative in the weights. **An agent that always takes its best command learns nothing directly about where the top is.** Only what ties one act or place to another can teach it. Exactly (Astra): with P the joint covariance, v = ∇[g + V(s) − V(s')], S the variance of the miss, J the derivative in the weights of q's slope at the top, F the act numbers not at a limit, a row moves the top at any place by

    K_FF⁻¹ J_F P v · miss/S,

so by nothing exactly when J_F P v = 0: when the belief sees no link between how good places are and which acts are best. A shared trunk allows a link and does not promise one. And there is a law under which it never comes: if the belief is unchanged by flipping the sign of every act slope, an agent that always takes its mean act 0 learns how big the slopes are and never which way they point.

The theorem (OPTIMAL_UPDATES.md, "What later learning is worth, to first order") says the objective itself pays for departures d of the size of the uncertainty, at a cost ½|d|² in K. What the agent gives up at a turn is, to first order,

    ½ [ P:B + |d − Dμ|²_K ],     D = ∂(top of q)/∂w,  B = D'KD,

with P the weights' covariance and Dμ the shift to the top under the present mean. The first part is the price of not knowing.

*One reading, attacked (lead's; Astra's answer).* Command the top under weights drawn once from the belief. The theorem prices this; it does not choose it. At a place, with z the numbers of q, m their mean, D(z, z') what the top under z' gives up when z is true, z' a separate draw:

    E D(z, z') = E D(z, m) + E D(m, z').

What not knowing costs anyway, plus what the mean belief thinks the drawn act gives up. For one common bend and an inner top the two are equal.

- *It can pay for nothing for ever.* Every place has its own hidden sign, seen once and never needed again. Best is the act 0 at cost ½; a draw costs 1 at every turn.
- *At an act limit the second part can be any multiple of the first.* Pay slope 1 with chance 1 − p, else 0, bend ε small: the mean act costs pε/2, a draw p(1 − p).
- **So a draw is a patch.** It has a natural size and no aim. The objective pays for a departure only where what it shows is used later, and we have no cheap way to read that.

## Other dangers

- *A false second solution.* World x' = x + u, pay −(x² + u²). V = −1.618x², u = −.618x solves the rows. So does V = +.618x², u = +1.618x, which runs away while promising more, with K > 0 too. **A bound on pay is not enough** (Astra): x' = x + a − ½, pay −a². True best is a = 0, pay 0. But also exactly pay = −¼ + x − x' − (a − ½)², which commands a = ½ and earns −¼, a level well inside the range of pays. Its V = x grows without end along its own way. What excludes such answers is that V stays bounded, or that what is left of V divided by the turns goes to 0, along *every* way that matters, or a true end or restart inside the equation. Then all solutions give the same best level and every greedy way reaches it.
- *A wrongly high top* where no act was tried spreads through the rows. The agent then goes there and is refuted, one row a turn. Whether that is fast enough is unknown.
- *One quadratic a place* cannot hold two good acts, and a level with one gait's V cannot show another gait.
- *Landing news* is dropped by treating the landing as unrelated to V and q.

## The test that could kill it

From saved tapes: read the rows by this law, take the command it moves to at the older actor's places, and measure in the simulator whether a move that way pays, against the life's own move of the same size.

---

## Lead: One agent for one long life (lead's draft, written before seeing Astra's)

**The turn in thought.** We kept a belief over Q for the *present* way, and every move of the actor changed what the old rows said. Put the belief on Q*, the worth under the told best way, instead. Q* is one fixed function of the body. It does not move when the actor moves.

1. **Each row is one exact fact about Q*.** The world is sure, so for the true Q*

       pay = Q*(s, a) − max_a' Q*(s', a'),

   whatever the act was, whoever chose it, however old the row. No act average, no drawn act, no noise, no target copy, nothing to retarget.
   Without a discount: write pay − g = Q*(s, a) − max Q*(s', ·), g the best pay a turn, one more unknown in the same belief. Only the level of Q* stays open, and no act depends on it. (Rows whose landing is a reset are read with the last real landing.)
2. **The actor is not a second thing.** With Q_w(s, a) = V_w(s) − ½|a − μ_w(s)|² in K_w(s), the best act is μ_w(s) and the max is V_w(s). The actor is a read of the belief. No actor rate, no lag, no actor error: the lag that spoiled "reading the best act's response" is gone.
3. **What the first-order theorem needed is now at hand.** It is stated for the told optimum: K = −Q*_aa, D = ∂a*/∂θ. Here K = K_w and D = ∂μ_w/∂w, derivatives of a network by its own weights. B = D'KD, so what uncertainty costs at a place, P:B, is one product a direction.
4. **The write.** Condition w on each row with its linear form x = ∂Q(s, a) − ∂V(s') + ∂g, by the envelope theorem exact to first order. All weights, so features move as part of the belief. What the network cannot say is one hidden level along the walk (the trace filter); ρ and s² from the rows' own likelihood. Old rows are read again when w has moved enough to bend x.
5. **Landing news.** The same trunk also says s' − s, as rows of the same belief. This ties the features to the body.

**What is lost, and what is unknown**

| approximation | loss |
|---|---|
| Q* quadratic in the act | exact near the best act; wrong at far acts, at the act limits, and with two good acts. Unknown size |
| belief over Q*, not over the body | landing news on Q* (partly back by 5) |
| Gaussian in w around the present fit | bent rows: no bound (referee's circle) |
| acting on the mean belief | (t/2)E Σ (P − P_i):B_i is what answering to news gains, and it is kept, since μ_w moves with every row. What is lost is only the part from departures for news |
| the law over w | nothing in one life can decide it |
| spread of the acts | not settled: the theorem prices a departure d at ½|d|²_K, now computable, against later P:B. Without any spread, slopes are learnt only through ties |

**A danger to test first.** The max makes a wrong high Q at an act never tried into a claim, and the exact rows spread it. The old remedy is a target copy, a pessimism or noise: all installed. The honest remedy is that the agent goes there and the next row refutes it. Whether that works at the speed of one row a turn is the question.

**Most likely to kill it:** on saved tapes, does μ_w from exact rows of Q* point to acts that truly pay more, and is its own width honest?

**A second danger: the exact rows have more than one solution.** World x' = x + u, pay −(x² + u²). The rows fit V = −1.618x² with u = −.618x (right), and just as exactly V = +.618x² with u = +1.618x, which runs away while promising more and more, and its K is positive too. Any act and any number of rows leave both. What tells them apart is a true end, or that pay cannot be above 0, so V cannot be. So the law must hold what is known of the pay (a true bound, or time left with a true end), and it may not be left to the starting weights.

---

## Astra: One life, a belief about what each command gives up

I would test whether the command preferred by a posterior can keep improving on evidence when the agent always takes it. I do not know a cheap full Bayes agent.

### One fixed body

At place x a shared network gives a level h, a vector c and K=LL'. Define

    q(x,a) = c(x)'a − a'K(x)a/2
    loss(x,a) = max over the motor box of q(x,·) − q(x,a)
    H(x) = h(x)+u(x)
    pay = ρ + H(x) − H(x⁺) − loss(x,a).

Take the landing x⁺ from an unknown fixed map independent of these heads at birth. The pay equation specifies forward displacement through the known motor cost. HalfCheetah omits absolute forward position from the ordinary place. This makes the equation a likelihood conditional on the landing. The strong independence assumption discards what the other landing channels tell about a good command, potentially the whole answer in the two-landing example.

Pay telescopes. For bounded H, zero loss maximises long-run mean pay without resets. Against every rule, finite-life shortfall is at most the sum of incurred losses plus one span of H per common restart stretch. That charge may be large after falls. A single level and quadratic peak can miss disconnected gaits. Their error here is unknown.

### Each row

Keep the tape, ρ, all weights, their joint uncertainty and the current u. Give each distinct place one fixed, conditionally independent Gaussian residual after the learned h. This assumes no transferable structure remains there. A proper initial law on weights and scale is a birth assumption.

Score incoming pay given the observed landing before updating. Linearise the scalar equation once in all weights. Condition weights and current u together by the Gaussian gain times the miss, carrying u(x⁺) and its cross covariance. Reuse u on a return. The level filter implies the trace because consecutive equations share a landing. With a shared unknown variance scale use the inverse-gamma update of the local linear model. Freezing old tangents and relative prior scales has unknown cost. Features move in the joint write. Freezing different fitted features gave opposite signs on the same tape.

For p coefficients the dense write costs O(p²) time and space plus network passes and the tape. Exact returns can require reconstructing old covariance rows. Block approximations have no demonstrated constant here.

### Each command

Issue the box maximum of the posterior mean quadratic, keeping the second moment of L in the mean of K. Approximate the heads by their local Gaussian law. No actor rate. The fall of mean loss prices this command. A lasting change needs its losses on its **new** visits. Using old visits costs exactly the changed-visit integral of new loss plus ignored endpoints and any body–visit covariance.

This minimises the immediate term of the bound. It misses steering toward easier places and learning from the command. The leading learning term in AstraFirstOrderWorth needs later responses we cannot yet read reliably. I would add no spread. At the mean optimiser the derivative of its own loss in weights vanishes. Only links to other outputs or acts can then teach direction in this write. It can rest forever.

**Kill test.** At the same saved places, project each row’s change of commands onto the independently measured direction of higher total pay, at equal command size. If that projection averages zero while the measured direction pays, the assumed link and linearised write have failed even if pay forecasts look good.
