# Is the loss in what the agent knows, or in what it works out from it?

(Theory: Astra, refereed; every main formula right. Lives: lead, Neon.) π is how the agent lives, learning included, σ some better way of living, p the truth, q the agent's belief, J the pay of a whole life. Exactly,

    loss_p(π) − loss_p(σ)  =  [ J_q(σ) − J_q(π) ]  +  [ J_p(σ) − J_q(σ) ]  −  [ J_p(π) − J_q(π) ].
                              working out              knowing σ's pay         knowing own pay

If the agent did best by its own belief the first bracket would be at most 0. The split is exact, but for a network q is whatever belief the analyst assigns to it, and the brackets depend on that and on the σ chosen.

## When own rows inform about a way never lived

One body θ is shared by all places. p and q are Gaussian over θ with means m_p, m_q and the same covariance P (essential: with equal means and doubled covariance the formula gives 0 and the KL does not). p is a prior here, not one body. ν is one fixed map from tape and coins to acts under both laws, and pay is part of the tape. Each row is b + Aθ + known independent Gaussian noise (or none), where b and A may depend in any way on place, act and history. C_ν is the covariance left at the end of a life under rule ν. With d = P^−½(m_p − m_q),

    KL of the whole tape under ν  =  ½ d' M_ν d,        M_ν = E_{p,ν}[ I − P^−½ C_ν P^−½ ].

*Why.* The prior KL is |d|²/2. After any tape both beliefs have the same covariance C, and means C P⁻¹(m_p − m_q) apart. Subtract that KL. ∎

So if M_σ ≤ λ M_π, what σ's walk would show against the belief is at most λ times what the agent's own walk shows, and with R the range of life pay

    loss_p(π) − loss_p(σ)  ≤  J_q(σ) − J_q(π) + (R_σ √λ + R_π) √(KL_π / 2).

λ is the largest ratio of information, σ's walk against the agent's own, over directions of the body. It is infinite if σ's rows read a direction the agent never reads, even one that does not matter for pay. This gives visibility without the G of `LOSS_FROM_BELIEF.md`, steering included, but at a square-root rate with the pay range of a whole life in front: with equal ranges it says nothing once KL_π reaches 2/(1 + √λ)². **It is useful only where the agent's rows barely contradict its belief.** M_π and λ are averages over tapes. One life does not give them.

**The information ratio alone cannot choose the acts.** Without noise the smallest move in a new direction reads it completely. How far to move must come from what the direction pays and whether it will be used, which only the pay of the whole life says.

*For one true body without noise*, θ = m + P^½ v, S_t the variance the belief states for row t, g_t the mean slope of the rest-of-life worth between the foretold and the actual row, H_t a bound on its curvature, M_ν now taken under the actual body, and the worth being what the belief expects from going on with ν (it must be twice differentiable in the row, which contacts, clipped acts and switches can break):

    |J_θ(ν) − J_q(ν)|  ≤  √(v' M_ν v) √(E Σ g' S g) + ½ E Σ tr(H S).

The second term stays even if every forecast is exactly right. One landing θ paying −θ², truth 0, belief centred at 0 with variance 1: no miss, and the belief is 1 too low.

## The same for any kind of body

(Astra; refereed.) Let f(θ) be functions with mean 0 under q, named beforehand, and the truth p = q (1 + v·f), nowhere negative. For a rule ν let m_ν = E_q[f | the whole tape] and M_ν = E_q[m_ν m_ν'] (under q here, under p above). The ratio of the two laws of the tape is 1 + v·m_ν, so exactly, for any steering and any way of learning,

    χ²(true law of the tape ‖ claimed law)  =  v' M_ν v.

Let g = E_q[ f · (J_θ(σ) − J_θ(π)) ]. What the belief gets wrong about σ against π is exactly v·g, and

    | v·g |  ≤  Γ √χ²_π,        Γ² = g' M_π† g   (infinite if g is outside the range of M_π).

This uses the law of the agent's own tape and not of σ's, and it is sharp. One lived tape gives neither χ² nor Γ, Γ can be huge, and weight w on the truth gives only χ² ≤ (1 − w)/w, not log(1/w). **Only one direction has to be visible: the one in which σ and π differ in pay.** Everything else about the body may stay unknown. The tape statistic that shows it best is ψ = g' M_π† m_π. With finitely many bodies, all with weight, no noise and no coins, and f covering every change of the law, it exists exactly when all bodies that give the agent the same tape also agree on J(σ) − J(π). No statistic of the agent's own rows can check that. It has to come from how the body is built.

These are facts about the true laws, not a way to compute g.

## If the belief mends quickly and is not too surprised, a try costs days and not a life

(Astra; refereed.) A body with fresh restarts. Let σ live its first n turns, n fixed beforehand and ending at a restart, and then compare going on as σ with going back to π from birth. H is what those n turns showed. d_b(H) is the pay still to come from σ less that from π, under law b, given H. Two things matter:

- **mended:** ε = E_p[ max(d_p − d_q, 0) ] is small. After the n turns the belief no longer underrates σ against π.
- **not too surprised:** no run of those n turns after which q prefers σ is more than e^K times as likely under the truth as under the belief, except runs of total chance β under the truth. If the belief gives the truth weight w, e^K ≤ 1/w and β = 0.

Let τ live those n turns and then take whichever way q prefers. If the agent does at least as well as τ under its own belief, up to δ, then with Δ the range of pay a turn

    loss_p(π) − loss_p(σ)  ≤  ε + nΔ + e^K (δ + nΔ) + β (T − n) Δ.

*Why.* Under q, what τ can gain after the n turns is at most δ plus the n turns given up. Under the truth that gain is at most e^K times as large, what q still misjudges is ε, and the n turns are given up once more. ∎

For fixed n and K, life's length enters only through δ, ε and β. All three can grow with it: ε is a difference of pay over the rest of life, and β must be about 1/T. With Gaussian rows some β is always needed, because the ratio has no ceiling, and a noiseless body can give a run no chance at all. Two comparisons are needed, the agent against τ on entering and q's own after the n turns, and only the surprise of the first n turns counts, not that of the whole gait.

**What has to be mended is the comparison of the two ways.** Good forecasts of σ's next steps need not give that.

**An average is not enough.** If K is only the mean surprise (the KL), the bound is false. A first reading costs c and shows a good sign (1 a turn from then on, R in all) or a bad one (0), the safe way pays 0. The belief gives the good sign chance c/R, so it may as well decline. If its true chance is K/log(R/c), the KL is at most about K, one row mends everything, and the agent still loses K R / log(R/c) − c. What counts is how surprised the belief would be exactly where going on is worth it.

## The size of a try, from pay alone

(Refereed; exact sums agree.) θ = ±1 is hidden, equally likely to the agent, s > 0. A first move x costs k x²/2 and shows a sign with mean θ x/√(s² + x²). A last act b in [−1, 1] shows a sign with mean θb and pays that sign less b²/2. Against an agent told θ the loss is exactly

    k x²/2 + s² / [2(s² + x²)],        least at  x² = max(s/√k − s², 0).

Nothing was added to the pay. The agent tries when s√k < 1 and otherwise not at all, by a definite amount and with no randomness. In our lives trying comes from a hand-set act noise of .1 instead. What the right amount is there, this example does not say.

## A change of a few parts in a million changes a life threefold

(Lead, job 49277.) Four lives of v5 at discount .99, 8 / 4 updates, seed 1, 100,000 turns, alike except that the critic's learning rate is 0, 1, 2 or 3 parts in a million higher.

| life | mean return per 10 episodes | last 20 episodes |
|---|---|---|
| 1 | 1350 2602 2445 4068 4363 4612 4931 4804 5271 5356 | 5,314 |
| 2 | 2799 3747 3531 4526 4132 4696 5004 5335 5561 5911 | 5,736 |
| 3 | 856 1353 1512 1614 1708 1736 1777 1791 1825 1798 | 1,811 |
| 4 | 1198 3188 3958 4224 4452 4893 5427 5646 5918 5747 | 5,832 |

- **One life against one life ranks nothing here** unless the gap is far larger than this spread. What this undoes is listed in `WHAT_IS_MISSING.md`.
- It is not only a nuisance. The same learner, body and start end at 1,800 or 5,800, and life 3 was flat for its last 30 episodes. The tapes differ after the first turns, so this does not say whether life 3 lacks the rows or fails to use them. Even a good learner can settle low after unlucky rows. Four lives of one set-up are too few to say how often it happens.

## The belief is wrong about the better gait, and sure of it

(Neon, job 49281.) A body net learns row by row on one poor life (v4, 4.9 a turn at the end). Frozen at turn 90,000 it foretells one step at the saved rows of two TD7 lives, 10.0 a turn, given their true place and act. Three shapes of net:

| body net | error on own rows | on the better gait | pay promised there (true 10.0) | pay promised at the nearest quarter (true 7.8) |
|---|---|---|---|---|
| v5's shape | .070 | 1.62 | 4.3 | 3.8 |
| TD7's shape with its encoder | .088 | 1.85 | 6.2 | 5.2 |
| TD7's shape without | .083 | 1.21 | 7.2 | 5.9 |

- **All three wrongly foretell low pay, and more rows of the poor life hardly mend it:** v5's shape promised 4.3 at turn 20,000 too. Its forecast of the pay is off by 57% although pay is almost exactly forward speed less a small cost of the act, which it foretells to 1% on its own rows.
- **They are sure of it.** With the noise learnt from own rows, the squared miss is 270 to 920 times what the belief states. A belief that gives the true value weight w has a squared miss of at most (1 − w)/w times its variance (Astra; refereed). So a belief with these forecasts gives a weight below about 1/270 to 1/920 to all values as far off as the true one. **It does not show that the weight is nil:** this is a net's stated noise at turn 90,000 and not a doubt about the body, the forecasts were frozen, and the misses of many rows may all come from one wrong thing that a single row would mend. They must not be added up as if each were fresh evidence. What counts is how fast the belief recovers once it meets such rows, which was not measured.
- The lead's guess (error 3 to 6 times, pay at most 15% low) was far off. So was Neon's on size (4 to 8 times, 15 to 35% low), right in direction.
- The shape that foretells own rows best foretells the better gait's pay worst. **Own rows did not show this.** TD7's kind of net leans more towards the real body off the path. Whether that is why it earns more is a guess.

**The twins, a nearer case** (Neon, job 49283). Same learner on both sides. The body of the stuck twin (life 3, 1.7 a turn) and those of the two good ones (lives 2 and 4, about 5.9), at turn 90,000:

| learnt on | foretelling | error against own rows | squared miss over stated | pay promised | true pay |
|---|---|---|---|---|---|
| stuck twin | good twins | 10 times | 330 and 380 | 3.4 and 2.9 | 5.9 and 5.7 |
| good twins | stuck twin | 5 and 6 times | 9 and 26 | 1.7 and 1.5 | 1.8 |

- The way out is foretold far worse than the way back. The stuck twin is just as sure where it is wrong.
- **Even so, its body promises the good twins' way nearly twice its own pay**, step by step at their true places. So a false low promise for single steps does not explain why it stays stuck. In the harder case above it could: there v5's shape promises the better gait less (4.3) than the poor life already earns (4.9).
- Guessing no change of place and the mean pay gives errors of 1.4 on the good twins' rows against the net's 1.0, so off the path the net is only a little better than knowing nothing.
- The lead's guess (2 to 4 times, pay within 20%) was wrong again; Neon's (5 to 15 times, pay 40 to 70% low) was right.

**Too sure or too unsure, which costs more?** (Astra; refereed.) The score of a forecast punishes too little doubt far more than too much. Pay can go either way. Example: pay x²/2 to see xθ + noise of variance 1, then guess θ at half the squared error. θ has variance v, the agent believes u. It buys x² = max(1 − 1/u, 0), and loses against the right doubt

    v [t(u) − t(v)]²/2 + max(1 − v, 0) t(u),        t(u) = max(1 − 1/u, 0).

With v = 1, too little doubt costs nothing and too much up to ½. With v large, any certainty u ≤ 1 costs about v/2, since the agent then buys nothing, extreme doubt only 1/(2v). In this example too much doubt never costs more than 1, too little has no ceiling. No one safety factor is right for all v. This suggests, and does not prove, that not knowing the scale belongs in the belief itself.

What we take from the measurements for the design (a judgement, not a proof): a belief must know that it does not know a place it has not been to. One noise level learnt on the path and used everywhere cannot. And the shape of the body net decides what is promised off the path, so it is part of the belief and not a detail.

*Limits.* Bad forecasts can also mean that the net misread rows that did tell; only another learner on the same rows could show that, and the plain TD7 shape did better on them. One poor tape, two better lives, one learning run per net. The rows are far from the poor life (speeds of 10 against at most 7), so this is a hard case. True places were supplied, so this says nothing about a promise over many steps.
