# Is the loss in what the agent knows, or in what it works out from it?

(Theory: Astra, checked by hand by the lead, not yet refereed. Lives: lead, Neon.) π is how the agent lives, learning included, σ some better way of living, p the truth, q the agent's belief, J the pay of a whole life. Exactly,

    loss_p(π) − loss_p(σ)  =  [ J_q(σ) − J_q(π) ]  +  [ J_p(σ) − J_q(σ) ]  −  [ J_p(π) − J_q(π) ].
                              working out              knowing σ's pay         knowing own pay

If the agent did best by its own belief the first bracket would be at most 0.

## When own rows inform about a way never lived

One body θ is shared by all places. p and q are Gaussian over θ with means m_p, m_q and the same covariance P. Each row is b + Aθ + known independent Gaussian noise (or none), where b and A may depend in any way on place, act and history. C_ν is the covariance left at the end of a life under rule ν. With d = P^−½(m_p − m_q),

    KL of the whole tape under ν  =  ½ d' M_ν d,        M_ν = E_{p,ν}[ I − P^−½ C_ν P^−½ ].

*Why.* The prior KL is |d|²/2. After any tape both beliefs have the same covariance C, and means C P⁻¹(m_p − m_q) apart. Subtract that KL. ∎

So if M_σ ≤ λ M_π, what σ's walk would show against the belief is at most λ times what the agent's own walk shows, and with R the range of life pay

    loss_p(π) − loss_p(σ)  ≤  J_q(σ) − J_q(π) + (R_σ √λ + R_π) √(KL_π / 2).

λ is the largest ratio of information, σ's walk against the agent's own, over directions of the body. It is infinite if σ's pay hangs on a direction the agent never reads. This replaces G in `LOSS_FROM_BELIEF.md` for this class, steering included.

**The information ratio alone cannot choose the acts.** Without noise the smallest move in a new direction reads it completely. How far to move must come from what the direction pays and whether it will be used, which only the pay of the whole life says.

*For one true body without noise*, θ = m + P^½ v, S_t the variance the belief states for row t, g_t the mean slope of the rest-of-life worth between the foretold and the actual row, H_t a bound on its curvature:

    |J_θ(ν) − J_q(ν)|  ≤  √(v' M_ν v) √(E Σ g' S g) + ½ E Σ tr(H S).

The second term stays even if every forecast is exactly right. One landing θ paying −θ², truth 0, belief centred at 0 with variance 1: no miss, and the belief is 1 too low.

## The same for any kind of body

(Astra; checked by hand, not yet refereed.) Let f(θ) be functions with mean 0 under q, and the truth p = q (1 + v·f). For a rule ν let m_ν = E_q[f | the whole tape] and M_ν = E_q[m_ν m_ν']. The ratio of the two laws of the tape is 1 + v·m_ν, so exactly, for any steering and any way of learning,

    χ²(true law of the tape ‖ claimed law)  =  v' M_ν v.

Let g = E_q[ f · (J_θ(σ) − J_θ(π)) ]. What the belief gets wrong about σ against π is exactly v·g, and

    | v·g |  ≤  Γ √χ²_π,        Γ² = g' M_π† g   (infinite if g is outside the range of M_π).

This uses the agent's own tape only, and it is sharp. **Only one direction has to be visible: the one in which σ and π differ in pay.** Everything else about the body may stay unknown. The tape statistic that shows it best is ψ = g' M_π† m_π. With finitely many bodies and no noise it exists exactly when all bodies that give the agent the same tape also agree on J(σ) − J(π). No statistic of the agent's own rows can check that. It has to come from how the body is built.

These are facts about the true laws, not a way to compute g.

## The size of a try, from pay alone

θ = ±1 is hidden, equally likely to the agent. A first move x costs k x²/2 and shows a sign with mean θ x/√(s² + x²). A last act b in [−1, 1] shows a sign with mean θb and pays that sign less b²/2. Against an agent told θ the loss is exactly

    k x²/2 + s² / [2(s² + x²)],        least at  x² = max(s/√k − s², 0).

Nothing was added to the pay. The agent tries when s√k < 1 and otherwise not at all, by a definite amount and with no randomness. The act noise of .1 in our lives is a hand-set stand-in for this.

## Rounding alone changes a life threefold

(Lead, job 49277.) Four lives of v5 at discount .99, 8 / 4 updates, seed 1, 100,000 turns, alike except that the critic's learning rate differs by one part in a million.

| life | mean return per 10 episodes | last 20 episodes |
|---|---|---|
| 1 | 2253 2716 3912 4255 4537 4854 5072 4939 5314 5306 | 5,314 |
| 2 | 3239 4274 4471 4586 4636 4698 5290 5425 5777 5975 | 5,736 |
| 3 | 1199 1415 1563 1649 1727 1743 1787 1798 1838 1788 | 1,811 |
| 4 | 2637 3586 4138 4326 4606 5229 5522 5806 5583 6296 | 5,832 |

(Read from the log, which dropped four to seven episodes of each life.)

- **One life against one life ranks nothing here** unless the gap is far larger than this spread. What this undoes is listed in `WHAT_IS_MISSING.md`.
- It is not only a nuisance. The same learner, body and start end at 1,800 or 5,800. An agent that settles for good at a third of what its own twin finds has no working account of what it has not tried. The tapes differ after the first turns, so this does not yet say whether life 3 lacks the rows or fails to use them.

## Next measurement

Train the body on a poor life's rows, turn by turn, and score its one-step forecasts, frozen, on the saved rows of a better gait. Good forecasts there mean the poor life's rows do not rule the better way out and point to working out. Bad ones point to what was never tried. One-step scores only: neither outcome proves a many-step promise. Lead's guess for the v4 tape at turn 50,000 against TD7's gait: error 3 to 6 times that on own rows, pay per turn promised at most 15% low (60%).
