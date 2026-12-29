# Does learning change the value, the choice, or both?

Two comparisons are available. A checkpoint can grade a later episode against keeping that checkpoint's rule. A learning program can also predict the consequences of its **current** action including all later writes. A mistake in the first comparison need not be due to the omission in the second. The row formulas here use the sign of a shortfall, as in AstraLearningContrast.md.

## 1. A direct test of the checkpoint, without its reported rate

Fix an old command law p and a point claim q before a new episode. For the actual history of each turn let Qᵖ price that turn's command followed by p to the end of the episode. The true question includes remaining time even when the fitted q lacks that input. Let Vᵖ=E_p Qᵖ and v=E_p q at every history. Take expectations over commands at the same history, including clipping and any private choices that affect a policy. The later course b can keep learning.

Write G for the real episode pay. With εᵖ_i = r_i+Vᵖ_{i+1}−Qᵖ_i and Vᵖ_end=0, summing along the actual episode gives

    C = G − Σ_i [q_i−v_i]
      = Vᵖ_start + Σ_i [(Qᵖ_i−q_i) − E_p(Qᵖ_i−q_i)] + Σ_i εᵖ_i.              (1)

The εᵖ_i have conditional mean zero given the current history and issued command. They vanish on a fixed deterministic body with sufficient state and deterministic response. To verify (1), subtract q_i−v_i from r_i=Qᵖ_i−Vᵖ_{i+1}+εᵖ_i, then add and subtract Vᵖ_i. The rule issuing commands need not be p. In a Bayesian comparison use the actual updated information at each history for pricing the **same** p, including after deviations.

A shift of q common to all commands at the history disappears exactly. With identical reset distributions, differences between C at two subsequent lags remove the start term in expectation. They also remove a common noisy estimate of J(p) used in a table of improvements. No assumption about a constant continuation rate is needed. An average-pay critic may miss an episodic action contrast because the remaining time changes how an action matters. This is a real discrepancy for the episodic question, even if the critic would be right for another question.

At a fixed body and checkpoint, let c_k and g_k be the expected claimed and true rises at lag k over a common baseline. The centered error summed along the later visits has a change in mean

    E[C_k−C_j] = (g_k−g_j)−(c_k−c_j).                                         (2)

Consequently at least one of the two courses has expected total absolute centered error at least |E[C_k−C_j]|/2. A nonzero change proves failure of a pure level description on those distributions. Zero alone proves little. Errors can cancel.

For the saved arrays in claimed_rise.py, C is column 3 minus column 0, using zero-based indices. The same 32 antithetic deviations throughout define an exact discrete **reference law** p_z if given their empirical masses. Equation (1) is exact for this choice of reference even though the later commands are Gaussian. For a Gaussian reference, evaluating v by that finite quadrature gives an extra integration error, shared between evaluations. A shared quadrature draw need not average away over a life.

### What the reported means imply

The following differences are from rounded means in the project notes, in points per episode.

| Later lag compared with +2 | Natural lives | Old undiscounted lives |
|---|---:|---:|
| +5 | 274 | 330 |
| +10 | 699 | 908 |
| +20 | 1,395 | 1,919 |
| +40 | 2,208 | 3,103 |

For example, in natural lives at +10 the difference is (750−187)−(−49−87)=699. This uses the same checkpoints for both lags. For +40, the lower bound on at least one of the two **population** absolute errors would be 1,104 points if the reported means were the population means. The printed differences are empirical.

### An exact reference distribution for one life

Under the null that Qᵖ−q is a level on every reached comparison, deterministic responses give C=Vᵖ_start **on each episode**. If starts are independent and identically distributed conditional on the checkpoint, the later C values are exchangeable, however the learner changes after that checkpoint. This assertion uses the same physical body and an old rule whose true episodic value at reset is a fixed function of that reset. If it also depends on changing information from earlier episodes the assertion needs that dependence removed or conditioned on.

One can combine several checkpoints of one life without counting the same episode again. For each checkpoint take a fixed block of subsequent lags ending no later than the next checkpoint. The block's reference is fixed before its starts. Under the joint null the ranks within that block have a uniform order conditional on all previous blocks, provided ties have probability zero. The next reference can depend on the entire past. For n observations the number of increasing pairs has probability generating polynomial

    ∏_{j=1}^n (1+z+⋯+z^{j−1})/j.

Insert the largest rank at a uniform position and count its additional increasing pairs to prove this formula by induction. Multiply the polynomials for disjoint chronological blocks by conditioning successively. The individual pairs in each block are dependent. A tied observation needs an appropriate tie rule.

AstraFrozenRank.py, queue job 49855, reads only the earlier saved summaries. Lags starting at +2 through the next checkpoint give 2,3,3,2,4,4,4,6 observations in successive blocks, using 28 distinct episodes. The null mean is 20.5 of 41 pairs. No ties appeared.

| Group | Median increases | Range across lives | Increases summed for description |
|---|---:|---:|---:|
| Natural, 16 lives | 37.5 | 24–41 | 582/656 |
| Old, 9 lives | 37 | 21–40 | 310/369 |

Fifteen natural lives have 33 or more increases, with single-life reference tail .000893. The other has 24, with tail .228. Eight old lives have at least 30, with tail .0111. The other has 21, with tail .5. Including +1 gives medians of 61.5 and 58 of 69. These are descriptive comparisons. The motivating direction was already known. Related starts or seeds do not give independent trials across lives. Selection using a life's later outcomes, non-exchangeable resets, physical response noise and numerical error can also affect the interpretation.

### What the test cannot claim

Two independent turns suffice. The old command A pays zero at each, a later command B has true advantages (+2,−1) and the old claim gives (+1,−2). Both rankings are right. The summed claim is −1 against a real +1. Thus opposite aggregate signs need not show even one wrong local ranking.

If instead p dominates the supplied b under q at **every** visited history, a positive real mean gain forces a missed favorable comparison on some later visits by (1). For noisy actors this condition compares their expected q values. Even if a deterministic mean command maximizes q, the noisy average v can be smaller. A deterministic greedy p has nonpositive claimed alternatives. Equality is only guaranteed for its own maximizers. If p were greedy with respect to its true Qᵖ throughout the relevant histories, no later course there could improve its mean in that same value question.

## 2. Forecasting the learner itself

Now use the life to its real end. At each turn i write H_i for the history before its private command, F_i for the history through the command. Let p_i be its actual command law. Write Q_i and V_i for the conditional means of all remaining pay given F_i and H_i respectively. These include all future changes of the learner. Write q⁰_i for any reference claim issued now, v⁰_i=E[q⁰_i | H_i] before the command. Set

    L_i=Q_i−q⁰_i,      N_i=V_i−v⁰_i,      l_i=L_i−N_i,
    e_i=r_i+v⁰_{i+1}−q⁰_i,                 ε_i=r_i+V_{i+1}−Q_i.                (3)

Use the actual post-write child at the next place and zero end values. If q⁰_i is correct for the actor frozen after today's command then L_i prices subsequent learning. If q⁰_i is inaccurate it also includes that error. The distinction matters for an empirical result.

Let n_i be an estimate made before the command, n_end=0. Define z_i(n)=e_i+n_{i+1}−n_i and d_i=N_i−n_i. From (3)

    z_i(n) = d_i−d_{i+1}+l_i+ε_i,
    E[z_i(n) | H_i] = d_i−E[d_{i+1} | H_i],
    E[z_i(n) | F_i] = l_i+d_i−E[d_{i+1} | F_i].                                (4)

The pre-command errors are unpredictable from the full past at every turn if and only if n_i=N_i almost surely, by backward induction from death. This is uniqueness as a forecast, without requiring two networks. If only a few tags of the past are examined the test is correspondingly weaker.

With n=N the **post-command** mean in (4) is the exact action correction l_i. It vanishes for a pure level. In particular the two statements

    E[z_i(N) | F_i]=0,     Q_i−V_i = q⁰_i−v⁰_i

are equivalent on the issued support. A common level at a fixed history changes neither the maximizing action nor the conditional action derivative. A sampled score multiplied by an uncentered level has extra noise on an individual update. Also, differentiating through the construction of the history or changing the future learning code changes the comparison. A network with shared weights need not preserve the actor just because its value target changed by a level.

For any tag w_i measured through the command with E[w_i | H_i]=0,

    E[w_i z_i(n) | H_i] = E[w_i l_i | H_i] − E[w_i d_{i+1} | H_i].              (5)

It suffices that the next level error be orthogonal to the supplied contrast. For a pair of supplied command distributions b,a covered by p_i use w_i=(db−da)/dp_i. The missing contrast changes the preference for a over b when it exceeds the reference margin q⁰(a)−q⁰(b)≥0. For a smooth change of issuance law the tag may instead be its directional likelihood score. That tests only the chosen local direction. A deterministic point outside the measured support requires another assumption.

### Why the next level alone can reverse a correct decision

The first choice A or B reveals a fair sign θ. B costs ¼. A writes θ immediately into the actor. B writes it to scratch memory and a forced next step copies it into the actor. In the last step the actor issues u for pay uθ. The old actor issues 0. Under both choices the learning gain is one, so the reference comparison correctly favors A by ¼.

After A, the change in the value of freezing the policy is already 1 and the next gain from further learning is 0. After B these two numbers are 0 and 1. Adding the next N alone to the current frozen claim favors B and loses ¼. Equation (4) includes both the update to the frozen value in e_i and the change in the remaining gain. Their action contrasts cancel.

### A belief over critics

For a fixed decision problem with attained maxima, E max Q_θ−max E Q_θ is the gain of free perfect revelation of θ before deciding. It is nonnegative, with equality if and only if a common maximizer exists almost surely. Fix a maximizing command for the mean and take the expectation of its nonnegative shortfall against the revealed maximum to prove this.

Let the last pay be uθ for a fair sign θ, old command zero and available commands −1,0,1. The gap above equals one. It is the same whether neither initial command reveals θ, both do, or only B does. An actor that uses the sign once learnt has respective gains of learning for A and B of (0,0), (1,1), (0,1). If B costs ¼ only the last case changes the preference. What matters is the information revealed by that command and how subsequent decisions use it. A point conditional mean on sufficient history can represent the resulting values.

## 3. A prospective score for the moving learner

The complete suffix Z_i=Σ_{j≥i} e_j satisfies E[Z_i | F_i]=L_i by (3) and telescoping. For any proposed c_i, chosen as a command function of information available before the response, with E[c_i | H_i]=0, put C_i=Σ_{k≤i} c_k. Then

    EΣ [2 C_i z_i(n)−c_i²] = EΣ [l_i²−(l_i−c_i)²].                           (6)

Indeed rearranging the sum gives 2Σ c_i(Z_i−n_i) before subtracting Σ c_i². The n_i term drops out in expectation. The difference from a score that uses only c_i on row i is 2Σ C_{i−1} z_i(n). Under correct n this extra term has mean zero. At an unfinished cut the remaining value still needs to be included. Overlapping suffixes are dependent.

A positive expected score shows that a proposed command-dependent correction predicts some part of the missing contrast. It does not prove a ranking reversal. In the population, all centered conditional moments being zero is equivalent to a pure level. One chosen class of tags tests its own span. The expected advantage of a specified alternative intervention on this command alone, with later learning code unchanged, is E[w_i (q⁰_i+Z_i) | H_i]. The sign of that expression directly addresses the ordering. A single realization does not give its expectation.

### An exact sign test in the stronger deterministic setting

Assume a fixed deterministic life, including writes and resets, with all private randomness in the commands. Under the global null l_i=0 at every time, (3) gives e_i=N_i−N_{i+1} on every realized row. Therefore Z_i=N_i is already H_i-measurable under the null, although it can be recovered retrospectively.

Let s_i be a conditionally fair command sign, for example the sign of a nonzero projection of fresh centered Gaussian action noise along an axis fixed before issue. Specify a sign prediction b_i(H_i,Z_i) before collecting its outcome, for example the sign of Z_i−n_i with fixed tie handling. Under the null b_i is predictable, hence s_i agrees with it with probability ½ given H_i. Iteration gives a Binomial(T,½) count over a fixed complete life. This works despite overlapping suffixes because of the strong pathwise implication under the null. Use a genuinely known command average v⁰ and record any innovations in the write correctly.

The test does **not** apply to a mean-only null in the presence of uncontrolled randomness. One turn suffices. With q⁰=0, fair command sign s and independent X equal to 1 with probability .9 and −9 otherwise, pay sX has mean zero for either command but sign agreement .9. Conditioning on a tape of exogenous shocks requires the null to hold conditional on that tape. Independent physical resets are compatible with the separate checkpoint rank test in section 1, where they begin new comparisons. They do not generally end the memory in this whole-life test.

## 4. Exactly which predictable drift matters

When n is approximate let a_i=E[z_i(n) | H_i] and b_i=E[z_i(n) | F_i]−a_i. Let P=Σ_i a_i. Conditional on the initial history,

    l_i = b_i + E[P | F_i] − E[P | H_i],
    EΣ (l_i−b_i)² = Var P − EΣ Var(E[P | H_{i+1}] | F_i) ≤ Var P.              (7)

Project Σ z_i(n)=Z₁−n₁ onto each successive command innovation, by taking its conditional mean after the command less its mean just before. By (3) the left side projects to l_i. Write z_i as a_i+b_i plus the unpredictable response. Of the b and response terms only b_i survives that projection. Orthogonality of the command and response revisions of P gives the second identity.

Thus accuracy of the one-row action correction only requires that P have no command-dependent mean revisions, even if its level is wrong. A deterministic trend common to all actions can be large without such a revision. Under fully deterministic responses and resets with all randomness in commands, this is equivalent to P being constant given the start. The correction itself vanishes exactly when b_i and the revision of P cancel. P here is a sum of conditional means. Replacing it by the raw sum of the misses changes the question.
