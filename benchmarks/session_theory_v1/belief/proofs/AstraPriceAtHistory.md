# What an act is worth at the history that issues it

**Guarantee.** Compare each act to the same continuation rule, conditioning on everything used to decide. If the true conditional advantage of the act is at least −δ_t at each actual history, the whole life loses at most E Σ δ_t against that rule, averaged over the true prior. A rule may include all its own future learning. Replacing the comparator during the life contributes an additional signed term, even with perfect knowledge and updates every turn.

This is improvement over the chosen comparator only. An agent can match a poor comparator forever. The result does not assert Bayes optimality, or a gain on each fixed body.

## 1. The price and the revision

Use finite undiscounted return with rewards r_0,…,r_{T−1}. Fold any terminal payment into the last reward. The history F_t includes the place, all current memory and all information used in choosing a comparator m_t and a command a_t. Include private selection randomness if needed. A continuation program m specifies what to do at every relevant history, including how it updates after a forced command. Define its value B_t(m) at this history under the true conditional law of the fixed body and any future randomness. Put B_T(m)=0. Let

    Q_t^m(a) = E_t[ r_t(a) + B_{t+1}(m) under the history produced by a ],
    g_t      = Q_t^{m_t}(a_t) − B_t(m_t),
    ε_{t+1}  = r_t + B_{t+1}(m_t) − Q_t^{m_t}(a_t),
    D_{t+1}  = B_{t+1}(m_{t+1}) − B_{t+1}(m_t),      D_T=0.

Here Q is an intervention at the current history. Observing the agent's own chosen command conveys no additional evidence after conditioning on the inputs to its choice. A frozen actor is one possible program. Another is the learning algorithm with its own writes. When comparing the latter, the old program must receive the actual row, including the forced command. It then uses its own specified subsequent updates.

By the tower property E_t ε_{t+1}=0. Add and subtract B_{t+1}(m_t) and telescope. On each life,

    Σ r_t − B_0(m_0) = Σ g_t + Σ ε_{t+1} + Σ D_{t+1}.                        (1)

Both sides of D at a given history use the **same posterior, place and time left**. For a fixed comparator the revisions vanish. Even a complete rewrite of the acting rule between visits is allowed if each issued command is still judged against the fixed comparator. No agreement of the places visited by the two lives is required.

For deterministic comparator command b_t=m_t(F_t), B_t(m_t)=Q_t^{m_t}(b_t). Suppose a fitted curve q̂_t gives the chosen command gain ĝ_t=q̂_t(a_t)−q̂_t(b_t)≥−η_t. Put e_t=q̂_t−Q_t^{m_t}. Then g_t=ĝ_t−e_t(a_t)+e_t(b_t). Hence

    E Σ r_t ≥ E B_0(m_0) + E Σ ĝ_t − E Σ [e_t(a_t)−e_t(b_t)]₊ + E Σ D_{t+1}.    (2)

One may replace ĝ_t by −η_t and charge only the negative parts of D. Common level errors cancel. For a randomized comparator use its mean action **value**, averaging over its command law when fresh randomness affects the continuation only through the command. Include a retained random seed in the state or integrate it jointly with the command. Substituting the mean command need not work.

An honest posterior makes the prediction surprise mean zero. It gives no sign to D. If the replacement actually maximizes B_{t+1} over a class including the previous program, then D≥0. Ascending a one-step curve at a visited place need not do this. If the comparator is always the deployed controller after rewriting and a_t is its own deterministic choice, g_t is identically zero. In that convention the entire expected gain is in the revisions. If the comparator is one unchanging program that includes its future writes, revisions vanish but its Q must price those writes.

**Three commands suffice.** Take a known deterministic body with a,b,c in [0,1] and total pay

    ε a + (1−b)(1−2c),             0<ε<1.

The first reward is ε a, the next command b sets a state 1−b, and c collects the remaining term. Start from the shared constant rule 0, worth 1. At each turn choose the best command with the current rule as continuation, then adopt that command as the new shared constant. The first choice is 1, worth an extra ε if only a changes. The new continuation at the next state is worth zero against the old 1, so D₁=−1. With c=1 the second choice maximizes −(1−b) at b=1. The final command is immaterial. The whole life gets ε. Replacing the product by bc gives D₁=+1 by the same steps. This failure requires neither a wrong belief nor a delay in writing.

**Repricing after evidence changes the answer.** At S the comparator stays for zero, or one may enter X for zero. A fair sign, fixed for life, determines the subsequent forced excursion. Including entry, the excursion pays +2 in six turns or −1 in two. The exact posterior mean bias at X relative to S is +½ before the first visit. One entry followed by the comparator is worth +½ for a long enough life. Always entering has prior-average long-run gain (2/6−1/2)/2=−1/12 per turn. The losing body returns to the choice more often. Repricing at each actual history against the original comparator stops further entries after disclosure on the bad body.

## 2. What the fitted curve would have to know

Suppress t and fix the comparator and chosen history. Let Y=f_θ(x,a) be the landing. With a fixed body θ let h_θ(y) be the next continuation value at y. Include in y any additional information needed by the program, such as the reward or the inputs of the write. For a frozen Markov actor a physical landing can suffice. Assume the functions used below are defined at all queried arguments under the posterior. Write bars for current conditional expectations, so h̄(y)=E_t h_θ(y) with y held fixed and ȳ=E_t Y.

    Q(a) = E_t[ r_θ(x,a)+h_θ(Y) ],             q̂(a)=r̂(x,a)+ĥ(ŷ).

With ĥ and ŷ fixed before the row, e=q̂−Q is exactly

    body mean error        r̂−r̄ + ĥ(ŷ)−ĥ(ȳ)
    curvature of ĥ        + ĥ(ȳ)−E_t ĥ(Y)
    continuation fit      + E_t[ ĥ(Y)−h̄(Y) ]
    shared uncertainty    − E_t[ h_θ(Y)−h̄(Y) ].                                   (3)

Only differences of this sum between the chosen and reference commands enter (2). If a mean landing is outside the state space, the first two terms combined still make sense, while separating them needs an extension of ĥ there. Extending h_θ to landings impossible under θ can likewise change the last two terms separately. Their sum is invariant.

For h_θ(y)=β_θᵀφ(y) the last expectation before its minus sign is Σ_l Cov_t(β_{θ,l},φ_l(Y)). For discrete Y it is Σ_y Cov_t(1{Y=y},h_θ(y)). It measures how the landing selects what happens next, even when every body is deterministic. For known Y the curvature and shared uncertainty terms vanish. An exact posterior mean h̄ at that landing plus the correct mean reward then suffices for this comparison.

With L a Lipschitz constant of ĥ, K a bound on its Hessian norm along all relevant segments, and σ_Y²=E_t‖Y−ȳ‖², the first two errors in absolute value are bounded respectively by |r̂−r̄|+L‖ŷ−ȳ‖ and K σ_Y²/2. If h_θ−h̄ has random Lipschitz constant L_θ, the last term has magnitude at most σ_Y √E_t L_θ². Subtract its mean-zero value at ȳ and apply Cauchy–Schwarz. These estimates need control of sensitivity as well as concentration. Pinning one landing does not imply a correct continuation fit or a correct reference command.

**Two distinct failures.** With a fair fixed sign θ, compare landing 0 with landing 1+2θ, and take known h(y)=1−(y−1)². The mean landing promises +1 while the alternative loses 3 in both bodies. In contrast, with known landing x=a and final pay −(x−θ)²/2 for θ Bernoulli(p), the exact posterior prefers p to 0 by p²/2. On θ=0, which has probability 1−p, the chosen command loses p²/2. Even a genuine expected improvement can lose on the particular body met.

## 3. What a lived row grades

Before letting the row affect either fit, form

    d_t = q̂_t(a_t) − r_t − ĥ_t(Y_t).

Its conditional mean is the sum of the first two terms of (3) at the issued command. The two components generally cannot be separated with one observation. The statistic cannot independently grade the continuation fit, the shared uncertainty term or the unissued command. A jointly correct posterior can price the last term internally. At the actual landing, for the **same** continuation program before and after the observation,

    E_t[ B_{t+1}(m_t) − h̄_t(Y_t) ] = E_t[ h_θ(Y_t) − h̄_t(Y_t) ].                 (4)

This is iterated expectation. A posterior reporting its own revision is no independent check of its calibration.

There is also an exact audit on a tape, allowing arbitrarily inaccurate fitted values B̂_t with B̂_T=0. Put c_t=q̂_t(b_t)−B̂_t(m_t) and l_t=B̂_{t+1}(m_t)−ĥ_t(Y_t). Define D̂ like D using B̂. Then

    Σ r_t − B̂_0(m_0) = Σ [ ĝ_t + c_t − d_t + l_t + D̂_{t+1} ].                 (5)

Expand one row. Everything except r_t+B̂_{t+1}(m_{t+1})−B̂_t(m_t) cancels. If one cannot reprice the old program, l_t+D̂_{t+1} is still readable as B̂_{t+1}(m_{t+1})−ĥ_t(Y_t). This decomposition exposes which recorded changes paid back a forecast. It does not identify the true terms of (2) separately. An unfinished stretch retains its last fitted value. Evaluating every term after the update destroys the pre-row interpretation.

## 4. A common gain and its limits

For one fixed deterministic target policy m write F for its state map. If a common gain ρ and a bias h exist with r_m=ρ+h−h∘F, define A_i=r_i+h(y_i)−ρ−h(x_i) on the actual command, including off-policy rows. On a continuous stretch of length n,

    nρ = Σ r_i + h(x_n)−h(x_0) − Σ A_i.                                         (6)

With a true joint posterior after observing these rows,

    n sd(ρ | tape) = sd(h(x_n)−h(x_0)−Σ A_i | tape).

All covariances matter. On target A_i=0 and a closed path removes both endpoints. A common error in action contrasts can persist however many times an old rule is observed. For example take y=(1−a)θ with pay y. The target a=0 has h=0 and ρ=θ. Any number of rows at a=1 tells nothing about θ. Endpoint terms apply separately across cuts unless resets are included in the transition law.

For a fixed comparator the expected advantage guarantee has an average-pay counterpart from (6), retaining the endpoint correction. An integrable bound on the bias span makes that correction negligible in expectation per turn as n grows. For changing comparators the finite-life result (1) avoids comparing unrelated offsets of bias functions.

**What a joint write would retain.** In an exact linear Gaussian observation model conditional on the design, stack C_i=−A_i and let Dz stack ρ+h(x_i)−h(y_i), so r=Dz−C. Write P=Var(z), B=Cov(z,C), V=Var(C). Then

    S=Var(r)=DPDᵀ+V−DB−BᵀDᵀ,
    Cov(z,r)=PDᵀ−B,                 Cov(C,r)=BᵀDᵀ−V.

Multiply either cross covariance by S†(r−D z̄+C̄) to update the corresponding mean. Given z, the still uncertain part of C has covariance V−BᵀP†B. A fitted body correction that depends on h can retain some coupling while losing this part. If old observations read only ρ−c exactly, both unknowns retain the same conditional variance and covariance. A genuine reading of ρ can then fix the old contrast c as well. Replacing c by its estimate as if certain removes that route. A coherent posterior uses the actual evidence once. If pay is determined by the landing, the identity is no second independent observation. Linearity for a given design does not justify ignoring the information that an unknown successor carries about the body.

**Disconnected sets.** A finite life always uses the remaining return with V⁰=0. If class gains exist with g∘F=g and r_m=g+h−h∘F, summation gives

    Vᵏ(x)=k g(x)+h(x)−h(Fᵏx).

A command paying r and landing at y earns over m exactly

    r−g(x)+h(y)−h(x)+(k−1)[g(y)−g(x)] + h(Fᵏx)−h(Fᵏ⁻¹y).

The two terminal terms cancel arbitrary class offsets in h. An irreversible change of gain lasts for k−1 remaining uses. True resets can reconnect classes. Seeing no exit on a changing finite tape does not prove there is none. The formulas are identities for the true continuation, with no requirement to simulate a future path. The finite-horizon version of (1) still applies when g,h do not exist.

**Verification.** `../bamdp/BamdpAstraPrice.lean` checks the pathwise telescope, the comparator revision and the three-command calculation. The conditional expectation and posterior arguments are hand proofs.

**From the independent check.** No equation was found wrong. The guarantee is the performance-difference identity averaged over the prior; what it adds is that pricing at the actual history takes care of the changed visits. It gives no credit for learning to a comparator that doesn't learn. The tape identity of section 3 holds for any numbers at all, so a tape that balances is no evidence that the fits are good.
