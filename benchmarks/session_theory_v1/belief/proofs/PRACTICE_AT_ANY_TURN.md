# What practice earns at any turn

Consider one learning program and a finite life ending at T. The evaluator may fix the body or condition on a law over bodies. In both cases use the same evidence for both rules at a comparison. History h_t is taken before command t. It includes place, age and the learner's full memory m_t. A smaller state is valid if it suffices for both continuations being compared. All expectations below exist. A supplied change of behaviour must have well-defined conditionals on the histories it reaches.

## 1. What back rows can do

For a fixed rule p in a fixed body, let τ be the first entry after the present command into a given set B, or T if no entry occurs. Its exact command value satisfies

    Q_t^p(h,a) = E_{h,a,p}[Σ_{j=t}^{τ−1} r_j + V_τ^p(h_τ)].

This follows by conditioning at τ, with V_T=0. A change confined to what happens from entry onwards affects the preceding command contrast only through the difference of the two expectations of the boundary value change. Even a large constant change has zero effect if both commands reach that same value with certainty. The fact that a rule always falls does not specify the sign of its slope.

Replay also changes the rule itself. Take two terminal places U and B with pay a−.1a² and −a−.1a². At zero a shared actor a=w trained on their exact values has replay derivative (n_U−n_B)/(n_U+n_B). Its update points the wrong way for U as soon as B predominates. Conversely with separate actors and a common fitted linear command coefficient, equal numbers of commands +d and −d within each place, d>0, give the same coefficient by least squares. Both examples have zero value after landing.

More generally, for a differentiable actor with Jacobian J and a first-order ascent update using a fixed positive metric inverse M, one old place y contributes

    J(x) M J(y)' ∇_a Q(y,p(y))

to motion of the command at x, before multiplying by the weight of that row. There is no derivative of a landing target in this term. A change of critic, normalisation or optimiser state can add further terms. In cleanrl/one_life_neural_v5_lives.py, actor_loss and lessons use old places for the actor. An intervention that replaces weights while keeping replay cannot distinguish these routes.

## 2. Two different numbers at a place

Let U_t=E_t Σ_{i=t}^{T−1} r_i for the actual learner and n_t=T−t. With q_t=E_t r_t, define w_t=U_t/n_t−q_t. For t<T−1,

    w_t = (n_t−1)/n_t E_t[r_{t+1}−r_t+w_{t+1}],        w_{T−1}=0.       (1)

Substitute U_t=q_t+E_t U_{t+1}. In particular, at every bounded stopping time τ between t and T,

    U_t = E_t[Σ_{i=t}^{τ−1} r_i + n_τ (r_τ+w_τ)],                        (2)

where the last product is zero at T. The decision to stop at τ must be known before command τ. Equation (1) is the two-turn version of the reset equation in AstraRetainedWrite.md. Acceleration with a completely frozen rule can give positive w.

For learning itself let F_i(h;m) be the expected remaining pay of the command rule encoded by m, with further learning disabled. Preserve its usual response to place, physical resets, command randomness and clock. Its first action law at m_i must equal the actual program's. If the command rule needs a recurrent state even with learning off, use that rule's ordinary recurrent update in the frozen continuation. Below m_i at i+1 denotes this transported, untrained version. Keep the evaluator's information current in both values.

    N_i = U_i − F_i(h_i;m_i)
    D_i = F_{i+1}(h_{i+1};m_{i+1}) − F_{i+1}(h_{i+1};m_i).

The landing is identical in the two terms of D_i. The old frozen rule satisfies

    F_i(h_i;m_i) = E_i[r_i + F_{i+1}(h_{i+1};m_i)].

Subtract this from the recursion for U. Successive conditioning, with the indicator i<τ known at i, gives

    N_i = E_i[D_i+N_{i+1}],
    N_t = E_t[Σ_{i=t}^{τ−1} D_i + N_τ].                                  (3)

The scaled number N_i/n_i uses label (D_i+N_{i+1})/n_i. Equivalently each D_i/(n_i−1) for i<T−1 is a gain per remaining turn and receives exactly n_i−1 uses in the total. This division is an average over the remaining places, not a claim that the command is used equally often at each one. D_i may be negative. It compares two successive frozen rules. Deleting a row while both programs keep learning is a different comparison.

If A_i^m(h,a)=E_{h,a}[r_i+F_{i+1}(h';m)]−F_i(h;m), the learning program's advantage is

    A_i^life(h,a) = A_i^{m_i}(h,a) + (E_{h,a}−E_h)[D_i+N_{i+1}].          (4)

So it is the change of expected later learning caused by the command that counts. For an arbitrary supplied stretch d followed by ordinary learning, while the learner writes on the supplied rows, its incremental value is

    E_{d,t}[Σ_{i=t}^{τ−1} (A_i^{m_i}(h_i,a_i)+D_i) + N_τ] − N_t.         (5)

To prove this, replace A_i by the conditional expectation of r_i+F_{i+1}(h';m_i)−F_i. Adding D_i gives a telescoping sum along the supplied stretch. No partition of the life enters (3)–(5).

**What a lived row gives.** With any integrable history-based estimate H_i, H_T=0, define Z_i=U_i−H_i(h_i;m_i). Then

    Z_i = E_i[r_i+H_{i+1}(h';m_{i+1})−H_i(h_i;m_i)+Z_{i+1}].             (6)

Read each H at its own date under a consistent definition of the tracked state. Splitting the label at H_{i+1}(h';m_i) gives the change through the write plus the held rule's one-turn residual. Omitting the latter requires its conditional mean to vanish. Equation (6) is exact even for a poor H, but then Z must also correct H. It gives an equation on state and memory pairs reached by the learner. Neither the first command in an untried stretch nor its resulting memory is identified just by knowing the update code.

## 3. What one finished case predicts

Specify comparable practice opportunities before seeing the outcomes. For example, use a component G of a curve of expected gains per remaining turn under supplied practice at matched ages, experience and initial competence. Each comparison counts any loss of competence elsewhere. The rise of realised pay on a trajectory need not observe G. Movement of the body, selection of practice and continuing changes to the context all matter.

An explicit birth belief for unselected comparable opportunities j is

    G_j = μ + A + ε_j,      Var A=c,      Var ε_j=d,

with independent centred Gaussian components. A back reading b=G_B+noise with independent Gaussian variance s² gives

    E[G_U | b]   = μ + c(b−μ)/(c+d+s²),
    Var(G_U | b) = c+d − c²/(c+d+s²).                                   (7)

Use c+d+s²>0. These formulas follow by subtracting the linear regression on b, whose remainder is independent by joint normality. For whole curves use covariance matrices C, D and S. Replace c/(c+d+s²) by C(C+D+S)⁺ and c²/(c+d+s²) by C(C+D+S)⁺C on the observed support. The unconditional law of the one finished curve is the same for all decompositions with the same total covariance. Even measuring it exactly need not reveal how much is common.

Exchangeability alone gives equal unconditional means. For square-integrable rates, E[G_U | G_B]=G_B almost surely implies E[G_U G_B]=E[G_B²]=E[G_U²]. Thus E[(G_U−G_B)²]=0. Copying the first curve as a conditional mean everywhere requires equality of the two realised curves.

**Which way paid first matters.** Consider two birth laws. Choose a pair fairly from one column. Conditional on the chosen pair, draw the two rates independently, each equally likely to take either entry.

    Law A       Law B
    (4,6)       (0,6)
    (0,5)       (4,5)

The first payment of each occurs on practice turn 7−rate, with zero pay before. Practise both equally up to the first payment, observe ties and break them fairly, then continue only the winner, whose future observations depend only on its rate. In either law each rate is uniform on {0,4,5,6}. Each tie at a given rate has probability 1/8. The events of a sole winner at 5 and at 6 each have probability 1/4, and the winner's identity is fair. Thus the entire observed histories have the same law. Given a sole winner at 6, the other rate is 4 under A and 0 under B. The two predictions straddle the birth mean 3.75. Even infinitely many independent repetitions with a fresh latent pair each time cannot distinguish the laws.

**What only spread can do.** Replace the two pairs by (6,6,0,4) and (5,5,2,2) in A, and (6,6,2,2) and (5,5,0,4) in B. Draw each way's rate independently and uniformly from the four entries of the selected tuple. The observation law is still identical. When both are low, the two conditional low laws are mixed in equal proportions in either model. When just one is low, it is unobserved. Given a sole winner at 6 the remaining mean is 2 in both laws. If practice reveals that rate before the decision to keep it, the mean gain over a fallback of 3 per use is 1/2 in the dispersed case and zero in the constant case.

In general write C for the expected shortfall from taking the supplied stretch then restoring the fallback, against continuing normally throughout. This includes elapsed time and any learning foregone. Let X be the conditional mean additional remaining pay at release from keeping the new continuation versus actually restoring the fallback. If the choice is free at release, the gain is

    −C + E[X₊].

For a committed continuation only the mean of X enters. If X lies in [a,b], a<0<b, write μ=E X, v=Var X and m₂=μ²+v. Then

    max(0,μ,(m₂−aμ)/(b−a)) ≤ E[X₊] ≤ (μ+√m₂)/2.                          (8)

The lower bound follows from x²≤a x+(b−a)x₊ on the interval. It is sharp. When the third term dominates, use probabilities (m₂−aμ)/(b(b−a)) at b and (m₂−bμ)/(a(a−b)) at a, with the rest at zero. Otherwise use a law of one sign with the prescribed moments, supported on 0 and m₂/μ when μ≠0.

The upper bound follows from E|X|≤√m₂ and is attained when ±√m₂ fit. For asymmetric ranges the sharp upper bound in the remaining cases is

    b v/[v+(b−μ)²]             if √m₂>b,
    μ + (−a) v/[v+(μ−a)²]      if √m₂>−a.

For the first case put t=(m₂−bμ)/(μ−b). Feasibility gives a≤t<−b. The parabola b(x−t)²/(b−t)² majorises x₊ on [a,b]. For x≥0 the difference times (b−t)² is (x−b)(b x−t²)≥0. A law on t,b with mean μ has precisely the prescribed second moment and attains equality. Reflect X for the second case.

The variance in (8) is the variation of the conditional forecast at release. Unknown differences never revealed by then add no direct option value. Without a coupling premise like (7), the first completed learning curve fixes neither μ nor v for another one.

## 4. A mean can already value selective retention

Take a supplied stretch of length l starting with n turns left. Define C as above, including the cost of recovering a degraded fallback. Let Z be the advantage per remaining turn of continuing with the new memory over restoring the fallback. Both continuations include all further learning. Let X=E[Z | evidence at release]. The actual learner retains the change with conditional probability q. Its final randomisation must use no additional information about Z. A deterministic choice is included with q equal to zero or one.

    gain over no stretch = −C + (n−l)g,
    g = E[qX] = E[q] E[Z] + Cov(q,X)
      = E[X₊] − E[(1−q) X₊ + q X₋].                                      (9)

Here X₋=max(−X,0). This follows by conditioning at release. When release time is random, put the realised number of remaining turns inside the expectation. Formula (9) also applies to two supplied alternatives at a common landing. No binary keep command is assumed for a general net. In that case use (4) or (5) with its actual continuation instead.

If E Z=0 and the learner always takes the better *conditional* continuation, g=E|X|/2. With no ability to sort, constant q gives g=0. The earlier critic can learn the mean of the outcome of the whole adaptive rule. It does not have to learn a variance separately. But if the post-write learner sees only a width that is identical after good and bad readings, it cannot use that width to make opposite choices at the same place. Further, improvement over crawling forever is different from improvement over waiting one turn and obtaining the same option. In the latter case, if the opportunity is unchanged and g is a constant rate, starting now earns just g more.

For commands, condition (1) on h_t,a_t on the right. The resulting w_t(h_t,a_t) must be added to E[r_t | h_t,a_t] to obtain Q_t^life(h_t,a_t)/n_t. A command that pays c−d once and c thereafter has w_t=(n_t−1)d/n_t, which is positive when d>0 even though the command loses d in total.

## 5. What a random write can show

Consider a private random input to the learner after an observed physical landing and before the next command. For example, in the v5 learner the first replay slot is fixed, but ordinary older slots are sampled. Let I mark an event of a fresh random slot. Condition on the history h before exposing this random input, with p=Pr(I=1 | h) in (0,1). Treat the unused private randomness as random. To interpret the effect as changing that slot alone, all other random inputs must have the same conditional law and be coupled independently of the change. Conditioning on a fixed generator state can instead make the event deterministic.

For Y the sum of any specified later pays, and any baseline B known at h,

    E_h[(I−p)(Y−B)/(p(1−p))] = E_h[Y | I=1] − E_h[Y | I=0].              (10)

The physical landing at the write was held fixed. Any effect of this random input goes through the learner. With branch means μ₁, μ₀ and conditional variances s₁², s₀², the variance on the left before expectation equals

    s₁²/p + s₀²/(1−p) + [B−(1−p)μ₁−pμ₀]²/[p(1−p)].

Evaluate the two possible coefficients 1/p and −1/(1−p) to verify both identities. Rare events can be prohibitively costly. The same computation for an act also includes physical effects until a reset. A difference between logged writes on selected rows without an exogenous contrast has no such interpretation.

For total future pay one can stop the sum before a later command τ and include a forecast of U_τ instead. The bias in (10) is exactly

    E_h[Û_τ−U_τ | I=1] − E_h[Û_τ−U_τ | I=0].

The forecast here must be fixed by τ. Training it on the very future under judgment needs another argument. If the future behaviour is changing, carry the memory that will determine its continuation. Replacing the historical memory on replay by today's changes the question.

The identity is local to the supplied change and the histories in support. An observed per-use advantage g gives g times expected uses if the conditional mean effect is g given that use at each later date. An error at most ε in those conditional means then costs at most ε times expected uses. For a counterexample, take two bodies with identical observations for the first k uses of the new commands. Only in one body does use k+1 reveal a fair sign. The learner earns +1 per remaining use on the good sign and safely returns to zero otherwise. In the other body it earns zero. Through k the same memories, widths and short contrasts are compatible with a difference of (n−k−1)/2. Whether short practice leads to sustained use and whether its gains persist are additional facts.

## 6. How an intervening turn can erase the option

Now include the current command in the critic input C_i. The memory summary may be incomplete. On the real path put G_i=Σ_{j≥i} r_j, W_i=G_i/n_i−r_i and w_i*=E[W_i | C_i]. The exact sample equality for W_i in (1) continues to hold. At the population means, the right side of the regression in (1) minus w_i* is

    −(n_i−1)/n_i E[W_{i+1}−w*_{i+1} | C_i].                               (11)

This vanishes at every age if and only if the full-return conditional means solve every one-step equation. The proof is substitution followed by backward induction, with W_{T−1}=0. The next residual having zero mean given C_{i+1} does not supply (11).

For example, at the opening pay −C once and learn a fair sign, or wait for zero and learn nothing. Both choices have positive probability. On the second turn a neutral command pays zero and the critic sees identical place, command, age and width in all cases. For the rest of the life the actual learner earns 1 per turn after a good sign and zero otherwise. Its memory **does** retain the relevant information. The true gain is (n−2)/2−C. The stepwise regression gives the same second-turn prediction in both arms. Consequently n times the opening difference of predicted mean reward plus w equals −C, even with unlimited data. Suppose subsequent critic inputs suffice from the third turn on. A single bit at the neutral turn saying whether practice occurred restores the correct opening mean. It need not identify the sign at that turn, although the actor needs it later.

### Which part of the old command must survive?

Fix a supplied scalar contrast s_i measurable from C_i, for example a centred command score, zero outside the decisions of interest. Let T_i=Σ_{j≤i} s_j. Take functions ŵ_i(C_i) with ŵ_{T−1}=0 and define

    Y_i = n_i (r_i+ŵ_i),
    d_i = n_i ŵ_i − (n_i−1)(r_{i+1}−r_i+ŵ_{i+1}),      d_{T−1}=0.

Since d_i=(Y_i−G_i)−(Y_{i+1}−G_{i+1}), there is an exact pathwise equality

    Σ_i s_i(Y_i−G_i) = Σ_i T_i d_i.                                       (12)

No assumptions on the state or the updates enter. In expectation the current r_i in the left side can be replaced by E[r_i | C_i]. If instead it is a fitted mean, include that fit's contrast error separately.

Let Z_i contain the full sufficient state including command, with C_i a function of it, and assume that conditional on Z_i the law of (r_i,r_{i+1},C_{i+1}) does not depend on the past contrast. Let u_i=E[T_i | Z_i]. Then the expected right side of (12) equals Σ_i E[u_i d_i]. For a population stepwise fit with E[d_i | C_i]=0, its exact error on the supplied contrast is therefore

    Σ_i E[(u_i−E[u_i | C_i]) E[d_i | Z_i]].                               (13)

The absolute value is bounded by the product of the two root sums of mean squares. In particular a single additional scalar carrying u_i for this contrast suffices if the augmented equations are solved exactly and the conditional independence holds also for the augmented next input. A full Markov state with the joint transition of rewards and memory suffices. It is enough to match the single aggregate moment E Σ_i u_i d_i=0 when only this contrast is wanted. Different contrasts can require different coordinates.

For one random opening I with fixed conditional chance p and score (I−p)/[p(1−p)] only at the opening, this scalar reduces to

    u_i = [Pr(I=1 | Z_i)−p]/[p(1−p)].

It asks what the current state and memory still reveal about how the learner got there. The statistic is necessary if protection at that date is required against *every* square-integrable conditional residual b(Z_i) with E[b | C_i]=0. Indeed E[u_i b]=0 for all such b implies u_i=E[u_i | C_i], by taking b=u_i−E[u_i | C_i]. For a restricted family of misses or cancellations across dates that stronger premise need not be necessary.

For a Markov full state the statistic satisfies u_0=s_0 and u_{i+1}=s_{i+1}+E[u_i | Z_{i+1}], by conditioning past the intervening state. In a memory that records every old command u_i may equal the full running sum. That sum can have prohibitive variance. A conditional expectation on the compressed place alone does not in general satisfy (13)'s premise. Nor is an estimated u_i a predictable instrument merely because it was fitted on the same tape. These statements identify the error in an equation. They do not make the needed future influence observable at an unvisited state.
