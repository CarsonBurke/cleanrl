# What one life can bound at the first different command

The size of a mistake depends on **which continuation is missing**. A common error of a million in two claims can be harmless. A single unseen contrast of that size can cost a million even with the next landing known exactly. There are two useful accounts. The first follows contrasts between actions. The second counts the rest of a life just once.

## Premises

* A finite undiscounted life of T turns has integrable pay. A history includes physical age, enough information to specify the posterior under the reference law, and the actual learner's memory. It also records a learner's private randomness as needed. Future private randomisation is independent of the hidden body given the history. Placement in a simulator alone need not be a sufficient state.
* Stars are for the Bayes agent under that law. Assume an attainable, measurable optimal command at each history. A tie may be resolved by copying the learner. The comparator knows the law. It is not told the hidden body. All comparisons below are identities for the proof, with no prescription to find that command.
* At the current decision freeze the **present** fitted stack of functions Q̂_j for all shorter clocks j too. V̂_j is its value at its own best command, V̂₀=0. The learner issues a best command of this stack now. Its future actual commands can come from subsequent refits. Each evaluation uses the memory at the history being evaluated. Freezing the stack does not freeze that input.
* P_u is the true conditional law of the next history after u, including the observation, reset if appropriate and memory write. All integrations below specify proof weights. They do not call for synthetic transitions. A claimed bound is measurable from the tape only when its weights and missing continuation terms are available.

## 1. The local comparison

At current history H and clock h let a be the command issued, b a Bayes command. For any clock j, history x and command u, define

    ĝ_j(x,u) = V̂_j(x) − Q̂_j(x,u),                  D_j(x) = V̂_j(x) − V*_j(x),
    T_j(x,u) = E_u[r + V̂_{j−1}(H⁺) | x],
    R_j(x,u) = Q̂_j(x,u) − T̃_j(x,u),               L_j(x,u) = T̃_j(x,u) − T_j(x,u).

T̃ is a specified one-row read. It can be the recorded pay and fitted written successor on a supplied row. Then R is observed disagreement and L includes the innovation. The sum R+L is independent of this choice. Using the same row to fit the head can make R vanish without making L small. An observed input's later recurrence does not make the *original* news vanish retroactively.

A mean landing read instead gives T̃ = W(m̂), W(y) = r(x,u,y)+V̂_{j−1}(write(x,u,y)). If m is the true mean, then

    L = [W(m̂)−W(m)] + [W(m)−E W(Y)].

Even the right mean can lose the second term. If the write at m is undefined, this read itself is ill posed. The held-out difference W(m̂)−W(Y) is observable on a chosen command and has conditional expectation L for a pre-row fit. It does not grade an unchosen command.

Subtracting the two action equations gives the exact gap

    V*_h(H)−Q*_h(H,a)
       = −ĝ_h(H,b) + R_h(H,a)−R_h(H,b) + L_h(H,a)−L_h(H,b)
         + (P_a−P_b) D_{h−1}.                                                    (1)

Indeed Q̂_j−Q*_j = R_j+L_j+P_u D_{j−1}, and ĝ_h(H,a)=0. Summing the left side in expectation on the learner's own life gives its loss against Bayes by telescoping. For an unissued b, R(b) is extrapolation too unless a tied one-step head sets it to zero by definition. One cannot charge it as observed disagreement. The child comparison cancels all shared mass, even if both estimates are badly wrong.

## 2. Stop at the first unsupported input

Keep the stack from (1). Set ν₁=P_a−P_b. At successor depth i let j=h−i and C_i be the histories whose reference command at this clock has a supported read. On the others, stop. Define

    ν_{i+1}(dy) = ∫_{C_i} P_{b_j(x)}(dy | x) ν_i(dx).

Here b_j(x) is a Bayes command. A coverage set can depend on the fixed current tape. A new command at an old place, or an old command with a new memory, may fail the test. At a covered x,

    D_j(x) = ĝ_j(x,b_j) + R_j(x,b_j)+L_j(x,b_j) + P_{b_j}D_{j−1}(x).

Consequently the last term of (1) equals

    Σ_{i=1}^{h−1} ∫_{C_i} [ĝ_j+R_j+L_j](x,b_j) ν_i(dx)
    + Σ_{i=1}^{h−1} ∫_{outside C_i} D_j(x) ν_i(dx).                               (2)

Substitute once per covered depth and use D₀=0. The total variation of ν cannot grow under restriction and a probability kernel. More precisely, the sum of absolute masses stopped across all depths is at most |ν₁|(whole space) ≤ 2. This follows by subtracting the stopped mass before passing the rest through the kernel. Two paths that meet before stopping cancel. Taking every C_i empty recovers (1).

The first integral contains the fitted disadvantage of the reference command. Covered Bellman errors alone do not control actor errors on that continuation. For any term ∫u dν, an upper bound is ∫[u]₊dν⁺ + ∫[−u]₊dν⁻. This charges the needed signs only. Keep the negative initial ĝ when possible. For a common clock error c_j, c₀=0, replace D_j by D_j−c_j and R_j by R_j−(c_j−c_{j−1}) throughout (1) and (2). Both identities survive. In particular it is misleading to pay for a large common level separately on each branch.

The weights after the first decision are signed differences of visits following the optimal continuation, stopped at the boundary. An agent generally cannot read them from its own life. The boundary term includes the full continuation from that point, even if it later returns to places on the tape.

## 3. A single suffix for the entire life

Let τ be the first strictly suboptimal command, with τ=∞ if none. The command and any random seed selecting it have been seen, the outcome has not. This is a stopping time for the proof under the specified Bayes law. It generally cannot be found from data alone. Up to τ an optimal rule can copy the issued commands. Telescoping the optimal value on that prefix gives, with G_i the realised pay from turn i to the end,

    loss = E_actual 1_{τ<T} [Q*_τ(H_τ,b) − G_τ].                                  (3)

Now freeze the stack available at τ. For each i≥τ use this same stack at clock h_i=T−i, including in the future-action gap, and put

    d_i = Q̂_{h_i}(H_i,a_i) − r_i − V̂_{h_i−1}(H_{i+1}).

The bracket in (3) equals pathwise

    −ĝ_τ(b) + d_τ − R_τ(b) − L_τ(b)
       + Σ_{i>τ} [d_i + ĝ_i(a_i)] + P_b(V*_{h_τ−1} − V̂_{h_τ−1}).                 (4)

Indeed the sum on later actual commands is V̂ of the child reached minus G_{τ+1}. The actual command is greedy at τ, so substituting the definition of d_τ reduces (4) to (3). Later actions can be greedy in the later fit and still have nonzero ĝ_i in the frozen one. Subtract any common child error from that sum and add it inside the last expectation. More generally adding a state potential c_j to both fitted heads changes R+L by c_j−P_u c_{j−1} and D by c_j. All such terms cancel in the full identity when c₀=0.

This formula needs one signed missing child comparison. At the next child it carries the **entire** best continuation, including any subsequent options. The actual suffix is paid for once. If the pessimistic error concerns the other child it is in the last term. An excessive claim about our chosen branch may instead show up in the actual suffix. It is a mistake to charge it again as a missing counterfactual.

### A support limit without a critic

For an arbitrary fixed comparison program, let w_i be the density of the absolutely continuous part of its law of the prefix through payoff i relative to the actual program's prefix law. Let s_i=1−E_actual w_i be its singular mass. With pay in [m,M], comparison pay minus actual pay belongs to

    E_actual Σ_i (w_i−1) r_i + [m,M] Σ_i s_i.                                    (5)

Integrate r_i against the two parts of the comparison measure. This is a statement about probability laws, not how many distinct input points occur in one file. It can be applied to shorter sufficient records too when their laws are available. A deterministic action in the topological support of a continuous action distribution may still have singular law. An event with nonzero probability in a law may never appear in one sample. In particular (5) does not give the density of a missing Bayes comparator.

## 4. The irreversible example

Take any common prefix and h further turns. A single command x in [0,1] fixes the known next position x forever, at zero immediate pay. Later pay is θ f(x) on each of h−1 turns, with no further control. A smooth f in [0,1] is zero on the old band and attains 1 outside. The two specified birth laws put θ at g₊>0 or at −g₋<0. Every observation made while confined to the old band has exactly the same law. Even the first new landing is known perfectly.

A learner missing the link has the same u=E f(x) under both. With D₊=(h−1)g₊ and D₋=(h−1)g₋ its losses relative to the two laws' own Bayes agents are

    D₊(1−u),     D₋u.

At least one is at least D₊D₋/(D₊+D₋), with equality when u=g₊/(g₊+g₋). In particular the symmetric floor is D/2. These are different laws agreeing on the observed band. For a single given mixture the current Bayes decision can depend on its specified mixing weight. This is no positive regret lower bound against the Bayes rule of that same given mixture.

Take a critic with zero continuation and zero initial action claims at this fork. Its current R, L and ĝ are zero for all commands. Stop (2) at the first children. The signed boundary term is **exactly** the loss in each law, and no later decision loses anything. The missing value is missing at decision time, even if the chosen branch reveals it later. This matches the worst order. There is no converse from large value uncertainty alone. If both laws give the same ordering, or there is a free disclosure before locking in, the loss may be zero.

## 5. What a physical link would have to control

For any coupling of written children A from a and B from b the last term of (1) is

    E[ V*_j(B)−V*_j(A) − (V̂_j(B)−V̂_j(A)) ],       j=h−1.                        (6)

The needed premise is an upper bound in this direction. A feasible continuation gives a lower bound at A, but the same kind of evidence at B cannot rule out superior options.

One sufficient condition uses a distance d on the **augmented** states. On the pairs in question the same command is feasible on both sides. For the command optimal on side B suppose its expected pay advantage over using that command at A is at most L d(B,A). Suppose its full next observations and writes admit a coupling with E d(B⁺,A⁺)≤β d(B,A) supported on pairs with the same property. Then

    V*_j(B)−V*_j(A) ≤ L (1+β+…+β^{j−1}) d(B,A).

Proof by induction from zero. Evaluate the optimal command at B and bound V* at A below by the value of the same fixed command at A with optimal continuation. This is a pointwise value inequality. It does not supply A with private information from B. Apply the coupling and the previous bound at the children. More generally it suffices to have a feasible matching command with those two inequalities. Subtract the fitted contrast inside (6). This is a condition on the paired directions, with no global maximum over critic errors.

Knowing one component of a one-step landing can help the immediate pay read. It does not imply this comparison, even with zero error at the first landing. At a common physical reset the next-state difference may still include a full-life difference between the two memories.

## 6. Fresh starts change the comparison

Let H be episodes left. Pay is measured above a fallback. Each of N equally likely possible bodies has its own useful response. This time the benchmark is told which body is present. The bound applies even to the optimal Bayes learner of the specified *uniform* law, relative to being told. It does not by itself imply any shortfall of that Bayes learner against itself.

The following packing is on **records of whole contingent episodes**, not on distances between motor sequences.

1. There is a simultaneous coupling with one common null record and private seed independent of the uniform body index. Each body follows that same record until it is exposed. This is a proof coupling, without generating records. Given any common past and fixed learner randomness, on the common trajectory of an episode at most one still possible body can give a different transcript. In that body grant immediate identification and success. A first useful clue counts as a difference, even if it is not a full success. The common trajectory can itself include random resets and the learner's within-episode feedback.
2. Each such distinct test costs at least c>0 in pay relative to fallback including on success. Idle and uninformative episodes earn at most fallback. On success grant a gain of g>0 per episode including the successful one, and no further costs. There is no other way of gaining above fallback. Performance on one episode does not cause irreversible physical damage.
3. A learner told the response can earn D=(gH−c)₊. All comparisons use the same real clock. The cost and gain bounds must hold pathwise or conditionally under the coupling. These are class assumptions, with no corresponding estimate here for a jointed body.

With D>0, condition on this auxiliary common record and random seed. Conditioning on actual observed failures would instead change the odds. Let m≤min(N,H) be the number of distinct alternatives exposed along it. The alternative exposed after j previous distinct ones incurs at least j(g+c) loss to told. Waiting longer or repeating an old test can only add to that price. Each of the other N−m alternatives incurs at least D+mc. Uniform averaging proves

    loss ≥ (g+c)m(m−1)/(2N) + (1−m/N)(D+mc)
         = (1−m/N)D + (m/N)[c(N−1)+(g−c)(m−1)/2].                               (7)

This bound holds in conditional average over the uniformly chosen alternative, then in expectation over the common record. The second bracket is at least (N−1) min(c,(c+g)/2). Hence

    loss ≥ min{D,(N−1) min(c,(c+g)/2)} ≥ min{D,c(N−1)/2}.

The conclusion is trivial at D=0. For g≥c this gives min{D,c(N−1)}. In particular if g≥c and N≥gH/c, staying at fallback attains the bound and is Bayes-optimal in this ideal class. In the equality model with m distinct consecutive attempts and fallback after m failures, (7) is exact. For example c=1,215, g=2,700, H=90 and m=N=10 give 17,617.5.

More generally if each whole episode on the common history can distinguish alternatives with total prior mass at most r, the chance of no distinguishing clue in j episodes is at least (1−jr)₊. Union bound the mass along the common record, then average. This use of r requires a bound in the original prior on the newly exposed set, not independence of attempts.

### How a graded observation changes the result

Let I be the unknown pay-relevant class, with entropy at most log N. In episode i write J_i for the conditional expected decrease in its posterior entropy after the whole record. Define δ_i as the conditional expected difference

    V_told,θ(before) − realised episode pay − V_told,θ(after),

where the agent told θ is compared on the same clock from each of the two states. It can execute the supplied episode, so the conditional mean loss is nonnegative. These δ_i telescope in expectation to the loss against being told. For a supplied program suppose

    δ_i ≤ A J_i + ε_i.

Then loss ≤ A log N + E Σ_i ε_i. The Bayes optimum cannot lose more against told than any such feasible program. The proof sums the inequality and uses the entropy left at the end being nonnegative. No information quantity is paid to the learner. One can replace entropy by any nonnegative potential whose expected decrease covers the loss at that price.

With equal compatible alternatives and exact records, a geometric-mean reduction by a factor α<1 on every still costly episode of conditional loss at most B suffices with A=B/(−log α). A deterministic test of a single index among m equally likely alternatives supplies binary entropy of 1/m. A cue that independently reveals everything with probability 1/N² per episode and is otherwise blank changes at most 1/N of records over N episodes in a coupling. Merely having a nonzero clue does not imply a logarithmic price.

With exact linear observations of d fixed coefficients take the unobserved rank as potential. If δ_i is at most B times the conditional expected increase in rank plus ε_i, the loss is at most Bd + E Σ ε_i. For example this holds when the conditional loss is at most B and every episode with positive loss supplies an independent equation surely. The property that matters is that *costly* episodes earn pay or teach something that reduces the potential. Common forward speed on the fallback can teach nothing about the difference between alternatives.

### Contraction is insufficient for a useful count

One reset and one impact suffice. The first command selects a direction x. Only the hidden aperture I_θ produces a different landing. Outside it the whole observation is identical. Each aperture can be a disjoint interval, however narrow. Within a physical branch the old position is forgotten immediately, and the episode has no further controlling choice. Equal-norm directions allow ordinary speed pay with equal effort. Even smooth responses supported on the disjoint intervals work without a uniform modulus. This example concerns physical state contraction, which need not hold in memory as well.

A sufficient additional premise is positive width on the space of contingent programs. Suppose the set of programs exposing each alternative on a common record has mass at least r under **one and the same** probability measure on programs, and each program exposes at most b alternatives. Integration of the indicators gives Nr≤b. This is a statement about a measure supplied by the law, not a proposal for sampling. A totally bounded course metric with robust disjoint balls can supply a finite bound. Such a bound may be much too large to matter. A one-step length scale, a smooth immediate reward or a count of contacts by itself gives no useful r.

### The exact price of delaying one reproducible episode

Suppose resets are iid given a fixed body, all information can be retained or deliberately ignored, and two supplied one-episode programs A and B can both start from the common original memory. Take expectations **before either outcome**. If m_A,m_B are the written memories, then

    E V*_n(m_A) ≥ E [r_B+V*_{n−1}(m_B)].

From the next independent reset, after A, run B from the saved original information and disregard A. The joint law of B and the rest of this supplied continuation is unchanged on marginalising A. Here n≥1 counts whole episodes after the opening choice, so the two Q* values below have n+1 episodes remaining at that choice. Dropping the last episode of an optimal n-episode course loses at most R_max, an episode upper bound. Hence

    E[V*_n(m_B)−V*_n(m_A)] ≤ R_max−E r_B,
    Q*(B)−Q*(A) ≤ R_max−E r_A.

A conditional comparison of a particular lucky outcome with a particular failure can be much larger. The proof also needs the opportunity itself to recur, not just the same simulator coordinates with a different hidden resource. A procedural learner that cannot reconstruct the old information need not obey the inequality. Repeatedly foregoing a reproducible opportunity can still lose the whole life.

### A given record with repeated tests

For the ideal equal-index model allow any supplied schedule of attempts, including repetitions and idle turns. On the common failure record index episodes j=0,…,H−1. Let t_j indicate a test, u_j its being a first test of that index, and d_j count distinct previously tested indices. Then the exact pay above fallback is

    Σ_j [ u_j g(H−j)/N − t_j c(1−d_j/N) ].

Average this over the common randomness if needed. The probability of first succeeding at j is u_j/N. Test prices are paid only while there has been no success. Distinct tests can cost equally in every order under this law. With H≥N and g≥c all N consecutive tests if necessary cost (g+c)(N−1)/2 relative to being told. Each extra distinct test up to N has nonnegative unconditional marginal pay, [g(H−j)−c(N−j)]/N. Repeats prolong failure and can delay informative observations. If each outcome is instead independently successful with chance q, the corresponding survival and first-hit weights are (1−q)^{d_j} and u_j q(1−q)^{d_j}, and told pay is D[1−(1−q)^N]. Orthogonal directions of an approximator do not imply either law.
