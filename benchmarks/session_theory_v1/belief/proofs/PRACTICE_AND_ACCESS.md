# How much practice must cost before its value is known

Sections 1–3 are comparisons on stated learning curves. Sections 4–5 ask when those comparisons describe a learner that changes its own places and memory. The labels for outcomes in the proofs need not be inputs to the learner. Nothing here constructs an opening or selects a command to gather evidence.

## 1. Compare areas under the curves

There are n uses left. The old skill pays c, teaches nothing and is always recoverable at no cost. A further way j pays f_j(i) on its ith use counted from now. It is rested, meaning that pausing it changes neither its competence nor its observations. Each curve is bounded and nondecreasing. Imagine that all potential curves are fixed at the start. If the learner is told them, put

    S_j(k) = Σ_{i=1}^k (f_j(i)−c),                 M = max(0, max_j S_j(n)).

Then the best pay is nc+M. In fact S_j(k)≤k S_j(n)/n by monotonicity. Summing over the numbers of uses of each way proves the upper bound, and a single way attains it. For a supremum without attainment the statement holds for suprema. Exact accounting gives

    S_j(n) = n(f_j(1)−c) + Σ_{i=1}^{n−1}(n−i)[f_j(i+1)−f_j(i)]
           = n(u_j−c) − Σ_{i=1}^n [u_j−f_j(i)]                            (1)

for any stated ceiling u_j. The sum of rises in the first line is the gain from practice compared with holding the first competence fixed. It may be positive even when this way loses to the old skill or to another way. Two ways can both learn and end at very different levels.

With unknown curves and no information gained by waiting, every use of the old skill can be deferred to the end. For any rule, its non-wait choices can be made in their original order, keeping a record of the waits for the rule's internal clock. The observations at those choices are unchanged. With one rising way the optimal surplus is thus the supremum of E S(τ) over stopping times τ≤n for the revealed observations. Given any particular first use and continuation rule, price its actual remaining surplus at the memory after the row. With many unknown curves the optimum W satisfies

    max(0,max_j E S_j(n)) ≤ W ≤ E M.                                         (2)

The lower comparison commits in advance and the upper reveals all curves. A fixed policy may be worse than either. Even in a sure world, treating the crawl as freely available is wrong if shared writes destroy it. The cost then includes the pay lost to deterioration or recovery.

## 2. One improving way, exact prefix observations

Assume a class of deterministic curves f and noiseless observation prefixes, including any side information. The old skill teaches nothing. Use finite classes, or suppose the prefix envelopes below are measurable. Let

    M_f    = max(0,S_f(n)),
    U_f(k) = supremum of M over curves giving the same first k observations,
    D_n    = sup_f min_{0≤k≤n} [U_f(k)−S_f(k)].                             (3)

The prefix includes all its realised pays. The deterministic minimax regret to a learner told the curve is exactly D_n. For any deterministic learner, if it finishes after K uses then every curve with that prefix also finishes there. Its worst compatible regret is U_f(K)−S_f(K). Conversely, if every curve has a prefix with charge at most D, the first such prefix is determined by the observed history. This gives one common stopping time for the whole class. Use D=D_n. This is an existence statement about shared information. It gives no computational prescription for obtaining the envelopes. Since a prior concentrated on one curve gives Bayes the told value, the same worst regret holds against Bayes across all priors on the class for a learner that does not receive the prior.

For a profitable curve the charge at n is zero. A losing curve can force large loss when early stopping would leave a large gain hidden and late stopping would already have spent too much.

### How much private randomisation can save

The randomised minimax expected regret lies between D_n/e and D_n. For D_n>0 take a curve f whose every charge is at least D, for any 0<D<D_n. At n this implies S_f(n)≤−D. Thus b(k)=−S_f(k) is concave, b(0)=0, b(n)≥D, and b(k)≥0. For any randomised learner let K be its final number of uses on f, X=b(K)/D, and αD its worst expected loss. Then α≥E X.

For 0≤x<1, all k with b(k)≤xD form an initial segment. A curve matching through its last index can have M arbitrarily close to at least (1−x)D. Couple the learner's coins. On X≤x the learner stops on that same prefix, and its regret on the alternative is at least D(1−x+X) up to the supremum error. On the complementary event regret is nonnegative. Thus with F(x)=Pr(X≤x),

    α ≥ E[(1−x+X) 1{X≤x}] = F(x) − ∫₀ˣ F(y) dy.

Consequently F(x)≤α exp(x), by integrating the inequality for the derivative of α+∫₀ˣ F. Now α≥E X≥1−α(e−1), giving α≥1/e. Let D increase to D_n.

**Sharp example.** Take n=2m, c=0. A bad way pays −1 forever. For each l=0,…,m−1 there is a curve paying −1 for l uses followed by m/(2m−l) for the remaining uses. Its full surplus is m−l. On the bad curve all prefixes k<m have charge m and the charge at m is m, so D_n=m. For any random final count K on the bad path and F_l=Pr(K≤l), regret on type l is at least

    (m−l) F_l + E[K 1{K≤l}] = m F_l − Σ_{k<l} F_k.

If worst regret is r this gives F_l≤(r/m)(1+1/m)^l by induction. The bad path costs at least m−Σ_{l<m}F_l, so r≥m/(1+1/m)^m. To see equality, assign the bad-path count the distribution F_l=(1+1/m)^(l−m) for l=0,…,m. Continue after any revealing positive pay. Each displayed inequality then gives the same regret m/(1+1/m)^m. The ratio of deterministic to randomised regret tends to e. This example establishes sharpness only.

## 3. Several possible ends

For deterministic observations and a fixed deterministic learner, let μ* be the best full-n average in a body, including c. At each possible final history h let U(h) be the highest such average still compatible with **all** observations there. If R(h) was paid, worst loss equals the supremum over reached histories of nU(h)−R(h). All compatible bodies produce the same history under this learner. This is the exact condition for the behaviour in question. It can be uninformative without restrictions on the undisclosed parts of the curves.

For a more local bound let μ_j be the full-n average of j. Assume a pay range of width R and numbers A_j satisfying

    k μ_j − Σ_{i=1}^k f_j(i) ≤ A_j

for every allowed curve and every k≤n. This charge can be much smaller than the deficit to an infinite-time ceiling. On the last use of each way j used K_j>0 times, assume the previous history is compatible with a full-n average for j of at least μ*−η_j. The compatible curve had to give exactly the same first K_j−1 pays. Apply the displayed bound to those pays and charge at most R for the last one. Summing yields

    n μ* − total pay ≤ Σ_{j used} [A_j+R+(K_j−1)η_j].                       (4)

Include the old skill in this sum. The premise is a property of the supplied behaviour. An untried valuable possibility can make η large even when every fitted equation on old rows is exact.

**Why the count can matter.** Let the old skill pay 1/2. Each of m ways starts with l zeros. Either all continue paying zero, or just one then pays one forever. Set A=m(l+1)/2 and B=n/2−l>0. On the all-zero history let p_j be the chance of reaching use l+1 of j. Expected regret there is at least (l+1)Σ p_j/2. In the body where j succeeds the same coins incur at least B whenever j remains unrevealed. Taking the maximum over these bodies gives regret at least AB/(A+B), by comparing A times the mean p_j with B times one minus that mean. This example still allows perfect recall of the old skill.

**A condition on several curves at once.** For a finite deterministic class let k(θ) be an assignment of total use counts, one vector per body, summing to n and including the old skill. All observations here are functions of a way's own count and θ. There is a single deterministic learner producing those counts in every body if and only if the following condition holds. In every subfamily E with differing assigned vectors, there is a way j with different recorded prefixes among E by use min_{θ in E} k_j(θ).

Necessity follows by considering the first observation that separates any members of E. Before separation, all have the same counts and none can have exceeded a coordinate minimum. For sufficiency, condition on the as-yet indistinguishable bodies. If their vectors agree the remaining counts are the same. Otherwise their shared counts up to one coordinate minimum distinguish a strictly smaller family. Restedness allows that common prefix without spending any indispensable use. Induct on the number of bodies. A violating subfamily, if present, has a witness of size at most the number of coordinates, by retaining one minimiser per coordinate. Those retained vectors cannot all agree, as their sum of coordinate minima would then equal n and force the entire subfamily to agree. Thus bounded deterministic loss needs feasible high-paying count assignments with a common way of learning what separates them. This is an information condition, not an implementation.

## 4. From ends to access under a given learner

Fix a body. Let g* be an upper rate for the comparator, for example its best reachable limiting rate when all its mean curves rise from below. Otherwise add any excess of the comparator's finite pay over ng*. Here the comparator is restricted to the learner's own possibilities. A different learner can beat the best of these ends.

Partition the supplied life for accounting into consecutive stretches while its destination is unsettled and a remaining portion. Stretch starts and ends are stopping times. For each reached stretch i, condition at its start and put

    C_i = E_i[g* times length of stretch i − actual pay during it].

Against a crawl worth c per turn this includes both the pay given up relative to c and the opportunity (g*−c) times the length. Let p_ie be the conditional probability that i first establishes some fact e about an accessible end and its worth, with each such fact charged at most once. Suppose

    C_i ≤ Σ_e p_ie D_e + f_i,                  D_e,f_i ≥ 0.                  (5)

At release with t turns left, suppose the retained rate g has continuation worth at least t g−b, conditionally at that time. Then

    n g* − E total pay ≤ Σ_e D_e + E[Σ_i f_i + t(g*−g)+b].                  (6)

Indeed E Σ_i p_ie equals the expected count of first establishments of e, at most one. Condition then sum. Use f_i for extra costs such as recovery during a stretch if not covered by D_e. The rate g must be what the learner can actually use, including any lasting damage to its fallback. Do not charge the same damage twice. At any premature release to a poor way, the remaining gap in (6) still applies.

If each stretch costs at most C and has conditional probability at least q of establishing some new end among m, the first sum is at most m C/q. If it suffices to establish one recognisable ε-good end and each stretch has conditional probability at least p of doing so until success or death, the bound becomes C/p+nε plus recovery and tail costs. This includes a final incomplete stretch only if (5) actually holds for it. Otherwise charge its cost separately. No independent sampling of stretches is needed. Five early successes in twelve related starts do not give such a conditional lower probability from an aged memory.

## 5. Two stable ends can have many possible entrances

Use commands a in the square [−1,1]². Take M centres x_j at equal angles on the circle of radius R=1/2, and w=R/(4M). The radius-w discs are in disjoint angular sectors. In body j the forward speed is ψ(|a−x_j|/w), where ψ(t)=exp(1−1/(1−t²)) for 0≤t<1 and zero outside. Pay is speed less .1|a|². All are smooth. Outside its disc, every derivative of the body's speed agrees with the zero-speed body.

Each body has two attracting maxima under gradient ascent flow, the origin and one point in the hidden disc. To check this, stationarity in the disc requires a to lie on the ray of x_j, at radius r=R−wt with 0<t<1. Along the ray the positive derivative of speed divided by r is

    2 t ψ(t) / [w(1−t²)²(R−wt)].

Its log derivative has the sign of R(1−3t⁴)−2wt³(1−2t²). The derivative of this polynomial is −2t²(6Rt+3w−10wt²)<0 for w≤R/2. It therefore changes sign once. The positive derivative divided by r goes from zero to more than .2 and back to zero, giving exactly two critical points. Transverse curvature is negative at both. The radial maximum is attracting and the other point is a saddle. Outside the disc the gradient points to zero. A speed that sums all the disjoint bumps instead gives M+1 attracting maxima.

Take as the M supplied starts the M possible high maximisers, which are rotations of one another. At the correct one the informed learner earns the global maximum on every turn. This is at least .975 by evaluating at the disc centre. On a common no-hit history a paid command tests at most one disc, even with local derivatives revealed. Averaging over the M possible locations, some body has expected regret to the correctly started learner at least

    .975 [L − L(L+1)/(2M)],                   L=min(n,M).                   (7)

Indeed the chance under uniform location of having missed through time i is at least 1−i/M up to M. Loss after discovery is nonnegative against this comparator. This comparison lets the informed learner start at the correct accessible maximiser. If even it must accept a random start then the cost of finding that maximiser applies on both sides. The example uses derivative bounds that grow with M.

Even everywhere nonzero immediate command partials do not control this issue. Split a use over two turns. Write s(a) for the sum of command coordinates. Give speeds s(a) and ψ(|a−x_j|/w)−s(a)+s(b) on the two turns, with the known effort cost on each command. The first landing records a and the needed speed contribution. At each turn every partial in that turn's command is at least .8. The sum has the original landscape in a and a separate term s(b)−.1|b|². No trajectory with more than two turns is required.

**One sufficient quantitative premise.** In a compact convex d-dimensional invariant start domain suppose the actual deterministic learning map G has L-Lipschitz derivative and ‖DG(e)‖≤1−κ at each attracting fixed point e, in a common Euclidean norm. For L>0 the intersection of the domain with each ball of radius κ/(2L) is carried into itself with distance to the centre contracting by at least the factor 1−κ/2. This follows by integrating the derivative along the segment to e. The balls in the domain are disjoint, so the centres have a packing bound. If the actual conditional start law gives each such ball mass at least p, the count is at most 1/p and access to the corresponding basin has at least that probability. With an H-Lipschitz pay, the residual to the limiting pay after i steps inside the ball is at most H κ/(2L) times (1−κ/2)^i. The constant-derivative case follows directly by contraction. A contraction of only an averaged update is insufficient for this pathwise conclusion.
