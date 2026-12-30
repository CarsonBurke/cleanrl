# Five transitions on three states

*30 December 2026 UTC. Scope of the single-edge obstruction in [NoTargetObjective.lean](NoTargetObjective.lean). The positive three-state construction is verified in [TourScore.lean](TourScore.lean). The lower bounds here are analytic.*

Consider a time-homogeneous Markov chain on $m\ge2$ states with **unknown**, strictly positive transition matrix $P$ and deterministic state payments $r_i$. In this question $0<\gamma<1$ belongs to the value being evaluated. It is not a discount proposed for a life of unknown length. The answer is $V=(I-\gamma P)^{-1}r$.

A report $v$ at state $i$ is made before observing its next transitions. Suppose the same score of a fixed-length lived block, with no transition-law information at the start, must satisfy
$$
 E_i[\ell_i(v)-\ell_i(V_i)]=\kappa(P,r)(v-V_i)^2/2,\qquad \kappa(P,r)>0. \tag{1}
$$
The factor must be common to the states. This preserves the relative weight of different uses when reports share a limited memory. The observed score can depend arbitrarily on the block and on the reported number. It cannot use other reports or the transition law. The question is about conditional expectation. A single observed score may have either sign.

**Answer.** For all nonconstant payment vectors the shortest universal block has **$2m-1$ transitions**. At $m=3$ the minimum is five. At that length the only possible multipliers are the determinant times nonnegative weighted sums of directed Hamiltonian cycle probabilities, up to a common positive factor. Moreover, at **any** fixed length some possible observed scores must fail convexity. A correct population score can be a poor training signal.

## Construction on three states

Put $A=I-\gamma P$, $a=\operatorname{adj}A$, $d=\det A>0$. Number the states $0,1,2$. Use the fixed directed tour $0\to1\to2\to0$ rotated to the starting state. Its probability $c=P_{01}P_{12}P_{20}$ is the same for each start. The following is a score of actual observations. Nobody chooses or requests a trajectory. A failed match contributes zero.

For start $i$ let $j,k$ be the other states in cyclic order. The row of the adjugate is

$$
\begin{aligned}
 a_{ii}&=(1-\gamma P_{jj})(1-\gamma P_{kk})-\gamma^2 P_{jk}P_{kj},\\
 a_{ij}&=\gamma P_{ij}(1-\gamma P_{kk})+\gamma^2 P_{ik}P_{kj},\\
 a_{ik}&=\gamma P_{ik}(1-\gamma P_{jj})+\gamma^2 P_{ij}P_{jk}.
\end{aligned}
$$

In each monomial, insert its cycles during the tour, and append its path out of $i$ after the tour. Replace the product of transition probabilities by the indicator that this longer word is an observed prefix. For example $-\gamma^2P_{ij}P_{kk}$ becomes $-\gamma^2$ times the indicator of $i,j,k,k,i,j$. All the words have at most five transitions, and a shorter matched prefix is counted regardless of the rest of the block. Call the resulting three signed quantities $\widehat a_{ij}$. They have conditional expectations $c a_{ij}$.

The row score is
$$
          \ell_i(v)=\sum_j \widehat a_{ij}
                 \big((1-\gamma)v^2/2-v r_j\big).                 \tag{2}
$$
Every nonzero contribution has visited the needed state already. There is no model in (2). Since $a{\bf1}=d{\bf1}/(1-\gamma)$ and $ar=dV$, its expected excess is (1) with $\kappa=cd$. The first identity saves one transition over naively expanding the determinant separately. Applying this coordinatewise to vector reports gives the same order of **all** fixed low-rank readers as the full value square under any given distribution of starting states. The Markov property also permits a past-dependent report fixed at the start. There is no independence claim between overlapping blocks.

The Lean proof constructs the prefix law recursively, checks every coefficient, proves that changing an unseen reward cannot affect the score, and proves the common factor and its strict positivity. The theorem about expected loss is given any solution of the usual Bellman equation. Such a solution exists uniquely here since $\|\gamma P\|_\infty<1$ in the induced row-sum norm. The theorem `signed` checks a negative score at $v=1$ for a word with zero rewards. Homogeneity in $v$ then gives negative curvature.

### Extension to $m$ states

Take any fixed cycle through all states exactly once. For the diagonal cofactor, expand the determinant on the other states by permutations and expand each diagonal $1-\gamma P_{jj}$. Each selected term is a collection of disjoint directed cycles, counting single loops. For an off-diagonal $a_{ij}$, deletion of row $j$ and column $i$ leaves one outgoing edge at $i$ and one incoming at $j$, with matching degrees elsewhere after omitting unused diagonals. This gives a simple path from $i$ to $j$ and disjoint cycles elsewhere. All terms have at most $m-1$ edge factors. Insert each disjoint cycle at its first vertex on the base tour and append the path at its end. This gives the same conditional expectation in at most $2m-1$ transitions. The determinant is positive by continuity from $\gamma=0$ and invertibility throughout $[0,\gamma]$.

## Why fewer transitions cannot do this

Fix any nonconstant $r$. Eliminate self-loop probabilities by row sums and set $x_{ij}=\gamma P_{ij}/(1-\gamma)$ for $i\ne j$. The set of positive chains is an open set of these variables. Write $B=A/(1-\gamma)$, $D=\det B$. Its diagonal is $1+\sum_{j\ne i}x_{ij}$ and its off-diagonal entries are $-x_{ij}$.

1. The expectation of any fixed score on $h$ transitions, conditional on starting at $i$, is a polynomial of degree at most $h$. This follows by summing over words and holds even for a nonlinear score. Taking second and first centered differences at $v=0,\pm1$ in (1) shows that $\kappa$ and $\kappa V_i$ are such polynomials. Identities on the open set extend polynomially.
2. $D$ has degree $m-1$. Its degree-$m$ part vanishes because $B-I$ has zero row sums. The star of edges from every other state into one root gives a term of degree $m-1$, as seen by setting the other edges to zero. Also $D$ is irreducible. It is multiaffine and linear in each row's variables together. In a factorization, each variable belongs to only one factor by degree in that variable. Normalize both constant terms to one. Every linear coefficient is one. Two edges with the same source must belong to the same factor since their mixed coefficient is zero. The same applies to reversed edges, by restricting to just those two edges. These constraints connect all variables. Thus one factor is constant.
3. The numerator of $V_i$ over $D$ has degree at most $m-1$ by the adjugate. $V_i$ is nonconstant since on the boundary we may compare self-loops everywhere with changing only the transition from $i$ to a state of different reward. Thus the numerator is not divisible by $D$. In the polynomial ring $D$ must divide $\kappa$.
4. Put $\kappa=D\,q$. On any proper nonempty set $S$ made closed by setting all exits to zero, a score starting inside $S$ ignores all outside transition rows. But $D$ still has positive degree in such a row, since the row can send an edge into $S$. More formally, setting other variables to zero gives a surviving linear coefficient. Thus $q$ restricted to this face is identically zero by degree in that row. Every surviving monomial of $q$ needs an exit from every such $S$. Its directed support is strongly connected and has at least $m$ edges.

It follows that $h\ge\deg\kappa\ge (m-1)+m$. At equality the only possible supports of $q$ are simple cycles visiting every state once. Restriction to each individual directed cycle forces its coefficient to be nonnegative because $\kappa$ is positive in the interior and the boundary is reached by limits. These coefficients can depend on the fixed $r$ used in the lower bound. This argument also works if auxiliary randomization of the score is independent of the transition law.

## A finite length cannot give convex scores on every word

This obstruction holds even beyond the minimum length. Partition the states into one extreme-reward state and all the others, so the two groups have different mean rewards. Make the probability of crossing from the first group to the second $a$, and the reverse probability $b$, with $0<a,b<1$. Choose the destination uniformly within its group. All entries are positive. The difference in group-average values is the nonzero difference in group-average rewards divided by
$$
                          d_2=1-\gamma+\gamma(a+b).
$$
Since $\kappa$ times each value is polynomial, $d_2$ divides $\kappa(a,b)$.

Suppose every realized word had nonnegative second difference at $0,\pm1$. From each start $\kappa$ is then a sum with nonnegative coefficients of
$$
                       a^A b^B(1-a)^C(1-b)^D
$$
where $A,B$ count the two sorts of crossing and $C,D$ the two sorts of stays. The coefficients include the fixed within-group probabilities. In every such representation, the least exponent of $a$ over positive terms is the order of vanishing along $a=0$, because setting the other variable in $(0,1)$ prevents cancellation of the leading coefficient. Likewise for $b$. These two orders are independent of the starting state by (1).

Let $k$ be the smaller order, say for $a$. Use a start in the group that exits at rate $a$. Every word from it has $B\le A$. Every positive term has $A,B\ge k$. Those with $A=k$ must therefore have $B=k$, and at least one exists. Divide $\kappa$ by $a^k b^k$ and put $a=0$. The result is a nonzero sum of nonnegative multiples of $(1-b)^D$. But it is still divisible by $1-\gamma+\gamma b$ since $d_2$ is coprime to $a b$. At $b=-(1-\gamma)/\gamma$ the sum is strictly positive, a contradiction. That point is used only in a polynomial identity.

Consequently some observed word must have **negative** second difference, even if the score is allowed to be nonsmooth. For the construction itself the word $0,1,1,2,0,1$ at zero rewards gives a negative quadratic. Minimizing its empirical score in isolation is unbounded below.

## What this costs

Under the uniform chain, a given $m$-edge base tour has probability $m^{-m}$. The probability that any prefix indicator of the construction fires is at most the number of terms times $m^{-m}$. In this uniform case the factor is $m^{-m}(1-\gamma)$, by the eigenvalues of $P$. Even on three states, taking the forward tour edges very rare makes the normalized score noisy. More precisely, suppose each forward edge has probability $\varepsilon$ and the other two probabilities in that row share the remainder equally. Every matching word contains all three forward edges and there are eleven terms in the three-state construction. Thus the second difference of (2) is nonzero with probability at most $11\varepsilon^3$. Its second moment divided by its squared mean is at least $1/(11\varepsilon^3)$ by Cauchy–Schwarz. The same warning applies to gradient differences.

This solves an existence question about a block score. It does not recommend a window, control the optimization noise, or justify keeping the observed quadratic as a belief precision. A per-transition loss with no retained history, a block exposing only its endpoints, and a law-dependent prior are different information settings. The lower bound assumes (1), including the same **conditional** scale across starting states. It does not exclude all other objectives with the same unrestricted minimizer.
