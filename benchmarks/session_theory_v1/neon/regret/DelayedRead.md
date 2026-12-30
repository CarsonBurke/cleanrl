# Identifying the useful directions from one scalar pay per row

*30 December 2026 UTC. Analytic result for the question following 325. The two proofs it builds on are [entry from an arbitrary starting space](ShownDirections.md) and [averaging a moving space](AveragedDirections.md). The failure of the ordinary one-step target is in [SelfMadeTargets](SelfMadeTargets.md).*

## The answer in brief

There is a one-pass case in which the memory can learn **which mixtures of past inputs matter**, using one actual payment per turn. The right row for this is a cross product between pay and earlier inputs. It has an exact expression in one-turn errors even for a changing forecast. The right-hand side of that expression cancels all the arbitrary intermediate forecasts. Regressing a single one-turn target misses this cancellation.

Here the reader is compared on half squared errors in forecasting the return of the **given behavior**. An optimal fixed rank-$r$ forecast is learnt in $O(r(M+d))$ real numbers with expected shortfall $O(\ln(1+T))$ against the infimum over fixed maps fitted to the whole record. This is a prediction comparison. There is no choice of visits, computation of information value or improvement claim against a Bayes controller.

The restrictions that do real work are these.

* Episodes end of their own accord and recur independently. The same input and question determine the same prediction problem. The length bound is used in the proof alone.
* A situation has an input of size $d$ and a question of size $M$. A common rank-$r$ map must serve all questions. Their joint quadratic metric is isotropic in the given coordinates. If it is unknown and anisotropic the normal equations change.
* There is a gap in the **predictable response**, plus enough angular variation on actual inputs. The payment can be deterministic, delayed, nonlinear, observed only as a scalar, and of either sign. Its noise need not have the same variance in different directions.

## 1. A record that reveals no vector of answers

An episode $e$ has $1\le h_e\le H$ turns. The episodes are independent copies. Write $h$ for the length in one episode and $\mu=E h$. The behavior supplies a question $u\in\mathbb R^M$ held through it, inputs $z_j\in\mathbb R^d$ and scalar payments $p_j$. Each forecast is made before its payment. Its form is $u^\top F z_j$, with $\operatorname{rank}F\le r$. Its answer is the return $G_j=\sum_{\ell=j}^h p_\ell$ to the actual end. The forecast map must be common across the questions. The space and map in the write below may change on every row. The comparator uses one fixed map chosen in hindsight. We assume
$$
       E\sum_{j=1}^h (u^\top F z_j)^2=\mu\|F\|_F^2
                        \quad\text{for every fixed }F .             \tag{1}
$$

For a concrete law giving the theorem, conditional on length take independent standard Gaussian $u$ and centered jointly Gaussian $(z_1,\ldots,z_h)$ with nonsingular stacked covariance and identity marginal covariances. The payments come from a finite alphabet. Their conditional law given the inputs can be arbitrary. They can depend on unobserved variables and later inputs can reveal new information. Only the joint law matters. A gap below implies positive probability of some nonzero payment. Neither the law, its lengths in advance, its probabilities nor its noise sizes are given to the reader. The finite alphabet is used for angular regularity in section 5. Section 8 gives a continuous version.

Set
$$
 \ell_j=\sum_{i\le j}z_i,\qquad C_j=p_j u\ell_j^\top,\qquad
 K=\mu^{-1} E\sum_{j=1}^h C_j .
$$

This is the only history of inputs needed within an episode apart from the forecast state. On **every record**, for any real numbers $q_j$ with $q_{h+1}=0$ and $\delta_j=p_j+q_{j+1}-q_j$,
$$
 \sum_{j=1}^h G_j u z_j^\top
 =\sum_{j=1}^h C_j
 =\sum_{j=1}^h u\big(q_j z_j+\delta_j\ell_j\big)^\top.              \tag{2}
$$
Reverse the order of the payments in the first sum. In the last sum the $q$ terms telescope because $\ell_j-\ell_{j-1}=z_j$. Through a partial prefix the last expression exceeds the middle one by $q_{j+1}u\ell_j^\top$. No frozen reader or copy is required. [PayPrefix.lean](PayPrefix.lean) proves the exact complete and partial identities and the corresponding scalar score comparison. The algorithm uses the **middle** expression, which can be read immediately. This is an equality of accumulated evidence. Applying nonlinear updates separately to the two kinds of row need not give identical trajectories.

Expanding the half-square and using (1) and (2) gives for every fixed map
$$
 E\sum_{j=1}^h (G_j-u^\top Fz_j)^2/2
       =\mathrm{constant}+\frac{\mu}{2}\|F-K\|_F^2 .                \tag{3}
$$
Thus the **single** population objective asks for the best rank-$r$ approximation $F_*$ to $K$. Let $P_*$ project onto its left singular space, so $F_*=P_* K$. Assume $1\le r<\min(d,M)$ and $\sigma_r(K)>\sigma_{r+1}(K)$. A map stored as $r$ directions and $r$ rows meets this rank constraint. The units of (3) are those of the actual prediction loss. The singular space calculation below solves its normal equations. In isolation the sum of singular values is a different numerical score.

## 2. The write

Index actual turns across episodes by $t$. Use the letter $C_t$ for the current $C_j$. Form the symmetric matrix
$$
             A_t=\begin{pmatrix}0&C_t\\ C_t^\top&0\end{pmatrix}.
$$
Its action costs two inner products per column. Its expected sum per episode is $\mu\mathcal A$, where $\mathcal A$ has $K$ and $K^\top$ as its off-diagonal blocks. The top $r$ eigenvectors of $\mathcal A$ are $[l_i;v_i]/\sqrt2$ from the leading singular pairs of $K$. Its spectral gap is $\sigma_r-\sigma_{r+1}$. The left block of its top **projector** is $P_*/2$.

Use the following operations on every row. The input prefix $\ell$ resets only when the actual episode ends. The other states persist across the whole life.

1. Store an orthonormal frame $U_t$ in $\mathbb R^{M+d}$, arbitrary and fixed at birth, and a positive semidefinite sketch $S_{t-1}$ of rank at most $r$, initially zero. Put $P_t=U_t U_t^\top$, $R_t=\Pi_r(S_{t-1})$ and let $L_t$ project onto the column space of the first $M$ rows of a frame for $R_t$. Complete any short span to $r$ dimensions by a fixed measurable convention. Equivalently take a top-$r$ projector of the left principal block of $R_t$.
2. Store $D_t=L_t D_t$, initially zero. Issue $u^\top F_t z_j$ with $F_1=0$ and $F_t=D_t/(t-1)$ for $t>1$. On receiving $p_j$ update
$$
\begin{aligned}
 b_t^2 &= b_{t-1}^2+\|A_t\|_F^2,\quad b_0=0, \\
 U_{t+1}&=\operatorname{orth}((b_t I+A_t)U_t),\\
 B_t&= S_{t-1}+P_t,\quad
 S_t=(B_t-\lambda_{r+1}(B_t)I)_+,\\
 D_{t+1}&= L_{t+1}(D_t+C_t).
\end{aligned}                                                     \tag{4}
$$
Here $\Pi_r$ always selects a leading space, $(\cdot)_+$ floors eigenvalues at zero and $L_{t+1}$ is obtained from $S_t$ as in step 1. Leave $U$ fixed when $b_t=0$. Since $A_t$ has two opposite nonzero eigenvalues when $C_t\ne0$, $\|A_t\|_{\rm op}/b_t\le 1/\sqrt2$. The Frobenius normalizer keeps the signed matrix update positive definite. This normalization, the representation by a symmetric matrix and the averaging scheme are numerical choices. None requires a fitted step size, added noise or discount.

No matrix of size $M d$ or $(M+d)^2$ is stored. Use $2r(M+d)+r$ numbers for the frames and sketch eigenvalues, $rd$ coefficients of $D_t$ in the $L_t$ frame, the question, input prefix, $b_t$ and a count. The target is a rank-$r$ map. The total state includes more than $r$ scalars. Forming bases and diagonalizing inside at most $2r$ columns takes $O((M+d)r^2+r^3)$ arithmetic operations per turn.

For $r=\min(d,M)$ the whole cross matrix already fits. Just sum $C_t$ and divide by the count. The proof in section 7 then needs no singular gap or angular argument. This includes scalar $d$ or $M$. In particular for $d=M=1$ one should **not** infer arbitrary-start convergence of the signed frame update. All its matrices have the same two eigenlines.

## 3. Precise result and the role of joint exposure

For $N$ completed episodes, $T_N=\sum_{e\le N}h_e$, the expected difference
$$
 E\left[\sum_{t\le T_N}(G_t-u_t^\top F_t z_t)^2/2
  -\inf_{\operatorname{rank}F\le r}\sum_{t\le T_N}(G_t-u_t^\top F z_t)^2/2\right]
                \le C\ln(1+N)                                    \tag{5}
$$
holds for (4). The same order holds at a fixed turn, with the definition of the final return specified in section 7. The stored spaces and the map converge almost surely to the population optima. Constants need not be small. They can depend on the joint law, $r,d,M,H$ and the gap. The same bound holds on the expectation of the absolute value of the total difference. An infimum covers short bilinear samples whose best performance is only approached by maps of diverging size.

For orientation, if only the last payment is nonzero and it is a sign, then $C_e=\sum_{j\le h} C_j=u(p_h\sum_j z_j)^\top$. For iid unit Gaussian inputs conditional on length, the pair $[u;p_h\sum z_j/\sqrt h]$ has identity diagonal second-moment blocks. At constant length its second moment is $I+\sqrt h\,\mathcal A$ and its law is dominated by twice a standard Gaussian law, from the two possible sign preimages. Thus the positive pair outer product at the end also works for the frame by the angular argument below and the positive-frame proof. Keep the original cross products for amplitude fitting. With varying lengths the factor $1/\sqrt h$ changes the target unless one accounts for it. Equation (4) uses the correct scalar even when many payments occur, and refreshes every turn.

The proof needs the **trajectory of actual payments**, including surprises. Keeping just $q_j z_j$ in (2) reproduces the learner's own prediction. Replacing $\delta_j\ell_j$ by $\delta_j z_j$ drops the terms from earlier inputs. Either can prevent a delayed effect from entering the memory.

## 4. Moving from single Gaussian rows to independent episodes

We give the adaptations to the two-frame proof, including the argument for arbitrary starting frames. In this section $\|\cdot\|_p$ denotes the $L^p$ norm of the Frobenius norm. We prove the following estimates for every fixed finite $p\ge1$, uniformly through episode $e$. Write $\Pi_*$ for the top projector of $\mathcal A$. Then

$$
\begin{aligned}
 \|P_t-\Pi_*\|_p&=O(e^{-1/4}),& \|P_{t+1}-P_t\|_p&=O(e^{-1/2}),\\
 \|R_t-\Pi_*\|_p&=O(e^{-1/2}),& \|R_{t+1}-R_t\|_p&=O(e^{-1}),\\
 \|L_t-P_*\|_p&=O(e^{-1/2}),& \|L_{t+1}-L_t\|_p&=O(e^{-1}).
\end{aligned}                                                     \tag{6}
$$

They hold also for the maximum over the finitely many positions in that episode. The uniform version over a dyadic range of episodes is only needed in the high-probability comparisons below.

Take episodes $[n,4n)$ with a first block of $\lfloor\sqrt n\rfloor$ episodes reserved for entry, then blocks of the same length. These are intervals of the proof alone. All increments of $b^2$ summed within one episode are iid over episodes with positive mean and moments of every order. Thus $b_t\asymp\sqrt n$ on the entire epoch outside an event of probability $O_a(n^{-a})$ for any fixed $a$. Use the two endpoints, monotonicity and the centered even moments of independent sums. On each subsequent full block take
$$
 B=1+\max_{\rm prefixes}\Big\|\sum_{\rm prefix}(A_t-\mathcal A)\Big\|_{\rm op}.
$$
Its $p$th moment norm is $O_p(n^{1/4})$. Indeed, at episode boundaries the centered matrix sums form a martingale, by the definition of $\mathcal A$. The interior terms are bounded by the largest partial episode norm. Every such norm has bounded moments and summing their $p$th powers suffices for $p\ge2$. The same argument for $\sum\|A_t\|_{\rm op}$ around its average per turn bounds the sum by $C\sqrt n$ in every block except with probability $O_a(n^{-a})$ over the epoch. In particular no positivity of $A_t$ is required.

Set $\eta_t=1/b_t$ when positive and zero otherwise, interpreting every product factor at zero scale as the identity. The product of $I+\eta_t A_t$ on every subsequent block prefix differs from $\exp(\mathcal A\sum\eta_t)$ in operator norm by at most $C B/\sqrt n$ on the scale and norm events. Replace one factor at a time. The left and right partial products are bounded and have bounded total variation since $\sum\eta_t\|A_t\|_{\rm op}=O(1)$. Multiplying by monotone $\eta_t$ and summing by parts with the centered prefix sums gives the bound. The error for the deterministic exponential is $O(\sum\eta_t^2)=O(n^{-1/2})$. This also treats a shorter last block. The normalized error of every exterior power has the same order, by multilinearity on bounded sets.

On each full block the elapsed $\sum\eta_t$ is bounded above and below by positive constants. A union bound at any fixed small error has failure probability $O_a(n^{-a})$ by high moments. On success the cone estimate (6) and the volume-deficit argument in [the first proof](ShownDirections.md#2-which-volumes-grow) apply verbatim. They require a gap of the additive exterior operator and use only these bounded-block comparisons. For the first estimate in (6) above we still need to rule out exponentially small starting overlap. That is the issue addressed next.

## 5. Why a signed update can enter from any fixed frame

This section proves a quantitative fact about random rows. No synthetic inputs are supplied to the learner. Fix $1\le r<\min(M,d)$. Let $m_0=2rd+4r$. In the first block take the **last $m_0$ episodes with some nonzero payment**. If there are too few, declare a failure. Its probability is $O(e^{-c\sqrt n})$. All intervening zero episodes leave the first frame unchanged.

Condition on the lengths and payment words in the block, the other episodes, and the lengths of the vectors $u,\ell_1,\ldots,\ell_h$ in the selected episodes. This fixes every $b_t$, the frame entering those episodes, and a maximizing right singular $r$-frame selected measurably from the product on the subsequent blocks up to a fixed boundary near $3n/2$. Let $v,w$ be the unit exterior vectors of the entering and singular frames. Let $F$ be the product of $I+A_t/b_t$ over the selected episodes and put
$$
                            p_0=\langle w,(\bigwedge^r F)v\rangle .
$$
We will show, on the event that the selected episodes exist,
$$
                  E[ (\ln^-|p_0|)^k\,{\bf1}_{\rm exist}]
                           =O_k((1+\ln n)^k)                       \tag{7}
$$
for every fixed $k$. The number of angular variables in $F$ is bounded independently of the amount of later data.

### 5.1. A lower bound on the maximum over angles

Fix the radii and write $\tau_j=|p_j|\|u\|\|\ell_j\|/b_j$, zero for a zero payment. Then $0\le\tau_j\le1/\sqrt2$. On an active episode let $a=\max_j\tau_j>0$. Choose one left axis $i$ and one right axis $j$ in the direct sum $\mathbb R^M\oplus\mathbb R^d$. In evaluating the polynomial on angles we may align $u$ on $i$ and all the $\ell$ vectors on $j$ with signs compensating for the pay signs. We may also reverse all those signs. The resulting factors in either case are $I\pm \tau_l X_{ij}$, where $X_{ij}$ exchanges axes $i,j$ and is zero on their complement.

Use the orthonormal coordinate basis of $r$-fold wedges, indexed by $r$-subsets. If neither endpoint is occupied the episode acts as the identity. If both are occupied the factor on that wedge is $\prod_l(1-\tau_l^2)$ for either sign choice. If exactly one is occupied, it acts on the two corresponding wedges by the two-by-two product, up to the signs from reordering. Hence the **odd half-difference** of the two episode maps on wedges is $d_o L_{ij}$, where
$$
 d_o=\tfrac12\left[\prod_l(1+\tau_l)-\prod_l(1-\tau_l)\right]\ge a .
$$
$L_{ij}$ exchanges a single occupied endpoint, with its wedge sign, and kills the both-full and both-empty cases. Its square is the indicator of single occupancy. The even half-sum acts diagonally, with coefficient at least one on singly occupied wedges. These linear combinations are for a proof of polynomial size alone.

Fix a set $C$ of $r$ left axes. The product of $L_{ij}^2$ for $i\in C$ and **all** right axes $j$ projects onto the one coordinate wedge $C$. If any $i$ in $C$ were empty, all $d>r$ right axes would have to be occupied. Each of the $2rd$ factors takes one episode. Any basis wedge $I$ can be moved to $C$ in at most $2r$ single-occupancy exchanges. First place all occupied right axes into free positions of $C$. Then each surplus left axis can use an empty right axis to reach a missing position. The reverse construction goes from $C$ to any $J$. Pad any shortfall in the number of episodes by even half-sums at $C$ on one of its occupied pairs, divided by their coefficient there. Thus up to a sign every matrix unit $|J\rangle\langle I|$ is a linear combination of the available products, with sum of absolute coefficients at most $\prod_{\rm selected} a^{-1}$. In particular choosing large coordinates of $v,w$ gives
$$
      \sup_{\rm angles}|p_0|
          \ \ge\ \binom{M+d}{r}^{-1}\prod_{\rm selected} a .       \tag{8}
$$

The proof uses both sides of the data and the variation within them. It is false for signed scalar swaps alone.

### 5.2. The angular estimate

The overlap is a polynomial of bounded degree on a fixed product of unit spheres. Each occurrence of a vector enters through the matrix factors, and the number of selected episodes and the length bound are fixed. For independent uniform angles there are constants $C,c>0$ depending only on these dimensions and degrees, such that
$$
 \Pr_{\rm unif}\left(|p_0|\le\epsilon\sup_{\rm angles}|p_0|\right)
                                  \le C\epsilon^c,\quad 0<\epsilon<1 .
$$
Here are details avoiding any qualitative assumption about zeros. Use two bounded stereographic charts for each sphere, covering the hemispheres by the unit ball in each, and contain each ball in a cube. The Jacobians are bounded. Clearing the denominators gives a polynomial on each cube, of bounded degree with bounded denominator. Its coefficient norm bounds the global supremum from below up to a constant, by finite-dimensional norm equivalence. Indeed vanishing on the chart makes the rational function zero on a dense subset of the product, so this coefficient norm is a genuine norm on the restriction space. Both dimensions are at least two. On an interval a polynomial of degree at most $D\ge1$ taking magnitude at most $\epsilon$ on a set of measure $s>0$ has coefficients bounded by $C_D\epsilon/s^D$, by interpolation on $D+1$ points separated by $c_D s$. In several variables choose a coefficient polynomial in all but one coordinate that has a coefficient bounded below after normalization. By induction the region where its magnitude is below $\sqrt\epsilon$ has measure $O(\epsilon^{c'})$. Outside that region apply the interval estimate in the last coordinate. This proves the claimed power bound, including lower degrees.

For the actual law the required comparison is **integrated over the radii**. On fixing any positive-probability length and payment word, the joint law of $u,\ell_1,\ldots,\ell_h$ is dominated by a constant times independent isotropic Gaussians of sufficiently large variance. The prefix transform is invertible, the original Gaussian is nonsingular and conditioning on a word costs at most the reciprocal of its probability. There are finitely many words. The same domination applies to the selected episodes together, conditionally on all words and on the other episodes, because selection uses just those words. Do not assume that conditional angles given radii are uniform under the actual law.

Apply the uniform bound under that dominating law for each set of radii. It follows that the negative log of $|p_0|/\sup|p_0|$ has all fixed moments bounded. In (8) each $\ln(1/a)$ is bounded by a constant plus $\ln^+ b_{\rm end}$ and the negative logs of the radii of $u$ and of one nonzero-payment prefix. The radii have bounded negative-log moments by the same domination. Also $\ln^+ b_{\rm end}$ costs $O_k(1+\ln n)$ in $L^k$ by the ordinary scale moment estimates. This proves (7).

### 5.3. Entering and staying

The selected product can increase exterior norm by at most $(1+1/\sqrt2)^{r H m_0}$. If the frame remains outside the cone up to the boundary near $3n/2$, the volume deficit across $\Theta(\sqrt n)$ full blocks forces $|p_0|\le C e^{-c\sqrt n}$. This follows by comparing with the maximum exterior expansion on those blocks just as in (7) of the first proof. By (7) here failure has probability $O_a(n^{-a})$ for every fixed $a$. Once inside, the cone is preserved at block ends. The geometric sum of block errors is $O(n^{-1/4})$ in each fixed moment on $[2n,4n)$, and a single raw change is bounded by $C\|A_t\|/b_t$ on the ordinary scale event. This proves the first line of (6). No step of (4) is told the entering episodes or their roles.

## 6. Compressing the direction history and the read

For clarity, here are the details that differ from [averaging the directions](AveragedDirections.md). Up to the end of episode $N$,
$$
      \left\|\sum_t (P_t-\Pi_*)\right\|_p=O(\sqrt N).               \tag{9}
$$
To prove it put $f(P,A)=AP+PA-2PAP$. The one-step projector expansion is
$$
      b_t(P_{t+1}-P_t)= f(P_t,A_t)+O(\|A_t\|^2/b_t).
$$
The remainder estimate follows by differentiating the projector onto $(I+v A_t)U_t$ twice for $0\le v\le1/b_t$. The inverse of $I+v A_t$ has norm at most $(1-1/\sqrt2)^{-1}$. Zero rows contribute zero. The remainder has $L^p$ norm $O(e^{-1/2})$ on episode $e$, by scale concentration and the bound $\|A_t\|_{\rm op}\le b_t/\sqrt2$ on exceptional rows. The left side sums by parts to $O(\sqrt N)$ in $L^p$ because $b_t$ increases and the projectors are bounded.

Now replace $A_t$ by $\mathcal A$ inside the sum of $f$. The cost is $O(\sqrt N)$ in $L^p$. Freeze the coefficient **for this calculation only** at the first projector of that episode. Then the difference is a martingale sum over independent episodes by the definition of $\mathcal A$. Unfreezing costs $O(e^{-1/2})$ per episode by the raw increments in (6), bounded episode length and Hölder. For the resulting sum of $f(P_t,\mathcal A)$, in an eigenbasis the off-block entries are the corresponding entries of $P_t-\Pi_*$ times eigenvalue differences plus terms quadratic in the error. The diagonal blocks of $P_t-\Pi_*$ are themselves quadratic by idempotence. The gap and the first line of (6) now give (9).

For each sketch subtraction $\delta$, the discarded matrix lies between zero and $\delta I$ with trace at least $(r+1)\delta$. Hence the total norm lost in the sketch is at most $\sum_t\|P_t-\Pi_*\|_F^2/2$. It costs $O(\sqrt N)$ in $L^p$. This and (9) put $S_{T_N}$ within $O(\sqrt N)$ of $T_N\Pi_*$ in every fixed moment. Since $N\le T_N\le HN$, the top-$r$ score comparison and the sketch increment bound $\|S_t-S_{t-1}\|_{\rm op}\le1$ give the second line of (6), as in (5) of the averaging proof. In particular a sketch gap smaller than $T_N/2$ occurs with probability $O_a(N^{-a})$ for every fixed $a$. The conclusions persist through the bounded number of rows of the next episode. The left block of $\Pi_*$ has gap $1/2$. Comparing top scores on the left blocks gives the last line of (6), using the same rare-event estimate when that gap shrinks below $1/4$.

The map $D_t$ has $L^p$ size $O(e)$ through episode $e$ by dropping contractions. Its increments have bounded $L^p$ norms by (6). Its loss **inside the desired space** obeys the exact product formula
$$
 P_*(D_{t+1}-D_t-C_t)=
 -(P_*-L_{t+1})(I-L_{t+1})\big[C_t+(L_t-L_{t+1})D_t\big] .
$$
The right side costs $O(e^{-1/2})$ in $L^p$. The part $(I-P_*)D_t$ costs $O(\sqrt e)$ by $D_t=L_tD_t$. Finally $\sum_{t\le T_N}(C_t-K)$ is a centered sum over independent episodes with $L^p$ size $O(\sqrt N)$. These bounds give throughout each episode
$$
            \|F_t-F_*\|_p=O(e^{-1/2}),\qquad
            \|F_{t+1}-F_t\|_p=O(e^{-1}).                          \tag{10}
$$
The high moments in (6) and (10) imply almost sure convergence. No independence of the changing map and the current within-episode inputs was used.

## 7. Actual loss and empirical hindsight

For a rank-at-most-$r$ map $F$ let $P$ be any rank-$r$ projector containing its range. Its excess over $F_*$ in (3), divided by $\mu/2$, is
$$
           \|F-PK\|_F^2+\langle P_*-P,KK^\top\rangle_F .            \tag{11}
$$
The second term lies between $(\sigma_r^2-\sigma_{r+1}^2)\|P-P_*\|_F^2/2$ and $\sigma_1^2\|P-P_*\|_F^2/2$. This follows by writing the trace in the singular basis. At the start of episode $e$ the expected excess of the current map is $O(1/e)$ by (6), (10) and independence. Freezing it there for the purpose of evaluating that episode changes the actual loss by $O(1/e)$ in every fixed moment, by the second part of (10) and bounded moments of the data. This gives $O(\ln(1+N))$ expected cost against $F_*$. Even its expected absolute difference has this order. The centered episode differences with the frozen maps form a martingale with second moments $O(1/e)$ by the first part of (10), and thus their total has $L^2$ size $O(\sqrt{\ln(1+N)})$.

For empirical hindsight put $v=\|F-F_*\|_F$. By the lower gap bound in (11) and $v\le\|F-PK\|_F+\|P-P_*\|_F\|K\|_{\rm op}$, stationary excess is at least $cv^2$. The empirical difference from that excess times $N$ is bounded simultaneously for every $F$ by
$Z_N(v+v^2)$,
where $Z_N$ is a constant times the norms of the two centered sums of the empirical linear and quadratic coefficients of the loss. These are analytical quantities only. They have $L^p$ norm $O(\sqrt N)$ by independence and bounded moments. On $Z_N\le cN/2$ the maximal hindsight improvement is $O(Z_N^2/N)$. Otherwise the total loss of $F_*$ is an upper bound on the improvement. The fourth moment bound gives probability $O(N^{-2})$ and that loss has $L^2$ size $O(N)$. The expected hindsight improvement is therefore bounded. This proves (5). For a full matrix $r=\min(M,d)$, use (3) directly with $F_*=K$ in place of the comparison (11).

At a deterministic turn $T$, the first episode crossing $T$ is a bounded stopping time with respect to completed episodes. Include that whole episode initially. Its start is decided before its data, so the martingale argument is unchanged. For hindsight use the maximum centered sum through $T$ episodes, whose $L^p$ norm is $O(\sqrt T)$, and at least $T/H$ episodes. Truncating the last episode, including recomputing its suffixes to the truncated end, changes the dataset by at most $H$ rows. Their data have bounded moments uniformly at this crossing. To see this, the crossing episode starts at one of the last $H$ positions, with at most one start at each position and fresh data conditionally on the start. Its map at entry also has bounded moments at the random index. For instance bound the $p$th moment of the maximal deviation in (10) over $T/H\le e\le T$ by summing the corresponding moments at any order greater than $2p$. Thus the last episode costs $O(1)$ for the learner and for $F_*$. In the simultaneous hindsight comparison it adds only a bounded-moment perturbation to $Z_N$. This proves the fixed-turn assertion, whether the last answers run to the episode end or to the observation cutoff.

## 8. Scope and breaks

**Continuous observations.** Retain the independent episodes, bounded lengths, (1) and the gap. Require moments of all positive orders of $u,z,p$ on active and inactive episodes. The same proof works if in each active episode, conditional on length, the actual law of $(u,\ell_1,\ldots,\ell_h,p_1,\ldots,p_h)$ has density ratio $f$ relative to a reference law with independent uniform angular variables given all lengths of vectors and payment values, and $E[(\ln^+ f)^k]<\infty$ for every fixed $k$. Require also finite moments of the payment and input norms and all negative-log moments of at least one nonzero product $|p_j|\|u\|\|\ell_j\|$ per active episode. Use a measurable choice of that position for this condition. Normalize both laws on the active episodes. Apply the comparison to the joint law **before** conditioning on the continuous payments. A deterministic real payment depending on angles need not satisfy this assumption. For a conditional reference angle event of probability at most $C e^{-c x}$ after integrating the radii, its actual probability is bounded by $C e^{-cx/2}+\Pr(\ln^+ f_{\rm joint}>cx/2)$, where the joint ratio is the product for the fixed number of selected episodes. The second term has tails of every polynomial order. This proves (7) and leaves the other estimates unchanged. Inactive episodes need no angular assumption. For the finite alphabet in section 1, the density comparison already gave this argument with a bounded ratio.

**A loud useless answer.** Take iid singleton episodes with $d=M=2$, $r=1$, standard normal $z,u,\eta$ all independent, and $p=u_1 z_1+2u_2\eta$. The response vector behind the scalar is $(z_1,2\eta)$. Its second coordinate has four times the variance, so the answer-covariance method of 325 selects the wrong space. Here $K=e_1e_1^\top$. Against a reference of independent standard Gaussians for $(u,z,p)$ the log density ratio is bounded above by $p^2/2+\ln^+(1/|2u_2|)$. The factor $p$ has all negative-log moments by conditioning on $u$ and using the normal variance $u_1^2+4u_2^2$. The extension applies. Equation (4) learns the first coordinate without ever observing the vector, and its expected cumulative excess is logarithmic.

**A nonlinear delayed payment.** At fixed $h$ and $d,M\ge2$, take $h$ iid standard normal inputs $z_j$ per episode and independent standard normal $u$. Let the only pay be the last sign
$\operatorname{sign}((l^\top u)(v^\top\sum_{j\le h}z_j))$
with hidden unit vectors $l,v$. This is deterministic given the inputs. By normal symmetry $K=(2/(\pi\sqrt h))l v^\top$. The value of a question depends on a mixture of all its earlier rows, and the learner is given neither vector. Equation (4) learns both directions at rank one. The signal gap decreases with $h$. Nothing here says that a long delay is free.

**Wrong units on the input side.** Suppose singleton episodes have independent standard $u$, centered Gaussian $z$ independent of $u$ with covariance $\operatorname{diag}(9,1)$ and pay $u^\top\operatorname{diag}(1,4)z$ with independent additive unit Gaussian noise. The uncorrected cross moment is $\operatorname{diag}(9,4)$, so the write prefers coordinate one. Best rank-one prediction prefers coordinate two because the two explained squares are $9,16$. Even refitting its amplitudes exactly leaves a gap of $7/2$ per turn. The identity (2) still holds. The metric (1) is what failed.

**No observable tie.** For a single terminal payment in one unbroken life, all $C_t$ can be zero until the last turn. Two laws with opposite final signs can give the very same prior observations. The projection charge, the innovations and their compression cannot create news that never arrived. The bounds assume repeated information in the joint law and fixed dimensions. They do not compare with the best adaptive reader of all history, choose an action by information value, or make a claim about reward control in an unknown body.
