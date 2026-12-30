# What a write must preserve

## Rival predictions before doing the algebra

* The choice after a lived row should preserve distinctions that change which continuation earns most. I expect an exact **restricted** continuation comparison to differ from the full-memory write price in 304. I will check whether it specifies a local objective and what a learnt comparison would cost.
* I expect the old misses to be able to supply the missing relation without any odds on strengths in a noise-free subclass. In particular, an unobserved linear store can move pay between turns, driven by a changing actor. My prediction is that one can learn its entire long-run effect on pay from finitely many independent scalar constraints on the lived stream, without discovering its physical state or being told the right acts. The test is an unknown number of hidden delays. I expect finite loss under sufficiently rich lived rows, and **linear** loss possible with only one hidden number when they fail.
* The rival is that even a complete record of past relationships supplies no odds for a new use if the relationships are not shared. I expect a sharp positive price even when the past is full and exactly noiseless, and a much smaller price if the relationships recur without a supplied prior on them.

## The optimal single write, by hand

At a write, let $u$ be everything available including the new observation $o$ and payment. Fix the remaining reader, actor and update program. Define $J(u,w)$ as conditional expected **remaining pay** when that program starts at $(o,w)$, including all its subsequent changes. This is a definition of worth, not a way of evaluating it. The physical latent law conditional on $u$ is held fixed when comparing writes. Only the continuation can change. With $w$ any permitted weight state, an optimal write at this turn maximizes $J(u,w)$ pointwise. If the write function itself is restricted, maximize its expectation over the allowed functions. This follows by conditioning, and at a joint optimum it is a necessary condition for separately variable writes. The unknown conditional law includes whatever previous writes have lost.

Compare this with 304. Holding a fixed future program makes a forced distinction valuable exactly by the pay of the continuations actually available. For two equally likely inputs $u,v$ with the same $o$, the cost of tying them is

$$
\tfrac12\min_w\{[\max_z J(u,z)-J(u,w)]+[\max_z J(v,z)-J(v,w)]\}.
$$

This is zero iff there is a common best continuation, assuming maxima attained. A constant reader makes it zero even when 304 charges a lost bit. Conversely, two optimal first acts can agree and the two optimal continuations disagree after a compulsory wait. Tying the writes can then cost a full payment. If one uses an approximate table, the regret for this replacement is bounded by the range over $w$ of its error at $u$, by comparing the two maxima. Errors shared by every continuation drop out. This local comparison cannot simply be added over the learner's own visits to get Bayes regret unless it uses the right reference continuation and law. It also says nothing about how to read an untried continuation off a lived row.

## Rival for the stronger route

The pointwise comparison alone excludes no bad *joint* resting place in general. In 306 with reader one, changing all the way to $u=1$ does help. With a zero reader all writes tie and at a zero write every reader ties. I will try to bound the actual pay of **all** changing programs at once, with a single boundary charge.

A hidden store may be complicated, yet over any interval can change total pay by only its range. For a scalar act with nonzero cumulative flow, I predict that dividing total adjusted pay by total flow, then using the resulting marginal pay, costs only bounded pay over an arbitrary life. This should need no bound on hidden order or decay, or on the size of the boundary charge in the algorithm. I expect a worse price when the optimal flow is itself zero. Rival to a direct sum of one-turn squared errors is the possibility that a completely wrong credit at every turn still telescopes to the right total.

## Rival before the fast-switching calculation

Two alternating gains, one common bounded store, one scalar payment. I expect **no bounded-loss algorithm**, even with unlimited memory and free choice of act. On a null course a bounded loss allows only square-summable deviations from its optimum. These cannot build a contrast as large as order $\sqrt T$ at every scale. I predict a minimax price at least order $B\sqrt{\log T}$ against a family of alternatives hidden by the same bounded store. A rival price of order $B\log T$ could hold if learning the sign did not settle the strength. I will separate a floor against the informed comparator from one against a Bayes agent that receives no privileged observations.

**Stronger rival before proving it.** If even the common component of the gains is unknown, put the alternatives on a circle, with equal optimal pay per pair. At a nearby optimum their difference in pair pay is quadratic. I now expect an order $B\log T$ floor by keeping one new digit of the direction hidden at each geometric scale. A critical requirement is a **single** bounded store along all prefixes, with no resets that give away the missing digit. I will use the same online rule for the store in every alternative.

## Rivals for the two remaining questions

I expect the answer on the least-squares read to depend on whether *all prefixes* enter the fit or only the latest total, and on whether a pair is observed one payment at a time. Even with all prefixes, bounded imbalances can be hidden by the store forever. Growing imbalances may still fail unless they are large in the empirical norm, after removing the common flow. I predict that losing one orthogonal direction leaves an entire sphere of possible wrong limit points.

For existence I predict order $B\log(T/B)$ is enough for two gains with a supplied range bound. I will seek a bound on the value of the game, not a rule for gathering information. No fixed relation between visits and the hidden store is assumed.

## One gain, two numbers

The body shows only scalar pay. For **all** courses, assume
$$
 r_t=g a_t-a_t^2/2+H_{t-1}-H_t,\qquad a_t,g\in[1,2].
$$
The same hidden initial value applies to all courses and the range of the store across courses is at most $B$. No rate of discharge, order, sign, immediate effect or upper bound on $B$ is given to the learner. This is a strong sharing assumption on pay. For example, if adjusted pay is $\sum_{j\ge0} c_j a_{t-j}$ with zero prehistory, then $g=\sum c_j$ and $H_t=\sum_{j>0} c_j\sum_{i=0}^{j-1} a_{t-i}$ work whenever $\sum j|c_j|$ is finite. The gain is the total effect, even if the first effect has the wrong sign.

The defining objective is the sum of the actual payments. Completing its squares shows why one belief is useful. For **every** moving program its pay is $Tg^2/2-\sum_t(a_t-g)^2/2+H_0-H_T$. So even a program knowing the body can beat acting at $g$ by at most $B$. This comparison does not freeze the reader. The interval for $g$ here comes from the definition of the body.

Start with $S=P=0$. Read the maximizer of $a(P/S)-a^2/2$ on the allowed interval, taking the quotient as zero at birth. After each turn write
$$
 (S,P)\gets(S+a,\ P+r+a^2/2).
$$
Equivalently, pool the gain by imposing zero total adjusted miss on all lived rows. This last step is a choice justified by the bound, not an exact Bayes posterior. The read and the coefficient used for pay both change with the write. The reader never assigns a payment to a particular earlier act. One scalar projection of all the previous misses is saved because its error cancels. For positive $S$, $|P/S-g|\le B/S$. The error in valuing any two fixed remaining act sequences by this coefficient is at most $B+(B/S)|\sum(a_i-a_i')|$ for their **difference**. This last claim concerns sequences given, not the unobserved responses of a feedback program.

[BoundedStore.lean](BoundedStore.lean) gives the pathwise comparison with any other sequence of acts, even one chosen with hindsight. If $e=|a-g|$, then $e\le1$, $Se\le B$. Hence $e(1+B+S)\le1+2B$ and
$$
 e^2+F(S+a)\le F(S),\qquad F(s)=2(1+2B)^2/(1+B+s).
$$
Adding these charges gives a lifetime shortfall at most $1+5B$, also against Bayes. Only the analysis uses $B$. Real arithmetic, two scalars, constant work per row. This proves the order I predicted.

**Limits by hand.** For a pure delay $D$ with gains 1 or 2 equally likely, the first $D$ acts share one record. When $T\ge2D$ they all affect later pay. Against knowing the gain the mean loss on each is at least $1/8$, and the store has range at most $4D$. This prices ignorance relative to a told agent. Bayes with the same two-point prior also pays it. With signed acts and gains $\pm1$ equiprobable, pay $g a_{t-1}-a_t^2/2$ from rest, the signed version reading zero at zero stays there. Bayes can earn order $T$ since a nonzero first act identifies the sign after one delay. One hidden scalar suffices. Unknown delays are not the key obstruction. The scalar proof relies on flow that cannot cancel.

**Sharper constant by hand.** After the first turn, the square error after $n$ observations is at most $\min(1,B^2/n^2)$. Its sum is at most the integral from zero, $2B$. Thus $1/2+2B$ suffices. The Lean proof uses the simpler potential bound above.

## Rival before making the next observation depend on the act

I predict two separate obstructions. For deterministic transitions a bounded potential is just another store, but preserving the right act now needs a *state-dependent offset* as well as its slope. A moving observation can make an otherwise exact gain fit prefer the wrong long-run act. For stochastic transitions the predictable average-pay equation should leave a martingale after telescoping. Its partial sums are as large as the accidental differences between visit counts. I expect the all-prefix fit then to have nonvanishing error even on an irreducible two-state process with both states visited equally often in the limit. For exact deterministic rows I expect the right surviving directions to be cycles.

## Several gains, by hand

Each row uses one coordinate $i$, pays $g_i a-a^2/2+H_{t-1}-H_t$. Write $S_t=\sum_{j\le t}e_{i_j}a_j$, $P_t=\sum_{j\le t}(r_j+a_j^2/2)$. Thus $P_t=S_t^T g+H_0-H_t$. There are two different least-squares reads.

* Using just the latest total with the minimum-norm convention gives $S_tP_t/\|S_t\|^2$ before clipping. At balanced pair ends with constant interior acts $a$, consistency needs $a^T(g-a)=0$. These are real fixed rays when $B=0$ and the read is made at pair ends. With fixed positive unequal proportions $p$, the equation instead uses $(p\odot a)^T(g-a)=0$, and the minimum-norm read also needs $a$ parallel to $p\odot a$. Thus frequency changes can destroy this particular fixed point. The equation alone does not characterize the update.
* Fitting **all** prefixes uses $G=\sum S_t S_t^T$ and $b=\sum S_tP_t$. After each coordinate appears, the span is full since consecutive prefix differences are the individual nonzero inputs. At $B=0$ it is then exact. A fixed interior read $a$ from a full-rank fit remains fixed iff $S_t^T(g-a)=H_t-H_0$ at every later row. Subtract the consecutive normal equations. At the box boundary this describes a fixed *unclipped* fit, which is stronger than a fixed clipped act. For any limiting clipped vector $a$ with visit proportions $p$, the unclipped limit $w$, if finite, must satisfy $(p\odot a)^T(g-w)=0$ by dividing the accumulated normal equations by $T^3$ and passing to the limit. This is necessary only.
* Alternate two gains $1.5\pm d$ and keep $H_t$ equal to $d(S_{t,1}-S_{t,2})$ clipped to $[-B/2,B/2]$ with $0<d<\min(1/2,B/3)$. From a zero fit the first acts are 1,1, then 1.5 forever. The clip never binds. All prefixes say exactly 1.5 on both coordinates. The loss grows linearly. The same construction works for unequal periodic visits by taking a contrast orthogonal to the proportions and small enough for the bounded initial transient and within-period imbalance.
* For a direction $v$ and full-rank $G$, the sharp worst absolute coefficient error on a **fixed design** with $|H_t-H_0|\le B$ is $B\sum_t|v^TG^{-1}S_t|$, by choosing the signs. This is also an upper bound on adaptive records, without asserting the same signs would leave the design unchanged. For total range $B$ replace the sum of absolute values by the larger sum of positive or negative parts in absolute value, allowing the initial value anywhere in range. The Cauchy bound $B\sqrt{T v^TG^{-1}v}$ gives uniform consistency if $\lambda_{\min}(G)/T\to\infty$. This is sufficient. Uneven visits or changing weights help through the flows they produce. There is no general guarantee from motion alone.

## Price of two fast-switching gains, by hand

**Statement.** For $B\ge1$ there is a causal family with a common store range $B$, two gains in $[1,2]$ visited in strict alternation. Against knowing the gains every rule, even with unbounded memory, pays order at least $B\log(T/B)$ for large $T/B$ in the worst case. This holds even against Bayes **across** a family of narrow priors unknown to the learner. It is not a gap to Bayes equipped with exactly the learner's own prior. The store is an arbitrary causal function of the totals and time, not asserted to be a linear delay or an autonomous one-number state.

Put $m=\lfloor B\rfloor$. Use equiprobable midpoints of the $2^K$ equal subintervals of $[3/8,1/2]$, and set
$$
 g(z)=(2(1-z^2),4z)/(1+z^2).
$$
These gains have norm 2 and squared distance $16(z-z')^2/((1+z^2)(1+z'^2))$. At depth $k$ use the center gain $c$ of the dyadic cell containing $z$, meaning the gain at the parameter midpoint. Put $r_k=2^{-k}/4$. Then $\|g-c\|\le r_k$. Flipping the next bit and keeping the tail unchanged separates the gains by at least $4r_k/5$.

At **every scalar turn** $t$, put $n=t/2$ and report cumulative adjusted pay $c^T S_t$ for the coarsest cell passing
$$
 r_k\|S_t-nc\|+n r_k^2/2\le B/2.
$$
The actual payment is the change in this total less the current cost. At the leaf one can always report the exact total. Because $(g-c)^Tc=-\|g-c\|^2/2$, the hidden discrepancy $H_t=(g-c)^TS_t$ lies in $[-B/2,B/2]$. There is only one store at consecutive times, no resetting its error.

Let $t_k=2m4^k$ for $k=0,\ldots,K-1$ with $t_{-1}=0$. Write $d_t=|a_t-g_{i_t}|$, $E_k=\sum_{t_{k-1}<t\le t_k}d_t^2$, $D_k=r_k\sum_{t\le t_k}d_t$. For any $t\le t_k$, $\|S_t-ng\|\le\sum_{j\le t}d_j+1$ by alternation. Hence if the depth-$k$ certificate ever fails through $t_k$,
$$
 D_k>B/2-r_k-3m/32\ge B/8.
$$
Otherwise the paired sibling has the identical record through $t_k$. Indeed, fix the learner's entire seed. Up to the first failure all coarser tests, the depth-$k$ test, the first passing cell, the payments and hence the next acts are shared. On the block there are at least $3m4^k/4$ pairs. The squared errors on two siblings for a common action pair sum to at least half their squared separation. Thus $E_k+E_k'\ge 3m/200\ge B/160$.

The earlier costs cannot be reused for free. With $D_{-1}=0$,
$$
 (D_k-D_{k-1}/2)^2\le r_k^2 t_k E_k\le B E_k/8,
 \qquad 2D_k^2\le D_{k-1}^2+B E_k/2.
$$
Sum and drop the last square. Now $B^2\le64D_k^2+160B(E_k+E_k')$ on every leaf. Sibling exchange preserves the uniform average. Summing gives $K B\le352\,\mathbb E\sum E_k$. The informed policy can follow $g$ and lose at most one boundary relative to this comparison, giving a gap at least $K B/704-B$ in actual pay. Taking the largest $K$ with $t_{K-1}\le T$ suffices. To compare with nondegenerate priors, use one extra bit, group the leaves into depth-$K$ cells, and give Bayes just the cell. Following its center loses at most $T r_K^2/2=O(B)$ in addition. Averaging over cells proves a gap for at least one such prior. The minimax lower bound applies to every causal rule, including rules that alter the record according to their weights.

**Existence bound only.** With the range bound supplied, for fixed $M$ and cyclic visits the same order suffices. Here is the geometric argument for the value bound. In an uncertainty box of side $r\le1$ within $[1,2]^M$, every complete cycle of efforts lying in that box costs at most $Mr^2/2$ in squared shortfall. Over $n$ complete cycles the set of possible aggregate flows at that cost contains the dilated box $n$ times the original box. There exist $M$ such interval rows whose matrix has least singular value at least $c_M n r$. Indeed a maximum absolute determinant tuple spans that box with coefficients in $[-1,1]$ by row replacement. Its width in every unit direction is at least $nr$, giving the claim with $c_M=1/(2\sqrt M)$. Each adjusted interval payment differs from its true linear form by at most $B$. Thus the possible residual diameter of the gain in Euclidean norm is at most $2\sqrt M B/(c_Mnr)$. Taking $n$ of order $B/r^2$ with constant depending only on $M$ establishes the value inequality: reduction to a box of half the side costs at most $C_M B$ in squared shortfall, uniformly over the entering store and all its changes. At any scale the remaining cost is at most $Tr^2/2$. Induction gives $O_M(B(1+\log^+(T/B)))$ plus one boundary, with $M$ interval equations and the box fitting in $O(M^2)$ numbers. This is an existence proof for unconstrained causal rules. It requires variation of the flows. It does not say the greedy prefix fit induces it, or propose an intervention for the learner.

## Rival before cutting memory to $r$ directions

I predict the best $r$ directions for the actor are determined by the **dual** of the accumulated equations on the wanted contrasts. Keeping large eigenvalues of $G$ can erase an arbitrarily precise contrast. But a one-pass method retaining only today's dual solutions can still fail, even for one fixed future contrast. I expect an exact continuous summary that can accept arbitrary later rows to require a quadratic number of reals. The hard part is to get that floor on genuine cumulative rows, which are monotone and change one coordinate at a time.

## The state is moved by the act

In a deterministic body suppose for every possible transition
$$
 r=\rho-\ell(s,a)+h(s)-h(s'),\quad \ell\ge0,\quad \min_a\ell(s,a)=0
$$
at every state, with bounded $h$. This is the average-pay optimality equation after subtracting the maximized value. No assumption on the learner's changing weights enters the telescoping sum. Against any comparator from the same state, including one that knows the dynamics, loss is at most $\operatorname{span}(h)+\sum\ell$. Thus the store is the **span of relative value**, possibly plus the range of any additional hidden delay. This requires one common gain $\rho$. It need not exist across disconnected recurrent classes. The identity also applies to an augmented state including weights if it actually satisfies that same fixed equation.

For a quadratic gap $\ell=(a-g_s)^2/2$, adjusted pay has coefficients $g_s$ on efforts and $\rho-g_s^2/2$ on visit counts. A linear fit that omits those intercepts assumes a false restriction in general. Even in the original exact model with $H=0$ the best immediate act can be wrong. States and acts 1 and 2, next state $a$, pay $sa-a^2/2$. From 1 an actor told the two gains sticks at 1 and earns $1/2$ per turn. Switching once earns 2 thereafter. This beats any general claim based on the immediate gains. In fact $h(2)-h(1)=2$ and $\rho=2$ solve the optimality equation, and the best act is 2 in **both** states.

On a finite deterministic record, let columns of $D$ be the state indicators before minus those after, one row per turn. If $y=Xg+Dh$, then precisely $\ker D^T$ combinations of the rows remove an *unrestricted* potential. Equivalently the identifying equations are $(I-DD^+)y=(I-DD^+)Xg$ by orthogonal projection, where $+$ denotes the pseudoinverse. These combinations are signed circulations of the observed edges. A contrast is identified by the linear equations iff it lies in the row span after this projection. Necessity follows by adding a null direction and absorbing its image into $Dh$. Extra constraints like the maximization equation may identify more. No unobserved transition is used.

For stochastic transitions let $\xi=r+h(s')-\mathbb E[r+h(s')\mid s,a]$. Under a valid conditional equation the total gains an extra martingale $M_t=\sum\xi$. The expected comparison still holds. Fitting the *realized* totals has error $h(s_0)-h(s_t)+M_t$, which may grow as fast as visit imbalance. Two states $x=\pm1$, two acts $a=\pm1$, payment $x$, next state of conditional mean $ca$, $0<c<1$. Here $h=x$, $\rho=c$, $\ell=c(1-a)$. For a supplied record of independent fair acts and fresh transition draws, all four pairs occur infinitely often almost surely. On $A_t=\sum_{i\le t}a_i$ fit total pay through the origin. Its slope minus $c$ converges **in distribution** to
$$
 \sqrt{1-c^2}\,\frac{\int_0^1 W V}{\int_0^1 W^2}
$$
with independent standard Brownian motions $W,V$. Indeed $(a_i,x_{i+1}-ca_i)$ are independent across rows, bounded, of zero cross covariance and variances $1,1-c^2$. The joint invariance principle and Riemann sums give the limit. The bounded endpoint disappears. Conditional on $W$ the numerator is centered normal with variance $\int_0^1(\int_s^1 W(t)\,dt)^2 ds>0$ almost surely. Thus even the wrong sign retains positive probability at large ages. This counterexample concerns estimation on a supplied record, not a proposal to add act noise. Regressing the observed successor on the act instead would identify $c$ here.

## Rival before pooling under both kinds of error

With a store and fresh luck both allowed, I predict a stronger impossibility than 328 on supplied rows. Even with independent fair visits, full-rank one-turn evidence and diffusive visit imbalance, two observationally identical records can need opposite joins. One-turn and total fits will each have vanishing error in one of them. The point to check is whether the fresh luck may also affect what is seen next. I expect the same ambiguity if fresh luck is generated independently but the actor responds to the last payment.

## What one direction needs now, and what later rows can demand

With full rank, the coefficient for a linear use $v$ is $(G^{-1}v)^T b$. For $r$ specified uses collected as columns of $V$, the dual directions $G^{-1}V$ suffice at the time of the read. They are also necessary in the span of any fixed linear sketch of $b$ supporting those uses for every $b$, by testing its kernel. To decide between acts, only differences of their values matter. The resulting contrasts can lie entirely in directions of low input variance. For example, on balanced visits with nearly equal efforts the common total grows linearly and the difference stays small. Projecting onto the leading direction alone can lose the very contrast that distinguishes two opposite gain orderings. This observation presupposes which contrasts matter. It does not identify them from pay.

**Exact maintenance has a quadratic floor even for a single fixed contrast.** Consider a continuous state update that must report the *unclipped* all-prefix least-squares coefficient on coordinate 1 after arbitrary additional lived rows. Equivalently take the clipped read about a fixed interior gain and sufficiently small perturbations. Allow positive store range however small. I claim at least $M(M+1)/2$ real state coordinates for a fixed-length record, counting all variable storage. This is about exact reproduction, not near-optimal pay. It concerns arbitrary supplied sequences of efforts and visits, not just those a particular self-acting policy generates.

Construct a family of prefixes ending at a common $s=S_T$. For each coordinate $i$ include $M$ adjacent pairs of visits to $i$. Vary both efforts within $(1,2)$ with the pair sum fixed. Varying the first by $\epsilon$ alters only the middle prefix vector $x$, by $\epsilon e_i$. For each $i$ the $M$ middle vectors can be chosen linearly independent. Indeed, insert one complete round of all coordinates before each pair, with free interior efforts. The map of these intervening rounds to all middle vectors is block triangular with identity diagonal, so linear independence holds on a dense open set. Fix the intervening rounds. The derivatives $e_i x^T+x e_i^T$ span all symmetric matrices. By restricting to independent derivatives, the inverse function theorem gives a continuous open family of $G$ at fixed $s$. Restrict further to $s^TG^{-1}e_1\ne0$, possible since the excluded polynomial is nontrivial.

Keep the same interior gain $g$ with zero discrepancy on this prefix. Append one visit to each coordinate with effort $a_i$. Let $X$ be the matrix of the $M$ new cumulative rows. Its rows are $s+\sum_{i\le j}a_i e_i$. It is invertible by row subtraction. Allow arbitrary small discrepancies $\delta$ on those rows. The new read differs from $g_1$ by
$$
 e_1^T(G+X^TX)^{-1}X^T\delta.
$$
These are legitimate bounded stores, with identical suffix inputs to the learner on the two putatively merged prefixes. Thus merging forces agreement of $u(a)=(G+X^TX)^{-1}e_1$ for every interior $a$. Cross-multiplication gives a polynomial identity so the agreement holds near $a=0$ too. The difference of the two $G$ matrices kills every $u(a)$. At zero let $L=G+Mss^T$ and $u=L^{-1}e_1$. The derivative columns are
$$
 -(M-i+1)L^{-1}[(s^Tu)e_i+s u_i].
$$
They span, since $s^Tu=(s^TG^{-1}e_1)/(1+Ms^TG^{-1}s)\ne0$ and the bracket matrix is invertible by the rank-one determinant formula. Hence the two $G$ matrices agree. A continuous injection from this open set into fewer coordinates is impossible by invariance of domain. No bit bound or near-optimality bound follows.

[StoreContrast.lean](StoreContrast.lean) checks the equal-norm identity, the sibling squared-error inequality, the convolution and the finite averaging bound $K B\le352\,\mathbb E\sum E_k$ above. For its hypotheses beyond the last block one may continue with $D$ halved each time, $E=B$ and identity permutations. The construction of the body and coupling of records remain by hand.

**Rival for the size of the price.** I expect the two oracle fits below to pay at most logarithmically over all ages on their respective records while any joint estimate from these records has worst error growing linearly in the number of uses. For the total fit it is necessary to control small values of the integrated squared walk, not just its typical size.

## Can the record choose between a store and fresh luck?

**No in general, even with an unlimited record and both fits available.** The problem here is identification. On one shared record the better of the two fits has at most logarithmic cumulative squared error. Every way of joining the rows pays linear error on at least one of two laws. This answers the rival prediction for **estimation on the supplied record**. It does not lower-bound every actor free to change that record.

Take independent fair signs $x_t$, $m=3/2$, $0<d<1/2$. The current sign is seen, the next one is fresh. Subtract any known potential first. For $0\le b\le d$ let
$$
 g_b(x)=m+bx,\qquad H_b(x)=-mbx,\qquad
 r=(m+bx_t)a-a^2/2+H_b(x_t)-H_b(x_{t+1})+m(d-b)x_{t+1}.
$$
The store range is $2mb$ and the final term has conditional mean zero given the entire past including the act. This allows the fresh payment shock and the landing to share a cause. The gain specifies the optimal act because sign transitions are independent of the act. The store is a deterministic function of the sign with unknown coefficient, so even a proposed memory containing the sign faces the ambiguity.

Use the act $a=m$, exactly optimal under $b=0$. For **every** $b$ the full row reads $r=m^2/2+md x_{t+1}$. The alleged one-turn miss $md x_{t+1}$ is independent of the past, even when the actual marginal gain differs by $d x_t$. The endpoint $b=d$ has no fresh payment term at all. Its alternative fit removes the store and leaves **zero**. Both residual tests therefore pass. The likelihood of the entire record is constant in $b$. The action-dependent difference from the $b=0$ law at another act is precisely $b x_t(a-m)$. In particular the ambiguity is specific to the lived support. These bodies are not claimed to be observationally equivalent under other policies.

For any stream of readouts $u_t$ on this record, write $L_b=\sum (u_t-m-bx_t)^2/2$. The exact average of the two endpoint losses is
$$
 \tfrac12(L_0+L_d)=Td^2/8+L_{d/2}.
$$
The midpoint attains this worst-case price over the whole interval. An oracle using the actual label of the law incurs zero. For the constant acting rule itself, the expected shortfall at $b=d$ is $Td^2/2$ against knowing $b$ because the boundary is common. The equal-weight price for readouts on shared records is a different statement. With a prior on $b$ the posterior stays the prior on those records. Two strictly interior laws give the same identity with their separation replacing $d$.

**The comparison really is to the better of the two joins.** Grant the reader $m$ and write $y_t=(r_t-m^2/2)/m=d x_{t+1}$, $A_t=\sum_{i=1}^t x_i$ and $Q_t=\sum_{i=1}^t y_i$. On the fresh law the one-turn read $\sum x_t y_t/T$ has squared error in expectation $d^2/T$ by orthogonality. On the store law $Q_t=d A_t+d(x_{t+1}-x_1)$, so the total fit $\sum A_t Q_t/\sum A_t^2$ has squared error at most $4d^2 T/\sum A_t^2$. Both estimates here are made after $T$ turns for the next use.

For completeness $\mathbb E[T^2/\sum A_t^2]=O(1)$. Split the first $8\lfloor T/8\rfloor$ turns into eight equal blocks, ignoring bounded small $T$. If $\sum A_t^2\le uT^2$, then in the latter half of each block at least half the indices have $|A_t|\le C\sqrt{uT}$ for a numerical constant $C$. Pick one index uniformly in each such half, independently for this proof only. Given the stated event, all eight picks satisfy the bound with chance at least $2^{-8}$. On the other hand, conditional on the past through a block's start, a chosen value adds at least order $T$ fresh signs. The maximal binomial atom is $O(T^{-1/2})$, hence the unconditional joint probability is at most $C'(\sqrt u+T^{-1/2})^8$ by successive conditioning. Since $\sum A_t^2\ge T/2$ from odd indices, the event probability is $O(u^4)$ uniformly for $0<u\le1$. Integration proves the claim. Thus on each endpoint at least one ordinary fit costs $O(d^2(1+\log T))$ over repeated uses. No amount of extra memory can select the right one uniformly.

**One gain if the actor feeds back pay.** Take signed efforts, $x_1$ given and $a_t=x_t$. The next sign is read as $(r_t+a_t^2/2)/d$. Fresh law $r_t=-a_t^2/2+d x_{t+1}$, gain zero. Store law $r_t=d a_t-a_t^2/2-d x_t+d x_{t+1}$, gain $d$, with the store driven by its own independent signs. The same recursion and identical record follow by induction. The fresh noise is externally independent of the past, and the future effort depends on it. The two fits and price above apply to the single scalar gain. This is supplied behavior, not a rule for choosing acts.

**What assumption would exclude these examples?** If the noise is centered even conditional on the *whole* fixed design, equal observation laws imply $|S_t^T(g-g')|\le B+B'$ after conditioning and summing. Unbounded contrasts then preclude this ambiguity. Centering only given the past does not have that implication. If the store increment is itself predictable from the displayed past including the act in both laws, equality of the one-turn conditional means also suffices for that bound. Neither premise holds here.

[StoreOrLuck.lean](StoreOrLuck.lean) checks the exact payment contrast and shared record, mean of the fresh term, cumulative identity, midpoint price and one-turn loss. The independence and risk bounds for the two fits are by hand. No experimental result is used in these notes.

## Why reading the value of a belief does not price a forced write

For a final hidden sign $Y$ and pay $aY-a^2/2$, the best act given conditional mean $b$ is $b$ and $V(b)=b^2/2$. If the input has mean $b$ and is forced into weight $w$ read as the act, the actual conditional pay is $J(b,w)=bw-w^2/2$. At $w=b$ its derivative in $w$ is zero while $V'(b)=b$. If codes are 0 and 1 and $b=1/4$, maximizing $V$ chooses 1 and maximizing $J$ chooses 0. Perfect on-policy values at all three beliefs would still give this reversal. The law of the body must stay fixed when comparing writes. This is a limitation on the proposed use of a critic gradient in the agent discussion, not a limitation on a gradient of the true conditional continuation.
