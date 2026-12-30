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

## Rival predictions before the small-memory drop

* A mean costs $M$ numbers. Even with one direction of precision one can retain every current read. I expect that the first nonzero price then comes from a **future change** in the read. Neither variance nor today's contrast times visits detects it. I will compare that operation with genuinely forgetting a piece of evidence, which can change the mean now.
* For fixed Gaussian rows I predict a closed spectral answer for a single linear compression used immediately with a quadratic bill. I expect the same answer to fail for repeated uses once new rows also teach. A component with no current use can become necessary to interpret another observation. I expect a signed interaction through the fitted value $h$ to be the smallest failure.
* For a rank-one limit I expect examples in both directions with only two unknowns. I also expect these examples to depend on whether the read itself is deliberately discarded. I will separately check continued learning when acts are supplied and when the read produces them. A direction can fail to return either because the rows cease to carry it or because one more drop always erases it.

**Sharper rival before checking repeated compression.** With a stable paid subspace of dimension at most $r$, the immediate optimal write might leave every paid read unchanged and yet fail forever when nuisance dimensions get erased. I now expect this failure to be impossible on fixed independent rows covering the unknowns. Dropping without moving the reads should preserve the posterior covariance times every paid direction. The relevant variance then decreases every time a row can see its remaining uncertainty. I will test the reverse example with sparse rows and with endogenous acts separately.

**Rival before the two-direction examples.** With both coordinates paid, a single slot cannot generally do as well as the full fit under a nonsingular prior. On two fixed truths I expect opposite linear losses under exactly the same visit and noise law. I will use the usual singular-value subtraction with the corresponding projection of labels, so that subtraction does not bias the row average, then check the same bodies under acts equal to the read.

**Rival for an adaptive guarantee.** The Gaussian posterior after projecting a data-dependent query need not be honest. Still, keeping the whole mean and inflating the uncertainty while preserving the paid columns should keep a pathwise bound for arbitrary moving acts with exact rows. I predict that the same argument with fresh noise pays a separate cost for each discarded precision, and can be useless if it charges every nuisance dimension every turn.

## The drop that costs least pay on the next use

**Setting.** A fixed or supplied design first. Subtract known offsets, divide by the true row standard deviations and use prior coordinates with $\theta\sim N(0,I_M)$. One-turn rows are $y=x^T\theta+\epsilon$ with independent standard normal noise. Unknown relative value coefficients are ordinary coordinates of $\theta$ if their row differences are observed honestly. For example, deterministic landings can supply $h(s)-h(s')$. A stochastic successor in a Bellman residual is generally correlated with that residual. The Gaussian calculation does not justify treating it as an independent regressor. Given a use $v$, suppose the lost pay is half the square of the difference between the act and $v^T\theta$, allowing known offsets. This includes the constant-maximizer-value case above. Let $W=\mathbb E vv^T$ under the visit law used for the comparison. For empirical tabular visits it is diagonal and costs $M$ counts. A general dense empirical $W$ does not come for free.

**What a slot means here.** One retained linear combination of the noisy labels and its loading vector. Rotations depend on the input rows and visits, not on the labels. Under these restrictions the reader after each compression is a genuine conditional mean. An unrestricted budget of $O(rM)$ numbers does not require deleting reads at all. I give a different write for that case below.

Keep $F$ of size $M\times r$ and $z$ of size $r$, starting empty. Conditional on the kept signal the mean is $m=Fz$ and covariance $C=I-FF^T$. This represents a full fixed-design fit with $C=(I+G)^{-1}$, $m=Cb$ when nothing has been lost. Append one column and scalar, making $A$ and $q$.
$$
 s=1+x^TCx,\qquad A=[F,\ Cx/\sqrt s],\qquad
 q=(z,\ (y-x^Tm)/\sqrt s).
$$
Choose orthonormal columns $U$ spanning the leading $r$ directions of $A^T W A$ (keep all if fewer, ignoring null loadings). Write
$$
             F\gets AU,\qquad z\gets U^Tq .
$$
This takes $O(rM)$ space, including working space for the small eigensystem, when $W$ is diagonal or can be applied in the same space. The prior and noise law are assumptions. The normalizing scale comes from those assumptions.

**Proof by hand.** Conditional on design, the old white labels and the standardized innovation are independent standard normals. Before deletion, $\theta=Aq+\eta$ with independent residual of covariance $I-AA^T$. Observing only $U^Tq$ gives exactly the stated write and covariance. Losing one unit direction $u$ in signal space moves the read by $(v^TAu)(u^Tq)$ and costs $u^T A^T W A u/2$ in expectation. The least eigenvector minimizes that bill. For more than one deletion sum the costs over an orthonormal basis of the lost space. This proves the visit-weighted contrast guess **for the next use**, after whitening the part already explained. Selecting by realized label size would change the posterior of a forgotten label.

**What 304 charges if later rows teach.** Write $C=I-AA^T$ for the pre-deletion covariance, $d=Au$. Let $X$ collect all further supplied rows before a later use, $S=I+XCX^T$, $L=I-CX^TS^{-1}X$ and $p=d^TX^TS^{-1}Xd$. Conditioning with the lost signal omitted starts at $C+dd^T$. Subtract the two posterior covariances after $X$ by the rank-one inverse identity. The difference is
$$
 \frac{Ldd^TL^T}{1+p}.
$$
Thus the exact price for a **single** deletion, summing over all later uses with all intervening rows kept, is
$$
 \frac12\sum_j \mathbb E\frac{(v_j^T L_j A u)^2}{1+u^TA^TX_j^TS_j^{-1}X_j A u}.
$$
The expectations specify the criterion for any given law of future use and evidence, including an empirical law taken as the comparison law. For a single later use with one fixed intervening design it is a generalized Rayleigh quotient. Multiple designs or ages give a sum of quotients, not in general the eigensystem for the next use. Summing these nonnegative single-deletion prices along the **actual** sequence of compressed inputs gives exactly the lifetime excess expected squared-pay loss relative to the full fit. For each use, telescope nested records consisting of the current retained signal and the whole subsequent evidence prefix, as in 304. The local minimizers need not jointly minimize the sum.

**Smallest change of optimum.** Two unknowns, $A=I/\sqrt2$, $C=I/2$, only $v=e_1$ paid. Dropping $u=e_2$ costs zero on the next use. After one row $x=(1,1)$ we have $v^T L=(3/4,-1/4)$ and $p=1/4$. That same drop now costs $1/80$. Dropping $(1,3)/\sqrt{10}$ instead costs zero at the later use. Even adding the immediate use, a small positive rotation from $e_2$ toward $e_1$ reduces the sum because the immediate price grows quadratically while the later price falls to first order. One extra relative-value coefficient can matter entirely through how it will disentangle another observation.

**If all current means are carried.** Store $m$ in $M$ more numbers, delete the same direction only from the precision information and initialize the next fit at $(m,C+dd^T)$. There is no immediate loss. With the original conditional law $(m,C)$ and no more deletions until a later use, the change in gain matrix for the new labels is $Ld\,d^TX^TS^{-1}/(1+p)$. The exact additional expected loss at that use is
$$
             \frac12(v^TLd)^2\frac{p}{(1+p)^2}.
$$
This different criterion follows by multiplying by the covariance $S$ of the new innovation. Repeated inflation with the mean retained does not generally keep the covariance equal to the true conditional covariance. These one-off charges cannot then simply be added.

## When dropping a direction still lets the memory learn

Suppose the same paid subspace of dimension at most $r$ matters throughout, with positive weight on its whole span. On any turn every dropped $u$ then satisfies $v^TAu=0$ for all paid $v$. Thus the write preserves both $v^Tm$ **and $Cv$**, relative to the expanded belief at that turn. It does not in general preserve the full-history answer. In fact, for an orthonormal basis $V$ of the paid subspace one can keep exactly
$$
 Z=(I-C)V,\qquad t=V^Tm .
$$
With no extra directions retained, recover $I-C=Z(V^TZ)^+Z^T$ and $m=Z(V^TZ)^+ t$, since the retained label space is the range of $A^TV$. Append the innovation as above by adding $f f^T V$ to $Z$ and $V^T f$ times the standardized innovation to $t$, where $f=Cx/\sqrt s$. No eigenproblem is needed in this case. This carries how nuisance coordinates bear on the paid answers, including the value coefficients, at $O(rM)$ cost.

For a paid unit vector $v$, let $R_n=v^TC_n v$. For supplied designs it is the actual remaining conditional variance. Pathwise,
$$
 R_{n+1}=R_n-\frac{(x^TC_n v)^2}{1+x^TC_n x}.
$$
Thus recovery to zero is equivalent to the sum of these reductions exhausting $R_0$. A direction never again correlated with an innovation cannot return. A sufficient quantitative condition is
$$
 \mathbb E\left[\frac{xx^T}{1+\|x\|^2}\ \middle|\ \text{earlier design}\right]\succeq \kappa vv^T,\qquad \kappa>0 .
$$
Indeed $0\preceq C_n\preceq I$, so the expected decrease conditional on the past is at least $\kappa R_n^2$. Jensen gives $\mathbb E R_n\le 1/(1+n\kappa)$. For a fixed paid unit vector the excess over full evidence through $T$ uses is at most $[1+\log(1+\kappa T)/\kappa]/2$, by bounding it by the loss against knowing the truth. For arbitrary unit uses in the subspace sum the bounds on an orthonormal basis. There is no required excitation of unrelated directions. This proves the sharper rival: variance ranking cannot win by a linear amount against this rule under those premises.

For an unrestricted fit the exact recovery test on supplied Gaussian rows is $v^T(I+\sum xx^T)^{-1}v\to0$. Equivalently every fixed $w$ with $v^Tw\ne0$ must have $\sum (x^Tw)^2=\infty$. To see this, the reciprocal is the minimum of $\|w\|^2+\sum(x^Tw)^2$ over $v^Tw=1$. If the minima stay bounded, compactness yields a limit point minimizing to bounded cost on every finite prefix. With compression, reception is only half the condition. Outside the protected subspace, add $(v^Td)^2$ back to the variance at each deletion. A repeating class of rows can teach something every turn that the writer erases every turn.

[PaidEvidence.lean](PaidEvidence.lean) checks the scalar projection loss, minimization in an eigenbasis, preservation of the covariance column, both later-price identities for a single intervening row, the $1/80$ example, the exact-row energy identity, the finite-law improvement and the $1/(1+n\kappa)$ recurrence. The Gaussian interpretation, spectral optimum, multiple intervening rows and lifetime comparisons are by hand.

## Two directions, opposite persistent mistakes

Two unknowns are minimal for a nontrivial choice between one-dimensional signal spaces. Here are two **pointwise** comparisons with the very same prior used for fitting. They do not contradict Bayesian optimality for the next use averaged under that prior. With two independent unit prior coordinates both permanently paid, a single linear signal cannot in general match full evidence on average: at each fixed-design read the explained prior covariance has rank at most one and eigenvalues at most one. With positive weights on both coordinates the lost variance against knowing the truth is at least the smaller weight.

Use visits $2,2,2,1$ repeated, and let $m=1.5$. Payment at coordinate $i$ is $a\theta_i-a^2/2+\sigma_i\epsilon$, $\sigma_1=0.1$, $\sigma_2=1$, independent unit Gaussian errors. First consider supplied $a=m$ with reads scored separately. Then make **each act its own current clipped read** in $[1,2]$. Fit using independent unit priors centered at $m$, with $x=(a/\sigma_i)e_i$, $y=(r+a^2/2-ma)/\sigma_i$. The clipped rule optimizes the unconstrained quadratic next-use comparison before clipping. I am not claiming the same eigenproblem is Bayes-optimal for bounded actions.

* The pay rule with empirical counts keeps coordinate 2. At the $n$th visit to 1, coordinate 2 has at least $3n$ units of precision beyond the prior. Its score using unnormalized counts is at least $3n\cdot 3/4>n$, while the score on 1 is below $n$. Between those visits only coordinate 2 arrives. The score formula here is count times $G_i/(1+G_i)$ for diagonal evidence $G_i$. Thus each new reading on 1 is erased immediately.
* Width-one Frequent Directions on the input rows keeps coordinate 1 from the fourth turn onward. With axis-aligned rows, subtract the lesser accumulated squared singular value from the greater and keep that axis. Scale its projected label by the same singular-value ratio as the design row, equivalently multiply its right-hand side by the same ratio as its precision. Each visit to 1 adds at least 100 units and three visits to 2 add at most 12. Thus the surviving precision after $n$ complete cycles is at least $88n$. Truncation without subtraction chooses the same axis here.
* Both arguments hold **pathwise** with the moving actor. On a retained axis write $D=b_i-G_i(\theta_i-m)$. Adding an observation adds $(a/\sigma_i)\epsilon$ to $D$. Shrinking multiplies it by a factor in $[0,1]$. The factor and scale are known before that noise draw. Thus $\mathbb E D^2\le400T$, and linear growth of retained precision gives expected squared read error $O(1/T)$, since before clipping the error is $(D-(\theta_i-m))/(1+G_i)$. The full fit satisfies this on both axes. The temporarily retained readings on 2 before turn four cost only a bounded amount.

For $0<d<1/2$ the resulting expected total *pay* losses against knowing the gains are

| truth | pay-ranked write | variance-ranked write |
|---|---:|---:|
| $(m,m+d)$ | $O(1+\log T)$ | $3Td^2/8+O(1+\log T)$ |
| $(m+d,m)$ | $Td^2/8+O(1+\log T)$ | $O(1+\log T)$ |

Subtracting the full fit changes these statements by at most $O(1+\log T)$. The mistakes are permanent even with nonzero efforts and informative rows. The good cases use exact agreement with the prior mean on the omitted coordinate. Nearby truths pay a small but persistent extra cost instead. These examples compare **labeled rank-one sketches**, not all memories using $O(M)$ numbers. In particular a diagonal fit costs $O(M)$ and solves both. Even retaining the means and dropping only precision does not fix these examples under persistent noise: on a repeatedly reset coordinate with zero retained precision, each visit moves its mean by a fresh independent component with coefficient $x/(1+x^2)$ for scalar $x=a/\sigma_i$. This is bounded away from zero here. With clipping applied to the read, a normal variable of such spread has uniformly positive expected squared distance after clipping from any fixed interior truth, whatever its location. The two successful entries in the table rely on leaving the unused coordinate at its correct prior mean.

## Moving acts with exact rows and a learned value

The independent Gaussian argument does not automatically cover adaptive designs. The choice of a future row can itself reveal an earlier discarded label. Here is a different sufficient guarantee requiring no Gaussian assumption and no labels for the best act.

For exact one-turn equations $y=x^T\theta$ use the same innovation and compression, retaining the **whole updated mean**. Let $C$ start at $I$, $e=m-\theta$, $s=1+x^TCx$. Before compression update
$$
 m^+=m-Cx(x^Te)/s,\qquad C^+=C-Cxx^TC/s .
$$
The implemented residual is $x^Tm-y$. The unit term sets the scale in prior coordinates, it is not the assertion that the exact body has unit noise. Any covariance drop with $C^+\preceq C_{\rm new}\preceq I$ is allowed, including the paid-column projection. Set $D_t=(x_t^T e_t)^2/s_t$. Expanding the square with $(C^+)^{-1}=C^{-1}+xx^T$ gives
$$
 e_{t+1}^T C_{t+1}^{-1} e_{t+1} \le e_t^T C_t^{-1} e_t-D_t,\qquad
 \|e_{t+1}-e_t\|^2\le D_t .
$$
The second inequality uses $C^2\preceq C$. Thus $\sum D_t$ never exceeds initial energy $E_0=\|m_0-\theta\|^2$, however the rows are chosen.

Write $p_t=x_t/\sqrt{1+\|x_t\|^2}$. Suppose along the actual course each paid direction satisfies
$$
 v_tv_t^T\preceq K\sum_{j=t}^{t+L-1}p_jp_j^T .
$$
This is a coverage condition on the lived body, not a horizon used in the write. For $j$ in that interval,
$|p_j^Te_t|^2\le 2D_j+2(j-t)\sum_{i=t}^{j-1}D_i$
by Cauchy and the movement bound. Sum over $j$, then $t$. The whole sum of squared paid errors is at most $KL[2+L(L-1)]E_0$ whenever the windows exist. For a finite record one may charge the last $L-1$ uses directly by $\|v_t\|^2 E_0$ each. Clipping a read to an interval containing the correct act does not increase the error. Under the average-pay gap equation this gives a bound against any program from the same start by adding the span of relative value to half the squared-error bound. It covers Bayes too. The bound even allows resetting $C$ to $I$ each turn. It justifies **no claim of superiority** for one compression over another on exact well-covered rows.

Example with $h$ learnt: two alternating states with signs $z=\pm1$, $h(z)=zH/2$, pay $a g-a^2/2+zH$, unknown $g\in[1,2]$ and $H$. Choose $a$ by clipping the current estimate of $g$. Fit the adjusted payment to $x=(a,z)$, estimating both unknowns. Every consecutive pair has determinant of magnitude at least 2, squared Frobenius norm at most 10 and each normalizing denominator squared at most 6. Thus $L=2$, $K=15$ suffice. No separate sign value is shown. If all future equations instead have $x=(1,1)$, they never separate the two unknowns. In a still smaller feedback failure $x=a$, $y=ag$ with signed acts and a zero initial read, $a=0$ makes both the estimate and all subsequent evidence zero. Neither failure is repaired by a larger sketch alone.

With independent unit noise the same energy expansion adds $x^TCx/(1+x^TCx)$ in conditional expectation at each step. Repeated forgetting can keep this cost positive forever. The exact-row guarantee does not settle the general noisy control problem.

## 337, rivals before examining retained-mean certainty

* I predict that spreading a discarded eigenvalue over all $M$ dimensions inflates certainty where it was already exact. Even with one slot in dimension two it should be wrong. The family $aI+B^TB$ itself should lose **nothing** there. I expect context-dependent prices, with no universal averaging constant when there are more unrepresented directions.
* I expect permanent error from the proposed spread on a repeatedly observed but infrequent direction, even if full evidence keeps learning it. I expect an exact retained-mean write in the common case where the precision is a scalar background plus a few directions, and will seek a guarantee relative to full evidence when that structure fails.
* I expect $h$ to cause two distinct problems. A random realized successor makes the regressor endogenous even if the target is correctly specified in conditional mean. A deterministic but misestimated $h$ should be reparable using the same equations if the design actually separates it from the paid effect.

**Sharper rivals for the calculation.** For future supplied evidence with equal precision in all directions I expect a *harmonic* mean on the discarded subspace and no change of the retained eigenvalues. If only one low-rank set of uses matters and the intervening Gram is given, I expect an oblique retention of the right columns to achieve zero one-drop loss, even for a mixed design. For repeated online use I doubt either projection by itself controls the price of many overlapping errors. I will look for a pathwise charging identity.

**Rival for the smallest failure.** One unusually precise reading can pin the only retained direction. If individually weaker, frequent orthogonal readings feed the scalar background, the retained direction itself may never recover from the first error. I predict positive limiting error in dimension two with one slot for the original spread. For the harmonic alternative in dimension three the retained direction should be protected but a third infrequent axis may stay wrong. I expect polynomial rather than linear loss on some strictly periodic variants.

## What to spread when all the means survive

Assume a genuine Gaussian belief $(m,A^{-1})$ at this cut, in prior units. The incoming row has already been used. Keep $m$ whole. For (1) and its symmetry extension, future rows and use weights are fixed or independent of the hidden parameter and observation noise conditional on this cut. Among writes $\widetilde A=aI+B^TB$, $a>0$, $B$ with $r$ rows, there is **no preferred spread for the immediate use**. The act is unchanged. The price is paid when new evidence moves it. For subsequent supplied rows $X$ of unit noise before a use of weight $W$, put
$$
 H=X^TX,\quad R=(A+H)^{-1},\quad \widetilde R=(\widetilde A+H)^{-1}.
$$
The read difference is $(\widetilde R-R)X^T(y-Xm)$. Hence the exact expected loss for that use, with no further compression, is
$$
 \tfrac12\operatorname{tr} W (\widetilde R-R)(H+HA^{-1}H)(\widetilde R-R).
 \tag{1}
$$
This follows by conditioning on the retained mean and using posterior orthogonality. Sum (1) over later uses and average over their given law to define a one-drop objective. Without a law for which rows will intervene, $W$ alone does not specify it. Take two different precisions, no slot and $W=I$. If only the first coordinate is measured the best scalar equals its precision, and if only the second is measured the other is best.

**Exact when only a few uses matter at a given later cut.** Suppose $W$ has range spanned by the columns of $V$, at most $r$. Let $a\le\lambda_{\min}(A)$, $R_0=(aI+H)^{-1}$ and $D=R_0-R$. Then
$$
 \widetilde R=R_0-DV(V^TDV)^+V^TD
$$
matches $RV$ exactly. The subtraction is positive semidefinite and bounded above by $D$, by writing it as a projection between square roots of $D$. Thus $R\preceq\widetilde R\preceq R_0$, and $\widetilde R^{-1}-H-aI$ is positive semidefinite of rank at most $r$. This is an admissible write attaining zero loss. It requires the specific intervening Gram, not just its average. It is a characterization for a specified use, not a procedure to obtain future rows.

### The exact harmonic write for balanced further evidence

Suppose each later use in (1) has $H=nI$, $n>0$ possibly different by use, and equal weight in every direction. If $A$ has eigenvalues $\lambda_1\ge\cdots\ge\lambda_M$, retain the largest $r$ **at their existing levels** and put
$$
       a=\left(\frac{1}{M-r}\sum_{i>r}\frac1{\lambda_i}\right)^{-1}
$$
on the remainder. In plain terms the quantity to average is uncertainty. Among diagonal writes the answer also holds for one new observation of equal strength on a uniformly chosen precision eigenvector.

**Proof for $H=nI$.** Write $k_i=1/(\lambda_i+n)$, $c=1/(a+n)$, $s_i=n(1+n/\lambda_i)$. A feasible $\widetilde R$ is $cI-P$ where $0\preceq P\prec cI$ has rank at most $r$. Twice (1) in this basis is $\sum_i s_i\|(c-k_i)e_i-Pe_i\|^2$. If $k_i\ge c$ the best contribution is at $Pe_i=0$ by positivity. For the remaining columns, projecting onto the range of $P$ can save at most $s_i(c-k_i)^2$ times their squared projections there. Those squared projections are in $[0,1]$ and sum to at most $r$. The bound is attained by keeping the largest eligible savings exactly. For $\lambda_i>a$ these savings increase with $\lambda_i$, since they are proportional to $(\lambda_i-a)^2/[\lambda_i(\lambda_i+n)]$. Even giving the first $r$ columns for free, the least tail loss therefore bounds the optimum below.

The tail is a quadratic in $c$, minimized at $\sum s_i k_i/\sum s_i=1/(a+n)$ with the harmonic $a$ above. This permits keeping the first $r$ columns exactly, attaining the bound simultaneously for all $n$. Averaging the one-axis experiment gives the same optimum **among diagonal writes**. For commuting unequal pay weights and balanced $H$, multiply the savings by those weights and, for a fixed retained set, use the weighted harmonic mean on the rest whenever feasible. The optimal retained set need not be the loudest.

**Online form.** Before compression, $A=a_0 I+N^TN$, $N$ consists of the previous $B$ with the new row appended. If rank exceeds $r$, write $w_1\ge\cdots\ge w_r\ge\delta$ for the positive eigenvalues of $NN^T$ and $k=M-r$. The unrepresented eigenvalues are $a_0+\delta$ and $k-1$ copies of $a_0$. Hence
$$
 a\gets a_0+\Delta,\quad \Delta=\frac{a_0\delta}{k a_0+(k-1)\delta},
 \qquad B_i\gets \sqrt{w_i-\Delta}\,u_i^T
$$
for the right singular vectors $u_i$ retained. If rank already fits, do nothing. Use the pre-compression linear solve to update $m$, as in 337. The small row Gram and right singular vectors take $O(rM)$ space for $r\ge1$. With $k=1$, $\Delta=\delta$ and this is the **exact full fit on every record**. No restriction on future design or distribution is then necessary for algebraic equality. Adding $\delta/M$ to the scalar without subtracting it on the retained axes can err even then. This derivation is for (1) in the stated law. Neither the Gaussian random rows of the lead's run nor an unknown controlled body are asserted to satisfy $H=nI$ at every use.

## Repeated uses and a lifetime bound

After many compressions the internal matrix need not be the inverse error covariance. Do not add (1) across drops. Here is a comparison to full evidence that still applies. Write $A_t^*$ for the exact precision, $A_t$ for the compressed one, $K_t=A_{t-1}^{-1}x_t/(1+x_t^TA_{t-1}^{-1}x_t)$ and use a star on the full gain and mean. Index $t$ after the row, both initial means zero and precisions $I$. With $d_t=m_t-m_t^*$ and full innovation $\nu_t=y_t-x_t^Tm_{t-1}^*$, simple subtraction gives
$$
 A_t^* d_t=A_{t-1}^*d_{t-1}+q_t(\nu_t-x_t^Td_{t-1}),\qquad
 q_t=(A_{t-1}^*-A_{t-1})K_t .
 \tag{2}
$$
Indeed $(A_{t-1}+x_tx_t^T)K_t=x_t$. Equivalently, writing $J_i=A_i-A_{i-1}-x_ix_i^T$ for each signed precision change due to compression,
$A_t^*d_t=\sum_{i\le t} J_i(m_i-m_t)$.
The price involves **how the mean moved after the drop**. The precise excess conditional expected pay loss is $d_t^TW_td_t/2$ for a common squared use after row $t$, given the current full record and a correct posterior. This is not an off-policy comparison if the two readers generate different records.

**A sufficient bound with an explicit closeness condition.** For supplied Gaussian rows, assume $\|x_t\|\le L$, $A_t^*\succeq\lambda(t+1)I$, and $\|q_t\|\le Q$ where $2QL<\lambda$. These are comparison conditions, not algorithm inputs. For example a sufficient test for the last bound is $\|(A_{t-1}^*-A_{t-1})A_{t-1}^{-1}\|\le Q/L$. Define $u_t=(\mathbb E\|d_t\|^2)^{1/2}$. The innovation term in (2) sums in mean square by conditional centering, and each innovation variance is at most $1+L^2$. The remaining sum obeys the triangle inequality. Thus
$$
 \lambda(t+1)u_t\le Q\sqrt{t(1+L^2)}+QL\sum_{j<t}u_j,
 \qquad
 u_t\le\frac{Q\sqrt{1+L^2}}{(\lambda-2QL)\sqrt{t+1}}.
$$
Induct using $\sum_{j<t}(j+1)^{-1/2}\le2\sqrt t$. For $0\preceq W_t\preceq I$ this bounds lifetime excess by $Q^2(1+L^2)(1+\log T)/(2(\lambda-2QL)^2)$ on $T$ uses. This checks a candidate sketch on a given design. The harmonic write does not guarantee the closeness hypothesis. At $M=r+1$ it gives $Q=0$ automatically. The next cases show why there cannot be a uniform logarithmic bound.

### Where the scalar background never recovers

Take independent unit normal coordinates with unit observation noise. Each row measures one axis of the hidden vector, and $e_i$ denotes a coordinate vector. Use independent squared-pay evaluations of the indicated coordinate throughout, so a rarely measured direction can matter often. All means start at zero. Along such scalar observations the error propagates as $e^+=(1-\eta)e+\eta\epsilon$ for a row of unit strength, where $\eta=1/(1+\text{precision before row})$. If the sum of these gains on the paid coordinate is finite, the initial uncertainty survives with positive weight, since all gains are below one and the product of $1-\eta$ stays positive. Independent subsequent noise cannot cancel that variance. Full evidence has variance tending to zero as soon as the number of those rows tends to infinity.

* **337, $M=2,r=1$.** First row $2e_1$, thereafter unit $e_1$ on turns $2^j$ for $j\ge1$, $e_2$ otherwise. The slot never lets go of 1. Every reading on 2 adds $1/2$ to the scalar certainty, also on 1. At return $j$ the gain on 1 is $O(2^{-j})$. Thus the squared-pay price on 1 stays positive, a linear excess over full evidence. This is minimal with one slot. The harmonic write is exact. Even $r=0$ fails on two coordinates by the same argument, while one coordinate with zero slots is exact.
* **337 with positive fixed frequencies.** After the same first row repeat $k$ unit readings of 2 then one of 1. The gain on 1 at cycle $n$ is $1/[(1+k/2)n+O(1)]$. Squaring the product gives order $n^{-4/(k+2)}$ by taking logarithms. For $k>2$ the cumulative excess is at least of order $T^{1-4/(k+2)}$ even scoring only visits to 1. The full fit loses $O(\log T)$. This case converges, but slowly.
* **Harmonic, $M=3,r=1$.** Each cycle measures $2e_1$ then $e_2$, and also $e_3$ only in cycles $2^j$. Each off-axis row adds $a/(2a+1)\in[1/3,1/2)$ to the scalar and subtracts the same amount from the retained surplus. Direction 1 stays retained, gaining four units per cycle. Direction 3 returns infinitely often but the sum of its gains is finite, again giving linear excess on repeated uses of 3. This is minimal in dimension for one slot under the harmonic rule. No turning of axes is needed.

The powers of two specify counterexample data, not a sampling scheme for the learner. All three examples are for the scalar-background restriction. For a known orthogonal coordinate system the **exact** $M$ diagonal counts fit the allowed extra storage and cure them. An individual discarded direction $u$ of strength $\delta$ then contributes $\delta u_i^2$ on each diagonal. If directions mix, saving this diagonal alone loses the cross terms. Replacing an arbitrary rank-one matrix by a scalar is not imposed by the memory budget.

**Rival before controlled one-turn calculation.** Even with full precision, I expect two states to admit an exactly absorbing wrong set of greedy reads under least squares on realized potential differences. I also want a stronger case where a predictable one-turn equation on the same record *does* identify both the paid slope and the relative value. The distinction is whether a predictable designation of the rows has full rank.

## When the act is the read and relative value is learnt

**A controlled failure even with exact full precision.** Two states $s=\pm1$. The effort is $a=s+z$, $0\le z\le1$. The next sign $s'$ has mean $z/5$ with fresh draws. Pay is deterministic at the current state and act:
$$
 r=sa-a^2/2+8(s-z/5)=1/2-z^2/2+8(s-z/5).
$$
The relative value is $h(s)=8s$, and average optimal pay is $1/2$ with $z=0$. There is no additional hidden store. The conditional equation is
$$
 y=r-sa+a^2/2=b a+H(s-\mathbb E[s'\mid s,z]),\qquad (b,H)=(0,8).
$$
The read maximizes $(s+\hat b)a-a^2/2$, so $z$ is $\hat b$ clipped to $[0,1]$. This is a linear fit to the conditional optimality equation with a known part $sa-a^2/2$. It does not impose the nonlinear maximization constraint again in estimating the coefficients.

Suppose the reader is at $z=1$. Then the signs are independent with mean $1/5$ in stationarity. Regressing $y$ on the **realized** row $x=(s+1,s-s')$ gives
$$
 \mathbb E xx^T=\frac1{25}\begin{pmatrix}60&24\\24&48\end{pmatrix},
 \qquad \mathbb E xy=\frac1{25}\binom{192}{192}.
$$
The unique fit is $(2,3)$, confirming exactly that same clipped act. At the true coefficients the residual $8(s'-1/5)$ is fresh conditional on the past, yet its product with $s-s'$ has expectation $-8(24/25)$. The regressor error is present even at the right $h$. If $H=8$ were known and held fixed, fitting only $b$ would be consistent here since its regressor is predictable. The wrong act comes from fitting both jointly.

This can be a true online trap, not merely a population fixed point. Start the ordinary fit at $(2,3)$ with finite precision $cI$. On the constant-$z=1$ law, put $G_t=\sum xx^T$, $b_t=\sum xy$. By the strong law on the odd and even transition pairs, $G_t/t$ tends to the positive definite matrix above and $[b_t-G_t(2,3)^T]/t\to0$ almost surely. Thus
$$
 \sup_t \|(cI+G_t)^{-1}[b_t-G_t(2,3)^T]\|\to0
$$
almost surely as $c\to\infty$. Indeed the tail is uniformly small even without the ridge, and each fixed initial segment shrinks to zero. For some finite $c$ the supremum is below $1/2$ with positive probability, as close to one as desired by increasing $c$. On that event induction gives the very same trajectory for the live greedy reader. This is a coupling proof, not an alternative course generated by the algorithm. By telescoping in expectation the excess loss against the optimal policy is $\sum\mathbb E z^2/2$ up to one bounded endpoint. Hence linear loss, despite full-rank rows. Since $M=2,r=1$, the harmonic write implements this very fit exactly.

**The same record can teach the right pair.** Multiply the miss by the predictable pair $(1,s)$ instead. At $z=1$ the two columns of the resulting mean equation are $(6/5,6/5)^T$ and $(0,24/25)^T$. They identify $(0,8)$ uniquely from the lived rows. This does not require the learner to know the transition law. The use of a predictable instrument removes the bias in this example. In general the instrumented system is nonsymmetric and is not the positive precision sum of 337. Compressing that sum more accurately cannot fix this failure. Deterministic landings with honest linear rows have no such regressor noise, though they still require coverage.

**Rival before relaxing balanced future rows.** I predict the same harmonic tail, conditional on the retained axes, is optimal for arbitrary intervening evidence if the law of future inputs and uses is invariant under rotations of just the omitted space. The reason to test is that risk at a fixed gain is affine in the true covariance before subtracting the optimum.

### More useful than balanced rows, symmetry of what comes later

The prediction holds even if **no individual future Gram is balanced**. Fix the axes retained at this cut. Let $Q$ run over signed permutations of an orthonormal basis of the omitted space, acting as the identity on the retained space. Suppose the law of $(X,W)$ at a use is invariant under $(XQ^T,QWQ^T)$. It suffices to take this symmetry separately at each use. The reader may choose any precision on the retained space and a scalar on the rest. For this choice the gain $K=(\widetilde A+X^TX)^{-1}X^T$ transforms to $QK$. Before subtracting the full-fit loss the conditional risk is half the trace against $W$ of
$$
  (I-KX)C(I-KX)^T+KK^T,\qquad C=A^{-1}.
$$
It is affine in $C$. Its expectation is the same with $C$ replaced by $Q^TCQ$ for every such $Q$, so it is the same with their average. The average preserves the retained block, erases cross terms and gives the tail its **mean variance**. The resulting ordinary Kalman gain minimizes risk for that averaged covariance for every $X$ simultaneously, by completing the square. This proves the harmonic prescription for the specified retained space and any number of later uses with that symmetry, including one spherical future row. It does not prove the choice of retained space for an arbitrary design. If all future queries distinguish one particular tail direction, symmetry is precisely what is missing.

[KeptCertainty.lean](KeptCertainty.lean) checks the exact scalar excess for a weighted balanced tail, the harmonic step and its one-tail limit, the component identity behind (2), and both population fits by enumerating the four state pairs. The matrix, symmetry, stochastic convergence and lifetime arguments are by hand.

## 340, rival predictions before the calculation

* I expect the invariant space generated by pay to be sufficient for every delayed component, but too big for the undivided value. With a fixed space of exact landing queries, I predict that identifiability turns on whether the value itself lies in that space. I will distinguish the price of learning that direction online from its size once known.
* I expect an exact, continuous one-pass learner to require quadratic memory for some streams even if the final pay generates a space of dimension two or three. An unknown input to a large previously observed map can arrive last. I will check whether the lower example is a legitimate single course.
* I predict that shared certainty cannot rescue a greedy actor from two factorized fits that agree on its action graph. Even if the value on that graph is known exactly, slope error may persist. The meaningful coverage condition should involve residual variation of acts after their dependence on state is removed.
* For isotropic additive drift of the parameter itself I predict variance addition and harmonic projection commute exactly for fixed retained axes. I doubt that an unknown drift scale follows from posterior certainty alone.

**Rival before the price proof.** I expect a finite-bit lower bound on a typical single course, not just exactness for exceptional real-valued histories. Use an unknown sign matrix upstream, an unknown paid row index downstream, and a weak mean connection to payment. The squared value on the upstream block should stay order one while that index is hidden. I expect order $M^2$ bits before the index appears even though the closed space has dimension three. I will separate this population value question from exact reproduction of a fitted ridge read.

## How many landing answers determine one worth?

Write $L=P^T$, so $L v$ gives the coefficients of the conditional mean of the world answer $v^Ts'$. Suppose $q$ is known and the memory has the exact action of $L$ on a specified subspace $U$. Assume $I-L$ invertible, e.g. a strictly stable body.

**The proposed closure is sufficient, but too big for one worth.** The value $h=(I-L)^{-1}q$ is determined among stable linear completions (assume the true body strictly stable) if and only if $h\in U$. Sufficiency follows by solving the known linear map $(I-L)|_U$ against $q$. For necessity, if $h$ lies outside, take $z$ orthogonal to $U$ with $z^Th\ne0$. Arbitrarily small nonzero rank-one changes $w z^T$ to $L$ leave its action on $U$ unchanged but alter the equation at $h$. Stability is open. This is an identifiability statement about a fixed retained space. A space selected using additional facts may itself encode information.

The span of $q,Lq,L^2q,\ldots$ is instead the smallest invariant space containing $q$. It is needed to keep **all** separate delays by this kind of closed recursion. It can have dimension $M$ even though one supplied direction parallel to $h$ suffices for the sum. A shift along $M$ coordinates with $q=e_1$ gives every basis vector. In two coordinates, $Le_1=e_2$, $Le_2=0$ gives $h=e_1+e_2$, and retaining just the landing along this sum suffices. Knowing the direction is a large gift. It contains almost the whole answer.

There is a useful middle case. If a feature space $U$ containing $q$ really is given and closed under $L$, only the regressions on those projected landing facts and the payment are needed. Orthogonal nuisance landing coordinates need never be estimated. This requires $O(M\dim U)$ coefficients besides the shared certainty. Truncating on guessed closure can be checked after the fact by $(I-L)(\hat h-h)=\hat h-q-L\hat h$. Controlling the true error from this residual requires control of the inverse, which can be very large.

### Exact reproduction of 340's read in one pass

Here is a lower bound for exact emulation even when the final fitted operator needs only three delays. Use blocks of size $n,n,1$ called input, middle and pay. The known pay is the final coordinate. Start with zero and concatenate the observed state segments
$$
 (e_i,0,0),\ (0,A e_i,0),\ 0,\qquad i=1,\ldots,n,
$$
for an arbitrary orthogonal matrix $A$. Then the next three states are $(0,e_j,0),(0,0,1),0$, where only the suffix specifies $j$. These are consecutive transitions, including all links through zero. The identity-ridge input Gram is block diagonal with blocks $2I, 2I+e_je_j^T,2$. The only nonzero fitted blocks are input to middle $A/2$ and middle to pay $e_j^T/3$. The fitted reward coefficient is $1/2$ on pay if also regressed. Thus $\hat h$ on input is $A^Te_j/12$ (twice this if pay is supplied exactly). All prefixes end at zero with the same input Gram. A state supporting every suffix must distinguish all $A$. In a local chart of the orthogonal group the dimension is $n(n-1)/2$ (for example, the Cayley transform of small skew matrices). By invariance of domain a continuous state of fewer reals cannot implement this. These are algebraic records for the ridge fit. They can be supported by a common centered observation law for any finite collection of matrices, or reached by continuity from a full-support density for a continuous implementation. This is not a typical-error bound.

### Even approximate learning may cost quadratically many bits

**One actual life.** There are $M=3n+1$ observations per state grouped into $(u,v,w,z)$ of lengths $n,n,1,n$, $n\ge2$. Draw a fixed matrix $A$ of independent fair signs and an independent uniform row index $J$. Pay is $w$. Conditional means for the next row are
$$
    (0,Au, v_J/\sqrt n,0).
$$
Thus $P^3=0$ and the pay-generated space has dimension **three**. It follows directly that
$$
    h^Ts=w+v_J/\sqrt n+u^TA^Te_J/\sqrt n .
$$
The body is stable in mean but can amplify some directions. No normality or uniform operator-norm bound is assumed.

Start at $(e_1,0,0,0)$. Each time $u=\pm e_i$ with $i<n$, the next input is $\pm e_{i+1}$ with a fresh fair sign. After $e_n$ in either sign it is zero. Set $v'=Au$ exactly. For $v$ a sign vector, $w'$ is a fresh sign of mean $v_J/\sqrt n$, otherwise $w'=v_J/\sqrt n$. After the last column has passed through $v$ the state has $u=v=0$ and $|w|=1$. On this transition draw $u'=R$, an independent vector of fair signs, and $z'=\pm e_J$ with a fresh fair sign. All unspecified $u',z'$ are zero. These rules define a homogeneous Markov body with the displayed conditional means. The last cue is given by the body, not elicited by a learner. At this use $v=w=0$, and the wanted answer is the scalar $R^TA^Te_J/\sqrt n$. The entire earlier record decodes $A$ exactly, so a full-memory read has zero error. In the prefix the signs of the $n$ input coordinates are known and each observed middle vector gives one full column. The final cue supplies $J$ only after all columns have passed.

**Price.** For any learner storing $B$ bits just before that cue, the mean squared error at the use is at least
$$
 1-\sqrt{4e\,(B+n/2)\log 2\,/n^2}.
 \tag{3}
$$
Thus $o(n^2)$ bits lose asymptotically the entire unit of squared value there. The gap in half-square scoring is half that amount. This is a single later read, not a linear lifetime pay floor for general control.

**Proof by hand.** Compare the prefix with a reference probability law under which the $n$ noisy signs are fair and independent. This is a change of measure on the same record space. The likelihood ratio $D$ of the actual law is a product of factors $1+w'v_J/\sqrt n$ and $\mathbb E_0 D^2=(1+1/n)^n\le e$ by conditioning on the signs of the inputs, $A$ and $J$. Under the reference law the memory $b$ has no dependence on $J$ even given $A$. Condition on any independent learner seed.

For each possible $b,j$ let $d_{bj}$ be a unit vector along the actual conditional mean of $A^Te_j/\sqrt n$ given $b,J=j$, arbitrary at zero. These decoding directions are fixed once the law and the learner are given. Set $Z_{bj}=d_{bj}^TA^Te_j/\sqrt n$. For a fixed $b,j$, $\mathbb E_0\exp(n Z_{bj}^2/4)\le\sqrt2$. Indeed integrate $\exp(G\sqrt{n/2}Z_{bj})$ over a standard normal $G$, use $\cosh t\le\exp(t^2/2)$ on each independent sign, and integrate $\exp(G^2/4)$. For fixed $b$ the rows are independent. Summing the resulting exponential bound over all $2^B$ codes and using Jensen gives
$$
 \mathbb E_0 Z_{bJ}^2\le n^{-1}\mathbb E_0\max_b\sum_j Z_{bj}^2
 \le 4(B+n/2)\log 2/n^2 .
$$
Under the actual law $\mathbb E Z_{bJ}^2\le(\mathbb E_0 D^2\,\mathbb E_0 Z_{bJ}^4)^{1/2}$, and $|Z|\le1$. The explained variance of the final answer is the mean squared norm of the conditional row mean since $R$ is fresh with covariance identity. By Jensen it is at most $\mathbb E Z_{bJ}^2$, proving (3). The construction makes the difficult part *learning which landing* will matter. It does not require the reader to reproduce any particular matrix estimate.

**Rival before the actor calculation.** One state sign and one action should suffice for a stuck greedy read with exact on-course values. In the other direction, natural estimation errors of size $1/\sqrt t$ in a greedy coefficient might still supply logarithmically many units of evidence, despite predictable feedback. I will check this regime without pretending the design is exogenous.

**Scaling check.** The prefix is unchanged in information if its middle coordinates are divided by $\sqrt n$. The two mean links are then $A/\sqrt n$ and $e_J^T$, and the same proof applies. The first operator has bounded norm with high probability. For fixed unit vectors $a,b$, the sign moment bound gives $\Pr(|a^T A b|>4\sqrt n)\le 2e^{-8n}$. A $1/4$-net of each unit sphere with at most $9^n$ points exists by disjoint-ball volume comparison. Approximating both vectors on these nets bounds $\|A/\sqrt n\|$ by 8 except on a set of probability at most $2\cdot81^n e^{-8n}$. The construction does use a late cue and a nonstationary distribution of inputs. It does not imply the same cost on a stationary Gaussian body.

## Acts equal to the read

**Facts can be right everywhere the actor goes and still give a wrong slope.** One sign $s=\pm1$, one action $a\in[-1,1]$, pay $s-a^2/2$, next sign of mean $b a$ with $0<|b|<1$. The two predictable regressions have the same input $(s,a)$ and outputs $r+a^2/2$ and $s'$. The true relative value is $s$, since with it the act-dependent term in the average-pay equation is $b a-a^2/2$. Thus the best act is $b$, with average pay $b^2/2$.

Start with a diagonal precision and zero action coefficients. At $a=0$ both facts leave the action column unchanged. Even with the exact state coefficient of value, the greedy act is zero forever. The on-course facts can be known exactly. The two signs of $b$ give the identical whole course law. This costs $Tb^2/2$ up to a bounded endpoint against knowing $b$, even for the full fit. This example has a real landing effect. For unknown immediate pay alone even a single state with pay $b a-a^2/2$ suffices.

**Which act information survives state fitting?** With state rows $S$ and one action column $a$, the extra squared signal per unit action coefficient is $D=\min_k\|a-Sk\|^2=\|(I-SS^+)a\|^2$ by projection, for every response. Constant feedback $a=Sk$ has zero such evidence even if raw act variance is large. The restriction of both maps to those inputs may identify the current policy's value while leaving the act derivative open.

**Natural movement can suffice even under feedback.** For one state sign let $a_t=s_t k_t$ with $k_t$ any bounded predictable read. Multiply each output by $s_t$. Its mean is $p+b k_t$ with conditional mean-zero residual $\xi_t$ of bounded conditional variance. Let $k$ be a fixed limiting coefficient, $d_t=k_t-k$, $V_n=\sum_{t\le n}d_t^2$, $D_n=V_n-n\bar d_n^2$. On $D_n>0$ the full least-squares slope error is
$$
 \hat b_n-b=\frac{\sum d_t\xi_t-\bar d_n\sum\xi_t}{D_n}.
$$
Do not condition on the final design. Suppose $V_n=O_P(f_n)$ and $f_n/D_n=O_P(1)$ at a deterministic scale $f_n\to\infty$. The first numerator is $O_P(\sqrt{f_n})$ by stopping the predictable sum before its accumulated squared weights exceed $C f_n$, applying the second-moment bound there and taking $C$ large. The second is of that order by $n\bar d_n^2\le V_n$ and the martingale variance bound. Thus slope error is $O_P(f_n^{-1/2})$ for both regressions, also with fixed prior precision by the same normal equations.

In particular deviations bounded by a constant times $1/\sqrt t$ with $V_n$ of order $\log n$ have $n\bar d_n^2=O(1)$ and suffice for consistency at a guaranteed $1/\sqrt{\log n}$ scale. This is a condition on what happened. Conversely the distinction between $(p,b)$ and $(p-k\delta,b+\delta)$ in the Gaussian experiment has relative entropy $\delta^2\mathbb E V_n/(2\sigma^2)$ for noise variance $\sigma^2$, by multiplying conditional likelihoods under the same actor. Uniformly bounded **expected** energy therefore precludes uniform consistency across nearby alternatives. For sign outputs the same upper order holds if the probabilities stay away from 0 and 1. A compressed fit must additionally keep the evidence.

## Losing certainty to change and to a missing direction

Assume a random walk in the unknown coefficients, independent increments of covariance $d I$ in prior coordinates, independent measurement errors. For multiple outputs one common certainty requires the same row covariance after normalizing response units. Gaussian increments give exact prediction of a Gaussian belief. In the linear second-moment argument only their covariance is needed. Prediction adds $dI$ to covariance and leaves the mean alone. For a retained precision $aI+B^TB$ with orthogonal surplus rows of energies $w_i$, the exact new scalar and energies are
$$
 a'=\frac{a}{1+da},\qquad
 w_i'=\frac{w_i}{(1+da)(1+d(a+w_i))}.
$$
Apply the next innovation as usual. The preceding harmonic projection replaces the tail variances by their mean, an operation commuting exactly with addition of $d$ to every variance. Ordering of the directions is unchanged. Thus the combined write is **add the drift variance to each retained variance and to the mean omitted variance**. This preserves the one-drop optimality under the same symmetry as before. It is exact for prediction of the represented belief. Past compressions may of course have made that belief wrong. General anisotropic drift need not preserve the axes or commute with this projection.

This is not a source of a free drift scale. Even from a perfectly known current coefficient, constant and walking bodies agreeing to date require different next gains. With scalar direct measurements $y_t=\theta_t+\epsilon_t$, noise variance $r$, the next optimal gain from a known coefficient is $d/(d+r)$. Applying gain $g$ instead loses $(d+r)(g-d/(d+r))^2/2$ under half-square scoring. If independent increments and noise are identically distributed through time and centered, the record *does* supply the two scales in the long run:
$$
 \mathbb E (y_t-y_{t-1})^2=d+2r,\qquad
 \mathbb E[(y_t-y_{t-1})(y_{t-1}-y_{t-2})]=-r.
$$
Two running sums and the previous difference suffice. Consistency follows by grouping the finitely dependent products into independent subsequences. This uses repeated measurements of the same quantity. With arbitrary unmeasured directions the record says nothing of independent drift confined there. Changing policy can also change the design without any physical drift.

Even a tiny genuine drift changes the sparse-axis failure in 337: after $k$ prediction steps without an observation in a decoupled direction its uncompressed predicted variance has grown by $kd$, so the next direct observation regains influence. This is a consequence of the drift law, not a justification for installing a positive drift in a stationary body.

[LandingFacts.lean](LandingFacts.lean) checks the finite exponential code-selection inequality and second-moment transfer behind (3), the one-sign likelihood multiplier, the centered-action sum of squares, drift in precision coordinates, commutation with tail averaging and the scalar drift price. The body construction, reduction to directional alignment, dimension lower bound, identification and asymptotic arguments are by hand.

## 341, rivals before calculation

* I predict that a scalar input fed back from previous misses, even selected adversarially from them, permits one-pass separation of process variance and observation variance when it stays bounded above and away from zero. Ordinary conditional-on-design calculations need not be valid. I expect a logarithmic total price for matching the known-variance read at positive drift, and trouble at zero drift.
* For the full vector, I expect that the right object is the law of the next innovation conditional on the past. At the true scales the score should be a martingale even under feedback. I do not expect likelihood alone to justify a finite summary of the exact joint posterior, or a calibrated score after certainty compression. I will seek a route with a finite summary and an explicit price.
* Sign symmetry of a prior alone does not force every possible reader to issue the fixed point. I expect a pathwise result for deterministic equivariant readers under reflection-invariant zero-act histories, with no assumption on the numerical value of uncertainty. Symmetry in distribution is weaker.

**Rival before the vector calculation.** There might be an exact balance from movement of squared parameter error. For the write that makes the latest scalar miss exactly zero, I expect boundary terms involving squared error and a linear combination of the two variances. The key test is whether a second independent condition comes from the *same* projection, without a supplied gain or a second copy of the body.

**Sharper rival before checking the cross term.** Differentiate that balance in a hypothetical multiplier of the projection, at the unique write of minimum Euclidean movement that meets the row. The direct derivative of the squared-error decrease should vanish. I predict one tangent vector driven by the same misses then isolates just the observation variance. No multiplier needs to be chosen or perturbed in the method.

**Rival for the price.** I expect mean squared scale errors of order $1/t$ under coverage, also when rows react to previous noise. Under positive fixed drift I predict logarithmic excess for tracking the correct scalar filter, and for a vector filter under a suitable stability condition. At zero drift I predict a direct plug-in of a positive-part drift will confound the sampling fluctuation with a real walk. For uneven directions the scalar balance should return the trace per coordinate even under feedback, not a direction-specific law.

**Rival for uneven drift.** Replacing the scalar tangent input $z$ by $H z$ should recover the drift projected against any prescribed symmetric matrix $H$ with one more vector. I predict the unobserved term from differentiating in that direction cancels against the change in the $H$-weighted error. If true this avoids equating measured drift in a loud unused subspace with the drift on paid directions.

**Cross-check before simplifying the noise term.** Could observation noise disappear from the drift estimate pathwise at zero drift, leaving only an endpoint? I expect the scalar case to falsify that stronger claim because products of adjacent noisy differences still have nonzero long-run variance.

## Separating drift and measurement noise from the reader's own misses

**Result by hand.** Two extra vectors, four totals and one pass suffice under the coverage and noise assumptions below. The equations work for arbitrary predictable inputs, including feedback of all previous pay and previous scale estimates. The main mean can be the actual harmonically compressed read. It need not be close to right. There is no length, forgetting factor, variance ratio or step to choose in these equations.

Use $y_t=x_t^T\theta_t+\epsilon_t$, then $\theta_{t+1}=\theta_t+\eta_t$. The row $x_t$ is known before the two new shocks. Given the past and the row, the first shock is centered with variance $r$. Given those and $\epsilon_t$, the second is centered with covariance $D$. For 341, $D=dI_M$. Here $r$ denotes measurement variance, not the number of slots. An observed landing may serve as the label. It cannot also be treated as a predictable regressor by assumption.

Write $z=x/\|x\|$, $u=1/\|x\|$, current mean $m$, its miss $l=y-x^Tm$. Start $c=v=0$, $m$ the prior mean. On each nonzero row use the old vectors on the right:
$$
 \delta=u l-z^Tc,\qquad
 S\gets S+\delta^2,\quad J\gets J+\delta z^Tv,\quad U\gets U+u^2,\quad n\gets n+1,
$$
$$
 v\gets v+z(\delta-z^Tv),\qquad c\gets c+z\delta-(m_{\rm new}-m).
$$
The two raw estimates are
$$
                 \hat r=-J/U,\qquad \hat d=(S+2J)/(Mn).
$$
For nonnegative variances take $\hat r$ projected onto $[0,S/(2U)]$, then $\hat d=(S-2U\hat r)/(Mn)$. This preserves the total balance exactly. On a zero input take $z=u=\delta=0$, count the elapsed step in $n$ and transport the offset with any mean change. The balances then ignore this measurement. If $U=0$ they give no ratio for $r$, although zero-input labels are pure measurement noise. This is a method-of-moments belief, not an exact finite Bayesian posterior over variances. At finite age the estimates can hit a boundary. A zero-noise measurement with zero predicted variance is uninformative within the fitted law if consistent, and exposes model error otherwise.

**What the write means.** $w=m+c$ is the projection of the previous such point onto the present observed equation, $w^+=w+z\delta$. This is the minimum Euclidean displacement meeting the row. It is used for accounting. The paid mean still takes the belief's own gain. The second vector is the derivative of this projection recursion with respect to a hypothetical multiplier of the displacement, evaluated at one with the external record fixed. No multiplier is run or fitted. Equivalently, its update is the same projection with label $\delta$. The tangent makes two different scale equations from the same movement. It is precisely the dependence of today's miss on previous corrections that separates drift from noise. The offset subtracts any intervening change of the paid read, including a change due to compression.

**Connection to the main write.** With prior covariance $C$ the gain is $Cx/(r+x^TCx)$ and drift adds $dI$ to the updated covariance before the next row. In precision coordinates use $xx^T/r$ for the new information at positive $r$. Keeping the absolute precision avoids retroactively rescaling old evidence when the noise estimate changes. The harmonic projection and drift addition above still commute. Use previous scale estimates in the gain when predictability is required. No exact assertion about a prior at birth follows from the balances. They use the miss and the actual displacement but no additional copy of the body's facts.

### Why feedback does not bias the balances

Let $e=w-\theta$, $p=z^Te$, $b=z^Tv$. Then $\delta=u\epsilon-p$ and $e^+=e+z\delta-\eta$. Conditioning just before the measurement gives
$$
 \mathbb E[\Delta\|e\|^2+\delta^2]=2u^2r+\operatorname{tr}D,\qquad
 \mathbb E[\Delta(e^Tv)-\delta b]=u^2r.
$$
Here $\Delta$ means new minus old and the expectations are conditional. The endpoint terms are real. Even with no boundary bias in the numerator one must not take an expectation through the random denominator $U$. The proof below controls the actual ratios.

**Uneven drift.** For a specified symmetric $H$, use $v_H^+=v_H-z(z^Tv_H)+Hz\delta$ and $B_H=e^THe-2e^Tv_H$. Direct expansion gives
$$
 \begin{split}
 \Delta B_H+\delta^2 z^THz+2\delta z^Tv_H
  ={}&2u\epsilon z^Tv_H+\eta^TH\eta\\
    &+2\eta^T[v_H^+-H(e+z\delta)].
 \end{split}
$$
Its conditional mean is $\operatorname{tr}(HD)$. Thus one extra vector per wanted quadratic form suffices. $H=I$ uses the same $v$ as the noise estimate. For a given orthogonal paid subspace use its projector and divide by its dimension. A drift of $Md/p$ in $p$ paid directions and zero elsewhere has the same trace as isotropic drift $d$, but its paid estimate differs by $M/p$. This is a way of measuring that difference if the subspace is available. An arbitrary changing $H$ does not telescope without additional terms. Estimating a general dense covariance is a different storage problem.

### Precision of the two estimates

Sufficient assumptions for the raw and nonnegative estimates to have mean squared error $O(1/n)$ are as follows. Assume initial errors and both shocks have bounded fourth moments, uniformly conditionally for the shocks. For predictable feedback rows require norms bounded above and away from zero and some fixed $L,\kappa>0$ such that every $L$ consecutive normalized rows obey $\sum zz^T\succeq\kappa I$. These numbers enter the proof only. Actual identifiability may require much less.

To see the stability, put $P_t=I-z_tz_t^T$. Along an unforced product $b_{j+1}=P_j b_j$ each squared norm decrease is $d_j=(z_j^Tb_j)^2$, also the squared displacement. The coverage argument used for paid evidence gives
$$
 \kappa\|b_t\|^2\le\sum_{j=t}^{t+L-1}(z_j^Tb_t)^2
 \le [2+L(L-1)]\sum_{j=t}^{t+L-1} d_j.
$$
Thus the product contracts uniformly per block, even if the directions depend on earlier noise. The forced recursion for $e$ has input $zu\epsilon-\eta$. Taking fourth-moment norms and summing the geometric bound gives a uniform fourth moment for $e$, then for $\delta$ and $v_H$. Each centered balance is a martingale difference with bounded second moment. The variance of its sum is $O(n)$ and the boundary difference has bounded second moment. Divide by $n$ or by $U$, which here is at least a fixed positive multiple of $n$. The nonnegative projection also works: the raw drift and noise sum to the observed $S$ with positive weights, so clipping either negative value forces the other toward its true value or past it by at most the weighted original error. Equivalently each projected value is the nearest point to the raw value in its allowed interval and the opposite raw error bounds any interval violation by the truth.

For **341's unbounded Gaussian rows** there is a second sufficient condition. Just before drawing the next input, conditional even on the hidden past, let $\mathbb E zz^T\succeq\kappa I$ and let both $\|x\|$ and $u$ have uniformly bounded eighth moments, with analogous eighth moments on the shocks and initial error. For $2\le p\le8$ and any past vector $b$, $\mathbb E\|P_tb\|^p\le(1-\kappa)\|b\|^p$ by the squared decrease and nonexpansion. The same recursion gives bounded eighth moments. Martingale sums of the centered balances now have fourth moment $O(n^2)$: expanding the fourth power conditionally kills the linear term, and Hölder bounds the increase by $C(1+\sqrt{\mathbb E M_{n-1}^4})$ for the partial sum $M_{n-1}$. Induction suffices. Also $(n/U)^4\le n^{-1}\sum\|x_t\|^8$ by convexity. Cauchy therefore controls the random denominator without conditioning on the design. A fixed nonsingular Gaussian law in dimension 20 satisfies the input conditions, because its density is bounded near zero and $20>8$. This proves a scale-estimation rate for that law. It is not a measured return for 341.

**What is not identified.** If only a proper subspace is visited, drift confined to its orthogonal complement can be arbitrary for independent components. With $x=0$ only measurement noise is seen. Even perfect normalized coverage need not save the noise estimate if the input norm grows without bound. In one dimension with $x_t=2^t$ and positive independent Gaussian drift the normalized levels have summably small measurement noise. More directly, their successive differences have covariance $dI+rK$ apart from the start, with $K$ positive semidefinite and trace bounded independently of life from $\sum 4^{-t}<\infty$. Two nearby positive noise levels then have bounded relative entropy by diagonalizing the difference covariance (take the initial parameter to have independent variance $d$ as well). No uniform consistency follows there.

Contemporaneous dependence also matters. The $H$-balance for drift still works with correlated shocks centered given the pre-measurement past, because $v_H^+-H(e+z\delta)=(I-zz^T)v_H-He$. The estimate of $r$ needs the missing cross moment to vanish. For $x=1$ and $\eta_t=c\epsilon_t$ the lag-one product estimates $(1-c)r$ instead. Deterministic regressors and fresh marginal errors alone do not prove the joint law.

**Rival before deriving the lower price.** I predict a matching logarithmic lower bound in excess prediction pay already with one scalar, direct observation and $r=1$ known. A fixed test of the posterior derivative can average to zero, so I will use the newest difference of measured levels as a multiplier. It is independent of the unknown scale as a function of the observed record.

**Rival for the zero boundary price.** The positive-part drift estimate should have excursions of order $t^{-1/2}$ even under a constant coefficient. On such excursions the gain should be at least order $t^{-1/4}$ for many turns. I predict at least order $\sqrt T$ excess over the stationary oracle from newly injected noise alone. This would be a limitation of the proposed projection, not a lower bound on all learners at zero.

### A price in pay, not just squared scale estimates

**Scalar tracking, positive drift and noise.** Use independent Gaussian shocks, known initial Gaussian law, scalar inputs predictable from the past record and $0<c_0\le |x_t|\le c_1$. Compare pre-measurement reads of $\theta_t$ on exactly that same life. The two estimated scales above attain order **at most $1+\log T$** total excess half-square loss against the filter knowing both true scales. Constants may depend on the body. No universal constant as $d\downarrow0$ is claimed. This is not a comparison between two controllers changing which rows arrive.

Here are details of the update and proof. Write $Y_t=y_t/x_t$, $R_t=r/x_t^2$. With prediction variance $P_t$, the full scalar update has level gain $K_t=P_t/(P_t+R_t)$, new mean $m_t=m_{t-1}+K_t(Y_t-m_{t-1})$, and $P_{t+1}=R_tK_t+d$. Run the same recursion with the past nonnegative estimates for the gain and the latest available drift for prediction, using an initial mean and variance from the birth law and a finite convex first update when the scales are absent. Use the previous mean if both estimated variances in a gain are zero. The theorem is insensitive to that initial convention. The scalar projection totals can also be read directly as differences of the $Y_t$ with correction for input magnitude.

For each fixed even $p$, the scale error has $L^p$ norm $O(t^{-1/2})$ by the balance proof with higher moments. To see the martingale step, the binomial expansion of an even moment of a partial sum has no term of degree one in the new difference after expectation. Hölder bounds the increment by $C_p(1+(\mathbb E|M_{t-1}|^p)^{1-2/p})$. Induct. For the variance map $F(P,R)=RP/(P+R)$, changing $R$ costs at most the change in $R$, including at zero. Comparing any $P'\ge0$ to the true $P_t\ge d$ at true $R_t$, the ratio of output error to input error is
$$
 \frac{R_t^2}{(P'+R_t)(P_t+R_t)}\le \rho=\frac{r/c_0^2}{d+r/c_0^2}<1.
$$
Thus prediction-variance error has the same $L^p$ rate by geometric summation. Gains do too, by smoothness near the true values and boundedness outside.

Let $b_t$ be the difference of updated means and $\nu_t=Y_t-m_{t-1}$ the oracle innovation. Then
$$
 b_t=(1-\widehat K_t)b_{t-1}+(\widehat K_t-K_t)\nu_t.
$$
The second term has $L^2$ norm $O(t^{-1/2})$ by conditional centering and bounded innovation variance, since the gain is predictable. Except on an event of probability $O(t^{-8})$ the first multiplier is at most $(1+\rho)/2$ by the sixteenth-moment bound. On the exceptional event, use the crude $\|b_{t-1}\|_4=O(t)$ obtained by summing fourth norms of innovations, since all gains are in $[0,1]$. Its exceptional contribution to the second norm is $O(t^{-1})$ by Hölder. Geometric summation gives $\mathbb E b_t^2=O(1/t)$. Conditional orthogonality gives exactly $\mathbb E b_t^2/2$ as the excess price for the next prediction.

**Matching lower bound already for direct observations.** Take $x_t=1$, $r=1$ known, $P_1=1$ and a smooth prior on $d\in[1,2]$ vanishing sufficiently fast at the ends, for example density proportional to $(d-1)^4(2-d)^4$. For any estimate $f_t$ of the oracle posterior mean $m_t(d)$ from observations through $t$, multiply the error by $Z=Y_t-Y_{t-1}$ and the score $S$ of the *complete* joint law including the prior and true increments with respect to $d$. Integration by parts at fixed data gives
$$
 \mathbb E[(f_t-m_t)ZS]=\mathbb E[Z\partial_d m_t].
$$
The score is used only to prove the lower bound. Given $d$, $Z$ has bounded fourth moment and the sum of independent centered Gaussian variance scores has fourth moment $O(t^2)$. The prior score has finite fourth moment. Thus $\mathbb E Z^2S^2=O(t)$.

At fixed $d$ write a prime for the derivative at fixed observations. $P_t=d+K_{t-1}$, $K_t'= (1+K_{t-1}')/(1+P_t)^2$ for $t\ge2$. The newest innovation is orthogonal to all previous data, $\mathbb E[Z\nu_t\mid d]=1+P_t$, and $\mathbb E[Z m'_{t-1}\mid d]=-K'_{t-1}$ since the previous measurement noise enters that derivative with coefficient $K'_{t-1}$. Hence
$$
 \mathbb E[Z m_t'\mid d]=K_t'(1+P_t)-(1-K_t)K'_{t-1}=1/(1+P_t)\ge1/4 .
$$
Cauchy gives integrated mean squared error at least $c/t$. This is one common prior over all ages, so the summed lower bound is logarithmic, including for the worst fixed $d$ for each lifetime. The comparison is to being told $d$, not to Bayes given the same prior.

**Break at zero drift.** The previous upper price is not uniform. For the stated positive-part plug-in, take direct scalar observations, $r>0$, $d=0$ and a positive initial prior variance. After the first two rows $\delta_t=\epsilon_t-\epsilon_{t-1}$ and $v_t=\epsilon_{t-1}-\epsilon_{t-2}$. By the directional balance $S_n+2J_n$ is a sum of $2\epsilon_t v_t$ plus an endpoint of bounded second moment and initial terms. The summands have variance $8r^2$, zero cross correlations by predictability, and are stationary two-dependent after initialization. The finite-dependence central limit theorem gives a nondegenerate centered normal limit after division by $\sqrt n$. Equivalently separate long blocks by two discarded terms, use independence and the fourth-moment bound on block sums, then let block lengths grow slower than $n$.

Consequently with probability bounded below, over the last $\lceil n^{1/4}\rceil$ steps the fitted drift is at least $c/\sqrt n$ and the fitted measurement noise lies between $r/2$ and $2r$. Indeed the sum starts this interval above $2c\sqrt n$ with positive limiting probability. Its changes are $o_P(\sqrt n)$ by the martingale maximal inequality and a union bound on the endpoints. Noise estimates are uniformly close on that interval by their squared error bound. On this event prediction variance reaches at least $c' n^{-1/4}$ by the end. Below that level the loss of variance to a measurement is at most $2(c')^2 n^{-1/2}/r$ while drift adds at least $c n^{-1/2}$. Choose $c'$ small enough for the level to be reached, then monotonicity of the variance map prevents recrossing. Thus the fitted gain at the next update is at least a constant times $n^{-1/4}$ with probability bounded below, while the oracle gain is $O(n^{-1})$. The fresh innovation term in the mean difference alone costs at least order $n^{-1/2}$ in expected squared error. Summed excess is at least order $\sqrt T$ for this method. This does not prove the same cost for every learner at the boundary.

## The sign trap and the exact assumptions

Let $J$ reflect the learner state, $R$ reflect acts, with the neutral act 0 the only fixed point of $R$. Include in the state every cue, weight, counter and random seed available to the reader. The following is pathwise for the rows in question.

1. Birth is fixed by $J$.
2. Whenever a fixed state issues 0, the next state under every possible neutral row is fixed by $J$.
3. The reader is deterministic and equivariant, $a_t(Jw)=R a_t(w)$.

Then **all acts are zero**, by induction. At a fixed state the issued act is fixed, hence zero, and the next state is fixed. In the unknown signed-effect example $\pm b$ the observed row law at zero is identical for both signs. The physical sign can be reversed while keeping every neutral observation the same. If the learner transforms those identical inputs equivariantly and starts with no distinction between the signs, the hypotheses hold. A symmetric distribution of internal seeds is not pointwise invariance of each realization. A pair of opposite outcomes can have a symmetric distribution with no mass at zero.

There is a second theorem that does not need an equivariant reader. On neutral histories let the expected immediate gain have a strict maximum at 0. Let the learnt continuation term at every other act be no larger than at 0. Require these two properties at birth **and preservation on every neutral row**. Any optimizer of their sum must stay at zero. An unvisited-action valuation that begins flat, remains unchanged where there are no samples, and never earns a relative advantage over the visited act has this property. Beginning at zero and updating from lived data alone does not imply it. Shared parameters can alter unvisited scores, relative scores can change when the neutral estimate falls, and the objective can itself imply a nonzero future term even for an untried act. The stronger claim without a preservation or equivariance hypothesis is unjustified.

**What has to give.** Under the first theorem at least one of the three numbered conditions must fail for a departure. Under the second, some nonneutral act must cease to be strictly dominated in total score, or the reader must cease to maximize it. If both theorems apply, both obstructions have to be removed. Changing a symmetric valuation alone cannot make a deterministic equivariant reader output one of two opposite nonzero acts at a fixed state. Conversely an asymmetric tie preference alone cannot defeat a strict deficit. More lives made entirely of the same symmetric records cannot help. A different prior, a different history or an externally supplied fact helps only if it changes one of these premises. A single life itself is not a mathematical cause of the trap. These are necessary conditions and give no prescription for choosing an act.

[FeedbackScales.lean](FeedbackScales.lean) checks the pathwise induction, the equivariant and strict-gap versions, the scalar balance expansions, the contracted directional identity, telescoping and the derivative identity in the price lower bound. The conditional moment, stability and price results are by hand.

**Rival before quantifying the noise floor.** Under isotropic independent Gaussian inputs I expect the raw drift estimate to be as noisy at 3000 rows as the smaller drift rates in 341, even though the scales are identifiable. I will check the leading mean squared error at zero drift on the isotropic control, not extrapolate it to the mixed design.

For $x\sim N(0,I_M)$ independent across rows, $M>8$, $d=0$, put $\tau=\mathbb E u^2=1/(M-2)$. Radius and direction are independent. The second moment of $e$ contracts by $1-1/M$ with input $\tau r$, so it tends to $M\tau r$. Thus $\mathbb E\delta^2\to2\tau r$. Since $v^+=(I-zz^T)v+z\delta$, its squared norm has expectation tending to $2M\tau r$. The centered drift sum has orthogonal increments $2u\epsilon z^Tv$ apart from the bounded endpoint. Their second moments tend to $8\tau^2r^2$. Hence
$$
          \lim_{n\to\infty} n\,\mathbb E \hat d_{\rm raw}^2
              =\frac{8 r^2}{M^2(M-2)^2}.
$$
At $M=20$, $r=1$ the leading root mean squared error at 3000 rows is about $1.43\cdot10^{-4}$. This is a warning about weak drift, not an experimental number or a lower bound for every estimator.

## 343, rivals before the matrix calculation

* The proposed starting-error explanation should be correct to leading order for the raw mean at this age but not for the reported statistic in general. I expect a terminal correction, clipping and a distinction between median, bias and typical error.
* For a fixed linear use of matrix outputs I predict one optimal shared certainty for any supplied sequence of inputs. Its noise and drift are the corresponding contractions of the two output covariances. Correlation with an output of zero direct weight can still make a separate joint reader better. For a solved value I expect this prescription to be local only.
* A shared eigenbasis of **output** drift and noise should give independent ratios after whitening under a matching prior. A shared basis of **input** certainty directions should fail already with two nonorthogonal rows. I expect a stronger memory obstruction for exact maintenance on mixed rows.
* I predict that input noise can be observationally identical to observation noise in a stationary body. It can also look like motion if uncertainty in the inputs is persistent. Whether forgetting is right should depend on what is being forecast.

### The $1/n$ reading in 343

The proposed cause is real. Put $B=\|e\|^2-2e^Tv$ from the two-vector proof. The **unclipped** estimate satisfies
$$
 \mathbb E\hat d_{\rm raw}=\operatorname{tr}(D)/M+
   [\mathbb E B_0-\mathbb E B_n]/(Mn).
$$
At birth $\mathbb E B_0=M$ in the run. Thus the starting error contributes exactly $1/n$ in expectation, to the combined numerator $S+2J$. The terminal term need not be zero. For isotropic independent inputs with zero drift and $\tau=\mathbb E u^2$, $\mathbb E(e^Tv)$ obeys the same recurrence as $\mathbb E\|e\|^2$, multiplier $1-1/M$ and input $r\tau$, but starts at zero. Thus
$$
 \mathbb E\hat d_{\rm raw}=(1+r\tau)[1-(1-1/M)^n]/n .
$$
This is about $0.000352$ at 3000 with standard normal inputs, $M=20$ and $r=1$. The actual design is anisotropic. The script reports the median of $\min\{0.98 S,\max(0,S+2J)\}/(Mn)$, not the raw mean. Its floor on the fitted noise is applied on **every** turn (it may be inactive), and the new noise estimate weights the current observation. The previous predictable-gain price proof does not apply to that choice. The scale balances themselves are unaffected since the offset removes the actual motion of the reader. At longer ages stochastic error of order $n^{-1/2}$ can dominate the raw $1/n$ bias, and the positive part can turn that error into bias too.

### One certainty, many answers

Use coefficients $\Theta$ with $M$ input rows and $p$ output columns. The observed vector is $y=\Theta^T x+\epsilon$, followed by a random walk of $\Theta$. Let the noise covariance be $R$, drift covariance between columns $i,j$ be $D_{ij} I_M$, and initial cross covariance $\Pi_{ij}C_0$. Center all coefficients at their initial means. Take independent centered shocks across times and between measurement and movement. For this comparison inputs and uses are supplied independently of the shocks and parameters. The shared reader makes the same linear combination of past observations for each output.

Suppose the loss on coefficient error $E$ is $\tfrac12\operatorname{tr} V E W E^T$ for fixed output weight $W\succeq0$ and any input weight $V\succeq0$. For any shared linear reader its relevant error covariance is
$$
 C_W=\sum_{ij}W_{ij}\mathbb E[E_i E_j^T] .
$$
Initially $C_W=\operatorname{tr}(W\Pi) C_0$. For gain $K$, $F=I-Kx^T$,
$$
 C_W^+=F C_W F^T+\operatorname{tr}(WR) K K^T,\qquad
 C_{W,\mathrm{next}}= C_W^++\operatorname{tr}(WD) I_M.
$$
Thus the **entire optimal shared history** uses the three contractions
$$
 (p_0,r_*,d_*)=(\operatorname{tr}(W\Pi),\operatorname{tr}(WR),\operatorname{tr}(WD)).
$$
A common multiplier is immaterial. The ordinary Kalman gain with these numbers minimizes the contracted error matrix in positive-semidefinite order simultaneously at every age, so it also minimizes the sum for arbitrary supplied input-use weights $V_t$. Proof: completing the square adds $(r_*+x^TC_Wx)(K-K_*)(K-K_*)^T$ to the optimal update, and the update for fixed $K$ preserves order. Equivalently, for any linear coefficients on the whole record, contraction gives exactly the quadratic risk of a single fictitious output with these moments. Its least-squares projection is optimal even among all shared linear history reads. There is no rollout or model sampling involved. The result is for one common gain with all input precision available. It does not optimize a rank-limited compression of that precision.

**One update under feedback.** If the current row and use weight are predictable and the noise is conditionally centered even given the true coefficients, the same square completion works for this single update. Use $C_W=\mathbb E[EWE^T\mid\text{past}]$ with $E$ the current error, including conditional bias of a compressed reader. The minimizer is $C_W x/(x^TC_Wx+\operatorname{tr}(WR))$ at positive denominator. This is a comparison at the current history. Once other observed outputs provide information about that error, the true conditional second moment need not equal the certainty retained by a shared recursion. Under adaptive future visits this identity alone does not establish lifetime optimality.

For the pay forecast alone, $W$ selects the pay column. For a fixed downstream read $v=(1,h)$, the relevant scales are $v^TRv,v^TDv$, including the cross terms. The 341 balance can run on this one combined miss and the corresponding combined displacement with two extra vectors, without storing either output covariance. If the weight changes over time, that calculation omits the change in the target itself. For a given fixed $W=\sum v_i v_i^T$ the unprojected numerators can equivalently be summed over those directions before division. This uses separate offsets and tangents per direction. Reusing a target-dependent output mixture whose coefficients were fitted on the labels does not preserve the fixed-use proof.

**What about $h$ itself?** With $L=P^T$, $h=q+Lh$, one has exactly
$$
 \hat h-h=(I-\hat L)^{-1}(\hat q-q+(\hat L-L)h).
$$
To first order the output weight is $(1,h)(1,h)^T$ and the input weight for scoring on covariance $V$ is $(I-L)^{-T}V(I-L)^{-1}$. For the exact solve the corresponding input weight involves the *random fitted inverse*. If the norm of $(I-L)^{-1}(\hat L-L)$ is at most $b<1$, the Euclidean norm of the real error lies between $1/(1+b)$ and $1/(1-b)$ times that of the linearized error by the triangle inequality. No such control is automatic. Even in one dimension a fitted landing slope with continuous positive density at 1 and conditional pay-error variance bounded away from zero on a neighborhood gives infinite expected squared value error by integrating $1/(1-\hat L)^2$. A median in 340 does not rule this out. An arbitrary evolving use law does not have a universal scale pair.

**Sharper rival before pricing exact splits.** Simultaneous diagonalization can fail while the matrices are still cheap to encode. I expect that the family of posterior covariances at $p$ distinct positive ratios actually contains an open set of dimension $p M(M+1)/2$ even when the same rows reach all outputs and every observed label is zero. I will test this using how a small change to an old row survives to the terminal covariance.

### Exact price against separate certainties

If $R$ is positive definite, whiten the outputs by $R^{-1/2}$ and rotate to diagonalize $R^{-1/2} D R^{-1/2}$. Assume the birth covariance in these coordinates is common across columns and uncorrelated, as when $\Pi=R$. More generally a simultaneously diagonal birth matrix permits independent fits with different initial levels. The whitened ratios are $\lambda_i$. After the change of coordinates let $w_i$ be the diagonal of the transformed **use weight** in these coordinates. All off-diagonal error covariances vanish for the decoupled linear filters on a fixed design. For a common initial covariance, let $C_t(\lambda)$ be the optimum one-output covariance at unit measurement variance. Put $w=\sum w_i>0$ and $\bar\lambda=\sum w_i\lambda_i/w$. The exact extra price per use is
$$
 \tfrac12\operatorname{tr} V_t
 \left[wC_t(\bar\lambda)-\sum_i w_i C_t(\lambda_i)\right].
$$
This matrix gap is nonnegative because each directional optimum is an infimum of affine risks in $\lambda$. The joint oracle equals the separate linear fits in these coordinates (also unrestricted posterior means for a Gaussian law). Fitting outputs separately **in their original coordinates** can miss genuine information in correlated outputs. There is no need for identical ratios on unvalued modes if only a specified use matters. In the original correlated coordinates the shared optimum above still follows from contraction, even if the three covariance matrices cannot be simultaneously diagonalized.

**Smallest persistent failure.** One input, two measured outputs, one constant with unit noise and the other walking by unit variance with exact observations. Give both unit prior variance and score the sum of the two squared errors after observing the pair. Separate posterior errors sum to $1/(t+1)$ after $t$ rows. Shared effective noise and drift both equal 1. Its posterior error sum follows $P\gets(P+1)/(P+2)$ from the first updated value $2/3$ and tends to $(\sqrt5-1)/2$. Thus even the best shared linear read has linear extra loss while the separate fits pay logarithmically. A single output has no sharing problem. The gap can be arbitrarily large in ratio even with positive scales by taking stationary drift and the noiseless channel's variance down to zero. Here the score is after the update. In a pre-update score the new walk increment adds the same irreducible cost to each side.

### Can one basis with a few scalars be exact?

If the input outer products commute in a *known* orthonormal basis and the initial covariance is diagonal there, yes. Each row is on an axis and each channel needs only scalar recursions on those axes. This still takes $M$ numbers **per channel** in general. With one input it takes one per channel. Equal ratios and common initial covariance need just one input certainty. Other symmetries may reduce this further.

**Even the common basis need not exist.** Start at $I$ with measurement noise 1, observe $(1,0)$, add drift $dI$, then observe $(1,1)$. In the resulting precision the off-diagonal entry is 1 and the diagonal difference is $1/(1/2+d)-1/(1+d)$. Two different nonnegative $d$ give noncommuting precisions and no shared orthonormal eigenbasis.

**A stronger obstruction by hand.** With $p$ distinct positive ratios, arbitrary common inputs and zero outputs, the $p$ terminal prediction covariances fill an open set of dimension $pM(M+1)/2$. Thus an exact continuous streaming state that will answer arbitrary further rows needs at least that many real coordinates even when every mean is zero.

To see this, begin at $I$ and consider a record of many complete cycles through unit coordinate rows $e_1,\ldots,e_M$. These are possible data for the memory bound, not directions selected by the method. Every covariance on this record is diagonal. At one channel with drift $d>0$ the variance just before each coordinate's next visit evolves as $c\mapsto c/(1+c)+Md$. This is a contraction after the first cycle and approaches the same positive fixed point $c_d$ for every coordinate. It is strictly increasing in $d$. Set $f_d=1/(1+c_d)$.

Vary the row $e_i$ in coordinate $j\ge i$, independently in each of the last $p$ cycles. At the diagonal record this changes just the symmetric $(i,j)$ entry of the immediate covariance to first order. The derivative is $-C_{ii} C_{jj}/(1+C_{ii})$ for $j>i$ and $-2 C_{ii}^2/(1+C_{ii})^2$ for $j=i$. A subsequent fixed row transports a perturbation $E$ to $(I-Kx^T)E(I-Kx^T)^T$. Each intervening visit to one of the two coordinates therefore multiplies by its own $1/(1+c)$, twice if both indices coincide. In the limit of a long prefix each complete cycle contributes $f_d^2$ to every such perturbation.

For each pair the limiting derivative matrix across channels and ages $a=0,\ldots,p-1$ is a nonsingular diagonal scaling of $[(f_d^2)^a]_{d,a}$. The factors account for the injection and the final partial cycle. This is a Vandermonde matrix on distinct points. Distinct coordinate pairs have disjoint derivatives. Hence the full Jacobian is invertible for a sufficiently long **finite** prefix. The inverse function theorem gives the open family. If two covariances merged, all subsequent read responses to a single row would have to agree. Those responses reveal $K(x)=Cx/(1+x^TCx)$ in each channel, hence $C$ by differentiation at zero. Invariance of domain now gives the claim. This prices exact continuous emulation over arbitrary supplied records. It is not a finite-precision approximation bound.

**Rival before bounding the price of approximate sharing.** A direct comparison of two quadratic risks costs the ratio of the two positive drift scales. I predict the leading loss is actually quadratic in their relative difference, by orthogonality of the optimal reader. This would price a cheap approximate split even where an exact split is impossible.

For whitened unit-noise channels with common birth law, consider one paid scalar component and all linear readers on the supplied record. Their error coefficients on independent primitive shocks form an affine space. Use the inner product of a reference ratio $d_0>0$. Let $u$ be its minimum norm error and $v$ the error optimal at $d>0$. Orthogonality gives $\langle u,v\rangle=\|u\|^2$. The new risk metric $T$ in these coordinates multiplies the drift block by $s=d/d_0$ and leaves the rest unchanged. Therefore Cauchy gives
$$
 \frac{\|u\|_T^2}{\|v\|_T^2}
 \le\frac{\|u\|_T^2\|u\|_{T^{-1}}^2}{\|u\|^4}
 =1+\frac{(s-1)^2}{s}f(1-f)
 \le 1+\frac{(s-1)^2}{4s},
$$
where $f$ is the fraction of reference error energy due to drift. A zero optimum is common and needs no ratio. Sum over paid components, uses and channels. In a group with positive ratios spanning a factor $K$, the geometric center gives a factor at most $(\sqrt K+1)^2/(4\sqrt K)$; the optimal use-weighted shared fit is at least as good in aggregate. This bound is independent of life length and input conditioning for the full linear fits, with no guarantee after additional rank truncation. Ratios that include zero are not covered.

**Rival before testing noisy state.** I expect iid state error under Gaussian sampling to move the predictive coefficient and apparent measurement noise without creating drift. For a persistent state error I expect a positive pseudo-drift and a case where the corresponding forgetting is worse for the very next forecast than keeping a long mean. I will compare at the same persistence and variance.

### What the balances do with a mistaken state

**Independent error.** Let the latent state be $Z$, the recorded state $X=Z+N$, and $Y=\beta Z+\epsilon$. Take centered independent Gaussian variables across sources and turns with variances $a,b,r$. Conditioning gives a constant predictive slope $\beta a/(a+b)$ and independent residual of variance $r+\beta^2 ab/(a+b)$. Thus there is an identical record from a different, directly observed body without input error. No apparent drift is required. Attenuation is correct for predicting $Y$ from this $X$, not for recovering the physical slope. The scalar Gaussian $X$ can get arbitrarily close to zero, so the bounded inverse-moment assumptions of the normalized projection proof do not hold here. This is an identification example, not a claim of convergence of that particular estimator on scalar Gaussian regressors.

**Exact ambiguity with drift.** A recorded constant input 1, latent input $1+U_t$ with measurement error $-U_t$ and fixed unit coefficient, gives the same paid observations as a perfectly measured constant input with coefficient $1+U_t$. Here $U_t$ can be a random walk with independent increments. Add the same independent measurement noise in both laws. No statistic can tell which component moved. The forecast conditional on the record is identical, so properly tracking the moving level is right in both. The example allows correlated latent state and measurement error.

**A stationary error where the balance does harm.** Now $U_t=\pm1$ is a stationary symmetric Markov chain of variance one, $\mathbb E[U_{t+1}\mid U_t]=\rho U_t$, $0<\rho<1$. Observe $X=2$, pay $Y_t=2+U_t$ with true coefficient one and error $-U_t$ in the recorded state. Use direct level units, equivalently divide the input coordinates by two before fitting, so the recorded regressor is 1. In direct observations the projection miss is $Y_t-Y_{t-1}$ after initialization. Its variance is $2(1-\rho)$ and its lag-one covariance is $-(1-\rho)^2$. By ergodicity the fitted scales therefore converge to
$$
 \hat r\to(1-\rho)^2,\qquad \hat d\to2\rho(1-\rho).
$$
At $\rho=1/5$ these are $16/25$ and $8/25$. The fitted scalar steady gain $k$ obeys $k^2/(1-k)=\hat d/\hat r$, hence $k=1/2$. The variance recursion converges by eventual contraction, and bounded observations imply the adaptive read approaches the same prediction in mean square as the steady read. In centered units that read is $m_t=k\sum_{j\ge0}(1-k)^jU_{t-j}$. Summing the covariances gives
$$
 \mathbb E[m_t U_{t+1}]=\frac{k\rho}{1-(1-k)\rho},\qquad
 \mathbb E m_t^2=\frac{k(1+(1-k)\rho)}{(2-k)(1-(1-k)\rho)} .
$$
Its next-payment mean squared error is $32/27$, compared with $1$ for the long mean and $24/25$ for the correct predictor. All values are for the same stationary record law. The lag-two covariance of differences is $-\rho(1-\rho)^2$, nonzero where the independent random-walk model requires zero. This exposes misspecification on lived rows, not a unique physical cause. The scales identify the drift and noise of their assumed model only when its conditional equations hold.

[SharedCertainty.lean](SharedCertainty.lean) checks contraction and the directional price, the relative-risk inequality from weighted Cauchy, noncommuting precision gaps, strict ordering of the cycle factors, and the stationary error calculation from its moment equations. The open-set proof, full matrix comparisons and statistical arguments are by hand.

## Whole agent after 345, rival predictions before calculation

* I predict only a boundary if the true relative value is kept fixed in the accounting, plus the sum of nonnegative act deficits and a martingale. Using the **moving** value alone will add a transport term at every write. I expect the sum of squared *errors on taken acts* alone to fail even when zero. For smooth strongly concave pay the right errors should be slope errors on the taken acts, not errors in their levels.
* I expect a nontrivial positive result on controlled bodies with random visits and exact linear facts. On genuinely noisy stationary facts I suspect the learned-drift rule can miss even the square-root benchmark despite coverage. I will distinguish a certificate on the actual adaptive gains from a design-only claim.
* I predict one state and one unknown coefficient suffice for a nonsymmetric trap at a **nonzero** effort. I also expect a direct leakage check in the network score, and that even the sign of the inferred drift can depend on the coordinates used for the weights.

**Rival before checking stationary noisy control.** Even if the inferred drift is only $O(t^{-1/2})$, one can perhaps show coefficient errors of order $t^{-1/8}$ by bounding the response of the fitted facts to martingale noise on the same life. That is too slow for a general quadratic gap to cost only $\sqrt T$. It should suffice for strict decision margins, and may be sharp for smooth controls. I will seek a rate certificate computed from the gains and actual inputs, and an explicit input class implying it.

**Sharper rival for the matrix bound.** Products of the actual precision contractions may have bounded total variation in reverse time even when their directions rotate. Their norm envelope should sum to at most a constant times the present smallest precision under fixed-window coverage. The obstruction I anticipate is a large one-step variance increase washing out the beginning of a window. I will charge those windows to geometric decay instead of assuming a fixed lower gain.

**Rival for smooth controls.** On a one-dimensional constant coefficient with direct bounded noisy measurements I predict a sharper lower bound than the previous $\sqrt T$. Freezing only the scales in the last order $t^{1/4}$ observations for the purpose of comparing two reads on the same data should show that the injected variance sticks around, costing at least order $T^{3/4}$. No physical drift or missing inputs are needed.

## Charging the whole acting reader

Let the true average-pay pair satisfy $\rho+h(s)=\max_a [q(s,a)+P_{sa}h]$, with bounded $h$, where $q$ is mean pay and $P_{sa}h$ is the conditional mean of the next value. The representative of a relative value is arbitrary. Write $F=q+Ph$, $\hat F_t=\hat q_t+\hat P_t\hat h_t$ before acting and $a_t$ a maximizer of that read. Let $a_t^*$ denote a true maximizer at the actual state **for the proof only**. Set $\Delta_t=\rho+h(s_t)-F(s_t,a_t)\ge0$. Along the actual path
$$
 T\rho-\sum_{t=1}^T r_t
 =h(s_{T+1})-h(s_1)+\sum_t\Delta_t-\sum_t\xi_t,
 \quad \xi_t=r_t+h(s_{t+1})-F(s_t,a_t).
$$
The last sum is a martingale, zero in expectation but not generally small on a single sample path. Against any comparator on the same body from the same start, including the full Bayes learner, the expected shortfall is at most $\operatorname{span}(h)+\sum\mathbb E\Delta_t$. This bound first conditions on the body, then averages. Different policies need not visit the same states.

**Which error pays.** Write $e_t=\hat F_t-F$. Then exactly
$$
 \Delta_t=e_t(s_t,a_t)-e_t(s_t,a_t^*)-
       [\hat F_t(s_t,a_t)-\hat F_t(s_t,a_t^*)].
$$
A common offset costs nothing. With a differentiable true $F$ that is $\mu$-strongly concave on a convex act set and a differentiable fitted score, first-order optimality for the read and completion of the square give
$$
  \Delta_t\le \|\nabla_a e_t(s_t,a_t)\|^2/(2\mu).
$$
Only the slope at the taken act enters this bound. Neither the true slope nor the missed alternative is in general observed. The score error decomposes as
$e_t=(\hat q_t-q)+(\hat P_t-P)h+\hat P_t(\hat h_t-h)$.
An error in the moving value can thus cost pay **at each use**. It does not disappear when one-step facts on the chosen act are exact.

**What happens when one telescopes the estimated values.** Let $\hat\rho_t$ be the estimated rate, $b_t=\hat\rho_t+\hat h_t(s_t)-\hat F_t(s_t,a_t)$ the solution residual, and $l_t=r_t+\hat h_t(s_{t+1})-\hat F_t(s_t,a_t)$ the actual combined miss. On every path
$$
 \begin{split}
 T\rho-\sum r_t={}&\sum_t(\rho-\hat\rho_t+b_t-l_t)
 +\hat h_T(s_{T+1})-\hat h_1(s_1)\\
 &+\sum_{t=2}^T [\hat h_{t-1}(s_t)-\hat h_t(s_t)] .
 \end{split}
$$
Only the endpoints are paid once. Every write appears in the last sum. It can cancel large apparent rate errors and is not a nonnegative forgetting bill. Normalize the values at a common reference to interpret that sum. A change of origin moves terms between it and the endpoints. Setting $b_t=0$ presupposes that the facts actually admit a solved equation. Arbitrarily fitted transitions need not do so. These are identities for accounting, not instructions to plan in a fitted body.

## A certificate on the lived rows, including compressed gains

Suppose the world facts used in the read admit the one-turn regression $y_i=\Theta^T x_i+\epsilon_i$ with bounded predictable features and bounded martingale noise, including zero noise. Known terms can be subtracted first. A changing actor is allowed. Write the actual mean update as $m_i=m_{i-1}+K_i(y_i-m_{i-1}^Tx_i)^T$, $K_i=G_i x_i$, before or after fitting scales as implemented. Define $F_i=I-K_i x_i^T$, $\Phi_{tj}=F_t\cdots F_{j+1}$, $W_{ti}=\Phi_{ti}G_i$ for $1\le i\le t$ and **$W_{t0}=0$**. In particular $\Phi_{tt}=I$. Then
$$
 m_t-\Theta=\Phi_{t0}(m_0-\Theta)+
   \sum_{i=1}^t(W_{ti}-W_{t,i-1})\sum_{j=i}^t x_j\epsilon_j^T .
$$
This is summation by parts after expanding the actual updates. Future factors can depend on earlier noise. One cannot treat the final coefficients as predictable. Instead bound all unweighted intervals simultaneously. By the bounded martingale inequality on each entry and a union bound, for fixed $t$ outside probability $O((t+1)^{-3})$,
$$
 \|m_t-\Theta\|_F \le \|\Phi_{t0}\|\,\|m_0-\Theta\|_F+
 C\sqrt{\log(t+2)}\,\underbrace{\sum_i \|W_{ti}-W_{t,i-1}\|\sqrt{t-i+1}}_{B_t}.
 \tag{4}
$$
For example the scalar exponential-moment bound for increments bounded by $b$ gives tails $2\exp[-u^2/(2b^2(t-i+1))]$ before the union bound. Constants may depend on dimension. The contraction and $B_t$ are functions of the actual input and gain record, independent of unobserved true coefficients in their computation. They can be audited backward on the given life. They need not fit in the agent itself. The certificate remains valid for harmonic truncation, estimated scales, nonsymmetric gain operators and current-row updates. Generalizations that control only the paid contrasts can premultiply the same factors by the desired read map.

To turn (4) into pay, suppose in a neighborhood of the truth that the span over actions of the score error is at most $L_0\|m_t-\Theta\|_F$ uniformly in visited states, with bounded true deficits everywhere. This is a condition on the body's value equation as well as on the features. For instance if the true transition laws across state-act pairs have total-variation diameter $\beta<1$, and the fitted one-step operator on the fitted bounded value differs from the true one by at most $c\|m_t-\Theta\|_F$, span contraction gives
$\operatorname{span}(\hat h-h)\le2c\|m_t-\Theta\|_F/(1-\beta)$.
Indeed subtract the two maximized equations, using that the differences of maxima lie between the minimum and maximum of the pointwise differences. The same bound controls action contrasts of the score error. Bounded fitted spans locally follow, for example, for stochastic fitted kernels whose diameters stay below one by a fixed amount. Under bounded derivatives of the features and kernel in the act, the corresponding local slope bound gives the squared estimate above. A flat or ill-conditioned value solve is not covered merely by good observed predictions.

With $b_t^*$ denoting the right side of (4), the expected loss contribution at turn $t+1$ is controlled by $b_t^*$ for unrestricted actions and $(b_t^*)^2$ for strongly concave scores (plus the bounded exceptional contribution, with the small-error neighborhood handled by increasing constants). For finitely many actions with a uniform positive gap to suboptimal ones it is zero whenever $b_t^*$ is small enough. In particular, if the certificate decays like any negative power with bounded deterministic constants, or random constants of all finite moments, then **the expected total number of mistakes is finite** under the gap assumption. The latter follows from Markov's inequality at a sufficiently high power. There is no assertion that a declining error in predicting the lived pay by itself is such a certificate.

### When a body supplies the certificate

Here is a sufficient result for the **actual learnt scales** rather than an assumption of true stationary certainty. It covers the full precision recursion, hence also the harmonic write at $r=M-1$ and bodies where truncation is exact. The observable test (4) applies separately at smaller budgets. First take fixed feature dimension $M$, bounded inputs with norms bounded away from zero and the stationary linear facts above. Assume bounded fresh noise with constant positive conditional mean squared norm per output (correlation between outputs is allowed). Pool the 343 balances across outputs. Use an initially positive finite precision. Assume throughout that fitted measurement variances are positive and that their reciprocals have bounded moments of every order uniformly over time. A sufficient start condition avoiding this extra tail assumption is discussed below.

Condition on a fixed body with finite initial error. Noise centering and constant pooled energy hold conditional on the past and current input. Integration over bodies requires integrable bounds. For clarity take a fixed integer $L$ and $\kappa>0$ with
$\sum_{i=j+1}^{j+L}x_ix_i^T\succeq \kappa I$ at every time. Both these quantities can be assessed on lived inputs. Under this hypothesis the projection and tangent errors in 343 are uniformly bounded by the block contraction proof because the shocks are bounded. Consequently the accumulated centered balances have bounded martingale differences. For every $\epsilon>0$, the fitted scalar drift $d_i$ and measurement variance $r_i$ satisfy
$$
  d_i\le C_\epsilon i^{-1/2+\epsilon},\qquad
  |r_i-r_{i-1}|\le C_\epsilon i^{-1+\epsilon},\qquad
  c\le r_i\le C.
$$
The constants and $1/c$ have all finite moments. Indeed the martingale tail bound summed over times gives the first estimate, since the true drift is zero. Consecutive ratios of bounded running sums with linearly growing denominators change by $O(1/i)$, also after clipping. The variance approaches a positive constant with summable tails of every polynomial order. Combine this with the assumed inverse moments by Hölder and summing the exceptional contributions. For the code's positive fractional floor, if at least one initial normalized squared miss has a deterministic positive lower bound on the first row, then $1/r_i\le C i$ before concentration, which suffices for that same argument. This is a condition on a run, not a new floor. For 343's uncluttered projection with no positive lower floor, exact zeros need a defined covariance update; the positive-precision proof here does not cover those singular steps.

Write $A_i$ for precision **after** observation $i$ and before its predicted drift, $D_i=(I+d_iA_i)^{-1}$, $X_i=x_ix_i^T/r_i$. Then
$$
 A_{i+1}=D_i A_i+X_{i+1},\quad
 W_{ti}=A_t^{-1}D_{t-1}\cdots D_i/r_i,\quad
 \Phi_{t0}=A_t^{-1}D_{t-1}\cdots D_1 A_0
$$
with $A_0$ the initial prediction precision. These are algebraic identities, including when the scale was fitted using the present miss. Set $l_i=\lambda_{\min}(A_i)$, $u_i=\lambda_{\max}(A_i)$, $\alpha_i=1/(1+d_i l_i)$, $b_i=\prod_{j=i}^{t-1}\alpha_j$ for this terminal $t$. Then

1. **Conditioning.** $u_t\le C(1+l_t)$. Indeed let $a_i=\prod_{j=i}^{t-1}(1+d_j u_j)^{-1}$. From the largest eigenvalue recursion $u_t\le u_0+C\sum a_i$, while $A_t\succeq\sum a_i X_i$ by iteration. Since $a_i$ increase to one, full length-$L$ blocks give $l_t\ge c_1(\sum a_i/L-2)$. To see the comparison, each block's minimum weight dominates the preceding block's maximum, leaving at most two boundary blocks.
2. **Growth.** $l_t\ge c_2 t^{1/4-\epsilon}$ for large $t$. Start a comparison precision at zero $m=\lfloor t^{1/4-\epsilon}\rfloor$ rows from the end. The map $A\mapsto A(I+dA)^{-1}$ preserves positive-semidefinite order by the inverse identity (extend to singular matrices by continuity). The comparison has maximum eigenvalue at most $Cm$. Thus every row in that tail retains weight at least $\exp(-Cm^2\max d_i)$ where the maximum is over that tail. The exponent is bounded since $d_i\le C_\epsilon t^{-1/2+\epsilon}$ there. For all $t$ beyond a polynomial in the random constants the exponent has magnitude at most one. Apply coverage. This argument also gives a time-uniform positive lower bound on $l_i$ with inverse of all finite moments, by using the last fixed $L$ rows and the finite prior for shorter prefixes.
3. **Total effective weight.** $\sum b_i\le C(1+l_t)$. On a block $k+1,\ldots,k+L$, put $b=\prod_{j=k}^{k+L-1}\alpha_j$. Always $l_{k+L}\ge b l_k$. If $b\ge1/2$, in fact $l_{k+L}\ge b l_k+c_3$. Start the block comparison at $l_k I$ and propagate a scalar baseline $s_{j+1}=s_j/(1+d_js_j)$, $s_k=l_k$. The excess above $s_jI$ is positive and has norm at most $CL$. Under prediction an excess eigenvalue $u$ becomes $u/[(1+d_js_j)(1+d_j(s_j+u))]$. All factors have a common lower bound over this fixed block since $d_js_j\le d_jl_j\le1$ and $d_j$ is bounded. The accumulated excess is therefore bounded below by a multiple of the block Gram. Also $s_{k+L}\ge b l_k$. Iterating the good-block additions bounds the sum of the terminal weights of good blocks by $l_t/c_3$. The terminal weights of the other blocks sum to at most two, since every such block halves the earlier weights. Charging at most $L$ rows to each terminal weight proves the claim.
4. **Variation.** The norm of $I-D_i$ is at most $C(1-\alpha_i)$ by the conditioning bound. Consecutive backward products therefore differ in norm by at most $C(b_{i+1}-b_i)$, meaning the norm of their difference. Treat the first weight as a jump from zero. The weighted sum of those jumps with factors $\sqrt{t-i+1}$ is at most $C\sqrt{\sum b_i}$ by Cauchy and telescoping. Variation of $1/r_i$ contributes at most $C\sqrt{t}\sum b_i i^{-1+\epsilon}$ before multiplication by $A_t^{-1}$. Since the weights increase and $i^{-1+\epsilon}$ decreases, this is at most $C_\epsilon t^{-1/2+\epsilon}\sum b_i$ by the reversed sum inequality. Hence
$$
 B_t\le C_\epsilon(l_t^{-1/2}+t^{-1/2+\epsilon}),\qquad
 \|\Phi_{t0}\|\le C/l_t .
$$

Thus for arbitrarily small fixed $\epsilon>0$ the fact error is $O(t^{-1/8+\epsilon})$ outside summably rare events, with random prefactors having all finite moments. This costs **bounded expected total shortfall** on finite-action bodies with uniformly separated best and inferior scores and the stated stable read. The same proof bounds total loss by $O(\sqrt T)$ when the smallest positive gap at the actual state has lower tail at most $C u^\alpha$ at argument $u$, uniformly in time, for any $\alpha>3$. Indeed on a high-probability event the deterministic error threshold can be taken $t^{-1/8+2\epsilon}$ by using sufficiently high moments. A mistake then both requires a gap below the threshold and costs at most that threshold. Choose $\epsilon$ with $(1+\alpha)(1/8-2\epsilon)>1/2$. No independence of gap and read is required.

### Audit of the network read

I read the script and did not run it. In both `net_belief_v1.py` and `lived_rows_v1.py`, each life's 18 labels are divided by their **own full 6000-turn standard deviations before learning**. This gives the update future normalization information. The full-record mean in the denominator alone is an offline scoring convention, but the scale in the update changes effective prior units, pooled noise, slopes and baselines. Thus the quoted comparison is on retrospectively scaled rows. Its ranking might or might not survive a strictly causal normalization. The network script also retains a proportional measurement-noise floor throughout.

For a full-row-rank Jacobian $J$ the Cholesky projection with no jitter gives orthonormal rows $Z$. Replacing the single-row projection by $Z^TZ$ and the noise contribution by $r\operatorname{tr}(JJ^T)^{-1}$ is legitimate under isotropic fresh answer errors and an exact linear equation. With correlated error covariance $R$ the noise contraction is $\operatorname{tr}((JJ^T)^{-1}R)$, generally changing with the state. The $10^{-9}$ jitter also makes the orthogonality approximate. None of those facts turns the all-weight tangent equation into an exact observation of a common weight vector.

For any fixed candidate $\theta$, the extra response is $f(\theta,x)-f(m,x)-J(m,x)(\theta-m)$ even with an exact static network and noiseless labels. Its product with the previous tangent is unconstrained. For instance $f(w,x)=w+xw^2$, $\theta=1$, linearization at zero, and a stationary sign $x$ of persistence $1/5$ give exactly the earlier apparent drift $8/25$ in direct units. This is an algebraic example at a fixed linearization, not a prediction of the network trajectory. Also $3120\cdot6000\cdot 0.00014\simeq2621$ is on the scale of an initial squared parameter displacement, which was never measured. A positive estimate there does not by itself diagnose curvature, physical drift or a particular amount of either.

### When the body's luck supplies coverage

A sufficient condition on a bounded design is that the conditional second moment of the next input before the fresh state cue be at least $\kappa I$, for the actual greedy policy. For example it suffices that every measurable choice of one feature from each possible cue has this bound under the next cue law. An act column identical to a linear combination of state columns on the chosen acts fails this test. Motion of the reader helps through the inputs it actually produces. The measurable checks are block eigenvalues on the lived rows and the two factors in (4). No other acts need be evaluated to compute them.

For random coverage the fixed-block proof extends to intervals of logarithmic length. Apply the bounded martingale inequality to each entry of $xx^T$ minus its conditional mean. Each length-$L$ interval fails $\sum xx^T\succeq \kappa L I/2$ with probability at most $C\exp(-cL)$. For a fixed terminal $t$ take $L=C_0\log(t+2)$ rounded up, large enough that all such intervals up to $t$ pass except with probability $O(t^{-4})$. This choice is for the proof only.

With norms bounded above and away from zero, the conditional moment bound gives uniformly bounded moments of every order for both projection vectors by the argument in 341. This uses coverage conditional on the history containing the coefficients and the previous projection vectors before drawing the cue. The empirical bounds on $r_i$ and $d_i$ still hold with arbitrary $i^\epsilon$ slack and prefactors of all finite moments, by bounding high moments of the martingales and summing their polynomial tails. The change in the variance estimate is $O(i^{-1+\epsilon})$ since the individual squared terms are $O(i^\epsilon)$ with such a prefactor.

For the matrix argument, a fixed $L$ needs only polynomial factors in the random constants. In the last $L$ rows a comparison from zero is bounded by $CL I$, so each row retains at least $(1+CL\sup d_j)^{-L}$ of its weight. For growing $L$ instead discard the **analysis** of an initial prefix of length $t^\epsilon$, retaining its actual terminal matrix and mean. On the remaining rows $d_j L^2=o(1)$ uniformly except with probability $O(t^{-4})$, by taking high polynomial moments. Allow the first $2L$ further rows in that prefix so that every later $l_j$ is bounded below by a multiple of $L$ from the preceding block. The conditioning estimate now has $u_j\le C(l_j+L+u_{\rm start}a_{\rm start})$ if restarted, or simply $u_j\le C(l_j+L)$ using coverage on the whole record. Thus $u_j/l_j$ is bounded by random constants with finite moments there. On a good block the excess retention product is at least
$$
 \prod_j(1+d_jl_j)^{-2}\prod_j(1+CLd_j)^{-1}
 \ge \tfrac14\exp(-CL^2\max_j d_j).
$$
Here take $C$ bounded by $t^{\epsilon/8}$ on the good event, decreasing the exponent slack in the drift bound if necessary. This yields $c_3$ proportional to $L$ times a positive random constant. Bad blocks still have total terminal weight at most two, so the envelope sum is $O(l_t+L)$. These estimates apply to the suffix. The initial segment contributes at most $O((t^\epsilon+2L)/l_t)$ to the actual error by propagating its information vector with $D_i$ of norm at most one and bounded $x_i\epsilon_i^T/r_i$. The same contribution to (4) can instead be controlled by using (4) on the suffix with this initial error bound. Hence the preceding rate and margin conclusion hold with arbitrarily small exponent slack. All events excluded per terminal time have summable probabilities. This is a sufficient result, not a test of the conditional law from finitely many data.

**A slightly wider condition matters when the state is itself yesterday's landing.** The preceding one-input conditional test may then be impossible. It suffices that some fixed block of consecutive actual inputs has conditional probability at least $p_0>0$ of Gram minimum at least $c_0>0$, given the entire history at block start, uniformly in that history. Group disjoint blocks. Conditional exponential moments of the negative success count are bounded by $(1-p_0+p_0 e^{-u})^n$ at argument $u>0$ for $n$ blocks, giving an exponentially small lower tail at half the expected minimum count. Thus the logarithmic-window argument still works. The product of unforced projection maps contracts in norm by a fixed factor $\gamma<1$ on successful blocks and never expands. Its $L^p$ norm over $n$ blocks is at most $(1-p_0+p_0\gamma^p)^{n/p}$, by the same conditioning. Sum the forced responses by the triangle inequality in $L^p$ to bound the projection error uniformly. For the second vector use Hölder on each product times the first vector's forcing, with exponent $2p$ for each. This proves the needed moment estimates even though the previous projection and the landing may be correlated.

**A controlled example.** States and acts are signs. Let $0<\lambda<1$ and use the actual row $x=(1,s+\lambda a)$. Let the two facts, pay and next sign, have conditional means
$$
 b_0+b(s+\lambda a),\qquad p_0+p(s+\lambda a).
$$
Take $b\ne0$, $p\ne0$ and the second mean bounded in magnitude by $1-\delta$ for $\delta>0$. For example take a centered independent sign times the square root of one plus the squared second mean as the pay error. The two noises together have constant conditional mean squared norm two. An initial zero forecast of the next sign ensures a nonzero first miss. Any two successive states have opposite signs with conditional probability at least $\delta/2$. On that event the second coordinates differ by at least $2(1-\lambda)$ for **any** acts, giving the required two-row Gram bound by the determinant and a bounded trace. This covers feedback without treating the chosen act as independent of the state. The relative value is $h(s)=u s$, $u=b/(1-p)$, the rate is $b_0+p_0 u+\lambda|u|$ and the act gap is $2\lambda|u|$. The fitted formula is smooth locally. The coverage argument allows arbitrary acts until the solve is well-defined and stable. If the fitted pair is invalid early, the agent must still have a defined read to give an actual trajectory. One slot in two dimensions suffices for exact precision here. With a known additional term $c s a$ in pay, the best act can depend on state. In that case the formula changes to $u=(b+\operatorname{sign}(c)\lambda b)/(1-p-\operatorname{sign}(c)\lambda p)$ whenever $|c|>|\lambda(b+pu)|$ with this new $u$. This follows by matching the constant and sign in $|c s+\lambda(b+pu)|$. The gap is again separated under the strict inequality.

**An alternative check for finite acts.** If the observed fitted gap from the chosen act to the runner-up exceeds the certified bound on the span of score error, the choice is optimal on that event. Otherwise charge at most the span bound, capped by the largest true deficit. This uses only the fitted gap at each visited state and (4), given bounds on the body constants. It does not identify a general unseen comparison from selected pay.

### Why even perfect coverage can miss the square-root target

For the literal 343 balances with proportional floor and no additive constant, let one state pay
$$
 a(\theta+\epsilon_i)-a^2/2,\qquad 1\le a\le2 .
$$
Use the observed fact $Y_i=(r_i+a_i^2/2)/a_i$ with input one. No alternative outcome is needed. Take $\theta$ in $[1.45,1.55]$, independent equiprobable noise $\epsilon_i=\pm1/4$, initial mean $1.5$ and positive variance. All means stay interior by convexity. Greedy effort is the current mean and its expected deficit is precisely half the squared estimation error. The noise variance is $R=1/16$. This body has a perfectly conditioned design and no physical drift.

By the earlier zero-drift balance, $S_n+2J_n$ divided by $\sqrt n$ converges in law to a centered normal with variance $8R^2$. Only bounded initial and final terms separate the numerator from the sum of $2\epsilon_i(\epsilon_{i-1}-\epsilon_{i-2})$. Also $S_n/n\to 2R$ and $-J_n/n\to R$ in probability. Fix $L=\lfloor t^{1/4}\rfloor$ and $n=t-L$. There is an event **measurable at $n$** of probability bounded below on which
$$
 c/L^2\le d_n\le C/L^2,\qquad R/2\le \hat R_n\le2R.
$$
Indeed restrict the scaled numerator to a compact subinterval of the positive half-line and the other two ratios to their typical neighborhoods. The proportional lower noise floor is then inactive. Throughout the remaining $L$ rows each fitted scale differs from its value at $n$ by at most $C L/t$ **on every continuation**, by bounded increments of the sums and Lipschitz clipping.

For the proof alone compare the mean on those very rows with the same scalar recursion using the scales at $n$ held fixed, starting at the identical prediction variance and mean. The variance map $PR/(P+R)$ is 1-Lipschitz in each argument. Predicted variances thus differ by $O(L^2/t)$, and gains differ by the same order because measurement variance is bounded away from zero. The means differ at most $O(L^3/t)=O(1/L)$ by nonexpansion and bounded observations. This permits the actual gain to depend on its current noise.

In the fixed-scale comparison the prediction variance is at least $c'/L$ throughout the final half of the interval. Below that level measurements cost at most $2(c')^2/(R L^2)$ in variance while prediction adds at least $c/L^2$. Choose $c'$ small enough that the level is reached by halfway even from zero, and monotonicity prevents crossing back down. Thus gains are at least $c''/L$ there. The total weight of the fresh independent observations in that half is bounded away from zero by the product formula for retained weight. Conditional on the history through $n$ and the body, these comparison weights are deterministic. By Cauchy their squares sum to at least a constant over $L$, giving conditional mean squared error $\Omega(1/L)$. The $O(1/L)$ **root** mean squared difference of the two reads cannot cancel a root error of order $1/\sqrt L$ by the triangle inequality. The event itself has probability bounded below, so summing gives
$$
             \mathbb E\sum_{i\le T}\Delta_i=\Omega(T^{3/4}).
$$
This strengthens the earlier one-innovation lower bound and applies even to the current-row scales of 343. It is also an excess of this order against Bayes for a prior supported on the indicated interval. The running average of the observed facts already gives logarithmic expected total deficit, since the facts do not depend on the actions after the observed rescaling. This is a lower bound on this particular drift rule, not on greedy reads with arbitrary memory. An additive positive constant in the measurement estimate that is also subtracted in the drift balance changes the asymptotics. The theorem concerns 343, not the $10^{-12}$ variant in 344.

### Strict asymmetric absorption

One state, two acts $1,2$ and one unknown slope suffice. The mean pay is
$$
          b+\theta(a-1)-(a-1)^2/2 .
$$
Take $\theta=1$ with probability $1/4$, otherwise zero. The exact prior mean $1/4$ strictly prefers act 1. Its observations are independent of $\theta$ so the conditional slope mean never changes, even under exact updating. This is neither a sign symmetry nor a tie. To give 343 nonzero inputs, also fit the intercept with rows $(1,a-1)$, start with diagonal precision and use bounded fresh pay noise $\pm1/10$. The repeated row $(1,0)$ preserves diagonality under harmonic dropping and isotropic drift and has zero slope gain. The intercept cancels from the read's contrast. On the high body the loss is $T/2$, on the low body zero, for $T/8$ in prior expectation against perfect knowledge. With known $b$, the first-row pay laws at act 2 have disjoint supports. The Bayes value in excess of $Tb$ is exactly $\max(0,T/8-3/8)$ by partitioning histories by the first occurrence of act 2. Before it the prior has not changed, its expected deficit against perfect knowledge is $3/8$, and the continuation deficit can be zero. Delaying that occurrence by a row costs another $1/8$ in expected deficit. This calculation prices a small body and gives no act prescription. The same separation holds with an independent unknown $|b|\le1/10$ and initial estimate zero. One may choose $b=\pm1/20$ to ensure the first intercept miss is nonzero.

[OwnCoursePay.lean](OwnCoursePay.lean) checks both pathwise identities, the exact contrast, the slope inequality given first-order optimality, squared Cauchy and strong concavity, the scalar stationary numerator identity, the suffix weight inequality and absorption given zero slope gain on act 1. Matrix, stochastic, Bayes and rate arguments here are by hand. No run was done for these claims.

**Rival before testing a genuine compression.** I expect zero retained directions, a single scalar precision shared across all columns, to suffice for bounded total shortfall under the same strict gap and random block coverage. This would extend the result beyond the case where every precision direction fits. The gain might contract too slowly for a uniform polynomial exponent across bodies. I will try to get some positive exponent for each fixed body.

### The strict gap survives even with zero retained directions

Under the same bounded stationary facts, positive pooled energy, stable read and block coverage, the harmonic write with **zero slots** also makes only a finite expected number of inferior choices for a uniform positive gap. Here the entire certainty is one scalar for all features and all outputs. The proof below covers arbitrary feature dimension, the 343 floor with initial squared miss bounded below by a deterministic positive constant, and both fixed and conditional random blocks. It need not give the same exponent as full precision. I have no interpolation theorem for intermediate ranks.

Write $p_i$ for prediction variance in each direction, $R_i$ for estimated measurement variance and $d_i$ for the drift estimate. Harmonic dropping preserves covariance trace, so with $z_i=\|x_i\|^2$ the exact recursion is
$$
 g_i=\frac{p_i}{R_i+p_i z_i},\quad K_i=g_i x_i,\quad
 p_{i+1}=p_i-\frac{p_i^2 z_i}{M(R_i+p_i z_i)}+d_i .
$$
Thus $F_i=I-g_ix_ix_i^T$ is nonexpansive on every row. The norm of the coefficient error grows at most linearly even on exceptional paths, since $\|K_i\|\le 1/\|x_i\|$.

**Bounds on a dyadic interval.** For any sufficiently small $\eta>0$, from a random age with moments of all orders onward,
$$
 c/i\le p_i\le C i^{-1/4+\eta},\quad c\le R_i\le C,\quad
 |R_{i+1}-R_i|\le C i^{-1+\eta}
$$
with deterministic positive constants depending on the body. Indeed the scale estimates give $d_i\le i^{-1/2+\eta}$ eventually, with such an age by using smaller exponent slack and high moments. The measurement estimate converges to a positive constant. For the lower bound $1/p_{i+1}\le 1/p_i+z_i/R_i$. The early contribution has all moments because the proportional floor and first miss give $1/R_i\le C i$. For the upper bound on the last half of a prefix ending at $i$, the measurement decrement is at least $c_1\min(p_j^2,p_j)$. Above $i^{-1/4+\eta}$ it dominates twice the drift for large $i$. The update without drift is increasing in $p$, so this threshold cannot be crossed upwards on that half. Until the crossing downwards the decay is geometric above one, then the reciprocal grows by a positive constant per step. The initial variance on that half is at most $p_1+\sum_{j<i}d_j$, at most linear in $i$ times a random constant with all moments. Hence the crossing occurs by $i$ for all sufficiently large ages with the asserted tails.

**Short blocks in the proof only.** Partition $n,\ldots,2n-1$ for dyadic $n$ into consecutive blocks of lengths between $m=\lfloor n^{1/8}\rfloor$ and $2m$. Every block has Gram minimum at least $c m$ eventually by the exponential block tails. On every subinterval of a block, $\|\sum x_i\epsilon_i^T\|_F\le C m^{3/4}$ eventually by the bounded martingale inequality and a union bound. Both last failure ages have moments of all orders. Let $P=C n^{-1/4+\eta}$ bound the variances on the interval. Then $mP=o(1)$. For a block beginning at $j$, put $S_j=\sum p_i$ and $V_j=\sum |p_{i+1}-p_i|$ over that block.

* The product of $F_i$ on the block has norm at most $q_j=1-c_2 m p_j$. Each $p_i$ there is at least $p_j/2$ by the bound on its possible decrease. Thus $g_i\ge c_3p_j$. A unit vector moves at most $C mP=o(1)$ under any partial product. By the Gram bound the sum of the squared projections of the evolving vector onto the successive $x_i$ is still at least $c m/2$ for large $n$. The decrease in squared norm per step is at least $g_i$ times that squared projection. Taking the square root gives the claim.
* Noise added within the block, propagated up to its end, has norm at most $C m^{3/4}(S_j/m+V_j)$. Indeed $\max p_i\le S_j/m+V_j$. The variation of $g_i$ within the block is bounded by $C[V_j+(P+n^{-1+\eta})S_j]$ from the displayed formula, even with arbitrary changes of $z_i$ in its bounded range. Variation of the trailing products multiplying $g_i$ costs at most another $C P S_j$, since each factor differs from identity by at most $C p_i$. Now apply summation by parts as in (4), including the initial jump. Use $m(P+n^{-1+\eta})=o(1)$.

For any prefix of complete blocks let $w_j$ be the product of the subsequent $q$'s up to its end. The weights increase to one and $\sum w_j m p_j\le 1/c_2$ by telescoping. Put $S=\sum w_j S_j$, $V=\sum w_j V_j$. Since each drop in variance is at most $C p_i^2$, weighted telescoping gives
$$
 V\le P+2C P S,\qquad S\le 2/c_2+2m V .
$$
The first inequality sums the signed increments plus twice their negative parts. The second uses $p_i\le p_j+V_j$ on each block. Hence $S=O(1)$ and $V=O(P)$. The accumulated noise on every such prefix is at most $C(m^{-1/4}+m^{3/4}P)$. A partial block at the end costs at most $CmP$ even without cancellation.

Finally the contraction over the entire dyadic interval is at most a fixed $q<1$ since $p_j\ge c/(2n)$ and the block lengths sum to $n$. Thus at successive doublings the error is at most $q$ times the previous error plus $O(n^{-1/32})$ for small $\eta$. Iteration gives $O(n^{-a})$ for any $0<a<\min(1/32,-\log_2 q)$, also in between doublings by the prefix bound. The prefactor has all finite moments by the linear worst-case growth up to the last failure age. The separated-gap conclusion follows. This also proves the controlled sign example with no retained certainty directions, where coverage comes from the body's own transitions. None of the block sizes, constants or ages is an input to the write.

The zero-slot proof uses `weighted_variation` and `absorb` in [OwnCoursePay.lean](OwnCoursePay.lean). The probabilistic arguments, product estimates and dyadic iteration are by hand.

**Coordinate check on the network prediction above.** Even the sign of the *raw* drift balance can depend on parameter units under misspecification. Take two direct outputs $f_j(w)=c_jw_j$ with fixed positive slopes. Use two centered stationary sign series of lag-one correlations $1/5$ and $-1/5$ with independent Markov transitions between series. With no jitter the normalized rows are coordinate vectors. The projection residuals after initialization are the successive differences divided by $c_j$. The stationary mean of the raw numerator increment from each series is $2(\rho_j-\rho_j^2)/c_j^2$, by expanding its lag-one difference covariance. Thus the sum is $0.32/c_1^2-0.48/c_2^2$. Changing only $c_2$ from one to two at $c_1=1$ changes its sign without changing the output family or observed process. Clipping removes negative values. This is a diagnostic for interpreting the scale, not an explanation of the observed network score.

## After 345, belief over change. Rivals before calculating

I predict the proposed $1/n$ resolution is pessimistic for the **variance** $d$. A centered linear trend of the levels should give $1/n^2$ local resolution even in fixed space. One such trend will not estimate a fixed positive variance consistently. My rival is to retain long contrasts alongside short ones. A posterior or predictive mixture on those lived summaries may give logarithmic excess at zero and at every fixed positive change, without a declaration of which regime we are in. I expect a distinction between this claim and uniformity as $d$ tends to zero, and between averaging gains for a common mean and the actual posterior mean across filters. I expect no regular fixed-size exact posterior for the entire Gaussian record.

**Rival before reducing the posterior.** Full-record sufficient statistics probably grow linearly. Yet a posterior conditioned only on the two short balances and a long contrast can be exact for the retained information. I will try to bound its positive-drift moments by comparing the evidence in a local ball to the likelihood at truth, and its null behavior by a separate contraction estimate for the long contrast. If one contrast gives too heavy a posterior tail I will price how many independent directions the bound needs.

**Rival for a cheap write.** In the scalar feedback case I expect that averaging the *gain* needs much less posterior control at zero than estimating the variance in relative terms. A common mean with gain bounded below by the static gain needs an $O(n^{-2})$ bound on expected squared gain at stationarity. This may need only a small number of growing contrasts. I will distinguish this common read from the more expensive mixture of separately updated means.

**Rival for the long statistic.** The squared norm of the tied-down cumulative sum of levels should retain *arbitrarily high* small-ball exponents in a single real, and be writable with a fixed number of totals. That might remove the need for a hand-selected number of contrasts or any atom at all. I expect a proof using triangle inequalities rather than conditioning on the feedback inputs.

### A long balance, one pass

Use scalar $Y_i=y_i/x_i=\theta_i+e_i$, $\theta_{i+1}=\theta_i+\eta_i$, with $0<c\le |x_i|\le C$ chosen from the past, $e_i=\epsilon_i/x_i$, independent normal innovations $\epsilon_i,\eta_i$ of variances $r>0,d\ge0$. Inputs can use the whole previous observed record and independent randomness with a common known feedback law. Birth is independent of the shocks. Compare to the conditional-mean reader knowing both scales on that same life, Gaussian birth with finite positive variance independent of the scales. Loss is excess expected squared error of the level at each read. Prediction before the next measurement gives the same total up to an endpoint, since both predictors carry their posterior means forward. Bounded input factors also allow predicting the observed answer. Comparison of two policies visiting different states needs the extra arguments of the preceding sections.

Drop the initial difference against an arbitrary origin. Then $S=\sum_{i=2}^n(Y_i-Y_{i-1})^2$, $J=\sum_{i=3}^n(Y_i-Y_{i-1})(Y_{i-1}-Y_{i-2})$, $U=\sum_{i=1}^n x_i^{-2}$. With these endpoints use $d_s=(S+2J)/n$, $r_s=-J/U$. The endpoint convention costs $O(1/n)$ in every fixed moment norm. The earlier balance argument gives $O(n^{-1/2})$ errors in every such norm, uniformly over compact scale sets. Indeed all terms are polynomials in the last few bounded-moment shocks with predictable bounded multipliers. Subtract the conditional variances from the squares and group cross products by their latest shock to get martingale sums, with only a bounded number of endpoint terms.

Keep $H_i=\sum_{j\le i}Y_j$ and the three running totals $\sum H_i^2,\sum i H_i,\sum i^2$ (the last is known from age). Form
$$
 Q_n=\sum_{i=1}^n(H_i-iH_n/n)^2,\qquad
 A_n=\frac{(n^2-1)(2n^2+7)}{180},\qquad D_n=Q_n/A_n.
$$
The expression for $A_n$ is the trace of the square of the tied-down covariance $K_{ij}=\min(i,j)-ij/n$, $1\le i,j<n$. Indeed each drift increment $\eta_j$ contributes $-K_{ij}$ to the tied-down sum. Thus $\mathbb E Q_n=d A_n+r\sum_j \mathbb E[x_j^{-2}]\sum_i(1_{j\le i}-i/n)^2$ by martingale orthogonality, also with feedback. For direct observations the second term is $r(n^2-1)/6$. The formula follows by summing the diagonal squares and twice the strict triangle, or summing $j^2(n-i)^2/n^2$ for $j\le i$ with diagonal counted once. This adds only **three scalar totals** beyond age and the short balances. A numerically centered equivalent uses $B_i=H_i-iH_n/n$ at the present age, $Q=\sum B_i^2$ and $L=\sum i B_i$. When the running average increases by $a$, every old $B_i$ changes by $-ia$, and the new one is zero. Hence update $Q\gets Q-2aL+a^2\sum i^2$, $L\gets L-a\sum i^2$ using the old sums. The running average itself is the third number.

**Checks of the scale.** At $d=0$, $\|D_n\|_p=O(n^{-2})$ for every finite $p$, since each tied-down measurement sum has norm $O(\sqrt n)$ by bounded predictable Gaussian variances. For fixed $d>0$ the level of $D_n$ is order $d$, with fluctuations that need not vanish. Yet for every fixed $p$,
$$
 \Pr_{d,r}(D_n\le d/u)\le C_p u^{-p},\qquad
 1\le u\le\sqrt{d n^2},\quad d n^2\ge 1
$$
for bounded $r,d$ and large enough $n$ depending on $p$. To see this, separate the drift and measurement vectors before taking the squared norm. In units $\sqrt{d A_n}$, the measurement vector has $L^k$ norm $O_k((dn^2)^{-1/2})$. Its chance of exceeding $1/\sqrt u$ is $O_k(u^{-k/2})$. For the drift alone, $K$ has eigenvalues $[4\sin^2(\pi j/(2n))]^{-1}$ by multiplying by the tridiagonal second difference and using the sine addition formula. Each of the first fixed $k$ eigenvalues is at least $n^2/(\pi k)^2$. Independent normal coordinates of the drift therefore give probability at most $C_k u^{-k/2}$ of norm at most $2/\sqrt u$ in these units. Take $k\ge2p$. No conditioning on the input sequence or independence between the two vectors is used.

**Local price.** No record, even with unbounded memory, resolves the variance on a uniformly finer local scale. At fixed $r$, condition on the same initial level. Integrate over an independent path of normal displacements of variance $d$ per step in the alternative likelihood. Jensen's inequality gives pointwise
$$
 \log (p_{d,r}/p_{0,r})\ge -d\sum_i (i-1)x_i^2/(2r)\ge -C^2dn(n-1)/(4r).
$$
The inputs on a record are fixed when evaluating both likelihoods, even for feedback. The same inequality holds after integrating over the common birth law. For $d=c_*/n^2$ with fixed $c_*>0$, the two laws thus overlap by at least a positive constant. The sum of absolute estimation errors integrated under the two laws is at least their separation times that overlap. This prices a neighborhood of zero, not pointwise risk on the single known body $d=0$. For the standard deviation $\sqrt d$ the matching scale is $1/n$.

**Rival for pay before deriving the posterior.** I expect an ordinary Bayes posterior on just $(S,J,U,Q)$ to achieve all fixed moment rates for $d$ without an atom, or with a genuine atom at zero. I expect its likelihood to be computationally costly under feedback. I will compare it to a cheap continuous approximation using the maximum-entropy law for a scale with a given mean.

### An honest posterior for just the retained evidence

Allow a proper bounded prior density on a compact rectangle $[0,d_{\max}]\times[r_{\min},r_{\max}]$, $r_{\min}>0$, with a positive lower bound locally at the truth. It may also have an atom on $d=0$ with a bounded conditional density for $r$ bounded below by a positive constant near the true noise. These are conditions for this theorem, not ranges required by the inexpensive rule below. Use the exact conditional law $\Pi_n$ of $(d,r)$ given the four retained statistics and age. This is a posterior for the information in the statistics, not the posterior for all previous observations. At each age the statistics can be updated directly. The recursive state includes the preceding level and difference and the auxiliary running totals above. Their joint likelihood in general depends on the feedback law. This argument gives an existence and memory result. It does not give a cheap evaluation of that likelihood, and proposes no integration by drawing trajectories.

Write $(d_*,r_*)$ for the truth and $a_n=n^2$ at $d_*=0$, $a_n=\sqrt n$ otherwise. For every fixed finite $p$,
$$
 \mathbb E_*\int \left(a_n|d-d_*|+\sqrt n|r-r_*|\right)^p\,d\Pi_n=O_p(1),
 \tag{5}
$$
where the bound is deterministic with a constant depending on $p$ and the body. Here are details to avoid attributing a full-likelihood rate to a lossy summary without proof.

1. Put $v_n$ equal to prior mass of the unit box in the two scaled coordinates, using a sufficiently small fixed radius. On this box the inverse first moment under the truth of each likelihood ratio against truth is uniformly bounded for large $n$. At positive drift reveal the initial level, latent increments and observation errors in the comparison. For one centered normal of true variance $v$ and alternative $w$ the inverse moment is $w/\sqrt{v(2w-v)}$ for $2w>v$. The product over observations and increments is bounded because $|w-v|=O(n^{-1/2})$ and the log has zero first derivative at equality. At zero drift first compare $(d,r)$ to $(0,r)$ by the pathwise Jensen bound, then compare noise alone by the normal calculation. Passing to a statistic takes conditional expectations of likelihood ratios and can only improve this inverse bound by convexity. Averaging over the box preserves it too.
2. Let $R$ be a dyadic radius at least a fixed large constant. The shell with maximum scaled coordinate between $R$ and $2R$ has prior mass at most $C R^2 v_n$. For an atom at the null and positive truth, a shell reaching the atom already has $R\ge c\sqrt n$, which suffices. At positive truth use the event that both short estimates are within $R/(3\sqrt n)$ of truth. Its complement at truth and its probability anywhere on the shell are $O_k(R^{-k})$ for every $k$ by the moment bounds. At zero use the same test for $r_s$ and require $n^2D_n\le\sqrt R$. The null tail is again of every polynomial order. For alternatives with $n^2d\ge R$, this last event implies $D_n\le d/\sqrt R$ and the small-ball bound applies. These events are proof devices only.
3. Let $L_B$ be the prior integral of summary likelihood ratios on a shell, $L_0$ the prior **average** ratio on the local box and $E$ the event in step 2. Posterior shell mass is at most $\min(1,L_B/(v_n L_0))$. Its expectation is at most
$$
 \Pr_*(E^c)+
 \left(\mathbb E_*[1_E L_B]/v_n\right)^{1/2}
 \left(\mathbb E_*[1/L_0]\right)^{1/2}
$$
by Cauchy. The first expectation in parentheses is at most $C_k R^{2-k}$ by integrating the shell probabilities from step 2. Summing with weights $(2R)^p$ proves (5).

The distinction between retained and full evidence is substantive. Even with direct observations, known noise and Gaussian independent increments, the differences alone have covariance $dI+rL$ with $L$ tridiagonal, diagonal two and neighboring entries minus one. Its eigenvalues are distinct. The log likelihood depends on the squared projections $z_j^2$ in that basis through $\sum z_j^2/(d+r\lambda_j)$. The likelihood ratio for two difference records is independent of $d$ only when every squared projection agrees, by distinct poles. Thus a continuous pointwise likelihood-sufficient summary for this experiment must be one-to-one on the positive orthant of the transformed record, requiring at least $n-1$ real coordinates by invariance of domain. This statement excludes arbitrary discontinuous encodings and concerns exact sufficiency, not the smaller summary needed for rates.

### What averaging the gain buys

Keep **one** posterior mean $m$ of the level in the working filter and one working variance $p$, initialized by the birth law. The previous row's scale belief supplies, for the new known $x_i$,
$$
 R=r/x_i^2,\qquad k(d,r)=\frac{p+d}{p+d+R},\qquad
 K_i=\int k\,d\Pi_{i-1},\qquad
 m\gets m+K_i(Y_i-m),\qquad p\gets\int R k\,d\Pi_{i-1}.
 \tag{6}
$$
Omit movement before the first observation. This is a common-state approximation, **not** the posterior mean obtained from a separate filter for each parameter. In particular it does not propagate the between-mean variance of an exact mixture. A precise conditional-mean claim for the whole record would be wrong. The result is a pay guarantee for (6). The scales can depend on every earlier noise, and $K_i$ is predictable before the current observation.

At $d_*>0$ the earlier scalar tracking proof applies directly. At the true scales, the map $p\mapsto R(p+d_*)/(p+d_*+R)$ contracts uniformly since $R$ is bounded and $d_*>0$. Moving the scales costs at most $|d-d_*|+|r-r_*|/x_i^2$ by the two derivatives. Hence the difference from the oracle variance, and then the difference of the gains, are $O(i^{-1/2})$ in each fixed moment norm by (5). The new oracle innovation is centered with uniformly bounded conditional second moment. The mean difference $b_i$ from the oracle obeys
$$
 b_i=(1-K_i)b_{i-1}+(K_i-K_i^*)\nu_i.
$$
The new term has second norm $O(i^{-1/2})$. Outside probability $O(i^{-8})$ the old multiplier is bounded below one by a fixed margin, by the sixteenth moment bound. Its exceptional contribution to the second norm is $O(i^{-1})$ by Hölder and the crude fourth norm $O(i)$ from summing innovations. Thus $\mathbb E b_i^2=O(1/i)$. Conditional orthogonality identifies this as the exact excess risk.

At $d_*=0$, let $R_-,R_+$ be uniform positive bounds on the measurement variances across the belief and rows. Put $F_R(p)=Rp/(p+R)$ and $\bar d_i=\int d\,d\Pi_{i-1}$. Then $p_i\le F_{R_+}(p_{i-1})+\bar d_i$. Start halfway through a prefix with arbitrary variance. Iterating $F_{R_+}$ alone leaves at most $R_+ /\lfloor i/2\rfloor$ by adding reciprocals, and each added drift costs at most itself. Hence $\|p_i\|_k=O(1/i)$ for every fixed $k$ by (5). The normalized mean error $u_i=(m_i-\theta)/p_i$ satisfies
$$
 u_i=\alpha_i u_{i-1}+\beta_i e_i,\quad
 \alpha_i=(1-K_i)p_{i-1}/p_i\in[0,1],\quad
 \beta_i=K_i/p_i\le1/R_- .
$$
Indeed $R k=(p+d)(1-k)\ge p(1-k)$ pointwise. By conditional centering and the Gaussian fourth moment, $\mathbb E u_i^2=O(i)$ and $\mathbb E u_i^4=O(i^2)$ by induction. Cauchy gives $\mathbb E(m_i-\theta)^2=O(1/i)$. Thus the common reader costs **at most logarithmic total excess at both zero and each fixed positive drift**. This is total error at zero and excess over the known-scale reader at positive drift. The earlier integrated lower bound for positive drifts forces logarithmic worst-case excess there. A uniform logarithmic constant through all shrinking positive drifts has not been shown.

**Rival before making (6) cheap.** Enforce the original total $nd+2Ur=S$ inside the belief. Then only one scalar density is needed. I expect a product of an exponential long-balance law and a normal short-balance law, restricted to the feasible interval, to have the same moment orders as (5) despite using overlapping evidence. The main danger is tiny predicted noise at the upper endpoint. I will check that separately.

### A computable version with one continuous density

Once the first difference exists put $s=S/n$, $b=d_s$, $D=D_n$ as above. The following is a **generalized belief**. It is not a factorization of the true likelihood. No atom, switch, candidate drift list or tuned time scale is needed.
$$
 \boxed{\quad
 \pi_n(d)\ \propto\ \exp\!\left(-\frac dD-\frac{n(d-b)^2}{4s^2}\right),\qquad
 0\le d\le s,\qquad r(d)=\frac{n(s-d)}{2U}.
 \quad} \tag{7}
$$
Use (6) with this law, formed before seeing the next label. For a defined start before a difference exists one can initialize the level at its first observation, use the running average until the first difference arrives and take any finite nonnegative working variance there, including zero. $Q,S>0$ almost surely from the first difference under the stated noise assumption. In the deterministic all-identical case they both vanish and the fitted scale law collapses to zero, outside the positive-noise theorem.

The first factor is the maximum-entropy density on nonnegative change with mean $D$ before the feasibility restriction, since relative entropy to that exponential is nonnegative. The long estimate has only $O(n^{-2})$ upward bias, which supplies a nonzero uncertainty scale even on a stationary body. The second factor treats the short balance as a noisy estimate with variance $2s^2/n$, matching the asymptotic $8r^2/n$ for direct observations at zero. Elsewhere this is an approximation. These choices are not uniquely forced. Any fixed positive multiple in that short variance gives the rates below. The restriction and $r(d)$ enforce the observed total exactly. There is one truncated normal with center $b-2s^2/(nD)$ and variance $2s^2/n$ before truncation. The two expectations in (6) are deterministic scalar integrals over this same law, not draws or separate training paths. For implementations the density can be evaluated relative to its constrained maximum. The results below are for exact integrals.

**Proof of the two moment orders for (7).** All moment statements are for sufficiently large age depending on the requested fixed power. Constants may depend on the body.

* $s$ and $1/s$ have bounded moments of each fixed order. The upper claim follows directly from the increments. For the lower tail each difference conditional on the history including the current latent level has a density bounded by a fixed constant, since the measurement variance is bounded below. Iterating the resulting density bound and using the volume of a ball of squared radius $nz$ in $n-1$ dimensions gives $\Pr(s<z)\le(C\sqrt z)^{n-1}$ for small $z$. Also $S\le16Q$, since each difference is a second difference of the tied-down sums, including the two zero endpoints. Hence $D\ge c s/n^3$.
* At zero, put $\sigma^2=2s^2/n$. For the density (7),
$$
 \bar d\le C D\left(1+(b_+/\sigma)^2\right).
$$
If $b\le\sigma^2/(2D)$ the ratio to an exponential of mean $2D$ is decreasing on the half-line, including truncation. Thus $\bar d\le2D$. Otherwise a normal centered at most at $b$ restricted to positive values has mean at most $b+C\sigma$ for $b>0$, and upper truncation only reduces it. Use $\sigma^2<2Db$. The balance errors and the lower-tail bound on $s$ give bounded moments of $b/\sigma$ at zero. Thus $\|\bar d\|_p=O(n^{-2})$ by Hölder. The same argument for any fixed positive integer power gives $\mathbb E\int d^k\,d\pi_n=O_k(n^{-2k})$ by exponential and truncated normal moments.
* At fixed positive drift, $1/D$ has bounded moments of every fixed order. The small-ball bound controls levels up to $u=\sqrt{dn^2}$. Beyond this, use the deterministic $1/D\le C n^3/s$ and Hölder on the event of probability smaller than any negative power at that cutoff. Therefore the shift $\sigma^2/D$ is $O(1/n)$ in every fixed moment norm. The distance from the shifted center to the true $d$ is $O(n^{-1/2})$ in those norms, and $s-d$ is bounded below by a positive constant except with probability of every negative polynomial order by the short estimates and bounded inputs. On the event the center is inside the interval, truncation only reduces absolute centered moments of the normal (the retained fraction of the two signs decreases with radius). On its exceptional complement bound by $s+d$. This proves the positive-drift rate. Finally $r(d)-r_*=r_s-r_*+n(b-d)/(2U)$ gives the claimed noise rate at both truths.

**Endpoint control for (6).** At positive drift the former proof needs no support bounds on the estimates. Differences of variance updates are controlled by the derivative bounds, and gain differences by local smoothness near the truth and the trivial bound one away from it. At zero, use $R\le C s$ for each belief. On the last half of a prefix the maximum of $s$ has bounded moments, since $s=d_*+2r_*U/n+O_{L^k}(n^{-1/2})$ for arbitrarily high $k$. Thus the same halfway comparison gives $\|p_i\|_k=O(1/i)$.

For a lower bound on $p_i$, in coordinate $v=d/s$ the absolute log derivative of (7) is bounded by $C n^3$, since $|J|\le S$ and $D\ge c s/n^3$. Its normalized density is at most $C' n^3$ by integrating a one-sided interval of length $c'/n^3$ from a mode. Therefore $\int\min(v,1-v)\,d\pi_n\ge c''/n^3$. Pointwise $R k\ge\min(d,R)/2$, giving $p_i\ge c s/n^3$ for $i=n+1$ independent of the previous variance. On $v\le1/2$ one also has $R\ge c s$, hence
$$
 \beta_i\le C/s+C n^3\pi_n(v>1/2)/s .
$$
At zero this has bounded fixed moments by the arbitrarily high posterior moment bounds for $d$ and inverse moments of $s$. In the normalized-error proof $\beta_i$ is predictable. In the fourth-moment recursion the mixed term is at most $C(\mathbb E u_{i-1}^4)^{1/2}$ by Cauchy, still giving $O(i^2)$. Start this argument at a fixed sufficiently large index to have the needed inverse moments. The mean then has finite moments by convexity of all preceding updates, and the variance lower bound at that index suffices. This proof index does not change any update. Thus (7) also achieves logarithmic excess at both truths under scalar feedback. In particular this result needs no unknown numerical prior bounds.

**What was essential.** A posterior is sufficient but the point/nonpoint diagnosis is too strong. Even replacing (7) by its two means in (6) has the same orders. The zero-drift proof uses the small $O(n^{-2})$ mean change and the same endpoint bounds (or concavity of $Rp/(R+p)$ for the variance lower bound). The failure in 343 is that its raw evidence resolves only $n^{-1/2}$ in change and passes its positive excursions to certainty. The long balance is the new information. At fixed positive drift the short balances stay essential to the argument. I have no lower bound of three additional registers among arbitrary online encodings.

**Rival before extending to shared matrix facts.** With predictable vector inputs I expect tying down the *score* by the final least-squares solution to restore the long balance without observing coefficient levels. The obstacle is that the weights of the walk can be chosen by feedback. I expect uniform block coverage to prevent hiding the walk. I also expect that one full shared covariance can average the gains in (6) without paying a new power of time, although the matrix analogue of the normalized mean recursion need not contract in Euclidean norm. I will use the posterior covariance as the metric.

### One shared matrix

Use $M$ inputs, $q$ simultaneous outputs, common scalar noise and drift after a fixed whitening of output units. Let the coefficient matrix walk by independent normal entries of variance $d$ and the observations have independent normal errors of variance $r$ after whitening. Birth columns are independent Gaussian with common positive definite covariance, independent of the shocks and scales. Feedback uses only observed history and independent randomness. This also describes a known correlated output shape shared by all three covariances. For a supplied fixed linear use of the outputs one may instead take that contraction at the outset, provided the conditional model for the contracted observation given **all** feedback inputs and data holds. Using a single common ratio for arbitrary unequal output ratios is still subject to the earlier sharing price. Assume fixed dimension, bounded nonzero input norms bounded away from zero and a uniform positive Gram bound on every fixed-length block as in 341. Inputs are predictable. This section uses **full shared certainty**, with no assertion for the harmonic truncation.

Use the two 343 projection vectors per output and pool their $S,J$ by averaging. Take $s=S/(Mn)$ and $b=(S+2J)/(Mn)$, $r_s=-J/U$. The fixed-block projection argument gives the short rates with all fixed moments, uniformly on compact sets of scales. For the long balance put
$$
 G_i=\sum_{j\le i} x_j x_j^T,\qquad B_i=\sum_{j\le i} x_j y_j^T,\qquad
 W=G_n^{\dagger}B_n,\qquad Q=\sum_{i\le n}\|B_i-G_i W\|_F^2 .
$$
Use normalized $x_j,y_j$ divided by $\|x_j\|$ together here if desired. This changes only bounded factors in the proof. Besides $G_n,B_n$, keep $\sum G_i^2,\sum G_i B_i,\sum\|B_i\|_F^2$. Expanding the square computes $Q$ from these totals. Thus the long evidence uses $O(M^2+Mq)$ numbers. It is not free when the old certainty has only a few directions. For direct scalar observations it reduces to the preceding bridge. Normalize $D=Q/(q M A_n)$ for unit rows. The constant is exact in the scalar unit case only. The rate proof requires only the order $n^4$ normalization.

**Why feedback cannot hide the long displacement under block coverage.** At zero, writing $E_i=\sum_{j\le i}x_j\epsilon_j^T$, the residual equals $E_i-G_iG_n^{-1}E_n$ once the Gram is invertible. The norm of each noise sum is $O_{L^p}(\sqrt n)$ and the matrix multiplier is uniformly bounded. Thus $D=O_{L^p}(n^{-2})$. At positive $d$ write $Z_i=\Theta_i-\Theta_1$, $V=W-\Theta_1$. Suppose $D\le d/u$ for $1\le u\le\sqrt{dn^2}$. For any $k$ fixed disjoint subintervals around distinct fixed interior times $t_j=\lfloor j n/(k+1)\rfloor$, take length $h=\lfloor n u^{-1/4}\rfloor$ times a small constant depending only on $k$, rounded to integers. These lengths go to infinity uniformly in the indicated range. Within the first and last quarters of each interval there are endpoints with residual norm at most $C_k n^2\sqrt{d/(uh)}$ by the bound on the sum of squares. On the block between them the Gram minimum is at least $c h$. Subtract the two residuals and use bounded inputs to get
$$
 \frac{\|Z_{t_j}-V\|_F}{\sqrt{dn}}
 \le C_k\left[u^{-1/2}(n/h)^{3/2}
 +\max_{i\text{ in interval}}\frac{\|Z_i-Z_{t_j}\|_F}{\sqrt{dn}}
 +\frac{\max_{i\le n}\|E_i\|_F}{h\sqrt{dn}}\right].
$$
The first term is $O_k(u^{-1/8})$. The second has every fixed moment norm $O_k(u^{-1/8})$ by Gaussian walk scaling and the maximal inequality. The last has moment norms $O_k(u^{1/4}/\sqrt{dn^2})=O_k(u^{-3/4})$. Thus outside a set of probability $O_{k,p}(u^{-p})$ all $k$ values are within $C_k u^{-1/16}$ in scaled units of the **same** matrix, by taking high moments. Their $k-1$ consecutive differences contain independent centered scalar normals with variances bounded below in these units. The probability all are that small is at most $C_k u^{-(k-1)/16}$. Taking $k$ large for the desired power proves the same small-ball result. Only the proof uses intervals. At zero the likelihood comparison uses the same Jensen argument with total expected squared displacement $qd\sum_i(i-1)\|x_i\|^2$. At positive drift the full-data normal ratios merely have more factors. Hence the coarsened posterior theorem (5) extends to the shared matrix.

**Expected-gain result in matrix form.** For the compact-prior coarsened posterior, use the old common matrix $P$ and take posterior expectations over
$$
 C=P+dI,\quad K=Cx/(r+x^TCx),\quad F=I-Kx^T,\quad H=FC .
$$
Write $P_i=\mathbb E_\Pi H$, $\bar K_i=\mathbb E_\Pi K$ and update all means with $\bar K_i$. All scales are based on observations through the preceding row. Expectations here condition only on the retained evidence. The same theorem holds for any other approximate belief with (5) supported inside fixed true model bounds $0\le d\le d_{\max},\ 0<r_{\min}\le r\le r_{\max}$. This is a sufficient assumption on the belief, **not** a requirement to clip estimates to numerical bounds in the scalar method.

Here are details for the matrix price. Let $\bar F_i=I-\bar K_i x_i^T$. The identity
$$
 H=F P F^T+dFF^T+r KK^T
$$
gives $P_i\succeq\bar F_iP_{i-1}\bar F_i^T+r_{\min}\bar K_i\bar K_i^T$ by convexity of the quadratic forms. In particular the old error contracts weakly in the norm from $P_i^{-1}$ and a new unit of noise adds at most $1/\sqrt{r_{\min}}$ in this norm. Also $P_i^{-1}\preceq P_{i-1}^{-1}+x_ix_i^T/r_{\min}$ by the inverse formula before averaging. The forward covariance is bounded above by applying the same Kalman update at $\bar d_i,\bar r_i$ by concavity. Indeed in each direction the posterior variance is the infimum over scalar multipliers of the observation of a quadratic cost affine in the covariance and noise inputs. This update preserves covariance order. Iterating from any old covariance and keeping the **realized** inputs and scales fixed in the algebra gives an upper bound on any final directional variance from the error cost of a linear estimate on the last $m$ rows. This is the least-squares property obtained by successive elimination of scalar innovations, with no assumption that the actual adaptive conditional law equals a fixed-design experiment. In particular ordinary least squares on those rows eliminates the starting level, has noise cost $O(1/m)$ under block coverage and pays at most $C\sum_{j\text{ in tail}}\bar d_j$ for drift. Each intervening increment has multiplier bounded by the inverse tail Gram times a partial Gram, of bounded norm. With $m$ a fixed covering block this gives a deterministic uniform upper bound. At zero use the last half instead and (5) to get $\|P_i\|_{L^p}=O(1/i)$ for every fixed $p$.

For $d_*=0$ write $u_i=P_i^{-1}(m_i-\Theta)$, with $m_i$ the full mean matrix. Its old multiplier is
$$
 P_i^{-1}\bar F_i P_{i-1}
 =I-\bar d_i P_i^{-1}+P_i^{-1}\mathbb E_\Pi[dK]x_i^T.
$$
The final term has $L^p$ norm $O(i^{-2})$ since $\|P_i^{-1}\|\le Ci$, $\|K\|\le C(\|P_{i-1}\|+d)$ and (5) supplies all fixed moments. The middle subtraction has norm $O_{L^p}(1/i)$ and is positive semidefinite before subtraction. Thus the old multiplier has norm at most $1+i^{-3/2}$ except on a predictable event of probability smaller than any inverse power. The noise multiplier $P_i^{-1}\bar K_i$ has bounded $L^p$ norms by the same estimates. On exceptional events all needed moments of $u_i$ grow at most polynomially by the preceding metric contraction with bounded noise multiplier in that metric and the inverse bound. Hence Hölder makes their contribution summable to any fixed power. Expanding the conditional fourth power of the Frobenius norm of the new error, odd noise terms vanish and Cauchy bounds the mixed term. With $a_i=\mathbb E\|u_i\|_F^4$ this gives $a_i\le(1+C i^{-3/2})a_{i-1}+C\sqrt{a_{i-1}}+C$. The finite product and induction give $a_i=O(i^2)$. As in the scalar proof $\mathbb E\|m_i-\Theta\|_F^2=O(1/i)$.

For $d_*>0$, write $H_i^*(P),F_i^*(P)$ for the covariance and error map evaluated at the true scales. The exact difference formula is
$$
 H_i^*(P)-H_i^*(Q)=F_i^*(P)(P-Q)F_i^*(Q)^T ,
$$
by subtracting the two inverse formulas. All evaluated matrices and gains are bounded. The one-step error $P_i-H_i^*(P_{i-1})$ and the corresponding gain error at the same argument are $O_{L^p}(i^{-1/2})$ by (5) and smoothness. At the true scales $F_i^*(P) P F_i^*(P)^T\preceq \gamma H_i^*(P)$ for $\gamma<1$ since $P\preceq\gamma(P+d_*I)$ for uniformly bounded $P$. The true update is also uniformly positive definite. Thus for a sufficiently small fixed tolerance on the one-step errors, $F_i^*(P_{i-1})$ and $\bar F_i$ both contract by a fixed factor below one in the successive $P_{i-1}^{-1},P_i^{-1}$ metrics. For the oracle the same holds without tolerance. Over the last half-prefix all tolerances hold except on an event smaller than any inverse polynomial by the high moments. The product bounds in Euclidean norm then decay geometrically, starting one row inside that half so both endpoint metrics have bounded condition. Apply the difference formula to telescope the covariance errors with a geometric weight on each one-step error. On the exceptional event use bounded covariances. This proves $O_{L^p}(i^{-1/2})$ for the full covariance difference and hence also for the gain difference. The mean difference follows from the same geometric products applied to gain differences times oracle innovations. On the exceptional event the metric contraction and $\|P_i^{-1}\|\le Ci$ give polynomial moment bounds also with drift, sufficient by Hölder. Orthogonality gives logarithmic total excess.

[LongBalance.lean](LongBalance.lean) checks the three-total recentering identities, exact triangle normalization, normalized scalar inequality, reciprocal update and shifted normal kernel. The statistical and matrix results are by hand. The exact posterior costs unknown computation under feedback. The explicit formula (7) and its endpoint proof above are scalar. For the matrix case the long score is directly computable and the expected-gain theorem as stated uses a bounded model support. I have not established the same endpoint control for unrestricted matrix quadrature at singular early rows.

**Rival for a cheap bounded-model matrix belief.** I expect the endpoint issue above to disappear on a supplied physical prior rectangle. Enforcing $ndM+2Ur=S$ exactly can leave the rectangle empty. Instead use both short estimates with their own sampling uncertainties inside the prior. The price is a genuine prior support assumption, not a hand-set decision threshold.

For the stated rectangle, take the uniform density on it times
$$
 \exp\!\left(-d/D-\frac{n(d-b)^2}{4s^2}
                 -\frac{n(r-r_s)^2}{2(S/U)^2}\right).
$$
Use the short terms when defined and the long term once $Q>0$ is available. This is a pair of independent truncated normal integrals for this approximate belief. The dependence of the three summaries prevents calling it the exact posterior. It satisfies (5). Indeed $s$ and $S/U$ are between fixed positive constants outside events smaller than every inverse polynomial by the short moments. On that event the ordinary truncated normal argument bounds the noise error by $|r_s-r_*|+O(1/\sqrt n)$ in every conditional moment norm. To see the bound when a center lies outside the interval, the distribution of distance from its nearest endpoint is stochastically dominated by a half-normal of the untruncated scale by the decreasing density ratio. For positive $d_*$ the event $D<n^{-1/2}$ is smaller than every inverse power by the matrix small-ball bound, so the center shift is $O(1/\sqrt n)$ on its complement. At zero use the same exponential argument as (7). Exceptional events cost at most the finite parameter diameter. This gives a directly evaluable matrix version under the support assumption. Integrating the gain and covariance still uses one common mean and one common covariance. It requires neither retained past rows nor a bank of filters.

**Rival for necessity.** I expect *any* nonlinear rereading of $(S,J,U)$ alone to retain the $n^{-1/2}$ local lower bound at zero, even though a few more registers beat it. A weak central limit argument alone would not prove this, since small-scale structure might still separate the laws. I will check density overlap for those particular retained totals.

Take $x_i=1$, known $r>0$ and the difference convention above. Here $U=n$ is deterministic. Put $c_j=\cos(\pi j/n)$, $\lambda_j=2-2c_j$. In the orthogonal sine coordinates already used for the tridiagonal covariance,
$$
 (S,J)=\sum_{j=1}^{n-1}(1,c_j)(d+r\lambda_j) Z_j^2
$$
with independent standard normal $Z_j$. This follows since the quadratic form for $J$ is $I-L/2$. Compare $d=0$ and $d=h/\sqrt n$ for any fixed $h>0$. Subtract the **same** null expectation, then divide the pair by $\sqrt n$. The means converge to $(0,0)$ and $(h,0)$. Both centered laws converge to a common nonsingular Gaussian by expanding the independent characteristic functions to second order. The limiting covariance is twice the integral on $[0,1]$ of the outer product of $(1,\cos(\pi u))$ times $[2r(1-\cos(\pi u))]^2$, positive definite because its directions span. The sum of third absolute moments after normalization is $O(n^{-1/2})$.

For frequency $t\in\mathbb R^2$, each factor has modulus
$$
 [1+4(d+r\lambda_j)^2(t_1+c_jt_2)^2/n]^{-1/4}.
$$
A fixed positive fraction of indices have $\lambda_j$ bounded below and $|t_1+c_jt_2|\ge c\|t\|$, uniformly in $t$. For instance choose small intervals around $c_j=0$ and $c_j=-1/2$. At least one works by linear independence of the two central directions. Thus the product is bounded by $(1+c'\|t\|^2/n)^{-c''n}$, dominated for all $n\ge N$ by the expression at sufficiently large fixed $N$, integrable in two dimensions. Fourier inversion and dominated convergence give uniform convergence of densities, hence convergence in total variation by tightness. The limiting pair of normal densities has positive overlap. Therefore the worst of the two expected absolute errors in estimating $d$ from just $(S,J,U)$ is at least $c_h/\sqrt n$. For the same pair of alternatives the proof-only event $D>1/n$ separates them with both errors smaller than every inverse polynomial. At the null this follows from the moment bound. Under the alternative use the small-ball bound with $u=h\sqrt n$. This proves an actual local separation between these summaries and the long balance. It does not claim the same lower bound for arbitrary states carrying other information, nor a pointwise lower bound against the estimator that always says zero.

**Evaluating the shared update.** Once per observed row put $v=Px$, $z=x^Tv$, $l=x^Tx$ and compute three scalar moments $I_j=\int d^j/(r+z+ld)\,d\Pi$ for $j=0,1,2$ and $\bar d=\int d\,d\Pi$. Then
$$
 \bar K=I_0 v+I_1 x,\qquad
 P^+=P+\bar d I-I_0 vv^T-I_1(vx^T+xv^T)-I_2 xx^T .
$$
Thus quadrature involves only scalar integrands. The same expansion works on the single-variable density (7) in one dimension. If using only the means of (7), the mean of $d$ is $m+\sigma[\phi(-m/\sigma)-\phi((s-m)/\sigma)]/[\Phi((s-m)/\sigma)-\Phi(-m/\sigma)]$ with $m=b-\sigma^2/D$ and $\sigma^2=2s^2/n$. Here $\phi,\Phi$ are the standard normal density and distribution function. This identity is ill-conditioned in the tails if evaluated by literal subtraction. The precision claim is mathematical, not a floating-point test.

## After the long-balance run, rivals before calculation

I predict the lead is right about the long contrast and the short estimate leaving an intermediate range. For direct Gaussian observations I expect full-likelihood information of order $n/d^{3/2}$ at unit measurement noise when $n\sqrt d\gg1$ and $d$ is small. This should buy order $1/n$ excess per prediction at that age. My rival to a permanent bank of scales is a single running read whose own correlation or variance identifies the right response time. I expect pooling independent copies to reduce the relative long-balance fluctuations but not to replace the time information for a fixed number of copies. I will check the run's gain and variance conventions first.

**Rival for the missing scale.** Differencing has exact diagonal covariance in sine frequencies. In the intermediate range I expect the low-frequency covariance trace of the long balance to have an effective sample size of order one, whereas the full record contains order $n\sqrt{d/r}$ usable contrasts. I will try to make those contrasts by a recurrent filter at its own estimated gain and use predictable martingale identities, not assume that substituting a gain estimated from the same data preserves independence.

**Rival for a uniform pass.** Use the old fluctuating $D$ as a pilot only. A delayed gain of order $\sqrt{D/r}$ has the right positive and negative moments even though it never settles relatively. I predict a quadratic energy identity for a second recurrent trace can extract $d$ from every row with martingale error of order $(d/r)^{3/4}r$ per row. Accumulate with inverse-noise weighting so the same identity works when the effective gain falls like $1/i$.

**Rival for prices from the new balance.** If $k_i$ is a predictable pilot, $q_i=1-k_i$, start $z_i=q_i z_{i-1}+Y_i-Y_{i-1}$, $u_i=q_i u_{i-1}+z_{i-1}$. I expect the hidden energy $w_i^2+(q_i^{-1}-q_i)w_i u_i$ with $w_i=z_i-\epsilon_i$ to give a sharp estimate through the observed product $z_{i-1}u_{i-1}$. I will also try to turn this estimate into a uniform logarithmic pay result for one mean, not just a rate for estimating $d$.

### What 347 measures

I read `long_balance_v1.py`. The proposed diagnosis fits the equations. Two implementation qualifications matter. It includes the first difference from zero, an endpoint change, and the law is integrated on a **fixed** grid of shares, with a positive floor on $D$. Neighboring positive grid values have ratio $10^{0.15}\simeq1.41$. At a fixed positive interior ratio that does not coincide with a grid point, a narrowing Gaussian will eventually put nearly all grid mass on a neighboring point. Even when the continuous rule is consistent the finite grid need not be. At zero a positive floor on $D$ also changes the limiting rate. Neither observation establishes the cause of the particular measured excess. I did not rerun it.

For direct observations let $\ell=d/r$ with $r$ the measurement variance, and write $g$ for the stationary level gain. It solves $g^2/(1-g)=\ell$. Use $0<\ell\le1$ for uniform comparisons, so $g\asymp\sqrt\ell$. In the regime $ng\to\infty$ the tied-down displacement dominates measurement noise in the long balance. The eigenvalues in the preceding proof give
$$
 \frac{D_n}{d}\ \Longrightarrow\ \frac{90}{\pi^4}\sum_{j\ge1} Z_j^2/j^4,
 \qquad \operatorname{var}(D_n/d)\to \frac{2\sum j^{-8}}{(\sum j^{-4})^2}=\frac{12}{7}.
$$
Here the $Z_j$ are independent standard normals, convergence also holds in moments by summable eigenvalue bounds, and $12/7$ follows from the fourth and eighth reciprocal-power sums. This is only $7/6$ independent squared normals in equivalent variance. When also $\sqrt n\ell\to0$, the short Gaussian factor in (7) is nearly constant across any fixed multiple of $D_n$, since its center is $O_P(r/\sqrt n)$ and its width is of this order. Its ratio to the value at zero is bounded in probability even at the maximum. The exponential tail in $d'/D_n$ then shows the continuous posterior mean divided by $D_n$ tends to one in probability. Thus the intermediate gap is real even with exact integrals. This statement concerns the scale read, not a claim that the particular measured pay ratios are universal.

### The information in the intermediate range

The differenced Gaussian likelihood has independent variance coordinates $v_j=d+r\lambda_j$ where $\lambda_j=4\sin^2(\pi j/(2n))$, $1\le j<n$. Its information about $d$ is $\tfrac12\sum v_j^{-2}$. For $\ell\to0$, $n\sqrt\ell\to\infty$,
$$
 I_{dd}\sim \frac{n}{8\sqrt r\,d^{3/2}}.
$$
Indeed set $u=\pi j/(n\sqrt\ell)$, use $\int_0^\infty (1+u^2)^{-2}du=\pi/4$, and dominate the summands using $\sin x\ge2x/\pi$ on the relevant interval. For unknown $r$, $I_{dr}=O(n/(r^2\sqrt\ell))$ and $I_{rr}\asymp n/r^2$, from the same sums with one or two factors $\lambda_j$. The subtraction $I_{dr}^2/I_{rr}$ costs a vanishing fraction. Including the initial level does not change the leading result. Whiten the full covariance at the truth. Differencing compresses the whitened covariance derivative to a codimension-one subspace, losing at most $O(1/d^2)$ in information since the derivative norm is at most $1/d$ by positivity of the other variance components. For the mixed information use the corresponding product bound $O(1/(dr))$. These estimates assume a fixed Gaussian birth law independent of the scales.

Consequently the local root mean squared error for $d$ is of order $r\ell^{3/4}/\sqrt n$, relative error $1/\sqrt{ng}$. For a lower bound compare $d$ and $d+\delta$ with $\delta$ a small constant times this error. In the whitened full observation coordinates the relative variance increases are nonnegative, bounded by $\delta/d$, and their squared sum is $2\delta^2 I_{dd}$, so the Gaussian relative entropy is bounded by a small constant. The alternatives have positive overlap. This is a two-body local lower bound even with all rows retained. The pass below supplies the matching upper order. The corresponding gain error is of order $\sqrt{g/n}$ since the derivative is of order $1/(r g)$. For steady constant gain $k$ the exact excess posterior error variance over the optimum is
$$
 \frac{(r+d+rg)(k-g)^2}{k(2-k)}.
$$
This follows by subtracting the variance recurrences at the optimum. At comparable gains this predicts order $r/n$ excess per read. It does not justify treating a changing fit as a constant gain. A proof for the moving read follows below.

### A fixed-size balance at the reader's own scale

Use the preceding scalar Gaussian feedback model with known predictable $x_i$, $0<c\le|x_i|\le C$, and unknown $r>0$, $0\le d/r\le1$. By rescaling levels take $r=1$ in the proof. The rule need not know this normalization or bound. The constants below are uniform over this whole interval of change. All time scales in the proof refer to the true parameter, never supplied to the write.

**How to get a rough gain without a chosen window.** In addition to the old totals keep $\sum_{j\le n} Q_j$. Put $D'_n=\sum Q_j/\sum A_j$, $s_n=S_n/n$ with the differences-only convention. At row $i\ge2$ use only data through $i-2$ for
$$
 \lambda_i=\frac{D'_{i-2}}{D'_{i-2}+s_{i-2}}+\frac{1}{i(i-1)},\qquad
 k_i^2/(1-k_i)=\lambda_i,\qquad q_i=1-k_i .
 \tag{8}
$$
Use zero for the unavailable first fraction. This pilot is a rough scale only. The first term uses the long displacement as a share of long plus short variation. The second is exactly the variance ratio whose steady gain is the static average's $1/i$. The share normalizes units and keeps $q_i$ bounded away from zero. Summing the long numerators before dividing makes the pilot vary slowly. These choices suffice and are not unique. No crossover age, horizon, decision threshold or bank of gains is used. The one-observation delay is important for the martingale calculation.

**The write.** Start $z_1=u_1=0$. Update both traces from $i=2$, and begin accumulating $N,B,C_0$ at $i=3$. At $i\ge2$, with $a_i=1/x_i$ and the previous traces on the right, put
$$
 \begin{split}
 z_i&=q_i z_{i-1}+Y_i-Y_{i-1},& u_i&=q_i u_{i-1}+z_{i-1},\\
 W_i&=k_i^{-3},& f_i&=(1-q_i^2)^2/q_i,\qquad c_i=k_i^2/q_i,\\
 N&\gets N+W_i,& B&\gets B+W_i f_i z_{i-1}u_{i-1},\qquad
 C_0\gets C_0+W_i c_i a_{i-1}^2 .
 \end{split}
 \tag{9}
$$
Use the existing short noise estimate $\hat r=(-J/U)_+$, $\hat d=((B+C_0\hat r)/N)_+$. The third new total $C_0$ keeps past noise corrections in units of the latest estimate. At zero fitted noise and positive fitted drift the normalized ratio can be taken as infinite, corresponding to a full measurement update. Before any ratio is defined one may use the static mean. The price proof allows arbitrary finite initial conventions that preserve bounded level moments and covariance at least that of the static fit. All powers and coefficients of (9) follow from the energy calculation below and inverse local variance. There are two scalar traces, three information totals and the extra sum of the long numerators beyond the previous state. The denominator $\sum A_j$ is known from age.

**The identity.** Let $e_i=a_i\epsilon_i$, $w_i=z_i-e_i$. For $i\ge3$, just before revealing $\epsilon_{i-1},\eta_{i-1}$, the hidden $w=w_{i-1}$, $u=u_{i-1}$, $q=q_i$, $a_{i-1}$ are fixed. Reveal $\eta_{i-2}$ before this conditioning. The exclusion of $i=2$ from the energy sum is necessary since $w_1=-e_1$ already uses the first measurement shock. The dynamics are
$$
 w_i=q w-k e_{i-1}+\eta_{i-1},\qquad u_i=q u+w+e_{i-1}.
$$
For $b=(1-q^2)/q$ set $H_b(w,u)=w^2+bwu$. The $w^2$ coefficient in the conditional expectation of the new energy is $q^2+bq=1$. Hence
$$
 H_b(w_i,u_i)-H_b(w,u)+ f_i z_{i-1}u_{i-1}+c_i a_{i-1}^2 r=d+M_i
 \tag{10}
$$
with $M_i$ a martingale difference. The random part of the left side includes $f_i e_{i-1}u$ as well as the centered energy. No independence of the pilot and its earlier observations is assumed. The result holds because the two newest shocks have not been used in choosing it. In particular simply using the most recent $D'$ instead would change the proof.

### Why this balance is uniformly sharp

Write $g=\sqrt{d/r}$ **in the bounds below** and $h_i=g+1/i$. This differs by a bounded factor from the steady gain plus $1/i$. All norm estimates below are for every fixed finite moment power, with constants allowed to depend on that power and the input bounds. Work in units $r=1$.

1. **Pilot.** $\|k_i\|_p\le C_p h_i$, $\|1/k_i\|_p\le C_p/h_i$, $\|k_i-k_{i-1}\|_p\le C_p h_i/i$. To check this, $\|Q_j\|_p\le C_p(j^2+d j^4)$ by the tied-down formula, and $\sum_{j\le n} A_j\asymp n^5$. Thus $\|D'_n\|_p=O(h_n^2)$ and $\|D'_n-D'_{n-1}\|_p=O(h_n^2/n)$. The earlier bounded-density proof gives all needed moments of $1/s_n$ for sufficiently large $n$, while $\|s_n-s_{n-1}\|_p=O(1/n)$. For $ng\ge1$ the earlier small-ball bound carries to $D'_n$: if the weighted average is below $d/u$, a fixed fraction of the last half of its indices have $D_j\le C d/u$. Average their probability bounds to get $C_p u^{-p}$ up to a constant times $ng$. At the cutoff the deterministic $k_i\ge1/i$ handles still smaller values with arbitrarily high polynomial savings. More explicitly $(D'_n+n^{-2})^{-1}$ has norm $O(h_n^{-2})$ by this bound and the worst bound $n^2$ beyond the cutoff. Since $\lambda_i$ is bounded and dominates a constant times $(D'_n+n^{-2})/(1+D'_n+s_n)$ for $n=i-2\ge2$, the two gain bounds follow. The change in $\lambda_i$ has norm $O(h_i^2/i)$, and dividing by a constant times $k_i+k_{i-1}$ bounds the change in the positive root. Finitely many initial rows use the deterministic bounds in (8).

2. **Traces.** $\|w_i\|_p\le C_p\sqrt{h_i}$ and $\|u_i\|_p\le C_p/\sqrt{h_i}$. Here are details because treating products of adaptive gains as independent weights would be incorrect. For any interval of length $L$ the product of $q$'s has $L^p$ norm at most $C_{p,m}(1+Lg)^{-m}$ for every fixed $m$. Indeed $\prod q_i\le\exp(-\sum k_i)$, and by convexity the exponential raised to power $p$ is at most the average of $\exp(-pL k_i)$ over that interval. Apply the inverse moment bounds. Also $q_i\le(i-1)/i$ deterministically. In the first region $ig\le 2$ expand the recurrence for $i w_i$ whose old multiplier is in $[0,1]$. Its innovations $i(-k_i e_{i-1}+\eta_{i-1})$ are martingale differences of uniformly bounded moment norms there. The final weighted sum has norm at most twice the maximum partial sum pathwise by summation by parts, since the trailing weights increase to one. The martingale maximal and moment inequalities give $O_p(\sqrt i)$ in moment norm. This also follows by the even-moment induction above and the maximal inequality. In this region the $u$ recurrence sums $O(1/\sqrt j)$ from $w$ and a martingale of unit-order shocks with nonexpanding multipliers, giving $O(\sqrt i)$.

   Beyond that region partition the expansion backwards in blocks of length $\lceil1/g\rceil$, stopping at the first region, allowing partial blocks. Within each such block $k_i=O_{L^p}(g)$ and the martingale forcing of $w$ has norm $O(g)$ per row. The same partial-sum bound gives $O(\sqrt g)$ per block. Multiply by the subsequent product using Hölder and the arbitrarily high polynomial decay with the number of blocks, then sum. The initial region's terminal contribution obeys the same bound. For $u$ use this bound on $w$ and sum absolute moment norms of $w$ in each block, plus the maximal bound on the $e$ sum. This gives $O(1/\sqrt g)$ per block before attenuation. No block is implemented.

3. **Variance and the price of moving the pilot.** In (10), $\|M_i\|_p=O(h_i^{3/2})$. In fact $w_i-q_i w$ has norm $O(h_i)$, $u_i-q_i u-w$ has norm $O(1)$, $b=O_{L^p}(h_i)$ and $f_i=O_{L^p}(h_i^2)$. Expand the centered terms and apply Hölder with the trace bounds. Hence the weighted martingale sum has norm $O(\sqrt n\,h_n^{-3/2})$ by the martingale moment bound, since $W_i$ is predictable. The weighted energies telescope apart from changing coefficients. The endpoint cost has norm $O(h_n^{-2})$. Indeed $W_i=O_{L^p}(h_i^{-3})$, $W_i b_i=O_{L^p}(h_i^{-2})$, while $w_i^2=O_{L^p}(h_i)$ and $w_i u_i=O_{L^p}(1)$. Consecutive changes in the two coefficients are respectively $O_{L^p}(h_i^{-3}/i)$ and $O_{L^p}(h_i^{-2}/i)$ by step 1. The resulting total costs at most
$$
 C\sum_{i\le n} h_i^{-2}/i\le C h_n^{-2}[1+\log(1+ng)]\le C'\sqrt n\,h_n^{-3/2}.
$$
The last inequality uses $1+\log(1+x)\le C\sqrt{1+x}$. Finally $\|1/N\|_p=O(h_n^3/n)$ by restricting to the last half and bounding the inverse average by the average of the inverses. The noise correction has $\|C_0/N\|_p=O(h_n^2)$ since $W_i c_i=1/(q_i k_i)$. Multiplying by the short noise error $O(1/\sqrt n)$ costs no larger order. This proves
$$
 \boxed{\quad\|\hat d_n-d\|_p\le C_p r\,(\sqrt{d/r}+1/n)^{3/2}/\sqrt n.\quad}
 \tag{11}
$$
At zero this is $O(r/n^2)$, and throughout the intermediate range it matches the local full-record order. Fixed size suffices. This does not assert equality of information constants or exact likelihood sufficiency.

### One paid read, uniform price through the gap

Use (9) to estimate the **ratio** $\ell=d/r$ and store the paid variance in measurement units. With $L_i=\hat d_{i-1}/\hat r_{i-1}$ and previous normalized posterior variance $p_{i-1}$, set
$$
 p_i=\frac{p_{i-1}+L_i}{1+x_i^2(p_{i-1}+L_i)},\qquad
 K_i=x_i^2p_i,\qquad m_i=m_{i-1}+K_i(Y_i-m_{i-1}).
 \tag{12}
$$
Use the continuous limit at infinity and zero change when both estimates are zero. Initialize at $m_1=Y_1$, $p_1=1/x_1^2$. Use $L_i=0$ until (9) supplies both estimates. In contrast to reweighting the whole record with a changing scale, the normalized covariance tracks a dimensionless ratio on each turn. Let stars denote the Gaussian conditional mean oracle with true ratio and true birth law. Assume the initial variance relative to $r$ is a fixed positive finite number. As above $g=\sqrt\ell$, $h_i=g+1/i$, and take $r=1$ in the proof. The following is uniform in $0\le\ell\le1$.

**Variance and gain.** The input to the posterior map differs by at most $O_{L^p}(h_i^{3/2}/\sqrt i)$ in the metric $\min(1,|L_i-\ell|)$. Indeed on $\hat r\ge1/2$ use (11) and $\ell\le h_i^2$, and the complementary probability is smaller than any inverse power from the short noise estimate. Each map is 1-Lipschitz and bounded, so this also bounds the one-step variance perturbation at any previous variance. Both variances have $L^p$ norm $O(h_i)$. For $ig\le 2$ compare over the last half of the prefix to zero drift from arbitrary initial variance. The static map adds $x_i^2$ in reciprocal units, leaving $O(1/i)$. The perturbations relative to zero drift sum to $O(1/i)$ there. For $ig>2$ the oracle variance is at least $c_1g$ uniformly by comparison with constant maximum input magnitude and its steady variance, allowing also a smaller initial variance by reducing $c_1$. The oracle is at most $C_1 h_i$ by the analogous upper comparison or by the last $\lceil1/g\rceil$ rows and static comparison. The exact difference between two updates at the true ratio is the incoming difference times
$$
 [(1+x_i^2(p_{i-1}+\ell))(1+x_i^2(p_{i-1}^*+\ell))]^{-1}\le1-c_2g .
$$
Starting where $ig$ first exceeds one gives an initial difference $O_{L^p}(g)$. Sum the geometric propagation of the one-step errors. After halfway they contribute $O_{L^p}(\sqrt{g/i})$, and the preceding contribution is at most $C g(1+ig)e^{-c_2ig/2}$ by the bound $O(g^2)$ per step in this region. This proves
$$
 \|K_i-K_i^*\|_p\le C_p\sqrt{h_i/i}
$$
including the early region. This bound also covers fitted noise equal to zero on exceptional rows.

**Mean.** Put $b_i=m_i-m_i^*$, $V_i=\sum_{j\le i} x_j^2$. Then
$$
 b_i=(1-K_i)b_{i-1}+(K_i-K_i^*)\nu_i ,
$$
where $\nu_i=Y_i-m_{i-1}^*$ is a centered conditional Gaussian innovation of bounded variance. The gain is predictable. The fitted variance is at least $1/V_i$ by comparison with the static recursion. Thus $V_i(1-K_i)\le V_{i-1}$. Expanding $V_i b_i$ with nonexpanding multipliers and using the pathwise partial-sum inequality from step 2 gives
$$
 \|b_i\|_4\le (C/i)\left(1+\sum_{j\le i} j^2 h_j/j\right)^{1/2}\le C\sqrt{h_i}.
$$
This already gives the required rate when $ig\le2$. Later $K_i^*\ge c g$, so $\Pr(K_i<c g/2)\le C_p(ig)^{-p/2}$. On that exceptional set the loss of contraction of the old **squared** error relative to $1-c'g$ is at most $c'g$ times the old squared error. Hölder and the fourth norm just proved bound its expectation by $C g/i$ using $p\ge4$. The fresh term costs $O(g/i)$ by the gain bound and the cross term has expectation zero. Thus
$$
 \mathbb E b_i^2\le(1-c'g)\mathbb E b_{i-1}^2+C g/i.
$$
Starting at $ig\asymp1$, the same geometric sum gives $O(1/i)$ uniformly. By oracle orthogonality,
$$
 \boxed{\quad\sum_{i=1}^T \mathbb E[(m_i-\theta_i)^2-(m_i^*-\theta_i)^2]\le C r(1+\log T),\quad 0\le d/r\le1 .\quad}
$$
This is an expected excess on the same feedback course. It applies also before the next measurement by the one-step shift. It does not compare two policies changing the next input law. The constant may depend on input bounds and relative birth variance. The earlier logarithmic lower proof on a positive interval applies verbatim on a closed interval inside $(0,1)$ by changing its smooth prior endpoints, so there is no better worst-case order over this class. No uniform claim about a small numerical constant at 30000 turns follows.

**Rival before pricing pooling.** With independent simultaneous output columns the likelihood information should multiply by their count, and the local per-output price fall by that factor. Pooling only the old long balance should divide its variance by the count while missing the same factor $ng$ in time. I expect one common pilot to suffice for sharp pooling if its realized time variation is accounted for exactly. For a proof I will separate pilot and measured observations using independent columns, and then ask which parts fail for directions seen one after another.

### Local pay and pooling

**Local pay lower bound.** For direct observations and $ng\gg1$ compare two ratios $\ell$ and $\ell+\delta$ with $\delta=c g^{3/2}/\sqrt{mn}$ for $m$ independent simultaneous outputs sharing the ratio. At the upper boundary take a downward perturbation and order the pair from smaller to larger. The full information multiplies by $m$, so the paired laws still have arbitrarily small total variation for small $c$. On the last half the two oracle variances and gains are between fixed multiples of $g$. The difference of their normalized variances at each step is the preceding difference plus $\delta$, all divided by the product of the two variance denominators. It is nonnegative for common initial variance. Using the preceding order $1/g$ contributions, each retained by at least a constant factor, gives gain difference at least $c'\delta/g$ throughout the last order $1/g$ rows. For $g$ bounded away from zero one row suffices. The oracle means for one column evaluated on the same observations therefore differ by a centered Gaussian of variance at least $c''r\delta^2/g^3$, by expansion in the independent innovations under the first law. The retained product of the last order $1/g$ mean multipliers is bounded below for small $g$. Under the common part of the two measures at least half this second moment survives for sufficiently small $c$, by Cauchy, the Gaussian fourth moment and small total variation. Summing the two squared estimation errors against their respective oracles costs at least half the squared separation on the common part. This proves an order $r/(mn)$ worst-of-two lower bound per output at age $n$. It is a local price, not a sum over a changing adversary. For $m=1$ it matches the uniform upper order above.

**What simple pooling achieves.** For independent copies the mean of the old $D$ has limiting relative variance $12/(7m)$ in the intermediate range. Its known direct noise bias $r(n^2-1)/(6A_n)$ can be subtracted if needed. The short estimate with corrected endpoints has error $O(r/\sqrt{mn})$. The full likelihood has relative error order $1/\sqrt{mng}$ for $ng\gg1$. Thus $m$ can make the old long statistic as precise as one complete trajectory if $m$ is as large as $ng$, but the same $m$ complete trajectories would still improve on it. The gap in temporal information does not close just by increasing the number of copies. With correlated Gaussian copies and common known shape, whitening on its range gives as many independent copies as its rank. Without whitening, averaging quadratic energies of equal-scale columns with covariance shape $R$ gives effective count $(\operatorname{tr}R)^2/\operatorname{tr}(R^2)$ by diagonalization. Unequal ratios do not reduce to this model.

**Rival verified for one shared pilot, direct independent copies.** There is a way to get the full order in both $m$ and $n$ using only one pilot and one paid covariance. In this paragraph assume direct observations and independent identically distributed Gaussian columns with exactly common $d,r$. Use any one observed column for the pilot (8), two traces per column with these common $q_i$, and include **all** columns in the averages below. The choice of the pilot column has no effect on the guarantee. This is a sufficient construction, not a claim that breaking column symmetry is necessary.

For the realized pilot sequence, compute the two formal coefficients of the second moments. These are scalar identities for sums on the record. Write $V_i,T_i$ as pairs of coefficients of $(d,r)$, so no value of either parameter is needed in the update. Initialize $V_2=d+r$, $T_2=0$ and propagate
$$
 V_i=q_i^2 V_{i-1}+d+k_i^2r,\qquad
 T_i=q_i^2 T_{i-1}+q_i V_{i-1}-k_i r \qquad(i\ge3).
$$
For every column independent of the pilot these equal $\mathbb E[w_i^2\mid\text{pilot}]$ and $\mathbb E[z_i u_i\mid\text{pilot}]$, by direct expansion. Form the coefficient pair $(A,B_r)$ of $\sum_{i=3}^n W_i f_i T_{i-1}$. Let $\bar B$ denote the observed $B$ in (9) averaged over columns. With $\hat r=(-\bar J/(n-2))_+$, use
$$
                 \hat d=\left[(\bar B-B_r\hat r)/A\right]_+ .
$$
The denominator is positive from $n=4$ since $T_3$ has positive drift coefficient. Use the static convention before identification. This eliminates the boundary and moving-pilot bias for the independent columns. It uses four moment coefficients, two accumulated coefficients and the common pilot, not a separate certainty per output.

Here is the rate proof. Write $V_i^d,T_i^d$ for the drift coefficients. The product bounds in step 2 give $V_i^d=O_{L^p}(1/h_i)$ and $T_i^d=O_{L^p}(1/h_i^2)$ by summing each recurrence. For early indices use the trivial bounds $i,i^2$. For later ones sum the polynomial product bound using Hölder, noting $h_j\ge h_i$ for earlier $j$. Also $\|1/T_i^d\|_p\le C_p h_i^2$ for $i\ge3$. To check the inverse, $T_i^d$ is uniformly positive since $q_i$ is bounded below and $V_{i-1}^d\ge1$. On a suffix of length $L\le i/2$ where $\sum k_j\le1$, every retained product is at least a fixed constant by the lower bound on $q$. Summing the two recurrences gives $T_i^d\ge c L^2$. Take $L$ of order $1/(h_i\sqrt u)$ for $u\ge1$, with a small constant, until the fixed lower bound suffices. The chance the sum exceeds one is at most $C_p u^{-p/2}$ since its moment norms are $O(Lh_i)$. This gives all required inverse moments. Since $W_i f_i=(1+q_i)^2/(q_i k_i)$, Jensen on the last half yields $\|1/A\|_p=O(h_n^3/n)$. In units $r=1$, the noise coefficient of $T_i$ is $O_{L^p}(1)$ by subtracting $d T_i^d$ from the conditional moment $\mathbb E[w_i u_i\mid\text{pilot}]$ on an independent copy and using the trace bounds. Thus $\|B_r/A\|_p=O(h_n^2)$.

For any column the residual $B-dN+r C_0$ has norm $O(\sqrt n\,h_n^{-3/2})$ by (10) and step 3, including the pilot column. For an independent column subtract its conditional expectation given the pilot to obtain $B-dA-rB_r$ with at most twice this bound. For the pilot column the same bound follows by subtracting the conditional expectation **for an independent column** from its own residual. Averaging the conditionally independent centered terms gains $1/\sqrt m$ by the even-moment expansion conditional on the pilot followed by Hölder. The one dependent term costs only $1/m$. Finally the corrected short noise estimate has norm error $O(1/\sqrt{mn})$ by independence with exact centering before clipping. Division by $A$ gives
$$
                \|\hat d_n-d\|_p\le C_p r h_n^{3/2}/\sqrt{mn}\quad(n\ge4).
$$
This is a genuine pooling gain even at zero. The proof uses independent copies and does not allow steering the pilot with the errors of all columns and then conditioning on it as if independent.

**Paid pooling.** With common initialization as in (12), these same estimates give per-output excess $O(r/i^2+r/(mi))$ for direct observations. Here are the extra details needed to avoid charging initialization $m$ times per age. Compare variances using the two-denominator difference identity. From $j$ through $i$ each of the two retained products is at most $C j/i$ by the static lower bound on variance. The oracle product also decays geometrically at rate $c g$. In fact the combined bound for the two products is $C(j/i)^2\exp[-c'g(i-j)]$. Before age $1/g$ use both static bounds, after it use the geometric oracle bound and absorb one polynomial factor $i/\max(j,1/g)$ into half the exponential. Therefore the finite initialization error costs $O(1/i^2)$ and the remaining gain error in each moment norm is $O(\sqrt{h_i/(mi)})$. Indeed in the early region sum $C(j/i)^2/(\sqrt m\,j^2)$, and in the late region use the same geometric sum as (12). For extreme fitted noise use the short estimate's arbitrary moment bounds to preserve $1/\sqrt m$. The fourth norm bound for the mean difference now becomes $C(1/i+\sqrt{h_i/m})$, since the squared weighted initialization terms sum as $\sum j^{-2}$. This proves the stated price in the early region. In the late region the exceptional contraction probability is at most $C_p(ig)^{-p/2}$ as before. Its contribution to the second-moment recursion is at most $C g(i^{-2}+1/(mi))$ by Hölder. The fresh term costs at most $C(i^{-4}+g/(mi))$ and $i^{-4}\le g/i^2$ there. Summing geometrically proves the claim. The order-one initial cost per output comes from initializing at the first observed level with unknown birth ratio. The bound matches the local price for $m=O(i)$, with no uniform match claimed when $m$ grows faster than age.

**Directions are not automatically simultaneous copies.** For a concrete comparison take unit coordinate rows visiting each of $M$ independent walking coordinates once per cycle, with independent direct measurement errors. After $n$ scalar rows divisible by $M$ there are $M$ independent series of length $n/M$, each with drift variance $Md$ per observed step. The first levels can be eliminated by differencing. In the interior range $Md/r\ll1$ and $(n/M)\sqrt{Md/r}\gg1$, the number of informative frequency coordinates over all series is of order $n\sqrt{Md/r}$, not $Mn\sqrt{d/r}$. This is an accounting example on given rows. If all rows see the same direction and the other independent directions are unobserved, they supply no gain at all. General mixing under feedback does not justify treating coordinates as independent observed copies.

[PilotBalance.lean](PilotBalance.lean) checks the pathwise expansion in (10), coefficient variation identity, pilot gain relations, exact steady price, covariance difference and static retention bounds. The likelihood, moment, pooling and regret arguments are by hand. I did not run the new balance.

**Implementation order for the direct one-answer case.** The following spells out (8)–(12). The previous differences, long balance and new measurement are all for the same lived path. Cache the next pilot share before updating the current summaries, so the pilot used on row $i$ only sees through $i-2$. The initial share, preceding difference, traces and all totals are zero. The first measurement initializes the old level, running average and mean at $Y_1$, and $p=1$. The first difference is $Y_2-Y_1$.

```
for i = 2,3,...
    L = previous drift / previous noise     # 0 if absent or both zero
    p = (p+L)/(1+p+L)                      # 1 if L is infinite
    mean += p*(Y_i-mean)
    lam = cached_share + 1/(i*(i-1))
    k = 2*lam/(sqrt(lam*lam+4*lam)+lam)
    q = 1-k
    cached_share = Dprime/(Dprime+s)       # data through i-1, 0 if absent
    change = Y_i - old_level
    if i >= 3:
        N  += 1/k^3
        B  += (1+q)^2/(q*k) * z*u
        C0 += 1/(q*k)
    (z,u) = (q*z+change, q*u+z)            # simultaneous
    (S,J) = (S+change^2, J+change*old_difference)
    (old_level,old_difference) = (Y_i,change)
    update average, Q and its cross total by the three-total recurrence
    Dprime = running_sum(Q) / running_sum(A)
    s = S/i
    noise = max(0,-J/i)
    drift = max(0,(B+C0*noise)/N)          # 0 until N is positive
```

The cached share is a further scalar if the short and long totals are overwritten each turn. The two-trace rule is an order result. In particular neither using the old broad statistic to set the pilot nor inverse-variance weighting proves the best leading constant. The coefficient version for pooled outputs is also valid at $m=1$ for direct observations, but the two finite-life constants have not been compared.

## Return to acts after 348. Rivals before calculation

* I expect the relevant drop to be the change of the **conditional law** given the memory, not the norm of the deleted eigenvalue or a frozen Gaussian reconstruction. The exact multiplier should be a difference of supporting continuation pay vectors. Mere linear one-step facts should give neither small curvature nor a uniform bound on these vectors, even with bounded one-step pay and a well-defined scalar average equation. My rival for a memory lower bound is a repeated collision of two covariances with the same complete mean and the same retained spectrum.
* I expect the split into three nonnegative prices to require nested observation or program classes. A comparison of actual fits with learned and supplied scales can be signed. I will distinguish a best-in-class split from a split on one course, since the best small reader may pay an act deficit to avoid a later write.
* I predict a one-state asymmetric case with known noise, exact one-dimensional posterior and zero physical relative value can lose linearly by freezing belief. I will check whether it actually has a scalar Bayes average equation. If it fails that test I expect a recurrent body with the same trap and fresh hidden uncertainty to work. I will identify only the missing reference quantity.

**Rival for connecting the actual harmonic drop.** A one-write Gaussian log-determinant bill is plausible only on the first calibrated row. Further rows need an account for the discrepancy between the honest conditional law and the represented Gaussian. I predict a chain-rule cancellation across writes, leaving the log-density ratio of the two fitted distributions evaluated under the honest law. I will check when the resulting upper bound can be read from spectra alone.

**Rival for a physical collision.** I expect a bounded, literal linear measurement with a positive-probability zero to hide the measured direction even from the projection traces. A three-point prior and independent noise of the same law should admit a zero outcome whose conditional variance equals the Gaussian covariance update. A later compulsory cue can then make the orientation matter to a commitment without letting the commitment change which facts are revealed.

**Rival for the smallest acting failure.** With a permanent unknown high or low payoff a scalar average equation generally fails on the two known bodies. I will instead let an exogenous observed renewal happen with probability one half, encoded in the pay, so there is still just one public state. I expect the belief value to be a hinge. The exact finite-life excess should be linear after only two rows even though the small memory can store the whole conditional law.

### A bill for the small reader on its own visits

Assume a common scalar average gain $\rho$ and a reference bias $H$ on public states and **honest beliefs**, satisfying
$$
 \rho+H(x,b)=\max_a Q(x,b,a),\qquad
 Q(x,b,a)=\mathbb E_b[r+H(x',b^+)\mid x,a].
$$
Here $b^+$ conditions on the whole newly observed row as well as the old belief and act. The latent variable includes everything required to give the law of subsequent observations. A private seed can be conditioned on or included with the inputs. For any particular course write $W_t$ for the small state including $x_t$, $U_t=(W_t,a_t,\text{row}_t)$, $W_{t+1}=f_t(U_t)$. Denote the actual conditional laws of the latent state at the appropriate times by $b_t$ given $W_t$, $p_t$ given $U_t$, and $c_t$ given $W_{t+1}$. The last is $b_{t+1}$ and
$$
                  c_t=\mathbb E[p_t\mid W_{t+1}].
$$
These laws depend on the agent generating the visits. In particular $b_t$ need not equal the Gaussian represented by $(m,aI+B^TB,\text{scales})$. A wrong but invertible recoding of a belief can have **zero** memory loss.

For the actual course let $A_t=\rho+H(x_t,b_t)-Q(x_t,b_t,a_t)$ and $J_t=\mathbb E[H(x_{t+1},p_t)-H(x_{t+1},c_t)]$. Then
$$
 T\rho+\mathbb E H(x_0,b_0)-\mathbb E[\textstyle\sum r_t+H(x_T,b_T)]
          =\sum_{t<T}(\mathbb E A_t+J_t).
 \tag{13}
$$
The expectation of the next fine worth is exactly the one in $Q$ because the act uses only the current signal and fresh randomness. The telescoping is otherwise algebraic. The act deficits are nonnegative. Convexity of $H(x,\cdot)$ makes the write charges nonnegative **in conditional expectation**. This assumption follows, for instance, for a pointwise limit of finite-life optimal worth minus common constants, since a fixed full-record continuation has affine expected pay in its starting belief. Existence of an average equation alone does not imply convexity of every solution. With zero reward and a frozen unobserved bit, every function of its unchanged belief solves the equation. A strictly concave solution gives a negative write charge if an informative birth signal about the bit is subsequently erased. For finite-life values replace $H$ by the remaining-life reference at each step and $\rho$ by zero. There is then no terminal correction and convexity is automatic. A common scalar gain, bounded bias or a convergent normalization cannot be assumed for arbitrary unknown persistent bodies.

**What changes times how much it matters.** For finite latent state, write $g_c$ for a supporting slope of $H(x',\cdot)$ at the coarse belief. Whenever such a slope exists and is integrable, the following are exact:
$$
 J_t=\mathbb E D_H(p_t,c_t),\qquad
 D_H(p,c)=H(x',p)-H(x',c)-g_c\cdot(p-c).
$$
The linear term has conditional mean zero. More explicitly with a supporting slope $g_p$ at the fine belief,
$$
 0\le D_H(p,c)\le (g_p-g_c)\cdot(p-c)
        \le \underbrace{\operatorname{span}(g_p-g_c)}_{\text{change in relative continuation pay}}
           \underbrace{\operatorname{TV}(p,c)}_{\text{change in honest belief}} .
 \tag{14}
$$
Here TV is half the one-norm. If $p\ne c$ one can make the product exact by using the secant slope on this chord minus the initial supporting slope, per unit TV. Another exact expression integrates the directional slope change along the chord. The multiplier ignores a common payoff offset and even a common affine dependence on the hidden law. For a finite optimum written as an envelope of continuation pays the two slopes can be those continuation pay vectors. If their difference is at most $L\operatorname{TV}(p,c)$ in span on every subchord from $c$ to $c+t(p-c)$ with the bound scaled by $t$, integration gives $D_H\le L\operatorname{TV}(p,c)^2/2$. At a kink it can be first order. A uniform Lipschitz bound on $H$ alone gives the simpler expected bound $J_t\le L\mathbb E\operatorname{TV}(p,c)$, without needing supporting slopes at the boundary. For continuous latents the same inequalities use integrable supporting functions, essential spans and dual pairings when available. A bound only on the pay of the present act does not bound the slopes of future continuation pay.

**Best small versus best full.** Fix the small write architecture, including which auxiliary statistics it really carries. For a fixed writer with arbitrary readers at the successive ages define $C(\pi)=\sum J_t(\pi)$. Take the common birth signal and use the terminal-corrected objective in (13). The best full-record reader has zero total deficit. The best small reader's loss $L_{\rm small}$ satisfies
$$
 \inf_{\pi\ \rm small} C(\pi)
 \ \le\ L_{\rm small}
 =\inf_{\pi\ \rm small}\sum_t(\mathbb E A_t+J_t)
 \ \le\ \sup_{\pi\ \rm small} C(\pi).
 \tag{15}
$$
For the upper bound one needs the existence of a small course with zero act deficits. For finite states and actions it follows by induction on the law of the occupied memory cells. Given the distribution through a turn, every occupied cell has a conditional belief and a nonempty set of equality cases in the reference equation. Simultaneous equality in those cells is feasible for an unrestricted time-dependent reader. Its current choices do not change the already occupied cells. Repeat for the next distribution. The last supremum in (15) can therefore be replaced by the write sum on any such equality course. This is an existence argument only. It gives no procedure for learning those conditional laws or choices. A stationary reader without age or a restricted function family may not realize the equalities. In that case its approximation error must remain. An actual optimal small reader can incur positive act deficits to reduce subsequent write loss, so its own write sum is generally a **lower** bound. For a family of writers take an infimum of the writer-specific upper bounds. No search is needed to state a bound for any one fixed writer.

For ordinary total pay the full-versus-small difference departs from the corrected one by at most the global span of $H$ at the terminal states, provided it is finite. This follows by sandwiching the two maxima between their terminal extrema, which costs one span in the difference. For the average price divide by $T$ and take limits when justified. A loss on the actual agent's course always bounds the loss of the best agent allowed to use that course, but replacing the equality course in the upper bound by an arbitrary observed policy and deleting its act losses is not justified.

### What the harmonic drop itself certifies

Suppose a write starts calibrated, the fine posterior is $N(m,C)$ with $C$ positive definite, and the represented coarse law is $N(m,\tilde C)$ with the bottom certainty block of $K$ directions replaced by the harmonic precision, equivalently replacing the corresponding covariance eigenvalues $v_j$ by $\bar v=\sum v_j/K$. At a given stored state the honest coarse law is a mixture. The Gaussian with covariance $\tilde C$ is only a reference candidate determined by the write. For any candidate $q'$ measurable in the stored state,
$$
 \mathbb E\operatorname{KL}(p\Vert q')=
 \underbrace{\mathbb E\operatorname{KL}(p\Vert c)}_{I_t}
          +\mathbb E\operatorname{KL}(c\Vert q').
 \tag{16}
$$
This follows by inserting $c$ in the log ratio and conditioning. The Gaussian candidate therefore gives an upper bound on $I_t$ of
$$
 \tfrac12\mathbb E\big[K\log\bar v-\sum_j\log v_j\big]
$$
per independent output with that covariance. The trace correction is zero. In this precise sense harmonic dropping minimizes the forward Gaussian divergence among isotropic replacements of that block. This is not the optimality of the drop for pay. With a chord slope bound $L$ the Lipschitz argument and Pinsker give $J_t\le L\sqrt{I_t/2}$, or $J_t\le L I_t/4$ under the smooth version in (14).

**Repeated writes.** Let $q_t$ be the represented belief, $q_t^+$ its exact one-row update before projection, $q_{t+1}$ the actual representation. Put $E_t=\mathbb E\operatorname{KL}(b_t\Vert q_t)$. For a common true conditional kernel and integrable logarithms, the chain rule, marginalizing any obsolete hidden variables, gives
$$
 I_t+E_{t+1}
 \le E_t-\mathbb E\operatorname{KL}(P_{\rm row}\Vert Q_{\rm row})
       +\mathbb E_{U_t}\int p_t(dz)\log\frac{dq_t^+}{dq_{t+1}}(z).
 \tag{17}
$$
The two row laws condition on the small state and act before seeing the row. A wrong kernel adds its conditional KL under the true pre-row law to the right. Summing cancels the representation errors except at birth and the end. If one upper bounds $\sum I_t$ by $D$ this gives $\sum J_t\le L\sqrt{TD/2}$ or $LD/4$ respectively. For unequal sensitivity constants apply weighted Cauchy or keep the individual factors in (14). The final integral in (17) is the harmonic log-determinant cost **plus** the integral of its log ratio against $p_t-q_t^+$. For equal-mean Gaussians the latter is half the trace of $(\tilde C^{-1}-C^{-1})$ times the error in the second moment about $m$. Thus correct first and second moments suffice at this step. With the wrong moments it need not vanish, and the uncorrected spectrum alone cannot price repeated writes. If a fitted point law on scales is singular relative to the honest law, this KL comparison can be infinite. Equation (13) still applies. The bounds use actual-course conditional laws, not claims that a single physical trajectory reports their values.

### Three prices, and which experiment each prices

**Whole programs.** For ordinary expected pay over the same life let $V$ be the full optimum, $V_M$ the best with the specified memory interface and admissible scale writes, $V_L$ the best with the same memory but the actual learned scale recurrence imposed, and $P$ the present reader's pay. Specify the writer, its auxiliaries, the inputs it may use and any permitted alternatives before taking these optima. With the full interface able to simulate the smaller ones,
$$
        V-P=(V-V_M)+(V_M-V_L)+(V_L-P).
 \tag{18}
$$
All three are nonnegative. They price the memory restriction, the extra restriction to the scale learner, and the present frozen reader relative to the best read of what that learner actually retains. The first is bounded by (14)–(17) plus the endpoint under the given assumptions. The second may also reflect a bad scale *interface*. Neither the true latent scale nor a second learned rule is automatically an admissible alternative. When a scale is unknown even to Bayes, providing the true scale only to the middle comparator breaks nesting. If the small writer is already entirely fixed there is just one fixed-writer optimum, and a separate nonnegative scale price requires specifying a larger admissible family. A gain from retroactively supplying true scales is a different comparison and can have either sign. The last term measures purely ignoring future changes of belief only when the present frozen score is the correct optimal frozen score for that memory. Otherwise it includes read or model error too.

**One course.** The practical contrast is clearer if we keep the actual memory and visits fixed. Let $a_F$ be a best read from the honest conditional facts with belief frozen at that turn, with physical continuation included. Use a common tie rule since two equally good frozen acts can differ in full value. It is a comparator at the same cell, not an extra trajectory. Let $a$ be the act actually read. Write $Q_F=Q(x,b,a_F)$ and $Q_a=Q(x,b,a)$. Then (13) becomes
$$
 \begin{split}
 T\rho+\mathbb E H_0-\mathbb E[\textstyle\sum r_t+H_T]
 ={}&\sum J_t
   +\sum\mathbb E[Q_F-Q_a]
   +\sum\mathbb E[\rho+H(x,b)-Q_F].
 \end{split}
 \tag{19}
$$
The first prices the writes actually made. The last prices freezing even an honest belief. The middle is the effect on reference pay of a miscalibrated read. It is a scale term alone only if the remaining factual and physical read is correct. It can be negative. In particular when freezing strictly loses, an error moving a read from the inferior act to the equality case cancels the entire last term. For a benchmark given by the full average-optimal course, subtract its terminal worth from the small reader's terminal worth on the right to recover ordinary pay difference. For finite-life optimum use remaining-life values, no endpoint. Equation (18) uses different endogenously visited courses. Equation (19) does not equate the actual sum of write charges to the optimal memory restriction in (18).

One can split lost *information* about scales nonnegatively on one course as well. Insert between $U_t$ and $W_{t+1}$ the pair $(W_{t+1},\mu_t)$, where $\mu_t$ is the conditional distribution of scales given $U_t$. The two successive Jensen gaps sum to $J_t$. The second is the additional cost of discarding that scale posterior given what is retained. The first includes all residual distinctions, including dependence between scales and coefficients. No actual scale parameter has been disclosed. This construction does not charge an invertible but badly interpreted scale estimate as lost information.

**Orders.** None of the three terms in (18) is generally sublinear even for bounded pay. With uniformly bounded bias the endpoint is bounded. Summable sensitivity-weighted drops give bounded memory loss. In an exogenous quadratic decision with common observations and no action effect on future evidence or state, the frozen optimum is the conditional mean, the last term vanishes for an honest read, and half the squared mean error is exactly the per-use scale or fit cost. The uniform scalar feedback result for (12) consequently gives $O(r(1+\log T))$ in that same-course quadratic comparison. It gives no such general control guarantee when policies change the rows or the unknown model class is wrong. The examples below make each separate linear obstruction explicit.

### What can cost a positive amount every cycle

**A dropped direction that matters even with the whole mean.** Fix any slot budget $k$. Give the precision $k$ stronger nuisance directions, all with eigenvalues strictly larger than $2/v$, and two other coordinates with common prior precision $1/v$. Take the latter two independent, each supported on $-1,0,1$ with masses $t,1-2t,t$, $t=(3-\sqrt3)/6$, $v=2t$. All scales are known. A compulsory row shows a uniformly random coordinate $J\in\{1,2\}$ and the linear measurement $Y=\theta_J+\epsilon$ with independent noise of the same law. There is no action before this write that can store the index in the world. The next public state is constant. The later decision commits to one of the two coordinates. Then a compulsory public cue reveals **both** coordinates and the committed index. The final pay is $a\theta_{\rm committed}-a^2/2$ for $|a|\le1$. No act changes which observations of the two unknowns are available. The conditional best final pay is $\theta_{\rm committed}^2/2$. The next cycle starts independently.

The measurement mean update is exactly $Y/2$ on the measured coordinate by exchangeability. At $Y=0$, which has probability $(1-2t)^2+2t^2=2t=v$, the updated mean is zero on both coordinates and
$$
 \mathbb E[\theta_J^2\mid Y=0,J]=2t^2/v=v/2,
 \qquad \mathbb E[\theta_{3-J}^2\mid Y=0,J]=v .
$$
Thus even the true measured variance agrees with the linear covariance update on the collision. The exact precision there has eigenvalues $2/v,1/v$ in the weak plane, with their order determined by $J$. Harmonic dropping leaves covariance $3v/4$ in both directions and retains the same $k$ nuisance eigenpairs in either case. The mean, precision, known scales and zero-initialized 343 projection offsets and totals are identical. A zero measurement changes neither projection trace. The best small reader can earn $3v/8$ in that cell while full evidence earns $v/2$. At $Y\ne0$ the mean identifies $J$ and $Y$ exactly. Thus the loss is **$v^2/8$ per cycle** even for the best read of this fixed write. This is a cost in acts. It arises before the compulsory final revelation, despite the commitment having no effect on what will be revealed. The physical pay and measurement are bounded and linear in the unknowns after known terms are removed. The finite cycles have bounded relative worth and a common average by independence of the next cycle. On the decision plane the reference worth is half the maximum of two conditional second moments. It has a kink.

This is a family indexed by the budget, with $M=k+2$, not a fixed finite Gaussian body defeating exact precision at $k=M-1$. It concerns the precision as a matrix, no free channel in basis signs, raw dropped rows, index tags or extra scale statistics. A permitted alternative writer could preserve the useful direction and discard a nuisance one. Retaining long score Grams would also distinguish the two records. Such registers must be counted if they are available to the actor. An unrestricted real number can code arbitrarily many bits. A dimension count alone cannot lower-bound the best of all maps from a discrete history to reals.

**Even optimized finite codes.** For any $C$ bits of total carried state, let a forced cue show $k$ independent fair signs, then only a fresh uniform index, then pay $a\theta_J$ for $|a|\le1$. Repeat independently, with no other channel. The full payoff per use is one. Each of the at most $2^C$ codes induces a vector of mean answers in $[-1,1]^k$. The expected maximum dot product with the signs is at most $\sqrt{2k C\log2}$, by bounding its exponential moment by $2^C\exp(k\lambda^2/2)$ and minimizing over positive $\lambda$ (or taking the limit for $C=0$). This holds conditionally on any common random seed independent of the signs. Dividing by $k$ bounds the small reader's pay. For $k\ge8 C\log2$ at least half a unit is lost per use. This covers any choice of what to keep in a finite code. It is distinct from the spectral collision for a specified real-valued writer.

**Scale information alone.** Here is a bounded example of the second restriction in (18). In each independent two-row cycle draw $\theta=\pm1/4$ fairly and an observed quality $s=1/2$ or $1$ fairly and independently. A compulsory measurement $Y$ has probabilities $(s+\theta)/2,(s-\theta)/2,1-s$ at $1,-1,0$ respectively. Its mean is $\theta$, its noise variance is $s-1/16$. The next public state is constant, with one use paying $a\theta-a^2/2$. The honest mean when quality is retained is $Y/(16s)$ by conditioning. It fits in a single register and is exactly the linear update using that row's noise variance. If the scale interface is forced to pool the two qualities, so every written statistic depends on $Y$ and independent previous cycles alone, even the best reader can only use $\mathbb E[\theta\mid Y]=Y/12$. For $Y\ne0$ the two quality weights are $1/3,2/3$, giving conditional variance of the informed mean $2/(9\cdot16^2)$. Since $\Pr(Y\ne0)=3/4$, the extra loss is **$1/3072$ per cycle**. A pooled mean reader realizes that optimum and loses nothing further by freezing. This example prices a specific blind scale interface. It is not a lower bound for estimating a correctly specified common scalar with (12). If quality is never observed by anyone, that comparison is invalid.

### Exact acting-only loss with one public state

At birth a bit $\theta$ has probability $p=1/3$ of being one. It stays unchanged with probability $1/2$, otherwise is renewed independently from that same prior. The renewal event is observed. There is only one public physical state and two acts $a=0,1$. The pay is
$$
               a(\theta-2/5)+Z ,
$$
where $Z=1$ on renewal and $-1$ otherwise, drawn independently of the current bit and act. Thus the sign of pay itself tells renewal, and the remaining component is a noiseless linear fact. The latent law evolves independently of acts. Known renewal, no nuisance variance to estimate, and an exact scalar mean suffice. At the reachable beliefs $b=0,p,1$ that mean is the entire posterior. A known bit stays known until renewal. The neutral row from the prior remains at the prior. There is no precision drop or uncertainty about the scales. The physical frozen model has relative value $h=0$ and immediate contrast $b-2/5$. Starting at $p$ the frozen optimum is strict and earns zero in expectation on every row.

For comparison only, the reference average equation has
$$
 \rho=1/15,\qquad H(b)=\max\{-2/15,8b/5-8/15\}.
$$
Indeed $H(p)=0$, $H(0)=-2/15$, $H(1)=16/15$. The two right sides are $(H(b)+H(p))/2$ and $b-2/5+[H(p)+(1-b)H(0)+bH(1)]/2$. Their maximum is $\rho+H(b)$ for every $b$. On the actual frozen course every write charge and every calibration term is zero and the reference act deficit is exactly $1/15$ per turn. The small interface can realize the full comparator on every possible course because it stores the posterior exactly.

The finite-life cost is also exact. Write $V_n(0),V_n(1),V_n(p)$ for the full optima with $n$ rows remaining and $e_n=[2V_n(0)+V_n(1)]/3-V_n(p)$. At the known endpoints both acts have the same successor law. At the prior the two candidate excesses over $V_n(p)$ are zero and $-1/15+e_n/2$. Hence $e_0=0$, $e_{n+1}=1/5+e_n/2-\max(0,-1/15+e_n/2)$. This yields $e_1=1/5$, $e_n=4/15$ from $n=2$ onward. The ordinary total loss is zero for $T=0,1$, and
$$
                     V_T(p)=(T-2)/15+1/30\qquad(T\ge2).
$$
One turn cannot exhibit this loss, one act cannot disagree and one known latent possibility removes learning. This example uses the minimum counts in those senses. A permanent unknown good or bad arm with different known-body rates would not have supplied the common scalar equation requested.

**What the reference has that the physical read lacks.** It is the expected change of continuation worth across the possible posterior resolutions at the same physical landing. In this example the nonrenewal branch has Jensen gap $(1-p)H(0)+pH(1)-H(p)=4/15$, weighted by $1/2$ to give $2/15$. The immediate deficit is $1/15$. This gap is invariant to an additive constant in pay or bias. It is not another bit of the current posterior. Here $m$ already determines that posterior exactly. What $m$ and the physical $h=0$ do not supply by themselves is the **reference dependence of future pay on posterior resolution**. The two continuation pay levels and their probabilities matter. There is no prescription here for choosing acts using that quantity.

For a direct check that linear facts do not give a uniform sensitivity bound, allow nonrenewal probability $q<1$ and cost $c\in(0,1)$ in the same family, with the known renewal payoff marker centered and separated if needed. At the known endpoints $H(1)-H(0)=(1-c)/(1-q)$ by subtraction of their equations. The chord slope on the linear rising branch is $1+q(1-c)/(1-q)$ with a kink at $c/[1+q(1-c)/(1-q)]$. This follows from the two affine successor scores and the self-loop on the neutral branch. The relative slope change can be arbitrarily large for bounded one-turn pay. Even for fixed $q$ the kink defeats a uniform quadratic bound across merging cells that straddle it. No number of precision slots implies smoothness of the reference.

[SmallMemoryPay.lean](SmallMemoryPay.lean) checks the two splitting identities, the centered cell bound from support and sensitivity premises, the one-state average equation and the exact finite-life recursion and value. The probabilistic interpretation, program comparisons, Gaussian and KL bounds, collision and scale examples are by hand.

**Rival for a tighter spectral price.** The KL route may be needlessly weak. If the reference has affine supports consistent through one full Bayes update, I expect the supporting payoff vectors themselves to telescope on a represented-belief equality course. This should price the newly replaced covariance directly plus a signed correction for incoming miscalibration. I will check whether the discrepancy of the honest belief and its representation gets charged twice.

### Stronger direct bound for a sequence of represented drops

There is a way around an accumulated calibration penalty under a stronger property of the reference. Normalize the supporting vector at a represented law $q$ to a payoff function $G_{x,q}(z)$ satisfying
$$
        H(x,b)\ge\langle b,G_{x,q}\rangle,\qquad
        H(x,q)=\langle q,G_{x,q}\rangle .
$$
Here $z$ is latent and additive constants are fixed by contact. Require **consistency through one observation**. On some small course with equality at the represented beliefs, the chosen supports satisfy, conditional on each actual latent state,
$$
 \rho+G_{x,q}(z)=
  \mathbb E[r+G_{x',q^+}(z')\mid x,z,a].
 \tag{20}
$$
Here $q^+$ is the exact update of the represented law on the newly observed row, before the small write changes it to $q'$. The model kernel must be common and the equality valid even for latent states the representation rules out if those states actually occur. This condition is much stronger than equality only after integrating against $q$. It is an existence condition for a bound, not an assumed ability to find these supports on lived data.

For finite-life values such supports exist by backward induction with a common choice at each belief, since each fixed continuation has a payoff vector. In the average equation with a finite latent space, convex $H$, interior $q$ and well-defined updates, the following explains a sufficient condition. Back up a supporting payoff vector at each successor and subtract $\rho$. At a current equality case this is an affine lower support of $H$ touching at $q$ by the Bayes conditioning identity. If the normalized support there is unique, the backup must be that support, giving (20). At boundary beliefs equality on the actual latent support or an explicit extension needs checking. Multiple supports can instead be allowed if consistent selections exist. Neither (20) nor Lipschitz dependence of the selections follows from the mere existence of a scalar average equation.

Put $E_t^H=\mathbb E[H(x_t,b_t)-\langle b_t,G_{x_t,q_t}\rangle]\ge0$. Averaging (20) over the real data gives a telescoping identity distinct from changing the physical law to the fitted law:
$$
 \begin{split}
 T\rho+\mathbb E H_0-\mathbb E[\textstyle\sum r_t+H_T]
 &=E_0^H-E_T^H+\sum_{t<T}\mathbb E\langle p_t,G_{x',q_t^+}-G_{x',q_{t+1}}\rangle,\\
 \langle p,G_{q^+}-G_{q'}\rangle
 &=D_H(q^+,q')+\langle p-q^+,G_{q^+}-G_{q'}\rangle .
 \end{split}
 \tag{21}
$$
In the second line $x'$ is fixed. The first term there is nonnegative. The correction can have either sign. There is **no sum of past calibration errors** in addition to these terms. For exact birth, discarding the nonpositive end term yields a direct upper bound on the loss of the best agent allowed that small interface. Ordinary total pay again needs at most one span of $H$. If (20) fails, the missing summand is precisely its left side minus its right side in expectation, which need not be small.

The simplest norm version of (21) bounds each charge by $\|G_{q^+}-G_{q'}\|_\infty$ on the actual latent support. Consequently if the normalized supporting payoffs have local Lipschitz constant $L_t$ along the covariance replacement in trace norm, the bound for a common mean and harmonic drop is
$$
 \boxed{\quad V-V_M\le \operatorname{span} H+E_0^H+
       \sum_{t<T}\mathbb E\left[L_t\sum_{j\in\text{dropped block}}|v_j-\bar v|\right].\quad}
 \tag{22}
$$
Here the norm is on the shared covariance parameter, with the multiplier including all its uses. For the usual one new direction discarded into a baseline of multiplicity $K-1$, with precision $a$ and surplus $s$ on that direction, the trace distance is exactly $2(1-1/K)s/[a(a+s)]$. This follows from one eigenvalue $1/(a+s)$ and $K-1$ at $1/a$. If $G$ is differentiable along the drop one can instead integrate its derivative paired with the actual conditional law over that segment, keeping directions and cancellation. On unbounded latent spaces a weighted supremum and a bound on the corresponding actual latent moment suffice. At a kink the normalized supporting payoffs may jump even for arbitrarily small drops. Equations (14) and (21) then say different things. The first uses the honest coarsening and needs no fidelity of the represented model. The second directly prices the actual matrix replacement, with a stronger reference requirement and no identification of its multiplier from the eigenvalues. Neither gives an automatic small uniform price for linear facts.

The `represented`, `represented_bound` and `harmonic_distance` theorems in [SmallMemoryPay.lean](SmallMemoryPay.lean) check the telescoping in (21), the product bound given the consistency and sensitivity premises, and the exact trace distance. For (22) the entire difference between the one-row represented posterior and what is written must be that harmonic replacement. If other parts change as well, use the full difference in (21) or add their charges. The finite-life support argument and the average-equation conditions are by hand.

## After 351, worth on the agent's own state. Rivals before calculation

* I predict a **signed flow of actual conditional transitions** identifies exactly the value comparisons with zero dependence on a common pay offset. Residual variation in the level of uncertainty alone will not be the right denominator. A noisy raw landing difference can appear to provide variation even in a null direction. In the one-bit example uncertainty may be determined by the mean, so a separate uncertainty derivative need not exist as an identifiable quantity.
* I expect the new memory itself to be a legitimate observed successor when the write is the one being priced. Reading an old critic into the successor label should leave a second error, on top of changes in act and write laws. I expect a current-way read from pooled transitions to be wrong even on a fully visited two-state chain if interventions changed over time.
* I predict the reference gap cannot be the mass, or even the sum of advantages, at unvisited states. It should depend on missing **controlled rows**, their repeatability and any losses on the way to them, plus failure of a small state to carry the conditional law. The same one-bit trajectory may charge the whole gain to a visited prior under one extension of the present way and to a different place under another. I will check whether an exact price independent of how the off-support worth is extended can be stated.

**Rival from the posterior itself.** For a true static posterior I predict the predictable change of variance is the conditional squared movement of its mean. That change has finite total budget on one life. Consequently a raw coefficient of uncertainty might have *bounded* total identifying variation even if the learner continually updates and no information is thrown away. Renewals, real change or recurrent drops could reopen the budget. I will separate this statement about a noisy estimating equation from identifiability with noiseless rows or stronger physical structure.

### What is identified about the present way

Let $s=(x,m,u)$ include all the internal quantities actually relevant to the question. Fix the way of acting and writing as a map, **not** the realized weights. Denote the map by $\pi$. If its future evolution depends on omitted counters or learning state, either include them or retain the error term below. The required on-course hypothesis is that a single scalar $\rho$ and a relative value $h$ satisfy
$$
 \mathbb E[r_t+h(s_{t+1})\mid\mathcal F_t]=\rho+h(s_t)
 \tag{23}
$$
where $\mathcal F_t$ is the observed past through the current state, before drawing any private act randomness. A stationary Markov law on $s$ with its average-pay solution suffices. Conditional equality is weaker than full Markov closure. Equality only after averaging all histories with the same $s$ need not give the worth from an individual history, or survive a new way of acting. A scalar gain may not exist across recurrent classes. All uses of (23) below assume it where claimed.

**The test in finite cells.** For each observed starting cell $s$ record its count, pay sum and successor counts. Write $y_s$ for the mean pay and $D_s=e_s^T-P_s$ for the difference between the starting indicator and the conditional mean successor indicator. In the population use the true conditional means. Their table on the recurrent rows is identifiable from one life when the visits diverge and the conditional law is stable. With empirical means the same algebra tests the empirical equation. For two cells $s_1=(x,m,u_1)$, $s_0=(x,m,u_0)$, let $l=e_{s_1}-e_{s_0}$. The exact condition for identifying the contrast from those equations alone, when they are consistent, is
$$
 \boxed{\quad \exists\lambda:\quad
         \sum_s\lambda_s=0,\qquad \sum_s\lambda_s D_s=l^T .
     \qquad h(s_1)-h(s_0)=\sum_s\lambda_s y_s .\quad}
 \tag{24}
$$
This is a signed combination of **conditional rows**. Each row contributes outflow at the current cell, inflow distributed as its actual landings. The zero sum removes the unknown common pay rate. Necessity follows because a linear functional is fixed on the solutions iff it kills the null space of $[\mathbf1,D]$, equivalently its coefficient vector belongs to the row span. If it fails, a null vector changes the requested answer with the same conditional equations. If a gain is independently known, the first condition on $\lambda$ can be omitted after subtracting it. With one irreducible finite recurrent class every contrast within that class passes. The null space of $I-P$ there consists of constants by the maximum principle, and the added intercept cannot be in its image by multiplying by the stationary law. A single life need not identify transient rows, contrasts to other closed classes or their relative normalizations.

There is a numerical qualification. The magnitude of the witness matters. With observed counts $N_s$ a useful size is $\sum_s |\lambda_s|/\sqrt{N_s}$. A large value means an ill-conditioned comparison even if (24) passes. A never-seen cell cannot be assigned empirical conditional means, and a rare stochastic landing can look impossible. No finite observed rank certifies a population law without assumptions. One can apply (24) to model-specified columns $D_s\phi$ for a closed value class instead of all cell indicators. That identifies only what those restrictions imply. For unrestricted continuous weights the desired comparison requires support at both values or appropriate limits under continuity. With a differentiable model one needs enough local variation or structure to determine the requested component of the differential. For example two transverse limiting directions in a plane can identify every directional derivative there. Arbitrary interpolation between isolated observed states does not identify a derivative. A perfectly honest posterior can itself constrain the admissible $(m,u)$ to a lower-dimensional set.

**Scalar slope and the leftover variation.** Suppose on the rows of interest $h(s)=f(x,m)+\beta u$ with a declared nuisance space for $f$, for example arbitrary functions of the finite pair $(x,m)$. This is a test of such a representation, not an instruction to give a network extra features. Form
$$
 d_s=u(s)-\mathbb E[u(s')\mid s],\quad
 Z=\operatorname{span}\{\mathbf1,\ f(x,m)-\mathbb E[f(x',m')\mid s]\},\quad
 v=d-\operatorname{proj}_Z d .
$$
Use the visit-weighted inner product. Then $\beta$ is identified by the mean equations iff $\langle v,v\rangle>0$, and
$$
       \beta=\langle v,y\rangle/\langle v,v\rangle .
 \tag{25}
$$
Indeed $\langle v,d\rangle=\langle v,v\rangle$ and $v$ annihilates every nuisance column. At zero, adding any multiple of $d$ to the slope contribution can be undone in $Z$. Multiple directions use the residual Gram and only its range is identified. In an irreducible finite class, level collinearity modulo constants and exact conditional-difference collinearity coincide in population, but their conditioning and the valid estimator can differ greatly.

Plain partial regression of pay on $u$ at fixed $(x,m)$ fails. For example let $x,u$ be independent fair signs in stationarity, $x'=u$, $u'$ a fresh sign, and $r=x-u$. Equation (23) has $\rho=0$, $h=x$, so the true slope is zero. Removing only the contemporaneous $x$ gives slope $-1$. Removing the conditional nuisance difference $x-u$ gives zero. Nor may one regress on the **realized** successor difference with the same row's noise. For a fresh fair sign $u'$ and pay $r=u$, the true $h=u$ has slope one, whereas regressing $r$ on $u-u'$ gives $1/2$. The conditional difference here is $u$. In large spaces, instruments measured before the landing can take the place of cell averages. Stack their moments against $(1,\phi(s)-\phi(s'))$ and pay. The same row-span test holds for these moment equations, provided their conditional residuals are centered. No unobserved successor needs to be filled in.

**Zero of pay.** Adding a constant $c$ to every pay on the same course changes $\rho$ to $\rho+c$. Neither (24) nor (25) changes since the witness annihilates the constant. In an instrument fit the intercept column is the instrument sum, so the right side changes by exactly $c$ times that column, also for finite samples. This requires an unrestricted unpenalized intercept or an equivalent centering, not shrinkage toward a particular reward origin. This algebra is conditional on the same state record. For an end-to-end rerun, if pay enters the write, the two memories must correspond under a change of coordinates and the actor and update must commute with that change. Formally, if $T_c$ relates initial states, corresponding states issue the same act, and $F_c(T_c s,a,\text{row}+c)=T_c F(s,a,\text{row})$, induction gives corresponding courses. Without it a changed reward offset can alter what is written and hence which rows are lived even with a perfectly invariant final regression.

### When the belief runs out of variation

For a square-integrable **static** hidden scalar $B$ let $m_t=\mathbb E[B\mid\mathcal F_t]$, $u_t=\operatorname{Var}(B\mid\mathcal F_t)$ for nested full evidence. Then
$$
 d_t=u_t-\mathbb E[u_{t+1}\mid\mathcal F_t]
    =\mathbb E[(m_{t+1}-m_t)^2\mid\mathcal F_t],\qquad
 \sum_{t<T}\mathbb E d_t=\mathbb E u_0-\mathbb E u_T .
$$
This is conditional total variance. If $u_t\le U$, then $\sum_t\mathbb E d_t^2\le U\mathbb E u_0$ even before removing the nuisance directions. Conditioning further down to the actual current cell only decreases this expected squared energy when the variance itself is retained. For the raw variance slope in (25), an indefinitely long stream of tiny posterior updates therefore need not give indefinitely growing precision.

For a sharp limitation of **these equations**, take known predictable $d_t$ in a direct regression with independent unit Gaussian residuals and all other terms known. If the design law is common or generated by the same predictable feedback functions under both slopes, the expected log likelihood ratio between slopes differing by $b$ is $b^2\mathbb E\sum d_t^2/2$. With a bounded budget a small fixed separation cannot be distinguished with vanishing worst-case error. This is an experiment with that noisy row channel, not an assertion that real Bellman errors have independent unit noise or exhaust all information in a particular body. A noiseless relation, decreasing conditional noise, other informative equations, or a nonlinear use with much larger sensitivity can change the result. For fresh change or renewal there can be repeated input of variance. Forgetting can also replenish it, but repeated **numbers** created by a write do not establish the required conditional law. In the one-bit case $u=m(1-m)$ even with renewal. A separate partial effect of $u$ at fixed $m$ is undefined on that belief family. The relevant contrast there is the change along the feasible beliefs, not a free-coordinate slope.

### The fact and the moving answer

A primitive fact is the actual starting information, issued act and returned physical row, including pay. The pair of memory states before and after the write is also an observed transition **for the writer actually used**. The memory motion is part of that transition, not a second measurement noise to add to pay. It is not automatically a sample of what a different write would produce. A nonlinear write can use more of the physical law than its mean. For instance two centered signals with the same mean and different variances have different mean squared innovations. Storing just the physical mean landing in 340 will not identify the transition of a variance statistic driven by a squared innovation. For a fixed value space the needed successor facts are expectations of its successor coordinates under the actual map. On finite cells these are precisely successor counts. Applying the current value coefficients to those facts at **read** time allows the coefficients to change. Carrying $r_i-\hat\rho_i+\hat h_i(s_{i+1})$ as a permanently observed label writes the old critic into the answer. Replacing it by a conditional Bellman moment evaluated with the same tested $h$ on both sides avoids that particular error. This need not imply a small moment table or identify any missing row.

Here is a quantitative separation. Write $\pi_i,F_i$ for the conditional act law and the realized write program in force before a row, and $P_i$ for the external conditional row kernel given the actual history and act. Include private randomness in the row where necessary. Take the present way $\pi,F$ and a reference external kernel $P$ at the retained state. For a function $g$ and external row $o$ abbreviate $R_F(g)=r(o)+g(F(s,a,o))$, including the next public state. All the following terms condition on the **actual starting state**. For the target relative value $h$ satisfying $\pi P R_F(h)=\rho+h(s)$,
$$
 \begin{split}
 r_i+h(s_{i+1})-\rho-h(s_i)
  ={}&\underbrace{R_{F_i}(h)-\pi_iP_iR_{F_i}(h)}_{\text{sampling}}\\
   &+\underbrace{\pi_i(P_i-P)R_{F_i}(h)}_{\text{hidden history or changed body}}\\
   &+\underbrace{\pi_iP[h(F_i)-h(F)]}_{\text{changed write}}\\
   &+\underbrace{(\pi_i-\pi)P R_F(h)}_{\text{changed acting}} .
 \end{split}
 \tag{26}
$$
Movement of $m,u$ under the **same** write produces no changed-write term. If the target is the adaptive procedure itself and it is closed in the given state, use that procedure for both maps. A claim about the current fixed program from data collected by older programs is different. If $h$ has modulus $\omega$ in a common coordinate system, the write term is bounded by the conditional mean of $\omega(\|F_i-F\|)$ on the row. The act term is bounded by total variation of the act laws times the span of the conditional scores over acts. The hidden-history term has an analogous bound with row laws. These are bounds, not directions to evaluate alternative trajectories. If closure fails, $P$ may be only a mixture from one behavior. There may be no target $h(s)$ valid for other behaviors.

For a witness $\hat\lambda$ in (24) using the empirical rows, the error of $\sum_s\hat\lambda_s\bar r_s$ for $l^T h$ is **exactly** the sum of (26) with row weights $\hat\lambda_{s_i}/N_{s_i}$. This is immediate by substituting the flow and zero-sum constraints. If the witness is approximate, add $\rho\sum\hat\lambda_s+(\hat\lambda^T\hat D-l^T)h$. For bounded rewards and a fixed finite state table the sampling part, with probability at least $1-\delta$, is bounded by
$$
 C(\|r\|_\infty+\operatorname{span}h)
 \sqrt{\log(C' T/\delta)}
      \sum_s |\hat\lambda_s|/\sqrt{N_s}.
$$
Constants here may depend on the number of cells. To see this, apply the bounded martingale inequality at the visits to each cell to the pay and each real successor indicator minus its actual pre-row conditional mean. Union bound over cells, coordinates and counts through $T$. Contract the simultaneous inequalities with a centered version of $h$ and then the witness. This remains valid when the target $h$ and witness were selected at the end from that fixed table. Conditioning directly on a retrospective witness as if predictable would not. A changing learned coordinate family requires additional control or a compatible transport of rows. No bound on the other three terms follows from counts alone.

For old bootstrap labels the additional row error relative to a current-target label is
$$
     (\hat h_i-h)(s_{i+1})-(\hat\rho_i-\rho).
$$
It is charged through the same row weights if the labels replace the target on the right side. The normalization must be common. A changing offset in old values can correlate with the signed witness even though a single constant cannot. When summing moving Bellman differences directly, there is also the exact transport term
$$
 \sum_{i=0}^{T-1} [h_i(s_i)-h_i(s_{i+1})]
   = h_0(s_0)-h_T(s_T)+\sum_{i=0}^{T-1}[h_{i+1}(s_{i+1})-h_i(s_{i+1})].
$$
None of this says evaluation by bootstrapping is always biased. With the correct conditional moments and a common solution it is legitimate. Freezing earlier targets inside the fact fit and ignoring a moving policy are distinct mistakes.

**A two-cell reversal.** Alternate $u=0,1$ independently of acts. Pay is the act, either zero or one. An old way issues act $u$, the present way always issues one. The old contrast $h(1)-h(0)$ is $1/2$, the new one is zero. Pool equal numbers of complete cycles from both ways without conditioning on the act. The fitted contrast is $1/4$ however many cycles are repeated. Both states are visited equally and the target act occurs in both. Conditioning on that act recovers the present pay rows here. Thus a small error of a stationary critic on pooled memory transitions does not certify its value under the present policy.

**Rival before pricing improvement.** The weight for a comparison of two state values sums to zero. I expect the weight for pricing one controlled row against the present way to sum to **one**, because the current pay appears separately. If so, the remaining average gap should be the signed pay carried around unresolved controlled transitions after charging the identified rows that support their flow. This would survive arbitrary extensions of $h$ outside the lived cells, whereas a sum over missing states alone would not.

### What improvement on identified rows can close

Compare the present way with the full reference. This is an accounting theorem, not an act rule. To see which differences are identifiable first suppose a controlled row $j=(s,a)$ has identifiable expected pay $y_j$ and landing difference $D_j$. This may follow from repeated occurrences, or from a valid restriction on the common physical law. For instance if the conditional pay and successor probabilities are linear in a known row argument, every target row argument in the span of the observed ones has its conditional means fixed. A row is not identified merely because its starting state is familiar.

The average-pay advantage under the current way is $A_j=y_j-\rho-D_jh$. Its dependence on the unknown solution of the current equations is identified precisely when
$$
 \exists w:\quad\sum_s w_s=1,\qquad \sum_s w_s D_s=D_j,
 \qquad A_j=y_j-\sum_s w_s y_s .
 \tag{27}
$$
This is (24) applied to the functional $(\rho,h)\mapsto\rho+D_jh$. Its coefficient on the unknown rate is one. Hence adding $c$ to every pay cancels once again. One can also have directly identifiable contrasts without identifying the two terms separately, if the supplied structural equations imply them. For a deterministic action used at every visit to its cell the resulting on-policy row has zero advantage identically. No positive evidence about any other action follows from that equality. For a recurrent state and a stochastic current act law, the conditional average of its realized actions' advantages is zero. If all those actions are individually identified and none has positive advantage, each with positive mass is tied.

**The gap is net excess pay on a repeatable flow.** For the occupation statement take finite augmented states and actions, bounded pay, a fixed initial law and existing average rates. Denote the current rate by $\rho$. Carry the small writer along the full reference course for the definition of the comparison. Let $z$ be a sufficient full state for the true controlled law, including $s$. With a growing history one can instead use finite prefixes throughout and take limits of expected pay and the finite retained-state and transition counts where these exist. Any complete course has a time-averaged state-act occupation. Use $\mu_*$ from the optimal reference, or a limiting subsequence. A stationary occupation satisfies equality of incoming and outgoing mass, so $\sum_{z,a}\mu_*(z,a)D^*_{za}h=0$ for every bounded function of the retained state. Here $D^*_{za}h=h(s)-\mathbb E[h(s')\mid z,a]$, not an estimate based on earlier behavior. This identity also follows on a finite prefix in expectation with the difference of the two endpoint values divided by its length. No recurrence of the full belief space is needed for the finite-prefix version.

Take the controlled rows $I$ whose advantages the available equations identify. Use the current law's $h$ on its recurrent support and any bounded extension compatible with those identified contrasts elsewhere. Let $a_j=y_j-\rho-D_jh$ denote an assigned small-row advantage. On the unresolved rows $U$ this notation can use the true controlled law if it closes on $s$. More generally take any continuation of the small-row table there and account for the difference by
$$
             e_{za}=y^*_{za}-\rho-D^*_{za}h-a_{(s,a)} .
$$
This is the transfer error of the compressed row. If no shared small-row law exists on an unresolved row, keep the assigned small-row advantage fixed and retain the history-specific residual. Equivalently combine both terms on that row by summing the true advantage directly against the full joint occupation, before marginalizing. Only this combined contribution is invariant. Suppose improvement on identified advantages is exhausted, $a_j\le0$ on $I$, and write $c_j=-a_j$ there. Then
$$
 \boxed{\quad
 \rho_*-\rho
 =\sum_{(s,a)\in U}\mu_* a_{(s,a)}
  -\sum_{(s,a)\in I}\mu_*c_{(s,a)}
  +\sum_{z,a}\mu_*(z,a)e_{za}.
 \quad}\tag{28}
$$
The first two sums use the marginal of $\mu_*$ on the retained state and act. The first sum is **signed**. The identity is just integration of the true advantage and cancellation of the state potential. If the identified comparisons still have positive residuals, keep their signed advantages instead. If they are at most $\delta$, add at most $\delta\mu_*(I)$ to the bound ignoring the nonpositive part. For ordinary finite total pay relative to $T\rho$, the additional term for the comparator is $\mathbb E[h(s_0)-h(s_T)]$. For a difference of two finite totals subtract the analogous current course terms as well. The reference occupancy is a theoretical witness. It need not be measurable from the actual course.

A useful extension-free form follows by grouping consecutive unresolved rows of a closed small-state law in any comparison course. A stretch from $i$ through $j-1$ has expected charge
$$
       \mathbb E\left[\sum_{t=i}^{j-1}(r_t-\rho)+h(s_j)-h(s_i)\right].
$$
This uses predictable membership in the stretch and bounded stopping times, or the finite-horizon version by summing indicators. Only its endpoints require values. For this interpretation include in $I$ only rows starting and ending inside the region with identified values, or split the stretches at visits to that region, accounting for the departure row and return. A final stretch never returning has just a bounded final potential when the extension is bounded. This form and (28) are invariant to how the interior values of missing states are extended, though a decomposition into their individual state charges generally is not.

**Which bodies are solved.** A sufficient condition is that the retained state transfers the *conditional mean of pay plus next $h$* correctly under every relevant act and history, and that every row used by some optimum have identifiable nonpositive advantage. Full Markov sufficiency plus (27) and coverage of those rows suffices. Neither premise requires identifying the entire transition law if the relevant contrast is already known. More generally, at a point with no identified improvement, zero gap holds iff no attainable limiting occupation carries positive net right side in (28), with that occupation in place of $\mu_*$. Necessity follows by the same identity for each competitor. Sufficiency follows by applying it to the reference. This condition is structural. A stationary flow confined to an unreachable class is not an attainable witness from the specified start.

For a finite unichain body in which every admissible current way has the same recurrent support, suppose the same closure and row-identification conditions for all controls hold at each settled evaluation. A sequence of deterministic ways making only changes with nonnegative old advantages and at least one strict improvement on that support strictly increases average pay at every such change. Apply the occupancy identity with the next way in place of the reference. Each state on the common support has positive new mass. Finitely many deterministic ways imply termination if improvements are exhausted, and the preceding criterion gives optimal average pay. This describes a class and the implications of improvements, not a guarantee of precise evaluations during continual learning. With finite data one needs the error bounds in (26), enough gap to determine the signs or a direct residual bound, and a bound on what is not covered. No finite-time learning rate for a general agent follows.

**Sharp failures.**

* A one-state body always issuing zero and always paid zero has exactly the same entire course when the other act pays $+1$ and when it pays $-1$. Every state, its bias (modulo a constant) and its current rate are covered. The two reference gaps are one and zero. The missing quantity is a controlled comparison. Even the size of the gap cannot be inferred in general from the current course.
* A missed opportunity can require losses on identified rows. At state 0 a zero-pay act reaches 1 with probability $1/4$, otherwise stays at 0. Another act pays $-1/4$ and reaches 1 surely. At 1 both acts return to 0 and pay zero or one. The present way uses the two zero-pay acts, visits both states, $\rho=0$, $h=0$. Suppose the costly row at 0 is identified as well (for example by an earlier portion of the record or a known relation) and the unit-pay row at 1 is not. A cycle using the costly row and the unit-pay row has mean $3/8$. At rate $3/8$ the optimality equation holds with values $0,5/8$ since the slow row scores $5/32$ at 0. The unresolved positive term is $1/2$, the identified cost $1/8$, the gap $3/8$. Counting positive unvisited advantages alone overstates the gap.
* If the state does not transfer, even all state-act pairs can appear. In independent cycles a cue shows a fair sign and is erased by the write before the only paid act. Pay is the act times that sign for acts $\pm1$. A supplied independent random choice uses both acts at the identical paid state, and both conditional advantages there are zero. The full reader earns one per cycle. This is the transfer term in (28). The conditional expectation at the small state under the old law fails when an act depends on information erased from that state. This example concerns a given behavior law, not a suggestion to add randomization.

### The same one-bit life has two allocations of the gap

In 351 the neutral frozen course stays at $p=1/3$. The current **frozen reader as a map** uses the positive act at a known high bit and the neutral act at a known low bit. Its current rate is zero. Normalizing $h_\pi(p)=0$ gives $h_\pi(0)=0$ and $h_\pi(1)=6/5$, since the latter gains $3/5$ before a half chance of renewal. The unresolved positive-act advantage at the **visited** prior is $-1/15+(1/2)(1/3)(6/5)=2/15$. The known endpoints used by the reference have zero old advantage. The reference limiting masses are $1/2$ at the prior, $1/3$ at the low endpoint and $1/6$ at the high endpoint. Thus (28) gives $(1/2)(2/15)=1/15$. The actual data show only the neutral prior row and cannot identify this comparison.

Alternatively extend the identified zero potential by zero everywhere. This also is the bias of a reader neutral even at the high endpoint, observationally indistinguishable on this life. Now the excess at the prior is $-1/15$, and at the high endpoint it is $3/5$. The same total is $-1/30+1/10=1/15$. The amount assigned to unvisited states changed from zero to $1/10$. The full reference bias of 351 is a third object. It cannot be substituted for the current policy bias just because both are functions of belief. This is why the durable gap is the net excess along the feasible comparison flow, not a tax on states the agent never saw.

[LivedWorth.lean](LivedWorth.lean) checks the necessary and sufficient linear witness, its mass and pay-shift invariance for both contrasts and advantages, the residual slope formula, empirical witness error, variance-budget telescoping, change decomposition and the final balance cancellation in (28). The probability, transfer assumptions, attainable-flow and improvement arguments and examples are by hand.

**Rival before checking 351's short wording.** The sentence about sensitivity of reference worth to uncertainty may be read as a bound on the scalar value along the represented Gaussian family. I expect that interpretation to fail even for a single calibrated harmonic drop. A payoff whose best expected value is constant on every centered Gaussian could still require a different act for each variance. The mixture after erasing the variance need not be Gaussian.

**A qualification to 351.** Let a compulsory cue equiprobably specify one of two centered Gaussian laws on two latent coordinates, with covariance $\operatorname{diag}(v,w)$ or $\operatorname{diag}(w,v)$ for distinct positive $v,w$. The write keeps the exact zero mean and replaces the weak plane by its harmonic-precision approximation $((v+w)/2)I$. All other kept quantities are identical. There is one later act in $[0,1]$ at a common public state, with bounded pay
$$
           2a\cos(\theta_1)-a^2-\cos(\sqrt2\,\theta_1).
$$
Cycles repeat independently. For **every** centered Gaussian law, putting $z=\exp(-\operatorname{Var}(\theta_1)/2)$ gives expected pay $-(a-z)^2$ by the Gaussian characteristic function. The scalar best worth on the whole represented family is identically zero up to the common continuation offset. Its Lipschitz constant in that covariance is zero. Yet the best agent after the merge loses $(e^{-v/2}-e^{-w/2})^2/4$ per cycle. The honest coarse belief is a mixture, outside the represented family. Thus for a bound multiplying the harmonic displacement, 351 must use sensitivity of the **normalized supporting continuation payoffs** with the consistency in (20), or another valid control on actual-law pay. Scalar sensitivity works for the honest-belief displacement in (14). These two displacements cannot be interchanged. The example uses nonlinear bounded physical pay. It is a counterexample to an unrestricted scalar sensitivity reading, not a claim about a linear-Gaussian reward model.

**Positive example with a genuine uncertainty contrast at fixed mean.** Independent cycles have two stages. At the first stage the public place is fixed and the memory has just received a fair quality cue. The conditional hidden scalar is zero for one quality and a fair sign for the other. Thus both means are zero, and the uncertainty coordinate $u$ is zero or one. A compulsory row with zero pay reveals the scalar. At the second stage the now known scalar $Y$ yields pay $aY-a^2/2$ and the next cycle is independent. There are no action effects on evidence or transitions. A given way reading $a=Y$ at the second stage has rate $1/8$ and a first-stage value contrast of $1/2$ by (23). A way always issuing zero has contrast zero on the same state transitions. Both qualities and all successor endpoints recur, so (24) identifies the respective contrasts. Here even a single realized act at a given endpoint suffices to identify all immediate contrasts by the supplied payoff relation and observed $Y$. This body meets the closure criterion and the first way attains the reference. It demonstrates why worth of uncertainty depends on what the **present** way can do with a later answer.

The `translated_course` and `mixture_price` lemmas in [LivedWorth.lean](LivedWorth.lean) also check the induction under a commuting change of coordinates and the final two-payoff square identity. The Gaussian characteristic-function evaluation is by hand.

## After 352, rivals before calculation

* I expect a wrong transfer even if the overvalued act is lived infinitely often. A least-squares equation shares compromises across cells. When continuation differs by a visible condition, restricting the read to the same mean and variance can force a wrong sign of the act comparison in one cell. I will distinguish this from a wrong read that suppresses all contrary evidence.
* My first prediction is that a linear plus quadratic worth over the bit gives a biased limit even with exact stationary rows. I will derive the population equations of the actual script and compare the implied occupation of informative acts to the reported fraction. Retaining old policies may affect which limit is selected without causing the main shortage.
* I predict the present predictive variance is not closed under even one exact update. For a fixed span of possible future rows the mean and entire covariance bilinear form on that span should suffice for exact static linear facts. Whether a still smaller quotient exists should depend on the actual row transitions, process noise and the compression.

**Rival before solving the 352 population equations.** The (m,u) landing model is correctly specified, but the code uses instrumental policy evaluation rather than a regression on independent Bellman targets. I expect the fitted quadratic curvature to equal the coefficient of the quadratic in the least-squares projection of the positive part of the score difference under the policy's own occupation. This should have a unique interior crossing for each continuous interval. The fraction of *visits* among undecided intermediate bits will understate the fraction of fresh bits because declined ones persist. For the attack I expect homogeneous persistence with a visible but omitted payoff condition to suffice even with an exact landing fit.

**Rival for a transfer attack with fully observed outcomes.** Keep the exact same renewal probability and landing map as 352. Let each bit have a visible cost, persistent until renewal, that the script uses exactly for immediate pay but omits from the continuation. I expect a rare high-cost class with mean just below its immediate cost to be tried for good even if that class itself supplies infinitely many observed outcomes. I will seek a population fixed point with full-rank landing regressions and strict margins. Conversely cheap hidden opportunities can be missed forever. A still stronger rival is to let the current known cost stay unchanged and make the pay when returning to a known bit depend on the public place.

**Sharper rival for false transfer.** Varying the stake multiplying pay keeps the exact same true break-even comparison in the fresh bit, while changing the magnitude of the continuation at the known endpoint. I predict an exact four-type fixed point with a strict false positive, a strict false negative and full rank for the script's two landing fits. If the ranks and margins hold, the law of large numbers should make this a genuine local lock from sufficiently accurate finite records. I will not infer convergence from birth just from a fixed point.

**Rival for convergence on the two intervals.** The stationary crossing alone need not establish convergence with a growing table of older ways. I suspect a stronger argument is possible. At each age the conditional landing regression has a correct linear target. Once its two act designs grow in rank with vanishing uncertainty, all asymptotic mixtures of earlier ways reduce to one submeasure of active fresh bits. A convex bound on its moments may force the same crossing for every limit, without declaring an age to discard past rows.

**Rival for the mixture bound.** In the reduced population matrix I expect the third column to be independent of the threshold because the new-bit visit weight is exactly $1/(1+a)$. Determinant polarization in three independently indexed past thresholds would then give a rational enclosure by polynomial coefficients on boxes. I will use exact polynomial identities to test this claim. This is a proof about occupancy mixtures of the given law, not a search for counterfactual acts.

**Rival for a checkable convergence proof.** Subject to consistency of the two action landing fits, I expect every subsequential occupation to be a mixture of stationary threshold occupations. The estimated values change by vanishing amounts even though yesterday's row already contains today's bit. Stationarity conditional on the slowly changing threshold should remove the need to pretend it is independent of that bit. I will try to certify a strict contraction for arbitrary mixtures by bounding the coefficients of three polynomials of degree four.

**Stronger attack before checking the numbers.** A low-stake costly bit and a higher-stake cheaper bit can have the same $m,u$, with immediate pay order opposite to the correct order. I expect a single shared landing bonus to misclassify at least one on every renewal regardless of training, and a full-rank wrong fixed point to misclassify both. This would avoid needing a claim about which basin a cold run selects.

**Rival before the compressed closure case.** With one-dimensional future inputs the exact Kalman block should close, but I expect a harmonic truncation outside that block to change its own future variance. I will check a three-dimensional one-slot example. The proposed repair is to retain the projected slot directions and their full lengths and baseline. Their small Gram should suffice to do the drop on the projected subspace without reconstructing the hidden directions, when the tie convention permits it.

### First attack. A correct landing law with a permanently wrong transfer

Keep 352's independent renewal probability $1/2$ and its exact belief. At every renewal draw one of the following four **visible** types uniformly. The stake $k$ and cost $c$ persist with the bit. The expected pay of act 1 is $k(m-c)$ and act 0 pays zero. Use the same independent centered luck on act 1 as in 352, with the bit revealed as there. Give the script the exact immediate contrast $k(m-c)$, but leave both its continuation fits on $(1,m,u)$, $u=m(1-m)$, as in the experiment.

| type | fresh $q$ | $k$ | $c$ | full reference excess per turn of the type if active from birth | strict fitted sign below |
|---|---:|---:|---:|---:|---:|
| A | .1 | 1 | .4 | −.12 | − |
| B | .3 | .1 | .6 | −.009 | + |
| C | .3 | 1 | .4 | .04 | − |
| D | .6 | 1 | .4 | .28 | + |

The signed column compares immediate commitment upon arrival followed by the known-bit optimum to remaining inactive on that type. It is $S(q,k,c)=k[(1-c/2)q-c/2]$. Indeed a known high bit has $2k(1-c)$ more continuation pay than a known low bit. After subtracting the common renewal offset, the high and low values are $2k(1-c)$ and zero. The two branches at the fresh bit have scores $2S$ and half the fresh relative value. The reference relative value there is $2\max(0,S)$, with that same origin. These are small-body pay identities.

**Failure from birth, independent of convergence.** The script's learned landing difference contracted with its value coefficients is the same scalar at B and C whenever their prior arrives. This remains true on the arrival row because the preceding update sees the new $m,u$, not the new stake and cost. Conditional on the old history and a fresh $q=.3$, the two types are equally likely. The immediate contrasts are $-.03$ and $-.1$, in the wrong order for a common adjustment. Any positive decision on C forces the same decision on B. Acting on B loses $.018$ in the reference equation, while declining C loses $.04$. At least one must be wrong. After the first row each of these fresh types has unconditional probability $1/8$ per turn. The expected shortfall is at least $9(T-1)/4000$ up to one bounded endpoint, even for continuously moving fits. No amount of contradictory evidence can fix this ordering within the stated interface.

**A second failure, even at full rank.** Consider the stationary choices shown in the last column, with the usual known-bit choices. Define $\phi=(1,m,u)^T$, write the fitted value as $2b m-2g u$ and absorb the constant part of the renewal continuation and the rate into $z$. The conditional residual at type $(k,c)$ and act $a$ is
$$
                a k(m-c)-z-bm+g(1+a)u.
 \tag{29}
$$
The exact landing law is common across types. Its act difference in $(m',u')$ is $(0,-u/2)$. The fitted gain adjustment is therefore $g u$. For each fresh type an inactive prior occupies its whole type mass, while an active one occupies half, with the other half split between the known endpoints in proportions $1-q,q$. Both act designs have rank three. The passive design sees $0,.1,.3$, the active design $.3,.6,1$. With that occupation the three equations of zero mean residual against $\phi$ give
$$
 z=-225863/8612750,\qquad b=401252/861275,\qquad
 g=316603/1033530\simeq .306332.
$$
The signs are strict including the two wrong ones. The fitted policy loses $(.009+.04)/4=49/4000$ per turn. Infinitely many realized B outcomes are part of the very equations that keep B wrong. On C the missing outcomes are never seen.

This is a local lock. The landing and value equations have invertible population matrices (the value argument below also follows by irreducibility on the observed cells), and the strict margins persist on a neighborhood of the joint normalized totals. For the fixed choices the independent renewals imply a strong law from each starting cell. From a sufficiently large initial record in a smaller neighborhood, the chance of staying inside the larger one forever tends to one as the initial count grows. To see it, the centered future partial sums divided by old count plus elapsed rows converge uniformly to zero almost surely as the old count increases, by the strong law and separating a finite prefix. Until first exit the actual choices are those fixed choices. This proves local persistence, **not** a claim that the script's particular cold initialization reaches this fixed point with a specified probability. The preceding ordering floor does apply from its first renewal.

What has to be distinguished is the payoff law which remains in force after the bit is resolved. In this body the known-endpoint continuation contrast is proportional to $k(1-c)$, and the value of the unresolved state depends on $S(q,k,c)$. Reading the persistent public type, including its interaction with the bit, suffices here. An additive type offset alone cancels between known and unresolved branches. Having the exact posterior variance does not supply the missing dependence.

### The regular limit of the actual 352 fit

In the original two continuous bodies, put $k=1,c=2/5$ and let $F$ be the fresh uniform law on $[l,h]$. The result below is conditional only on the two landing fits remaining identified. A sufficient observable event is $\liminf\lambda_{\min}(X_n/n)>0$ with the script's full six-column act design. On this event the limiting numbers below hold almost surely, even retaining the whole earlier course. I have not assumed the 600 finite lives establish this infinite-time condition or proved all possible cold starts satisfy it.

The program fits $\sum\phi_i(1,\phi_{i,2:}-\phi'_{i,2:})$ against $\sum\phi_i r_i$. This is the instrumental average-pay equation, not ordinary least squares on realized differences. Conditional on the row before landing,
$$
 \mathbb E[m']=\tfrac12(m+\mathbb E_F q),\qquad
 \mathbb E[u']=\tfrac12((1-a)u+\mathbb E_F u(q)).
$$
The unknown active bit is resolved, and at known endpoints $u=0$ already. The linear act-interaction regression in the script therefore has the correct conditional target. With the rank condition, bounded martingale differences make its coefficient errors vanish. A purely linear read of $m$ has no mean landing contrast in this population equation. The script's intercept regularization $10^{-6}$ means exact shift invariance at every finite age is not algebraically guaranteed. Its effect vanishes at a regular limit. The lead's measured shift test is a separate result.

For the quadratic read, (29) follows with $z$ equal to the rate minus half the fresh fitted worth. The gain has limiting form $m-c+g u$. For any bounded $g$ this polynomial has exactly one crossing $t$ in $(0,1)$, since it is negative at zero and positive at one. The known endpoints have strict signs. This is a description of the script's decisions, not a proposed act rule. For averaging over the fresh distribution, clip the crossing to $[l,h]$ when needed. For a polynomial $f$ define
$$
 \begin{split}
 L_t(f)&=\tfrac12\int_t^h [f(q)+q f(1)]\,dF(q),\\
 M_t(f)&=\int_l^t f(q)\,dF(q)+L_t(f)+\tfrac12 f(0)\int_t^h(1-q)\,dF(q).
 \end{split}
$$
These are the active and total stationary occupation integrals. In particular $M_t(fu)+L_t(fu)=\int fu\,dF$ because a declined prior occurs twice as often as an accepted prior of the same fresh mass. Let
$$
 A(t)=M_t(\phi),\quad B(t)=M_t(m\phi),\quad C=\int u\phi\,dF,\quad
 R(t)=L_t((m-c)\phi).
$$
Then $A z+B b-C g=R$ and
$$
 G(t)=\frac{\det[A(t),B(t),-R(t)]}{\det[A(t),B(t),C]},\qquad
 t-c+G(t)t(1-t)=0.
 \tag{30}
$$
Equivalently, at a fixed point the quadratic $z+bm-gu$ is the least-squares projection of $(m-c+gu)_+$ under $M_t$. Its coefficient of $m^2$ is $g$. The exact optimal bias instead has the kink $2\max(0,.8m-.2)$ above the common low endpoint. The negative $u$ coefficient here expresses curvature of a fit on the one-dimensional set $u=m(1-m)$, not an independent derivative in uncertainty.

| fresh law | crossing $t$ | $g$ | coefficient of $u$ | coefficient of $m$ | average pay | share of possible gain | fraction of fresh middle bits taken | fraction of middle **visits** taken |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $[0,.8]$ | .305350849 | .446223 | −.892446 | 1.292399 | .149718 | .863835 | .630994 | .460914 |
| $[.2,.45]$ | .282246839 | .581257 | −1.162514 | 1.242704 | .062336 | .953784 | .785021 | .646119 |

The pay is $\int_t^h(.8q-.2)\,dF$. The gain share equals $1-[(t-.25)/.15]^2$ by integrating a triangle of missed pay. The fresh fraction among $.25<q<.4$ is $(.4-t)/.15$. The script's `tr` counts undecided **visits**, so its limiting fraction is $(.4-t)/[(.4-t)+2(t-.25)]$. The script does not count every fresh bit once. This explains how a moderate try fraction coexists with high pay. The remaining shortage at the regular limit is intrinsic to the value projection and its induced visitation. The measured finite-age difference, particularly on the narrow law, is not apportioned among estimation noise, regularization and earlier rows by this argument.

### Why mixtures of earlier ways do not shift this regular limit

First the value coefficients stay bounded and their consecutive differences vanish. Along any subsequential occupation limit the current and successor marginals agree by telescoping. For any function $v$ in the value span, the mean of $v(m)[v(m)-v(m')]$ is half the mean of the squared difference. A renewal contributes at least $\operatorname{Var}_F v/4$ to this last half-expectation. On nonconstant linear combinations of $m,u$ this is positive definite. The rate equation has a constant first column in the design and the mean differences vanish. Equivalently center $v$ at its occupation mean to remove the rate. This proves nonsingularity for every subsequential limiting value matrix. By compactness the inverses of the normalized matrices are eventually bounded. The raw increments are bounded, so the fitted coefficients change by $O(1/n)$. The same holds for the landing coefficients under the stated rank condition.

Take a subsequential limiting occupation of $m,a$ and the slowly moving scalar $g$. The empirical sum of $\psi(g_i)(f(m_{i+1})-f(m_i))$ divided by $n$ tends to zero for any continuous $\psi,f$ by summation by parts. The predicted conditional law can replace each landing by bounded martingale convergence (use countable dense test functions). Thus conditional on almost every limiting $g$, the corresponding occupation is stationary. On the interior its state marginal is half the fresh law plus half its passive submeasure. It has no atoms there. Consequently ties at the limiting crossing carry no mass. The consistent landing fit and bounded value coefficients imply the signs away from the crossing agree with those above. Solving the stationarity identity yields precisely $M_t,L_t$, including the endpoint masses. This argument does not condition on the current coefficients as if independent of the latest arriving bit. The limiting overall moments are therefore mixtures over past clipped crossings. This remains true if the coefficients themselves have not yet been shown to converge.

For completeness the following exact arithmetic certifies that the mixture iteration shrinks. Write $N(x,y,z)=\det[A(x),B(y),-R(z)]$, $D(x,y,z)=\det[A(x),B(y),C]$ and symmetrize each over the six permutations of its arguments. By multilinearity the ratio for any mixture is $\mathbb E N/\mathbb E D$ with three independent indices drawn from the **occupation measure on crossings**. This is just a product integral of three columns. No histories are drawn to use it. Each polynomial has degree at most four in each argument. On an interval $I$ use degree-four Bernstein coefficients on $I^3$. Their basis functions are nonnegative and sum to one. If every denominator coefficient is positive then the ratio is between the smallest and largest coefficient ratios for every mixture supported there.

[belief_limit_certificate.py](belief_limit_certificate.py) performs only rational polynomial arithmetic. It expands integral monomials in this basis using $z^j=\sum_i {i\choose j}/{4\choose j}\,B_i^4(z)$ on the unit interval. Checked enclosures for the possible clipping intervals are
$$
 \begin{split}
 [0,.8]&\longrightarrow[0,.45]\longrightarrow[.25,1/3]\longrightarrow[.30,.31],\\
 [.2,.45]&\longrightarrow[.2,.4]\longrightarrow[.25,1/3]\longrightarrow[.27,.30].
 \end{split}
$$
These constrain the set of subsequential limiting crossings. They do not constrain the transient path. Both final intervals map inside themselves. On each final box let $d_0$ be the least denominator coefficient and $B_0$ the largest absolute Bernstein coefficient of $\partial_x(N-vD)$ for $v$ at either end of the coefficient-ratio interval. This derivative uses the adjacent control-point difference times $4/|I|$. Symmetry handles the other two arguments. Compare a mixture with the point fixed crossing $t_*$ by subtracting $G(t_*)D$ in its numerator. The mean value bound gives gain difference at most $3B_0\sup|t-t_*|/d_0$. The map from positive gain to crossing has derivative magnitude $t(1-t)/[1+g(1-2t)]\le1/4$ there. The rational checks bound $3B_0/(4d_0)$ by $.2$ and $1/3$ respectively. Opposite signs of (30) at adjacent billionths bracket roots in $(.305350848,.305350849)$ and $(.282246839,.282246840)$. Every limiting crossing is therefore within a strict fraction of the largest limiting distance to the corresponding root. Compactness forces that distance to zero. This proves convergence on the stated regular event, not just local stability of an iteration with a fixed policy. The certificate also rules out another regular interior solution. The constant-$q$ law has no such rank guarantee.

### What the belief read needs for the next write

There are two different closure questions. A statistic sufficient to compute one scalar value at the current point need not reproduce the conditional law of observed pay and its own next value. For a fixed way, the weakest mean equation needs only the conditional expectation of pay plus next worth to agree in each merged cell, including its future recurrences. For a reusable state under an entire set of continuations, distributions over the requested rows matter. If different external histories induce different physical row laws despite the same retained belief, even exposing the whole fitted matrix to the critic need not close the actual process. The following positive results assume calibrated Gaussian linear facts, or refer explicitly just to the update map.

**Two directions already break present variance.** Start with zero mean and either covariance
$$
             C_0=I_2,\qquad C_1=\begin{pmatrix}1&1/2\\1/2&1\end{pmatrix}.
$$
A previous observed cue determined which covariance is present. The current physical input is $e_1$. Both diagonal variances are identical. A compulsory direct noisy measurement $Y=\theta_1+\epsilon$ with unit Gaussian noise is followed by a paid use $a\theta_2-a^2/2$ at physical input $e_2$. The next mean read is $a=C_{21}Y/2$, the next variance in direction 2 is $1-C_{21}^2/2$, and the expected pay is $C_{21}^2/4$. Thus the value differs by $1/16$ and even the next uncertainty differs, for identical present mean, place and $x^TCx$. The first measurement distribution itself is identical. Independent repetition makes this a difference of average-pay biases at the measurement state. Both precisions fit one direction plus an isotropic baseline. With one nonzero known scalar input and the same known scales, the single variance does determine a one-dimensional covariance, so two directions are minimal on that understanding. A zero input or an unobserved scale can of course hide uncertainty earlier.

**Exact linear Gaussian update.** Let $V$ have orthonormal columns spanning the current and all possible future input rows of interest, $x=Vf$. For one scalar answer, with measurement variance $R$ and isotropic drift $d$, put $p=V^Tm$, $G=V^TCV$, $C=A^{-1}$. The needed mean and covariance updates in this subspace are
$$
 p^+=p+\frac{G f}{R+f^TGf}(Y-f^Tp),\qquad
 G_{\rm next}=G-\frac{G f f^T G}{R+f^TG f}+dI .
$$
The corresponding cross term at a later input $y$ is $y^TCx$, not determined by the two marginal variances. For several outputs with shared Gaussian shape, $p$ contains all needed projected mean columns. One needs the output covariance or its relevant contractions as well. If some columns predict the landing, retain their joint law with pay to the extent the write or future inputs use it. Known correlated covariance with a common ratio can be whitened as above. Unequal ratios, changing features or unknown correlated scales need more in general. Deterministic scale-learning auxiliaries that affect the update must themselves close under the reduction. The formulas do not turn guessed scales into an honest posterior.

The full projected Gram is sufficient for this update and is sometimes necessary even just to continue reading worth. For instance a later compulsory physical cue can have a direction $f$ with support on the unit sphere in this subspace. A forced noisy scalar observation in that direction followed by the same quadratic use in that direction has conditional expected optimal pay $z^2/[2(z+R)]$ for $z=f^TGf$ and zero starting mean. This is strictly increasing for $z>0$. Thus two matrices represented by one recurrent summary before the cue must agree on every such quadratic form, and by polarization must agree on the entire block. This argument assumes the omitted matrix cannot later be consulted by another part of the recurrent state. If the actor retains the full matrix and the critic only takes a scalar input extracted from it each turn, the critic's current input still need not be a closed state. For a span of dimension $p_0$ the open positive definite family requires at least $p_0(p_0+1)/2$ continuous real coordinates for that stand-alone summary by invariance of domain. For a single given visit law with fewer uses this is not a universal minimum. In particular a read of a fixed scalar functional alone can cost much less.

**The harmonic write needs information outside the future input span.** With three coordinates and one slot let $A$ be either $\operatorname{diag}(1,3/2,1)$ or $\operatorname{diag}(1,3,1)$. Only $x=e_1$ will ever appear. The means and the entire projected covariance agree. A unit-noise observation raises the first precision to two in both. In the first case the slot keeps that coordinate and its variance becomes $1/2$. In the second case the slot keeps coordinate two. Harmonic pooling replaces the first variance by $(1/2+1)/2=3/4$. There is no eigenvalue tie. Thus even the **whole exact future block** can fail to close when the approximating write itself consults other directions.

There is a smaller exact description of the specified write when the future span is small. With $A=aI+B^TB$ retain the baseline, $R_B=BV$, and the slot Gram $H_B=BB^T$. Then
$$
       G=a^{-1}[I-R_B^T(aI+H_B)^{-1}R_B].
$$
The stack after an observation appends row $x^T/\sqrt R$ to $B$. Its projection appends $f^T/\sqrt R$ to $R_B$. Its Gram appends off-diagonal $R_B f/\sqrt R$ and diagonal $f^Tf/R$. The spectral rotation and rescaling of the rows are therefore known in slot coordinates. Apply those same left factors to the projected stack and its Gram, updating $a$ by the full-dimensional harmonic formula. The subsequent isotropic drift changes eigenvalues only. This uses $O(kp_0+k^2)$ numbers beyond means and scales for $k$ slots, or $O(kp_0+k)$ with orthogonal canonical slot rows since then $H_B$ is diagonal. It assumes ties are resolved in available slot coordinates. A convention consulting unrecorded physical coordinates may break closure. The ambient dimension in the harmonic formula must still be known. This is a sufficiency result for the compressed update. The true external row law and hence $h$ can still depend on forgotten distinctions as in (28).

[BeliefReadLimit.lean](BeliefReadLimit.lean) checks the scalar residual reduction, the occupation cancellation, crossing sensitivity, the incompatible ordering and its unconditional price, the four-type moment equations, strict signs and price, and scalar covariance identities. The root and contraction inequalities are checked by exact rational polynomial arithmetic in [belief_limit_certificate.py](belief_limit_certificate.py). The occupation argument, probabilistic conclusions and matrix closure proof are by hand. I did not run a learning experiment.

## After 353, rivals before calculation

* I expect knowing the shared landing law to be sufficient only if its action on the **current value class** is identified. Fitting a rich value does not identify it at a resolved place that is never seen. Conversely, common renewal terms should drop from comparisons, so neither the entire law nor the absolute level of worth need be known. I will look for a pair of row-span tests and a combined exact test.
* I expect four kinds to fail for the broad interaction fit and mix to pass its design test. The decisive quantity should be the leverage of the asked contrast under the tried rows after removing nuisances, not the mass of tries alone. A stronger law may make even one kind enough. I will distinguish rank from the time required for a reliable sign, and from approximation error.
* I expect a maximum of two smooth act reads to represent the reference kink only when both continuation branches smooth the next kink or the nonsmooth component cancels. In the bit body declining can return to the very same belief. I predict one of its actual full act values is itself kinked. I will test whether the difference or a separate stopped comparison is smooth and identifiable on lived rows. A common shift must pass through a free gain, not through the separate action intercepts.

**Sharper rival before computing the ranks.** In 353 the promoted and declined stake-one kinds A, C, D share exactly the same persistent place $(s,k)$. The pay-only active rows at D should span the *affine* landing contrast at C using resolved highs as well as fresh attempts, but should fail the unconstrained quadratic landing test used by the script. Conditioning on the revealed bit may even make one fresh type sufficient at that place. I expect the four kinds to leave the second place unidentified for an unrestricted endpoint law. The mixed law should have a positive but possibly ill-conditioned active Gram. I will calculate its directional leverage at C and distinguish that from a guarantee that the fitted value is correct.

**Rival for the kink.** In this example the continuation on decline is a known self-loop plus an observed common renewal law. A self-loop can be eliminated algebraically from a comparison without observing any new actions or computing an information reward. I expect the two resulting branches to be smooth on the bit body, although the ordinary one-step action values are not. I will check the scalar-offset cancellation and what local rows identify these branches.

**Rival before pricing policy changes.** Finite identification for one settled way need not persist when the actor changes which rows it supplies. If the next stationary occupation dominates the reference on the states with unresolved positive advantages, I expect the remaining gain to contract in proportion to the fraction of the available gain actually realized. Independent renewals may give this domination on fresh bits for free. If a changed act can be transient under the new way, strict one-step gain alone should not imply strict average gain.

**Rival for a direct time scale.** If the first active outcome is shown, the two conditional payments through the exogenous renewal are themselves facts of the lived way. I predict conditioning on this outcome gives a much smaller price than extrapolating the script's quadratic in q. For the missed profitable C in four, with only D active at fresh bits, I expect a nonzero but small signal relative to the payoff noise, on the scale of thousands of rows. I will price this contrast and the corresponding mixed law without assuming independence of overlapping returns.

### What one active place can establish

Write $s$ for stake, $k$ for cost as in `belief_place_v1.py`. First fix the current way $\pi$, **including** its behavior after every landing. Use the hypotheses of (23), in particular a common average rate, and require the conditional pay and successor moments used in a controlled comparison to transfer from the lived information to that comparison. A current bias $h_\pi$ is the worth of continuing that way. The mere availability of a rich class for $h$ does not determine which continuation values it takes.

Suppose the current act at $z$ is $a$ and the comparison is to $b$. Use the fixed value class $h_\pi=\phi^T\theta$ and let $d$ be the contrast of the two conditional successor feature means, in order $b-a$. Let $c$ be their difference of expected immediate pay, assumed known or identified. The advantage difference in reference pay **under this continuation** is
$$
                      c+d^T\theta. \tag{31}
$$
Both features and the law must include the place when it persists. On the lived conditional rows let $L$ have rows $(1,\phi(z)-\mathbb E_\pi[\phi(z')\mid z])$, and let $y$ be their mean pay column. Let the measured landing facts be $Y=X B$, where $X$ is the array of observed row arguments and $B$ is an unknown common linear map to the requested successor features. Known terms may be removed first. The following is a sufficient, and in the separate linear tests necessary, certificate:
$$
            v^T X=x_b^T-x_a^T,\qquad
            d^T=v^T Y,\qquad w^T L=(0,d^T).
            \tag{32}
$$
Then (31) equals $c+w^T y$. The second witness has zero sum. Use the sign of a comparison only if the available uncertainty leaves it unchanged. A common shift of all pay cancels from $c$ and $w^Ty$. The witnesses concern conditional expectations, not a regression of the value on a realized noisy successor. They require the shared landing law only on functions the continuation uses. A fit of $(m',u')$ alone need not transport a nonlinear continuation of $m',u'$.

One can sometimes identify the comparison even with neither entire object identified. In a joint **linear** description of all observationally equivalent parameter values, let $(d,\theta)=(d_0,\theta_0)+(e,v)$ range through an affine space of solutions. The rate and other variables are omitted from the notation for a null direction. For identification of the number (31) it is necessary and sufficient that on **each joint null direction**
$$
               d_0^Tv+e^T\theta_0=0,\qquad e^Tv=0 . \tag{33}
$$
Indeed along a line the difference is linear plus quadratic in the displacement. Evaluating in opposite directions proves necessity. Local two-sided freedom suffices at an interior point. If the two sets of solutions vary independently this says each ambiguity kills the opposite fitted object **and** the two ambiguities annihilate one another. If they share restrictions, the joint version matters. For nonlinear or one-sided classes use constancy on the feasible set for identification of a number. Strict preference alone only requires a fixed strict sign, which can hold even when the number is not identified. Rank failure in a permissive moment model does not prove two feasible physical bodies have opposite preferences.

**A failure of the literal conjecture.** A fresh A and a fresh D alternate, with a possible resolved sojourn after each. The present way declines A for zero and accepts D for zero. Accepting in either place goes deterministically to the resolved copy of that same place, so there is exactly one completely shared and identified active landing law. The resolved D row pays zero and goes to fresh A. At resolved A the present way earns $3/4$ each step and stays with probability $p$, otherwise moving to fresh D. Accepting A would cost one upfront. All immediate payments may be known. The observed course is always fresh A, fresh D, resolved D and repeat. Its rate and normalized biases there are zero. The unvisited resolved A value is $3/[4(1-p)]$, so the comparison at A has opposite signs at $p=0$ and $p=1/2$. The active landing is identical. The missing law is the **later** continuation in a different place. The resolved stages here have compulsory transitions. If instead the complete conditional law, including the present continuation on all necessary successors, is fixed by the available information, this ambiguity disappears. Equations (32)–(33) state exactly which linear reads are needed without supplying those unseen laws.

### From identified strict comparisons to optimality

Take the controlled Markov state to be the whole retained $(\text{place},\text{belief})$, including any needed controller state, or assume the conditional transfer property in (28) for every comparison. A guarantee among small-state ways does not remove a gap to a fuller-information comparator. Assume fixed dynamics, bounded pay and bounded policy biases, well-defined scalar rates, and the usual balance of the attained long-run occupations. In finite unichain models these conditions follow for a fixed deterministic way. At a settled way let
$$
 A_\pi(z,b)=r(z,b)+P_b h_\pi-\rho_\pi-h_\pi(z),\qquad
 d_\pi(z)=\max_b A_\pi(z,b)\ge0 .
$$
These are accounting quantities. For a current deterministic act, $A_\pi$ is (31). For a mixed way use its action average for the baseline. By (28) every attainable stationary comparator $\sigma$ has
$$
      \rho_\sigma-\rho_\pi=\mathbb E_{\mu_\sigma} A_\pi
        \le\mathbb E_{\nu_\sigma} d_\pi
$$
where $\mu$ denotes occupied state-act pairs and $\nu$ the state marginal. Hence if there is an average gain left, there is a strict positive comparison on a set of positive mass under an improving occupation. If the tests hold on those states and rows, an exact settled evaluation cannot miss all such strict preferences. If all identified advantages are at most $\epsilon$, all relevant ones identified, the gap is at most $\epsilon$. If not, the exact obstruction is (28), including the costs of reaching an uncovered gain.

This statement alone does not guarantee that the life will make progress. At each change the old advantage averaged under the **new** occupation is precisely the gain realized. For example if all changes have nonnegative old advantage and there is a strict one at a state recurrent under the new way, average pay increases strictly. With finitely many deterministic ways, common recurrent support, persistent identification at **each** settled way and exhaustion of such improvements, strict improvement terminates at optimum. More generally, if the realized next way has conditional old advantage at least $\alpha d_\pi$ everywhere and its state occupation dominates $\beta\nu_*$ on the positive part of $d_\pi$, the remaining gap contracts by at least the fraction $\alpha\beta$ by integration. These are conditions on improvements already made, not instructions to choose actions. In a continuous opposite case, a change on a set of zero occupation can have zero average effect. With partial identification the new way can also remove the only source of needed rows. Improving a finite-data estimate while keeping old-policy bootstrap answers does not meet the premises merely by having a rich read.

In 353 every fresh type keeps its exogenous probability per renewal under every way. The rate of renewals is $1/2$. Thus the **fresh** comparison does not lose support when choices change. This fact by itself says nothing about coverage of the resolved continuations. The next calculation uses the fixed immediate-pay way with the correct known-bit behavior. It diagnoses the information available at startup, not the limiting behavior of the actual changing fit.

### How many tries identify a landing

For a fixed way, consider one scalar component of a linear conditional landing mean. Write $f$ for the predictable row argument, including the indicator of being in the relevant group of rows (zero otherwise). For a requested argument or contrast $x$ define
$$
 G=\mathbb E ff^T,\qquad
 \ell(x)=\inf_{\mathbb E[wf]=x}\mathbb E w^2
 =\begin{cases}x^TG^\dagger x & x\in\operatorname{range}G,\\
                 +\infty & \text{otherwise.}\end{cases} \tag{34}
$$
This measures the spread **per physical turn**. The minimizing witness is $w=x^TG^\dagger f$ since all other solutions differ by something orthogonal to it. Replace expectations by row averages to check it on the actual course. For two independent parameter blocks for two acts, the leverages for their difference add. For shared parameters use the difference as one argument, removing any common terms first. For an affine dependence on one variable, with group frequency $p$, conditional mean $\bar q$ and variance $V>0$, this gives $[1+(q-\bar q)^2/V]/p$. With zero variance, only the observed point is identified in that family.

Here is a finite-data bound with explicit qualifications. Take rank $j>0$ and conditionally centered $\sigma$-sub-Gaussian scalar errors given the entire pre-landing history including each predictable row, and suppose rows lie in the population span. Except on an event of probability at most $\delta$, **whenever** the observed Gram per turn lies between $G/2$ and $2G$, ordinary least squares at a fixed age $T$ satisfies
$$
 |x^T(\hat b-b)|\le 4\sigma\sqrt{j\ell(x)\log(2j/\delta)/T}. \tag{35}
$$
In coordinates whitened by $G$ on its range, each coordinate of the summed row times error has absolute value at most $2\sigma\sqrt{T\log(2j/\delta)}$ except with the stated probability on the Gram event. Multiply the conditional exponential bounds, use that the coordinate sum of squares is at most $2T$, and take both tails and the union over coordinates. The inverse summed Gram has norm at most $2/T$ in these coordinates and the transformed request has norm $\sqrt{\ell(x)}$. This avoids conditioning on future rows. The Gram event itself needs time to occur. Under the independent finite-mean renewal cycles here it holds eventually almost surely by the law of large numbers. No such promise follows for an arbitrary moving way.

Thus for landing error alone at fixed dimension the scale to resolve a gap $\Delta$ is $\sigma^2\ell/\Delta^2$, up to confidence, dimension and time to fill the span. This dependence is necessary already for independent designs with Gaussian noise. Two slopes differing by $2\Delta G^\dagger x/\ell(x)$ can give opposite signs $\pm\Delta$ after centering. For $0<\ell<\infty$ the expected log likelihood ratio is $2T\Delta^2/(\sigma^2\ell)$, which must be bounded below by a positive constant to distinguish the signs with both errors below $1/4$ by the binary likelihood inequality. This is a statistical submodel, not a lower bound for every structured bit law. For (31) one must also pay for estimating the immediate difference, the bias error of (26), and the interaction. In detail the continuation error is $d^T\delta\theta+\delta d^T\theta+\delta d^T\delta\theta$. Fit error outside the assumed classes survives arbitrarily many rows.

### Four and mix under the immediate-pay way

Use A, B, C, D in the order of `belief_place_v1.py`. The persistent place is $(s,k)$, so A, C and D are all at $(1,.4)$. The fresh chance is $q$, the current chance is $m$. Write $v=(1,s,k,sk)$ and $f_j=v\otimes(1,m,\ldots,m^j)$. With the free constant, $f_2$ spans the script's place and belief products. Its two landing blocks are equivalent in population to separate maps on the two acts. Every declined type contributes its entire fresh-type probability to the passive row at $q$. A type accepted at once contributes half its probability to the active row at $q$, another $q/2$ times its probability to the active high endpoint, and $(1-q)/2$ times its probability to the passive low endpoint. This follows by counting one first turn and one further turn in expectation per renewal cycle.

* **Four.** The two active arguments have $m=.6,1$ with masses $1/8,3/40$. The passive arguments are A, B, C and the low endpoint at D. Active rank is 2, passive rank 4 and pooled rank 4. The two-block fit has rank 6 of 24. The column $(m-.6)(m-1)$ vanishes on the active rows but equals $.21$ at C. Thus even unlimited data of this way fail to fix the active quadratic there. The separate bins lose the sharing between D and C altogether. There is also a distinct value error. Relative to the common low baseline, A, C and the low endpoint have value zero at the same place, D has positive value. No quadratic in $m$ fits these four values.
* **Mix.** The probability $q>k$ per fresh draw is $7/16$. The active fresh and active known masses per turn are $7/32$ and $25/192$, giving $67/192$ together. Both fresh regions have interior in $(q,s,k)$, so no nonzero polynomial of the stated basis vanishes on either. Each landing block has rank 12. Their true means for $f_2$ are in class because renewal adds a common constant, holding on decline preserves $f_2$, and resolution mixes its two endpoint values affinely in $m$. The current policy value can still jump at $q=k$. Full rank does not fix that error.

The active part of (34) in mix uses
$$
 G_1=\tfrac12\mathbb E_{\rm fresh}\,
 1_{q>k}\big[f_j(q)f_j(q)^T+q f_j(1)f_j(1)^T\big].
$$
The exact moment calculation gives these multipliers, rounded. The requests are the **same** C and B coordinates in the continuous distribution.

| Request | Active quadratic | Passive quadratic | Active affine |
|---|---:|---:|---:|
| C | 137.106 | 6.027 | 18.386 |
| B | 2516.697 | 20.462 | 315.168 |

**The missed profitable C is nevertheless identified in four under a smaller shared law.** Suppose conditional on the revealed bit the active landing law at this place is independent of the previous chance, including when that chance was one. This is true here. For any test function of the successor $(s',k',m')$, which forgets the fresh type index on resolution, the active mean is affine in $m$. Thus it is $7/4$ times the D mean minus $3/4$ times the known-high mean at C's requested argument. Its leverage is $(7/4)^2/(1/8)+(3/4)^2/(3/40)=32$. Both endpoint values under the present way are also seen at this place, even with a separate value for each visited $(s,k,m)$ cell. The script’s bins retain the fresh type index at resolution and do not have this property. The passive C row is seen. Hence (32) works with this landing restriction and a sufficiently rich continuation. Equivalently, the two conditional means given the shown bit can use just the fresh D outcomes, with masses $.075,.05$ and leverage $.3^2/.075+.7^2/.05=11$ for equal conditional noise. The comparison does not require anybody to hand over what knowing pays.

For B there are no active or resolved rows at its place. Even affine dependence on $m$ with unrestricted $v$ interactions does not identify a new endpoint function there. For example $s-1$ is invisible to all active rows. This is a limitation of that class. Additional known structure tying the endpoint payments and persistence across places can fix more. Thus “four insufficient, mix sufficient” is true for the two landing blocks of the script, false as a general statement about the profitable comparison, and insufficient as a claim about a particular learning run.

### A maximum of which two functions?

Use $b$ for the passive pay including any common shift, and $\lambda$ for the exogenous renewal probability. Let $\bar h$ be mean worth on a fresh draw and put
$$
 h_0=(b-\rho+\lambda\bar h)/\lambda,\qquad x=h-h_0.
$$
This is the value at a permanently passive bit and the value at a low endpoint under either of the ways compared here. At a fresh bit the centered passive one-step branch is $(1-\lambda)x$. Denote the centered active branch by $B$. In 353 both the immediate-pay way and the optimum have the same continuation at known bits, since acts there affect neither evidence nor transition. Thus $B$ is the same for both. It is the conditional mean of the **actual sum of pay minus $b$ per turn from an active fresh row up to, excluding, the next renewal**, under the observed endpoint continuation. To verify this, subtract $h_0$ in the average-pay equation. The rate and renewal mean cancel, leaving one excess payment plus the continuation only on nonrenewal. Iterate to the first renewal. Bounded bias and geometric survival make the tail vanish. This is a fact about a lived stretch with an observable end, with no forecasts of unpaid answers. For other ways the endpoint behavior has to be checked anew.

Under the immediate-pay way $x_\pi=1_{q>k}B$. It jumps at $k$ for $s>0$, $0<k<1$ and $0<\lambda<1$, since there the immediate comparison is zero and the observed high continuation pays strictly more than the low. The reference satisfies
$$
 x_*=\max\{(1-\lambda)x_*, B\}
 \quad\Longleftrightarrow\quad x_*=\max\{0,B\}. \tag{36}
$$
The true passive one-step branch $(1-\lambda)x_*$ itself has a kink at a simple zero of $B$. A smooth fit to each **actual one-step action value** is therefore misspecified even here. The right hand maximum in (36) has two smooth branches in this example. One is the passive baseline through renewal. The other is an affine mixture in $q$ of conditional excess payments with the stated place interactions. This representation exploits the exact self-loop and common renewal law, not just the outer maximum. In particular it represents the optimum, not the discontinuous current-policy bias. More generally $x=\max_a(b_a+p_a x)$ for finitely many $p_a<1$ is equivalent to $x=\max_a b_a/(1-p_a)$ by comparing each inequality and the attaining equality. This need not yield smooth branches. If both acts go to a different state with value $\max(z,0)$, both can inherit its kink even without a return.

A shift by $c$ moves both $\rho$ and $b$ by $c$ and leaves every centered branch and its maximum unchanged. On finite rows subtracting the observed constant passive payment **each turn** has this property exactly. An uncentered stopped total changes by $c$ times its random length. In general use a free rate and the actual duration for a stopped comparison. Regularizing the rate (even the script's $10^{-6}$) can spoil exact finite-sample shift equivariance.

### Time to read the paid comparison in 353

One can price the preceding identification more directly than by bounding a full fit. This calculation uses only disjoint completed renewal cycles of the fixed initial way. The script already knows the immediate mean contrast. Remove that first payment entirely and consider the remaining sum $Z$ of observed excess payments before renewal, including zero for immediate renewal. At a revealed low it is identically zero. At a high, the remaining number of payments has mean 1 and variance 2, independent of the unit-variance luck. The conditional variance of $Z$ is therefore
$$
 V(s,k)=1+2s^2(1-k)^2 .
$$
The high conditional mean belongs to the span of $v$. These are properties of the given body used to price the inference. Fitting the mean from high outcomes requires no worked-out information reward. In $n$ independent complete cycles the chance of no such active fresh high is $(1-p)^n$ with $p=3/20$ for four and $25/96$ for mix. Seeing one does not fix a noisy mean.

For four at C the high outcomes at D have rate $.075$ per turn. The coefficient of the asymptotic variance in units of $1/T$ is $.3^2 V(1,.4)/.075=2.064$. With signed difference $.08$, one asymptotic standard error equal to the signal corresponds to about **323 turns**, below my prediction of thousands. Including the already known first contrast as a noisy payment instead would waste precision. For mix, let $H$ denote a fresh active high event, $G_H=\mathbb E 1_H vv^T$, $V_H=\mathbb E 1_H V(s,k)vv^T$ per turn. The coefficient for a read at $(q,s,k)$ is
$$
            (qv)^T G_H^{-1} V_H G_H^{-1}(qv).
$$
Indeed the normal equations sum independent mean-zero cycle scores at the true slope. The cycle count divided by $T$ tends to $1/2$. Replacing it by $T/2$ in the normalized centered score costs $o_P(1)$ by the maximal inequality for sums over a window of $o(T)$ cycles, even though durations and scores are dependent. The normalized design tends to $G_H$. This proves the stated limiting normal variance with the per-turn factors. At C the coefficient is 1.400 and the corresponding age about **219**. At B it is 8.813 and the signed difference is $-.018$, giving about **27,201** turns. These are signal-to-noise scales for one identified comparison, neither confidence guarantees nor times for the changing estimator in 353. The unit-noise comparison (34) and this heteroscedastic paid comparison use different labels.

[SharedLanding.lean](SharedLanding.lean) checks the two-witness identification and shift cancellation, joint ambiguity expansion and two-sided test, affine transfer and the missing quadratic, the scalar contraction rearrangement and (36). [LivedWorth.lean](LivedWorth.lean) proves the separate linear span criterion. [landing_span_certificate.py](landing_span_certificate.py) computes the four ranks and continuous design moments, leverages and paid variance coefficients by rational arithmetic. The model assumptions, occupation and probability arguments, and interpretation of the two branches are by hand. No new learning run.

**Rival before checking finite startup.** For mix the first fresh active rows should reach exact quadratic rank almost surely as soon as their count reaches 12. I expect this to be tens of turns, well before the paid sign at B is reliable. A high-probability bound for the Gram should also follow from independent fresh cycles alone. I will separate both from a sign guarantee.

**Finite startup from fresh rows alone.** Number turns starting at 1, with a fresh bit on the first. In mix each act's conditional fresh design has a density on an open region. Given fewer than 12 independent rows, any nonzero vector perpendicular to them defines a nonzero polynomial. Its zero set has measure zero by induction on the variables, so the next fresh row for that act increases the rank almost surely. The expected turn of the twelfth active fresh row is $2(12/(7/16))-1=377/7$, about 54. The passive counterpart is $2(12/(9/16))-1=125/3$. These are separate sufficient clocks. For fresh-group probability $p$ the probability of still having fewer than 12 such rows by turn $T$ is exactly
$$
 \Pr\{\operatorname{Bernoulli}(p)+\operatorname{Binomial}(T-1,p/2)<12\}
$$
with independent summands. Resolved rows can only help rank. For four this count cannot repair the absent directions.

For a bound on conditioning let $G_f$ denote (34) **per fresh draw**, including zeros for the other group, with rank $j$ and $K=\sup f^TG_f^\dagger f$ on its support. This is finite for the bounded features here. For $n$ fresh draws the probability of the Gram event in (35) failing on this design is at most
$$
                 2\cdot 9^j \exp[-n/(40K)] .
$$
Indeed on a unit direction in whitened coordinates the squared projection lies in $[0,K]$, has expectation one and variance at most $K$. Bernstein's bound gives the displayed exponential at deviation $1/4$ before the net factor. A $1/4$-net of size at most $9^j$ follows by packing disjoint balls of radius $1/8$ into a ball of radius $9/8$. On this net deviation at most $1/4$ gives operator deviation at most $1/2$ by the triangle inequality. Thus (35) has an unconditional version on the first $n$ fresh rows with this extra failure probability, using $n,G_f$ in place of $T,G$. For a turn budget $T$ add the chance that $1+\operatorname{Binomial}(T-1,1/2)<n$. This proof uses observed renewal times and fixed-policy laws. The age in a probability statement is not an imposed schedule.

**Rival for the strongest reading of “shared”.** If common persistence and the known stake and cost factors apply even at unseen resolved places, I expect D to supply B's remaining contrast too. This would break an unconditional claim that four cannot teach every strict preference.

In fact, suppose the law after resolution is a common hold or common renewal on either act, and the observed endpoint continuation always takes the known immediate-pay act. Write $x_H$ for the high endpoint bias relative to the passive baseline. The endpoint equation gives $x_H(s,k)=s(1-k)+(1-\lambda)x_H(s,k)$, while $x_L=0$. Thus $x_H/[s(1-k)]$ is common wherever defined. In particular the B endpoint contrast is $1/15$ of D's. The common factor can be identified on D, and the conditional mixture of the two endpoint labels transfers under the shared resolution law. There is then no need for a separate B landing example. This stronger assertion uses restrictions on the **future payment law and continuation**, over and above the assumption that the first landing mixes two endpoints affinely. It is an identification argument for this body only.

## After 355. Rivals before the joint calculation

* The ideal reference sees the full conditional law. I expect a five-term bound on the actual life only with a **joint** condition. An exact conditional fit to the current way need not agree with the optimal continuation. The natural quantities have to be differences between acts, with the cost of using a changing continuation charged somewhere. A fixed point with all simultaneous optimal contrasts correct cannot lose beyond its write bill. No universal ordering of the five prices should follow from a slower latent change alone.
* I expect a two-place example where perfect immediate facts, perfect coverage for comparisons and a complete bias class can still cycle when a conditional equation is learned under one continuation and acted on under another. I will distinguish exact current evaluation from a fit that is exact only if the current way or the facts were frozen. I also suspect an extra rank obstruction in 355's four that survives making h exact.
* I predict no ordinary simultaneous gradient, even with fixed block signs, for the stated triangular writes. A factual regression is independent of the critic at a given input row. The critic depends on the fact. I will test that obstruction independently of any claim about all possible objectives.

**Rival for the cancellation.** Insert the actual next stored state's honest bias as a bridge on both sides of a comparison. I expect the executed act's write loss to cancel from the upper bound, leaving the drop on the compared row. The latter can be signed because the coarse cell law is calibrated on the actual course only. Alternatively, using the full history as reference and bounding its action contrasts after successive row-measurable reductions should give a purely on-course bound with no unseen write terms. I expect the second form to make the rate assumptions clearest.

**Rival for the four residual.** A shared landing over $(1,m,u)$ still sees only active $.6$ and $1$ at the initial way. The minimum-norm extrapolation to $.3$ should shrink the resolution contrast. I will calculate the exact sign and size against an exact conditional continuation at that place, allowing for the question of how the continuation is extended off the visited successor support.

**355's extra startup ambiguity goes the other way.** My shrinkage prediction was wrong. For four under the fixed immediate-pay way the shared fit of `belief_place_v2.py` conditions on nonrenewal. Its passive design spans $(1,m,u)$, so the common block tends to identity on $(m,u)$. The active increment in $m$ is zero and that in $u$ solves
$$
 a+b=0,\qquad .4a+.24c=-.24
$$
for the column $a+bm+cu$. The unit ridge on the increment selects the minimum Euclidean norm, hence $(a,b,c)=(-15,15,-18)/43$. At C this gives $\Delta u=-.332093\ldots$ instead of $-.21$. In fact the fitted successor variance is **negative**. On a read with negative coefficient on $u$ this overstates the continuation increment at C by a factor about 1.58. The procedure never explicitly constructs a negative belief, but its linear continuation score has this error. At zero it even predicts $\Delta u=-15/43$. Observed independent rows at another active argument can fix that ambiguity. This calculation does not explain the 10,000-turn gap. It rules out attributing the gap to the kink alone from the startup rank argument.

**Sharper rival for a cycle.** A lagged critic can be exact for the last stationary way but wrong for the changed one. A stronger failure may need no estimation lag at all. The predictions and evaluations can be exactly calibrated on each of two stationary occupations while their time-dependent concatenation puts actions on opposite phases of a movement. I will check a two-place, two-phase body first and ask which joint premise it violates. For a full-state equation I will also check the special case of a single exact moving Bellman backup, since evaluating yesterday's continuation on tomorrow's rows is different from realizing it.

**Rival for a sharp temporal obstruction.** With a fixed exact Bellman equation and individual greedy reads, I expect a time-varying sequence of one-step backups to pass every single-row test and lose a unit each turn on a periodic three-place ring. A period-two exact backup should cancel along the real course since advancing the clock by one and reversing it are the same modulo two. I will check whether the ring can be realized on a single paid row without any backups of unobserved acts. I also expect comparison to a fixed current-policy solve to distinguish the two.

**Rival for a smaller strict failure.** A moving scalar feature frame is enough. If the fact law changes the sign of an internal coordinate, a coefficient correct for every possible successor in the old frame becomes exactly wrong in the new one unless transported. I expect a two-place strict loss proportional to the frequency of actual sign changes, even with common full support and every input row identifying the entire bias contrast for the current constant way. This would be a failure of combining two exact local writes, not a perpetual error under simultaneous calibration.

### One inequality for the whole changing reader

The cleanest comparison charges a lost distinction **whenever it changes the best current act on the actual course**. This is a different allocation from charging the Jensen loss at each write as in (13). Do not add the two. It also avoids a difficulty with inserting the next honest coarse bias on both sides of an act comparison in (13). The executed write then cancels in expectation, and the corresponding term for a different act compares a fine posterior with a coarse cell calibrated under the executed way. That term can have either sign.

Assume the full reference equation of (13), now applied to the whole record, and bounded reference bias $H$. Include latent dynamics and any public regime in the state. The changing world can have stationary laws on that enlarged state. Alternatively use finite-life reference values with zero terminal value, allowing arbitrary changes with a specified joint law. Write $Q(a)$ for the full reference conditional mean of pay plus next full bias at this turn, and $\mathcal F$ for the whole record before acting. The actor's entire retained information $W$ includes scales, critic and any carried traces, even if the read ignores some. The issued act $a_0$ is measurable there (include any independent current seed). Use one intermediate signal
$$
 W^+=(W,\mathcal L(\text{latent scales}\mid\mathcal F)),\qquad
 Q^+=\mathbb E[Q\mid W^+],\qquad Q^W=\mathbb E[Q\mid W].
$$
These are mathematical conditionings on the same actual history distribution for each act. No latent scale is disclosed to the actor. Choose the scale variable and interface first. A posterior over the scale path can be used if necessary. If there are no such latent parameters one can take $W^+=W$. For clarity take finite acts, or assume measurable maximizers and regular conditional laws.

Let $I(W)$ be the comparisons judged on these rows, including $a_0$. These sets record where the stated transfer and error bounds apply. They do not restrict the actor. Put
$$
 D=\mathbb E[\max Q-\max Q^+],\quad
 S_0=\mathbb E[\max Q^+-\max Q^W],\quad
 U=\mathbb E[\max Q^W-\max_I Q^W]. \tag{37}
$$
All three are nonnegative. On a coarse cell the first two are the expected excess of the fine optimum over the fine score of the coarse winner. Thus $D$ includes the loss of all non-scale distinctions erased from the history, including discarded dependence between scales and facts. It is not a claim that every such loss was caused by the quietest eigenvalue. $S_0$ charges only the extra loss of discarding scale information, given what remains. $U$ prices **only** the advantage of the best unjudged act above the best judged one, and vanishes if a best act under $Q^W$ is judged. One can conservatively leave $I=\{a_0\}$ at an uncovered cell.

Write $\hat C$ for the scores used in the read and $h_t$ for the continuation **actually scored**, with its pre-row coefficients. The successor input $z'$ includes the place and the belief coordinates after the factual write. Define
$$
 C(a)=\mathbb E[r+h_t(z')\mid W,\text{ issue }a].
$$
This denotes the actual conditional law with that act, not conditioning on having selected it if it is never selected. For an act not taken, the law must follow from a valid transfer or the comparison stays unjudged. Allow a decomposition $\hat C=C+e_f+e_s$, where $e_s$ is the part of this score error explicitly traced to using erroneous scales in the read. For instance in a differentiable read with just the final scale argument changing, it is the score change along that displacement at fixed other arguments. A sensitivity bound suffices. If there is no identified separation set $e_s=0$ and charge the whole forecast error in $e_f$. Incorrect past gains can already have changed $W$, so this is not the causal effect of replacing the scale learner over the whole life.

With $\operatorname{osc}_I$ denoting maximum minus minimum over $I$, put
$$
 S=S_0+\mathbb E\operatorname{osc}_I e_s,\quad
 F=\mathbb E\operatorname{osc}_I e_f,\quad
 L=\mathbb E\operatorname{osc}_I (Q^W-C).
$$
The last component is the misfit of the continuation actually used, including its coordinates, policy, timing and transfer. It compares the full reference successor worth with the actual read **in conditional act differences**, not absolute levels. Then
$$
 \boxed{\quad
 T\rho_*+\mathbb E H_0-\mathbb E\left[\sum_{t<T}r_t+H_T\right]
 \le\sum_{t<T}(D_t+S_t+F_t+L_t+U_t).
 \quad} \tag{38}
$$
Indeed the left side is the sum of $\mathbb E[\max Q-Q(a_0)]$. Insert the three intervening maxima in (37), using $\mathbb E Q(a_0)=\mathbb E Q^W(a_0)$. Between the best judged act and $a_0$ the score difference under $\hat C$ is nonpositive. Add and subtract $C$ and the scale component. Each error difference costs at most its oscillation. This proves (38). To compare ordinary total pay against a full reader add at most one terminal span of $H$. With remaining-life reference scores the bound is directly on total expected lost pay, with no terminal charge. All scores can shift by common constants. No best act of the reference is required as an input to the learner.

The quantities in (38) have a deliberate asymmetry. All visits are the real agent's, but evaluating the loss of a **missing distinction** requires a relation to the full conditional law. A record of paid rows alone cannot certify the five numbers. In one state with zero paid forever on one act and unknown constant $+1$ or $-1$ on the other, the identical rows permit $U=1$ or $U=0$. Likewise an unsaved cue can affect an unjudged contrast without affecting the observed law. A bound zero on those records without a structural hypothesis would be false. The following conditions make explicit what can be checked.

### Conditions, measured errors and rates

**Dropped evidence.** On the actual histories, the difference between the fine and coarse scores of any two acts bounds the error in their comparison. Thus
$D\le\mathbb E\operatorname{osc}(Q-Q^+)$ and
$S_0\le\mathbb E\operatorname{osc}(Q^+-Q^W)$.
For example let $b$ be the full conditional law. If differences of full scores are $K$-Lipschitz in a belief metric, then $D$ is at most $K$ times the mean distance between two conditionally independent full beliefs in the same $W^+$ cell. This is a conditional dispersion statement, not a prescription to draw beliefs. By the triangle inequality any $W^+$-measurable reconstruction of $b$ with mean error $e$ gives $2Ke$. If a filter stability proof bounds that error by $e_{t+1}\le\alpha e_t+\delta_t$ with $\alpha<1$, the per-turn bound is $2K(\bar\delta+e_0/T)/(1-\alpha)$ after averaging, where bars denote time averages. A candidate contribution to $\delta$ measurable at each harmonic drop is $2(1-1/k)s/[a(a+s)]$ in covariance trace norm for one surplus $s$ in the $k$-plane. This requires the remaining update to transport errors in that metric, including the mean. Otherwise use the full discrepancy. Neither stability nor sensitivity follows from the spectrum. If $a\asymp d^{-1/2}$ with bounded $s$ for process variance $d$, this local displacement is $O(d)$. At contraction gap $1-\alpha\asymp\sqrt d$ it gives $O(\sqrt d)$ for the accumulated bound with bounded $K$. A belief reader can have zero price on severely compressed directions if they affect no comparison.

**Scales.** Similarly if the pairwise differences of $Q^+$ at fixed $W$ are $K_s$-Lipschitz in the added scale posterior, any reconstruction from $W$ with mean error $e$ gives $S_0\le2K_s e$. To charge the separate use of the point estimate, bound the sensitivity of fitted **score differences** to the scale error. On lived rows, the balances in 343 need fresh conditional innovations and the assumed common drift and luck structure. The information in 349 comes from a nonzero response of the errors at the filter's own time scale. In 354 a tangent that misses a turning direction needs its own approximation allowance. Nonvanishing spread of the scale witnesses, conditional calibration, and stable transport through the read are all needed. Estimating constant scales in a moving body can have vanishing excess. For example (12) gives $O((1+\log T)/T)$ in its scalar quadratic comparison. It does not give that rate for moving scales or arbitrary act contrasts.

**Facts through the used continuation.** For a linear continuation $h_t(z')=w_t^T\phi(z')$ the factual score error uses the row of pay and successor errors dotted with $(1,w_t)$. The comparison needs their difference between acts. This is the point of sharing a landing and conditioning on the right place. Tests (32), (34) and (35) require the requested differences to be in span and have small directional uncertainty. Pay and landing residuals must be measured before seeing each answer. For a read chosen using the same history use a simultaneous vector bound or a predictable conditional error bound. Nonlinear writes need successor facts for the functions used, including interactions. A zero physical prediction bias does not imply a zero bias after a nonlinear write. A miss against the realized pay is also not an excess over a Bayes prediction. Its irreducible luck must be removed before claiming a rate for $F$.

**Continuation.** Here is one way to bound $L$ without a reference bias table. Suppose the full controlled law closes on an augmented state with the small writer carried along. Freeze the present read as a function $f$ on this state, so its successor value is precisely the $h_t(z')$ in $C$. Let $T_*$ be the reference average-pay optimality operator, and assume it contracts the span of differences on the relevant functions by $\beta<1$. A common renewal of the entire relevant state with probability $1-\beta$ suffices by cancellation of that component. Mere renewal of the physical body need not reset the memory. Then
$$
 \operatorname{span}(H-f)
 \le \frac{\operatorname{span}(T_* f-f)}{1-\beta}.
 \tag{39}
$$
Subtract the two equations and use the triangle inequality, ignoring the reference rate in span. The left side bounds the conditional continuation contrast error for this read. Apply the bound for each realized read before averaging. The right side is a condition on the **current** one-step residual across the relevant full states. It can be certified from lived rows when the controlled pay and successor facts and the read transfer to all those states, or with an explicit allowance for uncovered residuals. In particular an uncovered later state can spoil a judged present comparison. A small residual only in visited small-state averages is insufficient. No contraction on the full space of arbitrary histories is presumed.

For a fixed way $\pi$ this residual splits into $T_\pi f-f-\rho_\pi$ plus $T_*f-T_\pi f$ and a constant. Even exact evaluation of the former leaves the latter. For a current greedy policy the latter is bounded by the errors of the fitted comparisons if those transfer. For a critic fitted on past ways there are in addition the policy and write terms of (26), and any difference between the stored and present coordinate maps. In particular $r_t+h_{t+1}(z')-\rho-h_t(z)$ includes $h_{t+1}(z')-h_t(z')$ relative to the frozen read. One cannot use the former as a residual for the latter without charging that term. A free offset cancels in contrasts. A change that depends on the landed state does not.

**Acts left unjudged.** With full score span bounded by $B$, $U\le B$ times the probability that no best act under $Q^W$ is judged. The observable conservative substitute is the mass of cells where **some** comparison lacks a witness or a required premise. Structural ties and known inequalities can improve that bound. For example if new uncovered situations arrive at rate $p$ and each accounts for at most $N$ expected uncovered turns, the fraction is at most $\min(1,pN)$ plus an initial allowance divided by $T$, by counting their occupied turns. Here $N$ depends on the supply of independent comparisons and the gap, e.g. (35). If no positive lower supply exists it can be infinite. A fixed distribution of ranks alone says nothing about $N$ for the current law.

### What slow change buys, conditionally

One common rate calculation covers several of the above errors. It is a test for a proposed update, not a new step size or clock for it. Let $R_i$ denote a mean squared error against its **current** target in identifiable coordinates, and suppose the lived error recursions imply
$$
 R_{i,t+1}\le(1-g_i)R_{i,t}+g_i\sum_j c_{ij}R_{j,t}
             +g_i^2 v_i+d_i+g_i b_i^2 . \tag{40}
$$
Here $0<g_i\le1$ is the contraction seen in the update, $v_i$ bounds fresh score noise, $d_i$ bounds variance of orthogonal target motion per row, $b_i$ is a persistent error allowance and $c_{ij}\ge0$ measure coupling. For instance a scalar error contracting by $1-g$ with orthogonal errors $g\epsilon$ and $\eta$ of variances $v,d$ satisfies this since $(1-g)^2\le1-g$. If target motion is a predictable drift of size $l$ rather than orthogonal noise, the cross term matters. Using $2ab\le g a^2/2+2b^2/g$ gives a floor of order $l^2/g^2$ instead of $d/g$ after summation. With fixed positive weights rescaling the $R_i$ so the maximum row sum of $c$ is $\kappa<1$, summing (40) gives
$$
 \max_i\bar R_i\le\frac{1}{1-\kappa}\max_i
  \left(\frac{R_{i,0}}{T g_i}+g_i v_i+\frac{d_i}{g_i}+b_i^2\right).
$$
In particular a component with bounded positive noise and $g_i\asymp\sqrt{d_i}$ has squared-error allowance $O(\sqrt{d_i})$ in isolation after the transient. A bounded Lipschitz price in contrasts gives $O(d_i^{1/4})$ by Cauchy, or $O(\sqrt{d_i})$ for a quadratic price. A fixed positive gap under the compared scores (for the read, $Q^W$ on $I$) of size $\Delta$ also gives the latter order divided by $\Delta$ since an erroneous choice then needs an error at least $\Delta$. These translate to $S,F,L$ through the stated sensitivities, with the additional factor $1/(1-\beta)$ in (39) when used. The tracking speed for the bias can depend on how often the **policy** changes even for constant physical scales. Each frozen update contracting separately does not establish (40) with $\kappa<1$.

Consequently there is no universal slow-change winner. Under the illustrative common speed $d$, bounded sensitivities, fixed contraction of (39), no fixed bias, orthogonal motion, observed $g_i\asymp\sqrt d$ and bounded coupling as above, the $O(d^{1/4})$ allowances for linear comparison errors decay more slowly than the $O(\sqrt d)$ drop example and an $O(d)$ uncovered fraction with bounded $N$. This compares upper bounds only. Fixed aliasing, a kink misfit or a permanently unjudged act can cost order one at arbitrarily slow change. Conversely changing hidden quantities may be irrelevant to all comparisons, or the small filter and its scale posterior may be exact even while the body moves. The assertion that no term can tend to zero in a changing world is too strong. None of these conditions has been proved for the assembled neural updates.

### Two places suffice for a strict lock between exact local writes

One physical bit $x=\pm1$ pays $r=x$. A binary act $a=\pm1$ makes $x'=a$ with probability $3/4$, otherwise $x'=-a$. An independent observed calibration bit changes sign with probability $p$ each row. The facts carry its latest sign $m=\pm1$ exactly. This can be a noiseless extra observed component of the moving body. Give the reader exact pay and landing facts, or the shared relations that pay is antisymmetric and $\mathbb E[x'\mid a]=ka$ so that each row measures the same slope $k=1/2$ in expectation via $ax'$. Both places have probability at least $1/4$ at every transition under every way. No scale or compression error is required.

For either frozen constant act, the full bias is $h(x)=x$ up to an offset, since the landing law is independent of the starting place. Its gain is $a/2$. The same bias works for the optimum with gain $1/2$. Use a scalar moving feature frame in the critic. At read time the function applied to any successor $y$ is
$$
                      h_t(y)=w_t(m_t y).
$$
Here $m_t$ is part of the **present parameters** of the read, shared with the fact network. The read as a function of the landed state uses only $y$. It could ignore every other successor coordinate without any value approximation error. In the old frame the entire relative bias fit on one paid row is $w_{t+1}m_t x_t=r_t$ with the antisymmetric normalization. It gives $w_{t+1}=m_t$. This is an exact solution for all places under the current frozen constant choice. Independently the factual write replaces $m_t$ by $m_{t+1}$. Each write would be right with the other's input fixed. The resulting read is $h_{t+1}(y)=m_t m_{t+1}y$. Every sign change reverses its strict score difference from $+1$ to $-1$. The realized best read therefore loses exactly $p$ per decision in expectation after initialization in the bias-corrected bill, and $p$ per turn in the long run. The continuation oscillation $L$ here is $2p$, so (38) bounds the true $p$ with slack. At $p=1$ it stays with the wrong act forever. The initial physical payoff is the same for both readers and the last act only affects the terminal place.

The physical sign changes are exogenous, with no imposed timing in the learner. This example uses a deliberately bad sharing of a coordinate. It is not a claim about the particular code of 355. Transporting the just-fitted coefficient by the basis change $m_t/m_{t+1}$ makes the error disappear. With a fixed scalar coordinate there is no such problem. One successor cell cannot support this effect because a constant next bias cancels in comparisons. Here there are two payoff-relevant successor places and one changing bit in the frame. The example satisfies perfect **separate** checks on the conditional facts, the old-coordinate policy evaluation, coverage, greedy choice and function class. It violates the joint current-read condition on $L$. If all five terms in (38) vanish simultaneously, a positive average loss is impossible.

**Even exact one-step backup identities have an orientation in time.** As an accounting example, take three places modulo three. Forward moves by $+1$ and pays zero, reverse by $-1$ and pays $-1$. Put $h_t(j)=1_{j+t=0\bmod 3}$. The maximum of the two scores with continuation $h_t$ at $j$ equals $h_t(j+1)=h_{t+1}(j)$, because the reverse score is at most zero. Starting at phase $j+t=1$, the reverse score and forward score tie at zero. Taking the reverse at ties keeps this phase forever and loses one per row. At the lived row the new left value $h_{t+1}(j)$ is exactly the observed pay plus the old continuation at the observed landing. Yet telescoping needs the old left value and the **new** right value. For a period-two sequence, the relation $h_{t+1}=T_*h_t$ is equivalent to $h_{t-1}=T_*h_t$, so a greedy course telescopes with potentials $h_{t-1}$ and cannot have this bounded periodic loss. The ring is a witness against a claim based only on the one-step identities. It neither asserts that an on-row tabular update changes the two unvisited entries nor supplies a procedure for computing backups of unobserved actions. The two-place frame example above uses only an actual paid row and strict choices.

**Rival before the slope calculation.** The mean and precision writes alone should violate the ordinary gradient test on one noiselessly specified input row, without the additional critic dependence I first suspected. Even a fixed nonsingular linear mixing of those two slopes should fail for the scalar Gaussian member. I will distinguish that from allowing a state-dependent metric or an implicit minimization.

### One ordinary slope is already impossible in the factual write

Suppose a differentiable scalar on an open set of **pre-row** parameters, with the observed row held fixed, gives all simultaneous increments by its Euclidean partial derivatives up to fixed signs and nonzero block multipliers. Restrict it to a scalar static factual mean $m$ and precision $a>0$ with one unit row, unit luck variance and observed answer $y$. The honest update gives
$$
                 (\Delta m,\Delta a)=((y-m)/(a+1),1).
$$
At $y=0$ integrate the supposed gradient on a rectangle with $m=0,1$ and $a=1,2$. The two integrals in the positive $m$ direction would be $-u/4$ and $-u/6$ for the same nonzero multiplier $u$. The positive precision integrals are identical. The two paths between opposite corners cannot agree. Equivalently the mixed derivatives of the proposed slope field disagree. They are continuous here, so no smoothness assumption on the scalar beyond having these partial derivatives is needed. The claim concerns a write as a map of the parameters. Prescribing derivatives on a discrete set of reachable precisions alone poses a different question.

Even a fixed nonsingular two-by-two linear transform fails for this pair alone. If its first column is $(u,w)$, equality of mixed derivatives would require $u(m-y)/(a+1)^2=-w/(a+1)$ for all $m$, forcing $u=w=0$. For the blockwise obstruction only, a positive fixed process variance before the row changes $a$ in the mean increment to $a/(1+da)$ and keeps the precision increment independent of $m$, with the same contradiction. A fixed positive drift after the row likewise leaves the precision increment independent of $m$. These are restrictions of the pre-row gain update with the other parameters fixed. If a different joint update feeds the current answer back into its scale before this step, these precise two partials must be checked again. Separately, whenever the fact field at fixed data is independent of the critic but a critic increment depends smoothly and nontrivially on the facts, the same rectangle test rules out an ordinary blockwise potential.

This excludes an ordinary simultaneous slope in the given coordinates for a family containing the stated update. It says nothing against an implicit objective, a state-dependent metric, auxiliary optimality conditions or an objective whose stationary solution agrees while its increments differ. For example in the scalar static case the update in $(am,a)$ is the constant vector $(y,1)$, already the gradient of a linear function. In $(m,a)$ the same two increments are $\nabla[(1+a)^2/2-(y-m)^2/2]/(1+a)$, a gradient times a common state-dependent scalar. The scalar counterexample cannot rule out even that last freedom.

**Rival for a common multiplier.** In a moving body a second, unobserved direction also loses precision. Its independent nonzero write should rule out a common adaptive scalar step on top of a potential in the physical mean and precision coordinates. I will use the level sets of the proposed potential to check it.

**A common scalar cannot rescue the actual slot coordinates.** First use mean $m$ in direction one and two diagonal precisions $a,b$. With variance $d>0$ before the observation of direction one, put $j(v)=v/(1+dv)$. The three increments are
$$
            F=\big((y-m)/(1+j(a)),\ j(a)+1-a,\ j(b)-b\big).
$$
Suppose locally $\nabla P=\mu F$ for a nonvanishing scalar multiplier and $C^1$ potential. Fixed nonzero block factors can be inserted throughout. Since $F_3\ne0$, solve a level set as $b=b(m,a)$ by the implicit function theorem. For a primitive $J'=F_3$, the function $J(b(m,a))$ has gradient $(-F_1,-F_2)$ by implicit differentiation. The preceding rectangle obstruction applies again.

More directly in **339's own coordinates**, take two directions and one slot $B=(0,z)$ with $z>1$, background $a$, unit row in the first direction. No compression error is possible here. At zero drift the new diagonal precisions are $a+1,a+z^2$, hence with continuous positive sign convention the new slot is $(0,\sqrt{z^2-1})$. The increments in $(m,a,z)$ are
$$
          F=\big((y-m)/(a+1),\ 1,\ \sqrt{z^2-1}-z\big).
$$
Again $F_3$ is nonzero and depends only on the third parameter, so the level-set proof applies, with all other coordinates fixed. The obstruction persists for sufficiently small positive drift near any such point with $m\ne y$. Indeed the necessary condition for a differentiable integrating factor is $F\cdot(\nabla\times F)=0$ by taking the curl of $\mu F$ and dotting with $F$. At zero drift this is $-F_3\partial_a F_1\ne0$ and the slot writes vary smoothly through zero drift away from equal eigenvalues. This latter argument assumes a $C^2$ potential. The result concerns the given coordinates and a common scalar. It still allows more general metrics and reparameterizations.

[MovingReader.lean](MovingReader.lean) checks the merger identity, the two-score inequality and the finite course bound (38), the coordinate reversal, the scalar rectangle and mixed-partial implications, the active minimum-norm quadratic and negative variance in 355, and the scalar scores in the three phases. The conditional laws, sensitivity, span and tracking arguments, cycle interpretation and calculus are by hand. No learning run.

## After 357. Rivals before testing a common partial optimum

* Bayes conditioning over facts and scales is a reverse relative-entropy fit to the exact posterior. I expect 339 over all slot orientations to be a forward relative-entropy fit. I predict disagreement even for a single paid row if the free energy is minimized over the small family directly. A different single functional may recover the posterior on a larger space, but an independent one-way projection conflicts with a regular common objective when both blocks can vary freely.
* A stronger obstruction should not need derivatives at all. I expect a strict loop in the two *partial optima* of a fitted average-pay critic and a greedy actor, even with perfectly shared landing facts. Exact policy evaluation on fixed full cells rules out such a loop in finite communicating bodies, so I will locate precisely which approximation or support premise makes it possible. I will test both common and opposite extrema. A stationary equation alone is weaker than a partial optimum.
* The birth problem is a distinction between two **laws of future pay after the same first departure**, not necessarily a difference in immediate optimism. I expect a one-bit separation of prior classes in the smallest body. The loss of the wrong side can be constant on a reversible body and linear in life on both sides with persistence. I will price it relative to Bayes for each prior, without giving an act rule.

**Rival for the finite loop.** Try two places numbered 0 and 1, with one decision at 0 changing the chance of visiting 1, and a fixed return rate. A regularized bias contrast will be shrunk by a factor depending on the visit rate. I predict that a rare rewarding landing under one way can be undervalued enough to stay there, but identified enough under the other way to stay there too. This gives two strict fixed points, excluding opposite extrema. Reversing the sign of all payments changes the two fixed points into a strict loop, excluding equal extrema. I will check which version of a fitted equation on the same conditional rows has this dependence.

**Rival for the same rows with no ridge.** Adding a third, uninformative landing pooled with the rewarding one should make the *on-policy* average-pay fit cross the wrong way even with exact conditional means and no ridge. This will distinguish a critic required to evaluate each candidate way from an update using a permanently fixed set of old policy labels. I will also check the literal fixed-row free energy without varying the policy law.

**Rival for a no-go on one fixed paid row.** Hold all other arguments fixed and change just the incoming prior on a single normal mean, keeping its variance fixed. If all dependence on that prior is through the usual relative entropy, an exact posterior partial optimum for every incoming mean should force the rest of the functional to be constant in the posterior mean. I expect a finite partition argument using the squared displacement to establish this even without smoothness of the other terms, including for opposite extrema. Indirect dependence through an old input used separately is a real qualification.

**Rival for a changed write.** I expect a single conditional log score of the tilted joint law to recover the harmonic compression and the exact evidence odds over scales, if scales can be kept. Sharing one Gaussian across scales should require adding spread between their means, absent from a plug-in write. Minimizing ordinary reverse free energy over a compressed conditional family should instead tilt the scale odds toward laws that cost less to compress. I will check that difference and the condition for positive support at a boundary.

**Rival for the birth price.** Even identical marginal one-turn forecasts and the same prior mass on a favorable first outcome may require opposite prior commitments. Compare a permanent fair hidden sign with independent fair signs, where the unknown action pays $+1$ or $-2$ and only it discloses the sign. I expect a bounded false-start loss and a linear refusal loss. A cost sustained after commitment should raise both to linear, including when the visible immediate payoff law stays the same. I will separate regret against each law's own Bayes optimum from an oracle that knows the sign.

### A common partial optimum on the paid row

**Correction to the short reading of 357.** In (38) the fifth sum $\sum U_t$ is needed unless every occupied cell has an identified best comparison. It can grow linearly. The terminal span is a separate allowance. Continuing change does not force any of the four other prices to stay positive, as discussed below (40). The field-times-curl and implicit level-set arguments in 357 are by hand. The scalar rectangle algebra is in Lean.

Fix the row just received, including the act already issued. Let $p^-$ be the predictive law over latent facts and scales before the answer and $\ell$ the conditional likelihood of that answer. Include the transition of moving facts in $p^-$. If $0<Z=\int\ell\,dp^-<\infty$, then
$$
 \mathcal E(q)=\mathbb E_q[-\log\ell]+D_{\rm KL}(q\Vert p^-)
             =D_{\rm KL}(q\Vert p^+)-\log Z,\qquad
 p^+=\ell p^-/Z . \tag{41}
$$
Assume the separate terms are defined with no indeterminate subtraction, or define the left side by its combined log ratio. The minimum over distributions is the honest joint posterior. The likelihood conditions on the issued act, not a candidate future choice. It is a negative log score. A squared miss alone with unknown noise omits the term involving log noise variance. An incoming prior that assigns a change rate zero mass cannot learn positive posterior mass there by (41). Distinguish an atom of no change from a density that is merely small near zero.

There is a fixed-row obstruction independent of 357's curl calculation. Suppose the other coordinates are $v$ (a compressed copy, critic, or actor). Let the objective for the factual block be (41), times a positive fixed constant, plus $G(q,v)$ and terms independent of $q$. The incoming prior enters the **coupling** only via $q$. Require that for every incoming prior and every fixed $v$, the full posterior is still a partial minimum. Use one fixed scalar Gaussian observation and vary just the incoming mean at fixed positive variance. Its posterior has fixed variance $V$ and its center $x$ ranges over $\mathbb R$. With $q_y=N(y,V)$ the condition implies
$$
       G(q_x,v)\le G(q_y,v)+c(y-x)^2\qquad\text{for all }x,y,\quad c>0.
$$
Split the interval into $n$ equal parts and sum the inequalities. The bound becomes $c(y-x)^2/n$. Reverse the interval. Thus $G(q_x,v)$ is **constant in the posterior mean**, for every $v$. This requires no differentiability. The other partial optimizers therefore cannot depend on that mean, at a fixed value of the incoming prior and data. In particular neither a separate drop preserving the input mean for all inputs nor an actor whose unique best choice changes with the input mean is a partial optimum of this same free energy. The argument allows the other block to minimize or maximize. A flat block with every answer optimal does not specify a write.

There is also a local version allowing arbitrary prior dependence. At a fixed prior let $x_*$ be the uncompressed optimum and $z$ the copied mean. Suppose a $C^2$ objective has $x_*$ as an interior partial optimum for every $z$, and $z=x$ as the other partial optimum for every nearby $x$. Then $F_{xz}(x_*,x_*)=0$ by the first condition and $F_{zx}+F_{zz}=0$ there by the second. So $F_{zz}=0$, impossible for a proper quadratic-curvature KL projection. This version needs curvature. A nonsmooth objective like $2|x-x_*|+|z-x|$ has both requested partial minima. More generally one can insert already computed answers into the objective, or require correctness only at the particular argument reached in one ordered pass. In the latter interpretation even $ (x-x_*)^2+(z-x)^2$ suffices if initialized with $z=x_*$. Such constructions do not show that the unchanged writes are partial optimizers for arbitrary values of the other coordinates. The no-go concerns a proper prior-plus-loss form or the stated regular local conditions.

**Rival for the actual size of the changed write.** For a common Gaussian prior with unknown isotropic drift and scalar luck, I predict the whole forward projection on the new row needs a matrix only on the old slots plus the new direction. But the covariance change there can have either sign. A sufficiently surprising observation can increase uncertainty above every unobserved axis, so positive precision slots can be exactly the wrong side of the background. I will price a single observed scalar with two indistinguishable prior decompositions of its variance.

### Which divergence buys which drop

Let $P$ have finite second moments with mean $m$ and positive definite covariance $C$. In the forward direction the part of $2D_{\rm KL}(P\Vert N(z,A^{-1}))$ depending on $z,A$ is
$$
          (m-z)^T A(m-z)+\operatorname{tr}(AC)-\log\det A .
$$
Use expected negative log density whenever KL is infinite, including when $P$ has no density or its differential entropy is minus infinity. The mean stays whole. In the class $A=aI+B^TB$ with at most $r$ slots the largest precisions pair with the smallest covariance eigenvalues. To see this write the trace as the sum of pairwise eigenvalue products weighted by squared overlaps. These weights are doubly stochastic. Equivalently decompose the precision excess into positive multiples of nested projections. Each rank-$j$ projection has trace against $C$ at least the sum of the $j$ smallest eigenvalues, by expanding its diagonal in the eigenbasis. All bounds can be attained together. For sorted $v_1\le\ldots\le v_M$ of $C$, the first $r$ free precision optima are $1/v_i$, the remaining common precision is
$$
                         a=\frac{M-r}{\sum_{i>r}v_i}.
$$
This minimizes each term $v_i\lambda-\log\lambda$ or its grouped sum. The ordering constraints hold, proving global optimality over orientations too. This is 339, including the reduction of retained surpluses when $a$ rises.

For Gaussian $P$, minimizing (41) **directly** over this same small class minimizes the reverse divergence. The tail variance $w$ now minimizes $w\sum_{i>r}1/v_i-(M-r)\log w$. The common precision is the arithmetic average of the tail precisions. The same ordering argument applies to $\operatorname{tr}(C^{-1}A^{-1})$. For just two tail precisions $a,b$ the two optimal precisions differ by $(a-b)^2/[2(a+b)]$. Thus constraining the ordinary free energy at the start and doing 339 at the end are different operations even on a single paid row.

Let $\lambda$ denote the scales. If the approximating belief can keep a separate small conditional Gaussian for each scale, the chain rule gives a further difference. Write $w$ for the **posterior** law of $\lambda$ after this row. Minimizing the reverse divergence first within each conditional family leaves
$$
          D_{\rm KL}(q_\lambda\Vert w)+\mathbb E_{q_\lambda} c(\lambda),
$$
where $c$ is the least reverse divergence of that conditional fit. Its optimum is proportional to $e^{-c(\lambda)}w(d\lambda)$, by the same identity as (41). Two equally likely rates can be assigned unequal odds just because one is harder to compress. Forward divergence preserves $w$ when it is unrestricted. These descriptions compare mathematical objectives, not procedures for maintaining every conditional fit.

### A different one-row write forced by the forward score

There is one ordinary **conditional log score** for facts, scales and compression on this row if a shared Gaussian is mandatory. Minimize
$$
       -\int p^-(d\lambda,d\theta)\,\ell(y\mid\lambda,\theta)
            \log\big[q_\lambda(\lambda) N(\theta;m_*,C_*)\big] . \tag{42}
$$
Take densities with respect to fixed dominating measures. The normalization is common, so the scale optimum is $w$ and the Gaussian optimum matches the **marginal** posterior moments before the forward projection above. If the scale family is restricted the scale optimum is its own forward projection of $w$. This differs from treating the posterior distribution as an independent variable whose optimum must be unchanged for all possible copies. In (42) the target measure is supplied by the old prior and the single observed likelihood. No actor or critic has been inserted in it.

Suppose the incoming fact approximation is $N(m,C)$ independent of the scales, drift is $dI$ and measurement variance is $r$, both conditional on $\lambda$. For a predictable row $x$ define the lived miss $e=y-x^Tm$, $C_d=C+dI$, $s=x^TC_d x+r$, and $K=C_dx/s$. The posterior scale law has density relative to its predictive law proportional to $s^{-1/2}\exp[-e^2/(2s)]$. Gaussian conditioning and total covariance in (42) give
$$
 \boxed{\quad m_* = m + e\,\mathbb E_w K,\qquad
 C_{\rm raw}= C + (\mathbb E_w d)I
    -\mathbb E_w[s K K^T] + e^2\operatorname{Cov}_w K .\quad} \tag{43}
$$
Project $C_{\rm raw}$ by the forward rule. The last positive term is mandatory. Even a perfect average of the conditional covariances omits disagreement between their answers. In particular the precision need not increase in the measured direction. No observations from other possible lives enter (43).

For $k$ old slots, $C=a^{-1}I$ plus a correction on their span. Both $Cx$ and $K$ lie in the span of those slots and $x$. All deviations of (43) from $(a^{-1}+\mathbb E_w d)I$ are confined to this at-most-$(k+1)$-dimensional space. The scale moments needed besides $\mathbb E_w d$ are $\mathbb E_w[d^i/s]$ and $\mathbb E_w[d^i/s^2]$ for $i=0,1,2$, by expanding $(Cx+dx)(Cx+dx)^T$. The eigenvalues need only the small eigensolve and the multiplicity of the untouched background. If the positive precision projection retains part of a repeated untouched eigenspace outside that small span, it also needs an orthogonal-complement tie convention to write the chosen axes. A posterior **law** for the next scale update is a separate cost. Those few integrals do not generally determine its next tilt. Projecting to a product also loses dependence between means and scales for future rows. This is exact for the specified one-row projection, not repeated exact Bayes filtering of the body.

**Opposite sign in one observation.** Start at $C=I$, $x=e_1$. Two equally likely decompositions $(d,r)=(0,3),(2,1)$ give the same $s=4$ and hence still have equal posterior mass at any answer. The two gains along $x$ are $1/4,3/4$, the two posterior variances there both $3/4$. At $e=5$ their mean disagreement adds $25/16$, giving variance $37/16$, above the untouched directions' average variance 2. A point rate or the average conditional variance says the axis has become more certain. A positive precision slot attached to the old background cannot express the required excess uncertainty. With many untouched directions, representing this particular covariance exactly needs $M-1$ positive slots but just **one signed covariance correction**. A signed low-rank covariance with positivity of the whole matrix enforced is therefore a different possible memory at the same order of space. The result does not prove that family best for pay. The two cases are a counterexample, not a menu of rates to install.

### A critic can have a stationary objective. Its optimum need not share one with the actor

On covered rows, write $A u=b$ for the average-pay moment system with a free rate and a bias normalization. For example use the means of $(1,\phi)$ times $r-\rho-(\phi-\phi')^T h$ on the record. If $A$ is square and nonsingular, $\|A u-b\|^2/2$ has the system as its unique stationary point since $A^T$ is invertible. Equivalently an auxiliary vector in $v^T(Au-b)-\|v\|^2/2$ makes the moment system a saddle stationarity condition. These are functions of **accumulated conditional moments**, not sums of squared realized successor errors. The latter generally penalize successor variance and change the result. In the exact table equation with stationary frequencies $d$, if $d_iP_{ij}=d_jP_{ji}$, the normalized bias is also stationary for
$$
 \tfrac14\sum_{ij}d_iP_{ij}(h_i-h_j)^2-\sum_i d_i(r_i-\rho)h_i .
$$
Without reversibility the raw flow matrix need not be symmetric. The squared moment construction does not need reversibility. Stationarity alone is easy. Requiring the **same scalar** to have the prescribed actor and fitted critic as exact partial optima is stronger.

**Two places with ridge.** At 0 choose between two rows indexed by $p=1/4,1$. They pay $-p$ and go to 1 with probability $p$, otherwise back to 0. Place 1 pays 2 and returns to 0. With feature $1_{x=1}$, free rate, and ridge $1/5$ on the coefficient in the per-turn moment system, the settled fit under each way is
$$
 h_p=\frac{p(2+p)}{(1+p)(p+(1+p)/5)} .
$$
Indeed $\rho=p/(1+p)$ and $p(2-\rho-h)/(1+p)=h/5$. The two fits are $.9$ and $15/14$. The bigger $p$ has higher score exactly when $h>1$. Each fit strictly confirms itself, and negating every payment reverses the two responses. A fixed ridge on *summed* rows fades, so this example alone says little about long lives.

**Three places without ridge.** Fix one table of actually measured conditional rows. From 0, A and B go to 1 with respective probabilities $p=1/4,3/4$, to 2 with probability $1/4$, otherwise to 0. Their pay is $-s p$ with $s=1$ or $-1$ fixed for the body. Both landings return to 0, with pay $2s$ at 1 and 0 at 2. The same table can come from a single finite record containing four departures of each type, each followed to its return. The counts of landings $(1,2,0)$ can be $(1,1,2)$ for A and $(3,1,0)$ for B. The two sets of closed stretches give the exact empirical equations for the two constant ways, without unobserved actions, row simulation or any fitted transition rollout.

The bias has just one coefficient for place 1 or 2 together, with baseline 0 at the choice. For each supplied way require the partial critic optimum to evaluate that way on its corresponding occupied rows. The two projected equations are
$$
 \rho=-sp+(p+1/4)h,\qquad
 \rho+h=2sp/(p+1/4).
$$
Thus at $s=1$, $h_A=5/6$, $h_B=9/8$. The score difference B minus A is $(h-s)/2$. The fitted values confirm A and B respectively. At $s=-1$ the fits negate and now each **strictly prefers the other**. Both signs use the same controlled frequencies. There is no rank failure for the two scalar fits.

Write $F_{ij}=F(h_i,j)$ at fixed facts and fixed record, suppressing the other blocks, with the rate included in the critic block if fitted with it. Assume its partial minimum is the unique stated fit. Then $F_{AA}<F_{BA}$ and $F_{BB}<F_{AB}$. For the same direction of optimization the $s=-1$ actor requires $F_{AB}<F_{AA}$ and $F_{BA}<F_{BB}$. This closes a strict circle. For opposite directions the $s=1$ actor requires the **same** two inequalities, again impossible. Negate the objective if the critic maximizes. Thus no universal assignment of min or max to these two blocks works on this family, without any smoothness or prior-additivity premise. Exact partial optima here means the optimal sets must specify the responses, not an everywhere flat objective plus outside tie rules.

The obstruction uses **the bias of the candidate way on its own occupied rows**, approximated by pooling. The two conditional tables and the record stay fixed throughout the comparison. It does not apply to the exact, fully separated Poisson equation, or to a write that ignores the candidate way entirely and always evaluates one fixed historical mixture. The latter can have a triangular objective but then has not in general evaluated the present way. Nor does this prove that 356 follows this loop on its changing record. To retain both exact responses one must at least remove the offending pooling or weaken one of the requirements. An occupation multiplier can enforce balance, but stationarity of a linear multiplier is not a unique critic best response.

### What must differ at birth

A lack of favorable immediate acts does not logically force a particular birth belief. A program can have a hard-wired asymmetry, a tie convention or a prior over continuations. If all non-belief parts are common, including the objective and tie rules, **the birth information must distinguish laws requiring different commitments before their common record ends**. No statistic learned on that common record can do it. A prior merely assigning positive mass to change, to a good outcome, or to a high variance need not distinguish them. There is no universal numerical minimum without specifying the law class and loss tolerance.

Here are two exact prices. Let $T>2$ be the life used in the comparison, not an agent schedule. There is one place and safe pay zero forever. The first payment on departure from safety has exactly the same law under both possibilities. Its time, including never, has the same distribution under both for a common birth. All comparisons below are among complete courses. The comparator knows its **prior law**, not the hidden outcome.

**Reversible.** On departure, payment is a fair $+1$ or $-2$. In P that sign persists, in I it is fresh and independent on each use. The first departure also discloses which regime holds. This extra disclosure makes the two lower bounds attainable on the same course with the same first departure time. Here the first payment law is identical, the post-departure regime cue is different. Without that cue the two pure-prior lower bounds below still apply. With $n\ge1$ turns remaining including the first payment, the greatest expected total conditional on departure is $(n-2)/2$ under P and $-1/2$ under I. Indeed the initial mean is $-1/2$. Each later turn has maximal expected contribution $1/2$ under P, since the good half pays one and the bad half admits zero, and zero under I. The benchmarks are $A=(T-2)/2$ and zero. Relative to those two Bayes benchmarks, if $q$ is the common probability of ever departing,
$$
 R_P\ge A(1-q)+\tfrac12\mathbb E[(T-n)1_{\rm depart}],\qquad
 R_I\ge q/2 . \tag{44}
$$
Thus a refusal can cost order $T$, and a false start costs at least a half unit when certain. For the mixed prior assigning mass $p$ to P the exact Bayes value with disclosure is $[p(T-1)-1]_+/2$, by averaging the conditional totals and taking their largest value including zero. The relevant distinction is on the **persistence** of consequences, even though the two first payoff distributions agree. A change of mass across $1/(T-1)$ changes the strict comparison. This is a value identity, not a mechanism for choosing acts.

**Irreversible.** Departure pays $-c$ immediately with $c>0$, then binds every remaining turn to one stream. The stream pays $g>0$ or $-b<0$ according to a hidden regime. Write $H=T-1$ and $u(p)=pg-(1-p)b$ for the prior mean of the stream. Even the entire first departure row can be identical. The Bayes value for prior $p$ is $[Hu(p)-c]_+$ by conditioning on departure time. Consider two priors with $u=u(p_+)$, $v=u(p_-)$ for which $A=Hu-c>0$ and $B=c-Hv>0$. Neither prior need be certain of the regime. For the common-birth course put $w$ equal to the expected number of post-commitment turns, counting zero if no departure. It satisfies $0\le w\le Hq$. Then
$$
 \begin{aligned}
 R_+&=A-wu+cq, & R_-&=cq-wv,\\
 B R_+ + A R_- &= AB+c(u-v)(Hq-w) \ \ge AB. &&
 \end{aligned}\tag{45}
$$
This prices delayed mistakes too, even if delaying a bad commitment makes it cheaper. Both wrong extremes can cost order $T$ for bounded pay and fixed $u>0>v$. In both (44) with $B=1/2$ and (45) the worst loss is at least $AB/(A+B)$. When external mixtures of whole courses are permitted for the comparison this bound is sharp by convexity of the two endpoint pay vectors. No such mixture is required or supplied as an agent. In the deterministic common-record case there is no random timing before departure. In (44) the best worst-case loss among deterministic courses is $\min(A,B)$ with the extra cue, while in (45) delay itself can trade off the costs.

**Least birth information on this family.** The strict sides of the Bayes comparison form two equivalence classes, so one bit is sufficient to distinguish the optimal courses for a fixed life and this class. The one-turn payoff distribution does not contain it. For exact simultaneous optimality with both strict priors, the bit must be recoverable at birth up to null events. Quantitatively, let the birth signal have laws $P_+,P_-$, with a common program thereafter. Put $\delta=\operatorname{TV}(P_+,P_-)$. On the common submeasure of these laws, of mass $1-\delta$, apply the two-prior inequality conditional on each birth signal. This assumes the signal carries which prior applies but no additional within-prior information about the hidden outcome. The unmatched parts have nonnegative conditional regret. Hence
$$
             R_+/A+R_-/B\ge 1-\delta. \tag{46}
$$
This is sharp as a class bound by a signal that reveals the prior class on an independent fraction $\delta$ of lives and is identical otherwise. Arbitrarily small normalized losses on both sides require almost mutually singular birth information. For (44) any identical randomness in the safe record can be included in the conditioning. In the irreversible example both normalized prices remain meaningful as the life grows. These are lower bounds on prior mismatch. They do not assert that a known prior must be replaced by an optimistic one.

**Rival before solving the signed version.** With the same slot count but allowing either sign, I expect the forward divergence to keep eigenvalues on both sides of a contiguous interval. The interval itself should be determined exactly by a scalar loss, and should give a simple measurable change of gain in the two-scale example.

### A signed slot has an exact one-pass projection too

Allow covariance $wI+U^T J U$ with $J$ diagonal in $\{+1,-1\}$ and positive final covariance. For ordered positive eigenvalues $v_1,\ldots,v_M$ of (43), the forward optimum with $k<M$ slots leaves $k$ directions at their own eigenvalues and sets the other $m=M-k$ to their common arithmetic mean. The optimal group to average is **a contiguous block in that order** minimizing
$$
          m\log\left(\frac{\sum_{i\in B}v_i}{m}\right)
                      -\sum_{i\in B}\log v_i . \tag{47}
$$
The orientation argument above applies to the precision eigenvalues of every admissible approximation. For fixed background $w$, the excess cost of replacing $v$ by $w$ in twice the log score is $v/w-1-\log(v/w)$. It decreases up to $w$ and increases thereafter, so the smallest $m$ costs form a contiguous block with some resolution of ties. Free axes may each keep their exact value. Optimize the background for that block to get (47). Conversely all such blocks give feasible projections by taking signed corrections $v_i-w$ outside the block. Only $k+1$ block starts exist. Repeated background eigenvalues are counted by multiplicity. This is a finite algebraic minimization over the slot spectrum of the lived write. It needs no additional physical rows or act comparisons.

For $M=3,k=1$ and the measured example, the one positive precision slot of 339 must retain one of the untouched axes by an arbitrary tie convention, averaging $2$ and $37/16$ to $69/32$ on the other two. The signed version retains the measured axis exactly and leaves its two untouched partners equal. For another unit-luck scalar measurement of the same direction with no intervening drift, the corresponding scalar gains are $69/101$ and $37/53$. The average conditional variance alone would give $3/7$. These gains describe the respective Gaussian reads, not exact inference in the unresolved mixture. The result identifies a change in the actual write implied by (42) and the enlarged slot family. There is no claim of greater lifetime pay from the forward score alone.

[PartialOptima.lean](PartialOptima.lean) checks the fixed-row constancy theorem including its real-variable bound, two-precision discrepancy, mixture and excess variance algebra, the projected critic signs and strict-table contradiction, the birth identities, tradeoff, worst-case inequality and finite overlap bound. Conditional measure identities, matrix projection arguments, interpretation of the empirical rows and birth examples are by hand. No new learning run.

## After 359. Rivals before calculation

* No lower bound at a single endpoint can hold for arbitrary writes carrying just one Gaussian and rate odds. A reader that ignores changing alternatives can win there. I expect a substantial lower bound for the actual forward projection and its shared one-row likelihood. My rival to the explanation in 359 is that the score comparison has a **systematic drift from the miscalibrated common variance**, much larger than the honest one-row Fisher contrast of order $d^2$. On a scalar body with two nearby rates I predict separation at about $d^{-3/2}$ rows and accumulated excess of order $T^{2/3}$ when the gap shrinks with the life. I will distinguish this from the very late behavior at a fixed finite atom spacing.
* I expect the ordinary variance coordinate, not log variance, to give the local score at zero. A Taylor tangent is not generally the forward projection of the conditional curve. An affine conditional family should be exact for two supported rates if fitted by secants. Three rates should already have independent mean contrasts that one tangent cannot carry. I will seek a finite obstruction and a cheaper sufficient statistic where one exists.
* On the negative sign of the three-place body in 358 I expect accumulating all rows while changing both fits each row to yield a stable mixture of the two choices. The score can converge to indifference even while actions keep switching and a strict pay deficit persists. I will use the return counts of the actual course only. Positive sign should instead admit two lasting choices.

**Sharper rival for the endpoint.** For $x=1$, unit noise, equal odds on zero and $d=\epsilon^2$, I expect the log odds to remain bounded below through $c\epsilon^{-3}$ rows with high probability. The true score term contains the squared mean error minus the common covariance. For a lower bound I will discard the helpful squared error, control the common covariance, and use the energy of the fitted mean. I expect a matching upper order at that age. For fixed positive grid spacing I suspect the log odds eventually collapse almost surely, but this needs a separate proof and need not by itself give finite expected total excess.

**Rival about the script.** Refining its positive grid changes not only the quadrature accuracy. I predict the zero atom itself loses prior weight. I will distinguish the script's finite grids from an integral with an atom held fixed.

**Rival for the late scalar bound.** The energy $z^2/C$ of the mean error $z$ almost cancels the log-odds drift, leaving a term of size $q d$ at posterior mass $q$ on a small positive variance $d$. Subtracting $q(z^2+C)$ from the energy should change that cost to $q(1-q)d$, below the likelihood penalty $d/2$ after scaling. I will test a block-free version. If this fails for unbounded errors I will distinguish a rigorous pre-asymptotic result from a claim about the infinite tail.

**Rival after expanding the energy.** The common gain term leaves $C^2-Cz^2$ at leading order. I predict a corrected energy $z^2/C+(1/2-2q)C-(1/2+2q)z^2$ will cancel the $C^2$ term and reduce the scale cost to $(3/2-2q)qd\le9d/32$. The negative correction from the extra gain should absorb the remaining $4qCz^2$. I will test this at fixed sufficiently small second variance with ordinary Gaussian noise, including the surprise term, using uniform moment control on actual rows.

**Rival for the tangent.** The score at exactly zero can be carried by one derivative of the static fit, in the variance coordinate. However the curvature over a positive interval of width comparable to the inverse squared age should be non-negligible. I will test whether even the exact rate odds plus that one tangent and the exact common moments determine the next posterior. I expect the fixed-design conditional means to need as many independent contrasts as the number of supported rates, up to the length of the record.

**Rival before the exact pay calculation.** I predict a nontrivial interior frequency on the negative three-place body under an accumulating on-row critic with free rate. At the decision visits the counter is simply the sum of paid closed stretches. Noise in how many of those landings were the rewarding kind should vanish in the comparison, but the fraction of the wrong act should stay positive. I will check the actual ordinary-pay deficit, not just convergence of the fit.

### The 358 loop on one growing record

Use exactly the three places, actions A and B and pay sign $s$ of the no-ridge example. Give the correct conditional immediate and landing **contrasts**, or use any lived calibration consistent for them. For example the unknown landing share of type 1 relative to the given $p$ can be read from its count divided by the accumulated $p$'s. The corresponding type 2 probability is the common empirical share. Both are consistent regardless of the predictable choices since $p\ge1/4$. Pay at 0 is a common slope times $p$. The critic is the ordinary accumulating free-rate moment fit to the indicator of either landing. The action is exactly greedy with this fit at the only choice. The fit may be updated every turn. At returns to 0 there is no unfinished stretch. Initial ties or singular choices can be arbitrary until the observed system is nonsingular, which happens almost surely.

In the first $n$ completed stretches let $P_n$ be the mean of their chosen $p$'s, $R_n$ the fraction landing at 1, and $D_n$ the fraction landing at either 1 or 2. A bounded martingale law of large numbers gives $R_n=P_n+o(1)$ and $D_n=P_n+1/4+o(1)$ almost surely. The two actual fitted equations at that time are
$$
 \rho=-s P_n+D_n h,\qquad \rho+h=2s R_n/D_n.
$$
The first comes from subtracting the indicator equation from the constant equation. A fixed ridge on cumulative counts changes the solution by $o(1)$ since $D_n$ stays bounded below. Thus
$$
 h-s=s\,\frac{2P_n/(P_n+1/4)-5/4}{1+P_n+1/4}+o(1).
$$
For $s=-1$ the next choice is B strictly below $p_*=5/12$ and A strictly above, outside any fixed neighborhood after a sufficiently late random age. Hence $P_n\to p_*$ almost surely. Indeed outside such a neighborhood on either side, repeated choices move the average toward the opposite endpoint until it enters. Each update has magnitude at most $1/(2(n+1))$, so excursions after entry have vanishing overshoot. Shrink the neighborhood. Since $P_n=1/4+\#B/(2n)$, the B fraction tends to $1/3$. Actions **switch infinitely often** but the critic settles at indifference. This is not a period-two oscillation of the fitted value.

The actual average pay tends to $-p_* /(5/4+p_*)=-1/4$. The best way gets $-1/6$ from A. No adaptive mixture can exceed that since the same count identity holds and $-P/(5/4+P)$ decreases. Incomplete stretches have bounded length. Bounded pay therefore gives expected total loss $T/12+o(T)$ as well. For $s=1$ the signs repel the crossing instead. Both endpoints can persist with positive probability given a sufficiently favorable finite prefix for each endpoint. Indeed prefixes of the two types with their exact frequencies can be supplied as initial lived records, and the subsequent martingale probability of leaving a fixed strict margin is bounded by summing exponential tails over all later counts. This last statement allows different initial records. The almost-sure negative-sign result needs no favorable start.

### What one Gaussian can and cannot be charged at zero change

**Scope first.** There is no positive endpoint lower bound on *any* map storing one Gaussian and odds. The ordinary static posterior mean ignores the odds, is exactly Bayes at zero drift for its coefficient prior, and wins there against every other estimator in expected square loss. Requiring useful reads at other rates is essential. Even the scale of a lower bound for a particular odds rule depends on the prior near zero. In `surprise_write_v1.py` the zero atom has mass $1/(6\,\mathrm{fine}+2)$. Refining that grid changes the atom, not merely the numerical quadrature at positive rates. The bank is exact for its **discrete assumed prior**. It is not told that the experiment conditions on $d=0$.

The following is for the precise `one` recursion (including the surprise term), one real coefficient, $x=1$, unit observation noise, prior $N(0,1)$, and equal prior masses at $0,d=\epsilon^2$. This is an exact small-body comparison of the two writes, not the random 20-dimensional grid of 359. The true $\theta$ is static and $y=\theta+\eta$ with independent standard normal noise. With $T=\lfloor c\epsilon^{-3}\rfloor$ for a sufficiently small **fixed** $c>0$, the expected excess of the common memory over the bank in cumulative half squared error is
$$
                 \Theta(T^{2/3}) \tag{48}
$$
as $\epsilon\downarrow0$, including on the last half alone. Yet for each fixed sufficiently small $d>0$ the total expected excess stays bounded as $T\to\infty$ on this same body. Thus large finite-age prices and a transient for each fixed spacing can coexist. The constants in the latter result are not uniform in $d$. Neither statement asserts the asymptote of the particular twenty-dimensional run.

**Exact scalar accounting.** Before a row let $z=m-\theta$, $s=1+C$, $k=C/s$, $q$ the mass at $d$ and $l$ its log odds. Use primes for the new values, $e=\eta-z$, $b=d/[s(s+d)]$, $u=q'b$ and $g=k+u$. The update is
$$
 \begin{aligned}
 l'-l&=\tfrac12\{b e^2-\log(1+d/s)\},\\
 z'&=(1-g)z+g\eta,\qquad C'=g+q'(1-q') b^2 e^2 .
 \end{aligned} \tag{49}
$$
With $\theta$ included in the filtration for the proof,
$$
 2\mathbb E_t(l'-l)=b(z^2-C)
      -\left(\log(1+d/s)-d/(s+d)\right).
$$
The bracket is of order $d^2/s^2$. The first term can be much larger. The observations can reject a rate because the common covariance overstates the error of the common mean. This is distinct from either honest single-row variance information or the full history likelihood.

**Moment control used twice below.** Bars in the proof denote averages over the first $N$ pre-row values. With probability $1-O_A(N^{-A})$ for any fixed $A$ the following estimates hold, with constants independent of small $\epsilon$ up to the stated remainders. Put $H=(C-2\epsilon)_+$. For $N\asymp\epsilon^{-3}$,
$$
       \overline{z^{2j}}=O(\epsilon)\ (j=1,2,3,4),\qquad
       \bar H=O(\epsilon^3+1/(N\epsilon)).
$$
For $N\to\infty$ at fixed $\epsilon$, the same bounds hold with an additional $o_N(1)$, and $\overline{H^j}=O(\epsilon^{3j})+o_N(1)$ for $1\le j\le4$.

Here are details to justify using those estimates with random gains. With the same high probability the maximum absolute input noise and $|\theta|$ are $O_A(\sqrt{\log N})$. The mean update is convex, so this bounds $z,e$ up to constants and $C'\le1+d^2 e^2$. In averages, any fixed finite list of martingale differences used below, with predictable coefficients polynomially bounded in these pre-row variables and centered polynomial functions of $\eta$, is $O_A(N^{-1/2}\log^b N)$ for some fixed exponent $b$. Stop the coefficients on the first failure of the past bounds, truncate the new Gaussian noise at the same enlarged bound and recenter it, then apply the bounded-increment inequality. The discarded Gaussian tail moments can be made $O_A(N^{-A-2})$. The same argument covers coefficients bounded by constants and partial sums up to $N$. We never apply it to a factor $1/C$ without first cancelling the singular term.

Since $C'\le k+d+d^2e^2$, concavity of $C/(1+C)$ at $2\epsilon$ gives
$$
         H'\le (1-\epsilon)H+d^2 e^2
$$
for small $\epsilon$. Summing the geometric convolution gives $\bar H\le 1/(N\epsilon)+\epsilon^3\overline{e^2}$. For higher powers use Jensen on the normalized geometric weights, giving $\overline{H^j}\le O_j(1/(N\epsilon)+\epsilon^{3j}\overline{e^{2j}})$.

For $V_j=(1+1/C)z^{2j}$, bound $V_j'$ above by $(1+1/g)((1-g)z+g\eta)^{2j}$. The pure $z^{2j}$ coefficient is at most $(1+1/k)(1-k)^2\le1/k-1$, while the old coefficient is $1/k$. In the linear-noise term replace $(1+g)(1-g)^{2j-1}$ by its predictable value at $k$, at cost $O_j(d)|z|^{2j-1}|\eta|$. All higher terms have at least one factor $g\le k+d$. Young's inequality absorbs half the unit decrease and bounds the leftovers by $O_j(k+d)|\eta|^{2j}$. Summing, dropping the nonnegative terminal energy, and using the preceding martingale bounds gives
$$
    \overline{z^{2j}}\le O_j(\bar k+d)+O_A(N^{-1/2}\log^b N).
$$
Use $\bar k\le 2\epsilon+\bar H$ and absorb the $O(\epsilon^3)\overline{z^2}$ on the right for $j=1$. The remaining claims follow. At the age in (48) the martingale bound is $o(\epsilon)$. The Gaussian maximum has moments growing only as powers of $\log N$, so exceptional events contribute negligibly to the expected cumulative square losses by Cauchy.

**Lower and upper at the growing age.** From (49) the predictable drift is bounded below by $-(d C+d^2)/2$. Its martingale part is $b(\eta^2-1-2z\eta)/2$. Uniformly through $T$ its cumulative magnitude is $O_A(d\sqrt T\log^b T)=o(1)$ with the probability above. By the bound on $\bar H$,
$$
       \min_{t\le T} l_t\ge -c-o(1).
$$
Thus $q$ stays bounded below by a numerical constant. On these rows $C\le2$ for small $\epsilon$, hence $C'\ge k+c_1d$ with some $c_1>0$. Starting at one, scalar monotonicity gives $C\ge c_2\epsilon$ since the recurrence preserves this inequality for small $c_2$. On the second half, the geometric bound on $H$ and the noise maximum give $C\le3\epsilon$.

Now expand the change in $z^2$ over this half. Using $k$ in place of $g$ costs at most a constant times $d|z|(|z|+|\eta|)+\epsilon d(\eta^2+z^2)$ per row, an average $o(\epsilon^2)$ by the moment bound. For the predictable $k$ the sum of the noise terms $k^2(\eta^2-1)+2k(1-k)z\eta$ is $O_A(\epsilon\sqrt T\log^b T)=o(T\epsilon^2)$ by stopping when $k$ exceeds its bound. The endpoint energy is $O_A(\log T)$. Therefore
$$
  \sum_{\rm half} (2k-k^2) z^2
      =\sum_{\rm half} k^2+o(T\epsilon^2)\ \gtrsim T\epsilon^2.
$$
This forces $\sum z^2\gtrsim T\epsilon$ since $k\le3\epsilon$. The preceding moment argument gives the matching upper bound on the entire interval.

The bank's expected cumulative square loss here is $O(\log T)$. Its predictive log loss exceeds the correct static predictor's by at most $\log 2$ in cumulative expectation by the prior atom and the chain rule. For any two predictive densities $p,q$, the squared mean difference is bounded by $2(\mathbb E_p y^2+\mathbb E_q y^2)\int(\sqrt p-\sqrt q)^2$ by Cauchy, and the integral is at most $D_{\rm KL}(p\Vert q)$. The predictive second moments are $O_A(\log T)$ on histories with the above maximum bound, since both conditional means are convex averages and the forecast variances are bounded. Use the bound on past data only for each conditional inequality and control the exceptional contributions as before. Static posterior variance sums to $O(\log T)$ and conditional orthogonality finishes (48).

### Why this two-rate cost is transient at fixed spacing

Retain the assumptions of (49). The proof needs $d$ sufficiently small but fixed, and includes the realized surprise term. The following details matter because a high probability of correct odds at a given age alone would not prove a bound on total expected loss.

Let $V=z^2/C$, $\Delta$ denote the next minus present value, and $Z=z^2$. Replacing $C'$ by its lower bound $g$ gives the pathwise inequality
$$
    \Delta V\le \eta^2-e^2/s + u e^2-\frac{uZ}{kg}. \tag{50}
$$
Indeed $z'^2/g=(1-g)Z/g+\eta^2-(1-g)e^2$ and $(1-g)/g-1/C=-u/(kg)$. Keep the last term pathwise. It has the helpful sign even at small $C$.

For the rest of this proof $\simeq$ means equality up to terms whose **signed average** is $O(\epsilon^3)+o_N(1)$ with probability $1-O_A(N^{-A})$ for each fixed $A$. The limit in $N$ is first, and constants multiplying $\epsilon^3$ can be taken independent of small $\epsilon$. The expansions of $\Delta C,\Delta Z$ below remain true multiplied by bounded predictable coefficients used here. Equations (49)–(50) give
$$
 \begin{aligned}
 2\Delta l/d + \Delta V
 &\ \lesssim_{\rm av}\ C^2-CZ + qd-d/2 - uZ/(kg),\\
 \Delta C &\simeq -C^2+qd,\qquad
 \Delta Z \simeq -2CZ+C^2 .
 \end{aligned}\tag{51}
$$
Here $\lesssim_{\rm av}$ denotes a one-sided inequality with the **same additive** remainder, not a multiplicative constant. To check the first line, replace the predictable-noise terms by their conditional averages. The part excluding $u$ is
$$
 (C-Z)\left(1/s-1/[s(s+d)]\right)
         -\{\log(1+d/s)-d/(s+d)\}/d .
$$
The two factors after expansion are $C+O(C^2+d)$ and $d/2+O(d C+d^2)$ respectively. Use $|q'-q|\le O(d)(1+e^2)$ and $|b-d|\le O(d)(C+d)$, so $u e^2\simeq qd$ by the moment bounds. Similarly $C'=k+u+O(d^2e^2)$ gives the second line for $C$. For $Z$ expand at predictable $k$ and replace $g-k$ in the linear term by $qd$ before using zero mean of $\eta$. This last replacement matters because the crude absolute estimate $d|z\eta|$ need not be $O(\epsilon^3)$ in average. All discarded deterministic moments are bounded by those of $C^3,C^2Z,d(C+Z)(1+\eta^2+Z),d^2(1+\eta^4+Z^2)$ and comparable lower powers multiplied by $d^2$. The estimates for $H$ above and Cauchy give the required order. For example $C^2 Z\le8\epsilon^2 Z+2H^2 Z$.

Use the corrected energy
$$
         W=V+(1/2-2q)C-(1/2+2q)Z .
$$
The extra product term $-2(q'-q)(C'+Z')$ has absolute average $O(\epsilon^3)+o_N(1)$ by (49) and the moment bounds, since $C'\le C+d+d^2e^2$ and $Z'\le 2Z+2(k+d)^2\eta^2$. Adding (51),
$$
     2\Delta l/d+\Delta W
     \ \lesssim_{\rm av}\ 4q C Z- u Z/(kg) +
                 d\{(3/2-2q)q-1/2\}. \tag{52}
$$
When $C\le3\epsilon$, $q'\ge q e^{-d/2}$ from (49), $k,g\le4\epsilon$ and $b\ge d/4$ for small $d$. Thus $u/(kg)\ge c_0 q$ for an absolute $c_0>0$, absorbing $4qC$ for sufficiently small $\epsilon$. On the exceptional rows $C>3\epsilon$ we have $C<3H$, so the positive part has average bounded by $12\overline{HZ}=O(\epsilon^3)+o_N(1)$. The bracket is at most $-7/32$. Finally $W_N\ge-O_A(\log N)$ on the same event. Summing gives, for all sufficiently small fixed $d$ and all sufficiently large $N$ depending on $d,A$,
$$
             \Pr\{l_N> -N d^2/32\}=O_A(N^{-A}). \tag{53}
$$
In particular the odds collapse almost surely. This late upper bound is deliberately weak in the spacing.

For summability compare with the exact static memory $(m^0,C^0)$ on the same record. Both have initial covariance one, $C_t^0=1/(1+t)$ after $t$ observations, and $C_t\ge C_t^0$. The extra covariance injection $C'-k$ and gain increment $u$ have every fixed finite $L^p$ norm decreasing faster than any inverse power at fixed $d$, by (53), Hölder and the Gaussian maxima. The difference $k(C)-k(C^0)$ is $(C-C^0)/[(1+C)(1+C^0)]$. Iterating the resulting contraction gives $\|C_t-C_t^0\|_p=O_d((1+t)^{-2})$ since the static factors telescope and the weighted injections are summable. Subtract the two mean recurrences:
$$
 (m'-m^{0\prime})=(1-k^0)(m-m^0)+(g-k^0)e .
$$
The forcing has norm $O_d(\sqrt{\log(2+t)}/(1+t)^2)$ in $L^2$ by Hölder. Static contraction then gives $\|m_t-m_t^0\|_2=O_d(\log^{3/2}(2+t)/(1+t))$. Its square is the expected excess over the static reader by posterior orthogonality, hence summable.

The bank also has summable expected excess at fixed $d$. The predictive variances of its two conditional filters have a uniform ratio separated from one after a finite age since the alternative variance is at least $1+d$ and the static one tends to one. The conditional Gaussian square-root density affinity is bounded by $[2\sqrt{v_0v_1}/(v_0+v_1)]^{1/2}<1$ uniformly there, independently of the means. By conditional integration the joint affinity decays exponentially, bounding the mean wrong posterior mass under the static law by the same order since $L/(1+L)\le\sqrt L$ for likelihood ratio $L$. Cauchy and the Gaussian maxima bound the squared mean error contribution. This proves the claimed finite cumulative difference and vanishing late-block excess for this fixed pair. It is not a uniform bound in $d$.

### The tangent, the projection and what the next row needs

At one given record let $w$ be the posterior over rates and $m_d,C_d$ the exact conditional Gaussian moments. An affine family in a rate coordinate $t=t(d)$ has conditional mean $a+b t$ and covariance $V=A+B t\succ0$. Write $r_d=m_d-a-b t$. Differentiating the **forward** conditional Gaussian log score gives the interior stationarity equations for $j=0,1$
$$
 \mathbb E_w[t^j V^{-1}r_d]=0,\quad
 \mathbb E_w[t^j V^{-1}(C_d+r_dr_d^T-V)V^{-1}]=0.
$$
Assume the indicated moments and derivatives exist. They depend on the whole posterior. A common covariance makes the mean fit ordinary regression on $1,t$. A Taylor derivative there is replaced by $\operatorname{Cov}_w(m_d,t)/\operatorname{Var}_w(t)$. With affine conditional moments the marginal covariance equals $\mathbb E_w V+b b^T\operatorname{Var}_w(t)$, exactly the proposed extra term. To evolve the joint law one needs the **conditional** covariance in the separate forecasts. Reusing the marginal there as well double counts variation in the answers.

**Two supported rates.** A secant in any coordinate distinguishing the two points fits both conditional means and covariances exactly. At their average coordinate, the average conditional covariance and the secant suffice to reconstruct both endpoint covariances. The two-rate bank is thus exactly one center plus one difference of means and covariances, and the odds. This is a coordinate change with no gain in the total number of stored real entries. It gives zero excess over the bank under identical prior and model. If an affine approximation is made on a broader support, positivity must hold on that support.

**Which coordinate at zero?** At finite age use the process variance $d$, or a smooth chart with finite nonzero derivative there. A derivative with respect to $\log d$ dies as $d\downarrow0$, as does the derivative with respect to $\sqrt d$ at zero for a differentiable finite-record function of $d$. A limiting steady-state gain can instead scale like $\sqrt d$. Differentiating the steady limit first is a different operation. Even in one scalar observation with known zero starting coefficient, $x=1$ and unit noise, both gain and posterior variance are $d/(1+d)$. Their Taylor values at zero miss by $d^2/(1+d)$. Under any nontrivial positive-rate mass, the conditional variance approximation already fails the forward equation at realized $y=0$ on positive rates. A degenerate zero-rate component here is kept exact. Equivalently start with strictly positive variance, obtaining the same strict concavity and avoiding a singular component. In a chart chosen to make this one observation linear, the next one can be nonlinear. For example the next conditional variance is $(2d+d^2)/(1+3d+d^2)$, not affine in $d/(1+d)$.

For the actual positive initial variance one, $C_n(0)=1/(n+1)$ and $C'_n(0)=\sum_{i=1}^n(i/(n+1))^2\sim n/3$ by differentiating the scalar Riccati iteration. For each fixed positive $d$, $C_n(d)\le1$ while its affine extension from zero grows without bound. For known zero initial coefficient the derivative is even simpler. $C_n(0)=0$, $C'_n(0)=n$ and $m'_n(0)=\sum_{i=1}^n i y_i$. At true zero drift the Taylor conditional mean at a fixed alternative $d$ then has second moment $d^2\sum i^2$, while the alternative's own conditional filter uses nonnegative coefficients summing to at most one and has second moment at most one. These are errors of the conditional functions, not a claim that the odds-weighted error must diverge. The odds can suppress a bad conditional read.

**A smaller statistic for a smaller question.** With known zero start the full record covariance is $I+dR$, $R_{ij}=\min(i,j)$. The likelihood slope at zero is
$$
       S_n=\tfrac12\bigg(\sum_{i=1}^n
              (\sum_{j=i}^n y_j)^2-n(n+1)/2\bigg).
$$
Carry the sum $u$ of those suffix sums and their sum of squares $v$. On arrival $y_n$, $v\gets v+2 y_n u+n y_n^2$, $u\gets u+n y_n$, using the old $u$ in the first assignment. Under $d$, $\mathbb E S_n=d\operatorname{tr}(R^2)/2$, and at zero $\operatorname{var} S_n=\operatorname{tr}(R^2)/2=\Theta(n^4)$ by the Gaussian quadratic-form identity. Thus the unbiased scalar slope estimate $2S_n/\operatorname{tr}(R^2)$ has endpoint standard error $\Theta(n^{-2})$. Two totals plus age suffice, without storing a conditional mean curve. Here $u=m'_n(0)$, so one total is algebraically the derivative response. The other is the accumulated likelihood evidence. This is local inference, not a uniformly accurate bank.

**Exact failure with two answers.** Keep the known zero start. Two records $(-2,1)$ and $(2,-1)$ have identical likelihood at **every** rate by sign symmetry, hence identical exact odds. They agree on $m_2(0)=m'_2(0)=0$ and every conditional covariance and its derivative. But
$$
 m_2(d)=\frac{d[y_1+(2+d)y_2]}{1+3d+d^2}
           =\pm\frac{d^2}{1+3d+d^2}.
$$
With prior support $\{0,d\}$, $d>0$, the bank mean is already different. The literal Taylor state at zero loses even its sign. Supplying the exact marginal mean as an extra signal would solve this two-rate example, since it then supplies the missing secant. It does not solve the general problem.

**Smallest sufficient number of smoothly readable answers in a scalar family.** Still take the known zero start and fixed $x=1$. Include zero as a reference atom, plus $j$ distinct positive rates, all having positive prior mass. At a fixed age $n\ge j$, conditional covariances are deterministic functions of age and rate. In addition to the exact current log odds, $j$ mean coordinates suffice for exact next odds and predictions, and at least $j$ further real coordinates are necessary for a differentiable encoder and differentiable read near the zero record. This is a regular local dimension bound, not a bit bound on arbitrary encodings of real numbers.

To prove it let $D$ difference consecutive values with the first unchanged. In the differenced observations the covariance is $S+dI$, $S=DD^T$. The exact conditional mean is
$$
 m_n(d)=y_n-e_n^T(I+dR)^{-1}y
      =e_n^T[S^{-1}-(S+dI)^{-1}]Dy .
$$
The first equality uses the correlation of the last observation noise with the record, and the second uses $D e_n=e_n$. The symmetric tridiagonal $S$ has simple positive eigenvalues and every eigenvector has nonzero last component. Indeed the three-term recursion fixes the whole eigenvector from that component. Thus in an invertible basis of the observations the linear mean rows have entries proportional to $d/(\lambda_i+d)$ with nonzero column factors. These rows have rank $j$. A linear combination vanishing at $j$ distinct $\lambda_i$ has, after clearing denominators, a polynomial of degree at most $j-1$ with $j$ roots. Evaluating the zero polynomial at the negative rates kills each coefficient.

Every current log odds coordinate is even in $y$ and has derivative zero at $y=0$. Exact **next** odds for arbitrary next observation determine all $j$ means, because slopes of the next log odds in that observation are $m_n(d)/s_d$ against the zero-rate reference with known mean zero. Equivalently difference the same log-odds functions at two scalar arguments as an algebraic identity for sufficiency. Since the forecast variances $s_d$ are known, the derivative of this output in the record has rank $j$. The chain rule therefore requires at least $j$ coordinates beyond the current odds. This also excludes a rate center chosen smoothly from the odds as a way around the bound. A continuum of rates contains arbitrarily many such independent reads as age grows. The lower bound is for exact reproduction of the conditional odds update, not for low excess pay.

There is an explicit ambiguity even with the true marginal moments appended. Take $n=j=3$ and the derivative at zero. The plane $\sum i y_i=0$ contains a unit circle. On it the exact posterior mean averaged over rates is a continuous odd function, so it vanishes somewhere by the intermediate value theorem. At the two opposite records the exact odds, marginal variance, marginal mean, zero-rate tangent, and the deterministic conditional covariances all agree. Some positive-rate mean differs by the rank result. Hence the next log-odds functions differ. This prices the proposed statistic's sufficiency without asserting that its realized average loss must be large.

**What must be kept in general.** It is enough to retain the dependence of the **used conditional predictions** on the uncertain quantity, in any equivalent coordinates. For exact ongoing odds this can cost a mean per rate even when the current marginal prediction is a scalar. For the zero-rate slope two totals suffice. For approximate square-loss adaptation the scalar pass (8)–(12) uses two local traces and a few balances at the reader's own scale instead of exact odds. A statement that every useful memory must store a full conditional curve is therefore false. A statement that a single marginal mean and covariance plus odds always preserve the evidence is false too.

[SharedRate.lean](SharedRate.lean) checks the squared-error change, the normalized energy inequality (50), the polynomial cancellation and strict sign in (52), the static contraction identity, the one-row Taylor discrepancy, the two-answer ambiguity formula, the suffix update and the return crossing, frequency and pay arithmetic. The probability, asymptotic, rank, stationarity and empirical-course arguments are by hand. The script uses drift before the first observation in the candidate filters and adds the generated drift after that observation, consistent at the static endpoint addressed here. No learning run.

## After 363. Rivals before calculation

* The count tracks a posterior redraw responsibility, not necessarily a switch or an honest expectation. Equal conditional densities should freeze every initial proportion exactly. In the correct binary row mixture I expect the relevant information to be a separation multiplied by the inverse age. Infinite ordinary evidence may therefore still leave the wrong counts. In 362 I suspect another missing derivative, because even the forecast conditional on the current rate changes with the switch chance through previous blends.
* For a single merge on the real record my rival to “wait until forecasts tell them apart” is that both near-equality and immediate separation can be cheap, depending on what survives the merge and who bears the error. I will distinguish the price of erasing an observed context, the price of replacing two unresolved latent versions with one law, and the actual ability of a small Gaussian recurrence to realize that law. I expect an exact cumulative loss on shared observations via conditional variance or relative entropy, and a different condition for reusing one covariance background. No universal ranking without a later row law should be possible.
* Splitting the two aliased landings should remove the entire $T/12$ loss on the specific three-place body. I expect one-step pay error alone to fail as a general split criterion, even with all the comparisons tried. I will check a delayed version where the lumped immediate rewards coincide and the same deficit survives, and whether predicting pay at all delays would suffice for controlled comparisons.

**Sharper rival for an unresolved pair.** Model the merge as erasing only the dependence between a version label and its conditional facts while keeping both marginals. For the same later physical row law I expect the entire observable discrepancy to be a mixed difference, proportional to both the difference of the old conditional states and the difference in how the rate or age uses those states. The observable loss can be arbitrarily smaller than the immediate discarded dependence. I will check a sharp small example, then derive a small-matrix price on actual linear rows with a common covariance.

**Rival for consistency of counting.** The weight a correctly specified binary responsibility puts on correcting the prior error should be the fraction of the Bernoulli variance explained by the row. I expect an exact scalar recursion with a martingale remainder and a separate predictable bias in the misspecified case. For the candidate law over many labels, a KL potential from true proportions should give a similar test under bounded likelihood ratios.

**Rival for a paid geometry.** If a later row reveals something about a previously unresolved rate, merging to the marginal mean should lose according to how much the rate posterior *moves*, times the sensitivity of the later read to the old mean difference. If instead the label had been known and erased, the remaining posterior variance should replace the variance of that movement. Their sum should be the entire between-version spread at a fixed read. I will derive the analogue when the two versions transport the contrast differently, with the extra error when the merge changes its own evidence. For linear factual filters, differing ages should permit cheap sharing exactly when the required covariance differences project to few independent directions.

### What counting one's own responsibilities learns

First identify the event being counted. In `change_law_v2.py`, $h$ is the probability of **redrawing from the uniform law**, including the old rate. The probability of a different rate is $h(1-1/G)$ when there are $G$ distinct candidates. The reported count includes the initial half. It is not the number of physical changes. In the code $w_j$ denotes the old rate mass, $p_j=(1-h)w_j+h/G$, $a_j=(h/G)/p_j$ and $f_j$ the **already blended** conditional forecast density for the new rate. With the densities frozen at their current values set
$$
 P=\sum_j w_j f_j,\qquad Q=G^{-1}\sum_j f_j,\qquad M_h=(1-h)P+hQ .
$$
The increment of the count is exactly $\sum_j a_j p_j f_j(Y)/M_h(Y)=hQ(Y)/M_h(Y)$, ignoring numerical floors. This uses the same blended $f_j$ for both origins. In a true switching filter the conditional row law given redraw and new $j$ need not equal that given persistence and new $j$. Even at fixed $j$ those origins bring different facts. Also the fitted $f_j$ depends on $h$ both through the current blending and its own history. The increment minus $h$ equals $h(1-h)$ times the derivative of $\log M_h(Y)$ **holding all $f_j$ and $w_j$ fixed**. It omits $\sum p_j\partial_h f_j$ and the change in $w$ in the full predictive derivative. Equality of $P,Q$ already holds on rows with uniform $w$, even if the individual $f_j$ differ.

For the general binary count let $\alpha_t=1/(N_0+t)$ on row $t\ge1$ with $N_0>0$. Write $r=hQ(Y)/M_h(Y)$, $h'=h+\alpha_t(r-h)$. Endpoints are absorbing if the observation has support. With $0<h<1$ the count stays exactly still on a row iff $P(Y)=Q(Y)$. For all possible rows this means equality on their support. The analogous v1 proportions are $w'_j=w_j[1+\alpha_t(f_j(Y)/M_w(Y)-1)]$. Identical densities preserve the ratio of two positive counts exactly, even if other counts move. Near equality is different. In 362 a small nonzero gap at 3000 rows does not prove that anything stays fixed forever. In particular the Gaussian variances for distinct rates in v1 are generally unequal.

**Exactly specified row mixture.** Suppose the true conditional row law given the record is $M_{h_*}$ for the same predictable $P,Q$ and one constant $h_*$. Put
$$
 I_t=\int (Q-P)^2/M_h,\qquad
 \lambda_t=h(1-h)I_t=\operatorname{Var}_{M_h}(r)/[h(1-h)]\in[0,1].
$$
The last equality follows from $r-h=h(1-h)(Q-P)/M_h$ and the variance bound for a variable in $[0,1]$. Then
$$
  \mathbb E_t(r-h)=\lambda_t(h_*-h),\quad
  e_{t+1}=(1-\alpha_t\lambda_t)e_t+\alpha_t\xi_t,
  \quad e_t=h_t-h_* ,\quad \xi_t=r-\mathbb E_t r . \tag{54}
$$
Here $h_t$ denotes the pre-row count proportion. This follows by integrating the centered responsibility first under $M_h$ (zero), then against $(h_*-h)(Q-P)$. Thus the ordinary expected responsibility under its own mixture **always** equals its prior, even when the row is informative. It is agreement between the body and a different prior's predictive density that creates a correcting drift.

Let $A_n=\prod_{t=1}^n(1-\alpha_t\lambda_t)$. The exact error after $n$ rows is
$$
              e_{n+1}=A_n\left[e_1+\sum_{t\le n}\alpha_t\xi_t/A_t\right].
$$
If $\sum\alpha_t\lambda_t=\infty$ it tends to zero almost surely. Indeed the unweighted-in-$A$ series $\sum\alpha_t\xi_t$ converges almost surely by bounded martingale differences and square-summable steps. For a direct argument the probability of a maximal tail above any fixed tolerance is at most the tail sum of squared coefficients divided by the squared tolerance, by the martingale maximal inequality. Apply summation by parts on each tail with weights $A_n/A_t$ increasing from at least zero to one. The tail is bounded by twice the maximal partial tail, and the finite prefix vanishes. If $\sum\alpha_t\lambda_t<\infty$, $A_\infty>0$ and $1/A_t$ is increasing and bounded on each such path. The series in brackets converges by the same summation-by-parts argument. The error then converges to zero **iff that limiting bracket vanishes**. This is the exact alternative, which allows accidental cancellation. With $P=Q$ throughout, $A_n=1$ and $\xi_t=0$.

For a false conditional model add $\alpha_t b_t$ to (54), where $b_t=\int(r-h)(dP_{\rm true}-dM_{h_*})$. In the divergent case consistency now holds iff $\sum_{t\le n}(A_n/A_t)\alpha_t b_t\to0$ almost surely. In the finite case insert $b_t$ alongside $\xi_t$ and require convergence of the bracket to zero. No universal consistency for the blended v2 approximation follows from (54). If $P,Q$ and the true conditional density given the past are fixed and the candidate density ratios are bounded above and away from zero, the count converges to the unique maximum of the expected log row density relative to a fixed candidate whenever $P,Q$ differ with positive true probability. Indeed for the maximizing $h^\dagger$, the conditional drift of Bernoulli KL from $h^\dagger$ to $h$ is
$-\alpha_t(h^\dagger-h)\,\partial_h\mathbb E\log M_h+O(\alpha_t^2)$.
The nonnegative product vanishes only at the maximizer by strict concavity. The centered increments have summable variances. Nonnegativity of KL forces the sum of the drift costs finite and KL to converge. Divergence of $\sum\alpha_t$ gives a subsequence at the maximizer and hence a zero KL limit. This argument assumes interior birth and also allows an endpoint maximizer.

For many rates under a true conditional mixture $M_{w_*}$ and bounded likelihood ratios, the corresponding KL drift from $w_*$ to $w$ is
$$
 -\alpha_t\int (M_{w_*}-M_w)^2/M_w+O(\alpha_t^2).
$$
Expand the logarithms in the v1 update and sum using the true proportions. The same martingale argument proves convergence of KL and summability of the displayed nonnegative costs with weights $\alpha_t$. If the integral dominates $c_t\|w_*-w\|^2$ with $\sum\alpha_t c_t=\infty$, the whole vector is consistent by a subsequence and KL continuity on the positive support of $w_*$. Linear dependence or an absent rate at birth can defeat this conclusion. These sufficient ratio hypotheses are not assumed for the actual Gaussian runs.

**Sparse and delayed evidence.** If only rows at indices $2^j$ reveal an independent binary switch perfectly and all others have identical candidate rows, $\sum\alpha_t\lambda_t<\infty$ despite infinitely many exact switches revealed. For instance at true zero all revealed switches are absent and the limit is the positive birth value times $\prod_j(1-\alpha_{2^j})$. This is an exogenous example, not a schedule for the reader. An even smaller delay example has independent redraw indicators $B_t$ of chance $h_*$ and a row reporting $Y_t=B_{t-1}$. The exact current responsibility of $B_t$ never changes from its pre-row probability. The whole observed record, however, contains all but the last indicator exactly. Full-history EM recomputes the smoothed responsibilities of **earlier** switches from later evidence. Its next count on this example is the observed total plus one unresolved probability, and its fixed point is the empirical observed fraction. There is no general EM consistency claim here. The bad count loses delayed evidence, even before any approximation of the conditional Gaussians.

**Rival for the missing later-law assumption.** I expect a sharp minimax answer under log loss when the later row channel is unspecified. A later record that discloses both the rate and the facts should attain the discarded joint divergence, while actual rows can transmit just a fraction of it. A pooled Gaussian with a shared isotropic background should minimize that worst-case price by a common root over the spectra of the groups, not independent harmonic projections. I will distinguish its minimax meaning from realized control cost.

**Rival for a small counter.** The delayed-information error of 362 should be repairable with one scalar per current rate when all relevant future rows are conditionally independent of the past given that rate. With hidden drifting coefficients, the scalar count should also need its dependence on the coefficients. I expect the count to be an exact likelihood derivative only with that transport.

**What the missing count carries.** At one fixed interior $h$, let $N_t$ count redraws and $J_t$ be the current rate. In the ordinary finite hidden Markov case with emissions depending only on $J_t$, retain $w_i$ and $c_i=\mathbb E_h[N_{t-1}\mid J_{t-1}=i,Y_{<t}]$. With $T_{ij}=(1-h)1_{i=j}+h/G$, define
$$
 p_j=\sum_i w_i T_{ij},\qquad
 c'_j=\frac{\sum_i w_i T_{ij}c_i+h/G}{p_j}.
$$
The current emission cancels given $j$. After updating $w'_j$ by the row the smoothed total is $\sum_j w'_j c'_j$. The difference from adding just the new responsibility is exactly the change in the conditional expectation of the old count. Differentiate the path probability, whose dependence on the fixed $h$ is $h^{N_t}(1-h)^{t-N_t}$, to obtain the exact score $(\sum w'_j c'_j-th)/(h(1-h))$. This is one scalar per state beyond the filter, at **one** parameter. Changing $h$ and keeping the same counts is not exact refitting. If the latent state includes physical coefficients $\theta$, the same identity generally needs $c_j(\theta)$ or its moments against future likelihoods. A scalar per rate is exact only if the omitted conditional covariance of the old count with every subsequent reweighting vanishes. This is a precise connection between the counter and the memory question.

### A merge is a loss of dependence

Consider one occupied instant of a lived course. Let $i$ be a latent version, with current masses $w_i$ and conditional facts $b_i(dz)$. Include in $z$ the state required for the body to continue. A version may denote a pair of rate and redraw chance or an age. The actual reader does not know which one holds. A merge to $k$ groups keeps the odds and replaces $b_i$ by $q_{c(i)}$ shared within each group. This prices **one** merge, followed by honest conditioning on subsequent observations with a common conditional law given $(i,z)$. Let $K_i(dY\mid z)$ denote the law of the later record of any length, including the actual common feedback convention. Use the same conditional action kernel at every shared prefix so its factors cancel. Do not condition retrospectively on the complete adaptive input sequence. These laws define the accounting comparison only. None is sampled or rolled forward to choose a merge or an act.

Write $P(i,dz)=w_i b_i(dz)$, $Q(i,dz)=w_i q_{c(i)}(dz)$ and use subscripts $Y$ for observable record laws. Under the calibrated joint law $P$, the cumulative extra log loss on that record is **exactly**
$$
 \begin{aligned}
 \mathcal L_Y
 &=\sum_t\mathbb E_P D_{\rm KL}(P(Y_t\mid Y_{<t})\Vert Q(Y_t\mid Y_{<t}))\\
 &=D_{\rm KL}(P_Y\Vert Q_Y)\\
 &=\sum_i w_i D_{\rm KL}(b_i\Vert q_{c(i)})
     -\mathbb E_{P_Y}D_{\rm KL}(P(i,z\mid Y)\Vert Q(i,z\mid Y)).
 \end{aligned}\tag{55}
$$
These are two chain rules for the same joint log ratio. Take finite divergences or use the additive version with the final term on the left. The price is the part of the discarded dependence the **shared future observations actually expose**. A zero price is equivalent to equality of the two observable laws, and equality with the upper bound to equality of the two conditional laws given the record. In particular the upper bound is sharp uniformly in length and is attained when later rows disclose $(i,z)$. This is a minimax upper envelope over all possible later row channels, not a claim that such disclosure occurs in 363.

A pathwise version requires no correctness assumption on the body. The realized log-score difference is $\log(P_Y/Q_Y)$ at the lived record. Under a different law $R$ its expectation is $D(R_Y\Vert Q_Y)-D(R_Y\Vert P_Y)$, which can be negative. If the two adaptive forecast programs themselves differ under the same $(i,z)$, their joint chain rule adds the expected KL of the differing conditional row laws to the right of (55). In particular the within-$h$ Gaussian moment projections in 363 are approximations. One cannot repeatedly apply (55) as if either such program were exact and then add the single-merge prices.

For two versions with masses $1-p,p$ and the exact pooled $q=(1-p)b_0+p b_1$, expand the observed discrepancy:
$$
             P_Y-Q_Y=p(1-p)(K_1-K_0)(b_1-b_0). \tag{56}
$$
Here $K b$ means integrate the conditional law against $b$. Equality of the conditional facts **or** equality of the later channels given those facts suffices for zero loss. A common later law can reveal every detail of $z$ without making the discarded association observable. Conversely even agreement of the original version forecasts $K_0 b_0=K_1 b_1$ does not suffice. For equal masses let $z=i$ be a bit. One later row reporting $i$ alone gives zero loss from the merge, despite perfect identification of the version. A later row reporting $i$ XOR $z$ is always zero under both original versions but is fair after the merge. Log loss is $\log 2$, the entire discarded dependence. The full mean prediction is zero versus $1/2$, so the excess half squared error is $1/8$. This refutes both rankings by the unmerged forecast separation alone. It also shows why no unique best merge for the actual life follows from present odds or a present spectrum alone. With two independent distinctions the later row can expose either one and leave the other free.

There is a quantitative version. For $P\ll Q$ let $f=dP/dQ-1$. Then
$$
 \mathcal L_Y\le\chi^2(P_Y\Vert Q_Y)
     =\mathbb E_Q[\mathbb E_Q(f\mid Y)^2]
     \le\mathbb E_Q f^2
     =p(1-p)\int (db_1-db_0)^2/dq . \tag{57}
$$
The last equality is for the exact pooled pair. Conditional expectation projects the discrepancy onto the observable rows. The middle term is exactly $p^2(1-p)^2$ times the squared density of the mixed difference (56) in inverse $Q_Y$ weight. Thus the **interaction** of the two differences matters. The first inequality uses $\log x\le x-1$. If all conditional scalar forecasts under $Q$ have centered sub-Gaussian variance proxies $v_t$, then the corresponding sum of squared mean differences divided by $2v_t$, averaged under $P$, is at most $\mathcal L_Y$. Indeed tilt each conditional $Q$ by $\exp(\lambda Y_t)$ and use nonnegativity of KL to the tilt for all $\lambda$. For a Gaussian mixture, the maximum conditional component variance plus a quarter of the squared range of component means suffices. A bound on unnormalized squared errors requires control of those proxies. For unbounded projection inputs one cannot silently take a single constant.

### The price in later squared forecasts on shared rows

Here is a more direct bill for the quantity in 363. Write $i=0,1$ for unresolved versions with current masses $1-p,p$. On a later prefix let $q$ be the weight that the separated reader now assigns to version 1. First suppose the evidence updating this weight is preserved, and the required later answer under version $i$ is $a_t+R_t m_i$, with a common linear response to the old mean. The pooled memory retained $\bar m=(1-p)m_0+p m_1$. Put $\delta=m_1-m_0$. Then the squared difference of the two final reads is **exactly**
$$
             (q-p)^2\|R_t\delta\|^2 . \tag{58}
$$
This is twice the excess half square loss in conditional expectation when the separated read is the true conditional mean of the scored quantity. Otherwise add the cross term between its forecast error and the read difference. The identity itself is pathwise, with no requirement that the later inputs be independent.

For calibrated odds, let $P_i$ be the laws of the shared prefix under the two labels, $M=(1-p)P_0+pP_1$. With a fixed response the exposure multiplier is
$$
  \mathbb E(q-p)^2
    =p^2(1-p)^2\int(dP_1-dP_0)^2/dM
    =p(1-p)-\mathbb E[q(1-q)] . \tag{59}
$$
If the label was previously known and erased, and later inferred again, the loss relative to still knowing it instead uses $\mathbb E[q(1-q)]$. The two bills go in opposite directions. The unresolved reader never knew the label. It lost the ability to apply **new** odds to **old** answers. When $R_t$ depends on the prefix use the expectation of the product in (58). A late disclosure can be harmless if the old answer has already been overwritten. When both readers can infer the same combination from the new observation, response and evidence effects can cancel. In particular one cannot assume (58) for ordinary Bayesian updating after removing a dependence. Equation (56) shows the problem.

**An exact correction for the changed evidence and write.** Let $x_i,\tilde x_i$ be the version reads in the separated and merged programs and let $\tilde q$ be the merged program's current odds as a probability. Isolate the effect of the original mean difference by writing
$$
       x_0-\tilde x_0=-p R_0\delta+u_0,\qquad
       x_1-\tilde x_1=(1-p) R_1\delta+u_1 .
$$
Here $R_i$ may transport the means differently. The final difference is
$$
 \begin{aligned}
 E_t&=D_t+O_t+U_t,\\
 D_t&=\big[(q-p)((1-p)R_1+pR_0)+p(1-p)(R_1-R_0)\big]\delta,\\
 O_t&=(q-\tilde q)(\tilde x_1-\tilde x_0),\qquad
 U_t=(1-q)u_0+q u_1,\\
 \|E_t\|^2&\le 3(\|D_t\|^2+\|O_t\|^2+\|U_t\|^2).
 \end{aligned}\tag{60}
$$
Sum on the actual rows. This is an equality before the last bound, so keeping cross terms can matter. $D_t$ includes an effect even with unmoved odds when two ages transfer the old answers differently. For odds updated by two versions' own sequential likelihoods, $|q-\tilde q|$ is at most one quarter the absolute accumulated difference of the two programs' log likelihood **contrasts**, by the logistic derivative (include initial log odds differences if any). For a linear mean update $m'=m+K(y-x^Tm)$,
$$
          m'-\tilde m'=(I-Kx^T)(m-\tilde m)
                           +(K-\tilde K)(y-x^T\tilde m).
$$
So $R_i$ transports by the lived factors $I-Kx^T$, followed by the requested read. $u_i$ is the sum of transported gain differences times the corresponding misses. Mixing origins in 363 adds the corresponding difference of blending weights times origin reads. These are accounting identities. If only the merged output survives, the counterterms are not generally recoverable from it. In particular a slope through the old mean alone can omit most of the loss.

**A finite budget for how much old evidence can matter.** For a common linear filter with prior covariance $C\succ0$, measurement variance $r>0$, $s=r+x^TCx$, $K=Cx/s$ and $C^+=C-Cxx^TC/s$, transport a difference $z$ to $z^+=(I-Kx^T)z$. Since $z^+=C^+ C^{-1}z$, on each actual input,
$$
   \frac{(x^T z)^2}{s}+(z^+)^T(C^+)^{-1}z^+=z^T C^{-1}z . \tag{61}
$$
Adding process covariance after the observation only decreases the second energy. With no other change of gain this telescopes, for arbitrary predictable rows and any length. Equivalently if $R_t=x_t^T\prod_{j<t}(I-K_j x_j^T)$ with the latest factor on the left, $\sum_t R_t^TR_t/s_t\preceq C_0^{-1}$. Thus (58) with those reads costs at most $\sup_t(q_t-p)^2\delta^TC_0^{-1}\delta$ in summed variance-normalized squares. For static facts there is equality in the energy accounting including the terminal unspent energy. More sharply, writing $G=\sum x_t x_t^T/r_t$, the response Gram for static facts is $C_0^{-1}-C_0^{-1}(C_0^{-1}+G)^{-1}C_0^{-1}$. It is the observed overlap of later rows with the old contrast, not its raw norm. For a covariance projection outside the common recursion include the energy jump it induces. Without common gains use (60).

The script scores the full vector before the independent standard Gaussian input arrives. Its expected square difference equals that of the new scalar mean forecast since $\mathbb E[xx^T]=I$ and the two pre-row means are predictable. Replacing $1/s_t$ in (61) by one still requires bounds. For example with $C_t\preceq L I$ and $r_t\le r_{\max}$, Gaussian fourth moments and Cauchy give
$\mathbb E_t[(x^Tz)^2/s_t]\ge\|z\|^2/(r_{\max}+(M+2)L)$
in dimension $M$, by using $\mathbb E[(x^Tz)^2\|x\|^2]=(M+2)\|z\|^2$. This condition is sufficient, not assumed of the wandering version covariances.

### Which versions share a background

For a known conditional law, the true log-score criterion is (55), or the squared criterion is the expected sum of the exact squares in (60) when calibrated. There is a closed form for a useful special case and a sharp robust answer without a specified later channel.

**Low-dimensional answers over versions.** Suppose odds and common later responses are preserved as in (58), for many versions. Let $M$ have the means as columns, $w$ the present weights and $q_t$ their later vectors. Store $Mw$ in full. A rank-$r$ contrast representation $N$ is read as $Mw+N(q_t-w)$. Keep the later record law and response matrices fixed across competing representations. The exact summed excess squared difference is
$$
      \sum_t\mathbb E\|R_t(M-N)(q_t-w)\|^2 . \tag{62}
$$
If the quadratic form separates into a feature Gram $G$ and an odds Gram $H$ (for example $R_t^T R_t=c_t G$ with $H=\sum\mathbb E c_t(q_t-w)(q_t-w)^T$), the loss equals $\|G^{1/2}(M-N)H^{1/2}\|_F^2$. The least rank-$r$ loss is the sum of the discarded squared singular values of $G^{1/2} M H^{1/2}$. Indeed for a fixed output space project all columns, then keep the $r$ largest eigenvalues of the column Gram on the output space. Lift the resulting matrix back by inverses on the two ranges. The least rank for zero loss is exactly the rank of this weighted matrix. Storage is one whole mean plus $r$ physical vectors and $r$ coefficients per version. Age or redraw chance can differ while the required correction has rank one. If the form does not separate the objective remains (62), with no general justification for this singular-value rule. If the weights or gains also change, (60) states what must be added. This is a criterion dependent on the later distribution, or a retrospective accounting identity on lived rows, not an assertion that the future Gram is known at the write.

**Worst case over later disclosures.** For fixed groups the least upper envelope (55) over arbitrary $q_c$ is attained by $b_c=\sum_{i\in c} w_i b_i/w_c$, where $w_c=\sum_{i\in c}w_i$. Inserting $b_c$ into the log ratio separates the sum into $\sum_i w_i D(b_i\Vert b_{c(i)})+\sum_c w_c D(b_c\Vert q_c)$. For just two versions the irreducible first term is the weighted Jensen–Shannon divergence, at most the entropy of the two weights. For a budget of $k$ groups this specifies the partition objective exactly. With full Gaussian copies, finite component entropies and nonsingular covariances, let $m_c,V_c$ denote the mean and total covariance in each group, including the differences of means as in (43). The part depending on the grouping after minimizing over unrestricted Gaussian copies is $\tfrac12\sum_c w_c\log\det V_c$ up to a common constant. Thus the least worst-case charge for **one pair merge** is ordered by
$$
 (w_i+w_j)\log\det V_{ij}-w_i\log\det V_i-w_j\log\det V_j .
$$
Greedy repetition need not solve the whole partition problem. This direction of comparison is exact in worst-case later log loss because complete disclosure is a single channel attaining the upper bound for every candidate. It need not agree with the optimum for the actual body.

**One common covariance background and few slots.** For each of $k$ groups allow $r_c<M$ positive precision slots with their own axes and one common background variance $b>0$. Sort the $M$ eigenvalues $v_{cj}$ of $V_c$ in increasing order. For fixed $b$ the first $r_c$ fitted variances are $\min(v_{cj},b)$, the rest $b$. This follows by the orientation argument of (41)–(43). With $m_c$ kept whole, twice the group cost up to constants is the weighted sum of $\log u+v_{cj}/u$ at these fitted variances $u$. Differentiating gives a unique common background:
$$
 \sum_c w_c\left[\sum_{j>r_c}(b-v_{cj})+
            \sum_{j\le r_c}\min(0,b-v_{cj})\right]=0 . \tag{63}
$$
The left side is continuous strictly increasing from negative to positive, and equals $b^2$ times the derivative. With a **total** slot budget, at any fixed $b$ each available direction with $v<b$ saves $w_c(\log(b/v)+v/b-1)$ in twice the score. Keep the largest savings. One must still optimize the common $b$, since the ordering can change. The best per-group cost is not a sum of independent harmonic drops. If the axes must also be common, (63) is a lower bound on the optimal cost after optimizing independent orientations. It is attained when the selected eigenspaces fit in the allowed common span with the appropriate within-span representation. No search over possible worlds enters these formulas.

**Rival for an actual size lower bound.** A last-reset age can give a triangular array of independent mean responses, one full vector per age, even with exactly isotropic conditional covariances. A geometric prior over those ages at several distinct hazards should preserve the rank by an invertible change of basis. I will check the derivative at the zero record, so that supplied likelihood odds and covariance entries cannot hide linear responses.

**Rival for the pay calculation.** Inserting one zero-paid place on each landing path should preserve the aliasing failure with adjusted rewards, because the continuation difference then comes entirely from *where* the two zero-paid rows go. I predict a positive loss even with a perfect immediate reward model. For a stronger break I will check two places identical under the present way at every delay but different under a supported control change.

### When one vector per age or hazard is necessary

Take $L$ exogenously supplied observation blocks of dimension $M$. Each block reports the current vector plus independent unit Gaussian noise in each coordinate. A hidden last reset left the current vector in force for the last $j$ blocks, $1\le j\le L$. At reset the vector was drawn independently with law $N(0,I)$. The pre-reset observations can for instance come from one independent earlier vector of the same law. With no reset in the visible record put $j=L$. This is a body for an existence bound. No part of the learner chooses the observations.

At the end let $y_1,\ldots,y_L$ be the actual records in **newest first** order. Conditional on $j$,
$$
             m_j=\frac{y_1+\cdots+y_j}{1+j},\qquad C_j=I/(1+j).
$$
These $L$ means have an invertible triangular map from the $L$ observations in every coordinate. Each conditional covariance needs only one coefficient, but two different isotropic covariances cannot both be represented by a common scalar background plus fewer than $M$ correction directions per version. At least one background difference is a full-rank scalar matrix. Separate background scalars remove this limitation, leaving the mean problem.

The same example works with $L$ distinct hazard values $h_i\in(0,1)$ instead of revealing $j$. Use prior age probabilities $h_i(1-h_i)^{j-1}$ for $j<L$ and $(1-h_i)^{L-1}$ for $j=L$. The pre-reset observation law conditional on $j$ is independent of $i$. This is a single hidden last-reset model, not an assertion about the full repeated Gaussian switching filter in 363. These probability columns are $z^{j-1}-z^j$ and $z^{L-1}$ evaluated at $z_i=1-h_i$. They form a basis of polynomials through degree $L-1$, so the probability matrix is invertible. At any record, multiplying its columns by the strictly positive age likelihoods and normalizing rows preserves rank. In particular the derivative at the zero record of the array of hazard-conditional means is that matrix at zero times the earlier triangular derivative, of rank $LM$. The posterior odds, conditional covariance matrices and all differentiable even summaries have zero derivative there by sign symmetry.

Suppose the body may next show the age (respectively hazard) and ask a common coordinate forecast of the current vector, with each coordinate possible. This is ordinary subsequent evidence, not a chosen probe. To preserve all these conditional predictions with a differentiable encoder and differentiable reads near the zero record therefore needs at least $LM$ real coordinates beyond the supplied even summaries, by the chain rule. Keeping the $L$ means suffices for these outputs given the age weights. The original $LM$ observations also suffice. Count all record-dependent inputs still available at disclosure as memory. A free surviving raw block can reduce the additional requirement by $M$. The bound is about exact smooth reads on this family, not finite-bit approximation or all actual rate mixtures. With a single hidden bit and two versions the XOR example already shows complete loss of a useful contrast. With many versions small effective rank in (62) is an additional property to measure, not a consequence of all versions having seen the same rows.

### Does splitting when pay forecasts disagree remove the acting loss?

**On the actual three-place body, yes under the other premises.** With two landing coefficients the indicator equations give $h_1=2s-\rho$ and $h_2=-\rho$. The decision equation with the cumulative mean $P_n$ gives $\rho=sP_n/(5/4+P_n)+o(1)$. These are direct count identities up to the same frequency errors as in 361. The B minus A comparison is $(h_1-s)/2=(s-\rho)/2$ because only the probability of landing 1 changes at the expense of returning to 0. Its sign is strictly that of $s$ with a uniform margin for $P_n\in[1/4,3/4]$. Both landings are supplied at positive rate, so eventual consistent reads choose the better act. For $s=-1$ the entire limiting deficit $1/12$ disappears. The split is visible in immediate pay at the two landings. The size of the old deficit is an occupation effect of the wrong comparison, not equal to a squared prediction error.

**Immediate pay need not demand the right split.** Retain the choice probabilities and sign, but each landing now pays zero, moves to a distinct final place, and only the final place pays $5s/2$ on path 1 and zero on path 2 before returning to 0. Pool the two zero-paid landings, retain the two final places separately. The immediate conditional paid means everywhere are represented exactly, even for both controls. With $P$ the running mean of the chosen probabilities and $t=P+1/4$, the accumulating equations at complete returns give, up to vanishing errors,
$$
 \rho=-sP+t h,\qquad h=(5s/2)P/t-2\rho,\qquad
 \rho=\frac{(3s/2)P}{1+2t}.
$$
Here the final-place values are $5s/2-\rho$ and $-\rho$. For $s=-1$ the sign of $h-s=(\rho-s/4)/t$ changes from positive to negative at $P=3/8$. The same monotone-attraction argument as for 361 gives B frequency $1/4$ and average pay $-1/4$. The best constant choice A earns $-3/16$. The loss is $1/16$ per turn despite exact immediate forecasts. Keeping the two zero-paid landing states separate restores the correct sign. Their next **paid** outcomes differ a turn later.

**Even all future pay under one fixed way can omit a useful distinction.** In independent cycles a fair place label is observed. Under the present way the same control pays zero in either place and immediately renews. A second control pays $+1$ at one place and $-1$ at the other and also renews. The complete future pay laws under the present way agree. A merged reader earns at most zero and a reader retaining the bit can earn $1/2$ per cycle. The control relation may be given or identified from earlier recorded occurrences. Without it this example also has an identification problem. Controlled comparisons are what matter. With known correct conditional laws, retaining the immediate pay and the conditional successor action on the **necessary continuation contrasts** as in (32) suffices for evaluation. Preserving every conditional future paid law under every admissible continuation is stronger and also suffices. Differences of uncontrolled forecast loss and differences of control worth need not rank distinctions alike. For example an act-independent paid nuisance with no influence on later opportunities can carry arbitrarily large forecast variation and no comparison at all.

[VersionMerge.lean](VersionMerge.lean) proves the finite conditional square decomposition and inequality behind (57), the interaction identity, exposed versus residual variance, transported comparison and its three-term bound, the scalar energy identity and telescoping bound, and the pointwise count algebra for (54). The measure, martingale, matrix, derivative rank and empirical-policy arguments are by hand. No new learning run.

**Sharper rival for 363 itself.** When the only role of a fixed hazard label is to govern future independent redraw flags, the initial facts and the future flags are conditionally independent given the hazard. I predict the same explained fraction $\lambda$ as in (54) appears **twice**, as an exact product in the squared discrepancy between the linked and unlinked laws. This should give a direct bound scaling with the separation of hazards over the remaining record and a finite count statistic even when the flags are hidden. I will check whether it prices the script's internal merges, or only an honest one-time collapse across hazards.

### The same separation factor twice for two hazards

There is a tighter answer for a merge **across redraw chances**. Let $H$ be a binary label selecting $h_0,h_1$ with masses $1-p,p$. Let $Z$ include the current rate, latent facts and any other pre-merge information needed by the body. Conditional on $H$ the later redraw flags $V$ are independent of $Z$. Assume the observable record is obtained from $(Z,V)$ through the same conditional law for both hazards. This holds if the only subsequent role of the hazard is the probability of each redraw. The uniform new rates can be included in the common channel. Use the same history-based feedback law in both likelihoods. Here erase only the association between $H$ and $Z$, preserving their exact marginals.

Let $b$ and $v$ denote the marginal laws of $Z$ and $V$, and $q_X=\Pr(H=1\mid X)$ for either variable under the unmerged law. After the merge $(Z,V)$ has law $b\otimes v$. Before the merge its density relative to that product is
$$
  1+\frac{(q_Z-p)(q_V-p)}{p(1-p)} .
$$
Indeed the density is $q_Z q_V/p+(1-q_Z)(1-q_V)/(1-p)$. Squaring the difference from one and integrating with respect to the product gives the exact factorization
$$
 \boxed{\quad
 D(P_Y\Vert Q_Y)\le I_P(Z;V)\le
     \log(1+\lambda_Z\lambda_V)\le\lambda_Z\lambda_V,\qquad
 \chi^2(P_{Z,V}\Vert b\otimes v)=\lambda_Z\lambda_V,\quad
 \lambda_X=\frac{\mathbb E(q_X-p)^2}{p(1-p)} .
 \quad}\tag{64}
$$
The first inequality is conditional projection as in (55), the second Jensen applied to the log density under $P$. The $\lambda$ here is precisely the fraction in (54). This is the cumulative log-price bound for all subsequent observations through the stated length, not a cost to charge again each turn. The short side can be almost uninformative even when the long side identifies the label perfectly.

For $n$ subsequent independent flags the sufficient statistic for $H$ is their total count. If $h_0=0$ and $a=(1-h_1)^n$, then $\lambda_V=(1-p)(1-a)/(1-p+p a)$ by separating zero from positive counts. Generally $\lambda_V\le\operatorname{TV}(v_1,v_0)\le1-(1-|h_1-h_0|)^n$. For the first bound split the integral of $(v_1-v_0)^2/v$ on the two signs and use $v\ge p v_1,(1-p)v_0$ respectively. For the second bound the overlap of product laws is at least the product of one-flag overlaps. For $0<h_0<1$ also
$$
 \lambda_V\le p\left[\left(1+\frac{(h_1-h_0)^2}{h_0(1-h_0)}\right)^n-1\right]
$$
by replacing the mixed denominator by $(1-p)v_0$ and multiplying second likelihood-ratio moments. With many hazards replace the product by $\sum_{ij}w_iw_j A_{ij}B_{ij}$, where $A$ is the Gram of the centered density ratios $db_i/db-1$ in $L^2(b)$ and $B$ is the analogous Gram for the flag counts. This follows by expanding the square of $\sum_i w_i(db_i/db-1)(dv_i/dv-1)$. No observations are generated for these bounds. The length $n$ is a comparison length, not a clock set in the memory.

Equation (64) gives no automatic guarantee for the repeated moment-matching implementation of 363. In particular it retains the exact marginal of $Z$, which may itself be too large. It does quantify what preserving dependence is worth beyond preserving that marginal. If the marginal also changes, a new discrepancy must be paid. The two hazard simplification cannot be assumed for arbitrary ages affecting future rows in other ways.

The `hazard_density` and `hazard_product` lemmas in [VersionMerge.lean](VersionMerge.lean) check the binary density identity and the exact finite product of the two separation factors in (64). The log-loss contraction, count sufficiency and upper bounds on flag separation are by hand.

## After 365. Rivals before calculation

* I expect logarithmic cost per actual redraw under full Bayes with a prior having mass near the endpoints. I expect it to fail even for arbitrarily low positive birth in the carried count. A redraw can invisibly return to the same observational class. Even with exact conditional states, the count then sees only a fraction of the evidence against itself. I will price that fraction and distinguish log loss from squared error.
* Equal conditional laws of pay and next kept content for **all** acts should be closed under coarsening by a fixed writer, provided the claim is about every history represented by a cell. Agreement merely under the acts tried or in pooled rows should fail. I predict an average-pay bound with successor differences multiplied by the span of one bias, plus a term for the motion of the test itself. I will test exact and approximate iteration separately, distinguishing a realized-record claim from one about another course.
* I expect a log score with pay included to pick a useless high-entropy distinction over a low-entropy one that changes the best act. I will try for the smallest strict example where even the **only** forecast answer is pay and every action has support. The weight supplied by a record should be the conditional continuation contrast times occupied flow. Whether that also suffices for a policy which acts differently is the main question.

**Sharper rival for one record.** A merge to its occupied conditional mean has zero signed error on those very rows, even when it costs pay. I predict the exact transfer price is a covariance between the conditional residual of pay plus next bias and the *within-cell* change in occupied flow toward a better way. This should allow a sharper bound than a uniform coverage ratio and a martingale estimate on a single record. Across nested coarsenings I expect orthogonal increments for one common final bias, while moving successor labels should destroy an identity that uses each old critic separately.

**Rival for the smallest log-score break.** Three fresh types and two deterministic choices with two memory cells may suffice. If the same action wins on two types with very different paid magnitudes, log loss may prefer to separate one of them, leaving two close types needing opposite acts in the same cell. I will test this even with binary pay, equal positive action coverage and no nuisance observation.

**Rival for a long-lived consequence.** With two decision types and one rewarding place, let success and return both be rare. I expect all act-conditional one-row discrepancies to vanish with their frequency, but a constant average-pay gap even with full support. This should locate a necessary sensitivity multiplier beyond any choice of KL versus square. For the birth question I will use a redraw among equally likely labels with several observational duplicates, then compare to exact integration of the redraw probability.

### Low birth is not a logarithmic guarantee for 365

Let the current label be redrawn uniformly with probability $h$ as in 365, and otherwise persist. Of $G$ labels, a fraction $1-\alpha$ always emit zero and the rest emit one, with $0<\alpha<1$. Start in the zero class and take a true constant zero-class label. This is a finite exact emission model, without any Gaussian approximation. A redraw can return invisibly to the zero class. The total count among the still possible labels stays common by symmetry (take the starting label uniform in its class). A redraw on the next row has posterior responsibility on the zero record
$$
               u(h)=\frac{(1-\alpha)h}{1-\alpha h}.
$$
There is no later indication of which earlier redraws stayed in this class. In particular transporting the count among the indistinguishable surviving labels does not change the increment. With one initial count weight, $h_1=h_0\in(0,1)$ in the script's birth notation, the successive estimates satisfy
$$
 h_{t+1}=h_t\left(1-\frac{\alpha(1-h_t)}{(t+1)(1-\alpha h_t)}\right),
 \qquad h_t\sim c(h_0,\alpha)t^{-\alpha},\quad 0<c<\infty . \tag{65}
$$
Indeed the factor multiplying $1/(t+1)$ lies between its positive value at birth and $\alpha$. The product first gives a polynomial upper bound, hence $\sum h_t/t<\infty$. Expanding the log product, the difference from $-\alpha\sum_{j<t}1/(j+1)$ converges absolutely, apart from the fixed birth constant. This proves the asymptotic with positive constant.

Forecasting the next emission, the wrong-symbol mass is $\alpha h_t$. Cumulative extra log loss against the constant label is $\Theta(T^{1-\alpha})$. Cumulative half square loss is $\Theta(T^{1-2\alpha})$ for $\alpha<1/2$, logarithmic at equality and bounded for $\alpha>1/2$. Already three labels with two identical suffice for the power in **both** losses. Thus no positive fixed small birth guarantees the conjectured order on this class. This counterexample concerns the carried-count principle, not an estimate of the asymptotic exponent of the eight Gaussian rates in 365. High interior birth also escapes eventually here. With directly reported redraw flags the count instead shrinks as $1/t$ on the same zero-redraw record from every interior birth. Complete nonidentification freezes both high and low birth, as in (54). The observed asymmetry in 365 is not a theorem about all changing bodies.

**Exact Bayes.** There is no unique ignorant prior. With a uniform prior on $h$ the exact posterior on the same zero record after $n$ transitions is proportional to $(1-\alpha h)^n$. The evidence is $[1-(1-\alpha)^{n+1}]/[\alpha(n+1)]$, so the predictive wrong-symbol probability is asymptotic to $1/(n+2)$ by the ratio of successive evidences. The forecast starts with prior mean $1/2$ yet incurs logarithmic log loss and bounded cumulative squared loss here. The count formula $\mathbb E[h\mid Y]=(1+\mathbb E[N\mid Y])/(2+n)$ is exact for this prior and hidden redraw total $N$. It requires smoothing **jointly over $h$ and the flags**. Plugging a new point estimate into the next increment and carrying only the old averages does not do that.

More generally on $n$ opportunities a specified pattern of $S$ redraws has integrated probability
$$
        \int_0^1 h^S(1-h)^{n-S}\,dh
           =\frac{1}{(n+1){n\choose S}} .
$$
This follows by integration by parts. With $G$ uniform labels, a specified initial label and $S$ redraw destinations cost another $G^{-(S+1)}$. The exact predictive product contains the corresponding component. The total excess **log loss** compared with the conditional predictor for that path is at most
$$
        \log(n+1)+\log {n\choose S}+(S+1)\log G . \tag{66}
$$
This holds on the record, including predictable inputs with a common feedback convention. A path of label *changes* can use the pattern with redraws just at those changes, provided the conditional law does not depend separately on silent redraws. The comparator is a rate-path predictor, not one told additional physical shocks or latent values. For bounded scalar answers in $[0,1]$, the corresponding expected sum of squared mean differences under that component is at most half (66) by the conditional TV bound. For Gaussian mixtures one needs variance or tail control as in (57). No automatic unweighted square-loss guarantee follows for unbounded inputs or for repeated projection. Nor is a count of physical jumps in `change_law_v4.py` automatically the cost of a realizable rate path.

A prior bounded away from zero near $h=0$ also gives a cheap constant-label path. In contrast a single fixed positive $h$ charges order $n$ for a specified no-redraw sequence, and $h=0$ excludes every redraw. The uniform mixture is symmetric between endpoints and a particular sparse path still costs only order $(S+1)\log(n+1)$ for fixed $G$. It need not start with a small mean. If the complete observed laws coincide even Bayes cannot identify $h$. The object that (66) requires is sufficient **prior mass on persistent paths**, not a low point estimate. A fixed law with $h$ bounded away from zero can have cheap predictions even with an expensive named path if many other paths have the same output.

### When a memory can test its own next content

Let $X$ be a sufficient fine state, possibly the accessible history together with place and full memory. Include the actual write in the transition. Let $Z=f(X)$ be all the proposed kept information available at choice time, including any place information still observable. In a place merge the disputed cue must actually be erased or its use disallowed. The controlled condition is equality, within each cell and for each admissible act, of the conditional law of
$$
                              (r,Z') . \tag{67}
$$
The act must be available throughout the cell. $Z'$ must be the **actual** successor under the specified writer, with the same interpretation wherever the test is used. The controller must be able to realize this transition from the retained information and the observed row. A map on fine histories need not be implementable by a small writer merely because its conditional law is simple. For expected additive pay, equality of the mean payment and the successor distribution separately suffices.

Under these premises the retained conditional law is well defined no matter how visits to a cell were selected by the previous history. Iterated conditioning gives the same controlled future row laws under a common policy using only $Z$. The fine and retained optimal finite total expected pay also agree, by induction from the constant terminal value since each conditional expectation of a retained function agrees. For average pay a bounded solution of the retained average equation lifts to the same fine equation. If each of several successive coarsenings satisfies the condition on the preceding state, the composition does too. Every earlier retained successor maps to the final one. The same argument permits time-dependent maps if each test uses the correct map at the **next** time and a common law across the histories it joins.

**Where 'tried there' breaks.** Even infinitely many equal observed rows do not authorize an untried comparison. With two equiprobable fresh places and independent renewal every turn, a safe control pays zero at both. Another pays $+1,-1$ respectively. If only safe was tried, (67) on tried controls holds exactly. Any reader forgetting the place earns at most zero and the best fine reader earns $1/2$. If each act has been seen somewhere in the cell but not at both sources, one can instead have zero observed payment at both issued pairs and payment one at both unobserved alternatives. Then the fine optimum earns one and the merged optimum only a half. Positive **pooled** counts do not repair the missing conditional laws. Even full empirical support does not certify equality of true probabilities from finitely many stochastic rows. The issues of missing acts, sampling, and true state sufficiency must remain explicit.

### An empirical closure identity for approximate merges

Fix one real record of $T$ transitions with fine starting state, issued action, pay and fine successor. First take the empirical law $\mu$ giving each row mass $1/T$. For nested deterministic compressions $Z_0=X,Z_1,\ldots,Z_m=Z$, each $Z_j$ a function of $Z_{j-1}$, label the successors correspondingly. All expectations in this paragraph are averages over this very table. Put $Y_j=(r,Z'_j)$ and
$$
 D_j=I_\mu(Z_{j-1};Y_j\mid Z_j,A).
$$
This is the average within-merge KL of forecasts of pay and next content, with the **same actual act** and the pooled empirical law as denominator. Then
$$
 I_\mu(X;Y_m\mid Z,A)
   =\sum_{j=1}^m I_\mu(Z_{j-1};Y_m\mid Z_j,A)
   \le\sum_{j=1}^m D_j. \tag{68}
$$
The first identity telescopes the conditional entropies on one table. The inequality uses that $Y_m$ is a function of $Y_j$. It survives arbitrary data-dependent **nested** grouping on this table. It does not make an empirical KL an unbiased estimate, especially if individual real-valued payments identify entire rows. If the fine state is already a lossy pooling, (68) cannot recover earlier distinctions it was never given.

For pay there is a sharper orthogonal identity. Use any bounded common final bias $h$ on $Z$, and put $Y=r+h(Z')$, $b_j=\mathbb E_\mu[Y\mid Z_j,A]$, $\delta=b_0-b_m$. Then
$$
           \mathbb E_\mu\delta^2
       = \sum_j\mathbb E_\mu(b_{j-1}-b_j)^2
       \le \frac{(R+\operatorname{span}h)^2}{2}\sum_j D_j . \tag{69}
$$
Here $R$ is the width of a known interval bounding all payments, not the observed sample width. Each conditional difference has zero mean given the coarser row, so all cross terms vanish. For the upper bound apply the bounded-mean TV inequality and Pinsker to the final answer on each pair of conditional laws, then (68). One can use a local range or directly the left sum without any KL comparison. A constant added to every payment changes none of the differences.

There is also a way to preserve the identity when rows are discarded in a sequential accumulation. If a linear row statistic has group weight $w$ and conditional sum $s$, joining two groups with values $s_i/w_i$ adds
$$
              \frac{w_1 w_2}{w_1+w_2}
                     (s_1/w_1-s_2/w_2)^2
$$
to the within-group sum of squares. This is exact even with unequal group weights. For a **fixed** scalar answer that is enough when joining completed fine-pair aggregates. It does not suffice if a forgotten child can recur. For two unit-weight children with values $(0,1)$ or $(1,0)$, the pooled sum and merge cost agree. Append payment one to the first child. The resulting unnormalized between-child sums of squares are $1/6$ and $2/3$, respectively. A retained total row variance also includes within-child noise. For $Y=r+h(Z')$ with $h$ still changing, the stored difference must instead act on the vector of pay and successor indicators. Each join adds a rank-one quadratic form on $(1,h)$ and remapping successor labels pushes this form forward. Thus an exact running bill can itself cost a full matrix. Keeping only the squared difference for yesterday's $h$ can give zero on every join and a positive price today. For instance a zero-pay row reaching one of two later cells has equal values under a constant old bias and a unit difference if their new biases differ by one. Retaining the **law** in (67) avoids this dependence on the old read.

Changing the write so that old successor labels split or get new meanings is different. If two rows have the same old label but different new labels, the new conditional law is not the pushforward of the old one. No inequality like (68) follows just by adding the old merge costs. For example two starting places can lead deterministically to two distinct zero-paid successors whose old label was common. All old tested first-row forecasts agree. An updated representation distinguishing those successors makes the same first-row forecasts disjoint. The lost starting distinction cannot be inferred from its aggregate. An online bound then needs the actual transport discrepancies of the changed writer, or row-wise tests using the correct time-dependent maps, as in (26).

### The pay multiplier supplied by the course

Here is the exact accounting link to average pay. Suppose for clarity a finite fine Markov state and finite actions with a fixed conditional law. The algebra also applies to any comparison with an attainable balanced occupation $\nu$ whose controlled laws transfer to these states. For an empirical covered pair $(x,a)$ let $\hat b(x,a)=b_0(x,a)$ from (69), and let
$$
 B(x,a)=\mathbb E[r+h(Z')\mid x,\text{ issue }a],\qquad
 \zeta=B-\hat b .
$$
Choose a scalar $\rho$ and define the covered coarse slack
$$
             g(z,a)=\rho+h(z)-b_m(z,a).
$$
One can use the current recorded read and its rate, regardless of how obtained. In particular $g\ge0$ is an inequality to be checked on the covered table, not a consequence of a projected critic. If the average equation holds there with equality on the executed acts, $\mathbb E_\mu g=0$. Denote by $C$ the covered fine pairs and put $w=\nu/\mu$ there, $\bar w=\mathbb E_\mu[w\mid Z,A]$. Write $\bar r_T$ for the actual average pay. Then
$$
 \begin{aligned}
 \rho_\nu-\bar r_T
   ={}&\mathbb E_\mu g-\sum_C\nu g
      +\mathbb E_\mu[(w-\bar w)\delta]+\sum_C\nu\zeta\\
    &+\sum_{C^c}\nu\,[B-\rho-h(Z)]
      +[h(Z_T)-h(Z_0)]/T .
 \end{aligned}\tag{70}
$$
Indeed the potential cancels on the balanced flow, and the empirical sum of the same differences telescopes to the two endpoints. Subtract the results and use $\mathbb E_\mu[\delta\mid Z,A]=0$. The exact multiplier for a transfer is the change of occupancy **inside** each retained state and action, not the whole flow ratio. A large flow ratio constant on each such class is harmless for this term.

If $g\ge0$ the first line is bounded above by
$$
 \mathbb E_\mu g+
 \sqrt{\mathbb E_\mu(w-\bar w)^2}
    \sqrt{\sum_j\mathbb E_\mu(b_{j-1}-b_j)^2}
        +\sum_C\nu|\zeta| . \tag{71}
$$
Use (69) for its log-score version. With a ratio bound $w\le K$ the first square root is at most $\sqrt K$, since $\mathbb E_\mu w\le1$. A second bound for the signed transfer is $\sum_C\nu|\delta|$ or just $\max_C|\delta|$. These formulas bound average pay by the **summed empirical forecast disagreement**, normalized by the life length, with explicit acting, coverage, sampling and endpoint allowances. If $g$ has either sign retain its negative part under $\nu$. For comparison to the best full reader the occupation is its attained flow. It need not be identifiable on the actual record. If no information on that flow is available use uniform bounds over the covered rows and charge the uncovered mass separately. Zero error for the present way alone cannot bound the latter.

For a concrete sampling allowance assume the fine state space was fixed in advance and each fine controlled row has the same conditional law given the past. Let $N$ be its number of states and $M$ the number of actions. With probability at least $1-\eta$, simultaneously on all pairs of positive count $n_{xa}$,
$$
 |\zeta(x,a)|\le
 (R+N\operatorname{span}h/2)
     \sqrt{\frac{\log(2NM(N+1)T/\eta)}{2 n_{xa}}}.
$$
Apply the bounded martingale inequality to conditional rewards and each fine successor indicator through each fixed visit count, using the stopped exponential inequality if that count may not be reached. Union bound over the counts and coordinates. The simultaneous vector bound permits any retrospective partition of the fixed states and any final $h$ by centering it at midrange. It does not license a learned fine representation that silently changes the conditional laws. If a particular comparison also uses a finite course rather than a balanced flow, keep its endpoint term and its sampling error. If the coarse bias itself is changed along the course, summing row differences acquires the corresponding transport term from (26). All identities with a common final $h$ require that its evaluation on the past labels be well defined.

**Why the weight can grow.** At a decision, a fresh equiprobable place bit is shown. Either of two acts may match it. A match reaches a rewarding place with probability $\epsilon$ and a mismatch never reaches it. A failure gives another independent decision. Decision pay is zero. The rewarding place pays one and returns to a fresh decision with probability $\epsilon$, otherwise stays there. Merge the two decision bits. For each fixed act the two laws of (67) differ in TV by $\epsilon$ and their equal-weight Jensen–Shannon cost tends to zero. Both acts can have full support in the recorded decision rows. The full reader's average is $1/2$ and any reader with the bit erased before the choice gets $1/3$ by balancing entry and exit. Even the best such reader loses $1/6$ for every $\epsilon>0$. The coarse bias difference is $2/(3\epsilon)$ since the rewarding exit rate is $\epsilon$ and its excess payment is $2/3$. This multiplier compensates precisely for the rare transition. No body-independent bound tending to zero with average one-row disagreement alone holds, even with bounded immediate payments.

### Is information about later rows the common price?

For an honestly observed distinction erased before later prediction, the cumulative ideal extra log loss is the conditional mutual information between that distinction and those later rows. For an unresolved rate whose **association** is erased, (55)–(64) give a different observable divergence. Both are conditional log-score comparisons. The observation of pay as one coordinate does not turn either into expected pay. A lower bound on what action comparisons need is different from a distance between forecasts.

**Three fresh types suffice, with binary payment only.** Each row the type is uniform on A, B, C and independent of all past events. The safe act pays a Bernoulli with mean $1/2$. The other act pays a Bernoulli with means $0,3/8,5/8$ in those types. Allow two memory labels after seeing the type and before acting. Take equal coverage of both acts in every type for measuring forecast loss. Future types and later answers at fixed common control laws add no further information about the current type. The next label is independent. There are no high-entropy nuisance observations.

Up to a common positive factor the log forecast cost of a pair merge is its equally weighted Bernoulli Jensen–Shannon divergence on the second act. For B,C it is at most $1/16$ by KL bounded by chi-square against their mean $1/2$. For A,B it is at least $9/128$ by Pinsker against their mean. For A,C it is at least $25/128$. Hence the unique best pair under log loss joins B,C. The best act is tied there and the average pay lost is $(5/8-1/2)/3=1/24$. Joining A,B instead preserves every optimal choice and costs zero pay. This is minimal for a strict ranking of deterministic pair merges with nontrivial choices. Two inputs with one slot force the only merge, and one act has no acting loss. Even squared conditional mean loss ranks B,C as the closest here. A constant rescaling of pay log loss cannot help.

The exact one-decision price in this body is the occupied mean of the best separate conditional means minus the best pooled conditional mean. This is zero whenever one act weakly wins throughout a cell, even if its payment distribution changes substantially. It can be positive with a very small difference across a change of winner. In a controlled course the relevant answer becomes pay plus the **same** next bias. The observed pay sets the units, the signed flow of the record identifies relative bias through (32) when those witnesses exist, and (70) gives the exact dependence on changes of occupancy. The record can supply disagreements and weights for flows it identifies. It cannot in general assign a unique weight for every future way or missing act. Thus a single conditional forecast test can be sufficient for closure with the right coverage, but the right ranking under a fixed budget does not follow from counting bits of lost answers.

**Rival for a local price.** The covariance in (70) should itself split exactly at every nested join. I predict the signed charge of one pair is its usual count factor times the difference in conditional paid answers times the difference in *relative* traffic under the comparison. This would distinguish an unidentified multiplier from an arbitrary knob and specify when even a large difference is free.

**The exact pair price.** Define $w_j=\mathbb E_\mu[w\mid Z_j,A]$ with $w$ on the occupied pairs as in (70). Then
$$
 \mathbb E_\mu[(w-\bar w)\delta]=
   \sum_j \mathbb E_\mu[(w_{j-1}-w_j)(b_{j-1}-b_j)]. \tag{72}
$$
Indeed in each difference of $b$ one can replace $w$ by $w_{j-1}$ by conditioning, and subtract $w_j$ by centering. For a join of two children of positive empirical masses $u,v$ at a given action the summand on that pair is exactly
$$
        \frac{uv}{u+v}\,(w_1-w_2)(b_1-b_2)
$$
where the subscripts here denote the two children. Add across the actions. This prices nested merges with **one fixed final read and one comparison flow**. It is signed, so taking only absolute amounts can discard cancellation. In particular if the reader follows an identified second way on a later part of the record with the same conditional law, its measured within-cell relative visit changes can supply the flow multiplier, subject to sampling and endpoints. Without such a relation, the missing multiplier is part of the problem. Formula (64) also exposes a product of distinctions but squares it in likelihood units. The signed price need not even have the same ordering.

[ControlledClosure.lean](ControlledClosure.lean) checks the redraw recursion, orthogonal sum of squared forecast differences, empirical transfer identity under the balance and centering premises, weighted square bound, two-child variance and signed price, and the rare-transition and three-type arithmetic. The likelihood asymptotics and path bound, chain rule for repeated merges, sampling and occupancy arguments and statistical interpretations are by hand. No new learning run.

## After 367. Rivals before calculation

* I expect two exact splits on one stationary life. Projection of the act score onto what the actor retains should leave a missing choice direction and a trace error for the surviving direction. They should be orthogonal as errors of the whole slope in the likelihood metric. A separate comparison of best available infinitesimal gains should yield a nonnegative actor opportunity, different from the slope norm. I predict the rare-transition example has **only the actor term** at a cell-constant base policy. The two decision labels are drawn afresh, so their relative traffic should never change.
* I expect the product property to hold for predictable fits on a stationary occupation with the correct base score. It should fail on one moving course, even if the frozen-way approximations look good. Same-row fitting can add a separate sampling effect. I will give an observable correction or the smallest first-order example and specify which errors it measures.
* For a universal objective I expect a conditional positive result only at a fixed, supported, cell-measurable base policy. Exact prices of all surviving and missing slopes then use no comparison occupation beyond the record, once the admissible perturbations are specified. At a deterministic boundary or with unequal base acts a derivative may be silent about a real merge cost. I will test the negative three-place cycle and the Bernoulli log-loss break.

**Rival before the worked prices.** The three-type loss should equal the lost slope toward separate choices since the occupation does not depend on the acts. The rare-transition gain should differ from the finite loss by the change of total decision traffic. I expect the 358 cycle, interpreted as a stationary mixed way at its limiting decision frequencies, to have only the trace term, since neither of the pooled places has any choice. I will test both terms together on a two-state model where acts affect the next sign and the current sign modulates the pay of an act.

**Rival for first-order bias.** Even on a stationary body a predictable fitted baseline can correlate with the arrival trace because that trace is a function of the incoming row. I expect an order-$\epsilon$ bias with arbitrarily small baseline error and an exact trace. For an ordinary running mean I expect a smaller order, and I will check the actual coefficient. Separately, a slow change of the policy can change the state distribution at first order even with exact current frozen fits. I will distinguish frozen slope, observed slope and the derivative of the whole adapting course.

### One slope, two distinct prices

The missing flow in (72) **is locally supplied** for a specified supported perturbation of one's own way. I concede this improvement. It does not identify the weight for a distant comparison. There is a further distinction between losing a component of a gradient and losing the opportunity for a better choice.

Assume a finite stationary controlled system, differentiable policy, fixed physical and write kernels given the issued act, common recurrent support with positive stationary mass $d$ on the states in question, and a unique smoothly varying stationary law. Work first with a positive base policy $\pi(a\mid c)$ already shared within each proposed cell $c=c(s)$. This is a restriction on the **base**, not on all possible infinitesimal changes. Write $P$ for the on-policy transition and $K$ for the action-conditional transition, so $K h(s,a)=\mathbb E[h(S')\mid s,a]$. Use $d\pi$ as the row measure. A scalar tangent score $u(s,a)$ has conditional mean zero at every state. A shared parameter direction or a component of a vector gradient is one such score. The arrival trace $z_u=\dot d_u/d$ is centered. Differentiating the stationarity equation yields
$$
       d z_u=(d z_u)P+\sum_{s,a} d_s\pi(a\mid c)u(s,a)K(\cdot\mid s,a).
$$
Equivalently it is the limiting conditional mean of the past score sum on arrival when convergence holds. At finite age the latter differentiates the finite-age distribution. A stationary centered solution of the balance equation suffices even when partial sums oscillate. An actual sum of scores need not have bounded variance. If parameters also change the write or observation law at fixed act, their derivative is another source in this equation.

Let $H$ be the true present-policy bias with gain $\rho$, $A=r-\rho+K H-H(s)$ the true advantage (use conditional mean pay here), and let $h$ be the shared critic. Define $B_h=r-\rho+K h-h(s)$, $x(s)=\mathbb E[B_h\mid s]$, and $A_h=B_h-x(s)$. Let $J$ average state quantities inside cells under $d$, and $\Pi$ average row quantities given cell and act. Because the base acts are shared, $(\Pi u)(c,a)=\mathbb E_d[u(S,a)\mid c]$ is again a centered score and is the orthogonal projection onto shared tangents. The exact slope is
$$
 D(u)=\mathbb E[u A]=\mathbb E[(z_u+u)B_h].
$$
The second identity is 367. The actor confined to cells retains $v=\Pi u$. Suppose its reported slope is $\widehat D(v)=\mathbb E[(\hat z_v+v)B_h]$ with any cell trace and the settled critic satisfying $Jx=0$. Then
$$
 \boxed{ D(u)-\widehat D(v)
 =\underbrace{\mathbb E[(u-v)(A-\Pi A)]}_{\text{missing actor direction}}
 +\underbrace{\mathbb E[(z_v-J z_v)x]}_{\text{error on the shared direction}} .} \tag{73}
$$
To prove this insert $D(v)$. The first term uses orthogonality, the second uses credit balance and the zero conditional mean of $x$. For a pair of masses $d_1,d_2$ both terms have multiplier $d_1d_2/(d_1+d_2)$. The first multiplies it by $\sum_a\pi_a(u_1(a)-u_2(a))(A_1(a)-A_2(a))$. The second multiplies it by $(z_v(1)-z_v(2))(x_1-x_2)$. The trace must be that of the **surviving** direction in this allocation. If instead one uses $z_u$, replace the first $A$ by $A_h$ throughout that term. This follows directly from 367 before inserting $D(v)$. Combining the full trace with the true-advantage actor term would generally double charge a continuation error.

A useful equivalent identity, with only one weight on row differences, is
$$
 D(u)-\widehat D(\Pi u)=
     \mathbb E\big[(u+z_u-\Pi(u+z_u))(B_h-\Pi B_h)\big] .
$$
Indeed $\Pi z_u=Jz_u$ and $Jx=0$. This is the within-cell relative **state-act** flow in (72) differentiated along the supported direction. It is valid using fitted quantities for $B_h$ and the true arrival credit, even without the true bias. It is not the product of two state averages if the act score changes inside a cell. With an unsettled cell fit add $\mathbb E[(Jz_u-\hat z_v)Jx]$ to this version, or $\mathbb E[(Jz_v-\hat z_v)Jx]$ to (73).

**A simultaneous price for all supported slopes.** In the full centered tangent space with norm $\|u\|^2=\mathbb E u^2$ the squared dual norm of the error in (73) is exactly
$$
       \|A-\Pi A\|^2 + \|\Pi(A-A_h)\|^2 . \tag{74}
$$
Indeed $\widehat D(\Pi u)=\langle u,\Pi A_h\rangle$ and the two error vectors are orthogonal. Cauchy is attained along their sum when it is nonzero. This norm is the local curvature of conditional policy KL averaged at the base occupancy, obtained by expanding $\pi(1+t u)$ at $t=0$. A smaller actor tangent family requires projection onto that family. Parameter Euclidean distance has no invariant meaning here. For a single fixed tangent the two signed terms can cancel.

**A separate choice is an opportunity, not just a slope norm.** One can avoid a step-size or a choice of policy coordinates by comparing directional derivatives toward arbitrary probability laws at unit mixture fraction. These are scores $u=b/\pi-1$. The largest available full derivative less the largest shared derivative is
$$
       \mathcal A=\sum_s d_s\max_a A(s,a)
            -\sum_c d_c\max_a(\Pi A)(c,a)\ \ge0 . \tag{75}
$$
This is zero whenever some maximizing act is common in each cell. A gradient component in (74) can still be nonzero. For the best **reported** derivative add the signed difference of the two shared maxima for $\Pi A$ and $\Pi A_h$ to (75). For the true derivative realized by a shared law $b$ attaining the reported maximum, the second price is instead the nonnegative gap
$$
     \sum_c d_c[\max_a \Pi A(c,a)-\sum_a b(a\mid c)\Pi A(c,a)] .
$$
It is bounded above by the cell-weighted oscillation over acts of $\Pi(A-A_h)$, since the reported difference favors $b$. These are comparisons of infinitesimal opportunities at one base, not an update prescription. If the starting policy already uses different acts at the two states, forcing it to share can entail a finite change. In that case a slope at the old policy alone is not an exact finite-loss formula. Nor are directions opening unsupported actions determined by ordinary scores.

One important qualification to “same pay still to come” is that $x_1=x_2$ means equal mean **residuals under this $h$**, not necessarily equal true future values or controlled comparisons. The cancellation in 367 is real, but it is local to the projected slope.

### Four exact checks of the split

* **Three fresh types.** In the binary-pay example after 365, merge B and C. The state distribution never depends on the controls. Every $z$ is zero. The separate second-act pay differences relative to safe are $-1/8,+1/8$, and the shared difference vanishes. The lost opportunity is $1/24$ by (75), exactly the finite loss since traffic does not change. Forecast log loss picks this merge. A test using only the state trace times the mean residual prices every merge at zero. In particular this remains true if both controls are taken with positive probability at every type.
* **Rare transition.** Contrary to the proposed second example, this also has only the actor price. Each decision arrival is an independent fair bit, so the two decision masses always remain equal and their log derivatives agree for **every** tangent. Under any policy shared at the decision the success rate is $\epsilon/2$, the rewarding mass is $1/3$ and the decision mass is $2/3$. The difference between the matching and mismatching conditional act values is $\epsilon\cdot 2/(3\epsilon)=2/3$. To see this even if the shared policy is not uniform, subtract the mean decision bias from the rewarding bias. Failures redraw the fair decision bit. The best separate choice improves the conditional match probability by $1/2$ on average. Thus (75) is $(2/3)(2/3)(1/2)=2/9$. The finite loss is $1/6$, since an improved match probability $p$ changes the decision mass to $1/(1+p)$ and the rate to $p/(1+p)$. At $p=1/2$ the slope for an increment of $1/2$ indeed equals $2/9$.
* **The 358 cycle.** Interpret 361's limiting counts as the stationary way with B probability $1/3$ at 0. This is a local calculation at that way, not differentiation of the discontinuous online history. The pooled states 1 and 2 have compulsory controls, so the actor price vanishes. With the negative sign the probability of landing 1 is $P=5/12$, the masses are $(3/5,1/4,3/20)$, $\rho=-1/4$ and the fitted landing bias is $-1$ with baseline zero. The residuals at 1 and 2 are $-3/4,5/4$. For the derivative in B probability, $dP/db=1/2$, so $z_1-z_2=(1/2)/P=6/5$ by the ratio of landing frequencies. The pair term is $(3/32)(6/5)(-2)=-9/40$. The reported derivative is zero. The true rate $-P/(5/4+P)$ has derivative $-9/40$ in B probability. At indifference the trace term sees the whole local error. Separating the two landing states fixes that slope. A correct **cell** trace alone cannot repair the pooled fit since it multiplies zero cell means.
* **Both at once in two places.** Let $s,a=\pm1$, $\mathbb E[s'\mid s,a]=\kappa a$ with $0<\kappa<1$ and pay $s+\eta s a$ with $\eta>\kappa$. At the uniform policy the stationary state is fair, $H=s$ and $A=a(\kappa+\eta s)$. Merge both places, leaving $h=0$, $x=s$, $\Pi A=\kappa a$, $\Pi A_h=0$. Take $u=a(1+s)$ so $v=a$. Since changing the mean action by one unit changes the mean next sign by $\kappa$, $z_v=\kappa s$. The two terms in (73) are $\eta$ and $\kappa$, respectively. The squared price (74) is $\eta^2+\kappa^2$. In contrast (75) costs $\eta-\kappa$, the difference of maxima. Two places and two acts suffice for neither component to vanish.

The random comparison in `trace_price_v1.py` leaves the state-specific base logits and actor scores in place while merging the critic. Thus it tests the fixed-actor trace identity. It does not test (73)–(75) for an actor losing access to a state. The random logits at the candidate pair are generally unequal already at the base.

### When the product really is second order

For fixed fitted functions on one stationary law let $e_z=\hat z_u-z_u$, $e_h=h-H$, $e_\rho=\hat\rho-\rho$ with $\hat\rho$ a fixed scalar. There is no projection premise in
$$
 \mathbb E[(\hat z_u+u)(r-\hat\rho+h'-h)]-D(u)
        =\langle e_z,(P-I)e_h-e_\rho\rangle_d . \tag{76}
$$
The exact credit kills the potential change and any constant. The trace error times the true conditional advantage has zero mean. By stationarity and Jensen the right side is at most $\|e_z\|_2(2\|e_h\|_2+|e_\rho|)$ in magnitude. This is second order in the two **full** nuisance errors. It does not make the missing actor tangent small. Nor does it bound the finite-sample fluctuation of a score average by a product. If the act score is also wrong, its pairing with the true conditional advantage is generally first order.

**Even predictable running fits can give a first-order bias.** Take the same two-state transition $\mathbb E[s_{t+1}\mid a_t]=\kappa a_t$ and uniform stationary policy, with pay now $r_t=s_{t+1}-s_t$. Consider $u_t=a_t$ for perturbation in the common mean act. Average pay and its slope are zero for every policy by telescoping. The exact bias $H(s)=-s$ makes every realized adjusted payment zero, and the exact trace is $\kappa s_t$. Start from a stationary fair sign. With the ordinary pre-row average of the **same record**, $\hat\rho_t=(s_t-s_0)/t$ for $t\ge1$. Hence
$$
 \mathbb E[(\kappa s_t+a_t)(r_t-\hat\rho_t+H(s_{t+1})-H(s_t))]
        =-\kappa/t,\qquad \|\hat\rho_t\|_2=\sqrt2/t . \tag{77}
$$
The sign on arrival is fair and independent of $s_0$ for $t\ge1$. Neither the critic nor trace has any error. The bias is first order in the sole estimated quantity. Averaging these slopes costs order $\log T/T$ in signed bias. A random pre-row baseline is innocuous for the current score, which is conditionally centered given the past. It is **not** innocuous for the arrival trace. Here it is paired with the very state on which it depends. An orthogonality argument conditioning on the running fits while still using the unconditional stationary occupancy would be false.

**Current frozen correctness can fail even without errors in the fits.** Keep the transition and put $r_t=s_t a_t$. At a fixed common act mean $b$, $|b|<1$, the gain is $\kappa b^2$, the bias is $b s$ and the score is $(a-b)/(1-b^2)$. The exact frozen slope conditional on starting at $s$ has mean $s+\kappa b$ in the trace formula, because the state residual is zero. If the previous common mean was $b_-$ and the current one is $b$, fixed independently of the sampled rows, the actual state mean is $\kappa b_-$. The expected read misses the frozen slope $2\kappa b$ by $\kappa(b_--b)$. This is first order in policy motion. The signed discrepancy in this particular parameter telescopes over many turns. The example demonstrates a one-row error, not a persistent average deficit. A different question is the derivative of the entire process that changes the actor.

### What remains true for one adapting life

There is an exact time-indexed product for that last question. Include enough of the program in $W_t$ for its conditional law to transfer (up to the full lived prefix). Assume the conditional law of the paid successor given the prefix and act depends only on the pre-act $W_t$ and act at the base, and that both fitted functions are measurable in that state before the row. Let $u_t$ be the score of a specified differentiable perturbation of the conditional act kernels with common support, a fixed birth law and fixed conditional environment and write maps. If the program explicitly differentiated through its previous parameters, use the total derivative of the conditional log probability at the fixed prefix. Let $L_t=\sum_{i<t}u_i$, $z_t=\mathbb E[L_t\mid W_t]$. The derivative of expected total pay is
$$
 D_T=\sum_{t<T}\mathbb E[(z_t+u_t)r_t].
$$
Differentiate the prefix density and condition. No stationarity is used. For functions $h_t$ of $W_t$ with $h_T=0$, the sum with the additional $h_{t+1}(W_{t+1})-h_t(W_t)$ is unchanged by telescoping. Indeed incoming credit is the conditional expectation of $L_{t+1}$ and the current score has zero conditional mean. If using an unterminated bias, the endpoint contribution is $\mathbb E[L_T h_T]$, which need not be zero. The temporal statement uses actually successive functions. Replacing the right value by yesterday's read of tomorrow's state charges the corresponding difference against the row credit.

Write $V_t$ for the true conditional remaining pay of this evolving program as a reference only, $V_T=0$. With $e_t=h_t-V_t$, $b_t=\hat z_t-z_t$ and any fixed deterministic per-age constants $c_t$,
$$
 \begin{aligned}
 &\sum_{t<T}\mathbb E[(\hat z_t+u_t)
     (r_t+h_{t+1}(W_{t+1})-h_t(W_t)-c_t)]-D_T\\
 &\hspace{20mm}=\sum_{t<T}\mathbb E[b_t(P_t e_{t+1}-e_t-c_t)] .
 \end{aligned}\tag{78}
$$
Here $P_t$ is conditional on $W_t$ and averages the current act. To obtain a pure product for nonzero $c_t$ compare $h_t$ with the centered value $V_t-\sum_{j=t}^{T-1}c_j$. The proof is conditional mean zero of the true remaining-pay residual. Every fit may be a deterministic function of the included record. The population expectation is over possible records of the **same** process. A single realized sum need not equal its expectation, and the conditional trace of that whole program can require additional memory.

With a running baseline $c_t(W_t)$ there is an additional $-\sum\mathbb E[z_t c_t(W_t)]$ on the right of (78). One exact way to avoid precisely this term is to center only the act score by the predictable baseline, leaving the arrival trace uncentered against pay, or account explicitly for this covariance. Subtracting a fixed scalar from the trace answer has no effect in expectation for exact or centered fitted traces. In general it subtracts that scalar times the mean fitted trace. Shifting pay and its common baseline together always cancels. This distinction is already forced by (77). It does not imply the uncentered estimator has small variance. The finite-life identity is accounting, not an instruction to compute remaining values. A stationary slope of the final way, a moving sequence of frozen slopes, and $D_T/T$ need not coincide.

**Rival before checking a universal keep objective.** Even the whole exact supported slope may cost zero to preserve now while a distinction is necessary once another place has improved. I predict three places suffice with uniform full support at the base. A later rewarding opportunity with zero current mean will make the two decision places matter only after the other read changes. I will compare it to identical merged observations in a body where that distinction really is free.

A same-row fit is even more vulnerable. On one fair sign act $a$ with pay $a$, score $a$, and zero expected value, using $\hat z=a$ fitted **after** seeing the current act gives an estimated slope of two rather than one despite exact value zero. This breaks the pre-act measurability premise in (78). Also, the header of `trace_price_v1.py` uses $x$ for the state-averaged residual in the score product. That shorthand would erase the score term since $\mathbb E[u\mid s]=0$. The implementation uses the correct action-dependent answer there. Only the arrival-credit term can use the state mean.

### What objective is identified

Equation (74) is a single scalar objective for preserving **all supported local derivatives** at the same shared base, measuring perturbation size by the curvature of the base action law's KL. The units of the two summands are the same. For a single supplied direction one can instead use the square of the signed sum (73). Neither needs an external comparison policy. Equation (75) answers the distinct question about feasible local gains. These criteria disagree, for example, when the same action wins by different margins. The arrival credit is not a universal physical answer. It depends linearly on the requested score and on the policy. Under fixed sufficient state and common regressors, the paid rows, successors and conditional arrival-score means can share statistics for a regression. No theorem here makes their noises, drifts, posterior gains, or optimal compression common. Conditional covariance of score and payment also matters. Fitting separate marginal means does not supply it.

**Zero cost for all slopes and a strict later loss.** Three places suffice. A fresh decision sign $s=\pm1$ is fair. Either action pays zero there. Matching the sign reaches a third place G. A mismatch goes straight to another fresh decision. At G the two controls pay $+1$ or $-1$ and renew. Consider the uniform policy everywhere with a full-support act score family. Merge the two decision signs before choosing. The true mean payment at every place is zero, so $H=h=0$ and $x=0$. The true advantage is zero at either decision and the signed immediate payment at G. Hence $A=\Pi A_h$ and **both** (74) and (75) are zero. Even an exact first-order oracle sees no local loss from this merge.

Let $p$ denote the match probability and $b$ the mean payment at G. The stationary gain is $p b/(1+p)$. At the common base $p=1/2,b=0$ the derivative in $p$ vanishes but its mixed derivative with respect to $p,b$ is $4/9$. The fine optimum earns $1/2$ and the best reader after erasure earns $1/3$. In fact the entire merged record under **every** shared way has the same law as in another body where arrival at G is always an independent fair event at decisions. That other body has no loss at all from the merge. Include in this equivalence all scores and trace statistics computed by the same shared program on those records. Fine pre-merge records can distinguish the two controlled transition laws. The price of those differences for later gains is not supplied by current first-order credit.

Conversely, a transition distinction can be highly predictable with no effect on any later pay. Replacing G's payment by zero for both controls gives that case. These examples and the Bernoulli body show why neither unrestricted forecast ranking nor the exact local pay gradient alone ranks finite memory writes for all later ways. There is a useful positive endpoint. If (74) is zero and every shared slope vanishes for a positive, unconstrained tabular policy, then $\Pi A_h=0$ and $A=0$ on the recurrent support. If this covers every relevant controlled row, the bias equation is an optimality equation and the base is optimal there. Missing support, restricted actor scores or continuing changes of the base remove this certificate. Local prices can be endogenous and still leave a need for the distribution of future policy changes, or a stronger structural sufficiency assumption, to price an irreversible merge.

[ActorTrace.lean](ActorTrace.lean) checks the two-term slope decomposition from the projection and balance premises, the orthogonal squared split, the running-baseline correction, the shared-choice inequality and scalar arithmetic of the four-price checks and endpoint bias. The differentiation of occupied laws, existence and measurability assumptions, trajectory interpretation and later-loss examples are by hand. No learning run.

## After 368. Rivals before calculation

* I expect the raw bit in G to be cheap to recover **provided it really is scored jointly with the next read, retained immediately when that score changes, and nothing has crowded it out**. A price on currently available slopes is not by itself a bound on the duration of the future mistake. I will try to derive an exact delay bill without comparing two independently evolving actor trajectories. Then I will test scarcity, information loss between writes, and simultaneous zero prices even with every raw input recurring.
* I suspect two different quantifiers are being conflated. A zero price for the **entire** supported derivative of the fine actor is much stronger than no benefit from reopening **one** raw coordinate at a time. I expect a product of fair bits to separate the two even when the bodies are fully identified. A further obstruction may survive perfect joint testing if a single slot has to choose between a current improvement and something enabling several later ones.
* I predict that posterior squared **slope loss** splits into a squared posterior mean and its conditional variance in a common tangent space, not the variance of each constituent slope added separately. Uncertainty about pay at G can leave this variance exactly zero for the decision bit. A likelihood over future policy changes is a different object.
* I expect a simultaneous running identity with a transported credit, the running worth at the two ends of a lived transition, and centering arranged so that fitted mean pay cannot correlate with incoming credit. I will separate an identity in expectation from an estimate on one path.

**Rival for the delay theorem.** Compare each settled gain with the same full optimal stationary gain. I expect a geometric carry of previous shortfalls if the new occupancy dominates the reference and the realized improvement captures a positive fraction of the old best-direction slope after the merge. This should price every delayed turn once, without a separate simulated full learning trajectory. The price can repeat after crowding, drift, or a failed read. Actual changing-policy pay should have a further bias-motion term. I will derive these separately and compute the exact missed-match bill in G.

**Rival for a joint lock.** I expect two compulsory writes before a single paid choice to be enough. Every relevant input appears in the raw stream every cycle. At the blank writes, fixing either and changing the other, even with an unrestricted final actor, should leave zero gain for every possible physical amplitude. If the only hidden quantity is an uncertain amplitude, posterior spread of the missing unilateral derivative should be zero as well. This tests unilateral prices, not the fully observed tangent space of (74). I will also check the converse when every new bit is available for a joint test in one raw row.

**Sharper rival for three simultaneous fits.** On each prefix, centering the feature on the source side of the moment fit and the total act score on the same record should let the bias and credit solve one matrix and its transpose. I expect an exact empirical product even though all three fits reuse the data, with no endpoint fiction. It need not estimate a current-policy derivative under policy drift. I will test which extra term buys a population identity for a changing program and how to avoid subtracting a random baseline from incoming credit.

### The G bit really can reopen. What is delayed?

In 368 let D denote an arrival at the fair decision bit and G the other place. The reference average gain is $1/2$ with reference biases $H(D)=0,H(G)=1/2$. Each matched decision has zero reference deficit, a mismatch costs $1/2$, and an act at G costs $1-r$. Therefore on the actual record
$$
 T/2-\sum_{t<T}r_t
 =\tfrac12 N_{\rm mismatch}+\sum_{t:G}(1-r_t)+H_T-H_0 . \tag{79}
$$
Here transitions into G are deterministic given match and the fresh bit has no effect on the reference bias, so this is even pathwise. If the fair bit is actually erased, its use has been ruled out and the choice is conditionally independent of it, the expected mismatch charge is $1/4$ per such decision visit. If reopening is itself selective on the bit, its occurrence can transmit information, and the mismatch formula rather than that simplification applies. On visits where the bit is restored and correctly used the charge vanishes.

Write $b$ for mean pay at G and $p$ for match probability of a fixed way. The gain is $p b/(1+p)$, so at $p=1/2$ the slope for match probability is $4b/9$. The raw bit's price wakes up immediately when $b$ moves off zero and the signed direction is available. No earlier example of the bit needs to be recovered to exploit a **new** bit at its next occurrence, provided the association has been learned and the restored read is usable. Under these conditions the lead's objection is right. The $1/6$ gap is not permanent by necessity. But the first mismatch at zero slope still costs $1/2$ against the full-pay reference. Counting delays **only after** a local signal first becomes positive misses this part of (79). It can instead be charged to the time until G improves. A comparison to an equally slow learner with access to the bit is a different comparison, not automatically a difference in attainable lifetime pay.

### When a sum of delays bounds a changing course

Here is a sufficient local-to-lifetime theorem. It makes the needed joint test and the progress condition explicit. Take a fixed finite sufficient fine state with bounded rewards and well-defined scalar gains and biases for each realized frozen policy $\pi_t$ and the reference. The comparison is on this same controlled state law. Require that the actual conditional row uses $\pi_t$ at its current state and that each projected actor can be represented on that law. If a write changes the law, include that change in the controlled interface or charge its mismatch as in (26). Let $d_t$ and $d_*$ be stationary occupancies, $A_t$ the true advantage of $\pi_t$, $M_t(s)=\max_a A_t(s,a)\ge0$, and $g_t=\rho_*-\rho_t$.

For this theorem suppose the **realized** change of acting has the form $\pi_{t+1}=(1-\alpha)\pi_t+\alpha b_t$ with $0<\alpha\le1$, where $b_t$ uses the retained cells of that update. One can always take $\alpha=1$ for an actor measurable there. Using a smaller common fraction only makes sense if the stated decomposition holds. This is an accounting hypothesis on progress, not a choice of step. Let $\Pi_t$ here average states within a cell with weights $d_t$ at each fixed act. Define
$$
 \begin{aligned}
 L_t&=\mathbb E_{d_t} M_t-\sum_c d_t(c)\max_a(\Pi_t A_t)(c,a),\\
 E_t&=\sum_c d_t(c)\left[\max_a(\Pi_t A_t)(c,a)-\sum_a b_t(a\mid c)(\Pi_t A_t)(c,a)\right].
 \end{aligned}
$$
$L_t$ is the lost local opportunity (75), and $E_t$ is the surviving actor's shortfall, including forecast, trace and execution errors. Both are nonnegative. The sum is exactly $\mathbb E_{d_t}[M_t-A_t^{b_t}]$, with the superscript denoting an act average. There is no need to evaluate an alternative course for either definition. A claim that both are measured from one record still needs supported comparisons and an adequate bias as in (70).

Suppose $d_{t+1}\ge\beta d_*$ wherever $M_t>0$, and $d_{t+1}\le K d_t$ wherever $M_t-A_t^{b_t}>0$, with $0<\beta\le1$ and $0\le K<\infty$. Take a full optimal reference, so $g_T\ge0$. Then
$$
 \begin{aligned}
 g_{t+1}&\le(1-\alpha\beta)g_t+\alpha K(L_t+E_t),\\
 \sum_{t<T}g_t&\le\frac{g_0}{\alpha\beta}
              +\frac{K}{\beta}\sum_{t<T}(L_t+E_t). \tag{80}
 \end{aligned}
$$
Indeed $g_t=\mathbb E_{d_*}A_t^{\pi_*}\le\mathbb E_{d_*}M_t$, while $g_t-g_{t+1}=\alpha\mathbb E_{d_{t+1}}A_t^{b_t}$ by the two stationary balance identities. Split off $M_t$, apply the two domination bounds and telescope. Before using optimality the numerator of the first term is $g_0-g_T$. With variable fractions the same argument bounds the fraction-weighted sum. It does not imply an unweighted guarantee when progress vanishes.

If a distinction is jointly available and outside its delay periods no longer costs anything, bound $L_t\le\sum_j B_j 1_{t\in I_j}$, where $I_j$ comprises the turns of missed opportunity and $B_j$ bounds its charge. For example, if the full local price vanishes outside their union, a common bound on the advantage ranges suffices for every $B_j$. Then (80) gives $K\sum_j B_j|I_j|/\beta$ for that part of the bill. For one lasting reopening per distinction this is a sum of delays. A recurring conflict can require a new charge on every recurrence. A bounded slot count, raw availability and checking the wrong individual distinctions do not imply short or finite $I_j$. Among nested partitions, opportunity decrements telescope by subtracting consecutive cell maxima on the same $A_t,d_t$. Marginal reopening gains for unrelated partitions cannot just be added.

**Rival for a less circular delay charge.** I expect within-cell differences of *act contrasts* to suffice even when the best act changes with time. Counting how often a still-disputed raw distinction separates two occurrences inside a cell should give a smaller bill than counting every turn before reopening.

For one cell write $w_i$ for its conditional frequencies, $A_i$ for its advantage rows and $a_i$ for an act attaining the local maximum. The best common act is at least as good in the cell average as the $w_j$-weighted average of the acts $a_j$. Thus the cell's conditional contribution to $L_t$ is bounded by
$$
 \sum_{ij} w_i w_j [A_i(a_i)-A_i(a_j)]
 \ \le\ \tfrac12\sum_{ij} w_i w_j \operatorname{osc}_a(A_i-A_j).
$$
Interchange $i,j$ and average to get the second inequality. This is a finite sum on the same supported comparisons. Suppose the oscillation is at most $\sum_k B_k 1_{\{f_k(i)\ne f_k(j)\}}$ for jointly sufficient raw distinctions $f_k$. For example bounded coordinate differences on a full product support suffice by telescoping along coordinates. Weight the pair sums by cell frequency. Then the delay multiplier for $B_k$ is half the total within-cell disagreement frequency summed over time. Once $f_k$ can be read from the cell its charge is zero. Redundant distinctions can be charged too much by this bound. Conditional on an adequate advantage fit and support, it uses just the within-cell frequencies and contrasts. It does not assume that opening each distinction alone improves the read.

To replace stationary shortfalls by actual pay over a life, add to $\mathbb E\sum g_t$ the exact term
$$
 \mathbb E\left[H_{T-1}(S_T)-H_0(S_0)
       +\sum_{t=1}^{T-1}(H_{t-1}(S_t)-H_t(S_t))\right] \tag{81}
$$
for $T\rho_*-\mathbb E\sum r_t$, where $H_t$ is the normalized bias of $\pi_t$. This is the conditional expectation of its Bellman difference along the realized course. A finite reference course needs its own endpoint correction. Rapid movement or an unstable change of representation can cost more than the delay sum. In particular (80) is not a guarantee for an arbitrary gradient learner. Even with every bit retained, an actor that never improves can pay $E_t$ forever.

For a shared base and conditional act probabilities bounded below by $p_0>0$, (74) does control the opportunity in this theorem. By Jensen and the maximum bound $L_t\le\|A_t-\Pi_t A_t\|/\sqrt{p_0}$. If $b_t$ attains the reported maximum in each cell, its true shortfall is at most $2\|\Pi_t(A_t-A_{h,t})\|/\sqrt{p_0}$ by bounding the oscillation in (75). The norms are in the occupied score metric. Otherwise include the failure to attain the reported maximum. Vanishing loss for just the tangent already chosen by the small actor does not imply either bound. The full score test carries much more information.

### Which two-way locks are real

**Missing a raw distinction and missing a combination are different.** In a single fresh row let $U,V$ be independent fair signs. A later choice $a=\pm1$ earns $D a U V$ for some positive amplitude $D$. The raw row is not still visible at choice. If one bit of storage can be any function of the two inputs, retaining their product is sufficient. At a uniform base the full centered act advantage is $D aUV$. Its projections onto either single sign alone vanish. The loss in (74) against the full state is $D^2$ for either single-sign read and for a blank read. Thus **reopening** either sign individually from blank has zero marginal improvement. A joint price against the full raw actor is positive and the parity is a one-bit representation with zero loss. A claim that each sign can be **deleted from the full read** for free would be wrong in this example.

Indeed if dropping either of two coordinates separately preserves the whole advantage at a fixed base, the advantage must be expressible as a function of the first alone and of the second alone, conditional on what else is retained and the act. On a full product support these representations agree on every pair, so both are constant in the disputed coordinates. Dropping both then loses no actor component. With duplicated signs $U=V$, either deletion alone is free but the last copy matters. Repricing after the first deletion detects the second price. This observation concerns the orthogonal actor component in (74). Other critic fits and different base policies require their own checks.

**A recurring obstruction to unilateral writes.** Each independent cycle has two compulsory observations and a paid choice. The first raw row shows $U$, the second $V$, independent fair signs. Only the output of write one reaches write two. Only the output of write two reaches the actor. No raw input bypasses its write. Pay is again $D aUV$. A single reusable bit suffices in a joint program, since $U$ followed by $UV$ retains the necessary answer. At the two blank writes, replacing write one alone leaves the second output blank. Replacing write two alone gives it $V$ and no $U$. Even with a fresh optimal read of either new output the expected payment remains zero. These statements hold conditional on every previous cycle, every $D>0$ and even if the complete mechanism is known. They apply to arbitrary one-write changes, not just to the first derivative. Each individual trial of a reopened distinction can be priced **before its write on its raw input** and still fail. Both raw inputs keep recurring. The loss is $D$ each three-row cycle for a program retaining only unilateral improvements.

This is a failure of the implication from unilateral prices, not a lower bound for every tie resolution. Jointly compatible changes, or even preserving one zero-priced distinction incidentally, can break the lock. A fully informed joint pre-write comparison would see the positive price. Nor is this an example of an unrepeated physical parameter. It is the association of two fresh observations within one cycle that cannot be restored on the next. If the complete raw pair is still present at choice the limitation disappears. As a differentiable accounting description, if the two channels have sign correlations $a_1,a_2$ with their required answers and independent conditional errors, the paid expectation of a fixed sign read is $D a_1 a_2$. The two partial derivatives at zero vanish for every $D$. The mixed derivative is $D$. Randomized channels here just parameterize the local comparison. No noise is required in the deterministic blank and exact one-bit examples.

**Sharper rival.** Give the blank writes a small competing use. I expect even sequences of unilateral changes that accept ties to fail, although the joint optimum fits in the very same bit.

Let the first raw row show fresh fair independent signs $U,W$ and the second an independent fair $V$. As before there is one binary output at each write and no bypass, including via weights, timing, or other persistent state. Pay is $a(cU+D WV)$ with $D>c>0$. Start with the first write encoding $U$ and the second passing it through. The best read earns $c$. Changing write one alone leaves an act independent of $V$ given $U,W$. Changing write two alone leaves it independent of $W$ given $U,V$. In each case the product term averages to zero and the best possible pay is $c$. Equality requires $a=U$ almost surely. Each of the two signs of $U$ must therefore have disjoint nonempty sets of transmitted symbols. With a binary alphabet this forces a bijective code for $U$ at the changed write and leaves no room for the other sign. The conclusion also holds conditional on any shared randomness independent of the fresh signs. Inductively **all nondecreasing unilateral changes, even ties with a refitted final read, stay at $c$**.

Jointly encoding $W$ then $WV$ earns $D$, the full optimum since the sign of the payoff coefficient is $WV$. The gap is $D-c$ every three rows. The unilateral improvement over the old optimum is zero pointwise under any posterior supported on $D>c>0$ with the stated input law. A particular damaging change can have a negative signed effect. The obstruction survives exact pricing and recurrence. Only the separate-change restriction is at issue. This example gives no impossibility for jointly repricing the whole recurrent write.

There is also a basic limitation with **strictly priced** distinctions. For independent fresh fair signs $U,V$ observed together, erase the input after writing one binary cell. A later independent fair selector requires the sign of either $U$ or $V$ for a unit payment on a correct answer. Both are available every time. For each cell its two deterministic answers specify a two-bit reconstruction. Two reconstructions cover at most two of the four input pairs exactly, so mean Hamming error is at least $1/2$ and the missed payment at least $1/4$ per choice. The same bound holds for randomized channels by linearity in each conditional decision and encoder with the other fixed. Keeping either sign attains it. Reversibility at the next raw row does not solve the capacity problem within this row.

### What the posterior spread prices

Fix the record $\mathcal R$ before a write. In **common coordinates** let $G$ be a vector of full supported slopes for the current way, $L$ the slope retained by the proposed write in the same coordinates, and $W$ a fixed positive semidefinite metric given $\mathcal R$. Let $e=G-L$. Then exactly
$$
 \mathbb E[\|e\|_W^2\mid\mathcal R]
   =\|\mathbb E[e\mid\mathcal R]\|_W^2+
      \operatorname{tr}(W\operatorname{Cov}(e\mid\mathcal R)). \tag{82}
$$
The spread includes $-2\operatorname{tr}(W\operatorname{Cov}(G,L\mid\mathcal R))$ along with the two marginal variances. For the pair product in 367 use the variance of the **product**, including the occupancy factor, not a product of marginal variances. If the score metric or projection depends on the latent law, first put the weighted error itself in common coordinates (for example by multiplying by the square root of its row weights) and then apply the identity. Weighting a posterior mean by the mean metric is not generally equivalent. Equation (82) prices a square, not the signed slope or lost expected pay itself.

**Which spread is avoidable?** If $L$ is a number determined by the record and $G$ is the same target for all writes then $\operatorname{Var}(G\mid\mathcal R)$ is common to them. It cannot rank them. For honest conditional-mean reads with fine information $\mathcal F$ and retained information $\mathcal C\subseteq\mathcal F$, the actual increase in mean square error is
$$
 \mathbb E\|\mathbb E[G\mid\mathcal F]-\mathbb E[G\mid\mathcal C]\|_W^2
 =\mathbb E\operatorname{tr}\big(W[\operatorname{Cov}(G\mid\mathcal C)
                  -\operatorname{Cov}(G\mid\mathcal F)]\big). \tag{83}
$$
Here $W$ is common and $\mathcal C$-measurable. This follows from orthogonality of conditional means. The same identity holds after adjoining the **same** later observable record to both fields. If later policies differ the two observation fields need not be nested. There is no such cancellation without specifying a coupling or accounting for the changed observations. A large posterior spread that no retained input can predict costs nothing in (83). In contrast the spread of the conditional answers that the merge actually erases can be valuable.

**At G.** Let G pay $R+D a$, where $R,D$ are uncertain physical coefficients and the present mean act there is $b$. The full match-probability slope is $(R+D b)/(1+p)^2$. If erased, its posterior squared price at $p=1/2$ is
$$
                  \frac{16}{81}\left[(\mathbb E[R+bD])^2+
                                      \operatorname{Var}(R+bD)\right].
$$
Use the posterior given the record throughout. Uncertainty in a common offset *at G relative to decision pay* can therefore reveal a price before the mean reveals one. But in the original antisymmetric example $R=0$ and at $b=0$ the price is exactly zero for every distribution of $D$, even if G's own act slope $D/3$ is very uncertain. The mixed derivative $4D/9$ at this base multiplies a **change in the later policy coordinate**, not uncertainty about the physical amplitude. If a future $b$ is itself random the corresponding term involves $\mathbb E[D^2 b^2]$ under its joint law with $D$, not just the variance of G's slope. That law can be implied by a specified learning program but is not the present posterior over pay and landing alone.

Likewise both unilateral slopes in the serial example vanish pointwise for every amplitude, so even their full posterior distributions are indistinguishable from zero. The realized payments can still have high variance. Thus (82) is one honest scalar for the stated local squared comparison. Neither its mean nor its spread detects every later complementarity. No universal price for future policy movement follows.

### Three running fits on the same rows

**A prefix statistic with an exact product.** Use any common coordinates for the source features $\phi_i$ and actual arrival features $\phi_{i+1}$, omitting the constant feature. Write $\langle\cdot\rangle_n$ for the average on the first $n$ completed rows. Set
$$
 X_i=\phi_i-\langle\phi\rangle_n,\quad d_i=\phi_i-\phi_{i+1},\quad
 v_i=u_i-\langle u\rangle_n,\qquad
 M=\langle X d^\top\rangle_n,\quad
 b=\langle Xr\rangle_n,\quad c=-\langle d v\rangle_n.
$$
On that very prefix take
$$
 Mw=b,\qquad M^\top a=c,\qquad
 h_i=\phi_i^\top w,\quad \hat z_i=X_i^\top a,\quad
 \hat\rho_n=\langle r-d^\top w\rangle_n . \tag{84}
$$
Assume both equations solvable. The intercept equals mean pay plus $(h_n-h_0)/n$ when adjacent features agree. No transition from the last state to the first is invented. The same scalar may instead be set to ordinary mean pay without changing the statistic below. In a stationary population the forward equation projects the bias equation and the transpose projects incoming credit balance. Indeed $\mathbb E[u\phi]=0$, $\mathbb E[d]=0$ and $\mathbb E[(\phi-\phi')z]=\mathbb E[\phi' u]$ for true credit. In a nonsaturated feature class these are projected solutions. They can miss a component of (73).

For any candidate $w,a,\rho$ form
$$
 F_n(w,a,\rho)=\langle(v+X^\top a)(r-\rho-d^\top w)\rangle_n
           =\langle vr\rangle_n+a^\top b+c^\top w-a^\top M w.
$$
The scalar cancels **on every record** because $v$ and $X$ have zero prefix means. The change at any simultaneous increments $f,g,l$ in $w,a,\rho$ is
$$
 g^\top(b-Mw)+(c-M^\top a)^\top f-g^\top M f . \tag{85}
$$
At (84) only the product survives. The estimate can be read either as $\langle vr\rangle_n+c^\top w$ or as $\langle vr\rangle_n+a^\top b$. In (77), when $-s$ is in the span and $M$ is invertible, $d^\top w=r$ fits every row and the prefix estimate is identically zero. All means, cross moments and the one nonsymmetric matrix can be accumulated once, then recentered algebraically at each read. This costs a full matrix in the retained feature dimension. A low-rank approximation or an incomplete solve leaves the two displayed residual terms unless it preserves the needed equations. Summing the old estimates without recentering is a different statistic.

Under fixed dimension, stationary moment errors of order $O_P(n^{-1/2})$ and a nonsingular population matrix, solving (84) changes $F_n$ relative to evaluating the population coefficients on that same prefix by $O_P(n^{-1})$ by (85) expanded at the empirical solution. The empirical moments themselves still fluctuate at first order. There is no claim that conditioning on the estimated functions produces stationary rows. Policy drift or a changed meaning of the coordinates also invalidates the interpretation as a current stationary slope. Even exact frozen fits have the motion error following (77).

**A moving-program product.** For the different target $D_T$ in (78), take the running mean $\hat\rho_t$ on the finished prefix (arbitrary constant at birth), and use pre-act $\hat z_t,h_t$ on the augmented state. For example the coefficients in (84) can be applied to the next source, with any pre-act convention on singular prefixes. Evaluate the next worth with the fit actually in force on arrival, with terminal value zero. Then
$$
 \mathbb E\sum_{t<T}\left[(\hat z_t+u_t)(r_t+h_{t+1}-h_t)-u_t\hat\rho_t\right]-D_T
 =\sum_{t<T}\mathbb E[(\hat z_t-z_t)(P_t e_{t+1}-e_t)] . \tag{86}
$$
This is (78) with zero constants, since $\mathbb E[u_t\hat\rho_t]=0$. If the running baseline was subtracted from both parts, restore $\hat z_t\hat\rho_t$ on that row. If yesterday's worth at the landing was used, the missing correction is the change in the landing read times $\hat z_t+u_t$. Either error can be first order. In (86), $e_t=h_t-V_t$ uses the actual program's remaining pay. A stationary bias can be far from this, and a stationary transpose fit need not be near the time-dependent arrival credit. The product identity alone gives no small-error guarantee. It is an expectation identity for one evolving record, while (85) is algebra for a common fit over a completed prefix. Neither requires future observations to compute its left-hand statistic.

**Proof status.** `ReopenPrice.lean` checks the pathwise count in (79), the occupancy comparison in (80) given the two gain bounds, its finite telescope, summation of delay charges and the symmetric contrast bound given the cell comparison. It checks the conditional four-sign algebra for the strict lock, scalar (82), prefix centering and the product in (85) given the two fit equations. The stationary balance premises, binary-channel induction, full optimality and interpretation of the examples, posterior conditioning in (82)–(83), matrix construction in (84) and moving-program calculation in (86) are by hand. No new run.

## After 370. Rivals before calculation

* I expect (85) to give the requested first derivative for **fixed source and score rows**, provided the fact regressors carry the score contrasts. A state-only pay and landing fit need not carry them. If the source distribution itself must be differentiated there should be an extra term. An unrestricted Gaussian perturbation of landing can put density arbitrarily close to a singular bias equation. I predict the exact slope may then have no second moment, even at tiny noise.
* I predict a drop has zero immediate cost for a plug-in mean read. Its future price should involve the covariance of the change of the mean, not the change of the stated posterior variance. For a fixed spectral write I expect a weighted mean variance on the tail and an exact cost for choosing which of the $r+1$ directions to drop, computable with small storage under balanced later information. I expect the lead's single-pass ranking against an unweighted average to fail even in two or three directions. For mixed evidence the optimal paid directions may be rotated.
* For feedback I expect a bound in terms of actual movement of both ends of the derivative and a separate response to the intervening inputs. Even if every paid direction is known, indefinite erasure is possible without fresh evidence in the relevant subspace. I will check whether the error from **one** mistaken certainty drop can be summable and whether the posterior itself can price a moving slope.

**Sharper rivals.** For balanced prefix Grams $nI$ I expect the cost of a single omission to be a Jensen gap in the scalar posterior variance $v/(1+nv)$. A tie or even a rank reversal as $n$ changes would rule out a universally optimal current drop from the paid weights alone. I will test $v=(1,2,4)$ with little paid weight on the most certain direction. Off-diagonal weights should make the best spectral drop improvable by a tiny rotation. For the Gaussian envelope I will use a one-mode transition coefficient to test the pole, and a change in the population of a two-state chain to test the source derivative.

**Revised target after the lead's 370 run.** I accept the failure of the tested proxy. I predict the backward price along the measured rows is a coupled sensitivity in the mean and the covariance. A first derivative alone should average to zero at a calibrated fit. Even with stationary, fully mixed isotropic inputs the summed second-order price should retain the paid direction in the long-memory limit. In particular with $C=\epsilon I$ and a perturbation $\epsilon D$, I predict the infinite static sum of quadratic charges tends to $\operatorname{tr}(W D^2)/2$ as $\epsilon$ decreases. This would defeat universal indifference to $g$. I will check that limit, a finite all-later-rows counterexample with one slot, and what additional mixing would make the weight isotropic.

**Rival for steady drift.** To separate mixing from a lucky choice of axes, I will also use uniformly oriented unit inputs and actual drift along the row just seen, of the size restoring isotropic uncertainty at every step. The backward weight for the mean should have two eigenvalues, on the scalar and traceless parts, with a strictly positive response to both. I expect covariance errors on unpriced directions to cost something there through mixed rows.

**Sharper prediction for the whole static bill.** The integrated price for a finite relative covariance error should be a matrix logarithm remainder. I predict forward Gaussian KL when the mean is used for forecasting the very same distribution of rows that supplied information. In whitened inputs, general paid directions should instead weight the matrix logarithm by the mean paid matrix. I will derive it without requiring the two covariances to commute. This tests 339 on a summed future cost, not a present variance.

### What the same facts give, and what must be held fixed

On a given prefix in (84) keep source features $\phi$, centered source $X$, act score $v$ and regressors $p$ fixed. Write the mean answers as $p^\top T=(p^\top q,p^\top P)$ for pay and landing, in place of the realized answers. Define
$$
 J=\langle Xp^\top\rangle,\quad L=\langle X\phi^\top\rangle,\quad
 k=\langle p v\rangle,\quad l=\langle\phi v\rangle,\quad
 M=L-JP,\quad b=Jq,\quad c=P^\top k-l.
$$
Then $w=M^{-1}b$, $a=M^{-\top}c$ and the stationary value of (85)'s functional is
$$
 F(T)= k^\top q+c^\top w,\qquad
 g=k+J^\top a=\langle p(v+X^\top a)\rangle,\qquad y=\binom{1}{w}.
$$
These reads require the systems to be nonsingular in the chosen coordinates. There is no independent noisy credit label if the facts resolve the act contrasts and the score-source moments are available. When regressing the **realized** answers on the prefix without penalty, residuals orthogonal to $X$ and $v$ give the same moments as (84). A sufficient condition is that each lies in the column span of the design. Ridge fits need not do this. A state-only fit is insufficient in general. In one state at fair signs $a$, pay $a$ or $-a$ has the same mean and landing law, yet opposite slope for score $a$. The input or a cross moment must carry that contrast. The scalar gives a stationary saddle read, not a joint extremum for every write.

For a fact error $E=[e,N]$ let $w'$ solve the new system. Subtract the two forward solves to obtain $(M-JN)(w'-w)=JEy$. Using the **old** transpose solve to cancel $M(w'-w)$ in the value difference gives the exact formula
$$
 F(T+E)-F(T)
 =g^\top E y+g^\top N(M-JN)^{-1}J E y
 =g^\top E\binom{1}{w'}. \tag{87}
$$
Equivalently one can use the new $g'$ and old $w$. No extra derivative of the fitted credit or worth is needed in the first term. This is also the finite error formula for a common-record drop that has moved the mean facts.

**Gaussian uncertainty.** Suppose $E=\sigma Z$ with centered matrix normal law $\mathbb E Z_{ij} Z_{kl}=C_{ik}\Omega_{jl}$. For any pair of requested slopes on these same answers, the linear terms have exact covariance
$$
     \sigma^2(g_1^\top Cg_2)(y_1^\top\Omega y_2). \tag{88}
$$
In particular the second factor for one slope is the luck of pay plus landing worth, **including** the cross covariance. Only the span of the requested $g$'s matters for this present linear variance. For arbitrary Gaussian covariance use the full quadratic form on $\operatorname{vec}(gy^\top)$. The second term in (87) is bounded by $\|g\|\|y\|\|J\|\|(M-JN)^{-1}\|\|E\|^2$. For example on $\|M^{-1}JN\|\le1/2$ the inverse norm is at most twice the original. If the inverse has uniformly bounded fourth moment for small $\sigma$, the variance is (88) plus $O(\sigma^4)$. Indeed replacing the inverse by $M^{-1}$ leaves a quadratic term uncorrelated with the linear one by Gaussian symmetry. The remaining error has root mean square $O(\sigma^3)$ by the resolvent identity and Cauchy. The bias of the plug-in value can be $O(\sigma^2)$.

**An unqualified Gaussian variance claim is false.** With one fitted bias mode take centered source $s$ and score $v$ independent fair signs, $p=(s,v)$, pay $s$ and predicted landing $\theta s+v$. Then $M=1-\theta$, $b=c=1$, $F=1/(1-\theta)$. A Gaussian on $\theta$ of any positive variance has positive density at 1. The second moment diverges, even far from 1 at the mean. This is a Gaussian regression read, not a stochastic matrix for every parameter. An honest uncertainty claim must either be local, restrict support or control the inverse. No small positive Gaussian scale removes this pole.

**Changing the occupied rows is a different derivative.** For a stationary fine chain let $d$ be its invariant law, $H$ its bias, and a dot the policy derivative at fixed facts. The true stationary slope is $F=\dot\rho$. Differentiating the ordinary fact sensitivity $\delta\rho=d\pi(\delta r+\delta P H)$ in the policy coordinate gives
$$
 \delta F=(\dot d\pi+d\dot\pi)(\delta r+\delta P H)
                +d\pi\,\delta P\dot H . \tag{89}
$$
Products here sum over states and acts. This assumes differentiability, a common support and held policy parameters under the fact perturbation. The last term is absent in (87). For a fresh sign with mean $\theta$ on every landing, pay $s a$ and common mean act $b$, the gain is $\theta b$ and $H=b s$ up to a constant. At $b=0$ the first term of (89) is zero for a change of landing mean. The true slope $\theta$ changes one for one, all through the last term. Thus (88) can miss the entire physical uncertainty of a stationary slope. For (89) use both outer products in the gradient, with both cross terms in its variance. The two derivatives answer different questions even for a perfect actor-conditional fact representation.

### Exact later sensitivity on the rows that were taken

Hold the actual row sequence, score inputs and scale updates fixed first. The accounting concerns one covariance change on that record. Use noise units in which the row's covariance is $\Omega$ and the coefficient covariance is $C_t\otimes\Omega$ in row-by-row order. Let $T_t$ be the pre-row mean matrix and $x_t$ the input. Omitting time indices on a single step, write
$$
 s=1+x^\top Cx,\quad K=Cx/s,\quad U=I-Kx^\top,\quad e=y_{\rm obs}-T^\top x,\quad
 T^+=T+K e^\top,\quad C^+=UC+Q.
$$
Here $Q$ is any common added covariance. For perturbations $D$ in $C$ and $B$ in $T$ the exact differential recursion is
$$
 D^+=UDU^\top,\qquad B^+=UB+UDx e^\top/s,\qquad B_0=0. \tag{90}
$$
In fact for a **finite** difference of two readers on these rows the same equations hold with the leftmost $U$ of each product replaced by $\tilde U$ of the changed reader, all other quantities taken from the original. This follows from $\tilde K-K=\tilde U D x/s$ and subtraction. A further drop must itself be differenced or differentiated, as must feedback of the fitted scales if they are allowed to change. At a tied spectral decision an ordinary derivative can fail to exist.

For a sum of actual squared misses in a scalar read $F_t$, let $l_t$ be its derivative with respect to $T_t$, e.g. $2(F_t-F_t^*)g_t y_t^\top$ for a fixed target in (87). Starting from zero after the last use, run the following transpose calculation backward on the record:
$$
 R_t=l_t+U_t^\top R_{t+1},\qquad
 Z_t=U_t^\top Z_{t+1}U_t+
  \operatorname{sym}\big[U_t^\top R_{t+1}e_t x_t^\top/s_t\big]. \tag{91}
$$
Here $\operatorname{sym}(A)=(A+A^\top)/2$. The derivative at the cut is $\operatorname{tr}(Z_0 D_0)$ by the Frobenius pairing in (90). This is an audit of the actual rows. It holds for adaptive rows held fixed in the comparison. It does not differentiate their law or claim that the reference target was observable. It is not an online backward pass available at the cut.

**The first derivative averages to zero at an honest conditional mean for a linear target.** The relevant expected price is quadratic. Suppose the designs and uses are exogenous conditional on the cut, the original filter is calibrated, innovations have covariance $s_t\Omega$, and the systems thereafter use the same known drift and luck without new drops. For a scalar linear read $g_t^\top T_t y_t$ define $W_t=(y_t^\top\Omega y_t)g_tg_t^\top$, adding such matrices for a sum of squared errors. Equivalently a full matrix gradient $G_t$ contributes $G_t\Omega G_t^\top$. For a smooth nonlinear plug-in read this prices its linearization only. In general the posterior mean of the nonlinear target differs from its plug-in read. With $Y$ zero after the last use set
$$
 Y_t=W_t+\tilde U_t^\top Y_{t+1}\tilde U_t,\qquad
 \boxed{\quad \text{excess}=
 \sum_t\frac{x_t^\top D_t\tilde U_t^\top Y_{t+1}\tilde U_t D_t x_t}{s_t} .\quad} \tag{92}
$$
Use the finite $D_t$ recursion in (90). Indeed the changes to the mean are sums of centered orthogonal innovations, each propagated by the later $\tilde U$ factors. Conditional mean optimality leaves exactly the square of this difference. A use at the cut itself costs zero. Replacing all $\tilde U$ by $U$ gives the quadratic part. In particular even $g^\top D=0$ need not protect a paid read. For $C=cI$, $D=d e_2e_2^\top$, $g=e_1$ and $x=(1,1)^\top$, the first changed gain on the paid coordinate is $-cd/[(1+2c)(1+2c+d)]$. This confirms the lead's mechanism. It does not apportion the six observed losses. With adaptive future inputs one cannot generally condition on them and still orthogonalize the innovations. Use (90) on the record or an appropriate conditional bound.

### A limit of the summed price with no chosen horizon

Here is a case in which (92) has a simple answer even though the rows need not be individually balanced. Static facts, no more drops, unit row noise, an exogenous sequence with $H_n=\sum_{i=1}^n x_i x_i^\top$, $H_n/n\to I$. Use bounded positive semidefinite $W_n$ after $n$ rows, with Cesàro average tending to $W$. Let the honest covariance at the cut be $\epsilon C$ and the replacement $\epsilon B$, with fixed positive definite $B,C$ and identical means. These assumptions can hold on almost every realized design, including dense isotropic designs. Expectations below condition on that design. The infinite sum of expected excess **squared** errors has limit
$$
 \boxed{\quad \lim_{\epsilon\downarrow0}\mathcal L_\epsilon(B,C)
   =\operatorname{tr} W\left[\log B-\log C+
        D\log_B[C-B]\right].\quad} \tag{93}
$$
This is the divergence generated by $-\operatorname{tr}(W\log C)$, evaluated at the true covariance from the written one. Neither matrix need commute with the other or with $W$. There is no factor $1/2$ with this loss convention.

**Derivation.** Put $G=\epsilon H_n$, $R_B=(B^{-1}+G)^{-1}$ and similarly for $C$. Conditional mean error covariance at this use, less that of the true filter, divided by $\epsilon$, is
$$
 (I+BG)^{-1}(C-B)(I+GB)^{-1}+R_B-R_C .
$$
Indeed the first term corrects the prior covariance of the error under the gain computed with $B$. The other terms compare matched errors. At scaled time $t=\epsilon n$ this tends to
$$
 (I+tB)^{-1}(C-B)(I+tB)^{-1}
       + B(I+tB)^{-1}-C(I+tC)^{-1}.
$$
The two resolvents in the first term are $O(1/(1+t))$ for all sufficiently large $n$, by factoring through $R_B$. The remaining difference is $R_B(C^{-1}-B^{-1})R_C$, giving the same integrable $O((1+t)^{-2})$ bound for the total. Finitely many initial rows vanish in the sum. On compact scaled intervals the limiting integrand is continuous and the convergence away from zero is uniform. Approximation by step functions and the Cesàro hypothesis thus turn the sum into the integral against $W$. The first integral is $D\log_B[C-B]$ by setting $s=1/t$ in the resolvent integral for the derivative of the logarithm. The other two integrate together to $\log B-\log C$, by integrating to a common finite endpoint first. In fact the integrand also equals
$$
 t (I+tB)^{-1}(C-B)(I+tC)^{-1}(C-B)(I+tB)^{-1},
$$
which is positive semidefinite. With $C=I$, $B=I+\delta D$, the limit is $\delta^2\operatorname{tr}(WD^2)/2+O(\delta^3)$. This dependence on the paid direction survives even perfectly mixed inputs.

**When indifference is right.** For $W=I$ the limit is $\operatorname{tr}(B^{-1}C-I)+\log\det B-\log\det C$, twice the forward Gaussian KL for one answer. In the precision family $aI+B_{\rm slot}^\top B_{\rm slot}$ it is minimized by 339. Indeed align the largest precisions with the smallest true variances by the trace rearrangement inequality, fit those exactly, and put their omitted mean variance on the rest. If $H_n/n\to S\succ0$, use (93) with $C,B$ replaced by $S^{1/2} C S^{1/2},S^{1/2} B S^{1/2}$ and $W$ by $S^{-1/2} W S^{-1/2}$. So $W$ proportional to the evidence Gram per row suffices even for anisotropic evidence, by KL invariance. Mere unpredictability of $g$ is insufficient. Its weighted second moment must match the use in question. In particular, frequent and consequential directions need not coincide.

**A useful middle ground under feedback.** My prediction is that matching between use and evidence also gives a finite upper bound without freezing the design. For one scalar answer assume $W_t\preceq k\,\mathbb E[x_t x_t^\top\mid\text{past}]$ and $\tilde s_t\le s_{\max}$, with predictable $W_t$, same row-generation law conditional on the record, Gaussian calibrated full filter and the same physical drift law for the two filters. Then
$$
 \sum_t\mathbb E[(\tilde m_t-m_t)^\top W_t(\tilde m_t-m_t)]
 \le 2 k\,s_{\max}\,{\rm KL}(\text{full at cut}\Vert\text{written at cut}). \tag{94}
$$
Indeed the one-row predictive Gaussian KL contains the squared predictive mean difference divided by $2\tilde s_t$ plus a nonnegative variance term. The conditional chain rule and data processing bound their sum by the initial divergence. This accounts for two ordinary filters without further approximation. For multiple outputs whiten the common noise, use the squared norm of the vector of prediction differences and the corresponding joint KL. One can charge further drops by the signed discrepancy in (17), not by assuming every pre-drop belief is calibrated. An unknown worst use within this domination class gives a reason to minimize the KL upper bound even though it generally does not minimize the actual paid loss.

### What to write under the limit, and when it fails

For a **spectral** write after a single new row let the $r+1$ active variances be $v_i$ and the remaining $m-r-1$ be $\tau\ge\max_i v_i$. Keep the mean whole. Put $w_i=u_i^\top W u_i$ and $w_0=\operatorname{tr} W-\sum_i w_i$. For a candidate omitted axis $i$ use
$$
 b_i=\frac{w_i v_i+w_0\tau}{w_i+w_0},\quad
 L_i=w_i\log(b_i/v_i)+w_0\log(b_i/\tau). \tag{95}
$$
Retain all other active variances exactly and set the omitted block to $b_i$. Among feasible candidates $b_i\ge\max_{j\ne i} v_j$, minimize $L_i$. A block of zero total weight can use $\tau$ and costs zero. The new scalar precision is $1/b_i$, with retained precision surpluses $1/v_j-1/b_i$. These statistics fit in $O(rm)$ space if the quadratic weights and their trace are available in that space. They use no chosen later length.

To verify (95) in this family, each replaced coordinate contributes $w_j[\log(b/v_j)+v_j/b-1]$ to (93). The derivative of the tail sum has the sign of $b-b_i$, and the linear terms cancel at $b_i$. With background $b$ fixed, exactly fit as many $v_j<b$ as slots permit, since a smaller variance cannot help on an axis with $v_j\ge b$. One can take $b\le\tau$ by lowering any higher background while preserving all useful fits. If a candidate leaves some retained $v_j>b$, the slot capped at $b$ is unused. Switching it to an omitted $v_i<b$ can only improve the price. More explicitly, at an optimum with an unused slot every positive-weight $v_i<b$ is already matched. Then increasing $b$ toward the next unmatched positive-weight variance improves or preserves the cost, until the remaining block can be taken as in (95) or has zero loss. Zero-weight axes can occupy spare slots. Equivalently, for a fixed omitted index include in the tail all other active $v_j>b$ and minimize the resulting piecewise scalar loss. This last version also handles ties. A repeated active eigenvalue permits choosing the least weighted omitted direction within its eigenspace. With isotropic use the answer is 339. Ranking squared distances from an unweighted mean and averaging the rest without payment weights, as in 370, implements a different criterion.

**The finite-ordering rival checked.** With a single use after information $nI$, the price of the same weighted tail is the Jensen gap for $v/(1+nv)$ by (1). For the two tail levels it is
$$
 \frac{w_i w_0}{w_i+w_0}\frac{n(\tau-v_i)^2}
 {(1+nv_i)(1+n\tau)(1+nb_i)} .
$$
Take variances $(1,2,4)$ with weights $(1/4,1,1)$ and one slot. The ratio of omitting 1 to omitting 2 is $(9/10)(1+2n)(1+3n)/[(1+n)(1+17n/5)]$. It is below one at $n=1/10$ and above one at $n=1$. Both weighted backgrounds are feasible. The proxy in 370 instead retains 4, since the three weighted squared distances from $7/3$ are $4/9,1/9,25/9$. That is a signed slot, outside the positive precision family used in (95). Its unweighted replacement of 1 and 2 by $3/2$ is improvable even keeping that signed slot by using the weighted variance $9/5$. No single ordering from the current weights can optimize both finite comparisons in the positive spectral family.

**Limit of the spectral restriction.** For $C=\operatorname{diag}(1,3,4)$, $W=I+(e_1e_2^\top+e_2e_1^\top)/2$, the best spectral one-slot solution is $B=\operatorname{diag}(1,b,b)$, $b=7/2$. Rotate the retained axis toward $e_2$. In (93) the derivative is
$$
 -2W_{12}(1-b)(3-b)\int_0^\infty\frac{ds}{(1+s)(b+s)^2}<0 .
$$
Indeed the derivative in $B$ of the bracket is $D^2\log_B[\dot B,C-B]$. Differentiate the two inverses in the resolvent integral, using $\dot B_{12}=\dot B_{21}=1-b$. Thus (95) is not a global optimizer among freely rotating slots. Equation (93) supplies the full limiting objective. There is no claim that it is exact at a finite covariance or after repeated drops.

**Smallest counterexample for a positive slot budget.** Take $m=3,r=1$, $C=\operatorname{diag}(1,2,4)$, paid weight $W=e_2e_2^\top$. With independent uniformly selected coordinate observations of unit strength on every turn, 339 writes $(1,3,3)$. A paid write $(5/2,2,5/2)$ is feasible and pays zero excess on **every** later use. Indeed no other coordinate affects the posterior on 2. After $j$ observations of 2, the 339 excess is exactly
$$
 (3/(1+3j)-2/(1+2j))^2(j+2j^2)
       =j/[(1+2j)(1+3j)^2].
$$
The expected sum is positive and finite since each positive count lasts three rows on average. Two dimensions with one slot can always be exact. With zero slots two unequal variances already suffice. For dense isotropic inputs scale these two covariances by $\epsilon$. Under (93) the paid write still has limiting excess zero and 339 has $\log(3/2)-1/3>0$. Thus even on a dense, fully exciting sequence the paid write wins for sufficiently small positive $\epsilon$ on that sequence. A deterministic bounded example repeats any orthonormal basis with no zero entries, scaled by $\sqrt{3}$ in dimension three. This is a fact about the observed design, not a sampling prescription. The comparison concerns one drop followed by exact updates.

### Does continual isotropic mixing erase the payment weight?

Even with stationary drift there need not be convergence to an indifferent price. Take dimension $m\ge2$, independent uniform unit inputs $x$ and calibrated covariance $cI$ with $c>0$. Each row is followed by fresh Gaussian drift of covariance $c^2xx^\top/(1+c)$, restoring the prior covariance exactly. This is a specified physical process for an existence calculation. The reader uses its correct, common drift law. Put $\alpha=c/(1+c)$, $s=1+c$, $U=I-\alpha xx^\top$, and use constant weight $W$. For quadratic sensitivity in (92), $U$ is evaluated at the true covariance.

Write $\bar W=I\operatorname{tr}(W)/m$, $W_0=W-\bar W$. The infinite backward mean weight in expectation is
$$
 \mathbb E Y=\frac{\bar W}{1-r_0}+\frac{W_0}{1-r_1},\qquad
 r_0=1-\frac{2\alpha-\alpha^2}{m},\quad
 r_1=1-\frac{2\alpha}{m}+\frac{2\alpha^2}{m(m+2)} . \tag{96}
$$
Indeed the map $Y\mapsto\mathbb E[UYU]$ has these two eigenvalues by the second and fourth moments of the uniform sphere. Both are below one. The expected weight on a traceless component relative to the scalar component is $(1-r_0)/(1-r_1)$, between $(m+2)/(2m+2)$ and 1. Averaging infinitely many later rows need not remove even half of that relative dependence.

**Check on covariance itself.** Consider the sum of the quadratic coefficients of all later losses for a perturbation $D_0=u u^\top$, $\|u\|=1$. Under (90) the next such vector is $Uu$, now shorter. I predict the difference of these summed coefficients between unit directions $u,v$ is a strictly positive multiple of $u^\top W u-v^\top Wv$.

Take any orthogonal unit $v$ for the constants below. Write $z=x^\top u$, $z'=x^\top v$. The new innovation charge in (92) averaged over this row and all its later uses is $\mathbb E[z^2 (Uu)^\top(\mathbb E Y)(Uu)]/s$. The difference between the parallel and transverse eigenvalues of $\mathbb E[z^2(Uu)(Uu)^\top]$ is
$$
 A=\mathbb E[z^2(1-\alpha z^2)^2-\alpha^2 z^4(z')^2]
   =\frac1m-\frac{6\alpha}{m(m+2)}+\frac{12\alpha^2}{m(m+2)(m+4)}>0.
$$
Use the sphere moments of orders two, four and six, obtainable by normalizing independent Gaussians and canceling the independent radial moments. The expression decreases up to $\alpha=1$, where its numerator over the common denominator is $m^2-4$. Hence the strict sign for finite $c$. Subsequent innovation charges propagate the degree-four function $\|u\|^2 u^\top W_0 u$ by the factor
$$
 \eta=\mathbb E\left[\|Uu\|^2\big((u^\top Uu)^2-(v^\top Uu)^2\big)\right].
$$
To see this, $\mathbb E[\|Uu\|^2(Uu)(Uu)^\top]$ has one eigenvalue along $u$ and one on its orthogonal complement by rotations fixing $u$. The trace part cancels against $W_0$, leaving their difference. Homogeneity supplies the factor $\|u\|^4$ for nonunit arguments relative to the normalized direction. Since $|\eta|\le\mathbb E\|Uu\|^4<1$, the series converges. The scalar component also contracts by $\mathbb E\|Uu\|^4$. Thus the difference for **any** two unit starting directions $u,v$ is
$$
 \frac{A}{s(1-r_1)(1-\eta)}(u^\top W u-v^\top W v). \tag{97}
$$
An apparently unpaid direction is not free either. Already $\alpha^2\mathbb E[z^4(z')^2]>0$ charges it for a perpendicular rank-one use. Both the lead's cross-effect and a permanent dependence on the paid direction occur in the same isotropic body. This is a limit of finite-horizon quadratic coefficients. It does not claim uniform Taylor control over infinitely many repeated changes of representation.

### The cost of using yesterday's directions

Let $B_t$ now denote the **actual mean difference** on the shared rows, and $G_t$ the requested matrix gradient there. A fixed-record comparison of two weights needs no independence. Write $P(G)=\sum_t\langle G_t,B_t\rangle_F^2$, where the pairing is Frobenius. For frozen directions $G_0$,
$$
 \left|\sqrt{P(G)}-\sqrt{P(G_0)}\right|
 \le\left(\sum_t\|B_t\|_F^2
       [\|g_t-g_0\|\|y_t\|+\|g_0\|\|y_t-y_0\|]^2\right)^{1/2}
 \tag{98}
$$
for $G_t=g_t y_t^\top$. Apply the triangle inequality twice. For an exact plug-in difference use (87) with the new $y_t$ and old $g_t$ at each time. Otherwise (98) concerns linearized reads. If a drop minimizes $P(G_0)$ over a class on the same design, the excess in root price over the best drop for $G$ is bounded by the sum of the two right sides for those drops, by inserting both frozen prices. The same argument in mean square gives the corresponding expected-risk version. Conditional spread of today's $G$ can be included by averaging the quadratic price with its **joint** law with $B_t$. Only with the relevant conditional independence can one replace its outer product by a separate posterior second moment. This accounts for uncertain facts under a fixed way. It implies no bound on a later change of the way, as the example following (83) shows.

**Recovery.** My prediction for a single wrong drop is summable excess with uniform growth of static information, but a permanent bill if the paid query moves to a direction that stopped receiving rows after the mean changed. In the static case on the actual record, after the single drop from $C$ to $\tilde C$ and no further drops,
$$
 B_n=(\tilde C^{-1}+H_n)^{-1}(\tilde C^{-1}-C^{-1})(m_0-m_n)
$$
where $m_n$ is the full posterior mean and $m_0$ the common initial mean. This follows by subtracting normal equations. It is the **transmitted** error in the read that must decay. Full coverage $H_n\succeq\lambda n I$ suffices for $O(n^{-2})$ expected squared cost with bounded gradients and a square-integrable static prior, since the true posterior mean is bounded in mean square even under predictable feedback. In the coordinate example above, the relevant count $j$ alone suffices, with charge of order $1/(1+j)^2$ after the first measurement. Infinitely many returns can still give a divergent total if the intervening waits grow fast enough.

For a permanent case, use two coordinates, no slot, true covariance $(1,2)$ and the scalar write $2I$ exact on the currently used second coordinate. Observe the first coordinate once with unit noise, then only the second forever. If subsequent use changes to the first, the two gains on its one observation were $1/2$ and $2/3$. The difference in the means now costs $2(2/3-1/2)^2=1/18$ each use forever. A covariance drop by itself before any further observation had changed neither mean. It was the allocation of the intervening miss that could not be undone.

**Proof status.** FactSlope.lean checks the finite-row envelope cancellation, pulling credit back to the regressors, the separable contraction in (88) and scalar (87) from the two forward solves and transpose solve. The Gaussian moments, singularity, stationary derivative, backward recursions, limiting matrix logarithm, writes and movement bounds are hand derivations. No new simulation. The lead's 370 result concerns a different, repeatedly compressed filter. None of (92)–(97) predicts its six numbers.

## After 371. Rivals before calculation

* I predict the move that is locally determined is the displacement of a **stationary policy parameter when a fact is written**. Its scale should come from the policy Hessian and the change of the slope under the posterior update. Hessian and posterior must refer to the same pay. I expect no generic shrinkage from slope variance alone. A Gaussian linear actuator may shrink through the second moment of its physical gain, while the same uncertain slope with known curvature should not. For a softmax, ordinary logit curvature can change sign under a change of coordinates away from stationarity.
* I expect the sum of expected gains from reoptimizing a static posterior objective after each row to telescope, even when the actor determined the data. Under strong curvature this should bound total squared actor movement with no chosen relative step. I will look for a stability result for **one** local correction per row, and distinguish the relation to actual average pay. A joint fit under drift or a projected fit need not have this property.
* For 361 I predict the true derivative has no interior maximum. Correct curvature in probability should be positive. With the two landings pooled and their common factual answer held fixed while the policy moves, I expect even exact optimization to preserve the wrong switch point. A different use of the paid rows, including how the mixture of those two answers changes, should remove it. I will price both.
* For 351 I expect a full simultaneous perturbation on the augmented state to see the pay of learning under a given continuation only where the controlled rows are identified. Variation of the acts alone will fail even at full support if the actor is shared too tightly. I will test the same one-bit law on a class that can represent the optimum but is locally stuck despite variation.

**Sharper rival.** At the three reachable beliefs of 351 I predict the exact stationary pay is a ratio of two affine functions of the departure probability, with a numerator containing products with the endpoint actions. This should let me separate a correct physical slope, a correct augmented slope and a missing feasible improvement direction without doing any lookahead. I will check whether strict local suboptimality survives positive probabilities and full belief resolution.


**Rival for the exact interior break.** I will use logit slopes $(29,16,-64)$ at (prior, high, low) and positive base probabilities $(1/2,1/24,1/32)$. They make the bad slope from leaving the prior cancel the improvement in the endpoint acts. I predict strictly negative curvature because the improvement at low is already saturating. The good endpoint of this one-dimensional actor should attain the full gain in the closure. These numbers specify a counterexample, not a proposed actor.


**Rival for the scale obstruction.** Two recurrent three-act laws can have the same positive first derivative and strictly negative second derivative at the origin of a shared logit, yet have their best finite-probability limits at opposite ends. A triple product of actions should allow that difference without changing either derivative. I will also check a case where the correct denominator is the posterior mean of the physical curvature and a case where there is no physical denominator.

**Rival for the speed bound.** If the objective is the static-law posterior average of stationary gains on a common policy domain, its value at any unaltered way should be a martingale. I expect the total expected advantage of reoptimizing to be at most the initial gap to being told the law. With a uniformly negative Hessian this should bound the total expected squared motion. One correction using the new slope and curvature should then have summable tracking loss under a local small-displacement condition. I will check the residual condition instead of choosing a step.


### Actor curvature is a second read of the same rows

For fixed law $\xi$ write $\rho_\xi(\theta)$ for the stationary pay of a given way on a specified sufficient state. For a posterior $\mu_t$ given the pre-act record, consider
$$
 J_t(\theta)=\mathbb E_{\mu_t}\rho_\xi(\theta).
$$
This is the conditional pay criterion for a **frozen way**. A stationary equation on a sufficient state containing the belief and its actual write can describe an adapting way as well. Applying the physical equation while leaving out the write does not describe that way. Neither interpretation makes one step of a changing optimizer equal to its stationary gain. The following concerns supported derivatives, conditional moments of facts and identities on rows, without sampling laws or rolling out alternative ways.

For one law take the common support and differentiability conditions of (73), and a smoothly solvable bias equation. Let $P,r,d,H$ be the policy transition, mean pay, invariant row and bias. Subscripts $i,j$ denote derivatives in policy parameters. Put $Q_i=r_i+P_iH$. From $(I-P)H=r-\rho\mathbf 1$,
$$
 g_i=dQ_i,\quad (I-P)H_i=Q_i-g_i\mathbf 1,\quad
 d_i(I-P)=dP_i,\quad d_i\mathbf 1=0.
$$
Thus $d_j Q_i=dP_j H_i$ and
$$
 \mathcal H_{ij}=d(r_{ij}+P_{ij}H)+dP_i H_j+dP_j H_i . \tag{99}
$$
Both movement terms are necessary. With score $u_i=\partial_i\log\pi$, arrival credit $z_i=d_i/d$, $v_{ij}=\partial_j u_i+u_i u_j$, and the actual transition residual $B=R-\rho+H(S')-H(S)$, this is equivalently
$$
 g_i=\mathbb E[u_i B],\qquad
 \mathcal H_{ij}=\mathbb E[(v_{ij}+z_i u_j+z_j u_i) B] . \tag{100}
$$
Indeed the two credit terms are $d_i Q_j+d_j Q_i$. All three coefficients have zero conditional mean given the source. For a linear-logit softmax with features $f$, $u=f-\mathbb E_\pi f$ and $v=u u^\top-\operatorname{Cov}_\pi f$. For a Gaussian with mean $D\theta$ and fixed positive action covariance $S$, $u=D^\top S^{-1}(a-D\theta)$ and $v=uu^\top-D^\top S^{-1}D$. With nonlinear logits or mean the corresponding second derivatives also enter. At a deterministic boundary a probability-direction derivative may still exist while the score loses that direction.

Equations (99)–(100) price curvature in pay units, including the movement of landing worth in (89). The last two terms can dominate the sign. No new target beyond the controlled facts and the score moments is needed if they are identifiable. A shared projected fit from (84) need not equal these physical derivatives. Nor does one prefix identify posterior averages over laws with different stationary occupations. To average (99) take the expectation of the **whole** expression, with differentiation under the posterior justified for example by dominated derivatives. Multiplying posterior-mean factors is generally wrong.

### What fixes a move, and what does not

Let $g=\nabla J_t$, $K=-\nabla^2 J_t$ at the current parameter, in fixed identifiable coordinates. The posterior is held fixed during differentiation. For a displacement $h$ the local improvement through second order is
$$
 g^\top h-\tfrac12 h^\top K h
 =\tfrac12 g^\top K^{-1}g-\tfrac12(h-K^{-1}g)^\top K(h-K^{-1}g)
 \quad (K\succ0). \tag{101}
$$
The unique move for this quadratic is $K^{-1}g$. At a constrained boundary use the corresponding feasible quadratic maximum if it exists. With a semidefinite $K$ and a gradient in its range, add arbitrary null vectors to the minimum-norm solution. A positive direction of the pay Hessian or a nonzero slope along a flat direction leaves the unconstrained quadratic unbounded above. Rescaling pay by a positive constant cancels in (101). A nonsingular affine change of actor coordinates preserves the displacement. Under a nonlinear reparameterization the Hessian acquires a gradient times the acceleration of the coordinate change. Away from a stationary point the finite quadratic answer need not be invariant.

The strongest interpretation is the **response to a new row at an old optimum**. For a smooth change of facts or belief, the stationary equation gives
$$
 \delta\theta=K^{-1}\delta_\mu g . \tag{102}
$$
For a fixed family of laws and a Bayesian row with likelihood $L$, the exact change of gradient at the old way is $\operatorname{Cov}_{\mu}(g_\xi,L)/\mathbb E_\mu L$ componentwise. This is an identity for the write, requiring no candidate-law simulation. With stored version probabilities it is just the change of their weighted slope at the same parameter if the within-version slopes are unchanged. Otherwise include the within-version changes. In a linearized Gaussian fact write it contracts the slope sensitivity from (87) or (89) with the actual innovation times its belief gain. The displacement then shrinks with the amount that the row changes the relevant belief. If the change is small and the stationary point remains regular, (102) is the actual first-order change of the optimum, invariant under smooth coordinate changes to that order. One correction with the new curvature gives the bound below. In particular a settled actor need not take a fixed fraction of a gradient on every row.

**Uncertainty alone imposes no caution term.** With a single state, action $A$ of mean $u$ and variance $v$, uncertain gain $b$ of mean $\mu$ and variance $\sigma^2$, pay $b A-k A^2/2$ with known $k>0$ has posterior expectation $\mu u-k(u^2+v)/2$. The optimum in the Gaussian closure is $u=\mu/k,v=0$ at every uncertainty. On the other hand pay $-(b A-1)^2/2$ has the same slope at zero but curvature $-(\mu^2+\sigma^2)$. Now $u=\mu/(\mu^2+\sigma^2)$ and $v=0$ if that second moment is positive. Uncertainty shrinks the move here through physical pay curvature. A posterior on the slope alone is identical in these examples. With $k=\mu^2>0$ even the curvature at the mean fact agrees. Under a strict positive-variance Gaussian restriction the supremum in either example is approached only in the limit. For one-state two-act linear pay and a positive posterior mean contrast, every finite binary logit can likewise improve by increasing it. No finite temperature or positive variance follows.

**Even strictly negative local curvature need not fix a finite change.** Three compulsory phases use independent signs from one shared logit with mean $x\in(-1,1)$. The last pay is $a_1-a_1a_2/4$ in one law and $a_1-a_1a_2/4-2a_1a_2a_3$ in another. The first two phases pay zero. Per three rows the means are $x-x^2/4$ and $x-x^2/4-2x^3$. At zero both have slope 1 and curvature $-1/2$ in $x$, hence identical first and second derivatives in a common logit. The first is increasing throughout. The second attains $3/4$ at $-1$. For $0\le x\le1$ it is at most $\max(x-2x^3)=2/(3\sqrt6)$, and on $[-1,0]$ the only interior stationary point is a minimum. The two best limits are opposite. Higher-order controlled pay, the feasible boundary or another supplied objective is needed for a global choice. A logit Newton step is not an exact solution to this missing information.

### How quickly can the actor follow the write?

Here is an exact budget without separating two clocks. Assume the true posterior on nested histories for a single fixed unknown law and a fixed family of integrable stationary pay functions. The records can be chosen by the changing way. For each old, record-measurable parameter $\theta_t$,
$$
 \mathbb E[J_{t+1}(\theta_t)\mid\mathcal R_t]=J_t(\theta_t).
$$
This follows from the tower law, regardless of which informative rows the actor actually generates. Assume measurable maximizers $\theta_t^*$ with $V_t=J_t(\theta_t^*)$, and an integrable full-law supremum. They are comparison quantities. Consequently
$$
 \sum_{t<T}\mathbb E[V_{t+1}-J_{t+1}(\theta_t^*)]
   =\mathbb E[V_T-V_0]
   \le\mathbb E[\sup_\theta \rho_\xi(\theta)-V_0]. \tag{103}
$$
For a uniform quadratic gap at each new maximum, $V_t-J_t(\theta)\ge m\|\theta-\theta_t^*\|^2/2$ at the preceding maximizer, this bounds $\sum_t\mathbb E d_t^2$ by twice the right side divided by $m$, with $d_t=\|\theta_{t+1}^*-\theta_t^*\|$. It controls movement, not convergence to the full-law optimum. If no diagnostic rows ever occur both sides of the equality may be zero despite a large remaining gap. With a nonnested compressed record, drift of the target or an approximate belief, the sum also contains
$\sum_t\mathbb E[J_t(\theta_t^*)-J_{t+1}(\theta_t^*)]$.
That defect has no general sign. Its positive part must be budgeted. A static posterior on the parameters of a changing body can still obey (103) if the stationary pay functional given those parameters really is fixed.

**One correction per row.** Suppose the maxima are interior and in a shared region with $m I\preceq K_t\preceq M I$, Hessian Lipschitz bound $L$, and valid line segments to each new optimum. Let $e_t=\|\theta_t-\theta_t^*\|$. Use (101) at the old parameter for the **new** objective. Subtract the new stationary equation, integrate its Hessian along the segment and apply the inverse bound. This gives
$$
 e_{t+1}\le \frac{L}{2m}(e_t+d_t)^2 . \tag{104}
$$
For $L=0$ the response is exact. Otherwise if $e_0$ and every $d_t$ are at most $m/(2L)$ and the neighborhoods contain the resulting steps, induction gives $e_{t+1}\le(e_t+d_t)/2$. Hence
$$
 \sum_{t=1}^T e_t^2 \le e_0^2+\sum_{t<T}d_t^2.
$$
The size assumption is a sufficient condition on the actual course. It does not clip or damp a step. There is no slower actor clock here. Each row may move it as far as the updated stationary point moved, to first order. With a residual error in the implemented step of norm $b_t$ add $b_t$ to (104). For example the same local argument with an invariant neighborhood and $e_{t+1}\le(e_t+d_t)/2+b_t$ gives a square-sum bound by the geometric convolution with ratio $1/2$. One must then budget $\sum b_t^2$. In particular the full price of solving projected rather than true slope equations can persist.

Together (103)–(104) give bounded expected **summed posterior stationary loss from tracking** under those hypotheses, by the upper curvature bound $M/2$ times the square sum. For actual pay on a sufficient controlled state, add (81) for the implemented sequence. Bounded normalized physical biases Lipschitz in $\theta$ make the extra absolute expected motion charge at most a constant plus $O(\sqrt{T})$, by Cauchy and $\|\theta_{t+1}-\theta_t\|\le e_{t+1}+d_t+e_t$. This compares with $\sum_t\mathbb E V_t$, and leaves the full-law or Bayes comparison open. If the posterior pay surfaces converge uniformly to a continuous limit on a compact parameter set with a unique maximum, their maxima converge there, and the square-summable tracking errors vanish. This extra identification premise matters. A posterior can settle on a wrong restricted class, or on several indistinguishable laws.

### The 361 switch survives exact optimization of the pooled facts

Write $p=1/4+b/2$ where $b$ is the decision probability of B. On the negative body a completed decision stretch pays $p$ then $-2$ on landing 1, zero on landing 2. Their probabilities are $p$ and $1/4$. Thus the true gain, slope and curvature in $p$ are
$$
 \rho(p)=\frac{-p}{5/4+p},\qquad
 \rho'(p)=\frac{-5/4}{(5/4+p)^2},\qquad
 \rho''(p)=\frac{5/2}{(5/4+p)^3}.
$$
There is no interior concave Newton optimum. The true gain is decreasing throughout and the boundary gain is $-1/6$. These are facts of the return counts. With both landing pay facts identified, or with an identified relation between the decision and total paid return, the strict sign is consistent on that whole interval. A correct probability-boundary optimum then makes no more switches once the sign is uniformly right. There is no assertion that an unconstrained finite logit Newton step would do this.

At the old accumulated $P_n$ the pooled landing fact is $\ell_n=-2R_n/D_n=-2P_n/(P_n+1/4)+o(1)$ almost surely in the notation of 361. If treated as a fixed fact at a changed policy, its implied gain and derivative are
$$
 \widehat\rho(p)=\frac{p+(p+1/4)\ell_n}{5/4+p},
 \qquad
 \widehat\rho'(p)=\frac{5/4+\ell_n}{(5/4+p)^2}. \tag{105}
$$
This derivative has a constant sign for every $p$ on this update. Even maximizing the pooled gain **exactly** in the closed probability interval gives the same end choice as 361, with switching boundary $P_n=5/12+o(1)$. The proof there gives infinitely many switches, limiting B frequency $1/3$, and pay $-1/4$. A policy frozen at the limiting B frequency would also earn $-1/4$. A smooth local method that settles at the zero of this reported derivative has not removed the deficit. The logit version need not have a defined finite maximizing step.

The missing term is $(p+1/4)\ell'(p)/(5/4+p)$, with $\ell'(p)=-(1/2)/(p+1/4)^2$. Adding it to (105) at the current stationary mixture gives the true derivative. At the crossing this is $-9/40$ in $b$, exactly the credit price in 368. The pooled pay is a policy-dependent mixture of two facts. In the alternative return accounting, the observed total pay of the stretch has mean $-p$ and its duration mean $5/4+p$. These two relations can also be identified on a record with both decision kinds recurring, or with the given structural contrasts of 361. A record observing only one unconstrained kind does not in general identify the other. No relative speed of a more accurate fit of the wrong pooled law supplies this derivative.

### What augmenting the state buys in 351

On the single-bit body of 351 the physical optimum with the belief frozen loses exactly $(T-2)/15+1/30$ for $T\ge2$ and zero earlier. This is the count-minimal public state, two acts, two hidden possibilities and known renewal law from that item. On the augmented state let $x,y,z$ be the probabilities of the paid act at the prior, known high and known low, respectively. The stationary masses satisfy $d_1=d_p x/3$, $d_0=2d_p x/3$ by counting arrivals up to renewal. Hence
$$
 d_p=\frac1{1+x},\qquad
 \rho=\frac{x}{15(1+x)}\,(-1+3y-4z). \tag{106}
$$
This is an identity for the pay of a given way. The prior score derivative in probability now depends on the two endpoint reads. For $y=1,z=0$ the derivative at $x=0$ is $2/15$, while for $y=z=0$ it is $-1/15$. Both extensions of the same neutral course agree on every visited row at birth. Thus a correct $F$ on an identified augmented state contains the change of future pay caused by the current way using what the write revealed. It is not the value of an arbitrary improved continuation. A deterministic course can still identify a contrast through shared structure and other lived rows as in 355. Variation in raw acts by itself neither ensures those contrasts nor ensures that the policy class can use them.

**Strict interior trap despite full coverage and an attainable optimal limit.** Use the shared logistic actor specified in the rival above, with $x,y,z$ obtained by adding $(29,16,-64)\theta$ to the respective base logits. All acts have positive probabilities at all three beliefs for every finite $\theta$. Let $q=x/(1+x)$ and $f=-1+3y-4z$. Using $p'=a p(1-p)$ and $p''=a^2 p(1-p)(1-2p)$ at slope $a$ gives at zero
$$
 (q,q',q'')=(1/3,29/9,-841/27),\qquad
 (f,f',f'')=(-1,29/3,-3932/9).
$$
Consequently
$$
 \rho(0)=-1/45,\qquad \rho'(0)=0,\qquad \rho''(0)=-1409/405<0.
$$
All three belief masses are positive, so even exact augmented facts and credit give a strict local maximum. The same actor approaches $x=y=1,z=0$ at positive infinity, with limiting gain $1/15$, a gap of $4/45$ per turn. Neither the lack of actor variation in the data nor a limited best achievable pay explains this gap. It comes from the accessible **local** directions in a shared parameterization. This checks a limitation of stationary policy derivatives, with no act rule based on the value of resolving the bit.

### Which weight the actor supplies for a write

**Rival after the lead's 371 result.** I expect the second moment of the payoff gradient to price an actor error only after weighting by inverse pay curvature. I expect (88)'s fact directions $g_i$, one per component of the policy slope, to occur in that contraction. The actual optimizing move should still use the mean slope. A posterior second moment over the directions themselves may overcharge uncertainty shared by both reads. I will distinguish a change in the maximizing policy from predicting a random law's slope.

Return to a regular interior maximum of the current posterior pay. Write $K$ for the positive pay curvature there, $s=\nabla_\theta J$ for the policy slope and $G_i$ for the fact gradient of its component $s_i$ in common coordinates. This distinguishes $s_i$ from (87)'s **input vector** $g_i$. Suppose a write changes the read of the slope at that maximum by $b$ and changes curvature by $O(\delta)$, with $b=O(\delta)$ and a smooth stable local maximizing branch. The displacement is $K^{-1}b+O(\delta^2)$ by (102). Its loss evaluated on the original posterior pay is
$$
 \tfrac12 b^\top K^{-1}b+O(\delta^3). \tag{107}
$$
For a quadratic with unchanged curvature this is exact. This supplies a metric on errors of the entire slope vector, independent of local actor coordinates. It gives no finite universal price at a flat maximum, at an active probability boundary, or on a switch between separated maxima.

For example let the later error in the common mean facts be $E$, with zero conditional mean and separable covariance $D\otimes\Omega$ in row order. Assume the coefficients and $K$ are given conditional on the same information, and $b_i=\langle G_i,E\rangle_F$ to first order. Then the leading expected price in (107) is
$$
 \boxed{\quad \tfrac12\operatorname{tr}(D W_{\rm act}),\qquad
 W_{\rm act}=\sum_{ij}(K^{-1})_{ij}G_i\Omega G_j^\top .\quad} \tag{108}
$$
Here $D$ is the covariance of the **difference in the mean reads after later evidence**, as in (92). At a drop preserving the mean there may still be a direct change in the slope of an integrated nonlinear objective if its expectation uses the posterior covariance. Include that change in $b$ too. When $G_i=g_i y^\top$ from (87) with a common $y$, (108) becomes
$$
 W_{\rm act}=(y^\top\Omega y)[g_1\ \cdots\ g_k]K^{-1}[g_1\ \cdots\ g_k]^\top .
$$
At one scalar slope with fixed coefficients this is proportional to the proposed $gg^\top$. With many slopes it is a sum of outer products in coordinates whitened by **pay curvature**. The added derivative in (89) can change even its range. In the exogenous one-drop calculation, when the local read and the loss assumptions hold at each use, this is the paid weight to carry into (92) or the average in (93). The same inverse curvature controls the move and the consequence of moving wrongly. It is not generally a posterior second moment of the policy gradient.

An honest conditional average over uncertain *later uses* takes the expectation of the entire quadratic. A simple $\mathbb E[gg^\top]$ suffices with common scalar factors and a mean error covariance independent of those uses. In contrast, if the actor maximizes **posterior expected pay**, its slope is a posterior mean. For a common fact perturbation $E$ of every component law, the derivative of that slope at fixed posterior weights is the **mean** of the gradients $G_{i,\xi}$, before squaring. Changes of version weights add their own derivative. For two equally likely signs with local pay $-\theta^2/2\pm e\theta$, a common change in $e$ changes neither the posterior slope nor its optimum. Averaging the squared law-specific derivatives gives one. Thus the order of averaging matters even with identical curvatures. And an isotropic prior over unknown pay coefficients need not make $gg^\top$ isotropic. The supported actor contrast can always couple only to the first regressor.

There is another exact use of a second moment. For a common fixed quadratic pay curvature $K$, set $S_\xi$ to the law's slope at the old posterior optimum. Conditional on the record the next posterior mean of this slope has mean zero. Completing the square in (103) and applying total covariance gives
$$
 \mathbb E_t[V_{t+1}-J_{t+1}(\theta_t^*)]
 =\tfrac12\operatorname{tr} K^{-1}
 \left(\operatorname{Cov}_t S_\xi-\mathbb E_t\operatorname{Cov}_{t+1} S_\xi\right). \tag{109}
$$
Keep the **old** parameter fixed inside both covariances. This is accounting for the row actually received. Only the part of uncertainty resolved by that row generates expected movement. No payment for a prospective observation has been added to an act. The lead's run 371 supports testing a distinction-sensitive write. It does not by itself resolve the difference between (107), (108) and forecasting a random law's gradient.

### An actual stable feedback course

**Rival for a positive case.** The quadratic example with the physical gain bounded away from zero on the positive side should need no assumption of a separate actor clock or supplied probing. The actor's own conditional optimum should keep every measurement informative. I predict a logarithmic lifetime bound against an agent told the gain, even without Gaussian posterior approximation.

Let the prior on $b$ be supported on $[1,2]$. Each turn has one state and pay $R_t=b A_t-A_t^2/2+\eta_t$ with independent unit normal luck. The actor is the mean in the zero-variance closure of the Gaussian family. On the actual record the posterior over $b$ is the prior tilted by
$$
 \exp\left(b\sum_{i<t} A_i(R_i+A_i^2/2)-\frac{b^2}{2}\sum_{i<t} A_i^2\right).
$$
There are two sufficient sums. Write $m_t$ for its mean. As $K=1$ and $g=m_t-\theta$, (101) has the exact solution $A_t=m_t$ on each turn. It changes the likelihood that supplies the next update. There is no choice of gain for the actor or the evidence. The predictable actions remain between one and two because of the stated physical prior. On $n$ completed rows the observable average of $(R_i+A_i^2/2)/A_i$ estimates $b$ with mean squared error at most $1/n$, since the errors $\eta_i/A_i$ are orthogonal with conditional variance at most one. The posterior mean has no greater integrated squared error. Therefore
$$
 \mathbb E\sum_{t=0}^{T-1} [b^2/2-R_t]\le
 \tfrac12\operatorname{Var}(b)+\tfrac12\sum_{n=1}^{T-1}1/n,\qquad
 \sum_{t<T}\mathbb E(A_{t+1}-A_t)^2\le\operatorname{Var}(b).
$$
The latter follows by posterior martingale orthogonality. The actions converge almost surely to $b$ by bounded martingale convergence and the error bound. The told comparator dominates Bayes, so this is also an upper bound on expected loss against Bayes. This example has a genuine feedback of the act into evidence, but no derivative through occupancy. Its identification argument depends on the physical prior. A symmetric prior with mean zero gives an uninformative zero row forever under the identical local equation.

**Proof status.** ActorResponse.lean checks the balance cancellation in (99), the finite-dimensional quadratic optimum in (101), the telescoping and tracking inequalities of (103)–(104) given their one-step premises, the missing numerator in (105), and the mass-weighted payment and full-support trap arithmetic of (106). The differentiation, statistical assumptions, posterior tower and convergence arguments, regularity and metric interpretations and the stable feedback bound are by hand. The switch limit also uses the count argument in 361. No new simulation.

## After 372. One row of the proposed agent

**Rival before assembly.** I expect the first actor step to fail even with perfect facts. I will check label timing and count the dense matrices.

### 1. From the issued act to the new way

**Silent** means no unique operation follows. At birth, size alone leaves the prior, change and luck laws, feature map, initial way and space allocation **silent**. This is a conditional specification. The posterior minimum and a mean-dependent actor cannot generally be partial optima of one prior-plus-loss scalar under (41)'s coupling assumptions.

**State.** Keep observation, place code, actor $\theta\in\mathbb R^p$, required occupied moments and each live version's probability, scales, whole mean $T\in\mathbb R^{m\times(d+1)}$ and shared certainty $C^{-1}=aI+B^\top B$ ($r$ rows in $B$). Issue the act under $\pi_\theta$. Retain it, score $u=\partial_\theta\log\pi$, source features $\phi$ and controlled input $x$ until pay $R$ and landing arrive. Preserve raw distinctions through pricing. The observed target $y=(R,\phi')$ cannot contain the posterior being computed from that same target. Without a causal landing label sufficient for the read, **silent**.

1. **Versions.** Propagate each law through its change kernel. For Gaussian row noise $\Omega$ and Gaussian coefficients of predictive covariance $C\otimes\Omega$, put $s=1+x^\top Cx$. Multiply predicted mass by its own pre-write density $N(y;T^\top x,s\Omega)$ and normalize. Keep distinct continuing laws. On overflow (64) bounds log loss for one particular merge. General survival is **silent**.
2. **Facts.** Within each version set $k=Cx/s$, $T\gets T+k(y-T^\top x)^\top$, $C\gets C-kx^\top C$. Both lines jointly minimize expected negative log likelihood plus KL to the predictive law (41). Arbitrary unequal drift-to-noise ratios break shared certainty.
3. **Worth and credit.** For each law use identified current occupied moments of controlled facts. Remove constant modes. Set $X=\phi-\langle\phi\rangle$, $D=\phi-\phi'$, $v_i=u_i-\langle u_i\rangle$, $M=\langle XD^\top\rangle$, $b=\langle XR\rangle$, $c_i=-\langle Dv_i\rangle$. Solve $Mw=b,M^\top a_i=c_i$. Read $h=\phi^\top w,z_i=X^\top a_i,\rho=\langle R-D^\top w\rangle$. The stationary value of $\langle v_i R\rangle+a_i^\top b+c_i^\top w-a_i^\top Mw$ gives slope $g_i$. Missing contrasts, singular remaining solve or unavailable current moments are **silent**. Pooled past rows need not describe today's way.
4. **Actor.** At unchanged $\theta$ average slopes and $K_{ij}=-\langle(\partial_{ij}\pi/\pi+z_i u_j+z_j u_i)(R-\rho-D^\top w)\rangle$ under the updated posterior. Require exact sufficient reads, finite moments and $K\succ0$. Set $\delta=K^{-1}g_{\rm new}$, maximizing $g_{\rm new}^\top\delta-\delta^\top K\delta/2$, then $\theta\gets\theta+\delta$. At an old optimum $g_{\rm new}=\Delta g$. This is one local correction (104). The pole after (88) can destroy integrability. If $K$ has a negative eigenvalue, the quadratic is unbounded. With a null direction it is unbounded or nonunique. Here and at an optimum only at infinity the finite move is **silent**.

### 2. What survives the row and what it costs

5. **Certainty.** Preserve $T$. Near a regular optimum, slope error $b$ costs $b^\top K^{-1}b/2$ to second order. For updated-way sensitivities $G_i=\partial g_i/\partial T$ this gives $W=\sum_{ij}(K^{-1})_{ij}G_i\Omega G_j^\top$ under (108), including occupation changes (89). For $G_i=q_i l^\top$, $G=[q_i]$, this is $(l^\top\Omega l)GK^{-1}G^\top$. If the precision surplus fits $r$ slots keep it. Otherwise, in the static, whitened, one-drop limit (93) with fixed linear uses, omit the feasible active axis minimizing (95). Keep the others exactly. Set omitted variances $v_j$ to their mean weighted by $w_j=e_j^\top W e_j$ in covariance eigenvectors. Minimize $\sum w_j\log(\bar v/v_j)$ with retained variances $\le\bar v$. Today's $W$ need not equal the later average. For unknown use, coupled versions, ties and repeated drops the optimum is **silent**. A nonlinear posterior slope can change immediately at fixed $T$, outside this price.
6. **Places.** For candidate cells already sharing the updated actor, refit line 3 per partition. At a settled fit and full act support minimize (74), $\|A-\Pi A\|^2+\|\Pi(A-A_h)\|^2$, in occupied row norm. $\Pi$ averages within cell and act, $A,A_h$ are true and fitted centered advantages. This prices all supported local slopes, including the lost actor direction and surviving credit times miss (73). Code construction, ties, incompatible actors and unseen fine comparisons are **silent**. Carry the surviving state into the next act.

**Lean, 304.** For finite bodies from the same start, let $V$ be best remaining pay given the indicated signal with full retention thereafter, $Q$ its act value and $A_t$ the issued act. On the lived course,
$$
 V_{\rm full}-\mathbb E\sum R_t
 =\sum_t\mathbb E[(V_t^{\rm kept}-Q_t(A_t))+(V_{t+1}^{\rm before\ write}-V_{t+1}^{\rm kept})].
$$
**Hand.** Split the write term only at nested erasures of versions, facts and places. Misreading preserved information, missed learning, tracking and wrong stationary choices enter the act term. **Open.** No general bound by the local prices. **Hand, Lean arithmetic.** Two individually stuck writes lose $D-c$ per cycle (369). A strict full-support local maximum loses $4/45$ per turn (372). These are witnesses inside the bill, never added again.

**Hand, storage.** With $L$ versions keep $O(Lm(d+1+r)+p)$ numbers plus scales, code and occupied statistics. Dense reads need $d^2$ for $M$, $dp$ credits, $p^2$ for $K$, $m^2$ for explicit $W$. Stream sensitivities or store $pm(d+1)$ more. At $m=d=256,p=1536$ the means fit easily. One float32 $K$ takes 9 MiB but dense factorization costs about 1.2 billion operations each row. No cheap full solve follows.

**Weakest line is 4.** One known state, two acts paying 0 and 1, binary logit zero. Slope $1/4$, $K=0$, no finite maximizer. Even exact optimization of 361's pooled landing switches forever at $-1/4$ versus $-1/6$.

## After 374. Rivals before calculation

* Deleting a shared actor eliminates the shared-logit obstruction for a controlled sufficient state with a solved optimality equation. I predict the exact 304 act term still compares to the **fine landing before erasure**, not to correctness of a projected current-policy critic. A local bound should cost one oscillation of fact error plus one oscillation of continuation error, with no switching penalty when evaluated at each actual read. An alternative residual certificate should pay bias motion. I will test exact facts and a strictly improving but still inferior read in two places.
* For a fixed comparison with honest posterior scores I expect the information budget to buy switches weighted by their **new margin**, not their count. A still, single-place, three-hypothesis law with no posterior ties should give recurrent strict switches on its neutral branch under finite total information. I will check the sharp count there and whether even a linear count can occur.
* I predict the exact local price of forgetting is a conditional maximum gap. For binary acts it is a mean absolute margin lost on actual flips, zero away from the boundary for small enough errors. A density at the boundary should give a quadratic formula needing the **joint** law of the margins and the read changes. I will compare it with the smooth interior formula and check that a posterior over a hidden payoff alone need not specify the write price.
* Two hidden states, one code and two actions should suffice for a stationary randomized mapping to beat every stationary deterministic mapping. My rival is that 361 itself is no such example. I will separate a random alternative under a restricted interface from a deterministic reader allowed time or a last-act bit.


**Sharper rival for switching.** I predict even a fixed three-type, time-homogeneous experiment can make the very same posterior payoff contrast switch every turn on a positive-probability path. A hidden phase can change which type is more likely to report zero without changing the conditional expected pay of any act. I will separate this from the strictly iid experiment.

**Sharper rival for the read.** In two places a costly wait on the way to an improved continuation can make the old bias exactly correct for today's way but wrong about tomorrow's best move. For randomization I will use a hidden state equal to the preceding act and payment for changing it. I expect a strictly positive gap on a single-cell interface even if both constant ways are unichain, and will check whether the gap survives a common positive transition floor.


### Deleting the actor, and what "best" means

Finite actions, or compact actions and an upper semicontinuous score, suffice for a maximum. Bounded alone fails even on $[0,1]$ for score $a$ below 1 and zero at 1. A separate policy vector is unnecessary if **optimal** relative worth and the controlled landing law are available at a sufficient state. If a policy is greedy at every state for its own exact bias and a common gain, its policy equation is the optimality equation. Summing its inequalities along any way proves optimality up to bounded endpoints. The shared-logit obstruction of 372 goes away. Evaluating the present way by (84) and solving that nonlinear optimality equation remain different operations.

**Exact facts, exact old bias, every row type known.** At 0 the first act pays zero and reaches 1 with probability $1/4$. The second pays $-1/4$ and reaches 1 with probability $3/4$. Otherwise remain at 0. At 1 both acts return to 0 and pay zero or one respectively. The first acts everywhere have gain and bias zero. Simultaneous greedy improvement with that exact bias keeps the first act at 0 and changes at 1. This strictly improves the gain to $1/5$. The optimal gain is $2/7$, with $H(0)=0,H(1)=5/7$. The still wrong act at 0 costs $3/28$ in the optimality equation. All comparisons can be known from prior rows. A finite life can pay for unfinished improvement even without aliasing or missing comparisons.

### The moving act bill

Use 304 on the actual course with $S_t$ everything available at decision including current fits, $U_{t+1}$ the **fine** successor consisting of that signal, act and observed row, and $Z_{t+1}$ the landing argument of the read, possibly including a write. Include any necessary write randomness in $U$. Given the present signal let $r_t(a)$ be honest mean pay and $P_t^a$ the conditional law of $U$ under that act. The finite-life reference $V^+_{t+1}$ retains everything from $U$ onward. Write
$$
 Q_t(a)=r_t(a)+P_t^a V^+_{t+1},\qquad
 \hat q_t(a)=\hat r_t(a)+\hat P_t^a h_t,\qquad
 \Delta_t=\max_a Q_t(a)-Q_t(A_t).
$$
The first score is only for accounting. The issued act maximizes the second, with any common offset canceled. For $\operatorname{osc}$ the range over acts set
$$
 F_t(a)=r_t(a)-\hat r_t(a)+P_t^a h_t(Z)-\hat P_t^a h_t,\qquad
 L_t(a)=P_t^a[V^+_{t+1}-h_t(Z)].
$$
At every occupied decision, even with new fits every row,
$$
 0\le\Delta_t\le\operatorname{osc}_a(F_t+L_t)
 \le 2\epsilon_{r,t}+2\epsilon_{P,t}\operatorname{span}(h_t)
        +\alpha_t\operatorname{span}_U(V^+_{t+1}-h_t(Z))=:B_t. \tag{110}
$$
Here $\epsilon_r$ is maximum absolute mean pay error, $\epsilon_P$ maximum total variation between the two laws of $Z$, $\alpha_t=\sup_{a,b}{\rm TV}(P_t^a,P_t^b)\le1$ on $U$, and TV is the supremum over events. Often $\alpha_t=1$ since $U$ includes the act. Subtract the errors on the best and chosen acts, use the fitted preference, then the TV bound for a bounded function after subtracting its minimum. Two fitted scores can tie with opposite true pay errors, requiring the factor two. With a positive smallest suboptimal gap $\gamma_t$, also $\Delta_t\le B_t 1_{\{\gamma_t\le B_t\}}$. Unavailable comparisons require a separate allowance for the best minus best identifiable score as in (38).

With the same start as 304,
$$
 V_{\rm full}-\mathbb E\sum_{t<T}R_t
 =\sum_{t<T}\mathbb E[J_t^{\rm write}+\Delta_t]
 \le\sum_{t<T}\mathbb E[J_t^{\rm write}+B_t],\qquad
 J_t^{\rm write}=V^+_{t+1}(U_{t+1})-V_{t+1}^{\rm kept}(S_{t+1}). \tag{111}
$$
The write term is nonnegative **in expectation**. The act terms use actual visits and charge no separate actor tracking. The continuation error includes loss of distinctions if $h_t$ lives only on $Z$, mismatch to the optimal continuation and any terminal mismatch. An exact fit to the present policy's kept-state worth is insufficient. For a valid scalar average equation on these signals use its reference bias and restore the endpoint as in (19). No independence of fits from past rows is needed. Errors on acted rows alone cannot certify comparisons to unissued controls.

**A truly pathwise alternative.** Suppose the reference and the reads use one sufficient controlled state, with a common scalar optimal gain $\rho_*$ and stationary comparator. All functions are in common coordinates. For a pre-row $h_t$ let $T h_t=\max_a(r^a+P^a h_t)$ and $f_t=T h_t-h_t$. Write $l_t$ for the gap of the issued act under those true one-step scores with that same $h_t$. Put $\eta_t=R_t+h_t(S_{t+1})-(r^{A_t}+P^{A_t}h_t)(S_t)$. Direct summation gives
$$
\begin{aligned}
 T_{\rm life}\rho_*-\sum_{t<T_{\rm life}}R_t
 =&\sum_t[\rho_*-f_t(S_t)+l_t-\eta_t]+h_{T_{\rm life}-1}(S_{T_{\rm life}})-h_0(S_0)\\
 &+\sum_{t=1}^{T_{\rm life}-1}(h_{t-1}-h_t)(S_t). \tag{112}
\end{aligned}
$$
The first difference is at most $\operatorname{span}(f_t)$ by averaging the Bellman inequality under a stationary optimal occupation. Also $l_t\le 2\epsilon_{r,t}+2\epsilon_{P,t}\operatorname{span}(h_t)$. The noise has mean zero conditional on the full past under the sufficiency hypothesis. A realized life can differ from its mean even with perfect choices. If a fixed reference bias is used for the telescope instead, the motion term disappears and its error enters (110). Equation (112) avoids the unknown reference bias at the cost of measuring global residuals and actual bias motion. It is an alternative to (111), not an extra charge on top of it.

### What replaces a motion budget for jumps

Fix one place and one comparison as the record grows. For scores $q_t(a)$ let $V_t=\max_a q_t(a)$ and $a_t$ be an adapted maximizer. The cost of staying with the preceding maximizer on the next comparison is $m_t=V_{t+1}-q_{t+1}(a_t)$. Exactly, on any sequence,
$$
 \sum_{t<T}m_t=V_T-V_0-\sum_{t<T}[q_{t+1}(a_t)-q_t(a_t)]. \tag{113}
$$
For a fixed target $q_t(a)=\mathbb E[Y_a\mid\mathcal R_t]$ under nested records, the last sum is a martingale with mean zero. Thus the expected sum of new switch margins equals $\mathbb E[V_T-V_0]$, at most $\mathbb E\max_a Y_a-\mathbb E V_0$. The same upper inequality holds for submartingale scores, for example a supremum over fixed contingent continuation payoffs for each act, at a **fixed** problem and remaining length. Indeed use the old contingent comparison after refinement. This does not make a moving-policy fitted bias or the same state's shrinking remaining-life problem a submartingale. For arbitrary fits the additional upper charge is the sum of the negative parts of the conditional drifts on the old winners.

For one fixed hidden law label $\xi$ and scores averaging fixed functions $Y_a(\xi)$ in a common interval of length $B$, the initial-to-final expected increase is at most $B\sqrt{I(\xi;\mathcal R_T\mid\mathcal R_0)/2}$ by TV, Pinsker and Jensen. Let $n_t=q_t(a_t)-q_t(a_{t+1})$ denote the old margin. On each change, $m_t+n_t$ is the change of the contrast between those two acts. Its oscillation across label values is at most $2B$, hence
$$
 \sum_{t<T}\mathbb E(m_t+n_t)^2\le 2B^2 I(\xi;\mathcal R_T\mid\mathcal R_0). \tag{114}
$$
This follows by summing posterior-to-prior one-row KL via the chain rule. Finite switch counts follow for margins bounded away from zero, for example divide (114) by the squared lower bound on their sum. One can take a fixed-place subsequence of bounded stopping times for the same martingale scores. Comparing actions on *different* visits to different places admits no such bound even at a constant known law.

**Strict switches with only three iid hypotheses.** A fixed type has observation mean $0,+1/2,-1/2$ respectively. Each row supplies an iid sign $X$ at that mean and pays $aX$ for $a=\pm1$. Either act discloses $X$. Give the two nonzero types prior odds $2:3$ and total mass $\delta\in(0,1)$. Their posterior odds are $(2/3)3^{\sum X}$. No posterior tie ever occurs. The preferred sign changes at the crossings of the edge $0\leftrightarrow1$ by the partial sum. Under the null this is a simple symmetric walk, giving infinitely many strict changes almost surely. The expected count to age $T$ is asymptotic to $\sqrt{2T/\pi}$ on that branch. Indeed at each age the crossing probability is half the probability of being at 0 or 1, only one of which has the right parity. Use the central binomial estimate and sum. Under either nonzero type the expected count is finite by exponential tails. The total information in the whole life is at most the initial entropy of the three types. The true null has a tie, but the changing posterior does not.

**Linear count in a fixed time-homogeneous body.** Keep the same prior and mean contrast. The null always reports $X=0$. For the other two types use a phase bit that toggles deterministically each turn from a known start. The probability $p$ of zero is $(1/2,1/4)$ in the two phases for the positive type, reversed for the negative. Otherwise report the type's sign times $(1/2)/(1-p)$. This keeps the mean $Y_a=\pm a/2$ unchanged across phases. The same fixed posterior comparison therefore applies at every turn. On the null path the odds go from $2:3$ to $4:3$ and back forever. The expected number of strict switches is at least $(1-\delta)T$ while the total information tends to zero with $\delta$. The excess cost of the switches is small because every two zero reports multiply the nonzero unnormalized masses by $1/8$. This example uses one hidden dynamical phase, whereas the preceding example has no phase. Neither requires a tie convention or a changing unknown parameter.

**Rival without a true tie.** Even if the unknown type is either $+\epsilon$ or $-\epsilon$ with no zero type, I expect order $1/\epsilon$ strict switches on average for at most one bit of information. Take iid signs of those means, $p=(1+\epsilon)/2,q=1-p$ with $0<\epsilon<1$, and prior odds $\sqrt{q/p}$. The crossing is again the edge $0\leftrightarrow1$. On the positive branch the walk hits 1 surely, then returns to 0 with probability $q/p$ on each excursion, by the two-boundary hitting formula followed by sending the upper boundary to infinity. Thus the expected total crossings are $1+2q/(p-q)=1/\epsilon$. On the negative branch each departure from 0 eventually reaches 1 with probability $q/p$, followed by a certain return. The expected count is $2q/(p-q)=1/\epsilon-1$. Here each fixed body settles almost surely. An information-only bound uniform in the margins still fails.

### A payment weight for greedy reads

**Immediate use.** On one specified comparison let $F$ denote the information before erasure, $C$ the retained part, and $Y_a$ a fixed payoff including a common continuation. If $q_F(a)=\mathbb E[Y_a\mid F]$ and $q_C(a)=\mathbb E[q_F(a)\mid C]$, then the conditional price for a maximizer $a_C$ of the retained comparison is
$$
 \mathbb E[\max_a q_F(a)\mid C]-\max_a q_C(a)
   =\mathbb E[\max_a q_F(a)-q_F(a_C)\mid C]. \tag{115}
$$
For two acts let $D=q_F(1)-q_F(0)$ and $\bar D=\mathbb E[D\mid C]$. The price is $(\mathbb E[|D|\mid C]-|\bar D|)/2$. Equivalently it is the probability that the retained winner loses on the fine comparison times the conditional mean absolute fine gap when that happens. This convention handles ties in either read. If the coarse reader is approximate, the right side is still the cost of its choice, with the left maximum replaced by $q_C$ evaluated on its choice. There is no need to observe two rewards on the same random transition for the identity. Identifying the comparisons still needs coverage or a fact law.

**A whole write.** I predict that summing just the first flip understates 304 even for completely honest conditional beliefs. For the full remaining-pay comparator the act value at the coarse signal need not be the conditional average of the fine act value. The latter retains a fine distinction on subsequent turns. At a coarse maximizer $a_C$,
$$
 \mathbb E[V_F\mid C]-V_C
 =\underbrace{\mathbb E[V_F-Q_F(a_C)\mid C]}_{\text{current choice}}
 +\underbrace{\mathbb E[Q_F(a_C)\mid C]-Q_C(a_C)}_{\text{continuing information}} . \tag{116}
$$
Both terms are nonnegative because a fine reader can ignore the distinction. With a fair bit erased before one compulsory zero-payment row and a later unit payment for reporting it correctly, there is no current choice and the second term is $1/2$. The same price can be read across later comparisons. Fix **one** actual course measurable on the coarse information after this one erasure. For comparison retain all subsequent observations on both sides, taking exactly the same acts on exactly the same observations. Let $\Delta^F_j,\Delta^C_j$ be the two remaining-life act deficits at those signals. Then
$$
 \mathbb E[V_F-V_C]=\sum_{j\ {\rm remaining}}\mathbb E[\Delta^F_j-\Delta^C_j]. \tag{117}
$$
Subtract the two Bellman telescopes. Pay cancels. For a course optimal on the coarse signals the second deficits vanish, making the whole price a sum of lost fine margins. On a general record the subtraction matters. Further erasures in the comparison signals need their own write terms. Equations (115)–(117) are accounting identities, not a rule for choosing acts by the consequences of obtaining information.

**A local matrix when one exists.** Let a plug-in error change a fine binary score gap $D$ to $D+\epsilon Z$. The exact cost on that comparison is $|D|$ times the indicator of choosing the wrong sign. I predict a term of order $\epsilon^2$ at regular crossings, but no universal quadratic expansion at a discrete boundary. With joint density $p(d,z)$ continuous at $d=0$ for almost every $z$ and $\int z^2\sup_d p(d,z)\,dz<\infty$, integrate $|d|p(d,z)$ between $0$ and $-\epsilon z$ in either order of endpoints. Then
$$
 \mathbb E[|D|1_{\{D(D+\epsilon Z)<0\}}]
   =\frac{\epsilon^2}{2}\int z^2 p(0,z)\,dz+o(\epsilon^2). \tag{118}
$$
The integral follows by rescaling the interval and dominated convergence. If the perturbation is a linear fact error $Z=\langle G,E\rangle_F$, with $G$ the **difference** of the two score derivatives, and the conditional error has zero mean and covariance $B\otimes\Omega$ given the comparison and $G$ up to the boundary, the leading term is $\epsilon^2\operatorname{tr}(B W)/2$, where
$$
 W=f_D(0)\,\mathbb E[G\Omega G^\top\mid D=0]. \tag{119}
$$
Use the continuous boundary limit. With many discrete acts sum pair contributions at **top** ties when triple crossings contribute $o(\epsilon^2)$, for example bounded errors and bounded joint densities of two gaps giving $O(\epsilon^2)$ probability of a triple near-tie. A fixed strict gap instead gives exactly zero loss for sufficiently small bounded errors. A true tie between two acts itself costs zero for switching between them. A coarse tie that hides opposite fine gaps can cost first order in their magnitude. The exact margin formula remains valid without a density or matrix.

**Interior and face.** For a smooth strict interior act optimum with $K=-\partial^2_{aa}q\succ0$, an error $b$ in the act derivative costs $b^\top K^{-1}b/2$ through second order under the regularity in (107). Thus (108) applies in act dimension, with $G_i$ the fact derivative of the act derivative. At a strictly active fixed vertex a small gradient perturbation inside its normal cone can cost nothing. But a boundary is not necessarily a vertex. On the unit disk with true score $a_1$ and fitted score $a_1+\epsilon a_2$, loss is $1-1/\sqrt{1+\epsilon^2}=\epsilon^2/2+o(\epsilon^2)$ at a moving edge. At a fixed smooth active face use the constrained curvature on tangent directions when regular. Even on $[0,1]$, $q=-a^2/2$ with a small added linear term gives loss $(\epsilon_+)^2/2$ at zero. In general neither an ordinary inverse nor a density of discrete ties describes every edge.

For a known current use, identified scores and a specified write experiment, (115) needs only the joint conditional law on that use. For a covariance-only drop preserving the mean, a linear plug-in read cannot change **now**. Pricing later errors requires how the actual input rows transmit the covariance change into mean changes (90), the joint law with future margins, and any change of continuation as in (116). A posterior over today's hidden payoff does not supply those quantities. Even an arbitrarily uncertain common payoff offset may have zero influence on a contrast. No general replacement of (108) by a matrix of posterior sign probabilities follows.

### Smallest stationary mixture advantage

In 361 the true gain decreases in $p$ throughout the available interval. A mixture is not better than the best constant act there. The limiting mixture was the result of a wrong comparison. The following smaller example gives a genuine mixture advantage on a restricted code.

Take two hidden signs $S=\pm1$, one public code and two acts $a=\pm1$. From either state the next sign equals the act with probability $3/4$, opposite otherwise. Pay $1_{\{a\ne S\}}+1_{\{a=+1\}}/4$. Nothing from the row, including pay, time, parameter movement or previous issued act, may bypass the stipulated single code into the next decision. The law can be known. Every transition has both outcomes with probability at least $1/4$. For a stationary one-code randomized law of positive-act probability $p$ with fresh independent choices, the stationary probability of a positive hidden sign is $1/4+p/2$. Thus
$$
 \rho(p)=p(3/4-p/2)+(1-p)(1/4+p/2)+p/4
        =41/64-(p-5/8)^2. \tag{120}
$$
The better deterministic constant earns $1/2$, the other $1/4$, and the best mixture earns $41/64$, a strict advantage of $9/64$ per turn. The limiting gain is independent of initialization. One hidden state in a time-homogeneous Markov body would make the rate affine in the act probabilities, and one act cannot give such a comparison. This is minimal in those counts. The comparison does not recommend adding random choices.

The qualifier **stationary one-code** is essential. An accessible time parity or last-act bit gives a deterministic alternating sequence with mean $3/4+1/8=7/8$. More generally for any fixed finite life, a randomized mapping over a finite code can be averaged over advance independent tables of acts by time and code, leaving at least one deterministic time-dependent table as good in expectation. The table and clock need not fit the memory. If the honest sufficient belief about the hidden state is part of the allowed read, the previous act already changes that belief here. The example is then no longer a single-cell comparison. It is a price of the stationarity and memory restriction, not a general advantage over exact belief control.

**Proof status.** GreedyRead.lean checks the act and lifetime inequalities given contrast bounds and 304, the switch and later-value telescopes, margin comparison, alternating posterior mass arithmetic, binary flip price, conditional split (116) given the retention inequality, mixture pay and the two-place numbers. ControlledForgetting.lean supplies the original finite 304 result. The policy and conditioning interpretations, TV and information inequalities, probabilistic counts and limits, density and smooth expansions and the minimality argument are by hand. No simulation.

## After 375. Predictions before derivation

1. Recurring belief states will not be sufficient. I expect a useful class when supported rows identify *controlled* mean pay and landing at every decision through a common law, including rows of scarce actions, and the return from one decision to the next forgets enough of its starting point. I predict a one-record bound with no unknown value error from a flow comparison or a factored return identity. I will try to make an early compulsory or immediately favorable row teach the continuation at another recurring instance without ever planning in a fitted world. For noisy bounded rows I expect at worst order $\sqrt T$ on a covered fixed-dimensional class, and a smaller order away from ties. I will keep the comparison to Bayes distinct from comparison to a told parameter.
2. At a closed birth record that gives exactly the same likelihood to two possible continuations, neither evidence nor the write prices on that record can break a strict preference that never leaves. I predict the smallest failure is one public place and one hidden bit with a safe row that never reveals it. I will distinguish the necessary condition on the birth **read of the law** from an honest prior on physical facts that is already correct. A mistaken prior need not be the reason for the failure.


**Sharper rival for the upper bound.** I will separate the public times of successive decisions from what an act changes between them. If their timing and the next public problem are autonomous, a fitted bias on the intervening belief states should need only an observed pay and transition equation stopped at the next public decision. I predict a comparison to an agent told the shared body law, yet still ignorant of each new hidden bit, will upper bound the loss to Bayes. Conditional forecast KL on the actual occupied rows should control all propagated errors under an explicit domination of the missing comparisons by the lived ones. I expect the propagation to need an extra overlap test if a future visit is estimated before its data arrive.

**Sharper rival for the lower bound.** In a family with just two nearby possible shared landing laws, suppose an immediately favorable kind of offer occurs with a small fixed positive frequency. It should eventually identify the right sign on all offers. I predict the greedy read still loses order $\sqrt T$ to Bayes in the worst member, even with the correct prior, all comparisons covered and no compression. I will seek a polynomial lower certificate for the value, without prescribing any informative acts or comparison schedule. The still simpler absorbing birth case should lose linearly without that favorable kind.


**Chosen proof test.** I predict the error of a tail fit frozen at the decision can be bounded with the actual subsequent row information, even though the posterior changes before those rows occur. For a common independent exit of chance $\delta$, summing the discrepancy of later and decision-time posteriors should cost at most $1/\delta$ times the total row information by counting how many times each increment survives. For a two-type posterior $p$, I will test $p^2-1/8$ as a lower value certificate. I predict conditional variance of a single Bernoulli update suffices to verify it where the current mean is negative.

### A life of recurring offers with a common continuation law

**Result.** There is a class with a single evolving record, a finite memory independent of the length of life in exact numbers, and worst-case expected loss $\Theta(\sqrt T)$ **against Bayes** for the greedy read. This holds with genuine uncertainty about the landing of a belief and no term for unknown continuation quality. The lower bound is for that read, not for every agent. The comparison agent is Bayes itself. There is no positive lower bound against it for an unrestricted class of agents containing it.

**Class.** There is a fixed unknown type $\xi$ with a proper prior. It governs all rows, and all evidence for it survives across offers unless lost by the write. Finite support suffices. Use the following hypotheses.

* At each decision a public offer $x$ arrives. For each available act $a$ there is a known payment offset $b(x,a)$ and a shared controlled row class $j=j(x,a)$. Conditional on $\xi$, the law $K_{\xi,j}$ of the remaining pay and the landing $z$ depends only on $j$. This is a property of the bodies under comparison. It is not a procedure for choosing a feature map. Total one-row payments are in $[-1,1]$.
* The landing includes the **local posterior summary** of a hidden variable of the problem. It can be a function of the actual sensor and pay, with additional raw evidence included in the row law for updating the common type. On the intervening rows this summary and the public place form a finite sufficient state $z$ given $\xi$. These rows have either compulsory acts or a common immediate maximizing response identifiable from $z$. Conditional on $\xi,z$ their later state law is independent of that response. Denote the observed row law including pay at this response and next state by $K_{\xi,z}$. A wrong implementation of that response is not assumed free. This theorem uses the common maximizing response. One can also allow a known act-dependent recoding of observations leaving the later law unchanged.
* There is at least one intervening row. After each such row an independent public event with chance $\delta>0$ brings the next offer, otherwise the intervening law continues. These events are independent of the other row innovations, type and actions. The offer sequence is autonomous, for example an observed exogenous Markov chain, with fresh draw conditional on its public past independent of the type and the remaining record. Thus the law of the **times and public contexts of all decisions** is the same for the comparison and the reader. No return to the simulator's initial state, intervention on the process, or restart of any estimate is made. The chance $\delta$ is physical and common across the class. There is no discount or chosen length.
* Given the shared type, the next offer needs no private carry from the preceding one. No more than one decision **affecting subsequent evidence or state rewards** is made between successive offers. The shared type may still be learned on any intervening row. This control restriction, not recurrence alone, is what removes circular policy evaluation. The class does not include arbitrary chains of decisions affecting each other's costs or holding times.

**Reader.** Carry the current observed state including $z$ where present and the posterior weights of the common versions. For each observed row multiply by its own conditional likelihood and normalize. Include the issued act in the conditioning. Use the same posterior means of the observable pay and landing laws throughout. In particular, for an issued decision update using the landing of the **local** summary, not a target involving the common weights that are being updated. This separates two beliefs without adding an independent worth target. A point mass or an exact sufficient count can replace an already identified version. No candidate grid, fictitious visits or sampled body is used. For $L$ possible types and $m$ intervening states, a supplied finite-law family needs $L$ weights plus the local state, with at most an $m$ by $m$ solve for the read. For a small body these are just finite sums. The model family and prior are data of the Bayes problem. There is no claim of identifying a useful family from size alone.

At a decision use the current factual means $\tilde r,\tilde P$ on the intervening rows. Here $P$ contains only transitions still intervening, hence row sums $1-\delta$. With a compressed write require that the represented law remains a mixture in this class. Read
$$
 (I-\tilde P)\tilde h=\tilde r,\qquad
 \tilde q(x,a)=b(x,a)+\tilde r_j+\tilde P_j\tilde h . \tag{121}
$$
Here $P_j$ is the distribution of the first landing, of mass one. The act is the maximizing read of these pay and landing facts. The inverse is the ordinary linear worth read of the intervening rows, as in 340. There is no maximization inside it. Indeed it is just the paid moment equation on those rows with the next offer as the common reference. An additive average rate and the next-offer level would shift the two readings by quantities common to all acts, since the exit and next context laws agree. Old decision frequencies never enter this equation. The belief updates on every actual row, including while the answer is delayed. Equation (121) is a plug-in read, not a Bayes prediction of the nonlinear inverse or an evaluation of alternative information purchases.

This gives one way in which common short evidence can pay over long stretches. On a chain with compulsory intervening rows, the pay law at one state and the transition law at another need not be observed on the same stretch. Their moment equations propagate the information to a common starting comparison. If similar problems share only a name but not the controlled laws, the following bound does not apply.

### The bill with observable row indices

Put $H=1/\delta$ and $D=1+H$. A block is one offer and the intervening rows before the next. Let $i(t)$ be the decision starting the current block, $k_t$ the row class actually occupied ($j$ or $z$), $\mu_t$ the full posterior just before the row and $\bar K_{t,k}=\mathbb E_{\mu_t}K_{\xi,k}$. The reader may carry a compressed $\tilde\mu_t$ and hence $\tilde K_{t,k}$. Define
$$
 \begin{aligned}
 I_T&=\sum_{t<T}\mathbb E\,{\rm KL}(K_{\xi,k_t}\Vert\bar K_{t,k_t}),\\
 W_T&=\sum_{t<T}\mathbb E\,{\rm TV}^2(\bar K_{i(t),k_t},\tilde K_{i(t),k_t}),\\
 E_T&=\sum_{t<T}\mathbb E\,{\rm TV}^2(K_{\xi,k_t},\tilde K_{i(t),k_t}).
 \end{aligned} \tag{122}
$$
$I_T$ is conditional forecast excess log loss on actual rows, equal to information about the type by the chain rule. It is at most the prior entropy for discrete types. $W_T$ is a **write discrepancy on those same row classes**, comparing two factual forecasts made at the block's start before either saw the later rows. It is zero for the exact common posterior. It is bounded by half the sum of the corresponding posterior KLs by data processing. It is not asserted equal to 304's exact write term. $E_T$ measures all factual errors of the decision-time read on later occupied rows. These are expectation bounds, not requests for the reader to know the true type or store another filter.

For each arriving offer index $i$ condition just **before** seeing the public draw, including the current common posterior. Let $p_{ij}$ be the conditional probability that the actual read uses row class $j$ and $c_{ij}$ the probability that some available act uses $j$. These are frequencies over the given offer law. Require $c_{ij}\le\kappa p_{ij}$ when $p_{ij}>0$, $\kappa\ge1$. Count the missing opportunities by
$$
 U_T=\mathbb E\sum_{i<T:\,{\rm offer}}
 \Pr_x\{\exists a:\ p_{i,j(x,a)}=0\mid\text{past before offer}\}.
$$
This conservative remainder concerns facts with no exposure under the current read anywhere in the current context distribution. They might have had exposure in the past. A fixed public subset on which a row type is always used gives coverage for it immediately. For iid offers with minimum positive atom $\alpha$, a deterministic reader has $\kappa\le1/\alpha$ on its exposed classes. There is no inverse probability of an artificially varied act. The comparison errors for a shared class must be the same across offers given this past. In particular no unaccounted dependence of the fitted class law on the new offer is allowed.

For all $T$ and exact local summary, let $\mathcal L_T$ be the difference between Bayes expected total pay on the full record and expected pay of the read. Then
$$
 \boxed{\quad
 0\le\mathcal L_T\le
  2H+2D U_T+4D^{3/2}\sqrt{\kappa T(E_T+H)},\qquad
 E_T\le \tfrac32 D I_T+3W_T .
 \quad} \tag{123}
$$
Equivalently add separate square-root bills using $3W_T$ for writing, $3DI_T/2$ for visited facts and $H$ for the unfinished stretch. If the smallest strictly suboptimal **whole-block** gap given the type is at least $\gamma>0$, replace the square-root term in (123) by $16\kappa D^3(E_T+H)/\gamma$. With finite entropy, exact writes and no missing classes this is bounded uniformly in the life length. The numerical constants are upper bounds.

**Proof, comparison and propagation.** Give a comparator the common type but no extra information about the current local hidden variable. This can only increase its expected pay above Bayes. At fixed type $h_\xi=(I-P_\xi)^{-1}r_\xi$ is the expected total intervening payment at the common optimal responses. It is bounded by $H$ as is $\tilde h$. With type known, later public context and duration independent of the act, the best whole-block mean dominates the conditional mean of every strategy in that block. This comparison remains valid when Bayes changes future actions to exploit learning. Both agents face the same law of arriving contexts through time $T$. Replacing a truncated last block by its full mean costs at most $H$ in expectation per agent by the remaining geometric duration. This is an endpoint estimate, not a simulated continuation.

Write $e_j$ for the true minus read whole-block mean for class $j$ at this decision. Public offsets cancel. Put $d_k=r_{\xi,k}-\tilde r_k+(P_{\xi,k}-\tilde P_k)\tilde h$. The exact error equations are
$$
 h_\xi-\tilde h=d+P_\xi(h_\xi-\tilde h),\qquad
 e_j=d_j+P_{\xi,j}(h_\xi-\tilde h).
$$
Each $|d_k|\le 2D\,{\rm TV}(K_{\xi,k},\tilde K_k)$ by the range of pay plus next read, zero read on exit. For class $j$ the error is consequently a sum of these residuals weighted by expected visit counts starting with that offer, of total mass $D$. Weighted Cauchy gives
$$
 e_j^2\le4D^3\,\mathbb E_{\xi,j}\sum_{\rm block}
             {\rm TV}^2(K_{\xi,k_t},\tilde K_{i,k_t}). \tag{124}
$$
Here and below (124) need only be applied to **issued** classes. There is no comparator visitation assumption on inaccessible tail states.

Conditional on the type and the pre-offer past, the whole-block deficit $\Delta$ is at most $|e_{\rm best}|+|e_{\rm issued}|$ by the fitted preference. Where every compared class is exposed, its conditional second moment with that indicator is at most $2\sum_j(c_{ij}+p_{ij})e_j^2$ over exposed classes, at most $4\kappa\sum_j p_{ij} e_j^2$. This step uses autonomy of the context draw. Apply (124) only after this transfer. Sum over offer times, charging at most $H$ for unobserved squared TVs after the last observed row since each is at most one. This proves the bound $16\kappa D^3(E_T+H)$ on summed covered squared deficits. Cauchy with at most $T$ offers or $\Delta\le\Delta^2/\gamma$ gives the two rates. Uncovered offers cost at most $2D$ each. The argument uses the information reaching the read on the issued record only.

**Proof, moving facts.** Split the distance in $E_T$ at $\bar K_{t,k_t}$ and $\bar K_{i(t),k_t}$. The first squared distance sums to at most $I_T/2$ by Pinsker. The third sums to $W_T$. For the middle, contraction of TV under a row kernel bounds the distance by $\operatorname{TV}(\mu_t,\mu_{i(t)})$, even on a data-selected class. Sum expected squared distances using
$$
 \sum_{t<T}\mathbb E\,{\rm KL}(\mu_t\Vert\mu_{i(t)})\le H I_T. \tag{125}
$$
Indeed the log posterior ratio of the realized type from the decision to just before row $t$ is the sum of earlier row log likelihood ratios in that block. Conditional expectation given the observed history is the KL on the left. A completed offer innovation appears in at most $H$ later rows on average. An intervening innovation appears in at most $(1-\delta)H$ later rows on average. Conditional on the earlier **observed history before the innovation**, the expected multiplicity is independent of the innovation and type, by the common independent exit law and the remaining length of life. Exit indicators themselves cancel in the likelihood ratio. Hence even though individual log ratios are signed, their weighted expectation is the nonnegative conditional information times that expected multiplicity. This proves (125) without conditioning on an adaptive future design. Pinsker and $(x+y+z)^2\le3(x^2+y^2+z^2)$ give (123). If exit depends on pay or on the type, this proof of (125) cannot just be reused.

### A covered lower bound to Bayes, not to the told law

**Rival for a nontrivial summary.** I expect the lower bound even when both the scale of the later payment and the frequency of an informative landing are uncertain at birth. A first completed stretch should identify the scale but need not say anything about the landing frequency. I will condition the lower certificate on such an actual first stretch.

Take $\delta=1$, so there is one intervening row. The two stationary unknowns are independent. The pay scale $b$ is equally likely $1/2$ or 1. A sign $\xi$ has probability $p_0=2/5$ of being positive. The active class has an informative landing with probability $\lambda_\xi=(1+\epsilon\xi)/2$, $0<\epsilon\le1/2$. Each offer has an independent fair local sign $S$. On an informative landing the observed signal discloses $S$, otherwise it is blank. The passive class always gives a blank. Thus $z=\mathbb E[S\mid\text{signal}]$ takes values $-1,0,1$. At the intervening row the act is a sign $a$ and the payment is $baS$. It discloses the scale and the local sign for either act. Given the local posterior, the fitted mean pay is $\bar b\,a z$. The unresolved tie has no effect on inference or expected pay. No extra observation has been added to obtain information.

Public offers are iid of three kinds. The passive immediate pay is zero. Active immediate pay is $+1/2,-1,-1/2$ on the favorable, unfavorable and ordinary kinds, of probabilities $\alpha,\alpha,w=1-2\alpha$, respectively. Here $\alpha=1/8000000$ is fixed for the entire family. The small number only makes the lower-bound constants easy. It is an exogenous population frequency. The first two kinds give strict opposite greedy choices for every posterior because the mean later payment advantage lies between zero and $3/4$. Consequently both row classes have $p_{ij}\ge\alpha$, even at birth, and actual informative landing outcomes recur. The uncertainty in the landing law is learned by the observed active-row likelihoods. The unknown intervening pay is learned from its actual pay rows. A single stretch identifies $b$. All subsequent stretches still share the uncertain landing frequency. The prior has at most four atoms and (123) is $O(\sqrt T)$ uniformly in $\epsilon$.

On the event of a first ordinary offer and $b=1$, probability $w/2$, the greedy first choice was passive, since the posterior mean intervening pay increment was strictly below $1/2$. At its end $b$ is known and $p=p_0$ unchanged. To lower bound the gap it suffices to consider the conditional remaining problem there. The full Bayes value is at least the value of keeping the original first stretch and taking the optimal continuation. On all other records the optimal continuation cannot be worse. No comparator was told $b$.

**Value certificate.** For $n$ remaining offers with scale known to be one subtract the expected contribution of favorable offers at the active mean and zero on unfavorable offers, namely $n\alpha(1/2+\bar\lambda)$ with $\bar\lambda=(1+\epsilon(2p-1))/2$. Divide the remainder of the full Bayes value by $w\epsilon/2$ and call it $U_n(p)$. The benchmark being subtracted is affine in the posterior. It is not assumed that Bayes must take the same acts on the extreme offers. The optimality inequalities give $U_n(p)\ge0$ by induction using the extreme payments and the available zero ordinary contribution. For a second inequality use the active contribution to the ordinary maximum. The favorable term has the same posterior update $p'$ as the active ordinary term. The unfavorable zero term keeps the old prior. Hence for $n\ge1$,
$$
 U_n(p)\ \ge\ 2p-1+(1-\alpha)\mathbb E U_{n-1}(p')+\alpha U_{n-1}(p). \tag{126}
$$
Here $p'$ is the posterior after an active row. The held type is the only unresolved variable. The likelihood gives
$$
 \mathbb E p'=p,\qquad
 \mathbb E(p'-p)^2=\frac{4\epsilon^2p^2(1-p)^2}{1-\epsilon^2(2p-1)^2}.
$$
This lies below $\epsilon^2$ and is at least $16\epsilon^2/81$ on $[1/3,2/3]$.

Set $g(p)=p^2-1/8$. For every $n$,
$$
                 U_n(p)\ge n g(p)-4/\epsilon^2. \tag{127}
$$
For $n\epsilon^2\le4$ or $g\le0$ this follows from nonnegativity. Otherwise apply (126) to the preceding lower bound. It suffices that $g-(2p-1)\le (1-\alpha)(n-1)\mathbb E(p'-p)^2$. The left side is $(1-p)^2-1/8$, nonpositive from $p=2/3$ onward. Else $g>0$ gives $p>1/3$. The left side is at most $4/9$ and the right side at least $(1-\alpha)3(16/81)>4/9$. This proves the certificate without a schedule or an act selected from an information price.

**Greedy upper certificate on the same scale.** The difference in the two ordinary reads is $\epsilon(2p-1)/2$ by the observed-law pay and landing equations. Until the posterior first reaches $1/2$ only favorable offers change it. The stopped posterior is a bounded martingale with expected summed squared increments at most $n\alpha\epsilon^2$. On hitting, its squared displacement is at least $1/100$. Thus the hit probability is at most $100 n\alpha\epsilon^2$. Before a hit the normalized ordinary gain is zero. After a hit it is at most one per future offer in conditional expectation, since the next public kind is independent. The two extreme contributions match the subtracted benchmark in expectation. The greedy normalized excess is therefore at most $100n^2\alpha\epsilon^2$.

Take any integer $n\ge1600$, $T=2(n+1)$ and $\epsilon^2=400/n$. Then (127) gives at least $n/40$ at $p_0$, while the greedy normalized value is at most $n/200$. Restoring the first-stretch probability and the normalization,
$$
             \mathcal L_T\ \ge\ (w/2)(w\epsilon/2)(n/50)
                         =w^2\sqrt n/10 . \tag{128}
$$
This is a worst-member rate with a fixed offer distribution and two increasingly close possible landing laws. The reader has the correct prior on each member. For a fixed positive separation the gap version of (123) is bounded in $T$. One cannot infer square-root growth forever on a single separated body.

### Birth, and why recurring places are insufficient

**In the same class.** My rival for removing exposure is a linear loss on two unknown landing laws even when all factual likelihoods and local posterior writes are exact. Keep only ordinary offers and known scale one. Now $\lambda_\xi$ is 1 or 0 with birth chance $2/5$ of 1. Every passive stretch has exactly the same likelihood under both. The active immediate mean is $-1/2$ and its fitted landing contribution is $2/5$. The passive comparison is zero. Thus every actual stretch is passive, the global posterior stays fixed and the same unresolved local state recurs. There is no lost observation at a write. For $n$ full stretches the reference value is
$$
                    V_n=\max(0,n/5-3/10). \tag{129}
$$
Indeed a first active stretch, if any, separates the types by its landing. Its expected total is $-1/10$, and each later stretch has optimal expected contribution $(2/5)(1/2)=1/5$ before averaging over the two resolved continuations. The bound is attained in the value recursion, whose other branch is $V_{n-1}$. This loss equals the Bayes advantage over the locked read. The unexposed class in (123) is real. In contrast, if the prior already puts more than half its mass on the informative type the comparison is strict in the other direction. That is a **different** population. Changing an honest prior on the first population would be unjustified.

**Minimal public interface.** Collapse to one public place, a permanent fair hidden bit, neutral pay zero, other pay $+1$ or $-2$ according to the bit. For a read with exact physical facts frozen at their posterior mean, or an unlearned zero continuation on unvisited resolutions, the latter comparison is $-1/2$ forever. On the neutral record the posterior and every occupied likelihood are exact. There is no state merge, covariance drop, lost score direction of an occupied distinction, supported Bellman miss or local gain from switching under that read. It does **not** have zero 304 act loss or zero comparison error against the unknown optimal continuation. No counterexample is possible if those too are required to vanish. The exact total loss to Bayes is
$$
                    \max(0,(T-2)/2).
$$
At any first nonneutral row the expected pay is $-1/2$ and every later row has expected optimal contribution $1/2$ after resolution. This is the one-place stationary physical special case of the persistence comparison following (43). One act cannot disagree, and one known latent possibility removes this learning issue. If a common scalar average equation is required even **after** resolution, the permanent example can have different class gains. The one-public-place renewal body of 351 avoids that issue and gives $(T-2)/15+1/30$ at $T\ge2$.

**Necessary birth condition.** In a time-homogeneous reader without a bypass, consider the closed set of records generated by a strict current preference. If all these observations have identical likelihood under the disputed laws, there can be no revision of their odds from this record alone. If the complete read state is unchanged and that preference is strict, induction makes departure impossible. In a larger recurrent set there must be an accessible change in the comparison, through another context or a linked law whose likelihood differs, or a birth read already allowing departure (equality also needs a tie convention). For the one-place fixed neutral state this last condition is literal. Its prior score difference including the *represented* continuation cannot be negative. In the permanent example this means the mean landing contrast represented at birth must be at least $1/2$, strictly more for a tie-independent escape. This is a condition on a proposed read, not a bonus to install. Mere positive posterior mass on the better possibility fails. In particular the physical prior above is already correct.

If the bit is instead fresh on every nonneutral use, the entire neutral record and first nonneutral payment law agree, yet the latter course can only lose in expectation. With no birth distinction between these two laws and probability $q$ of any departure by $T$, loss is at least $(1-q)(T-2)/2$ under persistence for $T\ge2$ and $q/2$ under freshness. A fact about **how a resolution persists and can be used** is missing. On the covered offer class another kind of problem supplies the disputed landing fact on actual visits. This explains exactly what this class obtains from recurrence and what it still assumes.

### Charging each erasure once

**Rival for tightening the write term.** The discrepancy $W_T$ can count a forgotten fact on every future visit even if later rows cannot expose it. I predict that keeping all information only **within** the currently priced stretch in the accounting, then charging one entropy loss when it ends, gives another bound with no lifetime multiplier on the lost bits. I will separate the error of interpreting the surviving code.

Take a finite type. Introduce a comparison signal $F_t$ for analysis only. At an offer this contains the actual stored state, including the current public state. Within the stretch keep this signal and all subsequently observed rows until the next offer. Track the actual row index for the conditioning. The code and any permitted act inputs are functions of this signal. Include private coins independently if necessary. Include the public memory needed for the autonomous context law and assume the new offer contributes no extra type information conditional on that public memory. Let $\nu_t=\Pr(\xi\mid F_t)$ and $\nu_t^+$ be its update through the observed row. At a new offer $F_{t+1}$ reduces the preceding fine signal to what the agent really kept. No erasure need be made at an unfinished terminal stretch. Define
$$
 \begin{aligned}
 J_t&=\mathbb E\,{\rm KL}(\nu_t^+\Vert\nu_{t+1}),\\
 C_T&=\sum_{t<T}\mathbb E\,{\rm TV}^2(K_{\nu_{i(t)},k_t},\tilde K_{i(t),k_t}).
 \end{aligned}
$$
Here $K_{\nu,k}$ is the row mixture. Between offers $J_t=0$. At returns it is exactly the information about the shared law lost in reducing the accumulated signal to the actual next code. It includes any information lost *during* the stretch that remains lost at return. This use of one block charge requires the sufficient local state and common optimal intervening responses in (121). Forgetting needed to choose intervening actions would otherwise need its own bill.

Conditional Bayes updating from each $F_t$ gives a row information equal to the drop in conditional entropy of $\xi$ from $F_t$ to the fine successor. The increase to $F_{t+1}$ is $J_t$ by nested conditioning. Summing gives exactly
$$
 \sum_{t<T}\mathbb E\,{\rm KL}(K_{\xi,k_t}\Vert K_{\nu_t,k_t})
  =H(\xi\mid F_0)-H(\xi\mid F_T)+\sum_{t<T}J_t .
$$
The proof of (125) uses a nested history **only within each stretch**. Repeating it there gives the alternative to the second bound of (123),
$$
 E_T\le\tfrac32D\left[H(\xi\mid F_0)+\sum_{t<T}J_t\right]+3 C_T. \tag{130}
$$
An honest interpretation of the actual code at offers makes $C_T=0$. A lossless but misread record can instead have zero $J_t$ and positive $C_T$. Substitution into (123) charges the square root of $T$ times the cumulative erased information under the same root, not the number of subsequent occasions on which an old erasure can still be detected. These entropy charges upper-bound a pay bill together with exposure and factual errors. They are not separately identical to 304's pay charges. No comparison signal or entropy tally is required in the reader.

**Rival for the concurrent version measurement.** In the current hc_alike_v1.py I expect the priced determinant of a pair to differ both from the full moment-matched Gaussian and from the actual isotropic background written, if the difference in the two means has components in both spaces. A rank-one update has a cross block and a uniform redistribution of its trace changes its determinant. I will check a three-coordinate pair before interpreting a measured forecast difference as a payment price.

The three-coordinate check is exact. With equal masses, identity component covariances, retained direction $e_1$ and mean difference $(2,2,0)$, the full covariance is $I+(1,1,0)(1,1,0)^\top$ with determinant 3. The pair-ranking expression in hc_alike_v1.py multiplies the two block determinants to give 4. It drops the off-block part of the rank-one term. The isotropic tail actually written gives $\operatorname{diag}(2,3/2,3/2)$ and determinant $9/2$. Ranking the written covariance would use that same averaged tail variance to the tail dimension power. None of these log scores is a measurement of (115)–(117). Also, clipping a retained variance 1 to a tail of $1/10$ in two dimensions ignores the constrained common optimum $11/20$. The per-part in-loop CPU timers around asynchronous CUDA calls do not measure separate device times. The peer confirmed these qualifications. I have not measured their effect on the reported runs.

**Stronger recurrence rival.** I predict the lock (129) survives even when **all local posterior values** occur infinitely often, by letting the passive row also disclose the local sign sometimes but at a known frequency independent of the disputed law.

Specifically take the passive disclosure chance $1/4$, retaining the active chances 1 and 0 and initial type probability $2/5$. The passive read is $1/4$ versus $-1/10$. Its rows show each $z=-1,0,1$ infinitely often almost surely. Neither the sign nor the occurrence of disclosure gives any evidence about the active frequency. The shared-type belief stays at its prior. Relative to always receiving the passive mean, the first active comparison has mean $-7/20$. Once the type is resolved, the high type has a per-offer advantage $1/4$ and the low type zero over passive. The exact gap over $n$ offers is consequently $\max(0,n/10-9/20)$. Recurrence of all local belief values, and even exact intervening worth at each of them, do not supply an unobserved controlled landing contrast. The example does not claim visits to every possible posterior over the **global** law.

**Proof status.** RecurringOffers.lean checks the visit-weighted residual inequality (124), the two-error and exposure transfer to squared deficits, the squared-distance and multiplicity bounds in (123)–(125), and the entropy telescope in (130) given the row balances. It checks the central posterior variance inequality, the finite induction (127) under the normalized value inequalities and posterior moment premises, the constants in (128), and the three counterexample value recursions. By hand are the identification of those premises with the physical laws and the Bayes comparison, conditioning on the adaptive record, survival accounting, information and martingale arguments, the final Cauchy and endpoint bounds, and the implementation review. No new simulation. The $\sqrt T$ comparison keeps type entropy, expected duration and coverage ratio bounded independently of $T$. It is a worst-case result for the exact greedy read on that restricted class, with no corresponding claim for arbitrary controlled changes of the next problem.

## After 377. Predictions before derivation

I choose the second wall. The relevant test is whether a newly written belief about a shared unknown changes which unresolved problems will pay later, and whether this can be learned from completed experience without controlling for information. A comparison between two distributions of visits alone would assume that this state and its read already exist.

1. I expect that reading a sufficient posterior for a recurring unknown can remove 376's square-root **within each recurrence**. There can still be a square-root loss across recurrences from an uncertain *common* law. I predict bounded loss in a fixed finite controlled class with exposure, strict gaps and a recurrent physical chance of a new problem. In that class acts should be able to change the next belief, the future comparisons and the length of exposure to the present unknown. I will try to obtain this with no simulated continuations, by feeding actual paid continuations or individual lived successor values back into the read. I expect recurrence without exposure to fail even there.
2. A lock like (129) should survive recurrence of many unknowns when the records actually used are independent of the disputed comparison. A fresh unknown drawn many times does not by itself change the posterior about that comparison. I predict a linear bill on a single fixed population, and a distinction between a missing common law and an unseen use of an otherwise known law.
3. If every version is wrong, I expect excess conditional log loss to the **true conditional distribution**, including its approximation error, still to control bounded-pay errors on covered rows. A difference of two log scores should not even order mean error. I predict that the appropriate alternative is a proper squared score on pay plus next worth (or the needed conditional moments), scored before observing the row. Its irreducible term can change when the worth, context distribution or action changes. I will check what is and is not identified by 377.

**Sharper rival.** I will use the exact accumulating moment fit of the rows actually played, including their old acts. A new unknown is a physical change of subject, with probability at least $\delta>0$ given any row, and not a timeout. I predict that for every fixed exposed finite-state class with nonzero minimum strict gap the greedy read makes only finitely many expected mistakes, even when $\delta$ is tiny and the holding time depends on actions. The point to break is that its fitted worth evaluates the historical mixture of actions, not a greedy policy. My proposed proof uses the small change over a short *proof interval* of that empirical linear solve and the sign of its average residual. No such intervals will be used by the reader. I will also test a family with shrinking gaps at the common-law level.

**Revised rival after expanding the update.** I expect an almost componentwise monotone worth even with a changing policy. The historical solve cannot have a negative optimality residual beyond its factual error, while the nonnegative inverse multiplies the newest residual. Harmonic visit counts should then contract the largest remaining deficit. For a bounded density of near-ties I predict this crude polynomial contraction improves itself to $O(\log T)$ cumulative loss without any gap threshold in the agent, by a second application of the historical solve to the squared local margin cost. I will check the latter in mean square, not only with high probability.

### Learning worth on the recurring posterior, with decisions throughout

**Result.** There is a controlled class in which one accumulating read of the rows actually taken has **bounded** expected loss to Bayes with a fixed strict gap, and **$O(\log(1+T))$** loss with a bounded density of near-ties. The local unknown can persist for many offers. Decisions can change its posterior, which future problems arrive, and when it is replaced. Every row can have a consequential choice. No optimal continuation, counterfactual visit frequencies or model iteration appear in the bound. The constants need not be small. In particular this is not uniform in the time a subject lasts, the coverage constants or the number of distinguishable posteriors.

**Class and actual reader.** Fix an unknown common law $\xi$ for the life. Work conditionally on this law for the proof. Require the following uniformly to average over the common prior.

* Before the fresh offer on each row there is a finite observable state $s$ including the posterior summary for the current subject. Its update must be available from the actual observations without knowing $\xi$. Given $\xi$, that state must be sufficient even against an observer of the full past. Examples include repeated hidden bits with public disclosure, or a finite set of posterior levels generated by common likelihood ratios. A change in the unknown law that changes the meaning of those summaries without any observable correction is outside the claim.
* Conditional on $s$ the fresh context $x$ has fixed law $D_s$. It specifies available acts from a finite set and observed pay offsets $b(s,x,a)$. After subtracting the offset the unknown conditional mean pay $r_{sa}$ and next-state law $P_{sa}$ depend only on $(s,a)$ given $\xi$. Pay and offsets are bounded. The rows need not have independent noise, only the stated conditional means and laws given the past. Next states include the **actual landing of the posterior**. Assume $P_{sa}\ge 2\lambda\nu$ for some probability law $\nu$ and $0<2\lambda\le1$. For example every act has a common chance of an independent replacement, and some acts can also end the current subject early. This is a comparison hypothesis. Neither $\lambda$ nor $\nu$ is given to the read.
* For every needed pair the number of observations before $t$ exceeds $\alpha t$ except with probability at most $C\exp(-ct)$ for sufficiently large $t$, for some $\alpha,c>0$. This concerns frequencies of **issued acts**. It suffices to have a uniform positive conditional chance of each pair somewhere in every fixed-length block, by a bounded martingale estimate on disjoint blocks. Natural compulsory contexts, or different offers sharing the same controlled law on which that act already wins, can supply exposure. Contexts alone do not ensure state visits. No variation is added by the learner. A separate estimate at a never tried row is unnecessary when it is identifiable from a common row class after subtracting known offsets, as in 376.

On the actual record keep the counts, mean offset-corrected rewards and landing frequencies per controlled row. Also keep the per-state mean of **total** pay and landing frequencies over all actions actually used there, written $\bar r_t,\bar P_t$. Solve just the empirical policy equation of that record,
$$
 \hat\rho_t\mathbf 1+h_t=\bar r_t+\bar P_t h_t.
 \tag{131}
$$
The usual centered solve (84) in a complete basis is equivalent. A constant in $h_t$ is immaterial. Read greedily from the fitted payment including the fresh offset and the fitted mean next worth. The new row updates both sets of means. There is no stored policy, replay, or solve under an improved hypothetical policy. This is one pass with $O(|S|^2|A|)$ numbers for the table and one state-sized linear solve. Exact sufficient counts can replace the table under sharing. The guarantees hold for **any** birth choices, singular-prefix behavior and tie resolution satisfying the stated exposure and conditional sampling premises. They do not conjure a unique birth rule on a missing comparison. All irregular prefixes will be charged below. The usual empirical means suffice even if no parametric version is true.

**Why a common-law comparison works.** In the proof only, set $R_{sa}=P_{sa}-\lambda\nu$, with nonnegative entries and mass $q=1-\lambda$. Define the analysis operator
$$
 (\mathcal T h)(s)=\mathbb E_{x\mid s}\max_{a\ {\rm available}}
           [b(s,x,a)+r_{sa}+R_{sa}h].
$$
It is monotone and contracts sup norm by $q$. Denote its unique fixed point by $h_*$, with $\rho_*=\lambda\nu h_*$. These satisfy the ordinary average optimality equation because the subtracted term is common to all acts. They are never computed by the agent. For the issued act write $\ell_t$ for the true deficit from the maximum in this expression at $h_*$ and the observed context. Summing the conditional Bellman differences for Bayes and the reader from the same start gives
$$
 0\le V_{\rm Bayes}(T)-\mathbb E\sum_{t<T}r^{\rm paid}_t
 \le\mathbb E\,\operatorname{span}(h_*)+\sum_{t<T}\mathbb E\ell_t . \tag{132}
$$
Indeed even a full-record agent told $\xi$ has a nonnegative deficit on its own visits and at most the endpoint span in the difference of terminal biases. The shared type need not be identified globally. It suffices to learn its controlled conditional moments. This argument permits different future visits, including visits to different belief states. The proof will control the right side of (132), without feeding $h_*$ into the reader.

### Why the historical solve corrects its own continuation

Normalize (131) in the proof by subtracting $\lambda\nu$ from each empirical state transition row and solving
$$
 h_t=G_t\bar r_t,\qquad G_t=(I-\bar P_t+\lambda\mathbf 1\nu)^{-1}.
$$
This just picks an additive constant whenever the subtracted rows are nonnegative. On those prefixes $G_t$ is nonnegative, dominates $I$ entrywise and has row sums $1/\lambda$. In particular $\|h_t\|_\infty$ is bounded by a constant $B$ that bounds $\|h_*\|_\infty$ too. In estimates off these regular prefixes use a bounded surrogate (zero, say) and charge an arbitrary action error. The surrogate is only in the proof.

Fix $N$. Except for probability $C_1\exp(-c_1\sqrt N)$ the following facts hold simultaneously for all $t\ge N$, enlarging constants for small $N$. Counts are at least $\alpha t$, empirical transitions dominate $\lambda\nu$, and errors in all controlled comparisons at any $\|h\|\le B$ are at most $C t^{-1/4}$, with norms henceforth sup norms on states. This follows by bounded martingale concentration for count-weighted residuals of rewards and each successor indicator and the assumed count tails. For domination only the positive coordinates of $\nu$ need checking. The mean of the true context maximum on old visits to each state also differs from its population mean by at most $C t^{-1/4}$ uniformly on that ball. For this last statement use indicators of the source before drawing the fresh context, a mesh of spacing $t^{-1/4}$ in fixed dimension and Lipschitz continuity in $h$. The polynomial mesh size and prefix union are absorbed in the stretched exponential. The same argument for the **chosen** rows only needs reward and indicator martingales since the dependence on $h$ is linear. No independence of $h_t$ from the old observations is used.

Let $f_t=\mathcal T h_t-h_t$. On this event
$$
 f_t(s)\ge-Ct^{-1/4}\quad\text{for every }s.
 \tag{133}
$$
The empirical equation averages the old **issued** actions at that state. On each old context their true conditional answers evaluated at today's $h_t$ are bounded above by the maximum there, regardless of how poorly those actions were chosen. Apply the uniform bounds. Monotonicity or contraction then gives $h_t\le h_*+Ct^{-1/4}\mathbf 1/\lambda$ componentwise. This is the one-sided fact needed below. Evaluation of the historical mixture need not approximate evaluation of the current way.

For $s=s_t$ and $N_t(s)$ its number of previous visits, subtraction of the two empirical systems gives exactly
$$
 h_{t+1}-h_t=
 \frac{G_{t+1}e_s}{N_t(s)+1}
 \left[r^{\rm paid}_t+h_t(s_{t+1})-\lambda\nu h_t-h_t(s)\right].
 \tag{134}
$$
Here $e_s$ is the unit source vector. The inverse identity and change of one row give $\|G_{t+1}-G_t\|\le 2/[\lambda^2(N_t(s)+1)]$ in maximum row-sum norm. Replacing $G_{t+1}$ by the predictable $G_t$ in (134) thus costs $O(t^{-2})$. Before seeing the fresh offer, the bracket has conditional expectation at least $f_t(s)-Ct^{-1/4}$ by the greedy comparison and the fact errors. Hence the conditional drift of coordinate $j$ in the predictable version is at least
$$
 \frac{1_{\{s_t=j\}}}{t+1}[f_t(j)]_+-Ct^{-5/4}.
$$
Use (133), nonnegativity and the unit diagonal lower bound on $G_t$. To apply concentration, zero the predictable multiplier on prefixes where the count or inverse bound fails. Also use the bounded surrogate on such prefixes. The resulting centered martingale increments are bounded by $C/t$ on **all** histories. A maximal exponential bound using $\sum_{t\ge N}t^{-2}\le C/N$ controls every partial sum from $N$ by $O(N^{-1/4})$ with the same type of exceptional probability. Intersect the events only after this argument. For $u\ge n\ge N$,
$$
 h_u(j)-h_n(j)\ge \sum_{i=n}^{u-1}
    \frac{1_{\{s_i=j\}}}{i+1}[f_i(j)]_+-B_N,\qquad B_N=C N^{-1/4}.
 \tag{135}
$$
This is near-monotonicity on the actual adaptive record, not in a separate fixed-policy experiment.

Let $d_t=\max(0,\max_j(h_*(j)-h_t(j)))$. For $m=\lceil 2n/\alpha\rceil$ choose $j$ attaining a positive $d_m$ (otherwise the bound below is automatic). Then for $n\le i<m$, (135) gives $d_i\le d_n+B_N$ and $h_i(j)\le h_m(j)+B_N$. Thus $f_i(j)\ge d_m-q d_n-2B_N$. The harmonic mass of visits to $j$ in the interval is at least $(\alpha m-n)/m\ge\alpha/2$. Writing $a=\alpha/2$, (135) yields
$$
 d_n-d_m+B_N\ge a(d_m-q d_n-2B_N),\quad
 d_m\le\left(1-\frac{a\lambda}{1+a}\right)d_n+2B_N .
 \tag{136}
$$
The same argument works at any $m\ge2n/\alpha$. These intervals are solely a proof device. For any fixed $\eta>0$, iterate a fixed number of times sufficient to reduce the initial bound $2B$ below $\eta/3$. Taking $N$ proportional to the final age with a sufficiently small fixed proportion makes room for those iterations. For large ages the summed $B_N$ terms and the upper error from (133) are below the remaining tolerance. Consequently
$$
 \Pr(\|h_t-h_*\|>\eta\text{ or irregular prefix})\le C_\eta\exp(-c_\eta\sqrt t).
 \tag{137}
$$
The constants can deteriorate sharply with $\eta,\lambda,\alpha$. If all nonzero act gaps are at least $\gamma>0$, a sufficiently small fixed $\eta$ and sufficiently accurate facts ensure a maximizing choice. The residual probabilities are summable. This proves bounded expected total loss in (132). No smallest gap is needed by the reader. Ties of truly equivalent best acts do not count as mistakes.

### A smooth distribution of comparisons buys the faster rate

Suppose for every state the chance over its fresh context that the smallest **strictly positive** gap at $h_*$ is at most $b$ is bounded by $L b$ for all $b>0$. No positive gap means no mistake is possible on that context. For example bounded densities of all available pairwise offset differences suffice by a finite union bound. This is a property of the world, not a smoothing of the reader.

Write $E_t=\|h_t-h_*\|$ using the bounded surrogate, $u_t=\|E_t\|_{L^2}$ and $A_t$ for the maximum absolute error of any controlled conditional mean answer on the ball of radius $B$. The controlled error uses the residual reward and landing estimates only. It is independent of the *current* fresh draw given the prefix and state. Enlarge $A_t$ by a fixed error allowance on irregular prefixes. Then $\|A_t\|_{L^4}\le C/\sqrt{t+1}$ by bounded martingale fourth moments or integrating the fixed-age concentration bound with linear count lower bounds. No mesh is needed for this finite vector of moments. Conditional on the state and record before the fresh draw, indicated by a subscript minus, an erroneous choice costs at most $2(A_t+E_t)$ and requires a strict gap at most that size. Thus
$$
 \mathbb E_-[\ell_t]\le4L(A_t+E_t)^2 . \tag{138}
$$

To improve (137), evaluate the actual historical moment system once more, now at the fixed $h_*$. On regular prefixes
$$
 h_t-h_*=G_t\left[\bar r_t+(\bar P_t-\lambda\mathbf 1\nu)h_*-h_*\right].
$$
Within a source the bracket is the average of bounded centered row noise minus the average of $\mathbb E_-\ell_i$ over its previous visits. Indeed the conditional mean of the paid row plus the next normalized reference value, less the current one, is exactly minus the conditional mean gap. This includes noise in the fresh context. The gap on one realized row need not be quadratic. Bounding the noise sums in $L^2$ before dividing by the lower count bound, and using (138) and Minkowski for the means gives
$$
 u_t\le C/\sqrt{t+1}+\frac{C}{t}\sum_{i<t}\|E_i\|_{L^4}^2
 \qquad(t\ge1). \tag{139}
$$
The irregular event costs $O(\exp(-c\sqrt t))$ in the bounded norm. The controlled fact contribution $O(\log(t+1)/t)$ is absorbed in the first term. For any fixed $\eta>0$, (137) gives
$\|E_i\|_{L^4}^2\le\eta u_i+4B^2 C_\eta^{1/2}\exp(-c_\eta\sqrt i/2)$
by splitting at $\eta$. Choose $\eta$ small enough that $8C\eta<1$ in this proof. The last summable sequence contributes $O_\eta(1/t)$. Induction using $\sum_{i<t}1/\sqrt{i+1}\le2\sqrt t$ gives $u_t\le C'/\sqrt{t+1}$. Thus
$$
 \boxed{\quad V_{\rm Bayes}(T)-\mathbb E\sum_{t<T}r^{\rm paid}_t
                     \le C''(1+\log(1+T)).\quad} \tag{140}
$$
Only controlled pay and landing means and the actual historical equation are estimated. Neither a simulation of later subjects nor a separate labeling of what the unknown is worth occurs in this result.

**What the class buys.** A physical task can repeatedly draw a hidden bit, let inactive observations leave it unresolved, and let a paid row sometimes disclose it. A public replacement returns it to its birth belief with some probability bounded below, which may differ by action. A revealed sign persists until replacement. At any of the three beliefs a new offer has a visible price, and the act can change the next belief. For example, on ordinary rows a passive act pays zero while the active one pays the bit minus the visible price, disclosing the bit. Unresolved, revealed-high and revealed-low beliefs are sufficient if the prior chance is shared and known and replacement flags are observed. The unknown replacement probabilities are facts of the common law. If there is also a positive frequency of naturally single-act offers of each kind, and survival and both bit probabilities are bounded below, all six pairs recur with exponentially controlled counts by disjoint short blocks. This is a property of available contracts. With a continuous ordinary price of bounded density the pair gap condition holds. The replacement probabilities and the historical pay read are learned across subjects. The transition of uncertainty is observed in the same rows. The gain from using it need not wait until a whole sequence of favorable decisions has been observed consecutively.

One can use several posterior levels instead of immediate disclosure, provided the map from the observable evidence to those levels is known and sufficient conditional on the common law. No result here reconstructs that map under unknown local likelihood ratios. Treating every possible posterior as a separate recurring table entry when the levels form a continuum would violate the premises. A sequence of harder subjects with vanishing replacement probability also has no uniform constant in (140). The proof does not say that merely adding one scalar 'uncertainty' to 376's fixed record beats its lower bound.

### Direct test on the hard family of 376

**Rival.** If the *same* difficult shared law is redrawn at a recurring physical change of subject, I predict the square-root deficit of (128) repeats for the old read, but a table of the score of the current subject's evidence and its observed age suffices for bounded **total** loss in the number of subjects. I expect a bad dependence on how many offers one subject lasts. I will keep the transition of this evidence observable without giving the new reader the size of the separation.

Use the sign experiment of (126)–(128) with scale one, now with a fresh independent type for each subject. A public subject lasts exactly $n$ offers of two rows each, then is replaced. The remaining contract length is public. This is a physical law of the comparison class, not a horizon selected by the agent. Only the favorable contract is available on favorable offers and only the passive contract on unfavorable ones. Both are available on ordinary offers. This restriction leaves both inequalities in (126) intact and leaves the old reader's behavior unchanged. The lifetime record, shared factual counts and worth fit never restart. Fix $n\ge1600$, $\epsilon^2=400/n$ and the same probabilities as in (128). The shared separation may even be unknown to the new reader.

At an offer keep the public age and $j$, the number of disclosures minus blanks **on active rows of this subject**. An active landing immediately increments or decrements $j$, and passive leaves it unchanged. At the intervening row also retain the local sign posterior. Conditional on the fixed common population law the current odds of the subject's positive type are exactly
$$
              \frac23\left(\frac{1+\epsilon}{1-\epsilon}\right)^j .
$$
Thus $j$ is a lossless label for the posterior without requiring the unknown $\epsilon$ to be evaluated. Action selection probabilities cancel at fixed observed prefixes. Every reachable $(\text{age},j)$ has positive probability under the compulsory offers alone, whatever the ordinary choices. Both offer controls there and each reachable intervening posterior also recur. There is no need for both sign responses to occur at an intervening posterior. At scale one the paid row discloses $S=a r^{\rm paid}$ under either response, and the next age and evidence are the same for both. The shared sign mean and landing therefore suffice to compare them. The historical equation still uses the actual pay. Across successive subjects the indicators therefore have exponentially small lower-count tails, though the smallest guaranteed probability can decay exponentially in $n$.

This periodic process need not have the one-step common component assumed above. Instead, in (131) ground the value at the public change of subject and use the actual intervening and offer equations with that boundary. Adding back the next-subject level and subtracting the gain per row shifts all comparisons by the same number at a given age, since the time to replacement is fixed. The historical equations are triangular in age and phase. They can be maintained with rank-one factual changes and one linear solve. No optimality backup on invented rows is needed.

Here is a direct finite-age argument for the cost. Fix the common law. For a fixed tolerance, the mean action facts and the means of row pay plus the **reference** successor worth minus its pre-context expectation have exponentially small deviation probabilities in the number of observed subjects. The latter difference must be centered for the *issued* act, retaining a separate nonnegative reference deficit. Use counts bounded below as above, bounded martingale increments and a union over later subject indices. The same statement holds when only the historical policy equation at a state is used. At the last phase, wrong strict decisions thus have exponentially small probability beyond subject $k$. Ties have zero deficit. Suppose this holds for later phases at every fixed positive accuracy of their fitted worth. At the preceding phase an erroneous strict choice after $k$ requires a factual or successor error at least a fixed fraction of the smallest positive gap there. The probability of any such error after $k$ is exponentially small. For the **historical** worth at that phase, the equation evaluated at reference values leaves centered noise minus the mean of its earlier issued deficits, plus at most the current successor fit error. With probability $1-Ce^{-c\eta k}$ there have been no wrong strict choices at that phase after subject $\lfloor\eta k\rfloor$. The first $\eta k$ choices contribute at most $2n$ times their fraction of the state count, up to a fixed reward-range factor. Given any desired tolerance, take $\eta>0$ sufficiently small in this proof. This gives the same exponential tail for its value error beyond $k$, completing backward induction. The finite number of states and positive gaps are used **for each fixed population**. If no positive gap exists at a phase there are no erroneous choices to bound there.

The full comparator told the common law cannot outperform the per-subject Bayes optimum in expectation, because each subject is fresh. Summing the exponentially decaying per-subject mistakes gives, for $B$ completed subjects,
$$
 \begin{aligned}
 V_{\rm Bayes}-\mathbb E R_{\rm posterior\ state}&\le C(n,\epsilon,\alpha),\\
 V_{\rm Bayes}-\mathbb E R_{\rm old\ frozen}&\ge
             B\,w\sqrt n/5\qquad\text{when the population law is given to Bayes and the old read}.
 \end{aligned} \tag{141}
$$
The second line uses the single-subject normalized gap $n/50$ times $w\epsilon/2$, without the first exceptional stretch in (128) since the scale is already one. It compares the same population on both lines. There are $O(n^2)$ age and evidence cells and a constant number of phase and local posterior labels per cell. Only a bounded number of distinct successors per controlled cell are possible, so the sparse factual counts and the triangular solve use $O(n^2)$ numbers. A final partial subject contributes at most its bounded payoff range. The new read removes the **repeating** square-root cost using information from earlier subjects about what a given evidence state predicts. This is not a uniform guarantee for an unbounded first subject. The count bound may require far more than a lifetime when $n$ is large.

### Where the lock survives

For (141) remove the favorable offers and give only ordinary opportunities, still replacing subjects every $n$ offers. Use the two landing laws of (129). On all-passive records the evidence label remains zero. The next subject always starts at the same state of uncertainty. The continuing law of all observations on those records is identical under either type and under every hyperprior on their frequency. If the birth read has a strict passive preference there and the fitted continuation on unvisited resolutions never reverses it, the lock repeats on every subject. For example keep the known zero passive expectation, exact one-row prior moments and the exact local sign response, with zero further offer worth assigned to unvisited subject resolutions. Then the active read is $-1/10$ even counting the intervening response. Here the passive mean is known by sign symmetry. Estimating it from noisy realized payments without that constraint need not give an absorbing set. With known zero passive value the exact price for $B$ subjects is $B\max(0,n/5-3/10)$. Each replacement renews the loss, not the missing evidence.

The precise invariance test for an absorbing set of read states is that the issued comparison stays passive there and the law of **all** successors of those issued rows remains in the set with probability one from the reachable start. Then induction suffices. Conversely, if an active comparison becomes strictly preferred on a passive-record event of positive probability before the end, permanent passive behavior is impossible on that event. Identical likelihoods alone force unchanged odds, not unchanged time-dependent preferences. In particular, knowing from birth the correct continuation on those other evidence states can break the lock without sampling a disputed comparison. That is a stronger birth assumption than knowing its first payoff or landing distribution. The empirical principle by itself does not force a particular off-support extension. The results here concern reads on the actual record and their loss, never an instruction to select acts for information.

### When no version is true

**Rival for a robust bound.** I predict a cumulative mean-square miss on the actual paid continuation label controls (123) directly without any likelihood. In the controlled recurrent class I expect vanishing average excess on that score to imply vanishing average loss under context overlap, even without uniform convergence of the forecaster. The historical worth solve must still use actual pay and landing. I will check this by retaining the forecast error as a harmonic charge in (135).

**Log score.** For a fixed collection of forecast processes $Q^j_t$ evaluated on the actual rows, exact likelihood weighting gives the following bound even when every process is wrong. Write $P_t$ for the true conditional law and $Q_t$ for the mixture, with initial weights $w_j>0$:
$$
 \sum_t\mathbb E\,{\rm KL}(P_t\Vert Q_t)
 \le\inf_j\left\{\log(1/w_j)+\sum_t\mathbb E\,{\rm KL}(P_t\Vert Q^j_t)\right\}. \tag{142}
$$
The product of the mixture forecasts is the weighted sum of products, hence at least any one weighted product. Take the expected log ratio against the truth. This needs the same conditioning and the same actual acts in each forecast. Merging histories can destroy that product equality. For an actual merged process add the expected sum of log ratios of the unmerged mixture density to the density actually forecast. No assumption makes that charge small or always positive. The approximation term on the right of (142) can grow linearly.

For bounded tests a squared mean error is at most half the squared range times $\operatorname{KL}(P_t\Vert Q_t)$ by TV and Pinsker. The test must be bounded under **both** laws. A Gaussian approximation to a bounded body can use the expectation of the bounded observable, not automatically its raw unbounded mean. In general $P=\delta_0$ and $Q=(1-\epsilon)\delta_0+\epsilon\delta_{1/\epsilon^2}$ have KL tending to zero and mean error diverging. A known sub-Gaussian proxy variance $v$ under the forecast gives squared error at most $2v\,{\rm KL}(P\Vert Q)$ for the corresponding test, by applying the log-moment inequality at both signs and optimizing its scalar argument. Claiming a larger variance makes this bound weaker. A reported **difference** between two log scores measures neither absolute KL to truth. Even for bounded outcomes a predictive law close in likelihood need not order means correctly. For equiprobable $\pm1$, the forecast assigning $0.4,0.4,0.2$ to $-1,+1,0$ has exact mean. The forecast assigning $0.45,0.55$ to the two signs gives greater geometric mean probability to the observed outcomes and misses the mean by $0.1$.

**The forecast score that directly prices the read.** For a fixed pre-row function $h$, score a forecast $f$ of $Y=R+h(S')$ by $(Y-f)^2$, using zero at the end of an intervening stretch in 376. For $m=\mathbb E[Y\mid\text{actual past and issued act}]$,
$$
 \mathbb E[(Y-f)^2-(Y-m)^2\mid\text{past, act}]=(m-f)^2. \tag{143}
$$
This works under misspecification. If comparing two forecasts, use the **same predictable** $h$, units and rows to cancel the irreducible term. If $h$ is itself recomputed from the row's answer, this proper-score argument fails. Neither an average of normalized component errors nor a comparison of log scores is the excess in (143).

For (123) use the launch worth $\tilde h_i$ on each actual row of that block. Write $\mathcal S_T$ for the sum of expected squared errors of the predicted conditional means of this label **relative to the type-conditional means**. Then under the same physical hypotheses and representable bounded reads,
$$
 \mathcal L_T\le 2H+2D U_T+
       2\sqrt{\kappa T D\,(\mathcal S_T+4D^2H)} . \tag{144}
$$
In (124) apply Cauchy to the actual residual $d_k$ and its square without the TV relaxation. The last unobserved rows contribute at most $4D^2 H$. There is no true-version hypothesis. The type-conditional mean error separates by conditioning into the ordinary observable-history mean error of (143) plus the conditional variance of the type-specific mean. The latter sums to at most $2D^2 I_T$ by Pinsker on the true conditional rows. Equivalently the uncentered squared score itself upper-bounds $\mathcal S_T$ in expectation, but that bound may retain a full noise term every row. The corresponding log calculation adds the true information $I_T$ to the conditional KL to the forecast, evaluated at the same row indices and prediction times. Immediate online score results need not describe a frozen launch prediction later in the stretch.

**Misspecified forecaster, controlled recurrent class.** Keep (131) as an actual occupied-row fit. Replace the action-specific forecasts by any bounded predictable mean and valid landing predictions. With offsets removed, put
$$
 b_t=\max_a\left|(\hat r_{s_ta}-r_{s_ta})+
                 (\hat P_{s_ta}-P_{s_ta})h_t\right|
$$
before the fresh context. As above use a bounded surrogate on irregular prefixes and pay the exceptional probability. Require the forecast independent of that draw given the state and past, apart from the known offset. For this statement suppose each needed class is issued with conditional probability at least $\beta>0$ over those contexts. This is stronger than retrospective counts and is guaranteed by the compulsory-offer example. Then $\beta\sum_{t<T}\mathbb E b_t^2$ is at most the summed type-conditional excess (143) on the **issued rows**, up to a bounded irregular-prefix allowance. Indeed the largest squared error receives probability at least $\beta$. If comparing to an observer not told the common law, add the type-information term as above, with the actual range of the test. Without that overlap the paid score of one comparison need not constrain its competitor.

In (133) nothing changes. The historical fit never uses these possibly wrong forecasts. In (134) the conditional greedy shortfall now costs at most $2b_t$, so throughout an interval $[n,m]$ the allowance in (135) increases by $C\sum_{i=n}^{m-1} b_i/(i+1)$. The centered noise bound still holds for the actual bounded realized pay and next read. Taking $n=\lfloor\alpha m/2\rfloor$ for large $m$, applying (136) on the good event, and bounding the exceptional contribution by its probability times a constant gives
$$
 \mathbb E d_m\le r\,\mathbb E d_n+C m^{-1/4}
      + C_\alpha\sqrt{\frac1m\sum_{i<m}\mathbb E b_i^2},
 \qquad r=1-\frac{a\lambda}{1+a}<1 . \tag{145}
$$
The last bound is Cauchy on the harmonic weights. Thus if the average issued mean excess goes to zero and the mean type-information charge vanishes, the limsup of bounded $\mathbb E d_m$ is zero by (145). The opposite error is bounded by (133). Apply $\ell_t\le2(E_t+b_t)$ to get vanishing average loss against Bayes. With persistent average squared error $e$ in the type-conditional forecasts the same proof gives a limsup allowance $O(\sqrt{e/\beta})$ with body-dependent constants. Neither statement requires any individual version to be true. Loss of state sufficiency or of the historical solve is a separate issue. A log-score reduction when both models retain a linear approximation error cannot establish convergence.

**377 measurement correction.** In hc_alike_v1.py the squared-error read is the network at the probability-weighted average of the weights, while the component densities in the log score use each version's network prediction. A nonlinear network generally has $f(\sum w_k m_k)\ne\sum w_k f(m_k)$. Thus those MSEs do not directly test the mean of the scored mixture. Also the printed final median $p_O$ is a fitted probability, not the fraction of rows assigned to that component. The peer confirmed both and added separate measurements to hc_diag_v1.py. Neither observation establishes how much of the numerical gap it explains. Even a comparison with consistent means would not by itself determine (143) or the unsupported-action error on HalfCheetah.

**Rival for the common-law price.** I still expect a square-root worst member when the unresolved sign belongs to the population itself. I will try to force it even when either issued act reveals the same sufficient observation, using the exact empirical fact means of (131). I do not predict such a lower bound for a reader given the exact population posterior as its fact read.

Take an even life length $T$, one state and $a=\pm1$. Paid reward is $aX$ for fresh iid signs of conditional mean $\theta=\pm d$, with $d=1/(8\sqrt T)$ and prior probability $9/10$ of the positive mean. Both acts are always available. Each actual row reveals $X$ by multiplying pay by the act. Thus both comparisons use one fully exposed fact, its empirical mean. The landing is constant. For an odd number $t<T$ of past rows, a negative empirical mean forces the negative choice. Under fair signs that event has probability $1/2$. Under the positive law its probability is at least $3/8$, since the KL of $t$ positive-law signs to fair ones is at most $td^2$ by $\log(1+u)\le u$ and TV is at most $1/8$ by Pinsker.

Compare total pay to the feasible constant positive act, hence a lower bound on the Bayes gap. Each negative act under the positive law loses $2d$, while under the negative law its gain is at most $2d$. Counting just the $T/2$ odd prefixes on the positive side,
$$
 V_{\rm Bayes}-\mathbb E R_{\rm empirical}
 \ \ge\ 2dT\left(\tfrac9{10}\tfrac12\tfrac38-\tfrac1{10}\right)
 \ =\ \tfrac{11}{640}\sqrt T . \tag{146}
$$
Here $d$ indexes a family of physical laws, never an input to the empirical update. A bounded fixed pseudo-count at birth can change only the empirical comparisons in a bounded-width band around zero. The largest fair binomial mass at age $t$ is $O(t^{-1/2})$ by the central binomial coefficient bound, so applying the same TV argument to the smaller event outside that band changes the lower bound by at most $O(1)$. The exact population posterior would be optimal on this body since observations do not depend on the act after recoding. There is no lower bound here on all small memories. This locates a cost of discarding the common prior beyond a fixed pseudo-count, separate from failing to represent a current subject's uncertainty.

**Proof status.** RecurringWorth.lean checks the one-row empirical residual identity, historical lower bound from the two error premises, conditional drift inequality from the inverse coefficient bounds, residual comparison, visit aggregation and contraction (136). It also checks the finite-context margin calculation (138), induction for the scalar rate recursion given its envelope sum bound, and the finite squared-score identity (143). RecurringOffers.lean checks the earlier lower certificate used in (141) and the value recursion in (129). By hand are the matrix inverse and reference comparison, concentration on adaptive histories, passage to the scalar rate premises, finite-age and posterior arguments, transfer of the lock across subjects, misspecification bounds and (146). The implementation comparison is a code review. No new simulation.

## After 378. Predictions before derivation

1. I expect a bound from the conditional score of pay plus next retained worth for an imperfect summary only if errors are transported to the histories of the comparison agent, or bounded uniformly there. Exposure of every act in each retained cell may still hide missing histories. I will try for a bound using only one worth per row, with no supremum over possible continuations.
2. I predict an exact one-sided dominance for historical writes revalued at today's **full conditional continuation**, and a failure for the learned continuation of a code. In particular I expect a strict suboptimal fixed point even with one write, both codewords occupied, both acts seen in both codewords and exact refitting. That would be stronger than the separate-writes obstruction in 369. I will also ask which sharing condition restores the one-sided comparison.
3. I predict too much and too little sharing can be priced by one squared discrepancy of the same read, separated into a within-class variance, estimation cost and an unobserved part. I expect the comparison law matters for all three.
4. In worth_on_belief_v1.py I expect two distinct effects in the shared arm, a changed prior on surviving landings as well as a shared reset count. I also predict that the paid Bernoulli trial itself teaches the hidden bit even when there is no report, so the three labels may omit evidence available to the full observer. I will check both before treating 378 as a Bayes comparison.

### The write first. Which maximum is valid?

**Sharper rival.** I predict a strict one-bit lock in which another one-bit code attains the full-record optimum. In 379 v2 I expect an absorption test from counts alone. On an all-pass suffix the average pay approaches zero while obsolete historical pay at known subjects can stay negative. I expect an absorbing negative comparison even though the optimal average equation of a coherent fitted body with positive immediate pay before price forbids it.

Let $i$ be the raw evidence at a write, $w$ its label and $d$ the downstream reader. Keep the physical conditional law fixed as the label varies. Let $J_d(i,w)$ be the resulting conditional continuation pay. For raw law $p_i$ and old encoder $W$,
$$
 \sum_i p_i J_d(i,W(i)) \le \sum_i p_i\max_w J_d(i,w).                 \tag{147}
$$
The gap to the best joint read and write is exactly
$$
 \underbrace{\sum_i p_i[\max_w J_d(i,w)-J_d(i,W(i))]}_{\text{one write}}
 +\underbrace{\max_{d'}\sum_i p_i\max_w J_{d'}(i,w)
                    -\sum_i p_i\max_w J_d(i,w)}_{\text{change in what the labels do}} .
 \tag{148}
$$
These are accounting identities for a fixed finite raw law and a free encoder table. A shared parametric encoder needs a joint constrained optimum. Even given the fixed physical law, (147) gives only the first summand. In (133) the next state given the physical state and act has unchanged law as the policy changes. The law of $i$ **given a written label** generally changes with the write. Substituting the fitted average given the old label for $J_d(i,w)$ when rerouting $i$ is invalid.

**A strict one-write lock.** A fresh sign $S=\pm1$ and $J=1,2$ are independent and fair, both observed before writing one bit. The next row reveals a fair independent question $Q=1,2$. Respond with a sign $a$, for pay
$$
              aS(3\,1_{\{J=Q\}}+1_{\{J\ne Q\}}).
$$
Then a fresh pair arrives. Multiplying pay by the issued sign discloses both responses. The sign of that product gives $S$, and the magnitude even recovers $J$. No missing act law is needed. For literal visits to both acts, an independent fraction $f<1$ of questions can require a given fair sign. That multiplies all pay differences below by $1-f$.

Write $z=S$ on $J=1$, $z=-S$ on $J=2$. Read $a=z$ on question 1 and $a=-z$ on question 2. Conditional on any $(z,Q)$, the prescribed response earns $(3-1)/2=1$, and its opposite earns $-1$. This is the unique best decoder. Conditional on **any** raw $(S,J)$, writing the prescribed label earns the same 1, and changing it earns $-1$. Thus even replacing the entire encoder at once under today's decoder cannot help. The two kept labels have identical pre-question worth, so comparing scalar label worth alone misses even this strict preference. The full-record optimum is to return $S$, earning $(3+1)/2=2$. One bit carrying $S$ achieves it. The two charges of (148) are 0 and 1 per pair. Under small changes in the assignment probabilities the four strict decoder preferences persist by continuity. Hence even after exact decoder refitting, every sufficiently small nonzero reassignment loses. This lock needs only one write.

Four raw types are minimal for this strict trap with two occupied labels and full Bayes attainable with those labels, for a single coding occasion and free decoder tables with common question support. With at most three types one cell is a singleton. Its unique best decoder must occur in any Bayes codebook. Every type in the other cell strictly prefers its current decoder to that singleton decoder, so all must use the one remaining decoder in any Bayes solution. Their common optimum would already win their old cell. Without a later question, two possible responses cannot give a strict trap because distinct decoders already make both available to every type.

The score (143) **relative to the full past** detects the failure. On an unrestricted question the issued sign's full mean is 3 or $-1$, the retained forecast 1. The squared discrepancy is 4. The mean discrepancy conditioned on the code and question is zero. Scoring the pre-question continuation alone misses the loss because the questions average it away. The comparison must include what the act has just seen.

### A bill when the summary itself is wrong

**Rival for the comparison.** I expect a signed difference of visit counts, with the measured forecast error priced only on the part that does not cancel. I will try to keep the cost of an unexposed cell separate from the conditional spread concealed inside an exposed cell. A payoff shift must cancel.

Run the actual read and the full-record comparator from the same start. On each history feed its issued observations and acts into the same causal write and fit, including on the comparator's histories. This defines random variables for analysis, with no replay or implementation of a second course. Let $H$ be the pre-offer history, $x$ the incoming context, $z$ the retained state, $h_t$ its current bounded pre-offer worth function. The fitted answer $F_t(z,x,a)$ includes pay and the same worth of the next code. Allow the fit and write themselves to change with the past. The full answer and three residuals are
$$
 \begin{aligned}
 M_t(H,x,a)&=\mathbb E[R_t+h_t(z')\mid H,x,a],&
 e_t&=M_t-F_t,\\
 c_t(H)&=\mathbb E[\max_b F_t(z,x,b)\mid H]-h_t(z)-k_t,&
 l_t&=\max_b F_t(z,x,b)-F_t(z,x,a).
 \end{aligned}                                                     \tag{149}
$$
Use full physical history under the given prior, with the same conditional laws at common histories. The prime denotes the actual write. Use any deterministic centering $k_t$ common to both courses. A history-dependent fitted average must remain in the residual or have its difference separately charged. A context available before fitting can be included in $H$. For an exogenous known context law the expectation in $c_t$ uses only that law and the fitted read. With unknown context law its own prediction error has to be counted. In particular action forecasts alone cannot certify a badly fitted worth.

Write $\mu_t^*,\mu_t$ for the respective laws of $(H,x,a)$, and use their marginals for functions of $H$. Put
$$
 B_\pi=\mathbb E_\pi\left[h_0(z_0)-h_{T-1}(z_T)
             +\sum_{t=1}^{T-1}(h_t-h_{t-1})(z_t)\right] .
$$
The old function is evaluated on the code just written, even when its interpretation changes. A fixed bounded function of the whole carried state has no motion charge. Since the issued read has $l_t=0$, direct telescoping gives
$$
 V_{\rm Bayes}-V_{\rm read}
 =B_*-B_{\rm read}+\sum_t\left[
   \int e_t\,d(\mu_t^*-\mu_t)+\int c_t\,d(\mu_t^*-\mu_t)
                      -\int l_t\,d\mu_t^*\right].                  \tag{150}
$$
Indeed the conditional expected row pay plus change of frozen worth is the sum of $k_t,e_t,c_t,-l_t$ after averaging the context. No Markov property of the code was used. A constant added to pay and the fitted answer cancels after shifting $k_t$ by it. The sign of the last charge helps. Even perfect prediction at an arbitrary wrong $h_t$ leaves $c_t$ to control. In a solved retained equation with context law given the code and a common rate this term vanishes. In a moving historical solve inspect the gap of that equation to the current maximum and allow for rate differences. It is not automatically zero from (131).

For either $u=e,c$ partition by any row key on which the conditional mean of $u$ agrees between the two laws wherever both visit. Full histories always suffice. A smaller key must preserve this mean, which is a substantive transfer condition. Write $p,q$ for read and comparator masses and $\bar u$ for the mean. Use a common bound $|u|\le D_u$. Then
$$
 \sum_t\int u_t\,d(\mu_t^*-\mu_t)
 \le
 \sqrt{\underbrace{\sum_{t,i:p_i>0}(q_i-p_i)^2/p_i}_{C_u}
       \underbrace{\sum_{t,i:p_i>0}p_i\bar u_i^2}_{S_u}}
 + D_u\underbrace{\sum_{t,i:p_i=0}q_i}_{U_u}.                       \tag{151}
$$
Sums denote the corresponding integrals for general laws, using the density of the absolutely continuous part and charging the singular mass. This is Cauchy on the difference of visits. In particular a shared prefix cancels. If the two conditional means differ, add the signed sum of $q_i$ times their difference on the common support. Ignoring that term can certify a false merge. A key consisting of the scalar residual itself is sufficient mathematically but generally unobservable. A useful key can be a shared physical fact and the coefficients with which it enters the read. The comparator ratios are assumptions or accounting terms, not estimated from a single course merely by naming them.

By Jensen, $S_e$ is at most the sum of expected squared misses to the full conditional means on **issued rows**, precisely the excess of (143). For bounded tests use full conditional forecast KL as in (142) if available. Thus with $C_e=O(T)$, average excess $e$, vanishing average endpoint and motion, vanishing closure cost and no missing comparison, average loss is $O(\sqrt e)+o(1)$ even for a wrong summary. This general bound needs overlap where residuals differ. If the issued scores are zero but a comparator reaches different histories under the same names, the overlap premise can fail. A uniform bound on the residuals over all histories substitutes for overlap by integrating under each law. The earlier (135)–(145) result dispenses with the separate closure comparison under stronger dynamics and sufficiency hypotheses.

### Sharing a fact rather than a label

**Rival for a single price.** I expect a sharper directional comparison than (151). For a shared linear fact the exposure required should be just the component of the visit difference that multiplies this fact. In the scalar case even opposite unsupported requests can cancel.

Freeze the requested worth and units for this calculation. On a finite family of row types let $m_i$ be the full conditional answer, $b_i^\top\theta$ the proposed sharing law after removing known offsets, and $w_i=q_i-p_i$ the visit difference for (150). For example if a replacement sends every label to $u$ with chance $k_a$, the coefficient of this fact is $h(u)-\mathbb E[h(z')\mid\text{survive},i]$, generally different from cell to cell. Sharing the probability does not mean predicting the same next worth. Let $P=\operatorname{diag}p$, $B$ have rows $b_i^\top$, $G=B^\top P B$, and choose any least-squares projection $\theta_0$ of $m$ on these columns under $p$. Define $r=m-B\theta_0$, $v=B^\top w$, $v_0$ its orthogonal projection on $\ker G$, and $\delta=\theta_0-\hat\theta$. Then exactly
$$
 w^\top(m-B\hat\theta)
 = w^\top r+(v-v_0)^\top\delta+v_0^\top\delta,\qquad
 |(v-v_0)^\top\delta|\le
 \sqrt{v^\top G^+v}\ \sqrt{\delta^\top G\delta}.                   \tag{152}
$$
Here $G^+$ is the inverse on its range and zero on the kernel. Diagonalizing $G$ gives the inequality. The last signed term and the off-support part of the first depend on the extension if $\theta_0$ is nonunique. Their sum does not. Under exact sharing and an unrestricted linear parameter, $v_0=0$ is necessary and sufficient to identify this contrast from population row means. Indeed changing the parameter in the direction $v_0$ leaves every exposed mean unchanged and moves the contrast by $\|v_0\|^2$ per unit change. Parameter restrictions can narrow this interval. For a single target replace $v$ by its feature. For several primitive observed outcomes use their actual design for $G$ and the coefficients of their use in the requested answer for $v$. This permits a replacement flag to be observed even where replacement has no effect on the current worth.

In (152) pooling too widely costs the signed first term. Pooling too narrowly can leave the last term undetermined or make the middle price large. On support the squared error splits exactly as
$$
 \sum p_i(m_i-b_i^\top\hat\theta)^2
   =\sum p_i r_i^2+\delta^\top G\delta .                            \tag{153}
$$
The normal equation kills the cross term. For two scalar cells of masses $u,v$ assigned one mean, the first term is $uv(m_1-m_2)^2/(u+v)$. More generally condition on a fixed code before further sharing. Orthogonal conditional-mean differences split the issued score into loss of raw history inside the code, further loss within the shared class and error of the fitted class mean. For a coarser scalar label $C$ of the retained inputs $Z$ these are the squared norms of $M-\mathbb E[M\mid Z]$, $\mathbb E[M\mid Z]-\mathbb E[M\mid C]$, and $\mathbb E[M\mid C]-F(C)$. All predictions and targets must use the same pre-row read. If the design is itself learned, these are conditional identities for a specified fit and evaluation law. In-sample agreement is no guarantee of future identification.

In particular an empty cell gives **zero** within-group variance on the issued law whether the proposed equality is exactly right or completely wrong. If its true conditional mean can be $+b$ or $-b$ while every observed row agrees, the worst absolute error of any single extrapolated answer there is at least $b$. A signed comparison of weight $w$ can shift by $2|w|b$. An exact structural equality can remove this ambiguity. Repeated use of a different cell cannot establish the equality itself. Positive counts identify stable conditional moments with sufficient repetition, including differences contradicting sharing, provided the conditioning labels retain the relevant history. The exposure of primitive flags and the exposure of the actual response need not coincide.

### 379 v2. Which loss is due to uncertainty?

**Checks before calculation.** In v1, on an unknown subject at prior .3 a surviving take without a report still gives posterior high $27/34$ on paid success and $1/22$ on failure. The default unpooled prior also sends all unseen landings to unknown while the pooled arm starts conditional survival at stay. The lead corrected both in v2. There the detection on an unknown subject is the only occasion it pays before price, scaled by the inverse detection chance. The no-report result is uninformative at fixed population law. Both arms use the same conditional landing prior. The measured loss uses the known-law average optimality gaps. It does not specify a prior over population laws. Also the printed final nonpositive threshold alone need not imply an absorbing set.

**Exact absorption test.** Consider v2 without compulsory contexts on a visit to unknown $U$. Normalize the historical solve to $h_U=0$. Let $n_j,T_j$ be actual counts and total net payments at $j=U,H,L$, $m_j$ the number of transitions from $U$ into $j=H,L$, $e_j$ transitions back to $U$. Known subjects can only stay or return. The historical solve has one extra row per state with pay zero landing at $U$. Hence
$$
 h_j=\frac{T_j-(n_j+1)\rho}{1+e_j},\qquad
 \rho=\frac{T_U+\sum_j m_j T_j/(1+e_j)}
             {n_U+1+\sum_j m_j(n_j+1)/(1+e_j)}=\frac{A}{D}.         \tag{154}
$$
Here and below the sums run over the two known states. On successive passes at $U$ the only change to this equation is that $D$ grows by one. A pass at $U$ stays at $U$ under the fitted factorization even as its replacement count changes. The fitted take mean before price $\mu$ and take landing probabilities $p_j$ are frozen on this suffix. Thus after $k$ further passes the fitted advantage before price is exactly
$$
 d(k)=b-\frac{C A}{D+k}
     =\frac{D\,d(0)+k b}{D+k},\qquad
 b=\mu+\sum_j p_j\frac{T_j}{1+e_j},\qquad
 C=\sum_j p_j\frac{n_j+1}{1+e_j}.                                   \tag{155}
$$
Consequently a currently closed comparison $d(0)\le0$ stays closed for ever **iff** $b\le0$. If $b>0$, eventually a uniformly positive interval of prices is accepted and the probability of never leaving is zero. If $b<0$ but $d(0)>0$ a finite sequence of high prices can close it provided $d(0)<1$. If $b=0<d(0)$ the sum of positive thresholds diverges harmonically, giving zero probability of permanent passing. This is a diagnostic for measured records. The final print in v2 does not check $b$ or current state and even uses the previous solve's worth with the updated facts.

**Rival for reachability.** I expect the pooled arm to enter this set with positive probability even with independent continuous prices, from just one bad disclosure, several near-threshold purchases on the low subject and ordinary passes thereafter. I will check a finite record algebraically.

Use the following possible lived prefix. The first price is $.48$. The take discloses low, pays nothing before price and survives. The following eight prices on this known low subject are $.48,.24,.16,.12,.10,.10,.10,.10$. Every take fails to pay before price and only the last replaces the subject. For $i=0,\ldots,7$ completed low visits and cumulative prices $s_i$, (154) gives
$$
 h_L=\frac{.48(i+1)-2s_i}{i+3},\qquad
 d_L=\frac{.5}{i+1}+
       \left(.5-\frac{.5}{i+2}\right)h_L .
$$
The pass replacement chance is still estimated at $.5$. These eight thresholds are at least $.54,.25,.166,.135,.123,.119,.118,.117$, respectively, strictly above the given prices. After the return, $T_L=-1.40$, $e_L=m_L=1$, $A=-1.18$, $D=6.5$, $p_L=.425$ and $\mu=.25$. Hence $b=-.0475$ and $d(k)=-.0475+2.25675/(6.5+k)$. It starts below $.31$ and is strictly negative after 50 passes. Fifty prices above $.5$ suffice. All comparisons are strict, so a neighborhood has positive probability. Subsequent loss against the informed average optimum is the positive optimal average pay on every remaining row in expectation, since passing at unknown has zero payment and no change of known-law worth. This proves positive probability of linear loss. It gives no estimate of the frequency or claim that all 14 final flags were permanent.

**Rival for the Bayesian price.** I predict that even for an unknown common law near v2 the Bayesian cost of not knowing it is at most logarithmic in the life length. I will try to establish this solely by ordering values on bodies with smaller availability on contexts where all the informed optima already agree. This is a comparison of classes, with no change to the original agent, and no informative action prescribed. I also expect a computable conditional price of uncertainty using the convex envelope of the uniform price payoff, but no numerical split of the 14 lives without a prior over the common law.

**Sharper rival.** With a smooth uncertain population fraction of good subjects, I now expect a matching logarithmic lower bound. Each fresh subject changes the informed comparison at unknown. I will bound how well any rule can recover that comparison from the actual subject draws, even if given all of their latent signs after the fact.

**The shutdown is not forced by posterior means.** Take any coherent fixed fitted law of this form with positive mean $\mu_U$ before price at unknown, passing there leaving it unknown, and free passing at the known labels returning to unknown with chance $k_0>0$. Suppose the optimal average-pay comparison at unknown were nonpositive. Then the gain would be zero by that equation at unknown. At known $j$ the option of passing gives $h_j\ge(1-k_0)h_j$ in the same normalization, so $h_j\ge0$. The unknown comparison would be at least $\mu_U>0$, a contradiction. This applies even to a fixed model made of the fitted means in v2. The historical solve has no such inequality at labels no longer visited. Its negative terms in (155) are capable of creating a permanent lock. No assertion about the value of choosing an act to obtain information is needed.

**A conditional price at the same record.** Let $d_\xi$ denote the informed average optimality threshold before the uniform price for the current label under population law $\xi$. Define $\phi(d)=\int_0^1(d-c)_+\,dc$. For any issued threshold clipped to $f\in[0,1]$, and $\bar d=\mathbb E[d_\xi\mid H]$, its expected informed gap on this row given the full pre-price history is
$$
 \underbrace{\mathbb E[\phi(d_\xi)\mid H]-\phi(\bar d)}_{\text{uncertainty even with the whole history}}
 +\underbrace{\phi(\bar d)-f\bar d+f^2/2}_{\text{extra loss of this comparison}}.      \tag{156}
$$
The integral of $d_\xi-c$ over accepted prices is $f d_\xi-f^2/2$. For a more general response accepting a set of measure $f$ the expression is a lower bound, since the cheapest such prices have total cost $f^2/2$. This remains true for randomized acts by integrating their conditional probabilities. Both terms are nonnegative. For interior informed thresholds the terms are $\operatorname{Var}(d_\xi\mid H)/2$ and $(\bar d-f)^2/2$. On a closed comparison the latter is $\bar d^2/2$. The first charge is unavoidable **at this history**. Bayes need not have the same histories, nor must it minimize this one-row loss. The posterior mean of an informed threshold is generally different from the threshold at posterior mean facts, and different again from using the historical worth in (154).

**Upper price to Bayes without compulsory offers.** First consider the known-law reference for v2. Write $g$ for its average pay, $d_U,d_H,d_L$ for its thresholds and $r_H=.9,r_L=.1$. The unknown equation gives $g=\phi(d_U)>0$ by the preceding contradiction. Before the report, even the scaled payment on a take at unknown has gross conditional mean $.9$ or $.1$ given the real subject type, since the disclosure probability cancels its inverse. Every row therefore has expected payment at most $\phi(.9)=.405$ even with the type of subject known before the price, so $d_U<1$. For known $j$ the equations give
$$
 g+.02 h_j=\phi(d_j),\qquad d_j=r_j-.01 h_j,\qquad
 d_j+\tfrac12\phi(d_j)=r_j+\tfrac12 g.                              \tag{157}
$$
The last right side is strictly between 0 and $1.25$, the left side's values at 0 and 1. Both known thresholds are interior too. The same strict interior property holds uniformly on a sufficiently small compact family around these laws by continuity of the normalized contraction in (132). In particular it holds with the other parameters fixed and the population fraction $q$ anywhere in $[.25,.35]$. Assume the same observation structure and probabilities of renewal, disclosure and each subject type bounded away from zero, and uniformly bounded pay.

Here is an ordering argument **only for values**. Restrict availability on two positive-measure end intervals of the given uniform prices where all informed average optima agree at every label. Remove only the strictly dominated action there. The informed equation, gain and bias are unchanged. The Bayes value on the restricted body can only go down, since every feasible behavior there was already feasible on the original body, and availability adds no new information given price. On the restricted body both acts have compulsory contexts, every state is reachable with uniformly positive probability over bounded blocks through renewal and disclosure, and the near-tie bound follows from uniform prices. The historical reader theorem (131)–(140) therefore supplies a lower bound on **that** value within $O(1+\log T)$ of the expected informed gain times $T$, including endpoints. The unrestricted Bayes value lies between this and the informed upper bound. No extra offers, selection rule or interval parameters enter v2. The argument proves an upper bound on a value gap. It does not guarantee that v2 without restrictions meets the exposure premise.

**Matching lower price for an uncertain population.** Fix everything in v2 except $q$, with prior density proportional to $(q-.25)^2(.35-q)^2$ on $[.25,.35]$. Put $d=d_U(q)$ and $a=.97\cdot .3$. The unknown equation and (157) give
$$
 d=.1+.8q+a[q h_H(g)+(1-q)h_L(g)],\qquad g=d^2/2,\qquad
 h'_j(g)=-1/(.02+.01 d_j).
$$
At fixed $g$, (157) gives $d_H>d_L$ and then $h_H>h_L$ by strict increase of $\phi$ on these positive thresholds. Thus
$$
 d'(q)=\frac{.8+a(h_H-h_L)}
            {1-a d[q h'_H+(1-q)h'_L]}\ \ge\ \frac{.8}{1+a/.02}=:b>0. \tag{158}
$$

For row $t\ge1$, let $A_t$ be the event of replacement immediately before this row. It has probability at least $.02$ and implies label $U$. Use the joint density of $q$ and the actual preceding record augmented with the true bits of subjects that have arrived, even those never disclosed. Write $Z_t$ for its log derivative in $q$. Only the prior and the at most $t+1$ actual Bernoulli subject draws contribute. Their centered scores are martingale differences since a new subject is drawn independently given its arrival. Consequently $\mathbb E Z_t^2\le I_{\rm prior}+C(t+1)$, where $I_{\rm prior}=\int (\pi')^2/\pi$ is finite. The policy is fixed as a function of its observed history, with no access to the actual $q$. For its accepted price mass $f_t$ at this history, integration by parts at fixed recorded data gives
$$
 \mathbb E[1_{A_t}(f_t-d(q)) Z_t]=\mathbb E[1_{A_t} d'(q)]\ge .02 b .
$$
The endpoint terms vanish by the prior density. Neither the action likelihood given history nor the recorded event is differentiated as a function of the unknown parameter. Cauchy and (156), or the same price integral at fixed $q$, give expected informed gap at least
$$
               \frac{(.02 b)^2}{2[I_{\rm prior}+C(t+1)]}.            \tag{159}
$$
Sum and allow the bounded terminal biases. The expected loss even of the full-record Bayes optimum against the informed optimum is therefore **of order $\log T$** for this smooth prior, both bounds on the original unrestricted class. This argument uses actual arrivals only. The positive-probability lock above instead gives order $T$ expected loss for the historical pooled read on this same prior, since the finite prefix event has uniformly positive probability and $g$ is bounded below.

For the fixed known population parameters used by the numerical reference, only subject uncertainty remains. With that knowledge Bayes pays zero average optimality gap, subject to the finite-life endpoint distinction. With an unknown population, no prior on the joint parameters is specified by the four separate birth means and counts. There is no numerical split of the reported 14 lives into an inevitable Bayesian part and a posterior-mean part from those statistics. In particular the positive-probability linear bill cannot be attributed to a need to pay for discovering a law in the smooth class above.

### What does a write have to preserve?

**Rival for a positive result.** I expect the minimal memory for exact decisions to identify the optimal response profile and all of its distinct successors. This can require less than identity of the pay-plus-worth target. On the one-write lock I expect lived rows to identify a jointly useful code even though every separate response is strict. I will test whether minimizing the exact squared score suffices.

For one coding occasion and free decoder tables, call a profile the list of best responses at each possible later question conditional on the raw input. Assume full question support and unique optima. A code attains full pay exactly when its cells refine equality of these profiles. Necessity follows from a strictly positive loss on any question where two types in a cell disagree. Sufficiency follows by using the common answer. The minimum number of labels is the number of profiles. With ties the requirement becomes a nonempty intersection of optimal responses in each cell at each question. Pairwise intersections need not suffice.

For recurrent use fix a reference with unique demanded responses on the histories to be implemented. Take histories just before fresh contexts. Assume a common feasible alphabet of subsequent observed rows, including the issued act and incoming context, and require exact implementation on the specified histories and their extensions. Two histories can share a deterministic memory state only if their response profiles agree **after every common finite observed suffix**, including the empty suffix. Indeed a deterministic update on the same rows preserves equality of codes. Conversely this equivalence is preserved by appending one row, since any further suffix can be prefixed by that row. Its classes therefore admit a well-defined recurrent write and the demanded read. With common support and a finite index this proves exact minimality, counting all information available across rows, including fitted weights. For different supports the necessity still holds on common continuations, but pairwise compatibility alone need not be transitive. Requiring correctness off the actual reachable support is stronger than pay equality from one birth. This is an existence test for a reference, with no search over possible continuations. Equal response profiles today alone fail even for two raw signs with a compulsory identical act now and the sign question after the same blank row. And (149) demands more than this exact implementation test when the read must also forecast pay levels.

**When lived rows suffice.** For finite recurring one-write problems, suppose actual paid rows identify the original type and question after payment and give a bounded unbiased response vector by known sharing, with each needed pair recurring with linear counts except for exponentially small tails. Future types and questions have action-independent law. Fit each response mean directly from those rows. At a write, equality of the fitted best-response profiles gives the proposed classes. The read can be the best response to their pooled facts since all members agree. This prices no learning act. For any fixed positive minimum gap, bounded martingale concentration and a finite union give exponentially small probability of any wrong profile beyond pair $n$. If the true number of profiles fits the budget, a wrong number of fitted classes also costs only that exceptional probability. Any behavior on irregular prefixes preserving sampling suffices for the bound. If labels are sent before any new row changes the profile table, the error probability is summable and expected total loss bounded. The fact table costs order types times questions times responses even when the message between rows is one bit. Permanent weights must not transmit the current raw input to the decoder outside that message. In the one-write lock the paid product itself identifies the raw type, question and both responses. Thus this positive result applies and the new classes group by $S$. The obstruction is to improvement with a frozen decoder. The argument does not recover missing raw labels from an arbitrary lossy recurrent code.

**Failure of the squared score as a choice of memory.** Let a fresh $X$ be uniform on $-9,-1,1,9$. One bit is sent and a sign response earns $aX$. Multiplying by the sign recovers the response fact. At fixed sign during scoring, minimizing the squared score after best conditional mean refitting maximizes the second moment of the cell means. Isolating either extreme gives $(81+3\cdot9)/4=27$, isolating either inner point gives $1/3$, the three balanced splits give $25,16,0$. Randomization cannot improve the maximum, since each cell contribution is a squared sum divided by its mass, convex in assignment probabilities. Both extreme-isolating optima earn only $(9+3\cdot3)/4=4.5$ after best sign reading. Grouping by sign earns 5. The score controls a bill through (150)–(151). Its minimizer under a tight budget need not maximize pay.

**Proof status.** WriteResponse.lean checks (147) for two labels, the strict write and read responses, full optimum and squared error of the lock, the finite residual comparison from the two return balances, the supported square inequality and the missing-row bound, and (153) given orthogonality. It also checks the suffix interpolation and nonpositive closure, the strict price comparisons and endpoint signs of the example, the contradiction for a coherent mean optimum, the finite variance split in (156) and the finite information inequality given the two moment bounds for (159). By hand are minimality and local stability, the conditional probability and telescoping steps, projection and identifiability, the historical equations and mapping of counts to the example, uniform-price integration, value inclusion, differentiation and integration by parts, the recurring profile argument and the score counterexample. No new simulation.

## After 380. Predictions before derivation

1. I expect the pooled present-way arm of v3 to give its own exposure and $O(\log T)$ expected loss against the full informed optimum. The proof I will try uses only the fitted law's own optimality residual to control one improvement per row. If taking at unknown is absent, the gain would have to be zero. If passing everywhere is absent, the gain would have to be at least half, exceeding the mature take pay. Once a pass somewhere fixes its replacement rate at every label, a known subject cannot stop taking forever. This argument may fail for the separate rates.
2. I predict a more general sufficient condition. For every set of factual counts that have become accurate, every compatible greedy read has some appreciable traffic on the missing facts or enough information already for all its answers. A condition on a stationary read alone might fail while the read is moving. I will try to control its changes by the logarithmic total variation of sample means and common renewal.
3. The write example of (147)–(148) should survive even exact present-way revaluation. I expect the same condition on visits to suffice for those write comparisons that really do have an invariant shared outcome law, but the whole joint optimization will still fail when the meaning of a code is defined by its reader.

### Endogenous exposure from the present way

**Claim.** For the unforced pooled present-way arm of worth_on_belief_v3.py, expected loss against the informed optimum is $O(1+\log T)$. This also bounds loss to Bayes. With the smooth prior of (159) the order against informed is sharp. The proof uses the known price law of v3. Neither compulsory offers nor added variation are needed.

Here is a more general sufficient condition. Work conditionally on a common law. Assume finite sufficient labels, bounded fitted and true rewards and offsets, a known fresh context law given the label and fixed positive true common renewal mass at $U$. Count observations of **shared primitive facts** such as a replacement flag, rather than occurrences of all controlled cells. Each of $J$ counts increases by zero or one per row. The moments they estimate must be invariant given the opportunities used to collect them, or recoverable as a stable function of such moments. Write $\Theta_t$ for fitted reward and landing rows, $\Delta_t$ for their maximum change since the preceding row with landing measured in absolute row sum.

* Except for probability $Ce^{-cm}$, simultaneously at every sample count at least $m$ each primitive estimate is accurate to a small fixed tolerance. On this event every fitted model even at smaller counts has common reset mass at least $c/m$ on $U$. Total movement $\sum_{t<N}\Delta_t\le C(1+\log N)$, as for ordinary means by summing the reciprocal of each fact's own count. At mature counts require fixed positive renewal and stable moment estimation with bounded sample increments of order inverse count. For ratios require the denominator bounded away from zero in normalized units.
* Assume probability of a changed response under the same fresh context is Lipschitz in the vector of answers before known offsets. Bounded densities of pairwise offset differences suffice. Use (138)'s near-tie bound at truth for the rate. The v3 read at the new facts takes greedy responses to the previous worth, evaluates **that** response by one average-pay solve, then issues the greedy response to the resulting worth. All labels are evaluated. There is no iteration to an optimum inside a row.
* Let $\sigma_t$ be the optimum under the current fitted model, used only as a reference in this proof. Write $v_j(\sigma)$ for stationary probability of observing fact $j$ under a fixed response in the **true** body. For each compatible fit on the stated event, put $D_t=\{j:N_t(j)<m\}$. For fixed $p\ge0$ require
$$
 D_t\ne\varnothing\ \Longrightarrow\
 \sum_{j\in D_t}v_j(\sigma_t)\ge c m^{-p},\qquad
 D_t=\varnothing\ \Longrightarrow\
 \min_j v_j(\sigma_t)\ge c .                                       \tag{160}
$$
Only one missing fact needs traffic at a time. A fact already identified from the others need not be counted separately. This condition will be checked algebraically on v3. The method estimates no stationary distributions.

**Tracking.** For comparison fix $m$ and subtract $\lambda=\min(1/2,c/m)$ times unit mass at $U$ from every fitted transition row throughout. This picks an additive constant. Denote the resulting maximum operator by $T_t$, its single-response version by $T_t^\pi$, its optimal fixed point by $u_t$, the normalized actual evaluation by $y_t$. These monotone contractions have modulus $q=1-\lambda$. For the policy $\pi$ evaluated at row $t$,
$$
 y_t=T_t^\pi y_t,\quad T_t^\pi y_{t-1}=T_t y_{t-1},\quad
 T_{t-1}y_{t-1}\ge y_{t-1},\quad y_t\le u_t .
$$
All values have sup norm at most $C/\lambda$. By contraction $\|u_t-u_{t-1}\|\le C\Delta_t/\lambda^2$. Also $T_t y_{t-1}\ge y_{t-1}-C\Delta_t/\lambda$. The nonnegative inverse for the current $\pi$ has row sum $1/\lambda$. Summing successive geometric lower bounds on its residual gives $y_t\ge T_t y_{t-1}-C\Delta_t/\lambda^2$. Thus with $E_t=\|u_t-y_t\|$,
$$
 E_t\le q E_{t-1}+C\Delta_t/\lambda^2,\qquad
 \sum_{t<N}E_t\le C m^3(1+\log N).                                  \tag{161}
$$
The first evaluation costs $O(1/\lambda)$. Issued responses differ from $\sigma_t$ with probability at most $C E_t$ on any label. Summed variation of $\sigma_t$ is at most $C m^2(1+\log N)$ by the bound on optimal fixed points and Lipschitz context assumption.

**Traffic.** For a fixed $\sigma$, let $P^\sigma$ be its true transition matrix and $g_j^\sigma(s)$ its conditional probability of observing fact $j$. Both change at most by a constant times probability of a changed act under common contexts. The equation
$$
 \psi_j^\sigma-P^\sigma\psi_j^\sigma=g_j^\sigma-v_j(\sigma)\mathbf1
$$
has a bounded solution Lipschitz in those response changes by the fixed **true** renewal subtraction and inverse identity. Multiplying by stationary traffic identifies its constant. For a set of counts add the solutions. Let $I_t(j)$ indicate that the actual row adds to $j$. For a predictable set $D_t$ changing at most $J$ times, on a fixed interval among the first $N$ rows,
$$
 \left|\sum_t\sum_{j\in D_t}[I_t(j)-v_j(\sigma_t)]\right|
 \le C m^3(1+\log N)+|M| .                                          \tag{162}
$$
Indeed center the actual sum of indicators **plus** the corresponding $\psi$ on the next observed state before the fresh draw. Its mean differs from that under $\sigma_t$ by at most $C E_t$. Apply the equation and telescope the state terms. Endpoints and set changes cost $O(1+J)$ times a fixed bound. Remaining variation is bounded by that of the reference responses. The centered sum $M$ has bounded increments even on inaccurate prefixes because the true renewal bound holds for every response. The estimate is applied on the accuracy event, but centering is done before intersecting it.

Take $m=\lceil N^\epsilon\rceil$ **only for this proof**, $0<\epsilon<\min(1/(p+3),1/(2p+2))$. Apply (162) to the missing set on the first half. It only shrinks and the summed observed indicators while missing are at most $Jm$. If still nonempty at halfway, (160) requires summed mass at least $c\lfloor N/2\rfloor m^{-p}$, exceeding $Jm+C m^3(1+\log N)$ by order $N m^{-p}$. A bounded martingale tail and the original accuracy event exclude this except with probability $C\exp(-cN^\eta)$ for some $\eta>0$. On the second half apply (162) separately to each count, now with constant lower stationary masses. Hence
$$
 \Pr\{\min_j N_N(j)<c' N\}\le C\exp(-c N^\eta).                       \tag{163}
$$

**Pay.** Apply (163) at age $\lfloor N/2\rfloor$ and use bounded conditional mean concentration at linear counts thereafter. Up to stretched-exponential probability redo (161) on this interval with a fixed $\lambda>0$ and $\Delta_t\le C/N$. The first evaluation on this interval is bounded by the now uniform inverse, regardless of older policies. Thus $E_N\le C/N$ there. The fitted optimal comparison differs from the true one by at most a constant times current model error by the same fixed contraction. At linear counts the expected squared error on regular prefixes is $O(1/N)$ by the martingale second moment divided by the squared lower count bound. Apply (138) before the current price, charging exceptional prefixes by bounded true gaps. This gives row loss $O(1/N)$ and $O(1+\log T)$ in (132). A fixed strict gap and exponential concentration at linear counts give bounded expected total instead.

### Checking (160) on v3 pooled

Use five counts. Takes at $U,H,L$ estimate their gross pay means $\mu_s$. At $U$ the same takes estimate the conditional surviving landing frequencies by a ratio. All takes pooled estimate $k_1$ and all passes pooled estimate $k_0$, their replacement chances. At known labels the conditional surviving landing is exactly stay, including its birth row. At $U$ passing always stays at $U$ as a label. By bounded martingale concentration at each sample number followed by a union, beyond $m$ samples each mean stays close to truth with failure $Ce^{-cm}$. For $U$ takes apply this also to the survival and joint survival-landing indicators. Survival fraction then exceeds .9, so the ratio is accurate. Summed movement is harmonic separately for conditional counts. Before $m$ samples the positive half-counts imply $\mu_s,k_0,k_1\ge c/m$, and at known labels $\mu_j\le1-c/m$. These inequalities remain true at mature counts on the good event. Every fitted transition gives at least $\min(k_0,k_1)$ mass to $U$. At mature counts use small fixed tolerances ensuring $\mu_U<.5$, $k_0\ge.015$, $k_1>k_0$ when both rates are mature. In the last condition use tolerances smaller than .005. All constants work uniformly for the good-subject prior range in (159).

For the optimal reference at the fitted facts let $d_s$ be the advantage before price, $f_s$ its clipping to $[0,1]$ and $g=\phi(d_U)$ the gain, normalizing $h_U=0$. The following implications concern this reference, with actual decisions connected by (161)–(162).

1. At known labels $h_j\ge-g/k_0$ by the option of passing. Hence $d_U\ge\mu_U-g/k_0$. Necessarily $d_U>0$. For $d_U\le1$, $g=d_U^2/2\le d_U/2$, so
$$
 f_U\ge \min(1,2k_0\mu_U/(1+2k_0))\ge c/m^2 .                        \tag{164}
$$
Under the true law $U$ has stationary mass at least .02 by renewal. Takes there thus cover any shortage of $U$ takes or pooled takes. They also give each known label stationary mass at least $c/m^2$ because both surviving disclosures occur with fixed positive probability.
2. Once $U$ take facts are mature, $\max_s\mu_s\le1-c/m$. Fitted stationary average pay cannot exceed $\max_s\phi(\mu_s)$, since even the best immediate response at each label has that upper bound. Thus $d_U\le\max_s\mu_s$. Passing at $U$ has mass at least $c/m$ and covers any shortage of pooled passes. Passes at $U$ report replacement even though the retained label is unchanged. The flag must be observed.
3. Once both pooled rates are mature, set $\delta=(k_1-k_0)/k_0>0$, bounded above. At either known label, as in (157),
$$
 d_j+\delta\phi(d_j)=\mu_j+\delta g\ge\mu_j .
$$
Thus $f_j\ge\min(1,\mu_j/(1+\delta))\ge c/m$. Together with step 1 this gives stationary mass at least $c/m^3$ for any remaining take count. When all five counts are mature every lower bound becomes a positive constant.

This proves (160) with $p=3$. The constants can be very small. The reported zero flags in 400 lives neither imply this theorem nor estimate its constants. The result here concerns the given v3 measurement arm with its exact conditional sharing and known context law. With unpooled rates a pass at $U$ no longer measures the missing pass rate at high. On a label that never passes, the estimated pass rate can remain $.5$ while the take rate is near $.03$. Then the sign of $\delta$ reverses and the pass comparison need not open. Thus this proof genuinely uses the sharing premise.

**What transfers to writes.** Equation (161) needs the same physical conditional law given the pre-decision label and the choice as the response changes, apart from the separately controlled $\Delta_t$. This applies if a write is itself an issued control on a sufficient retained state with invariant measurable consequences and the same exposure and smoothing premises. It does not generally hold when the nominal successor state is a message whose meaning changes as its encoder changes. The example in (147)–(148) already uses exact present responses on both sides and a single fresh pair at a time. Replacing all historical responses by present ones leaves the strict lock unchanged. The result is a sufficient exposure theorem for a present read under identified sharing, not a general theorem about learning the labels from scratch.

**Proof status.** PresentExposure.lean checks the inverse tail inequality, the perturbed improvement step and summation in (161), the finite traffic charge given the discrepancy bound, (164) on the interior range and the known-label equation and lower bound. The operator and matrix arguments, concentration, occupancy and Poisson comparison, verification against the v3 code and full loss result are by hand. The proof concerns the exact arithmetic arm in the indicated file. No new simulation.

## After 381. Predictions before derivation

1. I predict one genuinely **vacant** code rules out a strict local optimum of the jointly refitted one-write objective short of full pay if an assignment can split. One more **occupied** code than the number of demanded profiles will not suffice. I expect strict locks with arbitrarily many occupied labels and only two necessary profiles. For irreversible merging from complete detail I expect the number of true profiles to suffice under exact identification, plus one place to hold a new detail, provided only one unresolved detail is pending.
2. I expect a finite test based on the next pair of retained labels under a common observable row, plus equality of demanded responses, to propagate a merge certificate through recurrence. There is no distribution-free deadline to learn the test. For delayed random access I expect an exponential number of labels in the number of bits that must survive, even with one current response. Delay alone should have no lower bound.
3. I predict additive accounting of the true cost if the price uses the current fine state before each write. Local squaring or conditional averaging can compound under later merging. I expect a bound using a sum of first failed agreements, with a time multiplier unless future uses have uniform renewal or the price already includes all remaining consequences.

### A spare code and a vacant code have different guarantees

Consider finite raw types $i$ of positive mass, one write and one question with common full support. A decoder profile is a table of responses to questions. Let $J_i(d)$ be the conditional expected pay of profile $d$, with unique maximizer $d_i$. Write $P$ for the number of distinct $d_i$, $N$ for the number of raw types, $K$ for available labels. Fix the law. Exact occupancy, sufficient observations to compare responses and a decoder table free across labels are important here.

**A vacant label.** If the current code loses at any type $i$, move any positive fraction of that type to a vacant label equipped with $d_i$. This strictly increases pay even without refitting the other labels. Thus no suboptimal local maximum with a vacancy exists in assignment space **after best refitting**, allowing small stochastic reassignments. In a deterministic table one reassignment suffices. For separate slopes on an unoccupied decoder the direction changing its answers is flat. A coordinated change or exact refit can be necessary. If the detail is already irreversibly lost, the premise that one can separate the type has failed.

**All labels occupied.** For any $K\ge2$ let $j=1,\ldots,K$ and $S=\pm1$ be independent uniform inputs. Questions $Q=1,\ldots,K$ are uniform. Pay for sign $a$ is $aS$ times a positive weight. At type $(+,j)$ the weight is 3 at question $j$ and 1 elsewhere. At type $(-,j)$ it is 1 at $j$ and 3 elsewhere. In particular the full optimum has only two answer profiles. Use code $j$ irrespective of sign and read plus at question $j$, minus elsewhere.

* Each code's mean signed coefficient is 1 at its own question and $-1$ elsewhere, so its reader is strict and earns 1 on average.
* Either sign at $j$ loses $2(3-1)/K=4/K$ by switching to **any** other code. For the positive sign the wrong switch loses the valuable yes and saves one cheap no. For the negative sign it introduces a costly yes and repairs one cheap error.
* Storing the sign achieves 2. No pair of occupied codes agrees on all questions. Each merge strictly hurts even with refitting, since at a differing question strictly positive masses demand opposite answers. The finite strict margins imply local maximality against all sufficiently small stochastic reassignments with refitting.

This includes three occupied codes for two needed profiles. Even unlimited width as a function of $P$ alone cannot exclude strict locks across finite bodies. The example modifies the magnitudes in write_lock_width_v1.py for the negative types. It is not a claim that all slow runs on that code are locks.

**Tight count for strict locks.** At a strict assignment optimum with exact refitting, two occupied profiles must be different. Even if stochastic assignments are allowed, fixing a best decoder makes pay affine in each type’s assignment. A split has an improving side or a flat direction, so strict optima must be deterministic. Any cell pure in its demanded profile must use it, and no other cell can contain a type with that demand, since switching to the pure decoder would be weakly better. At a suboptimal point some cell is mixed, requiring at least two profiles not used by pure cells. If $b$ cells are pure then
$$
             b\le P-2,\qquad N\ge b+2(K-b)\ge 2K-P+2 .             \tag{165}
$$
Thus $K>(N+P-2)/2$ excludes strict suboptimal occupied locks. Even a single mixed cell cannot be a strict suboptimal lock here when $P\le K$, since it would give $b=K-1$. The bound is sharp for $2\le P\le K$ by starting with the construction on $K-P+2$ occupied mixed cells and adjoining $P-2$ singleton types with fresh distinct optimal response actions. Make each added action worse than either sign on old types and give its singleton a unique maximum at every question. No old assignment can improve by using an extra profile. Extra raw types can duplicate existing ones by splitting their mass. The count concerns strict locks, not finite-time gradient convergence. For the four raw types of 381 there is no strict suboptimal lock at three occupied codes under these assumptions.

**When the proposed merge rule works.** Start with raw detail. If the complete true profiles of the held sources are known, merge only cells with identical profiles. Purity is preserved by induction. $P$ persistent labels suffice and are necessary, and $P+1$ places suffice to compare one **pending** raw item to all existing pure labels before releasing a place. This assumes every pending item is identified before another needs room and old profiles remain stable. It does not suffice to compare today's best answers of already impure cells. In the example every code is impure and no two match. Nor does this theorem imply one observation identifies a noisy profile. A read can require separate statistics for the evidence still being accumulated, even if the current decision uses only one label.

**Rival against the read itself.** More seriously I predict that even a merge preserving *every* later optimal response after *every* common suffix can break an earlier comparison by the present-way worth. The response table remains implementable, but the value propagated upstream cannot be reconstructed from the compressed landing alone.

Take a source with fresh price $c$ uniform on $[-1,2]$. Act A pays $-c$ and leads to high, B pays zero and leads to low. At either landing there is only one response, paying 1 at high and 0 at low. Then return to the source. Both landing profiles agree, and after that forced row even the physical state agrees. The unmerged comparison prefers A for $c<1$. After merging high and low, the fitted next worth is identical for both source acts whatever its fit; the greedy read prefers A only for $c<0$. Both acts and both landing types still occur. The gap per two rows is exactly
$$
                     \tfrac13\int_0^1(1-c)\,dc=\tfrac16 .             \tag{166}
$$
Even perfect present-way fitting on the kept labels gives this error. It is irreversible if the two landing facts are forgotten. A separate common response table can implement the correct source rule. A fact about the **amount** to be propagated to each incoming comparison is missing in pay plus next retained worth. In (150) the full conditional residual at the terminal merge has different traffic under the two ways. Predicting only the best later act misses that charge.

## After 382. Predictions before derivation

1. I expect the booking to be exact for any delay if made as a credit **and a debit**, using the same amount on both sides of a visit. A wrong but consistently used amount should still telescope in the total, while its comparison errors can cost linear pay after compression. A fitted coarse value can absorb the debit only if centered for the right traffic or entered directly into its source account.
2. I predict that one step needs only the just-issued row, not the score of 367. A backwards score can send a late answer to an earlier slope, but the projected trace at a merged state should lose exactly the identification the proposed booking needs.
3. One vacancy should be valuable for a joint refit, but refilling it by cheap irreversible mergers can fail even before recurrence if unknown profiles are pending. Delayed raw bits should force storage proportional to the unresolved distinctions. A positive certificate should price both the spread of the later act comparisons and errors in the credit propagated backwards.

### The repair. Book a visit once on each side

Write $H_t$ for the full history just before an offer, $I_t$ for what is available to the reader, including its weights, and $x_t$ for the fresh offer. Use a full reference pre-offer value $V_t(H_t)$ and retained value $h_t(I_t)$. For an exact finite-life bill these are the reference Bayes value and a predictable read, with both terminal values zero. For the informed average-pay bill use its relative worth at the true sufficient state and allow the bounded terminal term in (132). Denote the fine value less the retained value at this visit by $D_t=V_t-h_t$. Use the actual history and weight updates on each row. The reference is used only in the proof.

**Exact algebra.** For any amount $B_t$ computed on arrival, the balanced payment and its total are
$$
 R_t^b=R_t+B_{t+1}-B_t,\qquad
 \sum_{t<T} R_t^b=\sum_{t<T}R_t+B_T-B_0 .                            \tag{167}
$$
On a complete course the endpoints vanish if set to zero there. This identity holds even for wrong, noisy and changing amounts. Recomputing the debit with a later fit instead delivers an extra sum of arrival credits less recomputed debits at internal visits. There is no reason those terms cancel. With $B=D$,
$$
 R_t^b+h_{t+1}(I_{t+1})-h_t(I_t)=R_t+V_{t+1}(H_{t+1})-V_t(H_t).
                                                                         \tag{168}
$$
Thus even the individual temporal differences agree. In (166) choose any shared terminal read $h$. Credit $1-h$ or $-h$ to the source on landing and deduct that same amount from the terminal row. Both terminal adjusted payments become $h$. The source comparison is repaired. A credit without a debit changes the total. Even if accidentally centered in the old arrivals it need not stay centered when the way changes.

For comparing actions the source debit is a common pre-act constant and can be omitted. For the **historical total equation** it can be debited to the arriving cell's aggregate immediately, before the specific response is known. Book the physical payment to that aggregate later. At a finite unfinished boundary there is one unmatched entry. For action-specific ledgers a common debit can be kept in a separate state baseline when estimating conditional action contrasts under common source weights. Otherwise the signed amount or the appropriate conditional correction has to survive until the correct account can be identified. No irreversible forgetting theorem follows from (167) alone.

### The bill with approximate bookings

On an actual visit let $Q_a$ denote the full conditional mean of $R_t+V_{t+1}$ given the fine history, fresh offer and act $a$. Put $\bar Q_a=\mathbb E[Q_a\mid I_t,x_t]$ with the **same** source law for every available act. Write $F_a$ for the retained prediction, including the incoming credit at the next write, before the current debit. Define
$$
 \begin{aligned}
 L_t&=\mathbb E[\max_a Q_a\mid I_t,x_t]-\max_a\bar Q_a,\\
 J_t&=\max_a\bar Q_a-\bar Q_{a_t},\\
 e_{ta}&=F_a-\mathbb E[R_t+B_{t+1}+h_{t+1}(I_{t+1})\mid I_t,x_t,a],\\
 b_{ta}&=\mathbb E[B_{t+1}-D_{t+1}\mid I_t,x_t,a].
 \end{aligned}
$$
Conditioning on $a$ here means the same starting mixture with that act issued, not a differently selected subpopulation. In particular $F-\bar Q=e+b$. If a read uses yesterday's $h$ at the landing, its change of evaluation belongs in $e$ or the booking. Direct conditioning of the full Bellman difference gives
$$
 V_{\rm Bayes}(T)-\mathbb E\sum_{t<T}R_t
    =\sum_{t<T}\mathbb E[L_t+J_t],\qquad
 0\le J_t\le \operatorname{osc}_a(e_{ta}+b_{ta}) .                   \tag{169}
$$
The bound subtracts two answers and uses the fitted preference. The identity takes a finite-life Bayes reference. With a known-law average reference use the same row gaps in (132). If the reference has access to the common type, that type goes inside the fine conditioning. All prices are on histories reached by the reader. $L_t$ vanishes exactly when the full maximizing sets have a common available act almost surely at that read. This is the precise action part of the proposed repair. It is priced at **use**, including uses after subsequent writes. A sum of losses at current actions at the moments of erasure is not equivalent.

A perfect booking requires only the appropriate conditional mean of $D_{t+1}$ up to an action-independent offset. Its projection onto the available incoming information suffices by the tower property when that information includes the conditioning of the requested forecast. Exact $D$ is generally unavailable. In particular (169) is an identity and a conditional certificate, not a data-only way of deriving the continuation. For a measurable version of the bill use (150)–(151) on $R^b$ with the actual signed entries and adjust the endpoints by (167). This uses only the same fitted continuation on each row. If prices are compared before debit, retain the known source baseline in the closure residual. With exposed stable comparisons the squared score (143) can estimate differences of forecasting errors. It cannot certify correct booking on abandoned comparisons. In (169), if each needed action's answer error is exposed with conditional probability at least $\beta$ over fresh contexts after offsets, then Cauchy bounds the sum of expected ranges by $2\sqrt{T/\beta}$ times the square root of summed issued squared answer error, provided the errors are context-independent after those offsets. Unsupported gaps require their own allowance.

**Moving error.** In (166) let the estimated high-minus-low credit be $1+\epsilon$ in the price support and the terminal baseline be common. Then the source cutoff is $1+\epsilon$ and loss per pair is $\epsilon^2/6$, by integration between the cutoffs. This holds conditionally for every predictable error on a fresh pair. A fixed small error therefore costs linear pay even though the books telescope exactly. A conditional squared error of order $1/t$ instead costs logarithmic pay here. In a general recurrent body with action shifts at a margin the same distinction is (138). Under (160)–(164) for an actually sufficient fine read, any pre-merge answer or value contrast computed at the tracked present evaluation has mean square error $O(1/t)$ on regular prefixes with a bounded exceptional allowance. This follows from the inverse bound, the rate after (163) and the factual moments. After an irreversible merge those hypotheses can cease to hold. No v3 guarantee survives without checking the retained facts and the comparison costs again.

### When the writing row is gone

For a one-delay pair let $p$ index the incoming controlled row, $\phi(p)$ its regression features, $i$ the held detail and $B(i)$ a correction. The addition to the right side of the factual normal equation is
$$
 \mathbb E[\phi(p)B(i)]
    =\mathbb E[\mathbb E[\phi(p)\mid i]B(i)] .                       \tag{170}
$$
Booking immediately needs only that row's features. If the correction is revised later, the sufficient statistic for a fixed finite detail table is the sum of incoming features at each detail, to be multiplied by the change in its correction. Equivalently, if $C_i=\sum_{t:i_t=i}\phi(p_t)$ then the total correction at today's amounts is $\sum_i C_i B_{\rm now}(i)$. This is an exact retroactive correction on the same rows, provided feature meanings have not changed. For tabular features it stores the cross-counts of producer and detail. For arbitrary future corrections their product is the linear map that must be recoverable. Corrections supported on individual details recover all its columns. A known lower-dimensional correction space needs the images of a basis. Replacing varying past entries requires subtracting their previously booked weighted total, or keeping the physical total separately. No such memory is needed **per instance** once a correct permanent amount has been entered. This does not make learning an arbitrary booking function or revising past entries free.

The trace of 367 is a conditional expectation for a particular slope, including earlier acts, not the full incoming feature table. It is sufficient for the corresponding derivative if conditioned on the still-held detail with the correct law. It need not span the individual comparison credits. After projecting both sides onto the merged cell the missing cross term is the expected within-cell covariance of $\phi$ and $B$. For an equiprobable incoming sign with $\phi=i=B(i)=\pm1$ the required product is 1, both pooled means are zero. Even the mean credit of every merged arrival is then useless. The full row's own score before projection can still carry this particular product. This identifies precisely when a trace works and when a missing association cannot be reconstructed.

A stronger sufficient test for a recurrent merge requires a common fresh context and availability law inside each retained cell, and that the balanced pay **and** transition probabilities of the next kept label given a retained source, context and issued act have the same conditional means across its fine histories. The booked amount must be computable at the write or already absorbed into these identifiable means. For a fixed code with bounded amounts, induction in the finite equations (or normalized contraction for average pay) then gives the same optimal adjusted answers at every history in a cell. With zero end amounts full pay is preserved. Under (160) on this retained law the present-way theorem applies directly. This is stronger than equal profiles. A potential only compensates differences of levels. For example two types with the same strict preferred response but different immediate *gaps* and an identical next state cannot have their gap difference removed by subtracting a common source amount. Their mean gap can suffice for the shared best response, but full controlled moment equality fails.

### A recurrence test on kept detail and a limit to the spare

Suppose a finite detailed state and its real successor are both recorded while detail is held. For exact response preservation with unique optima and a common feasible alphabet use the following tests on those records.

* Group states with identical maximizing response profiles at the current questions, using the detailed answers. At an empirical error bound $\eta$ on answers, a fitted lead greater than $2\eta$ certifies the same true response. Unsupported alternatives are not certified.
* Refine each group by the successor group recorded at each common incoming row symbol, including issued act and observed context where relevant. With a deterministic detailed write, a witnessed symbol gives its successor directly. A missing entry is unknown. Repeating the test on the finite **recorded relation** refines exactly by increasing suffix length, by induction. Each strict refinement increases the number of groups, so there are fewer than the number of detailed states many strict refinements. On a complete table this is the recurrent equivalence preceding (166). There are no hypothetical physical transitions. For noncommon support the pairwise test need not define an equivalence. For stochastic landing laws, equality of aggregate probabilities and balanced moments is a sufficient controlled-law test instead.
* The supported response test concerns implementation. For a greedy reader also test the incoming corrections in (169), or verify the stronger balanced conditional moments above. The association in (170) must be preserved as long as those credits may need revision. When the label meanings change, old observations cannot be treated as measurements of the new labels without a valid common map.

With stable finite tables, each needed symbol witnessed at a linear rate with exponential count tails, a positive response gap and exponentially concentrating detailed answers at fixed accuracy, a union bound gives exponentially small probability of any wrong supported class after $n$ observations, with constants depending on coverage. In v3 use the stretched-exponential fixed-accuracy bound instead. Finitely many classes alone give no such rate. For a suffix with chance $p$ of being exposed on each independent occurrence, probability of no exposure in $n$ occurrences is $(1-p)^n$. Two laws agreeing until that suffix cannot be told apart by those rows. A one-time permanently mistaken merge with positive probability can cause linear expected loss, even if the chance was tiny. Summable current errors require that later evidence can reopen a distinction or that the irreversible certification was exact.

**What delay can cost.** A fair independent string of $d$ bits arrives one bit per row. No choice matters before a final uniform index asks for its bit for pay one if correct, zero otherwise. Every earlier response profile is a singleton and each detailed string has the same optimal remaining value 1. All value corrections between strings are zero. In the last pre-question state the number of required codes for zero loss is nevertheless $2^d$, counting everything carried, including weights. Distinct strings differ on some common question. More quantitatively let $p$ be the error of the best retained answer and $K$ the number of possible carried messages. With $h_2$ binary entropy in bits,
$$
         d[1-h_2(p)]\le\log_2 K,\qquad
         p\ge (1-K/2^d)_+/d.                                       \tag{171}
$$
For the first bound the conditional entropy of the string given the message is at most the sum of the entropies of individual bit errors, at most $d h_2(p)$ by concavity. Information in a $K$-valued message is at most $\log_2 K$. For the second, each decoded string is exactly right for at most one source and every other source misses at least one bit. Randomization cannot increase the exact decoding probability above $K/2^d$ by summing over messages and their output distributions. Thus one spare does not cover simultaneous pending details. In this body all the storage is needed for later acts. At the other extreme, if only parity can be asked, two recurrent labels suffice for every $d$. An observed sign followed by arbitrarily many blanks and a single sign question likewise needs just two labels. Delay alone sets no universal size. With $d$ binary suffix observations and one binary response at their end, there can even be $2^{2^d}$ distinct answer tables if the initial input carries an arbitrary table of $2^d$ response bits. The size of the possible raw input matters.

**Compounding.** If any incorrect merge at row $i$ alters responses for $L_i$ further rows, each full reference gap bounded by $G$, a union bound gives at most $G\sum_i\mathbb E[1_{\{\text{failure at }i\}}L_i]$ for the affected rows. This requires that all other responses agree, or a separate charge for their errors. The intervals may overlap, so this can overcount. If conditional survival of each effect is at most $(1-\lambda)^k$ at lag $k$, the multiplier is at most $1/\lambda$. Physical replacement alone does not imply that a learned weight error has disappeared. Without such a bound an erased fair sign can cost $L/2$ despite an identical compulsory act now and bounded row pay. After the blank the sign is requested once. A correct answer leads to $L$ rows of pay one and a wrong answer to $L$ rows of zero. No response after that request can undo the landing. The actual reference opportunity at the request is already of order $L$. The same linear loss with bounded per-decision reference gaps occurs if an irreversible encoder mistake maps both signs to one code on all subsequent independent sign problems. Each new problem then loses $1/2$, though the mistaken change to the encoder happened only once.

The exact bills do add at the right times. Under (169) every realized response is charged once for the fine comparisons absent **then** and once for misreading those still available. For nested merges on the same conditional task, the decrements in expected maximum of conditional answers telescope across the successive coarsenings by the tower property. Applying the same original-task pair price to later changed tasks or pricing only the immediate response at each deletion has no such guarantee. A perpetually vacant place is helpful when a fresh split can be refitted and equivalent full profiles can be safely merged. It supplies neither the pending storage in (171) nor the missing evidence in (170).

**One-delay corollary on observed pay.** I predict exact repayment is possible without a separate value function at the two merged landings of (166), provided the incoming features survive one row. Let $Y$ be the actual terminal pay under the common response and $h$ any shared pre-terminal baseline on that visit. At settlement the signed correction $Y-h$ credited to the writer and debited from the terminal gives the terminal adjusted pay $h$ exactly. The writer's target including the retained landing baseline is $R_{\rm source}+(Y-h)+h=R_{\rm source}+Y$. This is unbiased at the correct common response on either incoming class even when $h$ is wrong. Relative to using the conditional expectation of $Y$ given the full landing and producer, this adds exactly the expected conditional variance of $Y$ to the mean squared target error for a predictor fixed at source, by conditioning. If terminal responses are improving, this estimates the issued response, not automatically the present best. If the writer features are gone too, recovering the individual credits from pooled terminal pay is the association problem in (170). This positive result uses a fact revealed by the actual row and one outstanding incoming record.

**Proof status.** MergeBooking.lean checks the positive gain of a move to a vacant label, the count arithmetic in (165), arbitrary-width strict decoder preferences, aggregate switching loss and gap, telescoping and exact transfer (167)–(168), the finite conditional split and comparison inequality behind (169), correction of an old weighted sum and the injective message bound behind (171). By hand are strict-lock minimality and its construction with added profiles, the integrals, stochastic conditioning and estimation claims, common-suffix and controlled-law tests, trace interpretation, entropy bound, delay and one-delay analysis. No new simulation.

## After 384. Predictions before derivation

1. I predict that observing an uninformative row leaves the posterior of the **old** hidden kind alone. This will preserve the next posterior only if its hidden transition also preserves that law. Evidence of no replacement as reported by the body may still hide another transition. To infer a link from other labels I expect an operator on the posterior shared across labels, identifiable on a spanning set of actually observed sources. A per-label tendency to copy is weaker.
2. I expect the lead's 5% is close but need not suffice. I will hold all true fitted facts fixed except for a single surviving pass at known high. I predict an exact threshold from the gain when high always takes, with a different result if the 5% lands at low rather than unknown. I also expect uncertainty over a permanent link and an independent error per visit to be different statistical laws.
3. I expect a strict lock even with exact posterior weights on every physical possibility when a comparison is never exposed. I will look for a body whose disputed act affects only the landing, with the same immediate returns under all laws, and give the Bayesian price on both sides.
4. For 384's implementation I predict the next-take wording hides a missing observation when a pass intervenes. I will check precisely which link is scored and whether the hypothesis of an unlucky switch is measured by the current outputs.

**Additional rival after the link audit.** I expect v2's transfer of the arriving detail counts to be exact for the immediate reassignment and wrong for the changed meaning of the source on subsequent rows. A common operator will cure this only if its observation statistics have invariant meanings too. I predict an exact finite-state update when the primitive operators are a fixed finite family, and impossibility of arbitrary retrospective splitting from old one-step counts. For 384 specifically I will test whether a shared unknown effect of a surviving pass on the two known states can be identified at low even if it shuts off all passes at high.

### How little weight closes the good subject

Hold every fact of v3 fixed at truth except the surviving pass at high $H$. Give it weight $w$ to unknown $U$, the rest to $H$. This is a weighted **landing row**, not a claim that uncertainty about a permanent mechanism is independent at each use. Test the average equation at the boundary where $H$ always takes. With $h_U=0$ it then has
$$
 h_H=(.4-g)/.03,\quad d_L+.25d_L^2=.1+.5g,\quad h_L=(.1-d_L)/.01,
 \quad g=\phi(.34+.291(.3h_H+.7h_L)).                                 \tag{172}
$$
The right side decreases with $g$. It is above $g$ at $.090$ and below at $.091$ (positive quadratic root for $d_L$). These equations do not contain $w$. The comparison at high is
$$
 d_H=.9+(.98 w-.01)h_H,\qquad
 w_c=(.1/h_H+.01)/.98 .                                              \tag{173}
$$
The solution is optimal exactly for $d_H\ge1$ on this branch by the average equations. The common renewal makes the normalized solution unique. Thus for $w\ge w_c$ passing at high has zero probability under the settled read. Numerically $g\simeq .09007658$, $h_H\simeq10.33078$, $h_L\simeq-4.01292$, $w_c\simeq .02008144$. At .05 the threshold is about 1.30290. My rival was wrong. To low instead the critical weight is $(.1+.01h_H)/[.98(h_H-h_L)]\simeq.0144633$. The true unmodified gain from (157) is about .09439148. When the sole wrong landing row is never used, the actual gain is the branch gain, so the cost is about .00431489 per turn for this isolated error. These are scalar calculations on the three-label equations, not estimates of the ten-label C run.

**What the code actually measures.** In learnt_memory_v2.c the update to D[pz][po] at lines 106–110 occurs only on a take. The identifiers pz,po are overwritten every row at line 140. A detail followed by a pass therefore gets no score even if a later take would reveal its effect. The link is rescored only on its own observation. Changes elsewhere cannot repair a permanently silent link merely by changing a prior used at that comparison. The prior at lines 112–119 counts one vote per other active source with evidence, not one per supporting transition. With three active labels and both other labels already showing stay, the odds of stay against a specified alternative are 15. A single first zero word gives likelihood ratios $U:H=7$ and $L:H=9$ at mature emissions. It cannot then move that link. This says nothing about other timings. The lead's audit found 41 of 97 wrong links with no observations, 67 including those with fewer than five, so a single bad sample is not a general account. Also the solve at line 87 uses .999999 in the linear system. The arithmetic (172) uses the exact common-renewal average equation. An arbitrary learned graph need not even have that common renewal just because a replacement frequency is shared.

### What belongs to a row, and what belongs to its old label?

Let $M$ be a deterministic interpretation of actual histories and let $f_M(H_i,a_i,o_i)$ be any one-row contribution to a fact table. For example a basis vector for source, symbol and successor, multiplied by pay. If the old total is meant to support the **new** interpretation $M'$, the exact correction on the same record is
$$
 S_{M'}=S_M+\sum_{i<t}[f_{M'}(H_i,a_i,o_i)-f_M(H_i,a_i,o_i)].         \tag{174}
$$
Both ends of an edge matter. For normalized statistics move numerators and denominators separately. If past labels were commands actually sent to the body, do not rewrite that historical event. This formula concerns the interpretation of observed facts, never the counterfactual rows another policy might have generated.

When $z'_i=L z_i$ for every old observation and every endpoint, with one-hot columns and a common map, source counts move by $L$ and transition counts $C_o$ by $L C_o L^\top$. This includes permutation and deterministic coarsening. If only the address of a detail is changed while its source remains fixed, moving that detail's outcome vector subtracts its old contribution and adds its new one, as in v2. Changing the meaning of the source itself requires moving the appropriate part of **its outgoing detail table** as well. Its successors may in turn be different sources. A split requires the old/new intersections, not just the separate margins. The old-name rows are still valid as records under the old encoder.

**Small impossibility.** Start with a single label. Compare two courses made of the words $A X a$, $B X b$ versus $A X b$, $B X a$, each followed by a common reset word, with the same start and end. All adjacent symbol counts agree, including the reset boundaries. All rows can be takes and all pay fields can be functions of the observed symbol. Hence even the full old one-step detail tables agree. Now distinguish $A$ from $B$ and carry that distinction through $X$. Among $X$ rows preceded by $A$ the next outcome is always $a$ in one course and never $a$ in the other. Repetition makes the incompatible count corrections arbitrarily large. Adding more intervening copies of $X$ defeats any fixed-order table in the same fashion. This is loss of provenance. A reassignment of the last edge alone cannot repair it. One can withdraw the whole affected evidence if it is separable from unaffected evidence, or withdraw the entire mixed statistic when it is not. Neither reconstructs the lost count. Outcome-selected retention can bias a mean even if its bookkeeping is exact.

**What suffices.** For fixed primitive contributions $u_i$ from actual rows, if every requested interpretation satisfies $f_M=L_M u_i$, keep $\sum_i u_i$. A read changes $L_M$ without touching past terms. Among additive linear statistics the required dimension is the span of the requested count functions on the possible row types, since every single-row total must factor through the statistic. For predictable invariant inputs $x_i$ and observed output vectors $y_i$, the same reasoning gives the two sums $\sum x_i x_i^\top,\sum x_i y_i^\top$ and their exact transformations under a common linear coordinate change. This works only when old inputs and their effects transform by that common map. Substituting time-varying posterior estimates as if they were fixed true inputs does not have this property.

There is also an exact recurrent construction under a structural assumption. Suppose a finite set of possible common operators $\theta$ on hidden kinds $s$ is specified by a prior. Let $A^\theta_{a,o}(s,s')$ be joint probabilities of the **observed** row including pay and the next kind. Carry the joint masses $w_t(\theta,s)$ and update
$$
 w_{t+1}(\theta,s')=
 \frac{\sum_s w_t(\theta,s)A^\theta_{a_t,o_t}(s,s')}
      {\sum_{\vartheta,i,j}w_t(\vartheta,i)A^\vartheta_{a_t,o_t}(i,j)} .
                                                                         \tag{175}
$$
Induction by conditioning on the issued row proves exactness, including adaptive acts that depend only on the observed record and private independent coins. An informative fresh context also has to be included in conditioning. All operators see the same observed word. No old observation was ever assigned permanently to the current most likely label. Changing that label tomorrow requires no correction. Memory is order kinds times common hypotheses in addition to the fixed laws. This is a finite-family existence result. It does not supply a prior over unknown operators, guarantee small memory for continuous unknowns, or permit arbitrary new hypotheses retrospectively. A fitted common operator trained on one guessed sequence of hidden labels is still susceptible to the very same stale counts.

### The shared law of a blank

With prior $p$, observing a symbol with likelihood $\ell_s$ multiplies each mass by $\ell_s/\sum p_i\ell_i$. This preserves $p$ exactly iff the likelihood is constant on its support, excluding null observations. This statement concerns the **old** kind. If its conditional transition given the symbol is $K$, the new belief on a blank is $pK$. Equality now requires $pK=p$. Equality for all priors requires $K=I$ (test the point masses). A known surviving subject with known static kind gives this for free. A flag known only to describe replacement does not by itself exclude internal deterioration. An uninformative row can also say something about the common law even if it leaves the current kind unchanged. The full belief in (175) need not be fixed.

**An identifiable link.** With fixed binary kind and a shared survival transition independent of the label, write $p$ for chance of high. Then $p'=a+(b-a)p$, where $a,b$ are high probabilities from low and high. In v2 the conditional gross take mean is $m=.1+.8p$ even in the undisclosed mode, by the scaling on the report. The predicted gross mean immediately after a surviving pass is therefore affine in the current mean. For two observed distinct sources 0 and 1, write $m_i,n_i$ for their own gross means and those after a surviving pass. The missing response at $m$ is
$$
 n(m)=n_0+(n_1-n_0)\frac{m-m_0}{m_1-m_0}.                            \tag{176}
$$
Present take samples and pass-survive-then-take samples identify these numbers if selection at each step is independent of the hidden kind conditional on the stated source and the relevant survival information. With fresh independent prices this holds for stable sufficient sources. If both measured points satisfy $n_i=m_i$, identity follows everywhere, including unvisited high. At $L,U,H$ the extrapolated errors at high are $(10/3)(n_U-m_U)-(7/3)(n_L-m_L)$ at true abscissae. Two small errors can be amplified. The same argument in several dimensions requires the test input in the span of the exposed sources and invariant observable linear responses. A response that identifies only a mean cannot in general certify a whole landing law. The word distribution in 384 also depends on whether disclosure has occurred. A sufficient observation mode or a separating collection of future responses is necessary for that stronger conclusion.

### When shared evidence forces a wrong link out

**Rival for the rate.** For finite permanent laws I expect the useful replacement for (160) to be separation of their predictions on a bounded piece of the actual stream, not visits to named labels. I predict exponential identification if every pair gives different probabilities to such a piece with a uniform gap independent of the current weights. For 384 I will use the low subject to test two possible shared pass operators. I will also try to break the claim if the operator can change the population prior.

Fix two possible laws, applied to the same causal reader at the same observed histories. If their conditional distributions of the next $l$ lived rows have affinity $\int\sqrt{dP\,dQ}\le r<1$ at every common history, then the affinity of the first $t$ rows is at most $r^{\lfloor t/l\rfloor}$ by conditioning on successive blocks. These are proof intervals only. For a prior of weights $\pi_i>0$ on a finite family with these pairwise bounds, exact filtering on the actual rows gives
$$
 \mathbb E_i[1-\pi_t(i)]
 \le \sum_{j\ne i}\sqrt{\pi_j/\pi_i}\,r^{\lfloor t/l\rfloor}.         \tag{177}
$$
Indeed each competing posterior mass is bounded by the square root of the prior odds times likelihood ratio, whose expectation is the affinity with its prior multiplier. A lived event of probability at least $\epsilon$ under one law and zero under the other suffices with $r=\sqrt{1-\epsilon}$ by Cauchy off that event. A uniform total variation gap also suffices by applying Cauchy to the difference of square roots times their sum. This is an exposure condition for the *operator*, permitting individual controlled links to go entirely unvisited. If approximate factual fits are also moving, their own accumulated error must still be paid. For example, for a bounded weighted answer with threshold error at most $C(1-\pi_t(i))+\eta_t$ against the right informed comparison, the uniform price integral bounds expected loss by $O(1+\sum_t\mathbb E_i\eta_t^2)$ plus endpoints. The scalar loss between two clipped thresholds is at most half the squared error of their unclipped comparisons since $\phi'$ is 1-Lipschitz. This is a conditional certificate without a prescription for seeking information.

**A shared effect that can be learned on 384.** Consider two physical laws with all other facts of v2 given. In one, the surviving pass is identity. In the other, it erases the subject information and returns to the same unknown population without the ordinary replacement flag. This second possibility is needed only when the meaning of survival is itself unknown. Both leave $U$ fixed. The question is whether the surviving pass preserves a resolved state at **every** label. A single invariant row event distinguishes them.

An observed replacement enters $U$. A take there survives and reports low. An immediate pass survives. The following take reports a disclosure. That last report is impossible under identity and has chance .3 under the other law. The source of this test is the actual low report, not a learned label number. Conditional on fresh decisions having respective take, pass, take chances at least $.1,.85,.1$ on those prefixes, its probability under the other law is at least
$$
             .02\cdot .1\cdot .97\cdot .3\cdot .7\cdot .85\cdot .98\cdot .1\cdot .3>0.
                                                                         \tag{178}
$$
The first factor is the minimum replacement chance on any preceding row. Thus (177) holds with $l=4$ regardless of whether high ever passes. A weight update must propagate this evidence to all uses of the operator when the evidence arrives. Waiting for high's own next pass before reading the revised law defeats the point.

The price bounds in this test hold, for example, for any comparison lying between the two laws' informed stationary comparisons on these **observed prefixes**, including a convex average with any current weights. This is a property of a read, not an assumption of random choices. At $U$, $g=\phi(d_U)\ge\phi(.1)$ under either law by the minimum gross mean and therefore $d_U\ge .1$. Under identity $d_L\simeq.14214$. Under erasure at low $g+h_L=\phi(.1+.97h_L)$ implies $h_L\le0$ by $g\ge\phi(.1)$ and the Lipschitz bound on $\phi$. So $d_L\le.1$. After the surviving pass the possible labels are low under identity, unknown under erasure. Both comparisons are at least .1. This verifies exposure of this *one unknown mechanism* even when its posterior blocks the high pass. It does not certify v2's unconstrained, adaptive assignment of labels or an arbitrary joint prior over emissions and operators.

### One common operator can still lock

Allow a surviving pass to put every subject into a known low state instead, including when it started at $U$. This is a common affine map too. The immediately observed pass word still has a likelihood independent of the old kind. Under the wrong fitted map the stationary read takes always at $H,U$ and sometimes passes at $L$. To check the branch use
$$
 h_H=(.4-g)/.03,\quad d_L+.25d_L^2=.1+.5g,\quad h_L=(.1-d_L)/.01,
 \qquad g=-.16+.291(.3h_H+.7h_L).                                   \tag{179}
$$
At $g=.07$ the right side is larger, at $.08$ smaller. Monotonicity gives a unique root between them. Then $h_L<-3$, $d_U=g+.5-.98h_L>1$, $d_H=.9+.97h_H-.98h_L>1$ and $0<d_L<1$. Thus the candidate solves the optimality equations. If the true operator is identity, every actual pass occurs exactly where the two maps agree, at low. All other observations, including the replacement flags and observed reports, have identical likelihoods on the resulting path. Every belief recurs, and even a common affine survival map cannot be identified. Strict closure at the two unused comparisons persists under sufficiently small positive weights on the right model provided the read varies continuously there. The additional condition that a blank leaves the unknown *population* law invariant, or sufficient independent anchor rows, excluded this alternative in (178). The distinction is structural and cannot be learned from a record on which it has no effect.

**Minimal transition-only price.** In each fresh pair choose one of two acts for zero immediate pay. At the compulsory next row a high or low landing pays one or zero and the pair ends. The ordinary act lands high with known chance $1-c$. The disputed one lands high always or never according to a fixed common law, with prior probability $p$ of never. There is no intervening report other than the landing. Take $0<c<p<1$. Even the exact posterior-mean comparison strictly favors ordinary. Its observations under either law are identical. Both terminal labels and their pay laws are exposed, only the disputed transition is missing. After the first disputed landing the common law is known. For $n$ pairs the exact losses against an informed observer are
$$
 L_{\rm mean}=n(1-p)c,\qquad
 L_{\rm Bayes}=\min\{n(1-p)c,\ p(1-c)\},\qquad
 L_{\rm mean}-L_{\rm Bayes}=[n(1-p)c-p(1-c)]_+.                       \tag{180}
$$
To see this, condition on the first disputed occurrence. Each preceding ordinary pair contributes expected gap $(1-p)c$ independently of the decision time. The disputed occurrence costs $p(1-c)$ and all later gaps can vanish. Minimizing this value identity gives (180) without requiring any rule for choosing information. Two comparisons and two landing values are necessary for a transition-only difference with identical immediate pay and a single later reward. This example is about an unexposed physical fact even with a lossless posterior, distinct from corrupted old counts.

### A learned write whose evidence keeps its meaning

**Rival.** Instead of putting a posterior identity into the code, I expect the factorization behind (176) to recover a whole recurrent map from immutable observed moments, even if the basis used to read those moments is changed. I predict a rank obstruction in 384. The full word law has one more direction than the gross mean because a report can occur only at unknown.

Suppose on a class of actual histories a vector $p(H)$ of conditional observable responses, including a leading 1, is sufficient for the required controlled forecasts. Think of coordinates in the span of those actual response functions. For each action and observed symbol $o$ suppose the following unnormalized map is linear on that span,
$$
 \Pr(o\mid H,a)\ p(Hao)=p(H)K_{a,o}.                                 \tag{181}
$$
Vectors here are rows. For example this holds for a finite hidden-state law when the tested response functions span the hidden-state predictive probabilities and their one-row extensions. With hidden row distribution $b$ and response matrix $F$, this is $p=bF$, $A_{a,o}F=FK_{a,o}$. A lower-dimensional invariant span suffices. No fixed semantic label has to be assigned to a history. An equality for a single reward mean without its extensions does not give (181).

Let $u$ index recorded, invariant source events. They can be observable landmarks supplied by the process, such as a public renewal or a freshly disclosed sign. Define $X$ with rows $\mathbb E[p(H)\mid u]$ and $Y_{a,o}$ with rows $\mathbb E[1_{\{o\}}p(Hao)\mid u,a]$ under the same source mix. These are ordinary conditional and joint **observed response** moments. Require identification of each needed moment on the issued record, with aligned source mixtures and enough support for the response at the successor. In particular using just histories selected by taking again is invalid if that changes the conditional source within an event. An observable landmark that fixes the source, fresh selection independent of the hidden kind there and at the next fixed response, and positive observation frequencies suffice. When selection probabilities vary over finer histories, their known positive conditional probabilities can instead correct the moment averages. Absent such support the missing rows cannot be silently filled. No unobserved sequence contributes to these counts.

Then $Y_{a,o}=XK_{a,o}$. If $p(H)=\alpha X$ for the exposed rows of this operator, its write is determined by
$$
                    p(Hao)=\frac{\alpha Y_{a,o}}{(\alpha Y_{a,o})_1}. \tag{182}
$$
Different coefficients have the same answer because any linear dependence of the rows of $X$ holds in $Y$ too. The first coordinate is the observed symbol probability and must be positive. A square full-rank block gives $K=X^{-1}Y$. If a test vector lies outside the exposed span, one can change the linear map on that direction without affecting the records. Probability, positivity or structural constraints can restore particular answers, as in (176). This is a criterion on the actual tested span, not a mandate to invent tests at a chosen horizon.

The write needs a current response vector and fixed-size running statistics of supported joint moments, rather than counts of outcomes under changing decoder addresses. In a rank $r$ square system the moments take $O(r^2)$ numbers per symbol and action for a fixed observable interface. If the display basis changes by $p\mapsto pL$ with invertible $L$ preserving the unit coordinate, $K\mapsto L^{-1}KL$ and the same evidence gives the same forecast. A permutation is a special case. This construction makes the statistics immune to renaming or reinterpreting display labels. It requires that the recorded events and observable response coordinates have permanent meanings. Changing those definitions incurs (174) again.

For the finite square case, if $\sigma_{\min}(X)\ge s>0$ and $\|\hat X-X\|\le s/2$, then
$$
 \|\hat K-K\|\le(2/s)(\|\hat Y-Y\|+\|\hat X-X\|\|K\|).
$$
Subtract $\hat X K$ from $\hat Y$ and use the inverse bound. The normalized write is Lipschitz on bounded numerators with probabilities bounded away from zero. This gives a one-write price. For example, with coordinate error $\epsilon_t$ bounded by a constant times the moment error, common exact renewal with conditional probability at least $\lambda$ and surviving maps of Lipschitz constant $L$, the squared state error obeys
$$
 \mathbb E E_{t+1}^2\le (1+\eta)(1-\lambda)L^2\mathbb E E_t^2
       +(1+1/\eta)\mathbb E\epsilon_t^2                              \tag{183}
$$
if $E_{t+1}\le1_{\rm survive}L E_t+\epsilon_t$ and $E_t$ is known before the row. Thus if $(1-\lambda)L^2<1$ and moment mean squares are $O(1/t)$, summing the stable geometric recursion gives $O(1/t)$ state mean square and only logarithmic total action loss with Lipschitz comparison errors and (138). The small $\eta$ is for the proof. Rare observations, insufficient exposure, failure of stability or moving source populations can break this argument. It does not show that a suitable finite basis is discoverable within any given budget.

On 384 use the first moments of gross take pay and the occurrence of a report. The signature rows $(1,m,\Pr(\text{report}))$ are $(1,.34,.3)$ at $U$, $(1,.9,0)$ at $H$, $(1,.1,0)$ at $L$. Their determinant has absolute value $.24$. With only $U,L$ exposed a generic linear word operator therefore cannot be determined at $H$. Equation (176) transports the missing **gross mean** by an additional physical restriction. To infer a unique label from that mean one also needs the landing to be a fixed one of these three types, or other evidence about the response distribution. If the inferred mean is exactly .9 it is an extreme point of their convex hull and forces $H$ even for mixtures on these labels. This last endpoint inference can fail away from the extreme. Thus an assumption about the common effect can replace a missing direction, while a prior voting for the most common address cannot.

**Proof status.** StableLinks.lean checks the 2% versus 2.1% closure and 5% inequality given the gain bracket, the count correction and identical word-pair sums with incompatible split totals, old-kind conditioning, affine transport, the low erasure bound and false-map inequalities, finite odds and affinity steps, the two price recursion identities, linear tested-column transport and the elementary quadratic inequality in (183). The scalar equation solutions and branch checks, probabilistic conditioning, recurrence, rank, matrix inversion and exposure-to-rate arguments are by hand. The numerical figures in (172)–(173) are rounded scalar evaluations. The C implementation review is static. No new simulation.

## After 385. Predictions before derivation

1. I predict a present-way read based on nonnegative normalized averaging can retain the monotone contraction of (161) on the **lived** support without knowing any present visit ratios. The price is loss of exact linear reproduction. I expect a sharp condition on the geometry of the occupied feature vectors.
2. For a signed least-squares read I predict that matching the stationary traffic of the present policy is sufficient for nonexpansion and is stronger than necessary. A feature moment balance plus a strict correlation gap should suffice and be measurable on the stored rows. Under deterministic actions a genuine occupancy correction may be impossible on the old record. I will test a one-feature example even with correct pay and no coding error.
3. A contraction of an estimated operator should not by itself guarantee good physical answers or low pay loss. I expect missing comparisons and approximation bias to enter separately, and the distance from singularity in 385 to require a centered, whitened measurement before claiming a mechanism.

### A present-way read that is a contraction on the record

**Two distinctions.** First, stability of a solve about what the *stored rows* say is different from identification of the true present pay. Second, contraction of one evaluation in its own changing norm need not give the monotone policy improvement used in (161). There is a positive averaging construction with the latter property. There is also a sharp diagnostic for the present signed read in hc_act_v1.py. Neither requires an empirical claim that the observed HalfCheetah rows satisfy the test.

Let each actual source pair $(s_i,a_i)$ have a vector $b_i$ of nonnegative shares over $k$ kept contents summing to one. It can be a posterior assignment. A label is responsible for a fraction of the observed payment and landing. Let $Y_i^\pi$ be the shares of the actual landing read under the current response, also a probability vector. For a fixed present policy one may average over the given context law. With fixed positive row masses $w_i$, set
$$
 n_j=\sum_i w_i b_{ij},\quad D_{ji}=w_i b_{ij}/n_j,\quad
       \rho\mathbf1+u=D r+D Y^\pi u,\qquad Q(s,a)=b(s,a)u .          \tag{184}
$$
Use only occupied contents $n_j>0$. A requested unoccupied comparison is unresolved. Here $b(s,a)$ is a row and $u$ a column. No future state is invented. This is the present-way evaluation on the observed landing rows. The response used in the next evaluation is greedy on the resulting read. As in (161), evaluate the current policy once rather than iterating on a model.

The row normalization in (184) follows from fitting each target $t_i$ to the value of its latent content, averaging that square under the assignment. For fixed targets
$$
 \sum_i w_i\sum_j b_{ij}(t_i-u_j)^2
   =\sum_iw_i(t_i-b_i u)^2+
     u^\top\!\left[\sum_i w_i(\operatorname{diag} b_i-b_i^\top b_i)\right]u . \tag{185}
$$
The second term is within-assignment variance. This replaces the signed normal-equation Gram by the diagonal of the masses. There is no penalty coefficient. The minimizing read is $D t$. Equation (184) is that fit with the average-pay target held fixed during the fit, followed by self-consistency. It is not a claim about minimizing the total derivative through the target. For hard assignments this is exactly the table. For soft assignments, fitting the value of a latent content is a different objective from fitting the conditional mean alone. A distribution over meaningful contents must be available. The signed features of 385 do not already define such a distribution.

**Contraction.** Let $K^\pi=D Y^\pi$. Its rows are probability vectors regardless of the occupancy of the policy. Its exact span seminorm coefficient is
$$
 \tau(K^\pi)=\max_{j,k}\tfrac12\sum_l|K^\pi_{jl}-K^\pi_{kl}|
           =1-\min_{j,k}\sum_l\min(K^\pi_{jl},K^\pi_{kl}).          \tag{186}
$$
Subtract the minimum of the input, divide by its range and bound each pair by its positive mass difference. An indicator of the positive differences attains equality for a maximizing pair. Thus any positive minimum overlap gives a strict contraction modulo constants and a unique relative solution. The inverse has span gain at most $1/(1-\tau)$. Even with zero one-step overlap a finite power can contract. A periodic permutation or disconnected classes need not. No strict contraction is available in general.

For (161) require the stronger condition that every policy's rows dominate a common $\lambda\nu$. It suffices that $\sum_i\min_j D_{ji}=\lambda>0$. Indeed each row of $D Y^\pi$ then includes the common measure $\sum_i(\min_j D_{ji})Y_i^\pi$. This measure can depend on $\pi$. To make the subtraction **policy independent** one needs a fixed lower envelope across policies too, for example a shared landing component that has the same content shares under every act. Alternatively in the state-value form of (184) normalize by the observed common state landing component before applying any response. For a fixed common minorant, subtract it for the proof, apply monotonicity and contraction exactly as in (161), and charge the observed movement of the assigned moments and response errors. This uses no artificial discount. Uniform pairwise overlap alone gives span control but is not the fixed subtraction in that proof.

**Size.** When each landing is a retained state label $l$ and its current action-conditioned shares are $U^\pi_l$, keep just
$$
       n_j,\quad \sum_i w_i b_{ij}r_i,\quad
       C_{jl}=\sum_i w_i b_{ij}\chi_{il},\qquad
       K^\pi=\operatorname{diag}(n)^{-1}C U^\pi ,                   \tag{187}
$$
where $\chi_i$ is its one-hot landing row. More generally this is exact whenever $Y_i^\pi=\chi_i U^\pi$ for fixed stored landing features and every requested response. Nonnegative normalized factors suffice for (186). For $k$ source contents and $L$ landing coordinates this costs $kL+2k$ running numbers besides the read and its feature maps. One solves a $k$-dimensional average equation. Without this factorization refreshing nonlinear actions at continuous landings generally still needs the original landing rows or an approximation bill. Redefining old features requires (174). A small code count does not itself prove coverage or calibration.

**What traffic is needed?** No ratio of present to past visits enters (186). Each conditional source fact must nevertheless be identified. If old and new visits mix histories with different effects inside a content, its conditional mean can shift. Then the signed visit term in (150)–(152) still applies. For the represented equation a useful error bound is the following. Fix $\pi$ and a fine comparison $Q$ on the covered domain. If a represented vector $v$ has projected equation residual $D r+K^\pi v-v-\rho\mathbf1=e$, then
$$
                   \operatorname{span}(u-v)
                    \le\operatorname{span}(e)/(1-\tau(K^\pi)).
$$
Subtract the two equations and apply (186). The residual includes sampling and approximation error. Moving back to raw comparisons also costs the error of representing $Q$ by $b v$. A constant read contracts perfectly on the quotient and can lose every important distinction.

**A stronger observation for the moving way.** The possible policy dependence of the common mass in the action equation can be removed **on the very same record**. Reverse the two factors and work in landing values $v=Y^\pi u$:
$$
        \rho\mathbf1+v=Y^\pi D(r+v),\qquad
        \rho\mathbf1+u=D(r+v).                                      \tag{188}
$$
The second equation recovers the source read. Here $Y^\pi D$ dominates the fixed vector $\min_j D_{ji}$ for **every** current response. Moreover the greedy response at each landing maximizes $b(s'_i,a)D(r+v)$, since the extra $\rho$ is common. Subtract the common row from the landing equation in the proof. Its nonnegative remainder has mass $1-\lambda$ and maximizing over acts preserves the monotone sup contraction. This supplies the policy-independent normalization for (161) without requiring that a landing have the same action shares for every act. No landing-sized solve is needed since (184) is equivalent. In (187) the same argument uses $U^\pi (D\chi)$ with common mass $\min_j (D\chi)_{jl}$ and a fixed set of landing coordinates. For greedy improvement with compressed landing coordinates one needs a common policy attaining every coordinate maximum, as for independently controlled one-hot landing labels. A soft factorization alone guarantees fixed-response contraction only. For movement across rows one needs a common lower envelope on the comparison interval, or an additional changing-normalization argument. Strict contraction for each prefix separately does not give a uniform bound across prefixes. This is the most useful form of the positive read for a shared, fixed-size memory.

### The signed read of 385

Let the lived source feature matrix $X$ and the feature matrix $Y$ at actual next observations with present acts inserted be centered by their **own** column means under a normalized diagonal row weight $W$. Eliminating the average-pay intercept in the unregularized equations gives
$$
 A=X^\top W X,\qquad C=Y^\top W Y,\qquad B=X^\top W Y,\qquad
       (A-B)u=X^\top W r .                                          \tag{189}
$$
Take identifiable directions where $A$ is positive definite and check separately that any discarded null directions do not change required next or query values. Whiten with $G=A^{-1/2}BA^{-1/2}$. A fixed-policy evaluation fit is a strict contraction in source RMS exactly when $\|G\|_2<1$. Its inverse noise amplification in those dual norms is $1/\sigma_{\min}(I-G)$, which can be modest even if contraction fails. For all coefficient vectors $u$,
$$
                 B^\top A^{-1}B\preceq C,\qquad
    u^\top(A-B)u=\tfrac12 u^\top(A-C)u+
                      \tfrac12\|Xu-Yu\|_W^2 .                        \tag{190}
$$
The first follows by orthogonal projection of $Yu$ onto the weighted source columns, the second by expansion. Thus $C\preceq A$ suffices for nonexpansion. For strict contraction require a uniform gap, either from smaller landing variance or loss of perfect linear predictability in projection. For invertibility alone a positive lower bound on the symmetric form in (190) suffices. Neither condition requires knowing an entire visitation law. They are tests on the actual moment matrices. Passing them for a fixed way supplies no monotone improvement proof for a collection of signed projections in different metrics.

**Where occupancy enters.** In expectation the present stationary source and its successor with the present action have the same marginal, so matching that joint state-action flow gives $C=A$. Full stationary reweighting is one sufficient way to get this moment equality, when absolutely continuous with respect to the actual design and preserving conditional transition laws. Only second-moment domination after centering is needed for the sufficient test, and the cross moment can be safer still. Exact stationarity need not imply strictness. For example an alternating chain changes the sign of its nonconstant feature, giving norm 1 and an invertible relative equation. Deterministic continuous actions can place all present mass off old action support. Then a density ratio may not exist. Finite feature balance cannot recover the missing factual answer under misspecification. Weights fitted to the very next observations can also change conditional transitions; matrix stability on those rows alone is not an unbiasedness statement.

**A singularity with full support and no coding error.** Consider two physical states $s=\pm1$, stationary uniform with $\mathbb E[s'\mid s]=.725s$, independent of the act. Reward $s$. Old acts choose A or B independently with probabilities .9 and .1. One shared signed feature is $\psi(s,A)=s$, $\psi(s,B)=3s+3$. At any positive coefficient the current greedy act is B at both states. Average-pay action evaluation on the old rows at that response gives, after centering,
$$
 A=.9+.1\cdot9+.09\cdot9=2.61,\quad
 B=.725\cdot1.2\cdot3=2.61,\quad C=9,\quad X^\top Wr=1.2 .            \tag{191}
$$
The signed normal equation is inconsistent even at exact population moments. For old acts at the landing the cross term is $.725(1.2)^2=1.044$ and the ratio is .4. Under present stationary traffic $A=C=9$, the ratio .725. Both actions and states had positive old frequencies. This example has no hidden label or missing transition, but its feature span misses the true action-independent differential value on both acts jointly. It isolates off-policy projection failure. A fixed ridge of one on **summed** moments gives coefficient $1.2n$ on $n$ rows with the proportions in (191). Correct arithmetic does not cure it.

For hc_act_v1.py the source and successor features differ from the past-act arm and the rank swaps refresh only part of the record. A useful diagnostic is the centered $A,B,C$ on the same actual pairs separately for stored actions and fully fresh actions, and $\|G\|_2,\sigma_{\min}(I-G)$ and the smallest eigenvalue of the symmetrized $I-G$. Include the actual ridge in $A$ for the implemented linear step, in matching sum or average units. The original raw singular value can also reflect feature scaling, unobserved directions or the intercept. The supplied run does not by itself distinguish these mechanisms. The code's nonlinear action solver is approximate, another possible departure from (161).

### Price of requiring positivity

An exact positive linear read from the same finite rows that preserves constants must use probability weights at every query. To reproduce all linear functions of a feature vector $\psi$, the weighted average of the observed vectors must equal $\psi$ at that query. Therefore it must lie in their convex hull. This condition is also sufficient for a single query. For a positive **projection onto the same span** on a finite design of affine dimension $d$, the hull must be a simplex. Indeed every distinct extreme point can put mass only on copies of itself, giving disjoint independent rows of the projection. Its rank is $d+1$. A spanning hull needs at least $d+1$ extreme points, hence exactly that many. Conversely barycentric interpolation on those $d+1$ vertices is positive, constant-preserving, has that affine span as its range and fixes it. Such a projection still needs overlap for strictness. For soft assignments in (184), exact reproduction of all latent coefficients when the share matrix has full column rank would require $D b=I$. Averages of probability vectors can equal a unit mass only when every positively weighted vector equals that unit mass. With the posterior weighting of (184), genuine overlap thus introduces smoothing. This is the systematic price of dispensing with present occupancy information through this particular positive read.

**Proof status.** PositiveRead.lean checks the latent square decomposition, the reverse evaluation, common lower bound, one-sided contraction and greedy maximum step, the signed second-moment identity and the constants of the singular example. The stationary interpretation, geometry, operator norm, projected residual and implementation diagnostics are by hand. No claim about a mechanism of the measured singularity follows without those measurements.

## After 386. Predictions before derivation

1. I expect the common lower mass in (188) to be a convenient sufficient certificate only. If it vanishes, contraction in span may survive through pairwise overlap of different responses or successive products. Unichain should suffice for a fixed relative solve, not for a stepwise contraction. I expect within-assignment variance to bound smoothing of the reported answer only through a traffic or inverse factor. The price should depend on act differences.
2. I expect replacing inverse propensity by conditioning on the first observed take to be valid when intervening passes preserve the same prediction and termination is independent of the unknown target given the actual past. If the update on those passes is itself unknown, only the sampled products may be identified. I predict nonuniqueness even when the next take always occurs. I also predict a stationary positive shared moment operator can leak away from the true state on rare long blank strings, so a one-step rate alone cannot justify (183).

### Zero common mass and the actual price of averaging

The common mass $\lambda=\sum_i\min_j D_{ji}$ is not necessary. For probability rows $D$ define $\tau(D)$ by (186) even for a rectangular matrix. Since $Y$ is stochastic,
$$
 \tau(DY)\le\tau(D),\qquad \tau(YD)\le\tau(D)\le1-\lambda .
$$
Any two rows of $YD$ are convex mixtures of $D$ rows. The rows $(1/2,1/2,0),(0,1/2,1/2),(1/2,0,1/2)$ give $\lambda=0$ but $\tau(D)=1/2$. For the greedy equation the difference of two maxima lies between the responses' two evaluations of the difference. Thus at each landing it equals a convex combination of those evaluations. The difference of the nonlinear source backups is exactly $D\bar Y$ applied to the difference of the two inputs for a rowwise mixture $\bar Y$ of response rows. Consequently $\tau(D)<1$ gives uniform strict span contraction even with zero common mass. This is a quotient contraction. The fixed common subtraction used to prove componentwise monotone tracking in (161) is an additional property.

If the one-step certificate is zero overlap too, the following distinctions matter.

* For **one fixed response**, the relative solve is unique modulo constants iff there is exactly one recurrent class, allowing transient states. Indeed on a finite chain the harmonic vectors are arbitrary constants on each closed class extended by hitting probabilities on transient states. The gain is fixed by the stationary law in the single class. Multiple classes can also make the common gain equation inconsistent. A deterministic two-cycle is unichain with no strict span contraction at any power.
* If $\tau(K^m)\le r<1$ then a residual $e$ gives span error at most $m\,\operatorname{span}(e)/(1-r)$ by summing $m$ equations. For changing responses or a nonlinear contraction guarantee use the same bound on **every** relevant product of $m$ kernels, including the rowwise mixtures for differences. Checking powers of each separate policy need not establish this. The bound also holds for fixed points if each single difference kernel has such a power.
* Even without contraction a fixed unichain has finite quotient inverse norm $\Gamma=\|(I-K)^{-1}\|_{\rm span}$ on functions modulo constants. If every matrix in the compact family of admissible difference kernels is unichain, the inverse norms are uniformly bounded by continuity. This bounds the distance between two answers by $\Gamma$ times their equation discrepancy and gives uniqueness if a solution exists. It does not prove convergence of undamped iteration or the tracking argument. Without overlap or such a rank condition, only nonexpansion is automatic.

With common mass $\lambda>0$ the worst inverse factor $1/\lambda$ is sharp: $K=(1-\lambda)I+\lambda\mathbf1\nu$ acts as $1-\lambda$ on differences modulo constants. At a fixed represented answer bounded in span by $R/\lambda$, perturbing reward by span $\epsilon_r$ and transition rows by at most $\epsilon_P$ in TV costs at most $\epsilon_r/\lambda+2R\epsilon_P/\lambda^2$ in span if the perturbed solve has the same overlap guarantee. Center the old value, bound the rowwise transition error, then apply the inverse once. A tiny overlap is therefore not a useful absolute stability guarantee.

**From the variance to pay.** Write $X$ for rows of content shares (uncentered here), $W$ for the diagonal observation weights, $N=\operatorname{diag}(X^\top W\mathbf1)$, $G=X^\top W X$, $C=N-G$ and $D=N^{-1}X^\top W$. Then $C\succeq0$, $C\mathbf1=0$, $V(u)=u^\top C u$ is the total within-assignment variance in (185). For the **same** target vector $t$ let $v$ be an ordinary least-squares fit in these coordinates and $u=D t$ the averaging fit. The normal equation gives
$$
    u-v=-N^{-1}Cv,\quad
    \|X(u-v)\|_W^2\le V(v)-V(u),\quad
    |d^\top(u-v)|^2\le V(v)\ d^\top N^{-1} C N^{-1}d .               \tag{192}
$$
The middle inequality follows by comparing (185) at the two fits and using ordinary least-squares orthogonality. The last is Cauchy in $C$, with $d$ any contrast of action shares. Thus the relevant uncertainty is measured on the **unsmoothed comparator**. Small variance at an already collapsed read alone cannot certify anything.

For a self-consistent comparison take a reference vector $v$ and scalar $\rho_v$ with target $t(v)=r+\max Y v$ on the same real landings. Put $e=D t(v)-v-\rho_v\mathbf1$. For an exact ordinary projected solution $e=-N^{-1}Cv$. Otherwise add $N^{-1}X^\top W[t(v)-X(v+\rho_v\mathbf1)]$ to that expression. Subtracting the averaged solution's equation gives
$$
 (I-D\bar Y)(u-v)=e-(\rho_u-\rho_v)\mathbf1,\qquad
 \operatorname{span}(u-v)\le\Gamma\,\operatorname{span}(e).           \tag{193}
$$
Here $\Gamma$ is a valid inverse bound above. For the pure smoothing term, (192) bounds its span by $\sqrt{V(v)}$ times the largest square root of the quadratic factor for $d=e_j-e_k$, the unit-coordinate contrasts. Small masses can make this large. If the reference act values are exactly $b(s,a)v$ up to a source baseline, any greedy disagreement costs at most
$$
 \operatorname{TV}\!\left(b(s,a_*),b(s,a_u)\right)
                     \Gamma\,\operatorname{span}(e).                \tag{194}
$$
It costs zero if this bound cannot cross the strict margin. This follows by subtracting the fitted preference as in 375. Add the oscillation of any further reference representation error over the two acts. At uniform prices with action shares independent of the price, the integrated excess per comparison is bounded by half the squared threshold error, so the pure smoothing price is at most $\tfrac12\Gamma^2 V(v)$ times the largest squared factor above, with a further factor of squared action TV. This is in **row pay**. Sum on actual visits using (132) or (169) with the appropriate reference. For a single present evaluation rather than an optimal fixed point use (193) at the same fixed response and add the response improvement or tracking error. An ordinary projected optimum may itself be nonexistent as (191) shows. Then a physical comparator and its residual are required. None of these certificates makes missing acts observable.

**Sharper rival for the quiet word.** The factor $9/7$ may actually change a rate, not just a constant. I predict that bounded contamination $\epsilon$ from unknown to low suffers mean squared amplification of order $\epsilon^\gamma$ with $\gamma<2$, even after accounting for survival between takes. I will first check it on the actual stationary price frequencies of the informed body, then allow feedback.

### Which moments need division by the take probability?

Let $H_t$ be the pre-price past on 384, $\pi_t$ the chance of taking over the observed independent uniform price, $A_t$ its indicator, $W_t$ the one-hot take word when observed, and $p_t$ its conditional law if a take occurs. The act is selected from the price and past, and the word law does not depend on the price after conditioning. Thus
$$
 \mathbb E[A_t W_t\mid H_t]=\pi_t p_t,\qquad
 \mathbb E[A_t(1-\pi_t) W_t/\pi_t\mid H_t]=(1-\pi_t)p_t               \tag{195}
$$
on positive support. The second identity is exactly the source reweighting in the proposed pass fit. Next-row inverse weighting is valid when $\pi_{t+1}$ is evaluated on the **updated pre-price history** and is positive there. It does not fix missing rows. The conditional second moment of the vector in the second expression is $(1-\pi_t)^2/\pi_t$. If the inverse is replaced by zero on zero-support histories, the omitted pass moment there is the whole $p_t$.

**A division-free option with a testable premise.** Use an observed source event $u$ fixing a single response distribution $p_u$ regardless of older history. Assume the predictive update is closed, so a fixed $(u,a,o)$ also fixes the next response law $p_{uao}$. Then on observed records alone estimate
$$
 \begin{aligned}
 X_u&=\mathbb E[W_t\mid u,A_t=1],\\
 Y_{a,o,u}&=\Pr(o\mid u,A_t=a)\,
     \mathbb E[W_{t+1}\mid u,A_t=a,o,A_{t+1}=1] .                    \tag{196}
 \end{aligned}
$$
These are raw frequencies, with no inverse selection weights. Zero-probability symbols have zero joint row. For each nonzero symbol counted in a row of $Y$, require support of both the source act and the measured successor take. Conditional constancy and predictable selection prove the equalities despite adaptive prices. They need no lower bound on individual take probabilities if the **total** relevant sample counts diverge and the source meanings are fixed. For example bounded martingale increments at successive actual observations give exponential deviation tails in sample count at fixed accuracy. Consistency of the map on its exposed span follows by (182), with the usual conditioning cost.

The proposed previous-row sources already include sufficient examples on this body. A public replacement fixes $U$. A surviving high report fixes $H$ and a surviving low report fixes $L$. An observed reward attached to either report does not change it. Each is an immutable event, independent of later changes to the memory. The three response rows are independent by the rank check after (183). This identifies each operator on the whole reachable span if the requisite paths occur at each such source, or on the relevant subspace if some paths are structurally unnecessary. After this choice $X$ can be shared across source acts. This is a proof for this observation law, not a universal way of discovering landmarks. The latest raw zero word alone is a mixture of sources with probabilities .7, .1 and .9 at $U,H,L$ respectively. Under such a mixture (196) need not be true. Taking more rows under a changed mix does not heal this bias. A remedy is to retain an identifiable refinement of the source or use appropriate selection correction on the supported part.

**A later take.** Suppose after $(u,a,o)$ the first subsequent take occurs after $k$ surviving passes, with no intervening reset or new observation other than survival. At fixed $k$, if the pass update is identity, the conditional law in (196) is unchanged. Pooling across all such $k$ is then valid for a fixed predictive source. For general mixed sources even identity has a censoring problem. If a history with constant take chance $f$ faces replacement chance $r$ on a pass, the chance of seeing a take before any replacement is $f/[r+(1-r)f]$. The next observed word disproportionately represents histories with large $f$. If all future takes are collected even across replacement, the new subject's law contaminates the answer as well.

For a common, as yet unknown, linear survival operator $K$ on normalized response rows, survival likelihood independent of the hidden kind, the observed laws at fixed delay are instead
$$
                     Z_{u,k}=p_u K^k .                              \tag{197}
$$
Here $u$ is now the stable starting event just before the run of passes. Preceding policies and delays may have different frequencies. Conditional on such a fixed event and delay, with no further hidden selection or other signals, they do not change the word law. If the paired supported rows $(Z_{u,k},Z_{u,k+1})$ have first components spanning all needed inputs, ordinary linear regression on these pairs uniquely identifies $K$ on that span. One need not observe every delay from every source. For a known invertible $K$ on the span, $Z_{u,k}K^{-k}$ can recover a missing starting law, with a conditioning price that can grow exponentially with $k$. A singular operator can permanently erase directions.

There is no general uniqueness from the next-take device. If from two distinct stable starting states only even pass counts are observed before readout, identity and the binary flip agree on every measured product, although they require opposite writes on odd steps. This can arise from availability of the readout only after paired physical steps; it is not a proposed sampling schedule. Even when every run ends with a take the two operators have exactly the same measured fixed-point equations. An abandoned comparison can also matter for pay, as in (179) and (180). Observing a later take can recover missing evidence at some histories with $\pi_t=0$. It cannot create an unobserved factor of a product under which the likelihoods agree.

**Likelihood as a second check.** For a finite family the full observed-word likelihood in (175) needs no inverse take probabilities. The reader's probability of its own issued action given the same observed history is the same factor under every candidate. Survival, pass and replacement symbols still have their actual likelihoods. Uniqueness of the resulting prediction only on the observed support is exactly the issue in (177). No law under which an unsupported action behaves differently can be separated by assigning likelihood to a missing word.

**Ridge.** With finitely many stable source rows observed at linear counts and bounded conditional sample variances, $n_u\mathbb E\|\hat X_u-X_u\|^2$ can indeed stay of constant order at deterministic or well-concentrated counts. This premise breaks under diverging inverse moments or denominator failures. Both factors in $\hat X^\top W\hat X$ and $\hat X^\top W\hat Y$ have errors. Their cross errors need not cancel. A fixed ridge on summed moments vanishes relative to order-$n$ eigenvalues. On the remaining six directions of the nine-word space the true rank-three design provides no such domination. Sample fluctuations of order one in the **summed** null block compete with an order-one ridge indefinitely. Even if convergence on the true span holds, a write that leaves the span can use a poorly identified extension on the next row. Least squares also need not respect probabilities or structural zeros. These are reasons to measure separately the fit on occupied directions, the off-span part of the written state and the survival of wrong small components. None proves the cause of the reported loss.

### Why the zero word can change the order of a loss

Hold the true subject at unknown until the first report or replacement. Examine a wrong initial mixture $\epsilon$ of low into unknown, $0<\epsilon<1/2$, then exact conditional updates on the surviving blank path. The low-to-unknown odds after $k$ quiet takes are $(\epsilon/(1-\epsilon))(9/7)^k$ because the zero word has probability .9 at low and .7 at unknown. Let $p_k$ be the corresponding low mass and $r=9/7$. With fixed take probability $f$ at each visit on that path, the probability of one more quiet surviving take before replacement is
$$
        a(f)=\sum_{j\ge0}[(1-f).98]^j f\cdot .7\cdot .97
             =\frac{.679 f}{.02+.98 f}.                              \tag{198}
$$
For the cumulative squared contamination at the initial visit and successive quiet arrivals, the expectation is exactly $\sum_{k\ge0}a^k p_k^2$. Counting every intervening row multiplies this by $1/(.02+.98f)$. For $a>0$ put $\gamma=-\log a/\log r$. Split at the first $k$ with odds at least one. Up to that index $p_k$ is within a factor two of the odds. Thereafter it is between $1/2$ and 1. Two geometric sums give
$$
 \sum_{k\ge0}a^k p_k^2 \asymp
 \begin{cases}
  \epsilon^2 & ar^2<1,\\
  \epsilon^2\log(1/\epsilon)& ar^2=1,\\
  \epsilon^\gamma & ar^2>1 .
 \end{cases}                                                         \tag{199}
$$
At the informed unknown comparison $f\simeq.4344916$, $a\simeq.6617735$, $ar^2\simeq1.09395$, $\gamma\simeq1.64269$. At the informed low comparison $.1421445$, even $ar^2\simeq1.00154$ exceeds one. The critical frequency is $.02/(.679(9/7)^2-.98)\simeq .1404213$.

The same exponent at $f(0)$ holds for a fixed Lipschitz response $f(p_k)$ uniformly bounded away from zero, with no other changes during a blank run. The prefix probabilities are products of $a(f(p_i))$. Up to first saturation their log ratios to $a(f(0))^k$ are bounded in absolute value by a constant times $\sum_{i<k}p_i=O(1)$. After saturation the remaining expected contribution is bounded above by a geometric sum with ratio at most .679, and below by the first saturated term. If the cutoff is the linear interpolation of the two true thresholds, the conditional act gap at unknown is exactly $(d_U-d_L)^2p_k^2/2$. In that particular comparison (199) thus also gives a pay price. Initial error $n^{-1/2}$ gives order $n^{-.82135}$ per such stretch instead of $1/n$. This calculation is for a single leak followed by exact updating until exit. Ongoing leakage, changes in other coordinates, clipping and re-estimation can all change it. It diagnoses a possible departure from the stable hypothesis in (183), not a measurement of the fitted write.

**Proof status.** AveragingPrice.lean checks the scalar inverse and smoothing bounds, a coordinate shift from the normal equation, the act comparison, unweighted selection with constant conditional mean, even-pass ambiguity, the propensity cancellation, quiet survival equation, strict second-moment amplification for $f\ge.142$ and the pre-saturation odds bounds. The quotient, graph and matrix arguments in (192)–(194), conditional sampling, rank and censoring statements and geometric asymptotics in (195)–(199) are by hand. No new simulation.

## After the positive averaging measurement. Predictions before derivation

1. I predict the reported assignment variance at the smoothed fit is exactly its covariance of residual with source prediction on the same rows. If so the reported ratio to prediction variance measures a lost scalar regression slope for frozen targets, although it does not by itself measure lost act decisions.
2. I predict that average fitted gain near the mean of the old random pay is nearly forced by the small spans on old and next rows. That agreement need not mean the estimated gain of the new way is accurate. I will check the signs and the reported quantities in hc_pos_avg_v1.py.

The prediction held. For normalized row weights, $Q=Xu$, $t=r+Yu-\rho\mathbf1$, $e=t-Q$, (184) implies $X^\top Wt=Nu$. Hence
$$
 \mathbb E e=0,\quad \rho=\bar r+\overline{Yu}-\overline{Xu},\quad
 \operatorname{Cov}(Q,e)=u^\top(N-X^\top W X)u=V(u).                 \tag{200}
$$
Thus the regression of the **same frozen targets** on the source read has slope $1+V(u)/\operatorname{Var}(Q)$ when the denominator is positive. PositiveRead.lean now checks the covariance using the zero mean and normal equations. In the follow-up measurement the peer reports slopes 17.8, 26.5, 30.5 for widths 128, 512, 2048 (51768–51770), verifying the equality to eleven digits. The earlier estimate of roughly 20 times the variance came from a span alone, which does not determine variance. Positive rescaling leaves the direct greedy response unchanged. It can affect the balance of immediate pay and landing worth. Agreement of fitted gain with old mean pay is also no independent test of gain under a changed policy. The signed spectral radii below one and whitened norms above one permit large transient amplification without divergence of fixed-policy iteration.

## After 387–388. Predictions before derivation

I take cold start. Borrowing can move a label, but even perfect borrowing cannot make an aliased or stale sufficient statistic valid. I predict the latest symbol initialization fails twice, first as implemented by a many-to-one code, then even when noiseless on a task where the required association is older than a symbol. Likelihood weighting does not remove this representation error.

My positive rival is a single-pass version of one likelihood correction to a consistent pilot. I expect it can be efficient even under adaptive actions if the pilot identifies a stable coordinate system from observable moments, likelihood derivatives are regular and the accumulated squared error of the pilot is $o(\sqrt T)$. The correction I want to check propagates both a derivative and an affine offset on the observed rows. The offset accounts for the fact that different earlier rows used different writes. I expect no slow-motion assumption on the pilot beyond its error itself. The question is whether a pilot can be obtained without landmarks. I expect yes from a full-rank table of observable moments under exposure, but not on a class with zero support for essential comparisons. I also expect the regularity assumptions to fail at a structural zero in 384.

**Sharper cold-start rival.** For 384 I predict a stronger route than a likelihood correction. Use every last symbol as a source of observable word counts, without assigning it a content or guessing which symbols are informative. Under sufficient exposure each such row is a mixture of true word signatures. If every hidden content has some pure source and signatures are vertices, the largest-volume simplex of actual rows should find pure sources without being told them. Then the update links can be read as discrete successors of those sources. I expect exponentially few label errors at known rank, no need to divide by action probabilities, and order-$1/t$ pay loss per row with the present evaluation. I will distinguish assumptions that require external exposure from what this gives on the actual cold record. I will also examine what can be recovered if only a room bound above the true rank is known.

**Rival for 389.** I expect adequate evidence on high pass under the informed policy at 100k rows if the two genuine high reports are pooled, and very little evidence on the analogous **low take, zero word, take** path. I expect the rate of purifying the nearly-high mixed source to be limited mainly by sampling and shrinkage on the rarer true high anchor. I do not expect an ordinary Gaussian likelihood step on dense $K$ to keep exact zeros. A step inside a learned deterministic successor graph can use every subsequent row and keep zeros, but cannot correct a mistaken topology. I would not predict it to beat the pooled warm-start baseline when that topology often fails.

### 389. Where the pure-source argument stands

The lead withdrew the staged proposal. I do not pursue a pilot followed by an additional likelihood fit. Here are the requested exposure numbers and the qualification on the current evidence.

In v5 the seen start is a random hash of a symbol with residual mass, not an injective copy. Even with no rows elsewhere the pooled link prior starts half stay and half the old randomized assignment. The lead's matched comparison separates this effect. Even a literal last-symbol code is insufficient. Two equiprobable prefixes 0010 and 0100 have identical adjacent counts and endpoints. A question asking for the last-two XOR has opposite answers. A hard zero-support assignment to last symbol cannot move old occurrences to another code by likelihood smoothing. For an independent stream of triples $A,B,Y=A\mathbin{\rm xor}B$ with fair $A,B$, every adjacent pair is independent. Even a positive kernel $K_o(i,j)=g_o(j)/2$ with unit-sum vectors $g_o$ is a population EM fixed point. Past assignments factor by symbol, expected transition mass is $(g_0(i)+g_1(i))g_o(j)/4$, and normalizing at source returns the same kernel. This is not a trapping theorem for the finite online v5 run.

Under adaptation the population part of each last-symbol response row is a convex combination of the state signatures with weights given by the actual source frequencies **among the rows used**. If a pure representative exists for each of $r$ affinely independent signatures, the simplex volume ratio of any other $r$ mixtures to the true simplex equals the absolute determinant of their mixing matrix. The determinant is at most one by the product of row norms and equals one only for a permutation of unit rows. This population statement leaves the finite separation open.

For the informed comparison probabilities $f_U,f_H,f_L$ after (173), the stationary masses $u,h,l$ satisfy $h/u=.291f_U\cdot.3/(.02+.01f_H)$ and $l/u=.291f_U\cdot.7/(.02+.01f_L)$. This gives $.154065,.209394,.636541$. A surviving word 3 is about $.94276$ high. Among observations actually entering C1 the following row must take too, giving
$$
       \frac{.9 h f_H^2}{.9 h f_H^2+.1 l f_L^2}=.989206 .              \tag{201}
$$
The mixed word-3 frequency is thus $.89136$, against $.9$ at pure high. At 100k rows all pure high reports together yield about 462 following takes. The binomial standard error scale $.014$ exceeds the separation. Scaling the high-only variance inversely with row count gives roughly one million rows for a two-standard-error separation even ignoring shrinkage and uncertainty at the mixed row. This is a scale estimate, not a confidence bound for adaptively selected extremes. All pure high reports followed by surviving pass and then take give $10^5 u f_U .291\cdot.3(1-f_H).98 f_H\simeq94.7$ visits, split about 85.3 and 9.5. The corresponding pure low report, surviving low take of word 3, then take gives only $10^5u f_U .291\cdot.7 f_L^2 .97\cdot.1\simeq2.67$. These are stationary expectations under informed action, not guaranteed counts of the learner.

## After the drift check. Predictions before derivation

1. I expect a reading's posterior weight need not be stored if its predictions over all future observations can be exactly represented by other carried numbers. For a **linear** filter the number of directions should be the rank of an observable quotient of the joint prior and persistent hidden state. This may still be the full number. I expect a smaller nonlinear memory when old evidence enters an exponential family through counts, and no finite bound independent of the class.
2. I predict the right approximate price is the information about future observed rows lost by each erasure, **minus** the part not used by the end, with a separate price for reading the surviving memory incorrectly. The conditioning must follow the actual adaptive record. I will look for an exact telescope that charges a forgotten possibility only once and does not discard alternatives by posterior mass alone.
3. I expect a prior over persistent alternative readings can have bounded expected log cost relative to the true one even at exact zeros, while a single recurrent mean or consistently pruned posterior can have linear loss. This should separate the cost of keeping a spread from the loss due to an act never seen. The number of states, how a transition can change and whether different sources share an effect must be assumptions of the prior or its consequences.

**Rival for 390.** I predict a constant excess by itself cannot distinguish stale credit from a poor fit. If old and new writes actually converge to one stable filter and smoothing forgets, the stale part should vanish. The observed time scale alone does not establish either hypothesis. For the spread, I expect linear storage in the number of links for bounded interaction among their likelihood factors, an exponential obstruction in general, and a much smaller exact law for 384 once the class of possible effects is restricted. I predict an explicit sub-1,346-bit worst-case bill at 100k for a structural prior without the true label names or the identities of the revealing symbols.

**Sharper prediction.** I expect a much smaller bill if the word and the replacement flag have separate effects in their actual temporal order. Each field value can keep the content or overwrite it. The flag's chance can be shared given act. These are assumptions about the class, with no identities of keepers, flags that reset or report words supplied. I expect under 500 bits against the truth even without tying any destinations, with order 500 simultaneous role masks on these lives.

**Rivals for 391.** I put the symbol effect first too. A repeated identical one-field update is idempotent, so I expect a strictly positive limiting rate on toggles even though an alternating two-word stream may be predictable. A single additional operation, translation, should suffice for finite cyclic positions, toggle and bounded-lived counts via a size prior. I expect independence of posterior roles to fail already on two outstanding links, but an exact shared prior for local factors. For continuously valued observations I expect an exact finite posterior for a known gate and unknown linear destinations, a growing degree for uncertain gates and a bound with no step size under contractivity. Forecast bits do not by themselves pay for unobserved choices.

**Rival on affine maps.** I accept the objection to adjoining translation. I predict there is one discrete prior on affine maps with atoms on every rational map, including exact keep, overwrite and toggle, by describing the images of an affine frame. It will give small explicit bits on 384 and the toggle. What survives coordinate changes is the law of the observable responses, with a finite-rank characterization only after specifying the readout. A synchronizing row removes dependence of the current content on its earlier value but leaves the parameter evidence coupled. I expect no exact fixed-size posterior over unrestricted maps and no strictly positive universal asymptotic gap on every finite nonlinear counterexample if dimension has full support.

### 390–391. Spread that never assigns a row to yesterday's winner

All code lengths below are base two. Row probabilities condition on the issued action and the available context. The same record-dependent actor contributes the same action factor to every hypothesis. This requires no probabilities for acts never issued. A context informative about the body needs its own likelihood.

**390.** A steady gap by itself is inconclusive. Predicting a fixed $q$ on fair bits costs $-\frac12\log_2(4q(1-q))$ bits per row whether imposed by an incorrect fit or obsolete counts. Differences of two minima over starts need not be increments of any one start. For v5 one can measure the discrepancy by freezing the final map, recomputing its smoothed counts from the same record with the same fading, and comparing to the carried counts. For unfaded unpenalized likelihood the logit derivative is the recomputed edge count minus source-act count times edge probability, by differentiating the finite sum over hidden paths. A large derivative excludes interior stationarity. Small derivative does not prove a local maximum. Repeating a new fit after the first re-credit tests further improvement, not just the size of the stale-count correction. The lead's measured 744 to 58 bits after 30 re-reads is evidence against an inescapable peak on those records.

**391. One objective.** Give each possible field value a permanent independent fair bit. If it is set, overwrite content by the field value's own name. Otherwise keep. Start has its own name. At take, draw a word from a fixed nine-way categorical law for the current name, with independent Dirichlet half prior. Pass gives a dummy word. A binary flag has an independent fixed Beta half law per act. Apply word or dummy first, then flag. All of these are assumptions on bodies. There is no discounting of counts because these laws are static. Shrinkage follows from the chosen priors. Reusing one bit across all contents is strong borrowing. It may be false.

For each assignment, score the word by $(n_w+1/2)/(n+9/2)$ before incrementing the issuing name's counts. Score the flag analogously with denominator $n+1$ in a shared table. Weight assignments by their likelihoods on the whole record. When a field value first occurs, split every weight equally and copy its statistics before applying the two possible effects. Splitting then is exact because the bit never previously entered any likelihood. This is (175) with categorical parameters integrated out. All readings continue to receive correctly attributed observations. The agent in v8 uses the most likely assignment when acting. Its mixture log score is a different object.

**Bound by hand, final aggregation in ReadingBits.lean.** For counts $k_i$ of sum $n$ on $d$ symbols, let $(a)_k$ be the rising factorial. The half-count code is $\prod_i(1/2)_{k_i}/(d/2)_n$. Every fixed categorical likelihood divided by this code is at most
$$
 D_d(n)=\frac{(d/2)_n}{(1/2)_n}.                                      \tag{202}
$$
Indeed maximize at the empirical proportions and put $f(k)=k^k/(1/2)_k$, $f(0)=1$. The log of $f(x+1)/f(x)$ written as $(x+1)\log(x+1)-x\log x-\log(x+1/2)$ in natural units has derivative $\log(1+1/x)-1/(x+1/2)>0$ by averaging the strictly convex reciprocal over $[x,x+1]$. It extends continuously to zero. Thus $f(a)f(b)\le f(a+b)$ by multiplying consecutive ratios. Iteration gives (202), including structural zeros. Now $D_9(n)=\prod_{j=1,3,5,7}(1+2n/j)$ by cancellation. $D_2(n)=4^n/\binom{2n}{n}\le 2\sqrt{n+1}$ since for $n\ge1$ the sharper $2\sqrt n$ follows from equality at 1 and $((n+1)/(n+1/2))^2\le(n+1)/n$.

On 384, words 0 and 3, dummy and flag 0 keep. Words 1 and 7 name high, 2 and 8 low, flag 1 names unknown even on a simultaneous report. Start and flag 1 have the same true law but can have separate parameters. These nine bits suffice, including on records missing some tokens. Other bits are unconstrained. Six issuing names and two flag laws therefore give on **each** supported $T$-row record
$$
 \log_2(P_{\rm true}/Q_{\rm mix})
 \le 9+6\log_2 D_9(T/6)+\log_2(2T+4)<347\quad(T=100000).              \tag{203}
$$
Here $D_9$ is extended by its product formula. Concavity of each log factor and arithmetic mean on the two squared flag ratios give the bound. The value is 346.921 rounded. ReadingBits.at100k proves the aggregation and strict power-of-two bound given the component envelopes and mixture domination. The identification, scalar (202), and derivation of the mixture are by hand. This is cumulative forecast regret. It bounds neither a later subinterval by subtraction nor the acting loss by 347.


### What the spread costs

**No product across independent evidence.** Write $\lambda=(\lambda_1,\ldots,\lambda_d)$ for persistent link choices. A product prior stays a product after a row exactly when its likelihood on the current Cartesian support is a product of single-link factors, up to a constant. This follows by division in both directions, including zeros with Cartesian surviving support. It requires that the information needed to compute these likelihoods is itself carried. More generally if all prior and accumulated likelihood factors fit into $O(d)$ bags of size at most $w$ joined as a tree, each variable occurring in a connected subtree, keep one potential per bag and the common row summary. Multiply the new factor into a containing bag. Eliminating leaves by summing out variables missing from their parent gives exact marginalization by induction, in $O(dq^w)$ space and arithmetic for $q$ options per link. The width must bound the **union** of persistent interactions. One row involving two links does not imply width two after a life.

**Pathwise bill (ReadingSpread.course in Lean).** Let $q_t$ be the approximate probability on joint readings just before the row, $\ell_t$ its per-reading exact likelihood, $z_t=\sum q_t\ell_t$ and $u_t=q_t\ell_t/z_t$. For example one can replace $u_t$ by the product of its marginals. With $c_t$ satisfying $u_t\le c_t q_{t+1}$ pointwise and a common start,
$$
 \log_2\frac{P(\text{record})}{\prod_t z_t}\le\sum_t\log_2 c_t .       \tag{204}
$$
Multiply the domination through the next likelihood and sum at the end. In a local update to a product belief, the ratio only involves that local factor and its updated marginals. No bound on a discarded support point is available. Lean proves the multiplicative inequality. Likelihood construction, localization and logs are by hand. If the carried filter within a reading is also wrong, (204) requires the **true** per-reading likelihood on its left side in the step inequality. It does not forgive wrong internal filters.

For the sharper expected account let $X_t$ be all hidden state including persistent laws, $H_t$ the observable history, $Z_t$ the deterministic memory, and $A_t$ drawn from $Z_t$ only with fresh independent randomness if any. Put $F_t=(Z_t,A_t,Y_t)$ and $Z_{t+1}=f_t(F_t)$. Assume $(Y_t,X_{t+1})$ depends on the past only through $(X_t,A_t)$. Require the forecast to be a function of the carried state and action, including any additional predictor memory in the carried state. With finite information, write
$$
 I_t=I(X_t;H_t\mid Z_t),\quad
 J_t=I(X_{t+1};F_t\mid Z_{t+1}),\quad
 L_t=I(X_t;H_t\mid F_t,X_{t+1}).
$$
The chain rule first adjoining $(Y_t,X_{t+1})$ to $X_t$, then splitting $H_{t+1}$ at $F_t$, gives
$$
 \mathbb E\log_2\frac{P(\text{record})}{Q(\text{record})}
 = I_0-I_T+\sum_t(J_t-L_t)
   +\sum_t\mathbb E D_2(P(Y_t\mid Z_t,A_t)\Vert Q_t).                 \tag{205}
$$
Here $D_2$ in an information expression denotes KL in bits. The common term in the two expansions is $I(X_{t+1};H_t\mid F_t)$. $J$ charges the new erasure. $L$ subtracts information made irrelevant by the body's transition. Information still unused at the end is also subtracted. Reading the compressed state incorrectly costs separately. This is an identity under the actual prior and policy, not an algorithm to compute the true compressed conditional. By hand.

**Independent coins can be worthless.** Two independent fair bits, first row reveals only their parity, later row asks for its value with both guesses paid by correctness. Both marginals remain fair. Keeping just the marginals by the specified projection loses one bit on predicting the revealed answer and half a unit of expected pay. If only a later revelation of the first bit precedes a question about the second, the same loss occurs. Repeated independent instances add. Repeated identical parity evidence with product projection can itself cost one bit per repetition. In the positive direction, for a bounded decision score of range $R$ on a common observed answer, actual and approximate conditional laws differing by $e$ bits of KL cost at most $2R\sqrt{e\ln(2)/2}$ in greedy decision regret, by comparing both actions and applying total variation. If this holds on each visited history, sum and use Cauchy. A control problem also needs the right landing worth and the comparison action's law. The on-policy score alone gives neither. A never-issued action may still decide the entire pay gap.

**A fixed-prior lower bound.** Even $d$ independent binary choices at birth may require exponentially many bits of memory. Let them encode a uniform index $J$ among $D=2^{d-1}$ positions and a fair bit $B$. A stream of independent fair bits $Y_1,\ldots,Y_D$ except $Y_J=B$ arrives, then $J$ is shown and $B$ is due. The stream marginal is uniform and independent of $J$. For a memory $Z$ of $b$ bits before the index, $\sum_j I(Y_j;Z)\le I(Y;Z)\le b$ by independence. The log loss above full is at least $1-b/D$ bits at the answer. For binary correctness pay the error is at least $1/2-\sqrt{b\ln(2)/(2D)}$ by Pinsker and averaging. Full marginals of **individual** links may be stored as exact reals with unbounded precision, so the storage lower bound counts bits. The body can implement the comparison to $J$ one address bit at a time. This is a general obstruction, not a lower bound on 384.

**A shared exact write for keep or overwrite.** Keep the list of distinct tokens in decreasing order of most recent occurrence. Before each word outcome $y$, for each token $i$ already present increment $C_{S,i,y}$ once, with $S$ the set of tokens more recent than $i$. Also keep total word counts. Afterwards move each arriving token to the front in order. For any keep set $H$ the name supplying a prediction is the first token not in $H$, else start. Its whole count table is
$$
 N^H_{i,y}=\sum_{S\subseteq H}C_{S,i,y}\quad(i\notin H).                \tag{206}
$$
Start receives the total minus all such terms. Names tied by any partition can simply add their counts. No fitted label occurs in the write. ReadingSpread.unique and recover prove exclusivity and the subset sum in Lean. Conversely these queries determine every edge count by subtracting proper-subset contributions in increasing order (invert). The bound is $1+m2^{m-1}$ counters per outcome for $m$ tokens. Counters need order $\log T$ bits. There may be many fewer nonzero cells. This saves a copy per partition, not the exponential worst case in independent possible keepers.

This exponential dependence is real for **exact recovery of all these queries**. Reserve a delimiter which always writes, and one outcome tag. Concatenate blocks with a delimiter, an arbitrary reversed list of distinct tokens from $d$ others, then the tag. Pad by extra delimiters at the left to fixed length $d+2$. For the tag, every prefix path in the subset lattice is realized up to the delimiting write, independent of previous blocks. All prefix lengths are allowed. The empty path gives the total coordinate, and extending any path by one new item changes exactly its last edge coordinate in the path incidence vector. Thus their span has dimension $D=1+d2^{d-1}$. Restricting to $D$ independent paths and using $n$ blocks gives at least $\binom{n+D-1}{D-1}$ distinct query tables by (206) and inversion. This statement concerns general token streams. It does not require that the alternating word/flag format attain this rank.

With room for only $k$ most recent distinct tokens and edges $|S|<k$, assign a uniform word law whenever all $k$ places are occupied by keepers. With fewer tokens and no writer the start is still known. Counts for the true start on such short lists follow from prefix flow conservation: at each set of size below $k$ take its incoming count (total at root) minus all outgoing edges. Sum these terminal counts for sets contained in $H$. This is the exact likelihood of a modified class. Couple both priors on the same roles and emission parameters. Conditional on them each overflow costs at most $\log_2 d_y$ bits against the original likelihood for $d_y$ possible outcomes, and the others cost zero. Marginalizing can only reduce expected KL, so the expected bill against full is at most the prior-averaged cost of overflows on the same policy. For a fixed truth use its model code and (202) on nonoverflow counts in addition. No calendar delay is involved. Long repeated stretches of the same token occupy one place. On 384 four distinct keeper tokens imply no overflow for the **true** roles with $k=5$, without implying equality of both mixtures.


### 391 beyond keep and overwrite

**Passive toggle.** Start at bit 0. With probability $1/2$ show $X$ and toggle. Otherwise show $R_0$ or $R_1$ reporting the bit, and reset to 0. Any constant flag can be folded into the symbol's action. Every composed keep/overwrite effect is idempotent. After one $X$ the reading cannot distinguish any subsequent positive run length up to the next report. Given a report and a positive run, odd and even have probabilities $2/3,1/3$ independent of past complete runs. The report rate is $1/2$, with half following a positive run. Thus the best limiting excess in 391 is
$$
                  \tfrac14 H_2(1/3)=.229574\ldots
                  \quad\text{bits per row}.                            \tag{207}
$$
For a lower bound, even granting the past at the last report and whether the run has begun leaves this entropy for a fixed name-based categorical read. The empirical conditional entropies converge by the finite Markov occupation law on the bit, run-has-begun indicator and name, on each recurrent class. Equivalently use independent geometric run lengths after successive reports conditional on each pre-run name. The half-count code differs from fitted empirical likelihood by $O(\log T)$ from (202). A finite mixture lies between its best component and that component times its prior weight in likelihood. Overwriting on the three symbols attains the rate. Simple visible alternation of two different words would miss the obstruction.

**What is invariant.** In affine coordinates $m'=A_o m+c_o$, a change $m\mapsto S m+b$ changes $A_o$ to $S A_o S^{-1}$ and $c_o$ to $S c_o+b-S A_o S^{-1}b$. The entire input-output law is invariant. With affine reads, assemble the table indexed by a prefix and a suffix plus a final response coordinate. Its entries are the responses after the concatenation. For this structural statement the strings are indices of functions, not experiments. Include a constant response. In homogeneous coordinates the table factors through the reached column $(m,1)$ and the subsequent read row. Its rank equals the dimension of the reached linear span modulo the subspace annihilated by all subsequent reads. This follows by factoring the response map through its kernel. Appending a token respects the kernel since every shifted test is a test. Two minimal realizations are related by mapping corresponding prefix columns to each other, well defined since their linear dependences are exactly those annihilated by every test. It preserves the constant coordinate, hence is affine on the unit slice. Restrict to common domains where the responses are specified. With only lived support many such laws can still agree. With a nonlinear decoder or unreachable states even a global coordinate-change claim about the **given** maps need not hold. The same rank argument on joint string probabilities gives the minimal dimension of a linear unnormalized realization of (175), without guaranteeing a nonnegative realization of that size.

**A single affine prior with atoms.** This is a construction, not a unique consequence of invariance. Choose $K\ge1$ with mass $1/[K(K+1)]$, and work in the frame of $K$ affinely independent points, start at the first. Barycentric coordinates sum to one. For each token the images of the frame points are independent draws. Give shell $n\ge1$ mass $2^{-n}$. Within the shell use uniform primitive integer vectors $v$ of $\ell_1$ norm $n$ and positive coordinate sum. Move empty-shell mass to shell 1. The image is $v/\sum_i v_i$. Interpolate affinely, equivalently multiply by the matrix of these columns. This puts positive mass on every rational affine map in that frame, with no list of operations. Each named vertex costs at most $\log_2(2K)$ bits. Identity, constants, permutations, signed count translations and finite cyclic shifts are instances. Rational maps do not cover arbitrary irrational rotations exactly. Rational maps are dense, so every open neighborhood in a fixed finite-dimensional frame already has positive mass. An exact irrational map need not have an atom.

For a total categorical read, draw an independent half-count word law per vertex and take their barycentric mixture on the simplex. For signed coordinates one possible declared decoder projects coordinates to the Euclidean simplex for reading only. This is extra structure and loses linearity there. A raw count needs a suitable readout if it is to be distinguished arbitrarily far from the origin. Keep the act-specific flag law for 384. Push the prior forward to observable laws, **adding** the masses of all representations of one law. Transporting the frame together with the coordinates changes nothing. Choosing a different privileged frame and reimposing the same independent coefficient prior can change the law. There is no proper prior on raw locations invariant under all translations: disjoint unit translates would have equal mass. A continuous density alone assigns zero mass to an exact overwrite.

Whenever the true reached contents are vertices and each of $s$ seen tokens maps vertices to vertices, the integrated likelihood includes a component whose excess bits are bounded by
$$
 \log_2(K(K+1))+Ks\log_2(2K)+
 \sum_{i=1}^K\log_2 D_d(n_i)
 +\text{flag cost if present}.                                         \tag{208}
$$
That component alone has categorical count conjugacy. The result does not require the rest of the mixture to have it. 384 uses $K=3,s=9,d=9$ giving $73.379+189.766<264$ at 100k. The toggle uses $K=2,s=3,d=3$ without a flag and $D_3(n)=1+2n$, giving $14.585+2\log_2(100001)<48$. Both per-row bounds vanish as $O(\log T/T)$. The improvement here comes from tying the emission laws of duplicate names. The maps themselves transfer less information, and the calculation gives no computational saving. It includes every deterministic finite update with arbitrary fixed per-state word distribution. The number of alternatives and the cost of integrating signed or interior images remain serious obstacles. These calculations are by hand.

**Which rows cut the dependence?** For a fixed map sequence, two contents differ after a common word $w$ by $A_w(m-\tilde m)$ where $A_w$ is the ordered product. Synchronization requires that product to annihilate the reachable differences in the observable quotient. A zero factor suffices. Two nonzero coordinate projections onto complementary axes can also have zero product. This cuts dependence on the incoming value only. A common unknown map remains shared across every piece of the record. Even a perfect reset can itself land at an unknown point.

An exact shared write exists when the same observed boundaries synchronize every supported map, and the possible suffixes from such a boundary to a response form a finite dictionary. Count the issuing suffix (including which boundary), act and observed response. The likelihood is the product of the corresponding response probabilities to those powers. The prior can be evaluated from these counts for all maps at once. If synchronization is candidate-dependent the same argument needs counts that recover each candidate's suffixes, as in (206). Unbounded gaps need not have a finite dictionary. A bounded-size automaton of common predictive contexts with deterministic append also suffices. No fixed gap length is prescribed.

Even a reset at **every** problem need not give a fixed-size regular statistic. Let the fresh visible real $x\in(0,1)$ set the next success probability to $\theta x$, with a common $\theta\in(0,1)$ of positive prior density. After $n$ failures the density relative to the prior is proportional to $\prod_i(1-\theta x_i)$. It determines the unordered inputs by its roots and its constant term fixes the scale. Distinct posteriors differ in some future joint success probability because their moments determine the polynomial density (integrate the squared difference). A continuous real-valued summary must therefore be injective on the open ordered $n$-tuples, requiring at least $n$ real coordinates by invariance of domain. At finite precision the number of distinct multisets from a grid of $M$ points is $\binom{M+n-1}n$. State synchronization and finite posterior sufficiency are separate claims.


**Rival for 393.** I concede that independent vertex images buy no transfer at all at an unvisited vertex once the frame and the other maps are known. I predict low rank alone also fails if the prior gives positive mass to an exception exactly invisible at all observed vertices. I will test a prior in which the generic departure from a common affine law has a continuous orientation. Then an untried exact exception can be approximated but receives no atom unless forced by what is seen. I expect the pass lock to vanish with sufficient surviving informative pairs at both low and unknown, at the price of linear acting loss on the exact invisible exception. I expect no posterior calculation from the number of passes alone.

**Sharper 393 rival.** Give all images of a token a common random support in the frame augmented by the input. On that face let their positive coefficients vary continuously. I predict that after $n$ certified pass-survive-take observations at **each** of unknown and low the posterior risk of a bad high image is at most order $1/n$ in expectation from the forbidden words alone, without seeing high pass. If a true exception exists only at high, the very same argument will give wrong certainty. I will compute the constants with equal mass on the nonempty faces.

**Further test before computing.** I predict the known-other-links threshold test is optimistic at 500 per source. Evidence of no disclosure after low by itself says nothing about confusing low and high. I will check all three posterior mean rows in the same exact average equations, and separate that result from the earlier diagnostic that isolates high.

**Rival for 394.** Expected edge counts will falsely veto every missing ingredient when a dense hidden-state fit puts positive fractional responsibility on every edge. I expect exact weights even without enumerating subsets for observed discrete transitions. For marginal evidence I expect the missing statistic to be the joint law of the feasible counts or its likelihood polynomial, and I will look for a smaller approximation with a bill. At the corners of an action cube, multilinear features should interpolate, but support learning alone cannot resolve terms that vanish at every corner.

**Rival for the yardstick.** I predict yes for sequential improvement of one fixed joint point-likelihood objective, vacuous for nested supports without a price. I predict no if the quantity locally maximized integrates only the current map and plugs it back into everyone else's score. A running conditional for each token and face should be exact only under a separation condition. I expect the smallest failure to be a pair of faces with identical marginal likelihoods and a decisive joint dependence.

### 393–394. An explicit transfer assumption

The stronger generality of (208) costs something. With the frame and other facts known, observations involving only images at $U,L$ leave the independent prior on the image at $H$ unchanged, at every sample size. Even rank one of $A-I$ allows a departure acting only on the missing vertex. For example the affine difference $m_H(e_L-e_H)$ vanishes on the opposite face. Its posterior odds against keeping everything never change if these are the only two possibilities and no $H$ image is used. A prior giving such a departure appreciable atomic mass has to pay for it forever on this record. A mixture over rank alone does not settle the question.

**The prior tested.** For each token draw a nonempty subset $S$ uniformly from the $K+1$ columns of the augmented frame $(m,e_1,\ldots,e_K)$. For each vertex $i$, draw coefficients independently and uniformly on that same face. Apply them to $(e_i,e_1,\ldots,e_K)$ to give $F(e_i)$, and extend affinely. This is a common support with free positive coefficients. Its assumption of one distinguished input coordinate favors diagonal effects. Uniform over nonempty subsets is a stated prior, not a law of nature. The singletons are exactly the constant and identity maps. Signed translations are outside this stochastic simplex version. In particular this prior does not make the full-frame independence assumption of (208).

**384 by hand.** Condition on the other facts, including the ability to certify the issuing content from the observed record. For example, a replacement certifies $U$ and a surviving low report certifies $L$. The flag on the pass is uninformative about the effect conditional on survival. An arbitrary count of passes says nothing about the requested posterior. In the experiment use $n$ informative pass-survive-next-take pairs at each of $U,L$, no uses at $H$. Retain only whether word 3 followed $U$, or a disclosure followed $L$. Under the truth both are impossible. Use independent certified trials, or a conditional likelihood for those observations alone given their predictable sources without selection on the response. An adaptive course that also contributes other outcomes has a different full likelihood.

Write $h_n(x)=\sum_{|\alpha|=n}x^\alpha$, the complete homogeneous polynomial, and $C_n(x)=h_n(x)/\binom{n+|x|-1}{|x|-1}$. On a uniform face this is the integral of $(w^\top x)^n$, by expanding and cancelling the factorials with the Dirichlet moments. In order input, unknown, low, high, let $x=(1,1,.9,.1)$ and $y=(1,.7,1,1)$. The set likelihood and the mean coefficient at high are
$$
 L_S=C_n(x_S)C_n(y_S),\qquad
 \bar w_{H,j}=\frac{\sum_{S\ni j}L_S/|S|}{\sum_S L_S}.                \tag{209}
$$
For the coefficient at either tried source replace its $C_n$ in that numerator by the same function with entry $j$ duplicated. This is size bias of a Dirichlet coordinate. At $H$, both input and the $H$ column land at $H$. The probability of the identity map is $1/\sum_S L_S$. The probability of fixing $H$ exactly also includes the faces consisting of $H$ alone and of input with $H$.

| pairs per source | identity | fixes high | high to unknown | high to low | threshold at high, all pass rows fitted |
|---:|---:|---:|---:|---:|---:|
| 100 | .86037 | .86983 | .01958 | .04806 | 1.52992 |
| 300 | .95217 | .95568 | .00597 | .01652 | 1.07714 |
| 400 | .96405 | .96672 | .00441 | .01243 | 1.01005 |
| 500 | .97120 | .97336 | .00349 | .00995 | .96885 |
| 1000 | .98558 | .98667 | .00171 | .00499 | .88374 |

These are finite sums evaluated numerically, not simulations. To reproduce the last column set $h_U=0,\ p_i=.98\sum_j \bar F_{ij}h_j$, $t=(.34+.291(.3h_H+.7h_L), .1+.97h_L, .9+.97h_H)$ in order $U,L,H$. Solve $g+h_i=p_i+\phi(t_i-p_i)$ and read $t_H-p_H$. At 500, $h_H=10.05210,h_L=-3.78485,g=.098922$. The threshold lies below one. My suspicion of a reversal from the other two rows was wrong. This is a diagnostic using the posterior **mean transition** on the three named states. A hidden mixture at a landing generally needs its own belief-state worth. Neither a fully observed transition nor the value of its mean is automatically that worth.

For the full adaptive record, let $B_n$ mean at least $n$ such certified observations per source by a given time. Write $I$ for the true identity map. For $S\ne\{\text{input}\}$,
$$
 \mathbb E_I[1_{B_n}\Pr(S\mid\text{whole record})]\le L_S.            \tag{210}
$$
The certifications must be valid under every compared law. This expectation includes the event indicator and does not condition on reaching the counts. The denominator includes the identity prior times the true likelihood. Integrate the numerator over $B_n$ on the truth's support. Under a fixed alternative, reaching the required counts without either forbidden event has probability at most the product of its two avoidance probabilities to power $n$. This follows by revealing each source's first $n$ independent response draws as needed, or normalizing by the successive predictable survival probabilities. Unreached counts do not help. Integrate over the face to get (210). The same argument weighted by the alternative's $H$ coefficients gives their unnormalized numerators in (209). Each nonidentity face contains a destination that is detected at some source with probability at least $.1$ times its coefficient. A uniform coefficient on a face of size $r>1$ has density at most $r-1$, so the integral is at most $(r-1)/(.1(n+1))$. Singletons decay exponentially. The result is $O(1/n)$ with this fixed alphabet. It requires the other facts and certified sources, not just belief recurrence. Exact posterior mean transfer on 384 with unknown emissions, roles and frame remains open.

**Price when false.** At high alone an exact exception may be erased by the previous inference. It does not follow that loss is linear there. Borrowing in favor of a surviving pass may itself expose the exception. The opposite direction in (179)–(180) can be permanent. In forecast bits, for a true simplex map $M$ the full face alone gives mass at least $\epsilon^{K^2}/(2^{K+1}-1)$ to maps entrywise at least $(1-\epsilon)M$. For each row choose coefficients representing that row with zero input weight, then contract the entire $K$-dimensional coefficient simplex by $\epsilon$ toward them. Its volume fraction is $\epsilon^K$. Multiply across rows. For stochastic hidden transitions, path likelihoods incur at most a factor $(1-\epsilon)$ per use, even at zeros. Sum paths and use $\epsilon=1/(T+1)$ in this **bound only**. For deterministic affine evolution and nonnegative linear emission reads the factor per prediction is at worst $(1-\epsilon)$ to the number of past uses, so use $\epsilon=1/(T+1)^2$ instead. Both cost $O(K^2\log T)$ bits per exceptional token in addition to the cost of the other facts. This argument gives no acting guarantee. A 384-type true singleton costs only its set description.

### Exact and approximate computation of 394

For one token with actual observed edge counts $C_{ij}$, $N_i=\sum_j C_{ij}$, $r=|S|$, put $\alpha_{ij}=1_{\{j\in S\}}+1_{\{\text{input}\in S,\ j=i\}}$. Combining coincident ingredients by additivity of Dirichlet parameters gives
$$
 W_S=\prod_i\frac{\prod_j(\alpha_{ij})_{C_{ij}}}{(r)_{N_i}},\qquad
 \mathbb E[M_{ij}\mid S,C]=\frac{\alpha_{ij}+C_{ij}}{r+N_i}.            \tag{211}
$$
Only positive-likelihood faces have a conditional mean. With no input every positive column is mandatory. With input every column with positive off-diagonal count is mandatory. For allowed faces divide $\prod_{ij}C_{ij}!$ by $\prod_i(r)_{N_i}$. If the input is present, multiply by $1+C_{jj}$ for each included vertex $j$. For each size the sum over optional vertices is the coefficient of the corresponding power in $\prod_j(1+b_j x)$ with $b_j=1+C_{jj}$ with input and 1 otherwise. Leaving out a coordinate gives its inclusion probability by the same calculation. This is polynomial cost without enumerating faces. An expected-count substitution is invalid. One uninformative hidden step leaves the prior on faces unchanged by marginalization, but dense expected edge counts would veto almost every face. In general a likelihood sums over possible counts before taking logs.

**Sequential re-reading.** If optimizing one fixed point likelihood, keep the incumbent available and refilter the same lived record under each proposed actual replacement of one map. Accepting a weak improvement gives monotonicity by construction. Full support weakly wins raw likelihood in the closure of these nested families, which gives no reason to transfer. Coordinate maximization of joint set posterior mass also works if **all** continuous parameters are integrated out under the same prior for every candidate. Integrating only the current map with all other maps plugged in does not give that guarantee. With uniform priors and likelihood matrix $((.6,.6),(.9,.01))$, changing rows at the first column improves the plug-in value from .6 to .9 while marginal evidence goes from .6 to .455. Moreover two successes under one common uniform probability have mass $1/3$, versus $1/4$ under two evaluations at its mean. Ordinary forward filtering with a fixed mean is not integration over the shared map.

**One pass for stochastic transitions.** At current content $i$ retain mass $p_i$ and a conditional product over tokens $t$ of distributions $q_{i,t}$ on face and map. Add emission laws as separate factors. For an emitted word, reweight by each state's emission mean and condition the corresponding emission row. Apply the token effects in order. For active token $t$ let $z_{ij}=\mathbb E_{q_{i,t}}M_{ij}$, $p'_j=\sum_i p_i z_{ij}$. At each positive endpoint,
$$
 q'_{j,t}(dM)=\sum_i p_i M_{ij}q_{i,t}(dM)/p'_j,\qquad
 q'_{j,l}=\sum_i p_i z_{ij} q_{i,l}/p'_j\quad(l\ne t).                 \tag{212}
$$
These are the exact marginals from one update of the carried joint law. Within a face of the active token the weight from $i$ is proportional to $p_i q_{i,t}(S)\mathbb E[M_{ij}\mid i,S]$. Increment row $i$, destination $j$ in that component only. A zero likelihood vetoes only that contribution. Multiply the resulting marginals conditional on $j$. Keep the face label in the joint distribution even if two faces induce overlapping laws on maps. This minimizes forward KL by the conditional entropy decomposition. Keeping one Dirichlet per row within face further projects by matching $\mathbb E\log M_{ik}$ on positive coordinates, from differentiation of the log normalizer. Deterministic singleton rows need no fit. Mixture weights on faces stay exact for this step. Cost in parameters is $O(m K^3 2^{K+1})$ for $m$ tokens plus emissions, a sum over tokens. No history is replayed. Exact repeated posteriors generally violate the conditional independence. Even two previously independent links whose parity was revealed can become perfectly dependent at a single endpoint. The local projection KL is measured under the incoming approximation and cannot simply be summed as true regret. A finite-ratio envelope as in (204) suffices, but may be infinite for a thin Dirichlet near a boundary. No 100k acting prediction is established for (212).

### Continuously varying inputs and the boundary of the claim

**Which product is outside?** Multiplying two finite registers is implementable by naming their joint states. In fact the prior in (208) has vanishing expected per-row redundancy on any stationary uncontrolled finite-alphabet process. For each fixed $l$ it contains the suffix automaton of length $l$ with the true next-symbol conditional given that suffix. The expected length per row is bounded asymptotically by $H(Y_0\mid Y_{-l:-1})$ by (208), with the first $l$ rows costing a fixed amount for that $l$ (one can include shorter initial contexts). These entropies decrease to the entropy rate by the chain rule and Cesàro averaging. Take the infimum in this proof only. This is neither a uniform finite-life rate nor a proposal to pick a history length.

A genuine obstruction needs a readout restriction. A fresh pair of independent fair signs $x,y$ presented **together** initializes two registers, then a common operation pays the bit $(1+xy)/2$. With fixed pre-input state and affine dependence of the update on the two raw inputs, followed by fixed affine maps and an affine probability read without clipping, the predicted success probability has the form $a+bx+cy$. Mixtures of these predictions remain affine since the new signs are independent of the hypotheses. The average probability assigned to the right answer is $1/2$ by cancellation, so Jensen gives at least one excess bit per question, attained by the uniform prediction. This is exact for that class. Interaction features, projection outside the simplex, or sequential presentation to two different maps can remove the obstruction. Calling an update affine without specifying its inputs and decoder is insufficient.

**A bounded continuous case.** For a known scalar gate $g_t$ on observed rows and unknown linear destination $C\psi_t$,
$$
 m_{t+1}=(1-g_t)m_t+g_t C\psi_t,\qquad
 d_{t+1}=(1-g_t)d_t+g_t\psi_t .
$$
With zero start $m_t=C d_t$ exactly. A linear Gaussian response with this mean, known noise and Gaussian prior on $C$ has the ordinary exact sufficient statistics of regression on the predictable $d_t$. This is one matrix fit, with no learning rate. A finite prior over gate laws has one such fit per candidate weighted by its own pre-update likelihood. Unknown continuous gates need not have fixed-size closure even for reset inputs, as the polynomial example after (208) shows.

For a more general stable affine recurrence with observed inputs, suppose two parameter settings start together, the comparison maps have linear norm at most $\kappa<1$ and the changes of the maps evaluated on the true history's contents are at most $L\epsilon$. The content error along the same record is at most $L\epsilon/(1-\kappa)$ by iterating the difference. Suppose the one-row emission KL in bits is at most $C$ times squared content error plus $C\epsilon^2$ there (for example bounded linear read and fixed nonsingular Gaussian noise). The mixture of any prior $\Pi$ pays at most
$$
 -\log_2\Pi(B_\epsilon)+CT\epsilon^2[1+L^2/(1-\kappa)^2]             \tag{213}
$$
expected excess bits for any fixed, record-independent positive-mass set of approximants satisfying these bounds almost surely along the true course. Restrict the prior to the set, then apply Jensen to the joint record likelihood and the chain rule. With mass at least $c\epsilon^p$ use $T^{-1/2}$ in the bound to obtain $(p/2)\log_2 T+O(1)$ without a schedule in the write. For a fixed finite set of maps the same argument bounds its approximation cost. Products of intervening norms can replace powers of $\kappa$ when available. Unbounded growth or deterministic discontinuities can defeat the bound.

**What the corners say.** For normalized acts $a\in[-1,1]^p$ the unique extension separately affine in each coordinate from corner values $f(v)$ is
$$
 I f(a)=\sum_{v\in\{-1,1\}^p} f(v)\prod_j\frac{1+v_ja_j}{2}.               \tag{214}
$$
The product here denotes one factor $(1+v_ja_j)/2$ per coordinate. This follows by repeated scalar interpolation. Equivalently use the square-free Walsh monomials. One can put a common prior on the subset with nonzero coefficients over response coordinates, then continuous coefficient laws on that subset subject to validity of the responses. This is a structural choice of response class. On a given support exact noiseless identification at a requested feature requires it in the span of the lived design rows (including state dependence), unless other constraints eliminate all corresponding perturbations. In general the support itself can be disputed.

For bounded second derivatives $|\partial_{jj} f|\le M_j$ of pay plus a fixed landing worth, the interpolation bias is bounded by $\frac12\sum_j M_j(1-a_j^2)$. Apply the scalar linear-interpolation remainder one coordinate at a time. The other averaging operators are positive and preserve the constants in those bounds. Corner estimation errors add with the weights of (214). Greedy pay comparisons pay at most the two relevant score errors. The scalar examples $f_\pm(a)=\pm(1-a^2)$ attain the curvature bound and have exactly the same corner law forever. Under equal prior the corner-only record leaves one unit of expected loss per row in the positive body for a reader sticking to a corner, and zero in the negative body. Separate affinity of the full score itself makes a corner optimal. To prefer strictly milder acts one needs curvature supplied elsewhere, for example by known action cost or observable structure of a nonlinear readout. These are accounting statements only.

### 396. Predictions before calculating

I expect a relabeling of v10 to leave its entire symmetry intact. An observable symbol must change the prior odds or supply a genuine reset before it can name a hidden point. If all destinations remain available, the names cap dimension and do not otherwise restrict the class in closure. If a name is an observed overwrite, toggle needs care. I predict positive mass on deterministic flips needs a change to the law of the shares. I expect the exact endpoint update with all faces to be too expensive at twelve names regardless of tail. My rival is to retain the singleton indicators and a single conditional approximation to all larger faces, matched at birth and after each token. I expect sharing can be made cheap this way, without claiming that the resulting cold filter will learn.

**New rival.** Restrict supports to the unions of orbits of the permutations of unrelated names, preserving own and input as separately identifiable coordinates. Then the set count is independent of the vocabulary. Giving the anonymous orbit total concentration one before splitting should prevent the new names from drowning the two distinguished coordinates. I predict a polynomial cost at twelve symbols, still potentially too much arithmetic per course, and a nonzero coding cost for exceptions.

**Rival for the cost outside the named frame.** I predict an $m+2$ phase deterministic cycle on an alphabet of $m$ tokens incurs a positive rate even for the exact mixture over all stationary $m+1$ hidden-state stochastic maps. The proof should charge the probability of a full period at its least well predicted rotation, avoiding any assumption about which point represents which phase.

### The price of taking names from the record

Let $m$ denote the number of field values, $K=m+1$ including start. Three distinct restrictions matter.

1. If an observed $X$ can only leave the current state or write name $X$ according to one fixed bit, the idempotence argument (207) still applies.
2. If each non-start state in a deterministic encoding must be named by a distinct incoming symbol that actually writes it somewhere, a matching must cover those states in the graph of possible nontrivial incoming edges. A matching also suffices by renaming. A three-state cycle on $X$ with all other letters returning to start fails even with enough names, since the two non-start vertices both require $X$. An even stronger interpretation that a name must be the image from a fixed start requires each vertex to be reachable in one step from that start.
3. If symbols index possible destinations with no matching requirement, the frame size is the structural restriction. Any deterministic update on at most $K$ states fits in closure, as does any stochastic token transition on that many hidden states with the stated emission factorization. The toggle has two states. Name 1 after $X$, 0 after one report or start, let $X$ swap and let both reports return to 0. Under continuous shares on a common set, exact swap usually has probability zero. It can still have positive mass in every neighborhood. These statements concern the possible models, not their identification from one record.

**A rate even with exact inference.** Consider a single observed token per row, with no other input or clock. Repeat a primitive word of length $L=K+1$ over $m\ge2$ symbols, for example one copy of each symbol followed by two more copies of the first. This uses exactly $m$ symbols and has $L$ distinct rotations. For a fixed stationary stochastic $K$-state model let $p_{ir}$ be the probability of the whole rotation $r$ from state $i$. Each row sums to at most one. Some rotation has $\sum_i p_{ir}\le K/L$, so even the most favorable hidden-state distribution at the start of that rotation gives it probability at most $K/L$. In the first $T$ tokens there are at least $b=\max(0,\lfloor(T-L+1)/L\rfloor)$ disjoint full copies of this rotation at the corresponding offset. Condition successively on the preceding visible record. The probability of the complete string is at most $(K/L)^b$ under **each** model, hence under their mixture, even though the unfavorable rotation can differ between models. Against the deterministic truth this costs at least
$$
                         b\log_2(L/K) \text{ bits}.                    \tag{215}
$$
NamedFrame.lean proves the weak rotation and finite-mixture step given the alignment bound. Counting the copies and the conditional-probability argument are by hand. This does not restrict arbitrary continuous recurrent coordinates, time-dependent laws, or a predictive algorithm using extra state outside a mixture of such models.

**A name is not a landing observation.** With any cardinality-only prior uniform among subsets of fixed size, every ingredient has expected coefficient $1/(K+1)$ by symmetry and unit sum. Permuting non-start points preserves the initial law and every equivariant update in (212) with identical word priors. Merely spelling the coordinates like the observed symbols changes no probabilities. A fact linking a token to its own coordinate must enter the class or prior. Even duplicate names can cost more than separate emission counts. Suppose $a,b$ are copies of high, and the shared support of a token with own name $u$ is known to be input and own. High is preserved and a different low source goes to $u$. In the model the two high rows have independent uniform coefficients. However much the learner sees $a\to a$ and low to $u$, the untried $b$ row still predicts preservation with probability $1/2$. If the safe alternative pays $.75$ and the disputed use pays one on preservation, zero otherwise, that comparison loses $.25$ per opportunity at $b$. Equality of the copies would transfer enough evidence. This example concerns the conditional support model. It is absent when a genuine singleton identity has been identified.

**One computable prior.** A falling but strictly positive mass on every support size does not remove any cases from an exact sum. A sufficient stronger assumption is that each token's realized set of ingredients is unchanged by every permutation of unrelated names. In the augmented list of (394), these permutations have three orbits. They are input, the token's own destination, and all other destinations including start. Grouping start with unrelated names is itself an assumption. Exactly seven nonempty unions are possible. This restriction on each realized support is stronger than exchangeability of its law. Retain 394's uniform choice on allowed sets. Each included orbit receives one unit of total Dirichlet concentration per source. Split the unit for unrelated names equally among its $K-1$ coordinates. Coefficients on excluded orbits are zero. The resulting law distinguishes the own name without identifying its actual role. It has full support in the closure of stochastic maps through the all-orbits face. No principle of likelihood selects this prior uniquely.

For a token $t$ and a fixed incoming state distribution $p$ at birth, the mean image is
$$
 F_t(p)=\frac13\left(p+e_t+\frac{\mathbf1-e_t}{K-1}\right).           \tag{216}
$$
Two distinct fresh word names therefore differ by $(K-2)(e_t-e_u)/(3(K-1))$. A common fresh flag multiplies this difference by $1/3$. The resulting total variation at $K=13$ is only $11/108$, even before allowing for identical initial word laws. The weight $1/9$ of both input ingredients excludes other routes to the same name. This breaks permutation symmetry without guaranteeing a fast start. My prediction before a run is more than 100 lost pay at 30k under the projected update, with substantial uncertainty.

The singleton support of input and the singleton support of the own destination each have probability $1/7$. Thus the exact integrated forecast on 384 contains the true role assignment at cost $9\log_2 7$ in place of 9 in (203). This gives less than 320 bits at 30k and less than 364 at 100k on every true record. The running approximation does not inherit these numbers. For a general stochastic map, the full face has density at least $\Gamma(3)/\Gamma(1/(K-1))^{K-1}$ in the $K$ free simplex coordinates, since all exponents on the coordinates are nonpositive. Contracting the simplex as after (210) gives mass at least
$$
 \frac17\left(\frac{2\,\epsilon^K}{K!\,\Gamma(1/(K-1))^{K-1}}\right)^K
$$
on rowwise domination by the factor $1-\epsilon$ for one token. This retains the logarithmic-in-$T$ forecast price for exceptions at fixed $K$, with a potentially large size penalty.

**Cost for twelve symbols.** The v10 update can use the same row merge and split a coincident self transition exactly as before. Only support indexing and the birth concentrations change. The two deterministic singleton supports need no share arrays. Across the seven sets each of the $K+1$ coordinates appears four times. Thus for each source the packed share length is $4(K+1)-2$. The number of doubles for a copy, counting $d$ emission outputs, is
$$
        m K [7+K(4(K+1)-2)]+K^2d.                                    \tag{217}
$$
For $m=12,K=13,d=9$ this is 112,125 or .855 MiB. Two copies plus scratch are needed in the direct update. The corresponding packed all-subsets expression replaces 7 by $2^{K+1}-1$ and $4(K+1)-2$ by $(K+1)2^K-(K+1)$, giving 235,116,141 doubles per copy. At two fields per row, the seven-set form still costs about 2.92 million parent-by-coordinate contributions before sparsity, about 87 billion over 30k rows per life. These are operation counts only. For passive tokens, parent weights $p_i z_{ij}/p'_j$ form one common matrix. Applying it to face mass, face mass times conditional means, and face mass times each row's expected squared norm gives the v10 moment projection in bulk, after division by arriving face mass. This avoids recomputing source concentrations for each endpoint. Active rows still need their own conditioning.

The v10 run is approximate beyond the product restriction. It matches row moments, drops very small endpoint and incoming-parent weights, and multiplies separate marginal maps and emissions in the acting read. In particular averaging a product conditional on current content need not equal multiplying the unconditional means. The source refits at intervals of $1+\lfloor t/50\rfloor$ despite the $0.5\%$ comment. These facts do not identify the cause of any particular locked life.

### 398. Predictions before calculation

1. Requiring the same role at all entries of a token should cost order $2\log_2 n$ per token under the proposed unit concentrations, instead of one bit. I expect the resulting recommendation to preserve high when it is never seen to fail for any possible number of observed sources, if read via the mean transition and losing high is genuinely bad. I expect a concentration scaled to the number of addresses to have a structural interpretation as a prior on the number of exceptions, but no unique concentration to follow from the likelihood.
2. I expect no polynomial worst-case peak in a list of distinct predictive laws, even if the filter delays all unvisited choices and merges exact equivalents. I expect a smaller symbolic representation when many unresolved choices can be encoded as one conditional factor. The meaning of a merge is equality of predictions under future inputs, stronger than equality of the current content and of the next read.
3. I predict an exact negative pruning correction to the log bill against any surviving path. The correction applies to forecasts scored before pruning and does not give a bound against a fixed true word law on the probability of dropping that path. The log cost on the actual record also cannot cover an unobserved comparison.

**Rival for concentration.** I will ask for at most one extra bit over the model with one role throughout each token column on the entire table. Within symmetric Dirichlets I predict the largest such concentration gives about $.01$ per role at $12$ tokens and $13$ contents. This is an explicit prior balance between no exception and some exception. I expect transfer to pass the isolated threshold test after two or more distinct stays. Equal mass on the two events is a modeling assumption.

**Peak rival.** I expect the exponential obstruction already on a string of distinct words in 391, even after all exact future-law merges and budgeted drops. A reading ending in an overwrite to a fresh name has a diagnostic pair of future probabilities for each earlier token. I will bound how much prior mass can disappear on the prefix by the number of collisions within each name's emission counts, rather than assuming that a life-wide pruning bound controls the final missing mass on each record.

**Rival for the broader table.** I expect even integrating every unqueried entry leaves an exponential peak in a list of distinct conditional laws. On the first visit to each of a sequence of new symbols, its role still has the uniform distribution. A second occurrence from a fresh address uses a different entry but shares the inferred role propensity. I predict one can read the old stay/nonstay bits from these repeat probabilities when the number of distinct words is a small constant fraction of the vocabulary and the concentration is at most one.

**Rival for a stronger bill.** I expect that even if the true reading is dropped there is a total variation bound over whole records under the common prior and policy, via the shared surviving subprobability measure. I expect no corresponding finite general log bound without a floor on the surviving predictions. I will check whether 391's half-count floor suffices without a factor $\log T$ per row.

### Before v15

I predict the anonymous injection will reduce the first token split from 13 to 3 and the first two-token peak from 169 to under 20. I do not expect a smaller **maximum** in a capped run. Resolving an old anonymous address and then splitting its outgoing edge can multiply the live count twice before pruning. I expect both room 100 and room 2,000 to bind early. My point prediction for 384 at room 100 is loss 95 at 10k (better than 108, still worse than 49 with 2,000). I expect swap to have a larger tail at small room. The exact forecast comparison should agree within $10^{-9}$ before pruning. I predict that the peak still grows exponentially. The likeliest **class** can change when represented by total mass instead of a single concrete table, so identical forecasts need not make the same acting choice.

**Rival for the prior after v15.** Exchangeability alone should not force a unique prior. An exchangeable partition of destinations by token makes an overwrite emerge by repetition but should be actively wrong about identity after distinct inputs all stay. I expect a joint law that distinguishes an equality between the source and its assigned destination can learn both. A diffuse base with no reuse across symbols should put zero mass on many swaps. A global exchangeable partition should restore positive mass. I will price a concrete choice before treating that choice as inevitable.

**Rival for recovery.** Constant-cost resurrection requires retaining enough evidence to reconstruct the discarded law, or a class in which the surviving states dominate it. A permanent fallback mixture can bound additional bits if computable. Without that sufficiency I expect no horizon-independent price for every old discarded reading, even with deterministic rows and no change.

**Concrete unnamed rival.** Let the number of latent groups of inputs per token be geometric from one, with its probability of one chosen to make one group everywhere have probability one half. Each group gives a pointer either to the input or to an exchangeable global content. I predict a short code for both bodies and preservation of an untried high after two distinct low and unknown stays under the stated prior. The two slots are a way of encoding whether the output is bound to the input. There is no token-named slot.

### 402. Predictions before derivation

I expect a stronger result than the proposed birth fee. When a comparator path is removed its normalized mass is no larger than the incoming mass of the new birth. Thus I predict **no** additional share fee after already paying for that path to date. There is a fresh within-segment code at every forced switch. A fixed external birth time still needs its entry price. The true starting content on the suffix can differ, and a fresh model must be able to describe that suffix. An exact mixture over ordinary unpruned segment learners seems false if the removal decision can depend on the reading. I expect the right law to be a filter with state-dependent resets. I predict the named anonymous form with reinjection at room 100 will improve the 384 median but will not confidently beat v16's 149 mean. I expect swap at room 100 to remain below 100 on average. My rival for selection is that no score on current mass alone can price two exact copies, while even a perfect score on current next-row laws cannot price an unseen act.

**Rival for selection.** I predict no universal exact future KL based on the present record alone without an exposure assumption. However, I expect the reset law itself to give a common measure for **all** readings after transporting their current contents to start. The squared density overlap under that law should give a closed-form upper bound on future KL with no simulation, exact zero for pooled copies and a large cost for dropping a unique singular alternative. A raw moment bound may be dominated by nearly impossible completions. I will separate a bound against one deletion from what repeated projection can claim.

### 398–401. What a deterministic entry costs

Take one exchangeable role probability vector per token, Dirichlet$(a,a,a)$, and a permanent independent role conditional on it for each newly used source. The third role in v13 chooses uniformly outside the source and own destination. If source equals own, the first two roles coincide **in destination only**. A specified role at $n$ distinct sources costs
$$
 b_a(n)=\log_2 3+\sum_{j=1}^{n-1}\log_2\frac{j+3a}{j+a},\qquad n>0.   \tag{218}
$$
This is the negative log of $(a)_n/(3a)_n$. With $a=1$ the probability is $2/[(n+1)(n+2)]$. Under the v8 representation of 384 there are six possible boundary names including start. Pass, word 0, and both flags can each use six sources. Word 3 uses four. Four disclosure words use two each. Thus the sufficient role event costs $4b_1(6)+b_1(4)+4b_1(2)=33.4762$ bits in place of 9. If neither good label ever passes, the path need only specify four pass entries, reducing this to 32.5757. Requiring all 13 inputs of nine tokens even off support costs 60.4282. These are charges for particular role assignments, not lower bounds on the evidence of a predictive law.

After $n$ distinct verified stays with no other roles, the next stay probability is $(n+a)/(n+3a)$, irrespective of repeats. With unit concentrations this is at most $5/7$ after the four non-high copies and $13/15$ even after twelve. The isolated comparison (173) requires over .97992 if mistakes all go to unknown, .98554 if all go to low. The .969 in 394 was a fitted **act threshold**, not the probability required. This test does not imply a lock in v13. An unused own name has its own value, both flags can act subsequently, and the selected table and its other facts need not be the ones in (173).

One a priori choice of $a$ puts equal odds on every token having a constant role across its whole column versus at least one disagreement anywhere. Equivalently give at most one additional bit on every constant-role table relative to one uniform role per token, and take the largest $a$ satisfying this. Then $m[b_a(K)-\log_2 3]=1$, strictly increasing on the left for $K>1$ from zero to $m(K-1)\log_2 3$. At $m=12,K=13$ this gives $a=.00939451118$. The 384 charge above is 14.66475 bits. The first dissent after $n$ stays costs $\log_2[(n+3a)/a]$ for a specified different role before naming a destination. After one, two, four stays the total dissent probabilities are .018274, .009264, .004664. Choosing equal odds here is an assumption. It favors columns with no exceptions. Its run with another merge in 400 gave no evidence of superiority.

### Survival, forecasting and the peak

Write $z_t$ for forecast likelihood before deletion, $d_t$ for the fraction cut from the surviving list after scoring and $p_t$ for the normalized share of a fixed component. Include latent entries in the component even before they are accessed. For any surviving component of prior probability $\pi$ and successive likelihoods $\ell_t$,
$$
 p_{t+1}z_t(1-d_t)=p_t\ell_t,\qquad
 \log_2\frac{\prod_t\ell_t}{\prod_t z_t}
 =-\log_2\pi+\log_2 p_T+\sum_t\log_2(1-d_t).                          \tag{219}
$$
Thus no positive extra bits. A sufficient event of tables works if **all** its mass survives and its readings agree on these observed outcomes. If some descendants were lost, use only the surviving prior mass. A fixed categorical truth also pays (202) within that component. SurvivorCode.path and bill prove the product and log bound in Lean. The event probability in PruneBudget averages over the specified prior including any integrated emission parameters. A fixed table and fixed emission parameters are a different experiment.

On a common actor's records, let $S$ be the subprobability of paths whose reading survives, $P$ the full law and $Q$ the prequential pruned law. Then $S\le P$ and $S(h)=Q(h)\prod_t(1-d_t(h))\le Q(h)$. With the lifetime budget, $\sum_h S(h)\ge1-\epsilon$, so whole-record total variation is at most $\epsilon$ by comparing any test in $[0,1]$ (SurvivorCode.common, both directions). An unconditional finite log bill needs support. In 391, on an arbitrary string there is at least one retained complete mask. Its prior is at least $2^{-m}$ and by (202) its integrated word likelihood dominates uniform word likelihood divided by the product of the count envelopes. Therefore even a lost truth costs at most $m+T\log_2 d+O(Kd\log(T+1))$ bits for fixed alphabet $d$ and $K$ names, plus a similar common flag charge if comparing to fixed flag parameters. The bad-event contribution in the prior average is at most $\epsilon$ times this worst case. Without a floor one missed atom can cost infinite log loss. None of this compares two different actors.

**What can be merged exactly.** Two readings are predictively equivalent if the conditional laws of all finite future strings of observed rows coincide for every common sequence of inputs. The chain rule then covers any common history-dependent policy. The equivalence is closed under conditioning on a common positive-probability row. An equality of next reads alone is insufficient.

For complete deterministic tables with half-count emissions this has a finite algebraic characterization. Index a direct sum by pairs of current states. Carry the constant, both tables' count coordinates and all monomials of degree at most two in them. For each observed word and flag, counts increment in known coordinates on each pair, hence substitution is a linear map on those monomials with a deterministic move of the pair index. Take the least invariant linear space containing the initial vector. Its dimension is at most $K^2\binom{2Kd+2}2$ with $d$ word choices and shared flag counts. Equivalence holds exactly when at every pair and word the linear functional
$$
        (c_{iw}+1/2)(N'_j+d/2)-(c'_{jw}+1/2)(N_i+d/2)
$$
vanishes on that space's local component. Indeed the space is spanned by the reached vectors, and every input has positive conditional word support. This is an existence criterion. No external record, learned-world training or hypothetical search is used by v15.

For a partial table the criterion is equality of the mixtures over **persistent** completions. Grouping mass by complete predictive equivalence suffices, although different decompositions of one mixture may give the same law. Given a named content path, all addressed edges must be consistent on repeat visits. Conditional on that path, unused entries factor **by token** with each token's posterior role law. At source equal to own, the unique coincident entry can be integrated exactly by retaining both role-count possibilities weighted by the integrated column likelihood. This removes a binary branching for each such token. In general the exact sums are over the polynomial $\prod_{(i,j)}\sum_{h}p_h P(j\mid i,h)$ for the distinct addressed entries of a token. Integrate its monomials by the prior moments and take ratios for a new entry. No role is counted twice. Hence a list over paths alone is sufficient. It need not be small.

### Lower bounds for explicit lists

**Narrow class.** Use one word per row with alphabet $d\ge k\ge2$. Observe $k$ distinct words. For a mask let $c_t$ count earlier emissions at the issuing name. The likelihood relative to $d^{-k}$ is $\prod_t d/(d+2c_t)$. Since names are new whenever a word overwrites, a past emission at $s<t$ counts exactly when all bits from $s$ through $t-1$ kept. Thus $\mathbb E c_t<1$ under independent fair bits. The last bit is independent of this whole cost. At least one fourth of prior mass overwrites last and has $\sum_t c_t\le2k$. Call these masks good. Their relative likelihood is at least $\exp(-4k/d)$ by $\log(1+x)\le x$, including at every earlier prefix. No prefix relative likelihood exceeds one. Thus relative charges $d_t$ at each prefix remove at most $\exp(4k/d)d_t$ **prior** mass of good masks even if earlier removals changed the denominator.

After the last overwrite the name is fresh. For any earlier $i$, immediately after another $i$ the probability of repeating $i$ is $3/(d+2)>1/d$ if $i$ keeps. If $i$ writes, its name has never emitted $i$, so this probability is at most $1/d$. Therefore distinct good masks require distinct predictive laws. This gives
$$
                   N_{\rm peak}\ \ge\ (1/4-e^4\epsilon)2^k.           \tag{220}
$$
Even before the last word, for $t<k$ the next probabilities above $1/d$ identify the suffix emitted by the current name, hence its last overwrite position $l$ (or no overwrite). Earlier bits $i<l$ are separated by the same repeat test: the current name has emitted at most $t-l\le d-2$ words, none equal to $i$. If there is a common binary flag effect required to keep, its fair bit halves the first term in (220). The single-word proof does not assert that 384 itself realizes these strings.

NarrowPeak.lean uses $n=k-1$ free bits with the last fixed to overwrite. It proves the exact age and total-cost expectation bounds over all masks, the count of good masks, the relative likelihood floor and its prefix monotonicity, the prefix charging inequality, injectivity from the repeat probabilities, and (220) with those premises. By hand I identify the half-count code with that product, the filter's removal charges with the prefix premise, and the two actual repeat probabilities. This is a list bound, not a lower bound on symbolic encodings such as (206).

**Predictions for the nameless run, before testing.** At 30k rows and rooms 100, 500, 2000, I predict 170, 90, 65 for 384 and 140, 95, 70 for swap. I expect at least 30 of 36 lives to pass at good in the second half on 384 at room 500, with a few bad tables left. The strongest rival is a preference for the single address at birth that keeps the whole population from ever splitting. For K I expect rare, unreachable edges to defeat nearest-neighbour transfer even in 384. For an unknown alphabet I expect fixed per-token simplicity and joint exchangeability to coexist, with no constant probability for simplicity of every finite prefix.


**Wider class, by hand.** Even a terminal list of different predictive laws conditional on paths can be exponential. Take $d=D+1$ words, $D\ge20$, one start, $k=\lfloor D/10\rfloor$ and the first $k$ distinct words in order. Each new word's role is marginally uniform, independently. Use the symmetric Dirichlet with concentration per kind $0<a\le1$ or the seven sets. Let $z_t$ be the address after word $t$. For a future word $i>t$, $\Pr(z_t=i)\le1/(2D)$ by iterating $p'\le p/3+1/(3D)$. For $t\ge s$, $\Pr(z_t=z_{s-1})$ is at most its preceding value divided by three plus $1/(2D)$, counting an own hit with probability at most $1/(2D)$ before division by three. This gives $3^{-(t-s+1)}+3/(4D)$ as an upper bound. Hence $\mathbb E\sum_t c_t\le k/2+3k(k-1)/(8D)<.55k$. The chance of total cost above $2k$ is below .275. The chance any word is its own issuer is at most $k/(2D)$, the chance of reaching $k$ before the last word at most $k/(3D)$ by first hits. These conditions are determined before the last role. With probability at least .2 all hold in the good direction and the last role writes own.

On that event address $k$ is fresh. For $i<k$, consider the repeat probability after one more $i$, minus $1/d$, divided by $3/(d+2)-1/d$. Destination $k$ scores one, all scores are at least $-k/D$ and at most one. Only $k$ and the original issuer of $i$ can score positive. An earlier stay gives a new stay probability at least half and score at least .45. After nonstay, stay is at most a quarter, own cannot help and other can hit either special address with probability at most $2/D$. Thus score is at most .35. For seven sets the repeated role has probability $11/14$, the other two $3/28$ each. Therefore each terminal predictive class fixes $k-1$ stay bits on the good event, so its good prior mass is at most $(2/3)^{k-1}$. The prefix argument of (220) gives
$$
      N_{\rm peak}\ge(.2-e^{.4}\epsilon)(3/2)^{k-1}.                  \tag{221}
$$
This assumes removal of paths and pooling of equal conditional laws. It does not cover a redecomposition into other basis laws. Nor is it a numerical result about 13 names.

### Anonymous indices and the 402 return

In v15 with $u$ unseen names and $b$ used anonymous indices, the unresolved injection is uniform. Score the word first. For a newly mentioned name, bind it to each index with mass $1/u$ or to none with mass $(u-b)/u$. Permute counts, both axes of links and current address together. Expand an untouched other address once with its multiplicity. Conditional symmetry proves these steps by induction. For $s$ named tokens so far and $t$ fields, a path-only list is bounded above by
$\sum_{j=0}^t\binom tj(s+1)^{t-j}\mathrm{Bell}_{j,\le K-s-1}$,
by choosing the positions occupied by anonymous addresses and partitioning them. This ignores table consistency. The actual implementation keeps role histories. The actor averages unresolved identities in the two fields without replacement inside the heaviest aggregate. This choice and the hard cap are shortcuts. A different aggregate can win from the heaviest individual. The cached approximate policy fit follows v13.

Jobs 51971 and 52019 checked 1,920 quantities each against the uncut v13 sums on fixed strings, three priors, including forecasts and landing statistics. Worst discrepancy $1.21\,10^{-14}$. First two fresh fields reduced 170 to 18, five distinct fields 380,120 to 22,359. Jobs 51972–51977 used the seven sets and .001 budget, seeds 1–3 with 12 lives each. Losses are summed oracle action gaps. Peak before cutting at the three caps was 2,333 / 15,042 / 60,095. Binding and branching together can increase the peak. My 95 mean prediction for 384 at room 100 and 10k missed.

|body|room|10k mean|30k mean|30k median|30k worst|
|---|---:|---:|---:|---:|---:|
|384|100|114.8|251.6|61.1|1487|
|384|500|72.8|125.8|47.4|678|
|384|2000|49.1|62.3|44.7|480|
|swap|100|87.5|196.5|40.6|1533|
|swap|500|52.6|96.8|39.6|1317|
|swap|2000|41.8|62.9|37.5|820|

**v16.** At each field, after scoring, all removed mass goes to one new reading with a blank table and word counts at start. The common flag fit continues. There are up to cap plus one readings. This is an exact adaptive mixture on histories with a survival test. Conditioning only on age generally does not give the unconstrained suffix posterior because the test selects its members.

Track mass $p_t$ with likelihood $\ell_t$, mixture forecast $z_t$, posterior share $w_t=p_t\ell_t/z_t$. On survival use $d_t=w_t,e_t=1$. On removal let $d_t\ge w_t$ be the pool and $e_t$ the share of a compatible fresh event, so $p_{t+1}=d_te_t$. Then
$$
 \sum_t\log_2(\ell_t/z_t)=-\log_2 p_0+\log_2 p_T
       -\sum_t\log_2 e_t-\sum_t\log_2(d_t/w_t).                       \tag{222}
$$
RebirthBill.step and course prove the step and upper bound in natural logs. When the tracked reading is removed, the pool pays for the transfer. There is no extra positive log inverse share fee. Every new segment pays its own prior and relearning costs, including all subsequent losses. A switch unrelated to the tracked share may instead need to pay for the pool. A comparator must be representable from the new start with positive prior, including mid-row starts. A finite full-support table can be relabelled accordingly. No bound here limits the number of segments or protects masses below floating-point range.

For anonymous rebirth keep an unseen pool per reading starting at its own birth. Jobs 52027–52032 with one CPU, 36 lives per setting, 30k, seven sets and zero budget gave the following.

|body|room|mean|median|worst|
|---|---:|---:|---:|---:|
|384|10|1050|623|7937|
|384|100|156|64|654|
|384|500|86.6|48|591|
|swap|10|523|52|5372|
|swap|100|86|44|1468|
|swap|500|44.5|40|84|

At room 100, of 808,450 births through row 29,900 on 384, 637,053 / 7,094 / 498 had a descendant after 2 / 20 / 200 fields. For swap it was 340,970 / 4,140 / 261 of 419,469. Final winners born after the first row were 8 and 12 of 36. Only .062% survived 100 rows on either body. This counts births equally. It cannot identify the useful births. No clear gain over v16.


### A latent upper bound for selection and why I withdraw the nearest rule

Transport each v16 reading to start by exchanging its current address and start in the complete table and word parameters. Keep token identities fixed. For the fresh prior $B$, write $f_i=d\mu_i/dB$ for the transported posterior of reading $i$. This exists since every table has positive mass and all word posteriors have densities. For common future inputs or a common adaptive actor and exact continuation, future rows are a channel of the same latent variable. For current weights $w$, proposed weights $v$ and fresh mass $\gamma>0$ with $\sum w=1=\gamma+\sum v$, let $\mu=\sum w_i\mu_i,\ \nu=\sum v_i\mu_i+\gamma B$. Then
$$
 D_2(P_\mu\Vert P_\nu)\le D_2(\mu\Vert\nu)
 \le\log_2\left(1+{(w-v)'K(w-v)-\gamma^2\over\gamma}\right),
 \quad K_{ij}=\int f_i f_j\,dB .                                      \tag{223}
$$
Here $D_2$ means KL in bits. Apply data processing, use Jensen to bound KL by log one plus chi squared, and lower bound the denominator by $\gamma B$. RebirthBill.density_bill proves the finite density inequality with natural logarithms. The integral and channel are by hand. With symmetric Dirichlet prior $\alpha$ each address contributes a factor
$\mathrm{Beta}(\alpha+n_i+n_j)\mathrm{Beta}(\alpha)/[\mathrm{Beta}(\alpha+n_i)\mathrm{Beta}(\alpha+n_j)]$.
Each token contributes the finite sum $\sum_c P_i(c)P_j(c)/B(c)$ over complete destination columns. The common flags cancel. An anonymous reading averages over all compatible injections. This is a one-compression bound. It does not add across approximate continuations.

**Break on 384.** Two readings from the same start at the same field and now at the same address, with distinct visited destination tables, must disagree on their first path divergence. Thus $K_{ij}=0$. In particular let a pass at H be followed immediately by a replacement already known to map both H and U to U. One reading sends H to H on pass and one sends it to U. Assume identical remaining evidence, both flag entries already known and independent token columns as in v16. From now on under take alone, all forecasts coincide forever. Yet squared distance to the survivor is $K_{ii}+K_{jj}$ versus $K_{ii}-1$ to fresh. Moving a fraction $\eta$ from fresh toward $j$ adds $2\eta+\eta^2(K_{jj}-1)$ to the latter. Thus even partial nearest transfer rejects it. The record does not determine future exposure. If instead H pass occurs again without replacement and emissions differ, the two laws separate. No policy-independent equality can give both prices. The auxiliary v16 instrumentation (52085–87) was abandoned when a check failed. No empirical exclusion frequency is claimed. The support example alone rules out this transfer as a general criterion.

### Predictions before checking the last addresses

For the wrong tables I expect L and U to be pooled. Some late winners should have relearned the three addresses by the end. For the stuck swap subject I expect material stay mass, but less than the near certainty that the comparison may need. For the rare twin I predict tens of 8s per 30k, only one to three occurrences to get a decisive word against a fixed true U law, far longer for a law allowed to adapt its U emissions. For path integration I predict an exact finite sum, but dependence between symbols survives through the common restaurant and q.


### 405–406. A prior without content names

Exchangeability alone does not force the following prior. A partition on destinations can learn a constant, but distinct stays count against a constant. Here each token independently has $R$ possible groups conditional on common $q$, with probability $q(1-q)^{R-1}$. Each distinct source chooses a permanent uniform group. Each group points with equal probability to the input or to a global address. Global draws, including start, use one concentration-one Chinese restaurant partition. They pick each address with weight its previous number of draws, a new address with weight one. A group draws once. A symbol sending many sources to one address arises without a name. Binding to input, the fair pointer coin, concentration, family of group laws and hyperprior are assumptions.

**Unknown alphabet.** The comparison $q=2^{-1/m}$ gives one group per token jointly with probability half. This is inconsistent on extending the alphabet. To keep half for every prefix, those nested events would have to coincide almost surely. Under exchangeability this forces half all simple, half none simple. Instead take one uniform $q$ on $(0,1)$. Summing it out for the $m$ encountered tokens gives
$$
 \Pr((R_k)_k)=\mathrm{Beta}(m+1,1+\sum_k(R_k-1)).                     \tag{224}
$$
All simple costs $\log_2(m+1)$ bits. Additional tokens do not change previous marginals. A new emission alphabet itself still needs an emission law. The run keeps nine observable words.

**Description lengths.** On 384 require nine relevant tokens each to have one group. Pass, 0, 3 and flag 0 bind the input. The four disclosure words point to H,H,L,L and flag 1 to U. The six global draws including start have sizes 2,2,2 with probability $1/720$. For swap require eight simple tokens and flag 1 with three groups, U,H,L separate (probability $2/9$), U binding the input and H,L pointing to their opposites. Seven global draws have sizes 1,3,3 with probability $1/1260$. These sufficient events cost
$$
 9-\log_2(E[q^9]/720),\qquad
 11-\log_2(E[q^9(1-q)^2](2/9)/1260).
$$
At fixed $q=2^{-1/12}$ this is 19.24 and 32.53 bits. With (224) the expectations are $1/10,1/660$, giving 21.81 and 32.84. Let $A_n=(1+2/(n+1)+2/((n+1)(n+2)))/7$. A v13 seven-set witness with two copies each of H,L,U costs $-\log_2(A_6^4 A_4 A_2^4)=19.61$. For swap use one unresolved name and four resolved names. One stay and four other roles on flag 1 give the factor $24(1/720+2/5040)/7$ times $(2/11)^4$ for opposite addresses. With the remaining factors $A_5^3 A_4 A_1^4$ this costs 32.81. None includes word learning or prices an act.

**Isolated transfer check, fixed q only.** Suppose the other certified global draws give predictive frequencies $G\sim\mathrm{Dir}(2,2,2,1)$ for U,H,L,fresh. Two distinct pass stays U,L have likelihood $D_r=1/(2r)+(1-1/r)(1+G_U)(1+G_L)/4$ given $R=r,G$. Write $b=(r-1)/r^2,\ c=b(r-2)$. Their joint likelihood with failure to stay at H is
$$
 F_r=\tfrac b4[(1-G_H)+G_U(1+G_L)+G_L(1+G_U)]
       +\tfrac c8(1+G_U)(1+G_L)(1-G_H).
$$
The three pairings of equal group indices give the first term, all distinct the second. Average numerator and denominator separately. At fixed q, terms beyond 24 have total mass below $10^{-29}$. Failure probability $E F/E D=.0102257$, with .0045922 each to U,L and .0010413 fresh. This passes the earlier isolated check if fresh is no worse than L. Passing does not itself certify a stay.

**One-pass filter.** For $n$ distinct sources using $g$ groups in a column, put
$$
 F_{ng}(q)=\sum_{r\ge\max(1,g)} q(1-q)^{r-1}
                 {r(r-1)\cdots(r-g+1)\over r^n}.                     \tag{225}
$$
This is the probability of a particular first-appearance partition. A new source gets a new group with probability $F_{n+1,g+1}/F_{ng}$. Remaining mass divides equally among occupied groups. Average under density proportional to $\prod_k F_{n_k g_k}(q)$. Previous joins with the same destination require only their sum because no group-size factor enters. First-appearance pointer bindings are retained. For the two-field control read integrate the product, conditioning on a new versus old flag group, and add the first field's customer if its group made a new global draw.

The beta sum (224) is exact. The C program evaluates the equivalent integral numerically with 32-point Gaussian quadrature after $q=t^4$. Long geometric sums use a midpoint Euler–Maclaurin tail. The checker enumerates group partitions, pointers and addresses using a separate log-odds integral and inverse moments. Job 52091 passed 6,941 checks on 631 strings with 85,723 leaves per prior. Maximum absolute errors in uncut word forecasts and word evidence were below $2.02\,10^{-16}$. Job 52119 repeated the uniform check. Neither checks arbitrary future integration error or the actor.

The earlier fixed-q check (52078) passed. I cancelled 52079–84 when the first run reached 2.1 GB. I suspect the old bottom bin tying arbitrarily tiny readings allowed unbounded growth. Both comparisons below select by actual log mass with first-appearance ties and a separate log scale for the removed mass. One contest each field, up to room plus one after fresh birth. Addresses and bytes per reading are unbounded. The actor uses the heaviest reading, pools unseen addresses into one for its solve, and starts v16's cached regularized worth iteration at zero when structure changes. The cached facts can be stale even if two winners have the same structure and different counts. These shortcuts mean comparison with v16 does not isolate the prior.

**Run.** Jobs 52092–97 and 52098–52103 respectively, automatic queue admission, one CPU each, seeds 1–3 and 12 lives each. Each row covers 36 lives of 30k turns. My predictions above were for fixed q. Before testing common q I predicted worse than the original prediction at 100 and similar at 2000. Swap at 100 missed in both directions. Means are sensitive to individual lives. No pass in the second half coincided here with no H row having a threshold below one. All lives visited H in that half.

|prior|body|room|mean loss|median|worst|bits behind truth, mean|no late H pass|
|---|---|---:|---:|---:|---:|---:|---:|
|uniform|384|100|205.6|87.3|642|714|1|
|uniform|384|500|93.1|44.5|486|362|0|
|uniform|384|2000|81.9|38.4|476|307|0|
|uniform|swap|100|89.7|30.7|1496|382|3|
|uniform|swap|500|44.6|25.8|236|134|3|
|uniform|swap|2000|42.8|22.3|236|125|3|
|fixed|384|100|178.9|53.6|610|634|0|
|fixed|384|500|75.0|38.5|482|280|0|
|fixed|384|2000|34.0|31.3|72|169|0|
|fixed|swap|100|194.7|34.4|1544|938|0|
|fixed|swap|500|31.7|30.0|85|145|0|
|fixed|swap|2000|26.4|22.8|56|126|0|


### 407–408. Which path survived

The audit header is compiled only with -DNAMELESS_AUDIT. Jobs 52113–16 traced 108 lives on 384 and 12 on swap. Jobs 52120–23 added the first divergence, prior use counts and the 8 tally. Loss and bits agree across audits to all printed digits. The 108 action losses match the original run. See [the full tables and pass snapshot](nameless_v1_paths.txt) for all 72 lives at 500 and 2000 and the requested swap life. A field is the word/pass or the flag. Each new reading starts with address zero after a field. Track all descendants whose address history matches U,H,L one-to-one, in order of first arrival. This excludes expanded encodings. At extinction record rank before cutting, including the tie interval, share of the top matching reading, and total matching share. A surviving path can have many group assignments.

At 500 and 2000 the initial exact path left in 25/36 and 19/36 lives. The eventual winners had exact paths from their own births in 25 and 20 lives respectively. Among the 14 lives more than 400 bits behind over the whole course, five winners had in fact recovered that path from a later birth.

I compared the true path's integrated group and word evidence with the **individual** winner's evidence from the same field, excluding common flag scores. This is not a comparison of equally marginalized paths. The columns for words alone compare identically integrated half-count laws. For the true structural probability, enumerate every grouping of addressed edges consistent with the given three-state path, including coincident global and input pointers. Use (225), common q and the restaurant partition mass. The winner's log mass minus its birth log mass accounts for all its own words and links. Among the 72 comparisons the gap jumps from 13.4 to 69.5 bits. All twelve above that jump have some address with both word 3 and unresolved-only reports. Their first path differences were all U/L collisions, five after 8, three after 2 and four after replacement. Ten of those births lost their last exact descendant on the first use of some true source/token edge. That need not be the same edge as the winner's first divergence.

In the second half on 384, L alone accounted for 93.0%, 94.5%, 93.2% of loss at 100, 500, 2000. At true L a positive count of any of 1,2,7,8 witnesses that the winning address also held U. Such rows made up 14.2% and 13.9% of late L visits at 500 and 2000, yet carried 94.1% and 93.4% of late L loss. These are associations on the lived record.

**Stuck at good on swap.** At row 29,974, the last H of seed 1 life 5, the heaviest reading had weight .360028 and cached threshold 1.48525. Its current pass prediction stayed with probability .892634. Averaging over all 101 gave only .714478, or .715313 for the same address after an unchanged flag. New address probability on pass was .036246. Mass with the current pass unvisited was .999999999793. These are fresh facts at that row, not the cached solve or an alternative control calculation.

The first eleven readings hold .999614 of the mass. Each has two addresses. The winning low address emitted 3326 zeros, 382 threes and one 8. It combined U and L after field 3, so there was only one observed pass source. At that one source an input pointer and a constant to the low address act identically. Three of those eleven with .235009 mass used the constant. Even the winner, which bound input, gave .286311 chance to a new group. The original exact path died at the first H replacement, row 49, rank 182–185 of 197 with share .000214. It beats the individual winner by just 6.34 bits at the end.

**The rare twin.** Under the actual 384 laws $P(8\mid U,\mathrm{take})=.3(.7)(.1)=.021$. Compare the exact link against a table differing only in sending 8 to U, with the true word probabilities fixed. A replacement on the 8 row erases the contrast. Until replacement, each following take with 0 gives $\log_2(.9/.7)=.36257$ bits for L, a 3 gives infinite log ratio since U has zero support there. Pass and common flags give zero. Count the word before a replacement. Thus three zeros or one 3 suffice for one bit, even when acts depend on the record. At a constant next take probability $p$, probability of a decisive 3 per 8 is $.97(.1p)/(.02+.107p)$ by summing over intervening pass or zero rows without replacement. This last formula assumes the same price threshold while waiting.

|room|8s over 36 lives|reset immediately|one bit before censoring|mean further rows if so|decisive 3|mean further rows if so|
|---|---:|---:|---:|---:|---:|---:|
|100|1476|41|1132|10.68|727|20.24|
|500|1495|44|1093|12.46|675|23.34|
|2000|1495|40|1104|12.17|678|22.61|

At 500 and 2000 that is 41.53 eights per life, one every 722 rows. The first arrived on average at row 517 and 540, the first decisive 3 in an 8 segment at 1173 and 1362. Every life had at least seven such segments. Local evidence is quick but opportunities are sparse. A learner allowed to pollute U with 3s can still survive. That is a different likelihood ratio, measured with the integrated word scores above. These observations do not attribute the entire loss to cutting the list.

### A path as one entry

The v1 implementation sums joins to existing groups with identical output, but still lists different group introductions. The optional NAMELESS_PATH build sums those too. For a column assign each self-entry to input or its fixed destination, and all nonself entries to their destinations. For bucket sizes $m_b$ and numbers of groups $h_b$, let $g=\sum_b h_b$. Each term is
$$
 F_{ng}(q)2^{-g}\prod_b {m_b\brace h_b}\prod_{b\ne\mathrm{input}} X_b^{h_b}.       \tag{226}
$$
Braces count set partitions. Multiply the column polynomials and one $X$ for start. Replace each monomial with exponents $a$ by $\prod_j(a_j-1)!/(\sum_j a_j)!$ and integrate q to get $Z$. This is the probability of the visited table in first-appearance addressing. An unseen edge has probability $Z(\mathrm{extended})/Z$, with one branch per current address and one new one. No repeated edge draws. The carried quantities suffice as current address, partial table, take counts per address and mass (birth only for bookkeeping). The columns remain coupled by q and the global addresses. Memory for the sparse polynomial can itself grow exponentially.

Job 52179 with -DNAMELESS_PATH on the same checker had worst error $1.32\,10^{-16}$ against the enumeration, peak 877 versus 3,263. This equality concerns uncut word forecasts. Capping and taking the heaviest path instead of the heaviest group reading changes the actor. A hypothetical fresh source in its solve has one additional restaurant draw. The prototype retains unused v1 struct fields for compatibility. The cache is a speed shortcut with full-key equality.

### 409. Predictions before the remaining calculations

I predict the Laplace step alone violates the total variance identity, even with no uncertain state. I expect a logarithmic bill under a regular stationary law but a linear one on a changing sequence against even a fixed best logit. I expect no unique Gaussian prior and a representation cost from the squash on leaky. Which of these dominates in a run is open.

The two path comparisons already submitted were stopped at their original limits. Job 52181 on swap, seed 1 and room 100, gave 58.8 mean loss over 12 lives. Job 52180 on 384 reached only 11 of 12 lives before its three-minute limit. No estimate for the complete set. The exact-path reference is expensive.

### 409. Score audit and lost uncertainty

In belief_bounded_v1.c, word takes all nine mode evidences on the old word scores and normalizes their sum. The observed word selects the mode used in the write. The difference of the two log sums of component weights uses precisely this normalized pre-write probability. The flag uses the earlier counts for the chosen act, then the counts increment. Both fields move memory after scoring. The exporter uses the pre-write word probability, including the independent uniform third of the leaky word, and the common conditional flag probability. I found no score leak. This is a proper prequential code in exact arithmetic, distinct from the marginal likelihood of the proposed Gaussian prior. The belief weights compare eight separately approximated codes.

Limits of the comparison include a flag model supplied separately, token factoring and eight starts. Averaging over birth means gives each R entry marginal variance twice the within-start variance. The buffers require $N\le1024$ in the word step, $D\le16$ and $DN\le16384$ for the symbol step and at most 64 lives. The reported $D=2,N=101$ fits. No uniform finite-precision guarantee follows.

**One word suffices.** Let $X$ be a single binary logit with prior $N(0,v)$, $p(x)=1/(1+\exp(-x))$, $h=p(1-p)$. For $v=4\log 3$, Laplace after one bit has modes $\pm\log 3$, equal reported variance $v/(1+3v/16)$ and equal predictive probabilities. The ratio of expected remaining variance plus variance of the updated means to the old variance is
$$
 (1+3\log 3/4)^{-1}+\log 3/4=0.822911.                               \tag{227}
$$
The law of total variance requires one. Even the variance alone can be too small. Set $v=16\log15$, mode $\log15$ for a one. The Laplace ratio is $(1+15\log15/16)^{-1}<.35$. The exact second moment stays $v$ by symmetry. The absolute conditional mean is at most $E|X|$ because the signed response $2p(X)-1$ has absolute value at most one. The exact variance is thus at least $(1-2/\pi)v>.36v$. GaussianWordBill.mode, missing_variance and narrow check the scalar equation and inequalities in Lean. The identification of the modes, integrals and constants uses ordinary analysis by hand.

**Correction.** For a Gaussian score $z$ with mean $s$, covariance $S$ and cross-covariance $H=\operatorname{Cov}(z,x)$ with the unknowns, take $Z_y=E\,p_y(z)$. Differentiating only in $s$ gives the forward-KL Gaussian projection under the joint Gaussian approximation,
$$
 m_y=m+H^\top\nabla_s\log Z_y,\qquad
 P_y=P+H^\top\nabla_s^2\log Z_y\,H.                                  \tag{228}
$$
This follows by conditioning linearly on the scores and matching the first two tilted moments. It conserves both by summation over y. Equivalently, with the conditional mean and centered covariance of the standardized Gaussian score weighted by $p_y$, use linear regression back into the old joint Gaussian. Positive cubature with exact first and second moments, as in v2, preserves these *average* identities for its discrete law. It need not give the exact conditional Gaussian integrals. In particular a word may legitimately increase variance in a marginal.

Two other failures exist independently. For two identical zero-centered Gaussian inputs with variance $v>0$ the actual two squashed coordinates remain identical. Their covariance is $\operatorname{Var}(g(X))>v(Eg'(X))^2$ by integration by parts and strict Cauchy–Schwarz. First-order off-diagonals understate variance of the sum and overstate variance of the difference. For joint Gaussian preactivations the missing covariance equals the integral over the input covariance from 0 to $C_{ij}$ of $E[g'(X_i)g'(X_j)]-Eg'(X_i)Eg'(X_j)$, by differentiating the bivariate density. This is a deterministic two-dimensional correction.

For the product alone let A and m be independent standard normals and reuse A. After $u=Am$, Gaussian projection gives $A,u$ unit variances and zero covariance. It predicts $E(Au)^2=1$ instead of $E[A^4m^2]=3$ (here the square is inside the expectation). Every joint centered third moment of $(A,u)$ vanishes, so even retaining those is insufficient. The missing quantity here is $\operatorname{Cov}(A^2,u^2)=2$. For this example conditioning the moments on A through the second use restores the answer. A Gaussian product's first two moments being exact on one step does not make its reuse exact. None of these examples identifies a cause for 23 bits per thousand in one run.

### 409. Exact bill for one Laplace word

All logs here are natural. For a fixed affine score model write $A$ for old precision, $m$ for old mean, $n$ for the mode after the observed word, $\ell$ for its negative log likelihood, $H=\nabla^2\ell(n)$ and $B=A+H$. The mode solves $A(m-n)=\nabla\ell(n)$. Write $W$ for the sum of **unnormalized** Laplace evidences on this row, each calculated at its own mode. For any fixed comparator $\theta$ the normalized code pays exactly
$$
 \begin{aligned}
 -\log \hat p_y-\ell(\theta)
 &=\tfrac12(\|m-\theta\|_A^2-\|n-\theta\|_B^2)
   +\tfrac12\log(\det B/\det A)+\log W\\
 &\quad+\tfrac12\|n-\theta\|_H^2-D_{\rm KL}(p_n\Vert p_\theta).
 \end{aligned}                                                       \tag{229}
$$
Expand the squares and use the log partition's Bregman identity. The first two terms telescope. The last line is a curvature error, with either sign. GaussianWordBill.step and course check the scalar algebra and summation. All analytic bounds below are by hand for exact modes. Numerical stopping error is not included.

For bounded features in k dimensions, $A_t\succeq ct I$ and $E\|n_t-\theta\|^3=O(t^{-3/2})$ suffice for an upper bound $(k/2)\log T+O(1)$. Indeed the last line is cubic by bounded third derivatives. If $d_y=\nabla\log p_y(m)$ and $J$ is the common softmax Hessian at m, the log of the raw evidence differs from $\log p_y(m)$ by
$\tfrac12(d_y^\top A^{-1}d_y-\operatorname{tr}(A^{-1}J))+O(\|A^{-1}\|^2)$.
The first-order terms average to zero since $\sum p_y d_yd_y^\top=J$. Hence $\log W=O(t^{-2})$. No blanket assertion that the moment premise holds under feedback.

**Scalar stationary theorem without a coverage or bounded-iterate premise.** For a single fixed binary logit with finite true $\theta$, any finite initial mean and positive precision, and observations with conditional probability $t=p(\theta)$, the expected cumulative excess in (229) is at most
$$
                          \tfrac12\log T + O_{\theta,A_0,m_0}(1).     \tag{230}
$$
The following details matter because the precision could otherwise grow very slowly.

* Put $p=p(m)$ and $\Delta=n-m=(y-p(n))/A$. Then $|\Delta|\le1/A$, $B=A+h(n)$, and $|(\log h)'|\le1$. Until A reaches any given finite threshold the mean remains in a deterministic compact interval. A step crossing zero ends within $1/A_0$ of zero. On an outward step $|\Delta|\le 2h(n)/A$, which sums to at most a constant times $\log(A/A_0)$ since $h\le1/4$. Thus $h(n)$ has a positive lower bound until the threshold and this initial time has a deterministic finite bound.
* For $A\ge1$ write $s_y=y-p$. The mode expansion is $\Delta=s_y/A+O(h(m)/A^2)$. The log raw evidence minus $\log p_y(m)$ is $(s_y^2-h(m))/(2A)+O(h(m)/A^2)$ uniformly. Indeed the likelihood curvature throughout the step is at most $e h(m)$, and the log determinant expands with the same remainder. Exponentiate and use $E_{p}s_y^2=h(m)$ and $E_p s_y^4\le h(m)$. Thus $|\log W|\le C h(n)/A^2$, summable by comparing with $1/A-1/B$. This bound is pathwise.
* Write $d=m-\theta$, $V=\cosh d-1$, $F=V^{3/2}$. The algebra
$$
 h(m)V-\sinh(d)(p-t)=-V\big[(p-t)^2+t(1-t)\big]
$$
uses $V=(p-t)^2/(2h(m)t(1-t))$. Consequently
$h(m)F-F'(d)(p-t)=-F[h(m)/2+3((p-t)^2+t(1-t))/2]$,
strictly negative off target. GaussianWordBill.drift and cubic check these identities after substitution.
* Taylor-expand $BF(d+\Delta)-AF(d)$ conditionally. Its mean is that last drift plus absolute error bounded by $C[(F+\sqrt V)/A+1/A^2]$. To see this, use $E\Delta=(t-p)/A+O(h(m)/A^2)$, $|F'|\le C(V+F)$, and $\sup_{|u|\le1/A}|F''(d+u)|\le C(\sqrt V+F+1/A)$ from the hyperbolic formulas. Replacing $h(n)$ by $h(m)$ costs at most $Ch(m)/A$ times F. Where $|d|>1$ absorb the error into the negative drift for large enough A. Where $|d|\le1$, use $\sqrt V/A\le\eta F+C_\eta A^{-3/2}$ with $\eta$ smaller than the drift constant. Here $h(n)$ is bounded below, so the remaining error is at most $C_\theta h(n) A^{-3/2}$. Its sum is bounded by the integral in precision. Nonnegativity of the terminal potential now gives $\sum E F(d)<\infty$.
* $F(d)$ dominates $|d|^3$ up to a constant. Since the following old mean is this row's mode, the cumulative expected absolute curvature error is bounded. Drop the nonpositive terminal comparator square and use $A_T\le A_0+T/4$ to conclude (230).

**Why the stationary condition matters.** There are deterministic records with linear excess even versus $\theta=\log3$. Begin with $A_0=1,m_0=0$. For N labels choose 1 when the preceding mode is nonpositive, 0 otherwise. This defines a fixed mathematical string. The modes stay in $[-1,1]$, precision grows linearly, and the mode tends to zero since the inward steps have divergent total size and vanishing overshoot. Then append ones until the mode reaches $\theta$. Before crossing, each increment is at least $1/(4A)$, so at most $3N+O(1)$ more rows suffice by the harmonic sum. The final overshoot is $O(1/N)$. In the first part the last line of (229) tends to $\theta^2/8-\log\cosh(\theta/2)=.00702758\ldots>0$. In the second part it is nonnegative between zero and $\theta$ because h decreases there. Any initial negative modes approach zero and still have positive error by continuity. Thus the sum grows linearly. The normalizer is summable, and the final square negligible. Exact Bayes with a positive smooth density near this comparator pays at most logarithmic excess by integrating a radius $1/T$ interval. This counterexample needs neither recurrence nor hidden feedback.


### 409. Prior and representation price

No prior is forced by saying only that keep, replace, swap and fade must all be cheap. A smooth density charges infinite bits for *exact* specified real matrices. For finite resolution, state the metric and what needs to be cheap. For example, among entrywise iid Gaussians around a free center M, require worst-case density on all $D\times D$ contractions with the Euclidean operator norm. At least one of $\pm I$ has squared Frobenius distance at least $D+\|M\|_F^2$. Zero attains worst distance D on the entire class. Minimizing $D^2\log s+D/(2s^2)$ gives $s^2=1/D$. Even in the scalar case centering at one pays two additional nats at the sign swap relative to identity at spread one. Identity centering expresses a persistence preference. The minimax calculation applies only to this stated density criterion. Cheaper structured mass, nonzero shifts, the distribution of visited inputs and which swaps matter all change the problem.

The range B in $m'=B g((Am+c)/B)$ becomes a scale prior by the substitution $m\mapsto m/B,\ c\mapsto c/B,\ R\mapsto BR$. It does not enlarge the represented function class. An exactly leaky one-coordinate logit requires m affine in the true scalar z on infinitely many reached values with an accumulation point. Even pass followed by no replacement would then make a bounded analytic composition of two squashes agree with a nonconstant affine contraction on that set, impossible by analytic continuation on the real line. This argument is for one coordinate. It does not exclude another encoding in higher dimension.

There is nevertheless a quantitative approximation. Store $m\simeq\epsilon z$ with linear coefficient .92 at the word or pass, shifts $.55\epsilon(u-1)$ on take, coefficient one at flag 0, exact zero at flag 1, and the two nonzero readout slopes $\pm2/\epsilon$ repeated across the nuisance words. Since $|g(x)|\le|x|$, all reached m are $O(\epsilon)$, and each squash contributes $O(\epsilon^3)$ error. The contraction sums these uniformly, so logit error is $O(\epsilon^2)$ and conditional KL $O(\epsilon^4)$ by bounded softmax curvature. For fixed dimension the construction embeds by setting unused coordinates and interactions to zero. Perturb all weights by at most $c\epsilon^3$. The two-step map stays uniformly contracting for sufficiently small $\epsilon$ and the same rates hold. A fixed full-support nonsingular Gaussian prior on the parameters charges at most $O(\epsilon^{-2}+k\log(1/\epsilon))$ nats for this neighborhood. By Jensen and prior dominance, expected exact-mixture excess on leaky is therefore $O(T^{1/3}+k\log T)$ taking $\epsilon=T^{-1/6}$ as a comparison only. This includes the ordinary logarithmic flag charge. It is neither a lower bound nor an upper bound for the projected filter. Scale, representation, and projection error can all contribute to late misses.

### 410. What the point write buys

**Predictions.** I expect the half-log coefficient with regular fixed features, a linear counterexample when the memory is hidden, and no way to infer literal non-use of a map from its final covariance. I expect the proposed finite split into narrower Gaussians to be impossible without a prior change. I expect a finite price only for nonsingular symbol transitions, with no unique direction under rotational symmetry.

For a fixed affine readout with k weights, bounded features, softmax observations at true finite $\theta$, let $m,P,A=P^{-1}$ be the old moments and precision. A word y gives mean change $d_y$, covariance $P_y$ and probability $q_y$ in the matched-point rule. Let $s_y=\nabla\log p_y(m)$, $H=\sum p_y(m)s_y s_y^\top$, $e=\theta-m$. The whitened points are bounded and antithetic, with mean zero and covariance I. Use the exact square root on the score support, ignoring numerical jitter. The crucial identities are
$$
 \sum q_y d_y=0,\qquad \sum q_y P_y=P-D,\qquad
 D=\sum q_y d_y d_y^\top.                                           \tag{231}
$$
The first proof below is conditional on regularity. A second proof removes the premises for a particular k-dimensional design. I have no unconditional theorem for the specific 256-point array in v2 on arbitrary fixed designs.

**Regular case, by hand.** Assume $cI/t\preceq P_t\preceq CI/t$ and $E\|e_t\|^3=O(t^{-3/2})$. Then expected cumulative excess is at most $(k/2)\log T+O(1)$ nats. This allows predictable features. Work at row t and put $u=1/t$. Taylor expansion on the points gives uniformly in y
$$
 \log q_y=\log p_y(m)+\tfrac12(s_y^\top P s_y-\operatorname{tr}PH)+O(u^2),
 \qquad d_y=P s_y+O(u^2),\qquad P_y=P+O(u^2).
$$
Indeed odd point moments vanish, softmax derivatives divided by the corresponding probability are bounded, and both the score displacement and the regression of weights on standardized scores have norm $O(\sqrt u)$. For the regression bound use that the explained covariance is at most P. Put $J_y=P_y^{-1}-A$. The inverse expansion gives $J_y=O(1)$ and by (231)
$\sum q_y J_y=A D A+O(u)=H+O(u)$.
Under the true row law this becomes $H+O(u+\|e\|)$ by Lipschitz continuity. Individual increments need not equal H, even to leading order.

Write $V(m,A)=\tfrac12(\log\det A-e^\top A e)$. Its change at y is
$$
 \tfrac12\operatorname{tr}(P J_y)+s_y^\top e
 -\tfrac12 e^\top J_y e-\tfrac12 s_y^\top P s_y+O(u\|e\|+u^2).
$$
Taylor-expand $\log p_y(\theta)-\log q_y$. Its conditional mean differs from the mean change in V by at most $C(\|e\|^3+u\|e\|+u\|e\|^2+u^2)$. These are summable in expectation. Telescope and drop the last negative square. The log determinant gives the coefficient. The proof needs no equality of fourth moments. Neither accuracy of m nor shrinkage at rate $1/t$ follows just from (231).

**A fixed k-dimensional case without a calibration premise.** Consider k independent scalar logistic intercepts with positive finite initial variances, a predictable index at each visit, true finite logits and the two standardized points $-1,1$ in each observed contrast. Then expected excess is at most $\tfrac12\sum_j E\log(1+N_j)+O(1)$ for counts $N_j$, hence at most $(k/2)\log(1+T/k)+O(1)$. Here is a proof by hand. All estimates are per visited coordinate. Skipped turns leave its quantities unchanged.

Let $v=1/A$. Reweight the points $m\pm\sqrt v$ by their likelihoods. Exactly $v_y=v-d_y^2>0$ and
$J_y=(d_y/v)^2/(1-d_y^2/v)$ (HiddenEven.two_points). Thus A increases. On any compact variance range $[v_*,v_0]$ away from zero, $d_y/\sqrt v$ is the signed hyperbolic tangent of half the log likelihood ratio of the two points. At least one outcome has absolute log ratio at least $\sqrt v$ because the two log ratios differ by $2\sqrt v$. Each outcome has conditional probability at least $\min(t,1-t)>0$, where $t$ denotes the true success probability. Hence time in visits to any fixed large precision has an exponential tail, by bounding waiting times for a finite number of such increments. The overshoot of A is bounded there since the absolute log ratios are at most $2\sqrt v$. Also $\sum d_y^2\le v_0$, so mean displacement through n visits is at most $\sqrt{nv_0}$. This controls all initial costs and the expected initial hyperbolic potential at entry. The bounds remain valid at a stopped index by using the same conditional inequalities up to stopping.

For large A, uniformly in m,
$d_y=s_y/A+O(A^{-2}),\ J_y=s_y^2+O(A^{-1})$.
Thus $E[J_y\mid m,A]=b+O(A^{-1})$ with $b=(p-t)^2+t(1-t)$, bounded below by a positive constant. Increments are bounded. Consequently $E\sum A^{-3/2}<\infty$ after entry, by comparing with the conditional expected decrease of $A^{-1/2}$. Repeat (230)'s Taylor estimate for $AF$ with this precision drift. The leading drift is now
$$
 bF-\tfrac32\sqrt V\,\sinh(m-\theta)(p-t)
       =-F(b/2+3h(m)/2).
$$
The same error $O((F+\sqrt V)/A+1/A^2)$ is absorbed up to a summable $O(A^{-3/2})$. This gives $E\sum|m-\theta|^3<\infty$. Apply the preceding log density calculation with $u=1/A$ and use Young's inequality for $u|e|,u|e|^2$. Finally $A_{\rm end}\le A_0+C N_j$. This is a point-matched theorem for this design, not a reduction of every cloud to two points.

### 410. The silent symbol

Let static weights be X, memory M, $U=A(X)M+c(X)$, $Y=g(U)$. A Gaussian on $(X,M)$ has $M\mid X$ Gaussian with affine mean and fixed residual R. Before squashing, the true conditional mean of U includes the centered quadratic term in X from multiplying A by that affine mean. Its conditional covariance is $A(X)RA(X)^\top$. Even perfect Gaussian moment matching replaces the former by affine regression and the latter by a common residual including the unexplained squared error of the regression. It drops the dependence of both higher moments and the residual on X. A symbol alone conserves the marginal distribution of Gaussian X under exact joint moment projection. Thus it cannot spend static weight variance by itself. It can erase evidence or distort the uncertainty of subsequent predictions. The reuse example following (228) shows the latter.

**Linear loss even with perfect word tilts.** One scalar $A\sim N(0,1)$ persists throughout life. Each report returns the content to the same known positive c. Between reports one forced token twice applies $m\mapsto g(Am)$ with g odd, increasing and bounded. The binary report has logit m. This is one continuing body with a recurrent observation cycle. No learning state restarts. The true report logit $g(A g(Ac))$ is nonconstant and even, so covariance with A vanishes. The first projected memory is centered by symmetry. At the second Gaussian product the cross covariance is $E[A]\operatorname{Cov}(m,A)+E[m]\operatorname{Var}A=0$, and the code's slope scaling preserves zero. Exact joint moment projection of the true even function also gives zero. Gaussian independence then makes every report update of A zero. The forecast q repeats. With $p(A)$ the true report probability, expected shortfall to exact Bayes on n reports is
$$
 n E\,D_{\rm KL}(p(A)\Vert q)-I(A;\text{reports})
 \ \ge\ n E\,D_{\rm KL}(p(A)\Vert q)-\log(n+1).                      \tag{232}
$$
Indeed the success count suffices, and the first coefficient is strictly positive. The finite symmetric-prior cancellation, evenness, centered product algebra and induction that neither weight moment moves are in HiddenEven.lean. Gaussian independence, the continuous integral by reflection and the information comparison are by hand.

**Dormancy.** For a fixed content value u, the affine image before g has covariance $L_u P_{oo} L_u^\top$ with $L_u$ applying the map and shift block to $(u,1)$. This describes what is uncertain there. It cannot certify literal non-use. A map followed by a known erasure before any informative read leaves its weight covariance unchanged. In (232) it is used twice per report yet its covariance never changes. Even a never-queried address may be determined by others. For genuine linear observations with information matrix $X^\top W X$ and prior $P_0$, the equality $v^\top(P_0-P)v=0$ holds exactly when $W^{1/2}X P_0v=0$ by whitening. Outside this special case, (231) gives an alternative fact. On the current row $v^\top Dv=0$ iff every positive-probability word leaves that functional's mean unchanged. A sum of such matrices along lived rows records this kind of exposure. Under the learner's own law, $P_0-P_t$ differs from the sum by a martingale. This describes sensitivity of the mean. In (232) even this test misses dependence through the square.

**Cost.** A word updates the covariance by a signed matrix in the span of the W score cross-covariances. A symbol changes the D memory rows and columns only, hence rank at most $2D$, but the new cross-covariances can reach every weight. A list of exact low-rank changes to a sparse birth matrix costs $O(Nr)$ for accumulated rank r until dense. For unrestricted learned cross-block updates the rank can reach N. An exact conditional-independence completion given shared coordinates S preserves all $(S,\mathrm{block})$ marginals and is PSD, with storage $O(N|S|+\sum_b |b|^2)$. It only preserves their parts of (231) in general. Between-block conditional covariances need not vanish after even a single word.

For given mean changes, the unique common posterior covariance preserving full (231) is $C=P-D\succeq0$, with $\operatorname{rank}D\le W-1$. This is an exact average constraint, not exact per-word uncertainty. Requiring all posterior covariances block diagonal fails if C has an off-block entry. For $a_yI+U_yU_y^\top$ with r positive slots per outcome, full balance with the same means is possible exactly when $\operatorname{rank}(C-\lambda_{\min}(C)I)\le Wr$ for W positive-probability outcomes. Necessity follows by summing ranks, since if $Wr<N$ the average background must equal the minimum eigenvalue. Sufficiency follows by distributing excess eigenpairs among outcomes with their coefficients divided by outcome probability. Even one nonzero paid direction in D from an isotropic prior can need $\lceil(N-1)/W\rceil$ such positive slots. This bound is for that covariance family only.


### 410. Splitting and an information account

**Finite split.** Along any standardized direction, equality of a Gaussian to a finite positive mixture would give
$$
             1=\sum_i w_i\exp(\mu_i t+(\sigma_i^2-1)t^2/2)
$$
for every real t by moment generating functions. A wider term, or one of equal variance with nonzero mean, diverges on at least one tail. Narrower terms vanish there. Thus all positive mass is on identical Gaussians. An exact split into narrower Gaussians needs continuous mixing (for example adding independent Gaussian location and residual), or keep non-Gaussian conditionals such as two truncated halves.

A different question with a coefficient is to freeze K component report probabilities $q_i$ with positive weights and update only their odds. In (232) their limiting expected shortfall per report is
$E\min_i D_{\rm KL}(p(A)\Vert q_i)$. The log sum differs from the best cumulative code by at most the largest negative log initial weight. Conditional frequencies converge and the advantage of knowing A over full Bayes is sublinear. For optimally chosen frozen probabilities the coefficient is $\Theta(K^{-2})$. The report probabilities lie in a compact subinterval of $(0,1)$ so equally spaced centers suffice by Taylor's theorem. On some interior interval of length L their density is bounded below by a positive b for the erf link. Pinsker and the minimum integrated squared error of a uniform interval give at least $bL^3/(6K^2)$ nats by summing the cubed cell lengths. This says nothing of a positive linear coefficient for adaptive components. In this scalar experiment the count and report total alone are exact sufficient statistics. There is no coefficient depending just on K for the proposed exact finite Gaussian split because the split does not exist.

**One symbol, one information identity.** Under the currently assumed Gaussian let P be the true joint pushforward of $(X,Y)$ and G its exact matched Gaussian. Assume nonsingular densities and finite entropies for now. Because $P_X=G_X$ and Gaussian cross-entropies use only first and second moments,
$$
 I_P(X;Y)-I_G(X;Y)
  =D(P_{XY}\Vert G_{XY})-D(P_Y\Vert G_Y)
  = E_{P_Y}D(P_{X\mid Y}\Vert G_{X\mid Y})\ge0 .                     \tag{233}
$$
For invertible A almost surely and an invertible coordinatewise squash, take $R_*$ to be the residual covariance from linear regression of Y on X. The joint term alone equals
$$
 \tfrac12\log\frac{\det R_*}{\det R}
    - E\log|\det A(X)|-E\log|\det g'(U)|.                            \tag{234}
$$
Use conditional entropy under change of variables. For a rectangular map with full output rank use $E\log\det(A R A^\top)$ in place of $\log\det R+2E\log|\det A|$. The Y term requires the entropy of the pushed marginal. The assumed Gaussian determines these integrals. They need not be cheap, and (233) does not hold with arbitrary approximate moments after the squash. A true non-Gaussian input is not determined by moments. For example let $M=A$ with symmetric A of variance one, either fair signs or mass half on zero and a quarter on each of $\pm\sqrt2$. Both give the same input moments but the square carries zero bits or one bit. With continuous A and deterministic square the lost information is infinite even if only one bit can ever follow.

This is no direct lifetime log-loss budget. For a common course and exact intervening kernels, total variation on joint prefixes is at most the sum of the local joint TV changes averaged over the approximate prefixes by triangle inequality and contraction. Each such change is bounded by the square root of half (234). This also needs the corresponding word errors if words are approximated. Neither a sum of the MI differences nor the values on a single path provide a bound like the probability of dropping the truth. Different future exposure can make the same loss free or costly.

**One finite repair in the accounting.** Preserve the Gaussian marginal of X by keeping the exact conditionals on a split S of X. Project just $Y\mid X$ onto a linear conditional Gaussian in each cell. With residual matrices $R_s$, the reduction in optimal conditional log loss is
$$
             \tfrac12(\log\det R_*-\sum_s p_s\log\det R_s).            \tag{235}
$$
Fit the least-squares regressions and evaluate cross entropy. If the truncated law of X is also Gaussianized in each cell, the difference between the old joint KL and the average of the cell joint KLs adds
$\tfrac12(\log\det\operatorname{Cov}X-\sum_s p_s\log\det\operatorname{Cov}(X\mid s))-H(S)$.
This compares labeled cells, not the KL after forgetting the label.

For a closed example take X standard Gaussian and scalar $Y=X^\top QX$ for symmetric Q. With $S=\operatorname{sign}(v^\top X)$ for unit v, write $c=\sqrt{2/\pi}$. Conditional covariance of X is $I-c^2 vv^\top$. In the positive half the cross-covariance with Y is $c[2Qv-(v^\top Qv)v]$ by independent orthogonal decomposition and $E|Z|^3=2c$. The negative half reverses its sign. Since the conditional mean of Y is unchanged, the reduction of squared residual is
$$
 c^2\left(4\|(I-vv^\top)Qv\|^2+\frac{(v^\top Qv)^2}{1-c^2}\right).
$$
For the scalar square this leaves $2-2/(\pi-2)\simeq .2481$ instead of 2. Use squared residuals here because the law is singular. For $Q=I$ every direction ties. This is local accounting under the stated split family, not a unique direction forced by the objective or a guarantee on future pay.

### 412. Exact paths and Gaussian moments

**Prediction.** A longer Gaussian window still misses the sign. Exact conditioning can settle it. I expected a local logarithmic bill for a moving off-center Gaussian. For the scalar link it holds globally.

On a specified memory path each step says $W_o(m,1)=g^{-1}(m')$. With Gaussian map priors and reports depending only on these memories and independent readout, Gaussian conditioning on the independent constraints is exact. Dependent inputs have fixed outputs. Independent ones branch continuously with density transformed by g. Store at most $D+1$ independent source and image pairs per token, $O(SD^2)$ numbers for S tokens given the prior. Arbitrary dense priors within maps can themselves cost $O(SD^4)$. The distribution of paths and the readout posterior need not be Gaussian.

In (232) count the window including the present content. Every three consecutive contents include $m_1=g(Ac)$ after the first use, fixing A. With two, $(m_2,c)$ reveals only $|A|$ and needs two point Gaussians per such key. With one, after reset and one success the density is proportional to $\phi(A)p(A)$. Its ratio to the standard normal tends on both tails to $p(\infty)/E p>1$. In any finite Gaussian mixture with bounded ratio, unit variance terms must be centered, narrower terms vanish in the ratio at infinity and wider ones are excluded. So this one-key conditional is no finite Gaussian mixture. The keys before reset are continuous. Joint Gaussian regression with any window still gives zero weight update on the even report by (232).

Frozen representatives of K equal intervals of the probability range of length L pay at most $n L^2/[K^2 p_{\min}(1-p_{\max})]$ against full Bayes in prior expectation. Couple each value to its representative, apply the binary chi-square upper bound to conditional KL and marginalize. For exactness through n reports matching moments of p through degree n suffices and is necessary by considering runs of successes. Gaussian quadrature needs only $\lfloor n/2\rfloor+1$ nodes. Fewer fail on $\prod_i(p-p_i)^2$. This is a representation bound for a finite record. Two counts suffice over the whole life. Moving A after conditioning on an exact $m_1$ revises that path.

**Centered Gaussian with full nonlinear credit.** Let $q(v)=E p(\sqrt v Z)$ for standard normal Z. This increases strictly in v. On success the exact matched variance is
$$
 v_+=v+\operatorname{Cov}(A^2,p(A))/q(v)>v.                          \tag{236}
$$
Subtract $p(\sqrt v)$ inside the covariance for the sign. Thus $d(t,q(v))+t\,d(t,q(v_+))$ is bounded away from zero for fixed true interior probability t, where d is binary KL. Both forecasts cannot equal t. Use continuity on compact intervals and the first term alone near zero and infinity. This lower bounds expected loss on each disjoint pair against the truth. MovingCells.lean proves strict increase, tilted variance increase and the pair obstruction for finite standardized squared nodes with positive weights. The continuous law, uniform separation and results below are by hand.

### 412. Moving a free Gaussian through the exact report

Let $g(x)=\operatorname{erf}(\sqrt\pi x/2)$, $c>0$, $p(x)=\sigma(g(xg(cx)))$. Fix a true magnitude $0<r<\infty$, $t=p(r)$. Reports are conditionally iid. Tilt by the **exact** likelihood of the whole report then replace the Gaussian on the weight by the tilted law's moment Gaussian. From any nonzero mean and positive variance, expected excess over the truth in nats satisfies
$$
                  E L_n\le \tfrac12\log n+O_{r,c,m_0,v_0}(1).          \tag{237}
$$
No assumption of staying near r. The constant is not claimed uniform at zero or infinity. Prior-averaged excess is sublinear by bounded per-report losses and dominated convergence.

An odds mixture pays at most any component's cost minus log its birth share. Splitting at zero and matching the halves gives mirror images with identical forecasts. These free Gaussians cross the cell boundary immediately, and have changed the prior. Persistent truncation and the first-order product are different updates.

**Motion.** Reflect once to make $m>0$. Every tilt keeps that sign by pairing x and $-x$. Write $R=m^2+v$, $q=q(m,v)=E_{N(m,v)}p$, primes for m derivatives, $a_1=1/q,\ a_0=-1/(1-q)$. Differentiating the Gaussian density twice gives, for $s_y=a_y q'$,
$$
 \Delta m=v s_y,\quad v_+=vD_y,\quad D_y=1+v(a_y q''-s_y^2),\quad
 \Delta R=B\Delta m,\qquad B=2m+v q''/q'.                            \tag{238}
$$
Here $q'>0$ by pairing. Both likelihoods are bounded above and below by positive constants, so $D_y$ is bounded above and away from zero by comparing variances as minima of mean squared errors.

**Geometry.** The continuous curves $dR/dm=B$ are strictly convex. With density proportional on $x>0$ to $p'(x)e^{-x^2/(2v)}\sinh(mx/v)$ put $u=E[x\coth(mx/v)]$. Then $B=m+u$ by differentiating the paired integral, and
$$
                       v/m\le u\le m+v/m .                         \tag{239}
$$
The lower bound is pointwise. For the upper compare to $p'(x)=x$, which attains equality, since $p'(x)/x$ decreases. Indeed for $b=xg(cx)$, $b'/x=g(cx)/x+cg'(cx)$ decreases, as do $g'(b)$ and $\sigma'(g(b))$.

To evaluate the directional derivative of B along $(1,u-m)$, rescale x and m by the **fixed** current standard deviation, so variance at evaluation is one and p has the correspondingly rescaled argument. Denote rescaled m by a, put $T=x\coth(ax)$, $u=ET$, $V=\operatorname{Var}(T)$, $J=T^2-x^2$. Differentiating the density and T gives
$$
 DB=1+(1-a(u-a))(V-EJ)+(u-a)\operatorname{Cov}(T,x^2)/2.            \tag{240}
$$
If $u\ge a$, the coefficient of $V-EJ$ is between zero and $a^2$ by (239), $J<1/a^2$, and the covariance is nonnegative. Thus $DB>0$.

For $u<a$ we need $\operatorname{Var} f\le 3 E(f')^2$ for smooth f of polynomial growth here. Up to a factor of ratio at most $2\cosh^2(1/2)<3$ the density is proportional to
$$
 e^{-x^2/2}\sinh(ax)g(c s x)\exp(-\pi b^2/4),\qquad b=sxg(cs x)
$$
where s is the fixed rescaling. The bounded factor is proportional to $\sigma'(g(b))(1+y\operatorname{erf}'(y)/\operatorname{erf}(y))$, $y=\sqrt\pi csx/2$. The displayed density has negative log with second derivative at least one. Indeed $b^2$ is convex since, for $h=y\operatorname{erf}'(y)/\operatorname{erf}(y)$, the sign reduces to $1+(4-2y^2)h+h^2>0$, using
$1/h=\int_0^1 e^{y^2(1-z^2)}dz\ge1+2y^2/3+4y^4/15>2y^2-4$.
On a compact subinterval with density proportional to $e^{-U}$, center f and solve $w'-U'w=f$ with w zero at both ends by integration. Integration by parts gives $E f^2=E[(w')^2+U''w^2]=-E[f'w]$. Cauchy gives constant one. Exhaust the half-line and compare densities using the minimum over constant centers.

Now $a>1$, $d=a-u>0$, $A=1-a^2 EJ>0$, $W=x^2/2-uT$. Rewrite (240) as
$$
 DB=1-(1+ad)EJ+(1+d^2)V-d\operatorname{Cov}(T,W).
$$
Here $1+ad\le a^2$. We have $0<T'<1$ and $W'=(T-u)T'+e$, where
$e=x-TT'=y\,\mathrm{csch}^2(y)(y\coth y-1)/a$ with $y=ax$.
Since $y\coth y-1\le y^2/3$ and $\sinh^2 y\ge y^2(1+y^2/3)$ by power series, $Ee^2\le A/(3a^2)$. The variance inequality bounds the covariance above by $\sqrt{3V}(\sqrt V+\sqrt{Ee^2})$. Minimizing the resulting quadratic in $\sqrt V$ gives
$$
 DB\ge A-\frac{3d^2 Ee^2}{4(1+d^2-\sqrt3 d)}
       \ge A-3Ee^2>0 .                                             \tag{241}
$$
This proves convexity for every $c>0$.

**What convexity buys.** Label a curve by its variance H at $m=1$. The ODE $dv/dm=v q''/q'$ extends smoothly to zero variance on every compact m interval in $(0,\infty)$, with zero solution there. By (239), $-1\le (v/m)'\le0$ along a curve, so there is no finite positive m blowup. Uniqueness and smooth dependence give $H_v>0$, including at $v=0$. By (238) a step in $(m,R)$ lands on the tangent below the curve. Hence H decreases and $v\le (1+H_0)m$ throughout life. On each compact m interval in $(0,\infty)$ we have $H\asymp v$ and
$$
     H-H_+\ge c_1 v^2,\qquad \sum_{\text{visits}} v^{3/2}<\infty .    \tag{242}
$$
Indeed $|\Delta m|\ge c_2 v$ there, and on the relevant compact segments the curvature and $H_v$ have positive minima. At zero variance curvature tends to 2. End means stay bounded away from zero by continuity and positive tilt. Telescope $\sqrt H$ for the second assertion. Its bound is deterministic.

**Expected cost.** Write $z=m-r$, $b=(t-p)p'/[p(1-p)]$ and $F=|z|^3\exp(Lz^2)$ for a sufficiently large L used only in the proof. On bounded m intervals, for small v, Taylor expansion of (238) yields
$$
 E\Delta(F/v)=F'b-Fb'+O(v|z|+v^2).                                \tag{243}
$$
All one-step expectations here condition on the old Gaussian under true t. The expansion uses $E s_y=b+O(v)$, $E s'_y=b'+O(v)$, by bounded derivatives, and $F''=O(|z|)$ locally. The leading term divided by F is $(3/z+2Lz)b-b'$. This tends to $2b'(r)<0$ at r, equals $-b'(0)<0$ at zero and is strictly negative everywhere else for large enough L on any fixed compact by $zb<0$. Absorb $v|z|$ into a small multiple of $|z|^3$ plus $O(v^{3/2})$. Near zero use $v\le C m$ to absorb the entire remainder. Away from zero on compacts, visits with large v are bounded in number by (242).

At infinity, uniformly for $0<v\le C m$, $q\to p(\infty)>t$ and $q'$ is exponentially small in m by splitting the normal at $m/2$. Also $q'\ge c_3(1+m)^{-1/2}\exp(-c_4(m+1)^2)$ by integrating the paired derivative over $[m,m+\min(1,\sqrt v)]$ and using the explicit p. From (239), $-m\le v q''/q'\le v/m$, so $D_y\to1$ uniformly. The exact first two terms in the drift, with Taylor remainder for F only, are
$$
 (F'q'-Fq'')E[a_y/D_y]+F E[s_y^2/D_y]+O(v(q')^2\sup |F''|).
$$
Here $E[a_y/D_y]$ is bounded strictly below zero in sign, $q''\le q'/m$ and the supremum over the tiny step is $O((1+m^2)F)$. Thus drift is at most $-c_5 m F q'$ and for $L>c_4$ this pays at least $1+m^2$ eventually. To choose L without circularity, the sign test in (243) works on the entire half-line for one finite L. Indeed $-b'/b=O(1+m)$ at infinity by the explicit p and $p(\infty)>t$.

Summing by nonnegativity now gives finite expected $\sum |z|^3$ on bounded m and finite expected $\sum (1+m^2)$ on the remaining tail. In particular the expected count outside any fixed small neighborhood of $(r,0)$ is finite by (242). Finally set $U=z^2/(2v)+\tfrac12\log v$. At $(r,0)$ write $I=p'(r)^2/[t(1-t)]$. Locally
$$
 E\Delta U=-d(t,q)+O(|z|^3+v|z|+v^2).
$$
Indeed the first part has drift $zb-z^2 b'/2+v I/2$ to this accuracy. The log contributes $-v I/2$ and $d(t,q)=I z^2/2$ to the same accuracy. The errors sum in expectation by (242) and the cubic bound. Elsewhere the drift and KL are $O(1+m^2)$ by (238), bounded $s_y,s'_y$, $v\le C m$ and bounded variance ratio. Since $1/v_+-1/v=-s'_y/D_y$ is bounded, terminal U is at least $-\tfrac12\log n-O(1)$. This proves (237).

### 412. What the number of signs buys

For d independent scalar weights read separately, one positive orthant plus its complement suffices for an upper bound. Moment match each cell at birth. The orthant gives independent off-center Gaussians, so the mixture pays at most $d\log2$ plus the sum of (237) on those streams. Listing every one-signed cell takes at least $2^d$ cells for a full-support prior, and at known positive magnitudes exact enumeration of the sign posterior needs that many point Gaussians if every sign pattern has positive probability. Factoring independent signs costs only d probabilities. Neither exponential count is a lower bound for forecasting in the separate case.

**All four signs can fail.** Use the same diagonal token twice on two coordinates, giving $u_i=g(A_i g(c A_i))$. A fair shown context reads $S=u_1+u_2$ or, with one extra known token, $S=g(u_1)+g(u_2)$. Word logits are $(0,S,2S)$. Split independent standard Gaussians into all four orthants, moment match, tilt exactly on each report and rematch. After reflecting signs every Gaussian stays exchangeable. Almost surely the true $u_1,u_2$ differ. For a true sum s, the linear test of word probabilities with coefficients $(e^{2s},-2e^s,1)$ has expectation
$$
                  (e^S-e^s)^2/(1+e^S+e^{2S}).
$$
To make both tests tend to zero both sums must concentrate at their true values. No sequence of exchangeable Gaussians does this. Unbounded mean or standard deviation along a subsequence sends both magnitudes to infinity in probability and both u to one. Bounded parameters have a Gaussian limit, possibly singular. A nontrivial line in its support cannot have constant first sum, since every varying coordinate tends to saturation along the line and is strictly below it at finite arguments. A point has equal coordinates and misses the second sum if it matches the first, by strict concavity of g on positive inputs. Thus the sum of tests has a strictly positive infimum even for mixtures, and the mean KL per report is bounded below by a positive constant by bounded coefficients and Pinsker. Exact Bayes pays at most $O(\log n)$ in prior expectation by the two context counts of each word. This obstruction needs exchangeability within every component.
