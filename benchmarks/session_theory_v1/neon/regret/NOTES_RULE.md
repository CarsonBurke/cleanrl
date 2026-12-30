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
