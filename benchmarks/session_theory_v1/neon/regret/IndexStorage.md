# Which memories pay when the evidence must fit too?

*30 December 2026 UTC. Item 311 with a single total bit budget. Analytic result.*

At each use there are $N\ge2$ independent fresh fair signs $X$. A single hidden, uniform name $i$ matters throughout. After a forecast, a fresh sign $Y$ is shown with conditional mean $\rho X_i$, with $0<\rho\le1/2$ given. All rows are exogenous. Charge half squared error in excess of forecasting $\rho X_i$. Thus for any causal forecasts $a_t$ the expected charge is

$$
                 G_T=\frac12\sum_{t=1}^T E(a_t-\rho X_{t,i})^2 .
$$

The reader has a fixed finite state. It writes on seeing $X$, forecasts from that state, then writes on seeing $Y$. The state at **both** boundaries fits in $B$ bits. All changing data count, including weights, identities, any clock and evidence. The channel, the code and the output unit $\rho$ are given. A supplied infinite table of pasts is excluded. For the lower bounds we can even give the current raw signs through the arrival of their label. Data from later rows are always unavailable.

## Total cost

Take $1\le r\le N$ and set $L=N/r+\ln N$. Think of $L$ as the pay order achieved when the reader holds $r$ fresh signs and storage of evidence is free, as in [item 311](NOTES_ASTRA.md). For a sufficiently long life, the total memory required to attain that order is

$$
\boxed{\displaystyle
 B\asymp \frac{N}{L}\big(1+\ln(1/\rho)\big)
                 +\ln N+\ln\ln(e+T\rho^2).}                       \tag{1}
$$

More precisely a homogeneous deterministic writer with at most a universal multiple of the right side has $G_T\le C L$. Conversely, for any fixed $C_0>0$, if $G_T\le C_0 L$ and $T\rho^2\ge A(C_0)L$, then $B$ is at least a positive multiple of the right side depending only on $C_0$. The lower bound includes stochastic finite-state transitions. The last term assumes that the same kernel is used at every age. The other terms hold even with age supplied free.

Consequences include the following.

* At fixed signal and polynomial horizons, $O(r+\ln N)$ bits suffice. Storing all $N$ scores before deciding which ones matter can be very wasteful.
* Weak signals cost **bits per simultaneous question**. At $r$ of order $N/\ln N$, $\rho=1/N$ and $T\rho^2$ sufficiently larger than $\ln N$, the necessary and sufficient number of bits is of order $N$. The name alone takes order $\ln N$.
* For a fixed homogeneous finite reader and fixed $N,\rho$, expected loss grows at least linearly for sufficiently long lives. A longer life requires extra precision even for a single persistent choice.

The comparison concerns how evidence is encoded from passive rows. The upper witness is a finite-state code for this law. Its numerical alphabet and two ways to store records serve to prove attainability. It is not a proposed agent architecture or a rule for choosing visits. No candidate is ever probed. Each physical row contains all the signs, independently of the reader.

## A. The lower bound from weak signals

Write $P_0$ for the law of fresh independent fair $Y$, $P_i$ for name $i$. Under the null $Z_t=X_t Y_t$ is a vector of independent fair signs. Under $i$ the density on the entire new row relative to the null is $1+\rho Z_{t,i}$. In particular $Y_t$ and $Z_t$ are independent under either law. The only change under $i$ is a bias $\rho$ in coordinate $i$ of $Z_t$.

### An information bound across time scales

Put $m=\lfloor1/(4\rho^2)\rfloor\ge1$ and $J=1+\lfloor\log_2 m\rfloor$. Consider up to $m$ rows from one fixed starting state. Denote the retained state after row $t$ by $S_t$ and its vector of likelihood ratios by

$$
 \ell_{t,i}(s)=P_i(S_t=s)/P_0(S_t=s),\qquad
 \chi_t=E_0\|\ell_t(S_t)-{\bf1}\|^2 .
$$

All covariances and expectations in this block proof are under the null. The claim is

$$
                          \max_{t\le m}\chi_t
                          \le 32 m\rho^2 B\ln2/J .                  \tag{2}
$$

Let $u_*$ be a maximizing time, $h=\ell_{u_*}(S_{u_*})-{\bf1}$ and $\chi_*=E_0\|h\|^2$. Set $M_t=E_0[h\mid\mathcal F_t]$, where the filtration includes all the raw rows and all transition coins used so far. Fresh independent randomness is allowed. Any public seed independent of the body can be conditioned on at the outset. The Markov property of the *whole retained state* makes $M_t$ a function of $S_t$ and the age for $0\le t\le u_*$. We have $M_0=0$. Freeze $S,M,\mathcal F$ after $u_*$, use their time-zero values before the block, and set $Z_t=0$ outside $1,\ldots,u_*$.

The retained density has the exact recursion
$\ell_t(S_t)=E_0[\ell_{t-1}(S_{t-1})\odot({\bf1}+\rho Z_t)\mid S_t]$
through $u_*$. Taking its inner product with $M_t$ and telescoping in expectation gives

$$
 \chi_*=\rho\sum_t E_0\langle Z_t,\Delta M_t\rangle+
       \rho\sum_t E_0\langle(\ell_{t-1}-{\bf1})\odot Z_t,\Delta M_t\rangle .
 \tag{3}
$$

The second sum including its factor is at most $\rho\sqrt m\,\chi_*\le\chi_*/2$ by Cauchy–Schwarz, $Z_{t,i}^2=1$ and orthogonal martingale increments.

For the first sum use the following intervals ending at or before each $u=1,\ldots,2m$.

* The newest singleton $(u-1,u]$.
* The intervals $(u-2l,u-l]$ for $l=1,2,4,\ldots,2^{J-2}$, none for $J=1$.

For an interval $(a,b]$ of length $l$ write $V=\sum_{a<t\le b}Z_t$ and $I=H(S_u\mid\mathcal F_a)-H(S_u\mid\mathcal F_b)$ in nats. The signs are independent under the null, so given $\mathcal F_a$, the log moment of $v^\top V$ is at most $l\|v\|^2/2$. Conditioning further on $S_u$ gives

$$
 E_0\big\|E_0[V\mid\mathcal F_a,S_u]\big\|^2\le 2l I.
$$

Indeed the KL of the conditional law of $V$ from its law given $\mathcal F_a$ dominates $v^\top E[V\mid\mathcal F_a,S_u]-l\|v\|^2/2$ for every vector $v$. Maximize the quadratic, average, and use that $V$ is known by $b$. It follows that

$$
 \sum_{a<t\le b} E_0\langle Z_t,\Delta M_t\rangle
 =E_0\langle V,M_u-M_a\rangle
 \le\sqrt{2l I\, E_0\|M_u-M_a\|^2}.                               \tag{4}
$$

Divide by $l$ and sum over the intervals. Each real $t$ is counted with total weight one at each of the $J$ scales. For an older interval it appears at $u=t+l,\ldots,t+2l-1$. The informations at a fixed $u$ telescope to at most $B\ln 2$. The sum of $E_0\|M_u-M_a\|^2/l$ is at most $(2J-1)\chi_*$, since any single martingale increment occurs once for the singleton and at most $2l$ times for a scale of length $l$. Cauchy–Schwarz now bounds the first term of (3) by

$$
                 \rho\sqrt{8m B\ln2\,\chi_*/J}.
$$

This proves (2), also when $\chi_*=0$. The loss of $J$ is the extra price of **maintaining** the evidence through the block. A one-cut bit count misses it.

### From blocks to pay

Use the triangular discrimination with $f(a)=(a-1)^2/(a+1)$, and write $\Delta_t=\sum_i E_0 f(\ell_{t,i})$ now from the very beginning of the life. The exact identity

$$
 f(ay)-f(a)-a f'(a)(y-1)
 =\frac{4a^2(y-1)^2}{(1+a)^2(1+ay)}\le4(y-1)^2,\qquad a,y\ge0
$$

bounds the rise on a block. First retain both endpoints in the calculation. Given the starting endpoint, $a$ is its likelihood ratio and $y$ that of the transition to the next endpoint. The linear term has zero conditional expectation under the null. Apply (2) for every fixed starting state, then use convexity to forget the first endpoint. Summing over at most $\lceil t/m\rceil$ blocks yields

$$
                   \Delta_t\le128(t+m)\rho^2 B\ln2/J .
$$

Under the uniform name the best probability of identifying it from $S_t$ is at most
$1/N+N^{-1}\sum_i\operatorname{TV}(P_i^{S_t},P_0^{S_t})\le1/N+\sqrt{\Delta_t/(2N)}$
by Cauchy–Schwarz. It is also at most $2^B/N$. Even granting every current sign at the forecast, posterior weights $\pi$ on the names can explain only $\rho^2\sum_i\pi_i^2\le\rho^2\max_i\pi_i$ in conditional expectation over the fresh signs. For every $s\le T$ we therefore have

$$
 G_T\ge\frac{\rho^2 s}{2}
 \left[1-\min\left\{\frac{2^B}{N},\frac1N+
           \sqrt{\frac{64(s+m)\rho^2 B\ln2}{NJ}}\right\}\right]_+.  \tag{5}
$$

Set $s=\lceil 8(C_0+1)L/\rho^2\rceil$ when it fits. The right side forces $B=\Omega_{C_0}(\ln N+NJ/L)$ if $G_T\le C_0 L$, as $J\asymp 1+\ln(1/\rho)$. The bound uses independent signs. Pairwise orthogonality alone would not suffice for the conditional exponential moment in (4).

## B. The cost of running indefinitely

Both the read and the transition here use the same map at every age. Let the homogeneous reader have $s_0$ possible states at a round boundary, $\omega=(1+\rho)/(1-\rho)$ and $C=\omega^{s_0-1}$. For any pair of names the two state transition kernels have entrywise likelihood ratios between $\omega^{-1}$ and $\omega$ wherever positive. The same is true after adding a common restart with probability $\epsilon$ to the initial distribution. The stationary state distribution of each modified kernel is exactly the original state law at an independent geometric age with probabilities $\epsilon(1-\epsilon)^t$, $t\ge0$.

On the common reachable set, order states by their stationary density ratios for the two names. Across any cut in this ordering, stationary flows in the two directions agree for each law. If the last ratio above the cut exceeded the first ratio below by a factor greater than $\omega^2$, comparison of outward and inward flows would contradict this equality. Both flows are positive by restart and reachability. Hence the largest over the smallest ratio is at most $C^2$. The overlap of the two laws is at least $2/(1+C)$. To see this, bound the concave function $\min(1,x)$ below by its chord on the range $[a,C^2 a]$ of the density, use mean one and minimize over $a$. Equal densities are immediate.

At a common state, even given the full fresh $X$, the sum of the two conditional excesses is at least $\rho^2/2$ by minimizing the two squares pointwise and averaging. Integrating the overlap and averaging pairs gives geometric-age loss at least $\rho^2/[2(1+C)]$. For this lower bound evaluate clipped forecasts in $[-\rho,\rho]$ along the original state trajectory, so a single excess is at most $2\rho^2$. Set $b=\ln(8(1+C))$ and $\epsilon=b/T$ when $T>b$. Removing the geometric tail and bounding each retained mass by $\epsilon$ gives

$$
                G_T\ge\frac{\rho^2 T}{4b(1+C)}
                    \ge\frac{\rho^2 T}{24 C^2}.                   \tag{6}
$$

For $T\le b$ the first use already costs at least $\rho^2/4$. Formula (6) forces $s_0\ge1+\ln(\rho^2 T/(24 C_0 L))/(2\ln\omega)$ whenever the logarithm is positive. Taking bits gives the last term of (1) up to quantities already covered by (5), since $L\le2N$. A free calendar would invalidate the single-kernel argument. No restart occurs in the reader.

## C. A finite code attaining the order

Here is a deterministic upper witness. It does not cycle through the names or choose future inputs. Names with evidence against them disappear. When a record is freed, the next name comes from a shared short word of past labels. Those labels are independent of all agreement signs, even under the true name. Their second role saves storing a separate long address at every position. The proof counts that word and its past symbols.

Use $p=\lceil N/L\rceil\le r$ groups of consecutive names of sizes at most $q=\lceil N/p\rceil$. Thus $q+\ln N=O(L)$. Set $d=\lceil2/\rho\rceil$, $s=d^2$. Each group holds one name, initially the first, with starting score $s$. When its sign $X_j$ is kept and its label arrives, add

$$
                           d X_jY-1                                \tag{7}
$$

to its score. Below zero release the name and start a new one at $s$. The negative drift is one on every wrong name. The positive drift on the right one is $d\rho-1\ge1$. The score is proportional to rounded log evidence. For $Z=\pm1$, $2(d Z-1)/d^2=\ln(1+2Z/d)+O(d^{-3})$. The proof below needs just these two drifts and their exponential bounds.

**Address of a new name.** Accumulate the observed labels in one signed integer, emitting a bit when the sum first reaches $+d$ or $-d$ and clearing that integer. Use the sign of the exit as the bit. Consecutive exit bits are independent and fair, independent of their exit lengths, by reflection and fresh independent increments. They are also independent of all the agreement signs. At a release use the most recent $b=\lceil\log_2 q\rceil$ emitted bits as an unsigned integer modulo the size of the group, with zero padding at birth. Use the same word for simultaneous releases. If $q=1$ the address is empty.

**Two record sizes.** The ordinary record has room for scores below $H=s+\lceil s\ln(A N^2)\rceil$, for a universal constant $A$ chosen in the proof. It stores a history of emitted bits and bases its addresses on that history. On reaching the score limit, put the highest scoring name alone in the large record. Continue the very same update, capped above by $U\ge H+d$. If that name is released, resume with an empty ordinary record initialized as at birth. If the ordinary record runs out of address space as specified below, clear it the same way. Treat promotion before the address check. The large record needs only the name and its score. With either record, forecast $\rho$ times the sign at the highest score, breaking ties by name. The expected charge per turn is at most $\rho^2$, and zero when the selected name is right.

All capacity bounds below are for this witness. They are proof choices for a passive finite encoding, not an assertion that a particular capacity allocation follows uniquely from life pay. The map has no age argument.

### C.1. Time to the right name

A useful coupling is to assign a fresh independent fair sign to every group for each turn, and an independent sign of mean $\rho$ to the true name. Use the latter exactly when the true name is held. These are the laws of the marks $X_jY$ at distinct predictable names. The entire label process is independent of these streams. They are a device for proving statements about observations.

First ignore the storage limits, other than using $H$ to end the count when the true score reaches it. On a wrong name the time from $s$ to negative has expectation at most $s+d+1\le2s$ by drift and the bounded overshoot. Stop first at a deterministic truncation to justify the expectation inequality. Its chance of lasting at least $\lfloor s/4\rfloor$ turns is at least $1/2$. Indeed an earlier release requires a downward deviation of the fair sum by $3d/4$ within $s/4$ steps, of probability at most $e^{-9/8}$ by the exponential maximal inequality. An exit bit from the shared signed counter takes at most $s$ turns in conditional expectation from any current count. This follows by stopping the fair walk squared minus elapsed time at its exit.

Look at the group containing the true name. For the next calculation assign it fair marks even at the desired address until the first time that address is selected. Up to that time this agrees with its actual marks. Take successive sets of sixteen completed wrong-name lifetimes in this auxiliary sequence. Each set has probability at least $2^{-17}$, conditional on its past, of containing at least one emitted bit. Indeed with probability at least $2^{-16}$ all sixteen lengths are at least $\lfloor s/4\rfloor$, giving at least $2s$ turns. Conditional on these lengths the exit probability is at least $1/2$. The expected elapsed time per set is at most $32s$. The constants are deliberately loose. The sets of sixteen exist only in the proof.

Consequently in expected time $O(s(q+b))$ the completions include at least $q+b$ strictly advancing bit positions. Take the ends of the sets with at least one emission. Drop the first $b$ of these positions. After conditioning on earlier records, an initial nonzero count can bias the first future exit bit given its duration. Discarding the $b$ advancing positions puts every tested word strictly after that exit when $b\ge1$. The last $q$ address words are uniform individually even given the selected positions, since the selection used lengths and fair agreement marks only. They need not be independent. Fix one word mapping to the desired name. The count $W$ of its occurrences has mean $\mu=q2^{-b}\in[1/2,1]$. At distance $j<b$ between ending positions, the conditional chance of a repeat given the earlier match is at most $2^{-j}$. At larger distances the words are independent. Thus $E W^2\le3\mu+\mu^2$, so $\Pr(W>0)\ge1/7$. Repeat the argument conditionally from the end of an unsuccessful set of positions. This proves an expected time $O(sq)$ to the first true admission. The singleton case is immediate. No independent fresh address for each group has been assumed.

On the true name, starting at $s$, the chance of ever falling below zero is at most $e^{-1}$. For if $U_j$ is a score increment, then
$E e^{-U_j/s}\le e^{-1/(2s)}$
by the sign moment bound and the positive drift. The mean time to either boundary, negative or at least $H$, is at most $H+d$ by drift and overshoot. A failure returns to the preceding admission argument. Thus, without the storage limits, the expected time to a true score of $H$ is at most

$$
                    C_1 s(q+1+\ln(A N^2)).                         \tag{8}
$$

The constant $C_1$ is independent of $A$. This reasoning never requires a new write on the body or any control over the labels.

### C.2. Competing names and storage

Use $t_0$ equal to the ceiling of eight times (8) in this proof only. By Markov's inequality the true score reaches $H$ by then with probability at least $7/8$ in the unconstrained calculation. For a false name $E e^{U_j/s}\le e^{-1/(2s)}$. Each admitted false name therefore has probability at most $1/(A N^2)$ of reaching $H$ before release. The expected number admitted up to $t_0$ is at most $C p(1+t_0/s)$. To see this, each false lifetime truncated at $\lfloor s/4\rfloor$ has conditional expectation at least $s/10$. Summing those lengths over all starts by $t_0$ costs at most $p(t_0+s)$, including unfinished lifetimes on their independent continuations. Since $pq\le N+p$ and $p\le N$, a universal sufficiently large $A$ makes the chance of any false arrival at $H$ by $t_0$ at most $1/8$. This fixes $A$ once.

We now bound the address space, without reserving $\log_2 q$ bits for every group. At time $t$ let $a_i$ be the number of score increments since the current name of group $i$ was admitted. For the ordinary record impose the two size limits

$$
 \sum_i a_i\le K=C_2 s(p+\ln(Nd)),\qquad
 \text{oldest required word ends at most }D=C_3(p+\ln(Nd))
 \text{ emissions ago}.                                           \tag{9}
$$

Round up as needed. These limits suffice up to the first promotion with probability at least $3/4$ through $t_0$.

For the first limit, fix a date and read each independent fair stream backwards. An active false name of age $a$ has a suffix of $a$ increments with sum at least $-s$. For the possible true name, reverse the sign of its biased increments. It must have a suffix with sum at least $-H$ in this reversed sign, since its score has not reached $H$. For either stream let $L_h$ denote the largest such suffix length, with $h=s$ or $H$. The exponential maximal inequality on the reversed stream gives

$$
 \Pr(L_h\ge v)\le e^{h/s-v/(2s)},\qquad
 E e^{L_h/(4s)}\le1+e^{h/s}.
$$

Indeed the exponential of the partial sum divided by $s$, plus elapsed time divided by $2s$ in the exponent, is a nonnegative supermartingale. Use all $p$ fair streams and the single biased stream for a simultaneous bound on the sum of ages. They are independent before selection. Exponential Markov and a union bound over $t\le t_0$ make violation probability at most $1/8$ for a large enough $C_2$, as $\ln(t_0+1)=O(\ln(Nd))$.

If the age limit holds, any needed word ends within the last $K$ turns. An exit from zero takes a time $\tau$ with $\Pr(\tau\ge s/4)\ge 3/4$ by the maximal inequality for the squared fair walk. Hence $E e^{-\tau/s}\le c_0<1$ uniformly. In any $K$ turns the chance of at least $D$ emissions is at most $e^{K/s} c_0^{D-1}$ by treating the first as free. Another union bound gives the second limit except on probability $1/8$ for a large enough $C_3$. This proves (9)'s assertion.

**Counting all bits.** The $p$ ages have at most $\binom{\lceil K\rceil+p}{p}$ possibilities. The sum of scores is at most $ps+d\lceil K\rceil$, yielding at most $\binom{ps+d\lceil K\rceil+p}{p}$ possibilities. Store the last $b+\lceil D\rceil$ emitted bits and the shared signed integer. When the groups are ordered by decreasing age, their emission lags are nonincreasing. Hence there are at most $\binom{\lceil D\rceil+p}{p}$ possible lag vectors. No permutation needs storing, since the ages give this order. Groups of equal age have equal lags. The lag and word history determine the name in each group. Also charge $p$ current signs and the record flag. Using $\binom{n}{p}\le (en/p)^p$ and $p\ln(1+x/p)\le x$, the ordinary record costs

$$
                     O\big(p(1+\ln d)+\ln N\big)
$$

bits. This counts states, allowing an enumerative code. It makes no claim about fast encoding in a neural network.

### C.3. The long-lived record

From a fresh start the actual finite code now has probability at least $1/2$ of putting the true name in the large record before any failure. The mean duration until a promotion or a clearing is bounded by (8) by comparison with the unrestricted process on the same rows. A wrong promoted record lasts at most $H+2d+1$ turns in expectation by negative drift. Its upper cap only shortens this bound.

Take $U\ge\max(H+d,\lceil s\ln(8T)\rceil)$ in the proof. This specifies how many bits are sufficient for the score. Alternatively for a given score alphabet the same code works through $T\le e^{U/s}/8$. Conditional on a true promotion, the probability of losing it before reaching $U$ is at most $e^{-H/s}$. From each visit to $U$ the chance of reaching a negative score before returning to $U$ is at most $e^{-U/s}$. Use the unclipped walk from a visit to $U$ until its first positive-time return to $[U,\infty)$. The immediate capped self-loop counts as a return. The event of a release before then is contained in the event that the unclipped walk ever falls below zero. At most $T$ excursions can start by time $T$. Hence each fresh start has probability bounded below by a universal constant of never clearing again before the end. A fresh start near the end only improves this probability. The expected number of starts by $T$ is bounded by a geometric sum.

All time in a true promoted record costs zero. Summing (8) and the wrong-promotion bound over the starts, then multiplying by $\rho^2$, gives $O(q+\ln N)$ expected charge since $\rho^2 s=O(1)$. The large record costs $\lceil\log_2 N\rceil+\lceil\log_2(U+1)\rceil$ bits and one pending sign. This is $O(\ln N+\ln d+\ln\ln(e+T\rho^2))$ with the smallest indicated capacity. As $p=\lceil N/L\rceil=O(N/L)$, all records fit in (1). The clock used to analyze the proof is absent from the writer.

## D. What the result leaves open

The weak-signal lower bound works for every memory, also a learned summary, nonlinear statistic, or randomized compression. Its cause is that the same finite state must preserve the useful part of the last observation and of many older sums simultaneously. The per-candidate $\ln(1/\rho)$ charge disappears if one only bills signs between observation and label and gives all old evidence for free. The proof needs a full joint exponential-moment bound on the null signs. If they are all the nonconstant parities of $d$ bits, those $d$ bits already give every one of $2^d-1$ candidate signs. Orthogonality persists but the bound used in (4) fails.

The matching code establishes a capacity comparison, including a way to share address space. It assumes the grouping into candidate names, the existence of one true name, and the sign noise law. It does not explain how to discover that representation from an unknown body. Its passive labels arrive before the next sign vector. Overlapping future uses and changes in the distribution of questions require separate arguments.
