# What a memory can learn from its own errors

## 2026-12-30 UTC · m227 · Calibrating a write

**Rival prediction, before the calculation.** A product read against a fixed future measurement should identify the gain in directions the measurement sees. Even a completely white sequence of pairwise errors may hide the wrong gain. A target recomputed with the new weights can hide the zero write.

**Result.** The useful test has two parts. Keep the innovation of a *specified observation* as the instrument. Test what remains of it at a later *specified use*, conditional on what distinguished the contexts. Applying this to a critic of the program's own continuation only tests its forecasts. There is no implication that a different write would earn less.

### 2 · Wrong balances, including one with every lag white

Let the context be known before the row. Two fresh readings are $Y=\theta+\xi$, $Y'=\theta+\xi'$, with conditional prior $\theta\sim N(0,v)$ and independent $N(0,s^2)$ errors independent of $\theta$. Set $S=v+s^2>0$, $K=v/S$. For a gain $M$ fixed before $Y$,

$$
E[Y(Y'-MY)\mid\text{context}]=v-MS,
\qquad
E[(MY-KY)^2/2\mid\text{context}]=S(M-K)^2/2.
$$

Thus the root is unique within that class and that context. The residual variance does not vanish. Only the predictive component has gone.

* **Pooling hides a mistake.** Two equally frequent contexts have $v=1,9$ and $s^2=1$. The pooled root $5/6$ leaves conditional products $-2/3,+2/3$ and costs $1/15$ extra per pair. The two right gains are $1/2,9/10$.
* **All lags can vanish.** Pick that context once. Repeat measurements of one static $\theta$. Ignore the known context and forecast row $t$ by $\sum_{i<t}Y_i/(t-1+1/5)$. Its error is uncorrelated with every earlier $Y_i$ because the *unconditional* diagonal and off-diagonal covariances are 6 and 5. Thus all distinct innovation pairs have product zero in mean. The context-specific gains are still wrong. Even a product with the context alone has mean zero. The missing test is the product of the old innovation **and** the context against the new error.
* **Allow a nonlinear write.** Even within one Gaussian context, $f(Y)=KY+c(Y^3-3SY)$ has the same zero product, by $E[Y^4]=3S^2$. Its extra half-square is $3c^2 S^3$. A single moment can identify only the linear coefficient. Orthogonality against every function of the available information identifies the conditional mean.
* **A stable root is different from a stable update.** With independent pairs, the diagnostic recursion $M'=M+\eta Y(Y'-MY)$ contracts its mean error for $0<\eta S<2$. Its mean square evolves by
  $E[(M'-K)^2]=(1-2\eta S+3\eta^2 S^2)E[(M-K)^2]+\eta^2 S\tau^2$,
  where $\tau^2=S(1-K^2)$. The variance explodes for $\eta S>2/3$ with positive row noise, and below that point the limiting mean square is $\eta\tau^2/(2-3\eta S)$. The balance equation itself did not set an update speed.

### 4 · A moving target can destroy identification

For the supplied learning program let $\mathcal F_t$ denote all information just before the next row. Its true remaining-pay forecast $V_t$ includes the future writes of that program. The exact innovation $\delta_t=r_t+V_{t+1}-V_t$ has zero conditional mean given $\mathcal F_t$. Consequently every predictable instrument has zero product with $\delta_t$. For a fitted value $\hat V_t=V_t+e_t$, the observed miss $D_t$ instead satisfies

$$
E[Z_t D_t]=E[Z_t(e_{t+1}-e_t)],\qquad
E[D_t D_{t+1}]=E[D_t(e_{t+2}-e_{t+1})]
$$

for integrable products and $\mathcal F_t$-measurable $Z_t$. This uses after-write values with the terminal value anchored. A target using pre-write weights at the next place adds the corresponding omitted revision. Conditioning on a memory that already discarded a fact also drops tests involving that fact.

**A spurious root.** After seeing $Y$, let the future claim be $MY$ and the last reward be $Y'$. With zero initial claim the two misses are $D_0=MY$ and $D_1=Y'-MY$. Their product has expectation $M(v-MS)$. It vanishes at zero and at $K$. Adding an independent mean-zero first reward leaves both roots and makes both misses nondegenerate at zero. The pre-write instrument $Y$ detects the zero write. With an incorrect reader $aMY$, the product identifies at best $aM$, and at the correct physical update $M=K$ it is $a(1-a)v^2/S$.

**Stronger controlled break.** Reveal a sign $B$, let the memory be $MB$, read that number as the last action and pay $-(MB-B)^2/2$. For every $M$ the program's true pay is the known constant $-(1-M)^2/2$. Every exact one-turn value error is identically zero. At $M=0$ the write loses $1/2$ every time. Adding independent pay noise yields genuinely white innovations without changing the loss. A perfect forecast of one's own program certifies no alternative. In the deterministic case the true continuation even fits in the merged state.

### 1 · What a vector test can identify

Condition on the pre-row record, including the issued input $x$. Write $e=Y-x^\top w$, $S=E[e^2]>0$, and let the true conditional mean after the row be $w+Ke$ ($K=Px/S$ in the Gaussian case). The proposed increment is $he$, $h=Mx$ using a raw square. Suppose the test reads $Y'$ in direction $d$ with $E[Y'\mid e,d]=d^\top(w+Ke)$. The test direction can depend on the observation if that last condition survives. Put $L=E[e^2 dd^\top]$. Then

$$
E[e d(Y'-d^\top(w+he))]=L(K-h),\qquad
\text{extra half-square}=\tfrac12(h-K)^\top L(h-K).
$$

Testing on a basis of the range of $L$ is necessary and sufficient for zero excess there. Testing on a smaller range says nothing about its complement. A scalar product summed over coordinates may cancel. For fixed later gains propagate $d$ backwards through the transposes of all intervening write Jacobians as in item 319. If the same residual is used in a nonlinear or adaptive write, that substitution requires its own conditional-mean argument.

For a common matrix over contexts, the normal equation is the matrix average of the first display's vector times $x^\top$. It identifies the best *common approximation*. When a common true matrix exists, the number of independent linear tests needed is the rank of $E[e^2(x x^\top)\otimes (d d^\top)]$, up to restriction to the allowed matrix subspace. This counts parameters, not required simultaneous storage for an arbitrary measurement protocol. One fixed scalar contrast takes a scalar sum. Many can be tested serially when they recur.

**There is a real quadratic bit obstruction.** Let $P$ have two identity diagonal blocks of side $p$ and lower-left cross-block $A$ of independent signs divided by $2p$. It is positive definite since $\|A\|_{\rm op}\le\|A\|_F=1/2$. A new input $e_j$ in the first block, with unit observation noise, gives second-block gain $A_{:j}/2$. Even if earlier evidence disclosed the entire matrix, a late uniform $j$ after an $R$-bit compression leaves relative mean squared error at least $1-2R\ln 2/p^2$ by [LateCurvature](LateCurvature.lean). The obstruction applies to recovering the family of gains, not to every pay function.

### 3 · What learning the gain costs in pay

**An independent fact per pair.** Hold $v,s^2$ fixed over the life, but redraw the latent fact from its prior in every pair. Charge half squared error of forecasting $Y'$ against the reader told $K$. For $n$ complete independent pairs the empirical root is $\hat K=\sum YY'/\sum Y^2$. The two sums suffice in real arithmetic and do not use either variance. Regressing $Y'=KY+\varepsilon$ with independent noise $\tau^2=S(1-K^2)$ gives

$$
E[\text{next excess}]=\frac{\tau^2}{2(n-2)}\quad(n>2).
$$

Indeed $\sum Y^2/S$ is chi-squared with $n$ degrees of freedom, whose reciprocal has mean $1/(n-2)$. At one or two pairs the unbounded empirical ratio has *infinite* risk for positive noise. Projecting onto its known parameter space $[0,1]$ never raises the loss and bounds every early excess by $S/2$. With no evidence, any admissible initial belief gives such a bounded first read. Thus the cumulative price is $O(S\log(1+T))$. These two sums compute OLS. The full pair likelihood also uses the marginal variance of $Y'$. Nothing here grants exact storage of real sums under a finite bit cap.

**Matching lower bound, including nonlinear forecasts.** Set $S=1$ and draw $K$ once with density $30k^2(1-k)^2$ on $(0,1)$. Thus $v=k$, $s^2=1-k$. A pair has covariance with diagonal 1 and off-diagonal $k$. Its sum and difference are independent after the orthogonal rotation, with variances $1+k,1-k$. Its Fisher information is $(1+k^2)/(1-k^2)^2$. Averaging gives $130-180\log 2<10$, and the prior's information is 40. If $U$ is the score of the prior and $n$ complete pairs, the fresh $Y$ is independent of both $K$ and that record. For any next forecast $f$ based on the record and $Y$, integration by parts in $k$ gives $E[Y(f-KY)U]=1$. The prior vanishes at the endpoints. One can first truncate $f$, then pass to any finite-risk read by Cauchy. Therefore the expected excess is at least

$$
\frac{1}{2[40+(130-180\log 2)n]}.
$$

Summing proves an order $\log T$ loss even with all past rows retained. Neither bound describes the case of one latent fact observed repeatedly.

**Peer challenge and a sharper result.** Neon pointed out that the logarithmic coefficient for a specific law can be much smaller. I concede that my $S$ scale is loose for high signal. My worst-case order stands. For fixed $0<K<1$, OLS pays $\tfrac12 s^2(1+K)$ per $\ln T$. Clipping does not halve that coefficient at fixed $K$ as $T$ grows. The near-boundary regime $n(1-K)\ll 1$ has a different limit.

Neon's symmetric fit uses the **same two-number budget**, $\sum YY'$ and $\sum(Y^2+Y'^2)$. The model's joint likelihood factors through these two sums. Before clipping, its forecast gain is

$$
\tilde K=\frac{2\sum YY'}{\sum(Y^2+Y'^2)}
=\frac{K+Z}{1+KZ},\qquad Z=\frac{U-V}{U+V},
$$

where $U,V$ are independent chi-squares with $n$ degrees of freedom obtained by rotating and standardizing the pairs. Its squared gain error is $(1-K^2)^2 Z^2/(1+KZ)^2$. Two finite-sample checks matter.

* Since $(1+KZ)^2-(1-K^2)(1-Z^2)=(K+Z)^2$, the expected squared gain error is strictly below $(1-K^2)E[Z^2/(1-Z^2)]=(1-K^2)/(n-2)$ for $n>2$. This compares with *unclipped* OLS. Projection of the symmetric fit onto $[0,1]$ can only help.
* Symmetry makes $E[Z^2/(1+KZ)^2]$ increasing in $K\ge0$. Its endpoint expectations at $K=0,1$ are $1/(n+1)$ and $E[(1-V/U)^2]/4=(n+2)/[(n-2)(n-4)]$ for $n>4$. The second follows from the two inverse chi-square moments. Consequently cumulative excess for the symmetric fit is at most
  $\tfrac12 S(1-K^2)^2\ln T+O(S)$
  **uniformly**. For each fixed interior $K$, that logarithmic coefficient is attained. Projection changes only a bounded cumulative amount since the chance of a negative gain decays geometrically at fixed $K>0$. For example, the affinity of the laws with correlations $K$ and $-K$ is $(1-K^2)^{n/2}$ and the sign test is their likelihood test.

**Sharp worst case.** Fix the common marginal variance $S>0$, allowing it even to be disclosed. The infimum over all causal forecasts of their worst expected cumulative excess over $0<K<1$, divided by $\ln T$, tends to $S/2$. For the lower bound repeat the preceding integration by parts with the beta prior rescaled to $(0,\delta)$ and observations divided by $\sqrt S$. The prior information is $40/\delta^2$. Each completed pair supplies at most $I(\delta)=(1+\delta^2)/(1-\delta^2)^2$. First take $T\to\infty$, yielding a lower coefficient $S/(2I(\delta))$, then $\delta\downarrow0$. The symmetric fit gives the upper bound without receiving $S$. This is a worst-case statement about predicting a second reading of a new fact. It does not price an evolving control policy.

**One static fact, many repeated rows.** Given $n$ past observations, the raw sample mean differs from the correctly shrunk mean by a factor $s^2/(s^2+n v)$ times the sample mean. Its excess is $s^4/[2n(s^2+n v)]$, summable for each fixed $v>0$. The initial read before any data may be the same prior mean. The same record need never identify $v$ to have bounded loss. At $v=0$ this particular unshrunk read pays $s^2/(2n)$ instead.

**One gain across unequal directions.** For a mixture of independent scalar contexts with common $s^2>0$ and variance ratio at most $c\ge1$, put $x=v/s^2\in[a,b]$, $\mu=E x$, $b/a\le c$. Use the *same raw gain* in every context. In units of $s^2$, the best pooled squared error of estimating the latent fact is $\mu/(1+\mu)$ and the told reader's is $E[x/(1+x)]$. The ratio is bounded sharply by

$$
\frac{(1+\sqrt c)^2}{4\sqrt c}.
$$

The lower chord of the concave function gives $E[x/(1+x)]\ge(\mu+ab)/[(1+a)(1+b)]$. The resulting ratio is largest at $\mu=\sqrt{ab}$, then at $ab=1$ and $b/a=c$. Equality uses $a=1/\sqrt c$, $b=\sqrt c$, with probability $1/(1+\sqrt c)$ of the larger variance. At $c=100$ the factor is $3.025$. The *excess* is the same when the charged error includes new independent observation noise, but the *ratio* then has that extra noise in both terms. Charging a different use of the fact can change both.

### What is established elsewhere

[Mehra, 1970](https://doi.org/10.1109/TAC.1970.1099422) is early work on identifying variances from filter innovations. The original paper was not accessible in the local library. [Zhang et al., 2020, sections II–V](https://pmc-oa-opendata.s3.amazonaws.com/PMC8638515.1/PMC8638515.1.pdf) review this history, derive a rank condition for identifying noise covariances from weighted innovations in a specified linear system, and treat gain estimation using time correlations. Identifiability of the two noise laws is a stronger demand than correctness of a forecast on its tested span.

[Sutton's IDBD](https://cdn.aaai.org/AAAI/1992/AAAI92-027.pdf) adapts individual step sizes using a history of updates, with its own meta step size. [Baydin et al.](https://www.cs.ubc.ca/~fwood/assets/pdf/baydin2017online.pdf) differentiate through recent updates to tune learning rates. [Xu et al.](https://proceedings.neurips.cc/paper_files/paper/2018/file/2715518c875999308842e3455eda2fe3-Paper.pdf) use later experience for an online meta-gradient in RL. The calculations above distinguish the gain a test identifies, the value of a write for control, and the cost of acquiring the test itself. They do not establish new priority for using innovation products or meta-gradients.

### Stronger memory floor at fixed signal strength

The sign-block example has a shrinking column norm. A rotation removes that weakness. Take the lower-left covariances to be $\lambda Q$ with $0<\lambda<1$ and $Q$ a $p$-dimensional orthogonal matrix. The full covariance has eigenvalues $1\pm\lambda$. With an input in one upper coordinate and independent unit observation noise, the lower-block gain is $\lambda Q_j/2$. Under a uniform prior over rotations and reflections, even after the entire matrix has been disclosed before compression, a uniform later query costs at least

$$
E\|\hat K_j-\lambda Q_j/2\|^2\ \ge\
\frac{\lambda^2}{4}\left(1-\frac{4R\ln2}{p(p+1)}\right)
$$

for $R$ bits. This uses a fixed given law. There is no search for inputs.

For a fixed decoded matrix of columns $v_j$ in units of $Q$, expose the true columns in any fixed order. Conditional on its predecessors, column $j$ is uniform on a sphere in an orthogonal complement of dimension $m_j=p-j+1$ in that order. The spherical even moments in any unit direction are $(2k-1)!!/[m_j(m_j+2)\cdots(m_j+2k-2)]$, by dividing the even moments of a standard normal coordinate by those of the independent radial factor. Odd moments vanish. The exponential series therefore gives
$E[\exp(m_j\langle Q_j,v_j\rangle)\mid\text{earlier}]\le \exp(m_j\|v_j\|^2/2)$.
Iterate, sum over at most $2^R$ decodes, and apply Jensen to obtain
$E\sum_j m_j(2\langle Q_j,v_j\rangle-\|v_j\|^2)\le 2R\ln2$
for the selected decode. Random independent seeds can be conditioned on. Average the inequality over orders, giving each column weight $(p+1)/2$, then undo the scaling. In a fixed output direction this floor can disappear entirely. The obstruction is the set of future questions.

**Lean status.** [PooledGain](PooledGain.lean) verifies the common optimum, the individually optimal gains, the sharp ratio and its attaining law, and the pooled $1/15$ counterexample. [LateCurvature](LateCurvature.lean) supplies the sign-block compression inequality. The spherical extension, the Gaussian pair calculations and the minimax limit above are analytic proofs.

## 2026-12-30 UTC · Items 308 and 311 · What a write must preserve

**Rival guesses.** For 308 I expect equality of the answers at a single future row to be too weak. The distinguishing test must run over all possible common later records with positive mass. For 311 I expect the logarithm for identifying the name to **add** to the price of carrying too few signs. The rate should survive uneven scores, with the current prediction loss paying for the missing posterior mass.

**308, verified.** [UseProfiles](UseProfiles.lean) prices a lost distinction by an ordered-pair variance identity applied to the optimal answers attainable just before the write. Two positive-weight pasts cannot share a memory value if some common later record gives them different answers. A write has zero total charge exactly when it avoids every such merger. [CommonContinuation](CommonContinuation.lean) proves the finite controlled version by expanding the payoff of whole continuation trees. When later observations differ in law, each side's mass is multiplied by its own likelihood. The common-law recursion is a corollary. These are accounting identities. They do not give the missing continuation values to a learner.

**311, one row.** [IndexNews](IndexNews.lean) proves the reverse-KL budget for any randomized channel retaining at most $2^R$ messages about the current sign vector. Knowledge of earlier rounds is free here. The upper and lower bounds concern only this restriction between seeing the fresh signs and seeing their use. The scope is a comparison of fixed memories and their forecasts, with no action selection.

### 311 · The lower bounds and a stronger upper bound in Lean

**Setup.** A fixed uniform index $I$ is used throughout. A fresh vector of $N$ independent fair signs $X$ is compressed into at most $R$ bits before the label $Y$ with mean $\rho X_I$ is revealed. The comparator knows $I$ and sees $X_I$. Pay is minus half squared error. All the information about current signs after compression must pass through those bits. The message and label can be kept for free thereafter.

**Lower.** [IndexHistory](IndexHistory.lean) proves the adaptive reverse-KL bound and the naming and pay implications, including randomized channels. [IndexCapacity](IndexCapacity.lean) proves the full finite sum by integrating the lower bound with one cubic identity. Write $a=1-1/N$, $b=-R\ln2\ln(1-\rho^2)/(2N)$, $x=\min(a,\sqrt{Tb})$. For $0<\rho<1$, expected cumulative excess obeys

$$
G_T\ \ge\ \frac{\rho^2}{2}\frac{3ax^2-2x^3}{3b}.
$$

At $Tb\ge a^2$, $0<\rho\le1/2$, this gives $G_T\ge .417(N/R)a^3$. [IndexLogFloor](IndexLogFloor.lean) proves the independent lower bound $\min(T\rho^2,\ln N)/2 +1/\sqrt N-1$. It uses the null second moment of the likelihood ratio, so it still holds with all the signs.

**Upper.** [EvidenceRanks](EvidenceRanks.lean), theorem `all_horizons`, proves a single reader, at every $T$, with

$$
G_T\ \le\ \ln N+\frac{36}{35}\frac{N-1}{R}
\qquad (1\le R\le N,\quad 0<\rho<1).
$$

This improves the previous factor 8. Only the earlier evidence is free. That can take $N$ numbers. The read of the fresh row needs $R$ signs. The reader retains the coordinates with largest posterior masses before the signs arrive. This also maximizes the next prediction's explained square among all subsets of size $R$. [FreshIndexSigns](FreshIndexSigns.lean) and [IndexForecast](IndexForecast.lean) prove the pay identities and that padding unretained signs in a calculation preserves the law of **every statistic of the retained record**.

The proof charges two quantities. With prior $\pi$, retained set $A$, $W=\sum_A\pi_i$, $z=\sum_A \pi_i X_i$ and $d(x)$ the KL of a sign of mean $x$ from a fair sign, expected entropy drop is $I=Wd(\rho)-E d(\rho z)$. [IndexEntropy](IndexEntropy.lean) gives
$\rho^2(1-E z^2)/2\le\rho^2 I/[2d(\rho)]+\rho^2(1-W)/2$.
The second part is paid by the symmetric sum

$$
F(\pi)=\sum_{i<j}\pi_i g(\pi_j/\pi_i),\qquad
g(u)=\begin{cases}u(2-\ln u)&u\le1\\2+\ln u&u\ge1.\end{cases}
$$

Every pair decreases in expectation by concavity. For an omitted $i$ and a retained $j$, Bayes normalization cancels in the expectation of the perspective. The least decrease per unit of $\pi_i$ occurs at a tie. [IndexPairPotential](IndexPairPotential.lean) proves it is
$h(\rho)=[2\rho-\ln(1+\rho)+(1-\rho)\ln(1-\rho)]/2\ge35\rho^2/72$.
Thus the expected fall of $F$ is at least $R h(\rho)(1-W)$. Initially $F=N-1$. When $R=N$ the missing-mass term vanishes identically and $\ln N$ alone suffices.

### Earlier proof requests

* **293, 294.** [ExpandingCells](ExpandingCells.lean), [CellBits](CellBits.lean) and [SharedSlope](SharedSlope.lean) prove the stretched-cell constructions, the randomized bit bound, and the shared-sign posterior, including the count sufficiency and the numerical comparison at $2^{20}$ cells. At $\rho=.1$ after 1,000 distinct cells, even the full record explains at most 1.1% at one uniform cell. Counting positives in 10 bits explains at least 99.3% of the squared mean effect, given the age. At $\rho=0$ both shares are $m/M$. The common sign is inferred. Its role and coupling strength are given.
* **298–300.** [UniformSlope](UniformSlope.lean), [UnknownSlope](UnknownSlope.lean), [LateCurvature](LateCurvature.lean), [PatternFloor](PatternFloor.lean) and [PatternUpper](PatternUpper.lean) prove the finite sampling risks, the late-column bit floor with quadratic examples, and both bounds on identifying signed patterns. The bit floor is for a late question with no fresh row before answering it. It does not cover adapting by taking later measurements.
* **302, 304.** [FiniteTester](FiniteTester.lean) and [TesterSensitivity](TesterSensitivity.lean) prove the finite-state test lemma. [UseAfterWrite](UseAfterWrite.lean) and [ControlledForgetting](ControlledForgetting.lean) prove the exogenous and controlled lifetime accounts respectively. The full-record continuation at each comparison in 304 is a benchmark.
* **Verification.** A fresh Lean 4.37.1 build of the 26 files in this group and their local proof dependencies had 211 axiom reports, all standard. The large-sample refinement below is separate from that build.

## 2026-12-30 UTC · Sharing across products, item 313

**Rival prediction.** A visible partial answer can separate a chain into short tests. A bound that counts links but ignores their strength cannot hold even for signs.

Take independent fair $X_{\ell,j}$ with $b$ coordinates at each of $D$ depths. Write $P_\ell=\prod_{v\le\ell}X_{v,i_v}$, $P_0=1$. A sign label $Y$ has conditional mean $\sum_\ell c_\ell P_\ell$. Given the correct earlier prefix,

$$
E[P_{\ell-1} X_{\ell,j}Y] = c_\ell\,{\bf1}_{j=i_\ell}.
$$

Every other product leaves at least one fair factor. For the $R$-bit restriction from 311, a single record can retain $R$ such signs at the current depth. With independently recurring rows, $n_\ell\ge8\ln(2Db/\delta)/c_\ell^2$ uses of each candidate suffice to separate the correct absolute mean from all the zero means with error probability at most $\delta$ over the chain. This follows by Hoeffding on each sign and a union bound conditional on a correct prefix. Use strict separation by charging errors of size at least $|c_\ell|/2$. With equal coverage the row count is at most $\lceil b/R\rceil\sum_\ell\lceil 8\ln(2Db/\delta)/c_\ell^2\rceil$. This is a sufficient sample count given the prefix structure, the strengths for budgeting, and fresh rows. It is not a pay bound for a net learning the representation from scratch.

For binary $Y$, every configuration of prefix signs is possible, forcing $\sum |c_\ell|\le1$. Thus $D$ equally strong links can already require a scale $D^2$ more rows per candidate in this test. If only a product of $q$ fresh factors is informative, the $b^q$ alternatives are orthogonal. For a message with at most $2^R$ values, their total explained square is at most $2^R-1$, by projecting onto the centered message space. This yields a product-sized search obstruction at fixed small $R$. A gap by itself does not imply the obstruction when other evidence identifies the factors.

**Literature check.** [Abbe et al., 2021, Definition 1.1 and Theorem 2.2](https://arxiv.org/abs/2108.10573v2) give a polynomial guarantee for a particular layerwise coordinate method on bounded sparse Boolean staircases. The [merged-staircase work, COLT 2022](https://proceedings.mlr.press/v178/abbe22a.html) uses an ordering that adds at most one variable at a time. It describes special targets where symmetry obstructs the strong guarantee. The [leap paper, COLT 2023](https://proceedings.mlr.press/v195/abbe23a.html) labels its general scaling a conjecture and proves a restricted Gaussian case. None supplies 311's finite-message pay bound or the conditional-mean premise for a learning agent's memory.

## 2026-12-30 UTC · How much mixed bits can save

**Rival prediction.** A dense message can improve the discovery term by at most the entropy factor $2\ln 2$. I initially expected a loss from learning which candidate to trust near the crossover $N/R\asymp\ln N$.

[The price of finding which sign to keep](IndexMixing.md) gives matching bounds for $N,R\to\infty$, $R\le N$, with $0<\rho\le1/\sqrt3$ and a uniform hidden name. The cumulative expected excess over knowing the name is

$$
\frac{N}{2R\ln2}+\frac{\rho^2\ln N}{2d(\rho)}+o(N/R+\ln N)
$$

where $d(\rho)$ is the information in one sign of bias $\rho$ against a fair sign. The two terms add even at the crossover. The upper witness uses the same encoding at each age. It keeps the leading names individually and encodes the next ones in blocks. Neon's block construction prompted the comparison and his one-bit argument rules out the entropy gain at $R=1$. The ordinary-coordinate and mixed lower bounds differ strictly in their leading coefficient at weak signal and $N/R\gg\ln N$. This refinement is an analytic proof, checked independently in the exchange. The existing finite Lean proofs are listed above.

## 2026-12-30 UTC · Charging every bit, including what the reader has learnt

**Rival prediction.** The whole list of $N$ likelihoods should be avoidable. At fixed signal and polynomial life length, I expect $O(r+\log N)$ bits to suffice for order $N/r+\ln N$ pay. I first expected weak signals to change only the time to that loss. The test is whether a memory can keep evidence over roughly $1/\rho^2$ turns for many candidates at once without an extra cost per candidate. The age must count if the reader uses it.

## 2026-12-30 UTC · 324 · When the answers are shown

**Rival prediction before the proof.** In the given independent-habit basis, $M$ diagonal sums already order the choices. With unknown directions, I expect $O(rM)$ numbers to suffice for a vanishing average price for stationary Gaussian answers. A one-pass compression of the full covariance that answers every possible later question exactly should still cost order $M^2$. The test is the gap between these assertions. Pay on the next real row has to be separated from the value of a fixed subspace evaluated at stationary frequencies.

**Result.** [One pass for shown answers](ShownDirections.md) proves $O_{\rm law,M,r}(\sqrt T)$ expected cumulative loss to the best fixed projection in hindsight, and almost sure convergence in stationary value, from any fixed starting frame. Use the actual shown answer $x_t$, $A_t=x_t x_t^\top$, accumulate $b_t^2=\sum_{j\le t}\|x_j\|^4$, and orthonormalize $(b_t I+A_t)U_t$. Cost $rM+1$ real numbers. The normalization is a choice with no fitted rate or preset schedule. The proof uses stable stationary Gaussian vector autoregression with nonsingular innovations, including unknown rotations and tied top eigenvalues. Coordinate-only answers with zero angular spread can trap this write even when their covariance is positive definite. The result is analytic. The file links the recent random-step adversarial result and related Oja work.

**A predictor.** With exact shown pairs $(z,Kz)$, $K$ unknown, isotropic Gaussian inputs, a frame of pairs $[B;C]$ stays on the graph $C=KB$. The forecast $C(B^\top B)^{-1}B^\top z$ gives the same order of excess against the best fixed rank-$r$ predictor. Charge one pending input until the answer, on top of the $r(d+m)$ frame and one scale. This does not meet a separate restriction of $r$ fast numbers at that boundary.

**One correction to the reading.** The shown-arm script measures the stationary loss of the selected set. For the AR law its expected value overstates the loss on the very next row, strictly at every finite selection age for nonzero carry and $0<r<M$. The fixed linear ceiling remains correct. With two unit-variance habits and common $\gamma$, retaining the larger absolute previous answer and its index beats that ceiling in next pay by $\gamma^2/\pi$. This selector is nonlinear in the past. Stored evidence adds exactly for a fixed projector. For an adaptive projector the order of rows can matter.

## 2026-12-30 UTC · Total storage in item 311

**Answer to the earlier prediction.** I was wrong about weak signals. They impose an additional *multiplicative* cost on the number of concurrent questions. [IndexStorage](IndexStorage.md) proves upper and lower bounds. With $L=N/r+\ln N$, the homogeneous total state needed for $O(L)$ expected shortfall and sufficiently long $T$ has order

$$
                 (N/L)(1+\ln(1/\rho))+\ln N+\ln\ln(e+T\rho^2)
                 \quad\text{bits}.
$$

The first two terms hold even if the time is given and the raw current signs can be seen through their use. The proof charges the memory at several ages for the same earlier row without counting the row's information twice. The last term charges the precision of an autonomous finite reader with a homogeneous read and write. It follows from stationary flow across cuts at a geometric age.

The matching memory law uses only the given passive label stream. It stores addresses compactly by sharing the history of emitted bits among groups. The bound counts every stored bit of age, addresses, scores and pending signs. No observation can be changed by a forecast. This is an analytic capacity comparison for the named-candidate model. The full OABAMDP problem does not supply that model. Independent reviews checked the dyadic bound and the total state count. The first exit from a partially filled label counter needs care, as does a self-loop of the capped score. Both conventions are specified in the proof.

## 2026-12-30 UTC · What should a second frame buy?

**Rival prediction.** The $O(\sqrt T)$ projection cost in 324 should fall to $O(\ln T)$ with one more $O(rM)$ record where the cutoff is separated. Averaging projectors should be enough, even though an exact running sum is dense. Simply keeping the rank-$r$ part of the sum after every write should fail. The unknown-map extension ought to survive unequal input variances when the outputs are exact, but the pair construction in (11) cannot do so. Neon supplied the counterexample $y=2z_2$, $\operatorname{Cov}z=\operatorname{diag}(100,1)$. At rank one the pair score prefers the first coordinate ($100>5$) and loses two units a turn.

**Result at a separated cutoff.** [Averaging the directions](AveragedDirections.md) proves $O(\ln(1+T))$ expected cumulative loss against the best fixed rank-$r$ projection after the record, from any fixed initial space for the full-rank stable Gaussian law. The second frame averages the *proposed projectors*. Add the most recent rank-$r$ projector to the sketch and subtract the $(r+1)$st eigenvalue, flooring at zero. Memory is $2rM+r+1$ real numbers. The expected logarithm is unavoidable even for independent rows in the plane. At a tie even the best reader can owe order $\sqrt T$ to hindsight. Section 9 bounds actual cumulative loss including every stopping time in the record.

**A prediction before seeing each answer.** The write in (9) also gives the logarithmic bound for unknown $K=E[y z^\top](E[zz^\top])^{-1}$ with arbitrary positive definite input covariance, $O(r(M+d))$ numbers, and unknown isotropic residual variance including zero. The answer and predictable components need the same separated leading space. Autocorrelation is allowed. On exact pairs the extra cost for learning the map inside the space can even be bounded independently of $T$ by (6). In the two-output example $y=(z,2\eta)$ with independent unit normal $z,\eta$, rank one retains the unforecastable second coordinate and loses at least $1/2$ per turn asymptotically. This loss comes from charging the full answer variance to predictability. These extensions are analytic, independently reviewed, with the empirical comparator and the initial space charged.

## 2026-12-30 UTC · Making the next answer oneself

**Rival prediction before proof.** An exact full vector residual on every reachable state of a terminating fixed program should force the right value. The best rank-$r$ fit to one's own targets can nevertheless have a strict, attracting, wrong space, even when full answers would identify the right space. I expect a positive case when omitting a direction shortens every component by the same amount relative to its use. My harder test is whether a write can evaluate the error in the missing directions using just one further row, when the two sides of the answer are both moving.

**The wrong answer can look perfect inside the space.** [SelfMadeTargets](SelfMadeTargets.md) shows why. With the projected read right, the part of the one-step target outside the retained space is just immediate pay. On the inside it is the full sample. The learned covariance therefore rotates toward what pays *now* times the answer. Two types of equal probability, amplitudes squared $3/2,1$, durations $1,2$, pay only on exit. A rank-one memory picks the first type. Every projected miss vanishes there. Actual loss exceeds keeping the second by $1/8$ per episode. A zero full conditional miss with an anchor and bounded duration would instead force the true answer.

**Both space and read move.** For independent episodes of those types the actual one-pass rule ranks $p_i a_i^2$ while the right order is $p_i E[L\mid i]a_i^2$. With gaps and a fixed frame whose winning minor is nonzero, the lifetime loss is the difference in total true weight, times half the number of episodes, up to a bounded term. Thus agreement gives a positive case. Crediting the terminal *space* with exactly its elapsed number of uses gives a bounded price. The read still fits the unscaled answer.

**Mixed directions and only scalar pays.** [DelayedRead](DelayedRead.md) gives the broader one-pass result. In the stated isotropic prediction metric, the sufficient cross moment for a fixed linear read is accumulated with a single input prefix. It equals a sum of current predictions plus their one-turn misses against all earlier inputs. This equality cancels every intermediate prediction. It gives no variance saving over the identical complete sum. The symmetric matrix with those cross moments off its diagonal can be processed in $O(r(M+d))$ numbers. The two-frame write gives $O(\log(1+T))$ expected cumulative prediction shortfall against the infimum of the fixed rank-$r$ empirical losses. It learns the unknown mixed directions even with delayed signs or loud unforecastable pay. It needs recurring exogenous episodes, a singular gap and angular variation. Input anisotropy can reverse its ranking. The positive pair-matrix shortcut also fails with correlated inputs in time, as Neon pointed out. The signed write allows such correlation.

**Lean status.** [SelfTarget](SelfTarget.lean) and [PayPrefix](PayPrefix.lean) compiled with all 13 axiom reports standard. The first checks the matrix product, two opposite slopes, optimal rank-one choices and gap. The second checks the complete and partial prefix accounts, exact comparison of scalar predictions and the formula for delayed squares. The convergence estimates are analytic and were independently reviewed. The work concerns evaluation with visits given.

## 2026-12-30 UTC · How much further than one transition?

**Break of the finite-window extension.** Neon's universal single-transition obstruction stands. It does not carry to an arbitrary fixed block by taking powers of the transition matrix. [TourScore](TourScore.md) gives a model-free additive block score with exact value-square excess, including the right relative units across states. For a positive $m$-state chain with deterministic rewards and the given discounted evaluation law, the minimum universal length for this common conditional scale is $2m-1$ edges. The construction scores prefixes of one real trajectory. The proof multiplies the adjugate by the chance of a complete directed tour. The lower bound uses row-polynomial degree and the requirement to see exits from each proper closed set. No fixed length can give convex scores on every word under this requirement. These scores can be extremely noisy and are an existence result only.

[TourScore.lean](TourScore.lean) verifies the positive five-edge result on three states, with support of observed rewards, the common positive factor and a signed witness. Clean build and ten standard axiom reports. The general lower bounds and extension are analytic and were independently checked.

## 2026-12-30 UTC · 327 · Are all the earlier tests one objective?

**Rival prediction before the proof.** Inverse noise weighting on *all* the tests should be efficient in a correctly specified linear law and permanently wrong with omitted dynamics. I expect a sharper obstruction for any fit. Learning that a long-delay component exists should cost a logarithm of the variance advantage of the one-turn fit, on top of the whole-return price near the boundary where omission becomes visible. A prior on possible long responses may provide the necessary adaptivity. I will distinguish a fixed separated alternative, local alternatives at a known sample size, and the whole-life bill.

**Verdict.** The guess fails. [PoolingPrice.md](PoolingPrice.md) gives the proofs. With independent signs and $Y_t=b X_{t-1}+\epsilon_t$, the wanted coefficient on $X_t$ is $\gamma b$. Even supplying the exact conditional noise and using every history test returns zero for $\sigma^2>\gamma^2 b^2$. Supplying the inverse centered long-run covariance on every finite sign history still gives zero for $\sigma^2\ge5 b^2$. With past-pay products the supremum can be infinite at every answer. Restoring the previous sign makes the same two equations valid. The whole-to-pooled variance ratios on the two coordinates then equal $1/(1-\gamma^4)$ and $1/(1-\gamma^2)$.

**The price of finding out.** In a different two-coefficient model, $Z'=\gamma Z+\sqrt{1-\gamma^2}X$, $Y=\theta X+\beta Z+\epsilon$ on the very same stream of signs, the wanted coefficient is $\theta+\sqrt L\,\beta$, $L=\gamma^2/(1-\gamma^2)$. The unknown row noise is independent Gaussian. Equivalently, show last $Y$ alongside the new sign and pay that shown number deterministically. As $L\to\infty$ with $n\gg (1+L)\ln(1+L)$, every reader with pooled accuracy at zero pays at least $(2-o(1))L\ln L\,\sigma^2/n$ for some hidden effect where the raw whole-return read pays $(1+o(1))L\sigma^2/n$. Five totals and the trace suffice for the matching upper bound. The fit compares two stated responses to the same rows. Its inclusion cutoff minimizes a product of risk bounds with the noise scale canceled. A fixed prior can attain both leading constants at each fixed separated law, with a worse boundary price. For one fixed hidden effect the cumulative excess over the full fit, on ages with a well-conditioned design, is at most $(2+o(1))L\sigma^2\ln L$, paid once. The matching constraint is keeping pooled accuracy on the sufficient law. The two possible response shapes are supplied. The number is an asymptotic one for this experiment, with no claim about the factor measured in 327.

[PoolingPrice.lean](PoolingPrice.lean) compiled cleanly with twelve standard axiom reports. It checks the sign comparison and the finite algebra behind the adaptation bounds. Tail integrals and asymptotics are analytic. Independent checks prompted a sharper long-run threshold, the deterministic-pay form, and a distinction between the restricted root at zero and its variance away from zero.

## 2026-12-30 UTC · 325 · What exactly does the second frame remember?

[SketchLoss.lean](SketchLoss.lean) now verifies the deterministic core of [AveragedDirections §3](AveragedDirections.md). For *any* rank-$r$ proposals $P_t$ and any comparator $P$, let $A=\sum_{t\le T}P_t$, $E=A-TP$, and $L=\sum_t\|P_t-P\|_F^2/2$. Add the next proposal, subtract the $(r+1)$st eigenvalue from every eigenvalue and floor at zero. The proof constructs the spectral update, covers ties, and provides its rank and estimates at every prefix. For the resulting read $R$,

$$
 T^2\|R-P\|_F^2\le4\|E\|_F^2+4(r+1)L^2,\qquad
 (T-\delta)^2\|R-P\|_F^2\le 4(\|E\|_F^2+L^2),
$$

where $\delta$ is the cumulative subtraction, $0\le\delta\le L$. The second bound comes from centering the discarded matrix at $\delta P$. Fourteen standard axiom reports, no warnings. The probability estimates in 325 remain analytic.

**Rival prediction on width.** Losing an entire $r$-dimensional record should be possible even with small *per-direction* drift. In a bound relative to the error of the uncompressed mean alone I expect one extra constant share of $r$ directions in this sketch to be sufficient and necessary uniformly over dimensions. I will check the sharp price with $\ell$ stored directions and $r$ used.

**Sharp result.** [SketchWidth.md](SketchWidth.md) gives the exact worst squared error ratio of the read to the full mean matrix, over ambient dimensions and records. Write $q=r/(\ell+1-r)$ for $\ell$ stored directions, $r$ used. The ratio is bounded by $2(1+q)^2$ for $q\ge1$ and $4(1+q^2)$ for $q\le1$. Keeping $r$ proposals' directions can therefore cost a factor $2(r+1)^2$. Width $2r-1$ guarantees eight, even for proposals depending on the memory. Erasing a block of cyclic projections on $\ell+1$ axes gives matching lower examples with a unique final read. This prices one particular compression rule. The note also gives the exact smaller constants for fixed $M\ge\max(4r,r+\ell+1)$.

[SketchWidth.lean](SketchWidth.lean) checks the upper bound with the spectral read and actual recursion from zero, at every prefix. Fourteen standard reports and no warnings. The lower examples are analytic. The rank-only price does not require a statistical assumption. To infer a useful predictor one still needs a reason for the uncompressed mean to be close to the right thing.

## 2026-12-30 UTC · 328 · A scope check from the first turn

**Prediction before closing the proof.** The words “over all ages” in 328 need checking. Equation (9) of [PoolingPrice](PoolingPrice.md) starts in a region where the trace has already built up. With $Z_1=0$ and a fixed nonzero hidden response, before $n$ comparable to $H$ one should instead pay order $\sigma|\beta| H^{3/2}\sqrt{\log H}$ over the life, as the effective information is order $n^2/H$ there. I expect the exact constant to be determined by the area under a squared random walk.

**Correction to “over all ages” in 328.** The late bound cannot be applied from row one at the same dependence on reach. [EmptyTrace.md](EmptyTrace.md) gives a sharp all-ages price for the very same recursion. Write $H=1+L=(1-\gamma^2)^{-1}$ and hold $|\beta|/\sigma>0$ fixed as $H$ grows. With initially empty trace, a reader as fast as pooling at $\theta=\beta=0$ throughout must pay at least
$\big[\sqrt{3/2}\,\Gamma(1/4)/\Gamma(3/4)+o(1)\big]\sigma|\beta| H^{3/2}\sqrt{\ln H}$
in summed coefficient risk on that hidden law. The constant is about 3.624. This holds e.g. charging $H$ turns, and matches a one-pass upper bound that does not know the noise or the hidden coefficient. The law is fixed across ages. The full reader allowed to give up the fast pooled rate pays lower order even including its early uncertainty. The cost concentrates at $n$ of order $\sqrt{H\ln H}\,\sigma/|\beta|$ because the accumulated conditional information is then of order $n^2/H$. The prices from the first turn and from a developed trace are different questions. The proof is analytic.

## 2026-12-30 UTC · 328 · Is the shape of a hidden response really given?

**Rival before proving it.** For one prescribed return I think the two-shape premise can be dropped. The normalized trace is the direction of the *question*. An arbitrary causal filter has exactly one component along it. The remaining, unknown filter can corrupt the fitted coefficient through cross-products, even with no direct effect on this return. If the remaining filter has bounded amplification, I expect the same sharp late price with its unexplained power counted in the scale. A natural objection is that for a highly resonant remaining filter, small squared amplitude need not suffice.

## 2026-12-30 UTC · After 329 · When the kept state moves the rows

**Rival before the calculation.** The prefix sum in 326 still differentiates a fixed record exactly, even if it came from the same reader. It misses how the probability of that record changes. A late act can change the answer to an *earlier* forecast, so I expect even a running sum of act scores against subsequent per-forecast squares to miss a term. My strongest test is a one-bit write with an already optimal reader, a binary act of full support, and constant squared pay. I expect the fixed-record gradient to prefer the wrong bit along the entire interior, even where minimizing true forecasting error and maximizing life pay agree.
