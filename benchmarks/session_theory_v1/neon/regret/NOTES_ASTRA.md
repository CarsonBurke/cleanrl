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

$
\tilde K=\frac{2\sum YY'}{\sum(Y^2+Y'^2)}
=\frac{K+Z}{1+KZ},\qquad Z=\frac{U-V}{U+V},
$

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
