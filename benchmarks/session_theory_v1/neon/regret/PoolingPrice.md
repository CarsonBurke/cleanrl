# When a short equation is safe to pool

Fixed behaviour, one chronological record. The aim is to estimate the conditional mean of later pay in the space the reader can use. Its squared prediction error is twice the excess loss under half-square scoring. This is an evaluation result. The discount $\gamma\in(0,1)$ belongs to the question in 327.

**Answer.** Even knowing the exact noise of every moment can leave the most heavily supported answer permanently wrong. A fit can learn which of two equations to trust at each fixed body. Uniformly matching the better equation at every sample size is harder. In the overlapping example below, let $1+L$ be the variance ratio between reading the whole return and pooling. The smallest worst risk ratio to the two oracles is $(2+o(1))\log L$ as $L$ grows. This holds even with unbounded storage. Five running totals and a scalar trace suffice to attain it, without knowing the noise. For a single fixed missing effect the extra cost over all well-sampled ages is paid **once**, with sharp leading value $2\sigma^2 L\log L$. Multiplying the worst ratio at one age by the whole life would overcharge it.

## 1. Which moment is true?

Given current feature $X_t$, pay $Y_t$, proposed read $v X_t$ and
$e_t=Y_t+\gamma v X_{t+1}-v X_t$, write $H_t=\sum_{j\ge0}\gamma^j X_{t-j}$. In stationarity, by shifting and cancelling the absolutely convergent sums in expectation,

$$
 E[H_t e_t]= E[X_t(G_t-v X_t)],\qquad
 G_t=\sum_{j\ge0}\gamma^jY_{t+j}.
$$

Finite second moments suffice. Thus the trace equation always asks for the best linear projection. The current equation $E[X_t e_t]=0$ asks a different question. Both hold when $E[e_t\mid\mathcal F_t]=0$ for the past through $X_t$ before $Y_t$. This is a hypothesis on what was kept and on the value class.

The same check works on a finite path. Start $H_0=0$, update $H_t=X_t+\gamma H_{t-1}$ and let $G_{t:T}$ stop at $T$. With any sequence of actual successive reads $q_t$,
$$
 \sum_{t=1}^T H_t(Y_t+\gamma q_{t+1}-q_t)
 =\sum_{t=1}^T X_t(G_{t:T}-q_t)+\gamma H_T q_{T+1}.
$$
If row $t$ uses $v_t X_{t+1}$ in place of the next read $v_{t+1} X_{t+1}$, add $\gamma\sum_{t<T} H_t(v_t-v_{t+1})X_{t+1}$ to the right and take $q_{T+1}=v_T X_{T+1}$. The rest of the argument concerns fixed candidate reads.

For a vector of *valid* linear moments with slope matrix $A$ of full column rank and positive definite long-run covariance $\Omega$, each regular asymptotically linear fit in a moment central limit theorem with left inverse $B$ has covariance $B\Omega B^\top$. Subtract the covariance at $B_*=(A^\top\Omega^{-1}A)^{-1}A^\top\Omega^{-1}$. The difference is $(B-B_*)\Omega(B-B_*)^\top\succeq0$. Thus the optimally combined **valid** tests do at least as well asymptotically as either included fit. This projection argument is standard [GMM](https://larspeterhansen.org/wp-content/uploads/2016/11/Hansen-econometrica-GMM.pdf). See also [Ueno et al., Generalized TD Learning, Thm 6](https://www.jmlr.org/papers/volume12/ueno11a/ueno11a.pdf) on efficient estimating functions for value learning.

### One omitted sign

Take independent fair signs $X_t$, independent centered row noise $\epsilon_t$ of variance $\sigma^2$, and $Y_t=bX_{t-1}+\epsilon_t$, with $b\ne0$. The wanted coefficient is $\gamma b$. Against the current sign, previous sign, and all earlier signs, the exact moments are

$$
  -v,\quad b,\quad 0,\quad 0,\ldots
$$

Their trace-weighted sum is $-v+\gamma b$. A fixed positive definite metric $W$ on the first two moments returns $v=b W_{01}/W_{00}$. Reproducing the right answer requires *the right cross weight*. The conditional noise $\operatorname{Var}(e_t\mid\mathcal F_t)=\sigma^2+\gamma^2 v^2$ alone supplies no such weight. Testing against every predictable function in this noise metric gives

$$
 \frac{E[E(e_t\mid\mathcal F_t)^2]}{\sigma^2+\gamma^2 v^2}
  =\frac{v^2+b^2}{\sigma^2+\gamma^2 v^2}.
$$

For $\sigma^2>\gamma^2 b^2$ its unique minimizer is zero, even if the predictable functions include all past pay. Adding the log variance preserves this conclusion.

**Using the entire covariance across turns also fails.** Consider the continuously updated inverse *centered long-run covariance* criterion. In scalar dual form, for a linear family of instruments $Z_t$ it is
$Q(v)=\sup_Z E[Z_t e_t]^2/\operatorname{LRV}(Z_t e_t)$, where LRV is the limiting variance of a sum divided by its length. First use all finite histories of signs through $X_t$. At zero the additive noise contributes at least $\sigma^2 E[Z_t^2]$ to LRV and $Z_t=X_{t-1}$ attains equality and the largest ratio $b^2/\sigma^2$. At $v\ne0$ use $Z_t=bX_{t-1}-c v X_t$. The mean is $c v^2+b^2$ and the LRV is

$$
 \sigma^2(c^2v^2+b^2)+v^2[((1+c)b+c\gamma v)^2+\gamma^2 b^2].
$$

Indeed the two adjacent-sign products coincide after shifting the sum once, the two-step products are orthogonal to them, and noise cross terms vanish. With $c=3/5$, subtract $b^2$ times this LRV from $\sigma^2$ times the squared mean and divide by $v^2$. The margin is

$$
 (\sigma^2-5b^2)(21 b^2+9 v^2)/25+
 b^2[(6\gamma v/5-4b/5)^2+(1-\gamma^2)(b^2+9v^2/5)] .
$$

If $\sigma^2\ge 5 b^2$, this one test gives $Q(v)>Q(0)$ for every nonzero $v$. Thus even the population optimum discards the entire wanted effect.

**With test functions of past pay as well, the unrestricted criterion can be infinite everywhere.** Put
$D_t=X_{t-1}e_t-b$,
$\bar D_t=h^{-1}\sum_{j=3}^{h+2}D_{t-j}$ and
$Z_t=X_{t-1}(1-\bar D_t/b)$. These instruments are in a fixed span of past pay and sign products. Their coefficients may vary in the supremum. Then
$Z_t e_t=b+D_t-\bar D_t-D_t\bar D_t/b$.
The linear terms telescope up to bounded second-moment endpoints for each $h$. Write $M=E[D_t^2]=\sigma^2+(1+\gamma^2)v^2$. In a product of four $D$'s a unique earliest time kills the expectation by its independent earliest sign. For two copies of $D_t\bar D_t$ the two older times must therefore match. Their common factor is independent of the two newer ones, whose times must also match. Consequently $\operatorname{LRV}(Z_t e_t)=M^2/(h b^2)$, while the mean remains $b$. Sending $h$ to infinity makes the score diverge at every $v$. This concerns the supremum over historical products under model error. It says nothing against a fixed finite set of correctly specified tests.

**Restore the previous sign on these very rows.** The right coefficients on $(X_t,X_{t-1})$ are $(\gamma b,b)$ and the one-turn innovation is $\epsilon_t+\gamma^2 b X_{t+1}$ with variance $\Omega_0=\sigma^2+\gamma^4b^2$. The pooled normal matrix has rows $(1,-\gamma)$ and $(0,1)$. Its two asymptotic variances times sample size are $\Omega_0(1+\gamma^2)$ and $\Omega_0$. Whole-return regression has $\Omega_0/(1-\gamma^2)$ on each coordinate by writing its error as a sum of these martingale innovations against each predictable trace. End terms have bounded second moment for fixed $\gamma$. The variance ratios are $1/(1-\gamma^4)$ and $1/(1-\gamma^2)$. Showing one more sign buys both the correct answer and faster pooling.

## 2. A sharp price for any weighting, including learned weights

Here is a one-life calculation with overlapping returns. It grants the learner the two possible response shapes in advance. There are no independent restarts or separate records for estimating the noise. Independent fair signs $X_t$ are shown, $Z_1=0$ and

$$
 Z_{t+1}=\gamma Z_t+\sqrt{1-\gamma^2}\,X_t,\qquad
 Y_t=\theta X_t+\beta Z_t+\epsilon_t,\qquad
 \epsilon_t\overset{\rm iid}{\sim}N(0,\sigma^2),
$$

with noise independent of the signs, $\sigma>0$. The latent coordinate here can be reconstructed from the signs. The question is how well a one-feature read can be taught. A row reveals $X_t,Y_t,X_{t+1}$. Define

$$
 L=\gamma^2/(1-\gamma^2),\quad H=1+L,\qquad
 \mu=E[X_t G_t]=\theta+\sqrt L\,\beta.
 \tag{1}
$$

The equality is exact from the first row. For $j\ge1$, the coefficient of $X_t$ in $Y_{t+j}$ is $\beta\sqrt{1-\gamma^2}\,\gamma^{j-1}$. Their discounted sum is $\sqrt L\,\beta$. The shape has unit squared norm over the delayed rows and is parallel to their discount weights. Cauchy–Schwarz makes it the most damaging omitted linear filter per unit of squared filter norm, or equivalently stationary signal variance. The present sign suffices when $\beta=0$. Given fixed $\beta\ne0$, pooling just on $X_t$ tends to $\theta$.

This same experiment also has **deterministic pay at every shown state**. Show $(X_t,P_t)$, start $P_1=0$, set $P_{t+1}=Y_t$, and pay $P_t$. Now the noise is in the next shown coordinate. The whole law is Markov on $(X_t,P_t,Z_t)$ and the shown pair alone is Markov at $\beta=0$. On $n$ transitions the record contains exactly the same observations. Since $X_t$ is independent of $(P_t,Z_t)$, even a linear read on both shown coordinates has coefficient $\gamma\mu$ on $X_t$. All lower bounds for this component transfer after multiplying squared errors by $\gamma^2$. This construction uses a redundant hidden coordinate at the null, exactly where the learner would like to save the cost of fitting it.

Use $n\ge3$ rows and $s^2=\sigma^2/n$. The price below is in squared coefficient error, equal to excess mean squared error on a fresh sign. This also measures the next prediction on this same life if the coefficient is fixed before the next sign. Indeed $E[X_t G_t\mid X_{<t},Y_{<t}]=\mu$. For a literal end $T$ the coefficient instead has $\sqrt L$ multiplied by $1-\gamma^{2(T-t)}$. A history-aware predictor would also see the term $H\beta Z_t$ in the continuing conditional value. The comparison here restricts the read itself to the current sign. For a rule $\hat\mu$ put

$$
 A_n=\sup_\theta E_{\theta,0}(\hat\mu-\theta)^2/s^2,\qquad
 B_n=\sup_{\theta,\beta} E_{\theta,\beta}(\hat\mu-\mu)^2/(H s^2).
$$

The normalizations are the risks to first order of the restricted and unrestricted efficient reads in this model. As $L\to\infty$, $n/(H\log H)\to\infty$,

$$
 \boxed{\quad \inf_{\hat\mu}\max(A_n,B_n)
      \sim\inf_{\hat\mu} A_n B_n \sim 2\log L .\quad}
 \tag{2}
$$

The attaining sequence has $A_n=1+o(1)$, including unknown noise scale. The lower bound allows arbitrary computation, the full history and known noise. More specifically just paying $L^{o(1)}s^2$ at $(0,0)$ forces risk at least $(2-o(1))L\log L\,s^2$ at one nearby hidden effect where the literal whole-return fit costs $(1+o(1))L s^2$. At fixed $\gamma$ and fixed $\beta$ a single fit can match both oracle constants asymptotically (§6). The uniform and pointwise questions have different answers.

### Reduction to one disagreement

Given the signs, set

$$
 a=\frac1n\sum X_tZ_t,\quad b=\frac1n\sum Z_t^2,\quad h=b-a^2,\quad
 U=\frac1n\sum X_tY_t,\qquad V=\frac{\sum (Z_t-aX_t)Y_t}{nh}.
$$

Here $nh\ge 1/(2H)$ by minimizing the residual on the first two rows alone. The intercept along $X$ after removing the lag is $U-aV$. The full read of (1) is $U+D$, where

$$
 D=(\sqrt L-a)V,\qquad
 \Delta=(\sqrt L-a)\beta,\qquad
 w=(\sqrt L-a)^2/h.
$$

By orthogonal Gaussian regression,

$$
 U\sim N(\theta+a\beta,s^2),\quad D\sim N(\Delta,w s^2),\quad
 \hat s^2=\frac{\sum(Y_t-U X_t - V(Z_t-aX_t))^2}{n(n-2)}=s^2 S^2,
 \quad (n-2)S^2\sim\chi^2_{n-2},
 \tag{3}
$$

independently conditional on the signs. One implementation stores the trace $Z_t$ and the six totals $n,\sum XZ,\sum Z^2,\sum XY,\sum ZY,\sum Y^2$. In exact arithmetic (4) recovers $\sum Z^2$, leaving five totals. The trace already used by whole-return regression is $X_t+\sqrt L Z_t$. Even though $D$ has the same known input shape as an old trace, its amplitude has to be learned. If a linear combination $U+\lambda D$ fixes $\lambda$ given the signs, its risk is $s^2(1+\lambda^2 w)+(1-\lambda)^2\Delta^2$. A fixed combination cannot get both bounded worst risk over $\beta$ and the pooled rate as $L$ increases.

### How concentrated is the observed design?

Directly from the recursion,

$$
 b=1+2\sqrt L\,a-H Z_{n+1}^2/n,\qquad
 E[e^{\lambda n a-\lambda^2 n b/2}]\le1 .
 \tag{4}
$$

The second relation follows by conditioning one sign at a time. The final $Z$ is sub-Gaussian with variance proxy one. For $x>0$ the upper and lower tails of $n a$ satisfy

$$
 P(na\ge x)\le \exp[-x^2/(2(n+2\sqrt L x))],\qquad
 P(na\le -x)\le\exp[-x^2/(2n)].
$$

Use $nb\le n+2\sqrt L\,na$ and $\lambda=x/(n+2\sqrt L x)$ or $-x/n$. Thus $E a^2\le1/n$ by orthogonality, $E(b-1)^2=O(H/n)$ for $n\ge H$. Except on probability at most $C\exp(-c n\delta^2/H)$,

$$
 |a|\le\delta/\sqrt H,\qquad |b-1|\le 3\delta\qquad(0<\delta<1).
 \tag{5}
$$

For all designs $nh\ge a^2$ from the first row, whence $w\le 4nH^2$. For $n\ge n_0$ with $n_0/(H\log H)\to\infty$, take $\delta=(H\log(n_0H)/n_0)^{1/4}$ in this proof. The exceptions, multiplied by any fixed polynomial in $n,H$, have sum $o(1)$ over all $n\ge n_0$. On the rest $h=1+o(1)$ and $w/L=1+o(1)$ uniformly. A fixed-$\gamma$ proof only needs $n_0\to\infty$.

## 3. A lower bound on every learner

This uses a truncated likelihood version of the [constrained risk argument of Brown and Low](https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Constrained-risk-inequality-with-applications.pdf). Let $P_0$ have $\theta=\beta=0$ and $P_1$ have $\theta=0,\beta=u s$, $u>0$. The signs have the same law in both. Under $P_1$, conditionally on them,

$$
 \log(dP_1/dP_0) = u^2 b/2 + u\sqrt b\,G,\qquad G\sim N(0,1).
$$

If $E_0\hat\mu^2\le C s^2$ then on $E=\{\log(dP_1/dP_0)\le\ell\}$ the second moment of the estimate under $P_1$ is at most $C e^\ell s^2$ after multiplying by $1_E$. The reverse triangle inequality gives the **finite-row** result

$$
 \frac{\sqrt{E_1(\hat\mu-\mu)^2}}s
 \ \ge\ \sqrt L\, u
 \sqrt{E\,\Phi\!\left(\frac{\ell-u^2 b/2}{u\sqrt b}\right)}
       - \sqrt{C e^\ell}.
 \tag{6}
$$

Here $\Phi$ is the standard Gaussian cdf. For $C=L^{o(1)}$ take $u^2=2(1-\varepsilon)\log L$ and $\ell=(1-\varepsilon/2)\log L$, with $\varepsilon\downarrow0$ slowly enough that $\varepsilon\sqrt{\log L}\to\infty$ and $\log^+ C=o(\varepsilon\log L)$. For bounded or polylogarithmic $C$, $\varepsilon=(\log L)^{-1/4}$ works. By (4) $b-1=o_P(\varepsilon)$, so $P_1(E)\to1$. The second term in (6) is negligible. This gives $(2-o(1))L\log L\,s^2$.

For the minimax statements in (2), $A_n\ge1$ and $B_n\ge E(1+w)/H=1+o(1)$ by giving the coefficients diffuse independent Gaussian priors and taking their variances to infinity. Conditional on the signs, posterior variances rise to the two least squares variances in (3). If either ratio already exceeds, say, $3\log L$, the lower bounds follow. Otherwise (6) applies to $C=A_n$.

### Check against the two actual roots in 327

At the null, the pooled root divides $U$ by $1-\gamma n^{-1}\sum X_t X_{t+1}$. The products are independent signs, and this denominator is at least $1-\gamma$. Its inverse squared has expectation $1+o(1)$ by sign concentration, so the risk is $(1+o(1))s^2$.

Put $H_t=X_t+\sqrt L Z_t$. The denominator in the whole root divided by $n$ is
$d=1-\gamma H_n X_{n+1}/n=1+O(H/n)$, by telescoping. The conditional variance of $\sum H_tY_t/(nd)$ is
$s^2(1+2\sqrt L a+L b)/d^2$. Its conditional bias at the alternative of (6) is
$\beta[(a+\sqrt L b)/d-\sqrt L]$.
The mean square of this bias is $O(s^2 u^2 L H/n)=o(Ls^2)$ by (4). The unconditional risk is therefore $(1+o(1))L s^2$. The same conclusion holds for direct regression on the recorded suffixes ($d=1$). The lower bound compares to a whole read the learner can actually make. The comparison of the literal roots was made at $\theta=0$. When $\beta=0$ and $\theta$ is nonzero, the pooled root has asymptotic variance times $n$ equal to $\sigma^2+\gamma^2\theta^2$, whereas the restricted model fit $U$ costs $\sigma^2$.

## 4. A matching fit with unknown noise

Here is a witness from a single loss bound. Its scope is selecting between two specified regressions. It does not prescribe a model-selection layer for a general agent.

Given (3), either include the correction $D$ or omit it. Consider translation-invariant decisions that ignore $U$ given the design. Use the correction's magnitude in its own measured units $|D|/(\sqrt w\,\hat s)$. For any such decision let $t$ be the largest magnitude it ever omits, up to null sets. At a fixed $t$ taking every opportunity to omit below $t$ minimizes risk on the sufficient law and preserves that displacement bound. Thus a rule in this class may be specified by

$$
 \hat\mu=U+D\,1_{\{|D|>t\sqrt w\,\hat s\}} .
$$

If $w=0$ return $U$. For $w>0$ the two factors below are the exact risk ratio on the sufficient model and a uniform upper bound on the risk ratio to the full model, conditional on the design. The second follows from the triangle inequality in mean square and $E S^2=1$. Minimize their product over $t\ge0$,

$$
 F_{w,\nu}(t)=
  \underbrace{\left(1+w E[G^2\,1_{\{|G|>t S\}}]\right)}_{\text{sufficient}}
  \underbrace{\left(1+t\sqrt{w/(1+w)}\right)^2}_{\text{unrestricted bound}},
 \qquad \nu=n-2,
 \tag{7}
$$

where $G$ is standard normal independent of $S$. This is a scalar integral of a known law, with the noise scale canceled. Continuity and divergence at infinity give a minimizer. Every minimizer works. There is no supplied significance level, lag cut or switch date. The product criterion is a choice of comparison for a proof. Equation (2) also proves optimal leading order for the maximum of the two ratios.

To see the size of the solution, weight the distribution of $G/S$ by $S^2$. This gives a probability density
$f_\nu(x)=c_\nu(1+x^2/\nu)^{-(\nu+3)/2}$ by a change of variables, with second moment one. The expectation in (7) equals $m(t)=2\int_t^\infty x^2 f_\nu(x)\,dx$. For $t>1$ integration of $[(\nu+x^2) f_\nu(x)]'=-(\nu+1)x f_\nu(x)$ gives

$$
 2t(1+t^2/\nu)f_\nu(t)\ \le\ m(t)\
 \le\ \frac{2t(1+t^2/\nu)f_\nu(t)}{1-1/t^2}.
$$

Indeed the difference from the lower bound is the two-sided tail probability. Uniformly for $t=O(\sqrt{\log w})$, if $(\log w)^2=o(\nu)$ and $w\to\infty$, $f_\nu(t)=(1+o(1))e^{-t^2/2}/\sqrt{2\pi}$ by expansion and the gamma ratio (or dominated convergence for normalization). Evaluate (7) at $t_0^2=2\log w+6\log\log w$ for a comparison only. The first factor there tends to one and the second is $(2+o(1))\log w$. A minimizing $t$ cannot have $t^2\le (2-\eta)\log w$ for any fixed $\eta>0$ since then $w m(t)$ grows at least as a positive power of $w$. Hence

$$
 t^2=(2+o(1))\log w,\qquad w m(t)=o(1).
 \tag{8}
$$

On the exceptional designs use $F(t)\le F(0)=1+w$. Equations (5) and (8) give $A_n=1+o(1)$ and $B_n\le(2+o(1))\log L$ uniformly, proving (2).

## 5. A fixed hidden effect through the same life

Use the same rule (7) on each successive prefix, with the same $\theta,\beta,\sigma$ and $\gamma$. Let $R_n$ be its expected squared coefficient error and $R_n^F=E(1+w_n)\sigma^2/n$ the risk of the unrestricted fit. As $L\to\infty$ and $n_0/(H\log H)\to\infty$, the following bound holds with a supremum over the one fixed law for all ages,

$$
 \sup_{\theta,\beta}\sum_{n\ge n_0} (R_n-R_n^F)_+
 \ \le\ (2+o(1)) L\sigma^2\log L .
 \tag{9}
$$

No independence between prefixes is required. The positive parts in (9) are taken after expectation. The lower limit $n_0$ specifies where the comparison of design variances is sharp. The estimating rule does not change there.

Indeed, condition on the signs at a given age. Set $q=\beta^2/\sigma^2$ and $u_n=\sqrt{n h q}$. Orient $G$ so that inclusion is decided by $|G+u_n|>t S$ (the signs of the coefficients are irrelevant by symmetry). The excess over always including $D$ is exactly

$$
 w s^2 E[(u_n^2-G^2)\,1_{\{|G+u_n|\le t S\}}].
 \tag{10}
$$

The independent $U$ error cancels. On the good designs in (5) and $S\le1+\delta$ the positive part is bounded by

$$
 (1+o(1)) L\sigma^2 q\,
 P\!\left(G+(1-o(1))\sqrt{nq}\le(1+o(1))\sqrt{2\log L}\right).
$$

The error terms are uniform for $n\ge n_0$. For any $A\ge0$, $c>0$ and $q>0$ count the positive integers $n$ satisfying $c\sqrt{n q}\le A-G$ for each $G$,

$$
 q\sum_{n\ge1}P(G+c\sqrt{nq}\le A)
 \le c^{-2}E[(A-G)_+^2]\le c^{-2}(A^2+1).
$$

At $q=0$ the excess is nonpositive. On an omission $u_n^2\le2(t^2S^2+G^2)$. Since $F(t)\le1+w$, $w t^2\le(1+w)^2$, so exceptional signs cost a summable polynomial times the bound in (5). The $\chi^2$ upper tail for $S>1+\delta$ has the same property, by Cauchy–Schwarz, $E S^4=1+2/\nu$ and the exponential moment of the chi-square. This proves (9), even uniformly over unbounded coefficients.

**One law attains the lower bound on one block.** Suppose an arbitrary learner has null risk at most $L^{o(1)}\sigma^2/n$ uniformly over $n_0\le n\le n_1=\lceil n_0\log L\rceil$. Fix $\theta=0$ and
$\beta=\sigma\sqrt{2(1-\varepsilon)\log L/n_1}$ for that entire life. Use (6) at each age with $u=\sqrt n\,\beta/\sigma$ and $\ell=(1-\varepsilon/2)\log L$. Choose $\varepsilon$ as there, using the largest null factor on the block. The probability in (6) tends to one uniformly since the largest mean log likelihood is attained to leading order at $n_1$. Even the smallest $u$ is bounded below by a positive constant. Each squared error is therefore at least $(1-o(1))L\beta^2$. Their sum is at least $(2-o(1)) L\sigma^2\log L$, while the full oracle sums to only $O(L\sigma^2\log\log L)$. This proves the matching leading price subject to the stipulated null-risk constraint. Without this constraint the unrestricted reader itself has zero excess over that comparator. The hard worlds are weak persistent omissions, with a single amplitude throughout the block.

## 6. Pointwise recovery and what is still supplied

At fixed $0<\gamma<1$, (7) already has the pooled order at zero and the full answer with $O(1/n)$ risk for every fixed $\beta$. One may also attain both **first-order constants** pointwise. For example use a flat common prior on $\theta$, the common scale measure $d\sigma^2/\sigma^2$, and equal prior weights on $\beta=0$ and $\beta\mid\sigma^2\sim N(0,\sigma^2)$. Put $J=n h$, $R=n(n-2)\hat s^2$. For $n\ge3$ the likelihoods integrate and the conditional laws are proper almost surely. Integrating the Gaussian likelihood after removing $\theta$ gives odds for inclusion

$$
 O=(1+J)^{-1/2}
 \left(\frac{R+J V^2}{R+J V^2/(1+J)}\right)^{(n-1)/2}.
$$

For $n\ge3$ the posterior mean read is
$U+D[J/(1+J)]\,O/(1+O)$. These are stated prior choices. No model draws are involved. At $\beta=0$, $O=O_P(n^{-1/2})$, since $JV^2/\sigma^2$ is a chi-square with one degree of freedom. The standardized correction has vanishing mean square by uniform integrability on (5) and the polynomial bound outside. At fixed $\beta\ne0$ the odds grow exponentially except on exponentially unlikely errors of sign design, sample variance or $V$, by (3)–(5). Shrinkage of the coefficient by $1/(1+J)$ leaves only $O(1/n)$ read bias on the good designs. Hence the risk constants are $1$ and $H$ in units $\sigma^2/n$. This pointwise result gives no uniform oracle promise. For instance at fixed $\gamma$, $\beta^2=c\sigma^2\log n/n$, $0<c<1$, the log odds divided by $\log n$ converge in probability to $(c-1)/2$. The posterior then drops almost all of an effect whose square exceeds the full variance by an unbounded factor.

**Scope.** A test can be very precise about the wrong equation. The positive results use a tie specifying the possible missing response, the signed temporal order, and independent Gaussian innovations. Even then pooling's speed has a measurable price before that response can be excluded. We have not derived a general representation learner, a calibrated prior on every missed response, or a pay bound for behaviour that changes when the estimates change. The asymptotic factor in (2) is for this model. It does not measure the factor in the eight-dimensional experiment.

**Mechanical scope.** [PoolingPrice.lean](PoolingPrice.lean) checks the sign moments, the strict conditional and long-run comparisons, the decomposition of the witness into a difference and a reverse martingale term, (6) for arbitrary finite records on a likelihood event, omission and loss identities, the crossing count and the deterministic trace and rank bounds. The Gaussian laws, large-sample limits and minimax statement are analytic.
