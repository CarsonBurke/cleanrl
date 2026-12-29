# Learning the total effect from a noisy sequence of delays

Consider a **given** program. A change of its memory can affect later commands. A command can then affect still later pay. These are two different delays. This note treats the second, after fixing one direction of the first. In particular it does not truncate the derivative through the memory.

## What is observed

Let \(a\in\mathbb R^H\) be the signed contributions to one scalar slope, \(g=\mathbf1^\top a\), and let \(y=a+e\) be their estimates from lived pay. A prefix \(p_k\) keeps the first \(k\) contributions, with \(1\le k\le H\). Write

\[
  B_k=g-p_k^\top a,\qquad v_k=p_k^\top Vp_k,\qquad
  V=\operatorname{Cov}(e).
\]

The number of readings, any overlap, and all correlations across delays enter \(V\). No division by another sample count is implicit. First suppose the noise has zero conditional mean given the effect and known conditional covariance \(V\) independent of the effect. This is an assumption on the estimator of the effects. Predictable control variates preserve the mean but can change \(V\).

Three distinct comparisons matter.

* A single prefix fixed before the effect is known pays \(\mathbb E B_k^2+v_k\).
* An oracle told the effect before the noise pays \(R_*=\mathbb E_a\min_k(B_k^2+v_k)\).
* Choosing a prefix after seeing its errors on the very same noisy tape gives a weakly smaller result in expectation. It does not measure predictive risk.

## Which statistic of delay matters

With prior mean \(m\), covariance \(K\), and \(C=K+V\), the least-squares affine read is

\[
  \widehat g=\mathbf1^\top m+w^\top(y-m),\qquad
  Cw=K\mathbf 1 .
\]

This follows by setting the residual covariance with \(y\) to zero. A null direction of \(C\) belongs to the null spaces of both \(K\) and \(V\), so the read is unique almost surely even if the coefficients are not. Replacing \(w\) by a fixed \(x\) costs exactly \((x-w)^\top C(x-w)\). A raw read \(x^\top y\) also costs \(((\mathbf1-x)^\top m)^2\). With a joint Gaussian law the affine read is the conditional mean. For a correct posterior conditioned on all information available to the fitted read, its exact excess risk is its mean squared distance from the conditional mean. The fixed-coefficient calculation cannot be applied to random weights fitted on the test vector.

The diagonal formula can fail even with every marginal variance supplied correctly. Take centred Gaussian examples with \(H\) delays.

| Signal | Noise | Risk of separate posterior means, summed | Risk at one fixed prefix |
| --- | --- | --- | --- |
| One common shift of variance \(v/\sqrt H\) | Independent, variance \(v\) | \(v(H^{3/2}+1)/(1+1/\sqrt H)^2\) | \(Hv\) at \(H\) |
| Independent, variance \(v\) | A common error of variance \(v\) | \(v(H+H^2)/4\) | \(Hv\) at \(1\) |

The first error loses the evidence shared across delays. The second pays for the same noise repeatedly.

## A price for finding the right prefix

For the remainder of this section take \(e\sim N(0,V)\) independent of \(a\), even with singular \(V\). The prior on \(a\) may be arbitrary with finite second moment. For each truth let \(k(a)\) attain its oracle minimum, breaking ties deterministically. Let \(q_k=\Pr(k(a)=k)\). Define

\[
  L=2\sum_{q_k>0} v_k q_k (1+\log(1/q_k)).
\]

**One-sided bound.** If every partial sum is at most its final total, then the risk \(R\) of the correct posterior mean satisfies
\[
  \sqrt R\le \sqrt{R_*}+\sqrt L .
\]
The same result holds with the inequality on partial sums reversed. No decay, shape of the covariance, or known last effective delay is required. Choose this comparison orientation once for the whole law.

**Proof.** In the product of the conditional law with itself at \(y\), denote the two arguments by \(a,b\). This is an integral identity, with no sampling step. The integral of \((g_a-g_b)_+^2\) equals the conditional variance by symmetry. Write \(k=k(a)\), \(Y_k=p_k^\top y\). Then
\[
 (g_a-g_b)_+\le |g_a-Y_k|+|Y_k-p_k^\top b|.
\]
The squared first term integrates to \(R_*\), since the marginal pair \((a,y)\) has the original law and \(k(a)\) never sees the noise. At any **fixed** \(k\) the second difference has marginal law \(N(0,v_k)\), but selecting it by \(k(a)\) can bias it. The squared contribution on that event is at most
\[
 v_k\int_0^\infty \min(q_k,\exp(-x/2))\,dx
 =2v_k q_k(1+\log(1/q_k)).
\]
Indeed the squared standard normal has tail at most \(\exp(-x/2)\), obtained also by adding an independent squared normal. A zero-variance coordinate contributes zero. Sum and use the triangle inequality in \(L^2\). This proof uses marginal tails only, so any replacement tail envelope can be integrated in the same way.

Let \(\bar v=\sum_k q_k v_k\). Concavity of the logarithm with weights \(v_k q_k/\bar v\) gives
\(L\le 2\bar v[1+\log(\sum_k v_k/\bar v)]\) when \(\bar v>0\). For white noise of variance \(v>0\), \(v\le\bar v\le R_*\), hence
\[
 R\le \left[1+\sqrt{2+2\log(H(H+1)/2)}\right]^2 R_*.
\]
The logarithm appears in the guarantee. It is not a prescribed window or a penalty in the learner.

**Unknown sign and reversals.** Let \(M(a)\) be the maximum distance of a partial sum from the interval between zero and \(g_a\). With the same definitions,
\[
 \sqrt R\le \sqrt2\left(\sqrt{R_*}+\sqrt L+\sqrt{\mathbb E M^2}\right).
\]
Write \(D(a,b)=|g_a-Y_{k(a)}|+|Y_{k(a)}-p_{k(a)}^\top b|\). Pointwise,
\[
 |g_a-g_b|\le D(a,b)+D(b,a)+M(a)+M(b).
\]
For positive totals use the larger total's prefix. For negative totals use the more negative total's prefix. For opposite signs bound each magnitude by its own prefix comparison and the other's overshoot. Integrate the square divided by two. With a known positive orientation only the largest positive overshoot past the final total is needed and the factor \(\sqrt2\) goes away.

## Sharp limits with one measured profile

Take independent Gaussian noise of variance \(v>0\), \(H\ge3\).

**Hidden cancellation.** Put \(D=\sqrt{(H-2)v}\), \(a_1=0\), \(a_2=D\). In one law all later effects vanish. In the other every later effect is \(-D/(H-2)\). Totals differ by \(D\) but the two normal observations are only one noise unit apart. Projecting on the difference of their means gives optimal fair-prior testing error \(\Phi(-1/2)\). Conditional on the data the variance of the target is \(D^2 p(1-p)\) for posterior probability \(p\) of the first law. Since \(p(1-p)\ge\min(p,1-p)/2\), every rule has average risk at least
\[
 \tfrac12 (H-2)v\,\Phi(-1/2).
\]
The respective oracle prefix costs are at most \(2v,v\). Taking \(v=1/(H-2)\) keeps the effects bounded. The full sum has risk \(Hv\), so the order of the worst factor is sharp.

**A rare lasting shift.** Give mass \(1-1/H\) to all zero and \(1/H\) to the constant sequence \(a_i=\sqrt{v\log H/H}\). Then \(R_*\le 2v\). Under the rare case the log likelihood ratio is normal with mean \(\frac12\log H\) and variance \(\log H\). This mean is at most \(\log(H-1)\), so its posterior probability \(p\) is at most \(1/2\) at least half the time in that case. With \(D^2=Hv\log H\) the correct posterior pays
\[
  D^2 \mathbb E[p(1-p)] = (D^2/H)\mathbb E_{\rm rare}[1-p]
    \ \ge\ v\log H/4.
\]
Thus the logarithmic factor is sometimes necessary under the **same** Bayes comparison, even with no overshoot. This does not contradict optimality against every prefix fixed before the case is known.

## What can be learnt within one life

The total \(g\) is a scalar. Learning its linear correction need not identify the whole covariance. For centred data write \(b=V\mathbf1\). The best linear read subtracts \(u^\top y\) from \(\mathbf1^\top y\), where \(Cu=b\). Its improvement over the raw sum is \(B=b^\top C^\dagger b\). At a coefficient \(u\) fixed before a profile arrives, its risk minus the raw risk is the expectation of the observable quantity
\[
    (u^\top y)^2-2u^\top b .
\]
This identity follows from \(\mathbb E[y\,\mathbf1^\top e]=b\). It needs neither a second target nor observed true effects. It does need known noise cross-moment \(b\), and conditions under which past readings say something about that same moment in the next profile. If \(u\) uses the current \(y\), the identity cannot be applied unchanged.

**Exact finite price in one favourable case.** Suppose a life offers \(N\) independent previous centred Gaussian profiles with the same invertible \(C\), and the next one is independent of them with the same law. Use \(d\) measured coordinates, which may be the \(H\) delays themselves. More generally, for a fixed read of \(d\) jointly Gaussian, population-centred features of \(y\), \(C\) denotes their covariance, \(b\) their cross-moment with the total noise, and \(B\) the improvement available in that basis. Let \(S\) be their unnormalised sum of outer products and \(m=N-d>3\). Within reads that use \(u=cS^{-1}b\), the best deterministic scalar and fraction of \(B>0\) retained are exactly
\[
   c=\frac{m(m-3)}{N-1},\qquad
   \frac{m(m-3)}{(m-1)(N-1)} .
\]

Whiten \(C\), rotate the whitened \(b\) to the first coordinate and let \(W\) be the resulting scatter matrix. The relative excess over the best coefficient is
\(\mathbb E\|e_1-cW^{-1}e_1\|^2\) when \(B>0\). Regress the first column of the \(N\)-by-\(d\) standard normal table on the other columns. The block inverse gives \(W^{-1}e_1=(1,-\widehat\beta)/U\). The residual sum of squares \(U\) is independent of the coefficients, with \(m+1\) chi-square degrees of freedom, by orthogonal projection conditional on the other columns. The regression coefficients have conditional covariance the inverse scatter of those other columns. Applying the same residual argument to each of its diagonal entries gives \(\mathbb E\|\widehat\beta\|^2=(d-1)/m\). Integration of the chi-square density now gives
\[
 \mathbb E[e_1^\top W^{-1}e_1]=\frac1{m-1},\qquad
 \mathbb E\|W^{-1}e_1\|^2=\frac{N-1}{m(m-1)(m-3)} .
\]
Minimise the scalar quadratic. For \(N\le d+3\) the unregularised inverse is singular or its second moment diverges for nonzero \(b\). This is a limitation of that particular estimation family, not a lower bound on every method.

A thousand correlated delays of one effect are not a thousand independent profiles. A changing program, selection by the same noise, unmodelled drift in the slope, or unknown noise covariance each needs its own justification. None of these results converts a readable effect on the supplied continuation into a guarantee against a different program.

## When the noise covariance is also unknown

One reading per effect cannot separate the two covariances from the marginal distribution alone. In two dimensions put \(u=(1,1)/\sqrt2\), \(z=(1,-1)/\sqrt2\). Let \(K=uu^\top,V=zz^\top\), or interchange them, with centred independent Gaussian signal and noise. Both laws give \(N(0,I)\) for every observed vector, even with the same individual noise variances. The total is \(\mathbf1^\top y\) in the first law and zero in the second. For any read the mean of its two squared errors is at least \(\mathbb E(\mathbf1^\top y)^2/4=1/2\). Neither a longer record of such vectors nor correct marginal variances fix \(V\mathbf1\).

Suppose instead there are two natural readings \(y^\pm=a+e^\pm\) of the same effect with conditionally centred errors. Write
\[
 y=(y^++y^-)/2,\quad d=(y^+-y^-)/2 .
\]
For any \(u\) fixed before this pair, the observable quantity
\[
 (u^\top y)^2-2(u^\top d)(\mathbf1^\top d)
\]
has expectation equal to the excess squared error of \(\mathbf1^\top y-u^\top y\) over \(\mathbf1^\top y\) if the two errors are uncorrelated. More precisely, its bias is \(u^\top(M+M^\top)\mathbf1\), where \(M=\mathbb E[e^+(e^-)^\top]\). This follows by subtracting the two second moments of the average error and half-difference. If the effects themselves differ, that difference enters \(d\) too. Two slices of one evolving trajectory do not automatically meet either condition.

**Cost of estimating the noise in the Gaussian case.** Take \(N\) independent earlier pairs. Suppose all signals have the same centred Gaussian law, and the two errors are independent of each other and of the signal with common law \(N(0,2V)\). Then \(y,d\) are independent with covariances \(C,V\). In the preceding full-coordinate inverse estimate substitute
\[
 \widehat b=\frac1N\sum_i d_i(d_i^\top\mathbf1),\quad
 v=\mathbf1^\top V\mathbf1,\quad r=\operatorname{tr}(C^{-1}V),\quad
 \alpha=\frac{m(m-3)}{(m-1)(N-1)}.
\]
Use the same deterministic \(c=m(m-3)/(N-1)\) as before. Its improvement over the raw sum on a fresh averaged profile is exactly
\[
 \alpha\left[(1-1/N)B-\frac{vr}{N}\right].
\]
Indeed the Gaussian fourth moments give \(\mathbb E\widehat b=b\) and \(\operatorname{Cov}(\widehat b)=(vV+bb^\top)/N\). In the whitened calculation the expected linear benefit remains \(2\alpha B\), since the difference profiles are independent of the scatter. The quadratic cost is now \(\alpha\mathbb E[\widehat b^\top C^{-1}\widehat b]\), giving the formula. The improvement can be negative even when the inverse has a finite second moment. This is an account of that particular correction, not a switching rule.
