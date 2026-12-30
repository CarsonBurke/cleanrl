# Carry a second frame to average what was worth keeping

*30 December 2026 UTC, item 324. Analytic proof using [One pass for shown answers](ShownDirections.md).*

## Claim

For the exogenous stable Gaussian autoregressions and their linear observations specified below, with a strict separation between the $r$th and $(r+1)$st eigenvalues of its covariance, the following memory has **$O(rM)$ size and $O(\ln(1+T))$ expected cumulative loss** against the best fixed rank-$r$ projection after all answers are known. It works from any fixed initial frame for full-rank observations. Its stationary gap converges almost surely to zero. Section 9 below controls realized shortfall along one record, including all intermediate stopping times.

There is a predictive version. On **exact pairs** $z_t,y_t=Kz_t$ with an unknown map, the same order holds against the best rank-$r$ linear predictor in hindsight, for arbitrary positive definite input covariance. The prediction uses a stored rank-$r$ map before seeing $y_t$. When the pair is revealed, the map is corrected by the shortest change that fits the row in the new space. Once the space moves at the proved speed, the entire additional expected cost for learning the readout is **bounded independently of $T$**.

A single write also gives the **logarithmic** prediction bound when the residual covariance is an unknown scalar multiple of the identity, zero included. The inputs and residuals may be correlated over time. This version uses a second running average. It fails if an unpredictable output has higher variance than the useful response.

All bounds count real numbers. The constants depend on the law and the dimensions and can be large near a tie. There is no supplied gap, horizon, random start, exploration rule or step schedule. This is an existence result about writing and reading given a full answer on each row. It makes no claim about a model trained on a scalar reward that does not reveal the answer.

## State and write

On the projection problem the answer is $x_t\in\mathbb R^M$, the gain matrix is $A_t=x_tx_t^\top$ and pay is $\operatorname{tr}(R_tA_t)/2$. $R_t$ must be available before the row. Let $P_t=U_tU_t^\top$ be the first frame's projector, initially arbitrary. Store a positive semidefinite sketch $S_{t-1}$ of rank at most $r$, initially zero. Write $\Pi_r(S)$ for a projector onto $r$ leading directions, completing any shortage by a fixed measurable convention. The whole update is

$$
\begin{aligned}
 R_t&=\Pi_r(S_{t-1}),\\
 b_t^2&=b_{t-1}^2+\|x_t\|^4,\qquad
 U_{t+1}=\operatorname{orth}[(b_t I+A_t)U_t],\\
 C_t&=S_{t-1}+P_t,\qquad
 \delta_t=\lambda_{r+1}(C_t),\qquad S_t=(C_t-\delta_t I)_+ .
\end{aligned} \tag{1}
$$

Set $b_0=0$ and leave $U$ unchanged if $b_t=0$. The sketch uses the **previous** frame $P_t$. It averages a sequence of proposals whose target is already the right subspace. Shrinking the raw covariance of the answers by this same amount has no such justification. Ordinary truncation can keep a wrong answer forever. If a rank-one sum is $2e_1e_1^\top$ and every subsequent proposal is $e_2e_2^\top$, rank-one truncation alone discards every single correction. The subtraction in (1) reduces old evidence in that example.

The two frames, sketch eigenvalues and one scale use $2rM+r+1$ numbers. A direct update of the sketch works in the span of at most $2r$ columns and costs $O(Mr^2+r^3)$ operations. No dense $M$ by $M$ matrix is stored. Everything called a block or an interval below is for analysis only.

The ingredients have precedents. [Tripuraneni et al., section 6 and appendix E](https://proceedings.mlr.press/v75/tripuraneni18a.html) study local acceleration of streaming PCA by averaging on a manifold. The subtraction uses the trace argument of [Frequent Directions, Ghashami et al.](https://arxiv.org/abs/1501.01711). The issue here is whether a single pass can get into the right space, stay there and compress an average of **moving projectors** while the answers are correlated in time. The current score uses the same gain as in the first proof. Pay alone does not specify the normalization or the numerical representation of the average.

## Conditions and notation

Let $x_t=L h_t$ where $h_t=\Gamma h_{t-1}+\xi_t$ is a centered stationary stable Gaussian autoregression, with independent positive definite innovations. Assume $L$ has full **row** rank. This includes observing $h$ itself. Set $\Sigma=E A_t$, $P_*$ its top projector and $g=\lambda_r(\Sigma)-\lambda_{r+1}(\Sigma)>0$. The case $r=M$ just uses $I$. For matrix errors let $\|\cdot\|_p$ denote the $L^p$ norm of the Frobenius norm. Constants may depend on any fixed $p<\infty$. All asymptotic estimates can include the finite starting segment by increasing the constants.

The full row condition ensures uniformly positive covariance on every stacked observed segment. Indeed the precision of the latent Gaussian path has bounded operator norm by the transition quadratic form. Applying $L$ at each time gives a lower bound by $c I_{\rm time}\otimes LL^\top$ on the entire stacked covariance in the matrix ordering. The upper bound follows from the summable lag covariances. This is all the conditional angular argument in [section 3](ShownDirections.md#3-the-first-r-rows-let-any-initial-frame-enter) needs from the joint Gaussian law. The observed process itself need not be Markov. For the martingale calculation take the Poisson term in the latent state and multiply it on the left and right by $L$ and $L^\top$.

### 1. A moment bound from any fixed starting space

For every fixed $p\ge1$,

$$
                 \|P_t-P_*\|_p=O(t^{-1/4}),\qquad
                 \|P_{t+1}-P_t\|_p=O(t^{-1/2}).                  \tag{2}
$$

Here are the details needed to upgrade the first proof. Take the same epochs $[n,4n)$ with blocks of length $\lfloor\sqrt n\rfloor$. Fix any even moment order $k$.

* The centered sum of $\|x_i\|^4$ on $n$ consecutive rows has $k$th absolute moment $O_k(n^{k/2})$. In a Gaussian pairing expansion, centering eliminates pairings with an isolated row vertex. Every remaining connected component joins at least two of the $k$ positions. Summing the absolute covariance factors on a spanning tree of each component costs $O_k(n)$ by summability, with all other factors bounded. Thus the two failures in the scale comparison $b_t\asymp\sqrt n$ have probability $O_k(n^{-k/2})$.
* The block maximal sums $H_j$ in the first proof satisfy $\|H_j\|_{L^k}=O_k(n^{1/4})$. Apply Doob's maximal inequality to the martingale there. Its terminal value is a sum of centered quadratic forms plus two endpoint terms, with this same bound by the pairing argument. The endpoint maximum has $k$th moment $O_k(\sqrt n)$. Consequently the probability that any block error exceeds the small constant required by the cone argument is $O_k(n^{1/2-k/4})$.
* The conditional exponential tail for $\ln^-|p_{\rm overlap}|$ in (8) of the first proof gives $k$th moment $O_k((1+\ln n)^k)$. Both the conditional mean and the first $r$ lengths have all required moments, and $\ln(1/d_i)$ has this bound too by the same Gaussian length estimates. Failure to enter by $3n/2$ on the regular event has probability $O_k((1+\ln n)^k n^{-k/2})$.

Choose $k$ large for the requested $p$. On success take a deterministic block boundary just before $3n/2$ by testing entry over the full blocks up to it. At this boundary the ratio in (6) of the first proof is at most one. From there to any fixed $t\in[2n,4n)$ there are at least $c\sqrt n$ full contractions. The $L^p$ norm of the ratio on success is at most $O((q')^{c\sqrt n})+C\sum_{j\ge0}(q')^j n^{-1/4}$, since each block error has $L^p$ norm $O(n^{-1/4})$. No independence between entry and the later blocks is needed. The squared projector distance is at most $2(\Lambda-\operatorname{tr}(P_t\Sigma))/g$, bounded on success by a constant times the squared ratio. On failure the distance itself is bounded. This proves the first estimate. For the second, a single change has norm at most $C\min(1,\|x_t\|^2/b_t)$, and the same scale comparison applies.

### 2. Why the *signed* errors average

We will use the following form of the martingale calculation. Write $Y_t=A_t-\Sigma$ and $D_t$ for the Poisson term specified above, so $Z_t=Y_t+D_t-D_{t-1}$ is a martingale difference. For $2\le p<\infty$ and a predictable sequence of linear maps $B_t$ with bounded $L^{2p}$ norms,

$$
 \left\|\sum_{t\le T}B_tY_t\right\|_p
 \le C_p\left(\sqrt T +\sum_{t<T}\|B_{t+1}-B_t\|_{2p}\right).       \tag{3}
$$

The martingale sum against $Z_t$ costs $O(\sqrt T)$ in $L^p$ by the martingale square-function inequality and Hölder. Equivalently for integer even $k\ge p$ with the corresponding moments, expand the $k$th power of each scalar partial sum. The term linear in the new increment vanishes and all remaining terms are bounded by Hölder, giving the same rate by induction. When a smaller moment is needed below, use the bound at $p=2$. Summation by parts on $D_{t-1}-D_t$ gives the second term and two bounded endpoint terms.

Set $F(P,A)=AP+PA-2PAP$. Differentiating the projector onto $(I+vA)U$ gives $F(P(v),A(I+vA)^{-1})$. For positive semidefinite $A$, the first two derivatives have norms bounded by $C\|A\|$ and $C\|A\|^2$ for $v\ge0$. Thus

$$
 b_t(P_{t+1}-P_t)=F(P_t,A_t)+O(\|A_t\|^2/b_t).
$$

The left side sums to $O(\sqrt T)$ in $L^p$ by monotonicity and summation by parts, since $\|b_T\|_{L^p}=O(\sqrt T)$. The remainder has $L^p$ norm $O(t^{-1/2})$, using $b_t\ge\|A_t\|$ on the exceptional event in (2). Applying (3) with $B_t=F(P_t,\cdot)$ and using (2) shows

$$
               \left\|\sum_{t\le T}F(P_t,\Sigma)\right\|_p
                            =O(\sqrt T).
$$

Write $E_t=P_t-P_*$. In an eigenbasis of $\Sigma$, for $i\le r<j$ the $(j,i)$ entry of this drift is
$(\lambda_j-\lambda_i)(E_t)_{ji}-2(E_t\Sigma E_t)_{ji}$.
The two diagonal blocks of $E_t$ are $-(E_t^2)_{11}$ and $(E_t^2)_{22}$ by idempotence. Every quadratic term has $L^p$ norm $O(t^{-1/2})$ by (2). Divide the off-block relation by a separation of at least $g$. This proves

$$
            \left\|\sum_{t\le T}(P_t-P_*)\right\|_p
                      \le C_p\sqrt T .                             \tag{4}
$$

The triangle inequality applied to the unsquared errors alone would give order $T^{3/4}$.

### 3. Averaging without a full covariance

In (1) let $D_t^{\rm loss}=C_t-S_t$. Then $0\preceq D_t^{\rm loss}\preceq\delta_t I$ and $\operatorname{tr}D_t^{\rm loss}\ge(r+1)\delta_t$. Thus $\operatorname{tr}((I-P_*)D_t^{\rm loss})\ge\delta_t$. Telescoping the sketch gives

$$
  \left\|\sum_{t\le T}P_t-S_T\right\|_{\rm op}
  \le \sum_{t\le T}\delta_t
  \le \sum_{t\le T}\operatorname{tr}((I-P_*)P_t)
  =\tfrac12\sum_{t\le T}\|P_t-P_*\|_F^2 .
$$

The last bound costs $O(\sqrt T)$ in every fixed moment by (2). Together with (4) it gives $\|S_T-TP_*\|_p=O(\sqrt T)$. Comparing the two projector scores on $S_T$,

$$
 \frac T2\|R_{T+1}-P_*\|_F^2
 \le\langle R_{T+1}-P_*,S_T-TP_*\rangle_F .
$$

Also $\delta_t\le1$ since $S_{t-1}$ has rank at most $r$. Hence $\|S_t-S_{t-1}\|_{\rm op}\le1$. Where $S_{t-1}$ has gap at least $(t-1)/2$, the same comparison with that gap bounds the projector change by $C/t$. The complementary event has probability $O_k(t^{-k/2})$ for every fixed even $k$, using the estimate on $S_{t-1}-(t-1)P_*$. Therefore

$$
               \|R_t-P_*\|_p=O(t^{-1/2}),\qquad
               \|R_{t+1}-R_t\|_p=O(t^{-1}).                        \tag{5}
$$

These rates hold for every fixed finite $p$. In particular the projectors converge almost surely by choosing $p>2$ and applying the first Borel–Cantelli lemma.

### 4. Pay

The stationary excess per turn in the projection problem is at most $\|\Sigma\|_{\rm op}\|P_*-R_t\|_F^2/4$ and has mean $O(1/t)$. On the actual rows apply (10) of the first proof to $R_t$. The martingale part has zero mean and the change terms cost $O(1/t)$ each by (5). The empirical hindsight optimum adds only $O(1)$ in expectation. Indeed with $W=\sum_{t\le T}(A_t-\Sigma)$, the improvement in trace units over $P_*$ is at most

$$
           \sup_{v\ge0}\{\|W\|_F v-Tg v^2/2\}=\|W\|_F^2/(2Tg),
$$

by taking $v=\|P-P_*\|_F$. Its expectation is bounded by (3). This proves the logarithmic bound on cumulative loss.

### 5. Two sharpness checks

**No gap.** Take two independent standard Gaussian coordinates, $r=1$. A predictable choice always gets the same expectation. Even comparing with the better of just the two coordinate choices after the record forces expected shortfall at least $\sqrt T/\pi$ in half-square units. Let $U,V$ be the sum and difference of their length-$T$ streams, divided by $\sqrt2$. Then
$E|\sum(x_{t1}^2-x_{t2}^2)|=2\sqrt{2/\pi}\,E\|U\|\ge4\sqrt T/\pi$,
using $\|U\|\ge\|U\|_1/\sqrt T$. The improvement is one quarter of this absolute difference.

**Separated cutoff.** Even unlimited storage cannot remove the logarithm uniformly. Rotate $\operatorname{diag}(2,1)$ by an unknown $\theta\in(-\pi/6,\pi/6)$ and give independent Gaussian rows. The prior density $(6/\pi)\cos^2(3\theta)$ has Fisher information $36$ and vanishes at the endpoints. Each row adds $1/2$ by the Gaussian covariance derivative formula, or by rotating back and taking the variance of half the product of the two coordinates. For a chosen angle $\hat\theta$, shortfall in pay is $\sin^2(\hat\theta-\theta)/2$, at least $(\sin(2\hat\theta)-\sin(2\theta))^2/8$. After $n$ rows integrate the estimation error in this last sine against the joint score of prior and data. Integration by parts gives $E[2\cos(2\theta)]\ge1$. Cauchy–Schwarz forces expected shortfall at least $1/[8(36+n/2)]$. Sum over $n$. The projector has to be chosen before seeing that turn's answer.

## Predicting exact answers with an unknown input map

Let $z_t\in\mathbb R^d$ be a stable stationary Gaussian autoregression with positive definite innovations and $y_t=K z_t\in\mathbb R^M$ for unknown $K$. The input covariance can be arbitrarily anisotropic. For $r=M$ use $R_t=I$ immediately and omit the subspace write. Otherwise assume a gap at $r$ in the covariance of $y_t$. If $K$ lacks full row rank, work in its range as follows. Fill the first frame with the first $r$ independent answers, which exist almost surely when the gap is positive. Until filled, use the available span, charging the finite initial segment. Initialize the sketch at the projector of that filled frame and use this frame to complete any missing directions. All later updates remain in the range. In orthonormal coordinates on that range the observation map has full row rank, so all the estimates above apply. If the range itself has dimension $r$ the frame spans it after filling and the sketch can start with that projector. These initializations use the given size and the rows alone.

Use (1) on the **answers** $y_t$. A persistent map $H_t=R_t H_t$ starts at zero and issues $H_t z_t$. On receiving the exact pair, set

$$
 H_{t+1}=R_{t+1}
    \left[H_t+\frac{(y_t-H_t z_t)z_t^\top}{\|z_t\|^2}\right].        \tag{6}
$$

A zero input has probability zero and may skip the correction. For a fixed new space, this is exactly the nearest map to the old one in Frobenius norm among maps into that space minimizing the current square. The constraint is to map $z_t$ to $R_{t+1}y_t$. Inside a space the optimal **fixed** map is $R K$. Its payoff from the actual row is precisely the projection payoff up to a common level. Thus the moving space and the read have the same underlying prediction target. The normalized delta update in (6) is right for this within-space problem. It alone would not select the space.

Let $E_t=H_t-R_tK$, $u_t=z_t/\|z_t\|$, $Q_t=I-u_tu_t^\top$. Then exactly

$$
 E_{t+1}=R_{t+1}[E_t+(R_t-R_{t+1})K]\,Q_t,\qquad
 \|H_tz_t-y_t\|^2=\|(I-R_t)y_t\|^2+\|E_t z_t\|^2.                  \tag{7}
$$

The following contraction concerns products of the actual input projections, without independence of the writes. For any fixed $p$,

$$
           \|Q_s\cdots Q_t\|_p\le C_p e^{-c_p(t-s+1)} .             \tag{8}
$$

To see it, write the conditional input as $\mu+\xi$ where $\mu=\Gamma z_{j-1}$. For every unit $v$, Cauchy–Schwarz gives
$E[(v^\top u_j)^2\mid\mathcal F_{j-1}]\ge (E[|v^\top z_j|\mid\mathcal F_{j-1}])^2/E[\|z_j\|^2\mid\mathcal F_{j-1}]\ge c/(1+\|z_{j-1}\|^2)=:\alpha_j$.
The absolute first moment is smallest at zero shift and the innovation variance is bounded below. For any unit row $v$, $\|v Q_s\cdots Q_k\|^2\exp(\sum_{j=s}^k\alpha_j)$ is a supermartingale. Over $n=t-s+1$ rows, $\sum_{j=s}^t\|z_{j-1}\|^2\le C n$ except with exponentially small probability by the bounded covariance of the stacked Gaussian and its squared-length exponential moment. On that event $\sum\alpha_j\ge c'n$ by Jensen. Sum over coordinate rows and use $\|Q_s\cdots Q_t\|_{\rm op}\le1$ for higher moments. This proves (8).

Unroll (7). Every source $(R_j-R_{j+1})K$ has a product of orthogonal projectors on its left of norm at most one and $Q_j\cdots Q_t$ on the right. Hölder, (5) and (8) give

$$
 \|E_{t+1}\|_p \le C_p e^{-c_p t}
           +C_p\sum_{j=1}^t j^{-1}e^{-c_p(t-j+1)}=O(1/t).
$$

Thus $\sum_t E\|E_t z_t\|^2<\infty$ by one more application of Hölder. The best rank-$r$ linear predictor after the record achieves exactly the empirical projection optimum since the projection of $K$ into that space attains it. By (7) the total expected shortfall is $O(\ln(1+T))$.

This resolves a defect of using raw pairs as a covariance. For example, with $y=2z_2$ and input covariance $\operatorname{diag}(100,1)$, Neon's example, raw pairs favor the unused first coordinate. Equations (1) and (6) price the directions in units of the actual answer. Scaling all answers by a constant leaves the entire subspace path unchanged and scales the forecast by the same factor.

The persistent predictor can be factored through the $r$ columns of the sketch frame, requiring $rd$ extra numbers. A pending input costs $d$ more if the label comes after the input is gone. With its read and projection storage this is $O(r(M+d))$ numbers. This claim is about total state size, without a separate restriction of only $r$ fresh numbers across the label gap.

## One write when noise is unknown

Even at $d=M=r=1$, $z_t=\pm1$, $y_t=Kz_t+\eta_t$, the exact correction (6) carries the last noise into the next prediction. Independent mean-zero noise of variance $\sigma^2>0$ costs an extra $\sigma^2/2$ every turn after the first. A single different write handles both cases, including temporally correlated errors.

Let $z_t,y_t$ be linear observations of the same latent process $h_t$ as above. Put
$\Sigma_z=E[z_tz_t^\top]\succ0$,
$K=E[y_tz_t^\top]\Sigma_z^{-1}$ and
$S=K\Sigma_z K^\top$. Assume
$E[(y_t-Kz_t)(y_t-Kz_t)^\top]=\sigma^2 I_M$
for some **unknown** $\sigma^2\ge0$. The eigenvalues of $S$ have a gap at $r$. With $r=M$ the projection is the identity and no gap is needed. No independence across time is imposed on the residuals. The best fixed rank-$r$ linear predictor for the stationary square is $H_*=P_* K$ where $P_*$ is the top projector of $S$. Isotropy puts the same projector at the top of the answer covariance $S+\sigma^2 I$. This last agreement is the premise that makes the space learnable from answers alone. A sufficient more general condition is that both covariances have the same top projector and a positive gap there.

Use $R_t=I$ from birth if $r=M$. Otherwise run (1) on the answers, filling the first frame by the first $r$ independent answers as above. Use the resulting $R_t$ for the read. Store two maps in that space, $W_1=D_1=0$, and issue $H_t z_t$ with $H_1=0$, $H_t=D_t/(t-1)$ for $t>1$. On a row, write

$$
\begin{aligned}
 c_t^2&=c_{t-1}^2+\|z_t\|^4+\|y_t z_t^\top\|_F^2,\qquad c_0=0,\\
 W_{t+1}&=R_{t+1}\left[W_t+(y_t-W_tz_t)z_t^\top/c_t\right],\\
 D_{t+1}&=R_{t+1}(D_t+W_t).
\end{aligned}                                                     \tag{9}
$$

Skip the fraction at zero scale. This is a square-loss correction, a running average and a projection back into the stored space. The two squared row sizes bound the linear and constant coefficients of the affine gradient. Accumulating them in $c_t$ makes each individual homogeneous factor nonexpansive and each injection bounded by one. The averaging lag of one row in (9) simplifies the proof. There are $2rd$ stored coefficients, one count and one more scale in addition to (1), plus a pending input if needed. All multiplications by $R_t$ use its $r$ columns. **The expected shortfall against the best fixed rank-$r$ predictor fitted after all $T$ rows is $O(\ln(1+T))$.**

### 6. The unaveraged map stays bounded

For every fixed finite $p\ge1$ we have

$$
 \|W_t\|_p=O(1),\quad
 \|W_{t+1}-W_t\|_p=O(t^{-1/2}),\quad
 \|c_t-c_{t-1}\|_{L^p}=O(t^{-1/2}).                                 \tag{10}
$$

Here is the contraction needed for the first claim. On an interval let $a_j=z_j/\sqrt{c_j}$, $B=\sum_j\|a_j\|^2$, $\mu=\lambda_{\min}(\sum_j a_ja_j^\top)$, and evolve a column $v_j=(I-a_ja_j^\top)v_{j-1}$. Since $\|a_j\|\le1$,

$$
 D=\sum_j(a_j^\top v_{j-1})^2\le\|v_0\|^2-\|v_h\|^2,\qquad
 \max_j\|v_j-v_0\|\le\sqrt{BD}.
$$

The triangle inequality for the vector of inner products gives
$\sqrt\mu\|v_0\|\le(\sum_j(a_j^\top v_0)^2)^{1/2}\le(1+B)\sqrt D$.
Thus the product of right factors on the interval has operator norm at most
$\sqrt{1-\mu/(1+B)^2}$. The left factors $R_{j+1}$ can only reduce the norm of the homogeneous product.

Once again use $[n,4n)$ with full blocks of length $\lfloor\sqrt n\rfloor$. Except on an event whose probability is $O_a(n^{-a})$ for every fixed $a$, $c_j\asymp\sqrt n$ on the epoch, every full block has $B\le C$, $\mu\ge c>0$, and its sum of injections $\sum_j\|y_j z_j^\top\|_F/c_j$ is bounded. Indeed the quartic scale comparison follows as in section 1. The block sums of $z_jz_j^\top$ and $\|y_j\|^2$ differ from their means by $O(n^{1/4})$ in each fixed moment norm. Apply a high moment bound at a sufficiently small constant times $\sqrt n$ and take a union over blocks. Positive definiteness of $\Sigma_z$ gives the lower bound on $\mu$. Cauchy–Schwarz gives the bound on injections. A partial final block can be covered by a full block ending at the end of the epoch.

Each full block therefore contracts by a fixed factor below one and adds a bounded amount. Since always $\|W_n\|_F\le n$, by $2n$ the initial contribution is bounded. The same linear deterministic bound on the exceptional event proves the first part of (10). The other two follow from (5), Hölder, (9), and dividing the increment in $c_t^2$ by $c_t+c_{t-1}$. On the exceptional event use the deterministic injection bound, $\|I-a_ja_j^\top\|_{\rm op}\le1$ and $0\le c_t-c_{t-1}\le(c_t^2-c_{t-1}^2)^{1/2}$.

### 7. The change of coordinates costs a product of two errors

Multiply (9) by $c_t$ after subtracting $W_t$. Since $W_t=R_tW_t$,

$$
 c_t(W_{t+1}-W_t)
 =c_t(R_{t+1}-R_t)W_t
   +R_{t+1}(y_t z_t^\top-W_t z_t z_t^\top).
$$

In $L^p$ the left side sums to $O(\sqrt T)$ by summation by parts and (10). The first term on the right sums to the same order by (5). Replacing $R_{t+1}$ in the last term by $R_t$ costs $O(\ln(1+T))$ in total. Use (3) on the joint second moments of $(z_t,y_t)$, with predictable coefficients $R_t,W_t$ and (10). We get

$$
 \left\|\sum_{t\le T}(R_t K-W_t)\Sigma_z\right\|_p=O(\sqrt T),
 \qquad
 \left\|\sum_{t\le T}(W_t-H_*)\right\|_p=O(\sqrt T).                \tag{11}
$$

The second bound follows by invertibility and summing (5). The martingale calculation still applies to singular joint covariances by taking the centered quadratic forms in $h_t$.

The sum in (11) would be a dense matrix. The compressed sum in (9) has $\|D_t\|_p=O(t)$ by (10). Its error **inside the wanted space** is small because $D_t+W_t$ lies in the old space. Exactly,

$$
 P_* (D_{t+1}-D_t-W_t)
 =-(P_*-R_{t+1})(I-R_{t+1})(R_t-R_{t+1})(D_t+W_t).
$$

The right side has $L^p$ norm $O(t^{-1/2})$ by (5) and Hölder. Also $\|(I-P_*)D_t\|_p=O(\sqrt t)$ since $D_t=R_tD_t$. Summing and using (11) gives

$$
       \|H_t-H_*\|_p=O(t^{-1/2}),\qquad
       \|H_{t+1}-H_t\|_p=O(t^{-1}).                               \tag{12}
$$

For the last estimate divide the update of $D_t$ by $t$ and use (5) and (10). In particular the read converges almost surely, even if it begins orthogonal to the right answer.

### 8. From the stationary square to the actual record

For a fixed map $H$ of rank at most $r$, take any rank-$r$ projector $R$ containing its range. The stationary excess in **squared** units is

$$
 E\|y-Hz\|^2-E\|y-H_*z\|^2
 =\|(H-RK)\Sigma_z^{1/2}\|_F^2+\langle P_*-R,S\rangle_F .           \tag{13}
$$

At $(H_t,R_t)$ the right side has expectation $O(1/t)$ by (5) and (12). To evaluate on the actual, serially correlated record, write the excess as a linear functional of the joint row outer product. The coefficients are linear and quadratic in $H_t$. They are predictable with $L^2$ changes of order $1/t$. As in section 4, the centered part has expected sum $O(\ln(1+T))$ after summing by parts in the Poisson term. This step needs the slow change of the **issued** read. Using the fast correction alone does not give it.

Finally put $v=\|H-H_*\|_F$. By the gap and the lower eigenvalue of $\Sigma_z$, (13) is at least $c v^2$ uniformly, since $v\le\|H-RK\|_F+\|R-P_*\|_F\|K\|_{\rm op}$. Write $Z$ for the norm of the centered sum of joint outer products. The deviation of the cumulative excess from $T$ times (13) is at most $C Z(v+v^2)$ simultaneously for all $H$, by expanding the square around $H_*$. On $CZ\le cT/2$ the empirical gain over $H_*$ is at most $C' Z^2/T$ by completing the square. This has bounded expectation by (3). The complementary event has probability $O(1/T^2)$ by the fourth moment estimate. There, bound the gain by the total square of $H_*$, which has $L^2$ norm $O(T)$. The expected hindsight improvement is still bounded. This proves the claim for the half-square loss as well.

**An essential restriction.** In a scalar-input example take $y=(z,2\eta)$, $z,\eta$ independent standard normal, independent rows and $r=1$. The second answer has higher variance and no predictable part. Running (1) on these answers converges to the second direction. Projecting every read there costs at least $1/2$ a turn in the limit against the rank-one predictor $(z,0)$. This is a linear loss even though the input has no conditioning problem. A belief about what is predictable is essential when different outputs have different irreducible errors. No forecast in these bounds changes which input or label arrives.

### 9. How much the bound says about one life

For each of the three rules and each fixed $1\le p<\infty$, let $\mathcal R_j$ denote the **realized** cumulative shortfall to the best fixed comparator on the first $j$ rows. Then

$$
                \left\|\max_{1\le j\le T}|\mathcal R_j|\right\|_{L^p}
                      =O(\ln(1+T)).                                \tag{14}
$$

An adaptive reader can beat the best fixed comparator, so the absolute value matters. To prove (14), first compare with the best stationary choice. In the projection case the functional of the centered row has coefficient proportional to $P_*-R_t$. In the prediction case subtract the coefficients of $H_*$ from those of $H_t$. These differences have $L^{2p}$ size $O(t^{-1/2})$ and increments $O(t^{-1})$ in the same norm by (5), (7)–(8) or (12). For (6), use $H_t=R_t K+E_t$ and $\|E_t\|_{2p}=O(1/t)$. Take $p>2$, which suffices for smaller moments too. The maximal martingale sum in (3) now has $L^p$ size $O(\sqrt{\ln(1+T)})$ by the sum of the squared coefficient bounds. The Poisson variation sums to $O(\ln(1+T))$ in $L^p$. The maximum of the endpoint products is bounded in $L^p$ by summing $O(t^{-p/2})$ for their $p$th moments. The stationary excess sums to $O(\ln(1+T))$ by the squared-error estimates.

For hindsight, over each $n\le j<2n$ the maximum of the centered second-moment sums is $O(\sqrt n)$ in every fixed moment norm by the maximal argument of section 1. The projection improvement therefore has bounded $L^p$ norm on that interval, by section 4. For regression use section 8 with that maximum in place of $Z$ and $n$ in place of $T$ in the lower quadratic term. The exceptional event has probability $O(n^{-2p})$ by the $4p$ moment, and the cumulative comparator square through $2n$ has $L^{2p}$ size $O(n)$. The improvement again has bounded $L^p$ norm. Summing over dyadic intervals proves (14).

In particular for every $\epsilon>0$, along almost every record
$|\mathcal R_T|=O(\ln T\,(\ln\ln T)^\epsilon)$ as $T\to\infty$.
Use (14) at $T_j=2^{2^j}$, Markov's inequality with $p>1/\epsilon$ and Borel–Cantelli at the thresholds $2^j j^\epsilon$. The maxima bridge successive endpoints. This is a statement about actual running pay on one exogenous record. The laws and the constants can differ substantially in how long the initial learning takes.
