# One pass for shown answers

*30 December 2026 UTC, item 324. Analytic proof. The dimension is fixed in the bound.*

## What is settled

There is a deterministic write with **$rM+1$ persistent real numbers** that sees each answer once. For stationary Gaussian linear dynamics with nonsingular innovations, it loses at most $C\sqrt T$ in expected projection pay against the best fixed $r$ directions. From any fixed initial subspace its stationary shortfall tends to zero almost surely. Unknown rotations, several time scales, and ties at the cutoff are allowed. $C$ can depend badly on the law, the dimension, and the separation between distinct eigenvalues.

The result concerns one part of 324. A shown vector $x_t\in\mathbb R^M$ reveals the payoff of **every** possible projector $P$ on that row,

$$
                 j_t(P)=\tfrac12 x_t^\top P x_t .
$$

The current $P_t$ must be set before $x_t$ is shown. We charge both the pay in that order and the stationary subspace value used in 324. At the end I give the extra condition for this to pay for a predictive memory. Showing the wanted answers alone does not always give the required row of evidence.

### Known results and the restriction here

This is a subspace version of Oja's update. [Henriksen and Ward, Algorithms 1–2](https://arxiv.org/pdf/1905.12115) use accumulated squared gradient norms, separately by column in higher rank. Here the accumulator uses the squared operator norm of the **whole** observed gain. It is unchanged by a change of basis inside the memory. [Kumar and Sarkar](https://proceedings.neurips.cc/paper_files/paper/2023/hash/cbb1fa8e7f515e796cda6621a703492f-Abstract-Conference.html) analyze leading-vector estimation under reversible Markov dependence.

An existing result covers arbitrary bounded oblivious gains if one allows a random start, a random fixed step and a given horizon. [Buzaglo, Garber, Hazan and Shamir, Theorem 4](https://arxiv.org/pdf/2612.21107) give $O(\sqrt{rT(1+\ln(M/r))(1+\ln T)})$ expected regret for positive semidefinite gains of trace at most one fixed independently of the reader. Their cost is $O(rM)$ real numbers. Their step and start are outside the conditions here. Our analysis uses the genuine variation of the shown rows to leave a wrong invariant space. There is no draw at birth, no deliberate disturbance and no block length in the write.

## Law and write

Let $x_t=\Gamma x_{t-1}+\xi_t$ be stationary, with spectral radius of $\Gamma$ below one and independent centered Gaussian innovations with positive definite covariance. Write $\Sigma=E x_tx_t^\top$, $\Lambda=\sum_{i=1}^r\lambda_i(\Sigma)$ in decreasing order. Let $U_t$ be an orthonormal $M$ by $r$ frame, $P_t=U_tU_t^\top$, $1\le r\le M$. Start with any fixed frame and $b_0=0$. On seeing the answer write

$$
 A_t=x_tx_t^\top,\qquad b_t^2=b_{t-1}^2+\|x_t\|^4,\qquad
 U_{t+1}=\operatorname{orth}\big[b_t U_t+x_t(x_t^\top U_t)\big].
 \tag{1}
$$

Keep the frame unchanged if $b_t=0$. The step is $1/b_t$. For polar orthonormalization the new frame maximizes

$
 \langle A_t U_t,V-U_t\rangle_F-\frac{b_t}{2}\|V-U_t\|_F^2
 \qquad (V^\top V=I_r).
$

Expanding the square reduces the maximization to the polar factor of $(b_tI+A_t)U_t$. Thus the row slope used is exactly the slope of $j_t$. The scale is the observable minimizer over $b>0$ of $b+\sum_{s\le t}\|A_s\|_{\rm op}^2/b$ when that sum is positive. This balances scale and cumulative second-order error in the same units as pay. The normalization has a proof. Other scales may work too. The subspace path is unchanged if every answer is multiplied by the same nonzero scalar. A rank-one orthonormalization costs $O(rM)$ arithmetic operations. For example, for $D=U+x(x^\top U)/b$, $D^\top D=I+(2/b+\|x\|^2/b^2)(U^\top x)(U^\top x)^\top$. Multiplying $D$ on the right by its Gram inverse square root is another rank-one update. The full $A_t$ need never be stored.

For $L(P)=\Lambda-\operatorname{tr}(P\Sigma)$ the claims are

$$
\begin{aligned}
 E\sum_{t=1}^T L(P_t)&\le C\sqrt T,\quad L(P_t)\longrightarrow 0\quad\text{almost surely},\\
 E\left[\max_{\operatorname{rank}P=r}\sum_{t=1}^T j_t(P)
       -\sum_{t=1}^T j_t(P_t)\right]&\le C\sqrt T .
\end{aligned}\tag{2}
$$

All projectors in these formulas are orthogonal. No convergence of the choice of basis is claimed. When $\lambda_r>\lambda_{r+1}$, the first line implies convergence of the projector itself.

## Proof

The first problem is entry. At an incorrect invariant subspace the mean tangent can be zero. The next few actual rows give a quantitative lower bound on overlap with the directions that grow over the rest of an interval. The second problem is retention. After entry, the expected squared error of the small changes over the interval suffices.

### 1. Medium intervals of a Gaussian record

Fix a large integer $n$. Work on $[n,4n)$ and use contiguous blocks of length $h=\lfloor\sqrt n\rfloor$, starting at $n+r$, with at most one final shorter block. The intervals in this proof are never read by (1).

Write $Y_t=A_t-\Sigma$. Uniformly over $t\in[n,4n)$,

$$
                c\sqrt n\le b_t\le C\sqrt n                       \tag{3}
$$

except on an event of probability $O(1/n)$. Indeed the mean of $\sum_{j\le s}\|x_j\|^4$ is a fixed positive multiple of $s$ and the variance is $O(s)$. In the Gaussian expansion of the covariance of the two quartics every surviving term has a cross-time factor, decaying geometrically since $\Gamma$ is stable. Apply Chebyshev at the two ends and use monotonicity.

For block $j$ let $H_j=1+\max_{u\text{ in block}}\|\sum_{t\text{ through }u}Y_t\|_{\rm op}$ where the sum starts at that block. We need

$$
 E H_j^2\le C h,\qquad
 \Pr(\max_j H_j>\delta\sqrt n)\le C_\delta/n                       \tag{4}
$$

for each fixed $\delta>0$. For the first, put
$D_t=\sum_{v\ge1}\Gamma^vY_t(\Gamma^\top)^v$.
Then $Y_t+D_t-D_{t-1}$ has conditional mean zero given the past. Apply the martingale maximal inequality entrywise to the sum, and bound the squared maximum of the endpoint terms by the sum of their squares. For the second, any entry on an interval of length $s$ is a centered Gaussian quadratic form. The stacked covariance has bounded operator norm by summability of the time covariances. On diagonalizing, the form is $\sum_\nu a_\nu(Z_\nu^2-1)$ with independent standard normals, $\max|a_\nu|\le C$ and $\sum a_\nu^2\le Cs$. Its eighth moment is $O(s^4)$ by expansion, since no singleton survives. There are $O(n)$ block prefixes. A union bound at $\delta\sqrt n$ proves (4). Constants throughout may change from line to line.

Set $\eta_t=1/b_t$, $B_t=I+\eta_t A_t$ and multiply in time order with later factors on the left. On (3) and the small-error event in (4), every prefix $I$ of block $j$ satisfies

$$
 \left\|\prod_{t\in I} B_t-\exp\left(\Sigma\sum_{t\in I}\eta_t\right)\right\|
 \le C H_j/\sqrt n .                                             \tag{5}
$$

To see this, $\sum_I\eta_t\|A_t\|\le C$ because $A_t$ is positive semidefinite and its trace sums to at most $h\operatorname{tr}\Sigma+M H_j$. Hence both the partial products and their total variation in operator norm are bounded. This also holds with $\Sigma$ in place of $A_t$. Subtract the products by replacing one factor at a time. Each summand is $C_t\eta_t Y_t E_t$ with a suffix product on the left and a prefix product on the right. The linear maps $X\mapsto C_t\eta_t X E_t$ have supremum norm and total variation $O(1/\sqrt n)$ by the monotonicity of $\eta_t$. Summation by parts gives (5) up to replacing the product for $\Sigma$ by its exponential. That costs $O(\sum_I\eta_t^2)=O(1/\sqrt n)$.

### 2. Which volumes grow

Use the $r$th exterior power only for the proof. A frame gives a unit decomposable vector $u$, its wedge of columns. The induced action $\bigwedge^r B$ maps a volume to the volume after the write. Renormalizing its image gives the new frame up to an irrelevant orientation. The **additive** operator $S=\Sigma^{[r]}$ acts by applying $\Sigma$ in each slot and adding the results. Its eigenvalues are the sums of $r$ different eigenvalue positions, and
$\langle u,Su\rangle=\operatorname{tr}(P\Sigma)$. Let $E$ be its entire top eigenspace. If there is no lower eigenvalue, $L=0$ everywhere and only the last section of the proof is needed.

For a prefix of duration $z=\sum_I\eta_t$, divide its exterior product by $e^{\Lambda z}$. By (5) it differs from $e^{(S-\Lambda I)z}$ by at most $\epsilon_j=C H_j/\sqrt n$. Taking the exterior power preserves this estimate up to a fixed constant because the matrices are bounded. The reference map is the identity on $E$. Its norm on $E^\perp$ is at most one on any prefix, and at most some $q<1$ on a full block. Indeed the full duration is bounded below by (3), and the separation from $\Lambda$ to the next *distinct* eigenvalue is positive.

For a unit $u$ let $a(u)=\|\Pi_{E^\perp}u\|/\|\Pi_Eu\|$, infinite for zero denominator. When $a\le1$ the next ratio over a full block satisfies

$$
 a'\le \frac{q a+\sqrt2\,\epsilon_j}{1-\sqrt2\,\epsilon_j}
       \le q' a+C\epsilon_j,\qquad q'<1 .                         \tag{6}
$$

On prefixes the bound is $a+C\epsilon_j$. By choosing the regularity event with sufficiently small fixed $\delta$, (6) preserves $a\le1$ at every full block end. The parameter $\delta$ is a proof constant only.

There is a growth deficit before entry. If $a>1$ at a block start, the normalized volume factor is at most
$\sqrt{(1+q^2)/2}+\epsilon_j$.
A reference starting in $E$ stays in $a\le1$, and the norm of its projection on $E$ loses a factor at worst $1-\sqrt2\,\epsilon_j$ at that block. Thus with $\delta$ small the ratio of the former factor to the latter is at most a constant $q_0<1$. If a trajectory stays outside at the starts of the first $m$ full blocks, its volume growth on those blocks is at most $q_0^m$ times the largest possible growth. It remains to exclude an exponentially small initial overlap with that growth.

### 3. The first $r$ rows let any initial frame enter

Let $m=\lfloor(n-r)/h\rfloor$, so $m\asymp\sqrt n$. Let $F$ be the product on these $m$ blocks, and $B$ the product on the first $r$ rows of the epoch, $n,\ldots,n+r-1$. Take a maximizing right singular $r$-frame of $F$ by the singular value decomposition. Denote its unit wedge by $w$. Ties can be settled measurably. For the entering frame $u_n$ put

$$
         p=\langle w,(\bigwedge^r B)u_n\rangle .
$$

The volume of $F B$ on $u_n$ is at least $\|\bigwedge^r F\||p|$. The first $r$ factors increase any volume by at most $2^r$, since $\|x_t\|^2/b_t\le1$ and each factor changes only one direction. Failure to enter at the starts just considered therefore implies

$$
                     |p|\le 2^r q_0^m .                           \tag{7}
$$

Here is the needed small-overlap inequality, uniform over predictable starting frames. With $\ln^- x=\max(0,-\ln x)$,

$$
                    E(\ln^-|p|)^2=O(1+\ln^2 n).                    \tag{8}
$$

Condition on the rows in $x_1,\ldots,x_{4n-1}$ outside $[n,n+r)$ and then on the lengths of those $r$ rows. This fixes $u_n$, all the scales, $F$ and $w$. Before conditioning on lengths the joint conditional Gaussian of that block has mean $m_0$ and precision of bounded norm. This follows by expanding the Gaussian transition density in the interior variables, whose quadratic part is bounded by a constant times the sum of squares. No reversibility is needed. Consequently the conditional angular density relative to $r$ independent uniform directions is bounded by $e^K$ with
$K=C(\|m_0\|^2+\sum_{i=n}^{n+r-1}\|x_i\|^2)$.
This follows by bounding the range of the log density at fixed lengths. $E K^2=O(1)$ by conditional Jensen.

Write $d_i=\|x_i\|^2/b_i$ on these rows. For independent uniform directions we have

$$
             E_{\rm unif}|p|^{-1/4}\le C_{M,r}\prod_i(d_i/2)^{-1/4}.       \tag{9}
$$

To prove it use principal orthonormal bases $u_i,v_i$ for the entering and the maximizing subspaces, with $\langle u_i,v_j\rangle=c_i{\bf1}_{i=j}$ and $c_i\ge0$. Represent the uniform directions by normalizing independent standard Gaussian vectors $z_i$. The scalar $p$ is a determinant. Each factor changes the exterior product by a term linear in the rank-one matrix $z_i z_i^\top/\|z_i\|^2$, since two columns in its image are dependent. Thus multiplying by $\prod_i\|z_i\|^2$ gives a homogeneous quadratic in each vector separately. Choose the first coordinate axis of vector $i$ along $(u_i+v_i)/\|u_i+v_i\|$. These axes are mutually orthogonal in the original space. The coefficient of the product of all first coordinates squared has magnitude
$\prod_i[c_i+(1+c_i)d_i/2]\ge\prod_i(d_i/2)$
by evaluating at these axes.

For a scalar standard normal $Z$ and any quadratic of leading coefficient $A\ne0$,
$E|AZ^2+BZ+C|^{-1/4}\le C_0|A|^{-1/4}$.
Factor over the complex numbers, use the real parts of the roots and Cauchy–Schwarz. The supremum over $v$ of $E|Z-v|^{-1/2}$ is finite by the bounded density. Integrate the first coordinates successively. The final leading coefficient is the one just bounded. The radial and angular factors are independent, and the negative radial moments are finite and positive. This proves (9).

For the conditional law, (9) gives a tail at $u$ for $\ln^-|p|$ bounded by $\min(1,e^{K+C+\frac14\sum_i\ln(1/d_i)-u/4})$. Integrating this tail costs the **square of the logarithmic shift**. The expectation of $\ln^2(1/d_i)$ is $O(1+\ln^2 n)$ since the Gaussian length has a finite squared log and $E b_i^2=O(n)$, the latter giving an exponential upper tail for $\ln^+(b_i/\sqrt n)$. This proves (8). No assumption that the later product is independent of the initial rows was made.

### 4. Price after entry

By (7) and (8) the probability of no entry by $2n$ on the regularity event is $O((1+\ln^2 n)/n)$. Include the failure probabilities in (3)–(4). Once inside, square and sum (6), using the summable geometric series for $q'$. At full block starts from entry onward,

$$
 \sum_j a_j^2\le C\left(1+\sum_j\epsilon_j^2\right).
$$

Each block has at most $h$ turns and the prefix bound also holds. Since $L(P)\le \|\,\Lambda I-S\,\|a^2$, the sum of losses over $[2n,4n)$ on this event is bounded by $C h(1+\sum_j\epsilon_j^2)$. By (4) the expected sum of these squared errors before any restriction to the event is $O(1)$. On failure the charge is at most $2n\Lambda$. The expected total is $O(\sqrt n)$, including $O(1+\ln^2 n)$ for failures. Sum over powers of two, absorbing a finite initial segment. This proves the first bound in (2).

For convergence, apply the same estimates on dyadic intervals. The failure probabilities are summable. The maximum prefix error tends to zero almost surely by (4) for every fixed positive rational tolerance. Entry by $2n$ and another order $\sqrt n$ contractions before $3n$ force the ratio to vanish uniformly on $[3n,4n)$. For coverage of every late time, use $m=\lfloor(n/2-r)/h\rfloor$ instead in (7). This still gives $m\asymp\sqrt n$, and leaves order $\sqrt n$ contractions before $2n$. Thus $L(P_t)\to0$ almost surely.

### 5. Actual rows and hindsight

The state can be correlated with the next answer. For a predictable projector,

$$
 E\sum_{t\le T}\langle P_t,Y_t\rangle
 =E\left[\langle P_1,D_0\rangle-\langle P_T,D_T\rangle+
         \sum_{t<T}\langle P_{t+1}-P_t,D_t\rangle\right].           \tag{10}
$$

Use the martingale from section 1, with the Frobenius inner product. The projector change in (1) is bounded by $C\min(1,\|x_t\|^2/b_t)$, since the update leaves all but at most one direction in the frame fixed. Where $b_t\ge c\sqrt t$, the expected absolute summand in (10) is $O(1/\sqrt t)$ by the moment bounds. On the complement use Cauchy–Schwarz and (3). Thus (10) costs $O(\sqrt T)$. Also $E\|\sum_{t\le T}Y_t\|_{\rm op}=O(\sqrt T)$ by the same martingale. Selecting the best fixed projector after seeing the rows improves the stationary benchmark by at most $r$ times this expected norm. This proves the second part of (2).

## When it is a memory for pay

* **Exact implementation.** Suppose that just after use $t-1$ the full wanted vector $x_{t-1}$ is shown, that the known carry $v_{t-1}=\Gamma x_{t-1}$ is available then, and that the fresh contribution $\xi_t$ is available before use $t$. After (1) keep the $r$ numbers $U_t^\top v_{t-1}$. Adding $U_t^\top\xi_t$ yields the exact projected answer on the next row. Half squared pay against $x_t$ differs from $j_t(P_t)$ by a common level. This covers a known scalar carry with an unknown full spatial covariance. A dense unknown $\Gamma$ is **not** supplied by the subspace proof. Any additional parameters used to produce $v$ have to be counted. In the diagonal case of 324 the known carries cost at most $M$ numbers.
* **A linear-price counterexample to using the answer alone.** Let $X_t=\pm1$ be fresh and fair, and after each forecast reveal $Y_t=hX_t$ for a fixed unknown sign $h$. The law of the stream of shown answers is identical for both signs. The best output projection has rank one and captures everything. A state computed from past answers $Y$ alone, with no previous input, forecast or loss retained, has no information about the sign, even with infinitely many rows. For a uniform sign its half-square excess against the reader told the sign is at least $1/2$ every turn. The pair $X,Y$ identifies the sign in one use. In general the direction of the desired output and the map that produces it from what was in hand are different unknowns.
* **A failure of (1) without excitation.** If the answer is always along one of two coordinate axes, the first axis is invariant under every update. Starting there gives linear loss when the second has larger second moment. This also holds with a positive definite covariance. The proof uses full angular support and quantitative small-overlap control.
* **What is counted.** This is a bound in real numbers for a known scoring geometry, exogenous Gaussian rows and the best fixed linear space. It does not convert the same number of finite bits into these real numbers. Nor does it give an exact additive sufficient statistic for all possible future uses. The product in (1) depends on row order. Memory for the last unknown, and the cost of learning what makes effects recur, remain separate issues.

## Learning the map as well as the space

There is a case in which the answer map itself is unknown and this same write still works. Before use $t$ see $z_t\in\mathbb R^d$. After the forecast see the answer $y_t=K z_t\in\mathbb R^m$ for one fixed unknown matrix. Suppose $z_t$ is a stationary stable Gaussian autoregression as above with covariance $I$. In particular, fresh standard Gaussian inputs work. The loss is $\tfrac12\|\hat y_t-y_t\|^2$. Compare with the best fixed linear map of rank at most $r\le d$.

Apply (1) to the **pairs** $x_t=(z_t,y_t)$. Fill any unoccupied columns by orthogonalizing the first independent pairs. The first $r$ suffice almost surely. The first $r$ forecasts can use the part already filled, including the zero forecast with no columns. Write the stored frame as a pair of matrices $[B;C]$. Issue the linear forecast

$$
             \hat y=C(B^\top B)^{-1}B^\top z .                    \tag{11}
$$

There is no fitted model of the unobserved entries of $K$. Computing (11) directly costs $O(dr^2+r^3+mr)$ operations. The same coefficients that combine the inputs combine the answers. All linear combinations of exact pairs are exact pairs. In particular $C=KB$ for the entire life and (11) is exactly $K P_B z$ where $P_B$ projects onto the columns of $B$. The inverse is safe in exact arithmetic since $B^\top B\succeq I/(1+\|K\|^2)$.

Let $D=I+K^\top K$. The map $J=[I;K]D^{-1/2}$ is an isometry onto the graph. Hence (1) in that graph is exactly (1) in $d$ dimensions on $D^{1/2} z_t$ with full covariance $D$. This is a change of coordinates in the proof. The writer never needs $J$ or $D$. Its intrinsic frame is $V=D^{1/2}B$. The best rank-$r$ input projector is the top projector of $D$, and

$$
  0\le \Lambda_r(D)-\operatorname{tr}(P_B D)
      \le \kappa(D)\big[\Lambda_r(D)-\operatorname{tr}(P_V D)\big]. \tag{12}
$$

Indeed $B=D^{-1/2}V$, and the perpendicular space to $B$ is $D^{1/2}V^\perp$. In an eigenbasis of $D$ each diagonal entry of $P_B$ is bounded above by $\kappa(D)$ times its counterpart in $P_V$, by the projector formula and the lower bound on the Gram matrix. The same bound holds for their complements. With threshold $\lambda_r(D)$ the gap is a sum of positive eigenvalue differences times the missing diagonal entries above the threshold and the retained ones below it. This proves (12), including ties.

The expected excess *on a stationary input independent of the fitted frame* is half the left gap of (12). For actual correlated inputs, apply (10) to the input process and the predictable matrix $(I-P_B)K^\top K(I-P_B)$ in the squared loss. Its changes are bounded by a law-dependent constant times the frame projector changes. For example, use $P_B=B(B^\top B)^{-1}B^\top$, align consecutive orthonormal frames by principal vectors, and use the uniform bound on the inverses. Thus the correction is $O(\sqrt T)$ again. Even the best fixed rank-$r$ predictor in hindsight can improve on the stationary optimum by only $O(\sqrt T)$ in expectation. Its predictions live in some output space of dimension at most $r$, so the empirical minimum is the sum of discarded eigenvalues of $\sum y_ty_t^\top$ divided by two, attained by projecting $K$ onto that space. The covariance fluctuation of $y$ is bounded by that of $z$ times $\|K\|^2$.

The expected cumulative excess is therefore $O_{K,\mathrm{law},d,m,r}(\sqrt T)$, and the stationary prediction gap tends to zero almost surely. The memory uses $r(d+m)$ numbers for the pairs, one scale and one pending input of length $d$ until the answer. This last charge is essential to the statement. A separate restriction to $r$ fresh numbers across the label gap is a different question. If the pair is complete in one row there is no pending record between rows.

The pair objective is a surrogate with the correct stationary optimum here. It is not the exact row loss of (11). For $K=0$ all these predictions are perfect although (1) keeps changing. The identity $C=KB$ is strong. Noise in the answers can destroy it. For scalar $z$ and $y=z+\eta$ with independent centered standard Gaussian $\eta$, the covariance of $(z,y)$ is $[[1,1],[1,2]]$. Its leading slope is $(1+\sqrt5)/2$ while the least-square slope is $1$. Even the exact population pair subspace then gives the wrong linear answer. In a body with unknown delayed uses one must first show how to obtain the pairs.

## A distinction that changes measured pay

Take two independent stationary unit-variance Gaussian habits with common carry $\gamma$ and one available coordinate. Every fixed choice has explained square $1$. After seeing both answers, carry the index $I$ of the larger absolute value and that one value into the next turn. The fresh innovation then gives the exact selected coordinate. For this rule the next explained square is

$$
 E x_{t+1,I}^2=(1-\gamma^2)+\gamma^2 E\max(x_{t,1}^2,x_{t,2}^2)
              =1+2\gamma^2/\pi .
$$

The difference of squares is the product of two independent $N(0,2)$ variables. Half its mean absolute value is $2/\pi$. This includes the very first selection by accumulated squares in 324. That calculation would charge zero gap to a fixed-coordinate ceiling. The actual next pay beats the ceiling by $\gamma^2/\pi$ in half-square units. The index itself costs one bit and the selector is nonlinear in the past. The fixed linear ceiling remains correct for its stated class.

Thus the addition of evidence over rows solves the **fixed projection** problem. For a changing projection (10) is the correction that decides whether the same price transfers to pay in time order. For an arbitrary rapidly changing selection it need not be sublinear. The order of two rows can matter even if their sum of outer products is unchanged.

The sign of the correction holds at **every** finite age in the shown arm of `hold_by_evidence_v1.py`. Set $F_i=E x_{t,i}^2$, let $I_t$ be the indices of the $r$ largest cumulative squares, and suppose the Gaussian habits are independent. Then

$$
 E\sum_{i\in I_t}(x_{t+1,i}^2-F_i)
   =\sum_i\gamma_i^2\,E[{\bf1}_{i\in I_t}(x_{t,i}^2-F_i)]\ge0 .
$$

For $0<r<M$, positive innovation variances and any nonzero carry, this is strict. Condition on all other habits. Inclusion of $i$ means that its historical squared norm exceeds a fixed positive finite threshold. In a diagonal basis of its length-$t$ Gaussian history this norm is $\sum_j\lambda_j Z_j^2$. Conditional on the independent $Z_j^2$, the mean of its last square is $\sum_j\lambda_j Q_{tj}^2 Z_j^2$, where $Q$ is the eigenvector matrix. Each squared coordinate has positive covariance with the threshold event, by conditioning on the other squares and using the positive probability of a nontrivial threshold. At least one coefficient of the last square is positive. This proves the claim. The reported stationary gaps and frequencies of choosing the best set retain their stated meanings. Expected next-row losses would be smaller, before the conventional factor of one half.
