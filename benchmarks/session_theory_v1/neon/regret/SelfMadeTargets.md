# Which directions survive a self-made target?

*30 December 2026 UTC. Item 325 with a moving read. Fixed behavior and exogenous visits throughout.*

A write taught on its own one-step answer can converge to the wrong space **from every generic start**, even though the same write taught on later pay finds the right space. Two kinds of return, one number in the read and two turns suffice. The issue is how often a distinction will matter.

There is a positive case as well. For the family in section 3 the actual expected shortfall against the best fixed rank-$r$ read is
$$
 \frac n2\left(\sum_{i\in B}w_i-\sum_{i\in A} w_i\right)+O(1)
                                                                  \tag{1}
$$
over $n$ episodes. $A$ ranks how much each answer pays on the row that reveals it. $B$ ranks how much that answer matters over **all the rows where it is needed**. With separated cutoffs the price is bounded for all time exactly when the sets agree. The space and the read are learnt together in one pass.

A single running sum recovers the missing uses. [One scalar pay per row](DelayedRead.md) extends the idea to unknown, mixed directions, with $O(r(M+d))$ numbers and logarithmic expected cost under its conditions.

## 1. What can really look perfect

In a program of bounded duration let $V$ be the vector of mean remaining pays on the full record, including the current situation. A zero **full** residual in conditional mean at every reachable record and a zero terminal forecast imply $V$ exactly by backward induction. The bound can be on a stopping time. Almost sure termination on its own is insufficient. For example with zero pay and a fair coin, stop at the first head. Forecast $2^j$ after $j$ tails and zero at the stop. The forecast doubles or vanishes, so its conditional change has mean zero, despite the true value being zero. On a single realized record a zero pathwise residual and terminal anchor fix the realized return. These observations do not say whether different records should be merged. If the residual vanishes only conditional on a retained variable, even the zero forecast can be exact by that test. Take a fair sign shown, then forgotten before a single use, with that sign as the pay. The conditional mean given the blank state is zero. The missing distinction costs $1/2$ in half-square units.

Consider instead a **fixed output space** with orthogonal projector $P$ at every age and a read that has enough input information to fit the projected conditional equation. Its unique solution is $PV$, since projection commutes with conditional expectation and $P^2=P$. Write $r$ for vector pay, $V'$ for the full mean after the current row, and $x_P=r+PV'$ for the sampled target. Then

$$
      (I-P) E[x_Px_P^\top] P=(I-P) E[r(r+V')^\top]P .             \tag{2}
$$

This follows path by path before expectation. [SelfTarget.lean](SelfTarget.lean) proves the matrix identity and the two-type tangent signs and optimality comparison below. It is the tangent in the subspace update of [item 325](ShownDirections.md). On the side outside the space only **immediate pay** remains. The desired stationary tangent for the mean answer would have $E[VV^\top]$ between the projectors. With conditional mean targets (2) instead has $E[\bar r V^\top]$, where $\bar r$ is the conditional mean pay. All expectations here can also sum over positions of an episode.

For example, equality of the middle matrix to $\alpha E[VV^\top]+\beta I$ for some $\alpha>0$ gives the same field up to scale. Symmetry and the same strictly ordered leading eigenspace suffice for the same attracting space in the population flow. These are *field* statements. A proof that the reader tracks its moving target is still needed. The next example supplies one.

## 2. A wrong space that wins its own test

Take independent episodes, equally likely to be of either type. At the start draw a fair sign $s$. The input is $s e_i$ at every use in type $i$. The next input on exit is zero. The output has two coordinates.

| Type | Pay sequence | True remaining answer at each use |
|---|---|---|
| 1 | $a s e_1$ | $a s e_1$ |
| 2 | $0,\ s e_2$ | $s e_2$ |

Take $a^2=3/2$. Evaluating rank one in half-square units, keeping the first coordinate loses $1/2$ an episode. Keeping the second loses $3/8$. At the first coordinate the nonterminal target of type 2 is exactly zero. The sum of target outer products in expectation is $\operatorname{diag}(3/4,1/2)$, uniquely favoring the first coordinate. Every projected residual is zero on every row. The full residual is nonzero at the last type-2 row.

For a unit direction $u=(c,s_0)$ and normal $v=(-s_0,c)$ the expected tangent $E\sum(v^\top x_P)(u^\top x_P)$ is $-cs_0/4$, since the type-2 nonterminal target lies along $u$. With the actual remaining answers it is $+cs_0/4$. These are opposite signs throughout the open quadrant. The error is present without any label noise, delayed optimization or finite-sample accident.

Replacing the type-2 length by $L$ leaves the first-coordinate self-test unchanged. Its total projected error stays zero and its full one-step squared residual per use is $1/(1+L)$ in the long run. The true mean squared error per use is $L/(1+L)$. The problem can be invisible in the average residual even when the error in the answer is order one.

## 3. Both parts move

Let $1\le r<M$. There are $M$ types with probabilities $p_i>0$. Each episode independently supplies a type, a fair sign and a duration $1\le L\le H$ whose law may depend on the type. There is no chosen reach. $H$ bounds the support for the proof. The input $z=s e_i$ repeats until exit, when the only nonzero payment is $a_i z$, with $a_i>0$ unknown. Let $D=\operatorname{diag}(a_i)$. The true answer is $Dz$ at every use. For an orthonormal frame $U$, $P=UU^\top$, the current map $W=PW$ forecasts $Wz$.

Take $W=0$, $b=0$ and any fixed frame for which every $r$-row minor is nonzero. A Vandermonde matrix on the distinct type indices followed by orthonormalization gives one. Only the eventual winning minor actually needs to be nonzero. On each use, before writing the row, form $x=r_{\rm pay}+Wz'$ using $z'=0$ on exit. Then

$$
\begin{aligned}
 b_{\rm new}^2 &= b^2+\|x\|^4,\\
 U_{\rm new} &= \operatorname{orth}\big[(b_{\rm new} I+xx^\top)U\big],
 \qquad P_{\rm new}=U_{\rm new}U_{\rm new}^\top,\\
 W_{\rm new} &= P_{\rm new}\big[W+(x-Wz)z^\top\big].
\end{aligned}                                                     \tag{3}
$$

Leave the frame unchanged if $b_{\rm new}=0$. This is precisely the normalized exact-row read of (6) in [the averaging proof](AveragedDirections.md) for unit inputs. The nonterminal rows have $x=Wz$ and change only $b$. An exit scales row $i$ of the frame before orthonormalization by $1+a_i^2/b_{\rm new}$. It replaces column $i$ of the map by $P_{\rm new}a_i e_i$ and projects every other column into the new space. Both matrices fit in $2rM$ numbers, since $W$ is represented in $U$.

Let $A$ index the $r$ largest $p_i a_i^2$, and $B$ the $r$ largest
$w_i=p_i E[L\mid i]a_i^2$. Assume strict gaps at both cutoffs. Then (1) holds against the best fixed linear rank-$r$ map, even chosen after the record. In particular if expected durations are the same, the self-target write has bounded cumulative price. With a wrong ordering the price is linear. For the first example it is $n/8+O(1)$.

### Proof of the one-pass claim

Write $b_m$ for the scale just after exit $m$ and $I_m$ for the type. Throughout the record $\|W e_i\|\le a_i$ by the update. Thus $c\sqrt m\le b_m\le C\sqrt m$ deterministically since there is a positive terminal payment each episode and at most $H$ contributions to the scale.

Nonterminal factors preserve the current space and can be omitted when tracking its span. The product of the exit factors is diagonal up to positive scalar multiples. Orthonormalizing between them just changes the basis. Hence after $n$ episodes the span is that of the initial frame multiplied on the left by $\operatorname{diag}(\exp d_i(n))$, where
$$
 d_i(n)=\sum_{m\le n}{\bf1}_{I_m=i}\ln(1+a_i^2/b_m).
$$

For $i\in A$, $j\notin A$, let $c_m=a_{I_m}^2({\bf1}_{I_m=i}-{\bf1}_{I_m=j})$, with $C_m=\sum_{\ell\le m}c_\ell$ and $E c_m=\Delta>0$. The log difference is $\sum c_m/b_m+O(\ln(1+n))$. Although $b_m$ depends on the row, its reciprocal decreases. Take $m_0=\lfloor\alpha n\rfloor$ with fixed small $\alpha>0$ for the proof. Except with probability $O(e^{-c_\alpha n})$, $C_m\ge m\Delta/2$ for every $m_0\le m\le n$, by bounded independent sums. Summation by parts gives
$$
 \sum_{m\le n} c_m/b_m
 = C_n/b_n+\sum_{m<n} C_m(1/b_m-1/b_{m+1})
 \ge c'\sqrt n-C'\sqrt{m_0}.
$$
For the early part use $|C_m|\le C m$ and telescope the weights once more. Choose $\alpha$ sufficiently small. This gives $d_i(n)-d_j(n)\ge c''\sqrt n$ outside an exponentially rare event.

Order the rows by $A,A^c$. Multiply the resulting frame on the right by the inverse of its $A$ block. The lower block is the initial lower block times the inverse initial upper block, with entries rescaled by $\exp(d_j-d_i)$. Its norm is $O(e^{-c\sqrt n})$ on the event just proved. The squared projector distance to $P_A$ is bounded by twice its squared Frobenius norm, by normalizing the columns of this graph. The projector distance is always bounded. Thus $\|P_n-P_A\|_{L^2}=O(e^{-c\sqrt n})$.

Let $W_*=P_A D$ and $E_i=e_i e_i^\top$. At the exit of type $i$,
$$
 W_n-W_*=P_n(W_{n-1}-W_*)(I-E_i)
            +(P_n-P_A)\,[W_*(I-E_i)+a_i E_i].
$$
The first term has $L^2$ norm at most $\sqrt{1-\min_i p_i}\,\|W_{n-1}-W_*\|_{L^2}$, by dropping the left contraction before averaging over the fresh type. The second is $O(e^{-c\sqrt n})$. Iterating gives the same summable rate for $W_n-W_*$. Bounded inputs, durations and read columns then give a bounded sum of expected **absolute differences** from the losses of $W_*$ on the very same rows.

Finally for any fixed record the best rank-$r$ map keeps the $r$ largest $a_i^2\sum_{m:I_m=i} L_m$ and maps those inputs exactly. To see this, project $D$ into a candidate output space. Its explained square is a weighted sum of that projector's diagonal entries, in $[0,1]$ with sum $r$. The maximizing coordinate space attains the bound. By the true gap the empirical winning set differs from $B$ with probability exponentially small in $n$. This makes its extra expected gain bounded. This proves (1). If the last answer is truncated at a fixed turn, only one episode of bounded length changes. In fitting the vector loss one can take bounded columns for either dataset, by first projecting the columnwise mean into a candidate space. At a fixed turn count $T$, replace $n$ in (1) by $T/E L$. Apply Wald's identity to the first crossing episode and discard its bounded overshoot. The exponential error bound at a random endpoint follows by summing over $T/H\le n\le T+1$.

### How little needs changing here

The complete score of a direction on a one-payment record is exactly the elapsed count times the terminal square. Thus use $\sqrt L\,x$ **only in the frame and scale lines on exit**. The read line still fits the actual answer $x$. All intermediate steps may be left as in (3). The same proof simply replaces $a_{I_m}^2$ in the log race and $c_m$ by $L_m a_{I_m}^2$. With a gap in $w$ this gives bounded cumulative shortfall. One elapsed count suffices, and the count is determined by the rows. It is precisely the number of earlier forecasts the payment answers. No estimate of $p_i$ or the duration law occurs in the write. With tied $w$ the empirical best can gain order $\sqrt n$ solely from sampling variation.

Here is why a count works, and its scope. In general with scalar or vector payments $r_j$ and suffixes $G_i=\sum_{j\ge i}r_j$, set $c_{j-1}=\sum_{\ell<j}\ell\,r_\ell$ within an episode. Then
$$
 \sum_i G_i G_i^\top
 =\sum_j \left[j r_j r_j^\top+c_{j-1}r_j^\top+r_j c_{j-1}^\top\right].
$$
Each pair of payments appears $\min(\ell,j)$ times. With one payment this leaves the elapsed count. With several, the cross terms can have either sign. With stochastic payments, the realized suffix outer product also counts unpredictable variation. The cross moment in [the scalar-pay proof](DelayedRead.md) addresses this.

### Which answer is actually shown?

The example above is a vector evaluation problem. For a genuinely scalar observation in **this diagonal family**, draw an independent vector $u$ of fair signs once per episode. Ask for $u^\top Wz$, and reveal just the scalar pay $u_i a_i s$ on exit. The map $W$ is shared and committed before the question. Since $i$ is observed, multiplication by $u_i e_i$ recovers the terminal vector. The projected next read in (3) is also known internally. Expected scalar loss is precisely vector loss because $E uu^\top=I$ and this write never depends on the exogenous signs once decoded. This uses the tie that only coordinate $i$ can pay. If the question always asks only coordinate $i$, a single row copied to every output can fit all the requests, destroying the rank comparison.

For the independent sign queries, the best fixed population predictor pays at most $O(1)$ more in expectation than the infimum of empirical scalar loss, given the true gap. This follows from the quadratic comparison in the scalar-pay proof with mean feature covariance $\operatorname{diag}(p_i E[L\mid i])$ on the input side. Multiplying the columns of $W$ by its positive square root reduces that comparison to the identity case. All row moments are bounded. The learner does not need this covariance.

### What is lost if the timing is forgotten

Deleting the earlier contexts from the terminal record can destroy the distinction. Give both types equal probability and unit amplitude. Make the lengths $(2,1)$ or $(1,2)$, keeping the same iid stream of terminal labels in either case. A reader restricted to the sequence of terminal labels with no elapsed times or intervening rows receives identical data. Every rank-one projection so chosen before each episode has average excess $1/8$ an episode under the fair choice of the two laws. Indeed the two best explained squares equal $1$ each and the mean explained square of any rank-one projection across the two laws is $3/4$. The elapsed time is already useful evidence. With an arbitrary unknown response to earlier contexts one must preserve which contexts those were. A fixed space or a fixed blank memory cannot provide them after the fact.
