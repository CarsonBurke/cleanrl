# When the memory changes the record

30 December 2026 UTC. This is the control question after 329. The behavior and its dependence on memory are supplied. No action selection is required.

**Result.** The credit in [326](DelayedRead.md) differentiates the prediction on a fixed record exactly. If a change of memory changes which record arrives, one more term is needed. It can reverse the answer for every nontrivial angle of a single retained direction, even with deterministic pay, a fully fitted reader and no act noise. One payment suffices. In the example the missing term changes even though the distribution of the retained coordinate, the action frequencies and the second moment of the inputs stay fixed.

## 1. Which slope?

Let a scalar $u$ vary a program in a direction of interest. Its state, including any updated weights, is rewritten by the program from the observed history. Take pre-act forecasts $q_i$, actual payments $r_i$, and $G_i=\sum_{j=i}^T r_j$ in a finite life. Use a dot for the derivative keeping the external record fixed. Replay includes all deterministic writes on those rows. The three different quantities are

* The derivative of $\frac12\sum_i(q_i-G_i)^2$ on the records already seen.
* The derivative of the mean of that loss on the records the varying program would generate.
* The derivative of expected pay $J=E\sum_i r_i$.

The first is the whole credit for the second if the record law stays fixed. Even the second can prefer a certain but tiny pay to a large, variable one. For example, an unpredictable sign added to a payment of two raises best pre-act half-risk by $1/2$ over a sure payment of zero, although the mean gain is two.

Suppose the probability of a prefix through row $j$ factors as a body term independent of $u$ times the conditional probabilities of the program's emissions. Let $z_i$ be the **total** log derivative of emission $i$ at fixed external history, including movement of the state through all earlier writes. It is a likelihood score for the issued action given that history. If stochastic writes are externalized as draws with varying probabilities, include their scores at the times they occur. Do not count a derivative twice. Finite supports with differentiable probabilities and common support suffice. With densities, require differentiation under the integral and finite displayed moments.

Set $B_0=0$, then at row $j=1,\ldots,T$ use

$$
 b_j=B_{j-1}+q_j,\qquad
 D_j=q_j^2/2-r_j b_j+j r_j^2/2,\qquad B_j=b_j-jr_j .
$$

Here $B_j=\sum_{i\le j}(q_i-G_{i:j})$. Issuing $q_j$ creates a new square and receiving $r_j$ subtracts the same number from each of the $j$ running residuals. Hence $\sum_j D_j=\frac12\sum_i(q_i-G_i)^2$ on every record. Individual increments can have either sign. Differentiating each prefix probability and its charge gives

$$
 \boxed{\quad
 \partial_u E\!\left[\frac12\sum_i(q_i-G_i)^2\right]
 = E\sum_j\left[
 q_j\dot q_j-r_j\sum_{i\le j}\dot q_i
 + D_j\sum_{i\le j} z_i
 \right].\quad}                                                   \tag{1}
$$

The first two terms are precisely the fixed-record derivative in 326. Dropping the square of the label as a constant would also drop its contribution to $D_j$. In contrast,

$$
              \partial_u J=E\sum_j r_j\sum_{i\le j} z_i .            \tag{2}
$$

Both formulas use the usual likelihood derivative. The extra bookkeeping for the charge in (1) takes one scalar, a count and a running score per direction. This does not pay for differentiating the state itself. No smoothness of the body is needed for the likelihood argument. A deterministic moving action can lack a common likelihood. Then the corresponding missing derivative must come from how the actual path changes, if that derivative exists.

**When can it be omitted?** Write $H_i$ for the history just before the action. The missing contribution of act $i$ is
$E[z_i E[\sum_{j\ge i}D_j\mid H_i,A_i]]$. Subtracting any predictable scalar in the inner expectation leaves this unchanged. For any given tangent this is exactly the relevant covariance. For all independently variable, fully supported finite act distributions at each history, vanishing in all directions is equivalent to that inner expectation being constant over acts, up to null histories. Every centered function of the act is then a score, including the centered inner expectation. A shared parameter can have cancellations between histories.

**Late acts affect early forecasts.** A fair sign $X$ is the first payment. The second payment is $XJ_2$, where $J_2$ is a sign of mean $p\in(0,1)$. Both forecasts are exact conditional means, $0$ and $pX$. The second half-square has mean $(1-p^2)/2$. The first has mean $1+p$. Charging the second action only for forecasts issued from its time on gives slope $-p$. The actual slope is $1-p$. The running score in (1) works because the *change of all earlier squares* is paid when the new row arrives.

## 2. One write, one act, one scalar payment

Take a point $X$ uniform on the unit circle. Write $c=\cos u$, $s=\sin u$, $0\le u\le\pi/2$. Keep $W=cX_1+sX_2$ and forget the perpendicular coordinate $B=-sX_1+cX_2$. Thus $X_2=sW+cB$. The supplied actor and body are

$$
                  A=W+\epsilon,\qquad Y=(1+A)X_2-kA.                \tag{3}
$$

Take $\epsilon=0$ for the deterministic example. An independent normal of any variance $v>0$ gives exactly the same slopes with full support. If a separate landing is wanted, the act produces the displayed $Y$ as the next observation and the next passive turn pays it. The memory and act marginals do not depend on $u$. Their dependence on the scene does.

The mean pay is $s/2$. Conditional on $W$, $B$ has mean zero and $B^2=1-W^2$. The best unrestricted pre-act read is $(s-k)W+sW^2$. The best affine and linear reads replace $W^2$ by $1/2$ and $0$, respectively. Indeed the odd moments of $W$ vanish and its second and fourth moments are $1/2$ and $3/8$. The resulting comparison is exact. Put $N=v(1/2+k^2)/2$.

| Best read | Actual half-risk less $N$ | Slope at fixed records | Actual slope |
|---|---:|---:|---:|
| $(s-k)W$ | $(5c^2+3s^2)/16$ | $c(k/2-s/2)$ | $-sc/4$ |
| $(s-k)W+s/2$ | $(5c^2+s^2)/16$ | $c(k/2-s/2)$ | $-sc/2$ |
| $(s-k)W+sW^2$ | $5c^2/16$ | $c(k/2-3s/4)$ | $-5sc/8$ |

To check, write a read as $q=(s-k)W+s(d+eW^2)$. Its residual is

$$
 q-Y=s(d+(e-1)W^2)-c(1+W)B-\epsilon(X_2-k).
$$

At the best read the coefficient derivatives vanish in mean against this residual by the projection equations. Holding $X,A,Y$ fixed leaves $\dot W=B$ and the fixed-record gradient is

$$
 E[(q-Y)(s-k+2seW)B]
 =-c\, E[(1-W^2)(1+W)(s-k+2seW)].
$$

Averaging the squared residual and then differentiating gives the last column. When $v>0$, the missing term in (1) uses $z=\epsilon B/v$. Integration against the normal gives $-E[(q-Y)B(X_2-k)]$, the same as the path derivative through $Y$ at $v=0$. No label variance depending on $u$ explains the gap. The irreducible variance given the full scene is $v(X_2-k)^2$ and its expected contribution to half-risk is exactly $N$.

At **$k=2$**, all three fixed-record gradients are strictly positive for every interior angle. Descent with an exact refit heads toward the first coordinate, where the constrained one-sided derivative still points out of the interval. Both true risk and mean pay prefer the second. Even allowing the full circle of orientations, the fixed-record field $c(k/2-\alpha s)$, $\alpha\in\{1/2,3/4\}$, drives descent toward $s=-1$, the worst pay. Over independent repetitions the gap between the two displayed endpoints is $1/2$ pay per use. In particular this is a population failure. The computation does not assume finite-sample optimization succeeds.

**An invariance test.** At $v=0$ varying $k$ preserves *every fitted residual on every actual record* and leaves the entire expected pay curve unchanged. It adds $kc/2$ relative to $k=0$ to every frozen slope. Its sign can be chosen either way. A control variate fixed on each observed record becomes consequential once its distribution moves.

## 3. One bit, constant squared pay, exact refitting on old data

A separate finite example tests the strongest version of refitting. Let $X$ equal a fair sign times $e_1$ with probability $1/3$ and a fair sign times $e_2$ otherwise. Write the bit $W_u$ as that sign times a random sign of mean $c$ on type 1 and $s$ on type 2. The coin is independent of the scene sign. A common uniform coin can implement all writes by a threshold. A supplied sign act has conditional mean $\alpha W_u$, $1/2<\alpha\le1$. Pay is the deterministic sign $Y=X_1+A X_2$.

Consider all the records generated at $u$. Replay their input through a candidate writer $\phi$ and refit **any** read of its bit. The old and new writer coins can be coupled arbitrarily given type, independently of the scene sign and act luck. Then

$$
 E Y=2\alpha s/3,\qquad E W_\phi=0,\qquad
 E[W_\phi Y]=\cos\phi/3 .
$$

On type 2, the payment equals the old writer coin times an independent actuator coin, so multiplying by the new bit introduces a fresh centered scene sign. On type 1, the cross product just reads the new writer coin. The optimal read is the mean plus the covariance times the new bit. Its half-risk is

$$
       R(\phi;u)=\tfrac12[1-\cos^2\phi/9-4\alpha^2\sin^2 u/9].
$$

For **every** old law, and even for a mixture of old laws, exact replay chooses $\phi=0$. Under its own law $R(u;u)$ is minimized at $\pi/2$, which also maximizes pay. At $\alpha=3/4$ both acts have full support and using the first bit over the second loses $5/72$ half-risk and $1/2$ pay per use. At $\alpha=1$, the intended act already maximizes expected pay among all sign reads of the retained bit on this family, since $E[X_2\mid W_u]=(2s/3)W_u$. Thus the loss can survive even when the response to a kept bit is already best. This compares supplied behaviors only.

The bit calculation differentiates a population objective, or simply compares its two global minima. A hard threshold need not have a useful pathwise derivative. Equation (3) supplies the smooth example. One use is the minimum length for a payment to be affected and one bit the minimum nontrivial retained alphabet. No minimality over the number of scene atoms is needed.

## Verification

[MovingRecord.lean](MovingRecord.lean) imports [PayPrefix](PayPrefix.lean) and [OwnWay](OwnWay.lean). It checks the exact prefix charges, derivative on each finite prefix law, the late-act example, the circle calculation by sign flips and four rotations, all three strict reversals, and the exact bit refit. For the circle, averaging over sign flips and rotations by multiples of $\pi/4$ preserves its uniform law. The quadrature identities hold at every starting angle. That symmetry argument and the continuous score interpretation are by hand. No policy training or model simulation is used.
