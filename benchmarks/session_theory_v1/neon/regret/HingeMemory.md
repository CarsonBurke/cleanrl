# A one-weight body whose exact belief grows and whose useful belief fits in two sums

Fix one life. Draw \(\theta\) uniformly on \((0,1)\) once. Each turn, reveal an independent uniform \(x\in(0,1)\). A supplied fair sign \(z\) earns
\[
 G=z f_\theta(x)+\xi,\qquad f_t(x)=(t-x)_+,\qquad
 \xi\sim N(0,1).
\]
All fresh variables are independent. Conditional on the issued sign the whole informative row is \(u=zG=f_\theta(x)+\epsilon\), with independent standard normal error. The effect to be predicted before the act is \(f_\theta(x)\). One may equivalently forecast pay for the supplied sign. A mistake of size \(b\) costs \(b^2/2\) for a quadratic use with unit curvature. There is no optimization of the signs here.

**Result.** Answering every possible future effect exactly for every observation vector after \(n\) rows needs at least \(n\) real coordinates for a continuous state. Yet two running sums and the count can match the full posterior up to a bounded *expected total* excess over any life, both in squared effect error and in log loss of the predictive row density. At finite precision the required budget for bounded excess over \(T\) turns is \(\Theta(\log T)\) bits.

This is an existence result for a given law. The two sums below witness an upper bound on the loss attainable subject to a size constraint. The calculation does not show that gradient training discovers them or that this is the unique optimal state. The full posterior is the comparator throughout.

## Exact responses

Condition on distinct interior places \(x_1,\ldots,x_n\). Put \(\phi_i(\theta)=f_\theta(x_i)\). Up to normalization, the posterior density is the prior times
\[
 \exp\left(\sum_i u_i\phi_i-\frac12\sum_i\phi_i^2\right).
\]
For \(m_j=\mathbb E[\phi_j\mid D_n]\), differentiating under the integral gives
\[
 \frac{\partial m_j}{\partial u_i}
    =\operatorname{Cov}(\phi_j,\phi_i\mid D_n).
\]
This matrix is positive definite. A constant combination of the hinges has zero change of slope at every \(x_i\), forcing each coefficient to vanish. The posterior has positive density on the entire interval. Thus a differentiable state and readout factoring this answer through \(r\) real numbers require \(r\ge n\) by the chain rule. More generally the map \(u\mapsto m\) is injective by strict convexity of the log normalizer. A continuous encoding into fewer real coordinates is impossible by invariance of domain. All mutable weights count. The result concerns exact answers at arbitrary places and excludes discontinuous encodings into infinitely precise numbers.

Exact rank can overstate the price of compression. Even the best rank-\(r\) linearization loses only the sum of the squared omitted singular values in an isotropic response test. The following results price actual future forecasts.

## What is lost by reading only the posterior mean?

For any posterior let \(\mu=\mathbb E\theta,\ \sigma^2=\operatorname{Var}\theta\) and \(g(x)=\mathbb E f_\theta(x)-f_\mu(x)\). For a fresh uniform place,
\[
 \int_0^1 g(x)^2\,dx
 \ \le\ \frac{\mathbb E|\theta-\mu|\,\sigma^2}{6}
 \ \le\ \frac{\sigma^3}{6}.
\]
Both inequalities are equalities for equal masses at \(\mu\pm\sigma\) in the interval. On the right of the mean, \(g(\mu+t)=\mathbb E(D-t)_+\) with \(D=(\theta-\mu)_+\). If \(h=\mathbb E D>0\), weight the law of \(D\) by \(D/h\). Jensen applied to \((1-t/D)_+\) under this law gives
\(\int_0^\infty g(\mu+t)^2dt\le h\,\mathbb E D^2/3\).
The left uses \(D=(\mu-\theta)_+\), with the same mean \(h=\mathbb E|\theta-\mu|/2\). A zero mean gives a zero term. This argument assumes the posterior mean is available. We turn to the cost of updating.

## A recursive forecast

Use the following two statistics of the observed rows. Write \([\,\cdot\,]_{01}\) for projection to \([0,1]\), the support of the parameter. Before row \(i\) form the provisional estimate \(p_i\) from earlier rows only. A fixed \(p_1\in[0,1]\) is enough.
\[
 \begin{aligned}
 W_n&=\sum_{i\le n}\frac{10}{9}x_i^{-1/3}u_i,
 &p_{n+1}&=[W_n/n]_{01}^{3/5},\\
 H_i&=\frac{p_i^2}{2}
    +{\bf1}_{x_i<p_i}(u_i-p_i+x_i),
 &V_n&=\sum_{i\le n}H_i,\qquad
 t_n=\sqrt{[2V_n/n]_{01}} .
 \end{aligned}
\]
Predict \(f_{t_n}(x)\) at the next place. The second increment is the provisional integrated effect plus the Gaussian log-likelihood derivative at the provisional weight. The indicator is the derivative of the body's own hinge. Both sums update on every row. There is no period of waiting for the first estimate to settle.

The first statistic uses the identity
\[
 \int_0^\theta \frac{10}{9}x^{-1/3}(\theta-x)dx=\theta^{5/3}.
\]
The exponent \(1/3\) makes the proof short. In particular it is a choice for this witness, not an input implied by the size budget.

Let \(R_n\) be the error \(\mathbb E[(f_{t_n}(x)-f_\theta(x))^2]\) averaged over the parameter, rows and fresh place. Let \(R_n^*\) denote the analogous error of the exact posterior mean of the effect. We will show
\[
 \frac1n-O(n^{-6/5}\log(en))\ \le\ R_n^*
 \ \le\ R_n\ \le\ \frac1n+O(n^{-11/10}).
\]
Both error terms are summable, giving bounded cumulative excess. The common leading cost against knowing the parameter is \(\log T+O(1)\).

### A simpler bound for just the first sum

For \(s,t\in[0,1]\), \(\delta=|s-t|\),
\[
 L(t,s)=\int_0^1(f_t-f_s)^2 dx
 =\min(t,s)\delta^2+\delta^3/3 .
\]
Consequently \(L(t,\theta)\le\theta^{-1/3}(t^{5/3}-\theta^{5/3})^2\), since the absolute power difference is at least \(\max(t,\theta)^{2/3}|t-\theta|\). The summand of \(W_n\) has conditional variance at most \(100(1+\theta^2)/27\). Integrating gives
\(\mathbb E L(p_{n+1},\theta)\le125/(18n)\).
This already matches the logarithmic order. The second sum is used to match the leading constant.

### Upper bound with both sums

In this part condition on a fixed \(\theta\). All constants are uniform in \(\theta\). For \(q=12/5\) the first summand has uniformly finite absolute \(q\)-th moment, since \(q/3<1\). The centred average therefore has \(q\)-th moment \(O(n^{-q/2})\). For completeness, replace each centred summand by its difference from an independent copy using Jensen. The differences are symmetric, so introduce independent fair signs. Their fourth moment for coefficients \(d_i\) is bounded by \(3(\sum d_i^2)^2\). Taking the \(q/4\) power and using \((\sum d_i^2)^{q/2}\le n^{q/2-1}\sum |d_i|^q\) proves the claim after division by \(n^q\). The inverse map is \(3/5\)-Hölder, giving
\[
 \mathbb E|p_i-\theta|^4=O(i^{-6/5}).
\]
No finite third moment of \(x^{-1/3}u\) is assumed.

Let \(\nu=\theta^2/2\) and let \(\mathbb E_i\) condition on the past and \(\theta\), before the new place. Direct integration gives
\[
 \mathbb E_i H_i=\nu-\tfrac12(\theta-p_i)_+^2.
\]
Put \(M=n^{-1}\sum_{i\le n}{\bf1}_{x_i<\theta}\epsilon_i\) and \(V_n/n-\nu=M+R\). Then
\[
 \mathbb E M^2=\theta/n,\qquad \mathbb E R^2=O(n^{-6/5}).
\]
Indeed, the difference between the two indicators multiplying \(\epsilon_i\) has squared mean \(|p_i-\theta|\) conditionally. The nonnoise part of the score has magnitude at most \(|p_i-\theta|\). After conditional centring, the residual martingale differences have squared mean \(O(i^{-3/10})\). Their average has second moment \(O(n^{-13/10})\). By the triangle inequality in \(L^2\), the accumulated mean error divided by \(n\) has norm \(O(n^{-3/5})\). Also
\[
 \mathbb E|M|^3\le C\left((\theta/n)^{3/2}+\theta/n^2\right)
\]
by Cauchy–Schwarz using \(\mathbb E M^4\le3(\theta^2/n^2+\theta/n^3)\).

Let \(e=M+R\), \(t=t_n\). Projection gives \(|t^2-\theta^2|\le2|e|\). We use the following split only for analysis.

* For \(0<\theta\le s=n^{-1/4}\), \(L(t,\theta)\le |t^2-\theta^2|^{3/2}\). Its integral in expectation is at most
\[
 C\left(n^{-3/4}s^{7/4}+s n^{-9/10}\right)
 =O(n^{-23/20}).
\]
* For \(\theta>s\), the exact formula for \(L\) gives
\[
 L(t,\theta)\le e^2/\theta+(\theta-t)_+^3/3,\qquad
 (\theta-t)_+^3\le C\left(|M|^3/\theta^3+R^2/\theta\right).
\]
The first inequality follows by expanding \((t^2-\theta^2)^2/(4\theta)\) on either side of \(\theta\). For the second use \((\theta-t)_+\le\min(\theta,2|e|/\theta)\) and \(\min(\theta,2|R|/\theta)^3\le4R^2/\theta\). The leading integrated term \(\mathbb E M^2/\theta\) is at most \(1/n\). The integrated cross term in \(e^2/\theta\) is \(O(n^{-11/10})\) by Cauchy–Schwarz and integrability of \(\theta^{-1/2}\). All remaining terms together are bounded by
\[
 C\left(n^{-6/5}\log(1/s)+n^{-3/2}s^{-1/2}+n^{-2}s^{-1}\right).
\]
This proves the upper bound.

### Lower bound for any estimator of the next effect

The score \(B=\partial_\theta\log p_\theta(D_n)\) at the true weight has conditional mean zero and second moment \(n\theta\), since a row contributes \({\bf1}_{x_i<\theta}\epsilon_i\). For any bounded estimator \(g(D_n,x)\) and any absolutely continuous \(\psi(\theta,x)\) vanishing at both parameter endpoints, integration by parts gives
\[
 \mathbb E[(g-f_\theta(x))(\psi B+\partial_\theta\psi)]
  =\mathbb E[\psi{\bf1}_{x<\theta}].
\]
The likelihood is continuous and piecewise smooth. Its internal boundaries give no extra term. It suffices to treat estimates projected onto \([0,1]\).

A quick all-\(n\) bound follows for \(x<1/2\) with \(w=(\theta-1/2)(1-\theta)\) on \([1/2,1]\), zero elsewhere. The integrals of \(w,(w')^2,\theta w^2\) are \(1/48,1/24,1/1280\). Cauchy–Schwarz and the mass \(1/2\) of these places give \(R_n^*\ge 5/[6(160+3n)]\).

For the sharp leading term choose \(h=n^{-1/5}\) and
\[
 \psi(\theta,x)=
 \frac{[(\theta-x)/h]_{01}\,[(1-\theta)/h]_{01}}{\max(\theta,h)} .
\]
For large \(n\),
\(\mathbb E[\psi{\bf1}_{x<\theta}]\ge\int_h^{1-h}(1-h/\theta)d\theta=1-O(h\log(1/h))\).
Also \(\mathbb E[\theta\psi^2]\le1\) and \(|\partial_\theta\psi|\le 3/h^2\) almost everywhere. Applying Cauchy–Schwarz in the identity above gives
\[
 R_n^*\ge
 \frac{(1-O(h\log(1/h)))^2}{n+9/h^4}
 =\frac1n-O(n^{-6/5}\log(en)).
\]
This cut in the integral is absent from the estimator.

## Full predictive density

Condition on the current record and the fresh \(x\). Write \(F=f_\theta(x)\), \(m=\mathbb E[F\mid D_n,x]\), \(q\) for the posterior predictive mixture of \(N(F,1)\), and \(b=f_{t_n}(x)\). For the actual next-row log score,
\[
 D_{\rm KL}(q\Vert N(b,1))=\tfrac12(m-b)^2+D_{\rm KL}(q\Vert N(m,1)).
\]
The expected first term is \((R_n-R_n^*)/2\). The second is bounded by the chi-squared divergence, which by completing the Gaussian square equals
\[
 \mathbb E[\exp((F-m)(F'-m))\mid D_n,x]-1
 \ \le\ (\exp(1)-2)\operatorname{Var}(F\mid D_n,x)^2 .
\]
Here \(F'\) is an independent copy in the conditional integral. The first-order term vanishes and \(|F-m|\le1\). The expected squared variance is at most \(\mathbb E|\theta-p_{n+1}|^4=O(n^{-6/5})\), by testing the conditional variance with \(f_{p_{n+1}}(x)\) and applying Jensen. Thus the excess in actual cumulative log loss is also bounded. The independent fresh place and sign have the same law for both forecasters.

## Precision and what is counted

Suppose there are \(B\) persistent bits in all, including any changing weights. Even granting the clock and readout for free, at a given place \(x\le1/2\) there are at most \(M=2^B\) possible deterministic forecasts. On \(\theta\in[1/2,1]\) the target is \(\theta-x\). Quantizing an interval of length \(1/2\) to \(M\) points costs at least \((1/2)^3/(12M^2)\) in integrated squared error. This follows by summing the cubed cell lengths divided by twelve. Integrating over \(x\le1/2\) gives \(1/(192M^2)\) per turn. Randomized output cannot help squared loss. Over the last half of the life, full-record risk is \(O(1)\). A bounded excess therefore requires \(B\ge\tfrac12\log_2 T-O(1)\).

For arbitrary predictive densities, consider just the event \(u>0\). Its probability at true mean \(F\) is the normal cdf \(\Phi(F)\). Its derivative on \([0,1]\) is at least the standard normal density at \(1\). Binary relative entropy is at least twice squared probability error. Projecting any reported probability onto \([\Phi(0),\Phi(1)]\) and inverting gives the same bit lower bound up to an additive constant. The full posterior's cumulative expected log loss above the known parameter is \(O(1)\) on that last half as well, by comparison with the Gaussian of mean \(m\).

Conversely, on a specified horizon \(T\) allow the two sums mesh \(1/T\) and range \([-T^2,T^2]\), plus an exact count. At most \(7\log_2 T+O(1)\) bits suffice. To see this, first round each sum after each addition with unlimited range. Each running mean differs by at most \(1/T\) from the average of its actual increments. The provisional fourth-moment bound and the \(L^2\) bound on \(R\) persist, including the changed provisional estimates used for the second sum. The increments have uniformly bounded expected absolute size. Markov's inequality applied to their total absolute size bounds the chance of any overflow by \(O(1/T)\). Couple the bounded representation to the rounded one until the first overflow and keep forecasts within the support thereafter. The squared distance between possible means is at most one. For Gaussian forecasts the conditional log-loss increase is bounded as well, so overflow costs at most \(O(1)\) in expectation.

The bit statement concerns storage at a given size of problem, with arithmetic on the current input and a fixed program. A fixed bit budget forever has a genuine accuracy floor. The comparison neither establishes a method to learn the representation nor converts forecast accuracy into regret against an agent that changes which questions it sees.
