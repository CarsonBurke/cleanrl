# How much shared evidence can identify a delayed effect?

Consider a fixed scalar direction of the actual act noise. Let \(z_i\) be its standard normal innovation at turn \(i\), and \(Y_i\) a scalar projection of later pay with a forecast made before that act subtracted. The same calculation can be applied to any fixed combination of delays. All claims concern a supplied course. For a single reading condition on its pre-act record. For a block condition on the common pre-block record, including any choices of \(R,P,U,c\) already made. In the exogenous calculations below all independence and moment assumptions and the matrix \(A\) are conditional on that record. If the forecasts are updated within the block, those assumptions require separate verification.

## A single reading and its limit

If \(Y=az+\varepsilon\) and \((a,\varepsilon)\) is independent of \(z\), then
\[
   \mathbb E\,\frac{z^2-1}{2}(Y^2-c)=\mathbb E a^2
\]
for any \(c\) known before the innovation. This follows by expanding the square and using the second and fourth normal moments. No independence between \(a\) and \(\varepsilon\) is needed. In particular, the baseline for the square need not equal the squared baseline for pay.

At the zero-effect Gaussian null, \(Y\sim N(0,v)\) independent of \(z\), the variance for constant \(c\) is \(v^2+(c-v)^2/2\). The raw choice \(c=0\) wastes a third of its variance. The optimal choice in this family is the known second moment. If \(c\) has to be estimated from earlier profiles, its error is charged too.

This statistic can measure the wrong thing. Suppose \(Y=z\xi\) with an independent later fair sign \(\xi\). Then the mean slope \(\mathbb E[zY]\) conditional on the pre-act record is zero, yet the reading has mean one. The stochastic path slope is not the slope of mean pay. In the differentiable case, whenever integration by parts is justified twice, the mean of the reading is
\[
    \mathbb E[(\partial_z Y)^2+Y\,\partial_z^2Y] .
\]
It can contain both fluctuation of the path slope and curvature. If \(a\) is random, identifying its mean square with the mean square of the **predictable** slope requires that \(a\) already be determined by pre-act information.

## General likeness and an efficiency calculation

Take \(n\) readings with observed innovations \(z\sim N(0,I)\). Make the stronger, joint assumption
\[
   Y=D_z a+\varepsilon,\quad D_z=\operatorname{diag}(z),\quad
   (a,\varepsilon)\ \text{independent of the entire vector }z .
\]
A present action that changes later observations can violate this even if all single-reading conditions hold.

Let \(R\) be a proposed positive semidefinite similarity matrix with diagonal one, fixed before the block. Write \(A=\mathbb E[aa^\top]\). Define
\[
 B=D_z R D_z-I,\quad F=n+\|R\|_F^2,\qquad
 Z_R=\frac{Y^\top B Y-c\operatorname{tr}B}{F}.
\]
Odd moments remove the cross terms. The diagonal signal terms contribute \(2\sum_i A_{ii}\), and each ordered off-diagonal term contributes \(R_{ij} A_{ij}\). Thus
\[
 \mathbb E Z_R=\frac{\operatorname{tr}A+\langle R,A\rangle_F}{F}.
\]
If \(A=KR\), it reads \(K\) exactly in expectation. If \(A\) has constant diagonal \(K\), the bias is \(\langle R,A-KR\rangle_F/F\). The sign of this bias is not fixed. For example if all slopes are the same but \(n=2\) and \(R_{12}=r\in(0,1)\), the bias is \(2K r(1-r)/(4+2r^2)>0\).

At the Gaussian zero-effect null with independent errors of variance \(v>0\),
\[
  \operatorname{Var} Z_R=\frac{2v^2}{F}+\frac{2n(c-v)^2}{F^2}.
\]
Indeed, conditionally on \(z\), the quadratic has variance \(2v^2\operatorname{tr}(B^2)\) and the centred numerator has conditional mean \((v-c)\operatorname{tr} B\). Their required moments are \(\mathbb E\operatorname{tr}(B^2)=F\) and \(\mathbb E(\operatorname{tr}B)^2=2n\).

**Why this variance is a lower bound in a stated model.** Consider the Gaussian covariance family
\[
   Y\mid z\sim N(0,vI+K D_z R D_z), \qquad K\ge0,
\]
with unknown \(v\). At \(K=0\), projecting the likelihood score for \(K\) off the nuisance score for \(v\) subtracts that score exactly once, since \(\mathbb E D_z R D_z=I\). This gives the efficient score \((Y^\top B Y-v\operatorname{tr}B)/(2v^2)\), with variance \(F/(2v^2)\). A locally unbiased statistic, whose mean can be differentiated under the integral from the right in \(K\) and in \(v\), has covariance one with this score. Cauchy–Schwarz proves the lower bound \(2v^2/F\). At \(c=v\) the formula reaches it pointwise. This does not supply \(v\) or prove optimality away from the null.

The improvement relative to \(n\) unrelated readings is therefore exactly
\[
   \frac{F}{2n}=1+\frac{1}{n}\sum_{i<j} R_{ij}^2.
\]
If \(R=UU^\top\), the shared quadratic is \(\|U^\top D_z Y\|^2\). This gives a low-dimensional implementation of that part of the statistic when such features are available. It does not identify the right features.

### Exact repeats and overlap

With all entries of \(R\) equal to one,
\[
 Z_R=\frac{(\sum_i z_iY_i)^2-\sum_iY_i^2-c(\sum_i z_i^2-n)}{n(n+1)} .
\]
Its bias relative to the average of the true squared effects is
\[
 -\frac{\sum_{i<j}\mathbb E(a_i-a_j)^2}{n(n+1)} .
\]
Only in this exogenous repeated-group setting is over-pooling necessarily downward.

A causal counterexample has two starts \(i<j\), with both rewards paid after \(j\). Let \(Y_i=z_j\xi,\ Y_j=z_i\xi\) where \(\xi\) is an independent later fair sign. Both own effects and both pre-act conditional levels are zero. Each single Hermite statistic has expectation zero. But \(z_iY_i z_jY_j=z_i^2 z_j^2\) has mean one. The joint estimate invents an effect of \(1/3\). The real question is whether the innovations enter each other's outcomes, not simply how many observations look alike.

### Correlated exogenous errors

There is also a distinction between causal overlap and ordinary correlated noise. In the same Gaussian family replace \(vI\) by an arbitrary positive definite error covariance \(V\) independent of \(z\). For the null information calculation put \(P=V^{-1}\). Define
\[
 F_P=\sum_{ij} R_{ij}^2(P_{ii}P_{jj}+P_{ij}^2).
\]
With the entire noise covariance a nuisance, the same projection replaces \(D_zRD_z\) by \(B\). The efficient score is \((Y^\top P B P Y-\operatorname{tr}(PB))/2\) with information \(F_P/2\). To check the latter, expand \(\mathbb E\operatorname{tr}(PBPB)\) using the two pairings of the centred entries of \(B\). More generally, for any positive definite matrix \(P\) and any matrix \(U\) fixed before the block, the numerator \(Y^\top P B P Y-\operatorname{tr}(P B P U)\) has expectation
\[
    \sum_{ij} R_{ij} A_{ij}(P_{ii}P_{jj}+P_{ij}^2).
\]
Thus the choice of precision matters to efficiency, but misspecifying it does not bias the normalized read when \(A=KR\) and joint exogeneity holds. This formula does not make causal overlap harmless.

Here the bound treats \(V\) as an **unknown nuisance**, with the efficient formula evaluated at its true value. If \(V\) is supplied exactly, there is no nuisance projection. Put \(B_0=D_z R D_z\) and replace \(B\) by \(B_0\) in the efficient score. The information is now \((F_P+\operatorname{tr}(P^2))/2\), since \(B_0=B+I\) and \(\mathbb E B=0\). The bound becomes \(2/(F_P+\operatorname{tr}(P^2))\). For a single observation it is \(2v^2/3\), compared with \(v^2\) when \(v\) is unknown.

## A check valid for changing, overlapping courses

Now drop joint exogeneity and linear response. Let \(X_i=z_i(G_i-b_i)\) be a vector of readings at any supplied delays, with \(b_i\) fixed before the act, and let \(a_i=\mathbb E[X_i\mid\mathcal F_i]\) where \(\mathcal F_i\) is all pre-act information. For any prediction \(p_i\) measurable at that time,
\[
 \mathbb E[p_i X_i^\top+X_i p_i^\top-p_i p_i^\top]
 =
 \mathbb E[a_i a_i^\top]-
 \mathbb E[(a_i-p_i)(a_i-p_i)^\top].
\]
Condition the linear terms on \(\mathcal F_i\) and complete the square. This is a lower bound in expectation in every direction. At the best prediction from a particular feature it is exactly the second moment of the conditional mean given that feature. It measures the part accessible to the predictor, even if events are dependent. It does not measure the residual part or guarantee a nonnegative estimate on each tape.

**Fixed-end confidence statement.** For a predeclared scalar projection, suppose \(X_i-a_i\) is conditionally sub-Gaussian with variance proxy \(v>0\) given \(\mathcal F_i\), and \(X_i\) is known by \(\mathcal F_{i+d}\). Let
\[
  S=\sum_i (2p_i X_i-p_i^2),\qquad A_*=\sum_i a_i^2 .
\]
At any fixed end and \(0<\delta<1\),
\[
 \Pr[S>2A_*+4dv\log(1/\delta)]\le\delta.
\]
For zero effects the cutoff becomes \(2dv\log(1/\delta)\). To prove it, condition before each act and complete the square:
\[
 \mathbb E_i\exp\{\eta(2p_i X_i-p_i^2)\}
 \le \exp\{\eta a_i^2/(1-2\eta v)\},\qquad 0<2\eta v<1 .
\]
Multiply the compensated exponentials within each of the \(d\) residue classes, then use Hölder across classes. Take \(\eta=1/(4v)\), or \(1/(2v)\) at the null, directly from the zero-mean inequality. If the choice among predictors is made after the tape, a union bound costs \(\log(1/\pi)\) extra inside the logarithmic budget for a predictor assigned prior mass \(\pi\). The bound requires no independence across residue classes.

The delay factor can matter. Take \(d\) fair sign innovations and one independent later fair sign \(\xi\). The delayed pay for each is \(z_i\xi\), so \(X_i=\xi\) for all \(i\). No information from those pending rewards is available before any of the \(d\) acts. Every true effect is zero, yet for \(p_i=1\) the score is \(d\) with probability \(1/2\). With standard normal innovations take delayed pay \(\operatorname{sign}(z_i)\xi\). Then \(X_i=|z_i|\xi\) is itself standard normal given the pre-act record. Taking \(p_i=\sqrt{2/\pi}\), \(S/d\) converges to \(2/\pi\) on the positive-sign branch. The delay in the statement counts until the reading is available **before** a new act. If it arrives after that act, the count must include another turn. Products of Gaussian noise and random pay need not be sub-Gaussian, so this confidence statement is not automatic for physical trajectories.

## Products after the earlier payoff arrives

There is a useful middle case between exogenous repeats and a completely new effect. Select \(m\ge2\) starts on one course, each from its pre-act record. Each previous mark must have been fully paid before the next selected act. Fix \(m\) in advance and suppose all \(m\) starts occur. Conditioning afterwards on their having occurred can select outcomes and invalidate the calculation.

Let \(X_i=z_i(G_i-b_i)\) in any supplied scalar direction, with an arbitrary predictable baseline. Let \(\mathbb E_i\) condition on the entire record before the selected act. For now suppose
\[
 \mathbb E_i X_i = a,\qquad \mathbb E_i(X_i-a)^2\le v
\]
for a common constant \(a\). The noise and the places can change with the past. The online read requires just the two raw sums and the count,
\[
 U=\frac{(\sum_i X_i)^2-\sum_i X_i^2}{m(m-1)},\qquad
 \mathbb E U=a^2,\qquad
 \operatorname{Var} U\le
 B_m=\frac{4a^2v}{m}+\frac{2v^2}{m(m-1)}.
\]
Write \(\epsilon_i=X_i-a\) and \(S_{j-1}=\sum_{i<j}\epsilon_i\). Then
\[
 U-a^2=\sum_j\left(\frac{2a}{m}+\frac{2S_{j-1}}{m(m-1)}\right)\epsilon_j.
\]
The coefficients are predictable, so the summands are orthogonal. Use \(\mathbb E S_{j-1}=0\) and \(\mathbb E S_{j-1}^2\le(j-1)v\). Equality holds throughout for constant conditional variance \(v\). No fourth moment or noise estimate is needed. The squared error falls as \(1/m^2\) at a zero effect and as \(1/m\) at any fixed nonzero effect and positive constant variance.

### A sharp delayed example with bounded pay

Consider \(n\) starts and pay that arrives after the \(d\)-th act counting the start as the first. Let the last labels mature. A sequence that waits for each label can take starts \(1,1+d,\ldots\), hence \(m=\lceil n/d\rceil\) readings. A body making these the only independent readings has one hidden variable \(H_b\) for each consecutive block of \(d\) starts. For a fair sign innovation \(z_i\), pay \(z_i H_b\) at the required delay. The first such pay is released after all acts of that block have been issued. Extra observations and any rule used to process those observations must be conditionally uninformative given the block variables. Seeing act and pay separately still gives just the \(m\) independent block values and extraneous luck.

Fix \(v>0\) and a reference \(a\). For all sufficiently small real \(t\), give \(H_b=a\pm\sqrt v\) probabilities \((1\pm t\sqrt v)/2\). The mean is \(a+tv\), the variance \(v-t^2v^2\le v\), and the support stays fixed. At \(t=0\) put \(\epsilon_b=H_b-a\), \(S=\sum_b\epsilon_b\) and \(Q=S^2-\sum_b\epsilon_b^2\). The likelihood ratio is
\(\prod_b(1+t\epsilon_b)=1+tS+t^2 Q/2+\cdots\).
For any statistic \(T\) unbiased for \((a+tv)^2\) in a neighbourhood, comparing coefficients gives
\[
 \mathbb E[(T-a^2)S]=2av,\qquad
 \mathbb E[(T-a^2)Q]=2v^2.
\]
Substitute \(U-a^2=(2a(m-1)S+Q)/(m(m-1))\). The cross moment \(\mathbb E[(T-a^2)(U-a^2)]=B_m\) gives
\[
 \mathbb E(T-a^2)^2=B_m+\mathbb E(T-U)^2.
\]
Thus \(B_m\) is sharp over unbiased reads even if the variance ceiling is supplied. This bound places no restriction on shrinkage estimators that accept bias.

For Gaussian innovation \(z\), take \(w=z^2/(z^2+c)\) and \(Y=Hz/[(z^2+c)\mathbb E w]\) with \(c>0\). The observed \(X=zY=wH/\mathbb E w\) has the correct conditional mean, and \(H\) is recovered from the pair almost surely. At the null, \(\operatorname{Var}(X)/v=\mathbb E w^2/(\mathbb E w)^2\to1\) by dominated convergence. Taking the block variance just below the desired ceiling and restricting the parameter neighbourhood accordingly approaches the same lower constant. Each fixed example has a bounded smooth payoff. The bound on pay is not uniform as \(c\) tends to zero.

### What a change of the state does to this read

Now \(a_i=\mathbb E_i X_i\) may vary. Redefine \(\epsilon_i=X_i-a_i\) and \(S_{j-1}=\sum_{i<j}\epsilon_i\). Relative to the average squared predictable effect, the bias for any common reference \(a\) fixed beforehand is
\[
 \mathbb E U-\frac{1}{m}\sum_j\mathbb E a_j^2
 =
 -\frac{\sum_{i<j}\mathbb E(a_i-a_j)^2}{m(m-1)}
 +\frac{2\sum_j\mathbb E\,S_{j-1}(a_j-a)}{m(m-1)}.
\]
Expand each ordered pair and condition the later noise on its past. An earlier noise can still change the later effect. If \(\delta^2=m^{-1}\sum_j\mathbb E(a_j-a)^2\), the first magnitude is at most \(m\delta^2/(m-1)\) by the sum of squared deviations about the sample mean. The second is at most \(\sqrt{2v\delta^2/(m-1)}\) by Cauchy–Schwarz.

The sign can go either way. Take \(m=8\), independent fair noise signs and \(a_j=1/2\pm S_{j-1}/8\). The target is \(39/128\) in both cases. The two terms are \(-3/128\) and \(\pm1/8\), so \(\mathbb E U\) is \(52/128\) or \(20/128\). Equality holds in the second bound. Waiting for each earlier payoff removes the overlap ambiguity but leaves this response to the past.

[MaturePairs.lean](MaturePairs.lean) proves the upper bound, the adaptive bias identity before division, and the lower inequality with an explicit likelihood assumption. The bounded block construction and the Gaussian limiting argument above explain the scope of that assumption.

## Exactly how later forecasts quiet an earlier mark

Fix an end \(e\). For starts \(j\le e\) put
\[
 R_j=\sum_{l=j}^e r_l-b_{j:e},\quad
 q_j=p_{j:e}^{\top}z_j,\quad L_j=R_j-\sum_{l=j+1}^e q_l,\quad
 S_j=2q_jL_j-\|p_{j:e}\|^2 .
\]
The forecasts \(b,p\) must precede the act innovation at \(j\). Write each expression using the same forecasts, including inside the score. Expanding the square gives the pathwise equality
\[
 R_i^2-L_i^2-\sum_{j=i+1}^e S_j =
 \sum_{j=i+1}^e\left[2q_j(R_i-R_j)+\|p_{j:e}\|^2-q_j^2\right].
\]
The difference \(R_i-R_j\) contains only already observed pay and the two known forecasts. Thus the right-hand terms have mean zero conditional on the record at \(j\) if \(z_j\) is conditionally centred with identity covariance. The reduction in expected squared error of pay equals the sum of later, shorter scores. The score of a badly learned forecast can be negative and increase noise. For squared norm of the mark use the weight \(\|z_i\|^2\), and for the variance of its projection on a proposed forecast use \((p_{i:e}^{\top}z_i)^2\). Both weights are known by each \(j>i\). A fall in unweighted pay noise need not imply a fall under these weights.

The price of overlap for this identity is also explicit. Sum the discrepancy over any supplied intervals with weights \(w_{ie}\) already known at every included later act. Set
\[
 g_j=\sum_{i<j\le e} w_{ie}(R_{i:e}-R_{j:e})p_{j:e},
 \qquad H_j=\sum_{i<j\le e} w_{ie}p_{j:e}p_{j:e}^{\top}.
\]
The total discrepancy is the sum over \(j\) of
\(2z_j^\top g_j+\operatorname{tr}H_j-z_j^\top H_j z_j\).
With conditionally standard normal \(z_j\), its predictable variance is
\[
 \sum_j \big(4\|g_j\|^2+2\|H_j\|_F^2\big).
\]
The linear and centred quadratic parts are orthogonal. For square-integrable increments the expectation of the display is the variance of the total discrepancy. This controls the difference between two measurements. Both can share substantial noise about the true signal. It does not replace the delay term in the confidence bound above.
