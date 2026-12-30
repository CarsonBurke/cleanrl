# The price from an empty trace

[PoolingPrice, (9)](PoolingPrice.md) compares estimates **after** a running trace has accumulated enough evidence. The starting point matters. On the same body, charging for one life from the first row gives a different leading power. The distinction persists with a fixed hidden strength, a known response shape, unlimited storage and an elementary fixed read.

## 1. A single life and two benchmarks

Let $0<\gamma<1$, $H=(1-\gamma^2)^{-1}$ and $L=H-1$. Start at $Z_1=0$. Rows have independent fair signs $X_t$ and independent centered Gaussian noise of variance $\sigma^2>0$,

$$
 Z_{t+1}=\gamma Z_t+X_t/\sqrt H,\qquad
 Y_t=\theta X_t+\beta Z_t+\epsilon_t.
$$

The coefficient of the continuing discounted return on the next sign is $\mu=\theta+\sqrt L\,\beta$. The discount is part of the evaluation question, as in 327. Each read after $n$ rows is fixed before the next sign. Its squared coefficient risk $R_n=E(\hat\mu_n-\mu)^2$ is exactly the excess squared forecast loss over the best fixed one-sign read under the same law, also on the next turn of this life. In this note $T$ counts the reads charged. The value question is held fixed across reads. One can instead show the preceding $Y$ and pay that shown number deterministically, multiplying the coefficient risks by $\gamma^2$.

We ask for the speed of the pooled fit when $\beta=0$. The essential requirement is

$$
  R_n(0,0)\le H^{o(1)}\sigma^2/n
  \tag{1}
$$

uniformly over the ages of interest. The upper witness below attains $2\sigma^2/n$ or better on **every** sufficient $(\theta,0)$ and every age, without being told $\sigma$. The cost of requiring this is measured on a second, fixed law with $\theta=0$, $|\beta|/\sigma=r>0$ held constant as $H$ grows. The witness also works at arbitrary $\theta$.

If allowed to ignore (1), a reader fitting the hidden component from the beginning can attain much smaller **cumulative** risk on that law. We give it proper initial shrinkage. The unregularized two-coefficient fit is undefined on one row and can lose order $H^2\sigma^2$ already on row two, making it a poor benchmark for the beginning of life.

## 2. The result

Define $n_*=\sqrt{H\log H}/r$, $B_H=H\beta^2 n_*=\sigma|\beta|H^{3/2}\sqrt{\log H}$. Suppose $H\to\infty$ and $T/n_*\to a\in(0,\infty]$, with $\log(1+T/H)=o(\sqrt{H\log H})$. This includes $T$ of order $H$ and any larger polynomial length. Let $I=\int_0^1 B(u)^2\,du$ for standard Brownian motion, used only as a limit law of sums of the lived signs. Then every reader satisfying (1) obeys

$$
 \liminf_{H\to\infty}\frac1{B_H}\sum_{n=1}^T R_n(0,\beta)
 \ \ge\ \int_0^a \Pr(z^2 I<3)\,dz .
 \tag{2}
$$

One fit attains equality in the limit. A reader allowed to fit the two coefficients from the beginning has total risk $o(B_H)$. Thus the same lower and upper limits hold for **excess cumulative risk**, even if negative differences at some ages are credited. For $a=\infty$ the constant is

$$
 \sqrt3\, E I^{-1/2}
  =\sqrt{3/2}\,\frac{\Gamma(1/4)}{\Gamma(3/4)}
  \simeq 3.62 .
 \tag{3}
$$

The price is still paid once for a fixed hidden coefficient. It is larger than the late price $2L\sigma^2\log L$ in (9) of the earlier note. Those two results have different age ranges and different hard effects. A reader that is only required to pool well *after* the trace is established need not pay (2).

## 3. Information in a growing trace

Put $A_t=\sqrt H Z_t$, $V_n=\sum_{t\le n} A_t^2$, $M_n=\sum_{t\le n} A_t X_t$. Write

$$
 a_n=M_n/(n\sqrt H),\qquad
 J_n=\sum_{t\le n}(Z_t-a_n X_t)^2=(V_n-M_n^2/n)/H.
$$

These are functions of the signs alone. The trace identity in (4) of the earlier note implies $(\sqrt L-a_n)^2\le H$. The first two rows give $H J_n\ge1/2$ when $n\ge2$.

We will use both the scale limit and the inverse bound

$$
 \frac{V_n}{n^2}\ \Rightarrow I,\qquad
 \frac{H J_n}{n^2}\ \Rightarrow I
 \quad (n\to\infty,\ n/H\to0),
 \qquad
 E[J_n^{-1}]\le\frac{C H}{n\min(n,H)}
 \quad(n\ge2,\ H\ge2).
 \tag{4}
$$

The two quantities on the left differ by $o_P(1)$. For the scale limit, set $U_t=\sum_{i<t} X_i$. Since $1-\gamma^j\le j/H$, $E\sum(A_t-U_t)^2/n^2=O(n^2/H^2)$. For fixed grid size $m$, replace $U_t/\sqrt n$ by its value at the beginning of each of $m$ equal subintervals. The expected integrated squared change is $O(1/m+1/n)$. The corresponding error of the integrated square tends to zero with the mesh by Cauchy–Schwarz, uniformly as $n\to\infty$. The grid values converge to the Brownian ones by the ordinary central limit theorem on disjoint blocks. Let $m\to\infty$. Finally $EM_n^2=EV_n\le n^2$ gives the same limit for the residual sum. The limiting $I$ has no atoms. Conditional on the Brownian bridge, it is quadratic in the independent normal endpoint with leading coefficient $1/3$.

For the inverse bound, consider any block of $m$ consecutive rows with $2\le m\le H$. Given its starting $A$, the local energy $V$ has conditional mean at least $c m^2$ because the last $j$ independent signs contribute $\sum_{k<j}\gamma^{2k}\ge c j$ for $j<m$. Its conditional second moment is at most three times the square of its conditional mean by the fourth moment of a shifted sign sum and Cauchy–Schwarz. Thus it has conditional probability at least $1/12$ of exceeding $c' m^2$. No independence between successive blocks is needed. Iterating the conditional failure bound gives

$$
 \Pr(V_n<c'm^2)\le (11/12)^{\lfloor n/m\rfloor}.
$$

For $2\le n\le H$, split at the scales $m=\lfloor n/2^j\rfloor\ge2$. On the event that the energy is below one scale and above the next, $1/V_n$ is at most $C4^{j+1}/n^2$ and the event has probability at most $\exp(-c 2^j)$. At the last scale $V_n\ge1$ deterministically. Hence $E[1/V_n]\le C/n^2$. This proof works conditional on an arbitrary block start with the last deterministic lower bound replaced by $1/2$, since $A^2+(\gamma A+X)^2\ge 1/(1+\gamma^2)$ for a sign $X$. For $n>H$, use $k=\lfloor n/\lfloor H\rfloor\rfloor$ disjoint full blocks of length $\lfloor H\rfloor$. The reciprocal of their total energy is at most $k^{-2}$ times the sum of the reciprocal energies, giving $C/(n H)$.

To remove $M_n^2/n$, use $E\exp(\lambda M_n-\lambda^2 V_n/2)\le1$. On $v\le V_n<2v$, the event $M_n^2>nV_n/2$ has probability at most $2e^{-n/8}$ by using $\lambda=\pm\sqrt{n/(8v)}$. The deterministic range $1\le V_n\le n^3$ takes only $O(1+\log n)$ such dyadic intervals. Even there $H J_n\ge1/2$ controls the inverse. This proves (4).

## 4. Lower bound

Take any sequence of prefixes with $n/n_*\to z>0$. Under the nonzero coefficient law, conditionally on the signs, the log likelihood ratio against $(0,0)$ has mean $r^2V_n/(2H)$ and variance $r^2 V_n/H$. Consequently

$$
 \frac{\log(dP_1/dP_0)}{\log H}\ \Rightarrow\ z^2 I/2 .
$$

On the event where this log ratio is at most $(3/2-\eta)\log H$ for fixed $\eta>0$, (1) bounds the second moment of the estimate times the event indicator under $P_1$ by $H^{3/2-\eta+o(1)}\sigma^2/n=o(H\beta^2)$. The correct read is $\sqrt L\,\beta$. The reverse triangle inequality restricted to that event gives
$\liminf R_n/(H\beta^2)\ge\Pr(z^2 I<3-2\eta)$. Let $\eta\downarrow0$. Integrate the nonnegative step functions with width $1/n_*$ and apply Fatou's lemma to get (2). This argument uses exactly one hidden coefficient at every age.

## 5. Attainment from one growing record

For $J_n>0$, put

$$
 U=\sum X_tY_t/n,\qquad V=\sum(Z_t-a_n X_t)Y_t/J_n,\qquad
 D=(\sqrt L-a_n)V,\qquad \lambda=\frac{J_n}{1+J_n},\qquad
 w=\frac{n(\sqrt L-a_n)^2}{J_n}.
$$

The unconditional two-coefficient comparator uses $U+\lambda D$. This is the Gaussian posterior mean with flat $\theta$ and $\beta\mid\sigma^2\sim N(0,\sigma^2)$, after conditioning on the observed design. No knowledge of the scale is required. At $n=1$ use $U$. The conditional mean squared error for $n\ge2$ is

$$
 \frac{\sigma^2}n+(\sqrt L-a_n)^2\frac{\beta^2+\sigma^2 J_n}{(1+J_n)^2}.
$$

Its sum through $T$ is bounded by
$C_r\sigma^2[H^{3/2}+H\log(1+T/H)+\log(1+T)]$.
For $n\le H$, sum $H\min(1,C H/n^2)$ using (4), and for $n>H$ sum $C H/n$. This is $o(B_H)$ under the stated growth condition.

For the adaptive reader use the correction only if the observed disagreement is sufficiently strong. Here is a precise comparison that determines the cutoff with no confidence level supplied. In the sufficient model, condition on the observed signs and demand that the cost of a false correction be no greater than the estimation variance of the known current component. Among magnitude tests, include on the largest possible set of the form $|D|>t\sqrt w\,\hat s$ under this constraint. Equivalently let

$$
 m_\nu(t)=E[G^2 1_{\{|G|>t S\}}],\qquad
 t=\min\{u\ge0:\ \lambda^2 w m_\nu(u)\le1\},
 \qquad \nu=n-2.
 \tag{5}
$$

Here $\hat s^2$ is the residual variance divided by $n$, $G$ standard normal and $\nu S^2\sim\chi^2_\nu$ independent, as in [PoolingPrice, (3)](PoolingPrice.md). The expectation denotes a known integral. Use $U+\lambda D\,1_{\{|V|\sqrt{J_n}>t\sqrt n\,\hat s\}}$. The test agrees with the displayed magnitude test whenever $w>0$ and at $w=0$ the correction is zero anyway. Before any residual degree of freedom exists use $U$. These are evaluation witnesses with an explicit comparison criterion. They use the same four sums, count and trace as 328. Neither the unknown coefficient nor a clock for switching fits is supplied. The null risk is at most $2\sigma^2/n$. Any fixed positive allowance in place of one in (5) yields the same leading constant.

For a fixed nonzero $\beta$, $U$ has centered error independent of $D,\hat s$ conditional on the signs. Charge its variance and the squared error on inclusion to the unconditional comparator. The remaining cost is at most

$$
 H\beta^2\Pr(\text{omission at }n).
$$

At $n/n_*\to z>0$, (4) gives
$r^2 J_n/\log H\Rightarrow z^2 I$ and
$\log(\lambda^2 w)/\log H\to3/2$ in probability. For the latter use $a_n=M_n/(n\sqrt H)=O_P(H^{-1/2})$. By the tail integral in [PoolingPrice, §4](PoolingPrice.md), the root of (5) has $t^2/\log H\to3$ in probability. In fact $\log m_\nu(u)=-u^2/2+O(\log(1+u))$ for $1\le u=O(\sqrt{\log H})$ and $\nu\gg\log^2 H$. With the orientation of $G$ chosen by the sign of the coefficient, the omission probability is $\Pr(|G+r\sqrt{J_n}|\le t S)$. Therefore it tends to $\Pr(z^2 I<3)$. The same holds for negative $\beta$ by symmetry. Bounded convergence controls the normalized sum up to any fixed multiple of $n_*$.

For a uniform tail bound observe $w\le 2n H^2$ by the first two rows. For $n\ge n_*$ and large $H$, $t^2\le C\log(nH)$ follows from (5) by separating $S<1/2$ and using the Gaussian tail. On omission $r^2J_n\le2(G^2+t^2 S^2)$. Conditional expectation and (4) give, for $n_*\le n\le H$,

$$
 \Pr(\text{omission})\le C\frac{H\log H}{r^2 n^2}.
$$

Summed from $K n_*$ to $H$ this is $O(n_*/K)$. Beyond $H$, use the same proof with squared moments. The block argument in §3 gives $E[J_n^{-2}]\le C/n^2$ there by replacing $4^j$ by $16^j$, and using convexity of the inverse square over the blocks. Hence
$\Pr(\text{omission})\le C_r\log^2(nH)/n^2$ for $n>H$. This tail is $o(n_*)$ even summed to infinity. Let $K\to\infty$ to finish the upper bound.

## 6. Constant

Integrate first over $z$ to obtain $\sqrt3\,E I^{-1/2}$. For completeness, approximate the area by the right endpoints of an $m$-point Brownian grid. Its Laplace transform at $s>0$ is $\det(I_m+2s LL^\top/m^2)^{-1/2}$, with $L$ here the lower triangular matrix of ones. This follows by diagonalizing the Gaussian quadratic form. The determinant equals that of $L^{-\top}L^{-1}+(2s/m^2)I_m$. The latter matrix has off-diagonal neighbours $-1$ and diagonal $2+c$ except $1+c$ at the end, $c=2s/m^2$. Expansion gives $D_0=1,D_1=1+c,D_j=(2+c)D_{j-1}-D_{j-2}$ with $c$ held fixed within each grid. Its solution is $\cosh((j+1/2)d)/\cosh(d/2)$ for $\cosh d=1+c/2$. At $j=m$ this tends to $\cosh\sqrt{2s}$. Taking the continuous limit and using the integral representation of the negative half power gives

$$
 E I^{-1/2}
 =\frac1{\sqrt\pi}\int_0^\infty s^{-1/2}(\cosh\sqrt{2s})^{-1/2}\,ds
 =\sqrt{2/\pi}\int_0^\infty(\cosh u)^{-1/2}\,du
 =\frac{\Gamma(1/4)}{\sqrt{2}\,\Gamma(3/4)}
$$

by $v=\tanh^2 u$ and the beta integral. This establishes (3). The stochastic limit is an accounting device for real sign histories. Neither reader constructs trajectories.

**Scope.** The hidden response is a fixed nonzero fraction of the noise scale. The trace begins empty. The $H^{3/2}\sqrt{\log H}$ product belongs to this regime, with $H$ growing. A stationary initial trace, a different profile of first exposure to a fact or omission strengths that shrink with $H$ require their own calculation. The calculation does not justify a preset switch age or an installed delay in a general learner.
