# Learning delayed pay from one life

A reader is any causal program that predicts one real payment. It may keep
training its encoder of the agent's memory. Its prediction has to be saved
before the payment arrives. The proof prices the discovery of a useful
reader among these programs. It does not require a fixed map of the weights.

## The sharp price for the arithmetic pool

At turn \(t=1,\ldots,T\), reader \(i\) forecasts \(f_{ti}\in[0,1]\) for the
payment \(Y_t\in[0,1]\) received \(j\) turns later. Let \(d=j+1\). Just before
forecasting, outcomes through \(t-d\) are available. Start from positive masses
\(\pi_i\) of sum one. For \(\ell_{ti}=(f_{ti}-Y_t)^2\) use

\[
 p_{ti}=\frac{\pi_i\exp(-\eta\sum_{s\le t-d}\ell_{si})}
                  {\sum_k\pi_k\exp(-\eta\sum_{s\le t-d}\ell_{sk})},
 \qquad m_t=\sum_i p_{ti}f_{ti}.
\]

Each outcome is scored once for this delay. There is one pool, even when
several payments are pending. For every tape and every reader,

\[
 \sum_{t=1}^T (m_t-Y_t)^2 \le \sum_{t=1}^T\ell_{ti}
                         +\frac{\log(1/\pi_i)}{\eta}
 \qquad\text{if } 0<\eta\le\frac{1}{4d-2}.
\]

The upper endpoint is the largest universally valid coefficient for this
rule and this bill. With pay range of length \(B\), rescale to the unit
interval. In physical units the smallest such bill is
\(B^2(4j+2)\log(1/\pi_i)\). This statement concerns predictions, with the
course held as given. In particular, it sets no speed for changing acts.

[DelayedPool.lean](DelayedPool.lean) proves the upper bound for finite
families. [DelayedCycle.lean](DelayedCycle.lean) uses the same pool and
proves that every larger coefficient allows linear excess over both
members of a fixed pair. The theorem `DelayedCycle.threshold` gives the
equivalence already for two equally weighted readers and zero payments.
The extension to countably many readers and the conditional-risk
interpretation are given below in prose.

## Upper bound

First work with one reader, dropping \(i\). Write \(l=d-1\) and

\[
 z_t=\eta[(m_t-Y_t)^2-(f_t-Y_t)^2],\quad
 x_t=|z_t|,\quad u_t=|m_t-f_t|,\quad
 a_t=\exp\Big(\sum_{s\le t-d} z_s\Big).
\]

Take \(z_s=0\) outside \(1,\ldots,T\). The weights \(a_t\) are defined even
past the end. Put \(S_q=\sum_{t=1}^T a_t x_t^q\).
The payoff range gives \(x_t\le\eta u_t(2-u_t)\le\eta\), since two points a
distance \(u_t\) apart have sum of distances to \(Y_t\) at most \(2-u_t\).
In particular

\[
 \eta u_t^2\ \ge\ \frac{z_t^2}{4\eta}
                      +\frac{x_t^3}{8\eta^2}.
 \tag{1}
\]

Indeed \((1-u/2)^{-2}\ge 1+u\) and \(u\ge x/(2\eta)\).

Let \(B_t=\sum_{h=1}^l z_{t-h}\). Telescoping the exponential of cumulative
excess gives

\[
 e^{\sum_t z_t}-1=\sum_t a_t e^{B_t}(e^{z_t}-1).
\]

The summand after removing \(a_t\) is \(z_t+B_tz_t+z_t^2/2+R_t\), with

\[
 |R_t|\le e^{d\eta}
 \left(\frac{x_t^3}{6}+\frac{x_t B_t^2}{2}+
                         \frac{x_t^2 |B_t|}{2}\right).
 \tag{2}
\]

This follows by applying the exponential remainder bound to
\(e^B(e^z-1-z-z^2/2)+z(e^B-1-B)+(z^2/2)(e^B-1)\).

For \(0\le h\le l\), \(a_{s+h}\le a_s e^{l\eta}\).
Thus \(\sum_t a_t x_{t-h}^3\le e^{l\eta}S_3\). By the arithmetic-geometric
mean inequality the same bound holds with any product of three terms
\(x_{t-h}\) with these shifts, including repetitions. It follows from (2)
that

\[
 \sum_t a_t |R_t|\le e^{(2l+1)\eta}
             (1/6+l^2/2+l/2)S_3 .
 \tag{3}
\]

The quadratic cross term needs a sharper estimate than a uniform bound
on the ratio of weights. For \(1\le h\le l\),

\[
 \sum_t a_t z_t z_{t-h}
 \le S_2+\frac12\sum_s(a_{s+h}-a_s)_+ x_s^2
 \le S_2+\frac{h}{2} e^{2l\eta} S_3 .
 \tag{4}
\]

The first inequality is \(2ab\le a^2+b^2\). For the second, the exponent
in \(a_{s+h}/a_s\) is a sum of the \(h\) terms
\(z_{s-k}\) with \(d-h\le k\le d-1\). Consequently the positive difference
of weights is at most \(a_s e^{l\eta}\sum_{k=d-h}^{d-1}x_{s-k}\).
Apply the same three-factor bound.

Since \((2l+1)\eta\le 1/2\), both exponentials in (3) and (4) are below
two. Adding gives

\[
 e^{\sum_t z_t}-1
 \le \sum_t a_t z_t+(l+1/2)S_2+
                     (1/3+3l(l+1)/2)S_3
 \le \sum_t a_t(z_t+\eta u_t^2).
 \tag{5}
\]

For the last step use (1), \(l+1/2\le 1/(4\eta)\) and
\(1/3+3l(l+1)/2\le (2l+1)^2/2\le 1/(8\eta^2)\).

Restore the reader index. At every \(t\), \(p_{ti}\) is proportional to
\(\pi_i a_{ti}\), since the accumulated loss of the pool is common to all.
Also \(z_{ti}+\eta u_{ti}^2=-2\eta(m_t-Y_t)(f_{ti}-m_t)\).
The sum of the right side of (5) against the prior is therefore zero.
This proves \(\sum_i\pi_i e^{\sum_t z_{ti}}\le 1\). Keeping one positive
term and taking logs gives the claim. The proof works for countably many
readers since at finite \(T\) all summands are uniformly bounded.

## Why the coefficient cannot be raised

### Even two constant predictions rule out the displayed bill

Two readers always say \(1-\epsilon\) and \(1\), with respective masses
\(1-p\) and \(p\). All pays are zero. Let
\(\Delta=2\epsilon-\epsilon^2\). At turn \(t\), the second mass is
\(p e^{-\eta\Delta (t-d)_+}/(1-p+p e^{-\eta\Delta (t-d)_+})\).
For any finite \(T\), divide the excess over the first reader by \(p\)
and take \(p\downarrow0\). Then let \(T\) increase. The resulting limit is

\[
 2\epsilon(1-\epsilon)
 \left(d+\frac{1}{e^{\eta\Delta}-1}\right)
 =\frac1\eta+\epsilon\left(2d-1-\frac{1}{2\eta}\right)+O(\epsilon^2).
\]

The claimed bill divided by \(p\) tends to \(1/\eta\). For any larger
coefficient than \(1/(4d-2)\), choose small \(\epsilon>0\), then a finite
large \(T\), then small \(p>0\). The first reader breaks the guarantee.

### Above the threshold, even a larger constant bill fails

Let \(s_t\) alternate between \(m\) copies of \(+1\) and \(m\) copies of
\(-1\), with \(m\ge d\). All pays are zero. With equal prior masses let
the two predictions be \(b\pm\epsilon s_t/2\), where \(b=1-\epsilon/2\).
Write \(R_t=\sum_{u=1}^t s_u\) for \(t\ge1\) and zero before that. The
loss difference is \(2b\epsilon s_t\), so the forecast of the pool is

\[
 b-\frac{\epsilon s_t}{2}\tanh(\eta b\epsilon R_{t-d}).
\]

Both readers have mean loss \(b^2+\epsilon^2/4\) on a period. After the
first period all quantities are periodic. Write angle brackets for
averaging over a period. Telescoping \(R_t^2-R_{t-1}^2\) gives
\(\langle s_t R_{t-1}\rangle=-1/2\). Counting the two sign changes gives
\(\langle s_t s_{t-h}\rangle=1-2h/m\) for \(0\le h\le m\). Consequently

\[
 -\langle s_t R_{t-d}\rangle=d-1/2-d(d-1)/m .
\]

The pool's mean excess per turn over either reader is therefore
\[
 \epsilon^2\left(\eta[d-1/2-d(d-1)/m]-1/4\right)+O_m(\epsilon^3).
\]
For any \(\eta>1/(4d-2)\), take a finite \(m\) large enough that the
bracket is positive, then a small fixed \(\epsilon>0\). The loss above
either reader grows linearly for the rest of the tape. The construction
works even for \(d=1\).

## What is learnt

Condition on the complete pre-act history and the issued command. If every
forecast uses only those data and whatever independent randomness is already
recorded, the same conditional variance of the future payment cancels on
the two sides in expectation. Splitting each prediction into its conditional
mean over commands and its centred part makes the excess square exactly
the sum of the level and act-contrast errors. The conditional target includes
the later writes the program actually makes.

This is a guarantee against readers evaluated on that very course. A reader
can fail if it never sees informative commands. Two worlds can agree until
the final memory and differ there. A small description is useful only if
the program it describes can forecast well before receiving the labels.
Training one network by gradient descent has no automatic guarantee of
matching the pool. The theorem is for each delay separately. The squared
error of the sum of several delays also depends on their cross terms.
