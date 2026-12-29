# What one life can teach about all delays together

Consider one given program, including its changes of memory after each real
row. A row can teach many earlier commands. Counting it afresh for every
delay can be expensive. The following calculation charges a row according
to how far it changes the forecasts of *different payments together*.
No walk in a learned body is required.

## What to predict

Let \(Y=(r_1,\ldots,r_T)\). At turn \(t\), \(F_t\) forecasts this vector
just before issuing the command, and \(F_t^+\) just after seeing the fresh
command draw. Fill past entries with observed amounts. Require
\(E_t F_t^+=F_t\), where \(E_t\) conditions on the full pre-command history.
Let \(E_t^+\) include the draw. Then
\[
 A_t=E_t^+Y-E_tY,\qquad B_t=F_t^+-F_t.
\]
The true contrast for any sum of payments is the corresponding sum of
coordinates of \(A_t\). Later writes are part of \(Y\). The reader may
train an encoder of memory as it goes. Its issued forecasts must be
saved before the outcomes.

For any one delay \(j\), the excess square loss above the conditional
mean of \(r_{t+j}\) splits in expectation into level error and contrast
error, since the cross term has conditional mean zero. This gives the
[delayed prediction test](DelayedPool.md). When the command is issued
using fresh noise independent of history, that draw remains a valid
regression input under a compressed memory. Conditioning on the absolute
command can confound the hidden part of the history with the command.

## One drift per row

Set \(F_{T+1}=Y\), \(b_t=E_t^+(F_{t+1}-F_t^+)\) and \(D=\sum_t b_t\).
The telescoping identity
\[
 Y=F_1+\sum_t B_t+\sum_t(F_{t+1}-F_t^+-b_t)+D
\]
has two sets of martingale differences at alternating instants.
Taking the command increment of both sides gives
\[
 A_t-B_t=(E_t^+-E_t)D,\qquad
 \sum_t E[(A_t-B_t)(A_t-B_t)^\top]\preceq E\operatorname{Cov}(D\mid H_1).
\]
Here \(H_1\) is the initial record. On an unfinished record add the
terminal level error to \(D\). The drift is the conditional mean change.
The change observed on a single row includes noise.

[PaymentRevisions.lean](PaymentRevisions.lean) proves the projection
and energy identities on finite histories. Apply them to a single date,
a sum of dates, or any fixed linear combination. The command instants
can be any fixed subset where the centring condition holds.

## How forecast errors combine

Suppose a reader uses a one-row law \(M_t\), while the row law for
comparison is \(P_t\). Keep the next forecast map and issuing program
the same under both laws. Given the record and command, set
\[
 h_t=E_{M_t}(F_{t+1}-F_t^+),\qquad k_t=\mathrm{KL}(P_t\Vert M_t).
\]
Let \(L_{tu}\) be the range of \(F_{t+1,u}\) as the new row varies under
\(M_t\). Assume finite ranges and \(P_t\ll M_t\). By Pinsker,
\(|b_{tu}-h_{tu}|\le L_{tu}\sqrt{k_t/2}\). Thus
\[
 \sqrt{\sum_{t,u}E(A_{tu}-B_{tu})^2}
 \le \left\|\sum_t h_t\right\|_{L^2}
 +\sqrt{\tfrac12 E\!\left[\|L\|_{\rm op}^2\sum_t k_t\right]} .
\]
The product is inside the expectation. The first term remains even with
the right law if the reader disagrees with its own forecasts. A row
which revises many dates, or many rows revising one date, can increase
the second term. If row sums are bounded by \(a\) and column sums by
\(b\), then \(\|L\|_{\rm op}^2\le ab\). A single displaced diagonal of
ones has norm one regardless of delay.

Theorems `all_dates` and `row_column` prove these last algebraic steps.
The probabilistic inputs are separate. For a coherent mixture giving
the true law initial mass \(\pi\), the expected sum of the \(k_t\) is
at most \(\log(1/\pi)\) by the chain rule. If \(h_t=0\) and the operator
norm is bounded by \(K\), all dates together cost at most
\(K^2\log(1/\pi)/2\). This comparison is with a reader told the law.
One realised revision per row cannot certify \(L\).

## Why a whole-life error needs its own calculation

A fair sign \(H\) is hidden. The program issues a fair sign \(z\) on
turn one. Given the two signs, the \(T>1\) payments are independent
bits with chance \((1+\delta zH)/2\), with \(\delta=1/\sqrt T\). Later
commands have no effect. The forecast told \(H\) and the prior mixture
differ on the first command by \(\delta zH/2\) on every date. Thus
\[
 \sum_{t,u} E(A_{tu}-B_{tu})^2=1/4,\qquad
 \sum_t E\left[\left(\sum_u(A_{tu}-B_{tu})\right)^2\right]=T/4 .
\]
Writing \(m\) for the current posterior mean of \(zH\), the two possible
next bits move a future prediction apart by
\(\delta^2(1-m^2)/(1-\delta^2m^2)\le 1/T\). The diagonal of \(L\) is one,
so \(\|L\|_{\rm op}\le 2-1/T\). The factor \(T\) in the second square
is attained even with bounded overlap. The mixture is correct for its
own prior. This example concerns ignorance of the sign on a given course.

## Exact accounting under the prior

Let \(F\) be the true public conditional forecast and \(G\) the true
forecast given the record and the hidden body. The issuing program
is the same. Use one instant per revelation, separating fresh draws
from new landings. On command instants \(E[\Delta G\mid\text{public
record after draw}]=\Delta F\) because the draw is fresh. The increase
in expected squared disagreement is then \(E\|\Delta G-\Delta F\|^2\).
At any instant this increase equals
\(E\|\Delta G\|^2-E\|\Delta F\|^2\) by nested projections. At the end
both observers know \(Y\), so
\[
 \sum_{\rm commands} E\|\Delta G-\Delta F\|^2
 + E\|G_1-F_1\|^2+\sum_{\rm other} E\|\Delta G\|^2
 =\sum_{\rm other} E\|\Delta F\|^2.
\]
[ToldBody.lean](ToldBody.lean) also retains the end gap for a prefix.
An observer told a deterministic body still faces unrevealed private
randomness, for example replay draws. Their effect belongs in the
accounting. Fluctuations of a fitted net need not be conditional forecast
revisions. The equations do not give a bound on untried acts, or on
regret against another program.
