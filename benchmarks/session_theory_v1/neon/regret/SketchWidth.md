# How much room does an average of changing directions need?

This question arises in [325](AveragedDirections.md). A learner proposes $r$ directions each turn. Keeping an exact average of their projection matrices can take a dense matrix of size $M\times M$. A second frame can compress that average. How many extra directions must it hold for the result to be as accurate as the full mean up to a universal constant?

Here is the worst case for the spectral subtraction used in 325. It applies **pathwise** to arbitrary sequences, including proposals that depend on the current sketch. It does not lower-bound different compression rules. The $r$-frame theorem in 325 uses a stochastic premise which remains useful precisely where this worst case is too expensive.

## 1. The sharp tradeoff

Let $1\le r\le\ell<M$. Start at $S_0=0$. For each rank-$r$ orthogonal projector $P_i$ set

$$
 C_i=S_{i-1}+P_i,\qquad
 \delta_i=\lambda_{\ell+1}(C_i),\qquad
 S_i=(C_i-\delta_i I)_+ .
$$

The eigenvalues are in descending order. The update is the PSD form of the subtraction in [Frequent Directions](https://arxiv.org/abs/1501.01711), here applied to proposed projectors. The state keeps $\ell$ directions and their scales. The read $R$ is any leading $r$-dimensional projector of $S_T$.

Write $s=\ell+1-r,\ q=r/s$. For every rank-$r$ projector $P$, every $T\ge1$ and $A=\sum_{i=1}^T P_i$,

$$
 \boxed{\quad
 \|R-P\|_F^2\ \le\ K(q)\,\|A/T-P\|_F^2,\qquad
 K(q)=
 \begin{cases}
 2(1+q)^2 & q\ge1,\\
 4(1+q^2)& q\le1 .
 \end{cases}
 \quad} \tag{1}
$$

These are the exact suprema over lifetimes and ambient dimensions at each fixed $(r,\ell)$. The lower examples have a unique final leading $r$-space. The Euclidean error on the right is to the full *mean matrix* before projection. In particular this is a stable recovery statement when signed errors of the proposed projectors cancel.

| retained width $\ell$ | worst factor in squared error |
|---|---|
| $r$ | $2(r+1)^2$ |
| $2r-1$ | $8$ |
| $3r-1$ | $5$ |
| $\ell/r\to\infty$ | tends to $4$ |

The table describes a continuum. The objective and a supplied size decide which comparisons are affordable. It does not call for a particular number of slots in an agent.

## 2. Proof of the upper bound

Use the Frobenius pairing $\langle U,V\rangle=\operatorname{tr}(U^\top V)$. Put $S=S_T$, $D=A-S$ and $\delta=\sum\delta_i$. Each lost matrix is positive semidefinite, bounded above by $\delta_i I$ and has trace at least $(r+s)\delta_i$. Thus

$$
 0\preceq D\preceq\delta I,\qquad
 \operatorname{tr}D\ge(r+s)\delta .
$$

Let $E=A-TP$, $L=-\langle P,E\rangle=\operatorname{tr}((I-P)A)$ and $d=\operatorname{tr}((I-P)S)$. Then
$L\ge d+s\delta$. Define

$$
 x=r-\operatorname{tr}(PR)=\tfrac12\|R-P\|_F^2,\quad
 u=\sqrt{x/r},\quad t=q u=\sqrt{rx}/s.
$$

So $0\le t\le q$. The case $x=0$ is immediate. The two orthogonal pieces
$B=-(I-R)P$ and $C=R(I-P)$ sum to $R-P$ and each has squared norm $x$. Their pairings with $P$ are $-x,0$ respectively.

Two ways to charge $Tx$ will be useful. For the first use the optimality of $R$ on $S$. For the second test only the component outside the read,

$$
 \begin{aligned}
  Tx&\le \langle B+C,E\rangle+\delta\sqrt{rx},\\
  Tx&\le \langle B,E\rangle+d+\delta\sqrt{rx}.
 \end{aligned} \tag{2}
$$

Here are details of both error terms. Center $D$ at $(\delta/2)I$. Its centered operator norm is at most $\delta/2$. Since $B=BP$ and $C=RC$, the pairings of each with the centered matrix have magnitude at most $\delta\sqrt{rx}/2$ by Cauchy–Schwarz. The scalar part cancels in the first bound, and contributes $\delta x/2\le\delta\sqrt{rx}/2$ in the second. For the sketch part of the second, $R$ commutes with $S$, $0\preceq RS\preceq S$ and

$$
 \operatorname{tr}(P(I-R)S)\le
 \operatorname{tr}((I-P)RS)\le d .
$$

The first inequality uses $\operatorname{tr}(PS)\le\operatorname{tr}(RS)$.

Weight the second bound by $w=\min(1,t)$ and the first by $1-w$. Since $wd+\delta\sqrt{rx}\le tL$,

$$
 Tx\le \langle B+(1-w)C-tP,E\rangle .
$$

The squared norm of this coefficient is exactly $x[1+(1-w)^2+2t+q^2]$. The bracket is nondecreasing in $t\in[0,q]$, with derivative $2t$ up to one and $2$ thereafter. Cauchy–Schwarz and $t\le q$ give (1).

## 3. Erase an entire block, then force a unique read

Take orthogonal coordinate spaces for the comparator $P$ of dimension $r$, the final wrong read $R$ of dimension $r$, and $n$ distractor blocks $F_j$ each of dimension $s$, all mutually orthogonal. Names of subspaces also denote their projectors.

In block $j$, propose all $r+s$ cyclic shifts of a length-$r$ interval on the $r+s$ coordinates of $P+F_j$. Every coordinate appears exactly $r$ times. If the sketch is empty at the start of the block, the subtraction at every step within this support removes a multiple of its identity. Indeed its dimension is exactly $\ell+1$, so the subtracted scalar is the least eigenvalue *there*. At block end the uncompressed sum on that support is $rI$. The surviving matrix is scalar there and has rank at most $\ell$. It must be zero. Induction gives an empty record after all $n$ blocks, although the same $P$ occurred in every block.

**For $s\le r$**, append $R$ once. The read is forced to be $R$. Here $T=n(r+s)+1$ and

$$
 \|E\|_F^2 = r(ns+1)^2+nsr^2+r,\qquad
 T^2\|R-P\|_F^2=2rT^2.
$$

The ratio tends to $2(1+q)^2$.

**For $s>r$**, take $n$ a multiple of $2r$ and append $m=ns(s-r)/(2r)$ pairs of $P,R$, then $R$ once more. These fit since $2r\le\ell$. The unique read is again $R$. Now $T=n(r+s)+2m+1$ and

$$
 \|E\|_F^2 = r(ns+m+1)^2+nsr^2+r(m+1)^2 .
$$

Substitution gives the other limit $4(1+q^2)$. In both examples the calculation uses a fixed deterministic stream. The loss is caused by which part of the cumulative evidence the subtraction removes. There is no uncertainty about the rows or the comparator in the proof.

## 4. A sharper price at fixed large ambient dimension

For $M\ge4r$ and $M\ge2r+s$ the exact constants at that fixed $M$ are

$$
 K_M(q)=
 \begin{cases}
 2(1+q)^2(1-r/M)&q\ge1,\\
 4[1+q^2(1-2r/M)]&q\le1 .
 \end{cases}
 \tag{3}
$$

For smaller $M$, (1) remains an upper bound. For example at $\ell=M-1$ subtracting the minimum eigenvalue each turn has no effect on the leading space, and (1) can be loose.

Indeed $\operatorname{tr}E=0$ and the coefficient in §2 has trace $-wx-t\,r$. Subtract its scalar part before Cauchy–Schwarz. With $a=r/M$, the squared norm divided by $x$ becomes

$$
 1+(1-w)^2+2qu+q^2-a(q+w u)^2.
$$

For $qu\le1$ this is $2+q^2(1+u^2)-a q^2(1+u^2)^2$, increasing in $u^2\le1$ for $a\le1/4$. For $qu\ge1$ it is $1-u^2+(1-a)(q+u)^2$, increasing for $u\le1$ since $(1-a)q\ge a$. Substitute $u=1$ and multiply by two.

For the lower examples, recycle the distractors in §3. Choose $n$ blocks so that each coordinate in the available pool of distractors is used equally often. Cycling all $s$-subsets of that pool suffices. The sketch still returns to zero after each block.

* For $q\ge1$, use the full $M-r$ coordinates outside $P$, including the future $R$. Append $R$ once. Then $T/n\to r+s$ and $\|E\|_F^2/n^2\to r s^2+(rs)^2/(M-r)$, giving the first factor in (3).
* For $q\le1$, reserve $R$, so the pool has $M-2r$ coordinates. Append $m$ pairs $P,R$ and one more $R$ with $m/(ns)\to y=[1/(1-2a)-q]/(2q)$. Here $s\ge r$, and at equality $s=r$ use the first construction instead. For $s>r$, $2r\le\ell$ as required. The limiting ratio is
  $2(1+q+2y)^2/[(1+y)^2+y^2+r/(M-2r)]$, exactly the second factor of (3).

**Mechanical scope.** [SketchWidth.lean](SketchWidth.lean) checks the upper bound (1), including the spectral read, the two trace inequalities, their interpolation and an explicit rank-bounded one-pass recursion. [SketchLoss.lean](SketchLoss.lean) supplies existence of each compression. The matching constructions and the finite-dimensional refinement (3) are analytic.
