# One running sum in a changing basis

The question is whether a summary written under yesterday's idea of what matters must become stale. There is a favourable case in which orientation error costs only its own sum of squares. There is no extra factor for the age of a write. The same task shows why a memory needs room for evidence about use as well as evidence about the underlying fact.

## Comparison and resource account

A single unknown \(\theta\sim N(0,I_d)\) persists. At turn \(t\ge1\) the observation is \(X_t=\theta+\epsilon_t\), with independent \(N(0,sI_d)\) errors. The loss of reconstructing \(\theta\) by \(h\) is
\[
  (\theta-h)^\top Q(\theta-h),\qquad Q\succeq0,\quad a=\|Q\|_{\rm op}.
\]
The matrix \(Q\) can be an expected use of the observation, unknown to the writer. Condition throughout on the true use law. A frame is a \(d\)-by-\(r\) matrix with orthonormal columns. Let \(V\) be any consistently oriented frame of the leading \(r\) eigenvectors of \(Q\), \(P_*=VV^\top\), \(q=\operatorname{tr}(QP_*)\).

The supplied writer has a frame \(U_t\) at each turn and keeps
\[
    m_t=m_{t-1}+U_t^\top X_t,\qquad m_0=0,\qquad h_t=U_t m_t/t.
\]
The *sequence* of frames must be independent of \(\theta,\epsilon_{1:T}\) conditional on the use law. One way this holds is when the frame is determined by previous independent use requests. It need not hold when the direction is learnt from errors of the same measurements.

The cost here is \(r\) real sums **plus** the state computing \(U_t\) and the age unless supplied externally. The comparison gives its opponent access to all the observations, followed by one fresh rank-\(r\) linear compression at each turn, with \(Q\) known in advance. It does not give that opponent an unrestricted full-rank read. The latter can be better by an amount growing with life.

## Bound

For expected squared loss \(R_t\) of the writer and \(R^*_t\) of the comparator, for every \(T\),
\[
 \boxed{\quad
 \sum_{t=1}^T(R_t-R^*_t)
 \ \le\ 4a\sum_{t=1}^T \mathbb E\|U_t-V\|_F^2
       + q\sum_{t=1}^T \frac{s^2}{t(t+s)} .
 \quad}
\]
The last sum without \(q\) is at most \(\pi^2 s^2/6\). The first term also allows \(Q\) with ties. Orientation matters because the coordinates of the sum are reused. Alternating \(V,-V\) can cancel the entire signal even while the represented subspace is always correct.

**Proof.** The full conditional mean is \(t\bar X_t/(t+s)\), of covariance \(tI/(t+s)\). No other linear statistic of the tape can improve on projecting this mean, since the residual is independent of the observations. The best compression in the loss metric retains the leading directions of \(Q\). Thus \(R_t^*=\operatorname{tr}Q-tq/(t+s)\). Reading the raw mean \(P_*\bar X_t\) instead costs exactly \(qs^2/[t(t+s)]\) more.

Now condition on the frames. Put \(\bar U_t=t^{-1}\sum_{i\le t}U_i\), \(U=U_t\), \(P=UU^\top\), \(\Delta=U-\bar U_t\), \(\kappa=\operatorname{tr}Q(P_*-P)\). The read has signal part \(U\bar U_t^\top\theta\) and noise covariance \(sP/t\). The noise cost relative to the raw mean in the told frame is \(-s\kappa/t\). Expanding the signal error via \(I-U\bar U_t^\top=I-P+U\Delta^\top\), its excess is exactly
\[
 \kappa+2\langle\Delta,(I-P)QU\rangle_F+
       \operatorname{tr}(U^\top Q U\,\Delta^\top\Delta).
\]

For clarity, \(\kappa\le a\operatorname{tr}P_*(I-P)\le a\|U-V\|_F^2\).
Split \(Q-\lambda_r I=C-B\) into positive and negative parts at its \(r\)-th eigenvalue \(\lambda_r\). Then
\(\kappa=\operatorname{tr}C(I-P)+\operatorname{tr}BP\), both terms nonnegative. Since \(C^2\preceq(a-\lambda_r)C\) and \(B^2\preceq\lambda_r B\),
\[
 \begin{aligned}
 \|(I-P)QU\|_F
 &\le \|(I-P)C\|_F+\|BU\|_F\\
 &\le \sqrt{(a-\lambda_r)\operatorname{tr}C(I-P)}+
        \sqrt{\lambda_r\operatorname{tr}BP}
 \ \le\sqrt{a\kappa}.
 \end{aligned}
\]
The excess relative to the raw comparator is therefore at most
\(a(\|U_t-V\|_F+\|U_t-\bar U_t\|_F)^2\).
The exact sample scatter identity gives
\[
 \sum_{t=2}^T\frac{t}{t-1}\|U_t-\bar U_t\|_F^2
 =\sum_{t=1}^T\|U_t-\bar U_T\|_F^2
 \le\sum_{t=1}^T\|U_t-V\|_F^2 .
\]
Summing proves the result. In particular each early orientation error appears only once in the bound, even though the writer never rereads a row.

[MovingFrame.lean](MovingFrame.lean) checks the scatter identity in an arbitrary real inner-product space, the scalar spectral split, the one-row inequality given the spectral estimates, and the resulting lifetime bound with the elementary constant \(2qs^2\). The Gaussian and matrix reductions above are mathematical derivations, outside that formalization.

## Unknown use, learnt from an ordinary query stream

Take \(d=2,r=1\). With unknown \(p\) uniform on \([0,1]\), the next request after each write is independently for \(\theta_1\) with chance \(1-p\) or \((\theta_1+\theta_2)/\sqrt2\) with chance \(p\). The request type always becomes visible. For this comparison the **whole vector read is committed before the type is revealed**, and no extra feedback about \(\theta\) goes into the direction estimate. This yields
\[
 Q(p)=\begin{pmatrix}1-p/2&p/2\\p/2&p/2\end{pmatrix},\qquad
 \lambda(p)=\tfrac12(1+\sqrt{(1-p)^2+p^2}).
\]
The leading vector has angle \(\frac12\operatorname{atan2}(p,1-p)\) in the first quadrant. Its derivative is \(1/[2((1-p)^2+p^2)]\le1\), so vector distance is at most parameter distance.

If \(n\) requests of the second type have appeared in the first \(t-1\) questions, their posterior mean probability is \(\widehat p_t=(n+1)/(t+1)\). The state uses one such count in addition to the running sum. The posterior is \(\mathrm{Beta}(n+1,t-n)\), and \(n\) is uniform on \(0,\dots,t-1\) under the prior. Averaging the posterior variance yields
\(\mathbb E[(\widehat p_t-p)^2]=1/[6(t+1)]\).
Therefore the frame at \(\widehat p_t\) gives the upper bound below. Conversely an agent with free access to all measurements and all past request types, still restricted to a linear cut depending only on the past types, has conditional expected use \(Q(\widehat p_t)\). Its deficit from knowing \(p\) is at least the Jensen gap in \(\lambda\), multiplied by \(t/(t+s)\). Since \(\lambda''(p)=1/[2((1-p)^2+p^2)^{3/2}]\ge1/2\), that gap is at least a quarter of the posterior variance. Together,
\[
 \sum_{t=1}^T\frac{t}{24(t+s)(t+1)}
 \ \le\ \sum_{t=1}^T\mathbb E[R_t-R_t^*]
 \ \le\ \frac23\sum_{t=1}^T\frac{1}{t+1}+\frac{\pi^2s^2}{6}.
\]
Both sides grow logarithmically for fixed noise. A period of \(T_0\) hidden requests contributes at most order \(T_0\) more to the upper bound, since a unit vector's squared error is at most four and the revealed count starts later. This last claim assumes that the request types subsequently arrive normally.

## Precision is part of the state

The real-register result by itself does not imply a uniform guarantee at a fixed number of bits. The following two comparisons make the distinction concrete.

* Even in the scalar case with the useful direction known, the posterior mean is Gaussian of variance \(t/(t+s)\). If the decoder has only the code at a use, encoding it in \(B\) bits costs at least \(t\,4^{-B}/(t+s)\) additional squared error, from the Gaussian entropy bound. Indeed information is at most \(B\log2\), while conditioning on the code leaves entropy at most that of a Gaussian with the remaining mean squared error. Bounded lifetime excess in this case requires \(B\ge\frac12\log_2 T-O(1)\) for fixed noise. With a free view of the latest raw observation as well, replace the variance coefficient \(t/(t+s)\) by the conditional variance \(t/(t+s)-1/(1+s)\). This is zero when \(s=0\).
* Conversely, for a supplied finite budget horizon \(T\), the sum can be represented with \(O(\log T)\) bits per coordinate and bounded extra expected loss. Here is a counting argument rather than a timing rule. Write \(\sigma=\sqrt{1+s}\), \(h=\sigma/T\), \(M=2\sigma\sqrt{\log(eT)}\). A grid of step \(h\) covering \([-M,M]\) can encode one scalar increment with mean squared distortion at most \(h^2/2+8\sigma^2\exp[-M^2/(2\sigma^2)]\le2\sigma^2/T^2\). This follows by bounding the squared distance beyond the grid with the Gaussian tail integral. Store only the integer sum, which has at most \(1+2T\lceil M/h\rceil\) possible values. No independence of rounding errors is needed. By convexity the average has the same mean squared bound. Over all coordinates and turns its added reconstruction error in the \(Q\) metric is at most \(2ar\sigma^2/T\) in squared norm. The cross term against the original errors is bounded by Cauchy–Schwarz by twice the square root of this quantity times the square root of the original cumulative risk, which is \(O(T)\) for fixed dimensions and noise. Thus even the cross term is bounded independently of \(T\). This counts persistent storage with fixed arithmetic available, including the count and any clock. It is not a finite-precision optimization theorem for a learned network.

## Where the transfer fails

If a request's type is only visible through the error of the fact that was kept, the hypothesis about independent requests is substantive. For a fresh standard Gaussian input \(X\), memory \(UX\) and later target \(\beta^\top X+\epsilon\) with independent Gaussian error, the joint law depends on \(\beta\) only through \(U\beta\) and \(\|\beta\|^2\). Two possible uses with those same quantities at every realized write cannot be told apart by this record. An eligibility trace that retains more of \(X\) is extra memory. [OneBitUse.lean](OneBitUse.lean) gives a finite example in which storing both the fact and the evidence of use costs more than storing the fact alone.
